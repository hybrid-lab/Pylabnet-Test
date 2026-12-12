""" End-to-end offline test of the sequence viewer: the real NI Driver (on the fake DAQmx of
the NI tests) behind the real NI Service, the real OPX Driver record path (QM manager
mocked, as in its own tests) behind the real OPX Service, the real Clients talking to them
over real rpyc connections carried in memory (no sockets, no servers), and the real
SequenceRecorder / SequenceViewer on top.

Run from the repository root:
    QT_QPA_PLATFORM=offscreen python -m unittest pylabnet.scripts.data_center.tests.test_sequence_viewer_integration

Times are real: the drivers stamp with time.time(), so the fake card's generated samples,
the sequence counter and the AI monitor all advance with the wall clock.

Tests named for review findings pin their fixes; each says what it guards.
"""

import importlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import rpyc
from rpyc.core.stream import Stream
from rpyc.lib import Timeout
from PyQt5 import QtWidgets

# The fake DAQmx and its patches: reused from the NI driver's tests
from pylabnet.hardware.ni_daqs.tests import test_sequence_recording as ni_fakes
from pylabnet.hardware.ni_daqs import nidaqmx_card as card
from pylabnet.network.client_server import nidaqmx_card as ni_rpc
from pylabnet.scripts.data_center.sequence_viewer import ChannelInfo, SequenceRecorder, SequenceViewer
from pylabnet.scripts.data_center.tests.fake_sequence_clients import FAKE_CHANNELS

# The OPX modules import qualang_tools at once: imported after the OPX tests' stand-ins for it
opx_tests = importlib.import_module('pylabnet.hardware.quantum_machines.tests.test_opx_sequence_record')
opx_rpc = importlib.import_module('pylabnet.network.client_server.OPX')
OPX = opx_tests.OPX
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

# As GenericServer / ClientBase configure rpyc
RPYC_CONFIG = {'allow_public_attrs': True, 'sync_request_timeout': 300}

# FAKE_CHANNELS with the scales of the lab (atoms_circuits_lib/channels.py): the AI monitor
# at 2 A/V, the setpoint at 1 A/V, so a monitor scaled with its setpoint's entry shows
REAL_FORMAT_CHANNELS = SimpleNamespace(**dict(
    vars(FAKE_CHANNELS),
    CHANNEL_SCALES={('PXI1Slot6', 'ao4'): (1.0, 'A'), ('PXI1Slot6', 'ao5'): (1.0, 'A'),
                    ('PXI1Slot2', 'ai0'): (2.0, 'A'), ('PXI1Slot2', 'ai1'): (2.0, 'A')},
))


# -----------------------------
# rpyc over memory
# -----------------------------

class _Pipe:
    def __init__(self):
        self.buf, self.closed, self.cond = bytearray(), False, threading.Condition()


class _MemoryStream(Stream):
    """ One end of a bidirectional in-memory byte stream, for rpyc's Channel """

    MAX_IO_CHUNK = 64000

    def __init__(self, inbox, outbox):
        self._in, self._out = inbox, outbox

    @property
    def closed(self):
        return self._in.closed

    def close(self):
        for pipe in (self._in, self._out):
            with pipe.cond:
                pipe.closed = True
                pipe.cond.notify_all()

    def fileno(self):
        raise EOFError('in-memory stream has no file descriptor')

    def poll(self, timeout):
        # True once there is data, or the stream is closed (so the next read raises EOFError)
        with self._in.cond:
            return self._in.cond.wait_for(lambda: self._in.buf or self._in.closed, Timeout(timeout).timeleft())

    def read(self, count):
        with self._in.cond:
            self._in.cond.wait_for(lambda: len(self._in.buf) >= count or self._in.closed)
            if len(self._in.buf) < count:
                raise EOFError('stream closed')
            data = bytes(self._in.buf[:count])
            del self._in.buf[:count]
            return data

    def write(self, data):
        with self._out.cond:
            if self._out.closed:
                raise EOFError('stream closed')
            self._out.buf += data
            self._out.cond.notify_all()


def _memory_connection(service):
    """ A client rpyc connection to `service`, served on a thread of its own as
    GenericServer's ThreadedServer would, over memory instead of a socket """
    a, b = _Pipe(), _Pipe()
    server = rpyc.utils.factory.connect_stream(_MemoryStream(b, a), service=service, config=RPYC_CONFIG)
    threading.Thread(target=server.serve_all, daemon=True, name='in-memory rpyc server').start()
    return rpyc.utils.factory.connect_stream(_MemoryStream(a, b), config=RPYC_CONFIG)


class _InMemoryConnect:
    """ Mixed into the real Client classes: connect() reaches the in-memory server
    registered under (host, port) instead of opening an SSL socket. Everything else,
    including type(client)(host=..., port=...), is the real Client. """

    SERVERS = {}

    def connect(self, host='place_holder', port=-1, key='pylabnet.pem'):
        if host != 'place_holder':
            self._host = host
        if port != -1:
            self._port = port
        if self._connection is not None:
            self._connection.close()
        self._connection = _memory_connection(self.SERVERS[(self._host, self._port)])
        self._service = self._connection.root
        return 0


class NIClient(_InMemoryConnect, ni_rpc.Client):
    pass


class OPXClient(_InMemoryConnect, opx_rpc.Client):
    pass


# -----------------------------
# Fake card behavior in real time
# -----------------------------

class _RealTimeTask(ni_fakes.FakeTask):
    """ The NI tests' FakeTask, but a continuous AI read blocks until its samples would
    exist, as DAQmx does, so the monitor's sample k really is at t0_pc + k / rate """

    def read(self, number_of_samples_per_channel=1, timeout=10.0):
        kw = self.timing_kw or {}
        if self.ai_channels and kw.get('sample_mode') == card.AcquisitionType.CONTINUOUS:
            if not hasattr(self, '_due'):
                self._due = time.time()
            self._due += number_of_samples_per_channel / kw['rate']
            time.sleep(max(0.0, self._due - time.time()))
        return super().read(number_of_samples_per_channel, timeout)


class _Generated:
    """ out_stream of an output task clocked at `rate` from `t_start`: samples generated so far """

    def __init__(self, t_start, rate, n_samples):
        self.t_start, self.rate, self.n = t_start, rate, n_samples
        self.regen_mode = None

    @property
    def total_samp_per_chan_generated(self):
        return min(self.n, int((time.time() - self.t_start) * self.rate))


def _counting(task, t0, rate):
    """ The counter task counts clock edges from t0: (count - 1) / rate = sequence time """
    task.read = lambda *a, **kw: int((time.time() - t0) * rate) + 1


# -----------------------------
# The rig
# -----------------------------

AI, DO, AO, OPX_NAME = 'nidaqmx_ni_daq_1', 'nidaqmx_ni_daq_2', 'nidaqmx_ni_daq_3', 'OPX_OPX'
CLOCK_HZ = 10000.0
PATTERN_HZ = 1000.0


class _Rig(ni_fakes._Base):
    """ Three NI cards and the OPX, as in data_taker_mot_loading.json, each behind its real
    Service; the experiment's clients; and a recorder over the same clients. """

    channels_module = FAKE_CHANNELS

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(ni_fakes.nidaqmx, 'Task', _RealTimeTask)
        patch.start()
        self.addCleanup(patch.stop)

        self.ni = {AI: self.driver('PXI1Slot2'), DO: self.driver('PXI1Slot4'), AO: self.driver('PXI1Slot6')}
        with mock.patch.object(OPX, 'QuantumMachinesManager'), mock.patch.object(OPX.Driver, '_check_opx1000'):
            self.opx = OPX.Driver('opx')
        self.opx.log = mock.MagicMock()
        self.opx.qmm.open_qm.return_value.execute.return_value = mock.Mock(id='job1', status='running')

        self.services = {}
        for port, (name, driver) in enumerate(list(self.ni.items()) + [(OPX_NAME, self.opx)]):
            service = (opx_rpc.Service if name == OPX_NAME else ni_rpc.Service)()
            service.assign_module(driver)
            self.services[name] = service
            _InMemoryConnect.SERVERS[('localhost', 1000 + port)] = service
        self.clients = {name: (OPXClient if name == OPX_NAME else NIClient)(host='localhost', port=1000 + port)
                        for port, name in enumerate(self.services)}

        self.recorder = SequenceRecorder(dict(self.clients), channels=ChannelInfo(self.channels_module))
        self.assertTrue(self.recorder.supported)

    def tearDown(self):
        self.recorder.stop()
        for client in self.clients.values():
            client._connection.close()
        super().tearDown()

    def run_recorder(self, seconds):
        if not self.recorder.isRunning():
            self.recorder.start()
        time.sleep(seconds)

    def handle(self, name, armed):
        return self.services[name]._handles()[armed['handle_id']]

    # -- what the experiment does, through its own clients

    def arm_patterns(self):
        """ A 2 s pattern on the 6738 (ao0) and the 6535 (dio1), clocked at PATTERN_HZ """
        n = int(2 * PATTERN_HZ)
        vco = np.full(n, 0.5)
        vco[400:900] = 2.7
        ttl = np.zeros(n, dtype=int)
        ttl[300:1200] = 1
        ao, do = self.clients[AO], self.clients[DO]
        ao.build_stack()
        ao.set_ao_voltage('ao0', vco, sample_rate=PATTERN_HZ)
        ao_armed = ao.arm(regeneration=False)
        do.build_stack()
        do.set_do_voltage('dio1', ttl, sample_rate=PATTERN_HZ)
        do_armed = do.arm(regeneration=False)
        # The OPX clock "starts" now: both cards generate from here
        t_start = time.time()
        for name, armed, key in ((AO, ao_armed, 'ao'), (DO, do_armed, 'do')):
            self.handle(name, armed).tasks[key].out_stream = _Generated(t_start, PATTERN_HZ, n)
        return {'n': n, 'vco': vco, 'ttl': ttl, 't_start': t_start, 'ao': ao_armed, 'do': do_armed}

    def start_step_clock(self):
        """ As SequenceClock.start(): the OPX clock program (through the OPX client) and the
        continuous sequence counter on the 6363; returns t0, the PC time of the first edge """
        opx, ai = self.clients[OPX_NAME], self.clients[AI]
        opx.build_stack()
        clk = opx.create_new_do_elem(do_channel=1, length=500, delay=0, buffer=0)
        with opx.for_('i', 0, 2 ** 31 - 1, 1):
            opx.set_digital_voltage(element=clk, pulse='ON', do_channel=1, length=500, delay=0, buffer=0,
                                    simulate=False)
            opx.delay(int(1e9 / CLOCK_HZ) - 500, [clk])
        opx.execute(wait=False)
        ai.create_timed_counter('PXI1Slot2/ctr1', '/PXI1Slot2/PFI0', name='sequence_clock')
        ai.start_counting('sequence_clock')
        t0 = time.time()
        _counting(self.ni[AI].counters['sequence_clock'].task, t0, CLOCK_HZ)
        return t0

    def step_shot(self, t0, writes):
        """ Static writes at the given sequence times; returns [(seq time, device, line, value)] """
        done = []
        for t, client, kw in writes:
            time.sleep(max(0.0, t0 + t - time.time()))
            t_before = time.time()
            self.clients[client].write_static(**kw)
            device = self.ni[client].dev
            for line, value in list((kw.get('ao') or {}).items()) + list((kw.get('do') or {}).items()):
                done.append((t_before - t0, device, line, float(value)))
        return done


STEP_WRITES = [
    (0.15, AO, {'ao': {'ao4': 0.2, 'ao5': 0.2}}),     # coils on
    (0.30, DO, {'do': {'dio1': 1}}),                   # MOT AOM on
    (0.45, AO, {'ao': {'ao0': 0.8}}),                  # MOT VCO
    (0.60, AO, {'ao': {'ao4': 0.0, 'ao5': 0.0}}),     # coils off
]


# -----------------------------
# (1) Pattern
# -----------------------------

class PatternTests(_Rig):
    def test_pattern_records_and_cursor(self):
        armed = self.arm_patterns()
        self.run_recorder(0.6)
        snap = self.recorder.snapshot()
        now = time.time()

        records = {r['device']: r for r in snap['patterns']}
        self.assertEqual(set(records), {'PXI1Slot6', 'PXI1Slot4'})
        ao, do = records['PXI1Slot6'], records['PXI1Slot4']
        self.assertEqual(ao['id'], self.ni[AO].get_sequence_record()['id'])
        self.assertEqual(do['id'], self.ni[DO].get_sequence_record()['id'])
        for record in (ao, do):
            self.assertEqual((record['n_samples'], record['sample_rate'], record['regeneration']),
                             (armed['n'], PATTERN_HZ, False))
        # Slaves take the backplane clock (spec section 3: as configured)
        self.assertEqual(ao['clock_source'], '/PXI1Slot6/PXI_Trig7')
        self.assertEqual(set(ao['channels']), {'ao0'})
        self.assertEqual(set(do['channels']), {'dio1'})    # port0/line1 reported as dioN
        np.testing.assert_array_equal(ni_fakes._decode(ao['channels']['ao0'], armed['n']), armed['vco'])
        np.testing.assert_array_equal(ni_fakes._decode(do['channels']['dio1'], armed['n']), armed['ttl'])
        np.testing.assert_array_equal(ao['channels']['ao0']['index'], [0, 400, 900])
        self.assertEqual(ao['channels']['ao0']['index'].dtype, np.int64)

        # The cursor follows samples_generated: sequence time = now - start of the clock
        self.assertIsNotNone(snap['cursor'])
        self.assertAlmostEqual(snap['cursor'], now - armed['t_start'], delta=0.1)
        pattern_shots = [s for s in snap['shots'] if s['kind'] == 'pattern']
        self.assertTrue(pattern_shots and pattern_shots[-1]['active'])
        self.assertAlmostEqual(pattern_shots[-1]['duration'], 2.0)

        # The viewer draws both lines from the records
        traces, meta = SequenceViewer(self.recorder)._traces(snap)
        self.assertIn('ao0', traces)
        self.assertIn('dio1', traces)
        self.assertEqual(meta['dio1'][2], True)

        # finalize: position cleared, the shot ends, the cursor stops at the last position
        for name, key in ((AO, 'ao'), (DO, 'do')):
            self.clients[name].finalize(armed[key], timeout=1.0, force_finish=True)
        self.assertIsNone(self.ni[AO].get_output_position()['pattern'])
        self.run_recorder(0.2)
        self.assertFalse(self.recorder.snapshot()['shots'][-1]['active'])

    def test_one_pattern_pass_is_one_shot(self):
        """ Review finding: shots were decided per client, so with several NI clients (every
        MOT DataTaker config has three) a card without a pattern ended the shot and the next
        card with one started a new one; a 0.6 s pass became dozens of shots. """
        self.arm_patterns()
        self.run_recorder(0.6)
        self.assertEqual([(s.index, s.kind) for s in self.recorder._shots], [(0, 'pattern')])
        self.assertTrue(self.recorder._shots[0].active)


# -----------------------------
# (2) Step sequence
# -----------------------------

class _StepRig(_Rig):
    def run_step_shot(self):
        self.clients[AI].start_monitor(['ai0', 'ai1'])
        self.recorder.start()
        t0 = self.start_step_clock()
        done = self.step_shot(t0, STEP_WRITES)
        time.sleep(0.3)
        self.wait_for_events(len(done))
        return t0, done

    def wait_for_events(self, n):
        """ Events are read every SLOW_PERIOD (0.25 s): wait until the recorder has n """
        deadline = time.time() + 3.0
        while len(self.recorder._events) < n and time.time() < deadline:
            time.sleep(0.05)


class StepTests(_StepRig):
    def test_events_monitor_and_coil_rows(self):
        t0, done = self.run_step_shot()
        snap = self.recorder.snapshot()

        # OPX record: the clock program and its rate, through the OPX client
        self.assertEqual(snap['opx']['record']['clock_rate_hz'], CLOCK_HZ)
        self.assertEqual(snap['opx']['status']['status'], 'running')

        step = [s for s in snap['shots'] if s['kind'] == 'step']
        self.assertTrue(step)
        current = step[-1]['index']
        # One shot for the whole clock run, its cursor extrapolated between polls
        self.assertEqual([s['index'] for s in step], [0])
        self.assertTrue(step[-1]['active'])
        self.assertAlmostEqual(snap['cursor'], time.time() - t0, delta=0.03)

        # Every write lands in the current shot at the sequence time it was made, in time order
        events = [e for e in snap['events'] if e[0] == current]
        self.assertEqual([e[1] for e in events], sorted(e[1] for e in events))
        self.assertEqual(len(events), len(done))
        for (t, device, line, value), (_, t_seen, dev_seen, line_seen, value_seen) in zip(done, events):
            self.assertEqual((dev_seen, line_seen, value_seen), (device, line, value))
            self.assertAlmostEqual(t_seen, t, delta=0.03)

        # Monitor means (fake card: ai0 reads 0.45 V, ai1 1.45 V) on the shot's time axis
        self.assertEqual(snap['monitor']['channels'], ['ai0', 'ai1'])
        segment = [s for s in snap['monitor']['segments'] if s[0] == current]
        self.assertEqual(len(segment), 1)
        _, t, data = segment[0]
        self.assertLess(t[0], 0.05)
        # The recorder reads the monitor every SLOW_PERIOD (0.25 s)
        self.assertAlmostEqual(t[-1], time.time() - t0, delta=0.4)
        self.assertTrue(np.all(np.diff(t) > 0))
        np.testing.assert_allclose(np.nanmean(data, axis=1), [0.45, 1.45], atol=1e-9)

        # Coil rows in amps (FAKE_CHANNELS: 10 A/V on ao4/ao5); the monitor in its setpoint's row
        traces, meta = SequenceViewer(self.recorder)._traces(snap)
        self.assertEqual(meta['ao4'][:2], ('MOT COIL 1', 'A'))
        x, y = traces['ao4']['now']
        self.assertAlmostEqual(float(np.max(y)), 0.2 * 10.0)
        self.assertAlmostEqual(float(y[-1]), 0.0)
        np.testing.assert_allclose(np.nanmean(traces['ao4']['monitor'][1]), 0.45 * 10.0)
        np.testing.assert_allclose(np.nanmean(traces['ao5']['monitor'][1]), 1.45 * 10.0)
        self.assertEqual(meta['ao0'][:2], ('MOT VCO', 'V'))
        self.assertEqual(meta['dio1'][2], True)

    def test_second_shot_previews_first(self):
        """ Clock stopped and started again (SequenceClock.stop() / start()): the previous
        shot stays as a faint preview (spec section 1). Review finding, as
        test_one_pattern_pass_is_one_shot: the step shot fragmented into one per poll round,
        so the "previous shot" was the previous 50 ms, without writes. """
        t0, done = self.run_step_shot()
        self.clients[AI].close_timed_counter('sequence_clock')
        time.sleep(0.3)
        t1 = self.start_step_clock()
        done += self.step_shot(t1, STEP_WRITES[:1])
        time.sleep(0.2)
        self.wait_for_events(len(done))
        traces, _ = SequenceViewer(self.recorder)._traces(self.recorder.snapshot())
        self.assertIn('now', traces['ao4'])
        self.assertIn('prev', traces['ao4'])

    def test_monitor_survives_immediate_ai_read(self):
        """ get_ai_voltage pauses the monitor (one AI engine); the recorder keeps one
        monotonic time axis and resumes """
        self.clients[AI].start_monitor(['ai0', 'ai1'])
        self.recorder.start()
        time.sleep(0.3)
        self.assertEqual(self.clients[AI].get_ai_voltage('ai3'), 1.5)
        time.sleep(0.3)
        self.assertFalse(ni_fakes.FakeTask.ai_overlap)
        self.assertEqual(set(self.clients[AI].read_monitor()), {'ai0', 'ai1'})
        with self.recorder._lock:
            t = self.recorder._monitor.recent.view()[0]
        self.assertTrue(np.all(np.diff(t) > 0))
        # Running again after the pause
        self.assertFalse(np.isnan(self.clients[AI].get_monitor_data(0)['data'][:, -20:]).any())

    def test_coil_write_without_sequence_clock_is_shown(self):
        """ mot_coils.py runs no SequenceClock and no pattern. Review finding: snapshot() only
        placed writes and monitor inside shots, so the viewer drew nothing. Now they are on a
        free-running time axis from the start of Run (spec section 7). """
        self.clients[AI].start_monitor(['ai0', 'ai1'])
        self.recorder.start()
        time.sleep(0.2)
        self.clients[AO].write_static(ao={'ao4': 0.2, 'ao5': 0.2})
        time.sleep(0.5)
        self.assertEqual(len(self.recorder._events), 2)
        snap = self.recorder.snapshot()
        self.assertEqual([s['kind'] for s in snap['shots']], ['free'])
        traces, _ = SequenceViewer(self.recorder)._traces(snap)
        self.assertAlmostEqual(float(np.max(traces['ao4']['now'][1])), 0.2 * 10.0)
        self.assertIn('monitor', traces['ao4'])
        self.assertAlmostEqual(float(traces['ao4']['now'][0][0]), 0.2, delta=0.05)


class RealChannelsFormatTests(_StepRig):
    """ The coil rows with a channels module in the format atoms_circuits_lib/channels.py really has """

    channels_module = REAL_FORMAT_CHANNELS

    def test_events_monitor_and_coil_rows(self):
        """ Review finding: the viewer looked scales up by line alone, so with the real
        {(device, line): (units per V, unit)} no row was scaled. The setpoint is scaled with
        its entry (1 A/V), the monitor with its own (2 A/V), both in the setpoint's row. """
        t0, _ = self.run_step_shot()
        traces, meta = SequenceViewer(self.recorder)._traces(self.recorder.snapshot())
        self.assertEqual(meta['ao4'][1], 'A')
        self.assertAlmostEqual(float(np.max(traces['ao4']['now'][1])), 0.2 * 1.0)
        np.testing.assert_allclose(np.nanmean(traces['ao4']['monitor'][1]), 0.45 * 2.0)


# -----------------------------
# (3) Save
# -----------------------------

class SaveTests(_StepRig):
    def read_back(self, path):
        records = {}
        for name in os.listdir(path):
            if name.startswith('record_'):
                with np.load(os.path.join(path, name)) as f:
                    meta = json.loads(str(f['meta']))
                    meta['channels'] = {ch: {'index': f[f'{ch}_index'], 'value': f[f'{ch}_value']}
                                        for ch in meta['channel_names']}
                records[meta['id']] = (name, meta)
        with open(os.path.join(path, 'events.json')) as f:
            events = json.load(f)
        with np.load(os.path.join(path, 'monitor.npz')) as f:
            monitor = {k: f[k] for k in f.files}
        return records, events, monitor

    def test_save_while_running(self):
        """ As display_slide.publish_display does it: save during the run """
        armed = self.arm_patterns()
        self.run_step_shot()
        with tempfile.TemporaryDirectory() as folder:
            path = self.recorder.save(folder)
            self.assertEqual(path, os.path.join(folder, 'sequence'))
            records, events, monitor = self.read_back(path)

        # One file per distinct record: two NI patterns and the OPX clock program
        ni_ids = {self.ni[AO].get_sequence_record()['id'], self.ni[DO].get_sequence_record()['id']}
        opx_id = self.opx.get_sequence_record()['id']
        self.assertEqual(set(records), ni_ids | {opx_id})
        for rid in ni_ids:
            name, meta = records[rid]
            self.assertEqual(name, f'record_{rid}.npz')
            self.assertEqual(meta['n_samples'], armed['n'])
        ao = records[self.ni[AO].get_sequence_record()['id']][1]
        np.testing.assert_array_equal(ni_fakes._decode(ao['channels']['ao0'], armed['n']), armed['vco'])
        do = records[self.ni[DO].get_sequence_record()['id']][1]
        np.testing.assert_array_equal(ni_fakes._decode(do['channels']['dio1'], armed['n']), armed['ttl'])
        self.assertEqual(records[opx_id][1]['clock_rate_hz'], CLOCK_HZ)

        # events.json: every static write, exactly as the drivers logged them
        with self.recorder._lock:
            recorded = list(self.recorder._events)
        self.assertEqual(events, json.loads(json.dumps(recorded)))
        self.assertEqual(sorted(e['seq'] for e in events if e['device'] == 'PXI1Slot6'), list(range(5)))
        self.assertEqual(len(events), sum(len(kw.get('ao') or kw.get('do')) for _, _, kw in STEP_WRITES))
        self.assertEqual({(e['device'], e['channel']) for e in events},
                         {('PXI1Slot6', 'ao4'), ('PXI1Slot6', 'ao5'), ('PXI1Slot6', 'ao0'), ('PXI1Slot4', 'dio1')})

        # monitor.npz: the recorder's buffer, readable on its own
        self.assertEqual(list(monitor['channels']), ['ai0', 'ai1'])
        self.assertEqual(float(monitor['rate_hz']), 1000.0)
        self.assertEqual(monitor['data'].shape, (2, monitor['t_pc'].size))
        self.assertTrue(np.all(np.diff(monitor['t_pc']) > 0))
        np.testing.assert_allclose(np.nanmean(monitor['data'], axis=1), [0.45, 1.45])

    def test_opx_record_saved_as_json(self):
        """ Review finding: the OPX Service returned its record as a plain dict, so over rpyc
        the recorder held a netref and saved meta got 'elements' / 'program' as their str().
        It pickles now, as the NI Service does: the recorder holds plain data. """
        self.run_step_shot()
        with tempfile.TemporaryDirectory() as folder:
            records, _, _ = self.read_back(self.recorder.save(folder))
        self.assertIs(type(self.recorder.snapshot()['opx']['record']), dict)
        meta = records[self.opx.get_sequence_record()['id']][1]
        self.assertIsInstance(meta['elements'], dict)
        self.assertIsInstance(meta['program'], list)

    def test_save_after_stop(self):
        """ DataTaker stops the recorder at Stop (closing its connections) and saves at Save.
        Review finding: the OPX record was a netref on a closed connection by then, and
        save() raised on it. Nothing the recorder holds may need its connections: the
        viewer (GUI thread) redraws from it without any network call. """
        self.run_step_shot()
        self.recorder.stop()
        viewer = SequenceViewer(self.recorder)
        viewer.update_view()
        self.assertIn('OPX', viewer.plots)
        viewer.close()
        with tempfile.TemporaryDirectory() as folder:
            records, events, monitor = self.read_back(self.recorder.save(folder))
        self.assertTrue(events)


if __name__ == '__main__':
    unittest.main()
