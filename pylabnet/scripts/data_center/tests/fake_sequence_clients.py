""" Fake NI / OPX clients that follow SEQUENCE_VIEWER_SPEC.md, for the tests and the
viewer's --demo. No hardware, no network: every "connection" shares one server object. """

import hashlib
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np

# Stands in for atoms_circuits_lib.channels, in its format: scales keyed by (device, line).
# The fake NI server reads the monitor back as the setpoint's volts, so both scale alike.
FAKE_CHANNELS = SimpleNamespace(
    NI_AI_DEVICE='PXI1Slot2',
    NI_DO_DEVICE='PXI1Slot4',
    NI_AO_DEVICE='PXI1Slot6',
    MOT_VCO_AO='ao0',
    MOT_COIL_1_AO='ao4',
    MOT_COIL_2_AO='ao5',
    REPUMP_TTL='dio1',
    MOT_COIL_1_MONITOR_AI='ai0',
    MOT_COIL_2_MONITOR_AI='ai1',
    CHANNEL_SCALES={('PXI1Slot6', 'ao4'): (10.0, 'A'), ('PXI1Slot6', 'ao5'): (10.0, 'A'),
                    ('PXI1Slot2', 'ai0'): (10.0, 'A'), ('PXI1Slot2', 'ai1'): (10.0, 'A')},
    COIL_MONITORS={'ao4': 'ai0', 'ao5': 'ai1'},
)


def ni_record(channels, n_samples, rate=1e5, device='PXI1Slot6', regeneration=False):
    """ A spec section 3 record; channels = {name: (index, value)} """
    record = {
        'source': 'ni', 'device': device, 'armed_at': time.time(), 'sample_rate': rate,
        'n_samples': n_samples, 'regeneration': regeneration, 'clock_source': None,
        'channels': {name: {'index': np.asarray(i, dtype=np.int64), 'value': np.asarray(v)}
                     for name, (i, v) in channels.items()},
    }
    record['id'] = hashlib.sha1(repr((device, rate, n_samples, sorted(
        (n, c['index'].tobytes(), c['value'].tobytes()) for n, c in record['channels'].items()))).encode()).hexdigest()[:12]
    return record


class FakeNIServer:
    """ State of a fake NI server; `clock` can be replaced to step time by hand """

    def __init__(self, clock=time.time, clock_rate=1e5):
        self.clock, self.clock_rate = clock, clock_rate
        self.record, self.t_arm = None, None
        self.events = []
        self.counter_t0 = None
        self.monitor = None

    def arm(self, record):
        self.record, self.t_arm = record, self.clock()

    def start_counter(self):
        self.counter_t0 = self.clock()

    def stop_counter(self):
        self.counter_t0 = None

    def write(self, line, value, device='PXI1Slot6'):
        self.events.append({'seq': len(self.events), 't_pc': self.clock(), 'device': device,
                            'channel': line, 'value': float(value)})

    def start_monitor(self, channels, rate_hz=1000.0):
        self.monitor = (list(channels), rate_hz, self.clock())

    def setpoint_at(self, line, t):
        """ Last value written to a line at PC time t; 0 before the first write """
        mine = [e for e in self.events if e['channel'] == line]
        times = np.array([e['t_pc'] for e in mine])
        k = np.searchsorted(times, t, side='right') - 1
        return np.array([mine[i]['value'] if i >= 0 else 0.0 for i in k])


class FakeNIClient:
    """ Client side of the NI methods in spec section 4; subclass per server with `server` set """

    server = None

    def __init__(self, host='fake', port=0):
        self._host, self._port = host, port

    def get_sequence_record(self, since_id=None):
        record = self.server.record
        return record if record and record['id'] != since_id else None

    def get_output_position(self):
        s, now = self.server, self.server.clock()
        pattern = None
        if s.record:
            rec = s.record
            generated = int((now - s.t_arm) * rec['sample_rate'])
            running = rec['regeneration'] or generated < rec['n_samples']
            pattern = {'id': rec['id'], 'n_samples': rec['n_samples'], 'running': running,
                       'samples_generated': generated if rec['regeneration'] else min(generated, rec['n_samples'])}
        counters = {}
        if s.counter_t0 is not None:
            counters['sequence_clock'] = int((now - s.counter_t0) * s.clock_rate) + 1
        return {'device': 'PXI1Slot6', 't_pc': now, 'pattern': pattern, 'counters': counters}

    def get_events(self, since_seq=0):
        return {'next': len(self.server.events), 'events': self.server.events[since_seq:]}

    def get_monitor_data(self, since_index=0):
        if self.server.monitor is None:
            raise RuntimeError('no monitor running')
        channels, rate, t0 = self.server.monitor
        n_total = int((self.server.clock() - t0) * rate)
        k = np.arange(since_index, max(n_total, since_index))
        t = t0 + k / rate
        # ai<N> reads back ao<4 + N>, the coil setpoints, a few ms late
        data = np.array([self.server.setpoint_at(f'ao{4 + int(c[2:])}', t - 0.005) for c in channels])
        return {'channels': channels, 'rate_hz': rate, 't0_pc': t0, 'start_index': since_index,
                'data': data.reshape(len(channels), len(k))}


class FakeOPXServer:
    def __init__(self, clock_rate=1e5):
        self.record = {'id': 'opxclock0001', 'source': 'opx', 'submitted_at': time.time(),
                       'elements': {'generic_di_elem_ch1_1': {'kind': 'do', 'port': 1}}, 'program': [],
                       'clock_rate_hz': clock_rate}
        self.status = {'id': 'job1', 'running': True, 'status': 'running'}


class FakeOPXClient:
    server = None

    def __init__(self, host='fake', port=0):
        self._host, self._port = host, port

    def get_sequence_record(self, since_id=None):
        return self.server.record if self.server.record['id'] != since_id else None

    def get_job_status(self):
        return self.server.status


def make_client(client_class, server):
    """ A client whose copies (type(client)(host=, port=)) all talk to `server` """
    return type(client_class.__name__, (client_class,), {'server': server})()


def demo_pattern(rate=1e5, seconds=10.0):
    """ ~1e6 samples with a few thousand change points """
    n = int(rate * seconds)
    steps = np.arange(0, n, 1000)
    return ni_record({
        'ao0': (steps, 0.5 + 0.4 * np.sin(steps / 20000.0)),
        'dio1': (np.arange(0, n, 5000), np.arange(0, n, 5000) // 5000 % 2),
    }, n, rate)


def demo_steps(server, stop):
    """ Software-timed shots like mot_loading: counter runs, writes land as they happen """
    server.start_monitor(['ai0', 'ai1'])
    for shot in range(3):
        server.start_counter()
        for i in range(8):
            if stop.is_set():
                return
            server.write('ao0', 0.3 + 0.1 * i)
            server.write('dio1', i % 2)
            server.write('ao4', 0.5 * (i % 3))
            server.write('ao5', 0.5 * (i % 3))
            time.sleep(0.5)
        server.stop_counter()
        time.sleep(0.3)


def run_demo(seconds=None, screenshot=None):
    """ Pattern shots, then step shots with coil monitor, all on fake clients """
    from PyQt5 import QtCore, QtWidgets
    from pylabnet.scripts.data_center.sequence_viewer import ChannelInfo, SequenceRecorder, SequenceViewer

    app = QtWidgets.QApplication(sys.argv[:1])
    ni, opx = FakeNIServer(), FakeOPXServer()
    recorder = SequenceRecorder(
        {'ni': make_client(FakeNIClient, ni), 'opx': make_client(FakeOPXClient, opx)},
        channels=ChannelInfo(FAKE_CHANNELS))
    stop = threading.Event()

    def script():
        while not stop.is_set():
            ni.arm(demo_pattern())
            stop.wait(10.5)
            demo_steps(ni, stop)

    recorder.start()
    threading.Thread(target=script, daemon=True).start()
    viewer = SequenceViewer(recorder, title='Sequence viewer demo')
    viewer.show()

    def finish():
        if screenshot:
            viewer.grab().save(screenshot)
        app.quit()
    if seconds is not None:
        QtCore.QTimer.singleShot(int(seconds * 1000), finish)
    app.exec_()
    stop.set()
    recorder.stop()
