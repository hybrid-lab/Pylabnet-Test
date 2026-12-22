""" DataTaker's Preview (SEQUENCE_VIEWER_SPEC.md, section 9): the simulated hardware of
simulation.py, its clock, and a preview through DataTaker of small scripts on it. No hardware:
every NI task, OPX job and camera is simulated, in real time.

Run from the repository root:
    QT_QPA_PLATFORM=offscreen python -m unittest pylabnet.scripts.data_center.tests.test_preview

LabScriptPreviewTests previews the lab's own scripts (atoms-circuits-scripts, found at
$ATOMS_CIRCUITS_SCRIPTS or ~/repos/atoms-circuits-scripts); it is skipped without them.
"""

import copy
import functools
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import nidaqmx
import numpy as np
from nidaqmx.constants import AcquisitionType
from PyQt5 import QtWidgets

from pylabnet.network.client_server import camera, nidaqmx_card as ni_rpc
from pylabnet.scripts.data_center import simulation, take_data
from pylabnet.scripts.data_center.sequence_viewer import ChannelInfo, SequenceRecorder
from pylabnet.scripts.data_center.simulation import (
    WAIT_TIMEOUT_CODE, SimHardware, SimRig, SimulationError, VirtualClock, client_name, simulated_opx)
from pylabnet.scripts.data_center.tests.fake_sequence_clients import FAKE_CHANNELS
from pylabnet.utils.helper_methods import load_script_config

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])

# in_own_process: the variable set in the child, and what the child runs
OWN_PROCESS = 'PYLABNET_TEST_IN_OWN_PROCESS'
OWN_PROCESS_CODE = ('import os, sys, unittest\n'
                    'result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromName(sys.argv[1]))\n'
                    'sys.stdout.flush(); sys.stderr.flush()\n'
                    'os._exit(0 if result.wasSuccessful() else 1)\n')
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# The lab's scales (atoms_circuits_lib/channels.py): setpoint 1 A/V, monitor 2 A/V
LAB_CHANNELS = SimpleNamespace(**dict(
    vars(FAKE_CHANNELS),
    CHANNEL_SCALES={('PXI1Slot6', 'ao4'): (1.0, 'A'), ('PXI1Slot6', 'ao5'): (1.0, 'A'),
                    ('PXI1Slot2', 'ai0'): (2.0, 'A'), ('PXI1Slot2', 'ai1'): (2.0, 'A')},
))
# The servers of data_taker_mot_loading.json
MOT_SERVERS = [{'type': 'OPX', 'config': 'OPX'}, {'type': 'nidaqmx', 'config': 'ni_daq_1'},
               {'type': 'nidaqmx', 'config': 'ni_daq_2'}, {'type': 'nidaqmx', 'config': 'ni_daq_3'},
               {'type': 'flir_camera', 'config': 'bfs_u3_51s5m'}]


def output_task(hardware, source, n=100, rate=1000.0):
    """ An AO task as the NI driver arms one: timed, written, started """
    task = hardware.task()
    task.ao_channels.add_ao_voltage_chan('PXI1Slot6/ao0')
    kw = dict(rate=rate, sample_mode=AcquisitionType.FINITE, samps_per_chan=n)
    if source:
        kw['source'] = source
    task.timing.cfg_samp_clk_timing(**kw)
    task.write(list(np.zeros(n)))
    task.start()
    return task


# -----------------------------
# The clock and the simulated cards
# -----------------------------

class ClockTests(unittest.TestCase):
    def test_edges_of_runs(self):
        clock = VirtualClock()
        self.assertEqual(clock.edges(), 0)
        run = clock.start(1000.0, n_edges=50)
        t0 = run.t0
        self.assertEqual(clock.edges(t0 - 1e-3), 0)
        self.assertEqual(clock.edges(t0), 1)             # the first edge is at the start
        self.assertEqual(clock.edges(t0 + 0.0105), 11)
        self.assertEqual(clock.edges(t0 + 1.0), 50)      # a finite run ends with its last edge
        self.assertFalse(run.playing(t0 + 1.0))
        self.assertFalse(run.halted)
        # A new run stops the one playing; edges add up over runs
        first = clock.start(1000.0)
        second = clock.start(2000.0)
        self.assertTrue(first.halted)
        self.assertTrue(second.playing())
        self.assertEqual(second.edges(second.t0 + 0.0105), 21)
        self.assertEqual(clock.edges_between(second.t0, second.t0 + 0.0105), 20)    # the edges after t0
        clock.stop()
        self.assertTrue(second.halted)
        frozen = clock.edges()
        time.sleep(0.02)
        self.assertEqual(clock.edges(), frozen)


class SimTaskTests(unittest.TestCase):
    def setUp(self):
        self.hardware = SimHardware(ChannelInfo(LAB_CHANNELS))

    def test_externally_clocked_output_follows_the_clock(self):
        task = output_task(self.hardware, '/PXI1Slot6/PXI_Trig7')
        time.sleep(0.05)
        self.assertEqual(task.out_stream.total_samp_per_chan_generated, 0)    # no clock yet
        t_clock = self.hardware.clock.start(1000.0).t0
        time.sleep(0.05)
        self.assertAlmostEqual(task.out_stream.total_samp_per_chan_generated,
                               (time.time() - t_clock) * 1000, delta=3)
        task.wait_until_done(timeout=1.0)
        self.assertLess(time.time() - t_clock, 0.15)
        self.assertEqual(task.out_stream.total_samp_per_chan_generated, 100)

    def test_task_started_while_the_clock_runs(self):
        self.hardware.clock.start(1000.0)
        time.sleep(0.05)
        task = output_task(self.hardware, '/PXI1Slot2/PFI0', n=1000)
        time.sleep(0.05)
        # From the task's start, not the clock's
        self.assertAlmostEqual(task.out_stream.total_samp_per_chan_generated,
                               (time.time() - task.started_at) * 1000, delta=3)

    def test_wait_until_done_times_out_when_the_clock_stops(self):
        task = output_task(self.hardware, '/PXI1Slot6/PXI_Trig7')
        self.hardware.clock.start(1000.0)
        time.sleep(0.02)
        self.hardware.clock.stop()
        generated = task.out_stream.total_samp_per_chan_generated
        self.assertGreater(generated, 0)
        with self.assertRaises(nidaqmx.DaqError) as raised:
            task.wait_until_done(timeout=0.1)
        self.assertEqual(raised.exception.error_code, WAIT_TIMEOUT_CODE)
        self.assertEqual(task.out_stream.total_samp_per_chan_generated, generated)

    def test_internally_clocked_output(self):
        task = output_task(self.hardware, None, n=50)
        time.sleep(0.02)
        self.assertGreater(task.out_stream.total_samp_per_chan_generated, 10)
        task.wait_until_done(timeout=1.0)
        self.assertEqual(task.out_stream.total_samp_per_chan_generated, 50)

    def test_counter_counts_clock_edges(self):
        counter = self.hardware.task()
        counter.ci_channels.add_ci_count_edges_chan('PXI1Slot2/ctr1').ci_count_edges_term = '/PXI1Slot2/PFI0'
        other = self.hardware.task()
        other.ci_channels.add_ci_count_edges_chan('PXI1Slot2/ctr0').ci_count_edges_term = '/PXI1Slot2/PFI3'
        for task in (counter, other):
            task.start()
        self.assertEqual(counter.read(), 0)
        t_clock = self.hardware.clock.start(10000.0).t0
        time.sleep(0.05)
        self.assertAlmostEqual(counter.read(), (time.time() - t_clock) * 10000 + 1, delta=20)
        self.assertEqual(other.read(), 0)

    def test_monitor_reads_back_its_setpoint(self):
        with self.hardware.task() as ao:
            ao.ao_channels.add_ao_voltage_chan('PXI1Slot6/ao4')
            ao.write(0.2, auto_start=True)
        # 0.2 V x 1 A/V read by a 2 A/V monitor: 0.1 V
        self.assertAlmostEqual(self.hardware.ai_volts('PXI1Slot2/ai0'), 0.1)
        self.assertEqual(self.hardware.ai_volts('PXI1Slot2/ai1'), 0.0)     # its coil was never set
        self.assertEqual(self.hardware.ai_volts('PXI1Slot2/ai3'), 0.0)
        ai = self.hardware.task()
        ai.ai_channels.add_ai_voltage_chan('PXI1Slot2/ai0')
        ai.ai_channels.add_ai_voltage_chan('PXI1Slot2/ai3')
        ai.timing.cfg_samp_clk_timing(rate=1000.0, sample_mode=AcquisitionType.CONTINUOUS, samps_per_chan=2000)
        ai.start()
        start = time.time()
        data = np.array(ai.read(number_of_samples_per_channel=100))
        # A continuous read returns once its samples exist
        self.assertGreater(time.time() - start, 0.09)
        np.testing.assert_allclose(data.mean(axis=1), [0.1, 0.0], atol=1e-3)


class SimJobTests(unittest.TestCase):
    def program(self, driver, n_edges, rate_hz=10000.0):
        driver.build_stack()
        with driver.for_('i', 0, n_edges, 1):
            el = driver.set_digital_voltage(element=None, pulse=None, do_channel=1, length=500, delay=0,
                                            buffer=0, simulate=False)
            driver.delay(int(1e9 / rate_hz) - 500, [el])
        return driver.execute(wait=False)

    def test_clock_program_plays_the_clock(self):
        clock = VirtualClock()
        driver = simulated_opx(clock)
        job = self.program(driver, 2 ** 31 - 1)
        self.assertEqual(clock.runs[-1].rate_hz, 10000.0)
        self.assertEqual(driver.get_job_status()['status'], 'running')
        time.sleep(0.02)
        job.halt()
        self.assertTrue(job.is_finished())
        self.assertEqual(job.get_status(), 'canceled')
        frozen = clock.edges()
        time.sleep(0.01)
        self.assertEqual(clock.edges(), frozen)

    def test_finite_clock_and_next_job(self):
        clock = VirtualClock()
        driver = simulated_opx(clock)
        job = self.program(driver, 500)
        job.wait_until('Done', timeout=1.0)
        self.assertEqual(job.status, 'completed')
        self.assertEqual(clock.edges(), 500)
        # Opening a machine closes the one before: its job halts
        first = self.program(driver, 2 ** 31 - 1)
        self.program(driver, 2 ** 31 - 1)
        self.assertEqual(first.status, 'canceled')
        self.assertEqual(len(clock.runs), 3)
        clock.stop()


# -----------------------------
# The rig
# -----------------------------

class SimRigTests(unittest.TestCase):
    def test_rig_from_config(self):
        servers = load_script_config('data_taker', 'data_taker_mot_loading')['servers']
        rig = SimRig(servers, channels=ChannelInfo(LAB_CHANNELS))
        self.addCleanup(rig.close)
        self.assertEqual(set(rig.clients), {client_name(s) for s in servers})
        ai = rig.clients['nidaqmx_ni_daq_1']
        self.assertIsInstance(ai, ni_rpc.Client)
        self.assertEqual(ai.get_output_position()['device'], 'PXI1Slot2')     # from configs/devices/nidaqmx
        self.assertEqual(rig.clients['nidaqmx_ni_daq_3'].get_output_position()['device'], 'PXI1Slot6')
        for name in ('flir_camera_bfs_u3_51s5m', 'arducam_camera_ov9281'):
            self.assertIsInstance(rig.clients[name], camera.Client)
        # The recorder's own connections, as it makes them
        recorder = SequenceRecorder(rig.clients)
        sources = recorder._connect()
        self.assertEqual({src.name for src in sources}, {'OPX_OPX', 'nidaqmx_ni_daq_1', 'nidaqmx_ni_daq_2',
                                                         'nidaqmx_ni_daq_3'})
        for src in sources:
            self.assertIsNot(src.client, rig.clients[src.name])
            if src.name == 'OPX_OPX':
                self.assertEqual(src.client.get_job_status()['status'], 'none')
            else:
                self.assertEqual(src.client.get_output_position()['counters'], {})
            src.client._connection.close()

    def test_monitor_through_the_clients(self):
        rig = SimRig(MOT_SERVERS, channels=ChannelInfo(LAB_CHANNELS))
        self.addCleanup(rig.close)
        rig.clients['nidaqmx_ni_daq_3'].write_static(ao={'ao4': 0.28, 'ao5': 0.1})
        ai = rig.clients['nidaqmx_ni_daq_1']
        ai.start_monitor(['ai0', 'ai1'])
        time.sleep(0.1)
        volts = ai.read_monitor()
        self.assertAlmostEqual(volts['ai0'], 0.14, delta=2e-3)
        self.assertAlmostEqual(volts['ai1'], 0.05, delta=2e-3)

    def test_camera(self):
        rig = SimRig(MOT_SERVERS)
        self.addCleanup(rig.close)
        cam = rig.clients['flir_camera_bfs_u3_51s5m']
        info = cam.get_info()
        for key in ('name', 'shape', 'pixel_format', 'exposure_us', 'gain_db', 'fps', 'exposure_settable',
                    'gain_settable'):
            self.assertIn(key, info)
        self.assertEqual(cam.set_exposure(100000), 100000)
        cam.get_frame_bytes(1000)
        start = time.time()
        raw, shape, dtype = cam.get_frame_bytes(1000, fresh=False)
        self.assertAlmostEqual(time.time() - start, 0.1, delta=0.03)       # one exposure per frame
        frame = np.frombuffer(raw, dtype=dtype).reshape(shape)
        self.assertEqual(shape, info['shape'])
        self.assertAlmostEqual(float(frame.mean()), simulation.CAMERA_FORMATS['flir'][2], delta=1)
        self.assertGreater(float(frame.std()), 0)

    def test_refused(self):
        with self.assertRaisesRegex(SimulationError, 'rigol_dp832_supply'):
            SimRig(MOT_SERVERS + [{'type': 'rigol_dp832', 'config': 'supply'}])
        with self.assertRaisesRegex(SimulationError, 'nidaqmx_no_such_card'):
            SimRig([{'type': 'nidaqmx', 'config': 'no_such_card'}])
        # Nothing left registered by the rig that failed half-built
        self.assertFalse([a for a in simulation.InMemoryConnect.SERVERS if a[0] == simulation.SIM_HOST])

    def test_close(self):
        rig = SimRig(MOT_SERVERS)
        client = rig.clients['nidaqmx_ni_daq_1']
        rig.close()
        rig.close()
        self.assertFalse([a for a in simulation.InMemoryConnect.SERVERS if a[0] == simulation.SIM_HOST])
        with self.assertRaises(Exception):
            client.get_output_position()


# -----------------------------
# Preview through DataTaker
# -----------------------------

SCRIPTS = {
    # Step style, as mot_loading.py on SequenceClock: shots until Stop
    'preview_step': '''
        import time
        AI, AO, OPX = 'nidaqmx_ni_daq_1', 'nidaqmx_ni_daq_3', 'OPX_OPX'
        INIT_DICT = {'level': {'Level (V)': 0.5}}
        SHOTS, SEEN = [], {}

        def define_dataset():
            return 'InvisibleData'

        def configure(**kwargs):
            kwargs[AO].write_static(ao={'ao0': 0.0})

        def wait_count(ai, n):
            while ai.read_count('clock') < n:
                time.sleep(0.005)

        def experiment(**kwargs):
            ds, thread, ai, ao, opx = kwargs['dataset'], kwargs['thread'], kwargs[AI], kwargs[AO], kwargs[OPX]
            SEEN.update(preview=ds.preview, save_path=ds.config['save_path'], clients=sorted(kwargs))
            with open(ds.config['save_path'] + '/saved.txt', 'w') as f:
                f.write('a script saving its data')
            while thread.running:
                SHOTS.append(time.time())
                ai.create_timed_counter('PXI1Slot2/ctr1', '/PXI1Slot2/PFI0', name='clock')
                ai.start_counting('clock')
                opx.build_stack()
                clk = opx.create_new_do_elem(do_channel=1, length=500, delay=0, buffer=0)
                with opx.for_('i', 0, 2 ** 31 - 1, 1):
                    opx.set_digital_voltage(element=clk, pulse='ON', do_channel=1, length=500, delay=0,
                                            buffer=0, simulate=False)
                    opx.delay(100000 - 500, [clk])
                job = opx.execute(wait=False)
                wait_count(ai, 1000)                  # t = 0.1 s at 10 kHz
                ao.write_static(ao={'ao0': ds.get_input_parameter('level')})
                wait_count(ai, 3000)
                ao.write_static(ao={'ao0': 0.0})
                wait_count(ai, 4000)
                job.halt()
                ai.close_timed_counter('clock')
                time.sleep(0.4)
    ''',
    # Pattern style, as mot_absorption_imaging.py: two slaves and the master's clock task,
    # the OPX playing exactly enough edges
    'preview_pattern': '''
        import time
        AI, DO, AO, OPX = 'nidaqmx_ni_daq_1', 'nidaqmx_ni_daq_2', 'nidaqmx_ni_daq_3', 'OPX_OPX'
        RATE, N = 1000.0, 300
        SHOTS = []

        def define_dataset():
            return 'InvisibleData'

        def experiment(**kwargs):
            thread, ai, do, ao, opx = kwargs['thread'], kwargs[AI], kwargs[DO], kwargs[AO], kwargs[OPX]
            while thread.running:
                SHOTS.append(time.time())
                ao.build_stack()
                ao.set_ao_voltage('ao0', [0.5] * 100 + [2.7] * 100 + [0.5] * 100, sample_rate=RATE)
                ao_handle = ao.arm(regeneration=False)
                do.build_stack()
                do.set_do_voltage('dio1', [0] * 50 + [1] * 200 + [0] * 50, sample_rate=RATE)
                do_handle = do.arm(regeneration=False)
                ai.arm_clock(length=N, sample_rate=RATE)
                opx.build_stack()
                clk = opx.create_new_do_elem(do_channel=1, length=500, delay=0, buffer=0)
                with opx.for_('i', 0, N + 10, 1):
                    opx.set_digital_voltage(element=clk, pulse='ON', do_channel=1, length=500, delay=0,
                                            buffer=0, simulate=False)
                    opx.delay(1000000 - 500, [clk])
                job = opx.execute(wait=False)
                do.finalize(do_handle, timeout=10.0)
                ao.finalize(ao_handle, timeout=10.0)
                ai.finalize_clock()
                job.wait_until('Done', timeout=5)
                time.sleep(0.3)
    ''',
    'preview_error': '''
        def define_dataset():
            return 'InvisibleData'

        def experiment(**kwargs):
            kwargs['nidaqmx_ni_daq_3'].write_static(ao={'ao0': 1.0})
            raise RuntimeError('boom')
    ''',
    # Never plays a shot
    'preview_idle': '''
        import time

        def define_dataset():
            return 'InvisibleData'

        def experiment(**kwargs):
            while kwargs['thread'].running:
                time.sleep(0.02)
    ''',
}


class _Log:
    """ Records what DataTaker logs """

    def __init__(self):
        self.lines = []

    def _add(self, level, msg_str):
        self.lines.append((level, msg_str))

    def info(self, msg_str):
        self._add('info', msg_str)

    def warn(self, msg_str):
        self._add('warn', msg_str)

    def error(self, msg_str):
        self._add('error', msg_str)

    def text(self, level=None):
        return '\n'.join(m for lv, m in self.lines if level in (None, lv))


class _RealClient:
    """ Stands in for a real client: any use of it is recorded """

    def __init__(self, touched, name):
        self._touched, self._name = touched, name

    def __getattr__(self, attr):
        self._touched.append((self._name, attr))
        raise AssertionError(f'real client {self._name} used: {attr}')


def in_own_process(test):
    """ Runs `test` in a fresh interpreter that leaves without tearing Qt down. In this
    environment a DataTaker window (pylabnet's Window) makes a process crash when Qt or
    pyqtgraph objects are collected late, at exit or by a later garbage collection, also
    without a preview; one test per process keeps that out of the results. """
    @functools.wraps(test)
    def run(self):
        if os.environ.get(OWN_PROCESS):
            return test(self)
        env = dict(os.environ, **{OWN_PROCESS: '1'})
        env['PYTHONPATH'] = os.pathsep.join(p for p in (REPO_ROOT, env.get('PYTHONPATH')) if p)
        done = subprocess.run([sys.executable, '-c', OWN_PROCESS_CODE, self.id()], cwd=REPO_ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        if done.returncode:
            self.fail(f'{self.id()} in its own process (exit code {done.returncode}):\n'
                      + done.stdout.decode(errors='replace')[-5000:])
    return run


def make_taker(test, config, exp_name, init_dict=None):
    """ A DataTaker on `config`, with `exp_name` selected and stand-ins for the real clients;
    returns (taker, log, touched) """
    log = _Log()
    patch = mock.patch.object(take_data, 'load_script_config', lambda **kw: copy.deepcopy(config))
    patch.start()
    test.addCleanup(patch.stop)
    taker = take_data.DataTaker(logger=log, client_tuples={}, config=copy.deepcopy(config), config_name='test')
    touched = []
    taker.clients = {client_name(s): _RealClient(touched, client_name(s)) for s in config['servers']}
    taker.exp_name = exp_name
    taker.init_dict = init_dict or {}
    taker.valid_init_dict = bool(init_dict)
    taker.update_init_form()

    def close():
        taker.gui.auto_close = False    # no server to close
        for window in (taker.sequence_viewer, taker.gui):
            if window is not None:
                window.close()
    test.addCleanup(close)
    return taker, log, touched


def run_preview(taker, timeout=30.0):
    taker.preview()
    deadline = time.time() + timeout
    while taker.preview_state is not None and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    for _ in range(5):
        app.processEvents()
    if taker.preview_state is not None:
        raise AssertionError('preview did not end')


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scripts = tempfile.TemporaryDirectory()
        for name, code in SCRIPTS.items():
            with open(os.path.join(cls.scripts.name, f'{name}.py'), 'w') as f:
                f.write(textwrap.dedent(code))
        sys.path.insert(0, cls.scripts.name)

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.scripts.name)
        cls.scripts.cleanup()

    def setUp(self):
        save = tempfile.TemporaryDirectory()
        self.addCleanup(save.cleanup)
        self.save_path = save.name
        self.config = {'servers': MOT_SERVERS, 'exp_path': self.scripts.name, 'save_path': self.save_path}

    def check_done(self, taker, log, touched):
        """ What every preview leaves: nothing to Run or Save, no real client used """
        self.assertEqual(touched, [])
        self.assertIsNone(taker.dataset)
        self.assertIn('Preview done; press Configure, then Run', log.text('info'))
        self.assertEqual(os.listdir(self.save_path), [])
        self.assertFalse([a for a in simulation.InMemoryConnect.SERVERS if a[0] == simulation.SIM_HOST])
        taker.run()
        self.assertEqual(taker.gui.run.text(), 'Run')
        self.assertIn('Nothing configured', log.text('error'))
        taker.save()
        self.assertIn('Nothing to save', log.text('error'))

    @in_own_process
    def test_step_script_one_shot(self):
        taker, log, touched = make_taker(self, self.config, 'preview_step', {'level': {'Level (V)': 0.5}})
        run_preview(taker)
        script = sys.modules['preview_step']
        self.assertEqual(len(script.SHOTS), 1, log.text())
        self.assertTrue(script.SEEN['preview'])
        # The simulated clients, under the names DataTaker gives the real ones
        self.assertEqual(set(script.SEEN['clients']) - {'dataset', 'gui', 'iter_num', 'status_flag', 'thread'},
                         {client_name(s) for s in MOT_SERVERS})
        # The script saved into a temp folder, deleted with the preview
        self.assertNotEqual(script.SEEN['save_path'], self.save_path)
        self.assertFalse(os.path.exists(script.SEEN['save_path']))
        self.check_done(taker, log, touched)
        # The plan: the write at t = 0.1 s up to 0.3 s, in sequence time
        (label, unit, digital), (x, y) = taker.sequence_viewer.plan['PXI1Slot6/ao0']
        level = x[np.argmax(y)]
        self.assertAlmostEqual(float(level), 0.1, delta=0.03)
        self.assertAlmostEqual(float(y.max()), 0.5)
        self.assertAlmostEqual(float(x[np.flatnonzero(y == 0.5)[-1]]), 0.3, delta=0.03)
        self.assertEqual(taker.sequence_viewer.windowTitle(), 'Sequence - preview')

    @in_own_process
    def test_pattern_script_one_shot(self):
        taker, log, touched = make_taker(self, self.config, 'preview_pattern')
        run_preview(taker)
        self.assertEqual(len(sys.modules['preview_pattern'].SHOTS), 1, log.text())
        self.check_done(taker, log, touched)
        plan = taker.sequence_viewer.plan
        self.assertEqual(set(plan), {'PXI1Slot6/ao0', 'PXI1Slot4/dio1'})
        x, y = plan['PXI1Slot6/ao0'][1]
        np.testing.assert_allclose(x, [0.0, 0.1, 0.1, 0.2, 0.2, 0.3])
        np.testing.assert_allclose(y, [0.5, 0.5, 2.7, 2.7, 0.5, 0.5])
        self.assertTrue(plan['PXI1Slot4/dio1'][0][2])      # digital row

    @in_own_process
    def test_script_error_ends_the_preview(self):
        taker, log, touched = make_taker(self, self.config, 'preview_error')
        run_preview(taker)
        self.assertIn('Preview: preview_error failed: RuntimeError: boom', log.text('error'))
        self.check_done(taker, log, touched)

    @in_own_process
    def test_timeout(self):
        taker, log, touched = make_taker(self, self.config, 'preview_idle')
        with mock.patch.object(take_data, 'PREVIEW_TIMEOUT_S', 0.3):
            run_preview(taker, timeout=5.0)
        self.assertIn('no shot over after 0.3 s', log.text('warn'))
        self.check_done(taker, log, touched)

    @in_own_process
    def test_refused(self):
        # A server the preview cannot simulate
        config = dict(self.config, servers=MOT_SERVERS + [{'type': 'rigol_dp832', 'config': 'supply'}])
        taker, log, touched = make_taker(self, config, 'preview_step')
        taker.preview()
        self.assertIn('Preview not possible', log.text('error'))
        self.assertIn('rigol_dp832_supply', log.text('error'))
        self.assertIsNone(taker.preview_state)
        # While a run is in progress
        taker, log, touched = make_taker(self, self.config, 'preview_step')
        taker.experiment_thread = mock.Mock(isRunning=lambda: True)
        taker.preview()
        self.assertIn('Did not preview: the experiment is still in progress', log.text('warn'))
        self.assertIsNone(taker.preview_state)
        self.assertEqual(touched, [])

    @in_own_process
    def test_stop_button_and_configure_refused(self):
        taker, log, touched = make_taker(self, self.config, 'preview_idle')
        taker.preview()
        self.assertEqual(taker.gui.preview.text(), 'Stop preview')
        self.assertFalse(taker.gui.run.isEnabled())
        taker.configure()
        self.assertIn('Did not configure experiment: the preview is still in progress', log.text('warn'))
        taker.save()
        self.assertIn('A preview saves nothing.', log.text('warn'))
        run_preview(taker, timeout=5.0)    # pressed again: stops it
        self.assertEqual(taker.gui.preview.text(), 'Preview')
        self.assertTrue(taker.gui.run.isEnabled())
        self.check_done(taker, log, touched)


# -----------------------------
# The lab's scripts
# -----------------------------

LAB_SCRIPTS = os.environ.get('ATOMS_CIRCUITS_SCRIPTS',
                             os.path.expanduser(os.path.join('~', 'repos', 'atoms-circuits-scripts')))


@unittest.skipUnless(os.path.isdir(os.path.join(LAB_SCRIPTS, 'experiments', 'mot')),
                     f'atoms-circuits-scripts not found at {LAB_SCRIPTS}')
class LabScriptPreviewTests(unittest.TestCase):
    """ The MOT scripts with their INIT_DICT defaults, through DataTaker, on the servers of
    data_taker_mot_loading.json """

    @classmethod
    def setUpClass(cls):
        cls.paths = [LAB_SCRIPTS, os.path.join(LAB_SCRIPTS, 'experiments')]
        sys.path[:0] = cls.paths

    @classmethod
    def tearDownClass(cls):
        for path in cls.paths:
            sys.path.remove(path)

    def preview(self, exp_name):
        import importlib
        config = load_script_config('data_taker', 'data_taker_mot_loading')
        save = tempfile.TemporaryDirectory()
        self.addCleanup(save.cleanup)
        config['save_path'] = save.name
        taker, log, touched = make_taker(self, config, exp_name, importlib.import_module(exp_name).INIT_DICT)
        run_preview(taker, timeout=120.0)
        self.assertEqual(touched, [])
        self.assertNotIn('Preview:', log.text('error'))
        self.assertIn('Preview done', log.text('info'))
        self.assertEqual(os.listdir(save.name), [])
        return taker.sequence_viewer.plan, log

    @in_own_process
    def test_mot_loading(self):
        plan, log = self.preview('mot.mot_loading')
        # MOT VCO to "MOT on" at t = wait (200 ms), back to "MOT off" after loading (5 s) and the MOT images
        x, y = plan['ao0'][1]
        self.assertAlmostEqual(float(x[np.flatnonzero(y == 0.6)[0]]), 0.2, delta=0.05)
        self.assertGreater(float(x[np.flatnonzero(y == 0.8)[-1]]), 5.2)
        self.assertIn('MOT coil ao4: 0.280 A (setpoint 0.280 A)', log.text('info'))

    @in_own_process
    def test_mot_absorption_imaging(self):
        plan, log = self.preview('mot.mot_absorption_imaging')
        # The pattern of one loop: five shots of loading (MOT AOM TTL on) and release (VCO to imaging)
        x, y = plan['ao0'][1]
        self.assertEqual(sorted(set(y.tolist())), [0.55, 2.7])
        self.assertAlmostEqual(float(x[-1]), 13.75, delta=0.01)
        self.assertEqual(int(np.sum(np.diff(plan['dio1'][1][1]) > 0)), 5)


if __name__ == '__main__':
    unittest.main()
