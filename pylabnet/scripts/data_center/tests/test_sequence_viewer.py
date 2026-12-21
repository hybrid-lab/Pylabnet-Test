""" Offline tests of the sequence recorder and viewer on fake clients; no hardware.
Run: QT_QPA_PLATFORM=offscreen python -m unittest pylabnet.scripts.data_center.tests.test_sequence_viewer """

import json
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PyQt5 import QtCore, QtWidgets

from pylabnet.scripts.data_center import sequence_viewer
from pylabnet.scripts.data_center.sequence_viewer import (
    ChannelInfo, SequenceRecorder, SequenceViewer, Shot, stairs)
from pylabnet.scripts.data_center.tests.fake_sequence_clients import (
    FAKE_CHANNELS, FakeNIClient, FakeNIServer, FakeOPXClient, FakeOPXServer, demo_pattern, make_client, ni_record)

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
T0 = 1.7e9


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t


def make_recorder(with_opx=True, more_cards=0):
    """ more_cards: further NI clients after the first, with no pattern and no counter
    unless a test gives them one (recorder.more_cards holds their servers) """
    clock = Clock()
    ni = FakeNIServer(clock=clock)
    clients = {'ni': make_client(FakeNIClient, ni)}
    more = [FakeNIServer(clock=clock) for _ in range(more_cards)]
    clients.update({f'ni{k + 2}': make_client(FakeNIClient, server) for k, server in enumerate(more)})
    if with_opx:
        clients['opx'] = make_client(FakeOPXClient, FakeOPXServer())
    recorder = SequenceRecorder(clients, channels=ChannelInfo(FAKE_CHANNELS))
    recorder._sources = recorder._connect()
    recorder.more_cards = more
    return recorder, ni, clock


def advance(recorder, clock, seconds, step=0.05):
    for _ in range(int(round(seconds / step))):
        clock.t += step
        recorder.poll(slow=True)


class ShotTests(unittest.TestCase):
    def test_rate_fitted_from_pairs(self):
        shot = Shot(0, 'step')
        for k in range(10):
            shot.t_pc.append(T0 + 0.1 * k)
            shot.position.append(1 + int(5000 * 0.1 * k))
        self.assertAlmostEqual(shot.rate_hz(), 5000, delta=1)
        self.assertAlmostEqual(shot.t0(), T0, delta=1e-3)

    def test_regeneration_cursor_wraps(self):
        shot = Shot(0, 'pattern', 1000.0, {'id': 'x', 'n_samples': 2000, 'sample_rate': 1000.0, 'regeneration': True})
        shot.t_pc, shot.position = [T0 + 1], [1000]
        self.assertAlmostEqual(shot.cursor(T0 + 5.5), 1.5, places=6)
        # Ended (finalize): the last position, still within the buffer
        shot.position, shot.active = [4500], False
        self.assertAlmostEqual(shot.cursor(T0 + 99), 0.5, places=6)


class RecorderTests(unittest.TestCase):
    def test_pattern_shot_and_record(self):
        recorder, ni, clock = make_recorder()
        ni.arm(demo_pattern(seconds=1.0))
        advance(recorder, clock, 0.5)
        snap = recorder.snapshot()
        self.assertEqual([s['kind'] for s in snap['shots']], ['pattern'])
        self.assertEqual(len(snap['patterns']), 1)
        self.assertAlmostEqual(recorder._shots[0].t0(), T0, delta=0.01)
        self.assertEqual(snap['opx']['record']['clock_rate_hz'], 1e5)
        self.assertEqual(snap['opx']['status']['status'], 'running')

    def test_step_shots_events_and_monitor(self):
        recorder, ni, clock = make_recorder()
        ni.start_monitor(['ai0'])
        for shot in range(2):
            ni.start_counter()
            advance(recorder, clock, 0.2)
            ni.write('ao4', 1.0 + shot)
            advance(recorder, clock, 0.3)
            ni.stop_counter()
            advance(recorder, clock, 0.1)
        ni.start_counter()
        advance(recorder, clock, 0.1)
        snap = recorder.snapshot()
        # Three shots so far; the recorder keeps only the two it draws
        self.assertEqual([s.index for s in recorder._shots], [1, 2])
        # Only the newest two shots are drawn; each write lands 0.2 s into its shot, and the
        # row starts at t = 0 from the value before the shot (the previous shot's write)
        self.assertEqual([e[0] for e in snap['events']], [1, 1])
        self.assertEqual([e[4] for e in snap['events']], [1.0, 2.0])
        self.assertEqual(snap['events'][0][1], 0.0)
        self.assertAlmostEqual(snap['events'][1][1], 0.2, delta=0.03)
        self.assertEqual([s['index'] for s in snap['shots']], [1, 2])
        indexes = [seg[0] for seg in snap['monitor']['segments']]
        self.assertEqual(indexes, [1, 2])
        t, data = snap['monitor']['segments'][0][1:]
        self.assertAlmostEqual(t[0], 0.0, delta=0.05)
        self.assertAlmostEqual(data[0, -1], 2.0)

    def test_counter_drop_without_disappearing_starts_new_shot(self):
        recorder, ni, clock = make_recorder()
        ni.start_counter()
        advance(recorder, clock, 0.3)
        ni.start_counter()
        advance(recorder, clock, 0.1)
        self.assertEqual(len(recorder._shots), 2)

    def test_cards_without_sequence_do_not_split_shots(self):
        """ Three NI clients as in the MOT configs: the ones with no counter or pattern say
        nothing about the shot the first one plays """
        recorder, ni, clock = make_recorder(more_cards=2)
        ni.start_counter()
        advance(recorder, clock, 0.5)
        ni.arm(demo_pattern(seconds=1.0))
        advance(recorder, clock, 0.5)
        self.assertEqual([(s.index, s.kind) for s in recorder._shots], [(0, 'step'), (1, 'pattern')])
        self.assertEqual(len(recorder._shots[0].position), 20)

    def test_pattern_followed_over_its_counter(self):
        """ mot_absorption_imaging.py counts the edges that clock its pattern (PatternClock):
        both shots start on the same edge, and the pattern is the one drawn. With first=True
        (a preview's plan) the first such sequence is followed, not the one after it. """
        recorder, ni, clock = make_recorder()
        for _ in range(2):
            ni.arm(demo_pattern(seconds=0.5))
            ni.start_counter()
            advance(recorder, clock, 0.4)
            ni.stop_counter()
            advance(recorder, clock, 0.4)
        self.assertEqual(sorted(s.kind for s in recorder._shots), ['pattern', 'pattern', 'step', 'step'])
        patterns = [s.index for s in recorder._shots if s.kind == 'pattern']
        last = recorder.snapshot()['shots'][-1]
        self.assertEqual((last['kind'], last['index']), ('pattern', max(patterns)))
        first = recorder.snapshot(first=True)['shots'][-1]
        self.assertEqual((first['kind'], first['index']), ('pattern', min(patterns)))

    def test_pairs_before_the_first_edge(self):
        """ A counter armed long before its clock starts (the OPX compiles first) reads 0:
        those polls do not place t = 0 """
        recorder, ni, clock = make_recorder()
        ni.start_counter()
        counter_start = ni.counter_t0
        advance(recorder, clock, 3.0)
        ni.counter_t0 = None
        shot = recorder._shots[0]
        shot.t_pc += [clock.t + 0.05 * k for k in range(1, 4)]
        shot.position += [0, 0, 0]
        self.assertAlmostEqual(shot.t0(), counter_start, delta=1e-3)

    def test_unknown_samples_generated(self):
        """ The driver reports samples_generated None when its DAQmx read fails: that poll
        says nothing, the shot goes on """
        recorder, ni, clock = make_recorder()
        ni.arm(demo_pattern(seconds=1.0))
        advance(recorder, clock, 0.2)
        client = recorder._sources[0].client
        read = client.get_output_position

        def failed_read():
            pos = read()
            pos['pattern'].update(samples_generated=None, running=False)
            return pos
        client.get_output_position = failed_read
        advance(recorder, clock, 0.1)
        del client.get_output_position
        advance(recorder, clock, 0.2)
        self.assertEqual(len(recorder._shots), 1)
        self.assertTrue(recorder._shots[0].active)
        self.assertNotIn(None, recorder._shots[0].position)

    def test_events_merged_by_time(self):
        """ The second card's write is older than the first card's but is polled after it """
        recorder, ni, clock = make_recorder(more_cards=1)
        other = recorder.more_cards[0]
        ni.start_counter()
        advance(recorder, clock, 0.2)
        other.write('dio1', 1, device='PXI1Slot4')
        clock.t += 0.01
        ni.write('ao4', 0.5)
        advance(recorder, clock, 0.1)
        self.assertEqual([e['channel'] for e in recorder._events], ['dio1', 'ao4'])
        self.assertEqual([e[3] for e in recorder.snapshot()['events']], ['dio1', 'ao4'])

    def test_monitor_memory_bounded(self):
        """ Full rate for the last MONITOR_RECENT_S, the whole run averaged; save writes both """
        recorder, ni, clock = make_recorder()
        with mock.patch.object(sequence_viewer, 'MONITOR_RECENT_S', 1.0):
            ni.write('ao4', 0.5)
            clock.t += 0.01
            ni.start_monitor(['ai0', 'ai1'])
            ni.start_counter()
            advance(recorder, clock, 3.0, step=0.1)
        recent = recorder._monitor.recent.view()
        self.assertEqual(recent.shape[1], 1000)
        self.assertAlmostEqual(recent[0, -1] - recent[0, 0], 0.999, places=6)
        averaged = recorder._monitor.averaged.view()
        self.assertIn(averaged.shape[1], (29, 30))      # 3 s of means at 1 kHz, give or take one
        np.testing.assert_allclose(averaged[1], 0.5)
        # The shot started before the full-rate history: its start comes from the averages
        _, t, data = recorder.snapshot()['monitor']['segments'][-1]
        self.assertLess(t[0], 0.1)
        self.assertTrue(np.all(np.diff(t) > 0))
        with tempfile.TemporaryDirectory() as folder:
            with np.load(os.path.join(recorder.save(folder), 'monitor.npz')) as z:
                self.assertEqual(z['data'].shape, (2, 1000))
                np.testing.assert_array_equal(z['averaged_data'], averaged[1:])
                np.testing.assert_array_equal(z['averaged_t_pc'], averaged[0])
                self.assertEqual(float(z['averaged_rate_hz']), 10.0)

    def test_free_running_without_clock(self):
        """ No sequence clock and no pattern (mot_coils.py): time runs from the start of Run """
        recorder, ni, clock = make_recorder()
        with mock.patch.object(sequence_viewer, 'time', SimpleNamespace(time=clock)):
            recorder._clear()           # as start() does at Run
            ni.start_monitor(['ai0'])
            advance(recorder, clock, 0.2)
            ni.write('ao4', 0.3)
            advance(recorder, clock, 0.3)
            snap = recorder.snapshot()
        self.assertEqual([s['kind'] for s in snap['shots']], ['free'])
        self.assertAlmostEqual(snap['cursor'], 0.5, delta=1e-5)
        self.assertEqual(len(snap['events']), 1)
        self.assertAlmostEqual(snap['events'][0][1], 0.2, delta=1e-5)
        viewer = SequenceViewer(recorder)
        traces, _ = viewer._traces(snap)
        viewer.close()
        self.assertAlmostEqual(float(traces['ao4']['now'][1].max()), 3.0)
        self.assertAlmostEqual(float(traces['ao4']['monitor'][1].max()), 3.0)

    def test_fitted_rate_without_opx_record(self):
        recorder, ni, clock = make_recorder(with_opx=False)
        ni.start_counter()
        advance(recorder, clock, 0.5)
        self.assertAlmostEqual(recorder._shots[0].rate_hz(), 1e5, delta=1e3)

    def test_failing_client_is_skipped(self):
        recorder, ni, clock = make_recorder()
        warnings = []
        recorder.log.warn = warnings.append

        def broken():
            raise ConnectionError('gone')
        recorder._sources[0].client.get_output_position = broken
        ni.arm(demo_pattern(seconds=1.0))
        advance(recorder, clock, 0.5)
        self.assertEqual(len([w for w in warnings if 'get_output_position' in w]), 1)
        self.assertIn('get_output_position', recorder._sources[0].dropped)
        self.assertEqual(len(recorder.snapshot()['patterns']), 1)    # other methods still work

    def test_own_connections(self):
        recorder, ni, clock = make_recorder()
        self.assertTrue(all(src.client is not c for src, c in zip(recorder._sources, recorder.clients.values())))

    def test_save_layout(self):
        recorder, ni, clock = make_recorder()
        record = demo_pattern(seconds=0.5)
        ni.arm(record)
        ni.start_monitor(['ai0', 'ai1'])
        ni.write('ao4', 0.5)
        advance(recorder, clock, 0.3)
        ni.arm(record)            # same pattern again: still one file
        advance(recorder, clock, 0.3)
        with tempfile.TemporaryDirectory() as folder:
            path = recorder.save(folder)
            self.assertEqual(path, os.path.join(folder, 'sequence'))
            files = sorted(os.listdir(path))
            self.assertEqual(files, sorted([f'record_{record["id"]}.npz', 'record_opxclock0001.npz',
                                            'events.json', 'monitor.npz']))
            with np.load(os.path.join(path, f'record_{record["id"]}.npz')) as z:
                np.testing.assert_array_equal(z['ao0_index'], record['channels']['ao0']['index'])
                np.testing.assert_array_equal(z['dio1_value'], record['channels']['dio1']['value'])
                meta = json.loads(str(z['meta']))
                self.assertEqual(meta['device'], 'PXI1Slot6')
                self.assertNotIn('channels', meta)
            with open(os.path.join(path, 'events.json')) as f:
                self.assertEqual(json.load(f)[0]['channel'], 'ao4')
            with np.load(os.path.join(path, 'monitor.npz')) as z:
                self.assertEqual(z['data'].shape[0], 2)
                self.assertEqual(z['data'].shape[1], len(z['t_pc']))
                self.assertEqual(list(z['channels']), ['ai0', 'ai1'])
                self.assertEqual(float(z['rate_hz']), 1000.0)
                self.assertEqual(z['averaged_data'].shape[0], 2)
                self.assertEqual(float(z['averaged_rate_hz']), sequence_viewer.MONITOR_AVERAGED_HZ)

    def test_save_nothing_recorded(self):
        recorder, ni, clock = make_recorder()
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(recorder.save(folder))
            self.assertEqual(os.listdir(folder), [])

    def test_thread_start_stop(self):
        ni = FakeNIServer()
        recorder = SequenceRecorder({'ni': make_client(FakeNIClient, ni)})
        ni.start_counter()
        recorder.start()
        time.sleep(0.4)
        recorder.stop()
        self.assertFalse(recorder.isRunning())
        self.assertTrue(recorder._shots)
        self.assertIsNotNone(recorder.snapshot()['cursor'])

    def test_unsupported_clients(self):
        self.assertFalse(SequenceRecorder({'other': object()}).supported)


class ChannelInfoTests(unittest.TestCase):
    def test_labels_scales_and_pairs(self):
        info = ChannelInfo(FAKE_CHANNELS)
        self.assertEqual(info.label(info.key('PXI1Slot6', 'ao0')), 'MOT VCO')
        self.assertEqual(info.label(info.key('PXI1Slot4', 'dio1')), 'REPUMP')
        self.assertEqual(info.label(info.key('PXI1Slot6', 'ao9')), 'PXI1Slot6/ao9')
        self.assertEqual(info.monitor_key('ai1'), 'ao5')
        self.assertEqual(info.scale('PXI1Slot6', 'ao4'), (10.0, 'A'))
        self.assertIsNone(info.scale('PXI1Slot2', 'ao4'))      # line names repeat across cards
        self.assertEqual(info.monitor_scale('ai1'), (10.0, 'A'))

    def test_without_module(self):
        info = ChannelInfo()
        self.assertEqual(info.label(info.key('PXI1Slot6', 'ao0')), 'PXI1Slot6/ao0')
        self.assertEqual(info.monitor_key('ai0'), 'ai0')

    def test_from_config_imports_and_survives_bad_module(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with open(os.path.join(folder.name, 'fake_channels_for_test.py'), 'w') as f:
            f.write("MOT_VCO_AO = 'ao0'\n")
        sys.path.insert(0, folder.name)
        self.addCleanup(sys.path.remove, folder.name)
        self.addCleanup(sys.modules.pop, 'fake_channels_for_test', None)
        config = {'sequence_viewer': {'channels_module': 'fake_channels_for_test'}}
        self.assertEqual(ChannelInfo.from_config(config).label('ao0'), 'MOT VCO')
        bad = {'sequence_viewer': {'channels_module': 'no_such_module_xyz'}}
        self.assertEqual(ChannelInfo.from_config(bad).label('ao0'), 'ao0')
        self.assertEqual(ChannelInfo.from_config(None).label('ao0'), 'ao0')


class ViewerTests(unittest.TestCase):
    def test_stairs(self):
        x, y = stairs([0, 5, 9], [1, 2, 3], 12)
        np.testing.assert_array_equal(x, [0, 5, 5, 9, 9, 12])
        np.testing.assert_array_equal(y, [1, 1, 2, 2, 3, 3])

    def test_step_mode_rows(self):
        recorder, ni, clock = make_recorder()
        ni.start_monitor(['ai0'])
        ni.start_counter()
        advance(recorder, clock, 0.1)
        ni.write('ao4', 0.5)
        ni.write('dio1', 1)
        advance(recorder, clock, 0.3)
        viewer = SequenceViewer(recorder)
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        # Coil row: setpoint in amps (0.5 V x 10 A/V) with the measured current in the same row
        _, y = viewer.curves[('ao4', 'now')].getData()
        self.assertAlmostEqual(float(y.max()), 5.0)
        _, measured = viewer.curves[('ao4', 'monitor')].getData()
        self.assertAlmostEqual(float(measured.max()), 5.0)
        self.assertEqual(viewer.plots['ao4'].getAxis('left').labelText, 'MOT COIL 1')
        self.assertEqual(viewer.opx_text.toPlainText(), 'clock 100 kHz - running')
        # Next shot: the finished one stays as the faint preview
        ni.stop_counter()
        advance(recorder, clock, 0.1)
        ni.start_counter()
        advance(recorder, clock, 0.2)
        viewer.update_view()
        self.assertGreater(len(viewer.curves[('ao4', 'prev')].getData()[0]), 0)
        self.assertIsNone(viewer.curves[('ao4', 'now')].getData()[0])
        viewer.close()

    def test_channels_menu_lists_every_line_and_hides_rows(self):
        info = ChannelInfo(FAKE_CHANNELS)
        # Every line of the module, analog before digital; the monitors ride on their coil rows
        self.assertEqual([k for k, _ in info.listed()],
                         sorted(['ao0', 'ao4', 'ao5'], key=info.label) + ['dio1'])
        recorder, ni, clock = make_recorder()
        ni.start_counter()
        advance(recorder, clock, 0.1)
        ni.write('ao4', 0.5)
        ni.write('dio1', 1)
        advance(recorder, clock, 0.3)
        viewer = SequenceViewer(recorder)
        self.assertEqual(set(viewer.channel_actions), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        viewer.channel_actions['dio1'].setChecked(False)
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'OPX'})
        viewer.set_all_channels(False)
        viewer.update_view()
        self.assertEqual(set(viewer.plots), set())
        viewer.set_all_channels(True)
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        viewer.close()

    def test_line_switched_on_in_the_shot_starts_from_its_old_value(self):
        # AOMs off before the sequence clock starts, on 0.2 s into the shot, off at its end:
        # the row shows low, the rising edge, and the falling edge
        recorder, ni, clock = make_recorder()
        ni.write('dio1', 0)
        advance(recorder, clock, 0.2)
        ni.start_counter()
        advance(recorder, clock, 0.2)
        ni.write('dio1', 1)
        advance(recorder, clock, 1.0)
        ni.write('dio1', 0)
        advance(recorder, clock, 0.1)
        viewer = SequenceViewer(recorder)
        viewer.update_view()
        x, y = viewer.curves[('dio1', 'now')].getData()
        self.assertAlmostEqual(float(x[0]), 0.0, delta=0.03)
        self.assertEqual(float(y[0]), 0.0)
        self.assertEqual(float(y.max()), 1.0)
        self.assertEqual(float(y[-1]), 0.0)
        viewer.close()

    def test_large_pattern_is_responsive(self):
        recorder, ni, clock = make_recorder()
        n = 1_000_000
        idx = np.arange(0, n, 2)
        ni.arm(ni_record({f'ao{i}': (idx, np.random.rand(len(idx))) for i in range(6)}, n))
        advance(recorder, clock, 0.2)
        viewer = SequenceViewer(recorder)
        start = time.time()
        viewer.update_view()
        first = time.time() - start
        start = time.time()
        for _ in range(5):
            viewer.update_view()
            app.processEvents()
        again = (time.time() - start) / 5
        self.assertEqual(len(viewer.plots), 6 + 1 + 1)    # six channels, the empty dio1 row and the OPX row
        self.assertLess(again, 0.5, f'redraw took {again:.2f} s (first {first:.2f} s)')
        viewer.close()


class PlanTests(unittest.TestCase):
    """ The planned layer: a preview's shot drawn dashed under the runs that follow """

    def preview_and_run(self):
        """ A preview writing ao4 and dio1, kept as the plan; the window then follows a run
        that writes only ao0 """
        preview, ni, clock = make_recorder()
        ni.start_counter()
        advance(preview, clock, 0.1)
        ni.write('ao4', 0.5)
        ni.write('dio1', 1)
        advance(preview, clock, 0.3)
        ni.stop_counter()
        advance(preview, clock, 0.1)
        viewer = SequenceViewer(preview)
        self.addCleanup(viewer.close)
        viewer.update_view()
        self.assertFalse(viewer.show_plan.isEnabled())
        viewer.keep_plan()
        run, ni, clock = make_recorder()
        ni.start_counter()
        advance(run, clock, 0.2)
        ni.write('ao0', 0.7)
        advance(run, clock, 0.1)
        viewer.set_recorder(run)
        viewer.update_view()
        return viewer

    def test_plan_stays_after_rebinding(self):
        viewer = self.preview_and_run()
        self.assertTrue(viewer.show_plan.isEnabled())
        # Rows of the run, and of channels only the plan has
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        x, y = viewer.curves[('ao4', 'plan')].getData()
        self.assertAlmostEqual(float(x[0]), 0.1, delta=0.03)
        self.assertAlmostEqual(float(y.max()), 5.0)     # in amps, as the preview drew it
        self.assertEqual(viewer.plots['ao4'].getAxis('left').labelText, 'MOT COIL 1')
        self.assertIsNone(viewer.curves[('ao4', 'now')].getData()[0])
        self.assertAlmostEqual(float(viewer.curves[('ao0', 'now')].getData()[1].max()), 0.7)
        self.assertEqual(viewer.curves[('ao4', 'plan')].opts['pen'].style(), QtCore.Qt.DashLine)
        # Labelled: the top row has a legend saying which is which
        legends = [plot.legend for plot in viewer.plots.values() if plot.legend is not None]
        self.assertEqual(len(legends), 1)
        self.assertEqual([label.text for _, label in legends[0].items], ['run', 'preview (plan)'])
        # A window opened later (DataTaker after the old one was closed) gets it too
        again = SequenceViewer(viewer.recorder, plan=viewer.plan)
        self.addCleanup(again.close)
        again.update_view()
        self.assertIn(('dio1', 'plan'), again.curves)

    def test_show_preview_toggle_and_clear(self):
        viewer = self.preview_and_run()
        viewer.show_plan.setChecked(False)
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        self.assertIsNone(viewer.plots['ao0'].legend)      # no plan shown, nothing to tell apart
        viewer.show_plan.setChecked(True)
        viewer.update_view()
        self.assertIn('ao4', viewer.plots)
        viewer.clear_plan()
        viewer.update_view()
        self.assertEqual(set(viewer.plots), {'ao0', 'ao4', 'ao5', 'dio1', 'OPX'})
        self.assertFalse(viewer.show_plan.isEnabled())


class DataTakerHookTests(unittest.TestCase):
    """ The DataTaker methods that wire the recorder in, on a stand-in for the DataTaker """

    def make_taker(self, ni):
        from types import SimpleNamespace
        from pylabnet.scripts.data_center.take_data import DataTaker
        taker = SimpleNamespace(
            clients={'ni': make_client(FakeNIClient, ni)}, config={}, log=SimpleNamespace(error=print),
            dataset=SimpleNamespace(), sequence_recorder=None, sequence_viewer=None, preview_state=None)
        for name in ('create_sequence_recorder', 'start_sequence_recorder', 'save_sequence', 'sequence_viewer_wanted'):
            setattr(taker, name, getattr(DataTaker, name).__get__(taker))
        return taker

    def test_configure_run_stop_save(self):
        ni = FakeNIServer()
        taker = self.make_taker(ni)
        taker.create_sequence_recorder()
        self.assertIs(taker.dataset.sequence_recorder, taker.sequence_recorder)
        ni.arm(demo_pattern(seconds=1.0))
        taker.start_sequence_recorder()
        time.sleep(0.4)
        self.assertTrue(taker.sequence_viewer.isVisible())
        taker.sequence_recorder.stop()
        with tempfile.TemporaryDirectory() as folder:
            taker.save_sequence('run', folder, 'abc')
            found = [r for r, d, f in os.walk(folder) if os.path.basename(r) == 'sequence']
            self.assertEqual(len(found), 1)
            self.assertIn('abc', found[0])
        taker.sequence_viewer.close()

    def test_script_setting_turns_the_viewer_off(self):
        """ A script with sequence_viewer = 0 in its INIT_DICT gets no recording, no window
        and no saved sequence; = 1 gets them back on the next Run """
        taker = self.make_taker(FakeNIServer())
        taker.log = SimpleNamespace(error=print, info=lambda *a: None)
        inputs = {'sequence_viewer': {'Sequence viewer (1/0)': 0.0}}
        taker.dataset._input_dict = inputs
        taker.dataset.get_input_parameter = lambda k: list(inputs[k].values())[0]
        taker.create_sequence_recorder()
        taker.start_sequence_recorder()
        self.assertIsNone(taker.sequence_viewer)
        self.assertFalse(taker.sequence_recorder.isRunning())
        self.assertIsNone(taker.dataset.sequence_recorder)
        with tempfile.TemporaryDirectory() as folder:
            taker.save_sequence('run', folder, 'abc')
            self.assertEqual(os.listdir(folder), [])
        inputs['sequence_viewer'] = {'Sequence viewer (1/0)': 1.0}
        taker.start_sequence_recorder()
        self.assertTrue(taker.sequence_viewer.isVisible())
        self.assertIs(taker.dataset.sequence_recorder, taker.sequence_recorder)
        taker.sequence_recorder.stop()
        taker.sequence_viewer.close()

    def test_script_flag_turns_the_viewer_off_for_good(self):
        """ A script with SEQUENCE_VIEWER = False never gets the viewer, with no row needed """
        taker = self.make_taker(FakeNIServer())
        taker.log = SimpleNamespace(error=print, info=lambda *a: None)
        taker.module = SimpleNamespace(SEQUENCE_VIEWER=False)
        taker.create_sequence_recorder()
        taker.start_sequence_recorder()
        self.assertIsNone(taker.sequence_viewer)
        self.assertIsNone(taker.dataset.sequence_recorder)

    def test_reconfigure_rebinds_open_viewer(self):
        """ Configure again while the window is open: the next Run shows the new recorder """
        taker = self.make_taker(FakeNIServer())
        taker.create_sequence_recorder()
        taker.start_sequence_recorder()
        viewer, old = taker.sequence_viewer, taker.sequence_recorder
        taker.create_sequence_recorder()
        self.assertIsNot(taker.sequence_recorder, old)
        taker.start_sequence_recorder()
        self.assertIs(taker.sequence_viewer, viewer)
        self.assertIs(viewer.recorder, taker.sequence_recorder)
        viewer.update_view()
        taker.sequence_recorder.stop()
        viewer.close()

    def test_no_supporting_client_opens_no_window(self):
        taker = self.make_taker(FakeNIServer())
        taker.clients = {'other': object()}
        taker.create_sequence_recorder()
        taker.start_sequence_recorder()
        self.assertIsNone(taker.sequence_viewer)


if __name__ == '__main__':
    unittest.main()
