"""Offline tests for scripts/test_scripts/opx1000_lf_pulse_capture.py.

Uses real DataTaker datasets and pyqtgraph plots (offscreen) and a fake OPX
whose results arrive a little at a time through the driver's real reader.
"""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pylabnet.hardware.quantum_machines.OPX1000 import _CaptureReader  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

# Made at import (test collection), before other test files can make a
# widget-less QCoreApplication: plots need a full QApplication.
APP = QApplication.instance() or QApplication([])

PATH = (Path(__file__).resolve().parents[3] / "scripts" / "test_scripts"
        / "opx1000_lf_pulse_capture.py")
BIN = 4000  # 4 bins per block keeps the fake data readable


class FakeHandle:
    def __init__(self, values):
        self.values, self.visible = np.asarray(values), 0

    def count_so_far(self):
        return self.visible

    def fetch(self, item, flat_struct=False):
        return self.values[item]

    def has_dataloss(self):
        return False


def fake_run():
    """Ten blocks. Block 2: a pulse 1000 ns in (bins dip to -50 around a
    baseline of 10); block 3 follows it. Block 7: two pulses, last block."""
    starts = np.arange(10) * 16100
    starts[6:] += 50000  # a 50 us gap before block 6
    pulse = [10.0, -50.0, 10.0, 10.0]
    return {
        "ts": starts // 4, "block": [2, 3, 7], "counts": [1, 0, 2],
        "tags": [1000, 4000, 9000], "bins": np.array(pulse + [10.0] * 4 + pulse),
    }


class FakeOpx:
    """Releases results in three steps, as a running job would."""

    def __init__(self, stop_thread=None):
        streams = fake_run()
        self.handles = {"capture__" + k: FakeHandle(v) for k, v in streams.items()}
        self.job = Mock()
        self.job.get_status.return_value = "Running"
        self.job.result_handles.get.side_effect = self.handles.get
        self.steps = [dict(ts=4, block=1, counts=1, tags=1, bins=4),
                      dict(ts=8, block=2, counts=2, tags=1, bins=8),
                      dict(ts=10, block=3, counts=3, tags=3, bins=12)]
        self.reader = None
        self.stop_thread = stop_thread
        self.closed = False
        self.capture_kwargs = None

    def build_stack(self):
        pass

    def capture_ai_pulses(self, channel, num_blocks, **kwargs):
        self.capture_kwargs = dict(kwargs, channel=channel, num_blocks=num_blocks)
        spec = {"kind": "capture", "num_blocks": 10, "block_ns": 16000, "bin_ns": BIN,
                "num_bins": 4, "max_tags": 64}
        self.reader = _CaptureReader(self.job, "capture", spec)

    def execute(self, wait=True):
        pass

    def get_capture_update(self, label):
        if self.steps:
            for name, count in self.steps.pop(0).items():
                self.handles["capture__" + name].visible = count
            if not self.steps:
                self.job.get_status.return_value = "Done"
            if self.stop_thread is not None and len(self.steps) == 1:
                self.stop_thread.running = False
        return self.reader.poll()

    def close(self):
        self.closed = True


class PulseCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not isinstance(QApplication.instance(), QApplication):
            raise unittest.SkipTest("plots need a QApplication; run this file on its own")
        cls.app = QApplication.instance()
        spec = importlib.util.spec_from_file_location("opx1000_lf_pulse_capture", PATH)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)
        cls.module.BLOCK_NS = 16000

    def run_script(self, overrides=None, stop_early=False):
        import pyqtgraph as pg
        from pylabnet.scripts.data_center import datasets
        gui = SimpleNamespace(add_graph=pg.PlotWidget, COLOR_LIST=["w", "r", "g"], windows={},
                              graph_layout=Mock(count=Mock(return_value=1)))
        dataset = datasets.Dataset(gui=gui, log=None)
        dataset.log = Mock()
        params = {k: next(iter(v.values())) for k, v in self.module.INIT_DICT.items()}
        params.update({"bin_ns": "64", "update_s": "0.1", **(overrides or {})})
        dataset.get_input_parameter = params.__getitem__
        thread = SimpleNamespace(running=True)
        opx = FakeOpx(stop_thread=thread if stop_early else None)
        kwargs = {"dataset": dataset, "thread": thread, "OPX1000_OPX1000": opx,
                  "status_flag": Mock()}
        self.module.configure(**kwargs)
        # The fake run has 4 ns-cycle stamps but 4000 ns bins; match the script to it.
        original = self.module.Capture

        def capture(bin_ns, polarity):
            return original(BIN, polarity)
        self.module.Capture = capture
        try:
            self.module.experiment(**kwargs)
        finally:
            self.module.Capture = original
        self.app.processEvents()
        return dataset, opx, kwargs

    def saved(self, dataset, name):
        return dataset.children[name].data

    def test_full_run_records_pulses_gaps_and_metadata(self):
        dataset, opx, kwargs = self.run_script()
        kwargs["status_flag"].emit.assert_not_called()
        self.assertEqual(opx.capture_kwargs["num_blocks"], 3750000)  # 60 s / 16 us
        self.assertEqual(opx.capture_kwargs["polarity"], "Below")
        self.assertEqual(self.saved(dataset, "Recorded blocks").shape, (3, 4))
        info = self.saved(dataset, "Recorded block info")
        np.testing.assert_array_equal(info[:, 0], [2, 3, 7])
        np.testing.assert_array_equal(info[:, 1], [32200, 48300, 162700])
        np.testing.assert_array_equal(info[:, 3], [10, 10, 10])  # baselines
        np.testing.assert_array_equal(self.saved(dataset, "Pulse arrival times"),
                                      [33200, 166700, 171700])
        np.testing.assert_array_equal(self.saved(dataset, "Gaps"), [[96500, 50100]])
        waveforms = self.saved(dataset, "Pulse waveforms")
        self.assertEqual(waveforms.shape[0], 2)
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_pulse_capture"]
        self.assertEqual((meta["pulses"], meta["pulse_blocks"], meta["recorded_blocks"]),
                         (3, 2, 3))
        self.assertEqual(meta["timestamp_unit_ns"], 4)
        self.assertAlmostEqual(meta["dead_s"], (9 * 100 + 50000) * 1e-9)
        self.assertFalse(meta["stopped_by_user"])
        self.assertFalse(opx.closed)

    def test_pulse_waveform_is_aligned_on_arrival(self):
        dataset, _, _ = self.run_script()
        capture = dataset.children["Timeline"].capture
        first = capture.pulses[0]
        self.assertEqual(first["arrival_ns"], 33200)
        x = capture.pulse_x_ns()
        # Bin 0 holds the 0..4000 ns bin containing the arrival at 1000 ns.
        self.assertEqual(x[0], BIN / 2)
        np.testing.assert_array_equal(first["waveform"], [0, -60, 0, 0])  # 16 us after
        # The second pulse (4000 ns into the last block) has nothing after its block.
        np.testing.assert_array_equal(capture.pulses[1]["waveform"][:3], [-60, 0, 0])
        self.assertTrue(np.isnan(capture.pulses[1]["waveform"][3]))

    def test_timeline_spikes_zoomed_out_and_waveforms_zoomed_in(self):
        dataset, _, _ = self.run_script()
        capture = dataset.children["Timeline"].capture
        x, y = self.module.timeline_points(capture, 0, 300e-6, detail=False)
        self.assertEqual(np.nanmin(y), -60)
        self.assertEqual(int(np.sum(y == -60)), 2)  # one spike per pulse block
        self.assertTrue(np.isnan(y).any())          # the 50 us gap breaks the line
        self.assertTrue(np.all(np.diff(x) >= 0))
        x, y = self.module.timeline_points(capture, 30e-6, 70e-6, detail=True)
        inside = (x >= 32.2e-6) & (x < 32.2e-6 + 16e-6)
        self.assertIn(-60, y[inside])
        self.assertTrue(np.all(np.diff(x) >= 0))

    def test_plots_draw_without_errors(self):
        dataset, _, _ = self.run_script()
        dataset.update()
        overlay = dataset.children["All pulses overlaid"]
        self.assertEqual(len(overlay._faint), 2)
        edges, rate = self.module.pulse_rate(dataset.children["Timeline"].capture, bin_s=1)
        self.assertEqual(edges.size, rate.size + 1)
        self.assertGreater(rate[0], 3 / 178700e-9 * 0.99)

    def test_zero_filled_rebuilds_the_signal(self):
        dataset, _, _ = self.run_script()
        t, signal = self.module.zero_filled(
            self.saved(dataset, "Recorded block info"), self.saved(dataset, "Recorded blocks"),
            BIN, 0, 180000, self.saved(dataset, "Gaps"))
        self.assertEqual(signal[t.tolist().index(36000)], -60)  # block 2 at 32200, bin 1
        self.assertEqual(signal[t.tolist().index(0)], 0)
        self.assertTrue(np.isnan(signal[t.tolist().index(100000)]))  # inside the gap

    def test_stop_keeps_what_arrived_and_closes(self):
        dataset, opx, _ = self.run_script(stop_early=True)
        self.assertTrue(opx.closed)
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_pulse_capture"]
        self.assertTrue(meta["stopped_by_user"])
        self.assertGreaterEqual(meta["recorded_blocks"], 1)

    def test_bad_settings_are_reported_before_running(self):
        for overrides in ({"polarity": "up"}, {"bin_ns": "12"}, {"record_s": "601"},
                          {"record_s": "0"}, {"threshold_adc": "3000"}, {"update_s": "0"}):
            with self.subTest(overrides=overrides):
                _, opx, kwargs = self.run_script(overrides)
                self.assertIsNone(opx.capture_kwargs)
                kwargs["status_flag"].emit.assert_called_once_with("BAD")


if __name__ == "__main__":
    unittest.main()
