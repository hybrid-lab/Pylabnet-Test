"""Offline tests of SNSPD counting (use case 3): count_ai_pulses on the SNSPD slot and
get_count_update reading counts per window while the job runs. The job and its result
streams are fakes that grow between polls; nothing is contacted."""

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from pylabnet.hardware.quantum_machines import OPX1000  # noqa: E402
from pylabnet.hardware.quantum_machines import OPX1000Config as cfg  # noqa: E402


class GrowingHandle:
    """A result stream whose values arrive in steps (see FakeJob.advance)."""

    def __init__(self):
        self.values, self.visible = [], 0

    def count_so_far(self):
        return self.visible

    def fetch(self, item, flat_struct=True):
        return np.array(self.values[:self.visible][item])


class FakeJob:
    id = "count-job"

    def __init__(self, label):
        self.status = "Running"
        self.handles = {label: GrowingHandle(), label + "__starts": GrowingHandle()}
        self.result_handles = MagicMock()
        self.result_handles.get.side_effect = self.handles.get
        self.label = label

    def get_status(self):
        return self.status

    def add(self, counts, starts_cycles):
        self.handles[self.label].values += list(counts)
        self.handles[self.label + "__starts"].values += list(starts_cycles)

    def advance(self, n):
        for handle in self.handles.values():
            handle.visible = min(handle.visible + n, len(handle.values))


WINDOW_NS = 1000000  # 1 ms


class CountTests(unittest.TestCase):
    def setUp(self):
        self.d = OPX1000.Driver("opx")
        self.d.build_stack()
        self.job = FakeJob("photons")
        self.d.qmm = MagicMock()
        self.d.qmm.open_qm.return_value.execute.return_value = self.job

    def start(self, n=6, max_tags=100):
        el = self.d.count_ai_pulses(1, n, window_ns=WINDOW_NS, threshold_adc=-80, max_tags=max_tags,
                                    label="photons")
        self.d.execute(wait=False)
        return el

    def test_defaults_to_the_snspd_slot(self):
        el = self.start()
        self.assertEqual(self.d.config["elements"][el]["outputs"]["out1"], ("con1", cfg.SNSPD_SLOT, 1))
        self.assertEqual(self.d.module_usage().keys(), {("con1", cfg.SNSPD_SLOT)})

    def test_long_runs_are_allowed(self):
        self.d.count_ai_pulses(1, 2**31 - 1, window_ns=WINDOW_NS, threshold_adc=-80, label="long")
        with self.assertRaises(ValueError):
            self.d.count_ai_pulses(1, 2**31, window_ns=WINDOW_NS, threshold_adc=-80, label="too_long")

    def tagging(self, **kwargs):
        return self.d.config["elements"][self.d.count_ai_pulses(1, 2, **kwargs)]["timeTaggingParameters"]

    def test_threshold_must_be_given(self):
        for call in (self.d.count_ai_pulses, self.d.capture_ai_pulses):
            with self.assertRaisesRegex(ValueError, "get_ai_voltage"):
                call(1, 2)
        self.assertEqual(self.d.config["elements"], {})

    def test_slope_condition_follows_the_polarity(self):
        off = self.tagging(threshold_adc=-80, label="a")
        self.assertEqual((off["derivativeThreshold"], off["derivativePolarity"]), (-2048, "Above"))
        down = self.tagging(threshold_adc=-80, min_slope_adc=25, label="b")
        self.assertEqual((down["derivativeThreshold"], down["derivativePolarity"]), (-25, "Below"))
        up = self.tagging(threshold_adc=80, polarity="Above", min_slope_adc=25, label="c")
        self.assertEqual((up["derivativeThreshold"], up["derivativePolarity"]), (25, "Above"))
        for bad in (0, -25, 2048):
            with self.assertRaises(ValueError):
                self.tagging(threshold_adc=-80, min_slope_adc=bad, label="d")

    @unittest.skipUnless(importlib.util.find_spec("qm"), "qm-qua is not installed")
    def test_mode_selects_the_tagging_function(self):
        from qm import qua
        for kwargs, used, unused in (({}, "high_res", "analog"), ({"mode": "analog"}, "analog", "high_res")):
            with self.subTest(kwargs=kwargs), \
                    patch.object(qua.time_tagging, used, wraps=getattr(qua.time_tagging, used)) as want, \
                    patch.object(qua.time_tagging, unused, wraps=getattr(qua.time_tagging, unused)) as other:
                self.d.build_stack()
                self.d.count_ai_pulses(1, 2, threshold_adc=-80, **kwargs)
                self.d.build_program()
                self.assertEqual((want.call_count, other.call_count), (1, 0))
        with self.assertRaises(ValueError):
            self.d.count_ai_pulses(1, 2, threshold_adc=-80, mode="digital", label="x")

    def test_streaming_while_running(self):
        self.start()
        step = WINDOW_NS // 4 + 50  # 200 ns of dead time between windows
        self.job.add([3, 5, 2, 0, 4, 6], [1000 + k * step for k in range(6)])
        self.job.advance(2)
        first = self.d.get_count_update("photons")
        self.assertEqual(first["counts"], [3, 5])
        self.assertEqual(first["window_start_ns"], [0, step * 4])
        self.assertEqual(first["dead_ns"], 200)
        self.assertEqual(first["count_rate_hz"], 8 / 2e-3)
        self.assertFalse(first["finished"])
        self.job.advance(3)
        second = self.d.get_count_update("photons")
        self.assertEqual(second["counts"], [2, 0, 4])
        self.assertEqual(second["window_start_ns"], [2 * step * 4, 3 * step * 4, 4 * step * 4])
        self.assertEqual(second["dead_ns"], 4 * 200)  # the gap across the two polls is counted too
        self.assertEqual((second["windows_read"], second["total_counts"]), (5, 14))
        self.job.status = "Done"
        self.job.advance(1)
        last = self.d.get_count_update("photons")
        self.assertTrue(last["finished"])
        self.assertEqual(last["total_counts"], 20)
        self.assertAlmostEqual(last["count_rate_hz"], 20 / 6e-3)
        self.assertEqual(self.d.get_count_update("photons")["counts"], [])

    def test_saturated_window_voids_the_rate(self):
        self.start(n=2, max_tags=4)
        self.job.add([4, 1], [0, WINDOW_NS // 4 + 50])
        self.job.advance(2)
        update = self.d.get_count_update("photons")
        self.assertEqual(update["saturated"], [True, False])
        self.assertIsNone(update["count_rate_hz"])

    def start_timed(self, **kwargs):
        self.d.count_ai_pulses(1, 3, window_ns=4000000, threshold_adc=-80, save_times=True,
                               max_tags=2, label="photons", **kwargs)
        self.d.execute(wait=False)
        tags = self.job.handles["photons__tags"] = GrowingHandle()
        self.job.add([2, 0, 3], [1000, 1001100, 2001200])  # window 2: 3 counts, 2 saved
        return tags

    def test_arrival_times_stream_with_their_windows(self):
        tags = self.start_timed()
        tags.values = [500, 2**31 + 7 - 2**32, 40, 90]  # the second one wrapped
        for handle in list(self.job.handles.values())[:2]:
            handle.visible = 3
        tags.visible = 1  # window 0's second time has not arrived: hold the window back
        self.assertEqual(self.d.get_count_update("photons")["counts"], [])
        tags.visible = 3
        first = self.d.get_count_update("photons")
        self.assertEqual(first["counts"], [2, 0])
        self.assertEqual(first["arrival_ps"], [500, 2**31 + 7])
        self.assertEqual(first["arrival_window"], [0, 0])
        tags.visible, self.job.status = 4, "Done"
        last = self.d.get_count_update("photons")
        self.assertEqual((last["counts"], last["arrival_ps"], last["arrival_window"]), ([3], [40, 90], [2, 2]))
        start_ps = (2001200 - 1000) * 4 * 1000
        self.assertEqual(last["arrival_run_ps"], [start_ps + 40, start_ps + 90])
        self.assertTrue(last["finished"])

    def test_arrival_times_in_analog_mode_are_in_ps(self):
        tags = self.start_timed(mode="analog")
        tags.values, tags.visible = [3, 5, 7, 9], 4
        self.job.advance(3)
        self.assertEqual(self.d.get_count_update("photons")["arrival_ps"], [1500, 2500, 3500, 4500])

    def test_summary_checks_the_arrival_times(self):
        spec = {"num_windows": 2, "window_ns": 1000, "max_tags": 9, "mode": "high_res", "save_times": True}
        counts, starts = np.array([1, 1]), np.array([10, 310])
        result = OPX1000._count_summary(counts, starts, spec, np.array([5, 6]))
        self.assertEqual(result["arrival_run_ps"], [5, 1200006])
        self.assertEqual(OPX1000._count_summary(counts * 0, starts, spec, counts[:0])["arrival_ps"], [])
        with self.assertRaisesRegex(RuntimeError, "arrival"):
            OPX1000._count_summary(counts, starts, spec, np.array([5]))

    def test_photons_without_a_time_are_left_out(self):
        tags = self.start_timed()
        tags.values, tags.visible = [500, -1, 40, 90], 4  # -1: counted, time never written
        self.job.advance(3)
        update = self.d.get_count_update("photons")
        self.assertEqual((update["counts"], update["arrivals_without_time"]), ([2, 0, 3], 1))
        self.assertEqual((update["arrival_ps"], update["arrival_window"]), ([500, 40, 90], [0, 2, 2]))

    def test_no_arrival_times_unless_asked(self):
        self.start()
        self.assertNotIn("arrival_ps", self.d.get_count_update("photons"))
        with self.assertRaisesRegex(ValueError, "4 ms"):
            self.d.build_stack()
            self.d.count_ai_pulses(1, 2, window_ns=5000000, threshold_adc=-80, save_times=True)

    def test_input_gain(self):
        gain = lambda d: d.config["controllers"]["con1"]["fems"][cfg.SNSPD_SLOT]["analog_inputs"][1]["gain_db"]
        self.d.count_ai_pulses(1, 2, threshold_adc=-80, label="a")
        self.assertEqual((gain(self.d), self.d._result_specs["a"]["gain_db"]), (0, 0))
        self.d.build_stack()
        self.d.get_ai_voltage(1, fem_slot=cfg.SNSPD_SLOT, gain_db=20, label="trace")
        self.d.count_ai_pulses(1, 2, threshold_adc=-80, label="a")  # None keeps the 20 dB
        self.d.capture_ai_pulses(1, 2, threshold_adc=-80, gain_db=20, label="b")
        self.assertEqual(gain(self.d), 20)
        self.assertEqual({s["gain_db"] for s in self.d._result_specs.values()}, {20})
        with self.assertRaisesRegex(ValueError, "already used at 20 dB"):
            self.d.count_ai_pulses(1, 2, threshold_adc=-80, gain_db=10, label="c")
        self.d.count_ai_pulses(2, 2, threshold_adc=-80, gain_db=10, label="d")  # other input
        self.d.build_stack()
        self.assertEqual(gain(self.d), 0)  # the next run starts from the config again
        for bad in (-4, 30, 1.5):
            with self.assertRaises(ValueError):
                self.d.count_ai_pulses(1, 2, threshold_adc=-80, gain_db=bad, label="e")

    @unittest.skipUnless(importlib.util.find_spec("qm"), "qm-qua is not installed")
    def test_program_with_arrival_times_builds(self):
        self.d.count_ai_pulses(1, 2, threshold_adc=-80, gain_db=20, save_times=True, label="a")
        self.d.build_program()
        self.assertIn("a__tags", self.d._qua_streams)

    def test_unknown_label(self):
        self.start()
        with self.assertRaises(RuntimeError):
            self.d.get_count_update("nope")


if __name__ == "__main__":
    unittest.main()
