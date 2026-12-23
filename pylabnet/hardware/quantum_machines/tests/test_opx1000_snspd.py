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

    def test_unknown_label(self):
        self.start()
        with self.assertRaises(RuntimeError):
            self.d.get_count_update("nope")


if __name__ == "__main__":
    unittest.main()
