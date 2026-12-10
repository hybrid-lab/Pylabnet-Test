"""Offline tests for scripts/test_scripts/opx1000_lf_time_trace.py (mocked DataTaker/OPX)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

PATH = Path(__file__).resolve().parents[3] / "scripts" / "test_scripts" / "opx1000_lf_time_trace.py"


class TimeTraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtCore import QCoreApplication
        cls.app = QCoreApplication.instance() or QCoreApplication([])
        spec = importlib.util.spec_from_file_location("opx1000_lf_time_trace", PATH)
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def run_script(self, overrides=None, stop_after=None, fail=None):
        params = {k: float(next(iter(v.values()))) for k, v in self.module.INIT_DICT.items()}
        params.update({"trace_ns": 16, "num_traces": 3, **(overrides or {})})
        dataset = SimpleNamespace(graph=Mock(), log=Mock(), children={}, set_data=Mock(),
                                  update=Mock())
        dataset.get_input_parameter = params.__getitem__

        def add_child(name, **kwargs):
            dataset.children[name] = SimpleNamespace(set_data=Mock(), kwargs=kwargs)

        dataset.add_child = add_child
        opx = Mock()
        opx.get_status.return_value = {"status": "Done"}
        thread = SimpleNamespace(running=True)
        captured = []

        def fetch():
            if fail:
                raise fail
            captured.append([len(captured) + 10] * 16)
            if stop_after is not None and len(captured) >= stop_after:
                thread.running = False
            return {"trace": {"raw_adc": captured[-1], "sample_rate_hz": 1e9}}

        opx.get_results.side_effect = fetch
        kwargs = {"dataset": dataset, "thread": thread, "OPX1000_OPX1000": opx,
                  "status_flag": Mock()}
        self.module.configure(**kwargs)
        self.module.experiment(**kwargs)
        return dataset, opx, kwargs

    def all_traces(self, dataset):
        return dataset.children[self.module.ALL_TRACES].set_data.call_args

    def test_records_every_trace(self):
        dataset, opx, _ = self.run_script()
        self.assertEqual(opx.execute.call_count, 3)
        opx.get_ai_voltage.assert_called_with(1, length=16, fem_slot=3, label="trace")
        call = self.all_traces(dataset)
        np.testing.assert_array_equal(call.args[0], [[10] * 16, [11] * 16, [12] * 16])
        np.testing.assert_array_equal(call.kwargs["x"], np.arange(16))
        np.testing.assert_array_equal(dataset.set_data.call_args.args[0], [12] * 16)
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_time_trace"]
        self.assertEqual(meta["recorded_traces"], 3)
        self.assertEqual(meta["units"], "raw ADC codes")
        self.assertFalse(meta["stopped_by_user"])
        opx.close.assert_not_called()

    def test_calibration_converts_to_volts(self):
        dataset, _, _ = self.run_script({"num_traces": 1, "codes_per_volt": 2000,
                                         "offset_codes": 10})
        np.testing.assert_allclose(self.all_traces(dataset).args[0], [[0.0] * 16])
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_time_trace"]
        self.assertEqual(meta["units"], "V")

    def test_stop_keeps_traces_so_far(self):
        dataset, opx, _ = self.run_script({"num_traces": 5}, stop_after=2)
        self.assertEqual(len(self.all_traces(dataset).args[0]), 2)
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_time_trace"]
        self.assertTrue(meta["stopped_by_user"])

    def test_records_until_time_is_up(self):
        dataset, opx, _ = self.run_script({"num_traces": 0, "record_s": 0.2, "pause_s": 0.05})
        recorded = len(self.all_traces(dataset).args[0])
        self.assertGreaterEqual(recorded, 2)
        self.assertLessEqual(recorded, 6)
        meta = dataset.log.update_metadata.call_args.kwargs["opx1000_lf_time_trace"]
        self.assertEqual(meta["recorded_traces"], recorded)
        self.assertEqual(meta["requested_record_s"], 0.2)
        self.assertIsNone(meta["requested_traces"])
        self.assertFalse(meta["stopped_by_user"])
        self.assertLess(meta["elapsed_s"], 1.0)

    def test_defaults_are_slot3_input1_ten_seconds(self):
        defaults = {k: next(iter(v.values())) for k, v in self.module.INIT_DICT.items()}
        self.assertEqual((defaults["fem_slot"], defaults["ai_channel"], defaults["record_s"]),
                         ("3", "1", "10"))

    def test_invalid_inputs_and_errors_are_reported(self):
        for overrides in ({"trace_ns": 16004}, {"trace_ns": 18}, {"codes_per_volt": -1},
                          {"pause_s": -1}, {"record_s": -1},
                          {"record_s": 0, "num_traces": 0}):
            with self.subTest(overrides=overrides):
                _, opx, kwargs = self.run_script(overrides)
                opx.execute.assert_not_called()
                kwargs["status_flag"].emit.assert_called_once_with("BAD")
        _, opx, kwargs = self.run_script(fail=RuntimeError("boom"))
        opx.close.assert_called_once_with()
        kwargs["status_flag"].emit.assert_called_once_with("BAD")


if __name__ == "__main__":
    unittest.main()
