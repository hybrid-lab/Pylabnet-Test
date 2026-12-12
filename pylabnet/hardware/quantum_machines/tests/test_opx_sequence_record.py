"""Offline tests of the OPX sequence record, job status and open_qm helper; no OPX is contacted."""

from pathlib import Path
import pickle
import importlib.util
import sys
import types
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

if importlib.util.find_spec("qualang_tools") is None:
    # Only the unit constants and a waveform helper are used; stand-ins keep these tests runnable without the package
    class _Units:
        def __init__(self, coerce_to_integer=False):
            pass

        def __getattr__(self, name):
            return 1

    for name, attrs in (("qualang_tools", {}), ("qualang_tools.config", {}),
                        ("qualang_tools.config.waveform_tools", {"drag_gaussian_pulse_waveforms": Mock()}),
                        ("qualang_tools.units", {"unit": _Units})):
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(attrs)

# Imported here, after the stand-ins, because OPX.py imports the config module at once
OPX = importlib.import_module("pylabnet.hardware.quantum_machines.OPX")
Service = importlib.import_module("pylabnet.network.client_server.OPX").Service


class SequenceRecordTests(unittest.TestCase):
    def setUp(self):
        with patch.object(OPX, "QuantumMachinesManager"), patch.object(OPX.Driver, "_check_opx1000"):
            self.driver = OPX.Driver("opx")
        self.qmm = self.driver.qmm
        self.driver.build_stack()

    def clock(self, n=2147483647, high=500, period=10000):
        with self.driver.for_("i", 0, n, 1):
            el = self.driver.set_digital_voltage(element=None, pulse=None, do_channel=1, length=high,
                                                 delay=0, buffer=0, simulate=False)
            self.driver.delay(period - high, [el])
        return el

    def test_clock_record_and_job(self):
        el = self.clock()
        job = Mock(id="job1", status="running")
        self.qmm.open_qm.return_value.execute.return_value = job
        self.assertIs(self.driver.execute(), job)
        rec = self.driver.get_sequence_record()
        self.assertEqual(rec["elements"], {el: {"kind": "do", "port": 1}})
        self.assertEqual(rec["program"], [{"op": "for", "var": "i", "count": 2147483647, "body_ns": 10000, "body": [
            {"op": "play", "element": el, "duration_ns": 500, "pulse": "ON"},
            {"op": "wait", "elements": [el], "duration_ns": 9500}]}])
        self.assertEqual(rec["clock_rate_hz"], 100000.0)
        self.assertEqual(rec["source"], "opx")
        self.assertIsNone(self.driver.get_sequence_record(since_id=rec["id"]))
        self.assertEqual(self.driver.get_job_status(), {"id": "job1", "running": True, "status": "running"})
        self.assertEqual(self.qmm.open_qm.call_args[1], {"close_other_machines": True})

    def test_same_program_same_id(self):
        self.clock()
        self.driver.execute()
        first = self.driver.get_sequence_record()["id"]
        self.driver.build_stack()
        self.clock()
        self.driver.execute()
        self.assertEqual(self.driver.get_sequence_record()["id"], first)

    def test_non_static_nodes(self):
        with self.driver.for_("i", 0, 3, 1):
            el = self.driver.set_digital_voltage(element=None, pulse=None, do_channel=2, length=100,
                                                 delay=0, buffer=0, simulate=False)
            with self.driver.if_gt("v", 0.5):
                self.driver.delay(40, [el])
        self.driver.execute()
        rec = self.driver.get_sequence_record()
        loop = rec["program"][0]
        self.assertIsNone(loop["body_ns"])
        self.assertFalse(loop["static"])
        self.assertFalse(loop["body"][1]["static"])
        self.assertEqual(loop["body"][1]["then"][0]["duration_ns"], 40)
        self.assertIsNone(rec["clock_rate_hz"])

    def test_recording_failure_does_not_break_execute(self):
        self.clock()
        with patch.object(self.driver, "_build_record", side_effect=RuntimeError("boom")):
            self.driver.execute()
        self.assertIsNone(self.driver.get_sequence_record())

    def test_no_job_status_and_service(self):
        self.assertEqual(self.driver.get_job_status(), {"id": None, "running": False, "status": "none"})
        service = Service()
        service.assign_module(self.driver)
        self.assertIsNone(pickle.loads(service.exposed_get_sequence_record()))
        self.assertEqual(pickle.loads(service.exposed_get_job_status())["status"], "none")


if __name__ == "__main__":
    unittest.main()
