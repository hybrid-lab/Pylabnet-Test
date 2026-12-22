"""Offline tests of the OPX1000 driver's digital outputs, for_ loops, sequence record and
job handles (what the atom experiments and the sequence viewer use). No OPX is contacted:
the QuantumMachinesManager is a mock."""

from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from pylabnet.hardware.quantum_machines import OPX1000  # noqa: E402
from pylabnet.network.client_server import OPX as opx_rpc  # noqa: E402
from pylabnet.network.client_server.OPX1000 import Job, Service  # noqa: E402


def make_job(job_id="job1", status="Running"):
    job = Mock(id=job_id)
    job.get_status.return_value = status
    return job


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.driver = OPX1000.Driver("opx")
        self.driver.qmm = MagicMock()
        self.qm = self.driver.qmm.open_qm.return_value
        self.qm.execute.return_value = make_job()
        self.driver.build_stack()

    def clock(self, n=2147483647, high=500, period=10000, channel=1):
        el = self.driver.create_new_do_elem(do_channel=channel, length=high, delay=0, buffer=0)
        with self.driver.for_("i", 0, n, 1):
            self.driver.set_digital_voltage(element=el, pulse="ON", do_channel=channel, length=high,
                                            delay=0, buffer=0, simulate=False)
            self.driver.delay(period - high, [el])
        return el

    def test_do_element_config(self):
        el = self.driver.create_new_do_elem(do_channel=1, length=500)
        config = self.driver.config
        self.assertEqual(config["elements"][el]["digitalInputs"]["marker"]["port"], ("con1", 3, 1))
        self.assertEqual(config["pulses"][el + "_pulse"]["length"], 500)
        self.assertEqual(config["digital_waveforms"]["ON"], {"samples": [(1, 0)]})
        self.assertIn(1, config["controllers"]["con1"]["fems"][3]["digital_outputs"])

    def test_do_refusals(self):
        for kwargs in ({"do_channel": 9}, {"do_channel": 1, "length": 10},
                       {"do_channel": 1, "fem_slot": 1}, {"do_channel": 1, "delay": -4}):
            with self.assertRaises(ValueError, msg=kwargs):
                self.driver.create_new_do_elem(**kwargs)
        with self.assertRaises(ValueError):
            self.driver.set_digital_voltage(do_channel=1, simulate=True)

    def test_clock_record_and_job(self):
        el = self.clock()
        job = self.driver.execute(wait=False)
        self.assertIs(job, self.qm.execute.return_value)
        rec = self.driver.get_sequence_record()
        self.assertEqual(rec["elements"], {el: {"kind": "do", "slot": 3, "port": 1}})
        self.assertEqual(rec["program"], [{"op": "for", "var": "i", "count": 2147483647, "body_ns": 10000, "body": [
            {"op": "play", "element": el, "duration_ns": 500, "pulse": "ON"},
            {"op": "wait", "elements": [el], "duration_ns": 9500}]}])
        self.assertEqual(rec["clock_rate_hz"], 100000.0)
        self.assertEqual(rec["source"], "opx")
        self.assertIsNone(self.driver.get_sequence_record(since_id=rec["id"]))
        self.assertEqual(self.driver.get_job_status(), {"id": "job1", "running": True, "status": "running"})
        # Only slot 3 is claimed and opened; other sessions' machines are left alone.
        config, kwargs = self.driver.qmm.open_qm.call_args[0][0], self.driver.qmm.open_qm.call_args[1]
        self.assertEqual(kwargs, {"close_other_machines": False})
        self.assertEqual(set(config["controllers"]["con1"]["fems"]), {3})
        self.assertEqual(self.driver.module_usage().keys(), {("con1", 3)})

    def test_nested_for_without_elements(self):
        # As the atom scripts in scripts/test_scripts write it: delay() with no elements.
        el = self.driver.create_new_do_elem(do_channel=1, length=500)
        with self.driver.for_("j", 0, 3, 1):
            with self.driver.for_("i", 0, 5, 1):
                self.driver.set_digital_voltage(element=el)
                self.driver.delay(9500)
            self.driver.delay(100000)
        self.driver.execute(wait=False)
        rec = self.driver.get_sequence_record()
        outer = rec["program"][0]
        self.assertEqual((outer["count"], outer["body"][0]["count"]), (3, 5))
        self.assertEqual(outer["body_ns"], 5 * 10000 + 100000)
        self.assertEqual(rec["clock_rate_hz"], 1e9 / 10000)

    def test_program_builds(self):
        self.clock(n=10)
        text = str(self.driver.build_program())  # needs qm-qua; builds without connecting
        self.assertTrue(text)

    def test_for_errors(self):
        with self.assertRaises(ValueError):
            self.driver.for_("i", 0, 3, 0)
        with self.driver.for_("i", 0, 3, 1):
            with self.assertRaises(ValueError):
                self.driver.for_("i", 0, 3, 1)  # nested reuse
            with self.assertRaises(RuntimeError):
                self.driver.loop_end()  # innermost block is a for_
            with self.assertRaises(ValueError):
                self.driver.pulse_train(1, 3, 100, length=40)
        with self.assertRaises(ValueError):
            self.driver.for_("i", 0.0, 1.0, 0.5)  # was an integer loop variable
        self.driver.for_("k", 0, 3, 1)  # never closed
        self.driver.create_new_ao_elem(ao_channel=1)
        self.driver.set_ao_voltage(ao_channel=1)
        with self.assertRaises(RuntimeError):
            self.driver.build_program()

    def test_error_inside_for_is_not_masked(self):
        with self.assertRaises(KeyError):  # not the "inner loop still open" RuntimeError
            with self.driver.for_("i", 0, 3, 1):
                self.driver.loop_start(2)
                raise KeyError("inside")

    def test_negative_step_count(self):
        el = self.driver.create_new_do_elem(do_channel=2, length=100)
        with self.driver.for_("n", 10, 0, -3):
            self.driver.set_digital_voltage(element=el)
        self.driver.execute(wait=False)
        self.assertEqual(self.driver.get_sequence_record()["program"][0]["count"], 4)

    def test_same_program_same_id(self):
        self.clock()
        self.driver.execute(wait=False)
        first = self.driver.get_sequence_record()["id"]
        self.driver.build_stack()
        self.clock()
        self.driver.execute(wait=False)
        self.assertEqual(self.driver.get_sequence_record()["id"], first)

    def test_recording_failure_does_not_break_execute(self):
        self.clock()
        with patch.object(self.driver, "_build_record", side_effect=RuntimeError("boom")):
            self.driver.execute(wait=False)
        self.assertIsNone(self.driver.get_sequence_record())
        self.assertEqual(self.driver.get_job_status()["id"], "job1")

    def test_simulation_is_not_recorded(self):
        self.clock(n=3)
        self.driver.qmm.simulate.return_value = make_job("sim1")
        self.driver.execute(wait=False, simulate=True)
        self.assertIsNone(self.driver.get_sequence_record())

    def test_job_state_and_halt_by_id(self):
        self.clock()
        job = self.driver.execute(wait=False)
        self.assertEqual(self.driver.job_state("job1"), {"status": "running", "finished": False})
        self.assertTrue(self.driver.halt(job_id="job1"))
        job.halt.assert_called_once()
        job.get_status.return_value = "Canceled"
        self.assertEqual(self.driver.job_state("job1"), {"status": "canceled", "finished": True})
        self.assertFalse(self.driver.halt(job_id="job1"))
        with self.assertRaises(ValueError):
            self.driver.job_state("nope")

    def test_shared_log_across_sessions(self):
        lock, log = OPX1000.ModuleLock(), OPX1000.SequenceLog()
        script = OPX1000.Driver("opx", module_lock=lock, owner="script", sequence_log=log)
        viewer = OPX1000.Driver("opx", module_lock=lock, owner="viewer", sequence_log=log)
        script.qmm = MagicMock()
        script.qmm.open_qm.return_value.execute.return_value = make_job("clock")
        script.build_stack()
        el = script.create_new_do_elem(do_channel=1, length=500)
        with script.for_("i", 0, 100, 1):
            script.set_digital_voltage(element=el)
            script.delay(9500, [el])
        script.execute(wait=False)
        self.assertEqual(viewer.get_sequence_record()["clock_rate_hz"], 1e5)
        self.assertEqual(viewer.get_job_status()["id"], "clock")


class RpcTests(unittest.TestCase):
    """The Service/Client pair, called directly (no connection)."""

    def setUp(self):
        self.driver = OPX1000.Driver("opx")
        self.driver.qmm = MagicMock()
        self.job = make_job()
        self.driver.qmm.open_qm.return_value.execute.return_value = self.job
        self.service = Service()
        self.service.assign_module(self.driver)
        self.client = opx_rpc.Client.__new__(opx_rpc.Client)
        self.client._service = self.service

    def test_opx_key_is_the_same_interface(self):
        self.assertIs(opx_rpc.Service, Service)

    def test_clock_through_client(self):
        # Exactly what atoms_circuits_lib.opx_clock.start_clock/stop_clock do.
        self.client.build_stack()
        clk = self.client.create_new_do_elem(do_channel=1, length=500, delay=0, buffer=0)
        with self.client.for_("i", 0, 1000, 1):
            self.client.set_digital_voltage(element=clk, pulse="ON", do_channel=1, length=500,
                                            delay=0, buffer=0, simulate=False)
            self.client.delay(9500, [clk])
        job = self.client.execute(wait=False)
        self.assertIsInstance(job, Job)
        self.assertEqual(job, {"job_id": "job1", "simulated": False})
        self.assertFalse(job.is_finished())
        self.assertEqual(job.get_status(), "running")
        self.assertTrue(job.halt())
        self.job.get_status.return_value = "Canceled"
        self.assertTrue(job.is_finished())
        job.wait_until("Done", timeout=1)
        self.assertEqual(self.client.get_sequence_record()["clock_rate_hz"], 1e5)
        self.assertEqual(self.client.get_job_status()["status"], "canceled")

    def test_mw_output_limits_read_only(self):
        self.assertEqual(self.client.get_mw_output_limits(), OPX1000.opx_cfg.mw_output_limits)
        window = {"min_frequency_hz": 6.6e9, "max_frequency_hz": 7.4e9, "max_power_dbm": 0}
        self.service.assign_module(OPX1000.Driver("opx", mw_output_limits={(1, 1): window}))
        limits = self.client.get_mw_output_limits()
        self.assertEqual(limits, {(1, 1): window})
        limits.clear()
        self.assertTrue(self.client.get_mw_output_limits())

    def test_no_job_status(self):
        self.assertIsNone(self.client.get_sequence_record())
        self.assertEqual(pickle.loads(self.service.exposed_get_job_status())["status"], "none")


if __name__ == "__main__":
    unittest.main()
