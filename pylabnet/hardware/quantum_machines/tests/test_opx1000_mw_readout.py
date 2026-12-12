"""Offline tests for MW-FEM readout, loops and swept MW operations; no hardware access."""

from copy import deepcopy
import pickle
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pylabnet.hardware.quantum_machines import OPX1000

# Readout out of slot 1 output 1 (input 2), drive out of output 4: as the X-band toolkit wires it.
LIMITS = {(1, 1): {"min_frequency_hz": 6.9e9, "max_frequency_hz": 7.5e9, "max_power_dbm": -20},
          (1, 4): {"min_frequency_hz": 2.8e9, "max_frequency_hz": 4.2e9, "max_power_dbm": -10}}
READOUT = dict(fem_slot=1, band=3, upconverter_frequency_hz=7.2e9, if_frequency_hz=-50e6,
               fs_amplitude=0.1, length=2000, time_of_flight=280)
DRIVE = dict(fem_slot=1, band=1, upconverter_frequency_hz=3.4e9, if_frequency_hz=20e6,
             fs_amplitude=0.2, length=1000)


def have_qm():
    try:
        import qm  # noqa: F401
    except ImportError:
        return False
    return True


class ReadoutElementTests(unittest.TestCase):
    def setUp(self):
        self.driver = OPX1000.Driver(mw_output_limits=deepcopy(LIMITS))
        self.driver.build_stack()

    def readout(self, **kwargs):
        return self.driver.create_new_mw_readout_elem(**{"mw_channel": 1, "ai_channel": 2, **READOUT, **kwargs})

    def assertRefused(self, **kwargs):
        before = deepcopy(self.driver.config)
        with self.assertRaises(ValueError):
            self.readout(**kwargs)
        self.assertEqual(self.driver.config, before)

    def test_readout_element_config(self):
        name = self.readout()
        config = self.driver.config
        fem = config["controllers"]["con1"]["fems"][1]
        self.assertEqual(fem["analog_inputs"][2], {"band": 3, "downconverter_frequency": 7.2e9,
                                                   "sampling_rate": 1e9, "gain_db": 0})
        element = config["elements"][name]
        self.assertEqual(element["MWInput"], {"port": ("con1", 1, 1), "upconverter": 1})
        self.assertEqual(element["MWOutput"], {"port": ("con1", 1, 2)})
        self.assertEqual(element["time_of_flight"], 280)
        self.assertEqual(element["intermediate_frequency"], -50000000)
        pulse = config["pulses"][element["operations"]["readout"]]
        self.assertEqual(pulse["operation"], "measurement")
        self.assertEqual(pulse["length"], 2000)
        self.assertEqual(set(pulse["integration_weights"]), {"cos", "sin", "minus_sin"})
        weights = config["integration_weights"][pulse["integration_weights"]["minus_sin"]]
        self.assertEqual(weights, {"cosine": [(0.0, 2000)], "sine": [(-1.0, 2000)]})
        self.assertIn(pulse["digital_marker"], config["digital_waveforms"])
        # The audit accepts what the creator made.
        self.driver._check_mw_safety(config)

    def test_refusals_leave_config_unchanged(self):
        self.assertRefused(ai_channel=3)
        self.assertRefused(time_of_flight=24)
        self.assertRefused(time_of_flight=30)
        self.assertRefused(gain_db=33)
        self.assertRefused(gain_db=-1)
        self.assertRefused(mw_channel=2)  # output not in the allowlist
        self.assertRefused(fs_amplitude=0.5)  # -11 dBm full scale: above -20 dBm
        self.assertRefused(downconverter_frequency_hz=5e9)  # outside band 3
        self.assertRefused(if_frequency_hz=-450e6)

    def test_input_settings_must_match_within_stack(self):
        self.readout()
        self.readout(if_frequency_hz=30e6)  # a second tone on the same input is fine
        self.assertRefused(gain_db=10)
        self.assertRefused(downconverter_frequency_hz=7.1e9)

    def test_output_1_and_input_1_share_a_band(self):
        # The creator gives an output and its input one band, so build the mismatch by hand.
        self.readout()
        self.driver.config["controllers"]["con1"]["fems"][1]["analog_inputs"][1] = {
            "band": 2, "downconverter_frequency": 7.2e9}
        with self.assertRaisesRegex(ValueError, "coupled"):
            self.driver._check_mw_safety(self.driver.config)

    def test_audit_needs_mwinput_and_valid_time_of_flight(self):
        name = self.readout()
        element = self.driver.config["elements"][name]
        element["time_of_flight"] = 26
        with self.assertRaisesRegex(ValueError, "time_of_flight"):
            self.driver._check_mw_safety(self.driver.config)
        element["time_of_flight"] = 280
        del element["MWInput"]
        with self.assertRaisesRegex(ValueError, "MWInput"):
            self.driver._check_mw_safety(self.driver.config)


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.driver = OPX1000.Driver(mw_output_limits=deepcopy(LIMITS))
        self.driver.build_stack()
        self.rr = self.driver.create_new_mw_readout_elem(mw_channel=1, ai_channel=2, **READOUT)
        self.q = self.driver.create_new_mw_elem("const", 4, **DRIVE)

    def sweep(self, averaging="outer", n_freq=3, n_avg=4):
        d = self.driver
        freqs = [-60e6, -50e6, -40e6][:n_freq]
        if averaging == "outer":
            d.loop_start(n_avg, label="avg", average=True)
        d.loop_start(n_freq, label="freq")
        if averaging == "inner":
            d.loop_start(n_avg, label="avg", average=True)
        d.set_mw_frequency(self.rr, freqs, loop="freq")
        d.play_mw(self.q, amplitude_scale=0.5)
        d.align()
        d.measure_mw(self.rr, "s21", amplitude_scale=[1.0, 0.5, 0.25], loop="freq")
        d.delay(400)
        d.loop_end()
        d.loop_end()

    def test_stack_and_result_spec(self):
        self.sweep("outer")
        ops = [op[0] for op in self.driver.stack]
        self.assertEqual(ops, ["loop_start", "loop_start", "mw_frequency", "mw_play", "align", "mw_measure",
                               "wait", "loop_end", "loop_end"])
        spec = self.driver._result_specs["s21"]
        self.assertEqual((spec["kind"], spec["shape"], spec["n_avg"], spec["averaging"], spec["input"]),
                         ("mw_demod", [3], 4, "outer", 2))
        self.assertEqual(self.driver.stack[2][2], [-60000000, -50000000, -40000000])

    def test_inner_averaging(self):
        self.sweep("inner")
        self.assertEqual(self.driver._result_specs["s21"]["averaging"], "inner")

    def test_averaging_loop_must_be_outermost_or_innermost(self):
        d = self.driver
        d.loop_start(2, label="a")
        d.loop_start(3, label="avg", average=True)
        d.loop_start(2, label="b")
        with self.assertRaisesRegex(ValueError, "outermost or the innermost"):
            d.measure_mw(self.rr, "x")

    def test_per_iteration_values_are_checked(self):
        d = self.driver
        d.loop_start(2, label="freq")
        with self.assertRaisesRegex(ValueError, "iterations"):
            d.set_mw_frequency(self.rr, [-50e6], loop="freq")
        with self.assertRaisesRegex(ValueError, "not open"):
            d.set_mw_frequency(self.rr, [-50e6, -40e6], loop="other")
        with self.assertRaisesRegex(ValueError, "loop="):
            d.set_mw_frequency(self.rr, [-50e6, -40e6])
        with self.assertRaisesRegex(ValueError, "window"):
            d.set_mw_frequency(self.rr, [-50e6, -350e6], loop="freq")  # 6.85 GHz: below the allowlist
        with self.assertRaisesRegex(ValueError, r"\[-1, 1\]"):
            d.play_mw(self.q, amplitude_scale=[0.5, 1.5], loop="freq")
        with self.assertRaisesRegex(ValueError, "raw trace"):
            d.measure_mw(self.rr, "x", raw=True)  # inside a non-averaging loop

    def test_loops_must_close_and_labels_be_new(self):
        d = self.driver
        d.loop_start(2, label="x")
        with self.assertRaises(ValueError):
            d.loop_start(2, label="x")
        d.play_mw(self.q)
        with self.assertRaisesRegex(RuntimeError, "loop_end"):
            d.build_program()
        d.loop_end()
        with self.assertRaises(RuntimeError):
            d.loop_end()

    def test_lf_acquisitions_refused_inside_loops(self):
        d = self.driver
        d.loop_start(2)
        with self.assertRaisesRegex(ValueError, "loop"):
            d.get_ai_voltage(1, length=1000, fem_slot=3)
        with self.assertRaisesRegex(ValueError, "loop"):
            d.pulse_train(1, 10, 200, length=100, fem_slot=3)

    def test_build_stack_resets_loops(self):
        self.driver.loop_start(2, label="x")
        self.driver.build_stack()
        self.assertEqual(self.driver._open_loops, [])
        self.driver.loop_start(2, label="x")

    def test_audit_rechecks_swept_frequencies(self):
        self.sweep("outer")
        self.driver.stack[2] = ("mw_frequency", self.rr, [-50000000, -390000000, 0], "freq")
        with self.assertRaisesRegex(ValueError, "window"):
            self.driver.build_program()

    def test_real_sdk_builds_and_prints_programs(self):
        if not have_qm():
            self.skipTest("qm-qua SDK not installed")
        from qm import generate_qua_script, QuantumMachinesManager
        for averaging in ("outer", "inner"):
            self.driver.build_stack()
            self.rr = self.driver.create_new_mw_readout_elem(mw_channel=1, ai_channel=2, **READOUT)
            self.q = self.driver.create_new_mw_elem("const", 4, **DRIVE)
            self.sweep(averaging)
            program = self.driver.build_program()
            try:
                text = generate_qua_script(program, self.driver.config)
            except Exception as exc:
                if type(exc).__name__ != "CapabilitiesNotInitializedError":
                    raise
                QuantumMachinesManager.set_capabilities_offline()
                text = generate_qua_script(program, self.driver.config)
            self.assertIn("update_frequency", text)
            self.assertIn("dual_demod", text)
            self.assertIn("s21__I", text)
        # A raw trace inside an averaging loop.
        self.driver.build_stack()
        rr = self.driver.create_new_mw_readout_elem(mw_channel=1, ai_channel=2, **READOUT)
        self.driver.loop_start(10, label="avg", average=True)
        self.driver.measure_mw(rr, "adc", amplitude_scale=0.5, raw=True)
        self.driver.delay(1000)
        self.driver.loop_end()
        self.assertEqual(self.driver._result_specs["adc"]["kind"], "mw_raw")
        self.driver.build_program()


class ResultTests(unittest.TestCase):
    def setUp(self):
        self.driver = OPX1000.Driver(mw_output_limits=deepcopy(LIMITS))
        self.driver.build_stack()
        self.rr = self.driver.create_new_mw_readout_elem(mw_channel=1, ai_channel=2, **READOUT)

    @staticmethod
    def job(streams, status="Done"):
        job = Mock(id="job")
        job.get_status.return_value = status
        handles = {}
        for name, values in streams.items():
            handle = Mock()
            handle.fetch_all.return_value = values
            handles[name] = handle
        job.result_handles.get.side_effect = handles.get
        job.result_handles.wait_for_all_values.return_value = True
        return job

    def submit(self, job, simulate):
        program = object()
        with patch.object(self.driver, "build_program", return_value=program), \
                patch.object(self.driver, "_simulate", return_value=job) as simulate_call, \
                patch.object(self.driver, "_run_on_hardware", return_value=job):
            self.driver.execute(wait=False, simulate=simulate, duration=4000,
                                loopback=[(1, 1, 1, 2)] if simulate else None, loopback_latency_ns=252)
        return simulate_call

    def test_demod_results_are_shaped_lists_and_simulation_is_allowed(self):
        d = self.driver
        d.loop_start(4, label="avg", average=True)
        d.loop_start(2, label="a")
        d.loop_start(3, label="b")
        d.measure_mw(self.rr, "s21")
        d.loop_end()
        d.loop_end()
        d.loop_end()
        job = self.job({"s21__I": np.arange(6.0), "s21__Q": -np.arange(6.0)})
        call = self.submit(job, simulate=True)
        call.assert_called_once_with(call.call_args.args[0], duration=4000,
                                     loopback=[(1, 1, 1, 2)], loopback_latency_ns=252)
        result = d.get_results()["s21"]
        self.assertEqual(result["I"], [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
        self.assertEqual(result["Q"][1][2], -5.0)
        self.assertEqual(result["shape"], [2, 3])
        pickle.dumps(result)  # travels over RPC

    def test_raw_results_are_complex_traces(self):
        d = self.driver
        d.loop_start(3, label="avg", average=True)
        d.measure_mw(self.rr, "adc", raw=True)
        d.loop_end()
        trace = np.arange(2000) * (1 + 1j)
        self.submit(self.job({"adc": trace}), simulate=False)
        result = d.get_results()["adc"]
        self.assertEqual(len(result["trace"]), 2000)
        self.assertEqual(result["trace"][3], 3 + 3j)

    def test_simulated_lf_results_still_refused(self):
        self.driver.build_stack()
        self.driver.get_ai_voltage(1, length=1000, fem_slot=3)
        self.submit(self.job({"raw_adc": np.zeros(1000)}), simulate=True)
        with self.assertRaisesRegex(RuntimeError, "hardware run"):
            self.driver.get_results()

    def test_loopback_only_for_simulations(self):
        with self.assertRaisesRegex(ValueError, "simulations only"):
            self.driver.execute(loopback=[(1, 1, 1, 2)])
        with self.assertRaises(ValueError):
            OPX1000.Driver._loopback_connections([(1, 1, 2)], "con1")
        self.assertEqual(OPX1000.Driver._loopback_connections([[1, 1, 1, 2]], "con1"),
                         [("con1", 1, 1, "con1", 1, 2)])

    def test_real_sdk_simulation_config_has_loopback(self):
        if not have_qm():
            self.skipTest("qm-qua SDK not installed")
        qmm = Mock()
        with patch.object(self.driver, "_get_qmm", return_value=qmm):
            self.driver._simulate(object(), duration=4000, loopback=[(1, 1, 1, 2)], loopback_latency_ns=252)
        simulation = qmm.simulate.call_args.args[2]
        self.assertIsNotNone(simulation.simulation_interface)

    def test_halt_stops_only_a_running_hardware_job(self):
        self.assertFalse(self.driver.halt())
        job = Mock()
        job.get_status.return_value = "Running"
        self.driver._hw_job = job
        self.assertTrue(self.driver.halt())
        job.halt.assert_called_once_with()
        job.get_status.return_value = "Done"
        self.assertFalse(self.driver.halt())

    def test_program_text_needs_a_submission(self):
        with self.assertRaisesRegex(RuntimeError, "submitted"):
            self.driver.get_program_text()


class MwRpcTests(unittest.TestCase):
    """The MW methods through a real RPyC connection, as DataTaker scripts use them."""

    def setUp(self):
        from rpyc.utils.factory import connect_thread
        from pylabnet.network.client_server.OPX1000 import Client, Service
        self.driver = OPX1000.Driver(mw_output_limits=deepcopy(LIMITS))
        self.service = Service()
        self.service.assign_module(self.driver)
        self.connection = connect_thread(remote_service=self.service, remote_config={"allow_public_attrs": True})
        self.client = Client.__new__(Client)
        self.client._connection = self.connection
        self.client._service = self.connection.root

    def tearDown(self):
        self.connection.close()
        self.driver.close()

    def test_round_trip(self):
        c = self.client
        c.build_stack()
        rr = c.create_new_mw_readout_elem(1, 2, **READOUT)
        q = c.create_new_mw_elem("const", 4, **DRIVE)
        self.assertEqual(c.loop_start(5, label="avg", average=True), "avg")
        c.loop_start(3, label="f")
        freqs = [-60e6, -50e6, -40e6]
        c.set_mw_frequency(rr, freqs, loop="f")
        c.play_mw(q, amplitude_scale=[0.1, 0.2, 0.3], loop="f")
        c.measure_mw(rr, "s21", amplitude_scale=0.5)
        c.loop_end()
        c.loop_end()
        freqs[0] = 0  # the server keeps its own copy
        stack = self.driver.stack
        self.assertEqual(stack[2], ("mw_frequency", rr, [-60000000, -50000000, -40000000], "f"))
        self.assertEqual(stack[3][3], [0.1, 0.2, 0.3])
        self.assertIs(type(stack[3][3]), list)
        with self.assertRaises(ValueError):
            c.play_mw(q, amplitude_scale=2.0)
        self.assertFalse(c.halt())
        with patch.object(self.driver, "execute", return_value=Mock(id="sim")) as execute:
            c.execute(wait=False, simulate=True, duration=8000, loopback=[(1, 1, 1, 2)], loopback_latency_ns=252)
        execute.assert_called_once_with(wait=False, timeout=None, simulate=True, duration=8000,
                                        loopback=[[1, 1, 1, 2]], loopback_latency_ns=252)


if __name__ == "__main__":
    unittest.main()
