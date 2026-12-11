"""Offline MW-FEM checks: port configuration, elements, readout and RPC. No hardware."""

from pylabnet.hardware.quantum_machines import OPX1000
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

MW = dict(fem_slot=1)


def configured_driver():
    driver = OPX1000.Driver()
    driver.build_stack()
    driver.configure_mw_output(1, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
    driver.configure_mw_output(8, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
    driver.configure_mw_input(2, band=2, downconverter_frequency=5e9, **MW)
    return driver


class MwConfigTests(unittest.TestCase):
    def test_no_mw_port_settings_by_default(self):
        driver = OPX1000.Driver()
        driver.build_stack()
        for slot in (1, 2):
            fem = driver.config["controllers"]["con1"]["fems"][slot]
            self.assertEqual(fem["analog_outputs"], {})
            self.assertNotIn("analog_inputs", fem)
        with self.assertRaisesRegex(ValueError, "no default settings"):
            driver.set_mw_pulse(mw_port=1, amplitude=0.1, **MW)
        with self.assertRaisesRegex(TypeError, "band"):
            driver.configure_mw_output(1, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
        with self.assertRaisesRegex(TypeError, "full_scale_power_dbm"):
            driver.configure_mw_output(1, band=2, upconverter_frequency=5e9, **MW)

    def test_build_stack_clears_mw_settings(self):
        driver = configured_driver()
        driver.build_stack()
        fem = driver.config["controllers"]["con1"]["fems"][1]
        self.assertEqual(fem["analog_outputs"], {})
        self.assertEqual(OPX1000.opx_cfg.config["controllers"]["con1"]["fems"][1]["analog_outputs"], {})

    def test_output_settings_are_validated(self):
        driver = OPX1000.Driver()
        driver.build_stack()
        bad = [
            dict(band=4, upconverter_frequency=5e9, full_scale_power_dbm=-11),
            dict(band=1, upconverter_frequency=6e9, full_scale_power_dbm=-11),
            dict(band=2, upconverter_frequency=5e9, full_scale_power_dbm=-12),
            dict(band=2, upconverter_frequency=5e9, full_scale_power_dbm=17),
            dict(band=2, upconverter_frequency=5e9, full_scale_power_dbm=1.5),
        ]
        for kwargs in bad:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                driver.configure_mw_output(1, fem_slot=1, **kwargs)
        with self.assertRaisesRegex(ValueError, "not an OPX1000 MW-FEM"):
            driver.configure_mw_output(
                1, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, fem_slot=3
            )
        with self.assertRaises(ValueError):
            driver.configure_mw_output(
                9, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW
            )
        self.assertEqual(driver.config["controllers"]["con1"]["fems"][1]["analog_outputs"], {})
        driver.configure_mw_output(1, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
        with self.assertRaisesRegex(ValueError, "already configured"):
            driver.configure_mw_output(1, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)

    def test_coupled_ports_and_input_spacing(self):
        driver = OPX1000.Driver()
        driver.build_stack()
        driver.configure_mw_output(2, band=1, upconverter_frequency=3e9, full_scale_power_dbm=-11, **MW)
        with self.assertRaisesRegex(ValueError, "coupled"):
            driver.configure_mw_output(3, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
        driver.configure_mw_output(3, band=3, upconverter_frequency=8e9, full_scale_power_dbm=-11, **MW)
        driver.configure_mw_output(1, band=2, upconverter_frequency=5e9, full_scale_power_dbm=-11, **MW)
        with self.assertRaisesRegex(ValueError, "coupled"):
            driver.configure_mw_input(1, band=1, downconverter_frequency=3e9, **MW)
        driver.configure_mw_input(1, band=2, downconverter_frequency=5e9, **MW)
        with self.assertRaisesRegex(ValueError, "10 MHz"):
            driver.configure_mw_input(2, band=2, downconverter_frequency=5.005e9, **MW)


class MwElementTests(unittest.TestCase):
    def setUp(self):
        self.driver = configured_driver()

    def test_element_maps_to_mw_port_with_iq_waveforms(self):
        name = self.driver.set_mw_pulse("gauss", mw_port=1, amplitude=0.2, length=100,
                                        frequency=50, **MW)
        element = self.driver.config["elements"][name]
        self.assertEqual(element["MWInput"], {"port": ("con1", 1, 1), "upconverter": 1})
        self.assertEqual(element["intermediate_frequency"], 50000000)
        pulse = self.driver.config["pulses"][element["operations"]["gauss"]]
        self.assertEqual(set(pulse["waveforms"]), {"I", "Q"})
        i_wf = self.driver.config["waveforms"][pulse["waveforms"]["I"]]["samples"]
        q_wf = self.driver.config["waveforms"][pulse["waveforms"]["Q"]]["samples"]
        self.assertAlmostEqual(max(i_wf), 0.2)
        self.assertEqual(i_wf[0], 0.0)
        self.assertEqual(set(q_wf), {0.0})
        self.assertEqual(self.driver.stack[-1], ("play", name, "gauss"))

    def test_amplitude_has_no_default_and_is_bounded(self):
        with self.assertRaisesRegex(ValueError, "no default"):
            self.driver.set_mw_pulse(mw_port=1, **MW)
        with self.assertRaisesRegex(ValueError, "< 1"):
            self.driver.set_mw_pulse(mw_port=1, amplitude=1.0, **MW)
        with self.assertRaisesRegex(ValueError, "< 1"):
            self.driver.set_mw_pulse("arbitrary", mw_port=1, length=16, wave_function=[0.8] * 16,
                                     wave_function_q=[0.8] * 16, **MW)
        with self.assertRaisesRegex(ValueError, "fem_slot"):
            self.driver.set_mw_pulse(mw_port=1, amplitude=0.1)

    def test_intermediate_frequency_limits(self):
        with self.assertRaisesRegex(ValueError, "400"):
            self.driver.set_mw_pulse(mw_port=1, amplitude=0.1, frequency=401, **MW)
        driver = OPX1000.Driver()
        driver.build_stack()
        driver.configure_mw_output(1, band=2, upconverter_frequency=7.4e9, full_scale_power_dbm=-11, **MW)
        with self.assertRaisesRegex(ValueError, "outside band"):
            driver.set_mw_pulse(mw_port=1, amplitude=0.1, frequency=200, **MW)

    def test_failed_creation_does_not_mutate_config(self):
        before = deepcopy(self.driver.config)
        for kwargs in (dict(amplitude=2), dict(amplitude=0.1, frequency=1000),
                       dict(amplitude=0.1, length=10)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.driver.set_mw_pulse(mw_port=1, **MW, **kwargs)
        self.assertEqual(self.driver.config, before)

    def test_readout_element_and_results_spec(self):
        name = self.driver.measure_mw_iq(8, 2, amplitude=0.05, length=1000, frequency=50,
                                         adc_trace=True, **MW)
        element = self.driver.config["elements"][name]
        self.assertEqual(element["MWInput"]["port"], ("con1", 1, 8))
        self.assertEqual(element["MWOutput"], {"port": ("con1", 1, 2)})
        self.assertEqual(element["time_of_flight"], 28)
        pulse = self.driver.config["pulses"][element["operations"]["readout"]]
        self.assertEqual(pulse["operation"], "measurement")
        self.assertEqual(set(pulse["integration_weights"]), {"cos", "sin", "minus_sin"})
        self.assertEqual(self.driver._result_specs["mw_iq"]["kind"], "mw_iq")
        with self.assertRaisesRegex(ValueError, "configure_mw_input"):
            self.driver.measure_mw_iq(8, 1, amplitude=0.05, label="other", **MW)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.driver.measure_mw_iq(8, 2, amplitude=0.05, **MW)

    def test_job_claims_only_the_mw_fem(self):
        self.driver.set_mw_pulse(mw_port=1, amplitude=0.1, **MW)
        self.driver.measure_mw_iq(8, 2, amplitude=0.05, **MW)
        fems = OPX1000._claimed_config(self.driver.config)["controllers"]["con1"]["fems"]
        self.assertEqual(list(fems), [1])
        self.assertEqual(sorted(fems[1]["analog_outputs"]), [1, 8])

    def test_get_results_returns_iq_and_adc(self):
        self.driver.measure_mw_iq(8, 2, amplitude=0.05, length=16, adc_trace=True, **MW)
        streams = {
            "mw_iq__I": [0.25], "mw_iq__Q": [-0.5],
            "mw_iq__adc_I": [1] * 16, "mw_iq__adc_Q": [2] * 16,
        }
        job = Mock()
        job.get_status.return_value = "Done"
        job.result_handles.get.side_effect = lambda label: Mock(
            fetch_all=Mock(return_value=streams[label])
        )
        self.driver.job = self.driver._result_job = job
        self.driver._last_result_specs = deepcopy(self.driver._result_specs)
        result = self.driver.get_results()["mw_iq"]
        self.assertEqual((result["I"], result["Q"]), ([0.25], [-0.5]))
        self.assertEqual(result["adc_I"], [1] * 16)
        self.assertEqual(result["adc_Q"], [2] * 16)


@unittest.skipIf(importlib.util.find_spec("qm") is None, "requires qm-qua")
class MwSdkTests(unittest.TestCase):
    def test_real_sdk_builds_mw_program(self):
        driver = configured_driver()
        driver.set_mw_pulse("gauss", mw_port=1, amplitude=0.1, length=100, frequency=50, **MW)
        driver.align()
        driver.measure_mw_iq(8, 2, amplitude=0.05, length=1000, frequency=50, adc_trace=True, **MW)
        with patch.object(driver, "_get_qmm", side_effect=AssertionError("Network access")):
            program = driver.build_program()
        self.assertEqual(sorted(driver._qua_streams), ["mw_iq__I", "mw_iq__Q", "mw_iq__adc"])

        import qm
        if not hasattr(qm.QuantumMachinesManager, "set_capabilities_offline"):
            self.skipTest("offline config validation needs a newer qm-qua")
        qm.QuantumMachinesManager.set_capabilities_offline()
        script = qm.generate_qua_script(program, OPX1000._claimed_config(driver.config))
        self.assertNotIn("Could not generate", script)  # SDK accepted the MW config


@unittest.skipIf(importlib.util.find_spec("rpyc") is None, "requires rpyc")
class MwRpcTests(unittest.TestCase):
    def setUp(self):
        from pylabnet.network.client_server.OPX1000 import Client, Service
        from rpyc.utils.factory import connect_thread
        self.driver = OPX1000.Driver(dummy=True)
        service = Service()
        service.assign_module(self.driver)
        self.connection = connect_thread(
            remote_service=service, remote_config={"allow_public_attrs": True},
        )
        self.client = Client.__new__(Client)
        self.client._connection = self.connection
        self.client._service = self.connection.root

    def tearDown(self):
        self.connection.close()
        self.driver.close()

    def test_mw_round_trip(self):
        self.client.build_stack()
        self.client.configure_mw_output(1, band=2, upconverter_frequency=5e9,
                                        full_scale_power_dbm=-11, fem_slot=2)
        self.client.configure_mw_input(1, band=2, downconverter_frequency=5e9, fem_slot=2)
        samples = [0.1] * 16
        pulse = self.client.set_mw_pulse("arbitrary", mw_port=1, length=16, fem_slot=2,
                                         wave_function=samples, wave_function_q=[0.05] * 16)
        readout = self.client.measure_mw_iq(1, 1, amplitude=0.05, fem_slot=2)
        config = self.client.get_config()
        self.assertEqual(config["elements"][pulse]["MWInput"]["port"], ("con1", 2, 1))
        self.assertEqual(config["elements"][readout]["MWOutput"]["port"], ("con1", 2, 1))
        wf = config["pulses"][config["elements"][pulse]["operations"]["arbitrary"]]["waveforms"]
        self.assertEqual(config["waveforms"][wf["Q"]]["samples"], [0.05] * 16)
        with self.assertRaisesRegex(ValueError, "no default"):
            self.client.set_mw_pulse(mw_port=1, fem_slot=2)


if __name__ == "__main__":
    unittest.main()
