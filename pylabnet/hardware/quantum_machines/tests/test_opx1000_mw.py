"""Offline tests for MW-FEM output safety; run with unittest discover, no hardware access."""

from copy import deepcopy
from math import log10
import unittest

from pylabnet.hardware.quantum_machines import OPX1000, OPX1000Config

LIMITS = {(1, 1): {"min_frequency_hz": 4.0e9, "max_frequency_hz": 4.5e9, "max_power_dbm": -20}}
OK = dict(fem_slot=1, band=1, upconverter_frequency_hz=4.2e9, if_frequency_hz=50e6)


class MwSafetyTests(unittest.TestCase):
    def setUp(self):
        self.driver = OPX1000.Driver(mw_output_limits=deepcopy(LIMITS))
        self.driver.build_stack()

    def assertRefused(self, **kwargs):
        before = deepcopy(self.driver.config)
        with self.assertRaises(ValueError):
            self.driver.create_new_mw_elem(**{"mw_channel": 1, **OK, **kwargs})
        self.assertEqual(self.driver.config, before)

    def test_shipped_config_enables_only_the_listed_mw_outputs(self):
        # Nothing is connected to the MW-FEMs (2026-12-22): no MW output is enabled.
        self.assertEqual(OPX1000Config.mw_output_limits, {})
        driver = OPX1000.Driver()
        driver.build_stack()
        for channel in (1, 2, 4):
            with self.assertRaisesRegex(ValueError, "not enabled"):
                driver.create_new_mw_elem(mw_channel=channel, **OK)
        with self.assertRaisesRegex(ValueError, "not enabled"):
            driver.create_new_mw_elem(mw_channel=1, **dict(OK, fem_slot=2))
        with self.assertRaisesRegex(ValueError, "mw_output_limits"):
            driver.create_new_mw_elem(mw_channel=1, **OK)  # 4.2 GHz: outside the readout window
        fems = driver.config["controllers"]["con1"]["fems"]
        self.assertEqual(fems[1]["analog_outputs"], {})
        self.assertEqual(fems[2]["analog_outputs"], {})

    def test_valid_pulse_builds_expected_config(self):
        name = self.driver.set_mw_pulse("const", 1, fs_amplitude=0.1, **OK)
        config = self.driver.config
        port = config["controllers"]["con1"]["fems"][1]["analog_outputs"][1]
        self.assertEqual(port, {"band": 1, "full_scale_power_dbm": -11,
                                "upconverters": {1: {"frequency": 4.2e9}}})
        element = config["elements"][name]
        self.assertEqual(element["MWInput"], {"port": ("con1", 1, 1), "upconverter": 1})
        self.assertEqual(element["intermediate_frequency"], 50000000)
        pulse = config["pulses"][element["operations"]["const"]]
        self.assertEqual(set(pulse["waveforms"]), {"I", "Q"})
        self.assertEqual(self.driver.stack, [("play", name, "const")])

    def test_unlisted_port_and_slot_refused(self):
        self.assertRefused(mw_channel=2)
        self.assertRefused(fem_slot=2)
        self.assertRefused(fem_slot=3)  # LF slot

    def test_required_arguments(self):
        for missing in ("fem_slot", "band", "upconverter_frequency_hz"):
            args = {**OK}
            args.pop(missing)
            with self.assertRaises(ValueError):
                self.driver.create_new_mw_elem(mw_channel=1, **args)

    def test_frequency_limits(self):
        self.assertRefused(upconverter_frequency_hz=3.9e9, if_frequency_hz=0)  # LO below window
        self.assertRefused(upconverter_frequency_hz=4.45e9, if_frequency_hz=100e6)  # LO+IF above
        self.assertRefused(upconverter_frequency_hz=4.05e9, if_frequency_hz=-100e6)  # LO-|IF|
        self.assertRefused(if_frequency_hz=401e6)  # driver IF cap
        self.assertRefused(band=2)  # 4.2 GHz is outside band 2
        self.assertRefused(band=4)
        self.assertRefused(upconverter_frequency_hz=4.2e9 + 0.5)  # not whole Hz

    def test_power_limits(self):
        # -11 dBm full scale, max -20 dBm: amplitude must keep peak <= -20 dBm.
        edge = 10 ** ((-20 + 11) / 20)
        self.driver.create_new_mw_elem(mw_channel=1, fs_amplitude=edge * 0.999, **OK)
        self.assertRefused(fs_amplitude=edge * 1.01)
        self.assertRefused(fs_amplitude=-edge * 1.01)
        self.assertRefused(full_scale_power_dbm=-10)  # above max(-20, -11)
        self.assertRefused(full_scale_power_dbm=-12)  # below hardware minimum
        self.assertRefused(full_scale_power_dbm=-10.5)
        self.assertRefused(pulse="arbitrary", length=16,
                           wave_function_i=[0.26] * 16, wave_function_q=[0.26] * 16)
        self.assertRefused(pulse="gauss", fs_amplitude=0.5)

    def test_iq_magnitude_and_full_scale(self):
        driver = OPX1000.Driver(mw_output_limits={(1, 1): {
            "min_frequency_hz": 4.0e9, "max_frequency_hz": 4.5e9, "max_power_dbm": 16}})
        driver.build_stack()
        with self.assertRaisesRegex(ValueError, "full scale"):
            driver.create_new_mw_elem(mw_channel=1, pulse="arbitrary", length=16,
                                      wave_function_i=[0.8] * 16, wave_function_q=[0.8] * 16, **OK)
        peak = 0.5
        driver.create_new_mw_elem(mw_channel=1, fs_amplitude=peak, full_scale_power_dbm=16, **OK)
        self.assertLessEqual(16 + 20 * log10(peak), 16)

    def test_port_settings_must_match_within_stack(self):
        self.driver.create_new_mw_elem(mw_channel=1, **OK)
        self.driver.create_new_mw_elem(mw_channel=1, **{**OK, "if_frequency_hz": -20e6})
        self.assertRefused(upconverter_frequency_hz=4.3e9)  # same upconverter, new LO
        # A second upconverter on the same port may use its own LO.
        self.driver.create_new_mw_elem(mw_channel=1, upconverter=2,
                                       **{**OK, "upconverter_frequency_hz": 4.3e9})

    def test_coupled_ports_need_compatible_bands(self):
        limits = {(1, 2): {"min_frequency_hz": 4.6e9, "max_frequency_hz": 4.8e9, "max_power_dbm": -20},
                  (1, 3): {"min_frequency_hz": 4.6e9, "max_frequency_hz": 4.8e9, "max_power_dbm": -20}}
        driver = OPX1000.Driver(mw_output_limits=limits)
        driver.build_stack()
        args = dict(fem_slot=1, upconverter_frequency_hz=4.7e9)
        driver.create_new_mw_elem(mw_channel=2, band=1, **args)
        with self.assertRaisesRegex(ValueError, "coupled"):
            driver.create_new_mw_elem(mw_channel=3, band=2, **args)

    def test_audit_catches_direct_config_edits(self):
        name = self.driver.set_mw_pulse("const", 1, fs_amplitude=0.1, **OK)
        wave = self.driver.config["pulses"][name + "_pulse"]["waveforms"]["I"]
        self.driver.config["waveforms"][wave]["sample"] = 0.9
        with self.assertRaisesRegex(ValueError, "max_power_dbm"):
            self.driver.build_program()
        self.driver.config["waveforms"][wave]["sample"] = 0.1
        self.driver.config["elements"][name]["intermediate_frequency"] = 350e6
        with self.assertRaisesRegex(ValueError, "window"):
            self.driver.build_program()

    def test_audit_rejects_unsafe_hardware_config(self):
        config = OPX1000Config.make_config()
        config["controllers"]["con1"]["fems"][1]["analog_outputs"][1] = {
            "band": 1, "full_scale_power_dbm": 16, "upconverters": {1: {"frequency": 4.2e9}}}
        with self.assertRaises(ValueError):
            OPX1000.Driver(hardware_config=config, mw_output_limits=deepcopy(LIMITS))
        with self.assertRaisesRegex(ValueError, "max_power_dbm"):
            OPX1000.Driver(hardware_config=config,  # port 1 listed, but at 0 dBm
                           mw_output_limits={(1, 1): dict(LIMITS[(1, 1)], max_power_dbm=0)})
        with self.assertRaisesRegex(ValueError, "not enabled"):
            OPX1000.Driver(hardware_config=config)  # shipped limits: port 1 is not listed
        unlisted = OPX1000Config.make_config()
        unlisted["controllers"]["con1"]["fems"][1]["analog_outputs"][2] = {
            "band": 1, "full_scale_power_dbm": -11, "upconverters": {1: {"frequency": 4.2e9}}}
        with self.assertRaisesRegex(ValueError, "not enabled"):
            OPX1000.Driver(hardware_config=unlisted)
        # MW inputs are allowed now (readout), but only complete, valid ones.
        config = OPX1000Config.make_config()
        config["controllers"]["con1"]["fems"][1]["analog_inputs"] = {1: {}}
        with self.assertRaisesRegex(ValueError, "band"):
            OPX1000.Driver(hardware_config=config, mw_output_limits=deepcopy(LIMITS))
        config["controllers"]["con1"]["fems"][1]["digital_outputs"] = {}
        with self.assertRaisesRegex(ValueError, "digital ports"):
            OPX1000.Driver(hardware_config=config, mw_output_limits=deepcopy(LIMITS))

    def test_bad_allowlist_entries_refused(self):
        for bad in ({"min_frequency_hz": 4e9, "max_frequency_hz": 11e9, "max_power_dbm": -20},
                    {"min_frequency_hz": 4e9, "max_frequency_hz": 4.5e9, "max_power_dbm": 20},
                    {"min_frequency_hz": 4e9, "max_frequency_hz": 4.5e9},
                    {"min_frequency_hz": 4.5e9, "max_frequency_hz": 4e9, "max_power_dbm": -20}):
            driver = OPX1000.Driver(mw_output_limits={(1, 1): bad})
            driver.build_stack()
            with self.assertRaises(ValueError):
                driver.create_new_mw_elem(mw_channel=1, **OK)

    def test_mw_elements_cannot_be_played_as_lf(self):
        with self.assertRaisesRegex(ValueError, "create_new_mw_elem"):
            self.driver.create_new_ao_elem(ao_channel=1, fem_slot=1)

    def test_real_sdk_builds_mw_program(self):
        try:
            import qm  # noqa: F401
        except ImportError:
            self.skipTest("qm-qua SDK not installed")
        self.driver.set_mw_pulse("gauss", 1, fs_amplitude=0.1, **OK)
        self.driver.build_program()


if __name__ == "__main__":
    unittest.main()
