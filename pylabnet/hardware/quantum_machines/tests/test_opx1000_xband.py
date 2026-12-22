"""Offline tests of the general X-band qubit layout (use case 1): qubit drive and readout
on ONE MW-FEM output, one upconverter each, measured on one MW input; and the programs of
the time-domain experiments (T1, time Rabi, echo) built from loop_start, play_mw,
delay and measure_mw. Programs are built locally (qm-qua); nothing is contacted."""

from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import MagicMock, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from pylabnet.hardware.quantum_machines import OPX1000  # noqa: E402
from pylabnet.network.client_server.OPX1000 import Client, Service  # noqa: E402

SLOT, PORT, INPUT = 1, 1, 1
# A made-up window for the test only; real windows are set in OPX1000Config.mw_output_limits.
LIMITS = {(SLOT, PORT): {"min_frequency_hz": 6.6e9, "max_frequency_hz": 8.4e9, "max_power_dbm": 0}}
READOUT_LO, DRIVE_LO = 8.0e9, 7.0e9
TAUS_NS = [16, 100, 1000, 10000]


def qua_text(driver):
    from qm import generate_qua_script, QuantumMachinesManager
    QuantumMachinesManager.set_capabilities_offline()
    return generate_qua_script(driver.build_program(), driver.config)


class OnePortTests(unittest.TestCase):
    def setUp(self):
        self.d = OPX1000.Driver("opx", mw_output_limits=LIMITS)
        self.d.build_stack()
        self.readout = self.d.create_new_mw_readout_elem(
            PORT, INPUT, fem_slot=SLOT, band=3, upconverter_frequency_hz=READOUT_LO,
            if_frequency_hz=150e6, fs_amplitude=0.1, length=1000, time_of_flight=280, upconverter=1)
        self.drive = self.d.create_new_mw_elem(
            "const", PORT, fem_slot=SLOT, band=3, upconverter_frequency_hz=DRIVE_LO,
            if_frequency_hz=-120e6, fs_amplitude=0.2, length=40, upconverter=2)

    def test_both_on_one_port(self):
        fem = self.d.config["controllers"]["con1"]["fems"][SLOT]
        self.assertEqual(set(fem["analog_outputs"]), {PORT})
        self.assertEqual(fem["analog_outputs"][PORT]["upconverters"],
                         {1: {"frequency": READOUT_LO}, 2: {"frequency": DRIVE_LO}})
        self.assertEqual(fem["analog_inputs"][INPUT]["downconverter_frequency"], READOUT_LO)
        self.assertEqual(self.d.config["elements"][self.drive]["MWInput"], {"port": ("con1", SLOT, PORT), "upconverter": 2})

    def test_one_port_shares_band_and_full_scale(self):
        with self.assertRaises(ValueError):  # band 2 on a band-3 port
            self.d.create_new_mw_elem("const", PORT, fem_slot=SLOT, band=2, upconverter_frequency_hz=7.0e9,
                                      upconverter=2)
        with self.assertRaises(ValueError):  # upconverter 2 is already at DRIVE_LO
            self.d.create_new_mw_elem("const", PORT, fem_slot=SLOT, band=3, upconverter_frequency_hz=7.2e9,
                                      upconverter=2)

    def t1(self):
        self.d.loop_start(50, label="avg", average=True)
        self.d.loop_start(len(TAUS_NS), label="tau")
        self.d.play_mw(self.drive)
        self.d.delay(TAUS_NS, [self.drive], loop="tau")
        self.d.align(self.drive, self.readout)
        self.d.measure_mw(self.readout, "t1")
        self.d.loop_end()
        self.d.loop_end()

    def test_t1_program(self):
        self.t1()
        text = qua_text(self.d)
        self.assertIn("declare(int, value=[4, 25, 250, 2500])", text)  # the waits, in 4 ns cycles
        self.assertIn('buffer(4).average().save("t1__I")', text.replace("'", '"'))
        self.assertEqual(self.d._result_specs["t1"]["shape"], [len(TAUS_NS)])

    def test_time_rabi_program(self):
        self.d.loop_start(len(TAUS_NS), label="len")
        self.d.play_mw(self.drive, duration_ns=TAUS_NS, loop="len")
        self.d.align(self.drive, self.readout)
        self.d.measure_mw(self.readout, "rabi")
        self.d.loop_end()
        text = qua_text(self.d)
        self.assertIn("duration=", text)
        self.assertIn("declare(int, value=[4, 25, 250, 2500])", text)

    def test_echo_and_amplitude_with_fixed_duration(self):
        half = [t // 2 for t in (32, 200, 2000)]
        self.d.loop_start(3, label="tau")
        self.d.play_mw(self.drive, amplitude_scale=0.5)
        self.d.delay(half, [self.drive], loop="tau")
        self.d.play_mw(self.drive)
        self.d.delay(half, [self.drive], loop="tau")
        self.d.play_mw(self.drive, amplitude_scale=0.5, duration_ns=80)
        self.d.align()
        self.d.measure_mw(self.readout, "echo")
        self.d.loop_end()
        self.assertTrue(qua_text(self.d))

    def test_refusals(self):
        self.d.loop_start(2, label="x")
        with self.assertRaises(ValueError):
            self.d.delay([16, 20, 24], loop="x")  # wrong count
        with self.assertRaises(ValueError):
            self.d.delay(100, loop="x")  # loop with one value
        with self.assertRaises(ValueError):
            self.d.play_mw(self.drive, loop="x")  # nothing per iteration
        with self.assertRaises(ValueError):
            self.d.play_mw(self.drive, duration_ns=[10, 20], loop="x")  # < 16 ns
        shaped = self.d.create_new_mw_elem("gauss", PORT, fem_slot=SLOT, band=3, upconverter_frequency_hz=DRIVE_LO,
                                           if_frequency_hz=-120e6, length=40, upconverter=2)
        with self.assertRaises(ValueError):
            self.d.play_mw(shaped, duration_ns=80)  # shaped pulses can't be stretched

    def test_record_of_variable_steps(self):
        self.t1()
        self.d.qmm = MagicMock()
        self.d.qmm.open_qm.return_value.execute.return_value = Mock(id="j")
        self.d.execute(wait=False)
        record = self.d.get_sequence_record()
        body = record["program"][0]["body"][0]["body"]
        self.assertEqual(body[1], {"op": "wait", "elements": [self.drive], "duration_ns": None, "static": False})
        self.assertEqual(record["elements"][self.drive], {"kind": "mw", "slot": SLOT, "port": PORT})


class ClientTests(unittest.TestCase):
    def test_lists_reach_the_driver(self):
        driver = OPX1000.Driver("opx", mw_output_limits=LIMITS)
        service = Service()
        service.assign_module(driver)
        client = Client.__new__(Client)
        client._service = service
        client.build_stack()
        drive = client.create_new_mw_elem("const", PORT, fem_slot=SLOT, band=3, upconverter_frequency_hz=DRIVE_LO,
                                          if_frequency_hz=-120e6, length=40)
        client.loop_start(2, label="x")
        client.play_mw(drive, duration_ns=[16, 32], loop="x")
        client.delay([100, 200], [drive], loop="x")
        client.loop_end()
        self.assertEqual(driver.stack[1][5], [4, 8])
        self.assertEqual(driver.stack[2], ("wait_var", [25, 50], (drive,), "x"))
        self.assertIsInstance(pickle.dumps(driver.stack), bytes)


if __name__ == "__main__":
    unittest.main()
