"""Offline tests of MW I/Q pairs (use case 2): MW slot 2 outputs 6 (I) and 7 (Q) driving
the mm-wave upconverter's I/Q mixer at ~6 GHz, the Q output turned by a phase and scaled
by a gain trim, and readout through MW input 1. Nothing is contacted."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from pylabnet.hardware.quantum_machines import OPX1000  # noqa: E402

SLOT, I_CH, Q_CH, INPUT = 2, 6, 7, 1
WINDOW = {"min_frequency_hz": 5.5e9, "max_frequency_hz": 6.5e9, "max_power_dbm": 0}
LIMITS = {(SLOT, I_CH): WINDOW, (SLOT, Q_CH): WINDOW}
LO = 6.0e9


def pair_kwargs(**extra):
    kwargs = dict(fem_slot=SLOT, band=2, upconverter_frequency_hz=LO, if_frequency_hz=50e6,
                  fs_amplitude=0.25, length=400)
    kwargs.update(extra)
    return kwargs


class PairTests(unittest.TestCase):
    def setUp(self):
        self.d = OPX1000.Driver("opx", mw_output_limits=LIMITS)
        self.d.build_stack()

    def waves(self, element, operation):
        names = self.d.config["pulses"][self.d.config["elements"][element]["operations"][operation]]["waveforms"]
        return self.d.config["waveforms"][names["I"]], self.d.config["waveforms"][names["Q"]]

    def test_q_output_is_turned_by_the_phase_and_gain(self):
        pair = self.d.create_new_mw_iq_pair(I_CH, Q_CH, phase_deg=90, q_gain=0.9, **pair_kwargs())
        i_el, q_el = self.d._mw_pairs[pair]
        self.assertEqual(self.waves(i_el, "const"), ({"type": "constant", "sample": 0.25},
                                                     {"type": "constant", "sample": 0.0}))
        q_i, q_q = self.waves(q_el, "const")
        self.assertAlmostEqual(q_i["sample"], 0.0)
        self.assertAlmostEqual(q_q["sample"], 0.225)
        ports = self.d.config["controllers"]["con1"]["fems"][SLOT]["analog_outputs"]
        self.assertEqual(set(ports), {I_CH, Q_CH})

    def test_any_phase_trim_and_gaussian(self):
        pair = self.d.create_new_mw_iq_pair(I_CH, Q_CH, pulse="gauss", phase_deg=87.5, q_gain=1.05,
                                            **pair_kwargs(length=40))
        _, q_el = self.d._mw_pairs[pair]
        q_i, q_q = self.waves(q_el, "gauss")
        peak = max(abs(complex(a, b)) for a, b in zip(q_i["samples"], q_q["samples"]))
        self.assertAlmostEqual(peak, 0.25 * 1.05)

    def test_pair_operations_act_on_both_outputs_in_step(self):
        pair = self.d.create_new_mw_iq_pair(I_CH, Q_CH, **pair_kwargs())
        i_el, q_el = self.d._mw_pairs[pair]
        self.d.loop_start(3, label="f")
        self.d.set_mw_frequency(pair, [40e6, 50e6, 60e6], loop="f")
        self.d.play_mw(pair, amplitude_scale=0.5)
        self.d.delay(100, pair)
        self.d.loop_end()
        ops = [op[:2] for op in self.d.stack]
        self.assertEqual(ops, [("loop_start", "f"), ("align", (i_el, q_el)), ("mw_frequency", i_el),
                               ("mw_frequency", q_el), ("align", (i_el, q_el)), ("mw_play", i_el),
                               ("mw_play", q_el), ("wait", 25), ("loop_end", "f")])
        self.assertTrue(self.d.build_program())

    def test_readout_pair(self):
        pair = self.d.create_new_mw_iq_pair(I_CH, Q_CH, readout_input=INPUT, time_of_flight=400, **pair_kwargs())
        i_el, q_el = self.d._mw_pairs[pair]
        self.assertIn("MWOutput", self.d.config["elements"][i_el])
        self.d.loop_start(10, label="avg", average=True)
        self.d.measure_mw(pair, "cavity")
        self.d.loop_end()
        kinds = [op[0] for op in self.d.stack]
        self.assertEqual(kinds, ["loop_start", "align", "mw_play", "mw_measure", "loop_end"])
        self.assertEqual(self.d._result_specs["cavity"]["element"], i_el)
        self.assertTrue(self.d.build_program())

    def test_refusals_leave_the_config_unchanged(self):
        before = (dict(self.d.config["elements"]), dict(self.d.elem_counters))
        with self.assertRaises(ValueError):  # Q output not in the allowlist
            OPX1000.Driver("opx", mw_output_limits={(SLOT, I_CH): WINDOW}).create_new_mw_iq_pair(
                I_CH, Q_CH, **pair_kwargs())
        with self.assertRaises(ValueError):  # the trimmed Q peak reaches full scale
            self.d.create_new_mw_iq_pair(I_CH, Q_CH, q_gain=2.0, **pair_kwargs(fs_amplitude=0.6))
        self.assertEqual((dict(self.d.config["elements"]), dict(self.d.elem_counters)), before)
        with self.assertRaises(ValueError):
            self.d.create_new_mw_iq_pair(I_CH, I_CH, **pair_kwargs())
        with self.assertRaises(ValueError):
            self.d.create_new_mw_iq_pair(I_CH, Q_CH, pulse="gauss", readout_input=INPUT, **pair_kwargs())

    def test_refused_pair_operations_queue_nothing(self):
        pair = self.d.create_new_mw_iq_pair(I_CH, Q_CH, readout_input=INPUT, time_of_flight=400,
                                            **pair_kwargs())
        self.d.loop_start(3, label="f")
        before = list(self.d.stack)
        with self.assertRaisesRegex(ValueError, "list"):  # one value, but loop= given
            self.d.measure_mw(pair, "cavity", amplitude_scale=0.5, loop="f")
        with self.assertRaisesRegex(ValueError, "list"):
            self.d.set_mw_frequency(pair, 40e6, loop="f")
        with self.d.for_("i", 0, 2):
            with self.assertRaisesRegex(ValueError, "for_"):
                self.d.measure_mw(pair, "cavity")
        self.assertEqual(self.d.stack, before + [("for_start", "i", 0, 2, 1), ("for_end", "i")])
        self.assertNotIn("cavity", self.d._result_specs)

    def test_server_creates_pairs(self):
        from unittest.mock import Mock
        from pylabnet.network.client_server.OPX1000 import Service
        service = Service()
        module = Mock()
        service.assign_module(module)
        service.exposed_create_new_mw_iq_pair(i_channel=I_CH, q_channel=Q_CH, fem_slot=SLOT)
        module.create_new_mw_iq_pair.assert_called_once_with(i_channel=I_CH, q_channel=Q_CH, fem_slot=SLOT)

    def test_shipped_config_does_not_enable_the_mm_wave_ports(self):
        d = OPX1000.Driver("opx")
        d.build_stack()
        with self.assertRaises(ValueError):
            d.create_new_mw_iq_pair(I_CH, Q_CH, **pair_kwargs())


if __name__ == "__main__":
    unittest.main()
