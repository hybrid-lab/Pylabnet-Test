"""Finite LF-FEM analog I/O driver derived from the sequence structure in OPX.py.

Config/stack creation needs only Python's standard library. QUA program building
and execution import qm-qua lazily. No connection is made by the constructor.
"""

from collections import defaultdict
from copy import deepcopy
from math import exp, isfinite
from numbers import Integral

from . import OPX1000Config as opx_cfg


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError("{} must be an integer >= {}".format(name, minimum))
    return int(value)


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError("{} must be a finite number".format(name))
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a finite number".format(name)) from None
    if not isfinite(value):
        raise ValueError("{} must be a finite number".format(name))
    return value


def _duration_ns(value):
    value = _integer(value, "duration in ns", minimum=16)
    if value % 4:
        raise ValueError("Duration must be a multiple of 4 ns")
    return value


def _qua():
    try:
        from qm import qua
    except ImportError as exc:
        raise ImportError(
            "QUA program building requires qm-qua. Config/stack creation works "
            "without it; see OPX1000_README.md for environment setup."
        ) from exc
    return qua


def _port_refs(value):
    """Yield every (controller, slot, port) reference found inside an element."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _port_refs(item)
    elif isinstance(value, (tuple, list)):
        if (len(value) == 3 and isinstance(value[0], str)
                and isinstance(value[1], Integral) and isinstance(value[2], Integral)):
            yield value[0], int(value[1]), int(value[2])
        else:
            for item in value:
                yield from _port_refs(item)


def _claimed_config(config):
    """Return a copy of config that declares only the FEMs its elements use.

    Opening a QM claims every port declared under "controllers", so a job built
    from the full config would lock both LF-FEMs even if it only uses one.
    Dropping unused FEMs (and controllers) leaves them free for other QMs.
    """
    config = deepcopy(config)
    used = defaultdict(set)
    for element in config.get("elements", {}).values():
        for controller, slot, _ in _port_refs(element):
            used[controller].add(slot)
    controllers = config.get("controllers", {})
    for controller in list(controllers):
        if controller not in used:
            del controllers[controller]
            continue
        fems = controllers[controller].get("fems")
        if fems is None:
            continue
        missing = used[controller] - set(fems)
        if missing:
            raise ValueError("Elements reference undeclared FEM slot(s) {} on {}".format(
                sorted(missing), controller
            ))
        for slot in list(fems):
            if slot not in used[controller]:
                del fems[slot]
    if not controllers:
        raise ValueError("No element references a controller port; nothing to claim")
    return config


class Driver:
    def __init__(
        self, device_name="OPX1000", logger=None, dummy=False, *,
        qop_ip=None, cluster_name=None, hardware_config=None,
    ):
        self.dev = device_name
        self.log = None
        if logger is not None:
            from pylabnet.utils.logging.logger import LogHandler
            self.log = LogHandler(logger=logger)
        self.dummy = dummy
        self.qop_ip = opx_cfg.qop_ip if qop_ip is None else qop_ip
        self.cluster_name = opx_cfg.cluster_name if cluster_name is None else cluster_name
        self._base_config = deepcopy(
            opx_cfg.config if hardware_config is None else hardware_config
        )
        self.config = deepcopy(self._base_config)
        self.elem_counters = defaultdict(int)
        self.elems = []
        self.stack = []
        self.adding_to_stack = False
        self.qmm = None
        self.qm = None
        self.job = None
        self._result_specs = {}
        self._last_result_specs = {}
        self._result_job = None

    def build_stack(self):
        """Start a fresh sequence, resetting generated definitions and counters.

        Does not stop an already submitted hardware job. Any custom persistent
        definitions must be supplied in hardware_config at construction time.
        """
        self.config = deepcopy(self._base_config)
        self.elem_counters.clear()
        self.elems = []
        self.stack = []
        self._result_specs = {}
        self.adding_to_stack = True

    def _require_stack(self):
        if not self.adding_to_stack:
            raise RuntimeError("Call build_stack() before queuing operations")

    def create_new_ao_elem(
        self, pulse="const", ao_channel=None, amplitude=opx_cfg.default_amplitude,
        length=opx_cfg.default_length, wave_function=None,
        frequency=opx_cfg.default_frequency, gauss_sd=None, *,
        fem_slot=opx_cfg.default_fem_slot, controller=opx_cfg.default_controller,
    ):
        """Create an LF AO element plus pulse/waveform; return its unique name.

        ao_channel: physical LF output port (1-8); fem_slot: chassis slot (3/4).
        length and gauss_sd: ns. frequency: MHz, converted to integer Hz in QUA.
        amplitude: volts for const/gauss. For arbitrary, wave_function contains
        absolute voltage samples (amplitude is unused), one sample/ns at 1 GS/s.
        Gaussian endpoints are zero and its sampled peak equals amplitude.
        This first skeleton supports 1 GS/s LF ports; MW output is separate.
        """
        channel = _integer(ao_channel, "ao_channel")
        slot = _integer(fem_slot, "fem_slot")
        try:
            controller_config = self.config["controllers"][controller]
            fem = controller_config["fems"][slot]
        except KeyError:
            raise ValueError("Unknown controller/FEM: {} slot {}".format(controller, slot)) from None
        if controller_config.get("type") != "opx1000":
            raise ValueError("Controller must be configured as opx1000")
        if fem["type"] != "LF":
            raise ValueError("DC/AO creation requires an LF-FEM; MWInput is not supported")
        if channel not in range(1, 9) or channel not in fem.get("analog_outputs", {}):
            raise ValueError("ao_channel must select a configured LF output port 1-8")
        port_config = fem["analog_outputs"][channel]
        if port_config.get("sampling_rate", 1e9) != 1e9:
            raise ValueError("This skeleton supports 1 GS/s LF ports only")
        mode = port_config.get("output_mode", "direct")
        if mode not in ("direct", "amplified"):
            raise ValueError("LF output_mode must be direct or amplified")
        length = _duration_ns(length)
        frequency_hz = _finite(frequency, "frequency in MHz") * 1e6
        if not frequency_hz.is_integer() or abs(frequency_hz) >= 500e6:
            raise ValueError("Frequency must resolve to integer Hz with magnitude < 500 MHz")
        if mode == "amplified" and abs(frequency_hz) > 330e6:
            raise ValueError("Amplified LF output bandwidth is limited to 330 MHz")

        if pulse == "const":
            samples = [_finite(amplitude, "amplitude")]
            waveform = {"type": "constant", "sample": samples[0]}
        elif pulse == "gauss":
            amplitude = _finite(amplitude, "amplitude")
            sigma = length / 5 if gauss_sd is None else _finite(gauss_sd, "gauss_sd")
            if sigma <= 0:
                raise ValueError("gauss_sd must be positive")
            center = (length - 1) / 2
            envelope = [exp(-0.5 * ((i - center) / sigma) ** 2) for i in range(length)]
            edge = envelope[0]
            span = max(envelope) - edge
            if span <= 0:
                raise ValueError("gauss_sd cannot be represented at this pulse length")
            samples = [amplitude * ((value - edge) / span) for value in envelope]
            waveform = {"type": "arbitrary", "samples": samples}
        elif pulse == "arbitrary":
            if wave_function is None:
                raise ValueError("Arbitrary pulses require wave_function voltage samples")
            samples = [_finite(value, "wave_function sample") for value in wave_function]
            if len(samples) != length:
                raise ValueError("At 1 GS/s, wave_function needs exactly length samples")
            waveform = {"type": "arbitrary", "samples": samples}
        else:
            raise ValueError("pulse must be const, gauss, or arbitrary")

        limit = 2.5 if mode == "amplified" else 0.5
        offset = _finite(port_config.get("offset", 0.0), "port offset")
        low, high = min(samples), max(samples)
        if frequency_hz:
            # Modulation can swing either way, even for a positive envelope.
            high = max(abs(value) for value in samples)
            low = -high
        if (min(samples) < -limit or max(samples) >= limit
                or low + offset < -limit or high + offset >= limit):
            raise ValueError("Waveform plus offset exceeds LF {} range [-{}, {}) V".format(
                mode, limit, limit
            ))

        key = (controller, slot, channel)
        while True:
            self.elem_counters[key] += 1
            name = "ao_{}_fem{}_ch{}_{}".format(
                controller, slot, channel, self.elem_counters[key]
            )
            pulse_name, waveform_name = name + "_pulse", name + "_wf"
            if (name not in self.config["elements"]
                    and pulse_name not in self.config["pulses"]
                    and waveform_name not in self.config["waveforms"]):
                break
        self.config["elements"][name] = {
            "singleInput": {"port": (controller, slot, channel)},
            "intermediate_frequency": int(frequency_hz),
            "operations": {pulse: pulse_name},
        }
        self.config["pulses"][pulse_name] = {
            "operation": "control", "length": length,
            "waveforms": {"single": waveform_name},
        }
        self.config["waveforms"][waveform_name] = waveform
        self.elems.append(name)
        return name

    def set_ao_voltage(
        self, pulse=None, ao_channel=None, element=None,
        amplitude=opx_cfg.default_amplitude, length=opx_cfg.default_length,
        wave_function=None, frequency=opx_cfg.default_frequency, gauss_sd=None, *,
        fem_slot=opx_cfg.default_fem_slot, controller=opx_cfg.default_controller,
    ):
        """Queue ONE finite pulse; return its element name.

        An existing element uses its configured operation/waveform/duration.
        Creation parameters apply only when element is None. Calls on different
        elements may overlap; use align()/delay() for explicit synchronization.
        """
        self._require_stack()
        if element is None:
            pulse = "const" if pulse is None else pulse
            element = self.create_new_ao_elem(
                pulse=pulse, ao_channel=ao_channel, amplitude=amplitude,
                length=length, wave_function=wave_function, frequency=frequency,
                gauss_sd=gauss_sd, fem_slot=fem_slot, controller=controller,
            )
        return self._queue_play(element, pulse)

    def _queue_play(self, element, pulse):
        if element not in self.config["elements"]:
            raise ValueError("Unknown element: {}".format(element))
        operations = self.config["elements"][element]["operations"]
        if pulse is None:
            if len(operations) != 1:
                raise ValueError("Specify pulse when an element has multiple operations")
            pulse = next(iter(operations))
        if pulse not in operations:
            raise ValueError("Element has no operation named {}".format(pulse))
        self.stack.append(("play", element, pulse))
        return element

    def pulse_train(
        self, ao_channel, pulse_count, period_ns, amplitude=opx_cfg.default_amplitude,
        length=opx_cfg.default_length, *, fem_slot=opx_cfg.default_fem_slot,
        controller=opx_cfg.default_controller,
    ):
        """Queue a finite constant-pulse train in QUA strict timing.

        Period and high time are ns. The low interval must be zero or >=16 ns,
        and a multiple of 4 ns. Includes a final low interval. Repeats happen
        on hardware; no Python/RPC loop determines the pulse spacing.
        """
        self._require_stack()
        pulse_count = _integer(pulse_count, "pulse_count")
        period_ns, length = _duration_ns(period_ns), _duration_ns(length)
        gap = period_ns - length
        if pulse_count > 2**31 - 1 or period_ns // 4 > 2**31 - 1:
            raise ValueError("Train exceeds the QUA integer range")
        if gap < 0 or (gap and gap < 16):
            raise ValueError("period_ns must exceed length by >=16 ns, or equal length")
        element = self.create_new_ao_elem(
            "const", ao_channel=ao_channel, amplitude=amplitude, length=length,
            frequency=0, fem_slot=fem_slot, controller=controller,
        )
        self.stack.append(("pulse_train", element, pulse_count, gap // 4))
        return element

    # ---- MW-FEM output and readout ----------------------------------------------
    # MW amplitudes are fractions of full scale (|I + jQ| < 1), NOT volts. The power
    # they map to is set per port by full_scale_power_dbm (10 dBm full scale gives
    # 1 V peak into 50 ohm; voltage scales linearly with amplitude). Nothing MW has a
    # default: after build_stack(), configure every MW port the sequence uses, then
    # create elements on it. build_stack() clears the MW port settings again.

    def _mw_fem(self, fem_slot, controller):
        slot = _integer(fem_slot, "fem_slot")
        try:
            control = self.config["controllers"][controller]
            fem = control["fems"][slot]
        except KeyError:
            raise ValueError("Unknown controller/FEM: {} slot {}".format(controller, slot)) from None
        if control.get("type") != "opx1000" or fem.get("type") != "MW":
            raise ValueError("fem_slot {} is not an OPX1000 MW-FEM".format(slot))
        return slot, fem

    @staticmethod
    def _mw_port_band(fem, kind, port):
        ports = fem.get("analog_outputs" if kind == "out" else "analog_inputs", {})
        return ports.get(port, {}).get("band")

    def _check_mw_band_and_coupling(self, fem, kind, port, band, frequency_hz, what):
        if band not in opx_cfg.mw_bands_hz:
            raise ValueError("band must be one of {}".format(sorted(opx_cfg.mw_bands_hz)))
        low, high = opx_cfg.mw_bands_hz[band]
        frequency_hz = _finite(frequency_hz, what)
        if not low <= frequency_hz <= high:
            raise ValueError("{} {:g} Hz is outside band {} ({:g}-{:g} Hz)".format(
                what, frequency_hz, band, low, high
            ))
        for first, second in opx_cfg.mw_coupled_ports:
            if (kind, port) in (first, second):
                partner = second if (kind, port) == first else first
                other = self._mw_port_band(fem, *partner)
                if other is not None and other != band and {band, other} != {1, 3}:
                    raise ValueError(
                        "MW {} {} is coupled to {} {} (band {}); coupled ports must share "
                        "a band or be bands 1 and 3".format(kind, port, partner[0], partner[1], other)
                    )
        return frequency_hz

    def configure_mw_output(
        self, mw_port, *, band, upconverter_frequency, full_scale_power_dbm, fem_slot,
        controller=opx_cfg.default_controller, delay=0,
    ):
        """Set one MW-FEM analog output's band, LO (Hz) and full-scale power (dBm).

        Required before any MW element uses the port; there are no defaults.
        Applies to every element on the port and only to the current sequence:
        build_stack() clears it. A port can be configured once per sequence.
        Full-scale power is -11..16 dBm in 1 dB steps; start low.
        """
        self._require_stack()
        slot, fem = self._mw_fem(fem_slot, controller)
        port = _integer(mw_port, "mw_port")
        if port not in range(1, 9):
            raise ValueError("mw_port must be an MW-FEM analog output 1-8")
        outputs = fem.setdefault("analog_outputs", {})
        if port in outputs:
            raise ValueError("MW output {} on slot {} is already configured in this "
                             "sequence; call build_stack() to start over".format(port, slot))
        frequency = self._check_mw_band_and_coupling(
            fem, "out", port, band, upconverter_frequency, "upconverter_frequency"
        )
        low, high = opx_cfg.mw_full_scale_power_dbm_range
        power = _integer(full_scale_power_dbm, "full_scale_power_dbm", minimum=low)
        if power > high:
            raise ValueError("full_scale_power_dbm must be {}..{} dBm".format(low, high))
        outputs[port] = {
            "sampling_rate": 1e9, "band": band, "full_scale_power_dbm": power,
            "upconverter_frequency": frequency, "delay": _integer(delay, "delay", minimum=0),
        }

    def configure_mw_input(
        self, mw_input, *, band, downconverter_frequency, fem_slot,
        controller=opx_cfg.default_controller,
    ):
        """Set one MW-FEM analog input's band and downconverter LO (Hz).

        Required before measure_mw_iq() reads the input; there are no defaults.
        Cleared by build_stack(). For a readout tone at upconverter + IF to land at
        the demodulation IF, use the same LO as the readout output port.
        """
        self._require_stack()
        slot, fem = self._mw_fem(fem_slot, controller)
        port = _integer(mw_input, "mw_input")
        if port not in (1, 2):
            raise ValueError("mw_input must be an MW-FEM analog input 1 or 2")
        inputs = fem.setdefault("analog_inputs", {})
        if port in inputs:
            raise ValueError("MW input {} on slot {} is already configured in this "
                             "sequence; call build_stack() to start over".format(port, slot))
        frequency = self._check_mw_band_and_coupling(
            fem, "in", port, band, downconverter_frequency, "downconverter_frequency"
        )
        other = inputs.get(3 - port)
        if other is not None and abs(other["downconverter_frequency"] - frequency) < 10e6:
            raise ValueError("The two MW inputs' downconverter frequencies must differ by >=10 MHz")
        inputs[port] = {
            "sampling_rate": 1e9, "band": band, "downconverter_frequency": frequency,
        }

    def _mw_output_port(self, fem, slot, port):
        port = _integer(port, "mw_port")
        config = fem.get("analog_outputs", {}).get(port)
        if config is None:
            raise ValueError("Configure MW output {} on slot {} with configure_mw_output() "
                             "first; MW ports have no default settings".format(port, slot))
        return port, config

    @staticmethod
    def _mw_intermediate_frequency(frequency, lo_hz, band):
        frequency_hz = _finite(frequency, "frequency in MHz") * 1e6
        if not frequency_hz.is_integer():
            raise ValueError("Frequency must resolve to integer Hz")
        if abs(frequency_hz) > opx_cfg.mw_max_if_hz:
            raise ValueError("MW intermediate frequency must be within +/-{:g} MHz of the LO".format(
                opx_cfg.mw_max_if_hz / 1e6
            ))
        low, high = opx_cfg.mw_bands_hz[band]
        if not low <= lo_hz + frequency_hz <= high:
            raise ValueError("LO + IF = {:g} Hz is outside band {}".format(lo_hz + frequency_hz, band))
        return int(frequency_hz)

    @staticmethod
    def _mw_samples(pulse, amplitude, length, gauss_sd, wave_function, wave_function_q):
        """Return I and Q sample lists in fractions of full scale (|I + jQ| < 1)."""
        if pulse in ("const", "gauss"):
            if amplitude is None:
                raise ValueError("MW amplitude has no default; pass a fraction of full scale")
            amplitude = _finite(amplitude, "amplitude")
            if pulse == "const":
                i_samples = [amplitude]
            else:
                sigma = length / 5 if gauss_sd is None else _finite(gauss_sd, "gauss_sd")
                if sigma <= 0:
                    raise ValueError("gauss_sd must be positive")
                center = (length - 1) / 2
                envelope = [exp(-0.5 * ((i - center) / sigma) ** 2) for i in range(length)]
                edge, span = envelope[0], max(envelope) - envelope[0]
                if span <= 0:
                    raise ValueError("gauss_sd cannot be represented at this pulse length")
                i_samples = [amplitude * ((value - edge) / span) for value in envelope]
            q_samples = [0.0] * len(i_samples)
        elif pulse == "arbitrary":
            if wave_function is None:
                raise ValueError("Arbitrary MW pulses require wave_function I samples")
            i_samples = [_finite(value, "wave_function sample") for value in wave_function]
            q_samples = ([0.0] * len(i_samples) if wave_function_q is None else
                         [_finite(value, "wave_function_q sample") for value in wave_function_q])
            if len(i_samples) != length or len(q_samples) != length:
                raise ValueError("At 1 GS/s, wave_function(_q) need exactly length samples")
        else:
            raise ValueError("pulse must be const, gauss, or arbitrary")
        if max((i * i + q * q) ** 0.5 for i, q in zip(i_samples, q_samples)) >= 1:
            raise ValueError("MW amplitude |I + jQ| must be < 1 (fraction of full scale)")
        return i_samples, q_samples

    @staticmethod
    def _waveform(samples):
        if len(samples) == 1:
            return {"type": "constant", "sample": samples[0]}
        return {"type": "arbitrary", "samples": samples}

    def _unique_name(self, key, prefix, suffixes):
        while True:
            self.elem_counters[key] += 1
            name = "{}_{}".format(prefix, self.elem_counters[key])
            taken = (name in self.config["elements"]
                     or any(name + s in self.config["pulses"] for s in suffixes)
                     or any(name + s in self.config["waveforms"] for s in suffixes))
            if not taken:
                return name

    def create_new_mw_elem(
        self, pulse="const", mw_port=None, amplitude=None, length=opx_cfg.default_length,
        wave_function=None, frequency=0.0, gauss_sd=None, *, fem_slot,
        controller=opx_cfg.default_controller, wave_function_q=None,
    ):
        """Create an MW-FEM output element plus I/Q pulse; return its unique name.

        mw_port: MW output 1-8, configured first with configure_mw_output().
        amplitude: fraction of full scale for const/gauss (required, no default).
        frequency: IF in MHz relative to the port's upconverter LO (|IF| <= 400 MHz).
        Arbitrary pulses take I samples (wave_function) and optional Q samples.
        length and gauss_sd are ns.
        """
        slot, fem = self._mw_fem(fem_slot, controller)
        port, port_config = self._mw_output_port(fem, slot, mw_port)
        length = _duration_ns(length)
        if_hz = self._mw_intermediate_frequency(
            frequency, port_config["upconverter_frequency"], port_config["band"]
        )
        i_samples, q_samples = self._mw_samples(
            pulse, amplitude, length, gauss_sd, wave_function, wave_function_q
        )
        name = self._unique_name(
            ("mw", controller, slot, port), "mw_{}_fem{}_ch{}".format(controller, slot, port),
            ("_pulse", "_wf_i", "_wf_q"),
        )
        self.config["elements"][name] = {
            "MWInput": {"port": (controller, slot, port), "upconverter": 1},
            "intermediate_frequency": if_hz,
            "operations": {pulse: name + "_pulse"},
        }
        self.config["pulses"][name + "_pulse"] = {
            "operation": "control", "length": length,
            "waveforms": {"I": name + "_wf_i", "Q": name + "_wf_q"},
        }
        self.config["waveforms"][name + "_wf_i"] = self._waveform(i_samples)
        self.config["waveforms"][name + "_wf_q"] = self._waveform(q_samples)
        self.elems.append(name)
        return name

    def set_mw_pulse(
        self, pulse=None, mw_port=None, element=None, amplitude=None,
        length=opx_cfg.default_length, wave_function=None, frequency=0.0, gauss_sd=None, *,
        fem_slot=None, controller=opx_cfg.default_controller, wave_function_q=None,
    ):
        """Queue ONE finite MW pulse; return its element name.

        With element=None a new element is created (fem_slot, mw_port and, for
        const/gauss, amplitude are then required). Units: amplitude is a fraction
        of full scale, frequency is IF in MHz, length is ns.
        """
        self._require_stack()
        if element is None:
            if fem_slot is None:
                raise ValueError("fem_slot (MW-FEM slot 1 or 2) is required for a new MW element")
            pulse = "const" if pulse is None else pulse
            element = self.create_new_mw_elem(
                pulse=pulse, mw_port=mw_port, amplitude=amplitude, length=length,
                wave_function=wave_function, frequency=frequency, gauss_sd=gauss_sd,
                fem_slot=fem_slot, controller=controller, wave_function_q=wave_function_q,
            )
        return self._queue_play(element, pulse)

    def measure_mw_iq(
        self, mw_port, mw_input, amplitude, length=1000, *, fem_slot, frequency=0.0,
        pulse="const", gauss_sd=None, time_of_flight=28,
        controller=opx_cfg.default_controller, label="mw_iq", adc_trace=False,
    ):
        """Queue an MW readout: play on mw_port, demodulate mw_input into I and Q.

        Both ports must be configured first, on the same MW-FEM. amplitude is a
        fraction of full scale (0 captures without driving), frequency is the IF in
        MHz used for both output and demodulation, length is ns. adc_trace=True
        also saves the raw complex ADC trace (I and Q parts, max 16000 ns).
        get_results() returns I/Q in demodulated units, not calibrated volts.
        """
        self._check_result_label(label)
        slot, fem = self._mw_fem(fem_slot, controller)
        out_port, out_config = self._mw_output_port(fem, slot, mw_port)
        in_port = _integer(mw_input, "mw_input")
        in_config = fem.get("analog_inputs", {}).get(in_port)
        if in_config is None:
            raise ValueError("Configure MW input {} on slot {} with configure_mw_input() "
                             "first; MW ports have no default settings".format(in_port, slot))
        length = _duration_ns(length)
        if adc_trace and length > 16000:
            raise ValueError("Raw trace capture is limited to 16000 ns in this interface")
        time_of_flight = _integer(time_of_flight, "time_of_flight", minimum=28)
        if time_of_flight % 4:
            raise ValueError("time_of_flight must be divisible by 4 ns")
        if pulse not in ("const", "gauss"):
            raise ValueError("MW readout pulse must be const or gauss")
        if_hz = self._mw_intermediate_frequency(
            frequency, out_config["upconverter_frequency"], out_config["band"]
        )
        self._mw_intermediate_frequency(
            frequency, in_config["downconverter_frequency"], in_config["band"]
        )
        i_samples, q_samples = self._mw_samples(pulse, amplitude, length, gauss_sd, None, None)
        marker = self._adc_gate_marker()

        name = self._unique_name(
            ("mwro", controller, slot, out_port, in_port),
            "mwro_{}_fem{}_out{}_in{}".format(controller, slot, out_port, in_port),
            ("_pulse", "_wf_i", "_wf_q"),
        )
        weights = {
            "cos": {"cosine": [(1.0, length)], "sine": [(0.0, length)]},
            "sin": {"cosine": [(0.0, length)], "sine": [(1.0, length)]},
            "minus_sin": {"cosine": [(0.0, length)], "sine": [(-1.0, length)]},
        }
        iw = self.config.setdefault("integration_weights", {})
        for key, value in weights.items():
            iw[name + "_" + key] = value
        self.config["elements"][name] = {
            "MWInput": {"port": (controller, slot, out_port), "upconverter": 1},
            "MWOutput": {"port": (controller, slot, in_port)},
            "intermediate_frequency": if_hz,
            "time_of_flight": time_of_flight, "smearing": 0,
            "operations": {"readout": name + "_pulse"},
        }
        self.config["pulses"][name + "_pulse"] = {
            "operation": "measurement", "length": length,
            "waveforms": {"I": name + "_wf_i", "Q": name + "_wf_q"},
            "integration_weights": {key: name + "_" + key for key in weights},
            "digital_marker": marker,
        }
        self.config["waveforms"][name + "_wf_i"] = self._waveform(i_samples)
        self.config["waveforms"][name + "_wf_q"] = self._waveform(q_samples)
        self.elems.append(name)
        self._result_specs[label] = {
            "kind": "mw_iq", "length_ns": length, "intermediate_frequency_hz": if_hz,
            "adc_trace": bool(adc_trace), "sample_rate_hz": 1e9,
        }
        self.stack.append(("measure_mw_iq", name, label, bool(adc_trace)))
        return name

    def _adc_gate_marker(self):
        """Add (once) and return the reserved digital marker that gates the ADC."""
        marker = "opx1000_adc_gate"
        marker_value = {"samples": [(1, 0)]}
        markers = self.config.setdefault("digital_waveforms", {})
        if marker in markers and markers[marker] != marker_value:
            raise ValueError("Reserved ADC gate waveform has conflicting contents")
        markers[marker] = marker_value
        return marker

    def _new_ai_element(self, ai_channel, length, fem_slot, controller, time_of_flight,
                        threshold_adc=None, polarity="Below"):
        """Create an input-only measurement element: no AO or digital port."""
        channel = _integer(ai_channel, "ai_channel")
        slot = _integer(fem_slot, "fem_slot")
        length = _duration_ns(length)
        time_of_flight = _integer(time_of_flight, "time_of_flight", minimum=28)  # QOP rejects < 28 ns
        if time_of_flight % 4:
            raise ValueError("time_of_flight must be divisible by 4 ns")
        try:
            control = self.config["controllers"][controller]
            fem = control["fems"][slot]
        except KeyError:
            raise ValueError("Unknown controller/FEM") from None
        if control.get("type") != "opx1000" or fem["type"] != "LF":
            raise ValueError("Acquisition requires an OPX1000 LF-FEM")
        if channel not in (1, 2) or channel not in fem.get("analog_inputs", {}):
            raise ValueError("Select a configured LF analog input 1 or 2")
        if fem["analog_inputs"][channel].get("sampling_rate", 1e9) != 1e9:
            raise ValueError("Acquisition currently supports 1 GS/s LF inputs only")
        if threshold_adc is not None:
            threshold_adc = _integer(threshold_adc, "threshold_adc", minimum=-2048)
            if threshold_adc > 2047 or polarity not in ("Above", "Below"):
                raise ValueError("Threshold must be -2048..2047; polarity Above or Below")

        marker = "opx1000_adc_gate"
        marker_value = {"samples": [(1, 0)]}
        markers = self.config.get("digital_waveforms", {})
        if marker in markers and markers[marker] != marker_value:
            raise ValueError("Reserved ADC gate waveform has conflicting contents")
        key = ("ai", controller, slot, channel)
        while True:
            self.elem_counters[key] += 1
            name = "ai_{}_fem{}_ch{}_{}".format(controller, slot, channel, self.elem_counters[key])
            if name not in self.config["elements"] and name + "_pulse" not in self.config["pulses"]:
                break
        output = "out{}".format(channel)
        element = {
            "outputs": {output: (controller, slot, channel)},
            "time_of_flight": time_of_flight, "smearing": 0,
            "operations": {"readout": name + "_pulse"},
        }
        if threshold_adc is not None:
            element["timeTaggingParameters"] = {
                "signalThreshold": threshold_adc, "signalPolarity": polarity,
                "derivativeThreshold": -2048, "derivativePolarity": "Above",
            }
        self.config["elements"][name] = element
        self.config["pulses"][name + "_pulse"] = {
            "operation": "measurement", "length": length, "digital_marker": marker,
        }
        self.config.setdefault("digital_waveforms", {})[marker] = marker_value
        self.elems.append(name)
        return name, channel, output

    def _check_result_label(self, label):
        self._require_stack()
        if not isinstance(label, str) or not label.isidentifier() or "__" in label:
            raise ValueError("Result label must be an identifier without double underscores")
        if label in self._result_specs:
            raise ValueError("Duplicate result label: " + label)

    def get_ai_voltage(
        self, ai_channel, length=10000, *, fem_slot=opx_cfg.default_fem_slot,
        controller=opx_cfg.default_controller, time_of_flight=28, label="raw_adc",
    ):
        """Queue a short raw ADC capture (16..16000 ns, 4 ns increments).

        Results are ADC codes, not calibrated connector volts. No AO waveform
        or physical digital output is configured by this operation.
        """
        self._check_result_label(label)
        length = _duration_ns(length)
        if length > 16000:
            raise ValueError("Raw trace capture is limited to 16000 ns in this interface")
        element, channel, _ = self._new_ai_element(
            ai_channel, length, fem_slot, controller, time_of_flight
        )
        self._result_specs[label] = {
            "kind": "adc", "length_ns": length, "sample_rate_hz": 1e9,
        }
        self.stack.append(("measure_adc", element, channel, label))
        return element

    def count_ai_pulses(
        self, ai_channel, num_windows, window_ns=1000000, threshold_adc=-500,
        polarity="Below", max_tags=1024, *, fem_slot=opx_cfg.default_fem_slot,
        controller=opx_cfg.default_controller, time_of_flight=28, label="counts",
    ):
        """Queue repeated hardware threshold-counting gates on an LF input.

        Nominal live time is num_windows * window_ns, excluding gaps. Counts
        and start timestamps are saved per gate. Full tag arrays are flagged:
        such results cannot establish an accurate count rate/live time.
        Threshold/polarity are in internal signed ADC codes; verify with trace.
        """
        self._check_result_label(label)
        num_windows = _integer(num_windows, "num_windows")
        window_ns = _duration_ns(window_ns)
        max_tags = _integer(max_tags, "max_tags")
        if num_windows > 1000000 or window_ns > 1000000000 or max_tags > 65536:
            raise ValueError("Limits: 1e6 windows, 1 second/gate, 65536 tags/gate")
        element, _, output = self._new_ai_element(
            ai_channel, window_ns, fem_slot, controller, time_of_flight,
            threshold_adc, polarity,
        )
        self._result_specs[label] = {
            "kind": "counts", "num_windows": num_windows, "window_ns": window_ns,
            "max_tags": max_tags, "threshold_adc": int(threshold_adc),
            "polarity": polarity,
        }
        self.stack.append(("count_adc", element, output, label))
        return element

    def get_results(self, timeout=10):
        """Fetch completed acquisitions as plain values; no QM objects returned.

        Count timestamps are QUA clock cycles, converted to ns here. Rates use
        gate live time, not host wall time. Saturated runs return rate/live time
        as None rather than a misleading dark-count estimate.
        """
        if self.job is None or self.job is not self._result_job or not self._last_result_specs:
            raise RuntimeError("No submitted acquisition results are available")
        if self.job.get_status() != "Done":
            raise RuntimeError("Wait for the acquisition job to finish before fetching results")
        if not self.job.result_handles.wait_for_all_values(timeout=timeout):
            raise RuntimeError("Acquisition result streams did not complete")
        import numpy as np

        def values(label):
            handle = self.job.result_handles.get(label)
            if handle is None:
                raise RuntimeError("Missing result stream: " + label)
            data = handle.fetch_all(flat_struct=True)
            if data is None:
                raise RuntimeError("Empty result stream: " + label)
            if isinstance(data, dict):
                data = data["value"]
            data = np.asarray(data)
            if data.dtype.names and "value" in data.dtype.names:
                data = data["value"]
            return data.reshape(-1)

        results = {}
        for label, spec in self._last_result_specs.items():
            item = dict(spec)
            if spec["kind"] == "adc":
                raw = values(label)
                if raw.size != spec["length_ns"]:
                    raise RuntimeError("ADC sample count does not match the requested duration")
                item["raw_adc"] = raw.tolist()
            elif spec["kind"] == "mw_iq":
                item["I"] = values(label + "__I").astype(float).tolist()
                item["Q"] = values(label + "__Q").astype(float).tolist()
                if spec["adc_trace"]:
                    adc_i, adc_q = values(label + "__adc_I"), values(label + "__adc_Q")
                    if adc_i.size != spec["length_ns"] or adc_q.size != spec["length_ns"]:
                        raise RuntimeError("ADC sample count does not match the requested duration")
                    item["adc_I"], item["adc_Q"] = adc_i.tolist(), adc_q.tolist()
            else:
                counts = values(label).astype(np.int64)
                starts = values(label + "__starts").astype(np.int64)
                expected, window = spec["num_windows"], spec["window_ns"]
                if counts.size != expected or starts.size != expected:
                    raise RuntimeError("Missing counting gates; refusing a partial rate estimate")
                if np.any(counts < 0) or np.any(np.diff(starts) < 0):
                    raise RuntimeError("Invalid count data or non-monotonic timestamps")
                start_ns = (starts - starts[0]) * 4
                gaps = np.diff(start_ns) - window
                saturated = counts >= spec["max_tags"]
                invalid = bool(np.any(saturated))
                live_s = expected * window * 1e-9
                item.update(
                    counts=counts.tolist(), window_start_ns=start_ns.tolist(),
                    saturated=saturated.tolist(), total_counts=int(counts.sum()),
                    requested_live_time_s=live_s,
                    live_time_s=None if invalid else live_s,
                    count_rate_hz=None if invalid else int(counts.sum()) / live_s,
                    measurement_span_s=None if invalid else float(start_ns[-1] + window) * 1e-9,
                    inter_window_gap_s=None if invalid else float(np.maximum(gaps, 0).sum()) * 1e-9,
                    timing_overlap=bool(np.any(gaps < 0)),
                    valid=not invalid and not bool(np.any(gaps < 0)),
                )
                if item["timing_overlap"]:
                    item["count_rate_hz"] = None
                    item["live_time_s"] = None
            results[label] = item
        return results

    def _elements(self, elements):
        # Accept a single name as well as an iterable of names.
        elements = (elements,) if isinstance(elements, str) else tuple(elements or ())
        for element in elements:
            if element not in self.config["elements"]:
                raise ValueError("Unknown element: {}".format(element))
        return elements

    def delay(self, length, elements=None):
        """Queue a wait in ns (>=16, multiple of 4); None waits on all elements."""
        self._require_stack()
        self.stack.append(("wait", _duration_ns(length) // 4, self._elements(elements)))

    def align(self, *elements):
        """Queue synchronization of named elements, or all elements if omitted."""
        self._require_stack()
        self.stack.append(("align", self._elements(elements)))

    def _emit_stack(self, qua):
        for op in self.stack:
            if op[0] == "play":
                qua.play(op[2], op[1])
            elif op[0] == "wait":
                qua.wait(op[1], *op[2])
            elif op[0] == "align":
                qua.align(*op[1])

            elif op[0] == "pulse_train":
                _, element, repeat_count, gap_cycles = op
                index = qua.declare(int)
                with qua.strict_timing_():
                    with qua.for_(index, 0, index < repeat_count, index + 1):
                        qua.play("const", element)
                        if gap_cycles:
                            qua.wait(gap_cycles, element)
            elif op[0] == "measure_adc":
                _, element, channel, label = op
                stream = qua.declare_stream(adc_trace=True)
                qua.measure("readout", element, adc_stream=stream)
                self._qua_streams[label] = (stream, channel)
            elif op[0] == "count_adc":
                _, element, output, label = op
                spec = self._result_specs[label]
                index = qua.declare(int)
                counts = qua.declare(int)
                tags = qua.declare(int, size=spec["max_tags"])
                stream, starts = qua.declare_stream(), qua.declare_stream()
                with qua.for_(index, 0, index < spec["num_windows"], index + 1):
                    qua.measure(
                        "readout", element,
                        qua.time_tagging.analog(tags, spec["window_ns"], counts, output),
                        timestamp_stream=starts,
                    )
                    qua.save(counts, stream)
                self._qua_streams[label] = (stream, 0)
                self._qua_streams[label + "__starts"] = (starts, 0)
            elif op[0] == "measure_mw_iq":
                _, element, label, adc_trace = op
                i_var, q_var = qua.declare(qua.fixed), qua.declare(qua.fixed)
                adc = qua.declare_stream(adc_trace=True) if adc_trace else None
                qua.measure(
                    "readout", element,
                    qua.dual_demod.full("cos", "sin", i_var),
                    qua.dual_demod.full("minus_sin", "cos", q_var),
                    adc_stream=adc,
                )
                i_stream, q_stream = qua.declare_stream(), qua.declare_stream()
                qua.save(i_var, i_stream)
                qua.save(q_var, q_stream)
                self._qua_streams[label + "__I"] = (i_stream, 0)
                self._qua_streams[label + "__Q"] = (q_stream, 0)
                if adc_trace:
                    # MW-FEM raw ADC samples are complex (I + jQ).
                    self._qua_streams[label + "__adc"] = (adc, "mw")
            else:
                raise ValueError("Unknown stack operation: {}".format(op[0]))

    def build_program(self):
        """Build a QUA program locally without submitting or consuming the stack.

        Requires qm-qua. This builds the QUA representation; full compilation
        and hardware timing validation still require QOP/simulator access.
        """
        self._require_stack()
        if not any(op[0] in ("play", "pulse_train", "measure_adc", "count_adc", "measure_mw_iq")
                   for op in self.stack):
            raise RuntimeError("Queue at least one pulse or acquisition before building a program")
        qua = _qua()
        self._qua_streams = {}
        with qua.program() as sequence:
            self._emit_stack(qua)
            if self._qua_streams:
                with qua.stream_processing():
                    for label, (stream, channel) in self._qua_streams.items():
                        if channel == "mw":
                            stream.input1().real().save(label + "_I")
                            stream.input1().image().save(label + "_Q")
                        elif channel:
                            selected = stream.input1() if channel == 1 else stream.input2()
                            selected.save(label)
                        else:
                            stream.save_all(label)
        return sequence

    def _get_qmm(self):
        if self.dummy:
            raise RuntimeError("dummy=True allows offline building only")
        if not self.qop_ip:
            raise ValueError("Set qop_ip to the QM router address before connecting")
        if self.qmm is None:
            from qm import QuantumMachinesManager
            self.qmm = QuantumMachinesManager(
                host=self.qop_ip, cluster_name=self.cluster_name
            )
        return self.qmm

    def _simulate(self, sequence, duration=4000):
        """Return a simulator job; duration is ns, converted to 4 ns clock cycles.

        Uses QOP simulation through QMM; this is not an offline simulator.
        Does not open a hardware QM or plot/save files automatically.
        """
        duration = _duration_ns(duration)
        from qm import SimulationConfig
        return self._get_qmm().simulate(
            _claimed_config(self.config), sequence, SimulationConfig(duration=duration // 4)
        )

    def execute(self, wait=True, timeout=None, *, simulate=False, duration=4000):
        """Submit the finite stack and return a job; timeout is seconds.

        A hardware submission replaces this driver's previous QM (and stops any
        job still running in it). Other clients' QMs are not closed.
        The QM is opened with only the FEMs this job's elements use, so a job on
        one LF-FEM leaves the other FEMs free for other QMs.
        The stack is consumed after successful submission, even if waiting fails.
        Simulation consumes the stack too, but does not replace a hardware QM.
        """
        if self.dummy:
            raise RuntimeError("dummy=True allows offline building only")
        sequence = self.build_program()
        if simulate:
            job = self._simulate(sequence, duration=duration)
        else:
            job_config = _claimed_config(self.config)
            qmm = self._get_qmm()
            if self.qm is not None:
                self.qm.close()
                self.qm = None
            self.qm = qmm.open_qm(job_config, close_other_machines=False)
            job = self.qm.execute(sequence)
        self.job = job
        self._result_job = job
        self._last_result_specs = deepcopy(self._result_specs)
        self.stack = []
        self.adding_to_stack = False
        if wait:
            job.wait_until("Done", timeout=timeout)
        return job

    def close(self):
        """Close only this driver's QM and manager connection; stop its jobs."""
        if self.qm is not None:
            self.qm.close()
            self.qm = None
        if self.qmm is not None:
            # qmm.close() was introduced in qm-qua 1.3.1.
            if hasattr(self.qmm, "close"):
                self.qmm.close()
            self.qmm = None
        self.job = None
        self._result_job = None
        self._last_result_specs = {}
