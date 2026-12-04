"""Finite LF-FEM analog I/O driver derived from the sequence structure in OPX.py.

Config/stack creation needs only Python's standard library. QUA program building
and execution import qm-qua lazily. No connection is made by the constructor.
"""

from collections import defaultdict
from copy import deepcopy
from math import exp, hypot, isfinite, log10
from numbers import Integral
import threading
import time

from . import OPX1000Config as opx_cfg

# QM job states after which the job will never run again.
_FINISHED_JOB_STATES = ("Done", "Canceled", "Error")


class ModuleBusyError(RuntimeError):
    """An OPX1000 module needed by this job is in use by another session."""


class ModuleLock:
    """Records which driver session holds which OPX1000 modules.

    A module is (controller, slot). The OPX1000 server shares one ModuleLock
    across every client session, so two people can run jobs at the same time
    on different modules but never on the same one. A session holds its
    modules while its QM is open; once its job has finished, another session
    asking for those modules makes it hand them back (its results are kept).
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._holders = {}  # module -> (driver, owner label, claim time)

    def claim(self, driver, modules):
        """Give driver every module in `modules`, or none of them."""
        with self._lock:
            busy = {m: self._holders[m] for m in modules
                    if m in self._holders and self._holders[m][0] is not driver}
            for holder in {held[0] for held in busy.values()}:
                if holder._release_if_finished():
                    busy = {m: held for m, held in busy.items() if held[0] is not holder}
            if busy:
                raise ModuleBusyError(
                    "OPX1000 module(s) in use by another session: {}. This job needs {}. "
                    "Try again when that job finishes, or use other modules.".format(
                        "; ".join(
                            "{} slot {} held by {} since {}".format(
                                m[0], m[1], held[1], time.strftime("%H:%M:%S", time.localtime(held[2])))
                            for m, held in sorted(busy.items())
                        ),
                        ", ".join("{} slot {}".format(*m) for m in sorted(modules)),
                    )
                )
            now = time.time()
            for module in modules:
                if module not in self._holders:
                    self._holders[module] = (driver, driver.owner, now)

    def release(self, driver, keep=()):
        """Free driver's modules, except those in `keep`."""
        with self._lock:
            for module in [m for m, held in self._holders.items()
                           if held[0] is driver and m not in keep]:
                del self._holders[module]

    def usage(self):
        """Return {(controller, slot): {"owner": str, "since": epoch seconds}}."""
        with self._lock:
            return {m: {"owner": held[1], "since": held[2]} for m, held in self._holders.items()}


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


def _whole_hz(value, name):
    value = _finite(value, name)
    if not value.is_integer():
        raise ValueError("{} must be a whole number of Hz".format(name))
    return value


def _gaussian_samples(amplitude, length, gauss_sd):
    """Gaussian of `length` samples: zero endpoints, sampled peak equal to amplitude."""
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
    return [amplitude * ((value - edge) / span) for value in envelope]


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


class Driver:
    def __init__(
        self, device_name="OPX1000", logger=None, dummy=False, *,
        qop_ip=None, cluster_name=None, hardware_config=None, mw_output_limits=None,
        module_lock=None, owner=None,
    ):
        """mw_output_limits: MW safety allowlist; defaults to OPX1000Config's.
        A hardware_config that breaks MW safety limits is rejected here.
        module_lock: ModuleLock shared with other sessions (the server passes one);
        owner: label shown to others when this session holds a module.
        """
        self.dev = device_name
        self.owner = device_name if owner is None else owner
        self._module_lock = ModuleLock() if module_lock is None else module_lock
        self._lock = threading.RLock()  # guards QM/job state against other sessions
        self._hw_job = None
        self._cached_results = None
        self._cached_for = None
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
        self._mw_limits = deepcopy(
            opx_cfg.mw_output_limits if mw_output_limits is None else mw_output_limits
        )
        self._check_mw_safety(self._base_config)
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
            raise ValueError("DC/AO creation requires an LF-FEM; use create_new_mw_elem for MW-FEM")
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
            samples = _gaussian_samples(amplitude, length, gauss_sd)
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

    # ------------------------------------------------------------------
    # MW-FEM output. Everything is checked twice: when an element is created,
    # and again over the whole config right before a program is built.
    # ------------------------------------------------------------------
    _MW_PORT_KEYS = {
        "band", "full_scale_power_dbm", "upconverters", "sampling_rate", "delay", "shareable",
    }

    def _mw_port_limits(self, slot, port):
        """Return (min Hz, max Hz, max dBm) allowed on a MW output, or refuse."""
        limits = self._mw_limits.get((slot, port))
        if limits is None:
            raise ValueError(
                "MW output on slot {} port {} is not enabled. Add it to "
                "OPX1000Config.mw_output_limits with frequency and power limits that are "
                "safe for the connected device first".format(slot, port)
            )
        name = "mw_output_limits[({}, {})]".format(slot, port)
        if not isinstance(limits, dict) or set(limits) != {
                "min_frequency_hz", "max_frequency_hz", "max_power_dbm"}:
            raise ValueError(name + " needs exactly min_frequency_hz, max_frequency_hz, "
                             "max_power_dbm")
        low = _finite(limits["min_frequency_hz"], name + " min_frequency_hz")
        high = _finite(limits["max_frequency_hz"], name + " max_frequency_hz")
        max_power = _finite(limits["max_power_dbm"], name + " max_power_dbm")
        hw_low = min(band[0] for band in opx_cfg.mw_bands_hz.values())
        hw_high = max(band[1] for band in opx_cfg.mw_bands_hz.values())
        if not hw_low <= low < high <= hw_high:
            raise ValueError(name + " frequency window must lie within {}-{} Hz".format(
                hw_low, hw_high))
        if max_power > opx_cfg.mw_full_scale_power_dbm_range[1]:
            raise ValueError(name + " max_power_dbm exceeds the hardware maximum")
        return low, high, max_power

    def _mw_check_span(self, slot, port, band, lo_hz, if_hz):
        """Refuse unless LO and LO +/- |IF| are inside the band and the port window."""
        low, high, _ = self._mw_port_limits(slot, port)
        band_low, band_high = opx_cfg.mw_bands_hz[band]
        if abs(if_hz) > opx_cfg.mw_max_abs_if_hz:
            raise ValueError("|IF| must be <= {} Hz".format(opx_cfg.mw_max_abs_if_hz))
        f_min, f_max = lo_hz - abs(if_hz), lo_hz + abs(if_hz)
        if f_min < band_low or f_max > band_high:
            raise ValueError(
                "Slot {} port {}: emitted frequencies {}-{} Hz fall outside band {} "
                "({}-{} Hz)".format(slot, port, f_min, f_max, band, band_low, band_high)
            )
        if f_min < low or f_max > high:
            raise ValueError(
                "Slot {} port {}: emitted frequencies {}-{} Hz fall outside the allowed "
                "window {}-{} Hz in mw_output_limits".format(slot, port, f_min, f_max, low, high)
            )

    def _mw_check_port(self, slot, port, port_config):
        """Validate one MW output port's config; return (band, full scale dBm)."""
        _, _, max_power = self._mw_port_limits(slot, port)
        if not isinstance(port_config, dict) or set(port_config) - self._MW_PORT_KEYS:
            raise ValueError("MW port config may only use keys {}".format(
                sorted(self._MW_PORT_KEYS)))
        band = port_config.get("band")
        if isinstance(band, bool) or band not in opx_cfg.mw_bands_hz:
            raise ValueError("MW band must be one of {}".format(sorted(opx_cfg.mw_bands_hz)))
        fs_low, fs_high = opx_cfg.mw_full_scale_power_dbm_range
        # -11 dBm is the SDK default when the key is absent.
        full_scale = _integer(port_config.get("full_scale_power_dbm", fs_low),
                              "full_scale_power_dbm", minimum=fs_low)
        if full_scale > fs_high:
            raise ValueError("full_scale_power_dbm must be {}..{}".format(fs_low, fs_high))
        if full_scale > max(max_power, fs_low):
            raise ValueError(
                "Slot {} port {}: full_scale_power_dbm {} exceeds max_power_dbm {} in "
                "mw_output_limits".format(slot, port, full_scale, max_power)
            )
        if port_config.get("sampling_rate", 1e9) != 1e9:
            raise ValueError("MW outputs run at 1 GS/s only")
        upconverters = port_config.get("upconverters")
        if (not isinstance(upconverters, dict) or not upconverters
                or set(upconverters) - {1, 2}):
            raise ValueError("MW port needs upconverters {1: {...}} and/or {2: {...}}")
        for index, upconverter in upconverters.items():
            if not isinstance(upconverter, dict) or set(upconverter) != {"frequency"}:
                raise ValueError("Upconverter {} must be {{'frequency': Hz}}".format(index))
            lo_hz = _whole_hz(upconverter["frequency"], "upconverter frequency")
            self._mw_check_span(slot, port, band, lo_hz, 0)
        return band, full_scale

    @staticmethod
    def _mw_check_coupled_bands(slot, outputs):
        for a, b in opx_cfg.mw_coupled_output_pairs:
            if a in outputs and b in outputs:
                band_a, band_b = outputs[a]["band"], outputs[b]["band"]
                if band_a != band_b and {band_a, band_b} != {1, 3}:
                    raise ValueError(
                        "Slot {} outputs {} and {} are coupled: they must share a band or "
                        "use bands 1 and 3".format(slot, a, b)
                    )

    @staticmethod
    def _mw_iq_samples(config, pulse_name):
        """Return (I, Q) sample lists for a MW pulse; a constant gives one sample."""
        try:
            names = config["pulses"][pulse_name]["waveforms"]
        except KeyError:
            raise ValueError("MW pulse {} is missing or has no waveforms".format(pulse_name)) from None
        if set(names) != {"I", "Q"}:
            raise ValueError("MW pulse {} needs exactly I and Q waveforms".format(pulse_name))
        result = []
        for key in ("I", "Q"):
            waveform = config["waveforms"].get(names[key])
            if waveform is None:
                raise ValueError("Unknown waveform: {}".format(names[key]))
            if waveform.get("type") == "constant":
                samples = [waveform.get("sample")]
            elif waveform.get("type") == "arbitrary":
                samples = waveform.get("samples")
            else:
                raise ValueError("MW waveforms must be constant or arbitrary")
            result.append([_finite(value, "MW waveform sample") for value in samples])
        i_samples, q_samples = result
        # A constant pairs with every sample of an arbitrary partner.
        if len(i_samples) == 1:
            i_samples = i_samples * len(q_samples)
        if len(q_samples) == 1:
            q_samples = q_samples * len(i_samples)
        if len(i_samples) != len(q_samples):
            raise ValueError("MW pulse {}: I and Q lengths differ".format(pulse_name))
        return i_samples, q_samples

    def _mw_check_power(self, slot, port, full_scale, i_samples, q_samples):
        _, _, max_power = self._mw_port_limits(slot, port)
        peak = max(hypot(i, q) for i, q in zip(i_samples, q_samples))
        if peak >= 1:
            raise ValueError("MW I/Q samples must stay inside full scale: |I + jQ| < 1")
        if peak > 0:
            peak_dbm = full_scale + 20 * log10(peak)
            if peak_dbm > max_power + 1e-9:
                raise ValueError(
                    "Slot {} port {}: pulse peak {:.2f} dBm exceeds max_power_dbm {} in "
                    "mw_output_limits".format(slot, port, peak_dbm, max_power)
                )

    def _check_mw_safety(self, config):
        """Audit a whole QUA config. Refuses anything MW the allowlist doesn't permit,
        including content placed in hardware_config or edited into self.config directly."""
        mw_fems = {}
        for controller, control in config.get("controllers", {}).items():
            for slot, fem in control.get("fems", {}).items():
                if fem.get("type") != "MW":
                    continue
                if set(fem) - {"type", "analog_outputs"}:
                    raise ValueError(
                        "MW-FEM slot {}: only analog_outputs are supported (MW inputs and "
                        "digital ports are not)".format(slot)
                    )
                outputs = fem.get("analog_outputs", {})
                bands = {}
                for port, port_config in outputs.items():
                    band, _ = self._mw_check_port(slot, port, port_config)
                    bands[port] = {"band": band}
                self._mw_check_coupled_bands(slot, bands)
                mw_fems[(controller, slot)] = outputs

        def is_mw(port_ref):
            return isinstance(port_ref, (tuple, list)) and tuple(port_ref[:2]) in mw_fems

        for name, element in config.get("elements", {}).items():
            if "MWOutput" in element:
                raise ValueError("Element {}: MW inputs (MWOutput) are not supported".format(name))
            refs = []
            if "singleInput" in element:
                refs.append(element["singleInput"].get("port"))
            refs.extend(element.get("outputs", {}).values())
            mix = element.get("mixInputs", {})
            refs.extend(mix.get(key) for key in ("I", "Q"))
            if any(is_mw(ref) for ref in refs):
                raise ValueError("Element {}: MW-FEM ports may only be used via MWInput".format(name))
            if "MWInput" not in element:
                continue
            mw_input = element["MWInput"]
            port_ref = tuple(mw_input.get("port", ()))
            if len(port_ref) != 3 or port_ref[:2] not in mw_fems:
                raise ValueError("Element {}: MWInput port must be (controller, MW slot, port)".format(name))
            controller, slot, port = port_ref
            outputs = mw_fems[(controller, slot)]
            if port not in outputs:
                raise ValueError("Element {}: MW slot {} port {} is not configured".format(
                    name, slot, port))
            port_config = outputs[port]
            index = mw_input.get("upconverter", 1)
            if index not in port_config["upconverters"]:
                raise ValueError("Element {}: upconverter {} is not configured".format(name, index))
            lo_hz = _whole_hz(port_config["upconverters"][index]["frequency"], "upconverter frequency")
            if_hz = _whole_hz(element.get("intermediate_frequency", 0), "intermediate_frequency")
            self._mw_check_span(slot, port, port_config["band"], lo_hz, if_hz)
            full_scale = port_config.get(
                "full_scale_power_dbm", opx_cfg.mw_full_scale_power_dbm_range[0])
            for pulse_name in element.get("operations", {}).values():
                i_samples, q_samples = self._mw_iq_samples(config, pulse_name)
                self._mw_check_power(slot, port, full_scale, i_samples, q_samples)

    def create_new_mw_elem(
        self, pulse="const", mw_channel=None, *, fem_slot=None, band=None,
        upconverter_frequency_hz=None, if_frequency_hz=0, full_scale_power_dbm=-11,
        fs_amplitude=0.1, length=opx_cfg.default_length, wave_function_i=None,
        wave_function_q=None, gauss_sd=None, upconverter=1,
        controller=opx_cfg.default_controller,
    ):
        """Create a MW-FEM output element plus I/Q pulse; return its unique name.

        The port must first be enabled in OPX1000Config.mw_output_limits.
        mw_channel: MW output port 1-8. fem_slot: MW slot (1 or 2), required.
        band: 1 (50 MHz-5.5 GHz), 2 (4.5-7.5 GHz) or 3 (6.5-10.5 GHz), required.
        upconverter_frequency_hz: LO in Hz, required. if_frequency_hz: Hz, may be
        negative; the emitted tone is LO + IF. full_scale_power_dbm: integer dBm into
        50 ohm at amplitude 1. fs_amplitude, wave_function_i/_q: FRACTIONS OF FULL SCALE
        (not volts), |I + jQ| < 1; amplitude is linear in voltage, so 0.1 is -20 dB.
        pulse: const or gauss (in-phase only), or arbitrary (I/Q samples, one per ns).
        All pulses on one port in a stack share its band, full scale and LO.
        """
        channel = _integer(mw_channel, "mw_channel")
        if fem_slot is None or band is None or upconverter_frequency_hz is None:
            raise ValueError("MW pulses need explicit fem_slot, band and upconverter_frequency_hz")
        slot = _integer(fem_slot, "fem_slot")
        try:
            controller_config = self.config["controllers"][controller]
            fem = controller_config["fems"][slot]
        except KeyError:
            raise ValueError("Unknown controller/FEM: {} slot {}".format(controller, slot)) from None
        if controller_config.get("type") != "opx1000" or fem.get("type") != "MW":
            raise ValueError("create_new_mw_elem requires an OPX1000 MW-FEM slot")
        if channel not in opx_cfg.mw_output_ports:
            raise ValueError("mw_channel must be a MW output port 1-8")
        self._mw_port_limits(slot, channel)  # refuse early if the port isn't enabled
        if isinstance(upconverter, bool) or upconverter not in (1, 2):
            raise ValueError("upconverter must be 1 or 2")
        lo_hz = _whole_hz(upconverter_frequency_hz, "upconverter_frequency_hz")
        if_hz = _whole_hz(if_frequency_hz, "if_frequency_hz")
        length = _duration_ns(length)

        # Work on copies; self.config changes only after every check passes.
        outputs = deepcopy(fem.get("analog_outputs", {}))
        port_config = outputs.get(channel)
        if port_config is None:
            port_config = {"band": band, "full_scale_power_dbm": full_scale_power_dbm,
                           "upconverters": {}}
        elif (port_config.get("band") != band
              or port_config.get("full_scale_power_dbm") != full_scale_power_dbm):
            raise ValueError(
                "Slot {} port {} already uses band {} and full scale {} dBm in this stack; "
                "all its pulses must match".format(
                    slot, channel, port_config.get("band"),
                    port_config.get("full_scale_power_dbm"))
            )
        existing = port_config["upconverters"].get(upconverter)
        if existing is not None and existing.get("frequency") != lo_hz:
            raise ValueError("Upconverter {} on slot {} port {} is already at {} Hz".format(
                upconverter, slot, channel, existing.get("frequency")))
        port_config["upconverters"][upconverter] = {"frequency": lo_hz}
        outputs[channel] = port_config
        band, full_scale = self._mw_check_port(slot, channel, port_config)
        self._mw_check_coupled_bands(slot, outputs)
        self._mw_check_span(slot, channel, band, lo_hz, if_hz)

        if pulse == "const":
            i_wave = {"type": "constant", "sample": _finite(fs_amplitude, "fs_amplitude")}
            q_wave = {"type": "constant", "sample": 0.0}
        elif pulse == "gauss":
            i_wave = {"type": "arbitrary",
                      "samples": _gaussian_samples(fs_amplitude, length, gauss_sd)}
            q_wave = {"type": "constant", "sample": 0.0}
        elif pulse == "arbitrary":
            if wave_function_i is None:
                raise ValueError("Arbitrary MW pulses require wave_function_i (and optionally _q)")
            i_samples = [_finite(v, "wave_function_i sample") for v in wave_function_i]
            q_samples = ([0.0] * length if wave_function_q is None
                         else [_finite(v, "wave_function_q sample") for v in wave_function_q])
            if len(i_samples) != length or len(q_samples) != length:
                raise ValueError("At 1 GS/s, wave_function_i/_q need exactly length samples")
            i_wave = {"type": "arbitrary", "samples": i_samples}
            q_wave = {"type": "arbitrary", "samples": q_samples}
        else:
            raise ValueError("pulse must be const, gauss, or arbitrary")
        probe = {"pulses": {"p": {"waveforms": {"I": "i", "Q": "q"}}},
                 "waveforms": {"i": i_wave, "q": q_wave}}
        self._mw_check_power(slot, channel, full_scale, *self._mw_iq_samples(probe, "p"))

        key = ("mw", controller, slot, channel)
        while True:
            self.elem_counters[key] += 1
            name = "mw_{}_fem{}_ch{}_{}".format(controller, slot, channel, self.elem_counters[key])
            pulse_name = name + "_pulse"
            wf_i, wf_q = name + "_I_wf", name + "_Q_wf"
            if (name not in self.config["elements"] and pulse_name not in self.config["pulses"]
                    and wf_i not in self.config["waveforms"]
                    and wf_q not in self.config["waveforms"]):
                break
        fem["analog_outputs"] = outputs
        self.config["elements"][name] = {
            "MWInput": {"port": (controller, slot, channel), "upconverter": upconverter},
            "intermediate_frequency": int(if_hz),
            "operations": {pulse: pulse_name},
        }
        self.config["pulses"][pulse_name] = {
            "operation": "control", "length": length,
            "waveforms": {"I": wf_i, "Q": wf_q},
        }
        self.config["waveforms"][wf_i] = i_wave
        self.config["waveforms"][wf_q] = q_wave
        self.elems.append(name)
        return name

    def set_mw_pulse(self, pulse=None, mw_channel=None, element=None, **creation):
        """Queue ONE finite MW pulse; return its element name.

        With element=None a new element is made with create_new_mw_elem(pulse,
        mw_channel, **creation); see that method for the (required) keywords.
        """
        self._require_stack()
        if element is None:
            element = self.create_new_mw_elem(
                "const" if pulse is None else pulse, mw_channel, **creation)
        elif creation:
            raise ValueError("Creation keywords apply only when element is None")
        if "MWInput" not in self.config["elements"].get(element, {}):
            raise ValueError("Unknown MW element: {}".format(element))
        operations = self.config["elements"][element]["operations"]
        if pulse is None:
            if len(operations) != 1:
                raise ValueError("Specify pulse when an element has multiple operations")
            pulse = next(iter(operations))
        if pulse not in operations:
            raise ValueError("Element has no operation named {}".format(pulse))
        self.stack.append(("play", element, pulse))
        return element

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
        with self._lock:
            if self._cached_results is not None and self.job is self._cached_for:
                # Fetched when this session handed its modules to another session.
                return deepcopy(self._cached_results)
            return self._fetch_results(timeout)

    def _fetch_results(self, timeout):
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
            else:
                raise ValueError("Unknown stack operation: {}".format(op[0]))

    def build_program(self):
        """Build a QUA program locally without submitting or consuming the stack.

        Requires qm-qua. This builds the QUA representation; full compilation
        and hardware timing validation still require QOP/simulator access.
        """
        self._require_stack()
        if not any(op[0] in ("play", "pulse_train", "measure_adc", "count_adc") for op in self.stack):
            raise RuntimeError("Queue at least one pulse or acquisition before building a program")
        # Last line of defense before anything can reach hardware or the simulator.
        self._check_mw_safety(self.config)
        qua = _qua()
        self._qua_streams = {}
        with qua.program() as sequence:
            self._emit_stack(qua)
            if self._qua_streams:
                with qua.stream_processing():
                    for label, (stream, channel) in self._qua_streams.items():
                        if channel:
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
            self.config, sequence, SimulationConfig(duration=duration // 4)
        )

    def execute(self, wait=True, timeout=None, *, simulate=False, duration=4000):
        """Submit the finite stack and return a job; timeout is seconds.

        A hardware submission replaces this driver's previous QM (and stops any
        job still running in it). Other clients' QMs are not closed.
        The stack is consumed after successful submission, even if waiting fails.
        Simulation consumes the stack too, but does not replace a hardware QM.
        """
        if self.dummy:
            raise RuntimeError("dummy=True allows offline building only")
        sequence = self.build_program()
        with self._lock:
            if simulate:
                job = self._simulate(sequence, duration=duration)
            else:
                job = self._run_on_hardware(sequence)
            self.job = job
            self._result_job = job
            self._last_result_specs = deepcopy(self._result_specs)
            self._cached_results = self._cached_for = None
            self.stack = []
            self.adding_to_stack = False
        if wait:
            job.wait_until("Done", timeout=timeout)
        return job

    def _used_modules(self, config):
        """Return the set of (controller, slot) modules any element uses."""
        refs = []
        for element in config.get("elements", {}).values():
            for key in ("singleInput", "MWInput", "MWOutput"):
                if key in element:
                    refs.append(element[key].get("port"))
            refs.extend(element.get("outputs", {}).values())
            refs.extend(element.get("mixInputs", {}).get(k) for k in ("I", "Q"))
            for key in ("singleInputCollection", "multipleInputs"):
                refs.extend(element.get(key, {}).get("inputs", {}).values())
        modules = set()
        for ref in refs:
            if ref is None:
                continue
            if not isinstance(ref, (tuple, list)) or len(ref) != 3:
                raise ValueError("OPX1000 ports must be (controller, slot, port); got {}".format(ref))
            modules.add((ref[0], ref[1]))
        return modules

    def _qm_config(self, modules):
        """Copy of self.config declaring only `modules`, so the QM claims only them.

        LF modules keep every port, so QOP itself refuses anyone else on that
        module, even someone outside this server. MW modules keep only the ports
        actually configured: declaring a MW port turns its upconverter on.
        """
        config = deepcopy(self.config)
        controllers = {}
        for name, control in config["controllers"].items():
            fems = {slot: fem for slot, fem in control.get("fems", {}).items()
                    if (name, slot) in modules}
            if fems:
                controllers[name] = dict(control, fems=fems)
        config["controllers"] = controllers
        return config

    def _run_on_hardware(self, sequence):
        """Claim this program's modules, open a QM on only them, and submit."""
        qmm = self._get_qmm()
        modules = self._used_modules(self.config)
        self._module_lock.claim(self, modules)
        try:
            if self.qm is not None:
                self.qm.close()
                self.qm = None
            try:
                self.qm = qmm.open_qm(self._qm_config(modules), close_other_machines=False)
            except Exception as exc:
                raise ModuleBusyError(
                    "Quantum Machines refused to open {} (probably in use by a program "
                    "outside this server): {}".format(
                        ", ".join("{} slot {}".format(*m) for m in sorted(modules)), exc)
                ) from exc
            job = self.qm.execute(sequence)
        except Exception:
            self._close_qm_quietly()
            self._module_lock.release(self)
            raise
        self._module_lock.release(self, keep=modules)
        self._hw_job = job
        return job

    def _close_qm_quietly(self):
        qm, self.qm = self.qm, None
        if qm is not None:
            try:
                qm.close()
            except Exception:
                pass

    def _release_if_finished(self):
        """Called by ModuleLock for another session: if this session's hardware
        job has finished, keep its results, close its QM, free its modules, and
        return True. Returns False (keeps the modules) otherwise, or if this
        session is busy right now."""
        if not self._lock.acquire(blocking=False):
            return False
        try:
            job = self._hw_job
            if self.qm is not None and job is not None:
                if job.get_status() not in _FINISHED_JOB_STATES:
                    return False
                if (job is self._result_job and self._last_result_specs
                        and self._cached_results is None):
                    try:
                        self._cached_results = self._fetch_results(timeout=10)
                        self._cached_for = job
                    except Exception as exc:
                        if self.log is not None:
                            self.log.warn("Could not keep results before releasing "
                                          "modules: {}".format(exc))
            self._close_qm_quietly()
            self._module_lock.release(self)
            return True
        except Exception:
            return False
        finally:
            self._lock.release()

    def module_usage(self):
        """Who holds which module, across every session sharing this lock."""
        return self._module_lock.usage()

    def close(self):
        """Close only this driver's QM and manager connection; stop its jobs.

        Frees every module this session held.
        """
        with self._lock:
            try:
                if self.qm is not None:
                    self.qm.close()
                    self.qm = None
                if self.qmm is not None:
                    # qmm.close() was introduced in qm-qua 1.3.1.
                    if hasattr(self.qmm, "close"):
                        self.qmm.close()
                    self.qmm = None
            finally:
                self._module_lock.release(self)
                self.job = None
                self._hw_job = None
                self._result_job = None
                self._last_result_specs = {}
                self._cached_results = self._cached_for = None
