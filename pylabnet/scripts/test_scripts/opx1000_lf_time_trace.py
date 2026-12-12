"""Record raw time traces from an OPX1000 LF analog input (e.g. an SNSPD) in DataTaker.

Captures trace_ns at a time (max 16000 ns, a driver limit) over and over until
record_s seconds have passed or num_traces captures are done, whichever comes
first (0 switches either limit off; at least one must be set). Defaults: LF FEM
slot 3, analog input 1, record for 10 s. It keeps ALL captures: the plot shows the latest, and the
"All traces" child holds a (num_traces x samples) array that DataTaker saves
with the dataset. Captures are not continuous: there are unrecorded gaps of
roughly 0.1-1 s between them (compile + RPC time), so this shows pulse shapes and
noise, not a gap-free record. Each capture holds up to 16000 samples (128 kB), so
very long recordings use a lot of memory: one hour at ~5 captures/s is ~2 GB. No outputs are driven; SNSPD bias is managed elsewhere.

Values are raw ADC codes. To also get volts, enter the slope (codes per volt) and
offset (codes) measured by opx1000_adc_calibration.py for the same slot, input and
gain; volts = (code - offset) / slope. Leave the slope at 0 to keep raw codes.
"""

import math
import time

import numpy as np

from pylabnet.scripts.data_center.datasets import InvisibleData
from pylabnet.scripts.data_center.opx1000_test_helpers import (
    integer, prepare_plot_updates, report_error, request_plot_update, wait_for_job,
)

INIT_DICT = {
    "fem_slot": {"LF FEM slot (3 or 4)": "3"},
    "ai_channel": {"Analog input (1 or 2)": "1"},
    "trace_ns": {"Trace duration per capture (ns, 16..16000, multiple of 4)": "16000"},
    "record_s": {"Record for (s, 0 = no time limit)": "10"},
    "num_traces": {"Max number of traces (0 = no limit)": "0"},
    "pause_s": {"Pause between captures (s)": "0"},
    "codes_per_volt": {"Calibration slope, codes per volt (0 = raw codes)": "0"},
    "offset_codes": {"Calibration offset (codes)": "0"},
}

ALL_TRACES = "All traces"


class StoredTraces(InvisibleData):
    """Holds the 2D (traces x samples) array for saving; never plotted.

    Dataset.update() would hand the 2D array to a 1D plot curve, so skip it.
    """

    def update(self, **kwargs):
        pass


def define_dataset():
    return "Dataset"


def _number(dataset, name):
    value = float(dataset.get_input_parameter(name))
    if not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    return value


def configure(**kwargs):
    dataset = kwargs["dataset"]
    dataset.opx = kwargs["OPX1000_OPX1000"]
    prepare_plot_updates(dataset)
    # Not plotted; holds every trace so DataTaker's save writes them all.
    dataset.add_child(ALL_TRACES, data_type=StoredTraces, new_plot=False)
    dataset.graph.setLabel("bottom", "Time within capture", units="ns")
    dataset.graph.setTitle("LF input: latest time trace")


def experiment(**kwargs):
    dataset, thread = kwargs["dataset"], kwargs["thread"]
    opx = dataset.opx
    started = time.monotonic()
    traces, capture_times = [], []
    try:
        if not thread.running:
            return
        slot, channel = integer(dataset, "fem_slot"), integer(dataset, "ai_channel")
        trace_ns = integer(dataset, "trace_ns")
        num_traces = integer(dataset, "num_traces", minimum=0)
        record_s = _number(dataset, "record_s")
        pause_s = _number(dataset, "pause_s")
        slope, offset = _number(dataset, "codes_per_volt"), _number(dataset, "offset_codes")
        if trace_ns < 16 or trace_ns > 16000 or trace_ns % 4:
            raise ValueError("Trace duration must be 16..16000 ns, divisible by 4")
        if record_s < 0:
            raise ValueError("record_s must be >= 0")
        if record_s == 0 and num_traces == 0:
            raise ValueError("Set a recording time, a number of traces, or both")
        if pause_s < 0:
            raise ValueError("pause_s must be >= 0")
        if slope < 0:
            raise ValueError("codes_per_volt must be > 0, or 0 for raw codes")
        in_volts = slope > 0
        dataset.graph.setLabel("left", "Voltage" if in_volts else "Raw ADC code",
                               units="V" if in_volts else None)
        dataset.log.info("Recording {} ns traces from LF slot {} input {} ({}{})".format(
            trace_ns, slot, channel,
            "for {:g} s".format(record_s) if record_s else "no time limit",
            ", at most {} traces".format(num_traces) if num_traces else ""))

        record_until = started + record_s if record_s else math.inf

        def more_wanted():
            return (thread.running and time.monotonic() < record_until
                    and (not num_traces or len(traces) < num_traces))

        while more_wanted():
            opx.build_stack()
            opx.get_ai_voltage(channel, length=trace_ns, fem_slot=slot, label="trace")
            opx.execute(wait=False)
            if not wait_for_job(opx, thread, 60):
                break  # user pressed Stop
            result = opx.get_results()["trace"]
            trace = np.asarray(result["raw_adc"], dtype=float)
            if in_volts:
                trace = (trace - offset) / slope
            traces.append(trace)
            capture_times.append(time.time())
            x_ns = np.arange(trace.size) * 1e9 / result["sample_rate_hz"]
            dataset.set_data(trace, x=x_ns)
            request_plot_update(dataset)
            stop_at = min(time.monotonic() + pause_s, record_until)
            while thread.running and time.monotonic() < stop_at:
                time.sleep(min(0.05, stop_at - time.monotonic()))

        dataset.log.update_metadata(opx1000_lf_time_trace={
            "fem_slot": slot, "ai_channel": channel, "trace_ns": trace_ns,
            "sample_rate_hz": 1e9, "requested_traces": num_traces or None,
            "requested_record_s": record_s or None,
            "recorded_traces": len(traces), "pause_s": pause_s,
            "units": "V" if in_volts else "raw ADC codes",
            "codes_per_volt": slope if in_volts else None,
            "offset_codes": offset if in_volts else None,
            "capture_unix_times": capture_times,
            "continuous": False, "elapsed_s": time.monotonic() - started,
            "stopped_by_user": not thread.running,
        })
        dataset.log.info("Recorded {} traces in {:.1f} s; all are in '{}'. Gaps between "
                         "captures were not recorded.".format(
                             len(traces), time.monotonic() - started, ALL_TRACES))
    except Exception as error:
        opx.close()
        report_error(kwargs, error)
    finally:
        if traces:
            # Stacked once at the end: re-stacking every capture is quadratic.
            dataset.children[ALL_TRACES].set_data(np.vstack(traces), x=x_ns)
        request_plot_update(dataset)
        thread.running = False
