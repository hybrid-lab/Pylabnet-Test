"""Watch an OPX1000 LF input continuously and keep the signal only around pulses (e.g. SNSPD dark counts).

The OPX measures back-to-back 16 us blocks for the whole run. In every block it
looks for threshold crossings at the full 1 GS/s and sums the signal into
bin_ns bins. Only a block with a pulse, plus the block after it, is sent out, so
every pulse comes with at least 16 us of signal after it. Blocks without a
pulse are shown as 0. Time the OPX was not watching (dead time between blocks)
is measured from the blocks' start times, shown as breaks in the timeline, and
never shown as 0.

Plots, updated while it runs:
- main plot, timeline of the whole run: zoomed out, each pulse is a spike at its
  arrival time; zoom in below ~200 us to see the recorded waveforms.
- "Latest pulse", "All pulses overlaid" (last 100 plus the mean of all),
  "Pulse rate" (pulses per second of run time).

Saved: every recorded block, its time and pulse count, every pulse arrival
time, aligned pulse waveforms, and the list of gaps. zero_filled() in this file
rebuilds the 0-filled signal for any time range from the saved files.

Set threshold and polarity from a light-on run of opx1000_lf_time_trace.py.
Waveform values are the OPX's integrated signal per bin, not calibrated volts.
No outputs are driven; SNSPD bias is managed elsewhere.

NOT YET CHECKED ON HARDWARE: that the OPX accepts time tagging and binning in
one measurement, the dead time per block, and the bin and timestamp units.
"""

import math
import threading
import time

import numpy as np
import pyqtgraph as pg

from pylabnet.scripts.data_center.datasets import Dataset, InvisibleData
from pylabnet.scripts.data_center.opx1000_test_helpers import (
    integer, prepare_plot_updates, report_error, request_plot_update,
)

INIT_DICT = {
    "fem_slot": {"LF FEM slot (3 or 4)": "3"},
    "ai_channel": {"Analog input (1 or 2)": "1"},
    "record_s": {"Record for (s, at most 600)": "60"},
    "threshold_adc": {"Pulse threshold (raw ADC code, from a light-on time trace)": "-500"},
    "polarity": {"Pulses go Below or Above the threshold": "Below"},
    "bin_ns": {"Waveform bin (ns: 4, 8, 16, 32 or 64)": "4"},
    "update_s": {"Screen update interval (s)": "0.5"},
}

LABEL = "capture"
BLOCK_NS = 16000
MAX_RECORD_S = 600
PRE_NS = 256              # signal kept before a pulse's arrival in aligned waveforms
DETAIL_WINDOW_S = 200e-6  # timeline shows real waveforms when zoomed in below this
MAX_BLOCKS_KEPT = 10000   # ~160 MB of waveforms; later pulses keep times only
OVERLAY_CURVES = 100
STALL_S = 60              # give up if no new blocks arrive for this long


def define_dataset():
    return "Dataset"


class Capture:
    """Everything received so far; written by the experiment thread, read by plots."""

    def __init__(self, bin_ns, polarity):
        self.lock = threading.Lock()
        self.bin_ns, self.num_bins = bin_ns, BLOCK_NS // bin_ns
        self.sign = -1 if polarity == "Below" else 1
        self.blocks = []    # dict: block, t_ns, counts, tags_ns, bins (or None), baseline, peak
        self.pulses = []    # dict: arrival_ns, waveform (aligned, baseline removed)
        self.gaps = []      # (start_ns, length_ns)
        self.status = {}
        self.version = 0
        self.dropped_waveforms = 0
        self._waiting = None  # pulse block waiting for the block after it

    def ingest(self, update):
        with self.lock:
            for event in update["events"]:
                self._add_block(event)
            self.gaps.extend(tuple(g) for g in update["new_gaps"])
            self.status = {k: v for k, v in update.items() if k not in ("events", "new_gaps")}
            if update["finished"] and self._waiting is not None:
                self._add_pulse(self._waiting, None)
                self._waiting = None
            self.version += 1

    def finish(self):
        with self.lock:
            if self._waiting is not None:
                self._add_pulse(self._waiting, None)
                self._waiting = None
                self.version += 1

    def _add_block(self, event):
        bins = None
        baseline = peak = 0.0
        if len(self.blocks) < MAX_BLOCKS_KEPT:
            bins = np.asarray(event["bins"], dtype=np.float32)
            baseline = float(np.median(bins))
            deviation = (bins - baseline) * self.sign
            peak = float(deviation.max()) * self.sign
        else:
            self.dropped_waveforms += 1
        block = dict(event, bins=bins, baseline=baseline, peak=peak)
        self.blocks.append(block)
        if self._waiting is not None:
            after = block if block["block"] == self._waiting["block"] + 1 else None
            self._add_pulse(self._waiting, after)
            self._waiting = None
        if block["counts"] > 0:
            self._waiting = block

    def _add_pulse(self, block, after):
        """Waveform from PRE_NS before the first arrival to 16 us after it."""
        tags = block["tags_ns"]
        arrival = block["t_ns"] + (tags[0] if tags else 0)
        waveform = None
        if block["bins"] is not None:
            signal = block["bins"] - block["baseline"]
            if after is not None and after["bins"] is not None:
                signal = np.concatenate([signal, after["bins"] - after["baseline"]])
            pre = PRE_NS // self.bin_ns
            start = (tags[0] if tags else 0) // self.bin_ns - pre
            waveform = np.full(pre + self.num_bins, np.nan, dtype=np.float32)
            take = signal[max(start, 0):start + waveform.size]
            waveform[max(-start, 0):max(-start, 0) + take.size] = take
        self.pulses.append({"arrival_ns": arrival, "waveform": waveform,
                            "counts": block["counts"]})

    def pulse_x_ns(self):
        """Bin centres relative to the start of the bin holding the arrival."""
        pre = PRE_NS // self.bin_ns
        return (np.arange(pre + self.num_bins) - pre) * self.bin_ns + self.bin_ns / 2


class TimelineView(InvisibleData):
    """Draws the whole run on the main plot; detail depends on the zoom."""

    def visualize(self, graph, **kwargs):
        self.curve = pg.PlotDataItem(connect="finite", pen=pg.mkPen("y"))
        self.capture = None
        self._drawn = None
        if graph is not None:
            graph.addItem(self.curve)
            graph.getPlotItem().sigXRangeChanged.connect(lambda *_: self.update())

    def update(self, **kwargs):
        if self.capture is None:
            return
        view = self.curve.getViewBox()
        x0, x1 = view.viewRange()[0] if view is not None else (0.0, math.inf)
        detail = (x1 - x0) < DETAIL_WINDOW_S
        key = (self.capture.version, detail, (x0, x1) if detail else None)
        if key == self._drawn:
            return
        self._drawn = key
        x, y = timeline_points(self.capture, x0, x1, detail)
        self.curve.setData(x, y)


def timeline_points(capture, x0, x1, detail):
    """(x in s, y) for the timeline: 0 where watched, NaN in gaps, pulses as
    spikes, or as recorded waveforms for blocks inside [x0, x1] when detail."""
    with capture.lock:
        blocks, gaps = list(capture.blocks), list(capture.gaps)
        span_ns = capture.status.get("span_ns", 0)
    bin_s = capture.bin_ns * 1e-9
    pieces = [(0.0, np.array([0.0]), np.array([0.0]))]
    for block in blocks:
        t = block["t_ns"] * 1e-9
        if detail and block["bins"] is not None and t <= x1 and t + BLOCK_NS * 1e-9 >= x0:
            xs = t + np.arange(capture.num_bins + 1) * bin_s
            ys = np.append(block["bins"] - block["baseline"], 0.0)
            pieces.append((t, np.concatenate([[t], xs]), np.concatenate([[0.0], ys])))
        elif block["counts"] > 0:
            at = t + (block["tags_ns"][0] if block["tags_ns"] else 0) * 1e-9
            pieces.append((at, np.array([at, at, at]), np.array([0.0, block["peak"], 0.0])))
    shortest = 0 if detail else (x1 - x0) / 2000 if math.isfinite(x1) else 0
    for start_ns, length_ns in gaps:
        start, end = start_ns * 1e-9, (start_ns + length_ns) * 1e-9
        if end - start >= shortest:
            pieces.append((start, np.array([start, start, end]), np.array([0.0, np.nan, 0.0])))
    pieces.append((span_ns * 1e-9, np.array([span_ns * 1e-9]), np.array([0.0])))
    pieces.sort(key=lambda piece: piece[0])
    return (np.concatenate([p[1] for p in pieces]), np.concatenate([p[2] for p in pieces]))


class LatestPulse(Dataset):
    def update(self, **kwargs):
        capture = getattr(self, "capture", None)
        if capture is None:
            return
        with capture.lock:
            latest = next((p for p in reversed(capture.pulses) if p["waveform"] is not None), None)
        if latest is not None:
            self.curve.setData(capture.pulse_x_ns(), latest["waveform"], connect="finite")


class PulseOverlay(Dataset):
    """Last OVERLAY_CURVES pulses, faint, plus the mean of every pulse."""

    def update(self, **kwargs):
        capture = getattr(self, "capture", None)
        if capture is None or getattr(self, "_version", None) == capture.version:
            return
        self._version = capture.version
        with capture.lock:
            waveforms = [p["waveform"] for p in capture.pulses if p["waveform"] is not None]
        if not waveforms:
            return
        x = capture.pulse_x_ns()
        curves = getattr(self, "_faint", [])
        while len(curves) < min(len(waveforms), OVERLAY_CURVES):
            curves.append(self.graph.plot(pen=pg.mkPen((150, 150, 150, 60))))
        self._faint = curves
        for curve, waveform in zip(curves, waveforms[-len(curves):]):
            curve.setData(x, waveform, connect="finite")
        with np.errstate(all="ignore"):
            self.curve.setData(x, np.nanmean(np.vstack(waveforms), axis=0), connect="finite")
        self.curve.setZValue(10)


class PulseRate(Dataset):
    def update(self, **kwargs):
        capture = getattr(self, "capture", None)
        if capture is None:
            return
        x, rate = pulse_rate(capture)
        if x.size:
            self.curve.setData(x, rate, stepMode=True)  # pyqtgraph 0.11: x holds bin edges


def pulse_rate(capture, bin_s=1.0):
    """Pulses per second in each bin_s of run time, corrected for dead time."""
    with capture.lock:
        times = np.array([b["t_ns"] for b in capture.blocks if b["counts"] > 0]) * 1e-9
        counts = np.array([b["counts"] for b in capture.blocks if b["counts"] > 0])
        status = dict(capture.status)
    span = status.get("span_ns", 0) * 1e-9
    if span <= 0:
        return np.zeros(0), np.zeros(0)
    edges = np.arange(0.0, span + bin_s, bin_s)
    summed, _ = np.histogram(times, bins=edges, weights=counts)
    watched = status.get("watched_ns", 0) / max(status.get("span_ns", 1), 1)
    widths = np.diff(np.minimum(edges, span))
    with np.errstate(all="ignore"):
        rate = summed / (widths * max(watched, 1e-9))
    return edges, rate


class StoredArray(InvisibleData):
    """Holds an array for DataTaker's save; never plotted."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_as_npy = True

    def update(self, **kwargs):
        pass


SAVED = ("Recorded blocks", "Recorded block info", "Pulse arrival times",
         "Pulse waveforms", "Gaps")


def configure(**kwargs):
    dataset = kwargs["dataset"]
    dataset.opx = kwargs["OPX1000_OPX1000"]
    prepare_plot_updates(dataset)
    dataset.graph.setTitle("Timeline of the run (zoom in below ~200 us for waveforms)")
    dataset.graph.setLabel("bottom", "Run time", units="s")
    dataset.graph.setLabel("left", "Signal minus baseline (integrated, uncalibrated)")
    dataset.add_child("Timeline", data_type=TimelineView, new_plot=False)
    dataset.add_child("Latest pulse", data_type=LatestPulse)
    dataset.add_child("All pulses overlaid", data_type=PulseOverlay)
    dataset.add_child("Pulse rate", data_type=PulseRate)
    for name in ("Latest pulse", "All pulses overlaid"):
        graph = getattr(dataset.children[name], "graph", None)
        if graph is not None:
            graph.setLabel("bottom", "Time from pulse arrival", units="ns")
    graph = getattr(dataset.children["Pulse rate"], "graph", None)
    if graph is not None:
        graph.setLabel("bottom", "Run time", units="s")
        graph.setLabel("left", "Pulses per second")
    for name in SAVED:
        dataset.add_child(name, data_type=StoredArray, new_plot=False)


def _settings(dataset):
    slot, channel = integer(dataset, "fem_slot"), integer(dataset, "ai_channel")
    threshold = integer(dataset, "threshold_adc", minimum=-2048)
    bin_ns = integer(dataset, "bin_ns", minimum=4)
    record_s = float(dataset.get_input_parameter("record_s"))
    update_s = float(dataset.get_input_parameter("update_s"))
    polarity = str(dataset.get_input_parameter("polarity")).strip().capitalize()
    if threshold > 2047:
        raise ValueError("threshold_adc must be -2048..2047")
    if polarity not in ("Below", "Above"):
        raise ValueError("polarity must be Below or Above")
    if bin_ns not in (4, 8, 16, 32, 64):
        raise ValueError("bin_ns must be 4, 8, 16, 32 or 64")
    if not (math.isfinite(record_s) and 0 < record_s <= MAX_RECORD_S):
        raise ValueError("record_s must be > 0 and at most {}".format(MAX_RECORD_S))
    if not (math.isfinite(update_s) and update_s >= 0.1):
        raise ValueError("update_s must be at least 0.1")
    return slot, channel, threshold, polarity, bin_ns, record_s, update_s


def experiment(**kwargs):
    dataset, thread = kwargs["dataset"], kwargs["thread"]
    opx = dataset.opx
    started = time.monotonic()
    capture = None
    stopped = False
    try:
        if not thread.running:
            return
        slot, channel, threshold, polarity, bin_ns, record_s, update_s = _settings(dataset)
        capture = Capture(bin_ns, polarity)
        for name in ("Timeline", "Latest pulse", "All pulses overlaid", "Pulse rate"):
            dataset.children[name].capture = capture
        num_blocks = math.ceil(record_s * 1e9 / BLOCK_NS)
        dataset.log.info(
            "Watching LF slot {} input {} for {:g} s of signal ({} blocks of 16 us), "
            "pulses {} {} ADC codes".format(slot, channel, record_s, num_blocks,
                                            polarity.lower(), threshold))
        opx.build_stack()
        opx.capture_ai_pulses(channel, num_blocks, threshold_adc=threshold, polarity=polarity,
                              bin_ns=bin_ns, fem_slot=slot, label=LABEL)
        opx.execute(wait=False)
        measured, progress_at, logged_at = -1, time.monotonic(), time.monotonic()
        while True:
            update = opx.get_capture_update(LABEL)
            capture.ingest(update)
            request_plot_update(dataset)
            if update["finished"]:
                break
            if update["status"] in ("Canceled", "Error"):
                raise RuntimeError("OPX1000 job ended with status " + update["status"])
            if update["blocks_measured"] != measured:
                measured, progress_at = update["blocks_measured"], time.monotonic()
            elif time.monotonic() - progress_at > STALL_S:
                raise RuntimeError("No new blocks from the OPX1000 for {} s".format(STALL_S))
            if time.monotonic() - logged_at > 10:
                logged_at = time.monotonic()
                dataset.log.info(_progress(capture))
            wait_until = time.monotonic() + update_s
            while thread.running and time.monotonic() < wait_until:
                time.sleep(0.05)
            if not thread.running:
                stopped = True
                capture.ingest(opx.get_capture_update(LABEL))  # what arrived before Stop
                opx.close()
                break
        capture.finish()
        dataset.log.info(_progress(capture) + (" Stopped by user." if stopped else ""))
    except Exception as error:
        try:
            opx.close()
        except Exception:
            pass
        report_error(kwargs, error)
    finally:
        if capture is not None:
            capture.finish()
            _store(dataset, capture, stopped)
        request_plot_update(dataset)
        thread.running = False


def _progress(capture):
    with capture.lock:
        status = dict(capture.status)
        pulses = sum(b["counts"] for b in capture.blocks)
    span = status.get("span_ns", 0) * 1e-9
    watched = status.get("watched_ns", 0) * 1e-9
    return ("{} pulses in {:.2f} s of run time; watched {:.1f}% of it; "
            "{} of {} blocks measured.".format(
                pulses, span, 100 * watched / span if span else 0,
                status.get("blocks_measured", 0), status.get("blocks_requested", 0)))


def _store(dataset, capture, stopped):
    with capture.lock:
        blocks, pulses = list(capture.blocks), list(capture.pulses)
        gaps, status = list(capture.gaps), dict(capture.status)
    kept = [b for b in blocks if b["bins"] is not None]
    bin_x = np.arange(capture.num_bins) * capture.bin_ns
    children = dataset.children
    for name in SAVED:
        children[name].set_data(np.zeros(0))  # empty file rather than none
    if kept:
        children["Recorded blocks"].set_data(np.vstack([b["bins"] for b in kept]), x=bin_x)
    if blocks:
        children["Recorded block info"].set_data(np.array(
            [[b["block"], b["t_ns"], b["counts"], b["baseline"], b["time_estimated"]]
             for b in blocks], dtype=float))
        children["Pulse arrival times"].set_data(np.array(
            [b["t_ns"] + tag for b in blocks for tag in b["tags_ns"]], dtype=float))
    aligned = [p["waveform"] for p in pulses if p["waveform"] is not None]
    if aligned:
        children["Pulse waveforms"].set_data(np.vstack(aligned), x=capture.pulse_x_ns())
    if gaps:
        children["Gaps"].set_data(np.array(gaps, dtype=float))
    span = status.get("span_ns", 0)
    dataset.log.update_metadata(opx1000_lf_pulse_capture={
        "block_ns": BLOCK_NS, "bin_ns": capture.bin_ns,
        "polarity": "Below" if capture.sign < 0 else "Above",
        "pulses": int(sum(b["counts"] for b in blocks)),
        "pulse_blocks": int(sum(1 for b in blocks if b["counts"] > 0)),
        "recorded_blocks": len(blocks), "waveforms_dropped": capture.dropped_waveforms,
        "span_s": span * 1e-9, "watched_s": status.get("watched_ns", 0) * 1e-9,
        "dead_s": status.get("dead_ns", 0) * 1e-9,
        "blocks_measured": status.get("blocks_measured"),
        "blocks_requested": status.get("blocks_requested"),
        "timestamp_unit_ns": status.get("timestamp_unit_ns"),
        "timing_overlap": status.get("timing_overlap"),
        "gaps_listed_truncated": status.get("gaps_truncated"),
        "block_times_estimated": status.get("times_estimated"),
        "data_loss": status.get("data_loss"), "stopped_by_user": stopped,
        "values": "OPX integrated signal per bin, uncalibrated",
        "block_info_columns": ["block", "t_ns", "counts", "baseline", "time_estimated"],
    })


def zero_filled(block_info, blocks, bin_ns, start_ns, stop_ns, gaps=()):
    """The run's signal from start_ns to stop_ns, one value per bin_ns.

    block_info, blocks: the saved "Recorded block info" and "Recorded blocks"
    arrays (blocks may hold fewer rows if waveforms were dropped). Recorded
    blocks appear minus their baseline, unrecorded watched time is 0, and time
    inside a gap (from the saved "Gaps") is NaN.
    """
    start_ns, stop_ns = float(start_ns), float(stop_ns)
    count = int(math.ceil((stop_ns - start_ns) / bin_ns))
    if count <= 0 or count > 50000000:
        raise ValueError("Ask for 1..50,000,000 bins at a time")
    t = start_ns + np.arange(count) * bin_ns
    signal = np.zeros(count)
    for gap_start, gap_length in np.reshape(gaps, (-1, 2)):
        signal[(t >= gap_start) & (t < gap_start + gap_length)] = np.nan
    for info, bins in zip(np.reshape(block_info, (-1, 5)), blocks):
        first = int(math.floor((info[1] - start_ns) / bin_ns))
        lo, hi = max(first, 0), min(first + len(bins), count)
        if lo < hi:
            signal[lo:hi] = np.asarray(bins)[lo - first:hi - first] - info[3]
    return t, signal
