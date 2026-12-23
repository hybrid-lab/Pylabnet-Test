"""The one driver for the B167 OPX1000 (MW-FEMs in slots 1-2, LF-FEMs in slots 3-4).

Every use goes through it: the atom-experiment clock (LF digital outputs), LF analog
pulses and inputs (SNSPD counting), and MW-FEM drive and readout (X-band, mm-wave).
Programs are built as a stack: build_stack(), queue operations, execute().

Config/stack creation needs only Python's standard library. QUA program building
and execution import qm-qua lazily. No connection is made by the constructor.
"""

from collections import defaultdict
from copy import deepcopy
from functools import partial
import hashlib
import json
from math import ceil, exp, hypot, isfinite, log10
from numbers import Integral, Real
import threading
import time

from . import OPX1000Config as opx_cfg

# QM job states after which the job will never run again (lower case), plus the names
# other job objects use (e.g. the data-center simulation's).
_FINISHED_STATE_NAMES = {"done", "canceled", "cancelled", "error", "completed", "halted", "stopped"}
_JOBS_KEPT = 20  # past jobs per session that job_state()/halt() can still look up by id
_QUA_INT_MAX = 2**31 - 1  # largest QUA int
_ADC_GATE = "opx1000_adc_gate"  # reserved always-on digital marker of input elements


def _state_name(status):
    """'Running', JobStatus.RUNNING, 'running' -> 'running'."""
    return str(status).rsplit(".", 1)[-1].lower()


def _job_finished(job):
    return _state_name(job.get_status()) in _FINISHED_STATE_NAMES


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


class SequenceLog:
    """The record of the last program run on hardware, and its job, for the sequence viewer.

    Shared by every session of one server (like ModuleLock), so a viewer connected as its
    own client sees what an experiment script submitted through another.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._record = None
        self._job = None

    def store(self, record, job):
        with self._lock:
            self._record, self._job = record, job

    def latest(self):
        """(record, job) of the last hardware submission; (None, None) before any."""
        with self._lock:
            return self._record, self._job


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


def _cos_sin(degrees):
    """cos + j sin of an angle in degrees, exact at multiples of 90."""
    from math import cos, radians, sin
    quarter, rest = divmod(degrees, 90.0)
    if rest == 0:
        return (1, 1j, -1, -1j)[int(quarter) % 4]
    return complex(cos(radians(degrees)), sin(radians(degrees)))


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


# Result kinds that a simulation also produces (with a loopback); the LF kinds need hardware.
SIMULATED_RESULT_KINDS = ("mw_demod", "mw_raw")

# Result streams of one capture_ai_pulses() run, saved as "<label>__<name>".
# ts: start time of every block. block, counts: one entry per block sent out.
# tags: min(counts, max_tags) entries per block sent out. bins: num_bins each.
CAPTURE_STREAMS = ("ts", "block", "counts", "tags", "bins")

# count_ai_pulses modes: the names of qua.time_tagging's functions.
_TAGGING_MODES = ("high_res", "analog")
# Arrival times (save_times=True). Unit of each mode's tags in ps, and the longest window:
# high_res tags are 32-bit ps, so they repeat every 2**32 ps = 4.29 ms.
_TAG_UNIT_PS = {"high_res": 1, "analog": 500}
_MAX_TIMED_WINDOW_NS = 4000000
# The OPX counts a photon in about the last 100 ns of a window but does not write its time,
# so its array entry would still hold a time from an earlier window (seen on hardware,
# 2026-12-22). Entries are set to this before use; no real tag of a 4 ms window equals it.
_NO_TIME = -1


def _tags_saved(counts, spec):
    """How many arrival times each window saved (at most max_tags)."""
    import numpy as np
    return np.minimum(np.maximum(counts, 0), spec["max_tags"])


def _arrival_fields(tags, counts, start_ns, first_window, spec):
    """Result fields for the arrival times of consecutive windows. tags: raw, in order;
    counts, start_ns: one per window; first_window: index of the first one in the run."""
    import numpy as np
    window = np.repeat(np.arange(counts.size), _tags_saved(counts, spec))
    timed = tags != _NO_TIME
    window, times = window[timed], tags[timed].astype(np.int64) * _TAG_UNIT_PS[spec["mode"]]
    if spec["mode"] == "high_res":
        times = np.where(times < 0, times + 2**32, times)  # past 2.147 ms the OPX's int wraps
    return {
        "arrival_window": (window + first_window).tolist(),
        "arrival_ps": times.tolist(),
        "arrival_run_ps": (start_ns.astype(np.int64)[window] * 1000 + times).tolist(),
        "arrivals_without_time": int(tags.size - times.size),
    }


def _require_threshold(threshold_adc):
    """No default on purpose: the right value depends on the pulses, and a wrong one
    silently counts nothing (the old default, -500, did for 50 mV pulses)."""
    if threshold_adc is None:
        raise ValueError("Set threshold_adc (ADC codes): take a get_ai_voltage trace and choose "
                         "about half the pulse height. Positive pulses give negative codes")


def _result_handle(job, name, kind="result"):
    handle = job.result_handles.get(name)
    if handle is None:
        raise RuntimeError("Missing {} stream: {}".format(kind, name))
    return handle


def _plain_values(data):
    """Fetched stream data (a dict, a structured array or an array) as a plain array."""
    import numpy as np
    if isinstance(data, dict):
        data = data["value"]
    data = np.asarray(data)
    if data.dtype.names and "value" in data.dtype.names:
        data = data["value"]
    return data


def _fetch_range(job, name, start, stop, kind):
    """Values start..stop-1 of a result stream, flattened; refuses a short read."""
    import numpy as np
    if stop <= start:
        return np.zeros(0)
    data = _plain_values(
        _result_handle(job, name, kind).fetch(slice(start, stop), flat_struct=True)).reshape(-1)
    if data.size != stop - start:
        raise RuntimeError("{} stream {} returned {} values, expected {}".format(
            kind.capitalize(), name, data.size, stop - start))
    return data


class _StreamReader:
    """Base of the readers that fetch a running job's streams piece by piece."""

    def __init__(self, job, label, spec):
        self.job, self.label, self.spec = job, label, spec
        self._settled = False

    def _job_state(self):
        """(status as the job gives it, finished). Read the status before the stream
        lengths: once the job has finished, the lengths read after it are final."""
        status = self.job.get_status()
        finished = _state_name(status) in _FINISHED_STATE_NAMES
        if finished and not self._settled:
            # Results can still be on their way to the server just after the job ends.
            self.job.result_handles.wait_for_all_values(timeout=10)
            self._settled = True
        return status, finished


class _CountReader(_StreamReader):
    """Reads a count_ai_pulses() job's counts window by window, while it runs.

    Keeps only running totals, so a run of any length costs little memory here.
    Window start times are QUA clock cycles (4 ns); the gaps between windows (the
    time the OPX takes to store one window and open the next) are measured, not assumed.
    """

    def __init__(self, job, label, spec):
        super().__init__(job, label, spec)
        self._read = 0          # windows fetched so far
        self._t0 = None         # first window's start, in clock cycles
        self._last_start = None
        self._dead_ns = 0
        self._overlap = False
        self._total = 0
        self._saturated = 0
        self._tags_read = 0     # arrival times fetched so far (save_times)

    def _available(self):
        """Windows whose count and start time have both arrived."""
        return min(int(_result_handle(self.job, name, "count").count_so_far())
                   for name in (self.label, self.label + "__starts"))

    def poll(self):
        import numpy as np
        status, finished = self._job_state()
        status = _state_name(status)
        stop = self._available()
        counts, starts = (
            _fetch_range(self.job, name, self._read, stop, "count").astype(np.int64)
            for name in (self.label, self.label + "__starts"))
        first, tags = self._read, None
        if self.spec.get("save_times"):
            # Take only windows whose arrival times have all arrived too.
            name = self.label + "__tags"
            ends = self._tags_read + np.cumsum(_tags_saved(counts, self.spec))
            here = int(_result_handle(self.job, name, "count").count_so_far())
            ready = int(np.searchsorted(ends, here, side="right"))
            counts, starts, stop = counts[:ready], starts[:ready], first + ready
            end = int(ends[ready - 1]) if ready else self._tags_read
            tags = _fetch_range(self.job, name, self._tags_read, end, "count")
            self._tags_read = end
        self._read = stop
        window = self.spec["window_ns"]
        if starts.size:
            if self._t0 is None:
                self._t0 = int(starts[0])
            previous = np.concatenate([[self._last_start if self._last_start is not None else starts[0]],
                                       starts])
            gaps = np.diff(previous)[1 if self._last_start is None else 0:] * 4 - window
            self._overlap = self._overlap or bool(np.any(gaps < 0))
            self._dead_ns += int(np.maximum(gaps, 0).sum())
            self._last_start = int(starts[-1])
        saturated = counts >= self.spec["max_tags"]
        self._total += int(counts.sum())
        self._saturated += int(saturated.sum())
        live_s = self._read * window * 1e-9
        valid = not self._saturated and not self._overlap
        start_ns = (starts - (self._t0 or 0)) * 4
        arrivals = {} if tags is None else _arrival_fields(tags, counts, start_ns, first, self.spec)
        return {
            **arrivals,
            "counts": counts.tolist(),
            "window_start_ns": start_ns.tolist(),
            "saturated": saturated.tolist(),
            "windows_read": self._read, "windows_requested": self.spec["num_windows"],
            "window_ns": window, "total_counts": self._total, "live_time_s": live_s,
            "count_rate_hz": self._total / live_s if valid and live_s else None,
            "saturated_windows": self._saturated, "dead_ns": self._dead_ns,
            "timing_overlap": self._overlap, "status": status,
            # Values that arrive after the settling wait timed out still need a poll.
            "finished": finished and self._read >= self._available(),
        }


class _CaptureReader(_StreamReader):
    """Reads a capture_ai_pulses() job's streams piece by piece while it runs.

    Memory stays small however long the run is: only blocks that were sent out
    are kept, and the block start times are reduced to a dead-time total plus
    a list of gaps longer than min_gap_ns as they arrive.
    """

    MAX_TIMES_KEPT = 1000000  # block start times held while waiting for their blocks
    MAX_GAPS = 100000         # gaps listed one by one; all are in dead_ns regardless

    def __init__(self, job, label, spec, min_gap_ns=1000):
        import numpy as np
        super().__init__(job, label, spec)
        self._np = np
        self.min_gap_ns = min_gap_ns
        self._read = {name: 0 for name in CAPTURE_STREAMS}  # values fetched so far
        self._times = np.zeros(0, dtype=np.int64)  # raw start times, from block _base on
        self._base = 0
        self._gaps_done = 0  # start times up to this block are already in the gap figures
        self._t0 = self._unit = None
        self._dead_ns = 0
        self._overlap = self._truncated = False
        self._gaps_listed = 0
        self._estimated = 0
        self._queue = {name: np.zeros(0) for name in ("block", "counts", "tags", "bins")}
        self._stash = None

    def _stream(self, name):
        return "{}__{}".format(self.label, name)

    def _new_values(self, name):
        """The values of stream `name` that arrived since the last call."""
        stop = int(_result_handle(self.job, self._stream(name), "capture").count_so_far())
        data = _fetch_range(self.job, self._stream(name), self._read[name], stop, "capture")
        self._read[name] += data.size
        return data

    def _take_times(self, new):
        np = self._np
        if new.size == 0:
            return []
        new = new.astype(np.int64)
        if self._t0 is None:
            self._t0 = int(new[0])
        self._times = np.concatenate([self._times, new])
        block_ns = self.spec["block_ns"]
        if self._unit is None:
            if self._times.size < 3:
                return []
            # The SDK does not say whether timestamps are ns or 4 ns clock cycles;
            # blocks can't start closer together than block_ns, which tells them apart.
            spacing = float(np.median(np.diff(self._times[:1000])))
            self._unit = 4 if spacing < 0.6 * block_ns else 1
        span = self._times[self._gaps_done - self._base:]
        self._gaps_done = self._base + self._times.size - 1
        gaps = np.diff(span) * self._unit - block_ns
        if np.any(gaps < 0):
            self._overlap = True
        self._dead_ns += int(np.maximum(gaps, 0).sum())
        long_gaps = np.flatnonzero(gaps >= self.min_gap_ns)
        room = self.MAX_GAPS - self._gaps_listed
        if long_gaps.size > room:
            long_gaps, self._truncated = long_gaps[:max(room, 0)], True
        self._gaps_listed += long_gaps.size
        return [((int(span[g]) - self._t0) * self._unit + block_ns, int(gaps[g]))
                for g in long_gaps]

    def _block_time(self, block):
        """ns from the first block's start, or an estimate if it was dropped."""
        known = self._base + self._times.size
        if self._unit is not None and self._base <= block < known:
            return (int(self._times[block - self._base]) - self._t0) * self._unit, False
        self._estimated += 1
        return block * self.spec["block_ns"] + self._dead_ns * block / max(known, 1), True

    def _collect(self):
        np = self._np
        status, finished = self._job_state()
        for name in ("block", "counts", "tags", "bins"):
            self._queue[name] = np.concatenate([self._queue[name], self._new_values(name)])
        new_gaps = self._take_times(self._new_values("ts"))
        if finished and self._unit is None and self._times.size:
            self._unit = 4  # too few blocks to tell; the driver's usual assumption
            new_gaps += self._take_times(np.zeros(0, dtype=np.int64))
        spec = self.spec
        queue = self._queue
        sent = min(queue["block"].size, queue["counts"].size)
        events, tag_at, bin_at, done = [], 0, 0, 0
        known = self._base + self._times.size
        for n in range(sent):
            block, counts = int(queue["block"][n]), int(queue["counts"][n])
            n_tags = min(counts, spec["max_tags"])
            if (queue["tags"].size - tag_at < n_tags
                    or queue["bins"].size - bin_at < spec["num_bins"]):
                break
            if block >= known and not finished:
                break  # its start time hasn't arrived yet
            t_ns, estimated = self._block_time(block)
            events.append({
                "block": block, "t_ns": t_ns, "time_estimated": estimated,
                "counts": counts, "saturated": counts >= spec["max_tags"],
                "tags_ns": queue["tags"][tag_at:tag_at + n_tags].astype(np.int64).tolist(),
                "bins": queue["bins"][bin_at:bin_at + spec["num_bins"]].astype(float).tolist(),
            })
            tag_at += n_tags
            bin_at += spec["num_bins"]
            done += 1
        for name, used in (("block", done), ("counts", done), ("tags", tag_at), ("bins", bin_at)):
            queue[name] = queue[name][used:]
        # Later blocks sent out can only be newer than the last one read.
        keep_from = events[-1]["block"] + 1 if events else self._base
        keep_from = max(keep_from, known - self.MAX_TIMES_KEPT)
        keep_from = min(keep_from, self._gaps_done, known - 1) if known else 0
        if keep_from > self._base:
            self._times = self._times[keep_from - self._base:]
            self._base = keep_from
        blocks = self._read["ts"]
        span_ns = 0
        if self._unit is not None and self._times.size:
            span_ns = int(self._times[-1] - self._t0) * self._unit + spec["block_ns"]
        handle = self.job.result_handles.get(self._stream("ts"))
        data_loss = bool(handle is not None and finished and handle.has_dataloss())
        return {
            "events": events, "new_gaps": new_gaps, "status": status,
            "finished": finished and not any(q.size for q in queue.values()),
            "blocks_measured": blocks, "blocks_requested": spec["num_blocks"],
            "watched_ns": blocks * spec["block_ns"], "span_ns": span_ns,
            "dead_ns": self._dead_ns, "timestamp_unit_ns": self._unit,
            "timing_overlap": self._overlap, "gaps_truncated": self._truncated,
            "times_estimated": self._estimated, "data_loss": data_loss,
        }

    def stash(self):
        """Read everything now (the job has finished); later polls return it."""
        if self._stash is None:
            self._stash = self._collect()

    def poll(self):
        if self._stash is None:
            return self._collect()
        update, self._stash = self._stash, dict(self._stash, events=[], new_gaps=[])
        return update


def _count_summary(counts, starts, spec, tags=None):
    """get_results() fields of a finished count_ai_pulses() run: counts and window
    start times (QUA clock cycles) of every window. Rates use gate live time, not
    host wall time; saturated or overlapping windows give None rates."""
    import numpy as np
    counts, starts = counts.astype(np.int64), starts.astype(np.int64)
    expected, window = spec["num_windows"], spec["window_ns"]
    if counts.size != expected or starts.size != expected:
        raise RuntimeError("Missing counting gates; refusing a partial rate estimate")
    if np.any(counts < 0) or np.any(np.diff(starts) < 0):
        raise RuntimeError("Invalid count data or non-monotonic timestamps")
    start_ns = (starts - starts[0]) * 4
    gaps = np.diff(start_ns) - window
    saturated = counts >= spec["max_tags"]
    invalid = bool(np.any(saturated))
    overlap = bool(np.any(gaps < 0))
    live_s = expected * window * 1e-9
    arrivals = {}
    if spec.get("save_times"):
        if tags is None or tags.size != int(_tags_saved(counts, spec).sum()):
            raise RuntimeError("Missing arrival times")
        arrivals = _arrival_fields(tags, counts, start_ns, 0, spec)
    return dict(
        arrivals,
        counts=counts.tolist(), window_start_ns=start_ns.tolist(),
        saturated=saturated.tolist(), total_counts=int(counts.sum()),
        requested_live_time_s=live_s,
        live_time_s=None if invalid or overlap else live_s,
        count_rate_hz=None if invalid or overlap else int(counts.sum()) / live_s,
        measurement_span_s=None if invalid else float(start_ns[-1] + window) * 1e-9,
        inter_window_gap_s=None if invalid else float(np.maximum(gaps, 0).sum()) * 1e-9,
        timing_overlap=overlap,
        valid=not invalid and not overlap,
    )


def _clock_rate(nodes, elements):
    """1e9 / body_ns of the first for-loop whose body only plays one digital-output element
    and waits on it (a clock), else None."""
    for node in nodes:
        if node["op"] == "for" and node.get("body_ns"):
            body = node["body"]
            plays = {n["element"] for n in body if n["op"] == "play"}
            if (len(plays) == 1 and elements[next(iter(plays))]["kind"] == "do"
                    and all(n["op"] in ("play", "wait") and set(n.get("elements", plays)) == plays
                            for n in body)):
                return 1e9 / node["body_ns"]
        rate = _clock_rate(node.get("body", []), elements)
        if rate:
            return rate
    return None


class _ForBlock:
    """What Driver.for_ returns: leaving its `with` block ends the loop.

    Plain __enter__/__exit__ methods, so it also works through Pylabnet RPC."""

    def __init__(self, driver, var_name):
        self._driver, self._var_name = driver, var_name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._driver._end_for(self._var_name)
        except RuntimeError:
            if exc_type is None:
                raise
            # Let the error raised inside the block through, not this follow-on one.
        return False


class Driver:
    """One session on the OPX1000: build a stack of operations, then execute() it.

    build_stack() starts a sequence; the create_new_*/set_*/play_*/measure_* methods,
    loops, delay() and align() queue onto it; execute() builds the QUA program, checks
    it against the MW allowlist once more, and runs it (or simulates it).
    """

    def __init__(
        self, device_name="OPX1000", logger=None, dummy=False, *,
        qop_ip=None, cluster_name=None, hardware_config=None, mw_output_limits=None,
        module_lock=None, owner=None, sequence_log=None,
    ):
        """mw_output_limits: MW safety allowlist; defaults to OPX1000Config's.
        A hardware_config that breaks MW safety limits is rejected here.
        module_lock: ModuleLock shared with other sessions (the server passes one);
        owner: label shown to others when this session holds a module.
        sequence_log: SequenceLog shared with other sessions (the server passes one).
        """
        self.dev = device_name
        self.log = None
        if logger is not None:
            from pylabnet.utils.logging.logger import LogHandler
            self.log = LogHandler(logger=logger)
        self.dummy = dummy
        self.qop_ip = opx_cfg.qop_ip if qop_ip is None else qop_ip
        self.cluster_name = opx_cfg.cluster_name if cluster_name is None else cluster_name

        # Sharing the OPX with other sessions.
        self.owner = device_name if owner is None else owner
        self._module_lock = ModuleLock() if module_lock is None else module_lock
        self._sequence_log = SequenceLog() if sequence_log is None else sequence_log
        self._lock = threading.RLock()  # guards QM/job state against other sessions

        # Config and the MW allowlist; checked before anything else happens.
        self._base_config = deepcopy(
            opx_cfg.config if hardware_config is None else hardware_config
        )
        self._mw_limits = deepcopy(
            opx_cfg.mw_output_limits if mw_output_limits is None else mw_output_limits
        )
        self._check_mw_safety(self._base_config)

        # The stack being built (reset by build_stack()).
        self.elem_counters = defaultdict(int)
        self._clear_stack()
        self.adding_to_stack = False

        # Connection, jobs and results.
        self.qmm = None
        self.qm = None
        self.job = None  # the last job, hardware or simulated
        self._hw_job = None  # the last hardware job
        self._job_simulated = False
        self._jobs = {}  # job id -> job, this session's last _JOBS_KEPT submissions
        self._pending_record = None  # record of the program being submitted right now
        self._last_program = None  # (QUA program, config) of the last submission
        self._last_result_specs = {}  # _result_specs of the last submission
        self._result_job = None  # the job those results belong to
        self._cached_results = None  # results kept when the modules were handed over
        self._cached_for = None  # the job of _cached_results
        self._capture_readers = {}
        self._count_readers = {}

    # ------------------------------------------------------------------
    # The stack, and helpers shared by the methods that queue onto it.
    # ------------------------------------------------------------------
    def build_stack(self):
        """Start a fresh sequence, resetting generated definitions and counters.

        Does not stop an already submitted hardware job. Any custom persistent
        definitions must be supplied in hardware_config at construction time.
        """
        self._clear_stack()
        self.adding_to_stack = True

    def _clear_stack(self):
        self.config = deepcopy(self._base_config)
        self.elem_counters.clear()
        self.elems = []
        self.stack = []
        self._input_gains = {}  # (controller, slot, input) -> gain_db of this stack
        self._result_specs = {}  # label -> what a measurement in the stack records
        self._loops = {}  # label -> {"count", "average"} of this stack's loops
        self._for_vars = {}  # for_() variable name -> int or "fixed"
        self._mw_pairs = {}  # I/Q pair name -> (I element, Q element), see create_new_mw_iq_pair
        self._blocks = []  # open loop_start()/for_() blocks, innermost last: (kind, label)

    @property
    def _open_loops(self):
        """Labels of the open loop_start() loops, innermost last."""
        return [label for kind, label in self._blocks if kind == "loop"]

    def _require_stack(self):
        if not self.adding_to_stack:
            raise RuntimeError("Call build_stack() before queuing operations")

    def _require_no_loop(self, what):
        if self._blocks:
            raise ValueError("{} cannot be queued inside a loop_start() or for_() loop".format(what))

    def _check_result_label(self, label, in_loop=False):
        self._require_stack()
        if not in_loop:
            self._require_no_loop("This acquisition")
        if not isinstance(label, str) or not label.isidentifier() or "__" in label:
            raise ValueError("Result label must be an identifier without double underscores")
        if label in self._result_specs:
            raise ValueError("Duplicate result label: " + label)

    def _fem(self, controller, slot):
        """The config of FEM `slot` of an OPX1000 controller."""
        try:
            control = self.config["controllers"][controller]
            fem = control["fems"][slot]
        except KeyError:
            raise ValueError("Unknown controller/FEM: {} slot {}".format(controller, slot)) from None
        if control.get("type") != "opx1000":
            raise ValueError("Controller {} must be configured as opx1000".format(controller))
        return fem

    def _new_name(self, key, base, waveform_suffixes=()):
        """A new element name "<base>_<n>", n counted per key, whose pulse
        "<name>_pulse" and waveforms "<name><suffix>" are unused too."""
        while True:
            self.elem_counters[key] += 1
            name = "{}_{}".format(base, self.elem_counters[key])
            if (name not in self.config["elements"] and name not in self._mw_pairs
                    and name + "_pulse" not in self.config["pulses"]
                    and all(name + suffix not in self.config["waveforms"]
                            for suffix in waveform_suffixes)):
                return name

    def _operation(self, element, pulse):
        """`pulse`, checked to be an operation of element; None picks its only one."""
        operations = self.config["elements"][element]["operations"]
        if pulse is None:
            if len(operations) != 1:
                raise ValueError("Specify pulse when an element has multiple operations")
            pulse = next(iter(operations))
        if pulse not in operations:
            raise ValueError("Element has no operation named {}".format(pulse))
        return pulse

    def _always_on_marker(self, name):
        """Add digital waveform `name`, high for a whole pulse; return name. Used by
        digital outputs ("ON") and by inputs, which record raw ADC data only while
        their pulse's marker is high (_ADC_GATE)."""
        value = {"samples": [(1, 0)]}
        markers = self.config.setdefault("digital_waveforms", {})
        if markers.get(name, value) != value:
            raise ValueError("Digital waveform {!r} has conflicting contents".format(name))
        markers[name] = value
        return name

    # ------------------------------------------------------------------
    # LF-FEM analog outputs.
    # ------------------------------------------------------------------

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
        fem = self._fem(controller, slot)
        if fem.get("type") != "LF":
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

        name = self._new_name((controller, slot, channel),
                              "ao_{}_fem{}_ch{}".format(controller, slot, channel), ("_wf",))
        pulse_name, waveform_name = name + "_pulse", name + "_wf"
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
        self.stack.append(("play", element, self._operation(element, pulse)))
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
        self._require_no_loop("pulse_train")
        pulse_count = _integer(pulse_count, "pulse_count")
        period_ns, length = _duration_ns(period_ns), _duration_ns(length)
        gap = period_ns - length
        if pulse_count > _QUA_INT_MAX or period_ns // 4 > _QUA_INT_MAX:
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
    # LF-FEM digital outputs (e.g. the clock of the atom experiments, slot 3 DO1).
    # ------------------------------------------------------------------
    def create_new_do_elem(
        self, do_channel=None, length=opx_cfg.default_length, delay=0, buffer=0, *,
        fem_slot=opx_cfg.default_fem_slot, controller=opx_cfg.default_controller,
    ):
        """Create a digital-output element; return its unique name.

        Its one operation, "ON", holds LF digital output do_channel (1-8) of fem_slot
        high for `length` ns (>= 16, a multiple of 4). delay: ns the output is shifted
        later; buffer: ns added before and after the high time (both >= 0).
        """
        channel = _integer(do_channel, "do_channel")
        slot = _integer(fem_slot, "fem_slot")
        length = _duration_ns(length)
        delay = _integer(delay, "delay", minimum=0)
        buffer = _integer(buffer, "buffer", minimum=0)
        fem = self._fem(controller, slot)
        if fem.get("type") != "LF":
            raise ValueError("Digital outputs are supported on OPX1000 LF-FEM slots only")
        if channel not in fem.get("digital_outputs", {}):
            raise ValueError("do_channel must select a configured LF digital output 1-8")
        self._always_on_marker("ON")
        name = self._new_name(("do", controller, slot, channel),
                              "do_{}_fem{}_ch{}".format(controller, slot, channel))
        self.config["elements"][name] = {
            "digitalInputs": {"marker": {"port": (controller, slot, channel),
                                         "delay": delay, "buffer": buffer}},
            "operations": {"ON": name + "_pulse"},
        }
        self.config["pulses"][name + "_pulse"] = {
            "operation": "control", "length": length, "digital_marker": "ON",
        }
        self.elems.append(name)
        return name

    def set_digital_voltage(
        self, element=None, pulse="ON", do_channel=None, simulate=False,
        length=opx_cfg.default_length, delay=0, buffer=0, *,
        fem_slot=opx_cfg.default_fem_slot, controller=opx_cfg.default_controller,
    ):
        """Queue ONE digital pulse; return its element name.

        An existing element plays its own "ON" pulse (the other arguments are then
        unused). With element=None a new one is made with create_new_do_elem.
        simulate: kept for older scripts, must be False; use execute(simulate=True).
        """
        self._require_stack()
        if simulate:
            raise ValueError("set_digital_voltage(simulate=True) is not supported: "
                             "queue the pulse, then execute(simulate=True)")
        if element is None:
            element = self.create_new_do_elem(
                do_channel=do_channel, length=length, delay=delay, buffer=buffer,
                fem_slot=fem_slot, controller=controller)
        config = self.config["elements"].get(element)
        if config is None or "digitalInputs" not in config:
            raise ValueError("Unknown digital-output element: {}".format(element))
        pulse = "ON" if pulse is None else pulse
        if pulse not in config["operations"]:
            raise ValueError("Element has no operation named {}".format(pulse))
        self.stack.append(("play", element, pulse))
        return element

    # ------------------------------------------------------------------
    # Timing: for_() loops, waits and alignment.
    # for_() is a QUA for-loop over a named variable, used as a context manager:
    #     with opx.for_("i", 0, n, 1):
    #         ...
    # It is for timing (clocks, repeats). Around MW measurements use loop_start()/
    # loop_end() (below): they shape and average the results. Both kinds nest.
    # ------------------------------------------------------------------
    def for_(self, var_name, start, stop, step=1):
        """Open a QUA loop: var_name = start, start + step, ... while it is before stop.

        Returns a context manager; the loop ends when its `with` block does. Values
        are integers (or numbers, making the variable fixed-point); step may be
        negative but not 0. Loops nest; a name may be reused by loops that don't nest.
        """
        self._require_stack()
        if not isinstance(var_name, str) or not var_name.isidentifier():
            raise ValueError("for_ variable name must be an identifier")
        if var_name in self._loops:
            raise ValueError("for_ variable {!r} is already a loop_start() label".format(var_name))
        if any(label == var_name for _, label in self._blocks):
            raise ValueError("for_ variable {!r} is already used by an enclosing loop".format(var_name))
        values = []
        for value, name in ((start, "start"), (stop, "stop"), (step, "step")):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("for_ {} must be a finite number".format(name))
            values.append(value)
        start, stop, step = values
        if step == 0:
            raise ValueError("for_ step must not be 0")
        kind = int if all(isinstance(v, Integral) for v in values) else "fixed"
        if kind is int and max(abs(start), abs(stop), abs(start + step)) > _QUA_INT_MAX:
            raise ValueError("for_ values exceed the QUA integer range")
        if self._for_vars.setdefault(var_name, kind) != kind:
            raise ValueError("for_ variable {!r} is used both as an integer and a fixed-point "
                             "number".format(var_name))
        self._blocks.append(("for", var_name))
        self.stack.append(("for_start", var_name, start, stop, step))
        return _ForBlock(self, var_name)

    def _end_for(self, var_name):
        """Close for_(var_name); called when its `with` block ends."""
        if ("for", var_name) not in self._blocks:
            raise RuntimeError("for_({!r}) is not open (was build_stack() called inside it?)".format(
                var_name))
        if self._blocks[-1] != ("for", var_name):
            raise RuntimeError("for_({!r}) ended while an inner loop is still open".format(var_name))
        self._blocks.pop()
        self.stack.append(("for_end", var_name))

    def _elements(self, elements):
        """Element names from one name or several; an I/Q pair gives its two elements."""
        elements = (elements,) if isinstance(elements, str) else tuple(elements or ())
        expanded = []
        for element in elements:
            if element in self._mw_pairs:
                expanded.extend(self._mw_pairs[element])
            elif element in self.config["elements"]:
                expanded.append(element)
            else:
                raise ValueError("Unknown element: {}".format(element))
        return tuple(expanded)

    def delay(self, length, elements=None, *, loop=None):
        """Queue a wait in ns (>=16, multiple of 4); None waits on all elements.

        length may also be a list with one wait per iteration of the open loop_start()
        loop `loop` (e.g. the delay of a T1 or Ramsey sweep)."""
        self._require_stack()
        elements = self._elements(elements)
        if isinstance(length, (list, tuple)):
            cycles = self._per_iteration(length, loop, "length", lambda v: _duration_ns(v) // 4)
            self.stack.append(("wait_var", cycles, elements, loop))
        elif loop is not None:
            raise ValueError("delay: loop={!r} needs a list of lengths".format(loop))
        else:
            self.stack.append(("wait", _duration_ns(length) // 4, elements))

    def align(self, *elements):
        """Queue synchronization of named elements, or all elements if omitted."""
        self._require_stack()
        self.stack.append(("align", self._elements(elements)))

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
    def _mw_check_coupled_bands(slot, outputs, inputs=None):
        for a, b in opx_cfg.mw_coupled_output_pairs:
            if a in outputs and b in outputs:
                band_a, band_b = outputs[a]["band"], outputs[b]["band"]
                if band_a != band_b and {band_a, band_b} != {1, 3}:
                    raise ValueError(
                        "Slot {} outputs {} and {} are coupled: they must share a band or "
                        "use bands 1 and 3".format(slot, a, b)
                    )
        for out, ai in opx_cfg.mw_coupled_output_input_pairs:
            if out in outputs and ai in (inputs or {}):
                if outputs[out]["band"] != inputs[ai]["band"]:
                    raise ValueError(
                        "Slot {} output {} and input {} are coupled: they must share a band".format(
                            slot, out, ai)
                    )

    _MW_INPUT_KEYS = {"band", "downconverter_frequency", "sampling_rate", "gain_db", "shareable"}

    @classmethod
    def _mw_check_input(cls, slot, port, input_config):
        """Validate one MW input port's config; return its band."""
        if port not in opx_cfg.mw_input_ports:
            raise ValueError("Slot {}: MW input must be one of {}".format(slot, opx_cfg.mw_input_ports))
        if not isinstance(input_config, dict) or set(input_config) - cls._MW_INPUT_KEYS:
            raise ValueError("MW input config may only use keys {}".format(sorted(cls._MW_INPUT_KEYS)))
        band = input_config.get("band")
        if isinstance(band, bool) or band not in opx_cfg.mw_bands_hz:
            raise ValueError("MW input band must be one of {}".format(sorted(opx_cfg.mw_bands_hz)))
        if "downconverter_frequency" not in input_config:
            raise ValueError("Slot {} input {}: downconverter_frequency is required".format(slot, port))
        down_hz = _whole_hz(input_config["downconverter_frequency"], "downconverter_frequency")
        band_low, band_high = opx_cfg.mw_bands_hz[band]
        if not band_low <= down_hz <= band_high:
            raise ValueError("Slot {} input {}: downconverter {} Hz is outside band {} ({}-{} Hz)".format(
                slot, port, down_hz, band, band_low, band_high))
        if input_config.get("sampling_rate", 1e9) != 1e9:
            raise ValueError("MW inputs run at 1 GS/s only")
        low, high = opx_cfg.mw_input_gain_db_range
        gain = _integer(input_config.get("gain_db", 0), "gain_db", minimum=low)
        if gain > high:
            raise ValueError("gain_db must be {}..{}".format(low, high))
        return band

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
        mw_inputs = {}
        for controller, control in config.get("controllers", {}).items():
            for slot, fem in control.get("fems", {}).items():
                if fem.get("type") != "MW":
                    continue
                if set(fem) - {"type", "analog_outputs", "analog_inputs"}:
                    raise ValueError(
                        "MW-FEM slot {}: only analog_outputs and analog_inputs are supported "
                        "(digital ports are not)".format(slot)
                    )
                outputs = fem.get("analog_outputs", {})
                bands = {}
                for port, port_config in outputs.items():
                    band, _ = self._mw_check_port(slot, port, port_config)
                    bands[port] = {"band": band}
                inputs = fem.get("analog_inputs", {})
                input_bands = {port: {"band": self._mw_check_input(slot, port, input_config)}
                               for port, input_config in inputs.items()}
                self._mw_check_coupled_bands(slot, bands, input_bands)
                mw_fems[(controller, slot)] = outputs
                mw_inputs[(controller, slot)] = inputs

        def is_mw(port_ref):
            return isinstance(port_ref, (tuple, list)) and tuple(port_ref[:2]) in mw_fems

        for name, element in config.get("elements", {}).items():
            if "MWOutput" in element:
                # A readout element: measured on a MW input, and it must also play its pulse.
                if "MWInput" not in element:
                    raise ValueError("Element {}: a MW readout element (MWOutput) also needs "
                                     "an MWInput".format(name))
                in_ref = tuple(element["MWOutput"].get("port", ()))
                if len(in_ref) != 3 or in_ref[:2] not in mw_fems or in_ref[2] not in mw_inputs[in_ref[:2]]:
                    raise ValueError("Element {}: MWOutput port must be a configured "
                                     "(controller, MW slot, input)".format(name))
                tof = _integer(element.get("time_of_flight"), "time_of_flight",
                               minimum=opx_cfg.min_time_of_flight_ns)
                if tof % 4:
                    raise ValueError("Element {}: time_of_flight must be a multiple of 4 ns".format(name))
            refs = []
            if "singleInput" in element:
                refs.append(element["singleInput"].get("port"))
            refs.extend(element.get("outputs", {}).values())
            mix = element.get("mixInputs", {})
            refs.extend(mix.get(key) for key in ("I", "Q"))
            refs.extend(marker.get("port") for marker in element.get("digitalInputs", {}).values())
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
        length = _duration_ns(length)
        fem, outputs, full_scale, if_hz = self._mw_output_setup(
            controller, slot, channel, band, full_scale_power_dbm, upconverter,
            upconverter_frequency_hz, if_frequency_hz)
        i_wave, q_wave = self._mw_waveforms(
            slot, channel, full_scale, pulse, fs_amplitude, length,
            wave_function_i, wave_function_q, gauss_sd)

        name, pulse_name, wf_i, wf_q = self._new_mw_names("mw", controller, slot, channel)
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

    def _mw_output_setup(self, controller, slot, channel, band, full_scale_power_dbm,
                         upconverter, upconverter_frequency_hz, if_frequency_hz):
        """Check a MW output port for a new element. Return (fem, its new analog_outputs,
        full scale dBm, IF Hz); self.config is not changed (the caller stores outputs)."""
        fem = self._fem(controller, slot)
        if fem.get("type") != "MW":
            raise ValueError("MW elements require an OPX1000 MW-FEM slot")
        if channel not in opx_cfg.mw_output_ports:
            raise ValueError("mw_channel must be a MW output port 1-8")
        self._mw_port_limits(slot, channel)  # refuse early if the port isn't enabled
        if isinstance(upconverter, bool) or upconverter not in (1, 2):
            raise ValueError("upconverter must be 1 or 2")
        lo_hz = _whole_hz(upconverter_frequency_hz, "upconverter_frequency_hz")
        if_hz = _whole_hz(if_frequency_hz, "if_frequency_hz")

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
        self._mw_check_coupled_bands(slot, outputs, fem.get("analog_inputs", {}))
        self._mw_check_span(slot, channel, band, lo_hz, if_hz)
        return fem, outputs, full_scale, if_hz

    def _mw_waveforms(self, slot, channel, full_scale, pulse, fs_amplitude, length,
                      wave_function_i=None, wave_function_q=None, gauss_sd=None):
        """Return the (I, Q) waveform definitions of a MW pulse, refused if too strong."""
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
        self._mw_check_wave_power(slot, channel, full_scale, i_wave, q_wave)
        return i_wave, q_wave

    def _mw_check_wave_power(self, slot, port, full_scale, i_wave, q_wave):
        """_mw_check_power for a pair of waveform definitions."""
        probe = {"pulses": {"p": {"waveforms": {"I": "i", "Q": "q"}}},
                 "waveforms": {"i": i_wave, "q": q_wave}}
        self._mw_check_power(slot, port, full_scale, *self._mw_iq_samples(probe, "p"))

    @staticmethod
    def _rotate(i_wave, q_wave, factor):
        """(I, Q) waveforms of factor * (I + jQ); constants stay constant."""
        if i_wave["type"] == q_wave["type"] == "constant":
            value = factor * complex(i_wave["sample"], q_wave["sample"])
            return ({"type": "constant", "sample": value.real},
                    {"type": "constant", "sample": value.imag})
        def samples(wave, n):
            return wave["samples"] if wave["type"] == "arbitrary" else [wave["sample"]] * n
        n = max(len(w["samples"]) for w in (i_wave, q_wave) if w["type"] == "arbitrary")
        values = [factor * complex(i, q) for i, q in zip(samples(i_wave, n), samples(q_wave, n))]
        return ({"type": "arbitrary", "samples": [v.real for v in values]},
                {"type": "arbitrary", "samples": [v.imag for v in values]})

    def _new_mw_names(self, kind, controller, slot, channel):
        """Unused (element, pulse, I waveform, Q waveform) names for a new MW element."""
        name = self._new_name((kind, controller, slot, channel),
                              "{}_{}_fem{}_ch{}".format(kind, controller, slot, channel),
                              ("_I_wf", "_Q_wf"))
        return name, name + "_pulse", name + "_I_wf", name + "_Q_wf"

    def create_new_mw_readout_elem(
        self, mw_channel=None, ai_channel=None, *, fem_slot=None, band=None,
        upconverter_frequency_hz=None, downconverter_frequency_hz=None, if_frequency_hz=0,
        full_scale_power_dbm=-11, fs_amplitude=0.1, length=opx_cfg.default_length,
        time_of_flight=opx_cfg.min_time_of_flight_ns, gain_db=0, upconverter=1,
        controller=opx_cfg.default_controller,
    ):
        """Create a MW readout element: a constant pulse out of output mw_channel, measured
        on MW input ai_channel (1 or 2). Return its unique name.

        Output arguments are as in create_new_mw_elem (the output port must be in
        mw_output_limits). The element has one operation, "readout": a measurement
        pulse of `length` ns, I = fs_amplitude and Q = 0 (fractions of full scale), with
        a digital marker (needed for raw ADC traces) and integration weights "cos",
        "sin" and "minus_sin" over the whole pulse (for measure_mw). The input uses the
        same band; downconverter_frequency_hz defaults to the upconverter frequency, so
        the input sees the tone at its IF. time_of_flight: ns, >= 28, multiple of 4.
        gain_db: the input's gain. All elements on one input in a stack must agree.
        """
        channel = _integer(mw_channel, "mw_channel")
        ai = _integer(ai_channel, "ai_channel")
        if fem_slot is None or band is None or upconverter_frequency_hz is None:
            raise ValueError("MW readout needs explicit fem_slot, band and upconverter_frequency_hz")
        slot = _integer(fem_slot, "fem_slot")
        length = _duration_ns(length)
        time_of_flight = _integer(time_of_flight, "time_of_flight", minimum=opx_cfg.min_time_of_flight_ns)
        if time_of_flight % 4:
            raise ValueError("time_of_flight must be a multiple of 4 ns")
        fem, outputs, full_scale, if_hz = self._mw_output_setup(
            controller, slot, channel, band, full_scale_power_dbm, upconverter,
            upconverter_frequency_hz, if_frequency_hz)
        down_hz = upconverter_frequency_hz if downconverter_frequency_hz is None else downconverter_frequency_hz
        input_config = {"band": band, "downconverter_frequency": _whole_hz(down_hz, "downconverter_frequency_hz"),
                        "sampling_rate": 1e9, "gain_db": gain_db}
        self._mw_check_input(slot, ai, input_config)
        inputs = deepcopy(fem.get("analog_inputs", {}))
        if ai in inputs and inputs[ai] != input_config:
            raise ValueError("Slot {} input {} is already set up as {} in this stack; all its "
                             "readout elements must match".format(slot, ai, inputs[ai]))
        inputs[ai] = input_config
        self._mw_check_coupled_bands(slot, outputs, inputs)
        i_wave, q_wave = self._mw_waveforms(slot, channel, full_scale, "const", fs_amplitude, length)

        name, pulse_name, wf_i, wf_q = self._new_mw_names("mwro", controller, slot, channel)
        marker = self._always_on_marker(_ADC_GATE)  # needed for raw ADC traces
        fem["analog_outputs"] = outputs
        fem["analog_inputs"] = inputs
        weights = {"cos": (1.0, 0.0), "sin": (0.0, 1.0), "minus_sin": (0.0, -1.0)}
        for key, (cosine, sine) in weights.items():
            self.config.setdefault("integration_weights", {})[name + "_" + key] = {
                "cosine": [(cosine, length)], "sine": [(sine, length)]}
        self.config["elements"][name] = {
            "MWInput": {"port": (controller, slot, channel), "upconverter": upconverter},
            "MWOutput": {"port": (controller, slot, ai)},
            "intermediate_frequency": int(if_hz),
            "time_of_flight": time_of_flight, "smearing": 0,
            "operations": {"readout": pulse_name},
        }
        self.config["pulses"][pulse_name] = {
            "operation": "measurement", "length": length,
            "waveforms": {"I": wf_i, "Q": wf_q}, "digital_marker": marker,
            "integration_weights": {key: name + "_" + key for key in weights},
        }
        self.config["waveforms"][wf_i] = i_wave
        self.config["waveforms"][wf_q] = q_wave
        self.elems.append(name)
        return name

    # ------------------------------------------------------------------
    # I/Q pairs: two MW outputs at the same frequency, 90 degrees apart, driving the I and
    # Q inputs of an external I/Q mixer (the mm-wave upconverter: MW slot 2 outputs 6/7).
    # ------------------------------------------------------------------
    def create_new_mw_iq_pair(
        self, i_channel=None, q_channel=None, *, fem_slot=None, band=None,
        upconverter_frequency_hz=None, if_frequency_hz=0, full_scale_power_dbm=-11,
        fs_amplitude=0.1, length=opx_cfg.default_length, pulse="const", gauss_sd=None,
        phase_deg=90.0, q_gain=1.0, readout_input=None,
        downconverter_frequency_hz=None, time_of_flight=opx_cfg.min_time_of_flight_ns,
        gain_db=0, upconverter=1, controller=opx_cfg.default_controller,
    ):
        """Create an I/Q pair on two MW outputs; return its name, usable wherever a MW
        element name is (play_mw, set_mw_frequency, measure_mw, align, delay).

        Both outputs play the same pulse at the same LO + IF. The Q output's is turned
        by phase_deg (nominally 90) and scaled by q_gain: the two trims that null the
        external mixer's image (tune them on a spectrum analyzer). Both ports must be in
        mw_output_limits, share band and full scale, and the pair keeps them in step:
        every operation on the pair aligns the two first.

        readout_input: a MW input (1 or 2). The pair then reads out: measure_mw(pair)
        plays both outputs and records the input (via the I element; pulse must be
        "const"). downconverter_frequency_hz, time_of_flight, gain_db: as in
        create_new_mw_readout_elem. Other arguments as in create_new_mw_elem.
        """
        i_ch, q_ch = _integer(i_channel, "i_channel"), _integer(q_channel, "q_channel")
        if i_ch == q_ch:
            raise ValueError("The I and Q outputs must differ")
        q_gain = _finite(q_gain, "q_gain")
        if not 0 < q_gain <= 2:
            raise ValueError("q_gain must be in (0, 2]")
        if readout_input is not None and pulse != "const":
            raise ValueError("A readout I/Q pair plays a constant pulse")
        rotation = q_gain * complex(_cos_sin(_finite(phase_deg, "phase_deg")))
        common = dict(fem_slot=fem_slot, band=band, upconverter_frequency_hz=upconverter_frequency_hz,
                      if_frequency_hz=if_frequency_hz, full_scale_power_dbm=full_scale_power_dbm,
                      fs_amplitude=fs_amplitude, length=length, upconverter=upconverter,
                      controller=controller)
        # The I element is added before the Q element is checked (the two ports' bands
        # are checked together), so a failure puts everything back as it was.
        saved = deepcopy(self.config), dict(self.elem_counters), list(self.elems)
        try:
            if readout_input is None:
                i_el = self.create_new_mw_elem(pulse, i_ch, gauss_sd=gauss_sd, **common)
            else:
                i_el = self.create_new_mw_readout_elem(
                    i_ch, readout_input, downconverter_frequency_hz=downconverter_frequency_hz,
                    time_of_flight=time_of_flight, gain_db=gain_db, **common)
            q_el = self.create_new_mw_elem(pulse, q_ch, gauss_sd=gauss_sd, **common)
            # Rotate the Q element's pulse, and check the power of what it will now play.
            slot = _integer(fem_slot, "fem_slot")
            waveforms = self.config["waveforms"]
            names = self.config["pulses"][self.config["elements"][q_el]["operations"][pulse]]["waveforms"]
            i_wave, q_wave = self._rotate(waveforms[names["I"]], waveforms[names["Q"]], rotation)
            full_scale = self._fem(controller, slot)["analog_outputs"][q_ch]["full_scale_power_dbm"]
            self._mw_check_wave_power(slot, q_ch, full_scale, i_wave, q_wave)
            waveforms[names["I"]], waveforms[names["Q"]] = i_wave, q_wave
        except Exception:
            self.config, counters, self.elems = saved
            self.elem_counters.clear()
            self.elem_counters.update(counters)
            raise
        name = self._new_name(("mwiq", controller, slot, i_ch, q_ch),
                              "mwiq_{}_fem{}_ch{}{}".format(controller, slot, i_ch, q_ch))
        self._mw_pairs[name] = (i_el, q_el)
        return name

    def _pair(self, name):
        """(I element, Q element) if `name` is an I/Q pair, else None."""
        return self._mw_pairs.get(name)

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
        self.stack.append(("play", element, self._operation(element, pulse)))
        return element

    # ------------------------------------------------------------------
    # Loops on the OPX, and MW operations whose values change per iteration.
    # A value "per iteration" is a list with one entry per iteration of an open
    # loop, named by `loop`; the OPX indexes a QUA array with the loop counter.
    # ------------------------------------------------------------------
    def loop_start(self, count, *, label=None, average=False):
        """Open a loop of `count` iterations on the OPX; return its label.

        average=True makes it the averaging loop of the measurements inside it:
        their results are averaged over it instead of kept per iteration (see
        measure_mw). Close it with loop_end(). Loops nest.
        """
        self._require_stack()
        count = _integer(count, "count")
        if count > _QUA_INT_MAX:
            raise ValueError("Loop count exceeds the QUA integer range")
        if label is None:
            label = "loop{}".format(len(self._loops))
        if not isinstance(label, str) or not label.isidentifier() or label in self._loops:
            raise ValueError("Loop label must be a new identifier")
        if label in self._for_vars:
            raise ValueError("Loop label {!r} is already a for_() variable".format(label))
        self._loops[label] = {"count": count, "average": bool(average)}
        self._blocks.append(("loop", label))
        self.stack.append(("loop_start", label, count))
        return label

    def loop_end(self):
        """Close the innermost open loop."""
        self._require_stack()
        if not self._blocks or self._blocks[-1][0] != "loop":
            raise RuntimeError("No open loop_start() loop to end" + (
                " (the innermost block is for_({!r}))".format(self._blocks[-1][1])
                if self._blocks else ""))
        self.stack.append(("loop_end", self._blocks.pop()[1]))

    def _per_iteration(self, values, loop, name, convert):
        """A constant (loop None) or a list with one value per iteration of the open loop."""
        if loop is None:
            if isinstance(values, (list, tuple)):
                raise ValueError("{}: a list of values needs loop=<label of an open loop>".format(name))
            return convert(values)
        if loop not in self._open_loops:
            raise ValueError("{}: loop {!r} is not open".format(name, loop))
        if not isinstance(values, (list, tuple)):
            raise ValueError("{}: loop={!r} needs a list of values".format(name, loop))
        values = [convert(v) for v in values]
        if len(values) != self._loops[loop]["count"]:
            raise ValueError("{}: loop {!r} has {} iterations but {} values were given".format(
                name, loop, self._loops[loop]["count"], len(values)))
        return values

    def _value_or_list(self, values, loop, name, convert):
        """A list: one value per iteration of `loop` (see _per_iteration); else one value."""
        if isinstance(values, (list, tuple)):
            return self._per_iteration(values, loop, name, convert)
        return convert(values)

    @staticmethod
    def _scale(value):
        value = _finite(value, "amplitude_scale")
        if abs(value) > 1:
            # Keeps the peak at or below the waveform's own, which the MW audit checked.
            raise ValueError("amplitude_scale must be within [-1, 1]")
        return value

    def _mw_element(self, element, readout=False):
        config = self.config["elements"].get(element)
        if config is None or "MWInput" not in config or ("MWOutput" in config) != readout:
            raise ValueError("Unknown MW {}element: {}".format("readout " if readout else "", element))
        return config

    def set_mw_frequency(self, element, if_frequency_hz, *, loop=None):
        """Queue a new intermediate frequency (Hz) for a MW element: one value, or one
        per iteration of the open loop `loop`. The tone is LO + IF. Every value is
        checked against the port's band and mw_output_limits, like the element's own IF.
        """
        self._require_stack()
        if self._pair(element) is not None:
            self._on_pair(element, *(partial(self.set_mw_frequency, part, if_frequency_hz, loop=loop)
                                     for part in self._pair(element)))
            return
        if "MWInput" not in self.config["elements"].get(element, {}):
            raise ValueError("Unknown MW element: {}".format(element))
        values = self._per_iteration(if_frequency_hz, loop, "if_frequency_hz",
                                     lambda v: int(_whole_hz(v, "if_frequency_hz")))
        self._check_mw_if(element, values if loop is not None else [values])
        self.stack.append(("mw_frequency", element, values, loop))

    def _on_pair(self, pair_name, *calls):
        """Align an I/Q pair's two elements (keeping their phases in step), then run
        `calls`, which queue its parts. If any call is refused, nothing is queued."""
        size = len(self.stack)
        try:
            self.align(*self._pair(pair_name))
            for call in calls:
                call()
        except Exception:
            del self.stack[size:]
            raise

    def _check_mw_if(self, element, values):
        """Refuse IFs (Hz) that put element's tone outside its port's band or allowlist."""
        config = self.config["elements"][element]
        controller, slot, port = config["MWInput"]["port"]
        port_config = self.config["controllers"][controller]["fems"][slot]["analog_outputs"][port]
        lo_hz = port_config["upconverters"][config["MWInput"].get("upconverter", 1)]["frequency"]
        for if_hz in values:
            self._mw_check_span(slot, port, port_config["band"], lo_hz, if_hz)

    def play_mw(self, element, *, amplitude_scale=1.0, duration_ns=None, loop=None):
        """Queue the (single) operation of a MW element.

        amplitude_scale: its waveform scaled by this, in [-1, 1].
        duration_ns: play it for this long instead of its own length (ns, >= 16, a
        multiple of 4); constant-waveform pulses only (e.g. a time-Rabi sweep).
        Each may be one value, or a list with one value per iteration of the open
        loop `loop`. An I/Q pair plays on both its outputs, aligned.
        """
        self._require_stack()
        if self._pair(element) is not None:
            self._on_pair(element, *(partial(self.play_mw, part, amplitude_scale=amplitude_scale,
                                             duration_ns=duration_ns, loop=loop)
                                     for part in self._pair(element)))
            return
        config = self._mw_element(element)
        operations = config["operations"]
        if len(operations) != 1:
            raise ValueError("play_mw needs an element with one operation")
        operation = next(iter(operations))
        if loop is not None and not any(isinstance(v, (list, tuple)) for v in (amplitude_scale, duration_ns)):
            raise ValueError("play_mw: loop={!r} needs a list of amplitude_scale or duration_ns "
                             "values".format(loop))
        scale = self._value_or_list(amplitude_scale, loop, "amplitude_scale", self._scale)
        duration = None
        if duration_ns is not None:
            pulse = self.config["pulses"][operations[operation]]
            if any(self.config["waveforms"][name].get("type") != "constant"
                   for name in pulse["waveforms"].values()):
                raise ValueError("duration_ns needs a constant-waveform pulse; {} is shaped".format(element))
            duration = self._value_or_list(duration_ns, loop, "duration_ns", lambda v: _duration_ns(v) // 4)
        self.stack.append(("mw_play", element, operation, scale, loop, duration))

    def measure_mw(self, element, label, *, amplitude_scale=1.0, loop=None, raw=False):
        """Queue the "readout" pulse of a MW readout element and record it as `label`.

        raw=False: demodulate it, giving I and Q (dual demodulation with the element's
        cos/sin/minus_sin weights; QUA integer-weight units). raw=True: the ADC trace,
        I + jQ at the IF, one complex sample per ns (amplitude_scale must then be a
        constant). Results (get_results) have one value per iteration of every loop
        around the measurement, outermost first, except the averaging loop
        (loop_start(average=True)), which is averaged over. The averaging loop must be
        the outermost or the innermost of those loops; a raw trace may have no loop or
        only the averaging loop. Each label is measured at one place in the stack.
        """
        pair = self._pair(element)
        if pair is not None:
            # The Q output plays its part while the I (readout) element measures.
            i_el, q_el = pair
            self._mw_element(i_el, readout=True)
            self._on_pair(element,
                          partial(self.play_mw, q_el, amplitude_scale=amplitude_scale, loop=loop),
                          partial(self.measure_mw, i_el, label, amplitude_scale=amplitude_scale,
                                  loop=loop, raw=raw))
            return element
        self._check_result_label(label, in_loop=True)
        if any(kind != "loop" for kind, _ in self._blocks):
            raise ValueError("measure_mw cannot be inside a for_() loop: use loop_start(), "
                             "which also shapes the results")
        config = self._mw_element(element, readout=True)
        if loop is not None and raw:
            raise ValueError("A raw trace takes one constant amplitude_scale")
        scale = self._per_iteration(amplitude_scale, loop, "amplitude_scale", self._scale)
        loops = [dict(self._loops[name], label=name) for name in self._open_loops]
        averaging = [k for k, spec in enumerate(loops) if spec["average"]]
        if len(averaging) > 1:
            raise ValueError("A measurement can be inside at most one averaging loop")
        if averaging and averaging[0] not in (0, len(loops) - 1):
            raise ValueError("The averaging loop must be the outermost or the innermost loop around a measurement")
        if raw and len(loops) - len(averaging):
            raise ValueError("A raw trace can only be inside the averaging loop")
        position = None
        if averaging:
            position = "outer" if averaging[0] == 0 else "inner"
        length = self.config["pulses"][config["operations"]["readout"]]["length"]
        self._result_specs[label] = {
            "kind": "mw_raw" if raw else "mw_demod", "element": element,
            "input": config["MWOutput"]["port"][2], "length_ns": length,
            "shape": [spec["count"] for spec in loops if not spec["average"]],
            "n_avg": loops[averaging[0]]["count"] if averaging else 1, "averaging": position,
        }
        self.stack.append(("mw_measure", element, label, scale, loop, bool(raw)))
        return element

    # ------------------------------------------------------------------
    # LF-FEM inputs: raw ADC traces, pulse counting (SNSPD) and pulse capture.
    # ------------------------------------------------------------------
    def _new_ai_element(self, ai_channel, length, fem_slot, controller, time_of_flight,
                        threshold_adc=None, polarity="Below", min_slope_adc=None, gain_db=None):
        """Create an input-only measurement element: no AO or digital port.
        min_slope_adc: see count_ai_pulses. Return (name, input port, its output
        name in the element)."""
        channel = _integer(ai_channel, "ai_channel")
        slot = _integer(fem_slot, "fem_slot")
        length = _duration_ns(length)
        time_of_flight = _integer(time_of_flight, "time_of_flight",
                                  minimum=opx_cfg.min_time_of_flight_ns)
        if time_of_flight % 4:
            raise ValueError("time_of_flight must be a multiple of 4 ns")
        fem = self._fem(controller, slot)
        if fem.get("type") != "LF":
            raise ValueError("Acquisition requires an OPX1000 LF-FEM")
        if channel not in (1, 2) or channel not in fem.get("analog_inputs", {}):
            raise ValueError("Select a configured LF analog input 1 or 2")
        if fem["analog_inputs"][channel].get("sampling_rate", 1e9) != 1e9:
            raise ValueError("Acquisition currently supports 1 GS/s LF inputs only")
        if threshold_adc is not None:
            threshold_adc = _integer(threshold_adc, "threshold_adc", minimum=-2048)
            if threshold_adc > 2047 or polarity not in ("Above", "Below"):
                raise ValueError("Threshold must be -2048..2047; polarity Above or Below")
            if min_slope_adc is not None:
                min_slope_adc = _integer(min_slope_adc, "min_slope_adc")
                if not 1 <= min_slope_adc <= 2047:
                    raise ValueError("min_slope_adc must be 1..2047 ADC codes per 0.5 ns, or None")

        self._set_input_gain(controller, slot, channel, fem["analog_inputs"][channel], gain_db)
        marker = self._always_on_marker(_ADC_GATE)
        name = self._new_name(("ai", controller, slot, channel),
                              "ai_{}_fem{}_ch{}".format(controller, slot, channel))
        output = "out{}".format(channel)
        element = {
            "outputs": {output: (controller, slot, channel)},
            "time_of_flight": time_of_flight, "smearing": 0,
            "operations": {"readout": name + "_pulse"},
        }
        if threshold_adc is not None:
            element["timeTaggingParameters"] = {
                "signalThreshold": threshold_adc, "signalPolarity": polarity,
                "derivativeThreshold": -2048, "derivativePolarity": "Above",  # always true
            }
            if min_slope_adc is not None:  # the edge must head past the threshold this fast
                element["timeTaggingParameters"].update(
                    derivativeThreshold=min_slope_adc if polarity == "Above" else -min_slope_adc,
                    derivativePolarity=polarity)
        self.config["elements"][name] = element
        self.config["pulses"][name + "_pulse"] = {
            "operation": "measurement", "length": length, "digital_marker": marker,
        }
        self.elems.append(name)
        return name, channel, output

    def _set_input_gain(self, controller, slot, channel, port_config, gain_db):
        """Set one LF input's gain for this stack. It holds for the whole run, so two
        measurements of one input can't ask for different gains. None: keep it."""
        port = (controller, slot, channel)
        if gain_db is None:
            gain_db = self._input_gains.get(port, port_config.get("gain_db", 0))
        low, high = opx_cfg.lf_input_gain_db_range
        gain_db = _integer(gain_db, "gain_db", minimum=low)
        if gain_db > high:
            raise ValueError("gain_db must be {}..{} dB".format(low, high))
        if self._input_gains.get(port, gain_db) != gain_db:
            raise ValueError("Slot {} input {} is already used at {} dB in this run; use one "
                             "gain_db per input".format(slot, channel, self._input_gains[port]))
        self._input_gains[port] = port_config["gain_db"] = gain_db

    def _input_gain(self, element):
        """The gain (dB) of the input that `element` measures."""
        (port,) = self.config["elements"][element]["outputs"].values()
        return self._input_gains[port]

    def get_ai_voltage(
        self, ai_channel, length=10000, *, fem_slot=opx_cfg.default_fem_slot,
        controller=opx_cfg.default_controller, time_of_flight=28, label="raw_adc",
        gain_db=None,
    ):
        """Queue a short raw ADC capture (16..16000 ns, 4 ns increments).

        Results are ADC codes, not calibrated connector volts. No AO waveform
        or physical digital output is configured by this operation.
        gain_db: input gain for this run, -3..29 dB; None keeps the config's (0 dB). See
          count_ai_pulses.
        Choose a threshold at the gain it will be used with: the pulses scale with the
        gain and the baseline moves too (10 codes at 0 dB, 122 at 20 dB on slot 4).
        """
        self._check_result_label(label)
        length = _duration_ns(length)
        if length > 16000:
            raise ValueError("Raw trace capture is limited to 16000 ns in this interface")
        element, channel, _ = self._new_ai_element(
            ai_channel, length, fem_slot, controller, time_of_flight, gain_db=gain_db
        )
        self._result_specs[label] = {
            "kind": "adc", "length_ns": length, "sample_rate_hz": 1e9,
            "gain_db": self._input_gain(element),
        }
        self.stack.append(("measure_adc", element, channel, label))
        return element

    def count_ai_pulses(
        self, ai_channel, num_windows, window_ns=1000000, threshold_adc=None,
        polarity="Below", max_tags=1024, *, mode="high_res", min_slope_adc=None,
        gain_db=None, save_times=False, fem_slot=opx_cfg.SNSPD_SLOT, controller=opx_cfg.default_controller,
        time_of_flight=opx_cfg.tagging_time_of_flight_ns, label="counts",
    ):
        """Queue repeated hardware threshold-counting gates on an LF input.

        mode: how the OPX finds pulses.
          "high_res" (default): one count, then blind for about 110 ns. The noisy tail
            of an SNSPD pulse is not counted again, as long as the tail is back past
            the threshold within those 110 ns.
          "analog": can count pulses 4 ns apart, but recounts slow tails (1.6-2.9 counts per
            pulse with a 30 ns decay, 2026-12-22). For such pulses also set min_slope_adc.
        min_slope_adc: also require the signal to move past the threshold at least this
          fast (ADC codes per 0.5 ns, positive), so only the leading edge counts. Too
          low recounts, too high misses small pulses: 20-30 worked for pulses of 166
          codes with a 2 ns rise. None: no slope condition.
        threshold_adc: required. The LF input is inverted (a positive pulse gives
          negative codes), so choose it from a get_ai_voltage trace.

        gain_db: input gain for this run, -3..29 dB; None keeps the config's (0 dB). A
          preamp before the ADC: at 20 dB the input takes pulses up to about 50 mV instead
          of 500 mV, and times them much better (43 mV pulse: 4 ps rms, 30 ps at 0 dB).
          Measure the threshold again at the new gain. Never exceed 0.5 V at the connector.
        save_times: also return when each photon arrived, for windows up to 4 ms. The
          results then have three lists with one entry per photon:
            arrival_ps: time since the start of its window (plus a constant delay)
            arrival_window: which window it was in (0 = first of the run)
            arrival_run_ps: time since the start of the first window
          high_res mode resolves a few ps, analog mode has 0.5 ns steps. A window's photons
          beyond max_tags are not saved. A photon in about the last 100 ns of a window is
          counted but gets no time; arrivals_without_time says how many. Saving takes time after each window, which
          lengthens the measured gap between windows.

        Nominal live time is num_windows * window_ns, excluding gaps. Counts
        and start timestamps are saved per gate. Full tag arrays are flagged:
        such results cannot establish an accurate count rate/live time.
        Threshold/polarity are in internal signed ADC codes; verify with trace.
        Read the counts while it runs with get_count_update(), or all at the end with
        get_results(). fem_slot defaults to the SNSPD slot (OPX1000Config.SNSPD_SLOT).
        """
        self._check_result_label(label)
        _require_threshold(threshold_adc)
        if mode not in _TAGGING_MODES:
            raise ValueError("mode must be one of {}".format(", ".join(_TAGGING_MODES)))
        num_windows = _integer(num_windows, "num_windows")
        window_ns = _duration_ns(window_ns)
        max_tags = _integer(max_tags, "max_tags")
        if num_windows > _QUA_INT_MAX or window_ns > 1000000000 or max_tags > 65536:
            raise ValueError("Limits: 2**31 - 1 windows, 1 second/gate, 65536 tags/gate")
        if save_times and window_ns > _MAX_TIMED_WINDOW_NS:
            raise ValueError("save_times needs window_ns of 4000000 (4 ms) or less")
        element, _, output = self._new_ai_element(
            ai_channel, window_ns, fem_slot, controller, time_of_flight,
            threshold_adc, polarity, min_slope_adc, gain_db,
        )
        self._result_specs[label] = {
            "kind": "counts", "num_windows": num_windows, "window_ns": window_ns,
            "max_tags": max_tags, "threshold_adc": int(threshold_adc),
            "polarity": polarity, "mode": mode, "min_slope_adc": min_slope_adc,
            "gain_db": self._input_gain(element), "save_times": bool(save_times),
        }
        self.stack.append(("count_adc", element, output, label))
        return element

    def capture_ai_pulses(
        self, ai_channel, num_blocks, threshold_adc=None, polarity="Below", *,
        block_ns=16000, bin_ns=4, max_tags=64, min_slope_adc=None, gain_db=None,
        fem_slot=opx_cfg.SNSPD_SLOT,
        controller=opx_cfg.default_controller,
        time_of_flight=opx_cfg.tagging_time_of_flight_ns, label="capture",
    ):
        """Queue back-to-back input blocks that keep a waveform only around pulses.

        The OPX measures num_blocks consecutive blocks of block_ns. In each block
        it counts threshold crossings (time tagging) and sums the signal into
        bin_ns bins. A block is sent out only if it has a pulse or follows one,
        so every pulse comes with at least block_ns of signal after it. Every
        block's start time is sent out too, so dead time between blocks is
        measured, not assumed. Fetch with get_capture_update() while it runs.

        Its tags use the "analog" mode of count_ai_pulses, so a pulse with a slow
        tail can be tagged more than once unless min_slope_adc is set (see there).
        The waveforms are not affected. threshold_adc is required.
        gain_db: input gain for this run, -3..29 dB; None keeps the config's (0 dB). See
          count_ai_pulses.

        Waveform values are the OPX's integrated signal per bin (uncalibrated).
        UNVERIFIED on hardware: time tagging and sliced integration in one
        measure, bin_ns = 4 x samples_per_chunk, and the dead time per block.
        """
        self._check_result_label(label)
        _require_threshold(threshold_adc)
        num_blocks = _integer(num_blocks, "num_blocks")
        block_ns, bin_ns = _duration_ns(block_ns), _integer(bin_ns, "bin_ns", minimum=4)
        max_tags = _integer(max_tags, "max_tags")
        if block_ns > 16000:
            raise ValueError("block_ns is limited to 16000 ns")
        if bin_ns % 4 or bin_ns > 64 or block_ns % bin_ns:
            raise ValueError("bin_ns must be 4..64, a multiple of 4 that divides block_ns")
        if num_blocks > _QUA_INT_MAX - 1 or max_tags > 1024:
            raise ValueError("Limits: 2**31 - 2 blocks, 1024 tags per block")
        element, _, output = self._new_ai_element(
            ai_channel, block_ns, fem_slot, controller, time_of_flight,
            threshold_adc, polarity, min_slope_adc, gain_db,
        )
        weights = element + "_box"
        self.config.setdefault("integration_weights", {})[weights] = {
            "cosine": [(1.0, block_ns)], "sine": [(0.0, block_ns)],
        }
        self.config["pulses"][element + "_pulse"]["integration_weights"] = {"box": weights}
        pairs = (num_blocks + 1) // 2  # blocks run in A/B pairs, see _emit_capture
        self._result_specs[label] = {
            "kind": "capture", "num_blocks": 2 * pairs, "block_ns": block_ns,
            "bin_ns": bin_ns, "num_bins": block_ns // bin_ns, "max_tags": max_tags,
            "threshold_adc": int(threshold_adc), "polarity": polarity,
            "gain_db": self._input_gain(element),
        }
        self.stack.append(("capture_adc", element, output, label))
        return element

    # ------------------------------------------------------------------
    # Results: streamed while a job runs, or fetched once it is done.
    # ------------------------------------------------------------------
    def get_capture_update(self, label="capture"):
        """Return what a capture_ai_pulses() run produced since the last call.

        Works while the job runs. See _CaptureReader.poll() for the fields.
        """
        return self._poll_reader(self._capture_readers, _CaptureReader, label, "capture",
                                 "capture_ai_pulses", "Capture")

    def _poll_reader(self, readers, reader_class, label, kind, method, what):
        """Poll the reader of result `label` of the last job, made on first use."""
        with self._lock:
            reader = readers.get(label)
            if reader is None:
                spec = self._last_result_specs.get(label)
                if self.job is None or spec is None or spec.get("kind") != kind:
                    raise RuntimeError("No {}() run named {!r}".format(method, label))
                if self._job_simulated:
                    raise RuntimeError("{} results require a hardware run".format(what))
                reader = readers[label] = reader_class(self.job, label, spec)
            return reader.poll()

    def get_count_update(self, label="counts"):
        """Return the windows a count_ai_pulses() run produced since the last call.

        Works while the job runs (e.g. a long SNSPD trace): counts per window, their
        start times, saturation, and running totals (live time, count rate, dead time).
        See _CountReader.poll() for the fields.
        """
        return self._poll_reader(self._count_readers, _CountReader, label, "counts",
                                 "count_ai_pulses", "Count")

    def get_results(self, timeout=10):
        """Fetch the last job's results as plain values; no QM objects returned.

        {label: its spec plus its data}: "I"/"Q" (measure_mw), "trace" (measure_mw
        raw=True), "raw_adc" (get_ai_voltage), counts and rates (count_ai_pulses, see
        _count_summary). Captures are read with get_capture_update() instead.
        Simulations give MW results only (with a loopback); the rest need hardware.
        """
        with self._lock:
            if self._cached_results is not None and self.job is self._cached_for:
                # Fetched when this session handed its modules to another session.
                return deepcopy(self._cached_results)
            return self._fetch_results(timeout)

    def _fetch_results(self, timeout):
        if self.job is None or self.job is not self._result_job or not self._last_result_specs:
            raise RuntimeError("No submitted acquisition results are available")
        if self._job_simulated:
            if any(spec["kind"] not in SIMULATED_RESULT_KINDS for spec in self._last_result_specs.values()):
                raise RuntimeError("Acquisition results require a hardware run")
        elif _state_name(self.job.get_status()) != "done":
            raise RuntimeError("Wait for the acquisition job to finish before fetching results")
        if not self.job.result_handles.wait_for_all_values(timeout=timeout):
            raise RuntimeError("Acquisition result streams did not complete")

        def fetch_all(name, **options):
            data = _result_handle(self.job, name).fetch_all(**options)
            if data is None:
                raise RuntimeError("Empty result stream: " + name)
            return _plain_values(data)

        def values(name):
            return fetch_all(name, flat_struct=True).reshape(-1)

        def mw_values(name, dtype):
            return fetch_all(name).astype(dtype)

        results = {}
        for label, spec in self._last_result_specs.items():
            item = dict(spec)
            if spec["kind"] == "mw_demod":
                shape = tuple(spec["shape"])
                for part in ("I", "Q"):
                    item[part] = mw_values("{}__{}".format(label, part), float).reshape(shape).tolist()
            elif spec["kind"] == "mw_raw":
                trace = mw_values(label, complex).reshape(-1)
                if trace.size != spec["length_ns"]:
                    raise RuntimeError("MW trace {} has {} samples, expected {}".format(
                        label, trace.size, spec["length_ns"]))
                item["trace"] = trace.tolist()
            elif spec["kind"] == "adc":
                raw = values(label)
                if raw.size != spec["length_ns"]:
                    raise RuntimeError("ADC sample count does not match the requested duration")
                item["raw_adc"] = raw.tolist()
            elif spec["kind"] == "capture":
                # Captures are read incrementally; keep what is left for
                # get_capture_update(), which still works after a handover.
                reader = self._capture_readers.get(label)
                if reader is None:
                    reader = self._capture_readers[label] = _CaptureReader(self.job, label, spec)
                reader.stash()
                item["note"] = "use get_capture_update() for capture results"
            else:  # counts
                counts, tags = values(label), None
                if spec.get("save_times"):  # a run without photons has nothing to fetch
                    tags = (values(label + "__tags") if _tags_saved(counts, spec).any()
                            else counts[:0])
                item.update(_count_summary(counts, values(label + "__starts"), spec, tags))
            results[label] = item
        return results

    # ------------------------------------------------------------------
    # Building the QUA program from the stack.
    # ------------------------------------------------------------------
    def _declare_mw(self, qua):
        """Declare, before any statement, the loop counters, the per-iteration value
        arrays and the measurement variables/streams of the MW operations."""
        self._qua_loop_vars = {label: qua.declare(int) for label in self._loops}
        self._qua_for_vars = {name: qua.declare(int if kind is int else qua.fixed)
                              for name, kind in self._for_vars.items()}
        self._qua_arrays = {}
        self._qua_mw = {}
        for k, op in enumerate(self.stack):
            if op[0] == "mw_frequency" and op[3] is not None:
                self._qua_arrays[k] = qua.declare(int, value=op[2])
            elif op[0] == "mw_measure" and op[4] is not None:
                self._qua_arrays[k] = qua.declare(qua.fixed, value=op[3])
            elif op[0] == "mw_play":
                if isinstance(op[3], list):
                    self._qua_arrays[(k, "scale")] = qua.declare(qua.fixed, value=op[3])
                if isinstance(op[5], list):
                    self._qua_arrays[(k, "duration")] = qua.declare(int, value=op[5])
            elif op[0] == "wait_var":
                self._qua_arrays[k] = qua.declare(int, value=op[1])
            if op[0] == "mw_measure":
                label, raw = op[2], op[5]
                if raw:
                    self._qua_mw[label] = {"adc": qua.declare_stream(adc_trace=True)}
                else:
                    self._qua_mw[label] = {
                        "I": qua.declare(qua.fixed), "Q": qua.declare(qua.fixed),
                        "I_stream": qua.declare_stream(), "Q_stream": qua.declare_stream()}

    def _qua_value(self, k, values, loop):
        """The constant, or this iteration's entry of the array declared under key k."""
        if not isinstance(values, list):
            return values
        return self._qua_arrays[k][self._qua_loop_vars[loop]]

    @staticmethod
    def _scaled(qua, operation, scale):
        if isinstance(scale, float) and scale == 1.0:
            return operation
        return operation * qua.amp(scale)

    def _emit_stack(self, qua):
        open_loops = {}
        open_fors = []
        for k, op in enumerate(self.stack):
            if op[0] == "play":
                qua.play(op[2], op[1])
            elif op[0] == "wait":
                qua.wait(op[1], *op[2])
            elif op[0] == "wait_var":
                qua.wait(self._qua_value(k, op[1], op[3]), *op[2])
            elif op[0] == "align":
                qua.align(*op[1])
            elif op[0] == "loop_start":
                index = self._qua_loop_vars[op[1]]
                context = qua.for_(index, 0, index < op[2], index + 1)
                context.__enter__()
                open_loops[op[1]] = context
            elif op[0] == "loop_end":
                open_loops.pop(op[1]).__exit__(None, None, None)
            elif op[0] == "for_start":
                _, name, start, stop, step = op
                var = self._qua_for_vars[name]
                context = qua.for_(var, start, var < stop if step > 0 else var > stop, var + step)
                context.__enter__()
                open_fors.append(context)
            elif op[0] == "for_end":
                open_fors.pop().__exit__(None, None, None)
            elif op[0] == "mw_frequency":
                qua.update_frequency(op[1], self._qua_value(k, op[2], op[3]))
            elif op[0] == "mw_play":
                _, element, operation, scale, loop, duration = op
                pulse = self._scaled(qua, operation, self._qua_value((k, "scale"), scale, loop))
                if duration is None:
                    qua.play(pulse, element)
                else:
                    qua.play(pulse, element, duration=self._qua_value((k, "duration"), duration, loop))
            elif op[0] == "mw_measure":
                _, element, label, scale, loop, raw = op
                pulse = self._scaled(qua, "readout", self._qua_value(k, scale, loop))
                found = self._qua_mw[label]
                if raw:
                    qua.measure(pulse, element, adc_stream=found["adc"])
                else:
                    qua.measure(pulse, element,
                                qua.dual_demod.full("cos", "sin", found["I"]),
                                qua.dual_demod.full("minus_sin", "cos", found["Q"]))
                    qua.save(found["I"], found["I_stream"])
                    qua.save(found["Q"], found["Q_stream"])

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
                # Filled when declared: a loop here would delay the first window.
                tags = (qua.declare(int, value=[_NO_TIME] * spec["max_tags"])
                        if spec["save_times"] else qua.declare(int, size=spec["max_tags"]))
                tagging = getattr(qua.time_tagging, spec["mode"])
                stream, starts = qua.declare_stream(), qua.declare_stream()
                if spec["save_times"]:
                    j, times = qua.declare(int), qua.declare_stream()
                with qua.for_(index, 0, index < spec["num_windows"], index + 1):
                    qua.measure(
                        "readout", element,
                        tagging(tags, spec["window_ns"], counts, output),
                        timestamp_stream=starts,
                    )
                    qua.save(counts, stream)
                    if spec["save_times"]:
                        with qua.for_(j, 0, (j < counts) & (j < spec["max_tags"]), j + 1):
                            qua.save(tags[j], times)
                            qua.assign(tags[j], _NO_TIME)
                self._qua_streams[label] = (stream, 0)
                if spec["save_times"]:
                    self._qua_streams[label + "__tags"] = (times, 0)
                self._qua_streams[label + "__starts"] = (starts, 0)
            elif op[0] == "capture_adc":
                self._emit_capture(qua, *op[1:])
            else:
                raise ValueError("Unknown stack operation: {}".format(op[0]))

    def _emit_capture(self, qua, element, output, label):
        """Blocks run in pairs into two variable sets, A and B. While block 2i+1
        is being measured into B, the processor decides whether to send out
        block 2i from A, and the other way round, so deciding and sending never
        waits for the block that is being measured."""
        spec = self._result_specs[label]
        num_bins, max_tags = spec["num_bins"], spec["max_tags"]
        chunk = spec["bin_ns"] // 4  # samples_per_chunk counts groups of 4 samples
        streams = {name: qua.declare_stream() for name in CAPTURE_STREAMS}
        i, j, block, previous = (qua.declare(int) for _ in range(4))
        qua.assign(previous, 0)
        sets = [(qua.declare(int), qua.declare(int, size=max_tags),
                 qua.declare(qua.fixed, size=num_bins)) for _ in range(2)]

        def measure(counts, tags, bins):
            qua.measure(
                "readout", element,
                qua.time_tagging.analog(tags, spec["block_ns"], counts, output),
                qua.integration.sliced("box", bins, chunk, output),
                timestamp_stream=streams["ts"],
            )

        def send_if_wanted(counts, tags, bins, index):
            qua.assign(block, index)
            with qua.if_((counts > 0) | (previous > 0)):
                qua.save(block, streams["block"])
                qua.save(counts, streams["counts"])
                with qua.for_(j, 0, (j < counts) & (j < max_tags), j + 1):
                    qua.save(tags[j], streams["tags"])
                with qua.for_(j, 0, j < num_bins, j + 1):
                    qua.save(bins[j], streams["bins"])
            qua.assign(previous, counts)

        a, b = sets
        with qua.for_(i, 0, i < spec["num_blocks"] // 2, i + 1):
            measure(*a)
            with qua.if_(i > 0):
                send_if_wanted(*b, 2 * i - 1)
            measure(*b)
            send_if_wanted(*a, 2 * i)
        send_if_wanted(*b, spec["num_blocks"] - 1)
        for name, stream in streams.items():
            self._qua_streams["{}__{}".format(label, name)] = (stream, 0)

    def build_program(self):
        """Build a QUA program locally without submitting or consuming the stack.

        Requires qm-qua. This builds the QUA representation; full compilation
        and hardware timing validation still require QOP/simulator access.
        """
        self._require_stack()
        if not any(op[0] in ("play", "pulse_train", "measure_adc", "count_adc", "capture_adc",
                             "mw_play", "mw_measure") for op in self.stack):
            raise RuntimeError("Queue at least one pulse or acquisition before building a program")
        if self._blocks:
            raise RuntimeError("Close every loop first (loop_end(), or leave the for_() block): "
                               "open {}".format([label for _, label in self._blocks]))
        # Last line of defense before anything can reach hardware or the simulator.
        self._check_mw_safety(self.config)
        for op in self.stack:
            if op[0] == "mw_frequency":
                self._check_mw_if(op[1], op[2] if op[3] is not None else [op[2]])
            elif op[0] in ("mw_play", "mw_measure"):
                scales = op[3] if isinstance(op[3], list) else [op[3]]
                for scale in scales:
                    self._scale(scale)
        qua = _qua()
        self._qua_streams = {}
        with qua.program() as sequence:
            self._declare_mw(qua)
            self._emit_stack(qua)
            if self._qua_streams or self._qua_mw:
                with qua.stream_processing():
                    for label, (stream, channel) in self._qua_streams.items():
                        if channel:
                            selected = stream.input1() if channel == 1 else stream.input2()
                            selected.save(label)
                        else:
                            stream.save_all(label)
                    self._mw_stream_processing(qua)
        return sequence

    def _mw_stream_processing(self, qua):
        """Shape each MW measurement's results: one value per iteration of its loops,
        averaged over its averaging loop (see measure_mw)."""
        for label, found in self._qua_mw.items():
            spec = self._result_specs[label]
            if "adc" in found:
                stream = found["adc"].input1() if spec["input"] == 1 else found["adc"].input2()
                (stream.average() if spec["averaging"] else stream).save(label)
                continue
            for part in ("I", "Q"):
                stream = found[part + "_stream"]
                if spec["averaging"] == "inner":
                    stream = stream.buffer(spec["n_avg"]).map(qua.FUNCTIONS.average())
                for length in reversed(spec["shape"]):
                    stream = stream.buffer(length)
                if spec["averaging"] == "outer":
                    stream = stream.average()
                stream.save("{}__{}".format(label, part))

    # ------------------------------------------------------------------
    # Running: simulation, or hardware on only the modules a program uses.
    # ------------------------------------------------------------------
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

    @staticmethod
    def _loopback_connections(loopback, controller):
        """[(out slot, out port, in slot, in port), ...] -> the simulator's 6-tuples."""
        connections = []
        for entry in loopback:
            values = tuple(_integer(v, "loopback slot/port") for v in entry)
            if len(values) != 4:
                raise ValueError("Each loopback entry is (output slot, output port, input slot, input port)")
            connections.append((controller, values[0], values[1], controller, values[2], values[3]))
        return connections

    def _simulate(self, sequence, duration=4000, loopback=None, loopback_latency_ns=None):
        """Return a simulator job; duration is ns, converted to 4 ns clock cycles.

        Uses QOP simulation through QMM; this is not an offline simulator.
        Does not open a hardware QM or plot/save files automatically.
        loopback: [(output slot, output port, input slot, input port), ...] wires
        outputs to inputs in the simulation (inputs are otherwise silent), with
        loopback_latency_ns of delay (None: the SDK default).
        """
        duration = _duration_ns(duration)
        from qm import SimulationConfig
        options = {}
        if loopback:
            from qm import LoopbackInterface
            connections = self._loopback_connections(loopback, opx_cfg.default_controller)
            latency = {} if loopback_latency_ns is None else {
                "latency": _integer(loopback_latency_ns, "loopback_latency_ns", minimum=0)}
            options["simulation_interface"] = LoopbackInterface(connections, noisePower=0.0, **latency)
        return self._get_qmm().simulate(
            self.config, sequence, SimulationConfig(duration=duration // 4, **options)
        )

    def execute(self, wait=True, timeout=None, *, simulate=False, duration=4000,
                loopback=None, loopback_latency_ns=None):
        """Submit the finite stack and return a job; timeout is seconds.

        A hardware submission replaces this driver's previous QM (and stops any
        job still running in it). Other clients' QMs are not closed.
        The stack is consumed after successful submission, even if waiting fails.
        Simulation consumes the stack too, but does not replace a hardware QM.
        loopback/loopback_latency_ns: simulation only, see _simulate.
        """
        if self.dummy:
            raise RuntimeError("dummy=True allows offline building only")
        if loopback and not simulate:
            raise ValueError("loopback applies to simulations only")
        sequence = self.build_program()
        record = None if simulate else self._try_build_record()
        with self._lock:
            if simulate:
                options = {k: v for k, v in (("loopback", loopback),
                                             ("loopback_latency_ns", loopback_latency_ns)) if v is not None}
                job = self._simulate(sequence, duration=duration, **options)
            else:
                self._pending_record = record
                try:
                    job = self._run_on_hardware(sequence)
                finally:
                    self._pending_record = None
                self._sequence_log.store(record, job)
            self._jobs[str(job.id)] = job
            while len(self._jobs) > _JOBS_KEPT:
                del self._jobs[next(iter(self._jobs))]
            self.job = job
            self._job_simulated = bool(simulate)
            self._last_program = (sequence, deepcopy(self.config))
            self._result_job = job
            self._last_result_specs = deepcopy(self._result_specs)
            self._forget_results()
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
            refs.extend(marker.get("port") for marker in element.get("digitalInputs", {}).values())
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
                if not _job_finished(job):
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

    # ------------------------------------------------------------------
    # Session information and job control.
    # ------------------------------------------------------------------
    def get_mw_output_limits(self):
        """The MW safety allowlist this driver enforces: {(slot, port): {"min_frequency_hz",
        "max_frequency_hz", "max_power_dbm"}}. Read-only: it is set in OPX1000Config.py on
        the server, never by a client."""
        return deepcopy(self._mw_limits)

    def module_usage(self):
        """Who holds which module, across every session sharing this lock."""
        return self._module_lock.usage()

    def halt(self, job_id=None):
        """Stop this session's hardware job now, if it is still running; return True
        if one was stopped. Its QM and the results it saved so far are kept.
        job_id: stop that job of this session instead (a no-op once it has finished)."""
        with self._lock:
            job = self._hw_job if job_id is None else self._job_by_id(job_id)
            if job is None or _job_finished(job):
                return False
            job.halt()
            return True

    def _job_by_id(self, job_id):
        job = self._jobs.get(str(job_id))
        if job is None:
            raise ValueError("No job {} in this session (only its last {} are kept)".format(
                job_id, _JOBS_KEPT))
        return job

    def job_state(self, job_id):
        """{"status": lower-case state, "finished": bool} of one of this session's jobs."""
        with self._lock:
            job = self._job_by_id(job_id)
        status = _state_name(job.get_status())
        return {"status": status, "finished": status in _FINISHED_STATE_NAMES}

    # ------------------------------------------------------------------
    # Sequence record, for the sequence viewer (scripts/data_center/sequence_viewer.py):
    # the last program run on hardware by ANY session of this server, as a tree of
    # nodes with durations in ns, the elements it uses, and the clock rate it plays.
    # ------------------------------------------------------------------
    def get_sequence_record(self, since_id=None):
        """The record of the last hardware execute(), or None if there is none or its id
        is `since_id`."""
        record, _ = self._sequence_log.latest()
        return None if record is None or record["id"] == since_id else deepcopy(record)

    def get_job_status(self):
        """{"id", "running", "status"} of the job of that record; status is "none"
        before any job."""
        _, job = self._sequence_log.latest()
        if job is None:
            return {"id": None, "running": False, "status": "none"}
        try:
            status = _state_name(job.get_status())
        except Exception as exc:
            if self.log is not None:
                self.log.warn("Could not read the OPX job status: {}".format(exc))
            status = "unknown"
        return {"id": str(job.id), "running": status == "running", "status": status}

    def _try_build_record(self):
        """The record of the current stack; a failure is logged and never stops execute()."""
        try:
            return self._build_record()
        except Exception as exc:
            if self.log is not None:
                self.log.warn("Could not build the OPX sequence record: {}".format(exc))
            return None

    def _element_info(self, name):
        config = self.config["elements"][name]
        if "digitalInputs" in config:
            kind, port = "do", next(iter(config["digitalInputs"].values()))["port"]
        elif "MWInput" in config:
            kind, port = "mw", config["MWInput"]["port"]
        elif "singleInput" in config:
            kind, port = "ao", config["singleInput"]["port"]
        else:
            kind, port = "ai", next(iter(config["outputs"].values()))
        return {"kind": kind, "slot": port[1], "port": port[2]}

    def _build_record(self):
        tree = [[]]
        for op in self.stack:  # flat stack -> tree: (op, children or None)
            if op[0] in ("loop_start", "for_start"):
                node = (op, [])
                tree[-1].append(node)
                tree.append(node[1])
            elif op[0] in ("loop_end", "for_end"):
                tree.pop()
            else:
                tree[-1].append((op, None))
        used = {op[1] for op in self.stack if op[0] in (
            "play", "mw_play", "mw_measure", "mw_frequency", "measure_adc", "count_adc",
            "capture_adc", "pulse_train")}
        for op in self.stack:
            if op[0] in ("wait", "wait_var"):
                used.update(op[2])
            elif op[0] == "align":
                used.update(op[1])
        elements = {name: self._element_info(name) for name in sorted(used)}
        program, _ = self._record_nodes(tree[0], sorted(used))
        record = {
            "source": "opx",
            "submitted_at": time.time(),
            "elements": elements,
            "program": program,
            "clock_rate_hz": _clock_rate(program, elements),
        }
        record["id"] = hashlib.sha1(json.dumps(
            [elements, program], sort_keys=True, default=str).encode()).hexdigest()[:12]
        return record

    def _pulse_ns(self, element, operation):
        return self.config["pulses"][self.config["elements"][element]["operations"][operation]]["length"]

    def _record_nodes(self, items, all_elements):
        """Record nodes of `items`, and the ns each element is busy (None unless static)."""
        nodes = []
        busy = defaultdict(int)
        static = True
        for op, children in items:
            kind, node, spent = op[0], None, {}
            if kind == "mw_play" and isinstance(op[5], list):
                node = {"op": "play", "element": op[1], "duration_ns": None, "pulse": op[2],
                        "static": False}
            elif kind in ("play", "mw_play"):
                length = self._pulse_ns(op[1], op[2])
                if kind == "mw_play" and op[5] is not None:
                    length = op[5] * 4
                node = {"op": "play", "element": op[1], "duration_ns": length, "pulse": op[2]}
                spent = {op[1]: length}
            elif kind == "wait_var":
                node = {"op": "wait", "elements": list(op[2] or all_elements), "duration_ns": None,
                        "static": False}
            elif kind in ("mw_measure", "measure_adc"):
                length = self._pulse_ns(op[1], "readout")
                node = {"op": "measure", "element": op[1], "duration_ns": length}
                spent = {op[1]: length}
            elif kind in ("count_adc", "capture_adc"):
                # Back-to-back gates with processing gaps between them: no static length.
                node = {"op": "measure", "element": op[1], "duration_ns": None, "static": False}
            elif kind == "pulse_train":
                _, element, count, gap_cycles = op
                length = self._pulse_ns(element, "const")
                body = [{"op": "play", "element": element, "duration_ns": length, "pulse": "const"}]
                if gap_cycles:
                    body.append({"op": "wait", "elements": [element], "duration_ns": gap_cycles * 4})
                period = length + gap_cycles * 4
                node = {"op": "for", "var": None, "count": count, "body": body, "body_ns": period}
                spent = {element: count * period}
            elif kind == "wait":
                ns = op[1] * 4  # stored as 4 ns clock cycles; no elements means all of them
                node = {"op": "wait", "elements": list(op[2] or all_elements), "duration_ns": ns}
                spent = {e: ns for e in node["elements"]}
            elif kind == "align":
                node = {"op": "align", "elements": list(op[1] or all_elements)}
                latest = max([busy[e] for e in node["elements"]], default=0)
                spent = {e: latest - busy[e] for e in node["elements"]}
            elif kind == "mw_frequency":
                node = {"op": "update_freq", "element": op[1]}
            elif kind in ("loop_start", "for_start"):
                body, body_busy = self._record_nodes(children, all_elements)
                if kind == "loop_start":
                    var, count = op[1], op[2]
                else:
                    _, var, start, stop, step = op
                    count = max(0, ceil((stop - start) / step))
                node = {"op": "for", "var": var, "count": count, "body": body,
                        "body_ns": None if body_busy is None else max(body_busy.values(), default=0)}
                if body_busy is None:
                    node["static"] = False
                else:
                    spent = {e: count * t for e, t in body_busy.items()}
            if node is None:
                continue
            nodes.append(node)
            static = static and node.get("static", True)
            for e, t in spent.items():
                busy[e] += t
        return nodes, (busy if static else None)

    # ------------------------------------------------------------------
    # The last submitted program, and closing the session.
    # ------------------------------------------------------------------
    def get_program_text(self):
        """The last submitted QUA program as Python text (qm.generate_qua_script)."""
        with self._lock:
            if self._last_program is None:
                raise RuntimeError("Nothing has been submitted yet")
            sequence, config = self._last_program
        from qm import QuantumMachinesManager, generate_qua_script
        try:
            return generate_qua_script(sequence, config)
        except Exception as exc:
            if type(exc).__name__ != "CapabilitiesNotInitializedError":
                raise
            # No server connection was made in this process: use default capabilities.
            QuantumMachinesManager.set_capabilities_offline()
            return generate_qua_script(sequence, config)

    def close(self):
        """Close only this driver's QM and manager connection; stop its jobs.

        Frees every module this session held.
        """
        with self._lock:
            try:
                qm, self.qm = self.qm, None
                if qm is not None:
                    qm.close()
            finally:
                try:
                    qmm, self.qmm = self.qmm, None
                    # qmm.close() was introduced in qm-qua 1.3.1.
                    if qmm is not None and hasattr(qmm, "close"):
                        qmm.close()
                finally:
                    self._module_lock.release(self)
                    self.job = None
                    self._hw_job = None
                    self._result_job = None
                    self._job_simulated = False
                    self._last_result_specs = {}
                    self._forget_results()

    def _forget_results(self):
        """Drop results kept for, or readers of, the last job."""
        self._cached_results = self._cached_for = None
        self._capture_readers = {}
        self._count_readers = {}
