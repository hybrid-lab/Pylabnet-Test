""" Sequence viewer for DataTaker runs.

SequenceRecorder polls the DataTaker's NI / OPX clients (see SEQUENCE_VIEWER_SPEC.md)
over its own connections and keeps what the experiment played. SequenceViewer draws
it: one row per channel on a shared time axis, a cursor at the present sequence time.
Run `python -m pylabnet.scripts.data_center.sequence_viewer --demo` to look at it with
fake clients. """

import importlib
import json
import os
import re
import threading
import time
import warnings

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtWidgets

from pylabnet.utils.logging.logger import LogHandler

POSITION_PERIOD = 0.05     # s between position polls (~20 Hz)
SLOW_PERIOD = 0.25         # s between record / event / monitor / OPX polls (~4 Hz)
MAX_FAILURES = 3           # a client method that fails this often in a row is dropped for the run
RETRY_ALWAYS = ('get_monitor_data',)    # never dropped: it fails whenever no monitor runs yet
SHOT_TOLERANCE = 0.02      # s; a write this much before a shot's estimated start still belongs to it
FIT_POINTS = 200           # most recent (time, count) pairs used to place a shot in PC time
SHOTS_KEPT = 2             # per kind: the current shot and the previous one, drawn as a preview
SAME_START_S = 0.1         # s; shots of two kinds starting this close are one sequence (a pattern and its counter)
EVENT_KINDS = ('step', 'free')     # shots whose rows are drawn from the recorded writes
POSITION = 'get_output_position'
MONITOR_RECENT_S = 600.0   # monitor history the recorder keeps at full rate
MONITOR_AVERAGED_HZ = 10.0     # rate the whole run's monitor history is averaged to
REFRESH_MS = 100           # viewer redraw period
SUFFIXES = ('_MONITOR_AI', '_AO', '_TTL', '_AI')    # dropped from constant names to make labels
LINE_NAME = re.compile(r'(ao|ai|dio)\d+$')     # values of the channels module that are NI lines


class ChannelInfo:
    """ Lab names, scales and monitor pairings from the channels module, if there is one.
    pylabnet itself stays lab-neutral: without a module rows carry raw names and volts. """

    def __init__(self, module=None):
        constants = {n: v for n, v in vars(module).items() if n.isupper() and isinstance(v, str)} if module else {}
        self.scales = dict(getattr(module, 'CHANNEL_SCALES', {}))     # {(device, line): (units per V, unit)}
        self.coil_monitors = dict(getattr(module, 'COIL_MONITORS', {}))
        self.ai_device = getattr(module, 'NI_AI_DEVICE', None)        # the card the monitor runs on
        self._constant_of = {v: n for n, v in constants.items()}
        self._known = set(self._constant_of) | {line for _, line in self.scales} | set(self.coil_monitors)

    def scale(self, device, line):
        """ (units per V, unit) of a line on a device, None for volts """
        return self.scales.get((device, line))

    def monitor_scale(self, monitor_line):
        """ A monitor trace is scaled with its own entry, not its setpoint's (spec section 7) """
        return self.scale(self.ai_device, monitor_line)

    @classmethod
    def from_config(cls, config, log=None):
        """ Imports (and reloads, so edits are picked up at Configure) the module named by
        config['sequence_viewer']['channels_module'] """
        name = ((config or {}).get('sequence_viewer') or {}).get('channels_module')
        if not name:
            return cls()
        try:
            return cls(importlib.reload(importlib.import_module(name)))
        except Exception as e:
            LogHandler(log).error(f'Sequence viewer: cannot import channels module {name}, '
                                  f'showing raw names in volts: {type(e).__name__}: {e}')
            return cls()

    def key(self, device, line):
        """ Name of a line as the channels module has it, else 'device/line' """
        for name in (f'{device}/{line}', line):
            if name in self._known:
                return name
        return f'{device}/{line}'

    def monitor_key(self, monitor_line):
        """ Row of the setpoint a monitor line reads back, else the monitor line itself """
        for setpoint, line in self.coil_monitors.items():
            if line == monitor_line or line.rsplit('/', 1)[-1] == monitor_line:
                return setpoint
        return monitor_line

    def listed(self):
        """ Every line the channels module defines, as [(row key, label)]: analog first, then
        digital, each by label. Monitor lines are left out: they draw in their setpoint's row. """
        monitors = {line.rsplit('/', 1)[-1] for line in self.coil_monitors.values()}
        rows = {}
        for value, constant in self._constant_of.items():
            if LINE_NAME.match(value) and value not in monitors and not constant.endswith('_MONITOR_AI'):
                rows[value] = self.label(value)
        return sorted(rows.items(), key=lambda kv: (is_digital(kv[0]), kv[1]))

    def row_meta(self, key, label):
        """ (label, unit, digital) of a channel's row, for one that has no data to take it from """
        digital = is_digital(key)
        unit = next((u for (_, line), (_, u) in self.scales.items() if line == key), '') if not digital else ''
        return label, unit or ('' if digital else 'V'), digital

    def label(self, key):
        """ 'MOT_VCO_AO' -> 'MOT VCO'; lines without a name keep their raw name """
        constant = self._constant_of.get(key)
        if constant is None:
            return key
        for suffix in SUFFIXES:
            if constant.endswith(suffix):
                constant = constant[:-len(suffix)]
                break
        return constant.replace('_', ' ')


def is_digital(line):
    return line.rsplit('/', 1)[-1].startswith('dio')


class Shot:
    """ One pass of a sequence. Holds the polled (PC time, position) pairs, where position
    is the sequence counter (step) or the samples generated (pattern), and from them
    places sequence time 0 in PC time (spec section 2). """

    def __init__(self, index, kind, rate=None, record=None, key=None):
        self.index = index
        self.kind = kind                       # 'step', 'pattern' or 'free' (no clock: time from Run start)
        self.key = key                         # (client name, record id or counter name) it follows
        self.rate = rate                       # counts or samples per s; None: fitted from the pairs
        self.count_offset = 1 if kind == 'step' else 0     # step time is (count - 1) / rate
        self.record_id = record['id'] if record else None
        self.duration = record['n_samples'] / record['sample_rate'] if record else None
        self.regeneration = bool(record and record['regeneration'])
        self.t_pc, self.position = [], []
        self.active = True

    def rate_hz(self):
        if self.rate:
            return self.rate
        if len(self.t_pc) >= 2 and self.t_pc[-1] > self.t_pc[0]:
            # t_pc is shifted to its first value: it is ~1.7e9, too large for a stable fit
            slope = np.polyfit(np.array(self.t_pc) - self.t_pc[0], self.position, 1)[0]
            return float(slope) if slope > 0 else None
        return None

    def t0(self):
        """ PC time of sequence time 0 (median over the recent pairs, so poll jitter averages out) """
        rate = self.rate_hz()
        if not rate or not self.t_pc:
            return None
        t, n = np.array(self.t_pc[-FIT_POINTS:]), np.array(self.position[-FIT_POINTS:])
        started = n > 0
        if started.any():
            # A pair from before the first edge only says that t0 is later
            t, n = t[started], n[started]
        return float(np.median(t - (n - self.count_offset) / rate))

    def last_time(self):
        """ Sequence time of the newest pair """
        rate = self.rate_hz()
        return (self.position[-1] - self.count_offset) / rate if rate and self.position else 0.0

    def cursor(self, now):
        """ Present sequence time: extrapolated from the newest pair while running """
        t0 = self.t0()
        if t0 is None:
            return None
        # A regenerating pattern's position keeps counting past the buffer, also when it ended
        t = now - t0 if self.active else self.last_time()
        if self.duration:
            t = t % self.duration if self.regeneration else min(t, self.duration)
        return max(t, 0.0)


class _Buffer:
    """ Append-only float array of fixed row count, grown by doubling so appends stay cheap.
    With `keep`, only the last `keep` columns are held: when full, they move to a new array.
    view() is never written to again, so the GUI and save can use it while the recorder
    appends; take it under the recorder's lock, as append swaps the array. """

    def __init__(self, rows, keep=None):
        self.keep = keep
        self._a = np.empty((rows, 4096))
        self.n = 0

    def append(self, block):
        m = block.shape[1]
        if self.n + m > self._a.shape[1]:
            kept = self.view()
            size = 2 * min(self._a.shape[1], self.keep or self._a.shape[1])
            grown = np.empty((self._a.shape[0], max(size, kept.shape[1] + m)))
            grown[:, :kept.shape[1]] = kept
            self._a, self.n = grown, kept.shape[1]
        self._a[:, self.n:self.n + m] = block
        self.n += m

    def view(self):
        return self._a[:, max(self.n - self.keep, 0) if self.keep else 0:self.n]


class _MonitorHistory:
    """ Monitor means of the run: the last MONITOR_RECENT_S at full rate and the whole run
    averaged to MONITOR_AVERAGED_HZ, so memory stays bounded on long runs. In both, row 0 is
    t_pc, then one row per channel. """

    def __init__(self, channels, rate_hz):
        self.channels, self.rate_hz = channels, rate_hz
        rows = 1 + len(channels)
        self.recent = _Buffer(rows, keep=int(round(MONITOR_RECENT_S * rate_hz)))
        self.averaged = _Buffer(rows)
        self._per = max(1, int(round(rate_hz / MONITOR_AVERAGED_HZ)))     # means per averaged point
        self.averaged_rate_hz = rate_hz / self._per
        self._pending = np.empty((rows, 0))     # means not yet making a whole averaged point

    def append(self, block):
        self.recent.append(block)
        pending = np.hstack([self._pending, block])
        whole = pending.shape[1] // self._per * self._per
        if whole:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)     # all-NaN while the monitor was paused
                self.averaged.append(np.nanmean(pending[:, :whole].reshape(len(pending), -1, self._per), axis=2))
        self._pending = pending[:, whole:]

    def between(self, t_lo, t_hi):
        """ (t_pc, data) from t_lo to t_hi: full rate where still held, averaged before that """
        recent = self.recent.view()
        lo, hi = np.searchsorted(recent[0], [t_lo, t_hi])
        part = recent[:, lo:hi]
        held_from = recent[0, 0] if recent.shape[1] else np.inf
        if t_lo < held_from:
            averaged = self.averaged.view()
            lo, hi = np.searchsorted(averaged[0], [t_lo, min(t_hi, held_from)])
            if hi > lo:
                part = np.hstack([averaged[:, lo:hi], part])
        return part[0], part[1:]


class _Source:
    """ The recorder's own connection to one experiment client, and its poll cursors """

    def __init__(self, name, client):
        self.name, self.client = name, client
        self.last_id = None
        self.event_next = 0
        self.monitor_next = 0
        self.monitor_t0 = None
        self.failures, self.dropped = {}, set()


class SequenceRecorder(QtCore.QThread):
    """ Records what the experiment's clients report about the sequence they play.
    Never touches the experiment's own connections, and never raises into it. """

    def __init__(self, clients, channels=None, log=None):
        super().__init__()
        self.clients = dict(clients or {})
        self.channels = channels or ChannelInfo()
        self.log = LogHandler(log)
        self.supported = any(hasattr(c, 'get_sequence_record') for c in self.clients.values())
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._sources = []
        self._clear()

    def _clear(self):
        with self._lock:
            self._records = {}         # id -> record, ordered by when last seen
            self._events = []          # sorted by t_pc
            self._monitor = None       # _MonitorHistory
            self._opx_status = None
            self._shots = []           # the newest SHOTS_KEPT per kind
            self._shot_count = 0
            self._t_start = time.time()    # origin of the free-running time axis (start of Run)

    # -- thread control

    def start(self):
        if self.isRunning():
            return
        self._clear()
        self._stop_event.clear()
        super().start()

    def stop(self):
        """ Stops polling; what was recorded stays available for the viewer and save """
        self._stop_event.set()
        self.wait(5000)

    def run(self):
        try:
            self._sources = self._connect()
            next_slow = 0.0
            while not self._stop_event.is_set():
                self.poll(slow=time.time() >= next_slow)
                if time.time() >= next_slow:
                    next_slow = time.time() + SLOW_PERIOD
                self._stop_event.wait(POSITION_PERIOD)
            self.poll(slow=True)
        except Exception as e:
            self.log.error(f'Sequence recorder stopped: {type(e).__name__}: {e}')
        finally:
            self._close()

    def _connect(self):
        sources = []
        for name, client in self.clients.items():
            if not hasattr(client, 'get_sequence_record'):
                continue
            try:
                sources.append(_Source(name, type(client)(host=client._host, port=client._port)))
            except Exception as e:
                self.log.warn(f'Sequence recorder: cannot connect to {name}: {type(e).__name__}: {e}')
        return sources

    def _close(self):
        for src in self._sources:
            try:
                src.client._connection.close()
            except Exception:
                pass
        self._sources = []

    # -- polling

    def poll(self, slow=True):
        """ One polling round over all sources (the thread's loop body) """
        positions = {}
        for src in self._sources:
            pos = self._call(src, POSITION)
            if isinstance(pos, dict):
                pattern = pos.get('pattern')
                if pattern and pattern['id'] not in self._records:
                    self._poll_record(src)     # the record gives the rate, which the shot needs
                positions[src.name] = pos
        # A failed call says nothing about its card; one dropped for the run means no sequence there
        unknown = {src.name for src in self._sources if src.failures.get(POSITION) and POSITION not in src.dropped}
        self._feed_positions(positions, unknown)
        if not slow:
            return
        for src in self._sources:
            self._poll_record(src)
            self._poll_events(src)
            self._poll_monitor(src)
            status = self._call(src, 'get_job_status')
            if status is not None:
                with self._lock:
                    self._opx_status = status

    def _call(self, src, method, *args):
        """ Calls a method on the recorder's own client; None on failure. A method that fails
        MAX_FAILURES times in a row is dropped for the run, and the failure is logged once. """
        if method in src.dropped or not hasattr(src.client, method):
            return None
        try:
            result = getattr(src.client, method)(*args)
        except Exception as e:
            src.failures[method] = src.failures.get(method, 0) + 1
            if src.failures[method] == 1:
                self.log.warn(f'Sequence recorder: {src.name}.{method} failed: {type(e).__name__}: {e}')
            if src.failures[method] >= MAX_FAILURES and method not in RETRY_ALWAYS:
                src.dropped.add(method)
            return None
        src.failures[method] = 0
        return result

    def _poll_record(self, src):
        record = self._call(src, 'get_sequence_record', src.last_id)
        if record:
            src.last_id = record['id']
            with self._lock:
                self._records.pop(record['id'], None)    # re-insert: order is by last seen
                self._records[record['id']] = record

    def _poll_events(self, src):
        result = self._call(src, 'get_events', src.event_next)
        if result:
            src.event_next = result['next']
            new = sorted(result['events'], key=_t_pc)
            with self._lock:
                # Another card's poll may bring writes older than the newest held: merge by time
                late = new and self._events and new[0]['t_pc'] < self._events[-1]['t_pc']
                self._events.extend(new)
                if late:
                    self._events.sort(key=_t_pc)

    def _poll_monitor(self, src):
        result = self._call(src, 'get_monitor_data', src.monitor_next)
        if not result:
            return
        if src.monitor_t0 not in (None, result['t0_pc']):
            src.monitor_next = 0          # the server restarted its monitor: read it from the start
        src.monitor_t0 = result['t0_pc']
        data = np.asarray(result['data'], dtype=float)
        if data.ndim != 2 or data.shape[1] == 0:
            return
        channels, rate_hz = list(result['channels']), float(result['rate_hz'])
        t_pc = result['t0_pc'] + (result['start_index'] + np.arange(data.shape[1])) / rate_hz
        with self._lock:
            if self._monitor is None or (self._monitor.channels, self._monitor.rate_hz) != (channels, rate_hz):
                self._monitor = _MonitorHistory(channels, rate_hz)
            self._monitor.append(np.vstack([t_pc, data]))
        src.monitor_next = result['start_index'] + data.shape[1]

    def _clock_rate(self):
        for record in reversed(list(self._records.values())):
            if record.get('source') == 'opx' and record.get('clock_rate_hz'):
                return float(record['clock_rate_hz'])

    def _current(self, kind):
        shots = [s for s in self._shots if s.kind == kind]
        return shots[-1] if shots else None

    def _feed_positions(self, positions, unknown):
        """ Adds one poll round's positions ({client name: answer}) to the shots. Decided from
        all clients' answers together: a card with no pattern or no counter says nothing
        about the sequence another card plays. """
        patterns, counters = {}, {}
        for name, pos in positions.items():
            pattern = pos.get('pattern')
            record = self._records.get(pattern['id']) if pattern else None
            if record:
                patterns[(name, record['id'])] = (pos['t_pc'], pattern['samples_generated'], pattern['running'], record)
            for counter, count in (pos.get('counters') or {}).items():
                counters[(name, counter)] = (pos['t_pc'], count, True, None)
        # Preferred when a new shot starts: the pattern armed last, the first counter by name
        newest = sorted(patterns, key=lambda k: patterns[k][3].get('armed_at', 0.0), reverse=True)
        with self._lock:
            self._feed('pattern', {k: patterns[k] for k in newest}, unknown)
            self._feed('step', {k: counters[k] for k in sorted(counters)}, unknown)

    def _feed(self, kind, found, unknown):
        """ found: {key: (t_pc, position, running, record)} of one kind, preferred first.
        Starts a new shot when the sequence restarts. """
        shot = self._current(kind)
        if shot is not None and shot.key[0] in unknown:
            return
        if not found:
            if shot is not None:
                shot.active = False       # reappearing pattern or counter = new shot
            return
        key = shot.key if shot is not None and shot.key in found else next(iter(found))
        t_pc, position, running, record = found[key]
        if position is None:
            return                        # the card could not read its position this time
        if shot is None or shot.key != key or position < shot.position[-1] or (running and not shot.active):
            if shot is not None and not running:
                shot.active = False       # e.g. another card's finished pattern: not a new pass
                return
            shot = self._new_shot(kind, key, record)
        if kind == 'step':
            shot.rate = self._clock_rate() or shot.rate
        shot.t_pc.append(t_pc)
        shot.position.append(position)
        shot.active = bool(running)

    def _new_shot(self, kind, key, record=None):
        shot = Shot(self._shot_count, kind, record['sample_rate'] if record else None, record, key)
        self._shot_count += 1
        # Only the current and previous shot of a kind are drawn; older ones are let go
        mine = [s for s in self._shots if s.kind == kind]
        if len(mine) >= SHOTS_KEPT:
            self._shots.remove(mine[0])
        self._shots.append(shot)
        return shot

    def _free_shot(self):
        """ Stands in when there is no sequence clock and no pattern (e.g. mot_coils.py): writes
        and monitor on a free-running time axis from the start of Run """
        shot = Shot(-1, 'free', rate=1.0)
        shot.t_pc, shot.position = [self._t_start], [0]
        return shot

    # -- what the viewer reads

    @property
    def has_data(self):
        with self._lock:
            return bool(self._records or self._events or self._monitor is not None)

    def snapshot(self, first=False):
        """ Everything the viewer draws, with PC times already mapped to sequence time.
        Holds the newest shots per kind (current, and previous as preview); without any shot,
        one free-running shot from the start of Run. The shot the viewer follows is last
        (see _followed); with `first`, the first held one is followed instead. """
        now = time.time()
        with self._lock:
            held = self._shots or [self._free_shot()]
            shots = [s for s in held if s.t0() is not None]
            current = _followed(shots, first) if shots else held[-1]
            shots = [s for s in shots if s is not current] + [s for s in shots if s is current]
            starts = {s.index: s.t0() - SHOT_TOLERANCE for s in shots}
            ends = {}
            for s in shots:
                later = [starts[o.index] for o in shots if o.kind == s.kind and o.index > s.index]
                ends[s.index] = min(later) if later else np.inf

            # Newest first, so the walk stops at the first write older than every shot
            events = []
            for e in reversed(self._events):
                owner = [s for s in shots if starts[s.index] <= e['t_pc'] < ends[s.index] and s.kind in EVENT_KINDS]
                if owner:
                    events.append((owner[0].index, max(e['t_pc'] - owner[0].t0(), 0.0),
                                   e['device'], e['channel'], e['value']))
                elif shots and e['t_pc'] < min(starts.values()):
                    break
            events.reverse()

            # A row starts from the value it had before the shot (the last write before it),
            # not from its first write in the shot: a line switched on during the shot then
            # shows its rising edge instead of a trace that begins high
            first = {}
            for index, t, device, line, value in events:
                first.setdefault((index, device, line), t)
            for (index, device, line), t in first.items():
                if t > 0.0:
                    before = next((e['value'] for e in reversed(self._events)
                                   if e['device'] == device and e['channel'] == line
                                   and e['t_pc'] < starts[index]), None)
                    if before is not None:
                        events.append((index, 0.0, device, line, before))
            events.sort(key=lambda e: (e[0], e[1]))

            monitor = None
            if self._monitor is not None:
                segments = []
                for s in shots:
                    t, data = self._monitor.between(starts[s.index], ends[s.index])
                    if t.size:
                        segments.append((s.index, t - s.t0(), data))
                monitor = {'channels': self._monitor.channels, 'rate_hz': self._monitor.rate_hz,
                           'segments': segments}

            patterns = {}
            for record in self._records.values():
                if record.get('source') == 'ni':
                    patterns[record['device']] = record
            opx = [r for r in self._records.values() if r.get('source') == 'opx']
            return {
                'shots': [{'index': s.index, 'kind': s.kind, 'active': s.active, 'duration': s.duration,
                           'last_time': s.last_time(), 'record_id': s.record_id} for s in shots],
                'cursor': current.cursor(now),
                'patterns': list(patterns.values()),
                'events': events,
                'monitor': monitor,
                'opx': {'record': opx[-1] if opx else None, 'status': self._opx_status},
            }

    # -- saving

    def save(self, folder):
        """ Writes folder/sequence/ (spec section 7); returns that path, None if nothing was recorded.
        monitor.npz: `data` (n_channels, n) volts with `t_pc` (n,) at `rate_hz`, the last
        MONITOR_RECENT_S at full rate; `averaged_data` / `averaged_t_pc` at `averaged_rate_hz`,
        the whole run; `channels`. """
        with self._lock:
            # Views, not copies: they are never written again, so they are saved after the lock
            records = list(self._records.values())
            events = list(self._events)
            monitor = self._monitor
            if monitor is not None:
                recent, averaged = monitor.recent.view(), monitor.averaged.view()
        if not (records or events or monitor is not None):
            return None
        path = os.path.join(folder, 'sequence')
        os.makedirs(path, exist_ok=True)
        for record in records:
            arrays = {}
            for name, channel in record.get('channels', {}).items():
                arrays[f'{name}_index'], arrays[f'{name}_value'] = channel['index'], channel['value']
            meta = {k: v for k, v in record.items() if k != 'channels'}
            meta['channel_names'] = list(record.get('channels', {}))
            np.savez_compressed(os.path.join(path, f'record_{record["id"]}.npz'),
                                meta=json.dumps(meta, default=_json_default), **arrays)
        with open(os.path.join(path, 'events.json'), 'w') as f:
            json.dump(events, f, default=_json_default)
        if monitor is not None:
            np.savez_compressed(os.path.join(path, 'monitor.npz'), data=recent[1:], t_pc=recent[0],
                                rate_hz=monitor.rate_hz, averaged_data=averaged[1:], averaged_t_pc=averaged[0],
                                averaged_rate_hz=monitor.averaged_rate_hz, channels=np.array(monitor.channels))
        return path


def _followed(shots, first=False):
    """ The shot the viewer follows: the one that started last (first: first). A pattern and
    a counter on the clock that plays it (e.g. the PatternClock of mot_absorption_imaging.py)
    start on the same edge; then the pattern, known in full when armed, is followed. """
    start = (min if first else max)(s.t0() for s in shots)
    return max((s for s in shots if abs(s.t0() - start) < SAME_START_S),
               key=lambda s: (s.kind == 'pattern', s.index))


def _json_default(o):
    return o.tolist() if hasattr(o, 'tolist') else str(o)


def _t_pc(event):
    return event['t_pc']


def stairs(t, values, t_end):
    """ Step curve through change points (t[i] -> values[i] until t[i+1], the last until t_end),
    built from the change points directly so a 1e6-sample pattern stays a few points """
    t = np.asarray(t, dtype=float)
    x = np.empty(2 * len(t))
    x[0::2] = t
    x[1::2] = np.append(t[1:], max(t_end, t[-1]))
    return x, np.repeat(np.asarray(values, dtype=float), 2)


def rate_text(rate_hz):
    for unit, size in (('MHz', 1e6), ('kHz', 1e3)):
        if rate_hz >= size:
            return f'{rate_hz / size:g} {unit}'
    return f'{rate_hz:g} Hz'


class SequenceViewer(QtWidgets.QMainWindow):
    """ One row per channel on a shared time axis (s), a cursor at the present sequence
    time. Step shots: current solid, previous faint. Measured coil currents sit in the row
    of the setpoint they read back. The plan, the last DataTaker Preview's shot, is drawn
    dashed under each row (spec section 9). """

    OPX_KEY = 'OPX'

    def __init__(self, recorder, title='Sequence', plan=None):
        """ :param plan: kept from an earlier window (see keep_plan) """
        super().__init__()
        self.setWindowTitle(title)
        self.resize(1000, 700)
        self.layout = pg.GraphicsLayoutWidget()
        self.setCentralWidget(self.layout)
        self.plots = {}          # row key -> PlotItem
        self.curves = {}         # (row key, 'now' | 'prev' | 'monitor' | 'monitor_prev' | 'plan') -> PlotDataItem
        self.cursors = []
        self.show_plan = self.addToolBar('View').addAction('Show preview')
        self.show_plan.setCheckable(True)
        self.show_plan.setChecked(True)
        self.show_plan.setToolTip('Draw the last preview (dashed) under what runs now')
        self.show_plan.toggled.connect(lambda _: self.set_plan(self.plan))
        self.plan = {}           # row key -> ((label, unit, digital), (x, y))
        self.hidden = set()      # row keys switched off in the Channels menu (kept across recorders)
        self.channel_actions = {}
        self.channels_menu = QtWidgets.QMenu('Channels', self)
        button = QtWidgets.QToolButton()
        button.setText('Channels')
        button.setToolTip('Choose which channels are drawn')
        button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        button.setMenu(self.channels_menu)
        self.addToolBar('Channels').addWidget(button)
        self.set_plan(plan)
        self.set_recorder(recorder)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_view)
        self.timer.start(REFRESH_MS)

    def set_recorder(self, recorder):
        """ Shows `recorder` from now on: DataTaker makes a new one at every Configure, and
        an open window must follow it (with its channels module) """
        self.recorder = recorder
        self.info = recorder.channels
        self._build_channels_menu()
        self._stairs = {}        # (record id, line) -> (x, y): pattern curves are built once
        self._keys = None        # rows are rebuilt at the next redraw

    # -- the Channels menu: one check box per line the channels module defines

    def _build_channels_menu(self):
        """ Rebuilt with each recorder, since its channels module may differ. The boxes are
        widgets in the menu, so it stays open while several are clicked. """
        self.channels_menu.clear()
        self.channel_actions = {}
        for text, shown in (('Show all', True), ('Hide all', False)):
            action = self.channels_menu.addAction(text)
            action.triggered.connect(lambda _=False, shown=shown: self.set_all_channels(shown))
        self.channels_menu.addSeparator()
        entries = self.info.listed() + [(self.OPX_KEY, 'OPX')]
        for key, label in entries:
            box = QtWidgets.QCheckBox(f'{label}  ({key})' if key != self.OPX_KEY else label)
            box.setChecked(key not in self.hidden)
            box.toggled.connect(lambda on, key=key: self.set_channel_shown(key, on))
            box.setStyleSheet('QCheckBox { padding: 2px 10px; }')
            action = QtWidgets.QWidgetAction(self.channels_menu)
            action.setDefaultWidget(box)
            self.channels_menu.addAction(action)
            self.channel_actions[key] = box

    def set_channel_shown(self, key, shown):
        """ Draws or hides one channel's row """
        (self.hidden.discard if shown else self.hidden.add)(key)
        self._keys = None        # rows are rebuilt at the next redraw

    def set_all_channels(self, shown):
        for key, box in self.channel_actions.items():
            box.setChecked(shown)    # each box's toggled signal updates self.hidden

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)

    # -- the plan (spec section 9)

    def keep_plan(self):
        """ Keeps the rows the recorder's first shot drew, in sequence time, as the plan
        (DataTaker calls it when a preview ends: its one shot, also if the script started a
        second before it stopped); it stays when the window follows another recorder, until
        clear_plan() """
        traces, meta = self._traces(self.recorder.snapshot(first=True))
        self.set_plan({key: (meta[key], trace['now']) for key, trace in traces.items() if 'now' in trace})

    def clear_plan(self):
        self.set_plan(None)

    def set_plan(self, plan):
        self.plan = dict(plan or {})
        self.show_plan.setEnabled(bool(self.plan))
        self._keys = None        # rows (and the legend) are rebuilt at the next redraw

    def _with_plan(self, traces, meta):
        """ Adds the plan to a redraw's traces, with rows for channels only it has """
        if self.show_plan.isChecked():
            for key, (row, xy) in self.plan.items():
                meta.setdefault(key, row)
                traces.setdefault(key, {})['plan'] = xy
        return traces, meta

    # -- building the traces to draw

    def _traces(self, snap):
        """ {row key: {'now' | 'prev' | 'monitor': (x, y)}} and {row key: (label, unit, digital)} """
        traces, meta = {}, {}

        def add(key, which, x, y, digital=False, scale=None):
            """ scale: (units per V, unit) from CHANNEL_SCALES; None or digital: as is. The first
            trace of a row (the setpoint, added before its monitor) gives the row its unit. """
            factor, unit = scale if scale and not digital else (1.0, '' if digital else 'V')
            meta.setdefault(key, (self.info.label(key), unit, digital))
            traces.setdefault(key, {})[which] = (x, y * factor)

        shots = snap['shots']
        current = shots[-1] if shots else None
        # Only step runs show the previous shot, as a faint preview
        shown = [s for s in shots if current and s['kind'] == current['kind']]
        if current and current['kind'] == 'pattern':
            shown = [current]
        which_of = {s['index']: 'now' if s is current else 'prev' for s in shown}
        if current and current['kind'] in EVENT_KINDS:
            end_of = {s['index']: (snap['cursor'] if s is current and snap['cursor'] is not None
                                   else s['last_time']) for s in shown}
            grouped = {}
            for index, t, device, line, value in snap['events']:
                if index in which_of:
                    grouped.setdefault((index, device, line), []).append((t, value))
            for (index, device, line), points in grouped.items():
                t, v = np.array(points).T
                add(self.info.key(device, line), which_of[index], *stairs(t, v, end_of[index]),
                    is_digital(line), self.info.scale(device, line))
        else:
            for record in snap['patterns']:
                for line, channel in record['channels'].items():
                    cache_key = (record['id'], line)
                    if cache_key not in self._stairs:
                        t_end = record['n_samples'] / record['sample_rate']
                        self._stairs[cache_key] = stairs(channel['index'] / record['sample_rate'],
                                                         channel['value'], t_end)
                    add(self.info.key(record['device'], line), 'now', *self._stairs[cache_key], is_digital(line),
                        self.info.scale(record['device'], line))

        if snap['monitor']:
            for index, t, data in snap['monitor']['segments']:
                if index in which_of:
                    for line, y in zip(snap['monitor']['channels'], data):
                        add(self.info.monitor_key(line), 'monitor' if which_of[index] == 'now' else 'monitor_prev',
                            t, y, scale=self.info.monitor_scale(line))
        if snap['opx']['record']:
            meta[self.OPX_KEY] = ('OPX', '', True)
        return traces, meta

    def _opx_text(self, opx):
        record, status = opx['record'], opx['status'] or {}
        what = (f'clock {rate_text(record["clock_rate_hz"])}' if record.get('clock_rate_hz')
                else f'{len(record["elements"])} element(s)')
        state = status.get('status') or ('running' if status.get('running') else 'idle') if status else ''
        return f'{what} - {state}' if state else what

    # -- drawing

    def _rebuild_rows(self, meta):
        """ New row layout (rows appear as channels do): sorted analog, then digital, then OPX """
        self.layout.clear()
        self.plots, self.curves, self.cursors = {}, {}, []
        order = sorted(meta, key=lambda k: (k == self.OPX_KEY, meta[k][2], meta[k][0]))
        for i, key in enumerate(order):
            label, unit, digital = meta[key]
            plot = self.layout.addPlot(row=i, col=0)
            plot.setLabel('left', label, units=unit or None)
            plot.getAxis('left').enableAutoSIPrefix(False)
            plot.getAxis('left').setWidth(110)
            plot.showGrid(x=True, y=False, alpha=0.2)
            plot.setMouseEnabled(y=False)
            if digital:
                plot.setYRange(-0.2, 1.2, padding=0)
            if i:
                plot.setXLink(self.plots[order[0]])
            if i < len(order) - 1:
                plot.getAxis('bottom').setStyle(showValues=False)
            else:
                self.time_axis_plot = plot
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('w', width=1))
            plot.addItem(cursor)
            self.cursors.append(cursor)
            self.plots[key] = plot
            color = pg.intColor(i, hues=max(len(order), 6))
            faint = pg.mkColor(color)
            faint.setAlpha(70)
            planned = pg.mkColor(color)
            planned.setAlpha(140)
            # The plan first, so it is drawn under the rest
            styles = {'plan': pg.mkPen(planned, width=2, style=QtCore.Qt.DashLine),
                      'now': pg.mkPen(color, width=2), 'prev': pg.mkPen(faint, width=2),
                      'monitor': pg.mkPen('y', width=1), 'monitor_prev': pg.mkPen(pg.mkColor(255, 255, 0, 70), width=1)}
            for which, pen in styles.items():
                curve = pg.PlotDataItem(pen=pen)
                curve.setDownsampling(auto=True, method='peak')
                curve.setClipToView(True)
                plot.addItem(curve)
                self.curves[(key, which)] = curve
        self.layout.ci.layout.setSpacing(2)
        if order and order[0] != self.OPX_KEY and self.plan and self.show_plan.isChecked():
            # Says which is which, once, in the top row
            legend = self.plots[order[0]].addLegend(offset=(-5, 5))
            legend.addItem(self.curves[(order[0], 'now')], 'run')
            legend.addItem(self.curves[(order[0], 'plan')], 'preview (plan)')
        if self.OPX_KEY in self.plots:
            self.layout.ci.layout.setRowStretchFactor(len(order) - 1, 1)
            self.opx_text = pg.TextItem(anchor=(0, 0.5))
            self.plots[self.OPX_KEY].addItem(self.opx_text)
            self.opx_text.setPos(0, 0.5)

    def update_view(self):
        """ Redraws from the recorder's snapshot (timer, GUI thread) """
        snap = self.recorder.snapshot()
        traces, meta = self._with_plan(*self._traces(snap))
        # Every checked channel has a row, empty while it has no data (a TOF run, say, writes
        # the analog levels once at Configure, outside any shot)
        for key, label in self.info.listed():
            meta.setdefault(key, self.info.row_meta(key, label))
        meta = {key: row for key, row in meta.items() if key not in self.hidden}
        keys = sorted(meta)
        if keys != self._keys:
            self._rebuild_rows(meta)
            self._keys = keys
        for (key, which), curve in self.curves.items():
            curve.setData(*traces.get(key, {}).get(which, ([], [])))
        # A run with no sequence clock or pattern is drawn from Run start, so say so
        free = bool(snap['shots']) and snap['shots'][-1]['kind'] == 'free'
        if self.plots:
            self.time_axis_plot.setLabel('bottom', 'time since Run' if free else 'sequence time', units='s')
        for cursor in self.cursors:
            cursor.setVisible(snap['cursor'] is not None)
            cursor.setValue(snap['cursor'] or 0)
        if self.OPX_KEY in self.plots:
            self.opx_text.setText(self._opx_text(snap['opx']))


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--demo', action='store_true', help='show the viewer on fake clients')
    parser.add_argument('--seconds', type=float, default=None, help='close after this long')
    parser.add_argument('--screenshot', default=None, help='save the window to this png before closing')
    args = parser.parse_args(argv)
    if not args.demo:
        parser.error('the viewer is opened by DataTaker; use --demo to see it on fake clients')
    from pylabnet.scripts.data_center.tests.fake_sequence_clients import run_demo
    run_demo(args.seconds, args.screenshot)


if __name__ == '__main__':
    main()
