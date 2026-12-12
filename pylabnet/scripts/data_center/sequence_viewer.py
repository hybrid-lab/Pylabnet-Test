""" Sequence viewer for DataTaker runs.

SequenceRecorder polls the DataTaker's NI / OPX clients (see SEQUENCE_VIEWER_SPEC.md)
over its own connections and keeps what the experiment played. SequenceViewer draws
it: one row per channel on a shared time axis, a cursor at the present sequence time.
Run `python -m pylabnet.scripts.data_center.sequence_viewer --demo` to look at it with
fake clients. """

import importlib
import json
import os
import threading
import time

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
REFRESH_MS = 100           # viewer redraw period
SUFFIXES = ('_MONITOR_AI', '_AO', '_TTL', '_AI')    # dropped from constant names to make labels


class ChannelInfo:
    """ Lab names, scales and monitor pairings from the channels module, if there is one.
    pylabnet itself stays lab-neutral: without a module rows carry raw names and volts. """

    def __init__(self, module=None):
        constants = {n: v for n, v in vars(module).items() if n.isupper() and isinstance(v, str)} if module else {}
        self.scales = dict(getattr(module, 'CHANNEL_SCALES', {}))
        self.coil_monitors = dict(getattr(module, 'COIL_MONITORS', {}))
        self._constant_of = {v: n for n, v in constants.items()}
        self._known = set(self._constant_of) | set(self.scales) | set(self.coil_monitors)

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

    def __init__(self, index, kind, rate=None, record=None):
        self.index = index
        self.kind = kind                       # 'step' or 'pattern'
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
        if not self.active:
            return self.last_time()
        t = now - t0
        if self.duration:
            t = t % self.duration if self.regeneration else min(t, self.duration)
        return max(t, 0.0)


class _Buffer:
    """ Append-only float array of fixed row count, grown by doubling so appends stay cheap.
    view() is never written to again, so the GUI can read it while the recorder appends. """

    def __init__(self, rows):
        self._a = np.empty((rows, 4096))
        self.n = 0

    def append(self, block):
        m = block.shape[1]
        if self.n + m > self._a.shape[1]:
            grown = np.empty((self._a.shape[0], max(2 * self._a.shape[1], self.n + m)))
            grown[:, :self.n] = self._a[:, :self.n]
            self._a = grown
        self._a[:, self.n:self.n + m] = block
        self.n += m

    def view(self):
        return self._a[:, :self.n]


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
            self._events = []
            self._monitor = None       # _Buffer: row 0 is t_pc, then one row per channel
            self._monitor_info = None  # (channels, rate_hz)
            self._opx_status = None
            self._shots = []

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
        for src in self._sources:
            pos = self._call(src, 'get_output_position')
            if isinstance(pos, dict):
                pattern = pos.get('pattern')
                if pattern and pattern['id'] not in self._records:
                    self._poll_record(src)     # the record gives the rate, which the shot needs
                self._feed_position(pos)
            if slow:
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
            with self._lock:
                self._events.extend(result['events'])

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
        info = (list(result['channels']), float(result['rate_hz']))
        t_pc = result['t0_pc'] + (result['start_index'] + np.arange(data.shape[1])) / info[1]
        with self._lock:
            if self._monitor is None or self._monitor_info != info:
                self._monitor, self._monitor_info = _Buffer(1 + len(info[0])), info
            self._monitor.append(np.vstack([t_pc, data]))
        src.monitor_next = result['start_index'] + data.shape[1]

    def _clock_rate(self):
        for record in reversed(list(self._records.values())):
            if record.get('source') == 'opx' and record.get('clock_rate_hz'):
                return float(record['clock_rate_hz'])

    def _current(self, kind):
        shots = [s for s in self._shots if s.kind == kind]
        return shots[-1] if shots else None

    def _feed_position(self, pos):
        """ Adds a polled position to the shots, starting a new shot when the sequence restarts """
        with self._lock:
            t_pc, pattern = pos['t_pc'], pos.get('pattern')
            record = self._records.get(pattern['id']) if pattern else None
            shot = self._current('pattern')
            if shot is not None and not pattern:
                shot.active = False
            elif pattern and record:
                generated = pattern['samples_generated']
                if (shot is None or shot.record_id != pattern['id'] or generated < shot.position[-1]
                        or (pattern['running'] and not shot.active)):
                    shot = self._new_shot('pattern', record['sample_rate'], record)
                shot.t_pc.append(t_pc)
                shot.position.append(generated)
                shot.active = bool(pattern['running'])

            counters = pos.get('counters') or {}
            shot = self._current('step')
            if shot is not None and not counters:
                shot.active = False           # reappearing counter = new shot
            elif counters:
                count = counters[sorted(counters)[0]]
                if shot is None or not shot.active or count < shot.position[-1]:
                    shot = self._new_shot('step')
                shot.rate = self._clock_rate() or shot.rate
                shot.t_pc.append(t_pc)
                shot.position.append(count)

    def _new_shot(self, kind, rate=None, record=None):
        shot = Shot(len(self._shots), kind, rate, record)
        self._shots.append(shot)
        return shot

    # -- what the viewer reads

    @property
    def has_data(self):
        with self._lock:
            return bool(self._records or self._events or self._monitor is not None)

    def snapshot(self):
        """ Everything the viewer draws, with PC times already mapped to sequence time.
        Only the newest two shots per kind are included (current, and previous as preview). """
        now = time.time()
        with self._lock:
            shots = [s for kind in ('pattern', 'step') for s in [s for s in self._shots if s.kind == kind][-2:]]
            shots = sorted((s for s in shots if s.t0() is not None), key=lambda s: s.index)
            starts = {s.index: s.t0() - SHOT_TOLERANCE for s in shots}
            ends = {}
            for s in shots:
                later = [starts[o.index] for o in shots if o.kind == s.kind and o.index > s.index]
                ends[s.index] = min(later) if later else np.inf

            events = []
            for e in self._events[::-1]:
                owner = [s for s in shots if starts[s.index] <= e['t_pc'] < ends[s.index] and s.kind == 'step']
                if owner:
                    events.append((owner[0].index, max(e['t_pc'] - owner[0].t0(), 0.0),
                                   e['device'], e['channel'], e['value']))
                elif shots and e['t_pc'] < min(starts.values()):
                    break
            events.reverse()

            monitor = None
            if self._monitor is not None:
                buf = self._monitor.view()
                segments = []
                for s in shots:
                    lo, hi = np.searchsorted(buf[0], [starts[s.index], ends[s.index]])
                    if hi > lo:
                        segments.append((s.index, buf[0, lo:hi] - s.t0(), buf[1:, lo:hi]))
                monitor = {'channels': self._monitor_info[0], 'rate_hz': self._monitor_info[1],
                           'segments': segments}

            patterns = {}
            for record in self._records.values():
                if record.get('source') == 'ni':
                    patterns[record['device']] = record
            opx = [r for r in self._records.values() if r.get('source') == 'opx']
            last = self._shots[-1] if self._shots else None
            return {
                'shots': [{'index': s.index, 'kind': s.kind, 'active': s.active, 'duration': s.duration,
                           'last_time': s.last_time(), 'record_id': s.record_id} for s in shots],
                'cursor': last.cursor(now) if last else None,
                'patterns': list(patterns.values()),
                'events': events,
                'monitor': monitor,
                'opx': {'record': opx[-1] if opx else None, 'status': self._opx_status},
            }

    # -- saving

    def save(self, folder):
        """ Writes folder/sequence/ (spec section 7); returns that path, None if nothing was recorded """
        with self._lock:
            records = list(self._records.values())
            events = list(self._events)
            monitor = self._monitor.view().copy() if self._monitor is not None else None
            monitor_info = self._monitor_info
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
            np.savez_compressed(os.path.join(path, 'monitor.npz'), data=monitor[1:], t_pc=monitor[0],
                                channels=np.array(monitor_info[0]), rate_hz=monitor_info[1])
        return path


def _json_default(o):
    return o.tolist() if hasattr(o, 'tolist') else str(o)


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
    of the setpoint they read back. """

    OPX_KEY = 'OPX'

    def __init__(self, recorder, title='Sequence'):
        super().__init__()
        self.recorder = recorder
        self.info = recorder.channels
        self.setWindowTitle(title)
        self.resize(1000, 700)
        self.layout = pg.GraphicsLayoutWidget()
        self.setCentralWidget(self.layout)
        self.plots = {}          # row key -> PlotItem
        self.curves = {}         # (row key, 'now' | 'prev' | 'monitor') -> PlotDataItem
        self.cursors = []
        self._stairs = {}        # (record id, line) -> (x, y): pattern curves are built once
        self._keys = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_view)
        self.timer.start(REFRESH_MS)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)

    # -- building the traces to draw

    def _traces(self, snap):
        """ {row key: {'now' | 'prev' | 'monitor': (x, y)}} and {row key: (label, unit, digital)} """
        traces, meta = {}, {}

        def add(key, which, x, y, digital=False):
            scale = None if digital else self.info.scales.get(key)
            meta[key] = (self.info.label(key), 'A' if scale else ('' if digital else 'V'), digital)
            traces.setdefault(key, {})[which] = (x, y * scale if scale else y)

        shots = snap['shots']
        current = shots[-1] if shots else None
        # Only step runs show the previous shot, as a faint preview
        shown = [s for s in shots if current and s['kind'] == current['kind']]
        if current and current['kind'] == 'pattern':
            shown = [current]
        which_of = {s['index']: 'now' if s is current else 'prev' for s in shown}
        if current and current['kind'] == 'step':
            end_of = {s['index']: (snap['cursor'] if s is current and snap['cursor'] is not None
                                   else s['last_time']) for s in shown}
            grouped = {}
            for index, t, device, line, value in snap['events']:
                if index in which_of:
                    grouped.setdefault((index, self.info.key(device, line), is_digital(line)), []).append((t, value))
            for (index, key, digital), points in grouped.items():
                t, v = np.array(points).T
                add(key, which_of[index], *stairs(t, v, end_of[index]), digital)
        else:
            for record in snap['patterns']:
                for line, channel in record['channels'].items():
                    cache_key = (record['id'], line)
                    if cache_key not in self._stairs:
                        t_end = record['n_samples'] / record['sample_rate']
                        self._stairs[cache_key] = stairs(channel['index'] / record['sample_rate'],
                                                         channel['value'], t_end)
                    add(self.info.key(record['device'], line), 'now', *self._stairs[cache_key], is_digital(line))

        if snap['monitor']:
            for index, t, data in snap['monitor']['segments']:
                if index in which_of:
                    for line, y in zip(snap['monitor']['channels'], data):
                        add(self.info.monitor_key(line), 'monitor' if which_of[index] == 'now' else 'monitor_prev', t, y)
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
                plot.setLabel('bottom', 'sequence time', units='s')
            cursor = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('w', width=1))
            plot.addItem(cursor)
            self.cursors.append(cursor)
            self.plots[key] = plot
            color = pg.intColor(i, hues=max(len(order), 6))
            faint = pg.mkColor(color)
            faint.setAlpha(70)
            styles = {'now': pg.mkPen(color, width=2), 'prev': pg.mkPen(faint, width=2),
                      'monitor': pg.mkPen('y', width=1), 'monitor_prev': pg.mkPen(pg.mkColor(255, 255, 0, 70), width=1)}
            for which, pen in styles.items():
                curve = pg.PlotDataItem(pen=pen)
                curve.setDownsampling(auto=True, method='peak')
                curve.setClipToView(True)
                plot.addItem(curve)
                self.curves[(key, which)] = curve
        self.layout.ci.layout.setSpacing(2)
        if self.OPX_KEY in self.plots:
            self.layout.ci.layout.setRowStretchFactor(len(order) - 1, 1)
            self.opx_text = pg.TextItem(anchor=(0, 0.5))
            self.plots[self.OPX_KEY].addItem(self.opx_text)
            self.opx_text.setPos(0, 0.5)

    def update_view(self):
        """ Redraws from the recorder's snapshot (timer, GUI thread) """
        snap = self.recorder.snapshot()
        traces, meta = self._traces(snap)
        keys = sorted(meta)
        if keys != self._keys:
            self._rebuild_rows(meta)
            self._keys = keys
        for key in self.plots:
            for which in ('now', 'prev', 'monitor', 'monitor_prev'):
                x, y = traces.get(key, {}).get(which, ([], []))
                self.curves[(key, which)].setData(x, y)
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
