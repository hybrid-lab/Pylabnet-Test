""" Simulated hardware for DataTaker's Preview (SEQUENCE_VIEWER_SPEC.md, section 9), and the
fakes the sequence viewer's tests run on.

SimRig builds, from the server list of a DataTaker config, the clients DataTaker would pass
to a script, {'<type>_<config>': client}, on simulated hardware:
    nidaqmx   the real NI Driver on a fake DAQmx (SimTask)
    OPX       the real OPX Driver, its QuantumMachinesManager mocked; a job plays its clock (SimJob)
    cameras   SimCamera, for every server type served by the shared camera Client
              (network/client_server/camera.py), e.g. flir_camera and arducam_camera
each behind its real Service, reached by its real Client class over rpyc carried in memory
(InMemoryConnect). Nothing opens a socket, a DAQmx task or a connection to the OPX.

The cards and the OPX share one VirtualClock, in real time (time.time()). A job whose
record has a clock_rate_hz starts it; halting the job, or the next job (opening a machine
closes the previous one), stops it. NI output tasks clocked from it generate samples while
it plays, counters on it count its edges; see SimTask.
"""

import importlib
import importlib.util
import itertools
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest import mock

import nidaqmx
import numpy as np
import rpyc
from rpyc.core.stream import Stream
from rpyc.lib import Timeout

from pylabnet.hardware.ni_daqs import nidaqmx_card
from pylabnet.network.client_server import camera
from pylabnet.utils.helper_methods import load_device_config
from pylabnet.utils.logging.logger import LogHandler

CONTINUOUS = nidaqmx_card.AcquisitionType.CONTINUOUS
# Terminals that carry the OPX clock in the NI driver's routing: the master's clock input
# (PFI0) and the backplane line it exports to the other cards (PXI_Trig7)
CLOCK_TERMINALS = (nidaqmx_card.Driver.DEFAULT_CLOCK_SOURCE.rsplit('/', 1)[-1],
                   nidaqmx_card.Driver.DEFAULT_CLOCK_EXPORT_LINE)
WAIT_POLL_S = 0.005        # how often wait_until_done() and SimJob.wait_until() look again
WAIT_TIMEOUT_CODE = -200560     # DAQmx: "Wait Until Done did not indicate all samples ... generated"
AI_NOISE_V = 1e-3          # rms noise on every simulated analog input
CAMERA_SHAPE = (240, 320)  # simulated frames (rows, columns): small, so streaming stays cheap
CAMERA_MAX_FPS = 20.0      # a camera takes its exposure per frame, but no more frames than this
CAMERA_NOISE = 2.0         # rms noise of a frame, counts
CAMERA_FRAMES = 4          # different noise frames, cycled
# Pixel format, dtype and flat level (counts) of a camera's frames, by kind (first part of
# its server type); other kinds get DEFAULT_CAMERA_FORMAT
CAMERA_FORMATS = {'flir': ('Mono16', np.uint16, 2000.0)}
DEFAULT_CAMERA_FORMAT = ('Mono8', np.uint8, 40.0)
SIM_HOST = 'simulation'    # host of the in-memory servers of a SimRig
# As GenericServer / ClientBase configure rpyc
RPYC_CONFIG = {'allow_public_attrs': True, 'sync_request_timeout': 300}


class SimulationError(RuntimeError):
    """ A DataTaker config that cannot be simulated """


def client_name(server):
    """ Name DataTaker gives a server's client, and the keyword scripts get it under """
    return f"{server['type']}_{server['config']}"


# -----------------------------
# rpyc over memory
# -----------------------------

class _Pipe:
    def __init__(self):
        self.buf, self.closed, self.cond = bytearray(), False, threading.Condition()


class MemoryStream(Stream):
    """ One end of a bidirectional in-memory byte stream, for rpyc's Channel """

    MAX_IO_CHUNK = 64000

    def __init__(self, inbox, outbox):
        self._in, self._out = inbox, outbox

    @property
    def closed(self):
        return self._in.closed

    def close(self):
        for pipe in (self._in, self._out):
            with pipe.cond:
                pipe.closed = True
                pipe.cond.notify_all()

    def fileno(self):
        raise EOFError('in-memory stream has no file descriptor')

    def poll(self, timeout):
        # True once there is data, or the stream is closed (so the next read raises EOFError)
        with self._in.cond:
            return self._in.cond.wait_for(lambda: self._in.buf or self._in.closed, Timeout(timeout).timeleft())

    def read(self, count):
        with self._in.cond:
            self._in.cond.wait_for(lambda: len(self._in.buf) >= count or self._in.closed)
            if len(self._in.buf) < count:
                raise EOFError('stream closed')
            data = bytes(self._in.buf[:count])
            del self._in.buf[:count]
            return data

    def write(self, data):
        with self._out.cond:
            if self._out.closed:
                raise EOFError('stream closed')
            self._out.buf += data
            self._out.cond.notify_all()


def memory_connection(service):
    """ A client rpyc connection to `service`, served on a thread of its own as
    GenericServer's ThreadedServer would, over memory instead of a socket """
    a, b = _Pipe(), _Pipe()
    server = rpyc.utils.factory.connect_stream(MemoryStream(b, a), service=service, config=RPYC_CONFIG)
    threading.Thread(target=server.serve_all, daemon=True, name='in-memory rpyc server').start()
    return rpyc.utils.factory.connect_stream(MemoryStream(a, b), config=RPYC_CONFIG)


class InMemoryConnect:
    """ Mixed into the real Client classes: connect() reaches the in-memory server
    registered under (host, port) instead of opening an SSL socket. Everything else,
    including type(client)(host=..., port=...), is the real Client. """

    SERVERS = {}

    def connect(self, host='place_holder', port=-1, key='pylabnet.pem'):
        if host != 'place_holder':
            self._host = host
        if port != -1:
            self._port = port
        if self._connection is not None:
            self._connection.close()
        self._connection = memory_connection(self.SERVERS[(self._host, self._port)])
        self._service = self._connection.root
        return 0


_client_classes = {}


def in_memory_client(client_class):
    """ `client_class` connecting in memory (one class per Client class, so the sequence
    recorder's type(client)(host, port) connects the same way) """
    if client_class not in _client_classes:
        _client_classes[client_class] = type(f'InMemory{client_class.__name__}', (InMemoryConnect, client_class), {})
    return _client_classes[client_class]


# -----------------------------
# The clock
# -----------------------------

class ClockRun:
    """ One run of the OPX clock: edges at t0 + k / rate_hz, k = 0 .. n_edges - 1 (None: no
    end), until stop() """

    def __init__(self, rate_hz, n_edges=None):
        self.t0, self.rate_hz, self.n_edges = time.time(), float(rate_hz), n_edges
        self.t_stop = None

    def edges(self, t):
        """ Edges played at or before t """
        if t < self.t0:
            return 0
        end = t if self.t_stop is None else min(t, self.t_stop)
        k = int((end - self.t0) * self.rate_hz) + 1
        return k if self.n_edges is None else min(k, self.n_edges)

    def playing(self, t=None):
        t = time.time() if t is None else t
        return self.t_stop is None and (self.n_edges is None or self.edges(t) < self.n_edges)

    @property
    def halted(self):
        """ Stopped before its edges ran out """
        return self.t_stop is not None

    def stop(self):
        if self.playing():
            self.t_stop = time.time()


class VirtualClock:
    """ The OPX clock as the NI cards see it. Edges are counted over all runs, so a task or
    counter counts what it saw since it started, also across a restart. """

    def __init__(self):
        self.runs = []

    def start(self, rate_hz, n_edges=None):
        """ Starts a run now, stopping one still playing; returns it """
        self.stop()
        run = ClockRun(rate_hz, n_edges)
        self.runs.append(run)
        return run

    def stop(self):
        if self.runs:
            self.runs[-1].stop()

    def edges(self, t=None):
        """ Edges played at or before t (default now), all runs together """
        t = time.time() if t is None else t
        return sum(run.edges(t) for run in list(self.runs))

    def edges_between(self, t_from, t_to=None):
        """ Edges after t_from, up to t_to (default now) """
        return self.edges(t_to) - self.edges(t_from)


def carries_clock(terminal):
    """ True if a sample clock source or counter input is the OPX clock (CLOCK_TERMINALS).
    Every external terminal in the NI driver's routing is: PFI0 directly, PXI_Trig7 through
    the master card. """
    return bool(terminal) and str(terminal).rsplit('/', 1)[-1] in CLOCK_TERMINALS


def _split(path):
    """ 'PXI1Slot2/ai0' or '/PXI1Slot2/PFI0' -> (device, line) """
    device, _, line = path.lstrip('/').partition('/')
    return device, line


# -----------------------------
# Fake DAQmx
# -----------------------------

class _Chans(list):
    def __init__(self, task):
        super().__init__()
        self.task = task

    def _add(self, path, **kw):
        ch = SimpleNamespace(path=path, kw=kw, ai_rng_high=None, ai_rng_low=None,
                             ci_count_edges_term=None)
        self.append(ch)
        self.task.paths.append(path)
        return ch

    add_ao_voltage_chan = add_do_chan = add_ai_voltage_chan = add_di_chan = \
        add_ci_count_edges_chan = _add


class FakeTask:
    """ Enough of nidaqmx.Task for the NI driver, with no time in it: outputs generate
    nothing unless told (out_stream), counters read `count`, continuous AI reads give channel
    c the values c + (j % 10) / 10 (every 10-sample mean is c + 0.45), other reads 1.5 V. """

    def __init__(self):
        self.paths = []
        self.ao_channels = _Chans(self)
        self.do_channels = _Chans(self)
        self.ai_channels = _Chans(self)
        self.di_channels = _Chans(self)
        self.ci_channels = _Chans(self)
        self.timing_kw = None
        self.timing = SimpleNamespace(cfg_samp_clk_timing=self._timing)
        self.export_signals = SimpleNamespace(samp_clk_output_term=None)
        self.triggers = SimpleNamespace(start_trigger=SimpleNamespace(
            cfg_dig_edge_start_trig=lambda **kw: None))
        self.out_stream = SimpleNamespace(regen_mode=None, total_samp_per_chan_generated=0)
        self.written = []
        self.started = False
        self.closed = False
        self.count = 0

    def _timing(self, **kw):
        self.timing_kw = kw

    @property
    def continuous(self):
        return bool(self.timing_kw) and self.timing_kw.get('sample_mode') == CONTINUOUS

    def write(self, data, auto_start=False):
        self.written.append(data)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def wait_until_done(self, timeout=10.0):
        pass

    def _ai_samples(self, n):
        """ (channels, n) volts read """
        n_ch = len(self.ai_channels)
        if self.continuous:
            j = np.arange(n)
            return np.array([c + (j % 10) / 10.0 for c in range(n_ch)])
        return np.full((n_ch, n), 1.5)

    def read(self, number_of_samples_per_channel=1, timeout=10.0):
        if self.closed:
            raise RuntimeError("task closed")
        if self.ci_channels:
            return self.count
        if self.continuous:
            time.sleep(0.002)
        data = self._ai_samples(number_of_samples_per_channel)
        if len(data) > 1:
            return data.tolist()
        return float(data[0, 0]) if number_of_samples_per_channel == 1 and not self.continuous else data[0].tolist()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _OutStream:
    """ task.out_stream of a SimTask: the samples generated so far """

    def __init__(self, task):
        self._task = task
        self.regen_mode = None

    @property
    def total_samp_per_chan_generated(self):
        return self._task.generated()


class SimTask(FakeTask):
    """ A DAQmx task on simulated hardware, in real time:
    - Output tasks clocked from the OPX clock (carries_clock) generate a sample per edge it
      plays from when they started; on their own clock, at their rate from when they started.
      Finite ones stop at their n samples; wait_until_done() blocks until then and raises
      on timeout as DAQmx does.
    - Counters on the OPX clock count its edges since they started.
    - Continuous AI reads block until their samples would exist; inputs read
      hardware.ai_volts() plus a little noise.
    - Untimed output writes set the line's level (hardware.set_level), for that readback. """

    def __init__(self, hardware):
        super().__init__()
        self.hardware = hardware
        self.started_at = self.stopped_at = None
        self.out_stream = _OutStream(self)
        self._due = None     # PC time the next continuous AI read's samples are all in

    def write(self, data, auto_start=False):
        super().write(data, auto_start)
        if auto_start:
            self.start()

    def start(self):
        super().start()
        self.started_at, self.stopped_at = time.time(), None
        if not self.timing_kw and self.written:
            # An untimed output goes out when it starts
            levels = np.asarray(self.written[-1], dtype=float).reshape(len(self.paths), -1)[:, -1]
            for path, volts in zip(self.paths, levels):
                self.hardware.set_level(path, volts)

    def stop(self):
        if self.started_at is not None and self.stopped_at is None:
            self.stopped_at = time.time()
        super().stop()

    def close(self):
        self.stop()
        super().close()

    def _edges_seen(self):
        """ OPX clock edges since this task started (until it stopped) """
        clock = self.hardware.clock
        return clock.edges_between(self.started_at, self.stopped_at or time.time())

    def generated(self):
        kw = self.timing_kw
        if self.started_at is None or not kw:
            return 0
        source = kw.get('source')
        if source is None:
            n = int(((self.stopped_at or time.time()) - self.started_at) * kw['rate'])
        else:
            n = self._edges_seen() if carries_clock(source) else 0
        return n if self.continuous else min(n, kw['samps_per_chan'])

    def wait_until_done(self, timeout=10.0):
        if not self.timing_kw or self.started_at is None:
            return
        deadline = time.time() + timeout
        while self.continuous or self.generated() < self.timing_kw['samps_per_chan']:
            if time.time() >= deadline:
                raise nidaqmx.DaqError(f'Simulated {self.paths}: Wait Until Done did not indicate all samples '
                                       f'were generated within {timeout} s', WAIT_TIMEOUT_CODE)
            time.sleep(WAIT_POLL_S)

    def _ai_samples(self, n):
        levels = np.array([self.hardware.ai_volts(path) for path in self.paths])
        return levels[:, None] + self.hardware.noise((len(levels), n))

    def read(self, number_of_samples_per_channel=1, timeout=10.0):
        if self.ci_channels and not self.closed:
            if self.started_at is None or not carries_clock(self.ci_channels[0].ci_count_edges_term):
                return 0
            return self._edges_seen()
        if self.ai_channels and self.continuous:
            # As DAQmx: the read returns once its samples exist, so sample k is at t0 + k / rate
            if self._due is None:
                self._due = time.time()
            self._due += number_of_samples_per_channel / self.timing_kw['rate']
            time.sleep(max(0.0, self._due - time.time()))
        return super().read(number_of_samples_per_channel, timeout)


class SimHardware:
    """ What the simulated cards share: the OPX clock, and the level each output line was last
    set to, which the coil monitors read back """

    def __init__(self, channels=None):
        """ :param channels: ChannelInfo (sequence_viewer.py), for COIL_MONITORS and
            CHANNEL_SCALES; None: every input reads ~0 V """
        self.clock = VirtualClock()
        self.channels = channels
        self._levels = {}      # (device, line) -> volts
        self._rng = np.random.default_rng()

    def task(self):
        """ Stands in for nidaqmx.Task() """
        return SimTask(self)

    def set_level(self, path, volts):
        self._levels[_split(path)] = float(volts)

    def ai_volts(self, path):
        """ A coil monitor (COIL_MONITORS) reads back its setpoint's level, in the monitor's
        volts: V_ai = V_ao * scale_ao / scale_ai (CHANNEL_SCALES). Other inputs read 0 V. """
        info = self.channels
        device, line = _split(path)
        if info is None or (info.ai_device and device != info.ai_device):
            return 0.0
        setpoint = info.monitor_key(line)
        if setpoint == line:
            return 0.0
        written = [(dev, volts) for (dev, ao), volts in list(self._levels.items()) if ao == setpoint]
        # The card the setpoint is scaled on, if several have a line of that name
        written.sort(key=lambda w: info.scale(w[0], setpoint) is None)
        if not written:
            return 0.0
        ao_device, volts = written[0]
        ao_scale, ai_scale = info.scale(ao_device, setpoint), info.monitor_scale(line)
        return volts * (ao_scale[0] / ai_scale[0] if ao_scale and ai_scale else 1.0)

    def noise(self, shape):
        return self._rng.normal(0.0, AI_NOISE_V, shape)


def _sim_device(name):
    """ Stands in for nidaqmx.system.device.Device """
    return SimpleNamespace(name=name, product_type='simulated', reset_device=lambda: None)


def simulated_ni_module(hardware):
    """ A copy of the NI driver module (hardware/ni_daqs/nidaqmx_card.py) whose `nidaqmx`
    makes SimTasks on `hardware`. A copy rather than a patch of nidaqmx, so nothing else in
    the process (DataTaker, other rigs) is affected. """
    spec = importlib.util.spec_from_file_location(nidaqmx_card.__name__ + '_simulated', nidaqmx_card.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.nidaqmx = SimpleNamespace(
        Task=hardware.task, DaqError=nidaqmx.DaqError, errors=nidaqmx.errors, constants=nidaqmx.constants,
        system=SimpleNamespace(device=SimpleNamespace(Device=_sim_device)))
    return module


# -----------------------------
# OPX
# -----------------------------

def stand_in_qualang_tools():
    """ OPX.py imports qualang_tools at once, for unit constants and a waveform helper only.
    Where the package is not installed, stand-ins make the driver importable. """
    if 'qualang_tools' in sys.modules or importlib.util.find_spec('qualang_tools') is not None:
        return

    class _Units:
        def __init__(self, coerce_to_integer=False):
            pass

        def __getattr__(self, name):
            return 1

    for name, attrs in (('qualang_tools', {}), ('qualang_tools.config', {}),
                        ('qualang_tools.config.waveform_tools', {'drag_gaussian_pulse_waveforms': mock.Mock()}),
                        ('qualang_tools.units', {'unit': _Units})):
        sys.modules[name] = types.ModuleType(name)
        vars(sys.modules[name]).update(attrs)


def opx_module():
    """ pylabnet/hardware/quantum_machines/OPX.py """
    stand_in_qualang_tools()
    return importlib.import_module('pylabnet.hardware.quantum_machines.OPX')


def _clock_edges(record):
    """ Edges the clock program of an OPX record plays: the count of the for-loop whose
    body gives clock_rate_hz (None: no static count) """
    nodes = list(record['program'])
    while nodes:
        node = nodes.pop(0)
        if node['op'] == 'for' and node.get('body_ns') and 1e9 / node['body_ns'] == record['clock_rate_hz']:
            return node['count']
        for key in ('body', 'then', 'else'):
            nodes.extend(node.get(key, []))
    return None


class SimJob:
    """ Stands in for a qm job. A clock program (its record has a clock_rate_hz) plays on the
    rig's clock until its loop's edges run out or halt(); any other program is done at once. """

    _ids = itertools.count(1)

    def __init__(self, clock, record):
        self.id = f'simulated-{next(self._ids)}'
        rate = (record or {}).get('clock_rate_hz')
        self.run = clock.start(rate, _clock_edges(record)) if rate else None
        self.result_handles = mock.MagicMock()

    @property
    def status(self):
        if self.run is None:
            return 'completed'
        if self.run.playing():
            return 'running'
        return 'canceled' if self.run.halted else 'completed'

    def get_status(self):
        return self.status

    def is_finished(self):
        return self.status != 'running'

    def halt(self):
        if self.run is not None:
            self.run.stop()
        return True

    def wait_until(self, state, timeout=None):
        deadline = None if timeout is None else time.time() + timeout
        while not self.is_finished():
            if deadline is not None and time.time() > deadline:
                raise TimeoutError(f'Simulated job {self.id} not {state} within {timeout} s')
            time.sleep(WAIT_POLL_S)


def simulated_opx(clock, log=None):
    """ The real OPX Driver with its QuantumMachinesManager mocked: execute() gets a SimJob,
    which plays the program's clock on `clock`. Opening a machine halts the job before, as
    qm closes this driver's previous machine. """
    opx = opx_module()
    qmm = mock.MagicMock()
    with mock.patch.object(opx, 'QuantumMachinesManager', return_value=qmm), \
            mock.patch.object(opx.Driver, '_check_opx1000'):
        driver = opx.Driver('OPX', logger=log)
    jobs = []

    def execute(program, *args, **kwargs):
        for job in jobs:
            job.halt()
        # execute() has just stored the program's record
        jobs[:] = [SimJob(clock, driver.get_sequence_record())]
        return jobs[0]

    qmm.open_qm.return_value.execute.side_effect = execute
    return driver


# -----------------------------
# Cameras
# -----------------------------

class SimCamera:
    """ A free-running camera with the calls of every pylabnet camera driver (see
    network/client_server/camera.py): flat frames with a little noise, one per exposure time
    (at most CAMERA_MAX_FPS). In hardware-trigger mode no trigger ever comes. """

    def __init__(self, name, kind, exposure_us=1000.0, gain=0.0):
        self.name, self.kind, self.mode = name, kind, 'free_run'
        self.pixel_format, dtype, level = CAMERA_FORMATS.get(kind, DEFAULT_CAMERA_FORMAT)
        rng = np.random.default_rng()
        self._frames = [np.clip(np.round(level + rng.normal(0.0, CAMERA_NOISE, CAMERA_SHAPE)), 0,
                                np.iinfo(dtype).max).astype(dtype) for _ in range(CAMERA_FRAMES)]
        self._lock = threading.Lock()
        self._gain = float(gain)
        # Frame k (counted from 1) is done at t_anchor + (k - k_anchor) * period
        self._k_anchor, self._t_anchor, self._last_read = 0, time.time(), 0
        self._set_period(float(exposure_us))

    def _set_period(self, exposure_us):
        now = time.time()
        if hasattr(self, '_period'):
            self._k_anchor, self._t_anchor = self._done(now), now
        self._exposure_us = exposure_us
        self._period = max(exposure_us / 1e6, 1.0 / CAMERA_MAX_FPS)

    def _done(self, t):
        """ Frames done by t """
        return self._k_anchor + int((t - self._t_anchor) / self._period)

    def get_frame_bytes(self, timeout_ms=1000, fresh=True):
        """ Next frame as (bytes, shape, dtype string): with fresh, the first done after this
        call; else the one after the frame returned last """
        if self.mode == 'hardware_trigger':
            time.sleep(timeout_ms / 1000)
            raise TimeoutError(f'No trigger for {self.name} within {timeout_ms:.0f} ms')
        with self._lock:
            wanted = (self._done(time.time()) if fresh else self._last_read) + 1
            ready = self._t_anchor + (wanted - self._k_anchor) * self._period
            self._last_read = wanted
        wait = ready - time.time()
        if wait > timeout_ms / 1000:
            time.sleep(timeout_ms / 1000)
            raise TimeoutError(f'No frame from {self.name} within {timeout_ms:.0f} ms (simulated)')
        time.sleep(max(0.0, wait))
        frame = self._frames[wanted % CAMERA_FRAMES]
        return frame.tobytes(), frame.shape, str(frame.dtype)

    def set_exposure(self, exposure_us):
        with self._lock:
            self._set_period(float(exposure_us))
        return self._exposure_us

    def get_exposure(self):
        return self._exposure_us

    def set_gain(self, gain):
        self._gain = float(gain)
        return self._gain

    def get_gain(self):
        return self._gain

    def set_free_run(self):
        self.mode = 'free_run'

    def set_hardware_trigger(self, line=None, edge='RisingEdge'):
        self.mode = 'hardware_trigger'

    def flush(self):
        return 0

    def get_info(self):
        with self._lock:
            frames, period = self._done(time.time()), self._period
        return {
            'name': f'{self.name} (simulated)', 'kind': self.kind, 'mode': self.mode, 'connected': True,
            'frames': frames, 'fps': 1.0 / period, 'shape': CAMERA_SHAPE, 'pixel_format': self.pixel_format,
            'exposure_us': self._exposure_us,
            # FLIR gain is in dB, the others' in camera units (cameras.describe shows either)
            'gain_db': self._gain if self.kind == 'flir' else None,
            'gain': None if self.kind == 'flir' else self._gain,
            'exposure_settable': True, 'gain_settable': True, 'triggerable': True,
        }


# -----------------------------
# The rig
# -----------------------------

def _rpc_module(server_type):
    """ The module with a server type's Service and Client, looked up as the launcher does:
    network/client_server/<type>.py, else the server's launcher (e.g. nidaqmx) """
    try:
        return importlib.import_module('pylabnet.network.client_server.' + server_type)
    except ImportError:
        return importlib.import_module('pylabnet.launchers.servers.' + server_type)


def _is_camera(server_type):
    try:
        return _rpc_module(server_type).Client is camera.Client
    except Exception:
        return False


class _ServerLog(LogHandler):
    """ Log of the simulated drivers: their warnings and errors reach DataTaker's log, their
    info (e.g. every stack append of the NI driver) does not """

    def debug(self, msg_str):
        return 0

    def info(self, msg_str):
        return 0


class SimRig:
    """ Simulated hardware for the servers of a DataTaker config. `clients` is
    {'<type>_<config>': client}, as DataTaker passes them to scripts. Close it when done. """

    _ports = itertools.count(1)

    def __init__(self, servers, channels=None, log=None):
        """ :param servers: the config's "servers" list ({"type", "config"} each)
        :param channels: ChannelInfo of the config, for the coil monitor readback
        :param log: DataTaker's log, for the simulated drivers' warnings """
        stand_in_qualang_tools()
        unsupported = [client_name(s) for s in servers
                       if s['type'] not in ('nidaqmx', 'OPX') and not _is_camera(s['type'])]
        if unsupported:
            raise SimulationError(f'cannot simulate {", ".join(unsupported)} (only nidaqmx, OPX and camera servers)')
        self.hardware = SimHardware(channels)
        self.clients, self.drivers, self._addresses = {}, {}, []
        self._server_log = _ServerLog(log)
        self._ni = None
        try:
            for server in servers:
                self._add(server)
        except Exception:
            self.close()
            raise

    def _add(self, server):
        name, server_type = client_name(server), server['type']
        module = _rpc_module(server_type)
        driver = self._driver(server_type, server['config'])
        service = module.Service()
        service.assign_module(driver)
        address = (SIM_HOST, next(self._ports))
        InMemoryConnect.SERVERS[address] = service
        self._addresses.append(address)
        self.drivers[name] = driver
        self.clients[name] = in_memory_client(module.Client)(host=address[0], port=address[1])

    def _driver(self, server_type, config):
        if server_type == 'nidaqmx':
            settings = load_device_config('nidaqmx', config, LogHandler())    # None if missing
            if not settings or 'device_id' not in settings:
                raise SimulationError(f'no device_id in configs/devices/nidaqmx/{config}.json: cannot tell which '
                                      f'card nidaqmx_{config} is')
            if self._ni is None:
                self._ni = simulated_ni_module(self.hardware)
            return self._ni.Driver(settings['device_id'], logger=self._server_log)
        if server_type == 'OPX':
            return simulated_opx(self.hardware.clock, self._server_log)
        settings = load_device_config(server_type, config, LogHandler()) or {}
        return SimCamera(settings.get('name', f'{server_type} {config}'), server_type.split('_')[0],
                         exposure_us=settings.get('exposure_us', 1000.0),
                         gain=settings.get('gain_db', settings.get('gain', 0.0)))

    def close(self):
        """ Stops the clock and the NI monitors, closes the clients and takes the servers down.
        Safe to call more than once. """
        self.hardware.clock.stop()
        for client in self.clients.values():
            try:
                client._connection.close()
            except Exception:
                pass
        for driver in self.drivers.values():
            if hasattr(driver, 'stop_monitor'):
                driver.stop_monitor()
        for address in self._addresses:
            InMemoryConnect.SERVERS.pop(address, None)
        self._addresses = []
