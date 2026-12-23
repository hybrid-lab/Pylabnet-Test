"""Pylabnet RPC interface for the OPX1000 driver (hardware/quantum_machines/OPX1000.py).

Served under two device keys, both by this module: "OPX1000" and "OPX" (the
data_taker key OPX_OPX of the atom experiments; network/client_server/OPX.py
re-exports this module).

Several people can use one OPX1000 server at once. Each client connection gets
its own driver session: its own sequence stack, QM, job and results. A job
claims the whole modules (FEM slots) it uses; another session's job on any of
those modules fails with ModuleBusyError until the first job finishes. Jobs
on different modules run side by side. When a client disconnects, its job is
stopped and its modules are freed.

Complex results travel as pickled values, following other Pylabnet wrappers;
QM job/program objects never leave the server.
"""

import pickle
import threading
import time

from pylabnet.hardware.quantum_machines import OPX1000Config as defaults
from pylabnet.network.core.client_base import ClientBase
from pylabnet.network.core.service_base import ServiceBase


class Sessions:
    """Makes one driver per client connection; all share one ModuleLock and one
    SequenceLog (so a sequence viewer sees what another client submitted).

    driver_factory(module_lock=..., owner=..., sequence_log=...) must return a new Driver.
    """

    def __init__(self, driver_factory):
        from pylabnet.hardware.quantum_machines.OPX1000 import ModuleLock, SequenceLog
        self._factory = driver_factory
        self.module_lock = ModuleLock()
        self.sequence_log = SequenceLog()
        self._drivers = set()
        self._lock = threading.Lock()

    def open(self, owner):
        driver = self._factory(module_lock=self.module_lock, owner=owner,
                               sequence_log=self.sequence_log)
        with self._lock:
            self._drivers.add(driver)
        return driver

    def close(self, driver):
        """Stop the session's job and free its modules."""
        with self._lock:
            self._drivers.discard(driver)
        driver.close()

    def close_all(self):
        with self._lock:
            drivers, self._drivers = list(self._drivers), set()
        for driver in drivers:
            try:
                driver.close()
            except Exception:
                pass


def _peer_label(conn):
    """'host:port' of the client, for 'held by' messages."""
    try:
        host, port = conn._config["endpoints"][1][:2]
        return "{}:{}".format(host, port)
    except Exception:
        return "unknown client"


# Arguments that may hold lists; the client pickles them (see _pack) so the server
# never keeps an RPC proxy to a client-side object.
_PICKLED_ARGUMENTS = ("wave_function", "wave_function_i", "wave_function_q",
                      "if_frequency_hz", "amplitude_scale", "duration_ns", "length", "loopback")


def _decode_waveform(kwargs):
    """Unpickle the arguments the client pickled (waveform samples, value lists)."""
    for name in _PICKLED_ARGUMENTS:
        if isinstance(kwargs.get(name), bytes):
            kwargs[name] = pickle.loads(kwargs[name])
    return kwargs


def _pack(value):
    """Pickle a list/tuple (or numpy array) argument for the trip to the server; pass
    anything else, with numpy scalars made plain numbers."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return pickle.dumps([list(v) if isinstance(v, (list, tuple)) else v for v in value])
    return value


class Service(ServiceBase):
    """With `sessions`, rpyc must be given this class (e.g. via classpartial)
    so each connection gets its own Service and driver. Without it, the
    driver comes from assign_module and is shared by whoever connects."""

    def __init__(self, sessions=None, logger=None):
        super().__init__()
        self._sessions = sessions
        self._simulated_job = None
        if logger is not None:
            self.assign_logger(logger=logger)

    def on_connect(self, conn):
        super().on_connect(conn)
        if self._sessions is not None:
            self._module = self._sessions.open(owner=_peer_label(conn))

    def on_disconnect(self, conn):
        try:
            if self._sessions is not None and self._module is not None:
                self._sessions.close(self._module)  # stops its job, frees its modules
                self._module = None
        finally:
            super().on_disconnect(conn)

    def assign_module(self, module):
        super().assign_module(module)
        self._simulated_job = None

    def exposed_get_mw_output_limits(self):
        return pickle.dumps(self._module.get_mw_output_limits())

    def exposed_get_module_usage(self):
        return pickle.dumps(self._module.module_usage())

    def exposed_build_stack(self):
        return self._module.build_stack()

    def exposed_create_new_ao_elem(self, **kwargs):
        return self._module.create_new_ao_elem(**_decode_waveform(kwargs))

    def exposed_set_ao_voltage(self, **kwargs):
        return self._module.set_ao_voltage(**_decode_waveform(kwargs))

    def exposed_delay(self, length, elements=None, loop=None):
        if elements is not None and not isinstance(elements, str):
            elements = tuple(elements)
        length = _decode_waveform({"length": length})["length"]
        return self._module.delay(length=length, elements=elements, loop=loop)

    def exposed_align(self, *elements):
        return self._module.align(*elements)

    def exposed_execute(self, wait=True, timeout=None, simulate=False, duration=4000, **simulation):
        # simulation: loopback (pickled) and loopback_latency_ns, passed on only when given.
        simulation = {k: v for k, v in _decode_waveform(simulation).items() if v is not None}
        job = self._module.execute(
            wait=wait, timeout=timeout, simulate=simulate, duration=duration, **simulation
        )
        self._simulated_job = job if simulate else None
        return pickle.dumps({"job_id": str(job.id), "simulated": bool(simulate)})

    def exposed_create_new_mw_elem(self, **kwargs):
        return self._module.create_new_mw_elem(**_decode_waveform(kwargs))

    def exposed_set_mw_pulse(self, **kwargs):
        return self._module.set_mw_pulse(**_decode_waveform(kwargs))

    def exposed_create_new_mw_readout_elem(self, **kwargs):
        return self._module.create_new_mw_readout_elem(**kwargs)

    def exposed_create_new_mw_iq_pair(self, **kwargs):
        return self._module.create_new_mw_iq_pair(**kwargs)

    def exposed_loop_start(self, count, label=None, average=False):
        return self._module.loop_start(count, label=label, average=average)

    def exposed_loop_end(self):
        return self._module.loop_end()

    def exposed_set_mw_frequency(self, element, **kwargs):
        return self._module.set_mw_frequency(element, **_decode_waveform(kwargs))

    def exposed_play_mw(self, element, **kwargs):
        return self._module.play_mw(element, **_decode_waveform(kwargs))

    def exposed_measure_mw(self, element, label, **kwargs):
        return self._module.measure_mw(element, label, **_decode_waveform(kwargs))

    def exposed_halt(self, job_id=None):
        return self._module.halt(job_id=job_id)

    def exposed_get_job_state(self, job_id):
        return pickle.dumps(self._module.job_state(job_id))

    def exposed_create_new_do_elem(self, **kwargs):
        return self._module.create_new_do_elem(**kwargs)

    def exposed_set_digital_voltage(self, **kwargs):
        return self._module.set_digital_voltage(**kwargs)

    def exposed_for_(self, var_name, start, stop, step=1):
        # The block object stays on the server; the client's `with` drives it over RPC.
        return self._module.for_(var_name, start, stop, step)

    # Pickled, as the NI service does: a plain dict would reach the client as a reference
    # into this server, which breaks once the client's connection is closed.
    def exposed_get_sequence_record(self, since_id=None):
        return pickle.dumps(self._module.get_sequence_record(since_id=since_id))

    def exposed_get_job_status(self):
        return pickle.dumps(self._module.get_job_status())

    def exposed_get_program_text(self):
        return self._module.get_program_text()

    def exposed_pulse_train(self, **kwargs):
        return self._module.pulse_train(**kwargs)

    def exposed_get_ai_voltage(self, **kwargs):
        return self._module.get_ai_voltage(**kwargs)

    def exposed_count_ai_pulses(self, **kwargs):
        return self._module.count_ai_pulses(**kwargs)

    def exposed_capture_ai_pulses(self, **kwargs):
        return self._module.capture_ai_pulses(**kwargs)

    def exposed_get_capture_update(self, label="capture"):
        return pickle.dumps(self._module.get_capture_update(label=label))

    def exposed_get_count_update(self, label="counts"):
        return pickle.dumps(self._module.get_count_update(label=label))

    def exposed_get_results(self, timeout=10):
        return pickle.dumps(self._module.get_results(timeout=timeout))

    def exposed_get_status(self):
        job = self._module.job
        simulated = job is not None and job is self._simulated_job
        status = None
        if job is not None:
            status = job.get_status()
        return pickle.dumps({
            "job_id": None if job is None else str(job.id),
            "simulated": simulated,
            "status": status,
        })

    def exposed_get_config(self):
        """Return a snapshot for inspection; editing it cannot change the driver."""
        return pickle.dumps(self._module.config)

    def exposed_get_simulated_samples(self):
        job = self._module.job
        if job is None or job is not self._simulated_job:
            raise RuntimeError("Run execute(simulate=True) before fetching simulated samples")
        result = {}
        for controller, samples in job.get_simulated_samples().items():
            analog = {
                str(port): values.tolist() if hasattr(values, "tolist") else list(values)
                for port, values in samples.analog.items()
            }
            digital = {
                str(port): values.tolist() if hasattr(values, "tolist") else list(values)
                for port, values in samples.digital.items()
            }
            rates = samples.analog_sampling_rate
            result[str(controller)] = {
                "analog": analog,
                "digital": digital,
                "analog_sampling_rate": {
                    port: float(rates.get(port, 1e9)) for port in analog
                },
            }
        return pickle.dumps(result)

    def exposed_close(self):
        """Release this driver's QM/QMM; keep the Pylabnet server running."""
        self._module.close()
        self._simulated_job = None

    def close_server(self):
        """Release every session's QM before the usual Pylabnet process shutdown."""
        try:
            self.exposed_close()
            if self._sessions is not None:
                self._sessions.close_all()
        finally:
            super().close_server()


class Job(dict):
    """What Client.execute returns: {"job_id": str, "simulated": bool}, plus methods
    that act on that job on the server (it stays there)."""

    def __init__(self, client, info):
        super().__init__(info)
        self._client = client

    def get_status(self):
        """Lower-case job state, e.g. "running" or "done"."""
        return self._client.get_job_state(self["job_id"])["status"]

    def is_finished(self):
        return self._client.get_job_state(self["job_id"])["finished"]

    def halt(self):
        """Stop the job if it still runs; True if it was stopped."""
        return self._client.halt(job_id=self["job_id"])

    def wait_until(self, state="Done", timeout=None, poll_s=0.1):
        """Wait (on this PC) until the job has finished; state is accepted for
        compatibility with QM jobs, any finished state ends the wait."""
        deadline = None if timeout is None else time.time() + timeout
        while not self.is_finished():
            if deadline is not None and time.time() > deadline:
                raise TimeoutError("OPX job {} still running after {} s".format(self["job_id"], timeout))
            time.sleep(poll_s)


class Client(ClientBase):
    """Experiment-facing methods; host/port identify the Pylabnet server.

    Constructor and SSL handling are inherited from ClientBase. Arguments and units
    are the Driver's (hardware/quantum_machines/OPX1000.py): times in ns; LF
    amplitudes in V and LF frequencies in MHz; MW frequencies in Hz and MW
    amplitudes as fractions of full scale.
    """

    def build_stack(self):
        return self._service.exposed_build_stack()

    def create_new_ao_elem(
        self, pulse="const", ao_channel=None, amplitude=defaults.default_amplitude,
        length=defaults.default_length, wave_function=None,
        frequency=defaults.default_frequency, gauss_sd=None, *,
        fem_slot=defaults.default_fem_slot, controller=defaults.default_controller,
    ):
        return self._service.exposed_create_new_ao_elem(
            pulse=pulse, ao_channel=ao_channel, amplitude=amplitude, length=length,
            wave_function=None if wave_function is None else pickle.dumps(list(wave_function)),
            frequency=frequency, gauss_sd=gauss_sd,
            fem_slot=fem_slot, controller=controller,
        )

    def set_ao_voltage(
        self, pulse=None, ao_channel=None, element=None,
        amplitude=defaults.default_amplitude, length=defaults.default_length,
        wave_function=None, frequency=defaults.default_frequency, gauss_sd=None, *,
        fem_slot=defaults.default_fem_slot, controller=defaults.default_controller,
    ):
        return self._service.exposed_set_ao_voltage(
            pulse=pulse, ao_channel=ao_channel, element=element,
            amplitude=amplitude, length=length,
            wave_function=None if wave_function is None else pickle.dumps(list(wave_function)),
            frequency=frequency, gauss_sd=gauss_sd,
            fem_slot=fem_slot, controller=controller,
        )

    def delay(self, length, elements=None, *, loop=None):
        """Wait `length` ns (or a list: one per iteration of loop_start() loop `loop`)."""
        return self._service.exposed_delay(length=_pack(length), elements=elements, loop=loop)

    def align(self, *elements):
        return self._service.exposed_align(*elements)

    def execute(self, wait=True, timeout=None, *, simulate=False, duration=4000,
                loopback=None, loopback_latency_ns=None):
        """Return a Job: {'job_id': str, 'simulated': bool} with get_status(),
        is_finished(), halt() and wait_until(); the job stays on the server.

        A successful submission consumes the stack. For wait=False, poll
        get_status(). timeout is the hardware completion wait in seconds;
        a timeout does not cancel the submitted job. A call longer than the RPC
        timeout (300 s) fails on the client, so long jobs should use wait=False.
        loopback: simulation only, [(output slot, output port, input slot,
        input port), ...] wired together in the simulation.
        """
        simulation = {}
        if loopback is not None:
            simulation["loopback"] = _pack(loopback)
        if loopback_latency_ns is not None:
            simulation["loopback_latency_ns"] = loopback_latency_ns
        return Job(self, pickle.loads(self._service.exposed_execute(
            wait=wait, timeout=timeout, simulate=simulate, duration=duration, **simulation
        )))

    # ---- LF-FEM digital outputs and for_ loops (see the Driver methods of the same names) ----
    def create_new_do_elem(self, do_channel=None, length=defaults.default_length, delay=0, buffer=0,
                           *, fem_slot=defaults.default_fem_slot,
                           controller=defaults.default_controller):
        """Digital-output element whose "ON" pulse is high for `length` ns."""
        return self._service.exposed_create_new_do_elem(
            do_channel=do_channel, length=length, delay=delay, buffer=buffer,
            fem_slot=fem_slot, controller=controller)

    def set_digital_voltage(self, element=None, pulse="ON", do_channel=None, simulate=False,
                            length=defaults.default_length, delay=0, buffer=0, *,
                            fem_slot=defaults.default_fem_slot,
                            controller=defaults.default_controller):
        """Queue one digital pulse (of `element`, or of a new one on do_channel)."""
        return self._service.exposed_set_digital_voltage(
            element=element, pulse=pulse, do_channel=do_channel, simulate=simulate,
            length=length, delay=delay, buffer=buffer, fem_slot=fem_slot, controller=controller)

    def for_(self, var_name, start, stop, step=1):
        """A QUA for-loop, used as `with opx.for_("i", 0, n, 1): ...`."""
        return self._service.exposed_for_(var_name, start, stop, step)

    def get_sequence_record(self, since_id=None):
        """The last program run on hardware by any client of this server (see the Driver)."""
        return pickle.loads(self._service.exposed_get_sequence_record(since_id=since_id))

    def get_job_status(self):
        """{"id", "running", "status"} of the job of get_sequence_record()."""
        return pickle.loads(self._service.exposed_get_job_status())

    def get_job_state(self, job_id):
        """{"status", "finished"} of one of this client's jobs."""
        return pickle.loads(self._service.exposed_get_job_state(job_id))

    # ---- MW-FEM: outputs, readout, loops (see the Driver methods of the same names) ----
    def create_new_mw_elem(self, pulse="const", mw_channel=None, **kwargs):
        """MW output element; keywords as Driver.create_new_mw_elem."""
        kwargs = {k: _pack(v) for k, v in kwargs.items()}
        return self._service.exposed_create_new_mw_elem(pulse=pulse, mw_channel=mw_channel, **kwargs)

    def set_mw_pulse(self, pulse=None, mw_channel=None, element=None, **creation):
        """Queue one MW pulse; keywords as Driver.set_mw_pulse."""
        creation = {k: _pack(v) for k, v in creation.items()}
        return self._service.exposed_set_mw_pulse(pulse=pulse, mw_channel=mw_channel, element=element,
                                                  **creation)

    def create_new_mw_readout_elem(self, mw_channel=None, ai_channel=None, **kwargs):
        """MW readout element (output pulse measured on a MW input); see the Driver."""
        return self._service.exposed_create_new_mw_readout_elem(
            mw_channel=mw_channel, ai_channel=ai_channel, **kwargs)

    def create_new_mw_iq_pair(self, i_channel=None, q_channel=None, **kwargs):
        """Two MW outputs driving an external I/Q mixer, used by name like one MW
        element; keywords as Driver.create_new_mw_iq_pair."""
        return self._service.exposed_create_new_mw_iq_pair(
            i_channel=i_channel, q_channel=q_channel, **kwargs)

    def loop_start(self, count, *, label=None, average=False):
        """Open a loop on the OPX; return its label. Close it with loop_end()."""
        return self._service.exposed_loop_start(count, label=label, average=average)

    def loop_end(self):
        return self._service.exposed_loop_end()

    def set_mw_frequency(self, element, if_frequency_hz, *, loop=None):
        """Queue a new IF (Hz): one value, or a list with one per iteration of `loop`."""
        return self._service.exposed_set_mw_frequency(element, if_frequency_hz=_pack(if_frequency_hz), loop=loop)

    def play_mw(self, element, *, amplitude_scale=1.0, duration_ns=None, loop=None):
        """Queue a MW element's operation, scaled by amplitude_scale and played for duration_ns
        (each a value or a per-iteration list of loop `loop`); see Driver.play_mw."""
        return self._service.exposed_play_mw(element, amplitude_scale=_pack(amplitude_scale),
                                             duration_ns=_pack(duration_ns), loop=loop)

    def measure_mw(self, element, label, *, amplitude_scale=1.0, loop=None, raw=False):
        """Queue a demodulated (or raw, raw=True) MW measurement recorded as `label`."""
        return self._service.exposed_measure_mw(element, label, amplitude_scale=_pack(amplitude_scale),
                                                loop=loop, raw=raw)

    def halt(self, job_id=None):
        """Stop this client's running hardware job (or job job_id) now; True if one was stopped."""
        return self._service.exposed_halt(job_id=job_id)

    def get_program_text(self):
        """The last submitted QUA program as text."""
        return self._service.exposed_get_program_text()

    def pulse_train(
        self, ao_channel, pulse_count, period_ns, amplitude=defaults.default_amplitude,
        length=defaults.default_length, *, fem_slot=defaults.default_fem_slot,
        controller=defaults.default_controller,
    ):
        """Queue a finite constant-pulse train; width/period are ns."""
        return self._service.exposed_pulse_train(
            ao_channel=ao_channel, pulse_count=pulse_count, period_ns=period_ns,
            amplitude=amplitude, length=length, fem_slot=fem_slot, controller=controller,
        )

    def get_ai_voltage(
        self, ai_channel, length=10000, *, fem_slot=defaults.default_fem_slot,
        controller=defaults.default_controller, time_of_flight=28, label="raw_adc",
        gain_db=None,
    ):
        """Queue an input-only raw ADC capture; length is ns (maximum 16000). gain_db: input
        gain, -3..29 dB; use the same one for counting."""
        return self._service.exposed_get_ai_voltage(
            ai_channel=ai_channel, length=length, fem_slot=fem_slot,
            controller=controller, time_of_flight=time_of_flight, label=label,
            gain_db=gain_db,
        )

    def count_ai_pulses(
        self, ai_channel, num_windows, window_ns=1000000, threshold_adc=None,
        polarity="Below", max_tags=1024, *, mode="high_res", min_slope_adc=None,
        gain_db=None, save_times=False, fem_slot=defaults.SNSPD_SLOT, controller=defaults.default_controller,
        time_of_flight=defaults.tagging_time_of_flight_ns, label="counts",
    ):
        """Queue hardware threshold counting (SNSPD slot by default). threshold_adc is
        required, in ADC codes. mode "high_res" counts an SNSPD pulse once; "analog"
        resolves closer pulses but recounts slow tails unless min_slope_adc is set.
        gain_db: input gain, -3..29 dB. save_times=True also returns every photon's arrival
        time (arrival_ps, arrival_window, arrival_run_ps).
        See Driver.count_ai_pulses. Read it while it runs with get_count_update()."""
        return self._service.exposed_count_ai_pulses(
            ai_channel=ai_channel, num_windows=num_windows, window_ns=window_ns,
            threshold_adc=threshold_adc, polarity=polarity, max_tags=max_tags,
            mode=mode, min_slope_adc=min_slope_adc, gain_db=gain_db, save_times=save_times,
            fem_slot=fem_slot, controller=controller, time_of_flight=time_of_flight,
            label=label,
        )

    def capture_ai_pulses(
        self, ai_channel, num_blocks, threshold_adc=None, polarity="Below", *,
        block_ns=16000, bin_ns=4, max_tags=64, min_slope_adc=None, gain_db=None,
        fem_slot=defaults.SNSPD_SLOT,
        controller=defaults.default_controller,
        time_of_flight=defaults.tagging_time_of_flight_ns, label="capture",
    ):
        """Queue back-to-back blocks that send out a waveform only around pulses.

        See Driver.capture_ai_pulses; read results with get_capture_update().
        """
        return self._service.exposed_capture_ai_pulses(
            ai_channel=ai_channel, num_blocks=num_blocks, threshold_adc=threshold_adc,
            polarity=polarity, block_ns=block_ns, bin_ns=bin_ns, max_tags=max_tags,
            min_slope_adc=min_slope_adc, gain_db=gain_db,
            fem_slot=fem_slot, controller=controller, time_of_flight=time_of_flight,
            label=label,
        )

    def get_capture_update(self, label="capture"):
        """Return pulses, gaps and progress since the last call; works while running."""
        return pickle.loads(self._service.exposed_get_capture_update(label=label))

    def get_count_update(self, label="counts"):
        """Counts per window since the last call, plus running totals; works while running."""
        return pickle.loads(self._service.exposed_get_count_update(label=label))

    def get_results(self, timeout=10):
        """The last job's results (MW, ADC and count) as plain dictionaries/lists."""
        return pickle.loads(self._service.exposed_get_results(timeout=timeout))

    def get_status(self):
        """Return job_id, simulated and status; status is None before execution."""
        return pickle.loads(self._service.exposed_get_status())

    def get_config(self):
        """Return an independent copy of the server's current QUA configuration."""
        return pickle.loads(self._service.exposed_get_config())

    def get_simulated_samples(self):
        """Return ordinary dictionaries/lists from the most recent simulation.

        Example: result["con1"]["analog"]["3-1"] is the slot-3/port-1 trace.
        analog_sampling_rate maps each analog port to its rate in Hz.
        """
        return pickle.loads(self._service.exposed_get_simulated_samples())

    def get_mw_output_limits(self):
        """The server's MW safety allowlist, {(slot, port): {"min_frequency_hz",
        "max_frequency_hz", "max_power_dbm"}}; set in OPX1000Config.py on the server."""
        return pickle.loads(self._service.exposed_get_mw_output_limits())

    def get_module_usage(self):
        """Return {(controller, slot): {"owner": "host:port", "since": epoch s}}
        for every module currently held by any session on this server."""
        return pickle.loads(self._service.exposed_get_module_usage())

    def close(self):
        """Stop this client's job and free its modules; stay connected.

        Other clients' jobs are not affected. close_server() stops the whole
        server and every client's jobs.
        """
        return self._service.exposed_close()
