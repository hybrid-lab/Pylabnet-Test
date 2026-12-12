# -*- coding: utf-8 -*-
"""
NI DAQmx Driver with OPX-style stack infrastructure, extended for NI "Task" parallelism.

Key ideas:
- NI can run multiple tasks in parallel (e.g., AO and DO simultaneously), but each *subsystem*
  (AO/AI/DO/DI) should be managed by its own Task.
- This driver provides separate command stacks stored in a dict with keys:
    "ao", "ai", "do", "di"
- You can fill stacks (build_stack mode), then call execute() to:
    1) Compile each stack into a single DAQmx Task per subsystem
    2) Configure timing (sample clock) and optional digital start trigger per subsystem
    3) Start tasks in a safe order (inputs first, then outputs) and collect readbacks
    4) Return a dict of results for AI/DI operations (and optional debug metadata)

NEW (for simultaneous multi-device execution):
- Added arm() and finalize() so you can:
    arm(dev1); arm(dev2); start OPX; finalize(dev1); finalize(dev2)
  This prevents execute() from blocking/closing tasks before other devices are armed.

Backwards compatibility:
- execute() is still available; it now uses arm()+finalize() internally.
"""

import collections
import hashlib
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Union
import re

import nidaqmx
from nidaqmx.constants import AcquisitionType, Edge, RegenerationMode
import numpy as np

# Compatibility for older numpy code
if not hasattr(np, "bool"):
    np.bool = np.bool_

from pylabnet.utils.logging.logger import LogHandler
from pylabnet.utils.decorators.dummy_wrapper import dummy_wrap


# -----------------------------
# Internal operation descriptors
# -----------------------------

@dataclass
class _TriggerCfg:
    trig_line: str = "PFI0"          # e.g. "PFI0", "PXI_Trig0"
    edge: Edge = Edge.RISING        # nidaqmx.constants.Edge


@dataclass
class _ArmedHandle:
    """
    Returned by Driver.arm(). Holds open DAQmx Task objects that must be finalized/closed.
    """
    tasks: Dict[str, nidaqmx.Task]
    compiled: Dict[str, Dict[str, Any]]
    meta: Dict[str, Any]
    # True when arm() paused the AI monitor for this handle's "ai" task;
    # finalize() restarts it once that task is closed.
    monitor_paused: bool = False


# -----------------------------
# Driver
# -----------------------------

class Driver:
    """
    Driver for NI DAQmx card. Supports:
    - Analog Output (AO)
    - Analog Input (AI)
    - Digital Output (DO)
    - Digital Input (DI)
    - Optional per-subsystem digital start trigger

    NEW:
    - arm(): compile + create tasks + configure + write buffers + start (arm) tasks, but DO NOT wait/close.
    - finalize(handle): wait/read/close tasks from an arm() call.

    Stack usage example:

        dev = Driver("Dev1")
        dev.build_stack()
        dev.set_ao_voltage("ao0", [0, 1, 0], sample_rate=10000)
        dev.set_trigger(target="ao", trig_line="PFI0", edge=Edge.RISING)
        out = dev.execute()
    """

    STACK_KEYS = ("ao", "ai", "do", "di")

    # -- Default clock routing -------------------------------------------------
    # One card is the "clock master": it produces the sample clock and exports it
    # onto the chassis backplane; every other card consumes that backplane line,
    # which is what keeps cards sample-locked to each other.
    #
    # Out of the box the master is NI card 1 (PXI1Slot2), which does not
    # generate the clock itself but receives it from the OPX on its own PFI0 and
    # re-exports it as PXI_Trig7. Changing these three values (see set_clock)
    # moves that role to another card and/or drops the external source, without
    # affecting any script that leaves them alone.
    DEFAULT_CLOCK_MASTER_DEV = "PXI1Slot2"
    DEFAULT_CLOCK_SOURCE = "/PXI1Slot2/PFI0"
    DEFAULT_CLOCK_EXPORT_LINE = "PXI_Trig7"

    # Static writes kept for the sequence viewer (get_events).
    EVENT_HISTORY = 10000
    # How long start_monitor() waits for the first mean, beyond one read.
    MONITOR_FIRST_DATA_S = 0.2

    def __init__(self, device_name: str, logger=None, dummy: bool = False):
        self.dev = device_name
        self.log = LogHandler(logger=logger)
        self.dummy = dummy

        # Defaults used inside _compile_stacks and _cfg_timing_if_needed
        self.clock_master_dev = self.DEFAULT_CLOCK_MASTER_DEV
        self.default_clock_source = self.DEFAULT_CLOCK_SOURCE
        self.clock_export_line = self.DEFAULT_CLOCK_EXPORT_LINE
        # NOTE: APFI0 is not a digital trigger terminal. Kept for compatibility with your existing file,
        # but NOT used by _cfg_trigger_if_needed (which uses set_trigger()).
        self.default_start_trigger = "/PXI1Slot2/APFI0"
        self.not_OPX_clock = False

        # Try to get info of DAQ device to verify connection
        try:
            ni_daq_device = nidaqmx.system.device.Device(name=device_name)
            self.log.info(
                "Successfully connected to NI DAQ '{device_name}' (type: {product_type})\n"
                "".format(
                    device_name=ni_daq_device.name,
                    product_type=ni_daq_device.product_type
                )
            )
        except (nidaqmx.DaqError, OSError):
            try:
                ni_daqs_names = nidaqmx.system._collections.device_collection.\
                    DeviceCollection().device_names
                self.log.error(
                    "NI DAQ card {} not found. \n"
                    "There are {} NI DAQs available: \n "
                    "    {}"
                    "".format(
                        device_name,
                        len(ni_daqs_names),
                        ni_daqs_names
                    )
                )
            except Exception:
                self.log.error("No NI modules found")
            if self.dummy:
                self.log.info("Entering dummy mode instead")

        # Timed counters (unchanged)
        self.counters: Dict[str, TimedCounter] = {}

        # Stack mode control
        self.adding_to_stack: bool = False
        self.stacks: Dict[str, List[list]] = {k: [] for k in self.STACK_KEYS}

        # Optional trigger config per subsystem
        self._triggers: Dict[str, Optional[_TriggerCfg]] = {k: None for k in self.STACK_KEYS}

        # Auto-labeling for read ops
        self._result_counter: int = 0

        # Sequence viewer state. The server answers every request on its own
        # thread, so the viewer polls this while the experiment arms and
        # finalizes; everything below is guarded by _view_lock.
        self._view_lock = threading.Lock()
        self._record: Optional[Dict[str, Any]] = None
        # The most recently armed timed output: {"handle", "key", "id",
        # "n_samples", "regeneration"}; None once finalize() closes it.
        self._output: Optional[Dict[str, Any]] = None
        self._events = collections.deque(maxlen=self.EVENT_HISTORY)
        self._next_seq: int = 0
        self._continuous_counters = set()
        self._monitor: Optional[_AiMonitor] = None
        # Starting, stopping and pausing the monitor wait on its reader thread,
        # which needs _view_lock to store data, so they are serialized by a
        # lock of their own instead.
        self._monitor_ctl = threading.Lock()
        self._monitor_pauses: int = 0

    # ---------------------------------------------------------------------
    # Stack control
    # ---------------------------------------------------------------------
    def not_use_OPX_clock(self):
        """Time this card off its own on-board clock, ignoring the backplane.

        Cards configured this way are NOT synchronised with each other -- each
        free-runs on its own oscillator. Use set_clock() instead when several
        cards have to stay sample-locked.
        """
        self.not_OPX_clock = True

    def set_clock(
        self,
        master_dev: Optional[str] = None,
        source: Optional[str] = None,
        export_line: Optional[str] = None,
    ) -> None:
        """Choose which card produces the sample clock and where it comes from.

        Only the arguments you pass are changed; the rest keep whatever they
        were, so the class defaults (NI card 1 taking the OPX clock on PFI0 and
        re-exporting it as PXI_Trig7) survive untouched for every script that
        never calls this.

        Call it on EVERY card taking part, with the same master_dev and
        export_line, before build_stack()/arm(). A card whose own name equals
        master_dev becomes the master and exports its sample clock; every other
        card consumes that backplane line.

        Example -- make NI card 2 the master, running off its own on-board
        clock, with card 3 slaved to it:

            card2.set_clock(master_dev="PXI1Slot4", source="internal")
            card3.set_clock(master_dev="PXI1Slot4")

        :param master_dev: (str) device name of the clock master, e.g.
            "PXI1Slot4". Compared against this driver's own device name.
        :param source: (str) terminal the MASTER derives its clock from, e.g.
            "/PXI1Slot2/PFI0" for the OPX clock. Pass "internal" (or an empty
            string) to have the master use its own on-board timebase instead.
            Ignored by cards that are not the master.
        :param export_line: (str) backplane line the master exports onto and the
            slaves read from, e.g. "PXI_Trig7".
        """
        if master_dev is not None:
            self.clock_master_dev = str(master_dev)
        if source is not None:
            s = str(source).strip()
            self.default_clock_source = None if s.lower() in ("", "internal", "onboard") else s
        if export_line is not None:
            self.clock_export_line = str(export_line)

        # set_clock() and not_use_OPX_clock() express opposite intents, so the
        # newer call wins rather than silently losing to a stale flag.
        self.not_OPX_clock = False

        role = "master" if self.dev == self.clock_master_dev else "slave"
        self.log.info(
            f"[NI] {self.dev} clock: {role}, master={self.clock_master_dev}, "
            f"source={self.default_clock_source or 'on-board'}, "
            f"line={self.clock_export_line}"
        )

    def reset_clock(self) -> None:
        """Restore the default clock routing (OPX -> card 1 -> PXI_Trig7).

        Driver instances live for the whole server session, so a set_clock() or
        not_use_OPX_clock() from one script would otherwise still be in effect
        for the next one. Call this to hand the card back in its stock state.
        """
        self.clock_master_dev = self.DEFAULT_CLOCK_MASTER_DEV
        self.default_clock_source = self.DEFAULT_CLOCK_SOURCE
        self.clock_export_line = self.DEFAULT_CLOCK_EXPORT_LINE
        self.not_OPX_clock = False
        self.log.info(f"[NI] {self.dev} clock routing reset to defaults")

    def build_stack(self) -> None:
        """Enable stack mode and clear existing stacks + triggers."""
        self.adding_to_stack = True
        self.stacks = {k: [] for k in self.STACK_KEYS}
        self._triggers = {k: None for k in self.STACK_KEYS}
        self._result_counter = 0

    def clear_stack(self) -> None:
        """Clear stacks (does not change stack mode on/off)."""
        self.stacks = {k: [] for k in self.STACK_KEYS}
        self._triggers = {k: None for k in self.STACK_KEYS}
        self._result_counter = 0

    def _append(self, stack_key: str, op: list) -> None:
        """Append an operation to the correct subsystem stack."""
        if stack_key not in self.stacks:
            raise ValueError(f"Unknown stack key {stack_key!r}. Must be one of {self.STACK_KEYS}.")
        self.stacks[stack_key].append(op)
        self.log.info(f"[NI] stack[{stack_key}] append: {op}")

    # ---------------------------------------------------------------------
    # Trigger API
    # ---------------------------------------------------------------------

    def set_trigger(self, target: str, trig_line: str = "PFI0", edge: Edge = Edge.RISING) -> None:
        """
        Define a digital edge start trigger for a given subsystem task.

        :param target: one of "ao", "ai", "do", "di"
        :param trig_line: e.g. "PFI0", "PXI_Trig0"
        :param edge: nidaqmx.constants.Edge.RISING / FALLING
        """
        if target not in self._triggers:
            raise ValueError(f"target must be one of {self.STACK_KEYS}, got {target!r}")
        cfg = _TriggerCfg(trig_line=trig_line, edge=edge)

        if self.adding_to_stack:
            # Record as metadata op so "stack replay" captures intent
            self._append(target, ["trigger", trig_line, edge])

        # Always set effective trigger config
        self._triggers[target] = cfg

    # ---------------------------------------------------------------------
    # AO / DO / AI / DI public methods (stack or immediate)
    # ---------------------------------------------------------------------

    @dummy_wrap
    def set_ao_voltage(
        self,
        ao_channel: str,
        voltages: Union[float, int, Sequence[float]],
        *,
        sample_rate: Optional[float] = None,
        max_range: float = 10.0,
    ) -> None:
        """
        Queue or immediately output analog voltage(s).
        """
        if self.adding_to_stack:
            self._append("ao", ["ao_write", ao_channel, _to_1d_array(voltages), sample_rate, max_range])
            return
        self._ao_write_now(ao_channel, voltages, sample_rate=sample_rate, max_range=max_range)

    @staticmethod
    def _map_do_channel(do_channel):
        """Allow user-friendly "dioX" naming: DIO n -> port{n//8}/line{n%8}."""
        if isinstance(do_channel, str):
            m = re.fullmatch(r"dio(\d+)", do_channel.strip().lower())
            if m:
                dio = int(m.group(1))
                return f"port{dio // 8}/line{dio % 8}"
        return do_channel

    @staticmethod
    def _unmap_do_channel(do_channel):
        """Inverse of _map_do_channel: port{p}/line{l} -> "dio{8p + l}", the name
        the sequence viewer and channels.py use. Anything else is returned as is."""
        m = re.fullmatch(r"port(\d+)/line(\d+)", str(do_channel).strip().lower())
        if m:
            return f"dio{8 * int(m.group(1)) + int(m.group(2))}"
        return do_channel

    def write_static(
        self,
        ao: Optional[Dict[str, float]] = None,
        do: Optional[Dict[str, Union[bool, int]]] = None,
    ) -> None:
        """Drive channels to fixed levels right now, bypassing any stack.

        This is how you park the hardware when a sequence ends. Closing a
        buffered task does NOT return its channels to a defined level -- the
        outputs simply hold whatever sample was last generated, and for a
        regenerating task that is an arbitrary point in the cycle. Stopping a
        MOT sequence can therefore leave the coils at full current or a VCO at
        its imaging detuning, differently every time.

        Call it only AFTER finalize() has closed the buffered tasks: until then
        those tasks still own the lines and these writes are refused.

        :param ao: {"ao3": 0.0, ...} analog channels and their idle voltages
        :param do: {"dio2": 1, ...} digital lines and their idle levels
        """
        # Forced, not assumed: if the caller reached here from a failure after
        # build_stack() but before arm(), stack mode is still on and these
        # writes would be silently queued into a stack nobody will ever arm.
        self.adding_to_stack = False
        self.clear_stack()

        for ch, v in (ao or {}).items():
            self._ao_write_now(ch, float(v), sample_rate=None, max_range=10.0)
        for ch, v in (do or {}).items():
            self._do_write_now(self._map_do_channel(ch), bool(v), sample_rate=None)

        self.log.info(f"[NI] {self.dev} parked: ao={ao or {}}, do={do or {}}")

    def set_do_voltage(
        self,
        do_channel: str,
        value: Union[bool, int, Sequence[Union[bool, int]]],
        *,
        sample_rate: Optional[float] = None,
    ) -> None:
        """
        Queue or immediately output digital value(s).
        """
        do_channel = self._map_do_channel(do_channel)

        if self.adding_to_stack:
            self._append("do", ["do_write", do_channel, _to_bool_array(value), sample_rate])
            return

        self._do_write_now(do_channel, value, sample_rate=sample_rate)

    def get_ai_voltage(
        self,
        ai_channel: str,
        *,
        num_samples: int = 1,
        max_range: float = 10.0,
        sample_rate: float = 100000.0,
        variable_name: Optional[str] = None,
    ) -> Union[List[float], str]:
        """
        Queue or immediately measure analog input.
        """
        if self.adding_to_stack:
            if variable_name is None:
                self._result_counter += 1
                variable_name = f"ai_{self._result_counter}"
            self._append("ai", ["ai_read", variable_name, ai_channel, int(num_samples), float(max_range), float(sample_rate)])
            return variable_name

        return self._ai_read_now(ai_channel, num_samples=num_samples, max_range=max_range, sample_rate=sample_rate)

    def get_di_state(
        self,
        port: str,
        di_channel: str,
        *,
        num_samples: int = 1,
        sample_rate: float = 100000.0,
        variable_name: Optional[str] = None,
    ) -> Union[bool, List[bool], str]:
        """
        Queue or immediately measure digital input line(s).
        """
        if self.adding_to_stack:
            if variable_name is None:
                self._result_counter += 1
                variable_name = f"di_{self._result_counter}"
            self._append("di", ["di_read", variable_name, port, di_channel, int(num_samples), float(sample_rate)])
            return variable_name

        return self._di_read_now(port, di_channel, num_samples=num_samples, sample_rate=sample_rate)

    # ---------------------------------------------------------------------
    # NEW: Build tasks helper + arm/finalize API
    # ---------------------------------------------------------------------

    def _build_tasks_from_compiled(
        self,
        compiled: Dict[str, Dict[str, Any]],
        regeneration: bool = False,
    ):
        """
        Create DAQmx tasks for each non-empty subsystem stack, add channels,
        configure timing + trigger, and write output buffers (AO/DO) with auto_start=False.
        Does NOT start tasks and does NOT close tasks.
        """
        tasks: Dict[str, nidaqmx.Task] = {}
        meta: Dict[str, Any] = {"compiled": {}}

        try:
            self._populate_tasks(compiled, tasks, meta, regeneration)
        except Exception:
            # Every task created before the failure still holds its channel
            # reservations, and those outlive the exception. Leave them open and
            # the NEXT arm() dies with -200597 ("lines currently in use by
            # another output operation") on the same lines, leaks another task,
            # and the card stays wedged until its server is restarted.
            _close_tasks(tasks.values())
            raise

        return tasks, meta

    def _populate_tasks(self, compiled, tasks, meta, regeneration):
        """Create and configure one task per non-empty stack, into `tasks`."""
        for key in self.STACK_KEYS:
            info = compiled[key]
            if not info["ops"]:
                continue

            task = nidaqmx.Task()
            tasks[key] = task

            if key == "ao":
                for ch in info["channels"]:
                    task.ao_channels.add_ao_voltage_chan(self._gen_ch_path(ch))
                self._cfg_timing_if_needed(task, info, key=key, regeneration=regeneration)
                _cfg_trigger_if_needed(task, info)
                if regeneration:
                    task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION
                if info["write_buffer"] is not None:
                    task.write(info["write_buffer"], auto_start=False)

            elif key == "do":
                for ch in info["channels"]:
                    task.do_channels.add_do_chan(
                        self._gen_ch_path(ch),
                        line_grouping=nidaqmx.constants.LineGrouping.CHAN_PER_LINE,
                    )
                self._cfg_timing_if_needed(task, info, key=key, regeneration=regeneration)
                _cfg_trigger_if_needed(task, info)
                if regeneration:
                    task.out_stream.regen_mode = RegenerationMode.ALLOW_REGENERATION
                if info["write_buffer"] is not None:
                    task.write(info["write_buffer"], auto_start=False)

            elif key == "ai":
                for ch in info["channels"]:
                    ai = task.ai_channels.add_ai_voltage_chan(self._gen_ch_path(ch))
                    ai.ai_rng_high = float(info["max_range"])
                    ai.ai_rng_low = -float(info["max_range"])
                self._cfg_timing_if_needed(task, info, key=key, regeneration=regeneration)
                _cfg_trigger_if_needed(task, info)

            elif key == "di":
                for ch in info["channels"]:
                    task.di_channels.add_di_chan(
                        self._gen_ch_path(ch),
                        line_grouping=nidaqmx.constants.LineGrouping.CHAN_PER_LINE,
                    )
                self._cfg_timing_if_needed(task, info, key=key, regeneration=regeneration)
                _cfg_trigger_if_needed(task, info)

            meta["compiled"][key] = {
                "channels": info["channels"],
                "total_samples": info["total_samples"],
                "sample_rate": info["sample_rate"],
                "trigger": info["trigger_source"],
                "clock_source": info.get("clock_source", None),
            }

    def reset_device(self) -> None:
        """Abort everything on this card and return it to a known-good state.

        The recovery path when a task has been leaked -- by a crash between
        arm() and finalize(), or by an older build that did not clean up a
        half-built arm. DAQmx will not hand out lines that another task still
        holds, and nothing short of closing that task or resetting the device
        releases them, so without this the only cure is restarting the server.

        Invalidates EVERY task on the card, including any this driver still
        thinks is armed, so treat outstanding handles as dead afterwards.
        """
        # The monitor's AI task dies with the reset like every other, so it is
        # stopped first and started again afterwards.
        self._pause_monitor()
        try:
            with self._view_lock:
                self._output = None
                self._continuous_counters.clear()
            nidaqmx.system.device.Device(name=self.dev).reset_device()
        finally:
            self._resume_monitor()
        self.log.info(f"[NI] {self.dev} reset; all tasks on it are now invalid")

    def arm(self, regeneration: bool = False, record: bool = True) -> _ArmedHandle:
        """
        Compile stacks -> create tasks -> configure -> write buffers -> START tasks (arm them).
        Does NOT wait for completion and does NOT close tasks.

        :param record: publish what was armed to the sequence viewer (record,
            position, events). arm_clock() turns it off: its dummy task is not
            an output anyone uses.
        """
        self.adding_to_stack = False

        compiled = self._compile_stacks(self.stacks, self._triggers, dev=self.dev, log=self.log)

        if not any(compiled[k]["ops"] for k in self.STACK_KEYS):
            self.clear_stack()
            return _ArmedHandle(tasks={}, compiled=compiled, meta={"compiled": {}})

        # The card has one AI timing engine, so an "ai" stack cannot run
        # beside the monitor.
        monitor_paused = bool(compiled["ai"]["channels"]) and self._pause_monitor()
        try:
            tasks, meta = self._build_tasks_from_compiled(compiled, regeneration=regeneration)
            start_order = [k for k in ("ai", "di", "ao", "do") if k in tasks]
            try:
                for k in start_order:
                    tasks[k].start()
            except Exception:
                # Same reasoning as _build_tasks_from_compiled: a task that failed
                # to start still owns its lines, and so do the ones already started.
                _close_tasks(tasks.values())
                raise
        except Exception:
            if monitor_paused:
                self._resume_monitor()
            raise
        armed_at = time.time()

        handle = _ArmedHandle(tasks=tasks, compiled=compiled, meta=meta,
                              monitor_paused=monitor_paused)
        if record:
            try:
                self._publish_armed(handle, regeneration, armed_at)
            except Exception as exc:
                # The viewer is a bystander: a run must never fail because it
                # could not be shown.
                self.log.warn(f"[NI] {self.dev} sequence record failed: {exc!r}")
        return handle

    def finalize(
        self,
        handle: _ArmedHandle,
        *,
        timeout: float = 30.0,
        close: bool = True,
        force_finish: bool = False,
    ) -> Dict[str, Any]:
        """
        Wait for tasks to complete, read AI/DI, then stop/close tasks (default).
        Returns outputs + _meta.
        """
        tasks = handle.tasks
        compiled = handle.compiled
        outputs: Dict[str, Any] = {}

        try:
            # Read inputs (blocks until total_samples are available)
            if "ai" in tasks:
                info = compiled["ai"]
                raw = tasks["ai"].read(number_of_samples_per_channel=info["total_samples"])
                outputs.update(_split_ai_results(raw, info))

            if "di" in tasks:
                info = compiled["di"]
                raw = tasks["di"].read(number_of_samples_per_channel=info["total_samples"])
                outputs.update(_split_di_results(raw, info))

            # Wait for finite outputs unless caller explicitly wants to end
            # regenerative / continuous tasks by force at finalize time.
            if not force_finish:
                for k in ("ao", "do"):
                    if k in tasks:
                        tasks[k].wait_until_done(timeout=timeout)

        finally:
            if close:
                # Forget it first, so a position poll never reads a closed task.
                self._forget_output(handle)
                _close_tasks(tasks.values())
                self.clear_stack()
                if handle.monitor_paused:
                    handle.monitor_paused = False
                    self._resume_monitor()

        outputs["_meta"] = handle.meta
        return outputs

    # ---------------------------------------------------------------------
    # Execute: compile stacks -> tasks -> run -> return results
    # (kept for backwards compatibility; now implemented via arm()+finalize())
    # ---------------------------------------------------------------------

    def execute(self) -> Dict[str, Any]:
        """
        Backwards-compatible synchronous execution:
          arm() -> finalize()
        """
        h = self.arm()
        if not h.tasks:
            return {}
        return self.finalize(h, timeout=10.0, close=True)

    # ---------------------------------------------------------------------
    # Immediate-mode helpers (single task each call)
    # ---------------------------------------------------------------------

    def _ao_write_now(
        self,
        ao_channel: str,
        voltages: Union[float, int, Sequence[float]],
        *,
        sample_rate: Optional[float],
        max_range: float,
    ) -> None:
        channel = self._gen_ch_path(ao_channel)
        buf = _to_1d_array(voltages)
        with nidaqmx.Task() as task:
            task.ao_channels.add_ao_voltage_chan(channel)
            if len(buf) > 1:
                if sample_rate is None:
                    raise ValueError("sample_rate is required for multi-sample AO waveforms.")
                task.timing.cfg_samp_clk_timing(
                    rate=float(sample_rate),
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=int(len(buf)),
                )
                task.write(buf.tolist(), auto_start=True)
            else:
                task.write(float(buf[0]), auto_start=True)
                self._record_event(ao_channel, buf[0])

    def _do_write_now(
        self,
        do_channel: str,
        value: Union[bool, int, Sequence[Union[bool, int]]],
        *,
        sample_rate: Optional[float],
    ) -> None:
        channel = self._gen_ch_path(do_channel)
        buf = _to_bool_array(value)
        with nidaqmx.Task() as task:
            task.do_channels.add_do_chan(
                channel,
                line_grouping=nidaqmx.constants.LineGrouping.CHAN_PER_LINE,
            )
            if len(buf) > 1:
                if sample_rate is None:
                    raise ValueError("sample_rate is required for multi-sample DO waveforms.")
                task.timing.cfg_samp_clk_timing(
                    rate=float(sample_rate),
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=int(len(buf)),
                )
                task.write(buf.tolist(), auto_start=True)
            else:
                task.write(bool(buf[0]), auto_start=True)
                self._record_event(self._unmap_do_channel(do_channel), buf[0])

    def _ai_read_now(
        self,
        ai_channel: str,
        *,
        num_samples: int,
        max_range: float,
        sample_rate: float,
    ) -> List[float]:
        channel = self._gen_ch_path(ai_channel)
        # The card has one AI timing engine; the monitor must give it up.
        self._pause_monitor()
        try:
            with nidaqmx.Task() as task:
                task.ai_channels.add_ai_voltage_chan(channel)
                task.ai_channels[0].ai_rng_high = float(max_range)
                task.ai_channels[0].ai_rng_low = -float(max_range)
                if num_samples > 1:
                    task.timing.cfg_samp_clk_timing(
                        rate=float(sample_rate),
                        sample_mode=AcquisitionType.FINITE,
                        samps_per_chan=int(num_samples),
                    )
                return task.read(number_of_samples_per_channel=int(num_samples))
        finally:
            self._resume_monitor()

    def _di_read_now(
        self,
        port: str,
        di_channel: str,
        *,
        num_samples: int,
        sample_rate: float,
    ) -> Union[bool, List[bool]]:
        channel = self._gen_di_ch_path(port, di_channel)
        with nidaqmx.Task() as task:
            task.di_channels.add_di_chan(
                channel,
                line_grouping=nidaqmx.constants.LineGrouping.CHAN_PER_LINE,
            )
            if num_samples > 1:
                task.timing.cfg_samp_clk_timing(
                    rate=float(sample_rate),
                    sample_mode=AcquisitionType.FINITE,
                    samps_per_chan=int(num_samples),
                )
                data = task.read(number_of_samples_per_channel=int(num_samples))
                return [bool(x) for x in data]
            return bool(task.read(number_of_samples_per_channel=1))

    # ---------------------------------------------------------------------
    # Channel path helpers
    # ---------------------------------------------------------------------

    def _gen_ch_path(self, channel: str) -> str:
        """Build DAQmx channel path string. Example: 'Dev1/ao0' or 'Dev1/port0/line0'."""
        return f"{self.dev}/{channel}"

    def _gen_di_ch_path(self, port: str, di_channel: str) -> str:
        """Build DI channel path string. Example: 'Dev1/port0/line0'."""
        return f"{self.dev}/{port}/{di_channel}"

    # ---------------------------------------------------------------------
    # TimedCounter API (unchanged)
    # ---------------------------------------------------------------------

    def create_timed_counter(self, counter_channel, physical_channel, duration=0.1, name=None):
        if name is None:
            name = f"counter_{len(self.counters)}"

        ctr_path = self._gen_ch_path(counter_channel) if "/" not in counter_channel else counter_channel
        phys = physical_channel
        if not phys.startswith("/"):
            if "/" in phys:
                phys = "/" + phys
            else:
                phys = f"/{self.dev}/{phys}"

        self.counters[name] = TimedCounter(
            logger=self.log,
            counter_channel=ctr_path,
            physical_channel=phys,
        )
        self.counters[name].set_parameters(duration)
        return name

    def start_timed_counter(self, name): self.counters[name].start()

    def stop_timed_counter(self, name):
        self._forget_continuous_counter(name)
        self.counters[name].terminate_counting()

    def close_timed_counter(self, name):
        self._forget_continuous_counter(name)
        self.counters[name].close()

    def get_count(self, name): return int(self.counters[name].count)

    # Free-running use of the same counters: count from start until closed, read at any time
    def start_counting(self, name):
        self.counters[name].start_continuous()
        with self._view_lock:
            self._continuous_counters.add(name)

    def read_count(self, name): return int(self.counters[name].read())

    def _forget_continuous_counter(self, name):
        # Under the lock, so get_output_position() never reads a stopped or
        # closed counter.
        with self._view_lock:
            self._continuous_counters.discard(name)

    # ---------------------------------------------------------------------
    # Sequence viewer: what was armed, where it is, static writes, AI monitor
    # ---------------------------------------------------------------------

    def _publish_armed(self, handle: _ArmedHandle, regeneration: bool, armed_at: float) -> None:
        """Publish freshly started output tasks to the viewer.

        Timed outputs become the pattern record and the position to follow.
        A one-sample output is not timed at all (its value goes out when the
        task starts), so it is reported like the static write it is.
        """
        timed = []
        for key in ("ao", "do"):
            info = handle.compiled[key]
            if key not in handle.tasks or info["write_buffer"] is None:
                continue
            if info["total_samples"] > 1:
                timed.append(key)
            else:
                for name, row in _named_output_rows(info, key).items():
                    self._record_event(name, row[0])
        if not timed:
            return

        # Position follows the AO task if any, else the DO task.
        key = timed[0]
        info = handle.compiled[key]
        n_samples = int(info["total_samples"])
        sample_rate = float(info["sample_rate"])
        output = {"handle": handle, "key": key, "id": None,
                  "n_samples": n_samples, "regeneration": bool(regeneration)}
        with self._view_lock:
            self._output = output

        channels = {}
        for k in timed:
            other = handle.compiled[k]
            if int(other["total_samples"]) != n_samples or float(other["sample_rate"]) != sample_rate:
                # One record has one time base; a stack on another one cannot
                # be drawn on it honestly.
                self.log.warn(f"[NI] {self.dev} {k} runs on its own time base; "
                              f"left out of the sequence record")
                continue
            for name, row in _named_output_rows(other, k).items():
                channels[name] = _change_points(row)

        digest = hashlib.sha1(repr((self.dev, sample_rate, n_samples)).encode())
        for name in sorted(channels):
            digest.update(name.encode())
            digest.update(channels[name]["index"].tobytes())
            digest.update(channels[name]["value"].tobytes())
        record = {
            "id": digest.hexdigest()[:12],
            "source": "ni",
            "device": self.dev,
            "armed_at": armed_at,
            "sample_rate": sample_rate,
            "n_samples": n_samples,
            "regeneration": bool(regeneration),
            "clock_source": self._sample_clock_source(info),
            "channels": channels,
        }
        with self._view_lock:
            self._record = record
            output["id"] = record["id"]

    def _forget_output(self, handle: _ArmedHandle) -> None:
        with self._view_lock:
            if self._output is not None and self._output["handle"] is handle:
                self._output = None

    def _record_event(self, channel: str, value) -> None:
        """Log a single-value write that has just succeeded."""
        with self._view_lock:
            self._events.append({"seq": self._next_seq, "t_pc": time.time(),
                                 "device": self.dev, "channel": str(channel),
                                 "value": float(value)})
            self._next_seq += 1

    def get_sequence_record(self, since_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The latest pattern record, or None if there is none or its id is since_id."""
        with self._view_lock:
            record = self._record
        if record is None or record["id"] == since_id:
            return None
        return record

    def get_output_position(self) -> Dict[str, Any]:
        """Samples generated by the armed output, and the continuous counts."""
        # Held across the reads: finalize() and close_timed_counter() take the
        # lock before closing, so nothing read here is closed underneath us.
        with self._view_lock:
            pattern = None
            if self._output is not None:
                out = self._output
                task = out["handle"].tasks[out["key"]]
                try:
                    generated = int(task.out_stream.total_samp_per_chan_generated)
                    # Derived from the count rather than asking DAQmx again: a
                    # finite task is done once it has generated every sample, a
                    # regenerating one never is.
                    running = out["regeneration"] or generated < out["n_samples"]
                except Exception:
                    generated, running = None, False
                pattern = {"id": out["id"], "samples_generated": generated,
                           "n_samples": out["n_samples"], "running": running}
            t_pc = time.time()

            counters = {}
            for name in sorted(self._continuous_counters):
                try:
                    counters[name] = self.read_count(name)
                except Exception:
                    pass
        return {"device": self.dev, "t_pc": t_pc, "pattern": pattern, "counters": counters}

    def get_events(self, since_seq: int = 0) -> Dict[str, Any]:
        """Static writes with seq >= since_seq, and the seq the next one will get."""
        with self._view_lock:
            events = [dict(e) for e in self._events if e["seq"] >= since_seq]
            return {"next": self._next_seq, "events": events}

    def start_monitor(self, channels: Sequence[str], rate_hz: float = 1000.0) -> None:
        """Keep reading `channels` (e.g. ["ai0", "ai1"]) in the background.

        Samples at 10 x rate_hz on the on-board clock and keeps means at
        rate_hz for the last 10 min. A monitor already running with the same
        channels and rate is left alone, history and all.

        Returns once the first mean is in, so read_monitor() straight after
        works; raises if none arrives within MONITOR_FIRST_DATA_S plus the
        length of one read.
        """
        channels = [str(c) for c in channels]
        rate_hz = float(rate_hz)
        with self._monitor_ctl:
            mon = self._monitor
            same = mon is not None and mon.channels == channels and mon.rate_hz == rate_hz
            if same and (mon.running or self._monitor_pauses > 0):
                return
            if not same:
                if mon is not None:
                    mon.stop()
                    self._monitor = None
                mon = _AiMonitor(
                    [self._gen_ch_path(c) for c in channels], channels, rate_hz,
                    lock=self._view_lock, log=self.log,
                )
                self._monitor = mon
                if self._monitor_pauses > 0:
                    # Another AI task holds the card; _resume_monitor() starts
                    # it, and read_monitor() waits for its first means.
                    return
            # New, or the same one stopped on an error: carry on in its history.
            mon.start()
            if not mon.wait_for_data(self.MONITOR_FIRST_DATA_S + mon.read_period_s):
                mon.stop()
                self._monitor = None
                raise RuntimeError(
                    f"AI monitor on {self.dev} {channels} produced no data: "
                    f"{mon.error or 'timed out'}")
        self.log.info(f"[NI] {self.dev} monitor on {channels} at {rate_hz:g} Hz")

    def stop_monitor(self) -> None:
        """Stop and close the monitor task. Safe to call when none runs."""
        with self._monitor_ctl:
            mon, self._monitor = self._monitor, None
            if mon is not None:
                mon.stop()

    def get_monitor_data(self, since_index: int = 0) -> Optional[Dict[str, Any]]:
        """Monitor means from absolute sample since_index on; None if no monitor."""
        mon = self._monitor
        if mon is None:
            return None
        return mon.get_data(since_index)

    def read_monitor(self) -> Dict[str, float]:
        """{channel: volts}, the mean of the last 10 ms. Raises if no monitor runs."""
        mon = self._monitor
        if mon is None:
            raise RuntimeError(f"No AI monitor runs on {self.dev}; call start_monitor() first")
        if mon.error is not None and not mon.running:
            raise RuntimeError(f"AI monitor on {self.dev} stopped: {mon.error}")
        return mon.read_latest(window_s=0.01)

    def _pause_monitor(self) -> bool:
        """Stop the monitor for another AI task. Pair every call with
        _resume_monitor(); nested pauses restart it once the last one ends."""
        with self._monitor_ctl:
            self._monitor_pauses += 1
            mon = self._monitor
            if self._monitor_pauses == 1 and mon is not None and mon.running:
                if not mon.pause_logged:
                    mon.pause_logged = True
                    self.log.info(f"[NI] {self.dev} monitor paused while another AI "
                                  f"task runs, and restarted after it (logged once)")
                mon.stop()
        return True

    def _resume_monitor(self) -> None:
        with self._monitor_ctl:
            self._monitor_pauses = max(0, self._monitor_pauses - 1)
            mon = self._monitor
            if self._monitor_pauses == 0 and mon is not None and not mon.running:
                try:
                    mon.start()
                except Exception as exc:
                    # The AI task that needed the card has already done its
                    # job; failing it now over the monitor would be wrong.
                    self.log.warn(f"[NI] {self.dev} monitor did not restart: {exc!r}")

    # ---------------------------------------------------------------------
    # Compiler + timing config (unchanged except kept as in your original)
    # ---------------------------------------------------------------------

    def _compile_stacks(self, stacks: Dict[str, List[list]], triggers: Dict[str, Optional[_TriggerCfg]], *, dev: str, log: LogHandler) -> Dict[str, Dict[str, Any]]:
        """
        Turn stacks into compiled per-subsystem plan.
        """
        compiled: Dict[str, Dict[str, Any]] = {}

        for key in Driver.STACK_KEYS:
            ops = stacks.get(key, [])
            trig_cfg = triggers.get(key, None)
            for op in ops:
                if op and op[0] == "trigger":
                    trig_cfg = _TriggerCfg(trig_line=op[1], edge=op[2])

            info: Dict[str, Any] = {
                "ops": ops,
                "channels": [],
                "sample_rate": None,
                "total_samples": 0,
                "write_buffer": None,
                "read_plan": [],
                "max_range": 10.0,
                "trigger_cfg": trig_cfg,
                "trigger_source": None,
                "clock_source": self.default_clock_source,
                "start_trigger": self.default_start_trigger,
            }

            if trig_cfg is not None:
                info["trigger_source"] = f"/{dev}/{trig_cfg.trig_line}"

            if key == "ao":
                channels: List[str] = []
                per_chan_buffers: Dict[str, List[float]] = {}
                sample_rate: Optional[float] = None
                total_samples: int = 0

                for op in ops:
                    if not op:
                        continue
                    if op[0] == "trigger":
                        continue
                    if op[0] != "ao_write":
                        raise ValueError(f"Unsupported AO op {op[0]!r}")
                    _, ch, buf, sr, _max_range = op
                    buf = np.asarray(buf, dtype=float).reshape(-1)
                    if ch not in channels:
                        channels.append(ch)
                        per_chan_buffers[ch] = []
                    if buf.size > 1:
                        if sr is None:
                            raise ValueError("AO multi-sample waveform requires sample_rate.")
                        if sample_rate is None:
                            sample_rate = float(sr)
                        elif abs(sample_rate - float(sr)) > 1e-9:
                            raise ValueError("All AO waveform ops must share the same sample_rate in a single execute().")
                    per_chan_buffers[ch].extend(buf.tolist())
                    total_samples = max(total_samples, len(per_chan_buffers[ch]))

                for ch in channels:
                    buf_list = per_chan_buffers[ch]
                    if len(buf_list) == 0:
                        buf_list = [0.0]
                    if len(buf_list) < total_samples:
                        pad_val = buf_list[-1]
                        buf_list.extend([pad_val] * (total_samples - len(buf_list)))
                    per_chan_buffers[ch] = buf_list

                write_buffer = None
                if channels:
                    write_buffer = [per_chan_buffers[ch] for ch in channels]
                    if len(channels) == 1:
                        write_buffer = write_buffer[0]

                info.update({
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "total_samples": total_samples if total_samples > 0 else 1,
                    "write_buffer": write_buffer,
                })

            elif key == "do":
                channels: List[str] = []
                per_chan_buffers: Dict[str, List[bool]] = {}
                sample_rate: Optional[float] = None
                total_samples: int = 0

                for op in ops:
                    if not op:
                        continue
                    if op[0] == "trigger":
                        continue
                    if op[0] != "do_write":
                        raise ValueError(f"Unsupported DO op {op[0]!r}")
                    _, ch, buf, sr = op
                    buf = np.asarray(buf, dtype=np.bool_).reshape(-1)
                    if ch not in channels:
                        channels.append(ch)
                        per_chan_buffers[ch] = []
                    if buf.size > 1:
                        if sr is None:
                            raise ValueError("DO multi-sample waveform requires sample_rate.")
                        if sample_rate is None:
                            sample_rate = float(sr)
                        elif abs(sample_rate - float(sr)) > 1e-9:
                            raise ValueError("All DO waveform ops must share the same sample_rate in a single execute().")
                    per_chan_buffers[ch].extend([bool(x) for x in buf.tolist()])
                    total_samples = max(total_samples, len(per_chan_buffers[ch]))

                for ch in channels:
                    buf_list = per_chan_buffers[ch]
                    if len(buf_list) == 0:
                        buf_list = [False]
                    if len(buf_list) < total_samples:
                        pad_val = buf_list[-1]
                        buf_list.extend([pad_val] * (total_samples - len(buf_list)))
                    per_chan_buffers[ch] = buf_list

                write_buffer = None
                if channels:
                    write_buffer = [per_chan_buffers[ch] for ch in channels]
                    if len(channels) == 1:
                        write_buffer = write_buffer[0]

                info.update({
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "total_samples": total_samples if total_samples > 0 else 1,
                    "write_buffer": write_buffer,
                })

            elif key == "ai":
                channels: List[str] = []
                read_plan: List[dict] = []
                sample_rate: Optional[float] = None
                total_samples: int = 0
                max_range: float = 10.0

                for op in ops:
                    if not op:
                        continue
                    if op[0] == "trigger":
                        continue
                    if op[0] != "ai_read":
                        raise ValueError(f"Unsupported AI op {op[0]!r}")
                    _, var, ch, ns, mr, sr = op
                    ns = int(ns)
                    mr = float(mr)
                    sr = float(sr)

                    if ch not in channels:
                        channels.append(ch)

                    if sample_rate is None:
                        sample_rate = sr
                    elif abs(sample_rate - sr) > 1e-9:
                        raise ValueError("All AI ops must share the same sample_rate in a single execute().")

                    max_range = max(max_range, mr)
                    read_plan.append({"var": var, "ns": ns})
                    total_samples += ns

                info.update({
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "total_samples": total_samples,
                    "read_plan": read_plan,
                    "max_range": max_range,
                })

            elif key == "di":
                channels: List[str] = []
                read_plan: List[dict] = []
                sample_rate: Optional[float] = None
                total_samples: int = 0

                for op in ops:
                    if not op:
                        continue
                    if op[0] == "trigger":
                        continue
                    if op[0] != "di_read":
                        raise ValueError(f"Unsupported DI op {op[0]!r}")
                    _, var, port, line, ns, sr = op
                    ns = int(ns)
                    sr = float(sr)
                    ch = f"{port}/{line}"
                    if ch not in channels:
                        channels.append(ch)

                    if sample_rate is None:
                        sample_rate = sr
                    elif abs(sample_rate - sr) > 1e-9:
                        raise ValueError("All DI ops must share the same sample_rate in a single execute().")

                    read_plan.append({"var": var, "ns": ns})
                    total_samples += ns

                info.update({
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "total_samples": total_samples,
                    "read_plan": read_plan,
                })

            else:
                raise ValueError(f"Unexpected stack key {key!r}")

            compiled[key] = info

        return compiled

    def _cfg_timing_if_needed(self, task, info, key=None, regeneration: bool = False):
        N = int(info.get("total_samples", 0))
        fs = info.get("sample_rate", None)
        if N <= 1:
            return
        if fs is None:
            raise ValueError("sample_rate required for buffered timing")

        sample_mode = AcquisitionType.FINITE
        if regeneration and key in {"ao", "do"}:
            sample_mode = AcquisitionType.CONTINUOUS

        kwargs = dict(
            rate=float(fs),
            sample_mode=sample_mode,
            samps_per_chan=N,
        )
        source = self._sample_clock_source(info)
        if source:
            kwargs["source"] = source
        task.timing.cfg_samp_clk_timing(**kwargs)

        if not self.not_OPX_clock and self.dev == self.clock_master_dev:
            # Export sample clock onto chassis backplane
            task.export_signals.samp_clk_output_term = f"/{self.dev}/{self.clock_export_line}"

    def _sample_clock_source(self, info) -> Optional[str]:
        """Terminal a buffered task of this card takes its sample clock from;
        None means its own on-board clock."""
        if self.not_OPX_clock:
            return None
        if self.dev == self.clock_master_dev:
            # e.g. "/PXI1Slot2/PFI0". No source means the master runs off its
            # own on-board clock; it still exports it, so the slaves stay
            # locked to it.
            return info.get("clock_source", None) or None
        # Consume backplane clock
        return f"/{self.dev}/{self.clock_export_line}"

    def _cfg_start_trigger(task, info):
        trig = info.get("start_trigger", None)
        if trig:
            task.triggers.start_trigger.cfg_dig_edge_start_trig(
                trigger_source=trig,
                trigger_edge=Edge.RISING
            )

    def arm_clock(self, N, sample_rate, ao_channel="ao0"):
        """
        Create a dummy AO task that exports the master sample clock.

        Parameters
        ----------
        N : int
            Number of samples
        sample_rate : float
            Sample clock rate

        """
        self.build_stack()

        # Dummy waveform (all zeros)
        waveform = [0] * int(N)

        self.set_ao_voltage(
            ao_channel=ao_channel,
            voltages=waveform,
            sample_rate=sample_rate
        )

        self.clock_handle = self.arm(regeneration=True, record=False)

    def finalize_clock(self):
        self.finalize(handle=self.clock_handle, force_finish=True)


# -----------------------------
# Compilation helpers
# -----------------------------

def _close_tasks(tasks) -> None:
    """Stop and close every task, never raising.

    Releasing the channel reservations is the whole point, so one task that
    refuses to stop must not prevent the rest from being closed.
    """
    for t in tasks:
        try:
            t.stop()
        except Exception:
            pass
        try:
            t.close()
        except Exception:
            pass


def _named_output_rows(info: Dict[str, Any], key: str) -> Dict[str, np.ndarray]:
    """The compiled AO/DO write buffer as {viewer channel name: samples}.

    Built from the very buffer handed to task.write, so the viewer shows what
    the card was told to play. DO lines are named dioN, AO values stay volts.
    """
    channels = info["channels"]
    dtype = float if key == "ao" else np.uint8
    rows = np.asarray(info["write_buffer"], dtype=dtype).reshape(len(channels), -1)
    if key == "do":
        channels = [Driver._unmap_do_channel(ch) for ch in channels]
    return dict(zip(channels, rows))


def _change_points(row: np.ndarray) -> Dict[str, np.ndarray]:
    """Every sample where the value changes, starting with 0, and the value
    from there on. Exact: the row is rebuilt by repeating each value."""
    index = np.concatenate(([0], np.flatnonzero(row[1:] != row[:-1]) + 1)).astype(np.int64)
    return {"index": index, "value": row[index]}


class _AiMonitor:
    """One continuous AI task on the card's on-board clock, reduced by a
    reader thread to block means kept in a ring buffer.

    Means are indexed by an absolute sample number k at t0_pc + k / rate_hz.
    That holds across a pause: the restart skips k ahead by the time it was
    stopped, and the gap reads as NaN rather than closing up the time axis.
    """

    OVERSAMPLE = 10        # samples per mean
    HISTORY_S = 600.0      # means kept
    READ_PERIOD_S = 0.05   # data per read; also how fast stop() returns
    READ_TIMEOUT_S = 2.0
    MAX_RANGE = 10.0

    def __init__(self, paths, channels, rate_hz, *, lock, log):
        self.paths = list(paths)
        self.channels = list(channels)
        self.rate_hz = float(rate_hz)
        self.log = log
        self.pause_logged = False
        self.error: Optional[str] = None
        self.t0_pc: Optional[float] = None
        # Shares the driver's lock; the condition lets read_latest() wait for
        # the first means after a (re)start.
        self._cond = threading.Condition(lock)
        self._buf = np.full((len(self.channels), max(1, int(round(self.HISTORY_S * self.rate_hz)))), np.nan)
        self._n = 0
        self._blocks_per_read = max(1, int(round(self.rate_hz * self.READ_PERIOD_S)))
        self._task = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self.stop()
        task = nidaqmx.Task()
        try:
            for path in self.paths:
                task.ai_channels.add_ai_voltage_chan(
                    path, min_val=-self.MAX_RANGE, max_val=self.MAX_RANGE)
            fs = self.OVERSAMPLE * self.rate_hz
            # No source: the on-board clock, so the monitor runs whether or
            # not the OPX clock does.
            task.timing.cfg_samp_clk_timing(
                rate=fs,
                sample_mode=AcquisitionType.CONTINUOUS,
                samps_per_chan=max(int(2 * fs), 4 * self._blocks_per_read * self.OVERSAMPLE),
            )
            task.start()
        except Exception as exc:
            _close_tasks([task])
            self.error = repr(exc)
            raise
        started = time.time()
        with self._cond:
            if self.t0_pc is None:
                self.t0_pc = started
            else:
                self._skip_to(int(round((started - self.t0_pc) * self.rate_hz)))
            self.error = None
        self._task = task
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._read_loop, args=(task, self._stop_event),
                                        name=f"ai-monitor {self.paths}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=self.READ_TIMEOUT_S + 1.0)
            self._thread = None
        if self._task is not None:
            _close_tasks([self._task])
            self._task = None

    def _read_loop(self, task, stop: threading.Event) -> None:
        per_read = self._blocks_per_read * self.OVERSAMPLE
        while not stop.is_set():
            try:
                raw = task.read(number_of_samples_per_channel=per_read, timeout=self.READ_TIMEOUT_S)
            except Exception as exc:
                if not stop.is_set():
                    self.log.error(f"[NI] AI monitor on {self.paths} stopped: {exc!r}")
                    with self._cond:
                        self.error = repr(exc)
                return
            means = np.asarray(raw, dtype=float).reshape(
                len(self.channels), self._blocks_per_read, self.OVERSAMPLE).mean(axis=2)
            with self._cond:
                self._append(means)
                self._cond.notify_all()

    # The helpers below expect the lock to be held.

    def _append(self, block: np.ndarray) -> None:
        cap = self._buf.shape[1]
        m = block.shape[1]
        if m > cap:
            self._n += m - cap
            block = block[:, -cap:]
            m = cap
        self._buf[:, np.arange(self._n, self._n + m) % cap] = block
        self._n += m

    def _skip_to(self, k: int) -> None:
        gap = k - self._n
        if gap <= 0:
            # The PC and card clocks drift apart slightly; never go back.
            return
        self._append(np.full((len(self.channels), gap), np.nan))

    @property
    def read_period_s(self) -> float:
        """Time one read of the reader thread covers."""
        return self._blocks_per_read / self.rate_hz

    def wait_for_data(self, timeout: float) -> bool:
        """Wait until the newest mean is a measured one; False on timeout."""
        with self._cond:
            return self._cond.wait_for(self._latest_valid, timeout=timeout)

    def _latest_valid(self) -> bool:
        return self._n > 0 and not np.isnan(self._buf[0, (self._n - 1) % self._buf.shape[1]])

    def get_data(self, since_index: int = 0) -> Dict[str, Any]:
        with self._cond:
            cap = self._buf.shape[1]
            start = min(max(int(since_index), self._n - cap, 0), self._n)
            data = self._buf[:, np.arange(start, self._n) % cap]
            return {"channels": list(self.channels), "rate_hz": self.rate_hz,
                    "t0_pc": self.t0_pc, "start_index": start, "data": data}

    def read_latest(self, window_s: float) -> Dict[str, float]:
        k = max(1, int(round(window_s * self.rate_hz)))
        with self._cond:
            # Right after a restart from a pause nothing has been read yet;
            # wait for the first means rather than fail the caller.
            if not self._cond.wait_for(self._latest_valid, timeout=1.0):
                raise RuntimeError(f"AI monitor on {self.paths} has no data: {self.error or 'not running'}")
            cap = self._buf.shape[1]
            block = self._buf[:, np.arange(max(self._n - k, 0), self._n) % cap]
        return dict(zip(self.channels, np.nanmean(block, axis=1).tolist()))


def _to_1d_array(x: Union[float, int, Sequence[float]]) -> np.ndarray:
    if isinstance(x, (float, int, np.floating, np.integer)):
        return np.array([float(x)], dtype=float)
    arr = np.asarray(list(x), dtype=float).reshape(-1)
    return arr


def _to_bool_array(x: Union[bool, int, Sequence[Union[bool, int]]]) -> np.ndarray:
    if isinstance(x, (bool, int, np.bool_, np.integer)):
        return np.array([bool(x)], dtype=np.bool_)
    arr = np.asarray(list(x), dtype=np.bool_).reshape(-1)
    return arr


def _cfg_trigger_if_needed(
    task: nidaqmx.Task,
    info: Dict[str, Any],
) -> None:
    cfg: Optional[_TriggerCfg] = info.get("trigger_cfg", None)
    if cfg is None:
        return

    task.triggers.start_trigger.cfg_dig_edge_start_trig(
        trigger_source=info["trigger_source"],
        trigger_edge=cfg.edge,
    )


def _split_ai_results(raw: Any, info: Dict[str, Any]) -> Dict[str, Any]:
    plan = info["read_plan"]
    if not plan:
        return {}

    channels = info["channels"]
    if len(channels) == 1:
        arr = np.asarray(raw, dtype=float).reshape(1, -1)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

    out: Dict[str, Any] = {}
    cursor = 0
    for seg in plan:
        var = seg["var"]
        ns = int(seg["ns"])
        block = arr[:, cursor:cursor + ns]
        cursor += ns

        if arr.shape[0] == 1:
            data = block.reshape(-1).tolist()
            out[var] = data[0] if ns == 1 else data
        else:
            per_ch = {}
            for i, ch in enumerate(channels):
                data = block[i, :].tolist()
                per_ch[ch] = data[0] if ns == 1 else data
            out[var] = per_ch

    return out


def _split_di_results(raw: Any, info: Dict[str, Any]) -> Dict[str, Any]:
    plan = info["read_plan"]
    if not plan:
        return {}

    channels = info["channels"]

    if len(channels) == 1:
        if isinstance(raw, (bool, np.bool_)):
            arr = np.asarray([raw], dtype=np.bool_).reshape(1, 1)
        else:
            arr = np.asarray(raw, dtype=np.bool_).reshape(1, -1)
    else:
        arr = np.asarray(raw, dtype=np.bool_)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

    out: Dict[str, Any] = {}
    cursor = 0
    for seg in plan:
        var = seg["var"]
        ns = int(seg["ns"])
        block = arr[:, cursor:cursor + ns]
        cursor += ns

        if arr.shape[0] == 1:
            data = [bool(x) for x in block.reshape(-1).tolist()]
            out[var] = data[0] if ns == 1 else data
        else:
            per_ch = {}
            for i, ch in enumerate(channels):
                data = [bool(x) for x in block[i, :].tolist()]
                per_ch[ch] = data[0] if ns == 1 else data
            out[var] = per_ch

    return out


# -----------------------------
# TimedCounter (unchanged)
# -----------------------------

class TimedCounter:
    """Hardware class for NI gated counter (software-timed interval)."""

    def __init__(self, logger=None, counter_channel="Dev1/ctr0", physical_channel="/Dev1/20MHzTimebase"):
        self.log = logger
        self.ci_channel = None
        self.task = None
        self.duration = 0.1
        self._status = "Inactive"
        self.count = 0
        self.activate_task(counter_channel, physical_channel=physical_channel)

    def activate_task(self, counter_channel="Dev1/ctr0", physical_channel="/Dev1/20MHzTimebase"):
        self.task = nidaqmx.Task()
        try:
            self.ci_channel = self.task.ci_channels.add_ci_count_edges_chan(counter_channel)
            self.ci_channel.ci_count_edges_term = physical_channel
            self._status = "Active, but not counting"
            if self.log:
                self.log.info(f"Created counter {counter_channel} on physical channel {physical_channel}")
        except nidaqmx.DaqError:
            self.task.close()
            self._status = "Inactive"
            msg_str = f"Failed to activate counter {counter_channel} with physical channel {physical_channel}"
            if self.log:
                self.log.error(msg_str)

    def set_parameters(self, duration=0.1):
        self.duration = duration

    def close(self):
        try:
            self.task.stop()
        except nidaqmx.DaqError:
            if self.log:
                self.log.warn(f"Failed to stop NI DAQmx task {self.task.name}")
        self._status = "Inactive"
        self.task.close()

    def start(self):
        self._status = "Counting"
        try:
            current_time = time.time()
            self.task.start()
            while time.time() - current_time < self.duration:
                pass
            # Read before stopping: reading a stopped task restarts it from 0
            self.count = self.task.read()
            self.task.stop()
        except nidaqmx.DaqError:
            if self.log:
                self.log.warn(f"Failed to count on {self.task.name}")

    def start_continuous(self):
        """Start counting and return at once. read() gives the running total; the count
        keeps going until terminate_counting() or close()."""
        self.task.start()
        self._status = "Counting"

    def read(self):
        """Edges counted since start_continuous(), read without stopping the count."""
        self.count = self.task.read()
        return self.count

    def terminate_counting(self):
        try:
            self.task.stop()
        except nidaqmx.DaqError:
            if self.log:
                self.log.warn(f"Failed to stop {self.task.name}")
        self._status = "Active, but not counting"

    def get_status(self):
        return self._status


if __name__ == "__main__":
    # Small smoke test (requires real hardware):
    dev = Driver("Dev1")
    dev.build_stack()
    dev.set_ao_voltage("ao0", [0.0, 1.0, 0.0], sample_rate=1000)
    tag = dev.get_ai_voltage("ai0", num_samples=100, sample_rate=1000, variable_name="trace")
    dev.set_trigger("ao", "PFI0")
    dev.set_trigger("ai", "PFI0")
    out = dev.execute()
    print(out.get(tag))
