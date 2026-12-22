# Sequence viewer: shared spec

The contract between the pieces of the sequence viewer. Each piece is built separately;
this file fixes what they say to each other. Change it here first, then in the code.

Setup: Cryo-Tzar. NI cards PXI1Slot2 (6363: AI, counters, OPX clock in on PFI0),
PXI1Slot4 (6535: DO), PXI1Slot6 (6738: AO); OPX1000 plays the clock on its digital
output 1. Lab names, scales and pairings live ONLY in `atoms_circuits_lib/channels.py`
(atoms-circuits-scripts). pylabnet code stays lab-neutral and works in volts.

## 1. What the viewer shows

One window, one row per channel, all rows on one time axis (s), a vertical line at
the present sequence time.

- **Pattern sequences** (buffered NI tasks clocked by the OPX, e.g.
  `mot_absorption_imaging.py`): the whole pattern is known when it is armed; the line
  moves with the samples the card has actually generated.
- **Step sequences** (software-timed on `SequenceClock`, e.g. `mot_loading.py`): there
  is no pattern in advance. Each static write is recorded as it happens and the rows
  fill in live; the previous shot is drawn faintly behind as a preview.
- **Measured coil currents** (6363 ai0/ai1, `channels.COIL_MONITORS`) are drawn in the
  row of the setpoint they read back (`MOT_COIL_*_AO`), in amps via
  `channels.CHANNEL_SCALES`.
- **OPX row(s)**: what the OPX plays, e.g. "clock 100 kHz, running".
- **The plan**: the shot of the last Preview (§9), dashed under the live traces.

Circuits (X-band) runs are out of scope.

## 2. Time base

All processes run on one PC, so `time.time()` (s, float) is the common stamp for
events across servers ("t_pc" below). Sequence time:

- Pattern: `t = sample_index / sample_rate`; sample 0 is the first clock edge after the
  task starts.
- Step: `t = (count - 1) / clock_rate_hz`, as `SequenceClock.now()`. The viewer maps a
  `t_pc` to sequence time with the (count, t_pc) pairs it polls from the counter (§4)
  and the clock rate from the OPX record (§6, `clock_rate_hz`).

## 3. NI sequence record (pattern)

Made by the NI driver in `arm()`, from exactly the arrays it hands to `task.write`.
A plain dict (pickled over RPC like the rest of the NI service):

```python
{
  "id": "3f9a1c0e2b7d",        # first 12 hex of sha1 over (device, rate, n_samples, channels)
  "source": "ni",
  "device": "PXI1Slot6",
  "armed_at": 1765480000.123,  # time.time() when the tasks started
  "sample_rate": 100000.0,
  "n_samples": 123456,         # samples per channel in one pass of the buffer
  "regeneration": False,       # True: the buffer repeats; position is mod n_samples
  "clock_source": "/PXI1Slot6/PXI_Trig7",   # as configured, None = onboard
  "channels": {                # names as channels.py uses them: aoN, dioN
    "ao0":  {"index": np.array([0, 5000, 9000], dtype=np.int64),
             "value": np.array([0.6, 0.8, 0.6])},
    "dio1": {"index": np.array([0, 5000], dtype=np.int64),
             "value": np.array([0, 1], dtype=np.uint8)},
  },
}
```

- **Change-point encoding**, exact: `index` holds every sample where the value differs
  from the previous sample, always starting with 0; `value` is the value from there on.
- DO lines are reported as `dioN` (`port p / line l` -> `dio(8p + l)`), the inverse of
  `Driver._map_do_channel`.
- The clock dummy task of `arm_clock()` is NOT a record (it is not an output anyone uses).
- Only output stacks ("ao", "do") make records. One record per device per `arm()`.
- An output stack of one sample per channel is not timed (no sample rate): its values are
  reported as events (§4), not as a record.
- If AO and DO in one `arm()` differ in rate or length, the record keeps AO (the stack
  whose position is tracked) and logs a warning.

## 4. NI service methods (new)

Every method below is on the NI `Service` as `exposed_<name>` and on the `Client` as
`<name>`, pickled like the existing ones. All are cheap and never block on hardware
for more than one DAQmx property read. Driver state they touch is guarded by one lock.

| Method | Returns |
|---|---|
| `get_sequence_record(since_id=None)` | The latest record (§3), or `None` if its id equals `since_id` or there is none. |
| `get_output_position()` | `{"device", "t_pc", "pattern": {"id", "samples_generated", "n_samples", "running"} or None, "counters": {name: count}}`. `samples_generated` = `out_stream.total_samp_per_chan_generated` of the armed AO (else DO) task; `running` = that task is armed and not done. `counters` = every counter running in continuous mode (`start_counting`), e.g. `{"sequence_clock": 512345}`. |
| `get_events(since_seq=0)` | `{"next": int, "events": [...]}`: static writes with `seq >= since_seq`. |
| `start_monitor(channels, rate_hz=1000.0)` | Starts (or keeps, if already running with the same channels and rate) one continuous AI task on `channels` (e.g. `["ai0", "ai1"]`). Samples at 10 x `rate_hz` on the onboard clock and keeps block means at `rate_hz` in a ring buffer of the last 10 min. Returns once the first mean is in (else raises), so `read_monitor()` right after works. |
| `get_monitor_data(since_index=0)` | `{"channels", "rate_hz", "t0_pc", "start_index", "data"}`: `data` is float64 (n_channels, n) volts from absolute sample `start_index`; sample `k` is at `t0_pc + k / rate_hz`. `None` if no monitor exists. |
| `read_monitor()` | `{channel: volts}`, mean of the last 10 ms. Raises if no monitor runs. |
| `stop_monitor()` | Stops and closes the AI task. Safe to call when none runs. |

**Events.** Every single-value write (`write_static`, immediate `set_ao_voltage` /
`set_do_voltage`) appends, after the write succeeded:
`{"seq": int, "t_pc": float, "device": str, "channel": "ao4" | "dio1", "value": float}`.
Ring buffer, last 10 000 events.

**Monitor and other AI use.** A card has one AI timing engine. If the driver must run
another AI task on that card (immediate `get_ai_voltage`, or an armed "ai" stack), it
stops the monitor first, logs it once, and restarts it with the same settings after
that task is closed. The history is kept across the pause; the paused stretch reads as NaN.

## 5. Coils (atoms-circuits-scripts, `atoms_circuits_lib/coils.py`)

Scales come from `channels.CHANNEL_SCALES` (A per V), limits from `channels.AO_LIMITS`
(writes go through `beams.set_levels`, which checks them). No settling wait: a write
returns at once (currents will be changed during scripts).

```python
set_coil_current(ao_card, current_a, log=None)   # both coils to current_a now; 0 = off
coils_off(ao_card, log=None)                     # = set_coil_current(ao_card, 0)
coil_currents(ai_card)                           # {MOT_COIL_1_AO: amps, ...} via read_monitor()
check_coils(ai_card, setpoint_a, log)            # logs measured vs setpoint; False if off by > 5 %
```

Scripts switch the coils off at the start unconditionally (`coils_off`), not after
asking the monitor. `coil_currents` starts the monitor (`ai_card.start_monitor(list(COIL_MONITORS.values()))`)
if needed. The coil current stays a DataTaker setting in each script (`coil_current_a`).
The Rigol (`MOT_COIL_SUPPLY`) is gone from scripts, `NEEDED` lists and DataTaker configs.

## 6. OPX record (pylabnet `hardware/quantum_machines/OPX1000.py`, the one OPX driver)

Made in `execute()` from the stack, before it is cleared, for hardware runs only (not
`execute(simulate=True)`). One `SequenceLog` is shared by every client session of the OPX
server, so the viewer (its own client) sees what the experiment script submitted:

```python
{
  "id": "…", "source": "opx", "submitted_at": 1765480000.5,
  "elements": {"do_con1_fem3_ch1_1": {"kind": "do", "slot": 3, "port": 1}},   # kind: do, ao, ai or mw
  "program": [                                   # the stack as a tree, durations in ns
     {"op": "for", "var": "i", "count": 2147483647, "body_ns": 10000, "body": [
         {"op": "play", "element": "do_con1_fem3_ch1_1", "pulse": "ON", "duration_ns": 500},
         {"op": "wait", "elements": ["do_con1_fem3_ch1_1"], "duration_ns": 9500}]},
  ],
  "clock_rate_hz": 100000.0,     # 1e9 / body_ns of a for-loop that only plays one DO element and waits; else None
}
```

`body_ns`/`duration_ns` are `None` where not static (hardware counting/capture gates,
which have processing gaps); such nodes get `"static": False`. Other ops: `measure`
(MW readout, raw ADC), `align`, `update_freq`; `for` nodes also come from `loop_start()`
and `pulse_train()`. Service methods: `get_sequence_record(since_id=None)`
as in §4, and `get_job_status()` -> `{"id", "running": bool, "status": str}` (lower case) of that record's job.

Also: every `open_qm` passes `close_other_machines=False` and declares only the FEM slots
the program uses, so a pylabnet OPX call never closes another program's quantum machine.

## 7. DataTaker side (pylabnet `scripts/data_center/`)

- `sequence_viewer.py`: `SequenceRecorder` (a thread) and `SequenceViewer` (a window).
- The recorder polls every DataTaker client that has `get_sequence_record`, over its
  **own** connections (`type(client)(host=client._host, port=client._port)`), never the
  experiment's. Position ~20 Hz; records, events, monitor ~2-5 Hz.
- It keeps, for the run: every distinct record (by id), all events (sorted by `t_pc`), and
  the monitor data: the last 10 min at full rate plus the whole run averaged to 10 Hz,
  so memory stays bounded on long runs. `monitor.npz` holds both.
- Shots are decided once per poll round from ALL clients' answers together, never per
  client (a card with no pattern or no counter says nothing about the others).
- The viewer follows the shot that started last. Shots of two kinds that start within
  `SAME_START_S` (0.1 s) of each other are one sequence, e.g. a pattern and a counter on
  the clock that plays it (the `PatternClock` of `mot_absorption_imaging.py`): the pattern,
  known in full when armed, is followed. A step shot's start (t0) is fit from the
  (count, t_pc) pairs with count > 0; a pair from before the first edge only bounds it.
- Writes and monitor data outside any shot (no sequence clock, no pattern, e.g.
  `mot_coils.py`) are still shown, on a free-running time axis from the start of Run.
- `save(folder)` writes `folder/sequence/`: `record_<id>.npz` per record
  (`np.savez_compressed`: each channel's `index`/`value`, plus `meta` = JSON of the
  rest), `events.json`, `monitor.npz` (`data`, `t_pc`, `channels`, `rate_hz`: the last 10 min at
  full rate; `averaged_data`, `averaged_t_pc`, `averaged_rate_hz`: the whole run at 10 Hz). Same
  id twice = one file.
- DataTaker creates the recorder at Configure and puts it on the dataset as
  `dataset.sequence_recorder`; starts it at Run, stops it at Stop; its own Save calls
  `recorder.save(<folder of that save>)`. The window opens at Run when any client
  supports it, and can be closed.
- A **Preview** button next to Configure runs the selected script for one shot on
  simulated hardware (§9). Disabled while a run is in progress; Run is disabled during a
  preview, and pressing Preview again stops it.
- Labels and scales: the DataTaker config may name a module,
  `"sequence_viewer": {"channels_module": "atoms_circuits_lib.channels"}`, reloaded
  at Configure. Label = constant name whose value is the line name, with its suffix
  (`_AO`, `_TTL`, `_AI`, `_MONITOR_AI`) dropped and `_` -> space ("MOT_VCO_AO" ->
  "MOT VCO"). A line with no name shows as `device/line`. Scales from `CHANNEL_SCALES`,
  pairs from `COIL_MONITORS`. No module: raw names, volts.
- `CHANNEL_SCALES` is `{(device, line): (units per V, unit)}` (line names repeat across
  cards). A monitor trace is scaled with its OWN entry, `(NI_AI_DEVICE, ai)`, then drawn in
  its setpoint's row, so both read in the same unit (A).
- Run-folder scripts: `atoms_circuits_lib.display_slide.publish_display(ds, …)` calls
  `ds.sequence_recorder.save(folder)` (if the dataset has one) before it publishes.

## 9. Preview

DataTaker's **Preview** runs the selected script once on simulated hardware, to see a
sequence before running it on the rig. The real clients are never used. It saves nothing.

**Steps.** Preview reloads the config and builds a `simulation.SimRig` from its server
list; a server it cannot simulate stops the preview with an error naming it. It makes a
temp folder, a fresh dataset (`dataset.preview = True`) from a copy of the config whose
`save_path` is that folder, and runs `configure()` and `experiment()` exactly as
Configure and Run do (same code path), with the rig's clients in place of the real ones,
the recorder polling the rig's clients and the viewer showing that recorder. Afterwards:
the recorder stops, the rig is closed, the temp folder deleted, `self.dataset = None`
(Save does nothing), and the log says "Preview done; press Configure, then Run". A script
error is logged and ends the preview; DataTaker keeps running.

**One shot.** A timer (100 ms) watches the recorder's shots ('free' ones ignored): when
the first shot has ended or a second has started, `thread.running = False`, as Stop does.
The preview also ends when `experiment()` returns, and after `PREVIEW_TIMEOUT_S` (180 s)
with a warning. A script that ignores `thread.running` for `PREVIEW_GRACE_S` (10 s) more
has its simulated hardware closed, so its next call fails.

**Simulated rig** (`simulation.py`), clients `{'<type>_<config>': client}` as DataTaker
names them, each a real `Client` class talking to the real `Service` over rpyc carried in
memory (no socket); `type(client)(host, port)` reconnects, as the recorder does (§7).

- `nidaqmx`: the real NI `Driver` on a fake DAQmx (`SimTask`). The device name comes from
  the device config (`configs/devices/nidaqmx/<config>.json`); missing: error.
- `OPX`: the real OPX `Driver` with `QuantumMachinesManager` mocked; `execute()` makes a
  `SimJob` from the OPX record (§6). Nothing connects to the OPX.
- Cameras (every type served by the shared camera `Client`, e.g. `flir_camera`,
  `arducam_camera`): one `SimCamera`, flat noisy frames about one exposure apart (at most
  20 fps), the `get_info()` keys the camera code reads.
- Any other type: refused.

**Clock rules.** One `VirtualClock` for the whole rig, in real time (`time.time()`):

- An OPX job whose record has `clock_rate_hz` starts it (a finite loop: that many edges).
  It stops when the job is halted, when the next job is executed (opening a machine
  closes the previous one), or when the rig is closed. The first edge is at the start.
- An output task clocked from it (source `PFI0` or `PXI_Trig7`) generates one sample per
  edge from `max(task start, clock start)`, only while the clock runs; an internally
  clocked task generates at its own rate from its own start. Untimed writes take effect
  at once. `total_samp_per_chan_generated` follows these rules, and `wait_until_done(timeout)`
  blocks until the buffer is generated, else raises `DaqError` as DAQmx does (-200560).
- A counter on a clock terminal counts the clock's edges since the task started.
- Continuous AI reads block in real time. A `COIL_MONITORS` input reads its setpoint's
  last untimed write back, `V_ai = V_ao * scale_ao / scale_ai` (`CHANNEL_SCALES`), plus
  1 mV noise; other inputs read ~0 V.

**The plan.** When a preview ends, the viewer keeps that preview's first shot, per row and
in sequence time, as the plan. It is drawn dashed (alpha 140) under the live traces of the
runs that follow, with a legend in the top row ("run", "preview (plan)"); channels only the
plan has get rows of their own. It stays when the window follows a new recorder (the next
Configure and Run) and when the window is reopened, until the next preview clears it. A
"Show preview" toolbar toggle hides it. Writes before the shot's start (t = 0) are not part
of a step shot, so they are not in the plan either.

## 8. Rules for everyone

- **No hardware.** Never start a pylabnet server, open a DAQmx task on real devices,
  connect to the OPX (192.168.0.188) or any lab instrument. This PC has no NI-DAQmx.
  Test with fakes: monkeypatch `nidaqmx.Task` / `QuantumMachinesManager`, fake clients.
- **Python 3.8** (`C:\Users\hybri\pylabnet\env\Scripts\python.exe`): no `dict | dict`,
  no `list[str]` / `X | None` in annotations without `from __future__ import annotations`.
- **Avoid redundant code.** Reuse what exists (names from channels.py, `beams.set_levels`,
  driver helpers). One definition per fact. Don't copy logic between drivers, viewer
  and scripts.
- Match the surrounding code: its comment style (plain sentences saying why), names,
  error handling. Existing behavior of `arm`, `finalize`, `write_static`, `execute`
  must not change, apart from what this spec adds.
- Commit only on your own task branch. Never push, never merge.
