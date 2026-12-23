# OPX1000 driver

One driver, `OPX1000.py`, for the B167 OPX1000 (192.168.0.188, controller `con1`,
QOP 3.8.1, qm-qua 1.5.0 in `C:\Users\User\pylabnet\env_opx`). It replaced the older
`OPX.py`, which was removed on 2026-12-22. Its hardware settings live in
`OPX1000Config.py`, and its Pylabnet RPC layer is `network/client_server/OPX1000.py`.

| Slot | FEM | Role (`OPX1000Config`) | Used by |
|---|---|---|---|
| 1 | MW | `XBAND_MW_SLOT`: X-band qubit drive and readout | atoms-circuits-scripts `xband/` toolkit |
| 2 | MW | `MMWAVE_MW_SLOT`: out 6/7 = I/Q to the mm-wave upconverter, in 1 = downconverter | `create_new_mw_iq_pair` |
| 3 | LF | `ATOM_CLOCK_SLOT`: digital out 1 = clock to the NI cards (PFI0) | `atoms_circuits_lib/opx_clock.py`, `sequence_clock.py` |
| 4 | LF | `SNSPD_SLOT`: inputs 1-2 = SNSPD pulses | `count_ai_pulses`, `capture_ai_pulses` |

Wiring on 2026-12-22: only the atom clock (slot 3 DO1) is connected.

## Server, keys and sessions

Two DataTaker server types serve the same driver and RPC interface:

- `{"type": "OPX", "config": "OPX"}`: the client is `kwargs["OPX_OPX"]`. The atom experiments use this one. Its device JSON is `configs/devices/OPX/OPX.json`.
- `{"type": "OPX1000", "config": "OPX1000"}`: the client is `kwargs["OPX1000_OPX1000"]`. The X-band toolkit uses this one, though it accepts either key.

The QOP host and slot layout come from `OPX1000Config.py`. A device JSON gives only
`device_id`, the RPC `port`, `python_path` and optionally `dummy`. Restart the server
after changing driver or RPC code.

Each client connection gets its own driver session, with its own stack, QM, job and
results.
- A job claims the FEM slots it uses (`ModuleLock`) and opens a QM on only those
  slots, with `close_other_machines=False`. So jobs on different slots run side by
  side (for example the atom clock on slot 3 and an X-band sweep on slot 1), but
  two jobs on one slot do not. The second one gets `ModuleBusyError` until the first
  finishes.
- When a client disconnects, its job is stopped and its slots are freed. `get_module_usage()` shows who holds what.
- The last program run on hardware is recorded for the sequence viewer
  (`get_sequence_record`, `get_job_status`). That record is shared by all sessions,
  so the viewer can run as its own client.

`execute()` returns a `Job`: `{"job_id", "simulated"}` with `get_status()`,
`is_finished()`, `halt()` and `wait_until()`. The job itself stays on the server. Use
`execute(wait=False)` for anything longer than one RPC call (300 s), then poll.
`execute(simulate=True, duration=...)` runs the QM simulator instead of the hardware.

## Building a program

`build_stack()`, then queue operations, then `execute()`. Units:

- **Times:** ns. Lengths and waits must be at least 16 ns and a multiple of 4.
- **LF analog:** volts into 50 ohm, and frequency in MHz.
- **MW:** frequencies in Hz. Amplitudes are fractions of full scale (`full_scale_power_dbm`).
- **Raw inputs:** ADC codes.

Timing:
- `delay(length, elements=None, loop=None)`: `None` waits on every element; a list with `loop=` gives one wait per loop iteration.
- `align(*elements)`.
- `with opx.for_("i", start, stop, step):` is a QUA loop over a named variable.
- `loop_start(count, label, average=False)` ... `loop_end()` is the loop to put around MW measurements. It shapes and averages their results, and it indexes per-iteration value lists.
- Acquisitions other than `measure_mw` cannot be inside loops.

## Atom clock (LF digital outputs)

```python
opx.build_stack()
clk = opx.create_new_do_elem(do_channel=1, length=500)        # slot 3 by default
with opx.for_("i", 0, n_pulses, 1):
    opx.set_digital_voltage(element=clk)
    opx.delay(period_ns - 500, [clk])
job = opx.execute(wait=False)
...
job.halt()
```

This is what `atoms_circuits_lib.opx_clock.start_clock` does. The sequence record
reports `clock_rate_hz` for such a loop.

## LF analog outputs and inputs

- `set_ao_voltage` / `create_new_ao_elem`: const, gauss or arbitrary pulses. Amplified mode allows [-2.5, 2.5) V and 330 MHz; direct mode allows [-0.5, 0.5) V.
- `pulse_train(ao_channel, pulse_count, period_ns, ...)`: a strict-timing train.
- `get_ai_voltage(ai_channel, length<=16000, gain_db=None)`: a raw ADC trace, in codes. Use it to choose a threshold.

## SNSPD counting (slot 4)

`count_ai_pulses(ai_channel, num_windows, window_ns=1e6, threshold_adc=<required>, polarity="Below", max_tags=1024, mode="high_res", min_slope_adc=None, gain_db=None, save_times=False)`
counts threshold crossings in back-to-back windows on the OPX, for up to
2**31 - 1 windows (about 24 days at 1 ms).

While it runs, `get_count_update(label)` returns the new windows since the last
call: their counts, start times (ns) and saturation flags. It also returns running
totals: live time, count rate, measured dead time between windows, and whether the
job has finished.

A window with `max_tags` or more crossings is saturated, and the rate is then
`None`. `get_results()` gives the whole run at the end. Choose the threshold and
polarity from a `get_ai_voltage` trace with light on, taken at the same `gain_db`.

**Input gain.** `gain_db` (-3 to 29 dB, default 0) is a preamp before the ADC, set per run
and per input. At 20 dB the input takes pulses up to about 50 mV instead of 500 mV. The
damage limit stays 0.5 V at the connector. Results record the gain used.

**Arrival times.** `save_times=True` (windows up to 4 ms) adds, one entry per photon:
`arrival_ps` (since its window's start, plus a constant delay), `arrival_window`, and
`arrival_run_ps` (since the first window's start). Both `get_count_update()` and
`get_results()` return them. `arrivals_without_time` counts photons in about the last
100 ns of a window: high_res counts them, but the OPX never writes their time.

`capture_ai_pulses` + `get_capture_update` keep the waveform around each pulse
(`scripts/test_scripts/opx1000_lf_pulse_capture.py`). Its tags use the "analog" mode
below; set `min_slope_adc` if the pulses have slow tails.

### Why it counts this way (measured 2026-12-22, slot 4, fake pulses)

Fake SNSPD pulses (2 ns rise, slow decay, about 43 mV) from an LF output through
20 dB into input 1. Data: `2026/12/22/opx1000_hw5b_tagging_15_59_11`.

- **`mode="high_res"` is the default.** The "analog" mode, used before, counted one pulse
  with a 30 ns decay 1.6 to 2.9 times: noise on the slow tail crosses the threshold
  again. high_res gave exactly 1. Its cost is about 110 ns of blindness after each
  count, so it misses about 1% of random photons at 1e5 counts/s and 10% at 1e6.
- **high_res limit:** the tail must be back past the threshold within about 110 ns. With a
  threshold at 1/8 of the height, decays of 60 ns and more were counted twice; at
  half height, decays up to 90 ns were counted once.
- **`mode="analog"` with `min_slope_adc`** also counts such a pulse once and still separates
  pulses 4 ns apart. Use it for very high rates. The value depends on the pulse height:
  20-30 worked for 166 codes; at 1/4 of that height the same setting missed nearly all.
- **`threshold_adc` has no default.** The old one (-500) counted none of these pulses.
  Inputs are inverted, so a positive pulse needs a negative threshold and "Below".
- **Codes to volts:** linear to 1.4 codes. About 3520 codes/V if the attenuator was exactly
  20 dB (nominal 4096); not yet checked against a scope, so not used in the code.
- **Dead time between windows:** 184 ns (high_res) or 172 ns (analog), 0.02% at 1 ms windows.
- **Gain and timing:** a 43 mV pulse is timed to 30 ps rms at 0 dB and 4 ps at 20 dB. The
  jitter is about 1.8 ns / (pulse height / noise) for a 1.8 ns rise, at every gain.
- **Times left over from earlier windows:** before entries were cleared, a photon at the end
  of a window got an old, valid-looking time (1 in 10,000 at 1 ms windows). Keep the
  clearing (`_NO_TIME`). Data: `2026/12/22/opx1000_hw5i_driver_gain_times_16_38_13`.
- **Saving times** lengthens the gap between windows by about 48 ns per photon.
- **Not tested:** a real SNSPD, with its amplifier noise and undershoot.

## MW-FEM (slots 1 and 2)

**MW safety allowlist.** `OPX1000Config.mw_output_limits` lists, per (slot, output),
the frequency window and maximum power that is safe for what is connected there.
- Any MW output not listed is refused, in the simulator too. The window must hold the LO itself and LO ± |IF| of every tone.
- `full_scale_power_dbm` and the pulse peak may not exceed `max_power_dbm`.
- **It is empty now:** nothing is connected. The X-band and mm-wave entries are in the file, commented out. Add an entry for the device actually connected (for example the scope or the spectrum analyzer, with its input rating) before playing MW.
- Clients can read the allowlist (`get_mw_output_limits`) but never change it. The X-band toolkit checks `wiring.yaml` against it when a run starts.

**Elements:**
- `create_new_mw_elem(pulse, mw_channel, fem_slot, band, upconverter_frequency_hz, if_frequency_hz, full_scale_power_dbm, fs_amplitude, length, upconverter=1|2)`.
- `create_new_mw_readout_elem(mw_channel, ai_channel, ...)`: a "readout" pulse measured on MW input 1 or 2, demodulated with cos/sin weights.
- Bands: 1 = 50 MHz-5.5 GHz, 2 = 4.5-7.5 GHz, 3 = 6.5-10.5 GHz.
- All elements on one port share its band and full scale. Coupled outputs (2/3, 4/5, 6/7) and output-input pairs (1/in1, 8/in2) must share a band.
- MW inputs are damaged above -10 dBm.

**Operations:**
- `set_mw_frequency(el, if_hz, loop=)`.
- `play_mw(el, amplitude_scale=, duration_ns=, loop=)`: each argument may be one value, or a list with one value per iteration. `duration_ns` works only for constant pulses.
- `measure_mw(el, label, raw=False)`. `get_results()[label]` holds "I" and "Q", shaped by the non-averaging loops around the measurement, or "trace" when `raw=True`.

**General X-band qubit (case 1).** Drive and readout on ONE output, one upconverter
each, read on one input:

```python
ro = opx.create_new_mw_readout_elem(1, 1, fem_slot=1, band=3, upconverter_frequency_hz=8.0e9,
                                    if_frequency_hz=150e6, length=1000, time_of_flight=280, upconverter=1)
q = opx.create_new_mw_elem("const", 1, fem_slot=1, band=3, upconverter_frequency_hz=7.0e9,
                           if_frequency_hz=-120e6, fs_amplitude=0.2, length=40, upconverter=2)
opx.loop_start(1000, label="avg", average=True)
opx.loop_start(len(taus), label="tau")
opx.play_mw(q)                                   # pi pulse
opx.delay(taus, [q], loop="tau")                 # T1 delay per iteration
opx.align(q, ro)
opx.measure_mw(ro, "t1")
opx.loop_end(); opx.loop_end()
```

Time Rabi uses `play_mw(q, duration_ns=lengths, loop=...)`. Ramsey and echo use
per-iteration `delay`s, and detuning comes from `set_mw_frequency`.

**mm-wave I/Q pair (case 2).** `create_new_mw_iq_pair(6, 7, fem_slot=2, band=2, upconverter_frequency_hz=..., phase_deg=90, q_gain=1.0, readout_input=None|1)`
plays the same tone on both outputs. The Q output's tone is turned by `phase_deg`
and scaled by `q_gain`: tune these two on the spectrum analyzer to null the
upconverter's image (29 GHz for a 41 GHz tone with the 35 GHz LO).

The pair name works with `play_mw`, `set_mw_frequency`, `measure_mw`, `align` and
`delay`, which always act on both outputs together. With `readout_input`,
`measure_mw(pair)` plays both outputs and records the input. The 35 GHz LO
(SC5521A) is controlled through its own client.

## Tests

From the repository root:

```
for f in pylabnet/hardware/quantum_machines/tests/test_*.py; do
  C:/Users/User/pylabnet/env_opx/Scripts/python.exe -m unittest $(echo ${f%.py} | tr / .); done
```

They make no connection. Programs are built with qm-qua locally.

## Not yet checked on hardware

- From the functions added on 2026-12-22: per-iteration durations and waits, and I/Q
  pairs. (The clock path and streaming counts were checked that day.)
- The MW-FEM demodulation amplitude units (the X-band toolkit assumes 4096 / length_ns).
- Time tagging and sliced integration in one `measure` (used by `capture_ai_pulses`).

References: [FEMs](https://docs.quantum-machines.co/latest/docs/Guides/opx1000_fems/),
[time tagging](https://docs.quantum-machines.co/latest/docs/Guides/features/#time-tagging),
[ADC streaming](https://docs.quantum-machines.co/latest/docs/Guides/stream_proc/#streaming-raw-adc-results).
