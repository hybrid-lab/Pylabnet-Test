# OPX1000 AO skeleton

Supports direct-driver use and Pylabnet client/server integration for DataTaker.
MW-FEM slots 1/2 are declared without ports. LF-FEM slots 3/4 expose AO ports
1-8 at 1 GS/s, zero offset, amplified mode and pulse upsampling for DC pulses.

Values are volts into 50 ohms: amplified permits [-2.5, 2.5) V, direct permits
[-0.5, 0.5) V. frequency is MHz, default 0 for DC. For modulated output,
consider direct mode and mw upsampling. Amplified bandwidth is 330 MHz;
1 GS/s limits IF magnitude to <500 MHz. Envelope bandwidth also matters.
Port settings affect every element on that port.

length/gauss_sd are ns. Lengths/delays must be integers >=16, divisible by 4.
Gaussian endpoints are zero. Arbitrary samples are absolute volts, one/ns;
amplitude applies only to const/gauss. This skeleton supports 1 GS/s LF only.

```python
from pylabnet.hardware.quantum_machines.OPX1000 import Driver

opx = Driver(dummy=True)  # Config/stack building needs no QM SDK.
opx.build_stack()
element = opx.set_ao_voltage(
    "gauss", fem_slot=3, ao_channel=1, amplitude=0.2, length=100,
)
opx.delay(40, element)
opx.set_ao_voltage(element=element)
# opx.build_program() requires qm-qua but makes no connection.
```

build_stack() deep-resets generated config/counters. Reuse returned names for
successive pulses on one timeline; different elements can overlap. Use
align()/delay() between elements. Playback is finite and requires stack mode.

Set qop_ip/cluster_name in config or constructor for QOP access. Simulation:
execute(simulate=True, duration=4000), duration in ns, returns a simulator job.
It requires QOP and dummy=False. Hardware execute() waits for Done;
wait=False returns after submission. timeout is seconds and does not cancel
jobs. Successful submission consumes the stack. Another hardware submission
replaces this driver's QM and stops its job. Call close() in a finally block.
Other clients' QMs are not closed; trim the default 16 ports when sharing.

QOP runs on the controller; qm-qua is the PC package. Check compatibility first.
Current qm-qua 1.4.1 needs Python 3.10-3.14. The repo venv has 1.2.2/Python 3.8;
its dependencies are unchanged. LF acquisition, a dedicated finite pulse-train
operation, MW output and MW readout with counted loops are available (see "MW
readout, loops and sweeps"). Digital output is not implemented. Validate QOP
simulation before hardware execution.

Run offline checks from the pylabnet package directory:
`python -B -m unittest discover -s hardware/quantum_machines/tests -v`

References:
- [FEM settings](https://docs.quantum-machines.co/latest/docs/Guides/opx1000_fems/)
- [SDK releases](https://docs.quantum-machines.co/latest/docs/Releases/qm_qua_releases/)
## Pylabnet client/server and DataTaker

The integration files are network/client_server/OPX1000.py and
launchers/servers/OPX1000.py. Launcher already selects these dynamically by
type; no Launcher modification is needed. The current DataTaker config selects:

```json
{"type": "OPX1000", "config": "OPX1000"}
```

This loads configs/devices/OPX1000/OPX1000.json. device_id identifies the server.
With no ip/port pair, Launcher can discover a registered matching server or
start one locally. An ip/port pair addresses an already running Pylabnet server.
QOP connection settings still come from OPX1000Config.py; the device JSON's
ip_address field is unused. Optional dummy must be a JSON boolean.

The server uses Pylabnet's existing GenericServer/ClientBase SSL defaults
(pylabnet.pem). The server environment needs compatible qm-qua for execution;
client calls and server startup do not establish a QOP connection.

A DataTaker experiment receives the client as kwargs["OPX1000_OPX1000"].
Retrieve/store it in configure(); build and execute sequences in experiment():

```python
def configure(**kwargs):
    kwargs["dataset"].opx = kwargs["OPX1000_OPX1000"]

def experiment(**kwargs):
    opx = kwargs["dataset"].opx
    opx.build_stack()
    element = opx.set_ao_voltage(
        "const", fem_slot=3, ao_channel=1, amplitude=0.1, length=1000,
    )
    info = opx.execute(simulate=True, duration=4000)
    samples = opx.get_simulated_samples()
    # samples["con1"]["analog"]["3-1"] is an ordinary list of values.
    # samples["con1"]["analog_sampling_rate"]["3-1"] gives samples/second.
    kwargs["dataset"].log.info("Simulation job: " + info["job_id"])
    kwargs["thread"].running = False  # Finish this one-shot test.
```

This illustrates client access; a complete DataTaker script also needs
INIT_DICT and define_dataset(), and may plot the returned simulated waveform.
For MW spectroscopy (loops, swept frequencies and amplitudes, demodulated
readout), see "MW readout, loops and sweeps".

Client methods: build_stack(), create_new_ao_elem(), set_ao_voltage(), delay(),
align(), execute(), get_config(), get_status(), get_simulated_samples(), close().
Units match the driver. execute() returns {"job_id": ..., "simulated": ...};
QM jobs/programs remain on the server. For wait=False, poll get_status().
get_config() is an independent snapshot. build_program() is a local-driver API.

The driver/stack is shared by all clients: use one experiment at a time per
device server. Closing a client connection leaves the driver available.
client.close() releases the shared driver's QM resources while keeping the
Pylabnet server running. close_server() releases resources and shuts down the
device server process. A hardware wait timeout leaves the submitted job active;
get_status() remains available afterward.

## LF verification experiments

Select either new file from the existing DataTaker experiment list:

- scripts/test_scripts/opx1000_snspd_dark_counts.py
- scripts/test_scripts/opx1000_lf_pulse_train.py

Restart the OPX1000 device server after updating its driver/RPC code, so the
running process loads the new methods. Use the repository virtual environment.
Each script is one-shot: Configure, then Run. There is no SNSPD bias control.

The input experiment now displays RAW WAVEFORMS ONLY. The existing filename
opx1000_snspd_dark_counts.py is retained, but it performs no threshold counting
or bias control. Its main plot is replaced with the latest ADC trace on each
refresh. There are no count-rate, accumulated-count, or threshold plots.

Defaults: LF slot 3, input 1, 10 seconds of viewing, a 10000 ns trace per
capture, and a 0.2 s pause between captures. The viewing interval begins after
the first completed capture; initial connection/compilation can add startup
time. Each capture is a separate short 1 GS/s acquisition, maximum 16000 ns.
There are unrecorded gaps between captures. This is NOT a continuous 10-second
waveform recording. RPC/compilation/fetch time adds to the pause, and an
in-flight capture can finish after the viewing deadline.

The x-axis is time within the latest capture in ns; the y-axis is raw ADC code,
not calibrated connector voltage. The plot refreshes while the run is active.
Stop prevents additional captures and cancels an active job when it is polled.
The saved dataset contains only the latest capture, not every trace seen during
the viewing interval. Metadata records capture count, requested/actual viewing
time and summed capture live time, explicitly marking the run non-continuous.

Inputs 1/2 on LF slots 3/4 are configured at 1 GS/s, zero offset, 0 dB gain.
Input-only measurement elements have no AO or physical digital-output mapping.
An internal pulse digital_marker gates the ADC. The base hardware config still
declares LF AO ports with their configured offsets. Default input range is
+/-0.5 V into 50 ohms; keep the conditioned SNSPD signal within its specification.
A short untriggered capture may contain no detector pulses at a low dark rate.

The driver's count_ai_pulses() API remains available for future counting work.
It is not called by this waveform-viewing experiment.

The pulse-train experiment defaults to simulate=1. Set simulate=0 to emit the
finite train on an LF AO, with the displayed voltage into a 50-ohm load. Length
and period are ns; both must be divisible by 4 and at least 16. The low interval
must be zero or at least 16 ns. pulse_count repetitions, including the final
low interval, are emitted in a QUA strict-timing loop. Requested duration is
pulse_count * period_ns. QOP compilation will reject unsupported strict timing.
Simulation is truncated to the selected preview duration (max 1e6 ns).
For hardware runs, the plot is an ideal commanded preview, not an acquired
output measurement. Use an oscilloscope to check the physical waveform.

## Continuous pulse capture (dark counts)

scripts/test_scripts/opx1000_lf_pulse_capture.py watches an LF input for the
whole run in back-to-back 16 us blocks. In each block the OPX counts threshold
crossings (time tagging) and sums the signal into bin_ns bins. Only a block
with a pulse, plus the block after it, leaves the OPX, so memory grows with
the number of pulses, not with run time (~32 kB per block at 4 ns bins).
Every block's start time is also sent out: dead time between blocks is
measured and shown as breaks in the timeline, never as 0.

Plots update while it runs: a timeline of the whole run (spikes when zoomed
out, recorded waveforms below ~200 us), the latest pulse, all pulses overlaid
with their mean, and the pulse rate. Saved: recorded blocks, block times and
counts, every arrival time, aligned pulse waveforms, and the gaps.
zero_filled() in the script rebuilds the 0-filled signal for any time range.
Runs are limited to 600 s for now, because the block start times (~62,500 per
second) stay on the QM server until the job ends.

Choose threshold and polarity from a light-on opx1000_lf_time_trace.py run.
Waveform values are the OPX's integrated signal per bin, not volts.

Not yet checked on hardware: that QOP accepts time tagging and sliced
integration in one measure, the dead time per block and after a sent block,
that bin_ns = 4 x samples_per_chunk, and the tag and timestamp units (the
reader tells ns from 4 ns cycles by the block spacing and records which).

Additional client methods:
- capture_ai_pulses(ai_channel, num_blocks, threshold_adc=..., polarity=...,
  bin_ns=..., fem_slot=...): queue the block loop above.
- get_capture_update(label="capture"): pulses, gaps and progress since the
  last call; works while the job runs.
- get_ai_voltage(ai_channel, length=..., fem_slot=..., label=...): queue raw ADC.
- count_ai_pulses(ai_channel, num_windows, window_ns=..., threshold_adc=...,
  polarity="Above"/"Below", max_tags=..., fem_slot=...): queue threshold counts.
- get_results(): fetch completed ADC/count streams as dictionaries/lists.
- pulse_train(ao_channel, pulse_count, period_ns, amplitude=..., length=...,
  fem_slot=...): queue a hardware-timed constant-pulse train.

SDK construction/config checks are not QOP compilation or hardware validation.
Time-tagging/gap behavior and polarity must be checked on the target system.
References:
- [ADC streaming](https://docs.quantum-machines.co/latest/docs/Guides/stream_proc/#streaming-raw-adc-results)
- [Time tagging](https://docs.quantum-machines.co/latest/docs/Guides/features/#time-tagging)
- [Operation timestamps](https://docs.quantum-machines.co/latest/docs/Guides/features/#timestamp-stream)
- [LF input specifications](https://docs.quantum-machines.co/latest/docs/Hardware/OPX1000_hardware/#lf-fem)

## MW readout, loops and sweeps

Written for the X-band spectroscopy in atoms-circuits-scripts
(atoms_circuits_lib/xband/opx_plan.py turns its plans into these calls), but
general. Every MW port is checked against the allowlist mw_output_limits in
OPX1000Config.py: every MW port not listed there is refused. It lists the
X-band ports (slot 1 outputs 1 and 4); give each port a frequency window and
max_power_dbm per (MW slot, output port). The
window must hold upconverter - |IF| to upconverter + |IF| of every tone (both
sidebands), for every swept IF. The simulator is checked the same way. A
full_scale_power_dbm above a port's max_power_dbm is refused whatever the
amplitude.

- create_new_mw_readout_elem(mw_channel, ai_channel, fem_slot=..., band=...,
  upconverter_frequency_hz=..., downconverter_frequency_hz=None (= the
  upconverter), if_frequency_hz=0, full_scale_power_dbm=-11, fs_amplitude=0.1,
  length=..., time_of_flight=28, gain_db=0, upconverter=1): an element with a
  constant "readout" measurement pulse on MW output mw_channel, read on MW input
  ai_channel (1 or 2) of the same FEM. time_of_flight is ns, >= 28 and a
  multiple of 4; gain_db is 0..32. The input gets the output's band; input 1
  also shares its band with output 1, and input 2 with output 8. Input settings
  must agree within a stack. Like create_new_mw_elem, it returns the element name.
- loop_start(count, label=None, average=False) ... loop_end(): a counted QUA
  for loop. average=True makes it the averaging loop of the measurements inside
  it: their results are averaged over it, not kept per iteration. It must be
  the outermost or the innermost loop around them.
- set_mw_frequency(element, if_frequency_hz, loop=None): set the IF now, or,
  with a list and the label of an open loop, one IF per iteration of that loop
  (a QUA array). Every value is checked against the band and the allowlist.
- play_mw(element, amplitude_scale=1.0, loop=None): play the element's pulse
  scaled by amp(); a list and a loop label scale per iteration. |scale| <= 1:
  the pulse's own amplitude is the largest that is played.
- measure_mw(element, label, amplitude_scale=1.0, loop=None, raw=False): play
  the readout pulse and demodulate it (I and Q, QUA integer-weight units), or,
  with raw=True, record the averaged ADC trace (raw only inside the averaging
  loop). get_results()[label] holds "I" and "Q" as nested lists shaped by the
  non-averaging loops around the measurement (outermost first), or "trace", a
  list of complex samples (I + iQ at the IF, 1 GS/s).
- execute(simulate=True, loopback=[(out slot, out port, in slot, in port)],
  loopback_latency_ns=...): the simulator's inputs are silent unless a loopback
  connects an output to them. Simulated MW results can be fetched with
  get_results(); simulated LF acquisitions cannot.
- halt(): stop this client's running hardware job now (its QM is kept).
- get_program_text(): the last submitted program as QUA text, for records.

A chunk longer than one pylabnet call (300 s): execute(wait=False), then poll
get_status() until "Done" before get_results().

```python
opx.build_stack()
ro = opx.create_new_mw_readout_elem(1, 2, fem_slot=1, band=2,
    upconverter_frequency_hz=7.0e9, if_frequency_hz=140e6, fs_amplitude=0.05,
    length=4000, time_of_flight=280)
opx.loop_start(1000, label="avg", average=True)
opx.loop_start(101, label="f")
opx.set_mw_frequency(ro, [int(130e6 + 2e5 * k) for k in range(101)], loop="f")
opx.measure_mw(ro, "s21")
opx.delay(8000, [ro])
opx.loop_end()
opx.loop_end()
opx.execute(simulate=True, duration=500000, loopback=[(1, 1, 1, 2)])
iq = opx.get_results()["s21"]  # {"I": [101 values], "Q": [...], ...}
```

Not yet checked on hardware: the demodulated amplitude units on the MW-FEM
(the X-band toolkit assumes the OPX+ 4096 / length_ns convention) and the
time-of-flight minimum on another QOP version.
