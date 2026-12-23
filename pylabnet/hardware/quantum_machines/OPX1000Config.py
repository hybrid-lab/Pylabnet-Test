"""The one hardware config of the B167 OPX1000, used by its one driver (OPX1000.py).

Chassis (queried 2026-12-21, QOP 3.8.1): MW-FEMs in slots 1 and 2, LF-FEMs in slots 3
and 4. No SDK imports, connections, directory creation, or experiment-specific elements.
See OPX1000_README.md before connecting to hardware.
"""

# Quantum Machines endpoint, separate from Pylabnet RPC addressing. No cluster name:
# the gateway connects without one (and rejects "Cluster_1").
qop_ip = "192.168.0.188"
cluster_name = None

default_controller = "con1"

# What each slot is for. Jobs claim whole slots (see OPX1000.ModuleLock), so jobs for
# different roles can run side by side, but two jobs can't share a slot.
ATOM_CLOCK_SLOT = 3   # LF-FEM: digital output 1 = clock to the NI cards (atoms-circuits-scripts)
SNSPD_SLOT = 4        # LF-FEM: inputs 1-2 = SNSPD pulses (photon counting, time tagging)
XBAND_MW_SLOT = 1     # MW-FEM: X-band qubit drive and readout
MMWAVE_MW_SLOT = 2    # MW-FEM: outputs 6/7 = I/Q to the mm-wave upconverter, input 1 = downconverter

default_fem_slot = ATOM_CLOCK_SLOT  # LF slot used when a call names none
default_length = 100  # ns
default_frequency = 0.0  # MHz; zero produces an unmodulated/DC envelope.
default_amplitude = 0.1  # V into a 50-ohm load

# DC offset (V) for individual LF analog inputs, keyed by (slot, input port); inputs not
# listed use 0.0. Each input's offset should be recalibrated whenever its gain_db changes.
# Quantum Machines' recipe: new offset = old offset - (mean raw code at 0 V input) / 4096.
# Measure the 0 V reading with a 50 ohm terminator on the input (nothing driving it), not
# with a loopback: a loopback also includes the output's own DC error.
# (3, 1): NOT SET. The 2026-11-12 loopback (slot 3 output 1 -> input 1, gain_db 0) read 0 V
#   as about -117.4 codes (which would mean +0.0287 V here), but that loopback can't tell
#   whether the offset is input 1's or output 1's; check with a terminator first.
input_offsets_v = {
}

# LF analog input gain: a preamp in front of the ADC. +20 dB makes the range at the connector
# 10 times smaller (+-0.5 V at 0 dB, +-50 mV at 20 dB) and lowers the noise the ADC adds.
# The damage limit does not change with it: 0.5 V (+4 dBm) at the connector.
lf_input_gain_db_range = (-3, 29)  # integer dB
default_input_gain_db = 0


# ----------------------------------------------------------------------------------------
# MW-FEM (slots 1 and 2): outputs, and inputs for readout (Driver.create_new_mw_readout_elem).
# ----------------------------------------------------------------------------------------
# Hardware facts, from Quantum Machines' docs (OPX1000 FEMs guide, QM docs v1.2.6, and
# OPX1000 hardware specifications, v1.4.1). The driver uses them as absolute limits.
mw_slots = (1, 2)
mw_output_ports = range(1, 9)
mw_bands_hz = {  # band: (lowest Hz, highest Hz). Bands overlap on purpose.
    1: (50e6, 5.5e9),
    2: (4.5e9, 7.5e9),
    3: (6.5e9, 10.5e9),
}
mw_full_scale_power_dbm_range = (-11, 16)  # integer dBm, 1 dB steps (QOP >= 3.3)
# Output pairs that must share a band (or be bands 1 and 3).
mw_coupled_output_pairs = ((2, 3), (4, 5), (6, 7))
# MW inputs (readout). Each input shares its band with one output: (output, input) pairs.
mw_input_ports = (1, 2)
mw_coupled_output_input_pairs = ((1, 1), (8, 2))
mw_input_gain_db_range = (0, 32)  # integer dB (MW-FEM spec sheet, QOP 3.8)
min_time_of_flight_ns = 28  # QOP 3.8 refuses less; must also be a multiple of 4 ns
tagging_time_of_flight_ns = 40  # default for time tagging, where QM's docs ask for at least 36 ns
# QM's docs do not state the largest allowed MW intermediate frequency. This is a
# conservative driver cap, not a documented hardware number.
mw_max_abs_if_hz = 400e6

# MW SAFETY ALLOWLIST -- READ BEFORE EDITING.
# The driver refuses ALL microwave output unless the (slot, output port) is listed here.
# Each entry says what may safely reach whatever is connected to that port:
#   min_frequency_hz / max_frequency_hz: every frequency the port will emit -- the
#       upconverter (LO) frequency itself, which leaks even with no pulse playing,
#       and LO - |IF| .. LO + |IF| -- must lie inside this window.
#   max_power_dbm: highest peak power (dBm into 50 ohm) a pulse may reach. A pulse's peak
#       is full_scale_power_dbm + 20*log10(peak |I + jQ|). full_scale_power_dbm itself
#       may not exceed this either (or must be -11, the hardware minimum, if this is lower).
# Set these from the datasheet of the device on that port, include any amplifiers or
# attenuators in between, and leave a margin. Remove the entry when the device is removed.
# Example (NOT enabled):
#   (1, 1): {"min_frequency_hz": 4.0e9, "max_frequency_hz": 4.5e9, "max_power_dbm": -20},
mw_output_limits = {
    # 2026-12-22: nothing is connected to the MW-FEMs (only the atom clock, an LF digital
    # output, is wired), so no MW output is enabled. Add an entry for whatever is connected
    # (e.g. the scope or spectrum analyzer, with its input rating) before playing MW.
    #
    # X-band toolkit (atoms-circuits-scripts, xband_config/wiring.yaml and limits.yaml), MW-FEM
    # slot 1, when its fridge chain is connected again (0 dBm = limits.yaml port_cap_dbm):
    # Readout, AO1 -> RT attenuator -> diplexer high-pass arm -> fridge: upconverter 7.0 GHz +- 400 MHz IF.
    # (1, 1): {"min_frequency_hz": 6.6e9, "max_frequency_hz": 7.4e9, "max_power_dbm": 0},
    # Qubit drive, AO4 -> LPF -> diplexer low-pass arm -> fridge: upconverters 3.4 / 3.2 GHz, +- 400 MHz IF.
    # (1, 4): {"min_frequency_hz": 2.8e9, "max_frequency_hz": 3.8e9, "max_power_dbm": 0},
    #
    # mm-wave upconverter (LabShare users/Sandesh/18-mmwave-updown-converter), MW-FEM slot 2:
    # outputs 6 (I) and 7 (Q) -> ZMIQ-653H-E+ I/Q inputs, ~6 GHz (= 41 GHz cavity - 35 GHz LO),
    # band 2; used through Driver.create_new_mw_iq_pair. Enable when cabled.
    # +10 dBm cap: the ZMIQ datasheet (LabShare 04-mmwave/hardware/Mixers/data) gives no I/Q
    # port rating; abs max is +24 dBm RF/LO and 32 mA DC, 1 dB compression +10 dBm, and the
    # converter design (CONNECTIONS.md) plans full scale +1...+10 dBm. ~15 dB conversion loss
    # at 6 GHz IF -> about -5 dBm at 41 GHz. The return path (ZMDB IF -> VLF-8400+ -> slot 2
    # input 1) must stay below -10 dBm at the OPX input: set by pads, not by this allowlist.
    # (2, 6): {"min_frequency_hz": 5.5e9, "max_frequency_hz": 6.5e9, "max_power_dbm": 10},
    # (2, 7): {"min_frequency_hz": 5.5e9, "max_frequency_hz": 6.5e9, "max_power_dbm": 10},
}


def make_config():
    """Return a fresh, independent full QUA config for the installed modules."""
    fems = {
        # MW-FEMs start with no configured ports, so opening a QM emits nothing from them.
        # Driver.create_new_mw_elem adds a port only when a pulse on it is requested,
        # and only within mw_output_limits above.
        1: {"type": "MW", "analog_outputs": {}},
        2: {"type": "MW", "analog_outputs": {}},
    }
    for slot in (3, 4):
        fems[slot] = {
            "type": "LF",
            "analog_inputs": {
                port: {"offset": input_offsets_v.get((slot, port), 0.0),
                       "gain_db": default_input_gain_db,
                       "sampling_rate": int(1e9)}
                for port in (1, 2)
            },
            "analog_outputs": {
                port: {
                    "offset": 0.0,
                    "sampling_rate": int(1e9),
                    "output_mode": "amplified",
                    "upsampling_mode": "pulse",
                }
                for port in range(1, 9)
            },
            # Digital outputs (Driver.create_new_do_elem); low unless a pulse plays.
            "digital_outputs": {port: {} for port in range(1, 9)},
        }

    return {
        "version": 1,
        "controllers": {
            default_controller: {"type": "opx1000", "fems": fems},
        },
        "elements": {},
        "pulses": {},
        "waveforms": {},
    }


# Convenient editable template. Drivers deep-copy it; never mutate this globally.
config = make_config()
