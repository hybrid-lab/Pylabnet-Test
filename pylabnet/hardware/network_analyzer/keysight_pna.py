"""Driver for Keysight PNA / PNA-X vector network analyzers (e.g. N5245B) over LAN (VISA).

The driver uses one channel of the analyzer (channel 1 by default, set in the device
config). configure_sweep() replaces that channel's measurements with one per requested
S-parameter (named pylabnet_CH<channel>_<S>), shows them in window 1, and puts the
channel on hold. start_sweep() then takes `n_average` sweeps (sweep averaging) and holds
again; sweep_done() says when they are over, and read_data() returns the complex
S-parameters.

The data are what the analyzer calls SDATA: complex, with whatever calibration is on
for the channel (calibration_state() says which). A calibration made on the front panel
for this channel stays in use as long as the sweep settings match it, or the analyzer
can interpolate it.

Speed (timed on the N5245B, 2026-12-03): data and calibration state are read by
measurement number (CALC:MEAS<n>:...), never by selecting the trace: selecting makes the
analyzer redraw it as the active trace, ~75 ms per trace, while reading 4 traces of
1001 points by number takes ~5 ms. configure_sweep() only deletes and remakes the
measurements when they differ from what is asked (~0.5 s, several s at 100k points);
otherwise it just re-sends the sweep settings (~20 ms).

SCPI commands are from the Keysight PNA/PNA-X programming guide (firmware A.19).
"""

import numpy as np
from pyvisa import ResourceManager, VisaIOError

from pylabnet.utils.logging.logger import LogHandler

# Measurement names this driver gives its measurements on the analyzer
NAME_PREFIX = 'pylabnet'


class Driver:

    def __init__(self, device_id, channel=1, logger=None):
        """Connect to the analyzer.

        :param device_id: (str) VISA address, e.g. 'TCPIP0::192.168.0.121::hislip0::INSTR'
        :param channel: (int) analyzer channel the driver uses
        :param logger: instance of LogClient
        """
        self.log = LogHandler(logger=logger)
        self.channel = int(channel)
        self.rm = ResourceManager()
        try:
            self.device = self.rm.open_resource(device_id)
        except VisaIOError:
            self.log.error(f'Could not open {device_id}. Is the analyzer on and on the network?')
            raise
        self.device.timeout = 20000  # ms; long enough for setup commands and big data transfers
        self.idn = self.device.query('*IDN?').strip()
        self.log.info(f'Connected to {self.idn}')

        # Clear old errors, so later checks report only what we cause
        self.device.write('*CLS')
        # Binary data transfer: 64-bit floats, little-endian (as the PC)
        self.device.write('FORM:DATA REAL,64')
        self.device.write('FORM:BORD SWAP')

        self.n_ports = int(self.device.query('SYST:CAP:HARD:PORT:INT:COUN?'))
        self.f_min = float(self.device.query('SYST:CAP:FREQ:MIN?'))
        self.f_max = float(self.device.query('SYST:CAP:FREQ:MAX?'))
        self.measurements = {}     # S-parameter -> measurement name on the analyzer
        self.mnums = {}            # S-parameter -> measurement number on the analyzer
        self.n_average = 1         # sweeps per measurement, set by configure_sweep()

    # ---------------------------------------------------------------------------------
    # Information
    # ---------------------------------------------------------------------------------

    def get_info(self):
        """dict: identity, number of ports, frequency range (Hz), channel used."""
        return dict(idn=self.idn, n_ports=self.n_ports, f_min_hz=self.f_min, f_max_hz=self.f_max,
                    channel=self.channel)

    def get_errors(self):
        """Empty the analyzer's error queue; list of the error strings in it."""
        errors = []
        for _ in range(50):
            reply = self.device.query('SYST:ERR?').strip()
            if reply.startswith('+0') or reply.startswith('0'):
                break
            errors.append(reply)
        return errors

    def get_sweep_time(self):
        """Time of one sweep in one direction, in s, as the analyzer estimates it."""
        return float(self.device.query(f'SENS{self.channel}:SWE:TIME?'))

    def calibration_state(self):
        """dict: calibration set of the channel ('' if none), interpolation on/off, and
        {S-parameter: True if that measurement is corrected}."""
        ch = self.channel
        cal_set = self.device.query(f'SENS{ch}:CORR:CSET:ACT? NAME').strip().strip('"')
        if cal_set.lower().startswith('no cal'):
            cal_set = ''
        corrected = {s: self.device.query(f'CALC{ch}:MEAS{m}:CORR:STAT?').strip() in ('1', 'ON')
                     for s, m in self.mnums.items()}
        interpolation = self.device.query(f'SENS{ch}:CORR:INT?').strip() in ('1', 'ON')
        return dict(cal_set=cal_set, interpolation=interpolation, corrected=corrected)

    # ---------------------------------------------------------------------------------
    # Setup
    # ---------------------------------------------------------------------------------

    def configure_sweep(self, start_hz, stop_hz, n_points, power_dbm, ifbw_hz, n_average, sparams):
        """Set up a linear frequency sweep on the channel and the measurements for it.
        The channel is left on hold: nothing is measured until start_sweep().

        :param start_hz, stop_hz: (float) frequency range, Hz
        :param n_points: (int) points per sweep
        :param power_dbm: (float) source power at every port, dBm
        :param ifbw_hz: (float) IF bandwidth, Hz (the analyzer picks its nearest allowed value)
        :param n_average: (int) sweeps averaged; 1 = no averaging
        :param sparams: list of S-parameters, e.g. ['S11', 'S21']
        :return: dict of the settings as the analyzer reports them
        """
        ch = self.channel
        start_hz, stop_hz, power_dbm, ifbw_hz = float(start_hz), float(stop_hz), float(power_dbm), float(ifbw_hz)
        n_points, n_average = int(n_points), int(n_average)
        sparams = [s.upper() for s in sparams]

        # Check everything before changing anything on the analyzer
        if not self.f_min <= start_hz < stop_hz <= self.f_max:
            raise ValueError(f'Frequencies must satisfy {self.f_min:g} <= start < stop <= {self.f_max:g} Hz, '
                             f'not {start_hz:g} to {stop_hz:g} Hz')
        if not 1 <= n_points <= 100001:
            raise ValueError(f'Number of points must be 1 to 100001, not {n_points}')
        if n_average < 1:
            raise ValueError(f'Averages must be >= 1, not {n_average}')
        p_min = float(self.device.query(f'SOUR{ch}:POW1? MIN'))
        p_max = float(self.device.query(f'SOUR{ch}:POW1? MAX'))
        if not p_min <= power_dbm <= p_max:
            raise ValueError(f'Power must be {p_min:g} to {p_max:g} dBm, not {power_dbm:g} dBm')
        if not sparams:
            raise ValueError('Choose at least one S-parameter')
        valid = {f'S{i}{j}' for i in range(1, self.n_ports + 1) for j in range(1, self.n_ports + 1)}
        bad = [s for s in sparams if s not in valid]
        if bad:
            raise ValueError(f'{bad} not valid on a {self.n_ports}-port analyzer: use {sorted(valid)}')

        # Stop the channel sweeping while it is set up
        self.device.write(f'SENS{ch}:SWE:MODE HOLD')

        # Sweep: linear in frequency
        self.device.write(f'SENS{ch}:SWE:TYPE LIN')
        self.device.write(f'SENS{ch}:FREQ:STAR {start_hz}')
        self.device.write(f'SENS{ch}:FREQ:STOP {stop_hz}')
        self.device.write(f'SENS{ch}:SWE:POIN {n_points}')
        self.device.write(f'SENS{ch}:BWID {ifbw_hz}')
        # Same power on every port
        self.device.write(f'SOUR{ch}:POW:COUP ON')
        self.device.write(f'SOUR{ch}:POW1 {power_dbm}')

        # Averaging: average n_average whole sweeps, point by point
        self.n_average = n_average
        if n_average > 1:
            self.device.write(f'SENS{ch}:AVER:MODE SWEEP')
            self.device.write(f'SENS{ch}:AVER:COUN {n_average}')
            self.device.write(f'SENS{ch}:AVER:STAT ON')
        else:
            self.device.write(f'SENS{ch}:AVER:STAT OFF')

        # Sweeps start as soon as they are asked for (no external trigger)
        self.device.write('TRIG:SOUR IMM')

        # Make the measurements, unless the channel already has exactly these
        if not self._have_measurements(sparams):
            self._make_measurements(sparams)

        # Wait until the analyzer has applied it all, then report what it is really using
        self.device.query('*OPC?')
        errors = self.get_errors()
        if errors:
            self.log.warn(f'Analyzer errors during setup: {errors}')
        settings = dict(
            start_hz=float(self.device.query(f'SENS{ch}:FREQ:STAR?')),
            stop_hz=float(self.device.query(f'SENS{ch}:FREQ:STOP?')),
            n_points=int(self.device.query(f'SENS{ch}:SWE:POIN?')),
            power_dbm=float(self.device.query(f'SOUR{ch}:POW1?')),
            ifbw_hz=float(self.device.query(f'SENS{ch}:BWID?')),
            n_average=n_average,
            sparams=sparams,
            sweep_time_s=self.get_sweep_time(),
            errors=errors,
        )
        self.log.info(f'Sweep set up: {settings}')
        return settings

    def configure_cw(self, freq_hz, n_points, power_dbm, ifbw_hz, sparams):
        """Set up CW (single-frequency) measurement: the analyzer sits at `freq_hz` and one
        start_sweep() takes `n_points` readings in time at that frequency, so read_data()
        returns n_points complex values of each S-parameter (average them for one number).
        The channel is left on hold; configure_sweep() puts it back to a frequency sweep.

        :param freq_hz: (float) the CW frequency, Hz
        :param n_points: (int) readings per start_sweep()
        :param power_dbm: (float) source power at every port, dBm
        :param ifbw_hz: (float) IF bandwidth, Hz (each reading takes about 1 / IF bandwidth)
        :param sparams: list of S-parameters, e.g. ['S21']
        :return: dict of the settings as the analyzer reports them
        """
        ch = self.channel
        freq_hz, power_dbm, ifbw_hz, n_points = float(freq_hz), float(power_dbm), float(ifbw_hz), int(n_points)
        sparams = [s.upper() for s in sparams]
        if not self.f_min <= freq_hz <= self.f_max:
            raise ValueError(f'Frequency must be {self.f_min:g} to {self.f_max:g} Hz, not {freq_hz:g} Hz')
        if not 1 <= n_points <= 100001:
            raise ValueError(f'Number of points must be 1 to 100001, not {n_points}')
        p_min = float(self.device.query(f'SOUR{ch}:POW1? MIN'))
        p_max = float(self.device.query(f'SOUR{ch}:POW1? MAX'))
        if not p_min <= power_dbm <= p_max:
            raise ValueError(f'Power must be {p_min:g} to {p_max:g} dBm, not {power_dbm:g} dBm')
        valid = {f'S{i}{j}' for i in range(1, self.n_ports + 1) for j in range(1, self.n_ports + 1)}
        if not sparams or [s for s in sparams if s not in valid]:
            raise ValueError(f'Choose S-parameters from {sorted(valid)}, not {sparams}')

        self.device.write(f'SENS{ch}:SWE:MODE HOLD')
        self.device.write(f'SENS{ch}:SWE:TYPE CW')
        self.device.write(f'SENS{ch}:FREQ:CW {freq_hz}')
        self.device.write(f'SENS{ch}:SWE:POIN {n_points}')
        self.device.write(f'SENS{ch}:BWID {ifbw_hz}')
        self.device.write(f'SOUR{ch}:POW:COUP ON')
        self.device.write(f'SOUR{ch}:POW1 {power_dbm}')
        # The readings are averaged by the caller, not by the analyzer
        self.n_average = 1
        self.device.write(f'SENS{ch}:AVER:STAT OFF')
        self.device.write('TRIG:SOUR IMM')
        if not self._have_measurements(sparams):
            self._make_measurements(sparams)
        self.device.query('*OPC?')
        errors = self.get_errors()
        if errors:
            self.log.warn(f'Analyzer errors during CW setup: {errors}')
        settings = dict(
            freq_hz=float(self.device.query(f'SENS{ch}:FREQ:CW?')),
            n_points=int(self.device.query(f'SENS{ch}:SWE:POIN?')),
            power_dbm=float(self.device.query(f'SOUR{ch}:POW1?')),
            ifbw_hz=float(self.device.query(f'SENS{ch}:BWID?')),
            sparams=sparams,
            sweep_time_s=self.get_sweep_time(),
            errors=errors,
        )
        self.log.info(f'CW set up: {settings}')
        return settings

    def _have_measurements(self, sparams):
        """True if the channel's measurements are exactly ours for `sparams`, in order
        (then they are kept, with their numbers in self.mnums)."""
        ch = self.channel
        catalog = self.device.query(f'CALC{ch}:PAR:CAT:EXT?').strip().strip('"').split(',')
        wanted = []
        for sparam in sparams:
            wanted += [f'{NAME_PREFIX}_CH{ch}_{sparam}', sparam]
        if catalog != wanted:
            return False
        self.measurements = {s: f'{NAME_PREFIX}_CH{ch}_{s}' for s in sparams}
        self._find_mnums()
        return set(self.mnums) == set(sparams)

    def _find_mnums(self):
        """Measurement number of each of our measurements, from the analyzer's list."""
        by_name = {name: s for s, name in self.measurements.items()}
        self.mnums = {}
        for m in self.device.query('SYST:MEAS:CAT?').strip().strip('"').split(','):
            if m.strip().isdigit():
                name = self.device.query(f'SYST:MEAS{int(m)}:NAME?').strip().strip('"')
                if name in by_name:
                    self.mnums[by_name[name]] = int(m)
        # Keep the order of self.measurements (the order asked for)
        self.mnums = {s: self.mnums[s] for s in self.measurements if s in self.mnums}

    def _make_measurements(self, sparams):
        """Replace the channel's measurements with one per S-parameter, shown in window 1."""
        ch = self.channel

        # Delete the measurements now on this channel; other channels are left alone.
        # The catalog is "name1,param1,name2,param2,...".
        catalog = self.device.query(f'CALC{ch}:PAR:CAT:EXT?').strip().strip('"')
        if catalog and catalog.upper() != 'NO CATALOG':
            names = catalog.split(',')[0::2]
            for name in names:
                self.device.write(f'CALC{ch}:PAR:DEL "{name}"')
        self.measurements = {}

        # Window 1 shows the traces; make it if it isn't there
        if self.device.query('DISP:WIND1:STAT?').strip() not in ('1', 'ON'):
            self.device.write('DISP:WIND1:STAT ON')
        used = self.device.query('DISP:WIND1:CAT?').strip().strip('"')
        used = {int(t) for t in used.split(',') if t.strip().isdigit()}

        trace = 1
        for sparam in sparams:
            name = f'{NAME_PREFIX}_CH{ch}_{sparam}'
            self.device.write(f'CALC{ch}:PAR:DEF:EXT "{name}","{sparam}"')
            # Next free trace number in window 1
            while trace in used:
                trace += 1
            self.device.write(f'DISP:WIND1:TRAC{trace}:FEED "{name}"')
            used.add(trace)
            self.measurements[sparam] = name
        self._find_mnums()

    # ---------------------------------------------------------------------------------
    # Measuring
    # ---------------------------------------------------------------------------------

    def rf_on(self):
        """Switch the analyzer's RF power ON (global RF output, port source power mode AUTO).
        Returns True if the RF power is on afterwards."""
        ch = self.channel
        self.device.write('OUTP ON')
        for port in range(1, self.n_ports + 1):
            self.device.write(f'SOUR{ch}:POW{port}:MODE AUTO')
        self.device.query('*OPC?')
        on = self.is_rf_on()
        self.log.info(f'RF power {"ON" if on else "still OFF"}')
        return on

    def is_rf_on(self):
        """bool: the analyzer's global RF power is on."""
        return self.device.query('OUTP?').strip() in ('1', 'ON')

    def start_sweep(self):
        """Start the averaged measurement: n_average sweeps (each in both directions if
        an S-parameter needs it), then the channel holds. Returns at once; poll
        sweep_done()."""
        ch = self.channel
        if not self.mnums:
            raise RuntimeError('No measurements: call configure_sweep() first')
        # Restart the average, so old sweeps don't count
        self.device.write(f'SENS{ch}:AVER:CLE')
        self.device.write(f'SENS{ch}:SWE:GRO:COUN {self.n_average}')
        # Take the group of sweeps; the channel goes to HOLD by itself when done
        self.device.write(f'SENS{ch}:SWE:MODE GRO')

    def sweep_done(self):
        """True once the sweeps started by start_sweep() are over."""
        return self.device.query(f'SENS{self.channel}:SWE:MODE?').strip().upper().startswith('HOLD')

    def abort(self):
        """Stop sweeping now and hold the channel."""
        self.device.write('ABOR')
        self.device.write(f'SENS{self.channel}:SWE:MODE HOLD')

    def read_data(self):
        """The measured data, as dict: 'freq_hz' (array) and one complex array per
        S-parameter. Can be read during a sweep too (gives the data so far)."""
        ch = self.channel
        if not self.mnums:
            raise RuntimeError('No measurements: call configure_sweep() first')
        data = {}
        for sparam, m in self.mnums.items():
            # SDATA: complex data, interleaved real, imaginary; by measurement number,
            # without selecting the trace (see the module docstring)
            raw = self.device.query_binary_values(f'CALC{ch}:MEAS{m}:DATA:SDATA?', datatype='d',
                                                  is_big_endian=False, container=np.array)
            data[sparam] = raw[0::2] + 1j * raw[1::2]
        data['freq_hz'] = self.device.query_binary_values(f'CALC{ch}:MEAS{m}:X?', datatype='d',
                                                          is_big_endian=False, container=np.array)
        return data

    def get_delays(self):
        """Electrical delay of each measurement, dict {S-parameter: seconds}."""
        ch = self.channel
        return {s: float(self.device.query(f'CALC{ch}:MEAS{m}:CORR:EDEL:TIME?'))
                for s, m in self.mnums.items()}

    def set_delays(self, delays):
        """Set the electrical delay of measurements, delays = {S-parameter: seconds}.
        It changes only the analyzer's screen (formatted data): read_data() (SDATA) does
        not include it (checked on the N5245B, 2026-12-10). Returns get_delays()."""
        ch = self.channel
        for s, tau in delays.items():
            if s not in self.mnums:
                raise ValueError(f'{s} is not measured (measured: {", ".join(self.mnums)})')
            self.device.write(f'CALC{ch}:MEAS{self.mnums[s]}:CORR:EDEL:TIME {float(tau)}')
        return self.get_delays()

    def autoscale_display(self):
        """Autoscale the traces in window 1 of the analyzer's screen."""
        self.device.write('DISP:WIND1:Y:AUTO')

    def close(self):
        self.device.close()
