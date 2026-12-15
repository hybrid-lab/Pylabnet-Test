"""Driver for the SRS DC205 precision DC voltage source (USB serial port or RS-232),
used as a current source for a coil: the voltage drives the coil through a series
resistor, so the coil current is I = V / R_series (the coil itself is superconducting
and adds no resistance).

Commands are from the DC205 manual, chapter 4 (https://www.thinksrs.com/downloads/pdfs/manuals/DC205m.pdf).

Safety, in this file and not in settings:
- MAX_CURRENT_A caps the current the driver accepts (a constant: raise it only if the coil
  allows). The driver refuses anything above it.
- The range is fixed to +-10 V at connect, so the voltage never needs a range change
  (the DC205 refuses RNGE while the output is on).
- Moves go in small steps (ramp_to_current), so the coil current never jumps.
- VOLT? returns the setting, not a measurement ("no actual measurement of output
  voltage is ever performed by the DC205"), so get_current() is the commanded current.
- close() leaves the output exactly as it is: a flux bias must stay while no program runs.
  Use park() to ramp to a current and, if wanted, switch the output off.
"""

import time

import serial

from pylabnet.utils.logging.logger import LogHandler

# Highest coil current the driver accepts, in A. Fig. 2 of the TWPA datasheet (SW2511031D)
# maps -4..+4 mA, with the operating point at 1.90 mA.
MAX_CURRENT_A = 5e-3
# Resistor in series with the coil, in ohm (the lab uses 1 kOhm); can be given to Driver
DEFAULT_SERIES_RESISTANCE_OHM = 1000.0
# Range the driver uses: RANGE10 = +-10 V (6.5 digits: 1 uV steps, i.e. 1 nA through 1 kOhm)
RANGE = 'RANGE10'
RANGE_LIMIT_V = 10.0

# Ramp defaults: size of one step (A) and wait after each step (s)
RAMP_STEP_A = 50e-6
RAMP_DWELL_S = 0.05


class Driver:

    def __init__(self, com_port, series_resistance_ohm=DEFAULT_SERIES_RESISTANCE_OHM, baud=115200, logger=None):
        """Open the serial port and check that a DC205 answers.

        Changes to the instrument at connect: response termination LF and numeric token
        replies (TERM LF, TOKN OFF), and the range +-10 V, which is set only while the
        output is off. The output state, the voltage and the isolation (ground/float) are
        left as they are.

        :param com_port: (str) e.g. 'COM7'. The USB port is fixed at 115200 baud; the
            RS-232 DB-9 is 9600 by default
        :param series_resistance_ohm: (float) resistor between the DC205 and the coil
        :param baud: (int) 115200 for USB, 9600 for RS-232
        :param logger: instance of LogClient
        """
        self.log = LogHandler(logger=logger)
        if series_resistance_ohm <= 0:
            raise ValueError('series_resistance_ohm must be > 0')
        self.resistance = float(series_resistance_ohm)
        try:
            self.port = serial.Serial(com_port, baudrate=baud, bytesize=8, parity='N', stopbits=1, timeout=2.0)
        except serial.SerialException:
            self.log.error(f'Could not open {com_port}. Is the DC205 on, plugged in, and not open in another program?')
            raise
        # Discard anything left over, then make every reply a number ending in LF
        self.port.reset_input_buffer()
        self._write('TERM LF')
        self._write('TOKN OFF')
        self.port.reset_input_buffer()
        self.idn = self._query('*IDN?')
        if 'DC205' not in self.idn:
            self.port.close()
            msg = f'{com_port} answered {self.idn!r}, which is not a DC205'
            self.log.error(msg)
            raise RuntimeError(msg)
        self.log.info(f'Connected: {self.idn}; series resistor {self.resistance:g} ohm, '
                      f'current limit {MAX_CURRENT_A * 1e3:g} mA')
        # +-10 V range. RNGE is refused while the output is on, so only change it when off.
        if int(float(self._query('RNGE?'))) != 1:
            if self.is_output_on():
                msg = 'The DC205 output is on in another range; switch it off (or to the +-10 V range) first'
                self.log.error(msg)
                raise RuntimeError(msg)
            self._write(f'RNGE {RANGE}')
        self._check_scan_idle()

    # --- low level ---

    def _write(self, command):
        self.port.write((command + '\n').encode('ascii'))

    def _query(self, command):
        self.port.reset_input_buffer()
        self._write(command)
        reply = self.port.readline().decode('ascii', errors='replace').strip()
        if not reply:
            raise TimeoutError(f'No reply from the DC205 to {command!r}')
        return reply

    def _check_scan_idle(self):
        """The VOLT command is refused while a scan is armed or running; the driver doesn't use scans."""
        if int(float(self._query('SCAA?'))) != 0:
            self.log.warn('The DC205 has a scan armed or running (SCAA); cancelling it')
            self._write('SCAA IDLE')

    def _check_errors(self, what):
        """Raise if the DC205 reports a command or execution error since the last check."""
        lcme = int(float(self._query('LCME?')))
        lexe = int(float(self._query('LEXE?')))
        if lcme or lexe:
            msg = f'DC205 error after {what}: last command error {lcme}, last execution error {lexe}'
            self.log.error(msg)
            raise RuntimeError(msg)

    # --- conversions and limits ---

    def voltage_for(self, current_a):
        return current_a * self.resistance

    def current_for(self, voltage_v):
        return voltage_v / self.resistance

    def _check_current(self, current_a):
        if abs(current_a) > MAX_CURRENT_A:
            msg = (f'Refusing {current_a * 1e3:g} mA: above the {MAX_CURRENT_A * 1e3:g} mA limit '
                   f'(MAX_CURRENT_A in srs_dc205.py)')
            self.log.error(msg)
            raise ValueError(msg)
        if abs(self.voltage_for(current_a)) > RANGE_LIMIT_V:
            raise ValueError(f'{current_a * 1e3:g} mA needs {self.voltage_for(current_a):g} V, beyond the +-{RANGE_LIMIT_V:g} V range')

    # --- output ---

    def is_output_on(self):
        return int(float(self._query('SOUT?'))) == 1

    def output_on(self):
        """Switch the output on at its present voltage setting (the range is +-10 V, so no interlock is needed)."""
        self._write('SOUT 1')
        self._check_errors('SOUT 1')
        self.log.info('Output on')

    def output_off(self):
        """Switch the output off. This steps the coil current to zero at once: use park() to ramp first."""
        self._write('SOUT 0')
        self.log.info('Output off')

    def is_overloaded(self):
        """True if the DC205 reports an output overload (OVLD?)."""
        return int(float(self._query('OVLD?'))) == 1

    # --- voltage and current ---

    def get_voltage(self):
        """Commanded voltage in V (the DC205 never measures it)."""
        return float(self._query('VOLT?'))

    def get_current(self):
        """Commanded coil current in A = voltage / series resistance."""
        return self.current_for(self.get_voltage())

    def set_current(self, current_a):
        """Jump to `current_a` at once. Refused above MAX_CURRENT_A. For anything but a tiny change, use ramp_to_current."""
        self._check_current(current_a)
        self._write(f'VOLT {self.voltage_for(current_a):.7f}')
        self._check_errors(f'VOLT for {current_a * 1e3:g} mA')

    def ramp_to_current(self, target_a, step_a=RAMP_STEP_A, dwell_s=RAMP_DWELL_S, should_stop=None):
        """Move to `target_a` in steps of at most `step_a`, waiting `dwell_s` after each.

        :param should_stop: optional callable; if it returns True the ramp stops where it is
        :return: the current reached, in A
        """
        self._check_current(target_a)
        if step_a <= 0:
            raise ValueError('step_a must be > 0')
        now = self.get_current()
        n = max(1, int(abs(target_a - now) / step_a + 0.999999))
        for i in range(1, n + 1):
            if should_stop is not None and should_stop():
                self.log.warn(f'Ramp stopped at {self.get_current() * 1e3:g} mA')
                break
            self.set_current(now + (target_a - now) * i / n)
            if i < n:
                time.sleep(dwell_s)
        return self.get_current()

    def park(self, current_a=0.0, switch_off=False, **ramp_kwargs):
        """Ramp to `current_a` (default 0) and optionally switch the output off."""
        reached = self.ramp_to_current(current_a, **ramp_kwargs)
        if switch_off:
            self.output_off()
        return reached

    def get_info(self):
        return dict(idn=self.idn, series_resistance_ohm=self.resistance, max_current_a=MAX_CURRENT_A,
                    output_on=self.is_output_on(), voltage_v=self.get_voltage(), current_a=self.get_current(),
                    overload=self.is_overloaded(), isolation=int(float(self._query('ISOL?'))))

    def close(self):
        """Close the port. The output and its voltage are left as they are."""
        self.port.close()
