"""Driver for the SRS DC205 precision DC voltage source (USB serial port or RS-232), used as
a small current source: the voltage drives a superconducting load through a series resistor,
so I = V / R_series.

One driver serves every load. What differs between loads is in USES below; pick one with
Driver(com_port, use='twpa') or use='snspd', or "use" in configs/devices/srs_dc205/*.json.
To bias something new, add an entry to USES and a config file.

Commands are from the DC205 manual, chapter 4 (https://www.thinksrs.com/downloads/pdfs/manuals/DC205m.pdf).

Safety, in this file and not in settings:
- Each use has its own highest current, and the driver refuses anything above it.
- Each use has one voltage range, fixed at connect. The DC205 refuses RNGE while the output is
  on, so connecting for one use while the output is on for another is refused, not changed.
- Moves go in small steps (ramp_to_current), so the current never jumps.
- VOLT? returns the setting, not a measurement ("no actual measurement of output
  voltage is ever performed by the DC205"), so get_current() is the commanded current. It is
  the real one only while the load is superconducting: a latched SNSPD carries less.
- close() leaves the output exactly as it is: a bias must stay while no program runs.
  Use park() to ramp to a current and, if wanted, switch the output off.

The driver cannot tell what is wired to the DC205: check that before choosing the use.
"""

import time
from dataclasses import dataclass

import serial

from pylabnet.utils.logging.logger import LogHandler


@dataclass(frozen=True)
class Use:
    """Limits and habits for one kind of load."""
    load: str                       # what the current goes through, for messages
    max_current_a: float            # highest current the driver accepts
    series_resistance_ohm: float    # default series resistor; a config can give the real one
    range_v: int                    # DC205 range: 1, 10 or 100 (100 V needs the interlock)
    ramp_step_a: float              # default size of one ramp step
    ramp_dwell_s: float             # default wait after each step
    switch_at_zero: bool            # True: the output is only ever switched on or off at 0 V


USES = {
    # Flux coil of the TWPA. Fig. 2 of its datasheet (SW2511031D) maps -4..+4 mA, with the
    # operating point at 1.90 mA. Switched on at whatever voltage is set, as the scans expect.
    'twpa': Use('TWPA coil', max_current_a=5e-3, series_resistance_ohm=1000.0, range_v=10,
                ramp_step_a=50e-6, ramp_dwell_s=0.05, switch_at_zero=False),
    # One SNSPD pixel through a bias tee. JPL ran a similar array at 21 uA, with dark counts
    # rising steeply above 22 uA (Optics Express 33, 27602). The 1 V range gives finer steps,
    # and even at full scale only 0.1 mA through 10 kOhm.
    'snspd': Use('SNSPD', max_current_a=25e-6, series_resistance_ohm=10e3, range_v=1,
                 ramp_step_a=0.1e-6, ramp_dwell_s=0.02, switch_at_zero=True),
}
RANGE_CODES = {1: 0, 10: 1, 100: 2}     # RNGE? replies


class Driver:

    def __init__(self, com_port, series_resistance_ohm=None, baud=115200, logger=None, use='twpa'):
        """Open the serial port and check that a DC205 answers.

        Changes to the instrument at connect: response termination LF and numeric token
        replies (TERM LF, TOKN OFF), and the range of this use, which is set only while the
        output is off (the voltage setting then goes to 0 first). Otherwise the output state,
        the voltage and the isolation (ground/float) are left as they are.

        :param com_port: (str) e.g. 'COM7'. The USB port is fixed at 115200 baud; the
            RS-232 DB-9 is 9600 by default
        :param series_resistance_ohm: (float) resistor between the DC205 and the load (default: that of the use)
        :param baud: (int) 115200 for USB, 9600 for RS-232
        :param logger: instance of LogClient
        :param use: (str) a key of USES: what the DC205 is wired to
        """
        self.log = LogHandler(logger=logger)
        if use not in USES:
            raise ValueError(f'use must be one of {sorted(USES)}, not {use!r}')
        self.use_name, self.use = use, USES[use]
        if series_resistance_ohm is None:
            series_resistance_ohm = self.use.series_resistance_ohm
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
        self.log.info(f'Connected: {self.idn}; for the {self.use.load}, series resistor {self.resistance:g} ohm, '
                      f'current limit {self.use.max_current_a * 1e6:g} uA')
        try:
            self._fix_range()
        except Exception:
            self.port.close()
            raise
        self._check_scan_idle()

    def _fix_range(self):
        """Put the DC205 in this use's range. RNGE is refused while the output is on, so only change it when off."""
        code = RANGE_CODES[self.use.range_v]
        if int(float(self._query('RNGE?'))) == code:
            return
        if self.is_output_on():
            msg = (f'The DC205 output is on in another range than the +-{self.use.range_v} V of the {self.use.load}. '
                   f'It may be biasing something else: check what is wired, then switch it off first')
            self.log.error(msg)
            raise RuntimeError(msg)
        self._write('VOLT 0')       # a voltage left from the other use must not come back
        self._write(f'RNGE RANGE{self.use.range_v}')
        got = int(float(self._query('RNGE?')))
        if got != code:
            raise RuntimeError(f'The DC205 did not accept the +-{self.use.range_v} V range (RNGE? gives {got})')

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
        limit = self.use.max_current_a
        if not abs(current_a) <= limit:     # written this way so that nan is refused too
            msg = (f'Refusing {current_a * 1e6:g} uA: above the {limit * 1e6:g} uA limit for the {self.use.load} '
                   f'(USES in srs_dc205.py)')
            self.log.error(msg)
            raise ValueError(msg)
        if abs(self.voltage_for(current_a)) > self.use.range_v:
            raise ValueError(f'{current_a * 1e6:g} uA needs {self.voltage_for(current_a):g} V, '
                             f'beyond the +-{self.use.range_v} V range')

    # --- output ---

    def is_output_on(self):
        return int(float(self._query('SOUT?'))) == 1

    def output_on(self):
        """Switch the output on at its present voltage setting, or at 0 V if the use asks for that."""
        if self.use.switch_at_zero and not self.is_output_on():
            self.set_current(0.0)
        self._write('SOUT 1')
        self._check_errors('SOUT 1')
        self.log.info('Output on')

    def output_off(self):
        """Switch the output off. Uses with switch_at_zero ramp to 0 first; for the others the
        current steps to zero at once, so use park() to ramp first."""
        if self.use.switch_at_zero and self.is_output_on():
            self.ramp_to_current(0.0)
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
        """Commanded current in A = voltage / series resistance."""
        return self.current_for(self.get_voltage())

    def set_current(self, current_a):
        """Jump to `current_a` at once. Refused above the limit of the use. For anything but a tiny change, use ramp_to_current."""
        self._check_current(current_a)
        self._write(f'VOLT {self.voltage_for(current_a):.7f}')
        self._check_errors(f'VOLT for {current_a * 1e3:g} mA')

    def ramp_to_current(self, target_a, step_a=None, dwell_s=None, should_stop=None):
        """Move to `target_a` in steps of at most `step_a`, waiting `dwell_s` after each
        (defaults: those of the use).

        :param should_stop: optional callable; if it returns True the ramp stops where it is
        :return: the current reached, in A
        """
        self._check_current(target_a)
        step_a = self.use.ramp_step_a if step_a is None else step_a
        dwell_s = self.use.ramp_dwell_s if dwell_s is None else dwell_s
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
        return dict(idn=self.idn, series_resistance_ohm=self.resistance, max_current_a=self.use.max_current_a,
                    use=self.use_name,
                    output_on=self.is_output_on(), voltage_v=self.get_voltage(), current_a=self.get_current(),
                    overload=self.is_overloaded(), isolation=int(float(self._query('ISOL?'))))

    def close(self):
        """Close the port. The output and its voltage are left as they are."""
        self.port.close()
