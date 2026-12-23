"""Offline checks of the DC205 driver on a fake serial port, for each use.

Run: python -m unittest pylabnet.hardware.power_supply.tests.test_srs_dc205
"""
import json
import unittest
from pathlib import Path
from unittest import mock

import pylabnet
from pylabnet.hardware.power_supply import srs_dc205


class FakeDC205:
    def __init__(self, **state):
        self.state = dict(VOLT=0.0, SOUT=0, RNGE=1, SCAA=0, ISOL=1)
        self.state.update(state)
        self.out, self.log, self.closed = [], [], False

    def reset_input_buffer(self):
        self.out.clear()

    def close(self):
        self.closed = True

    def readline(self):
        return (self.out.pop(0) + '\n').encode() if self.out else b''

    def write(self, data):
        command = data.decode().strip()
        name, _, arg = command.partition(' ')
        if command == '*IDN?':
            self.out.append('Stanford_Research_Systems,DC205,s/n1,ver1.80')
        elif command in ('LCME?', 'LEXE?', 'OVLD?'):
            self.out.append('0')
        elif command.endswith('?'):
            self.out.append(str(self.state[command[:-1]]))
        elif name in ('TERM', 'TOKN'):
            pass
        else:
            self.log.append(command)
            if name == 'RNGE':
                assert not self.state['SOUT'], 'RNGE is refused while the output is on'
                self.state['RNGE'] = {'RANGE1': 0, 'RANGE10': 1, 'RANGE100': 2}[arg]
            else:
                self.state[name] = float(arg) if name == 'VOLT' else int(arg)


def connect(fake, **kwargs):
    with mock.patch.object(srs_dc205.serial, 'Serial', lambda *a, **k: fake):
        return srs_dc205.Driver('COMX', **kwargs)


@mock.patch.object(srs_dc205.time, 'sleep', lambda s: None)
class DC205Test(unittest.TestCase):

    def test_default_is_the_twpa(self):
        fake = FakeDC205(VOLT=1.9, SOUT=1)
        driver = connect(fake)
        self.assertEqual(fake.log, [])      # a running flux bias is not touched
        self.assertAlmostEqual(driver.get_current(), 1.9e-3)
        driver.set_current(5e-3)
        with self.assertRaises(ValueError):
            driver.set_current(5.1e-3)

    def test_snspd_limit_and_range(self):
        fake = FakeDC205()
        driver = connect(fake, use='snspd')
        self.assertEqual(fake.state['RNGE'], 0)
        self.assertEqual(fake.state['SOUT'], 0)
        driver.set_current(10e-6)
        self.assertAlmostEqual(fake.state['VOLT'], 0.1)
        for bad in (25.1e-6, -26e-6, 1.9e-3, float('nan')):
            with self.assertRaises(ValueError):
                driver.set_current(bad)
            with self.assertRaises(ValueError):
                driver.ramp_to_current(bad)
        self.assertAlmostEqual(fake.state['VOLT'], 0.1)

    def test_changing_use_never_carries_a_voltage_over(self):
        fake = FakeDC205(VOLT=1.9)          # off, but left at 1.9 V by the TWPA
        connect(fake, use='snspd')
        self.assertEqual(fake.log, ['VOLT 0', 'RNGE RANGE1'])
        fake.state['VOLT'] = 0.2
        connect(fake, use='twpa')
        self.assertEqual((fake.state['VOLT'], fake.state['RNGE']), (0.0, 1))

    def test_output_on_for_the_other_use_is_refused(self):
        for use, code in (('snspd', 1), ('twpa', 0)):
            fake = FakeDC205(SOUT=1, RNGE=code, VOLT=0.2)
            with self.assertRaises(RuntimeError):
                connect(fake, use=use)
            self.assertEqual(fake.log, [])
            self.assertTrue(fake.closed)

    def test_snspd_switches_only_at_zero_and_ramps(self):
        fake = FakeDC205(RNGE=0, VOLT=0.2)
        driver = connect(fake, use='snspd')
        driver.output_on()
        self.assertEqual(fake.log, ['VOLT 0.0000000', 'SOUT 1'])
        driver.output_on()                  # already on: must not drop the bias
        self.assertEqual(driver.ramp_to_current(5e-6), 5e-6)
        fake.log.clear()
        driver.output_off()
        volts = [0.05] + [float(c.split()[1]) for c in fake.log[:-1]]
        self.assertLessEqual(max(abs(a - b) for a, b in zip(volts, volts[1:])), 1e-3 + 1e-9)
        self.assertEqual((volts[-1], fake.log[-1]), (0.0, 'SOUT 0'))

    def test_configs(self):
        folder = Path(pylabnet.__file__).parent / 'configs/devices/srs_dc205'
        for name, use, ohm in (('twpa_bias', 'twpa', 1000), ('snspd_bias', 'snspd', 10000)):
            config = json.loads((folder / f'{name}.json').read_text())
            self.assertEqual((config['use'], config['series_resistance_ohm']), (use, ohm))
        with self.assertRaises(ValueError):
            connect(FakeDC205(), use='other')


if __name__ == '__main__':
    unittest.main()
