"""Driver for a SignalCore SC5531A or SC5521A used as a fixed CW source (TWPA pump).

This is a thin layer over the `signal_core` package (repo hybrid-lab/signal-core, folder
C:\\Users\\User\\repos\\signal-core), which wraps the vendor libraries. That package is
not installed in the pylabnet environment: `signal_core_path` (device config) is put on
sys.path, together with the vendor wrapper in <signal_core_path>/vendor/gyrfalcon_python.

USB sharing: a module can be opened by ONE process at a time, and the lab logger reads
both modules every 30 s. So this driver never keeps a module open: every call opens it
inside signal_core.access.usb_session() (the cross-process lock), does its job, and closes
it with rf_off_on_close=False. Switching RF off is therefore always an explicit call
(rf_off, or set_cw(..., rf=False)). Each call takes about a second.

Opening the driver (constructing it) does not touch the hardware at all. Reading status,
info and is_rf_on() never change the output. Only set_cw / rf_on / rf_off do.
"""
import contextlib
import os
import sys

DEFAULT_SIGNAL_CORE_PATH = r'C:\Users\User\repos\signal-core'
MODULE_MAX_POWER_DBM = 15.0     # both modules: leveled output up to +15 dBm (SC5531A -40..+15 dBm)


class Driver:

    def __init__(self, module='5531A', serial=None, signal_core_path=DEFAULT_SIGNAL_CORE_PATH,
                 max_power_dbm=MODULE_MAX_POWER_DBM, usb_timeout_s=10.0, logger=None):
        """
        :param module: '5531A' or '5521A'
        :param serial: serial number of the module (e.g. '10004EAF'); None = the only one connected
        :param signal_core_path: folder of the signal-core repo
        :param max_power_dbm: set_cw refuses anything above this (software cap, on top of the
            module's own +15 dBm limit)
        :param usb_timeout_s: how long to wait for the USB session lock (the logger holds it for a moment)
        """
        self.log = logger
        self.module_name = str(module).upper().replace('SC', '')
        self.serial = serial
        self.max_power_dbm = float(max_power_dbm)
        self.usb_timeout_s = float(usb_timeout_s)
        for path in (signal_core_path, os.path.join(signal_core_path, 'vendor', 'gyrfalcon_python')):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        from signal_core.modules import get_module      # imports the vendor library; opens nothing
        self._cls, self._find_devices, _ = get_module(self.module_name)

    @contextlib.contextmanager
    def _device(self):
        """One short session: lock, open, (caller works), close without touching RF."""
        from signal_core.access import usb_session
        with usb_session(self.usb_timeout_s):
            dev = self._cls(self.serial, rf_off_on_close=False)
            try:
                yield dev
            finally:
                dev.close()

    # ----- reading (never changes the output) ------------------------------------------
    def get_status(self):
        with self._device() as dev:
            return dev.status()

    def is_rf_on(self):
        with self._device() as dev:
            return bool(dev.rf_enabled)

    def get_info(self):
        with self._device() as dev:
            info = dict(dev.info())
            st = dev.status()
        info.update(module=self.module_name, serial=st['serial'], max_power_dbm=self.max_power_dbm,
                    frequency_hz=st['frequency_hz'], power_dbm=st['power_dbm'], rf_enabled=st['rf_enabled'],
                    synth_pll_locked=st['synth_pll_locked'])
        return info

    # ----- changing the output -----------------------------------------------------------
    def set_cw(self, frequency_hz, power_dbm, rf=None):
        """Set the tone: power first, then frequency, then (only if rf is True/False) the RF
        state. rf=None leaves RF as it is. Returns True if the PLL locked."""
        if power_dbm > self.max_power_dbm:
            raise ValueError(f'{power_dbm:g} dBm is above this driver\'s limit of {self.max_power_dbm:g} dBm')
        with self._device() as dev:
            locked = dev.set_cw(float(frequency_hz), float(power_dbm), rf=rf)
        if self.log is not None:
            self.log.info(f'SignalCore {self.module_name}: {frequency_hz / 1e9:.6f} GHz, {power_dbm:g} dBm'
                          + ('' if rf is None else (', RF on' if rf else ', RF off'))
                          + ('' if locked else ' (PLL NOT locked)'))
        return bool(locked)

    def rf_on(self):
        with self._device() as dev:
            dev.rf_on()

    def rf_off(self):
        with self._device() as dev:
            dev.rf_off()
