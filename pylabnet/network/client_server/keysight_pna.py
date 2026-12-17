"""Client and service for Keysight PNA / PNA-X network analyzers
(hardware/network_analyzer/keysight_pna.py).

Lists, dicts and arrays go over the network pickled, so the client gets local copies.
"""

import pickle

from pylabnet.network.core.service_base import ServiceBase
from pylabnet.network.core.client_base import ClientBase


class Service(ServiceBase):

    def exposed_get_info(self):
        return pickle.dumps(self._module.get_info())

    def exposed_get_errors(self):
        return pickle.dumps(self._module.get_errors())

    def exposed_calibration_state(self):
        return pickle.dumps(self._module.calibration_state())

    def exposed_configure_sweep(self, start_hz, stop_hz, n_points, power_dbm, ifbw_hz, n_average, sparams_pickle):
        sparams = pickle.loads(sparams_pickle)
        return pickle.dumps(self._module.configure_sweep(start_hz, stop_hz, n_points, power_dbm, ifbw_hz,
                                                         n_average, sparams))

    def exposed_configure_cw(self, freq_hz, n_points, power_dbm, ifbw_hz, sparams_pickle):
        sparams = pickle.loads(sparams_pickle)
        return pickle.dumps(self._module.configure_cw(freq_hz, n_points, power_dbm, ifbw_hz, sparams))

    def exposed_rf_on(self):
        return self._module.rf_on()

    def exposed_is_rf_on(self):
        return self._module.is_rf_on()

    def exposed_start_sweep(self):
        return self._module.start_sweep()

    def exposed_sweep_done(self):
        return self._module.sweep_done()

    def exposed_abort(self):
        return self._module.abort()

    def exposed_read_data(self):
        return pickle.dumps(self._module.read_data())

    def exposed_autoscale_display(self):
        return self._module.autoscale_display()

    def exposed_get_delays(self):
        return pickle.dumps(self._module.get_delays())

    def exposed_set_delays(self, delays_pickle):
        return pickle.dumps(self._module.set_delays(pickle.loads(delays_pickle)))


class Client(ClientBase):

    def get_info(self):
        """dict: identity, number of ports, frequency range (Hz), channel used."""
        return pickle.loads(self._service.exposed_get_info())

    def get_errors(self):
        """Empty the analyzer's error queue; list of the error strings in it."""
        return pickle.loads(self._service.exposed_get_errors())

    def calibration_state(self):
        """dict: cal_set ('' if none), interpolation, corrected {S-parameter: bool}."""
        return pickle.loads(self._service.exposed_calibration_state())

    def configure_sweep(self, start_hz, stop_hz, n_points, power_dbm, ifbw_hz, n_average, sparams):
        """Set up the sweep and measurements; returns the settings the analyzer uses."""
        return pickle.loads(self._service.exposed_configure_sweep(
            float(start_hz), float(stop_hz), int(n_points), float(power_dbm), float(ifbw_hz), int(n_average),
            pickle.dumps(list(sparams))))

    def configure_cw(self, freq_hz, n_points, power_dbm, ifbw_hz, sparams):
        """Set the analyzer to one fixed frequency (CW): each start_sweep() then takes n_points
        readings in time there, and read_data() returns them. Returns the settings used."""
        return pickle.loads(self._service.exposed_configure_cw(
            float(freq_hz), int(n_points), float(power_dbm), float(ifbw_hz), pickle.dumps(list(sparams))))

    def rf_on(self):
        """Switch the analyzer's RF power on; True if it is on afterwards."""
        return self._service.exposed_rf_on()

    def is_rf_on(self):
        return self._service.exposed_is_rf_on()

    def start_sweep(self):
        """Start the averaged sweeps; returns at once (poll sweep_done())."""
        return self._service.exposed_start_sweep()

    def sweep_done(self):
        return self._service.exposed_sweep_done()

    def abort(self):
        return self._service.exposed_abort()

    def read_data(self):
        """dict: 'freq_hz' array and one complex array per S-parameter."""
        return pickle.loads(self._service.exposed_read_data())

    def autoscale_display(self):
        return self._service.exposed_autoscale_display()

    def get_delays(self):
        """dict {S-parameter: electrical delay (s)} as set on the analyzer."""
        return pickle.loads(self._service.exposed_get_delays())

    def set_delays(self, delays):
        """Set the analyzer's electrical delay, {S-parameter: s}; screen only, the data
        from read_data() never include it. Returns the delays now set."""
        return pickle.loads(self._service.exposed_set_delays(
            pickle.dumps({s: float(t) for s, t in delays.items()})))
