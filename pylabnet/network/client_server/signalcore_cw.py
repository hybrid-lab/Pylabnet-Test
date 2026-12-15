from pylabnet.network.core.service_base import ServiceBase
from pylabnet.network.core.client_base import ClientBase


class Service(ServiceBase):

    def exposed_get_status(self):
        return self._module.get_status()

    def exposed_is_rf_on(self):
        return self._module.is_rf_on()

    def exposed_get_info(self):
        return self._module.get_info()

    def exposed_set_cw(self, frequency_hz, power_dbm, rf=None):
        return self._module.set_cw(frequency_hz, power_dbm, rf)

    def exposed_rf_on(self):
        return self._module.rf_on()

    def exposed_rf_off(self):
        return self._module.rf_off()


class Client(ClientBase):

    def get_status(self):
        # rpyc returns remote dicts; make them local
        return dict(self._service.exposed_get_status())

    def is_rf_on(self):
        return self._service.exposed_is_rf_on()

    def get_info(self):
        return dict(self._service.exposed_get_info())

    def set_cw(self, frequency_hz, power_dbm, rf=None):
        return self._service.exposed_set_cw(frequency_hz, power_dbm, rf)

    def rf_on(self):
        return self._service.exposed_rf_on()

    def rf_off(self):
        return self._service.exposed_rf_off()
