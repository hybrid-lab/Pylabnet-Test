from pylabnet.network.core.service_base import ServiceBase
from pylabnet.network.core.client_base import ClientBase


class Service(ServiceBase):

    def exposed_output_on(self):
        return self._module.output_on()

    def exposed_output_off(self):
        return self._module.output_off()

    def exposed_is_output_on(self):
        return self._module.is_output_on()

    def exposed_is_overloaded(self):
        return self._module.is_overloaded()

    def exposed_get_voltage(self):
        return self._module.get_voltage()

    def exposed_get_current(self):
        return self._module.get_current()

    def exposed_set_current(self, current_a):
        return self._module.set_current(current_a)

    def exposed_ramp_to_current(self, target_a, step_a=None, dwell_s=None):
        # No stop callback over rpyc: the caller ramps in several calls if it wants to stop
        kwargs = {}
        if step_a is not None:
            kwargs['step_a'] = step_a
        if dwell_s is not None:
            kwargs['dwell_s'] = dwell_s
        return self._module.ramp_to_current(target_a, **kwargs)

    def exposed_park(self, current_a=0.0, switch_off=False):
        return self._module.park(current_a, switch_off=switch_off)

    def exposed_get_info(self):
        return self._module.get_info()


class Client(ClientBase):

    def output_on(self):
        return self._service.exposed_output_on()

    def output_off(self):
        return self._service.exposed_output_off()

    def is_output_on(self):
        return self._service.exposed_is_output_on()

    def is_overloaded(self):
        return self._service.exposed_is_overloaded()

    def get_voltage(self):
        return self._service.exposed_get_voltage()

    def get_current(self):
        return self._service.exposed_get_current()

    def set_current(self, current_a):
        return self._service.exposed_set_current(current_a)

    def ramp_to_current(self, target_a, step_a=None, dwell_s=None):
        return self._service.exposed_ramp_to_current(target_a, step_a, dwell_s)

    def park(self, current_a=0.0, switch_off=False):
        return self._service.exposed_park(current_a, switch_off)

    def get_info(self):
        # rpyc returns a remote dict; make it local
        return dict(self._service.exposed_get_info())
