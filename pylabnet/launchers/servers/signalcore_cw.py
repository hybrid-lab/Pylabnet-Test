"""Launches the server of a SignalCore CW source (SC5531A or SC5521A)."""

from pylabnet.hardware.cw_mw.signalcore.signalcore_cw import Driver
from pylabnet.network.client_server.signalcore_cw import Service
from pylabnet.network.core.generic_server import GenericServer
from pylabnet.utils.helper_methods import get_ip, load_device_config


def launch(**kwargs):
    """Creates the driver (it does not touch the module) and launches the server.

    :param kwargs: (dict) containing relevant kwargs
        :logger: instance of LogClient for logging purposes
        :port: (int) port number for the server
        :config: (str) name of the config in configs/devices/signalcore_cw
    """
    logger = kwargs['logger']
    config = load_device_config('signalcore_cw', kwargs['config'], logger)
    driver = Driver(module=config['module'], serial=config.get('serial'),
                    signal_core_path=config.get('signal_core_path', r'C:\Users\User\repos\signal-core'),
                    max_power_dbm=config.get('max_power_dbm', 15.0), logger=logger)

    service = Service()
    service.assign_module(module=driver)
    service.assign_logger(logger=logger)
    server = GenericServer(service=service, host=get_ip(), port=kwargs['port'])
    server.start()
