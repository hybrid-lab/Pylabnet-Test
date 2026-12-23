"""Connects to an SRS DC205 voltage source and launches its server."""

from pylabnet.hardware.power_supply.srs_dc205 import Driver
from pylabnet.network.client_server.srs_dc205 import Service
from pylabnet.network.core.generic_server import GenericServer
from pylabnet.utils.helper_methods import get_ip, load_device_config


def launch(**kwargs):
    """Connects to the DC205 and launches the server.

    :param kwargs: (dict) containing relevant kwargs
        :logger: instance of LogClient for logging purposes
        :port: (int) port number for the server
        :config: (str) name of the config in configs/devices/srs_dc205
    """
    logger = kwargs['logger']
    config = load_device_config('srs_dc205', kwargs['config'], logger)
    if str(config['com_port']).upper().startswith('SET'):
        raise ValueError('Set "com_port" in the srs_dc205 device config (e.g. "COM7")')
    driver = Driver(com_port=config['com_port'], series_resistance_ohm=config['series_resistance_ohm'],
                    use=config.get('use', 'twpa'),
                    baud=config.get('baud', 115200), logger=logger)

    service = Service()
    service.assign_module(module=driver)
    service.assign_logger(logger=logger)
    server = GenericServer(service=service, host=get_ip(), port=kwargs['port'])
    server.start()
