"""Connects to a Keysight PNA / PNA-X network analyzer and launches its server."""

from pylabnet.hardware.network_analyzer.keysight_pna import Driver
from pylabnet.network.client_server.keysight_pna import Service, Client
from pylabnet.network.core.generic_server import GenericServer
from pylabnet.utils.helper_methods import get_ip, load_device_config


def launch(**kwargs):
    """Connects to the analyzer and launches the server.

    :param kwargs: (dict) containing relevant kwargs
        :logger: instance of LogClient for logging purposes
        :port: (int) port number for the server
        :config: (str) name of the config in configs/devices/keysight_pna. The config has
            "device_id" (VISA address) and optionally "channel" (analyzer channel, default 1)
    """
    logger = kwargs['logger']
    config = load_device_config('keysight_pna', kwargs['config'], logger)
    driver = Driver(device_id=config['device_id'], channel=config.get('channel', 1), logger=logger)

    service = Service()
    service.assign_module(module=driver)
    service.assign_logger(logger=logger)
    server = GenericServer(service=service, host=get_ip(), port=kwargs['port'])
    server.start()
