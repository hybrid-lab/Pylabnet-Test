"""Launch the OPX1000 driver behind Pylabnet's usual RPC server.

Selected by {"type": "OPX1000", "config": "<device JSON basename>"}.
QOP host/cluster and hardware defaults come from OPX1000Config.py. The device
JSON supplies device_id and optionally a JSON boolean dummy; its ip_address
field is unused. Launcher ip/port fields refer to the Pylabnet RPC endpoint.
"""

from rpyc.utils.helpers import classpartial

from pylabnet.hardware.quantum_machines import OPX1000
from pylabnet.network.client_server.OPX1000 import Client, Service, Sessions
from pylabnet.network.core.generic_server import GenericServer
from pylabnet.utils.helper_methods import get_ip, load_device_config


def launch(**kwargs):
    """Create Sessions -> per-connection Service -> GenericServer; start listening.

    kwargs: config (device config basename), port (RPC listening port),
    logger (optional Pylabnet logger). Construction does not connect to QOP;
    the first simulation/hardware execution establishes that connection.
    """
    logger = kwargs.get("logger")
    config_name = kwargs["config"]
    config = load_device_config("OPX1000", config_name, logger)
    if config is None:
        raise FileNotFoundError(
            "Missing device config: configs/devices/OPX1000/{}.json".format(config_name)
        )
    device_id = config.get("device_id")
    if not isinstance(device_id, str) or not device_id.strip():
        raise ValueError("OPX1000 device config needs a nonempty string device_id")
    dummy = config.get("dummy", False)
    if not isinstance(dummy, bool):
        raise ValueError("dummy must be a JSON boolean (true or false)")

    def make_driver(module_lock, owner):
        return OPX1000.Driver(device_name=device_id, logger=logger, dummy=dummy,
                              module_lock=module_lock, owner=owner)

    # Fail at launch, not at first connection, if the driver can't be built
    # (for example an unsafe MW entry in OPX1000Config).
    make_driver(OPX1000.ModuleLock(), "launch check").close()
    sessions = Sessions(make_driver)
    # Passing a class (not an instance) makes rpyc build one Service, and so
    # one driver session, per client connection.
    service = classpartial(Service, sessions, logger=logger)
    try:
        server = GenericServer(service=service, host=get_ip(), port=kwargs["port"])
        server.start()
    except Exception:
        sessions.close_all()
        raise
    return server
