"""The "OPX" server type (data_taker key OPX_OPX, used by the atom experiments): the same
OPX1000 driver and server as launchers/servers/OPX1000.py, with its device JSON in
configs/devices/OPX/. The QOP host and slot layout come from OPX1000Config.py."""

from pylabnet.launchers.servers.OPX1000 import launch_device
from pylabnet.network.client_server.OPX1000 import Client, Service  # noqa: F401  (launcher looks these up)


def launch(**kwargs):
    return launch_device("OPX", **kwargs)
