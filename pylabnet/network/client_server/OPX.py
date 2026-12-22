"""The "OPX" device key (data_taker key OPX_OPX) serves the same OPX1000 driver and RPC
interface as "OPX1000"; this module only re-exports network/client_server/OPX1000.py."""

from pylabnet.network.client_server.OPX1000 import Client, Job, Service, Sessions  # noqa: F401
