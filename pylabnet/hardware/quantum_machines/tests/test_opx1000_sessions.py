"""Multi-user OPX1000 tests: module locking and per-connection sessions.

Offline: QOP is mocked; the RPC test uses a real rpyc server on localhost.
"""

from contextlib import nullcontext
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import rpyc
from rpyc.utils.helpers import classpartial
from rpyc.utils.server import ThreadedServer

from pylabnet.hardware.quantum_machines import OPX1000
from pylabnet.hardware.quantum_machines.OPX1000 import Driver, ModuleBusyError, ModuleLock
from pylabnet.network.client_server.OPX1000 import Client, Service, Sessions


def fake_qua():
    return SimpleNamespace(program=lambda: nullcontext(object()),
                           play=Mock(), wait=Mock(), align=Mock())


class FakeManager:
    """Stands in for a QuantumMachinesManager; records the configs it opens."""

    def __init__(self):
        self.opened = []

    def open_qm(self, config, close_other_machines):
        assert close_other_machines is False
        qm = Mock()
        qm.execute.return_value.get_status.return_value = "Running"
        self.opened.append((config, qm))
        return qm


class ModuleLockTests(unittest.TestCase):
    def setUp(self):
        self.lock = ModuleLock()
        self.alice = Driver(module_lock=self.lock, owner="alice")
        self.bob = Driver(module_lock=self.lock, owner="bob")
        self.managers = {}
        for driver in (self.alice, self.bob):
            self.managers[driver] = FakeManager()
        patcher = patch.object(OPX1000, "_qua", side_effect=fake_qua)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, driver, *slots):
        driver.build_stack()
        for slot in slots:
            driver.set_ao_voltage(ao_channel=1, fem_slot=slot)
        with patch.object(driver, "_get_qmm", return_value=self.managers[driver]):
            return driver.execute(wait=False)

    def opened_slots(self, driver):
        config, _ = self.managers[driver].opened[-1]
        return sorted(config["controllers"]["con1"]["fems"])

    def test_different_modules_run_side_by_side(self):
        self.run_job(self.alice, 3)
        self.run_job(self.bob, 4)
        self.assertEqual(self.opened_slots(self.alice), [3])
        self.assertEqual(self.opened_slots(self.bob), [4])
        usage = self.alice.module_usage()
        self.assertEqual(usage[("con1", 3)]["owner"], "alice")
        self.assertEqual(usage[("con1", 4)]["owner"], "bob")

    def test_lf_module_is_claimed_whole(self):
        self.run_job(self.alice, 3)
        config, _ = self.managers[self.alice].opened[-1]
        self.assertEqual(len(config["controllers"]["con1"]["fems"][3]["analog_outputs"]), 8)

    def test_same_module_refused_while_running(self):
        self.run_job(self.alice, 3)
        with self.assertRaisesRegex(ModuleBusyError, "con1 slot 3 held by alice"):
            self.run_job(self.bob, 3)
        self.assertEqual(self.managers[self.bob].opened, [])
        self.assertIsNone(self.bob.qm)
        self.assertEqual(self.bob.stack, [("play", "ao_con1_fem3_ch1_1", "const")])

    def test_all_or_nothing(self):
        self.run_job(self.alice, 3)
        with self.assertRaises(ModuleBusyError):
            self.run_job(self.bob, 3, 4)
        self.assertNotIn(("con1", 4), self.alice.module_usage())  # bob didn't keep slot 4

    def test_finished_job_hands_module_over_and_keeps_results(self):
        job = self.run_job(self.alice, 3)
        alice_qm = self.alice.qm
        self.alice._last_result_specs = {"counts": {}}
        job.get_status.return_value = "Done"
        with patch.object(self.alice, "_fetch_results", return_value={"counts": [1, 2]}):
            self.run_job(self.bob, 3)
        alice_qm.close.assert_called_once_with()
        self.assertIsNone(self.alice.qm)
        self.assertEqual(self.alice.module_usage()[("con1", 3)]["owner"], "bob")
        self.assertEqual(self.alice.get_results(), {"counts": [1, 2]})

    def test_session_busy_in_another_thread_keeps_module(self):
        job = self.run_job(self.alice, 3)
        job.get_status.return_value = "Done"
        self.alice._lock.acquire()  # e.g. alice is mid-execute on her own thread
        try:
            import threading
            errors = []
            thread = threading.Thread(target=lambda: self._try(errors))
            thread.start()
            thread.join(5)
        finally:
            self.alice._lock.release()
        self.assertIsInstance(errors[0], ModuleBusyError)

    def _try(self, errors):
        try:
            self.run_job(self.bob, 3)
        except Exception as exc:
            errors.append(exc)

    def test_close_frees_modules(self):
        self.run_job(self.alice, 3, 4)
        self.alice.close()
        self.assertEqual(self.alice.module_usage(), {})
        self.run_job(self.bob, 3)

    def test_rerun_releases_modules_no_longer_used(self):
        self.run_job(self.alice, 3, 4)
        self.run_job(self.alice, 4)
        self.assertEqual(set(self.alice.module_usage()), {("con1", 4)})

    def test_qop_refusal_is_reported_and_releases(self):
        manager = self.managers[self.alice]
        manager.open_qm = Mock(side_effect=RuntimeError("ports in use"))
        with self.assertRaisesRegex(ModuleBusyError, "outside this server.*ports in use"):
            self.run_job(self.alice, 3)
        self.assertEqual(self.alice.module_usage(), {})
        self.assertNotEqual(self.alice.stack, [])  # nothing consumed

    def test_simulation_claims_nothing(self):
        self.alice.build_stack()
        self.alice.set_ao_voltage(ao_channel=1, fem_slot=3)
        with patch.object(self.alice, "_simulate", return_value=Mock()):
            self.alice.execute(wait=False, simulate=True)
        self.assertEqual(self.alice.module_usage(), {})


class PerConnectionRpcTests(unittest.TestCase):
    def setUp(self):
        self.sessions = Sessions(lambda module_lock, owner, sequence_log: Driver(
            dummy=True, module_lock=module_lock, owner=owner, sequence_log=sequence_log))
        self.server = ThreadedServer(
            classpartial(Service, self.sessions), hostname="127.0.0.1", port=0,
            protocol_config={"allow_public_attrs": True},
        )
        import threading
        threading.Thread(target=self.server.start, daemon=True).start()
        self.addCleanup(self.server.close)
        port = self.server.port
        self.connections = [rpyc.connect("127.0.0.1", port, config={"allow_public_attrs": True})
                            for _ in range(2)]
        self.clients = []
        for conn in self.connections:
            client = Client.__new__(Client)
            client._connection, client._service = conn, conn.root
            self.clients.append(client)

    def tearDown(self):
        for conn in self.connections:
            if not conn.closed:
                conn.close()

    def wait_for(self, condition):
        deadline = time.time() + 5
        while not condition() and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(condition())

    def test_each_client_has_its_own_stack(self):
        alice, bob = self.clients
        alice.build_stack()
        alice.set_ao_voltage(ao_channel=1, fem_slot=3)
        bob.build_stack()  # would wipe alice's stack if they shared a driver
        self.assertEqual(len(alice.get_config()["elements"]), 1)
        self.assertEqual(len(bob.get_config()["elements"]), 0)
        self.assertEqual(len(self.sessions._drivers), 2)

    def test_disconnect_stops_job_and_frees_modules(self):
        self.wait_for(lambda: len(self.sessions._drivers) == 2)
        drivers = list(self.sessions._drivers)
        self.sessions.module_lock.claim(drivers[0], {("con1", 3)})
        self.sessions.module_lock.claim(drivers[1], {("con1", 4)})
        self.assertEqual(len(self.clients[0].get_module_usage()), 2)
        for conn in self.connections:
            conn.close()
        self.wait_for(lambda: not self.sessions._drivers)
        self.assertEqual(self.sessions.module_lock.usage(), {})


if __name__ == "__main__":
    unittest.main()
