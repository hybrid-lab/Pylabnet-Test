"""Sequence viewer side of the NI driver, against a fake DAQmx (no hardware).

Run from the repository root:
    python -m unittest discover -s pylabnet/hardware/ni_daqs/tests -t .
"""

import pickle
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import nidaqmx

from pylabnet.hardware.ni_daqs import nidaqmx_card as card
from pylabnet.network.client_server import nidaqmx_card as rpc


# -----------------------------
# Fake DAQmx
# -----------------------------

class _Chans(list):
    def __init__(self, task):
        super().__init__()
        self.task = task

    def _add(self, path, **kw):
        ch = SimpleNamespace(path=path, kw=kw, ai_rng_high=None, ai_rng_low=None,
                             ci_count_edges_term=None)
        self.append(ch)
        self.task.paths.append(path)
        return ch

    add_ao_voltage_chan = add_do_chan = add_ai_voltage_chan = add_di_chan = \
        add_ci_count_edges_chan = _add


class FakeTask:
    """Enough of nidaqmx.Task for the driver. Every instance is kept in
    FakeTask.created so tests can look at what the driver did."""

    created = []
    ai_open = 0          # open AI tasks, to catch two on one card at once
    ai_overlap = False
    fail_start = None    # a path: start() of a task on it fails

    def __init__(self):
        self.paths = []
        self.ao_channels = _Chans(self)
        self.do_channels = _Chans(self)
        self.ai_channels = _Chans(self)
        self.di_channels = _Chans(self)
        self.ci_channels = _Chans(self)
        self.timing_kw = None
        self.timing = SimpleNamespace(cfg_samp_clk_timing=self._timing)
        self.export_signals = SimpleNamespace(samp_clk_output_term=None)
        self.triggers = SimpleNamespace(start_trigger=SimpleNamespace(
            cfg_dig_edge_start_trig=lambda **kw: None))
        self.out_stream = SimpleNamespace(regen_mode=None, total_samp_per_chan_generated=0)
        self.written = []
        self.started = False
        self.closed = False
        self.count = 0
        self._ai_counted = False
        FakeTask.created.append(self)

    def _timing(self, **kw):
        self.timing_kw = kw

    def _ai_claim(self):
        if self.ai_channels and not self._ai_counted:
            self._ai_counted = True
            FakeTask.ai_open += 1
            if FakeTask.ai_open > 1:
                FakeTask.ai_overlap = True

    def write(self, data, auto_start=False):
        self.written.append(data)

    def start(self):
        if FakeTask.fail_start in self.paths:
            raise RuntimeError("fake start failure")
        self._ai_claim()
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        if self._ai_counted:
            FakeTask.ai_open -= 1
            self._ai_counted = False
        self.closed = True

    def wait_until_done(self, timeout=10.0):
        pass

    def read(self, number_of_samples_per_channel=1, timeout=10.0):
        if self.closed:
            raise RuntimeError("task closed")
        if self.ci_channels:
            return self.count
        self._ai_claim()
        n_ch = len(self.ai_channels)
        if self.timing_kw and self.timing_kw.get("sample_mode") == card.AcquisitionType.CONTINUOUS:
            time.sleep(0.002)
            # Channel c reads c + (j % 10) / 10, so every 10-sample mean is c + 0.45.
            j = np.arange(number_of_samples_per_channel)
            data = np.array([c + (j % 10) / 10.0 for c in range(n_ch)])
            return data.tolist() if n_ch > 1 else data[0].tolist()
        if number_of_samples_per_channel == 1 and n_ch == 1:
            return 1.5
        return [1.5] * number_of_samples_per_channel

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Base(unittest.TestCase):
    def setUp(self):
        FakeTask.created = []
        FakeTask.ai_open = 0
        FakeTask.ai_overlap = False
        FakeTask.fail_start = None
        self.reset = mock.MagicMock()
        patches = [
            mock.patch.object(nidaqmx, "Task", FakeTask),
            mock.patch.object(nidaqmx.system.device, "Device",
                              lambda name: SimpleNamespace(name=name, product_type="fake",
                                                           reset_device=self.reset)),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.drivers = []

    def tearDown(self):
        for d in self.drivers:
            d.stop_monitor()

    def driver(self, dev="PXI1Slot6"):
        d = card.Driver(dev)
        d.log = mock.MagicMock()
        self.drivers.append(d)
        return d


def _decode(entry, n):
    """Rebuild the full sample row from a change-point encoding."""
    lengths = np.diff(np.append(entry["index"], n))
    return np.repeat(entry["value"], lengths)


# -----------------------------
# Records
# -----------------------------

class TestChangePoints(unittest.TestCase):
    def test_exact(self):
        rows = [np.array([0.6, 0.6, 0.8, 0.8, 0.8, 0.6]), np.array([1.0]),
                np.array([2.0, 2.0, 2.0]), np.array([0, 1, 0, 1], dtype=np.uint8)]
        for row in rows:
            e = card._change_points(row)
            self.assertEqual(e["index"].dtype, np.int64)
            self.assertEqual(e["index"][0], 0)
            np.testing.assert_array_equal(_decode(e, len(row)), row)
        e = card._change_points(rows[0])
        np.testing.assert_array_equal(e["index"], [0, 2, 5])
        np.testing.assert_array_equal(e["value"], [0.6, 0.8, 0.6])

    def test_dio_names_invert_map(self):
        for n in (0, 1, 7, 8, 9, 31):
            mapped = card.Driver._map_do_channel(f"dio{n}")
            self.assertEqual(card.Driver._unmap_do_channel(mapped), f"dio{n}")
        self.assertEqual(card.Driver._unmap_do_channel("port0/line0:3"), "port0/line0:3")


class TestRecord(_Base):
    def arm_pattern(self, d, regeneration=False):
        d.build_stack()
        d.set_ao_voltage("ao0", [0.6] * 5 + [0.8] * 4 + [0.6], sample_rate=1000)
        d.set_ao_voltage("ao3", [0.0, 1.0] * 5, sample_rate=1000)
        d.set_do_voltage("dio1", [0] * 5 + [1] * 5, sample_rate=1000)
        d.set_do_voltage("port1/line1", [1] * 10, sample_rate=1000)
        return d.arm(regeneration=regeneration)

    def test_record_matches_written_buffers(self):
        d = self.driver("PXI1Slot6")
        t0 = time.time()
        h = self.arm_pattern(d)
        rec = d.get_sequence_record()
        self.assertEqual(rec["source"], "ni")
        self.assertEqual(rec["device"], "PXI1Slot6")
        self.assertEqual(rec["sample_rate"], 1000.0)
        self.assertEqual(rec["n_samples"], 10)
        self.assertFalse(rec["regeneration"])
        self.assertGreaterEqual(rec["armed_at"], t0)
        self.assertRegex(rec["id"], r"^[0-9a-f]{12}$")
        # Slave card: clocked off the backplane line.
        self.assertEqual(rec["clock_source"], "/PXI1Slot6/PXI_Trig7")
        self.assertEqual(rec["clock_source"], h.tasks["ao"].timing_kw["source"])
        self.assertEqual(set(rec["channels"]), {"ao0", "ao3", "dio1", "dio9"})

        ao_written = np.asarray(h.tasks["ao"].written[0])
        do_written = np.asarray(h.tasks["do"].written[0])
        for i, ch in enumerate(["ao0", "ao3"]):
            np.testing.assert_array_equal(_decode(rec["channels"][ch], 10), ao_written[i])
        for i, ch in enumerate(["dio1", "dio9"]):
            e = rec["channels"][ch]
            self.assertEqual(e["value"].dtype, np.uint8)
            np.testing.assert_array_equal(_decode(e, 10), do_written[i].astype(np.uint8))
        np.testing.assert_array_equal(rec["channels"]["ao0"]["index"], [0, 5, 9])
        np.testing.assert_array_equal(rec["channels"]["dio1"]["value"], [0, 1])

        self.assertIsNone(d.get_sequence_record(since_id=rec["id"]))
        self.assertIs(d.get_sequence_record(since_id="other"), rec)
        d.finalize(h)

    def test_same_pattern_same_id_and_regeneration(self):
        d = self.driver()
        d.finalize(self.arm_pattern(d))
        first = d.get_sequence_record()["id"]
        h = self.arm_pattern(d, regeneration=True)
        self.assertEqual(d.get_sequence_record()["id"], first)
        self.assertTrue(d.get_sequence_record()["regeneration"])
        d.finalize(h, force_finish=True)

    def test_clock_source_as_configured(self):
        cases = [
            (lambda d: None, "PXI1Slot2", "/PXI1Slot2/PFI0"),
            (lambda d: d.set_clock(master_dev="PXI1Slot2", source="internal"), "PXI1Slot2", None),
            (lambda d: d.not_use_OPX_clock(), "PXI1Slot6", None),
        ]
        for setup, dev, expected in cases:
            d = self.driver(dev)
            setup(d)
            d.build_stack()
            d.set_ao_voltage("ao0", [0.0, 1.0], sample_rate=1000)
            h = d.arm()
            self.assertEqual(d.get_sequence_record()["clock_source"], expected)
            self.assertEqual(h.tasks["ao"].timing_kw.get("source"), expected)
            if not d.not_OPX_clock and dev == d.clock_master_dev:
                self.assertEqual(h.tasks["ao"].export_signals.samp_clk_output_term,
                                 f"/{dev}/PXI_Trig7")
            d.finalize(h)

    def test_arm_clock_makes_no_record(self):
        d = self.driver("PXI1Slot2")
        d.arm_clock(N=100, sample_rate=100000)
        self.assertIsNone(d.get_sequence_record())
        self.assertIsNone(d.get_output_position()["pattern"])
        self.assertEqual(d.get_events()["events"], [])
        d.finalize_clock()

    def test_input_only_arm_makes_no_record(self):
        d = self.driver("PXI1Slot2")
        d.build_stack()
        d.get_ai_voltage("ai0", num_samples=10, sample_rate=1000)
        d.finalize(d.arm())
        self.assertIsNone(d.get_sequence_record())

    def test_one_sample_arm_is_an_event(self):
        d = self.driver()
        d.build_stack()
        d.set_ao_voltage("ao2", 0.25)
        d.set_do_voltage("dio3", 1)
        d.finalize(d.arm())
        self.assertIsNone(d.get_sequence_record())
        evs = d.get_events()["events"]
        self.assertEqual([(e["channel"], e["value"]) for e in evs], [("ao2", 0.25), ("dio3", 1.0)])

    def test_record_failure_does_not_fail_arm(self):
        d = self.driver()
        with mock.patch.object(card, "_change_points", side_effect=ValueError("boom")):
            h = self.arm_pattern(d)
        self.assertIn("ao", h.tasks)
        self.assertIsNone(d.get_sequence_record())
        d.log.warn.assert_called()
        # Position does not depend on the record.
        self.assertIsNotNone(d.get_output_position()["pattern"])
        d.finalize(h)


# -----------------------------
# Position
# -----------------------------

class TestPosition(_Base):
    def test_ao_position_then_cleared(self):
        d = self.driver()
        d.build_stack()
        d.set_ao_voltage("ao0", [0.0] * 100, sample_rate=1000)
        d.set_do_voltage("dio0", [0] * 100, sample_rate=1000)
        h = d.arm()
        h.tasks["ao"].out_stream.total_samp_per_chan_generated = 42
        h.tasks["do"].out_stream.total_samp_per_chan_generated = 7
        pos = d.get_output_position()
        self.assertEqual(pos["device"], d.dev)
        self.assertEqual(pos["pattern"], {"id": d.get_sequence_record()["id"],
                                          "samples_generated": 42, "n_samples": 100,
                                          "running": True})
        h.tasks["ao"].out_stream.total_samp_per_chan_generated = 100
        self.assertFalse(d.get_output_position()["pattern"]["running"])
        d.finalize(h)
        self.assertIsNone(d.get_output_position()["pattern"])

    def test_do_only_and_regeneration(self):
        d = self.driver("PXI1Slot4")
        d.build_stack()
        d.set_do_voltage("dio5", [0, 1, 1, 0], sample_rate=1000)
        h = d.arm(regeneration=True)
        h.tasks["do"].out_stream.total_samp_per_chan_generated = 400
        pat = d.get_output_position()["pattern"]
        self.assertEqual(pat["samples_generated"], 400)
        self.assertTrue(pat["running"])
        d.finalize(h, force_finish=True)

    def test_reset_clears_position(self):
        d = self.driver()
        d.build_stack()
        d.set_ao_voltage("ao0", [0.0, 1.0], sample_rate=1000)
        d.arm()
        d.reset_device()
        self.reset.assert_called_once()
        self.assertIsNone(d.get_output_position()["pattern"])

    def test_continuous_counters(self):
        d = self.driver("PXI1Slot2")
        d.create_timed_counter("ctr0", "PFI0", name="sequence_clock")
        d.create_timed_counter("ctr1", "PFI1", name="gated")
        self.assertEqual(d.get_output_position()["counters"], {})
        d.start_counting("sequence_clock")
        d.counters["sequence_clock"].task.count = 512345
        self.assertEqual(d.get_output_position()["counters"], {"sequence_clock": 512345})
        d.close_timed_counter("sequence_clock")
        self.assertEqual(d.get_output_position()["counters"], {})


# -----------------------------
# Events
# -----------------------------

class TestEvents(_Base):
    def test_static_writes(self):
        d = self.driver()
        t0 = time.time()
        d.write_static(ao={"ao4": 0.5}, do={"dio1": 1})
        d.set_ao_voltage("ao4", 0.0)
        d.set_do_voltage("port1/line0", False)
        d.set_ao_voltage("ao4", [0.0, 1.0], sample_rate=1000)    # waveform: not an event
        out = d.get_events()
        self.assertEqual(out["next"], 4)
        evs = out["events"]
        self.assertEqual([e["seq"] for e in evs], [0, 1, 2, 3])
        self.assertEqual([(e["channel"], e["value"]) for e in evs],
                         [("ao4", 0.5), ("dio1", 1.0), ("ao4", 0.0), ("dio8", 0.0)])
        for e in evs:
            self.assertEqual(e["device"], d.dev)
            self.assertGreaterEqual(e["t_pc"], t0)
        self.assertEqual([e["seq"] for e in d.get_events(since_seq=2)["events"]], [2, 3])
        self.assertEqual(d.get_events(since_seq=4)["events"], [])

    def test_failed_write_is_no_event(self):
        d = self.driver()
        with mock.patch.object(FakeTask, "write", side_effect=RuntimeError("refused")):
            with self.assertRaises(RuntimeError):
                d.write_static(ao={"ao4": 0.5})
        self.assertEqual(d.get_events(), {"next": 0, "events": []})

    def test_ring_buffer(self):
        with mock.patch.object(card.Driver, "EVENT_HISTORY", 5):
            d = self.driver()
        for i in range(8):
            d.set_ao_voltage("ao0", float(i))
        out = d.get_events()
        self.assertEqual(out["next"], 8)
        self.assertEqual([e["seq"] for e in out["events"]], [3, 4, 5, 6, 7])


# -----------------------------
# Monitor
# -----------------------------

class TestMonitor(_Base):
    def test_start_read_and_data(self):
        d = self.driver("PXI1Slot2")
        t0 = time.time()
        d.start_monitor(["ai0", "ai1"], rate_hz=1000.0)
        # First call: the first mean is already in.
        vals = d.read_monitor()
        self.assertEqual(set(vals), {"ai0", "ai1"})
        self.assertAlmostEqual(vals["ai0"], 0.45)
        self.assertAlmostEqual(vals["ai1"], 1.45)

        mon_task = [t for t in FakeTask.created if t.ai_channels][0]
        self.assertEqual(mon_task.timing_kw["rate"], 10000.0)
        self.assertEqual(mon_task.timing_kw["sample_mode"], card.AcquisitionType.CONTINUOUS)
        self.assertNotIn("source", mon_task.timing_kw)

        data = d.get_monitor_data()
        self.assertEqual(data["channels"], ["ai0", "ai1"])
        self.assertEqual(data["rate_hz"], 1000.0)
        self.assertGreaterEqual(data["t0_pc"], t0)
        self.assertEqual(data["start_index"], 0)
        self.assertEqual(data["data"].dtype, np.float64)
        self.assertEqual(data["data"].shape[0], 2)
        np.testing.assert_allclose(data["data"][1], 1.45)
        n = data["data"].shape[1]
        later = d.get_monitor_data(since_index=n)
        self.assertEqual(later["start_index"], n)

    def test_same_settings_is_cheap_noop(self):
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"], rate_hz=1000.0)
        n_tasks = len(FakeTask.created)
        t = time.perf_counter()
        d.start_monitor(["ai0"], rate_hz=1000.0)
        self.assertLess(time.perf_counter() - t, 0.01)
        self.assertEqual(len(FakeTask.created), n_tasks)
        # Different settings replace it.
        d.start_monitor(["ai0", "ai1"], rate_hz=500.0)
        self.assertEqual(len(FakeTask.created), n_tasks + 1)
        self.assertTrue(FakeTask.created[n_tasks - 1].closed)

    def test_start_raises_without_data(self):
        d = self.driver("PXI1Slot2")
        with mock.patch.object(FakeTask, "read", side_effect=RuntimeError("no clock")):
            with self.assertRaises(RuntimeError):
                d.start_monitor(["ai0"])
        self.assertIsNone(d.get_monitor_data())
        self.assertFalse(FakeTask.ai_open)

    def test_no_monitor(self):
        d = self.driver("PXI1Slot2")
        with self.assertRaises(RuntimeError):
            d.read_monitor()
        d.stop_monitor()
        d.stop_monitor()
        self.assertIsNone(d.get_monitor_data())

    def test_stop(self):
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"])
        d.stop_monitor()
        self.assertTrue(all(t.closed for t in FakeTask.created if t.ai_channels))
        with self.assertRaises(RuntimeError):
            d.read_monitor()

    def test_paused_for_immediate_ai_read(self):
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"], rate_hz=1000.0)
        time.sleep(0.05)
        self.assertEqual(d.get_ai_voltage("ai2"), 1.5)
        self.assertEqual(d.get_ai_voltage("ai2", num_samples=4), [1.5] * 4)
        self.assertFalse(FakeTask.ai_overlap)
        self.assertTrue(d._monitor.running)
        self.assertEqual(sum(1 for c in d.log.info.call_args_list if "paused" in str(c)), 1)
        self.assertAlmostEqual(d.read_monitor()["ai0"], 0.45)

    def test_paused_for_armed_ai_stack(self):
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"], rate_hz=1000.0)
        d.build_stack()
        d.get_ai_voltage("ai2", num_samples=10, sample_rate=1000)
        h = d.arm()
        self.assertFalse(d._monitor.running)
        before = d.get_monitor_data()["data"].shape[1]
        time.sleep(0.1)
        d.finalize(h)
        self.assertFalse(FakeTask.ai_overlap)
        self.assertTrue(d._monitor.running)
        d.read_monitor()
        data = d.get_monitor_data()
        # The pause shows as NaN, so k / rate_hz stays on the PC clock.
        self.assertGreater(data["data"].shape[1], before + 50)
        self.assertTrue(np.isnan(data["data"][0, before:]).any())

    def test_resumed_when_arm_fails(self):
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"])
        d.build_stack()
        d.get_ai_voltage("ai2", num_samples=10, sample_rate=1000)
        FakeTask.fail_start = "PXI1Slot2/ai2"
        with self.assertRaises(RuntimeError):
            d.arm()
        FakeTask.fail_start = None
        self.assertTrue(d._monitor.running)

    def test_concurrent_polling(self):
        # The viewer polls on its own thread while the experiment arms,
        # finalizes and writes statics.
        d = self.driver("PXI1Slot2")
        d.start_monitor(["ai0"])
        errors = []
        stop = threading.Event()

        def poll():
            try:
                while not stop.is_set():
                    d.get_output_position()
                    d.get_sequence_record()
                    d.get_events()
                    d.get_monitor_data()
            except Exception as exc:
                errors.append(exc)

        th = threading.Thread(target=poll)
        th.start()
        for i in range(30):
            d.build_stack()
            d.set_ao_voltage("ao0", [0.0, float(i)], sample_rate=1000)
            d.finalize(d.arm())
            d.write_static(ao={"ao0": 0.0})
        stop.set()
        th.join()
        self.assertEqual(errors, [])
        self.assertEqual(d.get_events()["next"], 30)


# -----------------------------
# RPC layer
# -----------------------------

class TestRpc(_Base):
    def test_client_service_roundtrip(self):
        d = self.driver("PXI1Slot2")
        service = rpc.Service()
        service.assign_module(d)
        client = rpc.Client.__new__(rpc.Client)
        client._service = service

        client.write_static(ao={"ao1": 0.3})
        d.build_stack()
        d.set_ao_voltage("ao0", [0.0, 1.0, 1.0], sample_rate=1000)
        h = client.arm()
        rec = client.get_sequence_record()
        np.testing.assert_array_equal(rec["channels"]["ao0"]["index"], [0, 1])
        self.assertIsNone(client.get_sequence_record(since_id=rec["id"]))
        self.assertEqual(client.get_output_position()["pattern"]["n_samples"], 3)
        self.assertEqual(client.get_events(since_seq=0)["events"][0]["channel"], "ao1")
        client.start_monitor(["ai0"], rate_hz=1000.0)
        self.assertAlmostEqual(client.read_monitor()["ai0"], 0.45)
        self.assertEqual(client.get_monitor_data(since_index=0)["channels"], ["ai0"])
        client.stop_monitor()
        self.assertIsNone(client.get_monitor_data())
        client.finalize(h)
        self.assertIsNone(client.get_output_position()["pattern"])
        # Every payload crosses the wire pickled.
        self.assertIsInstance(service.exposed_get_output_position(), bytes)
        pickle.loads(service.exposed_get_sequence_record())


if __name__ == "__main__":
    unittest.main()
