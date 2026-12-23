"""Offline tests for Driver.capture_ai_pulses and its incremental reader (no hardware)."""

import importlib.util
from pathlib import Path
import pickle
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pylabnet.hardware.quantum_machines.OPX1000 import Driver, _CaptureReader  # noqa: E402

HAVE_QUA = importlib.util.find_spec("qm") is not None


class FakeHandle:
    """A save_all result stream whose values become visible a few at a time."""

    def __init__(self, values):
        self.values = np.asarray(values)
        self.visible = 0

    def count_so_far(self):
        return self.visible

    def fetch(self, item, flat_struct=False):
        if item.stop > self.visible:
            raise AssertionError("fetched values that have not arrived")
        return self.values[item]

    def has_dataloss(self):
        return False


def fake_job(streams, label="capture"):
    handles = {"{}__{}".format(label, name): FakeHandle(v) for name, v in streams.items()}
    job = Mock()
    job.get_status.return_value = "Running"
    job.result_handles.get.side_effect = handles.get
    return job, handles


def show(handles, **visible):
    for name, count in visible.items():
        handles["capture__" + name].visible = count


SPEC = {"kind": "capture", "num_blocks": 6, "block_ns": 16000, "bin_ns": 4000,
        "num_bins": 4, "max_tags": 2, "threshold_adc": -300, "polarity": "Below"}


def streams(unit=4):
    # Six blocks; block 1 has 1 pulse, so blocks 1 and 2 are sent out; block 4
    # has 3 pulses (more than max_tags), so 4 and 5 are sent out.
    starts_ns = np.array([0, 16100, 32200, 48300, 70000, 86100])  # 21.6 us gap before block 4
    return {
        "ts": 1000 + starts_ns // unit,
        "block": [1, 2, 4, 5],
        "counts": [1, 0, 3, 0],
        "tags": [500, 20, 40],  # block 1: one tag; block 4: max_tags of its 3
        "bins": np.arange(16, dtype=float),
    }


class CaptureReaderTests(unittest.TestCase):
    def test_reads_pulses_and_gaps_as_they_arrive(self):
        job, handles = fake_job(streams())
        reader = _CaptureReader(job, "capture", SPEC)
        show(handles, ts=3, block=1, counts=1, tags=1, bins=4)
        first = reader.poll()
        self.assertEqual(len(first["events"]), 1)
        event = first["events"][0]
        self.assertEqual((event["block"], event["t_ns"], event["counts"]), (1, 16100, 1))
        self.assertEqual(event["tags_ns"], [500])
        self.assertEqual(event["bins"], [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(first["timestamp_unit_ns"], 4)
        self.assertEqual(first["dead_ns"], 200)
        self.assertFalse(first["finished"])

        # Block 2 has arrived but block 4's tags/bins are only partly there.
        show(handles, ts=5, block=3, counts=3, tags=2, bins=10)
        second = reader.poll()
        self.assertEqual([e["block"] for e in second["events"]], [2])
        self.assertEqual(second["new_gaps"], [(48300 + 16000, 70000 - 64300)])

        show(handles, ts=6, block=4, counts=4, tags=3, bins=16)
        job.get_status.return_value = "Done"
        last = reader.poll()
        self.assertEqual([e["block"] for e in last["events"]], [4, 5])
        self.assertEqual(last["events"][0]["tags_ns"], [20, 40])
        self.assertTrue(last["events"][0]["saturated"])
        self.assertEqual(last["events"][1]["t_ns"], 86100)
        self.assertTrue(last["finished"])
        self.assertEqual(last["blocks_measured"], 6)
        self.assertEqual(last["span_ns"], 86100 + 16000)
        self.assertEqual(last["dead_ns"], 4 * 100 + 5700)
        job.result_handles.wait_for_all_values.assert_called_once()

    def test_nanosecond_timestamps_are_recognised(self):
        job, handles = fake_job(streams(unit=1))
        show(handles, ts=6, block=4, counts=4, tags=3, bins=16)
        job.get_status.return_value = "Done"
        update = _CaptureReader(job, "capture", SPEC).poll()
        self.assertEqual(update["timestamp_unit_ns"], 1)
        self.assertEqual([e["t_ns"] for e in update["events"]], [16100, 32200, 70000, 86100])

    def test_waits_for_a_blocks_start_time(self):
        job, handles = fake_job(streams())
        reader = _CaptureReader(job, "capture", SPEC)
        show(handles, ts=1, block=1, counts=1, tags=1, bins=4)
        self.assertEqual(reader.poll()["events"], [])
        show(handles, ts=3)
        self.assertEqual(len(reader.poll()["events"]), 1)

    def test_old_start_times_are_dropped(self):
        job, handles = fake_job(streams())
        reader = _CaptureReader(job, "capture", SPEC)
        reader.MAX_TIMES_KEPT = 2
        show(handles, ts=6)
        reader.poll()
        self.assertLessEqual(reader._times.size, 2)
        show(handles, block=1, counts=1, tags=1, bins=4)
        job.get_status.return_value = "Done"
        event = reader.poll()["events"][0]
        self.assertTrue(event["time_estimated"])  # its start time was no longer held

    def test_stash_keeps_results_for_a_later_poll(self):
        job, handles = fake_job(streams())
        show(handles, ts=6, block=4, counts=4, tags=3, bins=16)
        job.get_status.return_value = "Done"
        reader = _CaptureReader(job, "capture", SPEC)
        reader.stash()
        job.result_handles.get.side_effect = None  # the QM is gone
        self.assertEqual(len(reader.poll()["events"]), 4)
        self.assertEqual(reader.poll()["events"], [])


class CaptureDriverTests(unittest.TestCase):
    def setUp(self):
        self.driver = Driver(dummy=True)
        self.driver.build_stack()

    def test_spec_and_config(self):
        element = self.driver.capture_ai_pulses(1, 1001, threshold_adc=-300, fem_slot=4)
        spec = self.driver._result_specs["capture"]
        self.assertEqual((spec["num_blocks"], spec["num_bins"]), (1002, 4000))
        pulse = self.driver.config["pulses"][element + "_pulse"]
        weights = self.driver.config["integration_weights"][pulse["integration_weights"]["box"]]
        self.assertEqual(weights["cosine"], [(1.0, 16000)])
        self.assertEqual(self.driver.config["elements"][element]["outputs"],
                         {"out1": ("con1", 4, 1)})
        tagging = self.driver.config["elements"][element]["timeTaggingParameters"]
        self.assertEqual((tagging["signalThreshold"], tagging["signalPolarity"]), (-300, "Below"))

    def test_rejects_bad_settings_before_changing_config(self):
        for kwargs in ({"num_blocks": 0}, {"bin_ns": 6}, {"bin_ns": 128}, {"block_ns": 16004},
                       {"block_ns": 1000, "bin_ns": 24}, {"threshold_adc": 4000},
                       {"polarity": "Up"}, {"max_tags": 2000}):
            with self.subTest(kwargs=kwargs):
                args = dict({"ai_channel": 1, "num_blocks": 10, "threshold_adc": -300}, **kwargs)
                with self.assertRaises(ValueError):
                    self.driver.capture_ai_pulses(**args)
                self.assertEqual(self.driver.config["elements"], {})

    @unittest.skipUnless(HAVE_QUA, "needs qm-qua")
    def test_program_builds_with_five_streams(self):
        self.driver.capture_ai_pulses(1, 10, threshold_adc=-300)
        self.driver.build_program()
        self.assertEqual(sorted(self.driver._qua_streams), [
            "capture__bins", "capture__block", "capture__counts", "capture__tags", "capture__ts"])

    def test_update_needs_a_capture_run(self):
        with self.assertRaisesRegex(RuntimeError, "No capture"):
            self.driver.get_capture_update()

    def test_server_pickles_updates(self):
        from pylabnet.network.client_server.OPX1000 import Service
        service = Service()
        module = Mock(job=None)
        module.get_capture_update.return_value = {"events": [], "finished": True}
        service.assign_module(module)
        self.assertEqual(pickle.loads(service.exposed_get_capture_update("capture")),
                         {"events": [], "finished": True})
        service.exposed_capture_ai_pulses(ai_channel=1, num_blocks=4)
        module.capture_ai_pulses.assert_called_once_with(ai_channel=1, num_blocks=4)


if __name__ == "__main__":
    unittest.main()
