"""Two SEPARATE OPX1000 jobs at the same time, one per LF-FEM (DataTaker experiment).

Use the DataTaker config data_taker_OPX1000_two_jobs, which starts two OPX1000
servers (device configs OPX1000 and OPX1000_2). Each server has its own driver and
therefore its own job, like two people's scripts. Server 1 runs a long pulse train
on slot A; while it is still running, server 2 starts a pulse train on slot B.
The test passes if job B starts without stopping job A and both finish.

The jobs are NOT synchronized (each starts when it is submitted), and each claims
only its own module. Put both outputs on a scope (50 ohm inputs) to watch the two
trains overlap in time. Stop cancels both jobs.
"""

import time

import numpy as np

from pylabnet.scripts.data_center.opx1000_test_helpers import (
    integer, prepare_plot_updates, report_error, request_plot_update,
)

INIT_DICT = {
    "slot_a": {"Job A (server OPX1000) LF slot": "3"},
    "slot_b": {"Job B (server OPX1000_2) LF slot": "4"},
    "ao_channel": {"Analog output on both slots (1-8)": "1"},
    "amplitude_a_v": {"Job A voltage (V into 50 ohms)": "0.1"},
    "amplitude_b_v": {"Job B voltage (V into 50 ohms)": "0.2"},
    "width_ns": {"Pulse high time (ns)": "1000"},
    "period_ns": {"Pulse period (ns)": "10000"},
    "pulse_count": {"Pulses per job (count * period = run time)": "1000000"},
}

FINISHED = ("Done", "Canceled", "Error")


def define_dataset():
    return "Dataset"


def configure(**kwargs):
    dataset = kwargs["dataset"]
    missing = [name for name in ("OPX1000_OPX1000", "OPX1000_OPX1000_2") if name not in kwargs]
    if missing:
        raise KeyError("Missing OPX1000 client(s) {}; use the data_taker_OPX1000_two_jobs "
                       "config, which starts both servers".format(missing))
    dataset.opx_a = kwargs["OPX1000_OPX1000"]
    dataset.opx_b = kwargs["OPX1000_OPX1000_2"]
    prepare_plot_updates(dataset)
    dataset.add_child(name="job B", new_plot=False)  # second curve, same graph
    dataset.graph.setLabel("bottom", "Time", units="ns")
    dataset.graph.setLabel("left", "Output voltage", units="V")
    dataset.graph.setTitle("Commanded pulse trains: job A and job B (verify on scope)")


def _status(opx):
    return opx.get_status()["status"]


def experiment(**kwargs):
    dataset, thread = kwargs["dataset"], kwargs["thread"]
    opx_a, opx_b = dataset.opx_a, dataset.opx_b
    log = dataset.log
    try:
        if not thread.running:
            return
        slot_a, slot_b = integer(dataset, "slot_a"), integer(dataset, "slot_b")
        if slot_a == slot_b:
            raise ValueError("Use two different LF slots for job A and job B")
        channel = integer(dataset, "ao_channel")
        amp_a = float(dataset.get_input_parameter("amplitude_a_v"))
        amp_b = float(dataset.get_input_parameter("amplitude_b_v"))
        width, period = integer(dataset, "width_ns"), integer(dataset, "period_ns")
        count = integer(dataset, "pulse_count")
        run_s = count * period * 1e-9
        if run_s < 3:
            log.warn("Run time is only {:.2f} s; job A may finish before job B starts".format(run_s))

        # Each server builds its own sequence; each job claims only its own slot.
        for opx, slot, amp in ((opx_a, slot_a, amp_a), (opx_b, slot_b, amp_b)):
            opx.build_stack()
            opx.pulse_train(channel, count, period, amplitude=amp, length=width, fem_slot=slot)

        # Commanded preview of the first few periods (not a measurement).
        time_ns = np.arange(min(5 * period, count * period))
        high = (time_ns % period) < width
        dataset.set_data(amp_a * high, x=time_ns)
        dataset.children["job B"].set_data(amp_b * high, x=time_ns)
        request_plot_update(dataset)

        log.info("Starting job A on slot {} (~{:.1f} s)".format(slot_a, run_s))
        info_a = opx_a.execute(wait=False)
        time.sleep(1.0)
        log.info("Job A status: {}".format(_status(opx_a)))

        log.info("Starting job B on slot {} while job A runs".format(slot_b))
        try:
            info_b = opx_b.execute(wait=False)
        except Exception as error:
            log.error("FAIL: job B could not start ({}); job A status: {}".format(
                error, _status(opx_a)))
            raise
        time.sleep(1.0)
        states = {"A": _status(opx_a), "B": _status(opx_b)}
        log.info("Status now: job A = {A}, job B = {B}".format(**states))
        if states["B"] == "In queue":
            log.warn("Job B is queued behind job A: the controller is not running the "
                     "two modules' jobs in parallel")
        both_running = states["A"] == "Running" and states["B"] == "Running"

        deadline = time.monotonic() + run_s + 60
        while thread.running and time.monotonic() < deadline:
            states = {"A": _status(opx_a), "B": _status(opx_b)}
            if all(state in FINISHED for state in states.values()):
                break
            time.sleep(0.2)
        if not thread.running:
            log.info("Stopped by user; cancelling both jobs")
            return
        log.info("Final status: job A = {A}, job B = {B}".format(**states))

        passed = both_running and states["A"] == "Done" and states["B"] == "Done"
        if passed:
            log.info("PASS: two separate jobs ran at the same time on slots {} and {}".format(
                slot_a, slot_b))
        else:
            log.warn("CHECK: the jobs did not both run concurrently and finish; see statuses")
        log.update_metadata(opx1000_two_module_jobs={
            "job_a": info_a, "job_b": info_b, "slot_a": slot_a, "slot_b": slot_b,
            "ao_channel": channel, "amplitude_a_v": amp_a, "amplitude_b_v": amp_b,
            "width_ns": width, "period_ns": period, "pulse_count": count,
            "both_running": both_running, "final_status": states, "passed": passed,
        })
    except Exception as error:
        report_error(kwargs, error)
    finally:
        # Release both servers' QMs (stops any job still running, e.g. after Stop).
        for opx in (opx_a, opx_b):
            try:
                opx.close()
            except Exception:
                pass
        request_plot_update(dataset)
        thread.running = False
