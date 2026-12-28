"""Coordinated path: mode support, LogReg mode parity, failed sessions, timing, binding."""

from __future__ import annotations

import json
import queue
import time

import pytest

from mpj_spark.applications.logreg import fedavg_mpi_run, nosync_run, queue_run
from mpj_spark.core.sync_modes import REGISTRY, check_supported
from mpj_spark.utils import load_timer, run_manifest
from mpj_spark.workers import spark_session, worker_mpi


def test_only_two_app_mode_pairs_are_rejected():
    rejected = set()
    for app in ("wordcount", "kmeans", "logreg"):
        for mode in REGISTRY:
            try:
                check_supported(app, mode)
            except ValueError:
                rejected.add((app, mode))
    assert rejected == {("kmeans", "ps_sync_fedavg_queue"), ("logreg", "allreduce_mpi")}


def test_nosync_and_queue_reuse_the_fedavg_loop(monkeypatch):
    calls = []
    monkeypatch.setattr(fedavg_mpi_run, "run", lambda **kw: calls.append(kw) or {})
    nosync_run.run("p.csv", worker_id=1)
    up, down = queue.Queue(), queue.Queue()
    queue_run.run("p.csv", worker_id=1, allreduce_up_queue=up, allreduce_down_queue=down)
    none, queued = calls
    assert none["comm"].bcast(*none["comm"].gather({"w": 1})) == {"w": 1}
    assert queued["comm"].gather({"w": 2}) is None
    assert up.get_nowait() == {"type": "weights", "w": 2}
    down.put({"w": 3})
    assert queued["comm"].bcast(None) == {"w": 3}
    assert (none["sync_mode"], queued["sync_mode"]) == ("none", "ps_sync_fedavg_queue")
    assert queued["loss_tol"] == 0.0


def test_queue_mode_without_queues_is_an_error():
    with pytest.raises(RuntimeError, match="needs both queues"):
        queue_run.run("p.csv")


def test_failed_spark_session_still_joins_the_split(monkeypatch):
    class Comm:
        def __init__(self):
            self.log = []

        def Get_rank(self):  # noqa: N802
            return 1

        def recv(self, source=0, tag=0):
            return {"partition_path": "x", "app": "kmeans", "sync_mode": "none"}

        def send(self, obj, dest=0, tag=0):
            self.log.append(tag)

        def Split(self, color, key):  # noqa: N802
            self.log.append("split")

    def fail(**kw):
        raise RuntimeError("no JVM")

    monkeypatch.setattr(worker_mpi, "build_spark_session", fail)
    monkeypatch.setattr(worker_mpi, "DevLogger", lambda worker_id: None)
    comm = Comm()
    worker_mpi.run_worker_mpi(comm)
    assert comm.log == [
        worker_mpi.TAG_READY, "split", worker_mpi.TAG_RESULT, worker_mpi.TAG_TIMING,
    ]  # fmt: skip


def test_nested_loads_are_counted_once():
    load_timer.reset()
    with load_timer.timed_load():
        with load_timer.timed_load():
            time.sleep(0.05)
    assert 0.05 <= load_timer.elapsed() < 0.09


def test_binding_check_warns_only_below_the_budget(monkeypatch, capsys):
    monkeypatch.setattr(spark_session.os, "sched_getaffinity", lambda pid: {0}, raising=False)
    assert spark_session.warn_if_bound_below(1) is False
    assert spark_session.warn_if_bound_below(2) is True
    assert "may use 1 CPU(s) but its core budget is 2" in capsys.readouterr().out


def test_manifest_identifies_the_run(monkeypatch, tmp_path):
    monkeypatch.setenv("MPJ_GIT_COMMIT", "abc123")
    data = tmp_path / "d.csv"
    data.write_text("1,2\n\n3,4\n")
    path = run_manifest.write_run_manifest(
        str(tmp_path), app="kmeans", sync_mode="none", input_file=str(data),
        num_drivers=2, params={"k": 3}, rows_used=2,
    )  # fmt: skip
    m = json.loads(open(path).read())
    assert (m["code_revision"], m["dataset"]["input_rows"], m["dropped_rows"]) == ("abc123", 2, 0)
