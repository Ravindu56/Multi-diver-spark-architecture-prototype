"""A failing rank must abort the whole MPI job instead of leaving it hung.

CI-safe: mpi4py is a stub (no libmpi) and no Spark session is started.
"""

from __future__ import annotations

import runpy
import sys
import types
import warnings

import pytest

from mpj_spark.applications.kmeans import partition as kmeans_partition
from mpj_spark.applications.logreg import allreduce as logreg_allreduce
from mpj_spark.applications.logreg import cli as logreg_cli
from mpj_spark.utils.mpi_abort import abort_on_error


class FakeComm:
    def __init__(self):
        self.abort_codes = []

    def Get_rank(self):  # noqa: N802 (mpi4py API)
        return 1

    def Get_size(self):  # noqa: N802 (mpi4py API)
        return 2

    def Abort(self, code=0):  # noqa: N802 (mpi4py API)
        self.abort_codes.append(code)


@pytest.fixture
def comm(monkeypatch):
    fake = FakeComm()
    mpi = types.ModuleType("mpi4py.MPI")
    mpi.COMM_WORLD = fake
    pkg = types.ModuleType("mpi4py")
    pkg.MPI = mpi
    monkeypatch.setitem(sys.modules, "mpi4py", pkg)
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", mpi)
    return fake


def _dead_jvm(*args, **kwargs):
    raise ConnectionRefusedError("JVM is gone")


def test_success_does_not_abort():
    fake = FakeComm()
    with abort_on_error(fake):
        pass
    assert fake.abort_codes == []


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (RuntimeError("boom"), 1),
        (KeyboardInterrupt(), 1),
        (SystemExit(3), 3),
        (SystemExit("message"), 1),
    ],
)
def test_failure_aborts_and_logs_the_traceback(exc, code, caplog):
    fake = FakeComm()
    with pytest.raises(type(exc)), abort_on_error(fake):
        raise exc
    assert fake.abort_codes == [code]
    assert caplog.records[-1].exc_info[1] is exc


@pytest.mark.parametrize("code", [None, 0])
def test_successful_system_exit_does_not_abort(code):
    fake = FakeComm()
    with pytest.raises(SystemExit), abort_on_error(fake):
        raise SystemExit(code)
    assert fake.abort_codes == []


def test_logreg_cli_aborts_when_the_run_fails(comm, monkeypatch, tmp_path):
    monkeypatch.setattr(logreg_allreduce, "run_logreg_allreduce", _dead_jvm)
    with pytest.raises(ConnectionRefusedError):
        logreg_cli.main(["--input", "unused.csv", "--output", str(tmp_path)])
    assert comm.abort_codes == [1]


def test_kmeans_entry_point_aborts_when_the_run_fails(comm, monkeypatch, tmp_path):
    monkeypatch.setattr(kmeans_partition, "partition_and_init_spark", _dead_jvm)
    monkeypatch.setattr(sys, "argv", ["prog", "--input", "unused.csv", "--output", str(tmp_path)])
    with warnings.catch_warnings(), pytest.raises(ConnectionRefusedError):
        # runpy warns when the module was already imported by another test.
        warnings.simplefilter("ignore", RuntimeWarning)
        runpy.run_module("mpj_spark.applications.kmeans.allreduce", run_name="__main__")
    assert comm.abort_codes == [1]
