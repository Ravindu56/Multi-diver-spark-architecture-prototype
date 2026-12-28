"""run_kmeans_allreduce: stop rule, reseeding and final score.

CI-safe: mpi4py is a stub and the Spark-facing helpers are replaced by numpy fakes.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mpj_spark.applications.kmeans import allreduce, local_iteration, partition


class _OneRankComm:
    """Single-rank communicator: every collective is the identity."""

    def Allreduce(self, send, recv, op=None):  # noqa: N802
        recv[0][...] = send[0]

    def Bcast(self, buf, root=0):  # noqa: N802
        pass

    def bcast(self, obj, root=0):
        return obj

    def allreduce(self, obj):
        return obj

    def Barrier(self):  # noqa: N802
        pass


class _FakeRDD:
    def __init__(self):
        self.seeds = []

    def count(self):
        return 4

    def unpersist(self):
        pass

    def takeSample(self, replace, n, seed=None):  # noqa: N802
        self.seeds.append(seed)
        return [np.array([9.0, 9.0])]


@pytest.fixture
def fake_mpi(monkeypatch):
    mpi = SimpleNamespace(SUM="sum", DOUBLE="double", INT="int")
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))


def _run(monkeypatch, tmp_path, path, tol, max_iter):
    """Drive the loop so that successive centroid sets are exactly ``path[1:]``."""
    (tmp_path / "in.csv").write_text("1,2\n" * 5)
    rdd = _FakeRDD()
    steps = iter(path[1:])
    scored = []

    def _wcss(points, cents):
        scored.append(np.array(cents))
        return float(np.sum(cents))

    monkeypatch.setattr(
        partition,
        "partition_and_init_spark",
        lambda **kw: (str(tmp_path / "p.csv"), SimpleNamespace(stop=lambda: None)),
    )
    monkeypatch.setattr(local_iteration, "load_partition_rdd", lambda spark, p: rdd)
    monkeypatch.setattr(local_iteration, "init_centroids", lambda *a, **k: path[0].copy())
    monkeypatch.setattr(
        local_iteration, "compute_local_stats", lambda r, c: (next(steps), np.ones(len(c)))
    )
    monkeypatch.setattr(allreduce, "_compute_local_wcss", _wcss)
    out = allreduce.run_kmeans_allreduce(
        _OneRankComm(), 0, 1, str(tmp_path / "in.csv"), k=1, max_iter=max_iter, tol=tol,
        metrics_output_dir=str(tmp_path),
    )  # fmt: skip
    return out, scored


def test_shift_is_between_consecutive_centroid_sets(fake_mpi, monkeypatch, tmp_path):
    path = [np.array([[x, 0.0]]) for x in (0.0, 10.0, 13.0, 14.0)]
    out, _ = _run(monkeypatch, tmp_path, path, tol=1e-9, max_iter=3)
    assert [r["centroid_shift"] for r in out["metrics"]] == [10.0, 3.0, 1.0]


def test_stops_at_the_first_small_step(fake_mpi, monkeypatch, tmp_path):
    path = [np.array([[x, 0.0]]) for x in (0.0, 10.0, 10.0, 10.0)]
    out, _ = _run(monkeypatch, tmp_path, path, tol=1e-4, max_iter=3)
    assert out["converged"] is True
    assert out["iterations_run"] == 2


def test_final_wcss_scores_the_returned_centroids(fake_mpi, monkeypatch, tmp_path):
    path = [np.array([[x, 0.0]]) for x in (0.0, 10.0, 13.0)]
    out, scored = _run(monkeypatch, tmp_path, path, tol=1e-9, max_iter=2)
    np.testing.assert_array_equal(scored[-1], path[-1])
    assert out["final_wcss"] == 13.0


def test_run_writes_a_manifest_with_dropped_rows(fake_mpi, monkeypatch, tmp_path):
    path = [np.array([[x, 0.0]]) for x in (0.0, 1.0)]
    _run(monkeypatch, tmp_path, path, tol=1e-9, max_iter=1)
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert (manifest["rows_used"], manifest["dropped_rows"]) == (4, 1)
    assert manifest["sync_mode"] == "allreduce_mpi"


def test_prepared_partition_is_not_split_again(fake_mpi, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(partition, "partition_and_init_spark", lambda **kw: seen.append(kw))
    monkeypatch.setattr(local_iteration, "load_partition_rdd", lambda s, p: _FakeRDD())
    monkeypatch.setattr(local_iteration, "init_centroids", lambda *a, **k: np.zeros((1, 2)))
    monkeypatch.setattr(
        local_iteration, "compute_local_stats", lambda r, c: (np.ones((1, 2)), np.ones(1))
    )
    monkeypatch.setattr(allreduce, "_compute_local_wcss", lambda p, c: 1.0)
    out = allreduce.run_kmeans_allreduce(
        _OneRankComm(), 0, 1, "part.csv", k=1, max_iter=1,
        metrics_output_dir=str(tmp_path), spark=object(),
    )  # fmt: skip
    assert seen == [] and out["row_count"] == 4


def test_empty_cluster_reseed_is_repeatable(fake_mpi):
    def seeds(run_seed, iteration):
        rdd = _FakeRDD()
        allreduce.allreduce_centroids(
            _OneRankComm(), 0, np.zeros((2, 2)), np.zeros(2), rdd,
            seed=run_seed, iteration=iteration,
        )  # fmt: skip
        return rdd.seeds

    assert seeds(42, 3) == seeds(42, 3)
    assert len(set(seeds(42, 3) + seeds(42, 4) + seeds(43, 3))) == 6
