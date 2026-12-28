"""sync_mode="none" of the Allreduce runners (Baseline 2, #51), with three real ranks.

CI-safe: ranks are threads over a small in-process communicator and Spark is a list.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mpj_spark.applications.kmeans import allreduce as km
from mpj_spark.applications.kmeans import local_iteration
from mpj_spark.applications.kmeans import partition as km_partition
from mpj_spark.applications.logreg import allreduce as lr
from mpj_spark.applications.logreg import local_gradient
from mpj_spark.applications.logreg import partition as lr_partition

SIZE = 3


class ThreadComm:
    def __init__(self, size):
        self.size, self.slots = size, [None] * size
        self.barrier = threading.Barrier(size, timeout=20)
        self.local = threading.local()

    def _gather(self, obj):
        self.slots[self.local.rank] = obj
        self.barrier.wait()
        out = list(self.slots)
        self.barrier.wait()
        return out

    def allreduce(self, obj):
        values = self._gather(obj)
        return sum(values[1:], values[0])

    def bcast(self, obj, root=0):
        return self._gather(obj)[root]

    def Allreduce(self, send, recv, op=None):  # noqa: N802
        recv[0][...] = sum(self._gather(send[0].copy()))

    def Bcast(self, buf, root=0):  # noqa: N802
        buf[0][...] = self._gather(buf[0].copy())[root]

    def Barrier(self):  # noqa: N802
        self._gather(None)


class SelfComm:
    def Allreduce(self, send, recv, op=None):  # noqa: N802
        recv[0][...] = send[0]

    def Bcast(self, buf, root=0):  # noqa: N802
        pass

    def bcast(self, obj, root=0):
        return obj

    def Barrier(self):  # noqa: N802
        pass


class ListRDD:
    def __init__(self, rows):
        self.rows = rows

    def count(self):
        return len(self.rows)

    def unpersist(self):
        pass


@pytest.fixture
def world(monkeypatch):
    comm = ThreadComm(SIZE)
    mpi = SimpleNamespace(SUM="sum", DOUBLE="double", INT="int", COMM_SELF=SelfComm())
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(MPI=mpi))

    def run(fn):
        out, errors = [None] * SIZE, []

        def rank_main(rank):
            comm.local.rank = rank
            try:
                out[rank] = fn(comm, rank)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                comm.barrier.abort()

        threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(SIZE)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if errors:
            raise errors[0]
        return out

    return run


def _loss(X, y, w):
    p = np.clip(1 / (1 + np.exp(-X @ w)), 1e-15, 1 - 1e-15)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def test_logreg_none_averages_independent_models(world, monkeypatch, tmp_path):
    rng = np.random.default_rng(0)
    parts = []
    for n in (40, 60, 80):  # unequal, so the row weighting matters
        X = rng.normal(size=(n, 3))
        parts.append((X, (X[:, 0] - X[:, 1] + rng.normal(size=n) > 0).astype(float)))
    source = tmp_path / "in.csv"
    source.write_text("1,2,3,1\n" * 180)

    monkeypatch.setattr(
        lr_partition,
        "partition_and_init_spark",
        lambda **kw: (str(tmp_path / "p"), SimpleNamespace(stop=lambda: None), 3),
    )
    monkeypatch.setattr(
        local_gradient,
        "load_and_cache_rdd",
        lambda spark, path, nf, comm, rank: ListRDD(list(zip(*parts[rank], strict=True))),
    )

    def xy(rdd):
        return np.array([r[0] for r in rdd.rows]), np.array([r[1] for r in rdd.rows])

    def grad(rdd, w):
        X, y = xy(rdd)
        return X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y), len(y)

    monkeypatch.setattr(local_gradient, "compute_gradient_spark", grad)
    monkeypatch.setattr(lr, "compute_local_loss", lambda rdd, w, n=None: _loss(*xy(rdd), w))

    def train(mode):
        out_dir = tmp_path / mode
        results = world(
            lambda comm, rank: lr.run_logreg_allreduce(
                comm,
                rank,
                SIZE,
                str(source),
                max_epochs=5,
                learning_rate=0.5,
                tol=0.0,
                metrics_output_dir=str(out_dir),
                sync_mode=mode,
            )
        )
        return results, json.loads((out_dir / "run_manifest.json").read_text())

    results, manifest = train("none")

    # Reference: the same schedule on each partition alone, then the row-weighted mean.
    total = np.zeros(3)
    for X, y in parts:
        w = np.zeros(3)
        for epoch in range(5):
            g = X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y)
            w = w - lr._cosine_lr(epoch, 5, 0.5) * (g + 0.01 * w)
        total += len(y) * w
    expected = total / 180
    for r in results:
        np.testing.assert_allclose(r["weights"], expected, rtol=1e-12)
    X_all, y_all = np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    assert results[0]["run_summary"]["final_loss"] == pytest.approx(_loss(X_all, y_all, expected))
    assert manifest["sync_mode"] == "none"
    assert manifest["rows_used"] == 180

    synced, manifest = train("allreduce_mpi")
    assert manifest["sync_mode"] == "allreduce_mpi"
    assert not np.allclose(synced[0]["weights"], expected)
    assert synced[0]["run_summary"]["final_loss"] == pytest.approx(
        _loss(X_all, y_all, np.array(synced[0]["weights"]))
    )


def test_kmeans_none_merges_clusters_by_row_count(world, monkeypatch, tmp_path):
    rng = np.random.default_rng(1)
    parts = [
        np.vstack([rng.normal(0, 1, (n, 2)), rng.normal(6, 1, (2 * n, 2))]) for n in (20, 30, 50)
    ]
    source = tmp_path / "in.csv"
    source.write_text("1,2\n" * 300)
    init = np.array([[1.0, 1.0], [5.0, 5.0]])

    def stats(rdd, c):
        pts = np.asarray(rdd.rows)
        who = ((pts[:, None] - c[None]) ** 2).sum(2).argmin(1)
        sums = np.array([pts[who == j].sum(0) for j in range(len(c))])
        return sums, np.array([(who == j).sum() for j in range(len(c))], dtype=float)

    def wcss(rdd, c):
        return float(((np.asarray(rdd.rows)[:, None] - c[None]) ** 2).sum(2).min(1).sum())

    monkeypatch.setattr(
        km_partition,
        "partition_and_init_spark",
        lambda **kw: (str(kw["rank"]), SimpleNamespace(stop=lambda: None)),
    )
    monkeypatch.setattr(
        local_iteration, "load_partition_rdd", lambda spark, path: ListRDD(list(parts[int(path)]))
    )
    monkeypatch.setattr(local_iteration, "init_centroids", lambda *a, **k: init.copy())
    monkeypatch.setattr(local_iteration, "compute_local_stats", stats)
    monkeypatch.setattr(km, "_compute_local_wcss", wcss)

    out = world(
        lambda comm, rank: km.run_kmeans_allreduce(
            comm,
            rank,
            SIZE,
            str(source),
            k=2,
            max_iter=10,
            metrics_output_dir=str(tmp_path / "out"),
            sync_mode="none",
        )
    )

    sums, counts = np.zeros((2, 2)), np.zeros(2)
    for part in parts:
        c = init
        for _ in range(10):
            s, n = stats(ListRDD(part), c)
            c = s / n[:, None]
        s, n = stats(ListRDD(part), c)
        sums, counts = sums + s, counts + n
    expected = sums / counts[:, None]
    for r in out:
        np.testing.assert_allclose(r["global_centroids"], expected, rtol=1e-9)
    assert out[0]["final_wcss"] == pytest.approx(sum(wcss(ListRDD(p), expected) for p in parts))
    assert json.loads((tmp_path / "out" / "run_manifest.json").read_text())["sync_mode"] == "none"


def test_waiting_for_a_slow_rank_is_not_counted_as_exchange(world, monkeypatch, tmp_path):
    delay = 0.15
    (tmp_path / "in.csv").write_text("1,2\n" * 6)

    def stats(rdd, c):
        if rdd.rows == "slow":
            time.sleep(delay)
        return np.ones((1, 2)), np.ones(1)

    class Rows(ListRDD):
        def count(self):
            return 2

    monkeypatch.setattr(
        km_partition,
        "partition_and_init_spark",
        lambda **kw: (str(kw["rank"]), SimpleNamespace(stop=lambda: None)),
    )
    monkeypatch.setattr(
        local_iteration, "load_partition_rdd", lambda s, p: Rows("slow" if p == "1" else "fast")
    )
    monkeypatch.setattr(local_iteration, "init_centroids", lambda *a, **k: np.zeros((1, 2)))
    monkeypatch.setattr(local_iteration, "compute_local_stats", stats)
    monkeypatch.setattr(km, "_compute_local_wcss", lambda p, c: 1.0)
    out = world(
        lambda comm, rank: km.run_kmeans_allreduce(
            comm,
            rank,
            SIZE,
            str(tmp_path / "in.csv"),
            k=1,
            max_iter=1,
            metrics_output_dir=str(tmp_path / "out"),
        )
    )
    rows = [r["metrics"][0] for r in out]
    for fast in (rows[0], rows[2]):
        assert fast["wait_time_s"] > 0.8 * delay
        assert fast["sync_time_s"] - fast["wait_time_s"] < 0.5 * delay
    assert rows[1]["wait_time_s"] < 0.5 * delay  # the slow rank does not wait


@pytest.mark.parametrize("runner", [lr.run_logreg_allreduce, km.run_kmeans_allreduce])
def test_other_modes_are_rejected(runner, world):
    with pytest.raises(ValueError, match="unsupported sync_mode"):
        runner(None, 0, 1, "unused.csv", sync_mode="gossip")
