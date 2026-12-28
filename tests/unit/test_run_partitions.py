"""Partition isolation between runs, and seeded K-Means data."""

from __future__ import annotations

from pathlib import Path

from mpj_spark.core.file_manager import MPJSparkFileManager, new_run_id, remove_run_partitions
from mpj_spark.utils.dataset_generator import generate_numeric_dataset


def _split(root, text, run_id):
    src = Path(root) / f"{run_id}.txt"
    src.write_text(text)
    fm = MPJSparkFileManager(str(root), run_id=run_id)
    return [m["partition_path"] for m in fm.dynamic_partition(str(src), 2)]


def test_runs_do_not_overwrite_each_other(tmp_path):
    a = _split(tmp_path, "a1\na2\n", "run-a")
    b = _split(tmp_path, "b1\nb2\n", "run-b")
    assert Path(a[0]).read_text() == "a1\n"
    assert Path(b[0]).read_text() == "b1\n"


def test_remove_run_partitions_keeps_other_runs(tmp_path):
    a = _split(tmp_path, "a1\na2\n", "run-a")
    b = _split(tmp_path, "b1\nb2\n", "run-b")
    remove_run_partitions(a[0])
    assert not Path(a[0]).parent.exists()
    assert Path(b[0]).exists()


def test_remove_run_partitions_ignores_paths_outside_a_run_folder(tmp_path):
    shared = _split(tmp_path, "x\ny\n", None)
    other = tmp_path / "keep" / "data.csv"
    other.parent.mkdir()
    other.write_text("1\n")
    remove_run_partitions(shared[0])
    remove_run_partitions(str(other))
    assert Path(shared[0]).exists() and other.exists()


def test_run_ids_are_unique():
    assert len({new_run_id() for _ in range(50)}) == 50


def test_kmeans_dataset_depends_only_on_its_seed(tmp_path):
    def data(name, seed):
        generate_numeric_dataset(str(tmp_path / name), size_mb=1, num_features=3, seed=seed)
        return (tmp_path / name).read_bytes()

    first = data("a", 42)
    assert data("b", 42) == first
    assert data("c", 43) != first
