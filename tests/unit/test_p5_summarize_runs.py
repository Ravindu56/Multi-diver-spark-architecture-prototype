"""Tests for scripts/p5_summarize_runs.py (P5 per-configuration run summary)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sr = _load("p5_summarize_runs")

RUNLOG_HEADER = "name,cell,np,workload,param,rep,rc,wall_s,start\n"


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _lr_run(run_dir: Path, name: str, total: float, final_loss: str, ranks: int = 2, **kw):
    """Write a LogReg run in the runner layout: <run_dir>/<name>/<name>/..."""
    m = run_dir / name / name
    m.mkdir(parents=True)
    epochs = kw.get("epochs", 3)
    fields = [
        "epoch",
        "spark_time_s",
        "sync_time_s",
        "epoch_time_s",
        "grad_norm",
        "global_loss",
        "weight_norm",
        "loss_time_s",
    ]
    for r in range(ranks):
        weight = kw.get("weights", ["0.5"] * ranks)[r]
        rows = [
            {
                "epoch": e,
                "spark_time_s": 1.0,
                "sync_time_s": 0.25,
                "epoch_time_s": 2.0,
                "grad_norm": 0.1,
                "global_loss": final_loss if e == epochs - 1 else "0.7",
                "weight_norm": weight,
                "loss_time_s": 0.75,
            }
            for e in range(epochs)
        ]
        _write_csv(m / f"logreg_rank{r}_epochs.csv", fields, rows)
    (m / "logreg_rank0_run.json").write_text(
        json.dumps({"total_time_s": total, "epochs_run": epochs, "converged": True})
    )


def _km_run(run_dir: Path, name: str, total: float, wcss: str, iters: int = 2):
    m = run_dir / name / name
    m.mkdir(parents=True)
    fields = ["iteration", "spark_time_s", "sync_time_s", "iter_time_s", "centroid_shift"]
    fields += ["global_wcss", "sync_overhead_pct"]
    for r in range(2):
        rows = [
            {
                "iteration": i + 1,
                "spark_time_s": 4.0,
                "sync_time_s": 1.0,
                "iter_time_s": 5.0,
                "centroid_shift": "0.01",
                "global_wcss": wcss,
                "sync_overhead_pct": 20.0,
            }
            for i in range(iters)
        ]
        _write_csv(m / f"kmeans_metrics_rank{r}.csv", fields, rows)
    # aggregated file must not be picked up as a rank file
    _write_csv(m / "kmeans_metrics_aggregated.csv", ["rank"] + fields, [])
    run = {"total_time_s": total, "iterations_run": iters, "converged": False}
    (m / "kmeans_metrics_rank0.json").write_text(json.dumps({"run": run, "derived": {}}))


@pytest.fixture
def lr_dir(tmp_path):
    d = tmp_path / "20261115-000000-cellA"
    d.mkdir()
    log = [RUNLOG_HEADER]
    # pilot (excluded by default), two measured reps, one failed measured rep
    for rep, rc, wall, total in [(0, 0, 30, 25.0), (1, 0, 20, 17.0), (2, 0, 22, 19.0)]:
        name = f"lr-A-f10-r{rep}"
        log.append(f"{name},A,3,logreg,f10,{rep},{rc},{wall},2026-11-15T00:00:00+05:30\n")
        _lr_run(d, name, total, "0.65")
    log.append("lr-A-f10-r3,A,3,logreg,f10,3,1,5,2026-11-15T00:00:00+05:30\n")
    (d / "runlog.csv").write_text("".join(log))
    return d


def test_measured_reps_only_and_failed_counted(lr_dir):
    [c] = sr.summarize([str(lr_dir)])
    row = sr.to_row(c)
    assert (row["workload"], row["cell"], row["param"]) == ("logreg", "A", "f10")
    assert row["reps"] == 2 and row["failed"] == 1
    assert row["wall_s_mean"] == 21.0 and row["app_s_mean"] == 18.0
    assert row["startup_s_mean"] == 3.0
    # setup = app - sum(epoch_time_s) = 17 - 6 and 19 - 6
    assert row["setup_s_mean"] == 12.0
    assert (row["spark_s"], row["loss_s"], row["sync_s"], row["iter_s"]) == (1.0, 0.75, 0.25, 2.0)
    assert row["sync_pct"] == 12.5
    assert row["iterations"] == "3,3"
    assert row["all_converged"] is True and row["same_model_all_ranks"] is True
    assert row["final_objective"] == "0.65"


def test_include_pilot(lr_dir):
    [c] = sr.summarize([str(lr_dir)], include_pilot=True)
    assert len(c.apps) == 3


def test_different_final_model_across_ranks_is_flagged(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "runlog.csv").write_text(RUNLOG_HEADER + "lr-B-f50-r1,B,5,logreg,f50,1,0,10,x\n")
    _lr_run(d, "lr-B-f50-r1", 8.0, "0.6", ranks=2, weights=["0.5", "0.51"])
    [c] = sr.summarize([str(d)])
    assert sr.to_row(c)["same_model_all_ranks"] is False


def test_kmeans_and_multiple_dirs_sorted(tmp_path, lr_dir):
    k = tmp_path / "km"
    k.mkdir()
    (k / "runlog.csv").write_text(
        RUNLOG_HEADER
        + "km-B-1024mb-r1,B,5,kmeans,1024mb,1,0,40,x\n"
        + "km-B-500mb-r1,B,5,kmeans,500mb,1,0,20,x\n"
    )
    _km_run(k, "km-B-1024mb-r1", 36.0, "200.5")
    _km_run(k, "km-B-500mb-r1", 18.0, "100.5")
    rows = [sr.to_row(c) for c in sr.summarize([str(lr_dir), str(k)])]
    assert [(r["workload"], r["param"]) for r in rows] == [
        ("kmeans", "500mb"),
        ("kmeans", "1024mb"),
        ("logreg", "f10"),
    ]
    km = rows[0]
    assert km["loss_s"] == "" and km["sync_pct"] == 20.0
    assert km["setup_s_mean"] == 8.0  # 18 - 2 * 5
    assert km["all_converged"] is False and km["final_objective"] == "100.5"


def test_main_writes_csv_and_bad_dir_returns_2(tmp_path, lr_dir, capsys):
    out = tmp_path / "s.csv"
    assert sr.main([str(lr_dir), "--csv", str(out)]) == 0
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0].keys()) == sr.CSV_FIELDS and rows[0]["reps"] == "2"
    assert sr.main([str(tmp_path / "missing")]) == 2
    assert "no runlog.csv" in capsys.readouterr().err


def test_baseline2_is_kept_apart_and_scored_on_the_merged_model(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "runlog.csv").write_text(
        RUNLOG_HEADER.strip() + ",condition\n"
        "a,A,3,logreg,f10,1,0,30,t,control\n"
        "b,A,3,logreg,f10,1,0,30,t,baseline2\n"
    )
    _lr_run(d, "a", 20.0, "0.61")
    _lr_run(d, "b", 20.0, "0.62", weights=["0.5", "0.9"])  # ranks trained independently
    ranks = [
        {"total_time_s": 20.0, "epochs_run": 3, "converged": True, "final_loss": 0.6},
        {"total_time_s": 20.0, "epochs_run": 7, "converged": False, "final_loss": 0.6},
    ]
    for r, run in enumerate(ranks):
        (d / "b" / "b" / f"logreg_rank{r}_run.json").write_text(json.dumps(run))

    b2, control = (sr.to_row(c) for c in sr.summarize([str(d)]))

    assert (control["condition"], control["final_objective"]) == ("control", "0.61")
    assert control["same_model_all_ranks"] is True
    assert (b2["condition"], b2["final_objective"]) == ("baseline2", "0.6")
    assert (b2["iterations"], b2["all_converged"], b2["same_model_all_ranks"]) == ("7", False, "")


VMSTAT_HEAD = (
    "procs ---memory--- ---swap-- --io-- -system- ---cpu--- -----timestamp-----\n"
    " r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu   UTC\n"
)


def _vmstat(path: Path, samples: list[tuple[int, int]]):
    """samples: (free MB, idle %); 100 MB buffers and 200 MB cache, 2 % wait, 3 % steal."""
    lines = [
        f" 1  0  0 {free * 1024} {100 * 1024} {200 * 1024} 0 0 0 0 1 1 "
        f"{95 - idle} 0 {idle} 2 3 0 2026-11-15 14:08:15\n"
        for free, idle in samples
    ]
    path.write_text(VMSTAT_HEAD + "".join(lines))


def _sampled_run(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "runlog.csv").write_text(RUNLOG_HEADER + "a,A,3,logreg,f10,1,0,50,t\n")
    _lr_run(d, "a", 20.0, "0.6")
    for rank in range(2):
        path = d / "a" / "a" / f"logreg_rank{rank}_run.json"
        run = {"total_time_s": 20.0, "epochs_run": 3, "converged": True, "dataset_size": 500}
        path.write_text(json.dumps(run))
    mem = "      total used free shared buff/cache available\nMem: {} 1 1 1 1 1\nSwap: 0 0 0\n"
    (d / "a" / "mem-before.txt").write_text(
        "== host t nproc=22\n"
        + mem.format(15347)
        + "".join(f"== {n}\nt nproc=2\n" + mem.format(3000) for n in ("root", "w1", "w2"))
    )
    _vmstat(d / "a" / "vmstat-host.log", [(1, 1), (1, 1)])
    _vmstat(d / "a" / "vmstat-root.log", [(0, 95), (1700, 55), (1200, 35)])
    _vmstat(d / "a" / "vmstat-w1.log", [(0, 95), (900, 15), (1000, 5)])
    _vmstat(d / "a" / "vmstat-w2.log", [(0, 95), (700, 5), (1000, 15)])
    return d


def test_throughput_and_vm_resources(tmp_path):
    row = sr.to_row(sr.summarize([str(_sampled_run(tmp_path))])[0])
    assert row["rows_per_s"] == 20  # 2 ranks x 500 rows / 50 s
    # Busy excludes idle, wait and steal; the since-boot first sample is ignored.
    assert (row["cpu_root_pct"], row["cpu_worker_pct"]) == (50, 85)
    assert (row["mem_root_mb"], row["mem_worker_mb"]) == (1500, 2000)


def test_manifest_rows_win_and_missing_samples_leave_blanks(tmp_path):
    d = _sampled_run(tmp_path)
    (d / "a" / "a" / "run_manifest.json").write_text(json.dumps({"rows_used": 5000}))
    (d / "a" / "vmstat-w2.log").write_text("ssh: connect to host w2 port 22: No route\n")
    row = sr.to_row(sr.summarize([str(d)])[0])
    assert row["rows_per_s"] == 100
    assert row["cpu_root_pct"] == row["cpu_worker_pct"] == row["mem_worker_mb"] == ""


def test_driver_container_usage(tmp_path):
    d = _sampled_run(tmp_path)
    mb = 2**20

    def log(node, service, cores, mem_mb):
        lines = [
            f"{100 + i}.5 mpj_{service}.1.abc {int(i * cores * 1e6)} {mem_mb * mb} 1 {100 * mb}\n"
            for i in range(5)
        ]
        (d / "a" / f"container-{node}.log").write_text("cgroup unavailable: x\n" + "".join(lines))

    log("root", "mpi-root", 1.0, 700)
    log("w1", "mpi-worker-1", 2.0, 900)
    row = sr.to_row(sr.summarize([str(d)])[0])
    assert row["driver_cpu_p95"] == ""  # one of three drivers has no samples
    log("w2", "mpi-worker-2", 1.5, 800)
    row = sr.to_row(sr.summarize([str(d)])[0])
    assert (row["driver_cpu_p95"], row["driver_mem_mb"]) == (1.5, 800)


def test_sync_is_split_into_wait_and_exchange(tmp_path, lr_dir):
    d = tmp_path / "split"
    d.mkdir()
    (d / "runlog.csv").write_text(RUNLOG_HEADER + "a,A,3,logreg,f10,1,0,30,t\n")
    _lr_run(d, "a", 20.0, "0.6")
    for rank, wait in enumerate((0.2, 0.0)):
        path = d / "a" / "a" / f"logreg_rank{rank}_epochs.csv"
        with open(path, newline="") as fh:
            rows = [dict(r, wait_time_s=wait) for r in csv.DictReader(fh)]
        _write_csv(path, list(rows[0]), rows)
    row = sr.to_row(sr.summarize([str(d)])[0])
    assert (row["sync_s"], row["wait_s"], row["comm_s"]) == (0.25, 0.1, 0.15)

    old = sr.to_row(sr.summarize([str(lr_dir)])[0])  # recorded without wait_time_s
    assert old["wait_s"] == old["comm_s"] == ""
