"""Summarise P5 runner output (scripts/p5_run_cell.sh) per configuration.

Reads one or more runner directories ($HOME/p5-runs/<timestamp>-cell<X>) and, for each
(workload, cell, condition, param) configuration, aggregates the measured repetitions: rep >= 1 with
rc 0. Rep 0 is the pilot and is excluded unless --include-pilot is given; failed runs are
counted and excluded from timing.

Per configuration it reports:
  - wall_s           runner wall time (mpirun + container exec), mean/std over reps
  - app_s            application total_time_s from rank 0's run JSON, mean/std
  - startup_s        wall_s - app_s (process startup outside the application)
  - setup_s          app_s - sum of iteration/epoch times (partition, Spark session, load)
  - per-iteration means over all ranks and iterations: spark, loss pass (LogReg only),
    sync and iteration time, and sync as a percentage of iteration time
  - wait_s, comm_s   sync split into waiting for slower ranks (barrier) and the exchange;
    empty for runs recorded before the split
  - iterations run, whether every rep converged, whether every rep ended with the same
    final model on all ranks, and the distinct final objective values
    (score of the returned model over all rows from the run JSON; for older runs without
    it, the last LogReg global_loss or K-Means global_wcss)
  - rows_per_s       aggregate throughput: dataset rows over all ranks / wall_s
  - cpu_root_pct, cpu_worker_pct  busy vCPU share of the root VM and of the worker VMs,
    mean over the 1 s vmstat samples of the whole run (startup and load included)
  - mem_root_mb, mem_worker_mb    peak guest memory in use without buffers and page cache
    (operating system included), the highest over reps and, for workers, over VMs
  - driver_cpu_p95   p95 of a driver container's CPU use in cores, mean over drivers
  - driver_mem_mb    peak container memory without inactive page cache, highest driver

Resource columns are empty when a run has no usable VM samples. The root VM is the first
one in the runner's VMS list, which is also the order in mem-before.txt.

Without synchronisation (condition baseline2) ranks stop independently: iterations is the
highest rank count, all ranks must converge, and same_model does not apply.

Usage:
    python scripts/p5_summarize_runs.py ~/p5-runs/20261115-192531-cellA ~/p5-runs/...-cellB
    python scripts/p5_summarize_runs.py RUN_DIR... --csv summary.csv

Exit status: 0 on success, 2 on bad input (no readable runlog.csv).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics as st
import sys
from dataclasses import dataclass, field

# Per-iteration metric files and their column names, by workload.
WORKLOADS = {
    "logreg": {
        "iter_glob": "logreg_rank*_epochs.csv",
        "run_json": "logreg_rank0_run.json",
        "iters_key": "epochs_run",
        "spark": "spark_time_s",
        "loss": "loss_time_s",
        "sync": "sync_time_s",
        "iter": "epoch_time_s",
        "final": ("global_loss", "weight_norm"),
        "objective": "global_loss",
        "final_objective": "final_loss",
        "rank_json": "logreg_rank*_run.json",
    },
    "kmeans": {
        "iter_glob": "kmeans_metrics_rank*.csv",
        "run_json": "kmeans_metrics_rank0.json",
        "iters_key": "iterations_run",
        "spark": "spark_time_s",
        "loss": None,
        "sync": "sync_time_s",
        "iter": "iter_time_s",
        "final": ("centroid_shift", "global_wcss"),
        "objective": "global_wcss",
        "final_objective": "final_wcss",
        "rank_json": "kmeans_metrics_rank*.json",
    },
}

CSV_FIELDS = [
    "workload",
    "cell",
    "condition",
    "param",
    "np",
    "reps",
    "failed",
    "wall_s_mean",
    "wall_s_std",
    "app_s_mean",
    "app_s_std",
    "startup_s_mean",
    "setup_s_mean",
    "spark_s",
    "loss_s",
    "sync_s",
    "iter_s",
    "sync_pct",
    "wait_s",
    "comm_s",
    "rows_per_s",
    "cpu_root_pct",
    "cpu_worker_pct",
    "mem_root_mb",
    "mem_worker_mb",
    "driver_cpu_p95",
    "driver_mem_mb",
    "iterations",
    "all_converged",
    "same_model_all_ranks",
    "final_objective",
]


@dataclass
class Config:
    workload: str
    cell: str
    condition: str
    param: str
    np: str
    walls: list[float] = field(default_factory=list)
    apps: list[float] = field(default_factory=list)
    setups: list[float] = field(default_factory=list)
    iterations: list[int] = field(default_factory=list)
    converged: list[bool] = field(default_factory=list)
    same_model: list[bool] = field(default_factory=list)
    objectives: set[str] = field(default_factory=set)
    spark: list[float] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    sync: list[float] = field(default_factory=list)
    wait: list[float] = field(default_factory=list)
    comm: list[float] = field(default_factory=list)
    iters: list[float] = field(default_factory=list)
    throughputs: list[float] = field(default_factory=list)
    cpu_root: list[float] = field(default_factory=list)
    cpu_worker: list[float] = field(default_factory=list)
    mem_root: list[float] = field(default_factory=list)
    mem_worker: list[float] = field(default_factory=list)
    driver_cpu: list[float] = field(default_factory=list)
    driver_mem: list[float] = field(default_factory=list)
    failed: int = 0


def _mean(v: list[float]) -> float | None:
    return st.mean(v) if v else None


def _std(v: list[float]) -> float | None:
    return st.stdev(v) if len(v) > 1 else (0.0 if v else None)


def _metrics_dir(run_dir: str, name: str) -> str:
    """The runner copies /data/results/p5-04/<name> into <run_dir>/<name>/<name>."""
    nested = os.path.join(run_dir, name, name)
    return nested if os.path.isdir(nested) else os.path.join(run_dir, name)


def _read_csv(path: str) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def vm_totals(path: str) -> dict[str, int]:
    """Guest memory (MB) per VM, in runner order, from mem-before.txt."""
    totals: dict[str, int] = {}
    node = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("== "):
                node = line.split()[1]
            elif line.startswith("Mem:") and node not in (None, "host"):
                totals[node] = int(line.split()[1])
    return totals


def vm_usage(path: str, total_mb: int) -> tuple[float, float] | None:
    """(mean busy CPU %, peak used MB) from one vmstat log, or None without samples.

    The first sample is skipped: vmstat reports averages since boot there.
    """
    columns: list[str] = []
    samples = []
    with open(path, errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if parts[:2] == ["r", "b"]:
                columns = parts
            elif columns and len(parts) >= len(columns) and parts[0].isdigit():
                samples.append(dict(zip(columns, parts, strict=False)))
    samples = samples[1:]
    if not samples:
        return None
    busy = st.mean(100 - sum(int(x[k]) for k in ("id", "wa", "st")) for x in samples)
    reclaimable_kb = min(sum(int(x[k]) for k in ("free", "buff", "cache")) for x in samples)
    return busy, total_mb - reclaimable_kb / 1024


def add_resources(cfg: Config, sample_dir: str) -> None:
    """Add CPU and memory use of the VMs, if every VM was sampled."""
    snapshot = os.path.join(sample_dir, "mem-before.txt")
    if not os.path.isfile(snapshot):
        return
    usage = []
    for node, total_mb in vm_totals(snapshot).items():
        path = os.path.join(sample_dir, f"vmstat-{node}.log")
        usage.append(vm_usage(path, total_mb) if os.path.isfile(path) else None)
    if len(usage) < 2 or None in usage:
        return
    root, *workers = usage
    cfg.cpu_root.append(root[0])
    cfg.mem_root.append(root[1])
    cfg.cpu_worker.append(st.mean(w[0] for w in workers))
    cfg.mem_worker.append(max(w[1] for w in workers))


def driver_usage(sample_dir: str) -> dict[str, tuple[float, float]]:
    """{service: (p95 CPU cores, peak MB)} from the container-<ip>.log files."""
    series: dict[str, list[tuple[float, float, float]]] = {}
    for path in glob.glob(os.path.join(sample_dir, "container-*.log")):
        with open(path, errors="replace") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) != 6 or not parts[2].isdigit():
                    continue
                t, name, cpu_us, mem, _anon, inactive = parts
                service = name.split(".")[0].removeprefix("mpj_")
                used_mb = (int(mem) - int(inactive)) / 2**20
                series.setdefault(service, []).append((float(t), int(cpu_us) / 1e6, used_mb))
    usage = {}
    for service, points in series.items():
        points.sort()
        cores = sorted(
            (c1 - c0) / (t1 - t0)
            for (t0, c0, _), (t1, c1, _) in zip(points, points[1:], strict=False)
            if t1 > t0
        )
        if cores:
            p95 = cores[max(0, math.ceil(0.95 * len(cores)) - 1)]
            usage[service] = (p95, max(p[2] for p in points))
    return usage


def dataset_rows(mdir: str, spec: dict) -> int | None:
    """Rows over all ranks: from the run manifest, or the rank files of older runs."""
    manifest = os.path.join(mdir, "run_manifest.json")
    if os.path.isfile(manifest):
        with open(manifest) as fh:
            return json.load(fh).get("rows_used")
    rows = 0
    for path in glob.glob(os.path.join(mdir, spec["rank_json"])):
        with open(path) as fh:
            rank_run = json.load(fh)
        rows += rank_run.get("run", rank_run).get("dataset_size", 0)
    return rows or None


def add_run(cfg: Config, run_dir: str, row: dict[str, str]) -> None:
    """Add one successful run's metrics to its configuration."""
    spec = WORKLOADS[cfg.workload]
    mdir = _metrics_dir(run_dir, row["name"])
    with open(os.path.join(mdir, spec["run_json"])) as fh:
        run = json.load(fh)
    run = run.get("run", run)  # K-Means nests the summary under "run"

    rank_files = sorted(glob.glob(os.path.join(mdir, spec["iter_glob"])))
    if not rank_files:
        raise FileNotFoundError(f"no {spec['iter_glob']} in {mdir}")

    finals = set()
    iter_sum_rank0 = None
    for path in rank_files:
        rows = _read_csv(path)
        if not rows:
            raise ValueError(f"empty metrics file {path}")
        finals.add(tuple(rows[-1][k] for k in spec["final"]))
        if spec["final_objective"] not in run:  # recorded before final scores existed
            cfg.objectives.add(rows[-1][spec["objective"]])
        for r in rows:
            cfg.spark.append(float(r[spec["spark"]]))
            cfg.sync.append(float(r[spec["sync"]]))
            cfg.iters.append(float(r[spec["iter"]]))
            if r.get("wait_time_s"):
                cfg.wait.append(float(r["wait_time_s"]))
                cfg.comm.append(float(r[spec["sync"]]) - float(r["wait_time_s"]))
            if spec["loss"] and r.get(spec["loss"], "") != "":
                cfg.loss.append(float(r[spec["loss"]]))
        if iter_sum_rank0 is None:  # first file is rank 0 (sorted)
            iter_sum_rank0 = sum(float(r[spec["iter"]]) for r in rows)

    runs = [run]
    if cfg.condition == "baseline2":
        runs = []
        for path in sorted(glob.glob(os.path.join(mdir, spec["rank_json"]))):
            with open(path) as fh:
                rank_run = json.load(fh)
            runs.append(rank_run.get("run", rank_run))
    app = float(run["total_time_s"])
    cfg.walls.append(float(row["wall_s"]))
    cfg.apps.append(app)
    cfg.setups.append(app - iter_sum_rank0)
    cfg.iterations.append(max(int(r[spec["iters_key"]]) for r in runs))
    cfg.converged.append(all(r["converged"] for r in runs))
    if spec["final_objective"] in run:
        cfg.objectives.add(str(run[spec["final_objective"]]))
    if cfg.condition != "baseline2":
        cfg.same_model.append(len(finals) == 1)
    total_rows = dataset_rows(mdir, spec)
    if total_rows and float(row["wall_s"]) > 0:
        cfg.throughputs.append(total_rows / float(row["wall_s"]))
    add_resources(cfg, os.path.join(run_dir, row["name"]))
    drivers = driver_usage(os.path.join(run_dir, row["name"]))
    if int(row["np"]) == 1:  # the worker containers are idle
        drivers = {k: v for k, v in drivers.items() if k == "mpi-root"}
    if len(drivers) == int(row["np"]):
        cfg.driver_cpu.append(st.mean(cpu for cpu, _ in drivers.values()))
        cfg.driver_mem.append(max(mem for _, mem in drivers.values()))


def summarize(run_dirs: list[str], include_pilot: bool = False) -> list[Config]:
    configs: dict[tuple[str, str, str, str], Config] = {}
    for run_dir in run_dirs:
        log = os.path.join(run_dir, "runlog.csv")
        if not os.path.isfile(log):
            raise FileNotFoundError(f"no runlog.csv in {run_dir}")
        for row in _read_csv(log):
            if row["workload"] not in WORKLOADS:
                continue
            if int(row["rep"]) == 0 and not include_pilot:
                continue
            # Run logs written before the condition column hold the Phase 5 grid.
            condition = row.get("condition") or "control"
            key = (row["workload"], row["cell"], condition, row["param"])
            cfg = configs.setdefault(key, Config(*key, np=row["np"]))
            if int(row["rc"]) != 0:
                cfg.failed += 1
                continue
            add_run(cfg, run_dir, row)
    return sorted(
        configs.values(), key=lambda c: (c.workload, _param_key(c.param), c.cell, c.condition)
    )


def _param_key(param: str) -> tuple[int, str]:
    digits = "".join(ch for ch in param if ch.isdigit())
    return (int(digits) if digits else 0, param)


def to_row(c: Config) -> dict[str, object]:
    def r(x: float | None, nd: int) -> object:
        return "" if x is None else round(x, nd or None)

    iter_mean = _mean(c.iters)
    sync_mean = _mean(c.sync)
    wall, app = _mean(c.walls), _mean(c.apps)
    return {
        "workload": c.workload,
        "cell": c.cell,
        "condition": c.condition,
        "param": c.param,
        "np": c.np,
        "reps": len(c.apps),
        "failed": c.failed,
        "wall_s_mean": r(wall, 1),
        "wall_s_std": r(_std(c.walls), 1),
        "app_s_mean": r(app, 2),
        "app_s_std": r(_std(c.apps), 2),
        "startup_s_mean": r(None if wall is None else wall - app, 2),
        "setup_s_mean": r(_mean(c.setups), 2),
        "spark_s": r(_mean(c.spark), 3),
        "loss_s": r(_mean(c.loss), 3),
        "sync_s": r(sync_mean, 3),
        "iter_s": r(iter_mean, 3),
        "sync_pct": r(None if not iter_mean else 100.0 * sync_mean / iter_mean, 1),
        "wait_s": r(_mean(c.wait), 3),
        "comm_s": r(_mean(c.comm), 3),
        "rows_per_s": r(_mean(c.throughputs), 0),
        "cpu_root_pct": r(_mean(c.cpu_root), 1),
        "cpu_worker_pct": r(_mean(c.cpu_worker), 1),
        "mem_root_mb": r(max(c.mem_root, default=None), 0),
        "mem_worker_mb": r(max(c.mem_worker, default=None), 0),
        "driver_cpu_p95": r(_mean(c.driver_cpu), 2),
        "driver_mem_mb": r(max(c.driver_mem, default=None), 0),
        "iterations": ",".join(map(str, c.iterations)),
        "all_converged": all(c.converged) if c.converged else "",
        "same_model_all_ranks": all(c.same_model) if c.same_model else "",
        "final_objective": ";".join(sorted(c.objectives)),
    }


def print_table(rows: list[dict[str, object]]) -> None:
    head = (
        f"{'workload':8} {'cell':4} {'condition':9} {'param':7} {'reps':>4} {'fail':>4} {'wall_s':>13} "
        f"{'app_s':>15} {'startup':>7} {'setup':>7} | {'spark':>6} {'loss':>6} {'sync':>6} "
        f"{'iter':>6} {'sync%':>5} | {'rows/s':>8} {'cpu% r/w':>11} {'memMB r/w':>13} | {'iters':10} {'conv':5} {'same':5} objective"
    )
    print(head)
    for x in rows:
        print(
            f"{x['workload']:8} {x['cell']:4} {x['condition']:9} {x['param']:7} {x['reps']:>4} {x['failed']:>4} "
            f"{str(x['wall_s_mean']) + '±' + str(x['wall_s_std']):>13} "
            f"{str(x['app_s_mean']) + '±' + str(x['app_s_std']):>15} "
            f"{x['startup_s_mean']!s:>7} {x['setup_s_mean']!s:>7} | "
            f"{x['spark_s']!s:>6} {x['loss_s']!s:>6} {x['sync_s']!s:>6} {x['iter_s']!s:>6} "
            f"{x['sync_pct']!s:>5} | {x['rows_per_s']!s:>8} "
            f"{str(x['cpu_root_pct']) + '/' + str(x['cpu_worker_pct']):>11} "
            f"{str(x['mem_root_mb']) + '/' + str(x['mem_worker_mb']):>13} | {x['iterations']:10} {x['all_converged']!s:5} "
            f"{x['same_model_all_ranks']!s:5} {x['final_objective']}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", help="p5_run_cell.sh output directories")
    ap.add_argument("--csv", help="also write the summary to this CSV file")
    ap.add_argument(
        "--include-pilot", action="store_true", help="include rep 0 (the pilot) in the summary"
    )
    args = ap.parse_args(argv)
    try:
        configs = summarize(args.run_dirs, include_pilot=args.include_pilot)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    rows = [to_row(c) for c in configs]
    print_table(rows)
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
