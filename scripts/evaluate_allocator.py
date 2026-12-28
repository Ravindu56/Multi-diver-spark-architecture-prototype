#!/usr/bin/env python
# =============================================================================
# scripts/evaluate_allocator.py
# Phase 6 — score the allocator against the measured core sweeps (#48)
#
# For every Set D workload (doe_rightsize.csv) the allocator picks a core count
# and limits from the PREDICTED demand; the measured runs at that core count
# then give the slowdown against the best measured time and the real use.
#
# LIMITS OF THIS CHECK
#   * most Set D workloads are in the predictor's train/val split (see the
#     split column), and min_core_gain was chosen on these 12 workloads
#   * the runs had no Docker limits: this shows whether use stayed under the
#     chosen limits, not how a job behaves when a limit is enforced (#49)
#
#   python scripts/evaluate_allocator.py [--csv out.csv]
# =============================================================================

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mpj_spark.resource_allocation.allocator import (  # noqa: E402
    HostBudget,
    Job,
    ResourceAllocator,
)
from mpj_spark.resource_prediction.predictor import ResourcePredictor  # noqa: E402

REFERENCE_CORES = 4  # static allocation of the profiling runs


def measured_cells(path: str) -> pd.DataFrame:
    """One row per workload and core count, from successful driver rows."""
    d = pd.read_csv(path)
    d = d[(d.exit_code == 0) & (d.role == "driver")]
    keys = ["workload_id", "app", "size_mb", "np", "iters", "features", "k", "cores"]
    g = d.groupby(keys, as_index=False).agg(
        wall_s=("wall_s", "mean"),
        cpu_p95=("cpu_p95_pct", lambda s: s.max() / 100),
        mem_peak_mb=("rss_peak_mb", "max"),
    )
    g["slowdown_pct"] = 100 * (g.wall_s / g.groupby("workload_id").wall_s.transform("min") - 1)
    return g


def split_of(groups: dict, workload_id: str) -> str:
    return next((s for k, s in groups.items() if f"D:{workload_id}" in k.split("+")), "?")


def evaluate(cells: pd.DataFrame, allocator, host_cores, host_mem_mb, groups) -> pd.DataFrame:
    rows = []
    for wid, w in cells.groupby("workload_id"):
        first, by_cores = w.iloc[0], w.set_index("cores")
        drivers = int(first.np) - 1  # rank 0 only coordinates in these runs
        job = Job(
            first.app,
            float(first.size_mb),
            drivers,
            int(first.iters),
            int(first.features),
            int(first.k),
        )
        a = allocator.allocate(job, HostBudget(host_cores, host_mem_mb, drivers))
        if not a.feasible or a.spark_cores not in by_cores.index:
            raise SystemExit(f"{wid}: no measured runs for the decision {a}")
        got, ref = by_cores.loc[a.spark_cores], by_cores.loc[REFERENCE_CORES]
        rows.append(
            {
                "workload": wid,
                "split": split_of(groups, wid),
                "cores": a.spark_cores,
                "slowdown_pct": round(got.slowdown_pct, 1),
                "ref_slowdown_pct": round(ref.slowdown_pct, 1),
                "cpu_limit": a.cpu_limit,
                "cpu_p95_used": round(got.cpu_p95, 2),
                "mem_limit_mb": a.mem_mb,
                "mem_peak_used_mb": int(got.mem_peak_mb),
                "mem_ok": bool(got.mem_peak_mb <= a.mem_mb),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    root = _PROJECT_ROOT
    p = argparse.ArgumentParser(description="Score the allocator on the measured core sweeps.")
    p.add_argument("--model-dir", default=os.path.join(root, "data/models/local_capped"))
    p.add_argument("--rightsize", default=os.path.join(root, "data/local/raw/doe_rightsize.csv"))
    p.add_argument("--splits", default=os.path.join(root, "config/phase6_splits.json"))
    p.add_argument("--host-cores", type=float, default=22)
    p.add_argument("--host-mem-mb", type=float, default=12000)
    p.add_argument("--csv")
    a = p.parse_args(argv)

    with open(a.splits) as fh:
        groups = json.load(fh)["groups"]
    allocator = ResourceAllocator(ResourcePredictor.load(a.model_dir))
    t = evaluate(measured_cells(a.rightsize), allocator, a.host_cores, a.host_mem_mb, groups)
    print(t.to_string(index=False))
    print(
        f"\nallocator: {t.cores.mean():.2f} cores/driver, slowdown mean "
        f"{t.slowdown_pct.mean():.1f}% max {t.slowdown_pct.max():.1f}%\n"
        f"static {REFERENCE_CORES}:  {REFERENCE_CORES:.2f} cores/driver, slowdown mean "
        f"{t.ref_slowdown_pct.mean():.1f}% max {t.ref_slowdown_pct.max():.1f}%\n"
        f"peak memory within the limit: {t.mem_ok.sum()}/{len(t)}"
    )
    if a.csv:
        t.to_csv(a.csv, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
