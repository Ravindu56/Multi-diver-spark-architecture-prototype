#!/usr/bin/env python
# =============================================================================
# scripts/allocate_resources.py
# Phase 6 — per-driver allocation for one job, as JSON (Objective 2c, #48)
#
#   python scripts/allocate_resources.py --workload logreg --dataset-mb 100 \
#       --drivers 2 --iterations 30 --features 20 \
#       --host-cores 22 --host-mem-mb 12000
#
# --compose-override FILE also writes the decision as a Compose override (#49):
#   ALLOC_OVERRIDE=FILE ./scripts/bootstrap_stack.sh [4w]
#
# --record FILE saves the input, prediction, model version, margins and limits. It is
# written for rejected jobs too.
#
# --drivers-per-host is the number of drivers on the most loaded host
# (default: all of them). Exit code 2 means the job does not fit.
# =============================================================================

from __future__ import annotations

import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from mpj_spark.resource_allocation.allocator import (  # noqa: E402
    HostBudget,
    Job,
    ResourceAllocator,
)
from mpj_spark.resource_allocation.compose import compose_override  # noqa: E402
from mpj_spark.resource_prediction.predictor import ResourcePredictor  # noqa: E402
from mpj_spark.utils.run_manifest import code_revision  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Allocate per-driver CPU and memory for one job.")
    p.add_argument(
        "--model-dir", default=os.path.join(_PROJECT_ROOT, "data", "models", "local_capped")
    )
    p.add_argument("--workload", required=True)
    p.add_argument("--dataset-mb", type=float, required=True)
    p.add_argument("--drivers", type=int, required=True, help="ranks that run a Spark driver")
    p.add_argument("--iterations", type=int)
    p.add_argument("--features", type=int)
    p.add_argument("--k", type=int, default=0)
    p.add_argument("--host-cores", type=float, required=True)
    p.add_argument("--host-mem-mb", type=float, required=True, help="available to the drivers")
    p.add_argument("--drivers-per-host", type=int)
    p.add_argument("--compose-override", metavar="FILE")
    p.add_argument("--record", metavar="FILE", help="save the full decision as JSON")
    p.add_argument(
        "--services",
        default="mpi-root,mpi-worker-1,mpi-worker-2",
        help="comma list of Compose services that run a driver",
    )
    a = p.parse_args(argv)

    job = Job(a.workload, a.dataset_mb, a.drivers, a.iterations, a.features, a.k)
    host = HostBudget(a.host_cores, a.host_mem_mb, a.drivers_per_host or a.drivers)
    allocator = ResourceAllocator(ResourcePredictor.load(a.model_dir))
    allocation = allocator.allocate(job, host)
    record = {"code_revision": code_revision(), **allocator.record(job, host, allocation)}
    text = json.dumps(record, indent=2)
    print(text)
    if a.record:
        with open(a.record, "w") as fh:
            fh.write(text + "\n")
    if not allocation.feasible:
        return 2
    if a.compose_override:
        with open(a.compose_override, "w") as fh:
            json.dump(compose_override(allocation, a.services.split(",")), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
