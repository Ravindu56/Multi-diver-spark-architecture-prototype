# =============================================================================
# mpj_spark/applications/logreg/nosync_run.py
#
# Benchmark Model M1 - multi-driver, NO synchronisation.
#
# Each driver trains on its own partition and never communicates. The root merges
# the final models afterwards (row-weighted average). It runs the same loop as
# FedAvg with a communicator that has one member, so the objective, the solver and
# the number of local steps match and only the synchronisation differs.
#
# Until December 2026 this mode refitted Spark MLlib (standardised features) from
# zero every round. Results from before that change are not comparable.
# =============================================================================

from __future__ import annotations

from mpj_spark.applications.logreg import fedavg_mpi_run
from mpj_spark.core.sync_modes import MODE_NONE


class _SelfComm:
    """A communicator whose only member is this driver."""

    def gather(self, obj, root=0):
        return [obj]

    def bcast(self, obj, root=0):
        return obj


def run(
    partition_path: str,
    max_iter: int = 10,
    reg_param: float = 0.01,
    num_features: int = 10,
    seed: int = 42,
    worker_id: int = 0,
    num_workers: int = 1,
    results_dir: str = "results",
    local_epochs: int = 5,
) -> dict:
    """Train independently on one partition; same return value as fedavg_mpi_run.run()."""
    return fedavg_mpi_run.run(
        partition_path=partition_path,
        comm=_SelfComm(),
        rank=worker_id,
        num_workers=num_workers,
        max_iter=max_iter,
        reg_param=reg_param,
        num_features=num_features,
        seed=seed,
        results_dir=results_dir,
        local_epochs=local_epochs,
        sync_mode=MODE_NONE,
    )
