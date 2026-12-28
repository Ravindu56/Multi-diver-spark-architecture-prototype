# =============================================================================
# mpj_spark/applications/logreg/queue_run.py
#
# Benchmark Model M2 - multi-driver FedAvg through the root coordinator.
#
# Workers push their model on an "up" queue; the root averages and replies on a
# "down" queue. The training loop is the one in fedavg_mpi_run: only the transport
# differs, so both FedAvg modes have the same objective, solver and warm start.
#
# Until December 2026 this mode refitted Spark MLlib from zero every round, because
# the warm start called a setter that Spark does not have. Earlier results are not
# comparable.
# =============================================================================

from __future__ import annotations

from mpj_spark.applications.logreg import fedavg_mpi_run
from mpj_spark.core.sync_modes import MODE_PS_SYNC_FEDAVG_QUEUE

REPLY_TIMEOUT_S = 180


class _QueueComm:
    """gather/bcast over a queue pair; the averaging happens in the root coordinator."""

    def __init__(self, up, down):
        self._up = up
        self._down = down

    def gather(self, obj, root=0):
        self._up.put({"type": "weights", **obj})
        return None

    def bcast(self, obj, root=0):
        return self._down.get(timeout=REPLY_TIMEOUT_S)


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
    allreduce_up_queue=None,  # worker -> root
    allreduce_down_queue=None,  # root -> worker
) -> dict:
    """FedAvg through the root; same return value as fedavg_mpi_run.run()."""
    if allreduce_up_queue is None or allreduce_down_queue is None:
        raise RuntimeError(f"[LogReg Worker {worker_id}] queue FedAvg needs both queues.")
    return fedavg_mpi_run.run(
        partition_path=partition_path,
        comm=_QueueComm(allreduce_up_queue, allreduce_down_queue),
        rank=worker_id,
        num_workers=num_workers,
        max_iter=max_iter,
        reg_param=reg_param,
        num_features=num_features,
        seed=seed,
        results_dir=results_dir,
        local_epochs=local_epochs,
        loss_tol=0.0,  # the coordinator serves a fixed number of rounds
        sync_mode=MODE_PS_SYNC_FEDAVG_QUEUE,
    )
