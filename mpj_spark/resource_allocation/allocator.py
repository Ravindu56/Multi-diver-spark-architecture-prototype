# =============================================================================
# mpj_spark/resource_allocation/allocator.py
# Phase 6 — heuristic, workload-aware resource allocation (Objective 2c, #48)
#
# Turns the predictor's DEMAND into a per-driver ALLOCATION:
#   spark_cores  Spark local[N] and the BLAS/OpenMP thread cap (SLOTS_OVERRIDE)
#   cpu_limit    Docker --cpus
#   mem_mb       Docker --memory
#   heap_mb      Spark driver heap inside that limit (SPARK_DRIVER_MEMORY)
#
# RULES
# -----
#   cores    Start at 1 and add a core while the predicted mean CPU of a driver
#            still grows by at least `min_core_gain`. Predicted CPU is not used
#            as the core count itself: a driver with local[1] already uses about
#            2 cores on average and 3-4 at p95 (JVM, GC and Python workers), so
#            rounding p95 up always hits the cap.
#            scripts/evaluate_allocator.py scores this rule on measured runs.
#   cpu      p95 upper bound, at least spark_cores, at most the host share.
#            --cpus is a ceiling, not a reservation; too low a value throttles.
#   memory   Peak upper bound x `mem_safety`, rounded up. The upper bound is
#            used everywhere, never the point estimate, because the predictor
#            under-predicts beyond the measured range.
#   heap     What is left after the memory outside the heap: about 320 MB of JVM
#            overhead and 380 MB for the Spark Python worker (P5-04 pilots). The
#            limit is raised if needed so the heap clears Spark's 450 MiB floor.
#   host     A driver gets at most an equal share of its host. If memory does
#            not fit, cores are reduced (memory grows with cores). If one core
#            does not fit either, the decision is infeasible: do not launch it.
#   static   Workloads without training data get the equal host share.
#
# Memory limits have not been validated under a real Docker cap yet (#49).
# =============================================================================

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

from mpj_spark.resource_prediction.predictor import PredictionRequest, ResourcePredictor

SOURCE_PREDICTED = "predicted"
SOURCE_EXTRAPOLATED = "predicted_out_of_domain"
SOURCE_STATIC = "static_fallback"


@dataclass(frozen=True)
class HostBudget:
    """What the most loaded host can give, and how many drivers share it."""

    cores: float
    mem_mb: float  # available to drivers: subtract the OS and other services
    drivers: int

    def __post_init__(self):
        if self.cores <= 0 or self.mem_mb <= 0 or self.drivers < 1:
            raise ValueError("HostBudget needs cores > 0, mem_mb > 0 and drivers >= 1")

    @property
    def cpu_share(self) -> float:
        return self.cores / self.drivers

    @property
    def mem_share_mb(self) -> float:
        return self.mem_mb / self.drivers


@dataclass(frozen=True)
class AllocationPolicy:
    min_core_gain: float = 0.10  # relative growth in mean CPU that justifies a core
    mem_safety: float = 1.10  # on top of the predictor's upper bound
    mem_step_mb: int = 64
    non_heap_mb: int = 700
    min_heap_mb: int = 480
    static_max_cores: int = 4  # reference allocation of the profiling runs


@dataclass(frozen=True)
class Job:
    """One job, described with pre-launch inputs only."""

    workload_type: str
    dataset_mb: float
    num_drivers: int  # ranks that run a Spark driver
    iterations: int | None = None
    num_features: int | None = None
    num_clusters: int = 0


@dataclass
class Allocation:
    """Resources for each driver. The limits are None when it is not feasible."""

    feasible: bool
    source: str
    spark_cores: int | None = None
    cpu_limit: float | None = None
    mem_mb: int | None = None
    heap_mb: int | None = None
    reasons: list[str] = field(default_factory=list)
    prediction: dict | None = None  # the predictor result behind the decision

    def to_dict(self) -> dict:
        return asdict(self)


class ResourceAllocator:
    def __init__(self, predictor: ResourcePredictor, policy: AllocationPolicy | None = None):
        self.predictor = predictor
        self.policy = policy or AllocationPolicy()

    def allocate(self, job: Job, host: HostBudget) -> Allocation:
        """Per-driver allocation; ValueError when a pre-launch input is missing."""
        share = max(1, math.floor(host.cpu_share))
        if job.workload_type not in self.predictor.valid:
            return self._static(job, host, share)

        # Never sweep past the measured core counts: the curve is unknown there.
        measured = int(self.predictor.valid[job.workload_type]["cores_per_driver"]["max"])
        results = self.predictor.predict_many(
            [
                PredictionRequest(
                    workload_type=job.workload_type,
                    dataset_mb=job.dataset_mb,
                    num_workers=job.num_drivers,
                    cores_per_driver=c,
                    iterations=job.iterations,
                    num_features=job.num_features,
                    num_clusters=job.num_clusters,
                )
                for c in range(1, min(share, measured) + 1)
            ]
        )

        wanted = self._useful_cores([r.cpu_cores_mean for r in results])
        cores = wanted
        while cores > 1 and self._mem_limit(results[cores - 1]) > host.mem_share_mb:
            cores -= 1
        chosen = results[cores - 1]
        mem = self._mem_limit(chosen)
        source = SOURCE_EXTRAPOLATED if chosen.out_of_domain else SOURCE_PREDICTED
        reasons = list(chosen.reasons)
        if mem > host.mem_share_mb:
            reasons.append(
                f"needs {mem} MB per driver with 1 core, but the host share is "
                f"{host.mem_share_mb:.0f} MB"
            )
            return Allocation(
                feasible=False, source=source, reasons=reasons, prediction=chosen.to_dict()
            )
        if cores < wanted:
            reasons.append(f"reduced from {wanted} to {cores} cores to fit the host memory share")

        cpu = max(chosen.cpu_cores_p95_upper, cores)
        if cpu > host.cpu_share:
            reasons.append(
                f"CPU limit {cpu:.2f} capped at the host share {host.cpu_share:.2f}; "
                "bursts will be throttled"
            )
            cpu = host.cpu_share
        heap = mem - self.policy.non_heap_mb
        return Allocation(True, source, cores, _floor2(cpu), mem, heap, reasons, chosen.to_dict())

    def record(self, job: Job, host: HostBudget, allocation: Allocation) -> dict:
        """Everything needed to trace or repeat the decision, for saving with the run."""
        return {
            "job": asdict(job),
            "host": asdict(host),
            "policy": asdict(self.policy),
            "allocation": allocation.to_dict(),
        }

    def _useful_cores(self, mean_cpu: list[float]) -> int:
        """Largest core count reached before the growth in mean CPU levels off."""
        cores = 1
        for prev, cur in zip(mean_cpu, mean_cpu[1:], strict=False):
            if cur < prev * (1 + self.policy.min_core_gain):
                break
            cores += 1
        return cores

    def _mem_limit(self, result) -> int:
        p = self.policy
        need = max(result.mem_mb_peak_max_upper * p.mem_safety, p.non_heap_mb + p.min_heap_mb)
        return math.ceil(need / p.mem_step_mb) * p.mem_step_mb

    def _static(self, job: Job, host: HostBudget, share: int) -> Allocation:
        p = self.policy
        reasons = [f"no training data for workload {job.workload_type!r}: equal host share"]
        mem = math.floor(host.mem_share_mb)
        if mem < p.non_heap_mb + p.min_heap_mb:
            reasons.append(f"host share of {mem} MB is too small for one Spark driver")
            return Allocation(feasible=False, source=SOURCE_STATIC, reasons=reasons)
        return Allocation(
            feasible=True,
            source=SOURCE_STATIC,
            spark_cores=min(share, p.static_max_cores),
            cpu_limit=_floor2(host.cpu_share),
            mem_mb=mem,
            heap_mb=mem - p.non_heap_mb,
            reasons=reasons,
        )


def _floor2(x: float) -> float:
    """Two decimals, rounded down so the drivers never exceed the host together."""
    return math.floor(x * 100 + 1e-9) / 100
