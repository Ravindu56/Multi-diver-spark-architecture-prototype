"""Allocator rules (P6-04 / #48), against a predictor with scripted demand curves."""

from __future__ import annotations

import pytest

from mpj_spark.resource_allocation.allocator import (
    AllocationPolicy,
    HostBudget,
    Job,
    ResourceAllocator,
)
from mpj_spark.resource_prediction.predictor import PredictionResult

BIG_HOST = HostBudget(cores=32, mem_mb=64000, drivers=2)
JOB = Job("kmeans", dataset_mb=100, num_drivers=2, iterations=20, num_features=16, num_clusters=5)


class FakePredictor:
    """mean CPU per core count is given; peak upper memory is 1000 MB x cores."""

    def __init__(self, mean_cpu, p95_upper=5.0, reasons=()):
        self.mean_cpu = mean_cpu
        self.p95_upper = p95_upper
        self.reasons = list(reasons)
        self.valid = {"kmeans": {"cores_per_driver": {"min": 1, "max": len(mean_cpu)}}}
        self.requests = []

    def predict_many(self, requests):
        self.requests = requests
        return [
            PredictionResult(
                status="out_of_domain" if self.reasons else "ok",
                workload_type=r.workload_type,
                num_workers=r.num_workers,
                cpu_cores_mean=self.mean_cpu[r.cores_per_driver - 1],
                cpu_cores_p95_upper=self.p95_upper,
                mem_mb_peak_max=1.0,  # must never be used
                mem_mb_peak_max_upper=1000.0 * r.cores_per_driver,
                out_of_domain=bool(self.reasons),
                reasons=list(self.reasons),
            )
            for r in requests
        ]


@pytest.mark.parametrize(
    ("mean_cpu", "cores"),
    [
        ([2.0, 2.1, 3.0, 4.0], 1),  # levels off at once; later growth is ignored
        ([2.0, 2.4, 2.5, 2.6], 2),
        ([2.0, 3.0, 4.0, 5.0], 4),
        ([2.0, 1.8, 1.7, 1.6], 1),
    ],
)
def test_adds_cores_only_while_mean_cpu_grows(mean_cpu, cores):
    alloc = ResourceAllocator(FakePredictor(mean_cpu)).allocate(JOB, BIG_HOST)
    assert (alloc.feasible, alloc.spark_cores) == (True, cores)


def test_memory_is_the_upper_bound_with_safety_rounded_up():
    alloc = ResourceAllocator(FakePredictor([2.0, 2.4])).allocate(JOB, BIG_HOST)
    assert alloc.mem_mb == 2240  # 2000 x 1.10 = 2200, next multiple of 64
    assert alloc.heap_mb == 1540  # minus 700 MB outside the heap
    assert alloc.source == "predicted"


def test_memory_limit_leaves_room_for_the_smallest_spark_heap():
    alloc = ResourceAllocator(FakePredictor([2.0, 2.1])).allocate(JOB, BIG_HOST)
    assert (alloc.mem_mb, alloc.heap_mb) == (1216, 516)  # 1100 MB would leave a 400 MB heap


def test_cpu_limit_is_p95_upper_and_never_below_the_spark_cores():
    burst = ResourceAllocator(FakePredictor([2.0, 2.1], p95_upper=3.7))
    assert burst.allocate(JOB, BIG_HOST).cpu_limit == 3.7
    low = ResourceAllocator(FakePredictor([1.0, 2.0, 3.0], p95_upper=0.5))
    assert low.allocate(JOB, BIG_HOST).cpu_limit == 3


def test_cpu_is_capped_at_the_host_share():
    predictor = FakePredictor([2.0, 3.0, 4.0, 5.0])
    alloc = ResourceAllocator(predictor).allocate(JOB, HostBudget(cores=4, mem_mb=64000, drivers=2))
    assert (alloc.spark_cores, alloc.cpu_limit) == (2, 2.0)
    assert [r.cores_per_driver for r in predictor.requests] == [1, 2]
    assert "throttled" in alloc.reasons[0]


def test_more_drivers_than_cores_still_gets_one_spark_core():
    alloc = ResourceAllocator(FakePredictor([2.0, 3.0])).allocate(
        JOB, HostBudget(cores=1, mem_mb=8000, drivers=2)
    )
    assert (alloc.spark_cores, alloc.cpu_limit) == (1, 0.5)


def test_cores_are_reduced_until_memory_fits():
    host = HostBudget(cores=32, mem_mb=5000, drivers=2)  # 2500 MB each: 2 cores need 2240
    alloc = ResourceAllocator(FakePredictor([2.0, 3.0, 4.0, 5.0])).allocate(JOB, host)
    assert (alloc.spark_cores, alloc.mem_mb) == (2, 2240)
    assert "reduced from 4 to 2 cores" in alloc.reasons[0]


def test_infeasible_when_one_core_does_not_fit():
    host = HostBudget(cores=8, mem_mb=2000, drivers=2)
    alloc = ResourceAllocator(FakePredictor([2.0, 3.0])).allocate(JOB, host)
    assert not alloc.feasible
    assert (alloc.spark_cores, alloc.cpu_limit, alloc.mem_mb) == (None, None, None)
    assert "1216 MB" in alloc.reasons[-1]


def test_out_of_domain_keeps_the_predictor_reasons():
    predictor = FakePredictor([2.0, 2.1], reasons=["dataset_mb=400 outside the measured range"])
    alloc = ResourceAllocator(predictor).allocate(JOB, BIG_HOST)
    assert alloc.source == "predicted_out_of_domain"
    assert alloc.reasons == predictor.reasons


def test_unsupported_workload_gets_the_equal_host_share():
    host = HostBudget(cores=22, mem_mb=12000, drivers=3)
    alloc = ResourceAllocator(FakePredictor([2.0])).allocate(Job("wordcount", 100, 3), host)
    assert (alloc.source, alloc.spark_cores) == ("static_fallback", 4)
    assert (alloc.cpu_limit, alloc.mem_mb, alloc.heap_mb) == (7.33, 4000, 3300)


def test_static_fallback_is_infeasible_on_a_tiny_host():
    alloc = ResourceAllocator(FakePredictor([2.0])).allocate(
        Job("wordcount", 100, 2), HostBudget(cores=2, mem_mb=2000, drivers=2)
    )
    assert not alloc.feasible


def test_policy_is_configurable():
    policy = AllocationPolicy(min_core_gain=0.30, mem_safety=1.5, mem_step_mb=1)
    alloc = ResourceAllocator(FakePredictor([2.0, 2.4]), policy).allocate(JOB, BIG_HOST)
    assert (alloc.spark_cores, alloc.mem_mb) == (1, 1500)


@pytest.mark.parametrize("kwargs", [{"cores": 0}, {"mem_mb": 0}, {"drivers": 0}])
def test_invalid_host_budget_is_rejected(kwargs):
    with pytest.raises(ValueError, match="HostBudget"):
        HostBudget(**{"cores": 4, "mem_mb": 4000, "drivers": 2, **kwargs})


def test_record_holds_everything_needed_to_trace_the_decision():
    allocator = ResourceAllocator(FakePredictor([2.0, 2.4]))
    record = allocator.record(JOB, BIG_HOST, allocator.allocate(JOB, BIG_HOST))
    assert record["job"]["dataset_mb"] == 100
    assert record["host"] == {"cores": 32, "mem_mb": 64000, "drivers": 2}
    assert record["policy"]["mem_safety"] == 1.10
    assert record["allocation"]["prediction"]["mem_mb_peak_max_upper"] == 2000
    assert "model_version" in record["allocation"]["prediction"]
