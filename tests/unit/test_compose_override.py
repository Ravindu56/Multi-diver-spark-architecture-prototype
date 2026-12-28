"""Compose override generated from an allocation (P6-05 / #49)."""

from __future__ import annotations

import pytest

from mpj_spark.resource_allocation.allocator import Allocation
from mpj_spark.resource_allocation.compose import compose_override


def test_every_service_gets_the_limits_and_the_spark_settings():
    alloc = Allocation(True, "predicted", 2, 4.7, 1600, 900)
    services = compose_override(alloc, ["mpi-root", "mpi-worker-1"])["services"]
    assert list(services) == ["mpi-root", "mpi-worker-1"]
    assert services["mpi-root"] == services["mpi-worker-1"]
    assert services["mpi-root"] == {
        "environment": {"SLOTS_OVERRIDE": "2", "SPARK_DRIVER_MEMORY": "900m"},
        "deploy": {"resources": {"limits": {"cpus": "4.70", "memory": "1600M"}}},
    }


def test_infeasible_allocation_is_rejected():
    with pytest.raises(ValueError, match="does not fit"):
        compose_override(Allocation(False, "predicted", reasons=["does not fit"]), ["mpi-root"])


@pytest.mark.parametrize("services", [[], ["mpi-root", ""]])
def test_missing_service_names_are_rejected(services):
    with pytest.raises(ValueError, match="service name"):
        compose_override(Allocation(True, "predicted", 1, 1.0, 1216, 516), services)
