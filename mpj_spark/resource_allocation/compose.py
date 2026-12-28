"""Allocation -> Docker Compose / Swarm override (P6-05, #49).

The override is plain JSON, which Compose reads like YAML. `deploy.resources.limits`
is honoured by both `docker stack deploy` and `docker compose up`.
"""

from __future__ import annotations

from mpj_spark.resource_allocation.allocator import Allocation


def compose_override(allocation: Allocation, services: list[str]) -> dict:
    """The same limits for every driver service.

    The environment goes on every service because `mpirun -x` forwards the root
    container's own values to the remote ranks.
    """
    if not allocation.feasible:
        raise ValueError("cannot launch an infeasible allocation: " + "; ".join(allocation.reasons))
    if not services or not all(services):
        raise ValueError("at least one service name is needed, and none may be empty")
    return {
        "services": {
            name: {
                "environment": {
                    "SLOTS_OVERRIDE": str(allocation.spark_cores),
                    "SPARK_DRIVER_MEMORY": f"{allocation.heap_mb}m",
                },
                "deploy": {
                    "resources": {
                        "limits": {
                            "cpus": f"{allocation.cpu_limit:.2f}",
                            "memory": f"{allocation.mem_mb}M",
                        }
                    }
                },
            }
            for name in services
        }
    }
