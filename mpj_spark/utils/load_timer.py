"""Time spent reading and caching a partition, reported apart from processing time.

Every runner loads its own partition, so the worker cannot time the load from outside.
Loaders wrap themselves in ``timed_load()``; the worker calls ``reset()`` before a run and
``elapsed()`` after it. One process runs one job, so module state is sufficient.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

_total = 0.0
_depth = 0


def reset() -> None:
    global _total
    _total = 0.0


def elapsed() -> float:
    return _total


@contextmanager
def timed_load() -> Iterator[None]:
    """Add the duration of the block to the load time. Nested blocks count once."""
    global _total, _depth
    start = time.perf_counter()
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1
        if _depth == 0:
            _total += time.perf_counter() - start
