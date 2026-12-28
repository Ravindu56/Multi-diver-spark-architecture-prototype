# =============================================================================
# mpj_spark/utils/mpi_abort.py
#
# End the whole MPI job when one rank fails.
#
# An uncaught exception alone does not do that: mpi4py calls MPI_Finalize while
# the interpreter exits, and MPI_Finalize waits for the other ranks, which are
# themselves blocked in a collective waiting for the failed one. The job then
# hangs until an outside timeout. MPI_Abort terminates every rank instead.
# =============================================================================

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@contextmanager
def abort_on_error(comm) -> Iterator[None]:
    """Log any exception raised in the block, then call ``comm.Abort``.

    BaseException is caught on purpose: KeyboardInterrupt and a non-zero
    SystemExit would strand the other ranks just like an ordinary error. A
    successful SystemExit (code None or 0) passes through untouched.
    """
    try:
        yield
    except BaseException as exc:
        code = 1
        if isinstance(exc, SystemExit):
            if exc.code is None or exc.code == 0:
                raise
            if isinstance(exc.code, int):
                code = exc.code
        logger.critical("Rank failed; aborting the MPI job.", exc_info=True)
        # Abort kills this process without the normal interpreter shutdown.
        sys.stdout.flush()
        sys.stderr.flush()
        comm.Abort(code)
        raise  # only reached if Abort returns (stubbed comm in tests)
