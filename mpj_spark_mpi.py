"""Older name of the MPI entry point, kept for existing scripts.

The wrapper that used to live here no longer matched the package: run_root() ignored the
MPI queues it injected. Use ``python -m mpj_spark.core.main_mpi`` with the same options.
"""

import runpy

if __name__ == "__main__":
    runpy.run_module("mpj_spark.core.main_mpi", run_name="__main__", alter_sys=True)
