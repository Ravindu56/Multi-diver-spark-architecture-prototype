# ================================================================
# mpj_spark/core/main_mpi.py  -  Package-Internal MPI Entry Point
# MPJ-SPARK Multi-Driver Architecture  (mpi4py + OpenMPI)
# University of Jaffna  -  2022/E/033 & 2022/E/090
# ================================================================

import os
import sys

# ── JVM / PySpark environment setup (must happen before any Spark import) ──
os.environ.setdefault(
    "JAVA_TOOL_OPTIONS",
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED "
    "--add-opens=java.base/java.nio=ALL-UNNAMED "
    "--add-opens=java.base/java.lang=ALL-UNNAMED "
    "--add-opens=java.base/java.util=ALL-UNNAMED "
    "-Djava.security.manager=allow",
)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from mpi4py import MPI  # noqa: E402

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def _build_arg_parser():
    import argparse

    from mpj_spark.core.sync_modes import MODE_PS_SYNC_FEDAVG_MPI

    p = argparse.ArgumentParser(
        prog="python -m mpj_spark.core.main_mpi",
        description=(
            "MPJ-SPARK Phase 3 — mpi4py multi-driver entry point.\n"
            "Launch via: mpirun --oversubscribe -np <1+N> "
            "python -m mpj_spark.core.main_mpi [options]"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument("--input", default="./test_dataset.txt", help="Path to input dataset file.")
    p.add_argument(
        "--generate",
        type=int,
        default=None,
        metavar="MB",
        help="Generate a synthetic dataset of this size at --input if that file is missing.",
    )
    p.add_argument(
        "--workers", type=int, default=None, help="Informational worker count (size - 1)."
    )
    p.add_argument(
        "--cores", type=int, default=None, help="Override Spark local[N] core count per worker."
    )
    p.add_argument(
        "--app", default="wordcount", choices=["wordcount", "kmeans", "logreg"], help="Workload."
    )
    p.add_argument("--compare", action="store_true", help="Run single-driver baseline.")
    p.add_argument("--no-prewarm", action="store_true", help="Skip JVM pre-warm barrier.")

    p.add_argument(
        "--sync-mode",
        type=str,
        default=MODE_PS_SYNC_FEDAVG_MPI,
        help="Cross-driver synchronization mode (ps_sync_fedavg_mpi | ps_sync_fedavg_queue | allreduce_mpi | ps_async | hybrid_ps_allreduce | gossip | none)",
    )

    p.add_argument(
        "--gossip-fanout",
        type=int,
        default=None,
        help="Ring distance contacted per gossip round (default: 1).",
    )

    p.add_argument("--kmeans-k", type=int, default=3)
    p.add_argument("--kmeans-iter", type=int, default=20)
    p.add_argument("--baseline-threads", type=int, default=None)
    p.add_argument("--gossip", action="store_true", help="Same as --sync-mode gossip.")

    p.add_argument("--logreg-iter", type=int, default=10)
    p.add_argument("--logreg-reg-param", type=float, default=0.01)
    p.add_argument("--logreg-features", type=int, default=10)
    p.add_argument("--results-dir", default="results", help="Directory for profiling CSVs.")

    return p


def _ensure_input(args):
    """Generate the dataset if asked to; a missing file is otherwise an error."""
    if os.path.exists(args.input):
        return
    if args.generate is None:
        raise SystemExit(f"Input file not found: {args.input} (use --generate MB to create it)")
    from mpj_spark.utils import dataset_generator as gen

    if args.app == "wordcount":
        gen.generate_text_dataset(args.input, args.generate)
    elif args.app == "kmeans":
        gen.generate_numeric_dataset(args.input, args.generate)
    else:
        gen.generate_classification_dataset(
            args.input, args.generate, num_features=args.logreg_features
        )


def _run_root(args):
    assert rank == 0, f"_run_root() called on rank {rank}"
    assert size >= 2, f"Need at least 2 MPI ranks (got {size})."

    num_workers = size - 1

    from mpj_spark.core.root_mpi import run_root_mpi
    from mpj_spark.core.sync_modes import check_supported, normalize_sync_mode

    sync_mode = normalize_sync_mode("gossip" if args.gossip else args.sync_mode)
    check_supported(args.app, sync_mode)
    _ensure_input(args)

    run_root_mpi(
        comm=comm,
        input_file=args.input,
        num_workers=num_workers,
        compare=args.compare,
        prewarm=not args.no_prewarm,
        cores_override=args.cores,
        app=args.app,
        sync_mode=sync_mode,
        kmeans_k=args.kmeans_k,
        kmeans_iter=args.kmeans_iter,
        baseline_threads=args.baseline_threads,
        gossip_fanout=args.gossip_fanout,
        logreg_iter=args.logreg_iter,
        logreg_reg_param=args.logreg_reg_param,
        logreg_features=args.logreg_features,
        results_dir=args.results_dir,
    )


def _run_worker():
    assert rank >= 1, f"_run_worker() called on rank {rank}"
    from mpj_spark.workers.worker_mpi import run_worker_mpi

    run_worker_mpi(comm)


if __name__ == "__main__":
    _repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

    from mpj_spark.utils.mpi_abort import abort_on_error

    with abort_on_error(comm):
        if rank == 0:
            _run_root(_build_arg_parser().parse_args())
        else:
            _run_worker()
