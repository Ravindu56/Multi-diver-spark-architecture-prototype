# ================================================================
# mpj_spark/workers/worker_process.py
#
# Single worker subprocess — launched by root_process.run_root().
#
# Dispatch table (logreg):
#   sync_mode='queue'  →  logreg.queue_run.run()   [M2 — FedAvg]
#   sync_mode='none'   →  logreg.nosync_run.run()  [M1 — no sync]
#
# kmeans: gossip, hybrid_ps_allreduce and ps_async run their own kmeans.*_run runners on
# the MPI worker sub-communicator (hybrid / async also need COMM_WORLD for the root
# parameter server).  Those modes without the channels they need (the multiprocessing
# transport) raise instead of silently running allreduce.
# All other apps (wordcount) are unaffected.
# ================================================================
import time

from mpj_spark.core.sync_modes import (
    MODE_GOSSIP,
    MODE_HYBRID_PS_ALLREDUCE,
    MODE_NONE,
    MODE_PS_ASYNC,
    MODE_PS_SYNC_FEDAVG_MPI,
    MODE_PS_SYNC_FEDAVG_QUEUE,
    normalize_sync_mode,
)
from mpj_spark.utils import load_timer


def _tag(worker_id, phase):
    return f"[W{worker_id}|{phase}]"


def run_worker_core(
    worker_id,
    partition_path,
    spark,
    worker_config,
    up_queue=None,
    down_queue=None,
    reassign_adapter=None,
    comm=None,
    root_comm=None,
):
    app = worker_config.get("app", "wordcount")
    num_workers = worker_config.get("num_workers", 1)
    results_dir = worker_config.get("results_dir", "results")
    sync_mode = normalize_sync_mode(worker_config.get("sync_mode", MODE_PS_SYNC_FEDAVG_MPI))

    load_timer.reset()
    t_proc_start = time.perf_counter()

    if app == "wordcount":
        from mpj_spark.applications.wordcount import run_wordcount

        result = run_wordcount(partition_path, spark)

    elif app == "kmeans":
        ps_mode = sync_mode in (MODE_PS_ASYNC, MODE_HYBRID_PS_ALLREDUCE)
        if (
            sync_mode == MODE_PS_SYNC_FEDAVG_QUEUE
            or (sync_mode != MODE_NONE and comm is None)
            or (ps_mode and root_comm is None)
        ):
            raise RuntimeError(
                f"[W{worker_id}] sync_mode='{sync_mode}' is registered but not wired "
                "for kmeans on this transport — refusing silent fallback to allreduce."
            )

        if sync_mode == MODE_GOSSIP:
            from mpj_spark.applications.kmeans.gossip_run import run_kmeans_gossip

            result = run_kmeans_gossip(
                comm=comm,  # worker sub-comm: decentralized ring exchange
                rank=worker_id,  # 0-based sub-comm rank
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                local_epochs=worker_config.get("kmeans_local_epochs", 5),
                fanout=worker_config.get("gossip_fanout", 1),
                seed=42,
                metrics_output_dir=results_dir,
                sync_mode=sync_mode,
            )
        elif sync_mode == MODE_HYBRID_PS_ALLREDUCE:
            from mpj_spark.applications.kmeans.hybrid_run import run_kmeans_hybrid

            result = run_kmeans_hybrid(
                comm=comm,  # worker sub-comm: dense-centroid Allreduce channel
                root_comm=root_comm,  # COMM_WORLD: scalar PS channel (root is rank 0)
                rank=worker_id,  # 0-based sub-comm rank
                world_rank=worker_id + 1,  # COMM_WORLD rank (workers are 1..N)
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                local_epochs=worker_config.get("kmeans_local_epochs", 5),
                seed=42,
                metrics_output_dir=results_dir,
                sync_mode=sync_mode,
            )
        elif sync_mode == MODE_PS_ASYNC:
            from mpj_spark.applications.kmeans.async_ps_run import run_kmeans_async_ps

            result = run_kmeans_async_ps(
                comm=comm,  # worker sub-comm: one-time seed broadcast
                root_comm=root_comm,  # COMM_WORLD: async parameter server (root is rank 0)
                rank=worker_id,  # 0-based sub-comm rank
                world_rank=worker_id + 1,  # COMM_WORLD rank (workers are 1..N)
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                local_epochs=worker_config.get("kmeans_local_epochs", 5),
                seed=42,
                metrics_output_dir=results_dir,
                sync_mode=sync_mode,
            )
        elif sync_mode == MODE_PS_SYNC_FEDAVG_MPI:
            from mpj_spark.applications.kmeans.fedavg_mpi_run import run_kmeans_fedavg_mpi

            result = run_kmeans_fedavg_mpi(
                comm=comm,
                rank=worker_id,
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                local_epochs=worker_config.get("kmeans_local_epochs", 5),
                tol=1e-4,
                seed=42,
                metrics_output_dir=results_dir,
                sync_mode=sync_mode,
            )
        elif sync_mode == MODE_NONE:
            from mpj_spark.applications.kmeans.nosync_run import run_kmeans_nosync

            result = run_kmeans_nosync(
                rank=worker_id,
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                local_epochs=worker_config.get("kmeans_local_epochs", 5),
                metrics_output_dir=results_dir,
            )
        else:
            from mpj_spark.applications.kmeans.allreduce import run_kmeans_allreduce

            raw = run_kmeans_allreduce(
                comm=comm,
                rank=worker_id,
                size=num_workers,
                input_file=partition_path,
                k=worker_config.get("kmeans_k", 3),
                max_iter=worker_config.get("kmeans_max_iter", 20),
                metrics_output_dir=results_dir,
                spark=spark,
            )
            result = {
                "centres": raw["global_centroids"],
                "wcss": raw["final_wcss"] / num_workers,  # the root sums over workers
                "row_count": raw["row_count"],
                "iterations_done": raw["iterations_run"],
                "converged": raw["converged"],
                "sync_mode": sync_mode,
            }

    elif app == "logreg":
        logreg_kwargs = dict(
            partition_path=partition_path,
            max_iter=worker_config.get("logreg_iter", 10),
            reg_param=worker_config.get("logreg_reg_param", 0.01),
            num_features=worker_config.get("logreg_features", 10),
            worker_id=worker_id,
            num_workers=num_workers,
            results_dir=results_dir,
        )

        if sync_mode == MODE_NONE:
            from mpj_spark.applications.logreg import nosync_run

            result = nosync_run.run(**logreg_kwargs)
        elif sync_mode == MODE_GOSSIP:
            if comm is None:
                raise RuntimeError(
                    f"[W{worker_id}] sync_mode='gossip' requires the MPI worker "
                    "sub-communicator — run via python -m mpj_spark.core.main_mpi."
                )
            from mpj_spark.applications.logreg import gossip_run

            result = gossip_run.run(
                partition_path=partition_path,
                comm=comm,  # worker sub-comm: decentralized ring exchange
                rank=worker_id,  # 0-based sub-comm rank
                num_workers=num_workers,
                max_iter=worker_config.get("logreg_iter", 10),
                reg_param=worker_config.get("logreg_reg_param", 0.01),
                num_features=worker_config.get("logreg_features", 10),
                results_dir=results_dir,
                local_epochs=worker_config.get("logreg_local_epochs", 5),
                fanout=worker_config.get("gossip_fanout", 1),
            )
        elif sync_mode == MODE_HYBRID_PS_ALLREDUCE:
            if comm is None or root_comm is None:
                raise RuntimeError(
                    f"[W{worker_id}] sync_mode='hybrid_ps_allreduce' requires both the "
                    "worker sub-communicator and COMM_WORLD — run via "
                    "python -m mpj_spark.core.main_mpi."
                )
            from mpj_spark.applications.logreg import hybrid_run

            result = hybrid_run.run(
                partition_path=partition_path,
                comm=comm,  # worker sub-comm: dense-weight Allreduce channel
                rank=worker_id,  # 0-based sub-comm rank
                num_workers=num_workers,
                root_comm=root_comm,  # COMM_WORLD: scalar PS channel
                world_rank=worker_id + 1,
                max_iter=worker_config.get("logreg_iter", 10),
                reg_param=worker_config.get("logreg_reg_param", 0.01),
                num_features=worker_config.get("logreg_features", 10),
                results_dir=results_dir,
                local_epochs=worker_config.get("logreg_local_epochs", 5),
            )
        elif sync_mode == MODE_PS_ASYNC:
            if root_comm is None:
                raise RuntimeError(
                    f"[W{worker_id}] sync_mode='ps_async' requires the MPI execution path "
                    "(python -m mpj_spark.core.main_mpi) — root_comm is None on the "
                    "multiprocessing transport."
                )
            from mpj_spark.applications.logreg import async_ps_run

            result = async_ps_run.run(
                partition_path=partition_path,
                comm=root_comm,  # COMM_WORLD: root PS is rank 0
                rank=worker_id + 1,  # COMM_WORLD rank (workers are 1..N)
                num_workers=num_workers,
                max_iter=worker_config.get("logreg_iter", 10),
                reg_param=worker_config.get("logreg_reg_param", 0.01),
                num_features=worker_config.get("logreg_features", 10),
                results_dir=results_dir,
                local_epochs=worker_config.get("logreg_local_epochs", 5),
            )
        elif sync_mode == MODE_PS_SYNC_FEDAVG_MPI and comm is not None:
            from mpj_spark.applications.logreg import fedavg_mpi_run

            result = fedavg_mpi_run.run(
                partition_path=partition_path,
                comm=comm,
                rank=worker_id,
                num_workers=num_workers,
                max_iter=worker_config.get("logreg_iter", 10),
                reg_param=worker_config.get("logreg_reg_param", 0.01),
                num_features=worker_config.get("logreg_features", 10),
                results_dir=results_dir,
            )
        else:
            if sync_mode != MODE_PS_SYNC_FEDAVG_QUEUE:
                raise RuntimeError(
                    f"[W{worker_id}] sync_mode='{sync_mode}' is registered but not wired "
                    "for logreg on this transport — refusing silent fallback to queue_run."
                )
            from mpj_spark.applications.logreg import queue_run

            result = queue_run.run(
                **logreg_kwargs,
                allreduce_up_queue=up_queue,
                allreduce_down_queue=down_queue,
            )

    else:
        raise ValueError(f"Unknown app: {app!r}")

    # WordCount reads lazily inside its job, so its load time stays 0.
    load_time = load_timer.elapsed()
    proc_time = time.perf_counter() - t_proc_start - load_time

    return {
        "status": "success",
        "result": result,
        "timing": {
            "worker_id": worker_id,
            "load_time": load_time,
            "processing_time": proc_time,
        },
    }


def worker_process(
    worker_id,
    partition_path,
    result_queue,
    go_signal,
    ready_signal,
    timing_queue,
    worker_cfg,
    allreduce_up_queue=None,
    reassign_queue=None,
    allreduce_down_queue=None,
):
    from mpj_spark.config import TOTAL_CORES

    cores = worker_cfg.get("cores_override", max(1, TOTAL_CORES // 2))
    num_workers = worker_cfg.get("num_workers", 1)

    try:
        from pyspark.sql import SparkSession

        t_init_start = time.perf_counter()
        spark = (
            SparkSession.builder.appName(f"MPJ-Worker-{worker_id}")
            .master(f"local[{cores}]")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", str(cores * 2))
            .config("spark.memory.fraction", "0.8")
            .config("spark.memory.storageFraction", "0.2")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        init_time = time.perf_counter() - t_init_start

        ready_signal.set()
        go_signal.wait()

        outcome = run_worker_core(
            worker_id=worker_id,
            partition_path=partition_path,
            spark=spark,
            worker_config={**worker_cfg, "num_workers": num_workers},
            up_queue=allreduce_up_queue,
            down_queue=allreduce_down_queue,
            reassign_adapter=reassign_queue,
            comm=None,
        )

        result_queue.put(
            {
                "status": outcome["status"],
                "worker_id": worker_id,
                "result": outcome["result"],
            }
        )
        timing_queue.put(
            {
                "worker_id": worker_id,
                "init_time": init_time,
                "load_time": outcome["timing"].get("load_time", 0.0),
                "processing_time": outcome["timing"]["processing_time"],
            }
        )

    except Exception as exc:
        import traceback

        result_queue.put(
            {
                "status": "error",
                "worker_id": worker_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        timing_queue.put(
            {
                "worker_id": worker_id,
                "init_time": 0.0,
                "load_time": 0.0,
                "processing_time": 0.0,
            }
        )
    finally:
        try:
            from pyspark.sql import SparkSession

            active = SparkSession.getActiveSession()
            if active:
                active.stop()
        except Exception:
            pass
