"""K-Means without synchronisation: each driver clusters only its own partition.

The root merges the independent results after training. The solver is the same local Lloyd
step as the other modes, with the same total number of local passes, so a difference from
them is due to synchronisation and not to a different algorithm.
"""

from __future__ import annotations

import time

from pyspark.sql import SparkSession

from mpj_spark.applications.kmeans.common import centroid_shift, local_lloyd, local_wcss
from mpj_spark.applications.kmeans.local_iteration import init_centroids, load_partition_rdd
from mpj_spark.applications.kmeans.metrics import KMeansMetricsCollector
from mpj_spark.core.sync_modes import MODE_NONE


def run_kmeans_nosync(
    rank: int,
    size: int,
    input_file: str,
    k: int = 3,
    max_iter: int = 20,
    local_epochs: int = 5,
    tol: float = 1e-4,
    seed: int = 42,
    metrics_output_dir: str = "./metrics",
) -> dict:
    spark = SparkSession.getActiveSession()
    if spark is None:
        raise RuntimeError(f"[KMeans NoSync Worker {rank}] No active SparkSession found.")

    collector = KMeansMetricsCollector(rank=rank, output_dir=metrics_output_dir)
    points = load_partition_rdd(spark, input_file)
    row_count = int(points.count())
    # Independent drivers: each seeds from its own data and shares nothing.
    centroids = init_centroids(points, k=k, seed=seed)

    converged = False
    total = 0.0
    rounds = 0
    for rounds in range(1, max_iter + 1):
        start = time.perf_counter()
        previous = centroids.copy()
        centroids, _sums, _counts, wcss = local_lloyd(points, centroids, local_epochs)
        shift = centroid_shift(previous, centroids)
        duration = time.perf_counter() - start
        total += duration
        collector.record_iteration(
            iteration=rounds,
            spark_time_s=duration,
            sync_time_s=0.0,
            iter_time_s=duration,
            centroid_shift=shift,
            global_wcss=wcss,  # this partition only: there is no global model
        )
        if shift < tol:
            converged = True
            break

    collector.record_run(
        total_time_s=total,
        iterations_run=rounds,
        converged=converged,
        k=k,
        dataset_size=row_count,
        num_ranks=size,
    )
    collector.to_csv()
    collector.to_json()
    return {
        "centres": centroids.tolist(),
        "wcss": local_wcss(points, centroids),
        "row_count": row_count,
        "iterations_done": rounds,
        "converged": converged,
        "sync_mode": MODE_NONE,
    }
