"""Score the final aggregated model on one worker's partition.

During training each mode reports the loss of a different model (local, stale or averaged).
For a comparison between modes, the root sends its one final model to every worker and sums
these per-partition scores, so each mode is judged on the same quantity over all rows.
"""

from __future__ import annotations

import numpy as np


def _drop_cached_rdds(spark) -> None:
    """Free the training copies first, so scoring does not hold the partition twice."""
    for rdd in spark.sparkContext._jsc.getPersistentRDDs().values():
        rdd.unpersist()


def score_partition(app: str, spark, partition_path: str, model: dict, config: dict) -> dict:
    _drop_cached_rdds(spark)
    if app == "kmeans":
        from mpj_spark.applications.kmeans.local_iteration import (
            compute_local_wcss,
            load_partition_rdd,
        )

        points = load_partition_rdd(spark, partition_path)
        centres = np.asarray(model["centres"], dtype=np.float64)
        return {"wcss": float(compute_local_wcss(points, centres))}

    from mpj_spark.applications.logreg.fedavg_mpi_run import _correct_count
    from mpj_spark.applications.logreg.warm_common import load_points, model_loss
    from mpj_spark.core.warm_start_lr import spark_loss_grad

    nf = config.get("logreg_features", 10)
    _, points, rows = load_points(spark, partition_path, nf, "score")
    loss_grad = spark_loss_grad(points, nf, config.get("logreg_reg_param", 0.01), rows)
    w, b = model["weight_vector"], model["intercept"]
    return {
        "row_count": rows,
        "loss": model_loss(loss_grad, w, b),
        "correct": _correct_count(points, w, b),
    }
