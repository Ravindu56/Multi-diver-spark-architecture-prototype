#!/usr/bin/env bash
# =============================================================================
# run_tests.sh
# =============================================================================
# Full Objective 2a test sweep for MPJ-Spark Multi-Driver logreg + kmeans.
#
# Produces the 3x3 convergence matrix needed by the Objective 2b
# LSTM/regression predictor:
#
#   Axis 1 (reg_param / difficulty): 0.01, 0.1, 1.0
#   Axis 2 (workers):                1,    2,   3
#
# Also runs:
#   - Baseline single-driver (--compare) for each worker config
#   - WordCount smoke test
#   - K-Means sweep
#
# Usage:
#   chmod +x run_tests.sh
#   ./run_tests.sh              # full sweep (~60 min on single machine)
#   ./run_tests.sh smoke        # quick 5-iter sanity check only (~5 min)
#   ./run_tests.sh logreg       # logreg sweep only
#   ./run_tests.sh kmeans       # kmeans sweep only
#   DRY_RUN=1 ./run_tests.sh    # print the commands only
#
# Environment: PY (Python interpreter), DATA_DIR (default shared_storage/),
# OUT_DIR (default logs/run_tests-<timestamp>/: one log per run and the metric CSVs).
#
# Runs mpj_spark.core.main_mpi with one MPI rank per worker plus the root. The sync
# modes match the earlier main.py sweeps: LogReg FedAvg in every iteration, K-Means
# trained per partition and merged once. The sweep stops at the first failed run.
# =============================================================================

set -euo pipefail

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd)"
DATA_DIR="${DATA_DIR:-${SCRIPT_DIR}/shared_storage}"
LOGREG_DATA="${DATA_DIR}/logreg_data.csv"
KMEANS_DATA="${DATA_DIR}/kmeans_data.csv"
WORDCOUNT_DATA="${DATA_DIR}/wordcount_data.txt"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/logs/run_tests-$(date +%Y%m%d-%H%M%S)}"
PY="${PY:-python3}"
DRY_RUN="${DRY_RUN:-0}"

cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
# Without this, Open MPI pins each rank of a two-rank job to one core.
export OMPI_MCA_hwloc_base_binding_policy="${OMPI_MCA_hwloc_base_binding_policy:-none}"

# ── Helpers ───────────────────────────────────────────────────────────────────
log() { echo "[run_tests] $(date '+%H:%M:%S')  $*"; }
sep() { echo "─────────────────────────────────────────────────────────────────"; }

check_datasets() {
    [[ "${DRY_RUN}" == 1 ]] && return
    local missing=0
    for f in "${LOGREG_DATA}" "${KMEANS_DATA}" "${WORDCOUNT_DATA}"; do
        if [[ ! -f "$f" ]]; then
            log "MISSING: $f"
            missing=1
        fi
    done
    if [[ $missing -eq 1 ]]; then
        log "Run '${PY} generate_data.py' first to create all datasets."
        exit 1
    fi
    log "All datasets present."
}

run_main() {
    # run_main <label> <workers> <main_mpi args...>
    local label="$1" workers="$2"; shift 2
    local logfile="${OUT_DIR}/${label}.log"
    local cmd=(mpirun --oversubscribe -np "$((workers + 1))"
        "${PY}" -m mpj_spark.core.main_mpi --results-dir "${OUT_DIR}/${label}" "$@")
    if [[ "${DRY_RUN}" == 1 ]]; then
        echo "${cmd[*]}"
        return
    fi
    mkdir -p "${OUT_DIR}"
    log "START  ${label}"
    if ! "${cmd[@]}" 2>&1 | tee "${logfile}"; then
        log "FAILED ${label}  (log: ${logfile})"
        exit 1
    fi
    log "END    ${label}  (log: ${logfile})"
    sep
}

# ── Mode selection ────────────────────────────────────────────────────────────
MODE="${1:-full}"

# =============================================================================
# SMOKE TEST — quick sanity check, 5 iterations only
# =============================================================================
if [[ "${MODE}" == "smoke" ]]; then
    log "=== SMOKE TEST (5 iters, 2 workers) ==="
    check_datasets

    run_main "smoke_wordcount" 2 \
        --app wordcount --sync-mode none \
        --input "${WORDCOUNT_DATA}"

    run_main "smoke_logreg" 2 \
        --app logreg --sync-mode ps_sync_fedavg_mpi \
        --input "${LOGREG_DATA}" \
        --logreg-iter 5 --logreg-reg-param 0.1 --logreg-features 10

    run_main "smoke_kmeans" 2 \
        --app kmeans --sync-mode none \
        --input "${KMEANS_DATA}" \
        --kmeans-iter 5 --kmeans-k 5

    log "Smoke test complete."
    exit 0
fi

# =============================================================================
# PRE-FLIGHT
# =============================================================================
check_datasets

# =============================================================================
# WORDCOUNT — baseline smoke
# =============================================================================
if [[ "${MODE}" == "full" ]]; then
    sep
    log "=== WORDCOUNT BASELINE ==="

    run_main "wordcount_w1" 1 \
        --app wordcount --sync-mode none \
        --input "${WORDCOUNT_DATA}"

    run_main "wordcount_w3" 3 \
        --app wordcount --sync-mode none \
        --input "${WORDCOUNT_DATA}"
fi

# =============================================================================
# LOGISTIC REGRESSION SWEEP
# =============================================================================
if [[ "${MODE}" == "full" || "${MODE}" == "logreg" ]]; then
    sep
    log "=== LOGREG SWEEP: 3x3 matrix (reg_param x workers) ==="
    ITERS=30
    FEATURES=10

    # ── Baseline: single-driver, no allreduce (--compare adds baseline col) ──
    for REG in 0.01 0.1 1.0; do
        run_main "logreg_baseline_reg${REG}" 1 \
            --app logreg --sync-mode ps_sync_fedavg_mpi --compare \
            --input "${LOGREG_DATA}" \
            --logreg-iter "${ITERS}" \
            --logreg-reg-param "${REG}" \
            --logreg-features "${FEATURES}"
    done

    # ── Multi-driver sweep ──────────────────────────────────────────────────
    for WORKERS in 1 2 3; do
        for REG in 0.01 0.1 1.0; do
            run_main "logreg_w${WORKERS}_reg${REG}" "${WORKERS}" \
                --app logreg --sync-mode ps_sync_fedavg_mpi \
                --input "${LOGREG_DATA}" \
                --logreg-iter "${ITERS}" \
                --logreg-reg-param "${REG}" \
                --logreg-features "${FEATURES}"
        done
    done

    log "LogReg sweep complete."
fi

# =============================================================================
# KMEANS SWEEP
# =============================================================================
if [[ "${MODE}" == "full" || "${MODE}" == "kmeans" ]]; then
    sep
    log "=== KMEANS SWEEP: workers x iter-count ==="
    K=5

    # ── Baseline ────────────────────────────────────────────────────────────
    for ITERS in 10 20 30; do
        run_main "kmeans_baseline_iter${ITERS}" 1 \
            --app kmeans --sync-mode none --compare \
            --input "${KMEANS_DATA}" \
            --kmeans-iter "${ITERS}" \
            --kmeans-k "${K}"
    done

    # ── Multi-driver sweep ──────────────────────────────────────────────────
    for WORKERS in 1 2 3; do
        for ITERS in 10 20 30; do
            run_main "kmeans_w${WORKERS}_iter${ITERS}" "${WORKERS}" \
                --app kmeans --sync-mode none \
                --input "${KMEANS_DATA}" \
                --kmeans-iter "${ITERS}" \
                --kmeans-k "${K}"
        done
    done

    log "KMeans sweep complete."
fi

sep
log "All tests complete. Logs and metrics under: ${OUT_DIR}/"
