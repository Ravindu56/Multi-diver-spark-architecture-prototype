#!/usr/bin/env bash
# Phase 2 nested sweep: dataset size x worker count, all workloads and sync variants.
#
#   ./sweep_phase2.sh                                  # full sweep
#   SIZES="50" WORKERS="2" APPS="kmeans" ./sweep_phase2.sh
#   DRY_RUN=1 ./sweep_phase2.sh                        # print the commands only
#
# Default variants match the earlier main.py sweeps: LogReg FedAvg in every iteration,
# K-Means trained per partition and merged once; K-Means also runs with gossip.
# Each worker gets CORES_PER_WORKER cores, fewer if the host cannot supply that many, and
# the single-driver baseline gets the same total. Earlier sweeps gave the workers all host
# cores but the baseline only 5 per worker, so do not compare speedups with them.
#
# Every sweep writes its own directory: one log per run and summary.csv (name, exit code,
# seconds). A failed run is recorded, the sweep goes on, and the script exits 1 at the end.
# Environment: PY, DATA_DIR (generated inputs, reused), OUT_DIR.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

read -ra SIZES <<< "${SIZES:-50 100 200 400 1000 1600}" # MB
read -ra WORKERS <<< "${WORKERS:-2 4}"
read -ra APPS <<< "${APPS:-wordcount kmeans logreg}"
CORES_PER_WORKER="${CORES_PER_WORKER:-5}"
PY="${PY:-python3}"
DATA_DIR="${DATA_DIR:-shared_storage/sweep}"
OUT_DIR="${OUT_DIR:-benchmark_logs/$(date +%Y%m%d-%H%M%S)}"
DRY_RUN="${DRY_RUN:-0}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
# Without this, Open MPI pins each rank of a two-rank job to one core.
export OMPI_MCA_hwloc_base_binding_policy="${OMPI_MCA_hwloc_base_binding_policy:-none}"
failed=0

run() { # run <name> <workers> <main_mpi args...>
  local name="$1" workers="$2" rc start
  shift 2
  local cmd=(mpirun --oversubscribe -np "$((workers + 1))" "$PY" -m mpj_spark.core.main_mpi
    --results-dir "$OUT_DIR/$name" "$@")
  if [ "$DRY_RUN" = 1 ]; then echo "${cmd[*]}"; return; fi
  start=$SECONDS
  "${cmd[@]}" 2>&1 | tee "$OUT_DIR/$name.log"
  rc=${PIPESTATUS[0]}
  echo "$name,$rc,$((SECONDS - start))" >> "$OUT_DIR/summary.csv"
  [ "$rc" -eq 0 ] || { failed=$((failed + 1)); echo "[sweep] FAILED $name (exit $rc)" >&2; }
}

if [ "$DRY_RUN" != 1 ]; then
  mkdir -p "$OUT_DIR" "$DATA_DIR" || exit 1
  echo "name,exit_code,seconds" > "$OUT_DIR/summary.csv"
fi

for app in "${APPS[@]}"; do
  case $app in
    wordcount) ext=txt; mode=none ;;
    kmeans) ext=csv; mode=none ;;
    logreg) ext=csv; mode=ps_sync_fedavg_mpi ;;
    *) echo "[sweep] unknown app: $app" >&2; exit 2 ;;
  esac
  for size in "${SIZES[@]}"; do
    input="$DATA_DIR/${app}_${size}mb.$ext"
    for w in "${WORKERS[@]}"; do
      cores=$(($(nproc) / w))
      [ "$cores" -gt "$CORES_PER_WORKER" ] && cores=$CORES_PER_WORKER
      [ "$cores" -ge 1 ] || cores=1
      common=(--app "$app" --input "$input" --generate "$size" --cores "$cores")

      run "${app}_default_${size}MB_w${w}" "$w" "${common[@]}" --sync-mode "$mode" \
        --compare --baseline-threads "$((w * cores))"

      if [ "$app" = kmeans ]; then
        run "kmeans_gossip_${size}MB_w${w}" "$w" "${common[@]}" --sync-mode gossip \
          --kmeans-iter 20
      fi
    done
  done
done

[ "$DRY_RUN" = 1 ] && exit 0
echo "[sweep] done, $failed failed: $OUT_DIR/summary.csv"
[ "$failed" -eq 0 ]
