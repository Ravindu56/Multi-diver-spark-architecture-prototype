#!/usr/bin/env bash
# =============================================================================
# P5-03 / P5-04: render, deploy and validate the Swarm multi-driver stack.
# Idempotent - safe to re-run; redeploys and re-validates.
#
# Usage (P5-04 experimental cells, see docs/p5-04-experimental-design.md):
#   ./scripts/build_and_distribute_image.sh   # first: builds + distributes the image,
#                                             # writes scripts/.image-tag (IMAGE_TAG)
#   ./scripts/bootstrap_stack.sh        # Cell A: dedicated 3-rank (base only)
#   ./scripts/bootstrap_stack.sh 4w     # Cell B: 5-rank (base + 4w overlay)
#   ./scripts/bootstrap_stack.sh 8w     # Cell C: 9-rank (base + 8w overlay)
#
# The overlay files add the co-located ranks (SPARK_DRIVER_MEMORY=480m) and
# override MPI_SIZE per service, so no manual env exports are required.
#
# ALLOC_OVERRIDE=FILE adds the per-run limits written by
# scripts/allocate_resources.py --compose-override (P6-05 / #49) and checks that
# every service got them.
#
# Image handling: the stack runs mpj-spark:$IMAGE_TAG (never :latest). A new tag
# changes the service spec, so `docker stack deploy` replaces the tasks - no
# `docker stack rm` needed. The script refuses to deploy when the image revision
# label differs from the checked-out commit (ALLOW_STALE_IMAGE=1 overrides) and
# fails after deploy if mpi-root is not running the expected tag.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

# --- topology selection (P5-04 cells) ----------------------------------------
OVERLAY="${1:-}"
case "$OVERLAY" in
  "")
    CELL="A | dedicated 3-rank"
    COMPOSE_FILES=(docker/swarm/stack-mpj-spark.yml)
    SERVICES=(mpi-root mpi-worker-1 mpi-worker-2)
    EXPECTED_PLACEMENT=(
      "mpi-root:swarm-manager"
      "mpi-worker-1:swarm-worker1"
      "mpi-worker-2:swarm-worker2"
    )
    ;;
  4w)
    CELL="B | 5-rank (2 co-located pairs)"
    COMPOSE_FILES=(docker/swarm/stack-mpj-spark.yml docker/swarm/stack-mpj-spark.4w.yml)
    SERVICES=(mpi-root mpi-worker-1 mpi-worker-2 mpi-worker-3 mpi-worker-4)
    EXPECTED_PLACEMENT=(
      "mpi-root:swarm-manager"
      "mpi-worker-1:swarm-worker1"
      "mpi-worker-2:swarm-worker2"
      "mpi-worker-3:swarm-worker1"
      "mpi-worker-4:swarm-worker2"
    )
    ;;
  8w)
    CELL="C | 9-rank (4 ranks per worker VM)"
    COMPOSE_FILES=(docker/swarm/stack-mpj-spark.yml docker/swarm/stack-mpj-spark.8w.yml)
    SERVICES=(mpi-root mpi-worker-1 mpi-worker-2 mpi-worker-3 mpi-worker-4
              mpi-worker-5 mpi-worker-6 mpi-worker-7 mpi-worker-8)
    EXPECTED_PLACEMENT=(
      "mpi-root:swarm-manager"
      "mpi-worker-1:swarm-worker1"
      "mpi-worker-2:swarm-worker2"
      "mpi-worker-3:swarm-worker1"
      "mpi-worker-4:swarm-worker1"
      "mpi-worker-5:swarm-worker1"
      "mpi-worker-6:swarm-worker2"
      "mpi-worker-7:swarm-worker2"
      "mpi-worker-8:swarm-worker2"
    )
    ;;
  *)
    echo "usage: $0 [4w|8w]" >&2
    exit 2
    ;;
esac

ALLOC_OVERRIDE="${ALLOC_OVERRIDE:-}"
if [[ -n "$ALLOC_OVERRIDE" ]]; then
  # The override must name exactly this cell's services: a missing one would run
  # without limits, an extra one would be created without an image.
  python3 - "$ALLOC_OVERRIDE" "${SERVICES[@]}" <<'PY' || exit 1
import json, sys
got, want = set(json.load(open(sys.argv[1]))["services"]), set(sys.argv[2:])
if got != want:
    sys.exit(f"[stack] ERROR: allocation covers {sorted(got)}, this cell needs {sorted(want)}")
PY
  COMPOSE_FILES+=("$ALLOC_OVERRIDE")
fi

SSH_USER="${SSH_USER:-ubuntu}"
NODE_IPS="${NODE_IPS:-192.168.122.224 192.168.122.27 192.168.122.7}"

# --- env: Phase-4 defaults first, Swarm overrides second -------------------
set -a
# shellcheck disable=SC1091
source docker/.env
# shellcheck disable=SC1091
source docker/swarm/swarm.env
set +a
STACK="${STACK_NAME:-mpj}"
MANAGER="$MANAGER_IP"

# --- image tag written by scripts/build_and_distribute_image.sh --------------
[[ -f scripts/.image-tag ]] \
  || { echo "[stack] ERROR: scripts/.image-tag missing - run scripts/build_and_distribute_image.sh first"; exit 1; }
IMAGE_TAG="${IMAGE_TAG:-$(cat scripts/.image-tag)}"
export IMAGE_TAG
IMAGE_REF="mpj-spark:${IMAGE_TAG}"

COMPOSE_ARGS=()
for f in "${COMPOSE_FILES[@]}"; do COMPOSE_ARGS+=(-f "$f"); done

echo "[stack] manager: $MANAGER | stack: $STACK | cell: $CELL"
echo "[stack] MPI_SIZE=$MPI_SIZE  NUM_WORKERS=${NUM_WORKERS:-2}  overlay=${OVERLAY:-none}"
echo "[stack] image: $IMAGE_REF"

# --- precondition 1: overlay network exists on the manager ------------------
ssh -o ConnectTimeout=10 "$SSH_USER@$MANAGER" \
  "docker network inspect mpj-net >/dev/null 2>&1" \
  || { echo "[stack] ERROR: mpj-net missing on manager - run scripts/bootstrap_swarm.sh first"; exit 1; }
echo "[stack] mpj-net present on manager"

# --- precondition 2: identical image (this tag) on every node ---------------
HOST_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE_REF" 2>/dev/null || true)"
[[ -n "$HOST_ID" ]] || { echo "[stack] ERROR: $IMAGE_REF missing on host - run scripts/build_and_distribute_image.sh"; exit 1; }
for ip in $NODE_IPS; do
  rid="$(ssh "$SSH_USER@$ip" "docker image inspect -f '{{.Id}}' $IMAGE_REF 2>/dev/null" || true)"
  [[ "$rid" == "$HOST_ID" ]] \
    || { echo "[stack] ERROR: $ip has stale/missing $IMAGE_REF (${rid:-none}) - run scripts/build_and_distribute_image.sh"; exit 1; }
  echo "[stack] $ip: image OK"
done

# --- precondition 3: the image was built from the code that is checked out ---
IMAGE_REV="$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE_REF")"
HEAD_REV="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ "$IMAGE_REV" != "$HEAD_REV" ]]; then
  if [[ "${ALLOW_STALE_IMAGE:-0}" == 1 ]]; then
    echo "[stack] WARNING: image revision $IMAGE_REV != checkout $HEAD_REV (ALLOW_STALE_IMAGE=1)"
  else
    echo "[stack] ERROR: image revision $IMAGE_REV != checkout $HEAD_REV - rerun scripts/build_and_distribute_image.sh (or ALLOW_STALE_IMAGE=1)"
    exit 1
  fi
fi
echo "[stack] image revision: $IMAGE_REV"

# --- render (shell env interpolation) and copy to the manager ---------------
# NOTE: `docker compose config --quiet` VALIDATES ONLY and prints nothing;
# piping it to a file produced an empty stack ('top-level object must be a
# mapping'). Use plain `config` and sanity-check the rendered YAML.
RENDERED="$(mktemp)"
docker compose "${COMPOSE_ARGS[@]}" config > "$RENDERED"
grep -q "^services:" "$RENDERED" || {
  echo "[stack] ERROR: rendered stack is empty - compose config produced no services"
  exit 1
}
# `docker compose config` renders published ports as quoted strings, which
# `docker stack deploy` rejects ('published must be a integer'). Unquote
# them, and drop the compose-only top-level `name:` field.
sed -i -E 's/(published: ?)"([0-9]+)"/\1\2/g' "$RENDERED"
sed -i -E '/^name: /d' "$RENDERED"
scp -q "$RENDERED" "$SSH_USER@$MANAGER:/tmp/stack-mpj-spark.rendered.yml"
rm -f "$RENDERED"
echo "[stack] stack file rendered and staged on manager"

# --- deploy -----------------------------------------------------------------
# --resolve-image never: the image exists only in each node's local store (no
# registry), so Swarm must not try to look it up.
# --prune: drop services of a previous cell (4w -> base would otherwise leave
# mpi-worker-3/4 running and using the memory Cell A is measured with).
ssh "$SSH_USER@$MANAGER" "docker stack deploy --prune --resolve-image never -c /tmp/stack-mpj-spark.rendered.yml $STACK"

# --- wait for convergence (max ~3 min/service) ------------------------------
# Replicas read 1/1 while Swarm still replaces the old task, so wait for the
# rolling update to end and for a running task on the expected image.
for svc in "${SERVICES[@]}"; do
  for i in $(seq 1 36); do
    state="$(ssh "$SSH_USER@$MANAGER" \
      "docker service inspect -f '{{if .UpdateStatus}}{{.UpdateStatus.State}}{{end}}' ${STACK}_${svc}; \
       docker service ps ${STACK}_${svc} --filter desired-state=running --format '{{.Image}} {{.CurrentState}}'" || true)"
    if [[ "${state%%$'\n'*}" != updating && "$state" == *"$IMAGE_REF Running"* ]]; then
      echo "[stack]   ${STACK}_${svc}: running $IMAGE_REF"
      break
    fi
    if [[ $i -eq 36 ]]; then
      echo "[stack] ERROR: ${STACK}_${svc} did not converge: ${state:-not-created}"
      ssh "$SSH_USER@$MANAGER" "docker service ps --no-trunc ${STACK}_${svc}"
      exit 1
    fi
    sleep 5
  done
done

# --- acceptance check 0: exactly this cell's services exist ------------------
WANT_SERVICES="$(printf "${STACK}_%s\n" "${SERVICES[@]}" | sort)"
GOT_SERVICES="$(ssh "$SSH_USER@$MANAGER" "docker stack services --format '{{.Name}}' $STACK" | sort)"
[[ "$GOT_SERVICES" == "$WANT_SERVICES" ]] \
  || { echo "[stack] ERROR: stack services are:"; echo "$GOT_SERVICES"; echo "[stack] expected:"; echo "$WANT_SERVICES"; exit 1; }

# --- acceptance check 1: placement -------------------------------------------
for pair in "${EXPECTED_PLACEMENT[@]}"; do
  svc="${pair%%:*}"; want="${pair##*:}"
  node="$(ssh "$SSH_USER@$MANAGER" \
    "docker service ps ${STACK}_${svc} --filter desired-state=running --format '{{.Node}}' | head -1")"
  echo "[stack]   ${svc} -> ${node:-none} (expected ${want})"
  [[ "$node" == "$want" ]] || { echo "[stack] ERROR: placement mismatch for $svc"; exit 1; }
done

# --- acceptance check 2: /data mount + overlay DNS + NFS round-trip ---------
ROOT_CID="$(ssh "$SSH_USER@$MANAGER" \
  "docker ps -q --filter name=${STACK}_mpi-root --filter status=running")"
[[ -n "$ROOT_CID" ]] || { echo "[stack] ERROR: no running mpi-root container on manager"; exit 1; }

ALIAS_CHECKS=""
for svc in "${SERVICES[@]}"; do
  ALIAS_CHECKS+="  getent hosts ${svc} >/dev/null || exit 1"$'\n'
done

echo "[stack] checking /data, DNS aliases and NFS propagation via ${STACK}_mpi-root"
ssh "$SSH_USER@$MANAGER" "docker exec $ROOT_CID sh -c '
  ls /data >/dev/null || exit 1
${ALIAS_CHECKS}  date +%s > /data/.p5-03-probe
  sync
'"
for ip in $NODE_IPS; do
  ssh "$SSH_USER@$ip" "test -f /srv/mpj-share/.p5-03-probe" \
    || { echo "[stack] ERROR: NFS probe not visible on $ip"; exit 1; }
  echo "[stack]   $ip: sees container-written probe at /srv/mpj-share"
done
ssh "$SSH_USER@$MANAGER" "docker exec $ROOT_CID rm -f /data/.p5-03-probe"

# --- acceptance check 3: the running containers use the expected image -------
RUNNING_IMG="$(ssh "$SSH_USER@$MANAGER" "docker inspect -f '{{.Config.Image}}' $ROOT_CID")"
echo "[stack] mpi-root runs image: $RUNNING_IMG"
[[ "$RUNNING_IMG" == "$IMAGE_REF"* ]] \
  || { echo "[stack] ERROR: mpi-root runs $RUNNING_IMG, expected $IMAGE_REF"; exit 1; }

# --- acceptance check 4: the allocator's limits are on every service ----------
if [[ -n "$ALLOC_OVERRIDE" ]]; then
  WANT_LIMITS="$(python3 - "$ALLOC_OVERRIDE" <<'PY'
import json, sys
svc = next(iter(json.load(open(sys.argv[1]))["services"].values()))
lim = svc["deploy"]["resources"]["limits"]
print(round(float(lim["cpus"]) * 1e9), int(lim["memory"].rstrip("M")) * 1024 * 1024)
PY
)"
  for svc in "${SERVICES[@]}"; do
    got="$(ssh "$SSH_USER@$MANAGER" "docker service inspect -f \
      '{{.Spec.TaskTemplate.Resources.Limits.NanoCPUs}} {{.Spec.TaskTemplate.Resources.Limits.MemoryBytes}}' ${STACK}_${svc}")"
    [[ "$got" == "$WANT_LIMITS" ]] \
      || { echo "[stack] ERROR: $svc limits '$got', expected '$WANT_LIMITS'"; exit 1; }
  done
  echo "[stack] allocator limits on every service (nanocpus bytes): $WANT_LIMITS"
fi

echo "[stack] docker stack services ${STACK}:"
ssh "$SSH_USER@$MANAGER" "docker stack services $STACK"
echo "[stack] P5-03/P5-04 acceptance criteria met - issues #28 / #82 (cell: $CELL, image: $IMAGE_REF, revision: $IMAGE_REV)"
