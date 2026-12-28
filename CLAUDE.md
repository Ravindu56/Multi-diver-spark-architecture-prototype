# CLAUDE.md — Multi-driver Spark prototype (EC6070)

Context for Claude Code. It mirrors the claude.ai Project "Academic Research" so local
sessions start with the same background. Update the status section as work lands.

## Project

- **Title:** Resource Analysis and Optimization for Big Data Analytics in Cloud Environments
- **Course:** EC6070, BScEng Computer Engineering, University of Jaffna
- **Students:** Dayarathna D.D.R.N. (2022E033), Lawanya M.A.S. (2022E090)
- **Supervisor:** Dr. J. Jananie
- **Reference architecture:** Saleh et al. (2025), MPJ-SPARK, IEEE Access,
  DOI 10.1109/ACCESS.2025.3584744. It is an architectural reference, not an implementation
  template: Python/mpi4py is preferred over Java/MPJ-Express.

**Research gap:** multi-driver frameworks like MPJ-Spark are validated only for
non-iterative HPC batch jobs. They do not cover (i) cross-driver global state sync for
iterative ML, (ii) ML-aware dynamic resource allocation in containers, or (iii) the
performance/convergence trade-offs of sync barriers under heterogeneous load.

**Aim:** a cloud-native, ML-aware multi-driver Spark framework for distributed ML
training in containerized clusters, with resource allocation driven by workload
characterization.

## Objectives

Primary (supervisor-defined, do not change):
1. Adopt a state-of-the-art architecture for ML workloads.
2. Develop a resource allocation strategy for big data in a cluster.

Secondary:
- 1a Adapt multi-driver Spark from HPC/SLURM to Docker (primary) / Kubernetes (secondary),
  with an NFS volume standing in for Lustre.
- 1b Per-iteration cross-driver parameter sync (Allreduce or parameter server).
- 1c Validate on iterative ML (K-Means, LogReg) and batch (WordCount).
- 2a Profile CPU and memory across heterogeneous ML workloads.
- 2b Lightweight resource-demand predictor per driver.
- 2c Workload-aware allocator assigning CPU and memory per driver.
- 2d Evaluate against (i) single-driver static allocation and (ii) multi-driver without
  allocator.

## Architecture

Root coordinator → partitions the dataset → N independent Spark drivers (one per MPI rank)
on shared NFS storage → per-iteration cross-driver sync → root aggregation.

Sync modes implemented: Allreduce, FedAvg, async parameter server (staleness-damped),
hybrid PS + Allreduce, gossip.

Metrics: execution time, CPU and memory utilization, throughput, load vs processing time,
sync overhead, convergence rate.

## Hard constraints

- Cloud/container deployment only. Do not suggest or default to HPC/SLURM.
- Must run on undergraduate lab resources. The current testbed is three KVM VMs on one
  laptop (Docker Swarm). Required worker axis is {2, 4}; eight workers is out of scope
  (see `docs/p5-four-worker-design-decision.md`).
- Out of scope: improving ML accuracy, new ML algorithms, production-grade cloud service,
  stream processing.
- Do not claim multi-host scale-out or networked sync cost from co-located VM results.
  Separate useful iteration time from startup overhead.

## Status (as of 2026-11-15, end of day; `dev` @ dc0c727, Phase 5 work on `run/p5-04-pilots`, not yet merged)

| Phase | Status |
|---|---|
| 1 WordCount prototype | Done (v0.1.0) |
| 2 Iterative ML + simulated Allreduce | Done (v0.2.0) |
| 3 Real MPI, six sync modes | Done (v0.3.0, v0.3.1) |
| 4 Docker + NFS | Done (v0.3.1) |
| 5 Multi-node Swarm | Partial: infra merged (PR #96). On `run/p5-04-pilots`: VM RAM gate done (3072 MB per VM); LogReg grid done (f10/f50/f200 × Cells A and B, 24/24 pass, `results/p5-05/lr-grid/`); K-Means scope revised (Cell A 50/100/200/500/1024 MB, Cell B 50/100/200 MB; Cell B 500 MB/1 GB infeasible, documented exclusion). K-Means grid not yet run (`~/p5-km-grid.sh`). PR into `dev` after the K-Means grid. See `docs/p5-04-experimental-design.md` |
| 6 Allocator + evaluation | Partial: 2a data and 2b predictor done (`mpj_spark/resource_prediction/`, `docs/p6-evaluation-report.md`). Allocator #48 and Docker limits #49 implemented, not yet validated on the Swarm; LogReg memory must be re-profiled with the Phase 5 runner first (`docs/p6-allocator.md`). Full 2d comparison not run |

## Phase 5 campaign workflow

Cells (see `docs/p5-04-experimental-design.md`): **A** = 2 workers / 3 MPI ranks,
**B** = 4 workers / 5 ranks (base stack + `docker/swarm/stack-mpj-spark.4w.yml`, which
sets `SPARK_DRIVER_MEMORY=480m` and `SLOTS_OVERRIDE=1` on every rank). The 8w
overlay is historical only.

1. `./scripts/build_and_distribute_image.sh` — always rebuilds from the current checkout
   and tags the image `mpj-spark:$(git describe --tags --always)`. It refuses a dirty
   tree (`ALLOW_DIRTY=1` adds a `-dirty-HHMMSS` suffix), smoke-imports the K-Means and
   LogReg entry points, ships the image to each VM in parallel (save | gzip | ssh | load,
   no registry), verifies image ID and revision label per node, and writes
   `scripts/.image-tag` and `scripts/.image-manifest` (git-ignored).
2. `./scripts/bootstrap_stack.sh` (Cell A) or `./scripts/bootstrap_stack.sh 4w` (Cell B) —
   deploys `mpj-spark:$IMAGE_TAG` with `--resolve-image never`. It refuses to deploy if
   the image's `org.opencontainers.image.revision` label differs from `git rev-parse HEAD`
   (`ALLOW_STALE_IMAGE=1` overrides; don't use it for measured runs), and checks that
   mpi-root runs the expected tag.
3. Hand-run one LogReg job in Cell A first, then start the unattended runner:
   `setsid nohup systemd-inhibit --what=sleep:idle --why="P5 runs" ./scripts/p5_run_cell.sh A > cellA.driver.log 2>&1 < /dev/null &`

`scripts/p5_run_cell.sh` grid (all overridable by env vars; `DRY_RUN=1` prints the plan only):
- K-Means Allreduce (`mpj_spark.applications.kmeans.allreduce`), k=5, max-iter 20.
  `KM_SIZES` defaults per cell: A = 50, 100, 200, 500, 1024 MB; B = 50, 100, 200 MB
  (Cell B 500 MB / 1 GB is a documented exclusion at 3072 MB per VM). Empty `KM_SIZES=`
  skips K-Means.
- LogReg Allreduce (`mpj_spark.applications.logreg.cli`, every rank including rank 0
  computes): `LR_FEATS` 10, 50, 200 features at `LR_SIZE` 100 MB, 30 epochs, lr 0.01.
- `REPS=4`: rep 0 is a pilot and is not a measured sample; reps 1–3 are measured. A
  failed pilot marks that configuration infeasible (`infeasible.txt`) and skips its reps.
- No automatic retries. Failed runs keep their logs and are excluded from timing.
  Per-run timeout `TMO=5400` s, cool-down `COOL=60` s.
- Output goes to `~/p5-runs/<timestamp>-cell<A|B>/` on the host: `runlog.csv`
  (name, cell, np, workload, param, rep, rc, wall_s, start), `meta.txt` with the commit
  and plan, and per run `run.log`, vmstat and PSI samples (1 s) from the host and each VM,
  `free -m` before and after, stack state before and after, and the app results copied
  from NFS (`/srv/mpj-share/results/p5-04/`).
- Defaults assume manager 192.168.122.224 and VMs 192.168.122.224 / .27 / .7 over
  overlay CIDR 10.0.1.0/24 (`MGR`, `VMS`, `CIDR`).

When reporting Phase 5 numbers: use only measured reps with rc=0, state the image tag and
commit for every cell, and note that `wall_s` includes Spark startup.

Known issues to respect:
- The predictor under-predicts beyond the measured range: the allocator must use the upper
  bound there, not the point estimate. K-Means CPU p95 upper-bound coverage is 75% vs a
  90% target.
- Docker memory caps were not enforced during data collection. Re-validate once #49 lands.
- Baselines before v0.4.0 were affected by an Open MPI binding bug and are not comparable.
  Keep `OMPI_MCA_hwloc_base_binding_policy=none`.
- Uneven baseline partitions may inflate multi-driver speedup by up to ~1.3×
  (`docs/measurement_notes.md`).
- #97 (single subcommand CLI) is a design direction only.
- Phase 5 memory: a Cell B worker VM runs two ranks, and each rank's JVM uses well above its
  heap (about 800 MB at 480m) plus about 380 MB for the Spark Python worker. Cell B K-Means
  at 500 MB and 1 GB is OOM-killed even at the 3072 MB cap. Do not raise VMs above 3072 MB
  (host limit).
- LogReg `sync_time_s` written before f663536 includes a Spark loss pass. Since the fix it
  covers MPI calls only, and the loss pass is `loss_time_s` (`docs/measurement_notes.md`,
  caveat 9).
- On Swarm (one rank per container) MPI ranks are unbound and see both vCPUs, so the old
  binding bug does not apply there; the runner does not set the binding policy.
- A dead rank can leave the job blocked until the runner timeout (90 min). Two bootstrap
  bugs need workarounds: rerun `bootstrap_stack.sh` once after `placement mismatch`, and
  remove `mpj_mpi-worker-3/4` after deploying Cell A over `4w`. Issue drafts are in
  `~/p5-issues/` (not yet filed).
- `bootstrap_stack.sh` refuses an image built from another commit: rebuild with
  `scripts/build_and_distribute_image.sh` after every commit before deploying.

## Repo conventions

- Python ≥ 3.11. Lint and format with ruff (line length 100, config in `pyproject.toml`).
- Tests: `pytest tests/unit/` (what CI runs). Stub `mpi4py` in unit tests that must pass
  in CI without libmpi.
- Work on feature branches (`feature/pN-...`, `fix/...`, `docs/...`) and open PRs into
  `dev`; releases are merged to `master` and recorded in `CHANGELOG.md` (pre-1.0, minor
  bump = new phase).
- Commit style: conventional commits with a phase scope, for example `feat(p6-03): ...`.
- Generated numbers in reports come from scripts, never typed in by hand.
- Swarm deployments use the version-tagged image, never `mpj-spark:latest`. Commit before
  building an image for measured runs, so the tag and revision label identify the code.

## Literature guidance

When suggesting sources: peer-reviewed only (IEEE Access, ACM, Springer, Elsevier,
Journal of Big Data, 2022–2026), available on IEEE Xplore, ACM DL, Springer Link or open
access. Use IEEE reference style.
