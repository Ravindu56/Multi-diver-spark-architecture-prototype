# Phase 5-04 Experimental Design — Resource-Constrained Co-location Study

Updated: 2026-10-15. This revision supersedes the 2026-09-15 draft.

## Scope decision

Required Phase 5 experiments use two and four non-root workers across three KVM VMs. Eight-worker execution is excluded from the required evaluation because the available laptop testbed has limited shared resources and preliminary execution was unstable. Existing eight-worker deployment files and failure evidence are retained for historical and optional future use; their presence does not make eight workers an acceptance requirement.

See [the design decision record](p5-four-worker-design-decision.md). This changes the experimental range, not the primary research objectives, and does not mark any experimental issue complete.

## Research question

Within a fixed-capacity, three-VM Docker Swarm testbed, how does increasing non-root worker-process count from two to four affect execution time, resource utilization, synchronization waiting, throughput, and model-state consistency?

This is a co-location/process-density study, not physical-host scale-out.

## Testbed and terminology

- Host: ASUS Vivobook Pro 15 Creator Q533MJ running Ubuntu 24.04 LTS.
- Three KVM VM nodes share one laptop's CPU, memory subsystem, disk, and virtual network.
- Recorded VM profile: two vCPUs and approximately 2.4 GB guest RAM per VM; record actual configuration with every run.
- A worker means a non-root MPI/Spark process, not a separate VM. MPI rank count includes the root.
- Record whether rank 0 also processes a data shard for each application; do not infer compute participation solely from non-root worker count.

## Required experimental cells

| Cell | VM nodes | Non-root workers | MPI ranks | Placement |
|---|---:|---:|---:|---|
| A | 3 | 2 | 3 | Root on manager; one worker on each worker VM |
| B | 3 | 4 | 5 | Root on manager; two workers on each worker VM |

Cell C (eight non-root workers / nine MPI ranks) is excluded from required runs and completion criteria. No repair or successful timing of Cell C is required to close Phase 5.

## Workloads and dataset matrix

- K-Means: workers {2, 4} x dataset sizes {100 MB, 500 MB, 1 GB}: six candidate configurations, before repetitions. Revised on 2026-11-15 after the VM RAM gate: Cell A at 50 MB, 100 MB, 200 MB, 500 MB and 1 GB, and Cell B at 50 MB, 100 MB and 200 MB (see "Scope revision" under the VM RAM decision outcome).
- Logistic regression: workers {2, 4}, with documented dataset and feature-count variations. Current inputs: `logreg_f{10,50,200}_100mb.csv` (100 MB each, 10/50/200 features plus a label column, seed 42), staged with `scripts/stage_datasets.sh`. The md5 values, byte sizes and line counts for every staged input are in `results/p5-04/ram-gate/datasets-20261115.txt`.
- WordCount: deployment and correctness validation. Verify remote-rank compute participation before interpreting any WordCount worker-scaling result.
- Pilot dataset feasibility separately. Four-worker success at 100 MB does not establish feasibility at 500 MB or 1 GB.
- Record dataset checksums, actual bytes, row counts, generation seeds, and feature counts.
- Record every infeasible configuration and its failure evidence. Any dataset reduction requires an explicit documented scope revision; do not silently drop failed cases.

## VM RAM decision (pilot gate before the measured grid)

VM memory is chosen once, from pilot runs, before any measured repetition, and is then held fixed for every cell and workload. The rule below is fixed before pilot data exists. Do not change it after seeing the results.

1. Run pilots and the measured grid in the same host mode: research (headless, `./scripts/host-mode.sh research`). Stage the 500 MB and 1 GB K-Means inputs on the NFS share first (`scripts/stage_datasets.sh`).
2. On the current 2560 MB per-VM profile, pilot K-Means at 500 MB and 1 GB in Cell B first (two JVMs per worker VM, the densest cell), then in Cell A. Use one rep per configuration and skip LogReg:
   ```bash
   ./scripts/bootstrap_stack.sh 4w
   REPS=1 KM_SIZES="500 1024" LR_FEATS= ./scripts/p5_run_cell.sh B
   ./scripts/bootstrap_stack.sh
   REPS=1 KM_SIZES="500 1024" LR_FEATS= ./scripts/p5_run_cell.sh A
   ```
3. Check each pilot directory with `python scripts/p5_pilot_check.py ~/p5-runs/<dir> --csv <dir>/pilot_check.csv`. A pilot passes when it exits 0, starts no new Swarm tasks during the run, and keeps memory "full" pressure stall at or below 5% of the sampled interval on every node. A node with no PSI samples makes the pilot INCOMPLETE, not PASS. The team confirmed the 5% threshold on 2026-11-15, before the first pilot ran.
4. If every pilot passes, keep 2560 MB. If any pilot fails or is incomplete, resize all three VMs to 3072 MB (`MEM_MB=3072 ./scripts/resize_swarm_vms.sh`, the research-mode profile in `p5-01-low-ram-host-tuning.md`) and repeat steps 2 and 3.
5. If a configuration still fails at 3072 MB, record it as infeasible, with its pilot logs and checker output, under the documented-exclusion rule above. Do not go above 3072 MB per VM: with QEMU overhead and the 2 GB host margin, three VMs at that size reach the sizing limit in `p5-01-low-ram-host-tuning.md`.
6. Record the chosen VM size, the pilot directories and the checker CSVs with the Phase 5 results. Pilots are not measured samples.

### Outcome (2026-11-15)

Both pilot rounds ran at commit f8cebf1 (image `mpj-spark:p5-campain-1-6-gf8cebf1`), in research host mode, with the vCPU pinning from `scripts/pin_swarm_vms.sh apply` and the per-rank budgets above. Checker output, as generated by `scripts/p5_pilot_check.py`:

- Round 1, 2560 MB per VM: `results/p5-04/ram-gate/round1-2560mb/cell{A,B}_pilot_check.csv`. Only Cell A at 500 MB passed, so step 4 applied.
- Round 2, 3072 MB per VM: `results/p5-04/ram-gate/round2-3072mb/cell{A,B}_pilot_check.csv`.

Decision:

- **VM size for the measured grid: 3072 MB per VM**, fixed for every cell and workload. This is the step 5 cap, so there is no further resize.
- **Feasible at 3072 MB:** Cell A K-Means at 500 MB and 1 GB.
- **Infeasible at 3072 MB (documented exclusion, step 5):** Cell B K-Means at 500 MB and 1 GB. In both rounds the kernel OOM-killed a Spark JVM on a worker VM. A Cell B worker VM runs two ranks, each a JVM plus its Spark Python worker and MPI Python process, and their combined RSS exceeded the guest's memory once the iterations started. In round 1 the 1 GB run also made swarm-worker2 drop out of the Swarm gossip membership, and Swarm replaced its tasks mid-run. The pilot logs, kernel logs (`dmesg`), PSI and vmstat samples are kept with the pilot run directories (`~/p5-runs/20261115-*`).
- **Not piloted:** 100 MB (both cells) and LogReg. The existing Cell B 100 MB evidence is the #82 smoke run, which is not a pilot under this rule.

Observations to carry forward:

- PSI memory "full" stall stayed well below 5% in every pilot, including the runs with OOM kills. The VMs have no swap, so the kernel kills a process outright instead of stalling for a long time. Every failure was caught by the exit-code or new-task criterion. A no-OOM-kill criterion would be stricter. It is not part of this rule and would have to be agreed before any further pilot round.
- A rank that dies can leave the other ranks blocked in a collective until the runner timeout (TMO) expires. Two failed pilots used the full 90 minutes, and one was stopped by hand after its outcome was settled; `rc` and wall time in that row reflect the manual stop.

**Scope consequence.** At 3072 MB the {2, 4} worker comparison has no K-Means size above 100 MB at which both cells are feasible. The six-configuration K-Means matrix above cannot be completed as written.

**Scope revision (agreed by the team and supervisor, 2026-11-15).** The measured K-Means grid is:

| Cell | K-Means sizes | Purpose |
|---|---|---|
| A (2 workers) | 50 MB, 100 MB, 200 MB, 500 MB, 1 GB | Data-size scaling at two workers; comparison sizes |
| B (4 workers) | 50 MB, 100 MB, 200 MB | Two-versus-four worker comparison at 50, 100 and 200 MB |

The approved revision was Cell A at 100 MB, 500 MB and 1 GB and Cell B at 100 MB. The team then added 50 MB and 200 MB to both cells on 2026-11-15, so that the two-versus-four comparison covers three sizes; the supervisor is to be informed of this addition. The 50 MB and 200 MB inputs (`kmeans_data_50mb.csv`, `kmeans_data_200mb.csv`) were generated with the same generator and seed 42 as the other inputs; md5, bytes and line counts for all five K-Means inputs are in `results/p5-04/km-grid/datasets-20261115.txt`. Cell B at 200 MB was not piloted under the VM RAM rule; its rep 0 is the pilot.

- Cell B at 500 MB and 1 GB is recorded as infeasible at 3072 MB per VM (documented exclusion, step 5), with the pilot evidence listed above. It is not dropped silently, and the result is reported as a finding: on this testbed, four workers at 1 core / 480m each cannot hold K-Means inputs of 500 MB or more.
- The two-versus-four worker comparison for K-Means is made at 50, 100 and 200 MB. The LogReg grid (below) gives the comparison across three problem shapes.
- Considered and not chosen: smaller inputs for both cells (a new dataset matrix and another pilot round), and a different per-rank budget. 480m is already the smallest heap Spark accepted, most of the per-rank memory is JVM overhead and the Spark Python worker, and more memory for Cell B would break the matched budget.
- The grid uses `REPS=4` per configuration (one pilot plus three measured repetitions) and the unchanged algorithm settings (k=5, 20 iterations, seed 42). Cell B at 50, 100 and 200 MB was not piloted under the VM RAM rule; each rep 0 is the pilot, and a failed pilot marks that configuration infeasible as usual.

## Resource controls and reproducibility

1. Keep VM topology and provisioned vCPUs unchanged across the worker-count comparison. The current profile exposes six virtual CPUs in total; these are not six independent physical cores.
2. Record per-driver Spark cores, Java heap, container CPU/memory limits, MPI placement, and binding. State whether total assigned application CPU budget is fixed or increases with worker count. Fixed VM capacity alone does not imply matched application CPU budgets.

   The stack files fix the worker budget across cells. Cell A sets SLOTS_OVERRIDE=2 and SPARK_DRIVER_MEMORY=960m per rank (base stack file), and Cell B sets 1 and 480m (4w overlay). Both cells therefore assign 4 Spark cores and 1920m of heap to the non-root workers, and the comparison varies process count at a fixed application budget. The root rank gets the same per-rank values as the workers in its cell. Container CPU/memory limits are not set in Phase 5 (enforcement is #49, Phase 6); record this with every run.
3. Use explicit SLOTS_OVERRIDE and SPARK_DRIVER_MEMORY settings and forward them through mpirun. Record the effective Spark local[N] setting and heap from logs. The recorded co-located run used 480m; the older 400m recommendation is withdrawn because it was rejected by Spark. Heap is not total process memory.
4. Keep datasets, seeds, initialization, algorithm settings, iteration budgets, and stopping rules matched across cells. Record both fixed-budget results and whether convergence tolerance was reached. Do not assume convergence iterations are rank-invariant.
5. Collect at least three successful measured repetitions per feasible retained configuration; report individual runs and a summary with variability. Distinguish smoke tests from measured repetitions.
6. Record background workload and cache policy. Avoid other substantial interactive workloads during measured runs.
7. Pin the VMs before the pilots with `./scripts/pin_swarm_vms.sh apply`, and keep the same pinning for the pilots and the whole grid. The host's Core Ultra 7 155H mixes performance (P), efficiency (E) and low-power cores, and unpinned vCPUs can migrate between core types. Each vCPU is pinned to its own P-core: one hyperthread per physical core, so no two vCPUs share a core. Each worker VM gets one 4.8 GHz and one 4.5 GHz boost core, and the QEMU emulator threads go on the E-cores. The sibling hyperthreads stay available to the host, so host activity can still share those cores; run headless to keep it small. Pinning does not make the vCPUs independent hosts. The runner writes the pinning in force to each cell's `meta.txt`; `./scripts/pin_swarm_vms.sh unpin` reverts it.

## Deployment

```bash
./scripts/bootstrap_stack.sh        # Cell A: root + two workers
./scripts/bootstrap_stack.sh 4w     # Cell B: root + four workers
```

The existing 8w option, if retained by the deployment scripts, is outside the required evaluation. This documentation revision does not remove runtime support or modify scripts.

Use the canonical MPI invocation in [the Swarm invocation notes](p5-swarm-mpi-invocation.md), selecting three ranks for Cell A or five ranks for Cell B, forwarding resource settings, and confirming the overlay CIDR against the deployed network.

Measured grid (after the 2026-11-15 scope revision). `scripts/p5_run_cell.sh` defaults to the revised K-Means sizes (Cell A 50/100/200/500/1024 MB, Cell B 50/100/200 MB) and LogReg f10/f50/f200, with `REPS=4`. It refuses Cell B K-Means above 200 MB unless `ALLOW_EXCLUDED=1` is set. `DRY_RUN=1` prints the plan without touching the cluster, and every run directory records the plan in `meta.txt`.

```bash
./scripts/stage_datasets.sh                     # all K-Means and LogReg inputs, checksums
./scripts/build_and_distribute_image.sh         # image must match HEAD for bootstrap
./scripts/bootstrap_stack.sh 4w                 # Cell B
DRY_RUN=1 bash scripts/p5_run_cell.sh B         # check the plan
KM_SIZES="50 100 200" LR_FEATS= bash scripts/p5_run_cell.sh B
./scripts/bootstrap_stack.sh                    # Cell A
ssh <manager> docker service rm mpj_mpi-worker-3 mpj_mpi-worker-4   # see below
KM_SIZES="50 100 200 500 1024" LR_FEATS= bash scripts/p5_run_cell.sh A
python scripts/p5_pilot_check.py <run dir> --all-reps --csv <run dir>/pilot_check_all.csv
python scripts/p5_summarize_runs.py <run dirs...> --csv <summary.csv>
```

Known deployment issues until fixed: `bootstrap_stack.sh` can fail its placement check right after a redeploy (`mpi-root -> none`; rerun once), and deploying the base stack after `4w` leaves `mpj_mpi-worker-3/4` running (remove them as above).

## Measurement and validity checks

- Capture end-to-end time, setup/load time, processing/iteration time, per-rank and aggregate CPU/memory behavior, and convergence traces.
- Define aggregate throughput as total processed rows divided by end-to-end time. Logged local-rank throughput is not aggregate throughput.
- Sample both host and guest resource behavior, including available memory, swap activity, CPU contention, I/O waiting, and service restarts. Use ssh -n for background remote samplers.
- Record Linux pressure information where available. A host RAM-use percentage alone does not establish memory exhaustion. `scripts/p5_run_cell.sh` samples `/proc/pressure/{cpu,memory,io}` once per second on the host and every VM (`psi-*.log`, alongside `vmstat-*.log`), and takes `free -m` snapshots before and after each run (`mem-before.txt`, `mem-after.txt`). Use the cumulative `total=` stall counters, last sample minus first, for per-run stall time.
- Separate barrier/straggler waiting from collective-call timing where instrumented. Collective duration can still include arrival imbalance; do not label existing sync_time as pure network communication.
- Reject an unstable run as a timing sample, retain its failure log, and report the exclusion reason.
- Verify synchronized model state across participating ranks and compare final objective values under matched settings as correctness checks.

## Results: LogReg grid (P5-05, #30), 2026-11-15

Runs: `REPS=4 KM_SIZES= LR_FEATS="10 50 200" bash scripts/p5_run_cell.sh A|B` at commit f663536 (image `mpj-spark:p5-campain-1-9-gf663536`), 3072 MB per VM (the VM RAM outcome above), research host mode, pinned vCPUs, and the per-rank budgets above. Inputs are `logreg_f{10,50,200}_100mb.csv`; checksums are in `results/p5-04/ram-gate/datasets-20261115.txt`. Each feature count has one pilot (rep 0) and three measured repetitions; epochs 30 max, lr 0.01, tol 1e-4. The code includes the LogReg timing fix: `sync_time_s` covers the MPI calls only and the Spark loss pass is reported separately as `loss_time_s` (`docs/measurement_notes.md`, caveat 9).

Generated outputs (the source for any reported number; do not copy values by hand):

- `results/p5-05/lr-grid/cell{A,B}_pilot_check_all.csv`: `scripts/p5_pilot_check.py --all-reps` for every run, pilots included.
- `results/p5-05/lr-grid/summary.csv`: `scripts/p5_summarize_runs.py` over the measured repetitions. It gives wall and application time (mean and standard deviation), startup (wall - app), in-app setup (app - sum of epoch times), per-epoch Spark / loss-pass / sync / epoch time and sync share, epochs, convergence, same-model-on-all-ranks, and final loss. The command and run directories are in `results/p5-05/lr-grid/README.md`.

Findings:

1. **Feasibility.** All 24 runs passed the gate criteria (exit 0, no new Swarm tasks, memory "full" PSI stall at or below 5%), with no OOM kills. LogReg at 100 MB with 10, 50 and 200 features is feasible in both cells at 3072 MB, unlike K-Means at 500 MB and 1 GB in Cell B.
2. **Correctness.** Every run reached the loss tolerance in the same number of epochs. All ranks ended with the same model in every run, and for each feature count the final loss is identical in Cell A and Cell B, so splitting the data across two or four workers does not change the model.
3. **Two vs four workers at a fixed worker budget.** Cell B (four workers, 1 core / 480m each) took longer than Cell A (two workers, 2 cores / 960m each) for every feature count. Every per-epoch phase was slower, the sync share of an epoch was higher, and in-app setup was longer. The gap grows as epochs get shorter (fewer rows at the fixed 100 MB size). On this testbed, adding processes within the same CPU and heap budget added overhead rather than speed.
4. **Startup and setup.** Report iteration time separately from startup (wall - app) and in-app setup. Both are a large share of the shortest runs (f200).
5. **CPU, memory and throughput** (`rows_per_s`, `cpu_*` and `mem_*` in the summary). Cell B processed fewer rows per second for every feature count. Its worker VMs were almost fully busy, while the root VM, with one single-core rank on two vCPUs, was not. In Cell A all three VMs were similarly busy. Cell B worker VMs also used more memory, because each holds two drivers. Memory values are for the whole VM, not per container.

Scope of these results: all three VMs share one laptop, so they describe co-location and process density on a fixed-capacity testbed. They are not evidence of multi-host scale-out or of networked synchronisation cost. `sync_time_s` includes waiting for the slowest rank at each collective, so it is not pure communication time.

## Existing evidence — not a completed grid

Issue #82 and the 2026-10-06 carry-over comment on #29 record a completed Cell B K-Means smoke run on the 100 MB input: 1,116,141 rows, 20 iterations, 115.32 seconds total, and rank-identical centroid-shift/WCSS values. It lacked resource sampling and must be repeated for the measured grid. Convergence tolerance was not reached in that recorded run.

The eight-worker deployment converged, but workload execution experienced worker membership flapping, task replacement, and MPI termination. No OOM kill was recorded. The cause was not established; do not describe it as confirmed memory exhaustion or an architectural scalability limit.

## Phase 4 and Phase 6 connections

Compare Phase 5 against Phase 4 with matched workload and explicit resource budgets. Carry the two/four-worker range into Phase 6 characterization, fixed-allocation multi-driver baselines, and allocator evaluation. Keep baseline synchronization policy explicit and do not mix static synchronized and no-synchronization conditions. Apply the corrected MPI binding protocol documented in measurement_notes.md before reusing older timings.

## Threats to validity

All VM nodes share one physical laptop. Virtual CPU scheduling, memory pressure, shared storage, virtual networking, and thermal behavior may affect measurements. Results describe this fixed-capacity virtualized testbed and do not establish absolute performance or scale-out behavior across independent cloud hosts. Larger physical-host and eight-worker validation remain future work.
