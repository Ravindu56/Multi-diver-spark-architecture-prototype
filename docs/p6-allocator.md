# Resource allocator (P6-04 / #48) and Docker limits (P6-05 / #49)

The rules are described in the header of `mpj_spark/resource_allocation/allocator.py`.

## Use

```bash
python scripts/allocate_resources.py --workload kmeans --dataset-mb 100 --drivers 3 \
    --iterations 20 --features 10 --k 5 --host-cores 2 --host-mem-mb 2300 \
    --drivers-per-host 1 --compose-override alloc.json
ALLOC_OVERRIDE=alloc.json ./scripts/bootstrap_stack.sh
```

A 3072 MB VM had 2382 MB or more available before the November LogReg runs, hence 2300.
`--record FILE` saves the input, prediction, model version, margins and limits.
`COND=proposed ./scripts/p5_run_cell.sh A` does all of this for each configuration.

`--services` must list every driver service of the cell. `bootstrap_stack.sh` stops if the
override and the cell differ, and checks the limits on each service after the deploy.
Exit code 2 of `allocate_resources.py` means the job does not fit.

## Check against measured runs

Output of `python scripts/evaluate_allocator.py` (models trained 2026-12-28, scikit-learn 1.9.0):

```text
workload split  cores  slowdown_pct  ref_slowdown_pct  cpu_limit  cpu_p95_used  mem_limit_mb  mem_peak_used_mb  mem_ok
      K1 train      2           0.0               3.1       5.47          5.76          1344              1075    True
      K2 train      2           0.0               5.3       5.24          5.25          1536              1386    True
      K3  test      2          16.4               5.5       5.15          4.15          1664              1401    True
      K4 train      2           0.0               0.3       4.99          4.53          1472              1282    True
      K5 train      3           0.1               0.0       5.72          6.12          1792              1592    True
      K6   val      2           1.0               5.2       5.37          5.47          1472              1290    True
      L1 train      2           2.9               0.1       5.70          5.99          1536              1366    True
      L2 train      3           0.1               0.1      10.09          9.46          3008              2369    True
      L3 train      4           7.1               7.1      11.00         11.02          3840              3276    True
      L4 train      3           2.8               2.8      10.62         10.72          2880              2274    True
      L5   val      4           0.0               0.0      17.41         16.89          4096              3630    True
      L6  test      3           4.2               8.5       7.33          6.10          2816              2299    True

allocator: 2.67 cores/driver, slowdown mean 2.9% max 16.4%
static 4:  4.00 cores/driver, slowdown mean 3.2% max 8.5%
peak memory within the limit: 12/12
```

`min_core_gain` was chosen on the measured CPU of these same 12 workloads, and only K3 and L6
are in the predictor's test split. K3 is the worst case: predicted growth from 2 to 3 cores is
just under the 10% threshold. The threshold was not changed after seeing this.

## Check under real Docker limits (2026-12-28)

One driver per container, `docker run --cpus --memory` with swap disabled, MPI binding off, laptop
host, some runs side by side. One or two runs per case: evidence about OOM kills, not timing.

| Case | Cores | CPU limit | Memory limit (MB) | Peak use (MB) | OOM kills | Wall (s) |
|---|---|---|---|---|---|---|
| K4, K-Means 50 MB | 2 | 4.99 | 1472 | 1078 | 0 | 20.1 |
| K5, K-Means 100 MB | 3 | 5.72 | 1792 | 1486, 1376 | 0 | 21.5, 26.2 |
| K5, CPU limit = cores | 3 | 3 | 1792 | 1370, 1319 | 0 | 20.0, 22.9 |
| L4, LogReg 50 MB | 3 | 10.62 | 2880 | 970, 871 | 0 | 36.7, 33.5 |
| L4, CPU limit = cores | 3 | 3 | 2880 | 992, 862 | 0 | 45.9, 35.1 |
| L5, LogReg 150 MB | 4 | 17.41 | 4096 | 1423 | 0 | 43.2 |

Peak use includes page cache. A K-Means 50 MB container limited to 900 MB was OOM-killed.

## Known limits

- **LogReg memory is over-reserved about 3x.** The profiling runs used the `main_mpi` runner with
  3-6 GB heaps; the Phase 5 runner (`logreg.cli`) with a smaller heap uses far less. On the Swarm
  VMs the allocator therefore calls LogReg infeasible in Cell B, although that grid passed
  (`results/p5-05/lr-grid/`). LogReg needs profiling runs with the Phase 5 runner before #52.
- **K-Means 500 MB in Cell B is called feasible**, but the November pilots were OOM-killed there.
  One shard-sized driver fits its limit alone (1097 of 1344 MB); two per VM are untested.
- **Most Swarm configurations are rejected with the current models.** With 2300 MB per VM, the
  smallest limit it can give (1216 MB: Spark's heap floor plus 700 MB) does not fit two drivers
  per VM, so all of Cell B is rejected. Cell A accepts K-Means and LogReg f200 only. #52 needs a
  predictor trained on the Swarm runners first.
- Whether the p95 CPU limit is better than a limit equal to the cores is not settled.
- The `bootstrap_stack.sh` hook has not run on the real Swarm yet.
- There is no profile-lookup layer, and out-of-range jobs use the predictor's widened upper
  bound rather than the static fallback proposed in the first design note on #48.
