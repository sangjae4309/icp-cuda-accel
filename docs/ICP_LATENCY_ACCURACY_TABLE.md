# ICP latency and GT-relative pose accuracy table

User requested one table instead of the latency graph, with CPU using one
historical frame pair and CUDA averaging ten adjacent pairs. The output order
is CPU, CUDA Brute Force, CUDA tiled, CUDA voxel-grid, CUDA KD-tree.

## Workload and timing

Fresh GPU execution: existing job 8332562, agc10, NVIDIA A40 SM86, AMD EPYC 7763
host, CUDA 12.1.105, GCC 8.5.0, driver 580.196.07. All four searches ran on each
KITTI sequence00 pair 1->0, 2->1, ..., 10->9: ten independent registrations per
search, 40 total. Original clouds are used without sampling; source counts range
from 121,018 to 124,605. Initial pose is identity, cutoff1m, maximum20 updates,
normal iteration logging enabled. All40 calls return ICP_OK, perform20 updates
without convergence, and have identical pose trajectories across searches for
each pair. No new CPU registration was run. CPU uses historical pair1->0,
job7514083/agd06/EPYC9534, with verified original input and CSV identity.

Total latency is the arithmetic mean complete runICP call wall time per pair,
not kernel time or total batch time. Initialization, allocation, uploads, search
index preparation, iteration output and cleanup are included; file loading in
main and offline GT evaluation are excluded. Iteration latency is the average
recorded host Steps1-5 duration across200 GPU updates (or20 CPU updates), with
log writes outside that interval. CPU is double pose/statistics and includes
final error evaluation; GPU is float and has no final error-evaluation pass.
Clocks were not locked. Different sample sets/precision and historical CPU mean
these are artifact-level results, not an isolated equal-work hardware speedup.

| Implementation | Pairs | Total ms/pair | Iteration ms/update | Translation RMSE m | Translation MAE m | Rotation RMSE deg | Rotation MAE deg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 315393.125 | 15017.942 | 0.240849 | 0.240849 | 0.124438 | 0.124438 |
| CUDA Brute Force | 10 | 712.675 | 24.699 | 0.226841 | 0.220107 | 0.165608 | 0.163585 |
| CUDA tiled | 10 | 470.790 | 12.524 | 0.226841 | 0.220107 | 0.165608 | 0.163585 |
| CUDA voxel-grid | 10 | 408.531 | 9.768 | 0.226841 | 0.220107 | 0.165608 | 0.163585 |
| CUDA KD-tree | 10 | 258.739 | 1.004 | 0.226841 | 0.220107 | 0.165608 | 0.163585 |

## Accuracy definitions

This table uses pose ground truth, not nearest-neighbor point-cloud RMSE.
For each source i and target j, camera-world poses W and LiDAR-to-camera Tr
are converted to the same LiDAR source-to-target convention as the ICP output:

```text
T_gt = inverse(Tr) * inverse(W_j) * W_i * Tr
Delta = inverse(T_gt) * T_est
e_translation = norm(Delta.translation)             [m]
e_rotation = angle(nearest_SO3(Delta.rotation))      [degrees]
RMSE = sqrt(mean(e_pair ** 2))
MAE = mean(abs(e_pair))
```

Translation and rotation are aggregated separately, never mixed into a single
unit. CPU N=1 makes its RMSE equal MAE; CUDA N=10 uses all ten per-pair errors,
not the average of separately computed point-cloud RMSEs. These unaligned
relative-pose errors use no GT initialization, trajectory alignment or tuning.

Rotation angle uses the nearest proper rotation (polar/SVD projection) because
stored KITTI matrices and accumulated float poses are not perfectly orthogonal.
The raw estimate is unchanged; its orthogonality residual and raw trace angle
are retained in per_pair_results.csv/results.json. This differs from the older
raw trace-angle report: the same CPU pose is0.124438deg after projection versus
0.125557deg raw. Current float pair1->0 is0.124439deg projected versus0.087409deg
raw; using raw trace would wrongly interpret small scale/orthogonality drift as
a rotation accuracy change. A known0.1m/1degree perturbation was recovered and
the historical CPU translation/raw-angle values were independently reproduced.

CPU evaluates only pair1->0 while CUDA aggregates ten different pairs; aggregate
accuracy values are not a matched precision comparison. On the matched pair,
translation error is0.240848924m for CPU and0.240851614m for every CUDA search.

## Files and reproduction

Local artifacts: `scripts/result/run-icp-table-20261129/`.

- run_icp_times.png / .pdf: the large presentation table, not a graph.
- run_icp_times.csv: aggregate values and actual update counts.
- iteration_latency.csv: separate mean latency for iteration1 through20,
  CUDA means over10 pairs and CPU values from its single recorded pair.
- per_pair_results.csv: all41 CPU/CUDA pair outcomes, latency and pose errors.
- results.json: exact estimated/GT transforms, individual iteration times,
  aggregation definitions and comparison limits.
- gpu.log, pairs.tsv, provenance.json, frame_counts.csv, checks.json, source/:
  actual execution log, exact inputs/build identities and checks.
- forty GPU iteration CSVs plus cpu-iterations.csv: retained full pose records.

In the existing allocated GPU job, build once then run the listed pairs:

```sh
module load cuda/12.1.1
ICP_ITERATIONS=20 ICP_BENCHMARK=0 GPU_REPEATS=1 BUILD_SYSTEM=direct \
    GPU_PAIRS_FILE="$PWD/scripts/result/run-icp-table-20261129/pairs.tsv" \
    make gpu SEARCH=all RUN=1
python3 scripts/tabulate_icp_accuracy.py
```

GPU_PAIRS_FILE is an optional tab-separated source/target list; the ordinary
SOURCE/TARGET interface is unchanged. GT evaluation and table rendering are
separate from subprocess execution and timed runICP work. No CPU rerun,
sanitizer, fixed-clock/repeated-noise campaign or extra datasets were run.
Canonical immutable evidence: experiment icp-ten-pairs-a40-20261129.
