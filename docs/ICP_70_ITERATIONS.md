# ICP: fixed 70 updates

Fresh measurements on allocation 8332562, node agc10: NVIDIA A40 (SM86),
AMD EPYC 7763, CUDA 12.1.105, GCC 8.5.0 and driver 580.196.07.
CPU: one serial run on frame 1 -> 0. Each CUDA search: one run per pair
over sequence 00, 1 -> 0 through 10 -> 9 (ten pairs, eleven clouds).
Every run performs exactly 70 updates; early stopping is disabled.
There are no timing repetitions per pair or locked clocks.

![Full-call latency and GT pose accuracy](images/icp70-table.png)

| Implementation | Pairs | Total ms / pair | Core ICP 70 updates (ms) | Outside core (ms) | Translation RMSE (m) | Translation MAE (m) | Rotation RMSE (deg) | Rotation MAE (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 1256649.254 | 1238912.172 | 17737.082 | 0.199837 | 0.199837 | 0.122895 | 0.122895 |
| CUDA Brute Force | 10 | 1972.141 | 1731.873 | 240.268 | 0.142135 | 0.133943 | 0.161554 | 0.158910 |
| CUDA tiled | 10 | 1118.432 | 884.234 | 234.198 | 0.142135 | 0.133943 | 0.161554 | 0.158910 |
| CUDA voxel-grid | 10 | 915.170 | 668.214 | 246.956 | 0.142135 | 0.133943 | 0.161554 | 0.158910 |
| CUDA KD-tree | 10 | 321.567 | 59.347 | 262.220 | 0.142135 | 0.133943 | 0.161554 | 0.158910 |

Total latency is one host `CLOCK_MONOTONIC` interval around the complete
`runICP()` call. Input file loading and compilation are outside it. Workspace
allocation, original-cloud uploads, search-index construction/upload, all
updates, iteration logging and cleanup are included. CPU additionally retains
its final nearest-neighbor error evaluation; CUDA does not perform that pass.
Core ICP time sums all 70 recorded host Steps 1-5 durations, including CUDA pose upload,
statistics download, host SVD and pose composition; log writes are excluded.
Total and core times are averaged over pairs. Outside-core time is total minus
core, including setup/index building, log I/O, cleanup and CPU final evaluation.
Core time is the actual sum of 70 update durations, rather than a per-update value.

Accuracy uses the pose after update 70, with identity initialization and the
unchanged 1 m correspondence cutoff. GT is used offline only:
`T_gt = inv(Tr) @ inv(W_target) @ W_source @ Tr` in LiDAR coordinates.
For `Delta = inv(T_gt) @ T_est`, translation error is the translation norm
in meters; rotation error is the angle of the nearest proper SO(3) rotation
of `Delta.R`, in degrees. Per-pair scalar errors are aggregated as
`RMSE = sqrt(mean(error**2))` and `MAE = mean(abs(error))`.
These are GT pose errors, rather than point-to-point registration residuals.
CPU has one sample, so RMSE equals MAE. CUDA has ten samples; the CPU and
CUDA aggregate errors therefore describe different sample sets. CPU retains
double pose/statistics and CUDA uses float; this is not an equal-precision
hardware speedup experiment. Raw trace angles and rotation drift are retained
in the per-pair CSV/JSON.

## Convergence at a fixed count

The run continues after any convergence flag so all timings and poses use
exactly 70 updates. A flag can change again on a later update. The
[per-run records](results/icp70/results.json) include both the first flagged
update and the flag at update 70; a fixed count does not certify convergence.

| Implementation | First reached threshold by update 70 | Threshold met at update 70 |
| --- | ---: | ---: |
| CPU | 1/1 | 1/1 |
| CUDA Brute Force | 3/10 | 1/10 |
| CUDA tiled | 3/10 | 1/10 |
| CUDA voxel-grid | 3/10 | 1/10 |
| CUDA KD-tree | 3/10 | 1/10 |

All four CUDA searches produced identical recorded pose trajectories for
each pair, at every update 1-70. The GT evaluator also recovers known 0.1 m
and 1 degree perturbations on all ten relative GT poses. These checks do not
establish an absolute accuracy threshold. No sanitizer was run for this task.

## Recorded-time animation

[Original 70-update animation in the publication commit](https://github.com/sangjae4309/icp-cuda-accel/blob/910cd47/docs/images/cpu-gpu-70-iterations.gif)

The animation shows frame 1 -> 0 for every implementation. CPU spans the
left column; CUDA Brute Force / tiled are upper right and KD-tree / voxel-grid
are lower right, with method labels under each CUDA panel. Blue is target;
orange is transformed source. A fixed original-coordinate 3 m window is
reconstructed from recorded poses; ICP itself used the complete clouds.
CPU plays at **10x**, CUDA at **0.1x**. These deliberately different playback
speeds are printed on the GIF and must not be interpreted as a shared-clock
speed ratio. Each CUDA panel loops independently; the whole GIF also loops.
Frames sample recorded compute-time progression every 100 ms; rapid states
may be skipped. No pose interpolation is used.

## Evidence and reproduction

- [Aggregate CSV](results/icp70/run_icp_times.csv), [PDF table](images/icp70-table.pdf)
- [Iteration 1-70 latency CSV](results/icp70/iteration_latency.csv)
- [Per-pair pose errors and latency](results/icp70/per_pair_results.csv)
- [Raw results and definitions](results/icp70/results.json)
- [Provenance and hashes](results/icp70/provenance.json)
- [Measured source snapshot](results/icp70/source-snapshot.zip)
- [CPU log](results/icp70/cpu.log), [CUDA log](results/icp70/gpu.log)
- [Animation timing/state metadata](results/icp70/split-playback.json)
- [Artifact checks](results/icp70/checks.json)

The measured workspace already contained uncommitted flat-layout and float
GPU changes. The source snapshot and content hashes identify the measured
implementation; the base Git revision alone does not. The publication commit
preserves those unrelated working-tree changes rather than bundling them.
Raw KITTI clouds are not included. Input hashes and point counts are recorded.

Commands used inside the existing user allocation:

```sh
ICP_ITERATIONS=70 ICP_FIXED_ITERATIONS=1 ICP_BENCHMARK=0 ICP_DUMP=0 make cpu RUN=1
ICP_ITERATIONS=70 ICP_FIXED_ITERATIONS=1 ICP_BENCHMARK=0 GPU_REPEATS=1 \
  GPU_PAIRS_FILE=scripts/result/icp70-ten-pairs-20261129/pairs.tsv \
  BUILD_SYSTEM=direct make gpu SEARCH=all RUN=1
```

The source snapshot contains the measured runners. `ICP_FIXED_ITERATIONS=1`
disables early stopping while preserving normal iteration CSV recording.
GT and calibration hashes in provenance identify the original KITTI files.
With that local result directory and input data in place, render using:

```sh
python3 scripts/render_icp70_results.py
```
