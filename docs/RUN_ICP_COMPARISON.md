# Complete runICP timing and recorded-time animations

GPU measurements collected on 2026-11-28 in the user's existing interactive-gpu
allocation 8277361, node agd07: NVIDIA L40S SM89, AMD EPYC 9534 host,
CUDA 12.1.105, GCC 8.5.0, driver 580.196.07. CPU results reuse the verified
historical artifact from allocation 7514083 / agd06 (AMD EPYC 9534), without
another CPU registration run. Both use the original KITTI frame 1 into frame 0,
124,605 source and 124,668 target points, identity initialization, 1 m cutoff,
and 20 updates. Input file and historical CPU CSV hashes were checked.

## Timing boundary

The primary measurement is CLOCK_MONOTONIC immediately before and after the
`runICP()` call in `src_gpu/main.cpp`, reported as `run_icp_time_ms`. Input file
loading and result printing in main are excluded. Everything inside runICP is
included: initialization, allocation, original-cloud upload, any search-index
build/upload, all Steps 1-5, iteration output/CSV writes, and cleanup. Each
repetition is a separate executable process; lazy CUDA initialization occurring
inside runICP is included. This is not extracted kernel time or the existing
`ICP_BENCHMARK=1` iteration-loop metric.

GPU iteration CSV timing now uses host CLOCK_MONOTONIC around complete Steps
1-5, including pose upload, kernels, synchronous statistics download, host SVD
and pose update. Log writes are outside that interval, as in the historical
CPU CSV. Old GPU CSV files used CUDA events excluding host SVD/update; they
were not used for these animations.

## Complete-call measurements

GPU values are medians of three normal-mode executions per search; CPU is one
historical execution. All 12 GPU runs returned ICP_OK and completed 20 updates
without convergence. All recorded GPU pose trajectories match naive exactly
when parsed from full-precision iteration CSVs, across all four searches and
three repetitions. This is not an independent proof of full algorithm accuracy.

| Implementation | Complete runICP (ms) | Min-max (ms) | Recorded iteration sum (ms) |
| --- | ---: | ---: | ---: |
| CPU serial, historical | 315,393.125 | one run | 300,358.843 |
| CUDA naive | 419.444 | 413.610-458.473 | 252.339 |
| CUDA tiled | 297.225 | 296.920-317.832 | 126.260 |
| CUDA KD-tree | 198.789 | 195.038-202.235 | 8.988 |
| CUDA voxel-grid | 308.404 | 304.065-335.671 | 128.829 |

Iteration sums use the representative run selected by median complete-call
time, not independent medians. A large difference between complete call and
iteration sum includes setup, log I/O and cleanup; no profile attributes it
solely to CUDA initialization. Clocks were not locked.

CPU uses historical double pose/statistics and still includes its final error
evaluation. The current GPU implementation uses float throughout and has no
final error-evaluation pass, at the user's earlier request. Thus the table is
an artifact-level complete-call comparison, not an isolated hardware speedup
or equal-precision campaign. Existing loop-only tables remain historical and
were not overwritten or relabeled.

## Animations

Generated files are in `scripts/result/run-icp-comparison-20261128/`:

- `cpu-gpu-shared-clock.gif`: CPU and all four GPU searches share one clock.
  The roughly 300-second CPU iteration sequence is uniformly sped up to about
  24 seconds. GPUs finish almost immediately on that same scale.
- `gpu-shared-clock.gif`: the four GPU searches share another uniform clock,
  slowed down to show their roughly 252 ms maximum sequence over 14 seconds.
  This reveals KD-tree versus tiled/voxel/naive progress.
- `run_icp_times.png`: complete-call timing chart, logarithmic axis.
- `run_icp_times.csv`: numeric complete-call values, range, selected iteration
  sums and artifact paths.
- `comparison.json`: every repetition and selected animation inputs.
- `animation.json`: exact playback clock scale, frame durations/state schedule,
  input/CSV hashes, precision, camera, selection and limitations.

Frames use recorded cumulative iteration durations; each GIF applies the same
scale to every panel. Poses change only after the corresponding measured
iteration completes. There is no pose interpolation or registration rerun.
Playback is sampled at 20 ms intervals; identical states are merged into longer
GIF holds. Decorative initial/final holds are one second each and are excluded
from the underlying measured timeline. The GPU-only version resolves every
recorded iteration for every search; the much faster GPU states necessarily
skip frames on the shared CPU-scale clock.

The fixed original-coordinate window is X=[8,11], Y=[-8.5,-5.5], Z=[-2,1] m:
1,494 source and 1,259 target points, identical original point indices for all
methods/frames. Coordinates are reconstructed from original binary clouds and
recorded poses, using each target's arithmetic precision. The camera is fixed
at elevation 23 / azimuth -65; point selections never change across poses.

Animation time is recorded iteration compute time, not the complete-call time
in the table. Setup/logging/cleanup cannot be assigned precisely to individual
poses from the available CPU recording and are not fabricated in the GIF.

## Reproduction and retained evidence

Inside an allocated GPU node:

```sh
module load cuda/12.1.1
ICP_ITERATIONS=20 ICP_BENCHMARK=0 GPU_REPEATS=3 BUILD_SYSTEM=direct \
    make gpu SEARCH=all RUN=1
```

`SEARCH=all` now runs all four implemented searches; GPU_REPEATS defaults to one.
The captured run log is `gpu.log` in the named artifact directory. The separate
summary and render scripts use explicit editable input/output paths:

```sh
python3 scripts/summarize_run_icp.py
python3 scripts/compare_iteration_times.py
```

Historical CPU source: `scripts/result/cpu-gpu-comparison/comparison.json`,
`provenance.json`, `cpu.log`, and `scripts/result/cpu-g5dVQq/iterations.csv`.
Current exact first-party source/runner snapshots, binary/input identities,
toolchain log and all 12 copied iteration CSVs are retained in the new artifact
directory. Canonical immutable record: `run-icp-all-l40s-20261128`.

Checks: real GPU build and all 12 executions; matching GPU trajectories;
historical CPU/input identity; shell/Python syntax; GIF decoded durations,
monotonic pose progress, final iteration and recorded clock schedules;
manual inspection of previews. No CPU rerun, sanitizer, GT comparison, fixed
clock experiment or cross-stage array dump was performed.

## Separate-speed presentation variant, 2026-11-29

User requested a text-minimal CPU-versus-CUDA layout. The derived
`cpu-gpu-split-playback.gif` places CPU on the left and CUDA naive/tiled above
KD-tree/voxel-grid on the right. Only CPU10x / CUDA0.1x playback labels remain.
CPU advances once per outer GIF loop; every CUDA panel repeats independently
while CPU advances or holds its final pose. This is deliberately not a shared
clock and must not be used to read off a measured speed ratio. No ICP rerun,
interpolation or measurement changes. Original shared-clock artifacts remain.
Exact schedules/checks: split-playback.json in the same artifact directory.
Renderer: scripts/compare_iteration_playback.py. The four new presentation files
were copied and hash-verified under ~/gdrive/icp-cuda-accel/
run-icp-comparison-20261128/.
