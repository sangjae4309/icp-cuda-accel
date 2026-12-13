# CUDA-accelerated ICP

Align two LiDAR point clouds using point-to-point ICP, then accelerate the same
five-stage algorithm with native CUDA. The CPU implementation provides the
reference for evaluating CUDA correctness and performance.

![Four CPU and four CUDA correspondence searches on KITTI](docs/images/cpu-gpu-search-comparison.gif)

## Fixed 70-update performance comparison

All eight searches use KITTI sequence 00, frame 1 → 0 (124,605 source points
and 124,668 target points), with exactly 70 pose updates. The GIF shows the
recorded updates at **0.1× speed** on both devices. Each panel can loop
independently.

| Method | Total runICP (ms) | Steps 1–5 (ms) | Outside Steps 1–5 (ms) | Translation error (m) | Rotation error (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU brute force | 1,256,649.254 | 1,238,912.172 | 17,737.082 | 0.199837 | 0.122895 |
| CPU tiled | 593,985.897 | 585,772.708 | 8,213.189 | 0.199837 | 0.122895 |
| CPU voxel-grid | 43,106.349 | 42,490.775 | 615.574 | 0.199837 | 0.122895 |
| CPU KD-tree | 4,204.068 | 4,111.606 | 92.462 | 0.199837 | 0.122895 |
| CUDA brute force | 2,062.204 | 1,743.428 | 318.775 | 0.199820 | 0.122897 |
| CUDA tiled | 1,103.217 | 888.803 | 214.414 | 0.199820 | 0.122897 |
| CUDA voxel-grid | 891.905 | 665.042 | 226.863 | 0.199820 | 0.122897 |
| CUDA KD-tree | 360.738 | 69.604 | 291.135 | 0.199820 | 0.122897 |

Steps 1–5 sum the 70 recorded update times. Total time also includes setup,
logging, cleanup, and the CPU's final correspondence and RMSE evaluation.
Pose errors are measured against KITTI ground truth after update 70.

Each row is one run. CPU measurements used an AMD EPYC 7763 with double
precision for pose and statistics. CUDA measurements used an NVIDIA A40 with
float precision. CPU brute force and CUDA were recorded in allocation
8332562. The other CPU searches were recorded in allocation 9781078, with
part of the tiled run overlapping a core-pinned batch. Clock frequencies
were uncontrolled. See the [fixed-update report](docs/ICP_70_ITERATIONS.md)
and [archived per-pair results](docs/results/icp70/per_pair_results.csv).

## Build and run

```sh
make cpu RUN=1                         # CPU vanilla, brute-force search
make gpu SEARCH=brute-force RUN=1      # CUDA naive brute force
make gpu SEARCH=tiled RUN=1            # CUDA shared-memory tiled search
make gpu SEARCH=all RUN=1              # Run all four CUDA searches
make gpu SEARCH=voxel-grid RUN=1       # CUDA voxel-grid correspondence search
```

Omit `RUN=1` to compile only. `make cuda` is an alias for `make gpu`.
The two GPU searches are explicit executable commands in `tests/run_gpu.sh`;
CPU uses `tests/run_cpu.sh`. No Python build wrapper is used.

Run the shell scripts directly to compile and execute:

```sh
bash tests/run_cpu.sh
bash tests/run_gpu.sh                  # Runs both CUDA searches by default
SEARCH=tiled bash tests/run_gpu.sh
```

The scripts compile and run directly on the current local machine. They do not
request a scheduler allocation or impose a runtime limit.

```sh
make gpu SEARCH=all RUN=1 SOURCE=data/000002.bin TARGET=data/000001.bin
```

Each invocation saves build and execution output to a uniquely named log under
`scripts/result/`. Earlier result folders were also moved there; paths recorded
inside historical evidence refer to their original locations.

A C++17 compiler is required. Eigen 3.4.0 headers are bundled in
[`third_party/eigen/`](third_party/eigen/README.md), including their licenses.
They are included in GitHub Download ZIP as well as Git clones; no separate
Eigen installation or download is needed. CPU builds require CMake >=3.18.
GPU builds use CMake >=3.18 when available, or compile directly with `nvcc`
when CMake is absent. Set `BUILD_SYSTEM=direct` to force the direct GPU build.
GPU builds additionally require an NVIDIA GPU, driver and compatible CUDA
toolkit. `nvcc` is found on PATH; set `CUDACXX` if needed. No cluster-specific
paths are embedded in the scripts. CPU/GPU CMake builds and direct GPU builds
use the bundled Eigen headers by default. Direct GPU builds optionally accept
`EIGEN3_INCLUDE_DIR` to use another directory containing `Eigen/Core`.

For a server without CMake (P100, architecture 60):

```sh
CUDACXX=/usr/local/cuda/bin/nvcc CUDA_ARCHITECTURES=60 \
    BUILD_SYSTEM=direct make gpu SEARCH=all RUN=1
```

The GPU architecture is detected from the first GPU reported by `nvidia-smi`;
set `CUDA_ARCHITECTURES` to override it (for example, `86`).

Defaults are source `data/000001.bin`, target `data/000000.bin`. Both executables
read KITTI float32 XYZI through `load_kitti()`; ICP uses XYZ. See
[data format](data/README.md). Both implementations support vanilla ICP only.

CPU defaults to 20 iterations; CUDA defaults to 100.
For a matched vanilla comparison, override the iteration cap for either executable:

```sh
ICP_BENCHMARK=1 ICP_ITERATIONS=20 make cpu RUN=1
ICP_BENCHMARK=1 ICP_ITERATIONS=20 make gpu SEARCH=all RUN=1
```

Benchmark mode forces exactly 20 iterations and disables iteration logging,
point dumps and per-iteration timers. A single host monotonic-clock interval
covers the entire loop, including CUDA host SVD and pose update. Ordinary runs
retain early stopping and iteration logging.

Release CPU/CUDA builds and a matched 20-iteration comparison passed execution
on an NVIDIA L40S. Historical full-cloud vanilla converged at 69 iterations.

## Project layout

```text
src_cpu/             CPU point-to-point reference, types, I/O and pose operations
src_gpu/             CUDA kernels, host solver, types, I/O and device allocation
scripts/             Saved-pose 3D visualization
tests/               CPU/GPU compile and run shell scripts
docs/images/         Published GIF animations
data/               Six bundled binary frames and format guide
```

Each implementation owns its header and build files. The root CMake build selects
CPU by default or CUDA with `-DICP_ENABLE_CUDA=ON`. Build and run scripts are
in `tests/`.

Earlier implementations remain available in Git history at
[`d46bb94`](https://github.com/sangjae4309/icp-cuda-accel/tree/d46bb9486a361bebdfdb6ab7ad84d9a561bf9b1b).

## Contributing

See [CONTRIBUTE.md](CONTRIBUTE.md).

## Iteration logs and optional point dumps

Vanilla always prints each completed iteration's time and writes an
`iterations.csv` into a new run directory under `scripts/result/`.
The console prints `iteration_results=...` with the exact directory.
Each CSV row also records the updated pose and convergence flag.

- CPU: `time_ms` measures steps 1–5 using `CLOCK_MONOTONIC`.
- GPU: current `time_ms` measures complete steps 1–5 using `CLOCK_MONOTONIC`,
  including pose upload, GPU work/download and host SVD/update. Earlier GPU
  artifacts used CUDA events around steps 1–3 only; their CSVs have a different
  scope. `run_icp_time_ms` always measures the entire function call in main.
- In ordinary runs, setup, final evaluation and writes are outside per-iteration
  timing but inside complete-call time. Benchmark mode disables all per-iteration
  recording and times the whole loop once, including host Step 4–5 for CUDA.
  Initial allocation/upload, final evaluation and cleanup are outside that loop.
- Filesystem errors are reported as `ICP_IO_ERROR`; timing rows describe
  completed updates, not partially failed iterations.

CPU point snapshots are enabled only with `dump`:

```sh
make cpu RUN=1                         # Times and poses only
make cpu dump RUN=1                    # Times, poses and local point CSVs
make dump                             # Same as CPU vanilla + dump + run
ICP_DUMP=1 bash tests/run_cpu.sh        # Shell equivalent
make gpu SEARCH=all RUN=1              # Host Steps 1-5 times, no point dumps
```

```text
scripts/result/cpu-<unique-id>/
    iterations.csv       # iteration, time_ms, converged, R, t
    target.csv           # fixed local target points (dump only)
    source_0000.csv      # local source at initial pose (dump only)
    source_0001.csv      # same source points after iteration 1
    source_0002.csv      # same source points after iteration 2
    ...
```

The CPU dump window is X [8,11], Y [-8.5,-5.5], Z [-2,1] meters, matching the
previous 3 m close-up bounds. It selects all points inside this window in each
original cloud. Source selection remains fixed across iterations, even if a
transformed point leaves the window. This includes all local points, not the
older figure's sample conditioned on its final pose. Coordinates are written as
`point_index,x,y,z`, preserving original point indices. A snapshot uses the
updated pose after step 5, not the pre-update step-1 coordinates. Point dumps
are CPU vanilla only; GPU does not download or dump per-point coordinates even
when `dump` is supplied.

CPU/GPU timing paths were built and executed in the
20-iteration comparison. CPU coordinate dumping
was disabled for that comparison and remains untested at runtime.


## CUDA search selection

Search selection is at runtime, without `#ifdef` implementation branches:
`make SEARCH=...` -> shell executable argument -> parseSearch -> Step 2 switch.

| SEARCH | Executable argument | State |
| --- | --- | --- |
| brute-force | cuda-naive | implemented |
| tiled | cuda-tiled | implemented |
| kd-tree | cuda-kd-tree | implemented |
| voxel-grid | cuda-voxel-grid | implemented |

`SEARCH=all` runs brute-force, tiled, KD-tree and voxel-grid searches.
`GPU_REPEATS=3` repeats each search three times after one build. Voxel-grid
builds a target hash grid once per registration and searches the
27 cells around each transformed source point. Cell width is just above the
configured maximum correspondence distance. If no candidate is within that
cutoff, it scans the target cloud to preserve the exact nearest distance for the
rejected point.
To run the CUDA KD-tree alone, use

```sh
make gpu SEARCH=kd-tree RUN=1
```

The voxel-grid and brute-force searches preserve the smallest-target-index tie
rule. This CUDA
search is part of vanilla ICP; the former CPU feature implementation was removed.
