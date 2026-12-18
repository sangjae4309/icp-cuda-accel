# CUDA-accelerated ICP

Align two LiDAR point clouds using point-to-point ICP, then accelerate the same
five-stage algorithm with native CUDA. The CPU implementation provides the
reference for evaluating CUDA correctness and performance.

![Four CPU and four CUDA correspondence searches on KITTI](assets/cpu-gpu-search-comparison.gif)

The animation shows 70 pose updates at 0.1× speed. Each panel loops independently.

## Performance

Each row shows one run of 70 updates on KITTI sequence 00, frame 1 → 0
(124,605 source points and 124,668 target points).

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

The CPU (AMD EPYC 7763) used double precision for poses and statistics.
The GPU (NVIDIA A40) used single precision. Clock speeds were uncontrolled.
Part of the CPU tiled run overlapped another workload.

## Build and Run

### Requirements

- Linux, Bash, Make, and a C++17 compiler. Eigen 3.4.0 is bundled.
- CPU and CUDA builds use CMake 3.18 or later when available and compile
  directly otherwise. Set `BUILD_SYSTEM=direct` to force direct compilation.
- CUDA builds require an NVIDIA GPU, a compatible driver, and the CUDA Toolkit
  with `nvcc` on `PATH`. If GPU detection fails, set `CUDA_ARCHITECTURES`
  to match your GPU (e.g. `86` for an A40).

### Quick start

#### All at once

**Run one of the scripts below from the repository root.** Each script
builds once, runs all four searches, and prints the results in your terminal.
No separate `make` step is needed.

```sh
./run_cpu_all.sh    # CPU
./run_gpu_all.sh    # GPU
```

By default, both scripts align two bundled [KITTI frames](data/README.md).
The source is `data/000001.bin` and the target is `data/000000.bin`.

- `ICP_ITERATIONS` sets the maximum number of pose updates per search.
- `ICP_FIXED_ITERATIONS=1` disables early stopping at convergence so each
  successful search completes the configured number of updates.

### Build and run separately

Omit `RUN=1` to compile only.

```sh
make cpu
make gpu
```

Run any of the eight search cases below without rebuilding. Each command
runs 70 fixed updates on the same KITTI pair.

```sh
# CPU (four cases)
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-cpu/icp_run data/000001.bin data/000000.bin brute-force
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-cpu/icp_run data/000001.bin data/000000.bin tiled
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-cpu/icp_run data/000001.bin data/000000.bin voxel-grid
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-cpu/icp_run data/000001.bin data/000000.bin kd-tree

# CUDA (four cases)
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-gpu/icp_run data/000001.bin data/000000.bin cuda-naive
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-gpu/icp_run data/000001.bin data/000000.bin cuda-tiled
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-gpu/icp_run data/000001.bin data/000000.bin cuda-voxel-grid
env ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 \
    ./build-gpu/icp_run data/000001.bin data/000000.bin cuda-kd-tree
```

## Project Structure

```text
src_cpu/    CPU reference implementation
src_gpu/    CUDA kernels and host solver
tests/      Build and run scripts and correctness tests
scripts/    Shared CPU and CUDA run helpers
data/       Six KITTI frames and format guide
assets/     CPU and CUDA comparison animation
```
