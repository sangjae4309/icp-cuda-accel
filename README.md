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
- CPU builds require CMake 3.18 or later.
- CUDA builds require an NVIDIA GPU, a compatible driver, and the CUDA Toolkit
  with `nvcc` on `PATH`. If GPU detection fails, set `CUDA_ARCHITECTURES`
  to match your GPU (e.g. `86` for an A40).

### Quick start

Run from the repository root. The default inputs are the bundled
[KITTI frames](data/README.md) `data/000001.bin` (source) and
`data/000000.bin` (target).

```sh
make cpu SEARCH=all RUN=1
make gpu SEARCH=all RUN=1
make gpu SEARCH=kd-tree RUN=1
```

Omit `RUN=1` to build only. Override `SOURCE` and `TARGET` to use another pair.

### Run the 70-update comparison

Disable early stopping on both devices to match the update count in the table.

```sh
ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 make cpu SEARCH=all RUN=1
ICP_FIXED_ITERATIONS=1 ICP_ITERATIONS=70 make gpu SEARCH=all RUN=1
```

### Optional scalability benchmark

Install the Python dependencies with `python3 -m pip install -r requirements.txt`.
Run `python3 scripts/run_scalability.py` followed by `python3 scripts/plot_scalability.py`.
The default sweep reaches one million points per cloud and can take hours on
the CPU. For another run, set `SCALABILITY_OUT` to a new directory for both commands.

## Project Structure

```text
src_cpu/    CPU reference implementation
src_gpu/    CUDA kernels and host solver
tests/      Build and run scripts and correctness tests
scripts/    Scalability benchmark and plots
data/       Six KITTI frames and format guide
assets/     CPU and CUDA comparison animation
```
