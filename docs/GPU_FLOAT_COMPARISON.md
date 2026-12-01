# GPU ICP float precision comparison

These measurements predate the subsequent user-requested removal of GPU SSE
and final RMSE/inlier evaluation. They validate the recorded snapshots, not the
later cleanup. The current GPU executable reports iterations, convergence and
pose without a final RMSE/inlier pass.

On 2026-11-28 the user explicitly requested float throughout `src_gpu`,
including pose, statistics accumulation, host SVD and pose updates. The CPU
reference remains unchanged. CUDA contraction remains disabled (`-fmad=false`),
as does host contraction (`-ffp-contract=off`). Nominal cutoff, convergence and
rank thresholds are unchanged, represented as float. Constant pose storage and
the existing two-pass centered covariance algorithm remain in place.

The converted path uses float `Pose`, `IcpStatistics`, block partials,
Eigen Matrix3f/Vector3f SVD, composition/convergence, RMSE and timing fields.
Integer timestamp differences are computed before float conversion to avoid
subtracting rounded float absolute timestamps. Voxel coordinate division/floor
also uses float; its upper int saturation guard handles float(INT_MAX) rounding
to 2^31. The old double and new float source snapshots and binaries were
preserved outside the build directory before subsequent builds.

## Fixed 20-update comparison

Existing interactive-gpu allocation 8254560, node agc01, NVIDIA A40 SM86,
CUDA 12.1.105, GCC 8.5.0, driver 580.196.07. Input was the full original
`data/000001.bin` into `data/000000.bin`: 124,605 / 124,668 points, identity
initial pose, 1 m cutoff. Each precision was built/run through the existing
direct GPU runner in the same allocation:

```sh
module load cuda/12.1.1
ICP_BENCHMARK=1 ICP_ITERATIONS=20 BUILD_SYSTEM=direct \
    CUDA_ARCHITECTURES=86 make gpu SEARCH=all RUN=1
```

One run per precision/search, sequentially. Clocks were not locked; no repeat
distribution or architectural speedup claim. Timing is one host interval around
all 20 Steps 1-5 updates, including pose uploads, statistics downloads and host
SVD, excluding setup, final evaluation and logging. Float normal mode below has
a different timing scope and is not compared to this table.

| Precision | Naive loop (ms) | Tiled loop (ms) | Inliers | Final RMSE (m) |
| --- | ---: | ---: | ---: | ---: |
| Double pose/statistics/SVD | 500.815 | 251.716 | 123,329 | 0.142262415058 |
| Float throughout GPU target | 500.061 | 250.658 | 123,329 | 0.142262756824 |

All four runs returned ICP_OK, completed exactly 20 updates, and did not
converge within 20. Float naive/tiled outputs match at printed precision.
Relative to double, float translation differs by 3.2308717535e-6 m in norm;
the largest rotation-matrix entry difference is 1.396674e-6, and RMSE differs
by 3.41766e-7 m. This is not ground-truth pose validation or proof of bitwise
intermediate agreement. Loop times are effectively unchanged at this evidence
level. Nearest-neighbor arithmetic is unchanged and exhaustive search still
performs N*M distance evaluations per iteration; no counter profile attributes
the exact stage bottleneck.

## Execution checks

A second float run used normal diagnostics, tiled search and a maximum of 100
updates (`ICP_ITERATIONS=100 ICP_BENCHMARK=0`, same build runner). It converged
after 73 updates, with 123,338 inliers and final RMSE 0.141580879688 m.
The 1225.358 ms complete-call time includes setup/logging/final evaluation and
must not be compared directly with the fixed-loop times above.

`make kdtree-gpu-test CUDA_ARCH=86` passed all seven existing cases: synthetic
grid/ties, repeated points, single point, partial block, full KITTI, moved KITTI
and self-match. Every case had zero index/distance mismatches against both naive
GPU and host KD-tree search. This checks Step 2, not independent float statistics
accuracy. Ten generated device kernel bodies contain no DADD/DMUL/DFMA
instructions. No sanitizer, CPU run, voxel-grid end-to-end run, other dataset,
GT pose comparison or repeated timing campaign was performed.

Local raw evidence: `scripts/result/icp-float-a40-20261128/`, including comparison
JSON, both precision source/input/binary identities, exact source snapshots,
logs, selected iteration CSVs and float SASS. Immutable experiment IDs are
`icp-double-a40-20261128` and `icp-float-a40-20261128`.
