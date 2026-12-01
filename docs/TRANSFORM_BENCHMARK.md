# Historical transform kernel benchmark

User removed `src_gpu/icp_transform_bench.cu` and the `transform-bench` Make
target on 2026-11-28. Commands and implementation descriptions below document
the earlier experiments and are no longer active instructions. Immutable
measurement records and their source snapshots are retained.

`make transform-bench` builds and runs only the Step 1 comparison. Run it on an
allocated GPU node with nvcc available; it does not acquire a Slurm allocation.
Current benchmark source uses double pose and intermediate arithmetic for both
the original baseline and experimental kernels, including automatic grids. The
float experiment below is historical; user requested restoring double afterward.

```sh
make transform-bench CUDA_ARCH=86
# Repeat the input cloud 16 times, with 200 launches per measured batch:
make transform-bench CUDA_ARCH=86 TRANSFORM_ARGS="16 200"
# Optional input override:
make transform-bench SOURCE=data/000002.bin CUDA_ARCH=86
```

The separate executable links the unchanged production
`src_gpu/icp_step1_transform.cu`. Its baseline invokes `transformPointsCUDA`.
`src_gpu/icp_transform_bench.cu` adds an experimental kernel that reads all nine
rotation and three translation doubles into scalar locals before its sample
loop. Threads process up to 1, 2, 4, 8 or 16 points each. For each setting,
blocks = ceil(N / (256 * samples)). Points within each loop iteration remain
contiguous across neighboring threads; successive iterations advance by the
total grid thread count. This changes loop/index overhead and block count as
well as pose reuse. It is not an isolated measurement of DRAM traffic.

The benchmark also includes `transformPointsGridStrideKernel`. This version
loads the same twelve pose doubles before a grid-stride loop that runs until
all points are processed. Its grid is fixed at 1, 2, 4, 8 or 16 blocks per SM,
independent of N. All configurations run automatically with the same Make target.
The `grid-stride` CSV rows use samples=0 to mean no fixed sample limit; the
blocks column identifies the grid. At least one block per SM is available,
but a fixed grid does not guarantee high occupancy or enough active points.

`soa-grid-stride` rows add separate float arrays for input x/y/z and output
x/y/z, using the same grids and pose register reuse. Each array is independently
allocated by cudaMalloc; neighboring lanes access adjacent floats. CPU AoS-to-SoA
packing, six allocations and three input uploads happen before validation and
timing. SoA output is downloaded and repacked only for bitwise validation. This
measures a prepared SoA transform, not the cost of changing layout between ICP
stages. Production Step 2 still consumes AoS, and production ICP is unchanged.

Coordinates stay float. Earlier experiments used double pose/intermediates;
the temporary user-authorized float experiment is preserved below. Host FP
contraction and device FMA contraction remain disabled. Production ICP dispatch
and numerical behavior are unchanged.

The restored executable checks every variant bitwise against CPU double
arithmetic with identity and nonidentity rigid poses. It checks point counts
1, 255, 256, 257 and N when available. Outputs are poisoned before validation to
catch missing writes. Failure aborts before timing.

After uploading input/pose and warming up each variant 20 times, CUDA events
surround a batch of repeated launches on the default stream. Reported microseconds
are event batch time divided by launch count, summarized as median/min/max over
nine rounds with rotating variant order. Allocation, upload, download, CPU
reference and validation are outside timing. Event batches may include device
idle gaps between host submissions; these are not profiler-isolated instruction
durations. Repeated launches reuse the same buffers and pose, so cache state
differs from cold streaming input or a complete ICP loop. Never interpret these
numbers as complete ICP latency.

## A40 observation, 2026-11-28

Existing interactive-gpu allocation 8254560, node agc01, NVIDIA A40 (84 SMs),
SM86, CUDA 12.1.105, GCC 8.5.0, driver 580.196.07; `-O3 -fmad=false` and
`-ffp-contract=off`. Clocks were not locked. A post-run sample reported 1740 MHz
SM / 7251 MHz memory, which does not establish clocks throughout measurement.
Input was `data/000001.bin`, 124,605 original points; the larger workload is
16 exact copies, not a different measured cloud.

Median microseconds per launch, 200 launches/batch, nine rounds:

| Variant | Points/thread | 124,605 points | 1,993,680 points |
| --- | ---: | ---: | ---: |
| Original baseline | 1 | 14.379 | 195.715 |
| Scalar pose locals | 1 | 14.566 | 195.478 |
| Scalar pose locals | 2 | 14.553 | 197.311 |
| Scalar pose locals | 4 | 18.625 | 201.266 |
| Scalar pose locals | 8 | 18.621 | 202.001 |
| Scalar pose locals | 16 | 35.170 | 202.532 |

No material improvement was observed. The compiler reports 24 registers/thread
for baseline and 46 for the experimental kernel, with zero spill loads/stores
for both. Generated SM86 SASS confirms twelve 64-bit pose loads before the
experimental loop (offsets 0x100 through 0x1b0); its back edge at 0x500 targets
0x220, so pose loads are outside the loop. Baseline also loads pose values into
registers, but has no inter-point reuse within a thread.

For the smaller workload, eight points/thread launches only 61 blocks for 84
SMs; sixteen launches 31. Lower parallelism, longer register lifetimes and loop
overhead are plausible costs. Timing alone does not establish the dominant
bottleneck or count physical DRAM reads/cache hits. Register reuse did happen,
but avoiding load instructions does not imply avoiding a DRAM transaction on
every point in the original cached kernel.

Both workloads passed the bitwise checks. A separate Compute Sanitizer memcheck
of the original-sized workload passed; sanitizer timing is excluded from this
table. No whole-ICP run or pose-convergence comparison was performed.

Raw build/timing/SASS/sanitizer evidence and source identities are preserved in
experiment `transform-register-a40-20261128` under `.agent/memory/experiments/`.
Local original logs are in `scripts/result/transform-a40-20261128/`.

## Fixed-grid follow-up, 2026-11-28

User requested enough blocks to maintain parallelism while reusing the pose.
Reran the baseline, earlier variants and new grid-stride variants in allocation
8254560 on the same A40. Precision, inputs and event-batch method are unchanged;
each number below is from the follow-up executable, including its own baseline.

| Variant | Blocks | 124,605 points (us) | 1,993,680 points (us) |
| --- | ---: | ---: | ---: |
| Baseline | ceil(N/256) | 14.336 | 195.619 |
| Grid-stride, 1 block/SM | 84 | 14.425 | 197.291 |
| Grid-stride, 2 blocks/SM | 168 | 14.436 | 196.698 |
| Grid-stride, 4 blocks/SM | 336 | 14.442 | 198.628 |
| Grid-stride, 8 blocks/SM | 672 | 14.438 | 196.304 |
| Grid-stride, 16 blocks/SM | 1,344 | 14.442 | 195.628 |

The fixed grid removes the severe small-input penalty seen with the earlier
61/31-block variants, but does not outperform baseline materially. With 336
blocks, original-sized input averages 1.45 points per launched thread; the larger
replicated input averages 23.18. For the small input, 672/1,344 blocks include
idle threads and provide no inter-point reuse. Register reuse and available
parallel work therefore depend on both N and grid size.

New grid-stride kernel: 46 registers/thread, zero stack/spills. SM86 SASS places
pose loads before its loop, whose back edge is 0x470 -> 0x1f0. Every variant
passed the CPU/baseline bitwise checks for both poses and tested sizes; separate
memcheck reported zero errors. No profiler evidence identifies the limiting
resource; no measured DRAM/cache-hit or achieved-occupancy claim is made.

Canonical follow-up evidence: experiment `transform-gridstride-a40-20261128`.
Local logs: `scripts/result/transform-gridstride-a40-20261128/`. Original
experiment evidence is retained separately. Clocks remain unlocked.

## SoA plus register reuse, 2026-11-28

Same allocation/device/toolchain and measurement method, with all earlier
variants rerun alongside the new `transformPointsSoaKernel`:

| Variant | Blocks | 124,605 points (us) | 1,993,680 points (us) |
| --- | ---: | ---: | ---: |
| Baseline | ceil(N/256) | 14.394 | 195.589 |
| SoA grid-stride | 84 | 14.386 | 197.193 |
| SoA grid-stride | 168 | 14.392 | 196.586 |
| SoA grid-stride | 336 | 14.542 | 198.315 |
| SoA grid-stride | 672 | 14.548 | 195.911 |
| SoA grid-stride | 1,344 | 14.549 | 195.618 |

No material improvement over baseline was observed. At 672 blocks on the larger
input, AoS grid-stride was 196.254 us and SoA was 195.911 us; that small difference
does not establish a general advantage. The SoA kernel uses 48 registers/thread,
with zero stack/spills. SASS confirms twelve pose loads before the loop (0xd0
through 0x180, back edge 0x4f0 -> 0x1f0). Float coordinates, double arithmetic
and contraction flags remain unchanged. Both workload sizes passed bitwise
CPU/baseline/all-variant checks with two poses and boundary sizes; memcheck of
the original-sized workload reported zero errors. Instrumented timing excluded.

Raw logs and source/input/binary identities are preserved in experiment
`transform-soa-a40-20261128`; local originals are under
`scripts/result/transform-soa-a40-20261128/`. Clocks were not locked. Hardware
cache/DRAM/occupancy counters remain unavailable: the preceding Nsight Compute
attempt failed with ERR_NVGPUCTRPERM (experiment
`transform-profile-a40-20261128`). No additional counter attempt was made.

## Occupancy API automatic grid, 2026-11-28

The same Make target now also runs `auto-grid-stride` and
`auto-soa-grid-stride`. Before validation/timing, each kernel is passed to
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` with 256 threads/block and zero
dynamic shared memory. Grid size is the returned blocks/SM times the queried
device SM count. There is no fixed SM count or blocks/SM for these variants.
This is a resource-based theoretical capacity, not measured occupancy or a
guarantee of simultaneous residency or best performance.

On this A40 the API returned five blocks/SM for both kernels: 420 blocks total.
Rerun medians, same precision, input, 200-launch batches and nine rounds:

| Variant | 124,605 points (us) | 1,993,680 points (us) |
| --- | ---: | ---: |
| Baseline | 14.359 | 195.607 |
| Auto AoS register reuse | 16.451 | 198.168 |
| Auto SoA register reuse | 16.554 | 198.272 |

No improvement was observed. At this grid size each launched thread handles up
to two points for the original input and up to 19 for the replicated input.
Both workloads passed the existing bitwise CPU/baseline/all-variant checks at
two poses and boundary counts. This change adds host occupancy queries and
launch configurations; device kernel bodies and arithmetic are unchanged from
the SoA experiment. No new sanitizer or counter run was performed.

Canonical evidence: experiment `transform-auto-a40-20261128`. Local logs:
`scripts/result/transform-auto-a40-20261128/`. Clocks remain unlocked, and this
benchmark still excludes layout conversion and full-ICP integration.

## Float pose and arithmetic, 2026-11-28

User explicitly authorized removing double from the compared transform paths.
For that experiment, kernels used a 48-byte FloatPose and float intermediates;
host converts/uploads pose before timing. The original double production kernel
is retained as `double-baseline`; `float-baseline` adds one thread per point at
float precision. Existing experimental labels gain the `float-` prefix. No
double arithmetic or double/float conversion remains in those device kernels.
FMA contraction is still disabled, so this experiment does not also change FMA
policy. CPU diagnostics may use double outside timed intervals.

Same A40 allocation, input sizes, event-batch method and unlocked clocks:

| Variant | 124,605 points (us) | 1,993,680 points (us) |
| --- | ---: | ---: |
| Original double baseline | 14.420 | 195.633 |
| Float baseline | 2.969 | 86.688 |
| Float auto AoS register reuse | 3.090 | 91.428 |
| Float auto SoA register reuse | 2.951 | 96.437 |
| Float SoA, 336 blocks | 2.853 | 100.266 |

Float baseline is about 4.86x/2.26x faster than double baseline for the two
workloads. This supports a significant cost for the double-precision path,
including arithmetic, conversions, pose traffic and register requirements; it
does not isolate one FP64 pipeline counter. SoA/register reuse still has no
consistent advantage over the float baseline.

The occupancy API now returns six blocks/SM for both float grid-stride kernels,
or 504 blocks. Compiler reports 26 registers for float baseline, 30 for both
float grid-stride kernels, 32 for fixed-sample float, zero spills throughout.
SASS is preserved to verify float instructions and absence of double operations
in experimental device kernels.

Both workloads passed bitwise comparisons to the corresponding CPU float or
double reference at the existing two poses and boundary counts. For the tested
nonidentity pose, all float variants have maximum coordinate difference
7.62939453125e-6 m and RMS coordinate difference 4.98255497351e-7 m relative to
double-path output. These are observations, not changed accuracy tolerances or
full-ICP accuracy validation. Memcheck reported zero errors; its times excluded.

Canonical evidence: experiment `transform-float-a40-20261128`. Local logs:
`scripts/result/transform-float-a40-20261128/`. Production pose, statistics and
transform precision remain unchanged. User subsequently requested restoring the double benchmark. The source was
restored byte-for-byte from the automatic-grid double experiment; float variants
and precision-error diagnostics were removed. The next Make invocation rebuilds
the double comparison. No compilation or GPU run was performed for the restore.
