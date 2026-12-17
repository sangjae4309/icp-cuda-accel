#include "icp.h"
#include "icp_utils.h"
#include "icp_log.h"
#include <time.h>
#include <vector>
#include "icp_kdtree.h"

IcpStatus runICP(const PointCloud* source, const PointCloud* target,
    const IcpOptions* icp_opt, IcpResult* result)
{
    CudaIcpBuffers buffers{};
    const IcpStatus status = runICP(source, target, icp_opt, result, buffers);
    freeIcpBuffers(&buffers);
    return status;
}

static double nowMs()
{
    timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1000.0 + time.tv_nsec / 1e6;
}

IcpStatus runICP(const PointCloud* source, const PointCloud* target,
    const IcpOptions* icp_opt, IcpResult* result, CudaIcpBuffers& buffers)
{
    *result = {};
    const double start = nowMs();
    if (!buffers.source_d && cudaFree(nullptr) != cudaSuccess) {
        result->status = ICP_CUDA_ERROR;
        return result->status;
    }
    const double initialized = nowMs();
    IcpStatus s = allocateIcpBuffers(&buffers, source->count, target->count);
    const double allocated = nowMs();
    if (s == ICP_OK) {
        s = uploadPointClouds(&buffers, source->points_h, target->points_h);
    }
    if (s == ICP_OK && cudaStreamSynchronize(0) != cudaSuccess) {
        s = ICP_CUDA_ERROR;
    }
    if (s != ICP_OK) {
        result->status = s;
        return s;
    }
    const double uploaded = nowMs();
    Pose current = icp_opt->initial_pose;
    const float cutoff = float(icp_opt->max_distance * icp_opt->max_distance);
    const char* label = "gpu-brute-force";
    switch (icp_opt->search) {
    case SEARCH_TILED:
        label = "gpu-tiled";
        break;
    case SEARCH_KD_TREE:
        label = "gpu-kd-tree";
        break;
    case SEARCH_VOXEL_GRID:
        label = "gpu-voxel-grid";
        break;
    default:
        break;
    }
    struct Update
    {
        float time_ms;
        Pose pose;
        bool converged;
    };
    std::vector<Update> updates;
    if (icp_opt->search == SEARCH_KD_TREE) {
        timespec build_start, build_end;
        clock_gettime(CLOCK_MONOTONIC, &build_start);
        KdTree kd_tree;
        s = kd_tree.build(target);
        if (s == ICP_OK) {
            s = uploadKdTreeCUDA(&buffers, &kd_tree);
            clock_gettime(CLOCK_MONOTONIC, &build_end);
            std::printf("kd_tree nodes=%d depth=%d build_upload_ms=%.3f\n",
                kd_tree.count(), kd_tree.depth(),
                float(build_end.tv_sec - build_start.tv_sec) * 1000.0f +
                    float(build_end.tv_nsec - build_start.tv_nsec) / 1e6f);
        }
    } else if (icp_opt->search == SEARCH_VOXEL_GRID) {
        s = buildVoxelGridCUDA(&buffers, cutoff);
        if (s == ICP_OK && cudaStreamSynchronize(0) != cudaSuccess) {
            s = ICP_CUDA_ERROR;
        }
    }
    const double indexed = nowMs();
    std::puts(icp_opt->benchmark ? "iteration_timing=disabled_for_benchmark"
        : "iteration_timing=host_steps_1_to_5");
    bool final_converged = false;

    // One wall-clock interval around the complete iteration loop.
    // Setup/transfers of original clouds are complete before this point.
    timespec loop_start, loop_end;
    clock_gettime(CLOCK_MONOTONIC, &loop_start);

    for (int iteration = 0;
        s == ICP_OK && iteration < icp_opt->max_iterations &&
        (!final_converged || icp_opt->fixed_iterations);
        ++iteration) {
        IcpStatistics stats{};
        Pose delta{}, next{};
        bool converged = false;
        timespec iteration_start, iteration_end;
        if (!icp_opt->benchmark) {
            clock_gettime(CLOCK_MONOTONIC, &iteration_start);
        }
        uploadPose(&buffers, &current);

        // Step 1: point transformation.
        transformPointsCUDA(&buffers);

        // Step 2: correspondence search.
        findCorrespondencesCUDA(&buffers, icp_opt->search, cutoff);

        // Step 3: matched-pair statistics.
        computeStatisticsCUDA(&buffers);
        s = downloadStatistics(&buffers, &stats);
        if (s != ICP_OK) {
            break;
        }

        // Step 4: incremental rigid transform on the host.
        s = solveRigidUpdateCPU(&stats, &delta);
        if (s != ICP_OK) {
            break;
        }

        // Step 5: host pose composition and convergence.
        updatePoseCPU(&delta, &current, icp_opt, &next, &converged);

        current = next;
        final_converged = converged;
        ++result->iterations_completed;
        if (!icp_opt->benchmark) {
            clock_gettime(CLOCK_MONOTONIC, &iteration_end);
            const float time_ms =
                float(iteration_end.tv_sec - iteration_start.tv_sec) * 1000.0f +
                float(iteration_end.tv_nsec - iteration_start.tv_nsec) / 1e6f;
            updates.push_back({time_ms, current, converged});
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &loop_end);
    result->loop_time_ms =
        float(loop_end.tv_sec - loop_start.tv_sec) * 1000.0f +
        float(loop_end.tv_nsec - loop_start.tv_nsec) / 1e6f;

    if (s == ICP_OK) {
        result->pose = current;
        result->pose_valid = true;
        result->converged = final_converged;
    }

    const double log_start = nowMs();
    if (!icp_opt->benchmark) {
        IterationLog log{};
        IcpStatus log_status = openIterationLog(label, &log);
        if (log_status == ICP_OK) {
            int iteration = 0;
            for (const Update& update : updates) {
                log_status = recordIteration(&log, ++iteration,
                    update.time_ms, &update.pose, update.converged);
                if (log_status != ICP_OK) {
                    break;
                }
            }
            if (closeIterationLog(&log) != ICP_OK) {
                log_status = ICP_IO_ERROR;
            }
        }
        if (s == ICP_OK) {
            s = log_status;
        }
    }
    std::printf("init_ms=%.6f alloc_ms=%.6f h2d_ms=%.6f index_ms=%.6f "
                "log_ms=%.6f\n",
        initialized - start, allocated - initialized, uploaded - allocated,
        indexed - uploaded, nowMs() - log_start);
    result->status = s;
    return s;
}
