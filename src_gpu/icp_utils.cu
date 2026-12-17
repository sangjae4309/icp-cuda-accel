#include "icp_utils.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>

IcpStatus cudaAvailability()
{
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver ||
        (e == cudaSuccess && count == 0))
        return ICP_UNAVAILABLE;
    return ICP_OK;
}

void freeIcpBuffers(CudaIcpBuffers* w)
{
#define FREE(field)                                                            \
    if (w->field)                                                              \
    cudaFree(w->field)
    FREE(source_d);
    FREE(target_d);
    FREE(transformed_d);
    FREE(match_index_d);
    FREE(match_dist2_d);
    FREE(voxel_heads_d);
    FREE(voxel_next_d);
    FREE(stats_d);
    FREE(centroid_partial_d);
    FREE(covariance_partial_d);
#undef FREE
    freeKdTreeCUDA(w);
    *w = {};
}

IcpStatus allocateIcpBuffers(CudaIcpBuffers* w, int n, int m)
{
    if (n > w->source_capacity || m > w->target_capacity) {
        const int source_capacity = std::max(n, w->source_capacity);
        const int target_capacity = std::max(m, w->target_capacity);
        freeIcpBuffers(w);
        w->source_capacity = source_capacity;
        w->target_capacity = target_capacity;
    }
    const int blocks = n / BLOCK_SIZE + (n % BLOCK_SIZE != 0);
    w->num_source = n;
    w->num_target = m;
    w->num_blocks = blocks;
    w->voxel_grid_ready = false;
    w->kd_count = 0;
    if (w->source_d) {
        return ICP_OK;
    }
    const int capacity = w->source_capacity;
    const int max_blocks = capacity / BLOCK_SIZE + (capacity % BLOCK_SIZE != 0);
#define ALLOC(field, count)                                                   \
    if (cudaMalloc(&w->field, (count) * sizeof(*w->field)) != cudaSuccess) {  \
        freeIcpBuffers(w);                                                    \
        return ICP_ALLOCATION_ERROR;                                          \
    }
    ALLOC(source_d, capacity);
    ALLOC(target_d, w->target_capacity);
    ALLOC(transformed_d, capacity);
    ALLOC(match_index_d, capacity);
    ALLOC(match_dist2_d, capacity);
    ALLOC(stats_d, 1);
    ALLOC(centroid_partial_d, max_blocks);
    ALLOC(covariance_partial_d, max_blocks);
#undef ALLOC
    return ICP_OK;
}

IcpStatus uploadPointClouds(
    CudaIcpBuffers* w, const Point* source, const Point* target)
{
    if (cudaMemcpy(w->source_d, source, w->num_source * sizeof(Point),
            cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(w->target_d, target, w->num_target * sizeof(Point),
            cudaMemcpyHostToDevice) != cudaSuccess) {
        return ICP_CUDA_ERROR;
    }
    return ICP_OK;
}

IcpStatus buildVoxelGridCUDA(CudaIcpBuffers* w, float max_distance2)
{
    const float radius = max_distance2 > 0
        ? std::sqrt(max_distance2)
        : 1.0f;
    const float voxel_size = max_distance2 > 0
        ? std::nextafter(radius, std::numeric_limits<float>::infinity())
        : radius;
    const auto bytes = w->target_capacity * sizeof(int);
    if (!w->voxel_heads_d &&
        (cudaMalloc(&w->voxel_heads_d, bytes) != cudaSuccess ||
            cudaMalloc(&w->voxel_next_d, bytes) != cudaSuccess)) {
        freeIcpBuffers(w);
        return ICP_ALLOCATION_ERROR;
    }
    w->voxel_size = voxel_size;
    w->voxel_cutoff = max_distance2;
    initializeVoxelGridCUDA(w);
    w->voxel_grid_ready = true;
    return ICP_OK;
}

IcpStatus downloadStatistics(const CudaIcpBuffers* w, IcpStatistics* s)
{
    if (cudaMemcpy(s, w->stats_d, sizeof(IcpStatistics),
            cudaMemcpyDeviceToHost) != cudaSuccess) {
        return ICP_CUDA_ERROR;
    }
    return ICP_OK;
}

void createIterationTimer(GpuIterationTimer* timer)
{
    cudaEventCreate(&timer->start);
    cudaEventCreate(&timer->stop);
}

void startIterationTimer(const GpuIterationTimer* timer)
{
    cudaEventRecord(timer->start);
}

void stopIterationTimer(const GpuIterationTimer* timer, float* time_ms)
{
    cudaEventRecord(timer->stop);
    cudaEventSynchronize(timer->stop);
    cudaEventElapsedTime(time_ms, timer->start, timer->stop);
}

void freeIterationTimer(GpuIterationTimer* timer)
{
    cudaEventDestroy(timer->start);
    cudaEventDestroy(timer->stop);
}
