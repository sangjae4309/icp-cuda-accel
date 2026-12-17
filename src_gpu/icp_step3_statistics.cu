#include "icp.h"
#include "icp_utils.h"
#include <cuda_runtime.h>

// All lanes enter these trees, including lanes with no source point or partial.
__device__ void reduceCentroids(CentroidPartial* values)
{
    const unsigned int lane = threadIdx.x;
    __syncthreads();
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            values[lane].count += values[lane + stride].count;
            for (int d = 0; d < 3; ++d) {
                // d=0/1/2: x/y/z-axis
                values[lane].sum_source[d] +=
                    values[lane + stride].sum_source[d];
                values[lane].sum_target[d] +=
                    values[lane + stride].sum_target[d];
            }
        }
        __syncthreads();
    }
}

__device__ void reduceCovariance(CovariancePartial* values)
{
    const unsigned int lane = threadIdx.x;
    __syncthreads();
    for (unsigned int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            for (int d = 0; d < 9; ++d) {
                values[lane].H[d] += values[lane + stride].H[d];
            }
        }
        __syncthreads();
    }
}

__global__ void accumulateCentroidPartialsKernel(
    const Point* x, const Point* q,
    const int* index, int n, int m,
    CentroidPartial* partial)
{
    __shared__ CentroidPartial values[BLOCK_SIZE];
    const unsigned int lane = threadIdx.x;
    const unsigned int i = blockIdx.x * blockDim.x + lane;
    CentroidPartial value{};
    if (i < n && index[i] >= 0 && index[i] < m) {
        const Point source = x[i];
        const Point target = q[index[i]];
        value.count = 1;
        value.sum_source[0] = source.x;
        value.sum_source[1] = source.y;
        value.sum_source[2] = source.z;
        value.sum_target[0] = target.x;
        value.sum_target[1] = target.y;
        value.sum_target[2] = target.z;
    }
    values[lane] = value;
    reduceCentroids(values); // reduction-tree
    if (lane == 0) {
        // values[0].count: number of valid matched pairs in this block.
        // values[0].sum_source: sums of transformed source x/y/z coordinates.
        // values[0].sum_target: sums of matched target x/y/z coordinates.
        // These are block sums, not centroids; division happens later.
        partial[blockIdx.x] = values[0];
    }
}

__global__ void finalizeCentroidsKernel(
    const CentroidPartial* partial, int blocks, IcpStatistics* stats)
{
    __shared__ CentroidPartial values[BLOCK_SIZE];
    const unsigned int lane = threadIdx.x;
    CentroidPartial value{};
    for (unsigned int b = lane; b < blocks; b += BLOCK_SIZE) {
        value.count += partial[b].count;
        for (int d = 0; d < 3; ++d) {
            value.sum_source[d] += partial[b].sum_source[d];
            value.sum_target[d] += partial[b].sum_target[d];
        }
    }
    values[lane] = value;
    // 120,000/BLOCK_SIZE= 487sums

    reduceCentroids(values); // Single-One summation

    if (lane == 0) {
        IcpStatistics result{};
        result.count = values[0].count;
        if (result.count > 0) {
            for (int d = 0; d < 3; ++d) {
                result.mu_source[d] = values[0].sum_source[d] / result.count;
                result.mu_target[d] = values[0].sum_target[d] / result.count;
            }
        }
        *stats = result;
    }
}

__global__ void accumulateCovariancePartialsKernel(const Point* x,
    const Point* q, const int* index, int n, int m, const IcpStatistics* stats,
    CovariancePartial* partial)
{
    __shared__ CovariancePartial values[BLOCK_SIZE];
    const unsigned int lane = threadIdx.x;
    const unsigned int i = blockIdx.x * blockDim.x + lane;
    CovariancePartial value{};
    if (i < n && index[i] >= 0 && index[i] < m) {
        const Point source = x[i];
        const Point target = q[index[i]];
        const float a[3] = {float(source.x) - stats->mu_source[0],
            float(source.y) - stats->mu_source[1],
            float(source.z) - stats->mu_source[2]};
        const float b[3] = {float(target.x) - stats->mu_target[0],
            float(target.y) - stats->mu_target[1],
            float(target.z) - stats->mu_target[2]};
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                value.H[3 * row + col] = a[row] * b[col];
            }
        }
    }
    values[lane] = value;
    reduceCovariance(values);
    if (lane == 0) {
        partial[blockIdx.x] = values[0];
    }
}

__global__ void finalizeCovarianceKernel(
    const CovariancePartial* partial, int blocks, IcpStatistics* stats)
{
    __shared__ CovariancePartial values[BLOCK_SIZE];
    const unsigned int lane = threadIdx.x;
    CovariancePartial value{};
    for (unsigned int b = lane; b < blocks; b += BLOCK_SIZE) {
        for (int d = 0; d < 9; ++d) {
            value.H[d] += partial[b].H[d];
        }
    }

    values[lane] = value;
    reduceCovariance(values);
    if (lane == 0) {
        for (int d = 0; d < 9; ++d) {
            stats->H[d] = values[0].H[d];
        }
    }
}

IcpStatus computeStatisticsCUDA(CudaIcpBuffers* w)
{
    accumulateCentroidPartialsKernel<<<w->num_blocks, BLOCK_SIZE>>>(
        w->transformed_d, w->target_d, w->match_index_d,
        w->num_source, w->num_target, w->centroid_partial_d);
    // after: w->num_blocks EAs sum is spread
    finalizeCentroidsKernel<<<1, BLOCK_SIZE>>>(
        w->centroid_partial_d, w->num_blocks, w->stats_d);
    // Done calculating centroid

    accumulateCovariancePartialsKernel<<<w->num_blocks, BLOCK_SIZE>>>(
        w->transformed_d, w->target_d, w->match_index_d, w->num_source,
        w->num_target, w->stats_d, w->covariance_partial_d);
    finalizeCovarianceKernel<<<1, BLOCK_SIZE>>>(
        w->covariance_partial_d, w->num_blocks, w->stats_d);
    return ICP_OK;
}
