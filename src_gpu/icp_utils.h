#pragma once
#include "icp.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
class KdTree;

#define BLOCK_SIZE 256

struct CentroidPartial
{
    int count;
    float sum_source[3], sum_target[3];
};

struct CovariancePartial
{
    float H[9];
};

struct CudaIcpBuffers
{
    int source_capacity, target_capacity;
    int num_source, num_target, num_blocks;
    Point *source_d, *target_d, *transformed_d;
    int* match_index_d;
    float* match_dist2_d;
    int* voxel_heads_d;
    int* voxel_next_d;
    float voxel_size, voxel_cutoff;
    bool voxel_grid_ready;
    IcpStatistics* stats_d;
    CentroidPartial* centroid_partial_d;
    CovariancePartial* covariance_partial_d;
    Point* kd_points_d;          
    int* kd_indices_d;           
    std::uint8_t* kd_axes_d;     
    int kd_count;                
};

IcpStatus uploadKdTreeCUDA(CudaIcpBuffers* buffers, const KdTree* tree);
void freeKdTreeCUDA(CudaIcpBuffers* buffers);

IcpStatus cudaAvailability();
IcpStatus allocateIcpBuffers(CudaIcpBuffers* buffers, int n, int m);
void freeIcpBuffers(CudaIcpBuffers* buffers);
IcpStatus initializeVoxelGridCUDA(CudaIcpBuffers* buffers);
IcpStatus uploadPointClouds(
    CudaIcpBuffers* buffers, const Point* source, const Point* target);
IcpStatus buildVoxelGridCUDA(CudaIcpBuffers* buffers, float max_distance2);
IcpStatus uploadPose(CudaIcpBuffers* buffers, const Pose* pose);
IcpStatus downloadStatistics(
    const CudaIcpBuffers* buffers, IcpStatistics* stats);

struct GpuIterationTimer
{
    cudaEvent_t start, stop;
};

void createIterationTimer(GpuIterationTimer* timer);
void startIterationTimer(const GpuIterationTimer* timer);
void stopIterationTimer(const GpuIterationTimer* timer, float* time_ms);
void freeIterationTimer(GpuIterationTimer* timer);
