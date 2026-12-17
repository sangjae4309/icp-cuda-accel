#include "icp.h"
#include "icp_utils.h"
#include <cuda_runtime.h>

// Device-wide pose: serialize pose uploads and transforms across ICP calls.
__constant__ Pose constant_pose;

IcpStatus uploadPose(CudaIcpBuffers*, const Pose* pose)
{
    cudaMemcpyToSymbol(constant_pose, pose, sizeof(Pose));
    return ICP_OK;
}

__global__ void transformPointsKernel(
    const Point* source_d, Point* transformed_d, int n)
{
    // One thread per source, guard i<n; x=R*p+t. Does not mutate source_d.
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return; // Guard against out-of-bounds access

    const float* R = constant_pose.R; // Rotation matrix (3x3), row-major
    const float* t = constant_pose.t; // Translation vector (3x1)

    // Read the original point from source_d into a register first
    // Pull in the coordinates as doubles to avoid precision loss during the
    // transformation.
    const float x = float(source_d[i].x),
                 y = float(source_d[i].y),
                 z = float(source_d[i].z);

    // Use the transformation formula: transformed = R * p + t
    // transformed_d[i] is a point, so we can write directly to its fields.
    transformed_d[i].x = float(R[0] * x + R[1] * y + R[2] * z + t[0]);
    transformed_d[i].y = float(R[3] * x + R[4] * y + R[5] * z + t[1]);
    transformed_d[i].z = float(R[6] * x + R[7] * y + R[8] * z + t[2]);
}

IcpStatus transformPointsCUDA(CudaIcpBuffers* w)
{
    // Launch the kernel with the specified number of blocks and threads per
    // block.
    transformPointsKernel<<<w->num_blocks, BLOCK_SIZE>>>(
        w->source_d, w->transformed_d, w->num_source);
    return ICP_OK;
}
