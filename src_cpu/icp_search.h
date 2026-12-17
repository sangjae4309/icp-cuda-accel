#pragma once
#include "icp.h"
#include "../src_gpu/icp_kdtree.h"
#include <array>
#include <unordered_map>
#include <vector>

using Voxel = std::array<int, 3>;

struct VoxelHash
{
    unsigned int operator()(const Voxel& cell) const
    {
        return cell[0] * 73856093u ^ cell[1] * 19349663u ^ cell[2] * 83492791u;
    }
};

// The target stays alive and unchanged through final pose evaluation.
class CpuSearch
{
  public:
    IcpStatus build(const PointCloud* target, CorrespondenceSearch search);
    IcpStatus find(const Point* queries, int n, float cutoff, int* indices,
        float* distances) const;

  private:
    const PointCloud* target_;
    CorrespondenceSearch search_;
    KdTree tree_;
    std::unordered_map<Voxel, std::vector<int>, VoxelHash> cells_;
};
