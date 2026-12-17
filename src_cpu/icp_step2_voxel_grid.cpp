#include "icp_search.h"
#include <cfloat>
#include <climits>
#include <cmath>
#include <new>

// One-metre cells match the default ICP radius. Saturation only merges
// distant cells and leaves room for the +/-1 neighbour offsets.
static int getCell(float x)
{
    if (x <= float(INT_MIN)) {
        return INT_MIN + 1;
    }
    if (x >= float(INT_MAX)) {
        return INT_MAX - 1;
    }
    return int(std::floor(x));
}

IcpStatus CpuSearch::build(
    const PointCloud* target, CorrespondenceSearch search)
{
    target_ = target;
    search_ = search;
    if (search == SEARCH_BRUTE_FORCE || search == SEARCH_TILED) {
        return ICP_OK;
    }
    if (search == SEARCH_KD_TREE) {
        return tree_.build(target);
    }
    if (search != SEARCH_VOXEL_GRID || validateCloud(target) != ICP_OK) {
        return ICP_INVALID_INPUT;
    }

    cells_.clear();
    try {
        for (int j = 0; j < target->count; ++j) {
            const Point p = target->points_h[j];
            cells_[{getCell(p.x), getCell(p.y), getCell(p.z)}].push_back(j);
        }
    } catch (const std::bad_alloc&) {
        return ICP_ALLOCATION_ERROR;
    }
    return ICP_OK;
}

IcpStatus CpuSearch::find(const Point* queries, int n, float cutoff,
    int* indices, float* distances) const
{
    if (search_ == SEARCH_KD_TREE) {
        return tree_.findCorrespondences(
            queries, n, cutoff, indices, distances);
    }
    const Point* points = target_->points_h;
    if (search_ == SEARCH_TILED) {
        return findCorrespondencesTiledCPU(queries, points, n, target_->count,
            cutoff, indices, distances);
    }
    if (search_ == SEARCH_BRUTE_FORCE) {
        return findCorrespondencesCPU(queries, points, n, target_->count,
            cutoff, indices, distances);
    }
    if (!queries || n <= 0 || !(cutoff >= 0) || !indices || !distances) {
        return ICP_INVALID_INPUT;
    }

    for (int i = 0; i < n; ++i) {
        const Point q = queries[i];
        float best = FLT_MAX;
        int index = -1;
        if (std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z)) {
            const int x = getCell(q.x), y = getCell(q.y), z = getCell(q.z);
            for (int a = -1; a <= 1; ++a) {
                for (int b = -1; b <= 1; ++b) {
                    for (int c = -1; c <= 1; ++c) {
                        const auto cell = cells_.find({x + a, y + b, z + c});
                        if (cell == cells_.end()) {
                            continue;
                        }
                        for (int j : cell->second) {
                            const float dx = q.x - points[j].x;
                            const float dy = q.y - points[j].y;
                            const float dz = q.z - points[j].z;
                            const float d = dx * dx + dy * dy + dz * dz;
                            if (d < best || (d == best && j < index)) {
                                best = d;
                                index = j;
                            }
                        }
                    }
                }
            }
        }
        // An unvisited cell differs by at least one metre on one axis.
        // A rounded tie at 1 must still be checked. Preserve the actual
        // nearest distance even when the cutoff rejects the match.
        if (best >= 1.0f) {
            findCorrespondencesCPU(queries + i, points, 1, target_->count,
                cutoff, indices + i, distances + i);
        } else {
            indices[i] = best <= cutoff ? index : -1;
            distances[i] = best;
        }
    }
    return ICP_OK;
}
