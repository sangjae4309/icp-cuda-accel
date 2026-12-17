#include "icp_search.h"
#include <cfloat>
#include <cstdio>
#include <random>

static bool checkMatches(std::vector<Point> targets,
    const std::vector<Point>& queries)
{
    const int n = queries.size();
    PointCloud cloud{targets.data(), int(targets.size())};
    std::vector<int> expected(n), actual(n);
    std::vector<float> distance(n), result(n);

    for (auto method : {SEARCH_KD_TREE, SEARCH_VOXEL_GRID, SEARCH_TILED}) {
        CpuSearch search;
        if (search.build(&cloud, method) != ICP_OK) {
            return false;
        }
        for (float cutoff : {0.0f, 0.25f, 1.0f, 16.0f, FLT_MAX}) {
            if (findCorrespondencesCPU(queries.data(), cloud.points_h, n,
                    cloud.count, cutoff, expected.data(), distance.data()) !=
                    ICP_OK ||
                search.find(queries.data(), n, cutoff, actual.data(),
                    result.data()) != ICP_OK) {
                return false;
            }
            for (int i = 0; i < n; ++i) {
                if (actual[i] != expected[i] || result[i] != distance[i]) {
                    std::fprintf(stderr,
                        "method %d cutoff %g query %d: (%d,%a) vs (%d,%a)\n",
                        method, cutoff, i, actual[i], result[i], expected[i],
                        distance[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

int main()
{
    if (!checkMatches({{0.5f, 0, 0}, {-0.5f, 0, 0}, {0.5f, 0, 0}},
            {{0, 0, 0}, {0.5f, 0, 0}, {0.5f, 0, 0}, {-100, 0, 0}}) ||
        !checkMatches({{1, 0, 0}, {-1, 0, 0}}, {{-1e-9f, 0, 0}}) ||
        !checkMatches({{FLT_MAX, 0, 0}}, {{FLT_MAX, 0, 0}, {-FLT_MAX, 0, 0}})) {
        return 1;
    }

    std::mt19937 rng(5351);
    std::uniform_real_distribution<float> coord(-3, 3);
    std::vector<Point> targets(521), queries(1027);
    for (auto& p : targets) {
        p = {coord(rng), coord(rng), coord(rng)};
    }
    for (auto& p : queries) {
        p = {coord(rng), coord(rng), coord(rng)};
    }
    if (!checkMatches(targets, queries)) {
        return 1;
    }
    // Exact ties between targets in different tiles, with a partial tail.
    targets.assign(257, {2, 0, 0});
    targets[3] = {-1, 0, 0};
    targets[256] = {1, 0, 0};
    queries.assign(129, {0, 0, 0});
    return checkMatches(targets, queries) ? 0 : 1;
}
