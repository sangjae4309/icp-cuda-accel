#include "icp.h"
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>

IcpStatus findCorrespondencesTiledCPU(const Point* source, const Point* target,
    int n, int m, float cutoff, int* indices, float* distances)
{
    if (!source || !target || !indices || !distances ||
        n <= 0 || m <= 0 || !(cutoff >= 0)) {
        return ICP_INVALID_INPUT;
    }

    constexpr int source_tile = 128;
    constexpr int target_tile = 256;

    for (int first = 0; first < n;) {
        const int count = std::min(source_tile, n - first);
        float x[source_tile], y[source_tile], z[source_tile];
        float best[source_tile];
        int index[source_tile];
        for (int i = 0; i < count; ++i) {
            const Point p = source[first + i];
            x[i] = p.x;
            y[i] = p.y;
            z[i] = p.z;
            best[i] = FLT_MAX;
            index[i] = -1;
        }

        for (int base = 0; base < m;) {
            const int end = base + std::min(target_tile, m - base);
            for (int j = base; j < end; ++j) {
                const Point p = target[j];
                // Broadcast one target across the source tile. Each SIMD
                // lane keeps its own minimum in ascending target order.
                #pragma omp simd
                for (int i = 0; i < count; ++i) {
                    const float dx = x[i] - p.x;
                    const float dy = y[i] - p.y;
                    const float dz = z[i] - p.z;
                    const float d = dx * dx + dy * dy + dz * dz;
                    // Select both fields with the same comparison mask.
                    // This also leaves the prior minimum intact for NaN.
                    const int mask = -int(d < best[i]);
                    index[i] ^= (index[i] ^ j) & mask;
                    std::uint32_t candidate, previous;
                    std::memcpy(&candidate, &d, sizeof(d));
                    std::memcpy(&previous, &best[i], sizeof(best[i]));
                    previous ^= (previous ^ candidate) & std::uint32_t(mask);
                    std::memcpy(&best[i], &previous, sizeof(best[i]));
                }
            }
            base = end;
        }

        for (int i = 0; i < count; ++i) {
            indices[first + i] = best[i] <= cutoff ? index[i] : -1;
            distances[first + i] = best[i];
        }
        first += count;
    }
    return ICP_OK;
}
