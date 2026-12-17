#include "icp.h"
#include "kitti_parser.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <time.h>

int main(int argc, char** argv)
{
    if (argc == 2 && !std::strcmp(argv[1], "--help")) {
        std::puts("Usage: icp_run source.bin target.bin "
                  "[brute-force|tiled|kd-tree|voxel-grid]");
        return 0;
    }
    if (argc != 3 && argc != 4) {
        std::fprintf(stderr, "Use --help for usage.\n");
        return 1;
    }

    IcpOptions options{};
    defaultOptions(&options);
    const char* search = argc == 4 ? argv[3] : "brute-force";
    if (!std::strcmp(search, "tiled")) {
        options.search = SEARCH_TILED;
    } else if (!std::strcmp(search, "kd-tree")) {
        options.search = SEARCH_KD_TREE;
    } else if (!std::strcmp(search, "voxel-grid")) {
        options.search = SEARCH_VOXEL_GRID;
    } else if (std::strcmp(search, "brute-force")) {
        std::fprintf(stderr, "Unknown CPU search: %s\n", search);
        return 1;
    }
    std::printf("search=%s\n", search);
    const char* benchmark = std::getenv("ICP_BENCHMARK");
    options.benchmark = benchmark && std::strcmp(benchmark, "1") == 0;
    const char* fixed = std::getenv("ICP_FIXED_ITERATIONS");
    options.fixed_iterations = options.benchmark ||
        (fixed && std::strcmp(fixed, "1") == 0);
    const char* iterations = std::getenv("ICP_ITERATIONS");
    if (iterations) {
        options.max_iterations = std::atoi(iterations);
        if (options.max_iterations <= 0) {
            std::fprintf(stderr, "ICP_ITERATIONS must be positive.\n");
            return 1;
        }
    }
    const char* dump = std::getenv("ICP_DUMP");
    options.dump_iterations =
        !options.benchmark && dump && std::strcmp(dump, "1") == 0;

    PointCloud source{}, target{};
    IcpStatus status = load_kitti(argv[1], &source);
    if (status == ICP_OK)
        status = load_kitti(argv[2], &target);

    IcpResult result{};
    timespec start, end;
    if (status == ICP_OK) {
        clock_gettime(CLOCK_MONOTONIC, &start);
        status = runICP(&source, &target, &options, &result);
        clock_gettime(CLOCK_MONOTONIC, &end);
    }

    std::printf("%s\n", statusName(status));
    if (status == ICP_OK) {
        const double total_ms = (end.tv_sec - start.tv_sec) * 1000.0 +
            (end.tv_nsec - start.tv_nsec) / 1e6;
        const double execution_time_ms =
            options.benchmark ? result.loop_time_ms : total_ms;
        std::printf("run_icp_time_ms=%.3f\n", total_ms);
        std::printf("index_build_ms=%.3f\n", result.index_build_ms);
        if (!options.benchmark) {
            std::printf("iteration_search_ms=%.3f\n", result.search_ms);
        }
        std::printf("timing_scope=%s\n",
            options.benchmark ? "whole_loop_steps_1_to_5_no_logging"
                              : "complete_registration_call");
        std::printf("execution_time_ms=%.3f\n", execution_time_ms);
        std::printf("iterations=%d converged=%d inliers=%d rmse=%.12g\n",
            result.iterations_completed, int(result.converged),
            result.final_inliers, result.final_rmse);
        std::puts("T_target_source:");
        for (int row = 0; row < 3; ++row) {
            std::printf("%.12g %.12g %.12g %.12g\n", result.pose.R[3 * row],
                result.pose.R[3 * row + 1], result.pose.R[3 * row + 2],
                result.pose.t[row]);
        }
        std::puts("0 0 0 1");
    }

    freePointCloud(&source);
    freePointCloud(&target);
    return status == ICP_OK ? 0 : 1;
}
