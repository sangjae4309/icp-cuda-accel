#include "icp_utils.h"
#include <iostream>
#include <string>
#include "kitti_parser.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <time.h>

static int runPair(const char* source_path, const char* target_path,
    const IcpOptions& options, CudaIcpBuffers* buffers)
{
    PointCloud source{}, target{};
    IcpStatus status = load_kitti(source_path, &source);
    if (status == ICP_OK)
        status = load_kitti(target_path, &target);
    IcpResult result{};
    timespec start, end;

    if (status == ICP_OK) {
        clock_gettime(CLOCK_MONOTONIC, &start);
        if (buffers) {
            status = runICP(&source, &target, &options, &result, *buffers);
        } else {
            status = runICP(&source, &target, &options, &result);
        }
        clock_gettime(CLOCK_MONOTONIC, &end);
    }
    std::printf("%s\n", statusName(status));
    if (status == ICP_OK) {
        const float run_icp_time_ms =
            float(end.tv_sec - start.tv_sec) * 1000.0f +
            float(end.tv_nsec - start.tv_nsec) / 1e6f;
        const float execution_time_ms = options.benchmark
            ? result.loop_time_ms
            : run_icp_time_ms;
        std::printf("run_icp_time_ms=%.6f\n", run_icp_time_ms);
        std::printf("timing_scope=%s\n",
            options.benchmark ? "whole_loop_steps_1_to_5_no_logging"
                              : "complete_registration_call");
        std::printf("execution_time_ms=%.3f\n", execution_time_ms);
        std::printf("iterations=%d converged=%d\n",
            result.iterations_completed, int(result.converged));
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

int main(int argc, char** argv)
{
    if (argc == 2 && !std::strcmp(argv[1], "--help")) {
        std::puts("Usage: icp_run source.bin target.bin "
                  "[cuda-naive|cuda-tiled|cuda-kd-tree|cuda-voxel-grid]");
        std::puts("       icp_run --batch - METHOD < pairs.tsv");
        return 0;
    }
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "Use --help for usage.\n");
        return 1;
    }
    IcpOptions options{};
    defaultOptions(&options);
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
    if (argc == 4 && parseSearch(argv[3], &options.search) != ICP_OK) {
        std::fprintf(stderr, "Invalid search method.\n");
        return 1;
    }
    if (std::strcmp(argv[1], "--batch") != 0) {
        return runPair(argv[1], argv[2], options, nullptr);
    }
    if (argc != 4 || std::strcmp(argv[2], "-") != 0) {
        std::fprintf(stderr, "Use --batch - METHOD with TSV on stdin.\n");
        return 1;
    }
    CudaIcpBuffers buffers{};
    std::string line;
    int pairs = 0;
    int status = 0;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        if (tab == 0 || tab == std::string::npos || tab + 1 == line.length() ||
            line.find('\t', tab + 1) != std::string::npos) {
            std::fprintf(stderr, "Invalid pair at line %d\n", pairs + 1);
            status = 1;
            break;
        }
        line[tab] = '\0';
        const char* source = line.c_str();
        const char* target = source + tab + 1;
        std::printf("gpu_pair_source=%s\ngpu_pair_target=%s\n", source, target);
        status = runPair(source, target, options, &buffers);
        if (status) {
            break;
        }
        ++pairs;
    }
    timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    freeIcpBuffers(&buffers);
    clock_gettime(CLOCK_MONOTONIC, &end);
    std::printf("batch_pairs=%d cleanup_ms=%.6f\n", pairs,
        (end.tv_sec - start.tv_sec) * 1000.0 +
            (end.tv_nsec - start.tv_nsec) / 1e6);
    return pairs && !status && std::cin.eof() ? 0 : 1;
}
