#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN="${RUN:-1}"
export SOURCE="${SOURCE:-data/000001.bin}"
export TARGET="${TARGET:-data/000000.bin}"
export ICP_DUMP="${ICP_DUMP:-0}"

source tests/select_build_system.sh

mkdir -p scripts/result log
if [[ -z "${ICP_LOG_CAPTURED:-}" ]]; then
    log=$(mktemp "log/cpu-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
    exec > >(tee "$log") 2>&1
fi
set -x
build_dir="${CPU_BUILD_DIR:-build-cpu}"
if [[ "$build_system" == cmake ]]; then
    c++ --version
    cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DICP_ENABLE_CUDA=OFF
    cmake --build "$build_dir" -j4
else
    compiler=${CXX:-c++}
    eigen_include=${EIGEN3_INCLUDE_DIR:-third_party/eigen}
    if [[ ! -f "$eigen_include/Eigen/Core" ]]; then
        echo 'Set EIGEN3_INCLUDE_DIR to the directory containing Eigen/Core.' >&2
        exit 1
    fi

    "$compiler" --version
    flags=(-O3 -DNDEBUG -std=c++17 -ffp-contract=off -Wall -Wextra -Wpedantic)
    includes=(-Isrc_cpu -isystem "$eigen_include")
    sources=(
        src_cpu/io.cpp
        src_cpu/kitti_parser.cpp
        src_cpu/pose.cpp
        src_cpu/icp_utils.cpp
        src_cpu/icp_step1_transform.cpp
        src_cpu/icp_step2_correspondence.cpp
        src_cpu/icp_step2_voxel_grid.cpp
        src_gpu/icp_kdtree_build.cpp
        src_cpu/icp_step3_statistics.cpp
        src_cpu/icp_step4_solve.cpp
        src_cpu/icp_step5_update.cpp
        src_cpu/icp_log.cpp
        src_cpu/icp_run.cpp
        src_cpu/main.cpp
    )
    mkdir -p "$build_dir/direct"
    tiled_object="$build_dir/direct/icp_step2_tiled.o"
    "$compiler" "${flags[@]}" "${includes[@]}" -fopenmp-simd \
        -c src_cpu/icp_step2_tiled.cpp -o "$tiled_object"
    "$compiler" "${flags[@]}" "${includes[@]}" "${sources[@]}" \
        "$tiled_object" -o "$build_dir/icp_run"
fi
if [[ "$RUN" == 1 ]]; then
    searches=("${SEARCH:-brute-force}")
    if [[ "${searches[0]}" == all ]]; then
        searches=(brute-force tiled kd-tree voxel-grid)
    fi
    for search in "${searches[@]}"; do
        "$build_dir/icp_run" "$SOURCE" "$TARGET" "$search"
    done
fi
