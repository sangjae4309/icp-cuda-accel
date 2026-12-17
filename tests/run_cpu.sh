#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export RUN="${RUN:-1}"
export SOURCE="${SOURCE:-data/000001.bin}"
export TARGET="${TARGET:-data/000000.bin}"


export ICP_DUMP="${ICP_DUMP:-0}"

mkdir -p scripts/result log
if [[ -z "${ICP_LOG_CAPTURED:-}" ]]; then
    log=$(mktemp "log/cpu-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
    exec > >(tee "$log") 2>&1
fi
set -x
c++ --version
build_dir="${CPU_BUILD_DIR:-build-cpu}"
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DICP_ENABLE_CUDA=OFF
cmake --build "$build_dir" -j4
if [[ "$RUN" == 1 ]]; then
    searches=("${SEARCH:-brute-force}")
    if [[ "${searches[0]}" == all ]]; then
        searches=(brute-force tiled kd-tree voxel-grid)
    fi
    for search in "${searches[@]}"; do
        "$build_dir/icp_run" "$SOURCE" "$TARGET" "$search"
    done
fi
