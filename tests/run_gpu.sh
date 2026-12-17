#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RUN="${RUN:-1}"
export SEARCH="${SEARCH:-all}"
export SOURCE="${SOURCE:-data/000001.bin}"
export TARGET="${TARGET:-data/000000.bin}"
gpu_pairs_file=${GPU_PAIRS_FILE:-}
gpu_repeats=${GPU_REPEATS:-1}
if [[ ! "$gpu_repeats" =~ ^[1-9][0-9]*$ ]]; then
    echo 'GPU_REPEATS must be a positive integer.' >&2
    exit 1
fi
build_system=${BUILD_SYSTEM:-auto}
case "$build_system" in
    auto)
        build_system=direct
        if version=$(cmake --version 2>/dev/null) &&
            [[ "$version" =~ ^cmake[[:space:]]version[[:space:]]([0-9]+)\.([0-9]+) ]]; then
            major=${BASH_REMATCH[1]}
            minor=${BASH_REMATCH[2]}
            if (( major > 3 || (major == 3 && minor >= 18) )); then
                build_system=cmake
            fi
        fi
        ;;
    cmake|direct) ;;
    *) echo 'BUILD_SYSTEM must be auto, cmake, or direct.' >&2; exit 1 ;;
esac
if ! cuda_compiler=$(command -v "${CUDACXX:-nvcc}"); then
    echo 'CUDA compiler not found. Add nvcc to PATH or set CUDACXX=/path/to/nvcc.' >&2
    exit 1
fi
export CUDACXX="$cuda_compiler"

if [[ "$SEARCH" != all && "$SEARCH" != brute-force && "$SEARCH" != tiled && "$SEARCH" != kd-tree && "$SEARCH" != voxel-grid ]]; then
    echo 'SEARCH must be all, brute-force, tiled, kd-tree, or voxel-grid.' >&2
    exit 1
fi

if [[ "${ICP_DUMP:-0}" == 1 ]]; then
    echo 'Point dumping is available only on the CPU.'
fi

mkdir -p scripts/result log
if [[ -z "${ICP_LOG_CAPTURED:-}" ]]; then
    log=$(mktemp "log/gpu-$(date +%Y%m%d-%H%M%S)-XXXXXX.log")
    exec > >(tee "$log") 2>&1
fi
set -x
build_dir="${GPU_BUILD_DIR:-build-gpu}"
"$CUDACXX" --version
architecture=${CUDA_ARCHITECTURES:-}
if [[ -z "$architecture" ]]; then
    if ! architecture=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader |
        awk 'NR == 1 {gsub(/[.[:space:]]/, ""); print}') ||
        [[ ! "$architecture" =~ ^[0-9]+$ ]]; then
        echo 'Cannot detect GPU architecture. Set CUDA_ARCHITECTURES (e.g. 86 for A40).' >&2
        exit 1
    fi
fi
if [[ "$build_system" == cmake ]]; then
    cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
        -DICP_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER="$CUDACXX" \
        -DCMAKE_CUDA_ARCHITECTURES="$architecture"
    cmake --build "$build_dir" -j4
else
    eigen_include=${EIGEN3_INCLUDE_DIR:-third_party/eigen}
    if [[ ! -f "$eigen_include/Eigen/Core" ]]; then
        echo 'Set EIGEN3_INCLUDE_DIR to the directory containing Eigen/Core.' >&2
        exit 1
    fi

    cuda_flags=()
    IFS=';' read -r -a architectures <<< "$architecture"
    for arch in "${architectures[@]}"; do
        if [[ ! "$arch" =~ ^[0-9]+$ ]]; then
            echo 'Direct builds require numeric CUDA_ARCHITECTURES, e.g. 60.' >&2
            exit 1
        fi
        cuda_flags+=("-gencode=arch=compute_$arch,code=[sm_$arch,compute_$arch]")
    done
    includes=(-Isrc_gpu "-I$eigen_include")
    host_sources=(
        src_gpu/io.cpp
        src_gpu/kitti_parser.cpp
        src_gpu/pose.cpp
        src_gpu/icp_step4_solve.cpp
        src_gpu/icp_step5_update.cpp
        src_gpu/icp_log.cpp
        src_gpu/icp_kdtree_build.cpp
        src_gpu/icp_run.cpp
        src_gpu/main.cpp
    )
    cuda_sources=(
        src_gpu/icp_utils.cu
        src_gpu/icp_step1_transform.cu
        src_gpu/icp_step2_correspondence.cu
        src_gpu/icp_step2_kdtree.cu
        src_gpu/icp_step2_voxel_grid.cu
        src_gpu/icp_step3_statistics.cu
    )
    mkdir -p "$build_dir/direct"
    objects=()
    for source_file in "${host_sources[@]}"; do
        object="$build_dir/direct/$(basename "${source_file%.cpp}").o"
        "$CUDACXX" -O3 -DNDEBUG -std=c++17 -DICP_HAS_CUDA=1 \
            -Xcompiler=-ffp-contract=off,-Wall,-Wextra,-Wpedantic \
            "${includes[@]}" -c "$source_file" -o "$object"
        objects+=("$object")
    done
    for source_file in "${cuda_sources[@]}"; do
        object="$build_dir/direct/$(basename "${source_file%.cu}").o"
        "$CUDACXX" -O3 -DNDEBUG -std=c++17 -DICP_HAS_CUDA=1 \
            -fmad=false "${cuda_flags[@]}" "${includes[@]}" \
            -c "$source_file" -o "$object"
        objects+=("$object")
    done
    "$CUDACXX" "${cuda_flags[@]}" "${objects[@]}" -o "$build_dir/icp_run"
fi
emit_pairs() {
    for ((run_index = 1; run_index <= gpu_repeats; ++run_index)); do
        if [[ -n "$gpu_pairs_file" ]]; then
            while IFS= read -r pair || [[ -n "$pair" ]]; do
                printf '%s\n' "$pair"
            done < "$gpu_pairs_file"
        else
            printf '%s\t%s\n' "$SOURCE" "$TARGET"
        fi
    done
}

if [[ "$RUN" == 1 ]]; then
    for method in brute-force tiled kd-tree voxel-grid; do
        if [[ "$SEARCH" != all && "$SEARCH" != "$method" ]]; then
            continue
        fi
        argument="cuda-$method"
        if [[ "$method" == brute-force ]]; then
            argument=cuda-naive
        fi
        if [[ -n "$gpu_pairs_file" || "$gpu_repeats" != 1 ]]; then
            emit_pairs | "$build_dir/icp_run" --batch - "$argument"
        else
            echo "gpu_pair_source=$SOURCE"
            echo "gpu_pair_target=$TARGET"
            "$build_dir/icp_run" "$SOURCE" "$TARGET" "$argument"
        fi
    done
fi
