#!/usr/bin/env bash
set -euo pipefail

device=$1
case "$device" in
    cpu) binary="${CPU_BUILD_DIR:-build-cpu}/icp_run" ;;
    gpu) binary="${GPU_BUILD_DIR:-build-gpu}/icp_run" ;;
    *) exit 2 ;;
esac
source_file=${SOURCE:-data/000001.bin}
target_file=${TARGET:-data/000000.bin}
export ICP_FIXED_ITERATIONS="${ICP_FIXED_ITERATIONS:-1}"
export ICP_ITERATIONS="${ICP_ITERATIONS:-70}"

mkdir -p log
out=$(mktemp -d "log/$device-$(date +%Y%m%d-%H%M%S)-XXXXXX")
printf '\n%s ICP   %s -> %s\n' "${device^^}" "$source_file" "$target_file"
printf 'Iterations=%s  Fixed=%s  Benchmark=%s\n' \
    "$ICP_ITERATIONS" "$ICP_FIXED_ITERATIONS" "${ICP_BENCHMARK:-0}"
printf 'Logs: %s\nBuilding %s ...\n' "$out" "$binary"

# Capture make itself, including errors before the build runner starts.
log="$out/build.log"
trap 'echo "Failed. See $log" >&2; tail -n 12 "$log" >&2' ERR
env ICP_LOG_CAPTURED=1 make "$device" RUN=0 >"$log" 2>&1

methods=(brute-force tiled voxel-grid kd-tree)
logs=()
for method in "${methods[@]}"; do
    argument=$method
    if [[ $device == gpu ]]; then
        argument=cuda-$method
        if [[ $method == brute-force ]]; then
            argument=cuda-naive
        fi
    fi
    log="$out/$method.log"
    logs+=("$log")
    printf '[%d/%d] %-12s ... ' "${#logs[@]}" "${#methods[@]}" "$method"
    printf 'Command: env ICP_FIXED_ITERATIONS=%q ICP_ITERATIONS=%q ICP_BENCHMARK=%q %q %q %q %q\n' \
        "$ICP_FIXED_ITERATIONS" "$ICP_ITERATIONS" "${ICP_BENCHMARK:-0}" \
        "$binary" "$source_file" "$target_file" "$argument" >"$log"
    "$binary" "$source_file" "$target_file" "$argument" >>"$log" 2>&1
    printf 'done\n'
done

trap - ERR
awk '
    FNR == 1 {
        name = FILENAME
        sub(/^.*\//, "", name)
        sub(/\.log$/, "", name)
        method[++n] = name
    }
    /^run_icp_time_ms=/ { split($0, a, "="); ms[n] = a[2] }
    /^iterations=/ {
        split($0, a, /[= ]/)
        count[n] = a[2]
        converged[n] = a[4]
        if (a[5] == "inliers") {
            inliers[n] = a[6]
            rmse[n] = a[8]
        }
    }
    /^T_target_source:$/ { row = 1; next }
    row {
        pose[n, row] = sprintf("  %13.7f %13.7f %13.7f %13.7f", $1, $2, $3, $4)
        if (++row > 4) row = 0
    }
    END {
        for (i = 1; i <= n; i++) {
            if (ms[i] == "" || count[i] == "" || converged[i] == "" ||
                pose[i, 4] == "") {
                print "Incomplete output in " ARGV[i] > "/dev/stderr"
                exit 1
            }
        }
        printf "\n%-13s %15s %10s %11s", "Method", "runICP (ms)", "Updates", "Converged"
        if (1 in rmse) printf " %10s %12s", "Inliers", "RMSE (m)"
        print ""
        for (i = 1; i <= n; i++) {
            printf "%-13s %15.3f %10d %11s", method[i], ms[i], count[i],
                (converged[i] ? "yes" : "no")
            if (i in rmse) printf " %10d %12.6f", inliers[i], rmse[i]
            print ""
        }
        print "\nFinal transforms  (source -> target)"
        for (i = 1; i <= n; i++) {
            print "\n" method[i]
            for (j = 1; j <= 4; j++) print pose[i, j]
        }
    }
' "${logs[@]}"
printf '\nFull logs: %s/\n' "$out"
