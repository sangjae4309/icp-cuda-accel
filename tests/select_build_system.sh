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
