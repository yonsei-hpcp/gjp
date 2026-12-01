#!/bin/bash

HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../" && pwd)"
BIN="${GJP_BIN:-$HOME/build/bin}"

export HOME BIN

method_command() {
    local experiment="$1"
    local method="$2"
    case "$method" in
        cudf)
            COMMAND=("$BIN/cudf_$experiment") ;;
        cudf_immediate | cudf_final | cudf_opt)
            COMMAND=("$BIN/cudf_$experiment" "--dedup=${method#cudf_}") ;;
        phj_tr_immediate | phj_tr_final | phj_tr_opt)
            COMMAND=("$BIN/gjp_$experiment" "--method=phj_tr" "--dedup=${method#phj_tr_}") ;;
        *)
            COMMAND=("$BIN/gjp_$experiment" "--method=$method") ;;
    esac
    if [ ! -x "${COMMAND[0]}" ]; then
        echo "Missing executable: ${COMMAND[0]}" >&2
        if [[ "$method" == cudf* ]]; then
            echo "Run third_party/prepare_libcudf.sh, then build with the cudf CMake preset (README.md)." >&2
        else
            echo "Build it with CMake first (README.md)." >&2
        fi
        return 1
    fi
}
