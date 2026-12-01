#!/bin/bash
trap "exit" INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

PREFIX="varying_zipf_xz"
SUB_DIR="synthetic/RS_1million"
EXPR_RESULTS_DIR="$HOME/experiments/results/${SUB_DIR}"

R_size=1000000
S_size=1000000
X=10000
Y=10000
Z=10000
zipf_x=0
zipf_y=0
zipf_z=0

T=5

if [ ! -d "$EXPR_RESULTS_DIR/${PREFIX}" ]; then
    mkdir -p "$EXPR_RESULTS_DIR/${PREFIX}"
fi

run_expr_varying_zipf_xz() {
    local METHOD="$1"       # gjp, phj_tr, tcudb or tensor_core_mm
    local PREFIX="$2"       # ex) varying_zipf_xz

    method_command join_project "$METHOD" || exit 1
    local OUTPUT_FILE="$EXPR_RESULTS_DIR/${PREFIX}/${METHOD}.out"

    if [ -f "${OUTPUT_FILE}" ]; then
        echo "Removing existing output file: ${OUTPUT_FILE}"
        rm "${OUTPUT_FILE}"
    fi

    for zipf in $(seq 0.0 0.25 4.0); do
        
        zipf_x=$zipf
        zipf_z=$zipf

        {
            echo ""
            echo "${COMMAND[*]} --R_size=$R_size --S_size=$S_size --X_cardinality=$X --Y_cardinality=$Y --Z_cardinality=$Z --t=$T --zipf_x=$zipf_x --zipf_y=$zipf_y --zipf_z=$zipf_z"
            echo "input parameters:"
            echo "R_SIZE=$R_size"
            echo "S_SIZE=$S_size"
            echo "X_SIZE=$X"
            echo "Y_SIZE=$Y"
            echo "Z_SIZE=$Z"
            echo "zipf_x=$zipf_x"
            echo "zipf_y=$zipf_y"
            echo "zipf_z=$zipf_z"
        } >> "$OUTPUT_FILE"

        echo "Running ${METHOD} with --R_size=$R_size --S_size=$S_size --X_cardinality=$X --Y_cardinality=$Y --Z_cardinality=$Z --t=$T --zipf_x=$zipf_x --zipf_y=$zipf_y --zipf_z=$zipf_z"
        timeout 180 "${COMMAND[@]}" --R_size=$R_size --S_size=$S_size --X_cardinality=$X --Y_cardinality=$Y --Z_cardinality=$Z --t=$T \
                            --zipf_x=$zipf_x --zipf_y=$zipf_y --zipf_z=$zipf_z >> "$OUTPUT_FILE" 2>&1

    done
    echo ""
}

# ==============================================================================
# Fig. 9(b): varying Zipf factors on x and z
# ==============================================================================
# Tensor Core-based MM
run_expr_varying_zipf_xz "tensor_core_mm" ${PREFIX}

# TCUDB w/ mapping
run_expr_varying_zipf_xz "tcudb" ${PREFIX}

# PHJ-TR w/ deduplication
run_expr_varying_zipf_xz "phj_tr" ${PREFIX}

# GJP
run_expr_varying_zipf_xz "gjp" ${PREFIX}
