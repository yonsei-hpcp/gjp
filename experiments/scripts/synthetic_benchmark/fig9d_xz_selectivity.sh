#!/bin/bash
trap "exit" INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

PREFIX=${PREFIX:-varying_xz_filter_selectivity}
SUB_DIR="synthetic/RS_1million"
EXPR_RESULTS_DIR="$HOME/experiments/results/${SUB_DIR}"

R_size=1000000
S_size=1000000
X=10000
Y=10000
Z=10000

T=5
TIMEOUT_SEC=180
SELECTIVITIES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)

RUN_HGEMM=${RUN_HGEMM:-1}
RUN_TCUDB=${RUN_TCUDB:-1}
RUN_PHJ_TR=${RUN_PHJ_TR:-1}
RUN_SELECTOR=${RUN_SELECTOR:-1}

mkdir -p "$EXPR_RESULTS_DIR/${PREFIX}"

run_expr_varying_xz_selectivity() {
    local METHOD="$1"       # gjp, phj_tr, tcudb or tensor_core_mm
    local PREFIX_NAME="$2"

    method_command join_project "$METHOD" || exit 1
    local OUTPUT_FILE="$EXPR_RESULTS_DIR/${PREFIX_NAME}/${METHOD}.out"

    if [ -f "${OUTPUT_FILE}" ]; then
        echo "Removing existing output file: ${OUTPUT_FILE}"
        rm "${OUTPUT_FILE}"
    fi

    for selectivity in "${SELECTIVITIES[@]}"; do
        local cmd=(
            "${COMMAND[@]}"
            "--R_size=$R_size"
            "--S_size=$S_size"
            "--X_cardinality=$X"
            "--Y_cardinality=$Y"
            "--Z_cardinality=$Z"
            "--t=$T"
            "--xz_filter_selectivity=$selectivity"
        )

        echo "Running ${METHOD} with --R_size=$R_size --S_size=$S_size --X_cardinality=$X --Y_cardinality=$Y --Z_cardinality=$Z --xz_filter_selectivity=$selectivity"
        {
            echo ""
            printf "%q " "${cmd[@]}"
            echo ""
            echo "input parameters:"
            echo "R_SIZE=$R_size"
            echo "S_SIZE=$S_size"
            echo "X_SIZE=$X"
            echo "Y_SIZE=$Y"
            echo "Z_SIZE=$Z"
            echo "xz_filter_selectivity=$selectivity"
        } >> "$OUTPUT_FILE"
        timeout "$TIMEOUT_SEC" "${cmd[@]}" >> "$OUTPUT_FILE" 2>&1
    done
    echo ""
}

# ==============================================================================
# Fig. 9(d): varying x,z filter selectivity
# ==============================================================================
# Tensor Core-based MM
if [ "$RUN_HGEMM" = "1" ]; then
    run_expr_varying_xz_selectivity "tensor_core_mm" "$PREFIX"
fi

# TCUDB w/ mapping
if [ "$RUN_TCUDB" = "1" ]; then
    run_expr_varying_xz_selectivity "tcudb" "$PREFIX"
fi

# PHJ-TR w/ deduplication
if [ "$RUN_PHJ_TR" = "1" ]; then
    run_expr_varying_xz_selectivity "phj_tr" "$PREFIX"
fi

# GJP
if [ "$RUN_SELECTOR" = "1" ]; then
    run_expr_varying_xz_selectivity "gjp" "$PREFIX"
fi
