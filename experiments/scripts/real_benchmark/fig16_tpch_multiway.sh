#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

RESULT_DIR="${MULTIWAY_RESULT_DIR:-$HOME/experiments/results/real_dataset/TPC_H_SF10_multiway}"
TPCH_PATH="${TPCH_PATH:-$HOME/datasets/tpch_sf10}"
REPEAT_TIMES="${REPEAT_TIMES:-5}"

# PHJ-TR and cuDF with each deduplication placement (opt = the DP planner).
METHODS=(
    "gjp"
    "phj_tr_immediate"
    "phj_tr_final"
    "phj_tr_opt"
    "tcudb"
    "cudf_immediate"
    "cudf_final"
    "cudf_opt"
)

BENCHMARKS=(
    # --------------------------------------------------------------------------
    # Fig. 16: TPC-H SF10 multi-way join-project (14 plans)
    # --------------------------------------------------------------------------
    # 3-way joins: Q3-L, Q3-R, Q16-L, Q16-R
    "tpch_q3_derived_left"
    "tpch_q3_derived_right"
    "tpch_q16_derived_left"
    "tpch_q16_derived_right"
    # 4-way joins: Q2-O1..O5, Q8-O1..O5
    "tpch_q2_full_derived_o1_left_deep"
    "tpch_q2_full_derived_o2_center_left"
    "tpch_q2_full_derived_o3_balanced"
    "tpch_q2_full_derived_o4_center_right"
    "tpch_q2_full_derived_o5_right_deep"
    "tpch_q8_derived_o1_left_deep"
    "tpch_q8_derived_o2_inner_left"
    "tpch_q8_derived_o3_balanced"
    "tpch_q8_derived_o4_inner_right"
    "tpch_q8_derived_o5_right_deep"
)

run_benchmark() {
    local benchmark="$1"
    local output_dir="$RESULT_DIR/$benchmark"
    mkdir -p "$output_dir"

    for method in "${METHODS[@]}"; do
        method_command multiway "$method" || exit 1
        local output_file="$output_dir/$method.out"

        if [ -f "$output_file" ]; then
            echo "Removing existing output file: $output_file"
            rm -f "$output_file"
        fi

        echo "Running $method on $benchmark -> $output_file"
        "${COMMAND[@]}" \
            --t="$REPEAT_TIMES" \
            --dataset="$benchmark" \
            --path="$TPCH_PATH" \
            >> "$output_file" 2>&1
    done
}

mkdir -p "$RESULT_DIR"
echo "Running selected TPC-H SF10 multiway join-project workloads..."
for benchmark in "${BENCHMARKS[@]}"; do
    run_benchmark "$benchmark"
done
echo "TPC-H SF10 multiway workloads completed."
