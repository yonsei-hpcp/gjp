#!/bin/bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

RESULT_DIR="$HOME/experiments/results/real_dataset/TPC_H_SF10_largebin_opt"
TPCH_PATH="${TPCH_PATH:-$HOME/datasets/tpch_sf10}"
REPEAT_TIMES="${REPEAT_TIMES:-5}"

METHODS=(
    "gjp"
    "phj_tr"
    "tcudb"
    "cudf"
)

run_benchmark() {
    local SUB_DIR="$1"
    local DATASET_ARG="$2"
    local DATASET_PATH="$3"
    local TIMES="$4"

    local OUTPUT_DIR="$RESULT_DIR/$SUB_DIR"
    mkdir -p "$OUTPUT_DIR"

    for METHOD in "${METHODS[@]}"; do
        method_command join_project "$METHOD" || exit 1
        local OUTPUT_FILE="${OUTPUT_DIR}/${METHOD}.out"

        rm -f "$OUTPUT_FILE"

        echo "Running ${METHOD} on ${DATASET_ARG} -> ${OUTPUT_FILE}"
        "${COMMAND[@]}" \
            --t="${TIMES}" \
            --dataset="${DATASET_ARG}" \
            --path="${DATASET_PATH}" \
            >> "$OUTPUT_FILE" 2>&1
    done
}

mkdir -p "$RESULT_DIR"

echo "Running TPC-H SF10 join-project workloads..."

# ==============================================================================
# Fig. 12 (left): TPC-H SF10 join-project, five PK-FK edges x {Low, High}
# projected-domain variants.
# ==============================================================================
# Customer-Orders (C_CUSTKEY = O_CUSTKEY)
run_benchmark "low_Customer_C1_q3_q18_segment_year"  "tpch_q3_q18_segment_year"  "$TPCH_PATH" "$REPEAT_TIMES"
run_benchmark "large_Customer_C2_q18_customer_order" "tpch_q18_customer_order"   "$TPCH_PATH" "$REPEAT_TIMES"

# Orders-Lineitem (O_ORDERKEY = L_ORDERKEY)
run_benchmark "low_Orders_Q1_orders_lineitem_priority_shipmode" "tpch_orders_lineitem_priority_shipmode" "$TPCH_PATH" "$REPEAT_TIMES"
run_benchmark "large_Orders_O2_q7_q8_customer_supplier"  "tpch_q7_q8_customer_supplier"           "$TPCH_PATH" "$REPEAT_TIMES"

# Supplier-Lineitem (S_SUPPKEY = L_SUPPKEY)
run_benchmark "low_Supplier_S2_q7_supplier_nation_year"       "tpch_q7_supplier_nation_year"           "$TPCH_PATH" "$REPEAT_TIMES"
run_benchmark "large_Supplier_Q3_lineitem_supplier_part_nation" "tpch_lineitem_supplier_part_nation"    "$TPCH_PATH" "$REPEAT_TIMES"

# Part-Lineitem (P_PARTKEY = L_PARTKEY)
run_benchmark "low_Part_P1_q14_type_discount"         "tpch_q14_type_discount"            "$TPCH_PATH" "$REPEAT_TIMES"
run_benchmark "large_Part_Q13_lineitem_part_supp_brand" "tpch_lineitem_part_supp_brand"   "$TPCH_PATH" "$REPEAT_TIMES"

# PartSupp-Lineitem ((PS_PARTKEY,PS_SUPPKEY) = (L_PARTKEY,L_SUPPKEY))
run_benchmark "low_PartSupp_PS1_q9_supplier_year"         "tpch_q9_supplier_year"       "$TPCH_PATH" "$REPEAT_TIMES"
run_benchmark "large_PartSupp_PS0_q9_supplycost_quantity" "tpch_q9_supplycost_quantity" "$TPCH_PATH" "$REPEAT_TIMES"

echo "TPC-H SF10 join-project workloads completed."
