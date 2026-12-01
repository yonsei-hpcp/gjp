#!/bin/bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../config.sh"

RESULT_DIR="$HOME/experiments/results/real_dataset/TPC_DS_SF10_selected_domain_largebin_opt"
TPCDS_PATH="${TPCDS_PATH:-$HOME/datasets/tpcDS_SF10}"
REPEAT_TIMES="${REPEAT_TIMES:-5}"

METHODS=(
    "gjp"
    "phj_tr"
    "tcudb"
    "cudf"
)

validate_tpcds_path() {
    local REQUIRED_FILES=(
        "store_sales.dat"
        "catalog_sales.dat"
        "inventory.dat"
        "date_dim.dat"
    )

    for FILE_NAME in "${REQUIRED_FILES[@]}"; do
        if [ ! -f "$TPCDS_PATH/$FILE_NAME" ]; then
            echo "Missing TPC-DS input: $TPCDS_PATH/$FILE_NAME" >&2
            return 1
        fi
    done
}

run_benchmark() {
    local SUB_DIR="$1"
    local DATASET_ARG="$2"
    local TIMES="$3"

    local OUTPUT_DIR="$RESULT_DIR/$SUB_DIR"
    mkdir -p "$OUTPUT_DIR"

    for METHOD in "${METHODS[@]}"; do
        method_command join_project "$METHOD" || exit 1
        local OUTPUT_FILE="${OUTPUT_DIR}/${METHOD}.out"

        rm -f "$OUTPUT_FILE"

        {
            echo "dataset: $DATASET_ARG"
            echo "dataset_path: $TPCDS_PATH"
        } >> "$OUTPUT_FILE"

        echo "Running ${METHOD} on ${DATASET_ARG} -> ${OUTPUT_FILE}"
        if ! "${COMMAND[@]}" \
            --t="${TIMES}" \
            --dataset="${DATASET_ARG}" \
            --path="${TPCDS_PATH}" \
            >> "$OUTPUT_FILE" 2>&1; then
            echo "Benchmark failed: ${METHOD}, ${DATASET_ARG}" >&2
            exit 1
        fi
    done
}

validate_tpcds_path || exit 1
mkdir -p "$RESULT_DIR"

echo "Running selected TPC-DS SF10 low/medium/large workloads..."

# ==============================================================================
# Fig. 12 (right): TPC-DS SF10 FK-FK join-project, two joins x {Low, High}
# projected-domain variants.
# ==============================================================================
# SS-CS: customer FK-FK join after applying d_month_seq 1200..1211 to both sides.
run_benchmark "SSCS_Low_store_shipmode" \
    "tpcds_store_sales_catalog_sales_store_shipmode" "$REPEAT_TIMES"
run_benchmark "SSCS_Large_ticket_order" \
    "tpcds_store_sales_catalog_sales_ticket_order" "$REPEAT_TIMES"

# CS-INV (Q72-derived): catalog sales from 2002 join inventory snapshots from
# matching week_seq values on encoded Y = (item_sk, week_seq).
run_benchmark "CSINV_Low_shipmode_warehouse" \
    "tpcds_catalog_sales_inventory_shipmode_warehouse" "$REPEAT_TIMES"
run_benchmark "CSINV_Large_order_quantity" \
    "tpcds_catalog_sales_inventory_order_quantity" "$REPEAT_TIMES"

echo "Selected TPC-DS SF10 workloads completed."
