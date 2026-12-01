#!/bin/bash
# Runs every real-dataset experiment: Fig. 8, 12 (TPC-H, TPC-DS), 16 and 17.
trap "exit" INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCRIPTS=(
    "fig8_real_dataset.sh"
    "fig12_tpch.sh"
    "fig12_tpcds.sh"
    "fig16_tpch_multiway.sh"
    "fig17_join_aggregate.sh"
)

FAILED=()
for SCRIPT in "${SCRIPTS[@]}"; do
    echo "===== ${SCRIPT}"
    "$SCRIPT_DIR/$SCRIPT" || FAILED+=("$SCRIPT")
done

if [ "${#FAILED[@]}" -ne 0 ]; then
    echo "Failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "All real-dataset experiments completed."
