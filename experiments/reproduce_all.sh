#!/bin/bash
trap "exit" INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

FAILED=()
"$SCRIPT_DIR/scripts/synthetic_benchmark/run_all_synthetic.sh" || FAILED+=("synthetic experiments")
"$SCRIPT_DIR/scripts/real_benchmark/run_all_real.sh" || FAILED+=("real-dataset experiments")
python3 "$SCRIPT_DIR/plotting/draw_all.py" || FAILED+=("plotting")

if [ "${#FAILED[@]}" -ne 0 ]; then
    echo "Failed: ${FAILED[*]}" >&2
    exit 1
fi
echo "All figures are in $(cd "$SCRIPT_DIR/.." && pwd)/experiments/graphs/."
