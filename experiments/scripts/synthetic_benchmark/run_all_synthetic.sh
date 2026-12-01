#!/bin/bash
# Runs every synthetic experiment: Fig. 9(a)-(d).
trap "exit" INT TERM

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"$SCRIPT_DIR/fig9a_zipf_y.sh"
"$SCRIPT_DIR/fig9b_zipf_xz.sh"
"$SCRIPT_DIR/fig9c_varying_xyz.sh"
"$SCRIPT_DIR/fig9d_xz_selectivity.sh"
