"""Draws every figure (Fig. 8, 9, 12, 16, 17) into one graph directory.

Takes the same options as each figure script (--results, --out) and writes PNG files.
A figure that fails is reported at the end and does not stop the others.
"""
import sys
import traceback

import fig8_real_dataset
import fig9_synthetic
import fig12_tpch_tpcds
import fig16_tpch_multiway
import fig17_join_aggregate
from plot_common import parse_args

FIGURES = [
    fig8_real_dataset,
    fig9_synthetic,
    fig12_tpch_tpcds,
    fig16_tpch_multiway,
    fig17_join_aggregate,
]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parse_args(__doc__, argv)  # reject bad options before drawing anything
    failed = []
    for module in FIGURES:
        print(f"\n===== {module.__name__}")
        try:
            module.main(argv)
        except Exception:
            traceback.print_exc()
            failed.append(module.__name__)
    if failed:
        print(f"\nFailed: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
