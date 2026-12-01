"""Fig. 16: multi-way join-project latency on TPC-H SF10 (14 plans).

Results: <results>/real_dataset/TPC_H_SF10_multiway/<benchmark>/<method>.out
(scripts/real_benchmark/fig16_tpch_multiway.sh). Latency = median end_to_end_ms.
"""
import numpy as np

from plot_common import (
    SINGLE_COL_W,
    draw_grouped_bars,
    end_y_axis_at_tick,
    has_results,
    parse_args,
    plt,
    print_geomean_speedups,
    print_table,
    save_figure,
    set_paper_style,
    style_axes,
    value,
)
from parsing_multiway import parse_multiway_results

# Benchmark -> x-axis label.
PLANS = [
    ("tpch_q3_derived_left", "Q3-L"),
    ("tpch_q3_derived_right", "Q3-R"),
    ("tpch_q16_derived_left", "Q16-L"),
    ("tpch_q16_derived_right", "Q16-R"),
    ("tpch_q2_full_derived_o1_left_deep", "Q2-O1"),
    ("tpch_q2_full_derived_o2_center_left", "Q2-O2"),
    ("tpch_q2_full_derived_o3_balanced", "Q2-O3"),
    ("tpch_q2_full_derived_o4_center_right", "Q2-O4"),
    ("tpch_q2_full_derived_o5_right_deep", "Q2-O5"),
    ("tpch_q8_derived_o1_left_deep", "Q8-O1"),
    ("tpch_q8_derived_o2_inner_left", "Q8-O2"),
    ("tpch_q8_derived_o3_balanced", "Q8-O3"),
    ("tpch_q8_derived_o4_inner_right", "Q8-O4"),
    ("tpch_q8_derived_o5_right_deep", "Q8-O5"),
]

# (legend, result file, color). DP = opt.
METHODS = [
    ("TCUDB w/ mapping", "tcudb.out", "#55A868"),
    ("PHJ-TR (Final)", "phj_tr_final.out", "#4C72B0"),
    ("PHJ-TR (Immediate)", "phj_tr_immediate.out", "#DD8452"),
    ("PHJ-TR (DP)", "phj_tr_opt.out", "#E8D07A"),
    ("cuDF (Final)", "cudf_final.out", "#8C8C8C"),
    ("cuDF (Immediate)", "cudf_immediate.out", "#A05195"),
    ("cuDF (DP)", "cudf_opt.out", "#00A6A6"),
    ("GJP", "gjp.out", "#2F4B7C"),
]

def collect(folder):
    benchmarks = [name for name, _ in PLANS]
    latency = {}
    for legend, file_name, _ in METHODS:
        parsed = parse_multiway_results(benchmarks, folder, file_name)
        latency[legend] = [value(parsed, b, "end_to_end_ms") for b in benchmarks]
    return latency


def plot(latency, out_dir):
    set_paper_style()
    fig, ax = plt.subplots(
        figsize=(max(2 * SINGLE_COL_W, 0.50 * len(PLANS)), SINGLE_COL_W * 0.62), dpi=600)
    x = np.arange(len(PLANS), dtype=float) * len(METHODS)
    draw_grouped_bars(ax, x, [(legend, latency[legend], color) for legend, _, color in METHODS],
                      bar_width=0.3)

    ax.set_xlabel("TPC-H derived multi-way chains", fontweight="bold", labelpad=3)
    ax.set_ylabel("End-to-end latency (ms)", fontweight="bold", labelpad=1)
    end_y_axis_at_tick(ax, nbins=6)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in PLANS])
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=len(METHODS),
              columnspacing=0.8, borderpad=0.25, handlelength=1.2, handletextpad=0.4)
    save_figure(fig, out_dir, "fig16_tpch_multiway")


def draw(folder, out_dir):
    """folder: the TPC_H_SF10_multiway result directory. Returns the saved figure
    names."""
    latency = collect(folder)
    if not has_results("fig16_tpch_multiway", latency):
        return []
    print_table("Fig. 16 end-to-end latency (ms)", [label for _, label in PLANS],
                [(legend, latency[legend]) for legend, _, _ in METHODS])
    print_geomean_speedups("GJP", latency["GJP"],
                           [(legend, latency[legend]) for legend, _, _ in METHODS
                            if legend != "GJP"])
    plot(latency, out_dir)
    return ["fig16_tpch_multiway"]


def main(argv=None):
    args = parse_args(__doc__, argv)
    draw(f"{args.results}/real_dataset/TPC_H_SF10_multiway", args.out)


if __name__ == "__main__":
    main()
