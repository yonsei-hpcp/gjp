"""Fig. 17: join-aggregate (SUM) latency on (a) 12 real-world datasets and
(b) 5 TPC-H SF10 workloads.

Draws the two panels as separate graphs. Results:
<results>/real_dataset/other_operators/join_aggregate_sum_avg/<benchmark>/<method>.out
(scripts/real_benchmark/fig17_join_aggregate.sh). Latency = median end_to_end_ms.
"""
import numpy as np

from plot_common import (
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
from parsing_join_aggregate import parse_join_aggregate_results

# Benchmark -> x-axis label.
REAL_WORLD = [
    ("amazon_edges_resource_allocation_sum", "Amazon"),
    ("dblp_resource_allocation_sum", "DBLP"),
    ("enron_resource_allocation_sum", "Enron"),
    ("hetrec_user_bookmark_resource_allocation_sum", "HetRec"),
    ("imdb_resource_allocation_sum", "IMDB"),
    ("jokes_resource_allocation_sum", "Jokes"),
    ("movielens2_resource_allocation_sum", "MovieLens"),
    ("protein_resource_allocation_sum", "Protein"),
    ("slashdot_resource_allocation_sum", "Slashdot"),
    ("twitter_resource_allocation_sum", "Twitter"),
    ("words_nips_resource_allocation_sum", "Words"),
    ("roadNet_resource_allocation_sum", "roadNet"),
]

TPCH = [
    ("tpch_q3_q18_segment_year_order_value_sum", "Customer-Orders"),
    ("tpch_q7_q8_customer_supplier_revenue_sum", "Orders-Lineitem"),
    ("tpch_q7_supplier_nation_year_revenue_sum", "Supplier-Lineitem"),
    ("tpch_q14_promo_revenue_sum", "Part-Lineitem"),
    ("tpch_q9_supplier_year_supplycost_sum", "PartSupp-Lineitem"),
]

# (legend, result file, color)
METHODS = [
    ("cuDF", "cudf.out", "#55A868"),
    ("PHJ-TR+HGB", "phj_tr_hgb.out", "#4C72B0"),
    ("TCUDB w/ mapping", "tcudb.out", "#DD8452"),
    ("GJP", "gjp.out", "#8172B3"),
]


def collect(folder, workloads):
    benchmarks = [name for name, _ in workloads]
    latency = {}
    for legend, file_name, _ in METHODS:
        parsed = parse_join_aggregate_results(benchmarks, folder, file_name)
        latency[legend] = [value(parsed, b, "end_to_end_ms") for b in benchmarks]
    return latency


def plot(workloads, latency, out_dir, name):
    set_paper_style(**{
        "font.size": 6,
        "axes.labelsize": 6,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
    })
    fig, ax = plt.subplots(figsize=(max(6.8, 0.62 * len(workloads)), 2.8), dpi=600)
    x = np.arange(len(workloads), dtype=float)
    draw_grouped_bars(ax, x, [(legend, latency[legend], color) for legend, _, color in METHODS],
                      bar_width=min(0.34, 0.8 / len(METHODS)))

    ax.set_ylabel("End-to-end latency (ms)", fontweight="bold")
    end_y_axis_at_tick(ax, nbins=9)
    ax.set_xlabel("Join-aggregate workload", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in workloads], rotation=35, ha="right")
    style_axes(ax)
    ax.legend(ncol=len(METHODS), loc="upper center", bbox_to_anchor=(0.5, 1.19))
    save_figure(fig, out_dir, name)


def draw(folder, out_dir):
    """folder: the join_aggregate_sum_avg result directory of
    fig17_join_aggregate.sh. Returns the saved figure names."""
    drawn = []
    for name, title, workloads in (
        ("fig17a_real_dataset", "Fig. 17(a) real-world", REAL_WORLD),
        ("fig17b_tpch", "Fig. 17(b) TPC-H", TPCH),
    ):
        latency = collect(folder, workloads)
        if not has_results(name, latency):
            continue
        print_table(f"{title} end-to-end latency (ms)", [label for _, label in workloads],
                    [(legend, latency[legend]) for legend, _, _ in METHODS])
        print_geomean_speedups("GJP", latency["GJP"],
                               [(legend, latency[legend]) for legend, _, _ in METHODS
                                if legend != "GJP"])
        plot(workloads, latency, out_dir, name)
        drawn.append(name)
    return drawn


def main(argv=None):
    args = parse_args(__doc__, argv)
    draw(f"{args.results}/real_dataset/other_operators/join_aggregate_sum_avg", args.out)


if __name__ == "__main__":
    main()
