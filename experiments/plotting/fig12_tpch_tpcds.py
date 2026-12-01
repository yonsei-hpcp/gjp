"""Fig. 12: join-project latency on TPC-H (left) and TPC-DS (right), SF10.

Draws the two halves as separate graphs. Results:
<results>/real_dataset/TPC_H_SF10_largebin_opt/<folder>/<method>.out and
<results>/real_dataset/TPC_DS_SF10_selected_domain_largebin_opt/<folder>/<method>.out
(scripts/real_benchmark/fig12_tpch.sh, fig12_tpcds.sh).
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from plot_common import (
    SINGLE_COL_W,
    draw_grouped_bars,
    end_y_axis_at_tick,
    has_results,
    parse_args,
    plt,
    print_table,
    save_figure,
    set_paper_style,
    style_axes,
)
from parsing_join_project import (
    cudf_latency,
    gjp_latency,
    parse_gpu_Classical,
    parse_gpu_cuDF,
    parse_gpu_GJP,
    parse_gpu_TCUDB,
    phj_tr_latency,
    RESULT_FILES,
    tcudb_latency,
)

# (result folder, projected domain, joined tables). Each join has a Low and a
# High projected-domain variant, labeled as in the paper.
TPCH_QUERIES = [
    ("low_Customer_C1_q3_q18_segment_year", "Low", ("Customer", "Orders")),
    ("large_Customer_C2_q18_customer_order", "High", ("Customer", "Orders")),
    ("low_Orders_Q1_orders_lineitem_priority_shipmode", "Low", ("Orders", "Lineitem")),
    ("large_Orders_O2_q7_q8_customer_supplier", "High", ("Orders", "Lineitem")),
    ("low_Supplier_S2_q7_supplier_nation_year", "Low", ("Supplier", "Lineitem")),
    ("large_Supplier_Q3_lineitem_supplier_part_nation", "High", ("Supplier", "Lineitem")),
    ("low_Part_P1_q14_type_discount", "Low", ("Part", "Lineitem")),
    ("large_Part_Q13_lineitem_part_supp_brand", "High", ("Part", "Lineitem")),
    ("low_PartSupp_PS1_q9_supplier_year", "Low", ("PartSupp", "Lineitem")),
    ("large_PartSupp_PS0_q9_supplycost_quantity", "High", ("PartSupp", "Lineitem")),
]

TPCDS_QUERIES = [
    ("SSCS_Low_store_shipmode", "Low", ("StoreSales", "CatalogSales")),
    ("SSCS_Large_ticket_order", "High", ("StoreSales", "CatalogSales")),
    ("CSINV_Low_shipmode_warehouse", "Low", ("CatalogSales", "Inventory")),
    ("CSINV_Large_order_quantity", "High", ("CatalogSales", "Inventory")),
]

METHODS = [
    ("cuDF", "#C44E52"),
    ("PHJ-TR w/ dedup.", "#4C72B0"),
    ("TCUDB w/ mapping", "#55A868"),
    ("GJP", "#A05195"),
]


def row_label(query):
    _, domain, tables = query
    return f"{'-'.join(tables)} {domain}"


def collect(folder, queries):
    benchmarks = [name for name, _, _ in queries]
    phj = parse_gpu_Classical(benchmarks, folder, RESULT_FILES["phj_tr"])
    cudf = parse_gpu_cuDF(benchmarks, folder, RESULT_FILES["cudf"])
    tcudb, _ = parse_gpu_TCUDB(benchmarks, folder, RESULT_FILES["tcudb"])
    gjp = parse_gpu_GJP(benchmarks, folder, RESULT_FILES["gjp"])

    for benchmark in benchmarks:
        if benchmark in gjp:
            print(f"{benchmark}: GJP chose {gjp[benchmark].get('chosen_algorithm', 'N/A')}")

    return {
        "cuDF": [cudf_latency(cudf, b, True) for b in benchmarks],
        "PHJ-TR w/ dedup.": [phj_tr_latency(phj, b, False) for b in benchmarks],
        "TCUDB w/ mapping": [tcudb_latency(tcudb, b) for b in benchmarks],
        "GJP": [gjp_latency(gjp, b) for b in benchmarks],
    }


def label_joins(ax, x, queries):
    """Two-level x labels: the projected domain (Low/High) under each bar group,
    and the joined tables under each Low/High pair, separated by vertical lines
    below the axis."""
    ax.set_xticks(x)
    ax.set_xticklabels([domain for _, domain, _ in queries])
    below = blended_transform_factory(ax.transData, ax.transAxes)
    fig = ax.figure

    starts = [i for i in range(len(queries)) if i == 0 or queries[i][2] != queries[i - 1][2]]
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(queries)
        center = (x[start] + x[end - 1]) / 2.0
        first, second = queries[start][2]
        ax.text(center, 0, f"{first} $\\bowtie$ {second}", ha="center", va="top",
                transform=below + ScaledTranslation(0, -12 / 72, fig.dpi_scale_trans))

    # Separators reach 20 pt below the axis, through both label levels.
    depth = (20 / 72) / (ax.get_position().height * fig.get_figheight())
    step = x[1] - x[0] if len(x) > 1 else 1.0
    boundaries = [x[s] - step / 2.0 for s in starts] + [x[-1] + step / 2.0]
    ax.set_xlim(boundaries[0], boundaries[-1])
    for boundary in boundaries:
        ax.add_line(Line2D([boundary, boundary], [0, -depth], color="black", linewidth=0.4,
                           clip_on=False, transform=below))


def plot_tpch(latency, out_dir):
    set_paper_style()
    fig, ax = plt.subplots(figsize=(2 * SINGLE_COL_W, SINGLE_COL_W * 0.62), dpi=600)
    x = np.arange(len(TPCH_QUERIES), dtype=float) * len(METHODS)
    draw_grouped_bars(ax, x, [(name, latency[name], color) for name, color in METHODS],
                      bar_width=0.3)

    ax.set_xlabel("Projected domain / Joined tables", fontweight="bold", labelpad=13)
    ax.set_ylabel("Total latency (ms)", fontweight="bold", labelpad=1)
    end_y_axis_at_tick(ax, nbins=6)
    label_joins(ax, x, TPCH_QUERIES)
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3,
              columnspacing=0.8, borderpad=0.25, handlelength=1.2, handletextpad=0.4)
    save_figure(fig, out_dir, "fig12_tpch")


def plot_tpcds(latency, out_dir):
    set_paper_style()
    fig, ax = plt.subplots(
        figsize=(max(2 * SINGLE_COL_W, 1.2 * len(TPCDS_QUERIES)), SINGLE_COL_W * 0.62),
        dpi=600)
    x = np.arange(len(TPCDS_QUERIES), dtype=float) * len(METHODS)
    draw_grouped_bars(ax, x, [(name, latency[name], color) for name, color in METHODS],
                      bar_width=0.3)

    ax.set_xlabel("Projected domain / Joined tables", fontweight="bold", labelpad=13)
    ax.set_ylabel("Total latency (ms)", fontweight="bold", labelpad=1)
    end_y_axis_at_tick(ax, nbins=6)
    label_joins(ax, x, TPCDS_QUERIES)
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=len(METHODS),
              columnspacing=0.8, borderpad=0.25, handlelength=1.2, handletextpad=0.4)
    save_figure(fig, out_dir, "fig12_tpcds")


def draw(tpch_folder, tpcds_folder, out_dir):
    """Result directories of fig12_tpch.sh and fig12_tpcds.sh. Returns the saved
    figure names."""
    drawn = []
    tpch = collect(tpch_folder, TPCH_QUERIES)
    if has_results("fig12_tpch", tpch):
        print_table("Fig. 12 TPC-H latency (ms)", [row_label(q) for q in TPCH_QUERIES],
                    [(name, tpch[name]) for name, _ in METHODS])
        plot_tpch(tpch, out_dir)
        drawn.append("fig12_tpch")

    tpcds = collect(tpcds_folder, TPCDS_QUERIES)
    if has_results("fig12_tpcds", tpcds):
        print_table("Fig. 12 TPC-DS latency (ms)",
                    [row_label(q) for q in TPCDS_QUERIES],
                    [(name, tpcds[name]) for name, _ in METHODS])
        plot_tpcds(tpcds, out_dir)
        drawn.append("fig12_tpcds")
    return drawn


def main(argv=None):
    args = parse_args(__doc__, argv)
    real = f"{args.results}/real_dataset"
    draw(f"{real}/TPC_H_SF10_largebin_opt",
         f"{real}/TPC_DS_SF10_selected_domain_largebin_opt", args.out)


if __name__ == "__main__":
    main()
