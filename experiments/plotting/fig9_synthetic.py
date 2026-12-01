"""Fig. 9: join-project latency on synthetic datasets (|R| = |S| = 1M).

Draws the four panels as separate graphs. Results:
<results>/synthetic/RS_1million/<sweep>/<method>.out
(scripts/synthetic_benchmark/fig9{a,b,c,d}_*.sh).
"""
import numpy as np

from plot_common import (SINGLE_COL_W, end_y_axis_at_tick, parse_args, plt, print_table,
                         save_figure, set_paper_style)
from parsing_synthetic import parse_gpu_Classical, parse_gpu_GJP, parse_gpu_HGEMM, parse_gpu_TCUDB

# (output name, parsing type / swept parameter, result folder, tick label size)
PANELS = [
    ("fig9a_zipf_y", "zipf_y", "varying_zipf_y", 5.5),
    ("fig9b_zipf_xz", "zipf_xz", "varying_zipf_xz", 5.5),
    ("fig9c_varying_xyz", "xyz", "varying_xyz", 5.5),
    ("fig9d_xz_selectivity", "xz_filter_selectivity", "varying_xz_filter_selectivity", 4),
]

# Room above the largest latency so its marker is not cut off; the y-axis then
# ends at the next tick.  The legend sits above the axes and needs no room.
TOP_MARGIN = 0.03

# (legend, color, marker)
METHODS = [
    ("PHJ-TR w/ dedup.", "#bcbd22", "o"),
    ("TCUDB w/ mapping", "#1f77b4", "^"),
    ("Tensor Core-based MM", "#ff7f0e", "s"),
    ("GJP", "#A05195", "D"),
]


def collect(folder, parsing_type, sweep):
    """folder: the RS_1million result directory, with one sub-directory per
    sweep holding <method>.out."""
    def path(method):
        return f"{folder}/{sweep}/{method}.out"

    phj = parse_gpu_Classical(path("phj_tr"), parsing_type) or {}
    tcudb, _ = parse_gpu_TCUDB(path("tcudb"), parsing_type)
    tcudb = tcudb or {}
    hgemm = parse_gpu_HGEMM(path("tensor_core_mm"), parsing_type) or {}
    gjp = parse_gpu_GJP(path("gjp"), parsing_type) or {}

    points = sorted({key for parsed in (phj, tcudb, hgemm, gjp)
                     for key in parsed if key is not None})

    def total(parsed, *fields):
        return [sum(parsed[p]["median"][f] for f in fields) if p in parsed else np.nan
                for p in points]

    def gjp_total():
        """Mapping + CSR + cost model, then the selected engine. When the selector
        picks Classical, the point is the selector's cost-model time plus the PHJ-TR
        materialization + dedup that the GJP binary runs for it."""
        out = []
        for p in points:
            if p not in gjp:
                out.append(np.nan)
            elif gjp[p].get("chosen_algorithm") == "Classical":
                out.append(gjp[p]["median"]["cost_model_breakdown_total"]
                           + gjp[p]["median"]["join_project_time"])
            else:
                out.append(gjp[p]["median"]["mapping_csr_cost_model"]
                           + gjp[p]["median"]["join_project_time"])
        return out

    return points, {
        "PHJ-TR w/ dedup.": total(phj, "classical_time"),
        "TCUDB w/ mapping": total(tcudb, "mapping", "TCUDB_time"),
        "Tensor Core-based MM": total(hgemm, "mapping", "HGEMM_join_proj"),
        "GJP": gjp_total(),
    }


def format_sci_no_plus(val):
    return f"{val:.0e}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")


def set_x_ticks(ax, parsing_type, points, x):
    if parsing_type == "xyz":
        ax.set_xlabel(r"$|X| = |Y| = |Z|$", fontweight="bold", labelpad=3)
        ticks = [(x[i], format_sci_no_plus(v)) for i, v in enumerate(points)
                 if v in {1e3, 1e4, 1e5, 1e6}]
    elif parsing_type in ("zipf_y", "zipf_xz"):
        ax.set_xlabel("Zipf factor", fontweight="bold", labelpad=3)
        ticks = [(x[i], f"{v:g}") for i, v in enumerate(points) if (float(v) * 2).is_integer()]
    else:
        ax.set_xlabel("selectivity", fontweight="bold", labelpad=3)
        ticks = [(x[i], str(v)) for i, v in enumerate(points)]
    ax.set_xticks([pos for pos, _ in ticks])
    ax.set_xticklabels([label for _, label in ticks])


def plot(name, parsing_type, points, latency, tick_size, out_dir):
    set_paper_style(**{"axes.labelsize": 5.5, "xtick.labelsize": tick_size,
                       "ytick.labelsize": tick_size})
    fig, ax = plt.subplots(figsize=(SINGLE_COL_W / 2, SINGLE_COL_W / 2), dpi=600)
    x = np.arange(len(points), dtype=float)

    for legend, color, marker in METHODS:
        ax.plot(x, latency[legend], marker=marker, markersize=3,
                markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.5,
                linewidth=0.5, color=color, label=legend)

    set_x_ticks(ax, parsing_type, points, x)
    ax.set_ylabel("Latency (ms)", fontweight="bold", labelpad=1)
    peak = np.nanmax([np.nanmax(np.asarray(v, dtype=float)) for v in latency.values()])
    end_y_axis_at_tick(ax, nbins=6, top=peak * (1 + TOP_MARGIN))

    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.tick_params(axis="x", which="major", bottom=True, top=False, pad=1)
    ax.tick_params(axis="y", pad=1)
    ax.grid(axis="y", linestyle=":", linewidth=0.4, color="0.7", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)

    plt.tight_layout()
    # Added after the layout so the axes keep their size; the saved bounding box
    # grows to include the legend.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, columnspacing=0.8,
              borderpad=0.25, handlelength=1.2, handletextpad=0.4)
    save_figure(fig, out_dir, name)


def draw(folder, out_dir):
    """folder: the RS_1million result directory (see collect). Returns the saved
    figure names."""
    drawn = []
    for name, parsing_type, sweep, tick_size in PANELS:
        points, latency = collect(folder, parsing_type, sweep)
        if not points:
            print(f"{name}: no results under {folder}/{sweep}")
            continue
        print_table(f"{name} latency (ms)", [f"{p:g}" for p in points],
                    [(legend, latency[legend]) for legend, _, _ in METHODS])
        plot(name, parsing_type, points, latency, tick_size, out_dir)
        drawn.append(name)
    return drawn


def main(argv=None):
    args = parse_args(__doc__, argv)
    draw(f"{args.results}/synthetic/RS_1million", args.out)


if __name__ == "__main__":
    main()
