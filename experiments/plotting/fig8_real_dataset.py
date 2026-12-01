"""Fig. 8: join-project latency on 12 real-world datasets.

Results: <results>/real_dataset/<Dataset>/<method>.out
(scripts/real_benchmark/fig8_real_dataset.sh).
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

# Result folder -> x-axis label, in plotting order.
DATASETS = [
    ("Amazon", "Amazon"),
    ("DBLP", "DBLP"),
    ("Enron", "Enron"),
    ("HetRec", "HetRec"),
    ("IMDB", "IMDB"),
    ("Jokes", "Jokes"),
    ("MovieLens2", "MovieLens"),
    ("Protein", "Protein"),
    ("Slashdot", "Slashdot"),
    ("Twitter", "Twitter"),
    ("Words", "Words"),
    ("roadNet", "roadNet"),
]

METHODS = [
    ("PHJ-TR w/ dedup.", "#4C72B0"),
    ("cuDF", "#E24A33"),
    ("TCUDB w/ mapping", "#DD8452"),
    ("GJP", "#A05195"),
]

def collect(folder):
    benchmarks = [name for name, _ in DATASETS]
    phj = parse_gpu_Classical(benchmarks, folder, RESULT_FILES["phj_tr"])
    cudf = parse_gpu_cuDF(benchmarks, folder, RESULT_FILES["cudf"])
    tcudb, _ = parse_gpu_TCUDB(benchmarks, folder, RESULT_FILES["tcudb"])
    gjp = parse_gpu_GJP(benchmarks, folder, RESULT_FILES["gjp"])

    for benchmark in benchmarks:
        if benchmark in gjp:
            print(f"{benchmark}: GJP chose {gjp[benchmark].get('chosen_algorithm', 'N/A')}")

    return {
        "PHJ-TR w/ dedup.": [phj_tr_latency(phj, b, True) for b in benchmarks],
        "cuDF": [cudf_latency(cudf, b, False) for b in benchmarks],
        "TCUDB w/ mapping": [tcudb_latency(tcudb, b) for b in benchmarks],
        "GJP": [gjp_latency(gjp, b) for b in benchmarks],
    }


def plot(latency, out_dir):
    set_paper_style(**{
        "font.size": 7,
        "axes.labelsize": 5.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5,
        "legend.fontsize": 5.5,
    })
    fig, ax = plt.subplots(figsize=(2 * SINGLE_COL_W, SINGLE_COL_W * 0.3), dpi=600)

    x = np.arange(len(DATASETS), dtype=float) * len(METHODS)
    draw_grouped_bars(ax, x, [(name, latency[name], color) for name, color in METHODS],
                      bar_width=0.3)

    ax.set_xlabel("Benchmarks", fontweight="bold", labelpad=3)
    ax.set_ylabel("Latency (ms)", fontweight="bold", labelpad=1)
    end_y_axis_at_tick(ax, nbins=5)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in DATASETS])
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=4,
              columnspacing=0.8, borderpad=0.25, handlelength=1.2, handletextpad=0.4)
    save_figure(fig, out_dir, "fig8_real_dataset")


def draw(folder, out_dir):
    """folder: the real_dataset result directory. Returns the saved figure names."""
    latency = collect(folder)
    if not has_results("fig8_real_dataset", latency):
        return []
    print_table("Fig. 8 latency (ms)", [label for _, label in DATASETS],
                [(name, latency[name]) for name, _ in METHODS])
    print_geomean_speedups("GJP", latency["GJP"],
                           [(name, latency[name]) for name, _ in METHODS if name != "GJP"])
    plot(latency, out_dir)
    return ["fig8_real_dataset"]


def main(argv=None):
    args = parse_args(__doc__, argv)
    draw(f"{args.results}/real_dataset", args.out)


if __name__ == "__main__":
    main()
