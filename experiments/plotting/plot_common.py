"""Shared setup for the figure scripts: paths, command-line options, paper
style and figure saving."""
import argparse
import os

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")
DEFAULT_GRAPH_DIR = os.path.join(REPO_ROOT, "experiments", "graphs")

SINGLE_COL_W = 246 / 72  # inch

METRICS = "median"

def parse_args(description, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--results",
        help="root of the experiment results (default: experiments/results)",
    )
    parser.add_argument(
        "--out",
        help="directory for the generated graphs (default: experiments/graphs)",
    )
    args = parser.parse_args(argv)
    if args.results is None:
        args.results = DEFAULT_RESULTS_DIR
    if args.out is None:
        args.out = DEFAULT_GRAPH_DIR
    return args


def set_paper_style(**overrides):
    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",

        "font.size": 5,
        "axes.labelsize": 5,
        "axes.titlesize": 6.5,
        "xtick.labelsize": 5,
        "ytick.labelsize": 5,
        "legend.fontsize": 5,

        "axes.linewidth": 0.5,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",

        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,

        "patch.linewidth": 0.5,

        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "black",
        "legend.framealpha": 1.0,

        "figure.dpi": 600,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.01,
    }
    style.update(overrides)
    plt.rcParams.update(style)


def style_axes(ax):
    ax.tick_params(axis="y", pad=1)
    ax.grid(axis="y", linestyle=":", linewidth=0.4, color="0.82", zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.5)
    ax.spines["bottom"].set_linewidth(0.5)


def end_y_axis_at_tick(ax, nbins=6, top=None):
    """Starts the y-axis at 0 and ends it at the first tick at or above the data
    (or `top`), so the topmost tick carries a label.  Call it after the data is
    drawn."""
    if top is None:
        top = ax.dataLim.y1
    if not np.isfinite(top) or top <= 0:
        return
    locator = MaxNLocator(nbins=nbins)
    ax.yaxis.set_major_locator(locator)
    ticks = locator.tick_values(0, top)
    end = min(t for t in ticks if t >= top * (1 - 1e-9))
    ax.set_ylim(0, end)
    ax.set_yticks([t for t in ticks if 0 <= t <= end])


def save_figure(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white", pad_inches=0.01)
    print(f"Saved {path}")
    plt.close(fig)


def draw_grouped_bars(ax, x, series, bar_width):
    """Draw one bar per series at each x. series: list of (label, values,
    color). A missing value (failed run) is marked with a red x on the
    baseline."""
    num_bars = len(series)
    offsets = (np.arange(num_bars) - (num_bars - 1) / 2.0) * bar_width
    for (label, values, color), offset in zip(series, offsets):
        values = np.asarray(values, dtype=float)
        ax.bar(x + offset, values, bar_width, label=label, color=color,
               edgecolor="black", linewidth=0.4, zorder=2)
        for xpos, v in zip(x + offset, values):
            if not np.isfinite(v):
                ax.text(xpos, 0, "x", color="red", ha="center", va="bottom",
                        fontsize=4, zorder=3)


def result_file(result_output_folder, benchmark, file_name):
    """<result_output_folder>/<benchmark>/<file_name>."""
    return os.path.join(result_output_folder, benchmark, file_name)


def value(parsed, benchmark, field, metrics=METRICS):
    """parsed[benchmark][metrics][field], or NaN when any level is missing."""
    benchmark_data = parsed.get(benchmark) if parsed is not None else None
    if not benchmark_data:
        return np.nan
    metrics_data = benchmark_data.get(metrics)
    if not metrics_data:
        return np.nan
    return metrics_data.get(field, np.nan)


def has_results(name, latency):
    """False (and a note) when no method has any value, e.g. not run yet."""
    if any(np.isfinite(np.asarray(v, dtype=float)).any() for v in latency.values()):
        return True
    print(f"{name}: no results found, skipped")
    return False


def print_table(title, row_labels, columns):
    """columns: list of (header, values) with one value per row label."""
    print(f"\n{title}")
    width = max(len(label) for label in row_labels) + 2
    col = max([12] + [len(name) + 2 for name, _ in columns])
    header = f"{'':<{width}}" + "".join(f"{name:>{col}}" for name, _ in columns)
    print(header)
    print("-" * len(header))
    for i, label in enumerate(row_labels):
        cells = "".join(
            f"{v:>{col}.2f}" if np.isfinite(v) else f"{'N/A':>{col}}"
            for v in (values[i] for _, values in columns)
        )
        print(f"{label:<{width}}{cells}")


def print_geomean_speedups(target_name, target, baselines):
    """Geometric-mean speedup of target over each baseline, over the
    workloads where both have a value."""
    target = np.asarray(target, dtype=float)
    print(f"\nGeomean speedup of {target_name} (workloads where both ran):")
    for name, latencies in baselines:
        ratio = np.asarray(latencies, dtype=float) / target
        ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
        if ratio.size:
            print(f"  over {name}: {np.exp(np.mean(np.log(ratio))):.2f}x "
                  f"({ratio.size} workloads)")
        else:
            print(f"  over {name}: N/A")
