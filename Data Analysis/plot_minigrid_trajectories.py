"""Plot 100 frequency-weighted trajectories per agent from routes.csv.

    python "Data Analysis/plot_minigrid_trajectories.py" "Data Analysis/figures/nominal_200ep_42_cpu"

Pass the run directory or its routes.csv. Requires only NumPy and Matplotlib.
Add --report for an SVG and PDF with a large legend beside the grid.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLORS = {
    "Unregularized": "#EDBC17",
    "Policy entropy": "#F47916",
    "State + policy entropy": "#82198B",
}


def read_routes(path):
    groups = {method: {} for method in COLORS}
    totals = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            group = groups[row["method"]]
            cells = tuple(map(tuple, json.loads(row["ordered_cells"])))
            count = int(row["episodes"])
            if not cells or cells in group or count <= 0:
                raise ValueError(f"Invalid route on line {stream.line_num}")
            group[cells] = count
            totals.add(int(row["total"]))
    if len(totals) != 1 or any(sum(g.values()) not in totals for g in groups.values()):
        raise ValueError("Expected complete route counts with equal totals for all three methods")
    return groups, totals.pop()


def percent_paths(counts):
    """Pick one actual path per percentage point of the empirical distribution."""
    # Group similar paths by shared prefixes. Take the midpoint of each
    # percentile, keeping rare routes in the distribution before rounding.
    paths = sorted(counts)
    cumulative = np.cumsum([counts[path] for path in paths])
    midpoints = (np.arange(100) + .5) * cumulative[-1] / 100
    return [paths[i] for i in np.searchsorted(cumulative, midpoints, side="right")]


def plot(groups, total, output, report=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 7.4))
    ax.set(xlim=(.5, 8.5), ylim=(8.5, .5), aspect="equal")
    ax.set_xticks(np.arange(.5, 9))
    ax.set_yticks(np.arange(.5, 9))
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.set_axisbelow(True)
    ax.grid(color="#DFE4EA", linewidth=.65)
    for spine in ax.spines.values():
        spine.set_color("#AAB4C0")

    # Offsets separate coincident lines inside cells. Sampling above is deterministic.
    rng = np.random.default_rng(42)
    lines = []
    for (method, color), lane in zip(COLORS.items(), (-.17, 0, .17)):
        for path in percent_paths(groups[method]):
            xy = np.asarray(path, dtype=int)
            offsets = rng.uniform(-.18, .18, (9, 9, 2)) + [-lane, lane]
            offsets[1, 1] = offsets[8, 8] = 0
            lines.append((xy + offsets[xy[:, 0], xy[:, 1]], color))
    # Interleave colors so the last method cannot hide the other two.
    for i in rng.permutation(len(lines)):
        xy, color = lines[i]
        ax.plot(*xy.T, color=color, alpha=.17, lw=1.25, solid_joinstyle="round")
    ax.scatter(1, 1, marker=">", color="#182C42", s=220, edgecolor="white", zorder=4)
    ax.scatter(8, 8, marker="*", color="#008549", s=450, edgecolor="white", zorder=4)
    if report:
        from matplotlib.lines import Line2D

        fig.set_size_inches(8.5, 6.55)
        ax.set_position([.02, .025, .636, .825])
        fig.suptitle("Routes through the empty MiniGrid", y=.977, fontsize=22, weight="bold")
        fig.text(.5, .902, f"1 line = 1% of {total:,} episodes per method",
                 ha="center", va="center", fontsize=17, color="#202832")
        # Match the report's shorthand while retaining the original CSV method key.
        labels = {"State + policy entropy": "State entropy"}
        handles = [Line2D([], [], color=color, lw=5, label=labels.get(name, name))
                   for name, color in COLORS.items()]
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.028, .5),
                  frameon=False, fontsize=20, handlelength=1.5, handletextpad=.6,
                  borderaxespad=0, borderpad=.15, labelspacing=.35)
        # Embed the lettering to keep its metrics stable during LaTeX conversion.
        with matplotlib.rc_context({"svg.fonttype": "path", "pdf.fonttype": 42}):
            for ext in ("svg", "pdf"):
                target = output / f"nominal_trajectories_legend.{ext}"
                fig.savefig(target)
                print(f"Saved {target}")
        plt.close(fig)
        return
    ax.set_title("Routes through the empty MiniGrid", fontsize=17, weight="bold", pad=29)
    ax.text(.5, 1.018, f"One line per 1% of episodes",
            transform=ax.transAxes, ha="center", fontsize=12, color="#202832")
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        for ext in ("png", "svg"):
            target = output / f"nominal_trajectories.{ext}"
            fig.savefig(target, dpi=300, bbox_inches="tight")
            print(f"Saved {target}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Run directory or routes.csv")
    parser.add_argument("--report", action="store_true", help="Export a report figure with a side legend")
    args = parser.parse_args()
    source = args.source
    path = source / "routes.csv" if source.is_dir() else source
    groups, total = read_routes(path)
    plot(groups, total, path.parent, report=args.report)
