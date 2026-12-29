"""Plot the equal-time cost and correlated-drift comparison."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/coherence/validation/fair_cost"
BLUE, RED, GREEN, PURPLE = "#155880", "#b04021", "#007b65", "#775da6"


def table(name):
    return np.genfromtxt(
        DATA / f"{name}.tsv", delimiter="\t", names=True, dtype=None, encoding="utf8"
    )


def finish(fig, name):
    for axis in fig.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce1e3", linewidth=0.65)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8.5
            )
    fig.savefig(HERE / "figures" / name, dpi=180)
    plt.close(fig)


def bounds():
    rows = table("summary")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    fig.suptitle("Fair acquisition cost and temporally correlated visibility", fontsize=14)
    colors = {6: BLUE, 12: RED, 24: GREEN, 48: PURPLE}
    for bins, color in colors.items():
        subset = rows[rows["bins"] == bins]
        left.plot(
            subset["delays"],
            100 * subset["chirp_upper"],
            "o--",
            color=color,
            ms=4,
            label="_nolegend_",
        )
        left.plot(
            subset["delays"],
            100 * subset["tl_continuous_lower"],
            "s-",
            color=color,
            ms=4,
            label=f"{bins} energy bins: TL lower",
        )
    left.axhline(10, color="0.3", ls=":", lw=1.0)
    left.set(
        xlabel="Number of transform-limited delays",
        ylabel="Risk of relative phase error > 10° (%)",
        xticks=[2, 3, 4],
        ylim=(0, 30),
        title="A   Equal wall-clock budget",
    )
    # Show the cost-adjusted six-bin Monte Carlo, including protocols beyond the
    # analytic lower-bound construction.
    drift = table("correlated_drift")
    chosen = drift[drift["case"] == "slow_differential"]
    labels = ["chirp", "TL 2", "TL 3", "TL 4", "TL 6"]
    positions = np.arange(len(labels))
    values = []
    for label in labels:
        name = "chirp" if label == "chirp" else label.lower().replace(" ", "_")
        values.append(
            chosen[chosen["delays"] == (1 if name == "chirp" else int(name[-1]))]["phase_p90_deg"][
                0
            ]
        )
    right.bar(positions, values, color=[GREEN, BLUE, BLUE, BLUE, BLUE], width=0.65)
    right.axhline(10, color="0.3", ls=":", lw=1.0, label="10° target")
    right.set(
        xticks=positions,
        xticklabels=labels,
        ylabel="90th percentile phase error (deg)",
        ylim=(0, 30),
        title="B   Slow differential visibility drift",
    )
    finish(fig, "fig26_fair_cost.png")


def drift():
    rows = table("correlated_drift")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    fig.suptitle("Interleaved unchirped scans under correlated drift", fontsize=14)
    cases = [
        ("stable", "A   Stable visibility"),
        ("slow_differential", "B   Slow differential drift"),
        ("differential_clock", "C   3 fs differential clock rms"),
    ]
    labels = ["chirp", "TL 2", "TL 3", "TL 4", "TL 6"]
    colors = [GREEN, BLUE, BLUE, BLUE, BLUE]
    for axis, (case, title) in zip(axes, cases):
        subset = rows[rows["case"] == case]
        values = []
        for delay in (1, 2, 3, 4, 6):
            values.append(subset[subset["delays"] == delay]["phase_p90_deg"][0])
        positions = np.arange(len(values))
        axis.bar(positions, values, color=colors, width=0.65)
        axis.axhline(10, color="0.3", ls=":", lw=1.0)
        axis.set(
            xticks=positions,
            xticklabels=labels,
            ylabel="p90 phase error (deg)" if axis is axes[0] else None,
            ylim=(0, 45),
            title=title,
        )
    finish(fig, "fig27_correlated_drift.png")


if __name__ == "__main__":
    bounds()
    drift()
