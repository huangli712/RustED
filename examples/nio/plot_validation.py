"""Plot the locked challenge separately from the exploratory readout design."""

from pathlib import Path

from separation import COUNT, FLOOR, lower, upper

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, RED, GREEN = "#155880", "#b04021", "#007b65"


def table(name):
    return np.genfromtxt(
        HERE / f"data/coherence/validation/{name}.tsv",
        delimiter="\t",
        names=True,
        dtype=None,
        missing_values="NA",
        encoding="utf8",
    )


def panels(title, names):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.25), layout="constrained")
    fig.suptitle(title, fontsize=14)
    for ax, text in zip(axes, names):
        ax.set_title(text, loc="left", fontsize=11.5, pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce1e3", linewidth=0.65)
    return fig, axes


def finish(fig, name):
    for ax in fig.axes:
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8.5, ncol=1, frameon=False
        )
    fig.savefig(HERE / f"figures/{name}.png", dpi=170)
    plt.close(fig)


def holdout():
    fig, (a, b, c) = panels(
        "Cu M-edge simulation   /   fitting one delay and predicting two more",
        ["a   Test on unseen spectra", "b   Phase error at 120 fs", "c   Population-only controls"],
    )
    trials = table("challenge")
    names = [
        "reference",
        "transfer_150",
        "dephase_100",
        "sweep_15",
        "wings_5",
        "clock_3",
        "spread_16",
        "weak",
    ]
    labels = [
        "Matched",
        "Transfer, 150 fs",
        "Dephasing, 100 fs",
        "Gap drift",
        "5% wings",
        "+3 fs offset",
        "16 fs spread",
        "Weak signal",
    ]
    subset = trials[[list(trials["case"]).index(k) for k in names]]
    pos = np.arange(len(names))
    a.barh(
        pos, 100 * subset["reject"], height=0.6, color=BLUE, label="Rejected by held-out spectra"
    )
    a.scatter(
        100 * np.array(subset["missed_bad"], float),
        pos,
        color=RED,
        s=25,
        zorder=3,
        label="Accepted with error > 10°",
    )
    a.set(xlabel="Fraction of all trials (%)", xlim=(-5, 105))
    a.set_yticks(pos, labels)
    b.barh(
        pos,
        np.array(subset["phase_p90_deg"], float),
        height=0.6,
        color=RED,
        label="90th percentile, all phases",
    )
    b.axvline(10, ls="--", lw=1.3, color="0.28", label="10° target")
    b.set(xlabel="Absolute phase error (deg)", xlim=(0, 42))
    b.set_yticks(pos, labels)
    for ax in (a, b):
        ax.set_ylim(len(pos) - 0.4, -0.6)
    null = trials[np.char.startswith(trials["case"], "population")]
    x = np.arange(4)
    c.bar(x, 100 * null["one_time"], width=0.55, color=BLUE, label="Single-delay independence test")
    c.scatter(
        x,
        100 * null["above_1pct"],
        s=38,
        color=GREEN,
        marker="D",
        label="Joint drift bound above 1%",
    )
    c.set_xticks(x, ["None", "1%", "3%", "1% + mix"])
    c.set(xlabel="Injected pump × arm bias", ylabel="Positive test (%)", ylim=(-5, 105))
    finish(fig, "fig24_validation")


def design():
    fig, (a, b, c) = panels(
        "Relative phase   /   two preparations, six energy bins, balanced exposures",
        [
            "a   Calibrated probe at 120 fs",
            "b   Worst-case risk bounds",
            "c   Flat pump × arm bias",
        ],
    )
    probes = table("template")
    a.plot(
        probes["chirp"],
        1e3 * probes["weak_eigenvalue"],
        "o-",
        color=BLUE,
        ms=4,
        label="Weak eigenvalue per count",
    )
    a.scatter(
        [-1],
        1e3 * probes["weak_eigenvalue"][probes["chirp"] == -1],
        s=70,
        facecolor="white",
        edgecolor=GREEN,
        lw=2,
        zorder=3,
        label="Selected probe",
    )
    a.set(xlabel="Spectral chirp b", ylabel=r"Weak eigenvalue ($\times 10^{-3}$)", ylim=(-0.2, 8.6))
    risk = table("risk")
    rows = risk[(risk["visibility"] == FLOOR) & (risk["counts"] == COUNT)]
    counts = np.sort(np.append(np.linspace(100000, 500000, 201), COUNT))
    mark = [np.searchsorted(counts, COUNT)]
    for n, marker, color in [(2, "^", RED), (3, "s", BLUE)]:
        distance = rows[rows["times"] == n]["analytical_D_per_photon"][0]
        b.semilogy(
            counts / 1000,
            100 * lower(counts * distance),
            marker + "--",
            markevery=mark,
            color=color,
            ms=5,
            label=f"Unchirped, ≤{n} delays: lower",
        )
    selected = probes[probes["chirp"] == -1][0]
    values = [
        upper(selected["weak_eigenvalue"], selected["max_photon_weight"], n, FLOOR) for n in counts
    ]
    b.semilogy(
        counts / 1000,
        100 * np.array(values),
        "o-",
        markevery=mark,
        color=GREEN,
        ms=5,
        label="Chirped, one delay: upper",
    )
    b.axhline(10, color="0.38", ls=":", lw=1.0)
    b.set_xticks([100, 372.074, 500], ["100", "372", "500"])
    b.set(
        xlabel="Expected gain counts (thousands)", ylabel="Risk of error > 10° (%)", ylim=(1.0, 120)
    )
    offset = table("offset")
    for mode, name, color in [
        ("nominal", "Nominal filter", RED),
        ("centered", "Reject flat bias", GREEN),
    ]:
        data = offset[offset["filter"] == mode]
        c.plot(100 * data["gain"], data["p90_deg"], "o-", color=color, ms=4, label=name)
    c.axhline(10, color="0.38", ls=":", lw=1.0)
    c.set(xlabel="Bias amplitude (%)", ylabel="90th percentile error (deg)", ylim=(0, 36))
    finish(fig, "fig25_separation")


if __name__ == "__main__":
    holdout()
    design()
