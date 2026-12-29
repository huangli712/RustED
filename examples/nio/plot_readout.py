"""Plot the matched and deliberately mismatched conditional readout tests."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/coherence/readout"
BLUE, RED, GREEN = "#155880", "#b04021", "#007b65"


def rows(name, **filters):
    data = np.genfromtxt(
        DATA / f"{name}.tsv", delimiter="\t", names=True, dtype=None, encoding="utf8"
    )
    for key, value in filters.items():
        data = data[data[key] == value]
    return data


def main():
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.9), layout="constrained")
    titles = [
        "a   Ni: no interlevel coherence",
        "b   Cu: two reading channels",
        "c   Cu: unwanted transitions",
        "d   Cu: 1% exposure imbalance",
        "e   Unknown phase, 25 fs jitter",
        "f   Cu: 10,000 detected photons",
    ]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", fontsize=11.5, weight="medium", pad=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce1e3", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
    a, b, c, d, e, f = axes.flat
    for name, label, color in [
        ("prepared", "Dephased Raman", BLUE),
        ("E_only", "Polarized doublet", RED),
    ]:
        data = rows("loss", model="Ni", initial=name, delay_fs=120)
        data = data[data["rate_fs_inv"] > 0]
        a.loglog(
            1 / data["rate_fs_inv"],
            100 * data["false_equal_counts"],
            "o-",
            color=color,
            label=label,
        )
    a.set(xlabel="Population lifetime (fs)", ylabel="Apparent coherence (%)")
    a.set_xticks([20, 40, 80, 160, 400], ["20", "40", "80", "160", "400"])
    data = rows("copper_chirp", gamma=0.8)
    for key, color, label in [("sum_amp", BLUE, "Sum"), ("split_amp", RED, "Upper minus lower")]:
        b.plot(data["chirp"], 100 * data[key], "o-", color=color, label=label)
    b.axvline(
        rows("design", model="Cu", predicted=1)["chirp"][0],
        color=GREEN,
        ls="--",
        label="Analytic balance",
    )
    b.set(xlabel="Chirp parameter", ylabel="Gain-band amplitude (%)", ylim=(0, 60))
    data = rows("leakage")
    for key, color, label in [
        ("worst_upper", RED, "Worst-case bound"),
        ("random_max", BLUE, "Max of 1,024 states"),
    ]:
        c.semilogy(data["sigma"] * 1000, data[key], "o-", color=color, label=label)
    c.set(xlabel="Probe bandwidth, $\\sigma$ (meV)", ylabel="Absolute coordinate error")
    data = rows("counts", model="Cu", case="imbalance", retained=0)
    d.loglog(data["photons"], 100 * data["detection"], "o-", color=RED, label="One arm")
    for defect, color, fmt, label in [
        (0.0, BLUE, "s-", "Paired arms"),
        (0.01, GREEN, "^--", "Paired + joint drift"),
    ]:
        data = rows("swap", bare_split=0, angle_deg=45, retained=0, nonfactorizing_gain=defect)
        d.loglog(data["photons"], 100 * data["detection"], fmt, color=color, label=label, ms=5)
    d.axhline(1, ls=":", color="0.4")
    d.set(xlabel="Reference photons", ylabel="False positives (%)", ylim=(0.5, 150))
    for model, case, color, label in [
        ("Ni", "jitter25", RED, "Ni"),
        ("Cu", "jitter25", BLUE, "Cu"),
        ("Cu", "diluted", GREEN, "Cu, 10% signal"),
    ]:
        data = rows("counts", model=model, case=case, retained=1)
        e.loglog(
            data["photons"], np.array(data["phase_p90_deg"], float), "o-", color=color, label=label
        )
    e.set(xlabel="Reference photons", ylabel="90th percentile error (deg)")
    data = rows("kinetics", bare_split=0, photons=10000)
    index = np.arange(6)
    for j, (mode, color, label) in enumerate(
        [
            ("frozen", RED, "No loss"),
            ("phase_only", GREEN, "Phase jitter only"),
            ("joint", BLUE, "Joint fit"),
        ]
    ):
        part = data[data["fit"] == mode]
        f.bar(index + (j - 1) * 0.25, part["phase_p90_deg"], width=0.25, color=color, label=label)
    f.set_xticks(index, ["∞", "225", "83", "37", "50/140", "140/50"], fontsize=8.5)
    f.axvline(3.5, ls=":", color="0.4")
    f.set(xlabel="Injected lifetime(s) (fs)", ylabel="90th percentile error (deg)")
    for ax in axes.flat:
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.23),
            ncol=2,
            fontsize=8.5,
            columnspacing=1.1,
            handlelength=1.8,
        )
    fig.suptitle(
        "Conditional RIXS readout   /   population, symmetry and counting controls", fontsize=14
    )
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/fig22_readout.png", dpi=160)
    plt.close(fig)


def resolved_figure():
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    titles = [
        "a   Broken fourfold symmetry",
        "b   Phonon-assisted pump",
        "c   Same photons, different fits",
    ]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=11.5, weight="medium", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce1e3", lw=0.65)
        ax.set_axisbelow(True)
    a, b, c = axes
    for angle, color, label in [(0, RED, "Axial"), (45, BLUE, "Mirror-related")]:
        data = rows("distortion", pump_angle_deg=angle)
        a.plot(
            data["bare_split"] * 1000, 100 * data["false_fraction"], "o-", color=color, label=label
        )
    a.set(xlabel="Bare orbital splitting (meV)", ylabel="Apparent coherence (%)")
    for wn, temp, color, style in [
        (131, 8, BLUE, "-"),
        (131, 300, BLUE, "--"),
        (478, 8, RED, "-"),
        (478, 300, RED, "--"),
    ]:
        data = rows("phonon", wavenumber_cm_inv=wn, temperature_K=temp)
        b.plot(
            data["path_overlap"],
            100 * data["sum_amp"],
            style,
            color=color,
            marker="o",
            ms=4,
            label=rf"{wn} cm$^{{-1}}$, {temp} K",
        )
    b.set(
        xlabel="Overlap of final mode states", ylabel="Gain sum amplitude (%)", xticks=[0, 0.5, 1]
    )
    for j, (mode, color, label) in enumerate(
        [
            ("two_common", RED, "Two, shared"),
            ("six_common", GREEN, "Six, shared"),
            ("six_separate", BLUE, "Six, separate"),
        ]
    ):
        data = rows("resolved", photons=100000, fit=mode)
        c.bar(
            np.arange(len(data)) + (j - 1) * 0.24,
            data["phase_p90_deg"],
            width=0.24,
            color=color,
            label=label,
        )
    c.set_xticks([0, 1, 2], ["83 / 83", "50 / 140", "140 / 50"])
    c.set(xlabel="Lower / upper lifetime (fs)", ylabel="90th percentile error (deg)")
    for ax in axes:
        ax.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=2,
            fontsize=8.5,
            columnspacing=1.1,
            handlelength=1.8,
        )
    fig.suptitle(
        "Cu model   /   symmetry, preparation and phase recovery at 100,000 counts in c",
        fontsize=14,
    )
    fig.savefig(HERE / "figures/fig23_kinetics.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
    resolved_figure()
