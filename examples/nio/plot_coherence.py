"""Plot the measured combinations, not individual bare transition amplitudes."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent


def table(name):
    return np.genfromtxt(HERE / "data/coherence" / f"{name}.tsv", names=True, delimiter="\t")


def main():
    delay = table("delay")
    widths = table("widths")
    timing = table("timing")
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), layout="constrained")
    blue, red = "#185e80", "#b64821"
    for ax, title in zip(
        axes, ["a   Delay scan", "b   Probe bandwidth", "c   Extra timing jitter"]
    ):
        ax.set_title(title, loc="left", size=12, weight="medium", pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.6, color="#dce1e3")
        ax.set_axisbelow(True)
    a, b, c = axes
    a.plot(delay["delay_fs"], 100 * delay["even"], color=blue, label="Chirp-even difference")
    a.plot(delay["delay_fs"], 100 * delay["odd"], color=red, label="Chirp-odd split window")
    a.set(xlabel="Delay (fs)", ylabel="Signed signal / reference (%)", xlim=(80, 400), ylim=(-7, 7))
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, fontsize=9)
    for gamma, style in [(0.12, "--"), (0.24, "-"), (0.48, ":")]:
        part = widths[widths["gamma"] == gamma]
        b.plot(
            1000 * part["sigma"],
            100 * part["even_amplitude"],
            style,
            color=blue,
            marker=".",
            label=rf"$\Gamma={gamma:.2f}$ eV",
        )
        b.plot(1000 * part["sigma"], 100 * part["odd_amplitude"], style, color=red, marker=".")
    b.set(xlabel=r"Incident $\sigma$ (meV)", ylabel="Harmonic amplitude (%)", ylim=(0, 8))
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), frameon=False, ncol=2, fontsize=8)
    for key, color in [("even_amplitude", blue), ("odd_amplitude", red)]:
        c.semilogy(timing["extra_FWHM_fs"], 100 * timing[key], "o-", color=color, ms=4)
    c.set(xlabel="Additional Gaussian FWHM (fs)", ylabel="Harmonic amplitude (%)")
    fig.suptitle(
        r"Cubic $d^8$ ion   /   $A_{2g}$ contrast in the Raman-prepared gain band", fontsize=14
    )
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/fig21_coherence.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
