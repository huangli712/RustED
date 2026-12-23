#!/usr/bin/env python3
"""The figures of the screening study from the tables of ``data/``.

Run it headlessly::

    MPLBACKEND=Agg python3 examples/screening/plot.py

The tables written by ``cargo run --release --example screening`` are
read from ``data/`` next to this file and the figures go to ``figures/``.
A table that is missing leaves its figures out, so the figures of the
single-site benchmarks can be made before the clusters have run, and a
variant a table does not hold (one left out with ``--skip``) is left out
of its figures.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"

# the screening frequencies of Fig. 8 of Golež et al., in text and value
GOLEZ = [
    ("0.09", 0.09),
    ("0.25", 0.25),
    ("0.49", 0.49),
    ("0.81", 0.81),
    ("1.00", 1.0),
    ("2.25", 2.25),
    ("4.00", 4.0),
]

CASES = ["dp", "dimer", "d2p", "ring4"]
TITLES = {
    "dp": "d-p cluster (one metal ion)",
    "dimer": "Hubbard-Holstein dimer",
    "d2p": "two metal ions and a ligand",
    "ring4": "ring of four metal ions",
}
VARIANTS = ["bare", "screen", "corehole"]
COLORS = {
    "bare": "black",
    "screen": "tab:red",
    "corehole": "tab:blue",
    "screen0.25": "tab:orange",
    "screen0.75": "tab:purple",
}
LABELS = {
    "bare": "no boson",
    "screen": "screening mode, g = 0.5",
    "corehole": "core-hole phonon, M = 0.5",
    "screen0.25": "screening mode, g = 0.25",
    "screen0.75": "screening mode, g = 0.75",
}
DELAYS = [6.0, 8.0, 10.0]
SHADES = {6.0: "tab:pink", 8.0: "tab:red", 10.0: "tab:brown"}


def table(name, *columns):
    """The `columns` of the table `name` as arrays, or None without it."""
    path = DATA / f"{name}.tsv"
    if not path.exists():
        return None
    data = np.genfromtxt(path, names=True, delimiter="\t", dtype=None, encoding="utf-8")
    return {column: data[column] for column in columns}


def select(rows, **equal):
    """The rows of the table `rows` whose columns equal the given values."""
    mask = np.ones(len(next(iter(rows.values()))), dtype=bool)
    for column, value in equal.items():
        mask &= rows[column] == value
    return {key: value[mask] for key, value in rows.items()}


def empty(part):
    """Whether the selection `part` of a table holds no row."""
    return len(next(iter(part.values()))) == 0


def save(fig, name, rect=(0, 0, 1, 1)):
    """Write `fig`: laid out inside `rect`, a figure legend above it."""
    fig.tight_layout(rect=rect)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(f"{name} written")


def atomic_xas():
    """Fig. 1: the minimal model of Golež et al. at the frequencies of their
    Fig. 8, against the Poisson series, and two other single-site models."""
    rows = table("atomic_xas", "case", "omega", "intensity", "reference")
    marks = table("atomic_peaks", "case", "peak", "mean", "redshift", "e_ex")
    if rows is None:
        return
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, (text, frequency) in zip(axes.flat[:7], GOLEZ):
        case = f"golez_omega{text}"
        part = select(rows, case=case)
        ax.plot(part["omega"], part["reference"], "k--", lw=3, alpha=0.4, label="Poisson series, Eq. (15)")
        ax.plot(part["omega"], part["intensity"], "r-", lw=1, label="exact diagonalization")
        if marks is not None:
            mark = select(marks, case=case)
            ax.axvline(mark["redshift"], color="0.85", lw=5, label="static redshift")
            ax.axvline(mark["mean"], color="0.35", lw=1.5, ls=":", label="mean of the distribution")
        ax.set_title(rf"$\Omega_0 = {frequency:g}$")
        ax.set_xlabel(r"photon energy $\omega$ ($\gamma^2/\Omega_0$)")
        ax.set_ylabel("absorption")
        ax.legend(fontsize=7, loc="upper right")
    ax = axes.flat[7]
    for case, label, color in [
        ("we_g0.5", r"total charge, $g = 0.5$", "tab:green"),
        ("we_g1.0", r"total charge, $g = 1$", "tab:olive"),
        ("corehole_site", r"core-hole phonon, $M = 0.5$", "tab:blue"),
    ]:
        part = select(rows, case=case)
        ax.plot(part["omega"], part["intensity"], color=color, label=label)
    ax.set_title("Werner-Eckstein coupling and the core-hole phonon")
    ax.set_xlabel(r"photon energy $\omega$")
    ax.set_ylabel("absorption")
    ax.legend(fontsize=8)
    save(fig, "fig1_atomic_xas.png")


def atomic_rixs():
    """Fig. 2: the single-site scattering at the maximum of the absorption."""
    cuts = table("atomic_rixs", "case", "omega_in", "loss", "intensity", "reference")
    lines = table("atomic_lines", "case", "m", "omega", "weight", "rixs", "reference")
    if cuts is None or lines is None:
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    panels = [("0.25", 0.25), ("1.00", 1.0), ("4.00", 4.0)]
    for ax, (text, omega0) in zip(axes[0], panels):
        case = f"golez_omega{text}"
        part = select(cuts, case=case)
        sticks = select(lines, case=case)
        ax.plot(part["loss"] / omega0, part["reference"], "k--", lw=3, alpha=0.4, label="atomic amplitudes")
        ax.plot(part["loss"] / omega0, part["intensity"], "r-", lw=1, label="exact diagonalization")
        ax.vlines(
            sticks["m"],
            0,
            sticks["weight"] / sticks["weight"].max() * part["intensity"].max() * 0.5,
            color="gray",
            label="absorption weights (scaled)",
        )
        ax.set_title(rf"$\Omega_0 = {omega0:g}$")
        ax.set_xlim(-1, len(sticks["m"]) + 0.5)
        ax.set_xlabel(r"energy loss $/$ $\Omega_0$")
        ax.set_ylabel("RIXS")
        ax.legend(fontsize=8)
    ax = axes[1][0]
    for case, label in [("we_g0.5", r"$g = 0.5$"), ("we_g1.0", r"$g = 1$")]:
        part = select(cuts, case=case)
        ax.semilogy(part["loss"], part["intensity"] + 1e-30, label=label)
    ax.set_title("total-charge coupling: elastic only")
    ax.set_xlabel("energy loss")
    ax.set_ylabel("RIXS")
    ax.set_ylim(1e-12, None)
    ax.legend()
    ax = axes[1][1]
    part = select(cuts, case="corehole_site")
    ax.plot(part["loss"], part["intensity"], "b-")
    ax.set_title(r"core-hole phonon, $M = 0.5$")
    ax.set_xlabel("energy loss")
    ax.set_ylabel("RIXS")
    ax = axes[1][2]
    sticks = select(lines, case="golez_omega0.25")
    width = 0.4
    ax.bar(sticks["m"] - width / 2, sticks["rixs"] / sticks["rixs"].max(), width, color="r", label="RIXS weight")
    ax.bar(sticks["m"] + width / 2, sticks["weight"] / sticks["weight"].max(), width, color="gray", label="XAS weight")
    ax.set_title(r"$\Omega_0 = 0.25$: weights at the maximum of the absorption")
    ax.set_xlabel(r"phonon number $m$")
    ax.set_ylabel("weight / maximum")
    ax.legend(fontsize=8)
    save(fig, "fig2_atomic_rixs.png")


def bath():
    """Fig. 3: the damped screening mode, at the four points of Fig. 9 of
    Paprotzki and Eckstein."""
    rows = table("atomic_xas", "case", "omega", "intensity", "reference")
    modes = table("bath_modes", "case", "mode", "omega", "coupling_sq", "lambda")
    if rows is None or modes is None:
        return
    fig, axes = plt.subplots(
        2, 4, figsize=(15, 6.5), gridspec_kw={"height_ratios": [3, 1.2]}
    )
    points = [(0.4, 0.716, 0.5), (0.4, 0.5, 0.5), (1.0, 0.79, 0.5), (1.0, 0.5, 0.5)]
    for k, (omega0, gamma, delta) in enumerate(points):
        case = f"bath_omega{omega0:.1f}_gamma{gamma:.3f}_delta{delta:.1f}"
        part = select(rows, case=case)
        sticks = select(modes, case=case)
        ax = axes[0][k]
        ax.plot(part["omega"], part["reference"], "k--", lw=3, alpha=0.4, label="independent boson form")
        ax.plot(part["omega"], part["intensity"], "r-", lw=1, label="exact diagonalization")
        ax.set_title(rf"$\Omega_0 = {omega0:g}$, $\gamma = {gamma:g}$, $\delta = {delta:g}$")
        ax.set_xlabel(r"photon energy $\omega$")
        ax.set_ylabel("absorption")
        ax = axes[1][k]
        ax.vlines(sticks["omega"], 0, sticks["coupling_sq"], color="tab:red")
        ax.set_xlim(-4, 8)
        ax.set_xlabel(r"photon energy $\omega$ (modes at $\omega_k$)")
        ax.set_ylabel(r"$g_k^2$")
    # one legend for the row, above it: inside the first panel it covers
    # the top of the main peak
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9, frameon=False)
    save(fig, "fig3_bath_xas.png", rect=(0, 0, 1, 0.94))


def cluster_xas():
    """Fig. 4: the absorption of the ground state of every cluster."""
    rows = table("xas", "case", "variant", "delay", "omega", "intensity")
    if rows is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, case in zip(axes.flat, CASES):
        for variant in ["bare", "screen0.25", "screen", "screen0.75", "corehole"]:
            part = select(rows, case=case, variant=variant, delay=-1.0)
            if len(part["omega"]) == 0:
                continue
            ax.plot(part["omega"], part["intensity"], color=COLORS[variant], label=LABELS[variant])
        ax.set_title(TITLES[case])
        ax.set_xlabel(r"photon energy $\omega$ (units of $t$)")
        ax.set_ylabel("absorption")
        ax.set_xlim(-3, 5)
        ax.legend(fontsize=8)
    save(fig, "fig4_cluster_xas.png")


def cluster_rixs():
    """Fig. 5: the scattering of the ground state: the map with the
    screening mode, and the cuts at the local-doublon line."""
    rows = table("rixs", "case", "variant", "delay", "omega_in", "loss", "intensity")
    bands = table("sidebands", "case", "variant", "delay", "omega_in", "order", "area", "excess")
    if rows is None or bands is None:
        return
    fig, axes = plt.subplots(4, 2, figsize=(13, 15))
    for k, case in enumerate(CASES):
        part = select(rows, case=case, variant="screen", delay=-1.0)
        if len(part["omega_in"]) == 0:
            continue
        incoming = np.unique(part["omega_in"])
        losses = np.unique(part["loss"])
        intensity = part["intensity"].reshape(len(incoming), len(losses))
        ax = axes[k][0]
        mesh = ax.pcolormesh(incoming, losses, intensity.T, shading="nearest", cmap="magma")
        fig.colorbar(mesh, ax=ax, label="RIXS")
        at = select(bands, case=case, variant="screen", delay=-1.0)["omega_in"][0]
        ax.axvline(at, color="c", lw=0.8)
        ax.set_title(rf"{TITLES[case]}: screening mode, $\omega_0 = 1$")
        ax.set_xlabel(r"incident energy $\omega_{in}$")
        ax.set_ylabel("energy loss")
        ax = axes[k][1]
        for variant in VARIANTS:
            cut = select(rows, case=case, variant=variant, delay=-1.0)
            if empty(cut):
                continue
            mask = np.isclose(cut["omega_in"], at)
            ax.plot(cut["loss"][mask], cut["intensity"][mask], color=COLORS[variant], label=LABELS[variant])
        ax.set_xlim(-1, 6)
        ax.set_title("at the local-doublon line of the bare cluster")
        ax.set_xlabel("energy loss")
        ax.set_ylabel("RIXS")
        if k == 0:
            ax.legend(fontsize=8)
    save(fig, "fig5_cluster_rixs.png")


def transient_xas():
    """Fig. 6: the absorption at the delays after the pulse."""
    rows = table("xas", "case", "variant", "delay", "omega", "intensity")
    bands = table("sidebands", "case", "variant", "delay", "omega_in", "order", "area", "excess")
    if rows is None or bands is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, case in zip(axes.flat, CASES):
        at = select(bands, case=case, variant="screen", delay=-1.0)["omega_in"][0]
        bare = select(rows, case=case, variant="bare", delay=-1.0)
        ax.plot(bare["omega"], bare["intensity"], "k-", label="no boson, ground state")
        static = select(rows, case=case, variant="screen", delay=-1.0)
        ax.plot(static["omega"], static["intensity"], color="tab:red", ls="--", label="screening mode, ground state")
        for delay in DELAYS:
            part = select(rows, case=case, variant="screen", delay=delay)
            ax.plot(part["omega"], part["intensity"], color=SHADES[delay], label=f"screening mode, delay {delay:g}")
        ax.axvspan(at - 1.0, at + 1.5, color="gray", alpha=0.12)
        ax.set_title(TITLES[case])
        ax.set_xlabel(r"photon energy $\omega$ (units of $t$)")
        ax.set_ylabel("absorption")
        ax.set_xlim(-3, 5)
        ax.legend(fontsize=7)
    save(fig, "fig6_transient_xas.png")


def transient_rixs():
    """Fig. 7: the scattering at the local-doublon line at the delays after
    the pulse."""
    rows = table("rixs", "case", "variant", "delay", "omega_in", "loss", "intensity")
    bands = table("sidebands", "case", "variant", "delay", "omega_in", "order", "area", "excess")
    if rows is None or bands is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, case in zip(axes.flat, CASES):
        at = select(bands, case=case, variant="screen", delay=-1.0)["omega_in"][0]
        styles = [
            ("bare", -1.0, "no boson, ground state", dict(color="black", ls="-")),
            ("screen", -1.0, "screening mode, ground state", dict(color="tab:red", ls="--")),
        ] + [
            ("screen", delay, f"delay {delay:g}", dict(color=SHADES[delay]))
            for delay in DELAYS
        ]
        for variant, delay, label, style in styles:
            part = select(rows, case=case, variant=variant, delay=delay)
            mask = np.isclose(part["omega_in"], at)
            ax.plot(part["loss"][mask], part["intensity"][mask], label=label, **style)
        for order in [1, 2, 3]:
            ax.axvspan(order - 0.2, order + 0.2, color="gray", alpha=0.15)
        ax.set_title(TITLES[case])
        ax.set_xlim(-1, 6)
        ax.set_xlabel("energy loss")
        ax.set_ylabel("RIXS")
        ax.legend(fontsize=7)
    save(fig, "fig7_transient_rixs.png")


def measures():
    """Fig. 8: the centroid shift of the pumped absorption against the
    delay, and the weight left in the ground manifold."""
    peaks = table("peaks", "case", "variant", "delay", "centroid", "ground", "phonon")
    if peaks is None:
        return
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
    positions = np.array(DELAYS)
    width = 0.25
    for k, case in enumerate(CASES):
        for j, variant in enumerate(VARIANTS):
            state = select(peaks, case=case, variant=variant, delay=-1.0)
            if empty(state):
                continue
            parts = [select(peaks, case=case, variant=variant, delay=delay) for delay in DELAYS]
            shift = [part["centroid"][0] - state["centroid"][0] for part in parts]
            axes[0][k].bar(positions + (j - 1) * width, shift, width, color=COLORS[variant], label=LABELS[variant])
        # the weight left in the ground manifold: the bare cluster and the
        # core-hole phonon variant are equal to the bit (the phonon is
        # decoupled without a core hole), so the bare one is drawn last,
        # as crosses over the line of the other
        for variant in ["screen", "corehole", "bare"]:
            state = select(peaks, case=case, variant=variant, delay=-1.0)
            if empty(state):
                continue
            parts = [select(peaks, case=case, variant=variant, delay=delay) for delay in DELAYS]
            style = "x" if variant == "bare" else "o-"
            axes[1][k].plot(DELAYS, [part["ground"][0] for part in parts], style, color=COLORS[variant], label=LABELS[variant])
        axes[0][k].axhline(0, color="k", lw=0.5)
        axes[0][k].set_title(TITLES[case])
        axes[0][k].set_ylabel("centroid shift of the pumped state")
        axes[1][k].set_ylim(0, 1.05)
        axes[1][k].set_xlabel("delay after the pulse")
        axes[1][k].set_ylabel("weight left in the ground manifold")
        if k == 0:
            axes[0][k].legend(fontsize=7)
            axes[1][k].legend(fontsize=8)
    save(fig, "fig8_centroid_shift.png")


def sidebands():
    """Fig. 9: the sideband weight above the bare cluster against the
    delay."""
    bands = table("sidebands", "case", "variant", "delay", "order", "area", "excess")
    if bands is None:
        return
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8))
    lines = []
    texts = []
    for k, case in enumerate(CASES):
        ax = axes[k]
        for variant, color in [("screen", "tab:red"), ("corehole", "tab:blue")]:
            if empty(select(bands, case=case, variant=variant, delay=-1.0)):
                continue
            for order, marker in zip([1, 2, 3], ["o", "^", "s"]):
                parts = [select(bands, case=case, variant=variant, delay=delay, order=order) for delay in DELAYS]
                line = ax.plot(DELAYS, [part["excess"][0] for part in parts], marker + "-", color=color, label=f"{LABELS[variant]}, m = {order}")[0]
                if k == 0:
                    lines.append(line)
                    texts.append(line.get_label())
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(TITLES[case])
        ax.set_xlabel("delay after the pulse")
        ax.set_ylabel("sideband weight above the bare cluster")
    # one legend for the row, above it: inside a panel it covers the lines
    fig.legend(lines, texts, loc="upper center", ncol=6, fontsize=8, frameon=False)
    save(fig, "fig9_sidebands.png", rect=(0, 0, 1, 0.9))


def convergence():
    """Fig. 10: the convergence run."""
    rows = table("verify", "dt", "n_max", "delay", "peak", "centroid", "ground", "gap")
    if rows is None:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    # the three runs coincide to a few 1e-6: the default as a line, the
    # refined ones as markers of shrinking size on top of it
    for (dt, n_max), label, style, size in [
        ((0.003125, 12), "default", "o-", 9),
        ((0.003125, 16), "phonon number 16", "^", 6),
        ((0.0015625, 12), "step halved", "s", 3),
    ]:
        part = select(rows, dt=dt, n_max=n_max)
        ax.plot(part["delay"], part["centroid"], style, markersize=size, label=label)
    ax.set_xlabel("delay after the pulse")
    ax.set_ylabel("centroid")
    ax.legend()
    save(fig, "fig10_convergence.png")


def main():
    FIGURES.mkdir(exist_ok=True)
    atomic_xas()
    atomic_rixs()
    bath()
    cluster_xas()
    cluster_rixs()
    transient_xas()
    transient_rixs()
    measures()
    sidebands()
    convergence()


if __name__ == "__main__":
    main()
