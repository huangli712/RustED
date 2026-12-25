#!/usr/bin/env python3
"""Figures of the single-ion NiO study from the tables of a data directory.

Run headless from anywhere, ``python3 examples/nio/plot.py [data directory]``.
Without the directory the tables are those the example ``nio`` writes with
``--single-ion`` under ``data``, and the figures go to ``figures`` next to
this script; with the directory of a ``--f2dd`` run they go to the
``figures`` inside it. A figure whose tables are missing is skipped.

The tables of the ``--exciton`` mode add the absorption of the ensembles,
their cuts at the pre-edge and, when the directories of the ``--delta``
sets sit next to ``data``, the sensitivity to the charge-transfer energy.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "data"
FIGURES = HERE / "figures" if len(sys.argv) == 1 else DATA / "figures"

#: The aligned energy of the maximum of the L3 edge, in eV.
L3 = 853.0

#: The cuts of the scattering at the maximum of L3: the column, the
#: label, the color and the line style.
CUTS = [
    ("isotropic_0.30", "isotropic, half width 0.30 eV", "black", "-"),
    (
        "pi_66.4_from_surface",
        "pi, incidence 66.4 from the surface (the experiment)",
        "tab:red",
        "-",
    ),
    ("pi_66.4_from_normal", "pi, incidence 66.4 from the normal", "tab:blue", "--"),
]


def read(name, folder=None):
    """The table ``name`` of the directory ``folder`` as a dict of columns,
    ``None`` when it is missing."""
    path = (folder or DATA) / f"{name}.tsv"
    if not path.exists():
        return None
    with open(path) as handle:
        header = handle.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
    table = {}
    for k, title in enumerate(header):
        cells = [row[k] for row in rows]
        try:
            table[title] = np.array([float(cell) for cell in cells])
        except ValueError:
            table[title] = np.array(cells, dtype=str)
    return table


#: The ensembles of the exciton tables: the column, the label and the
#: color.
ENSEMBLES = [
    ("ground", "ground level, 3d8 3A2g", "black"),
    ("exciton", "exciton, the level of the 56th eigenstate", "tab:orange"),
    ("t2g", "3T2g term of 3d9 L", "tab:green"),
    ("lowest", "lowest charge-transfer term", "tab:purple"),
    ("mixture", "mixture, 90 % ground and 10 % exciton", "tab:red"),
]

#: The parameter sets of the sensitivity to the charge-transfer energy:
#: the directory under ``data`` (``None`` for table S1), the label and the
#: color.
SETS = [
    (None, "table S1", "black"),
    ("exciton_delta_3", "delta = 3.0 eV", "tab:blue"),
    ("exciton_delta_3_ten-dq_1.3", "delta = 3.0 eV, 10Dq = 1.3 eV", "tab:green"),
]

#: The measured energies of the energy-gain peak and of the positive
#: feature, in eV of the loss.
MEASURED = [(-0.75, "measured energy gain"), (0.60, "measured feature")]


def quantity(table, name):
    """The value of the row ``name`` of a peaks table, ``nan`` when absent."""
    found = table["quantity"] == name
    return float(table["value"][found][0]) if found.any() else float("nan")


def absorption():
    """The isotropic absorption at three half widths, then the channels and the geometries near L3."""
    table = read("xas")
    if table is None:
        print("skip the absorption: xas.tsv is missing")
        return
    energy = table["energy"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(energy, table["isotropic_0.30"], color="black", label="isotropic, half width 0.30 eV")
    ax.plot(
        energy,
        table["isotropic_0.20"],
        color="tab:blue",
        linestyle="--",
        label="isotropic, half width 0.20 eV",
    )
    ax.plot(
        energy,
        table["isotropic_0.40"],
        color="tab:red",
        linestyle="--",
        label="isotropic, half width 0.40 eV",
    )
    ax.plot(
        energy,
        table["exchange_field"],
        color="tab:green",
        linestyle=":",
        label="isotropic, exchange field of 0.120 eV",
    )
    ax.set_xlim(845.0, 875.0)
    ax.set_xlabel("photon energy (eV)")
    ax.set_ylabel("absorption (arb. units)")
    ax.set_title("the L2,3 edges of the single ion")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(energy, table["isotropic_0.30"], color="black", label="isotropic")
    ax.plot(energy, table["x"], color="tab:blue", linestyle=":", label="x")
    ax.plot(energy, table["y"], color="tab:green", linestyle=":", label="y")
    ax.plot(energy, table["z"], color="tab:purple", linestyle=":", label="z")
    ax.plot(energy, table[CUTS[1][0]], color=CUTS[1][2], label=CUTS[1][1])
    ax.plot(energy, table[CUTS[2][0]], color=CUTS[2][2], linestyle="--", label=CUTS[2][1])
    for position in (L3, 854.5):
        ax.axvline(position, color="tab:gray", linestyle=":", linewidth=0.8)
        # at the foot: from the top the text would lie on the summit of the edge
        ax.text(
            position,
            0.02,
            f"{position:.1f}",
            rotation=90,
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            va="bottom",
            color="tab:gray",
        )
    ax.set_xlim(850.0, 860.0)
    ax.set_xlabel("photon energy (eV)")
    ax.set_title("the L3 edge: channels and geometries")
    # below the axes: inside, the legend is wider than the space free of the edge
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    fig.savefig(FIGURES / "fig1_absorption.png")
    plt.close(fig)


def absorption_lines():
    """The lines of the absorption near L3, colored by the weight of the charge-transfer configuration."""
    lines = read("xas_lines")
    table = read("xas")
    if lines is None or table is None:
        print("skip the absorption lines: xas_lines.tsv or xas.tsv is missing")
        return
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(
        table["energy"],
        table["isotropic_0.30"],
        color="black",
        linewidth=1.0,
        label="isotropic absorption, half width 0.30 eV",
    )
    ax.set_xlim(850.0, 860.0)
    ax.set_xlabel("photon energy (eV)")
    ax.set_ylabel("absorption (arb. units)")
    ax.set_title("the lines of the absorption from the ground level")
    sticks = ax.twinx()
    sticks.grid(False)
    points = sticks.scatter(
        lines["aligned"],
        lines["isotropic"],
        c=lines["P_ct"],
        cmap="coolwarm",
        vmin=0.0,
        vmax=1.0,
        s=16,
        edgecolors="none",
    )
    sticks.set_yscale("log")
    sticks.set_ylabel("intensity of a line (arb. units)")
    colorbar = fig.colorbar(points, ax=ax, pad=0.12)
    colorbar.set_label("weight of the configuration 2p5 3d10 L9")
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(FIGURES / "fig2_absorption_lines.png")
    plt.close(fig)


def scattering_map():
    """The isotropic scattering against the incident energy and the loss, with the absorption above."""
    table = read("rixs_map")
    xas = read("xas")
    if table is None or xas is None:
        print("skip the scattering map: rixs_map.tsv or xas.tsv is missing")
        return
    incident = np.unique(table["incident"])
    loss = np.unique(table["loss"])
    intensity = table["isotropic"].reshape(len(incident), len(loss))
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(8.4, 6.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 3.2]},
    )
    top = axes[0]
    top.plot(xas["energy"], xas["isotropic_0.30"] / np.max(xas["isotropic_0.30"]), color="black")
    top.set_ylabel("absorption")
    top.set_ylim(bottom=0.0)
    top.axvline(L3, color="tab:red", linewidth=0.8)
    bottom = axes[1]
    mesh = bottom.pcolormesh(incident, loss, intensity.T, shading="nearest", cmap="inferno")
    bottom.axvline(L3, color="tab:red", linewidth=0.8)
    bottom.set_xlim(incident[0], incident[-1])
    bottom.set_xlabel("incident energy (eV)")
    bottom.set_ylabel("energy loss (eV)")
    bottom.set_title("isotropic scattering of the ground level, the elastic line included")
    figure = fig.colorbar(mesh, ax=bottom, pad=0.12)
    figure.set_label("scattering (arb. units)")
    fig.savefig(FIGURES / "fig3_scattering_map.png")
    plt.close(fig)


def scattering_cuts():
    """The cuts of the scattering at the maximum of L3, whole and on the dd excitations."""
    table = read("rixs_cuts")
    groups = read("dd_groups")
    if table is None:
        print("skip the scattering cuts: rixs_cuts.tsv is missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, window in zip(axes, [(-2.0, 4.0), (0.5, 3.3)]):
        for column, label, color, style in CUTS:
            ax.plot(table["loss"], table[column], color=color, linestyle=style, label=label)
        ax.set_xlim(*window)
        ax.set_xlabel("energy loss (eV)")
        ax.set_ylabel("scattering (arb. units)")
    axes[0].plot(
        table["loss"],
        table["without_elastic"],
        color="tab:gray",
        linestyle=":",
        label="isotropic, the elastic line removed",
    )
    axes[0].set_title("the cut at the maximum of L3")
    # below the axes: inside, the legend would lie on the elastic line
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    if groups is not None:
        for rank, centroid in zip(groups["rank"], groups["centroid"]):
            axes[1].axvline(centroid, color="tab:green", linestyle=":", linewidth=0.8)
            axes[1].text(
                centroid,
                0.97,
                f"dd{int(rank)}",
                transform=axes[1].get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color="tab:green",
            )
    axes[1].set_title("the dd excitations: the centroids\nof the isotropic groups in green")
    # below the axes: inside, the legend is as wide as the window and would meet the notes
    axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    fig.savefig(FIGURES / "fig4_scattering_cuts.png")
    plt.close(fig)


def terms():
    """The levels at vanishing coupling, then the parents on the levels at the full coupling."""
    table = read("terms")
    tracking = read("tracking")
    if table is None or tracking is None:
        print("skip the terms: terms.tsv or tracking.tsv is missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ground = table["energy"][0]
    for energy, degeneracy, term, transferred in zip(
        table["energy"], table["degeneracy"], table["term"], table["P_d9L"]
    ):
        height = energy - ground
        if height > 3.6:
            break
        ax.hlines(height, 0.0, 0.3 * degeneracy, color=cm.coolwarm(transferred), linewidth=3.0)
        ax.text(0.3 * degeneracy + 0.1, height, f"{term} ({int(degeneracy)})", va="center", fontsize=8)
    ax.set_xlim(0.0, 3.6)
    ax.set_ylim(-0.2, 3.6)
    ax.set_xticks([])
    ax.set_ylabel("energy above the ground level (eV)")
    ax.set_title("the levels at vanishing spin-orbit coupling,\nthe length is the degeneracy")
    ax.legend(
        handles=[
            plt.Line2D([0], [0], color=cm.coolwarm(0.0), lw=4, label="3d8"),
            plt.Line2D([0], [0], color=cm.coolwarm(1.0), lw=4, label="3d9 L"),
        ],
        fontsize=8,
        loc="lower right",
    )

    ax = axes[1]
    energy = tracking["energy"]
    for column, label, color in [
        ("ground_parent", "ground parent", "tab:blue"),
        ("exciton_parent", "exciton parent", "tab:orange"),
        ("t2g_parent", "3T2g parent", "tab:green"),
        ("lowest_parent", "lowest term parent", "tab:purple"),
    ]:
        weight = tracking[column]
        kept = weight > 1.0e-4
        ax.bar(energy[kept], weight[kept], width=0.025, color=color, label=label)
    ax.set_xlim(0.0, 8.5)
    ax.set_xlabel("energy above the lowest level (eV)")
    ax.set_ylabel("weight of the parent on a level")
    ax.set_title("the parents on the levels at the full coupling")
    ax.legend(fontsize=8)
    fig.savefig(FIGURES / "fig5_levels.png")
    plt.close(fig)


def exciton_absorption():
    """The absorption of the ensembles, the mixture and the edge offset frozen."""
    table = read("exciton_xas")
    peaks = read("exciton_peaks")
    if table is None or peaks is None:
        print(
            "skip the absorption of the ensembles: exciton_xas.tsv or"
            " exciton_peaks.tsv is missing"
        )
        return
    energy = table["energy"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for column, label, color in ENSEMBLES:
        style = "--" if column == "mixture" else "-"
        ax.plot(energy, table[column], color=color, ls=style, label=label)
    ax.set_xlim(845.0, 875.0)
    ax.set_xlabel("photon energy (eV)")
    ax.set_ylabel("absorption (arb. units)")
    ax.set_title("the absorption of the ensembles, isotropic")
    # below the axes: inside, the legend would lie on the main edge
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    pre = quantity(peaks, "calculated pre-edge of the exciton")
    marks = [(L3, "L3"), (851.8, "851.8")]
    if np.isfinite(pre):
        # two lines: on one line the text would not fit between the edge of the panel and its line
        marks.append((pre, f"{pre:.2f} eV,\ncalculated pre-edge"))
    for ax, prefix, title in [
        (axes[1], "", "isotropic, near the pre-edge"),
        (axes[2], "pi_", "the geometry of the experiment,\nnear the pre-edge"),
    ]:
        for column, label, color, style in [
            ("ground", "ground level", "black", "-"),
            ("exciton", "exciton", "tab:orange", "-"),
            ("mixture", "mixture", "tab:red", "--"),
        ]:
            ax.plot(energy, table[prefix + column], color=color, ls=style, label=label)
        for x, text in marks:
            ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
            # a long text sits at the top left, joined to its line: at the foot
            # it would cross the curves, from the top it would cover the exciton
            if len(text) > 8:
                ax.annotate(
                    text,
                    xy=(x, 0.985),
                    # the text ends before its own line
                    xytext=(x - 0.2, 0.955),
                    xycoords=ax.get_xaxis_transform(),
                    textcoords=ax.get_xaxis_transform(),
                    ha="right",
                    va="top",
                    fontsize=7,
                    arrowprops={"arrowstyle": "-", "color": "tab:gray", "lw": 0.8},
                )
            else:
                ax.text(x, 0.02, text, rotation=90, transform=ax.get_xaxis_transform(), fontsize=7, va="bottom")
        ax.set_xlim(848.5, 856.0)
        ax.set_xlabel("photon energy (eV)")
        ax.set_ylabel("absorption (arb. units)")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="upper right")
    fig.savefig(FIGURES / "fig6_exciton_absorption.png")
    plt.close(fig)


def exciton_cuts():
    """The cuts of the ensembles at the pre-edge of the experiment."""
    table = read("exciton_rixs")
    if table is None:
        print("skip the cuts of the ensembles: exciton_rixs.tsv is missing")
        return
    cuts = {}
    for label in np.unique(table["cut"]):
        kept = table["cut"] == label
        cuts[label] = {key: value[kept] for key, value in table.items()}
    at = cuts.get("pre-edge of the experiment")
    if at is None:
        print("skip the cuts of the ensembles: no cut at the pre-edge of the experiment")
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    ax = axes[0]
    for column, label, color in ENSEMBLES:
        style = "--" if column == "mixture" else "-"
        ax.plot(at["loss"], at["pi_" + column], color=color, ls=style, label=label)
    ax.set_xlim(-2.0, 4.0)
    ax.set_title("the ensembles at the pre-edge\nof the experiment, 851.8 eV")
    # below the axes: inside, the legend would lie on the tallest peaks
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    ax = axes[1]
    for column, label, color, style in [
        ("ground", "ground level", "black", "-"),
        ("exciton", "exciton", "tab:orange", "-"),
        ("mixture", "mixture", "tab:red", "-."),
        ("difference", "mixture minus ground", "tab:blue", ":"),
    ]:
        ax.plot(at["loss"], at["pi_" + column], color=color, ls=style, label=label)
    for x, text in MEASURED:
        ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
        # from the top: at the foot the text would cross the curves
        ax.text(x, 0.98, text, rotation=90, transform=ax.get_xaxis_transform(), fontsize=7, va="top")
    ax.set_xlim(-1.6, 1.4)
    ax.set_title("near the elastic line,\nthe measured energies marked")
    # below the axes: inside, the legend would meet the notes from the top
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    ax = axes[2]
    colors = ["black", "tab:blue", "tab:red"]
    for (label, part), color in zip(cuts.items(), colors):
        ax.plot(
            at["loss"],
            part["pi_exciton"],
            color=color,
            label=f"incident {part['incident'][0]:.2f} eV, {label}",
        )
        ax.plot(at["loss"], part["same_exciton"], color=color, ls="--")
    ax.set_xlim(-2.0, 4.0)
    ax.set_title("the exciton at the incident energies;\ndashed: the same-channel sum")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    for ax in axes:
        ax.set_xlabel("energy loss (eV)")
        ax.set_ylabel("scattering (arb. units)")
    fig.savefig(FIGURES / "fig7_exciton_cuts.png")
    plt.close(fig)


def exciton_sensitivity():
    """The exciton and the lowest term under the charge-transfer energy sets."""
    if DATA != (HERE / "data").resolve():
        return
    parts = []
    for name, label, color in SETS:
        folder = HERE / "data" / name if name else HERE / "data"
        table = read("exciton_rixs", folder)
        if table is None:
            continue
        kept = table["cut"] == "pre-edge of the experiment"
        parts.append((label, color, {key: value[kept] for key, value in table.items()}))
    if len(parts) < 2:
        print("skip the sensitivity: the tables of the delta sets are missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, column, title in [
        (axes[0], "pi_exciton", "the exciton at 851.8 eV"),
        (axes[1], "pi_lowest", "the lowest charge-transfer term at 851.8 eV"),
    ]:
        for label, color, part in parts:
            ax.plot(part["loss"], part[column], color=color, label=label)
        for x, _ in MEASURED:
            ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
        ax.set_xlim(-2.0, 2.0)
        ax.set_xlabel("energy loss (eV)")
        ax.set_ylabel("scattering (arb. units)")
        ax.set_title(title)
        # below the axes: inside, the legend would reach the elastic line
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    fig.savefig(FIGURES / "fig8_exciton_delta.png")
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "figure.dpi": 130,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    absorption()
    absorption_lines()
    scattering_map()
    scattering_cuts()
    terms()
    exciton_absorption()
    exciton_cuts()
    exciton_sensitivity()


if __name__ == "__main__":
    main()
