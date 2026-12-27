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
The tables of the ``--pair`` mode add the levels, the absorption and the
cuts of the pair of two nickel sites, and the scattering of the
ligand-hole cluster. The tables of the ``--cluster`` mode add the levels
of the paper's single ion beside a second nickel site, the absorption of
its ground level and of the levels the exciton goes over into, their
cuts, and the lines of the exciton. Run ``compare.py`` to add the
conditional difference spectra for both local probes.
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


#: The systems of the pair tables: the name, the label and the color.
SYSTEMS = [
    ("coupled", "two nickel sites", "tab:red"),
    ("decoupled", "the second site decoupled", "tab:blue"),
]

#: The ensembles of the pair tables: the name, the label and the color.
PAIR_ENSEMBLES = [
    ("ground", "ground level", "black"),
    ("exciton 1", "lowest charge-transfer level", "tab:orange"),
    ("exciton 2", "second charge-transfer level", "tab:green"),
    ("exciton 3", "third charge-transfer level", "tab:purple"),
]


def pair_levels():
    """The levels of the valence electrons of the coupled and of the decoupled pair."""
    table = read("pair_levels")
    if table is None:
        print("skip the levels of the pair: pair_levels.tsv is missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label, _) in zip(axes, SYSTEMS):
        kept = table["system"] == system
        part = {key: value[kept] for key, value in table.items()}
        ionic = part["transfer"] < 0.5
        ax.plot(part["level"][ionic], part["energy"][ionic], ".", ms=3, color="black", label="other levels")
        ax.plot(
            part["level"][~ionic],
            part["energy"][~ionic],
            ".",
            ms=3,
            color="tab:orange",
            label="a hole on the bridge for more than half of the weight",
        )
        ax.axhline(0.0, color="tab:gray", lw=0.8)
        lowest = part["energy"][~ionic].min() if (~ionic).any() else float("nan")
        # the level is named in the legend below the axes: inside, a note would cover the levels
        ax.axhline(lowest, color="tab:red", ls=":", lw=0.8, label=f"lowest charge-transfer level, {lowest:.2f} eV")
        ax.set_xlim(-40, part["level"][part["energy"] <= 7.8].max() * 1.04)
        ax.set_ylim(-0.2, 7.8)
        ax.set_title(label)
        ax.set_xlabel("level")
        # below the axes: the notes of the lowest level would meet a legend inside
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("energy above the ground level (eV)")
    fig.savefig(FIGURES / "fig9_pair_levels.png")
    plt.close(fig)


def pair_absorption():
    """The pi absorption of the ground level and of the lowest charge-transfer level of the two pairs."""
    table = read("pair_xas")
    peaks = read("pair_peaks")
    if table is None:
        print("skip the absorption of the pair: pair_xas.tsv is missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label, _) in zip(axes, SYSTEMS):
        name = "pi_ground" if system == "coupled" else "pi_decoupled_ground"
        exciton = "pi_exciton" if system == "coupled" else "pi_decoupled_exciton"
        ax.plot(table["energy"], table[name], color="black", label="ground level, pi")
        ax.plot(table["energy"], table[exciton], color="tab:orange", label="lowest charge-transfer level, pi")
        if peaks is not None:
            kept = peaks["system"] == system
            for incident in np.unique(peaks["incident"][kept]):
                ax.axvline(incident, color="tab:gray", ls=":", lw=0.8)
        ax.set_xlim(845.0, 860.0)
        ax.set_title(label + ",\nthe incident energies of the cuts dotted")
        ax.set_xlabel("photon energy (eV)")
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    axes[0].set_ylabel("absorption (arb. units)")
    fig.savefig(FIGURES / "fig10_pair_absorption.png")
    plt.close(fig)


def pair_cuts():
    """The cuts of the ground level and of the lowest charge-transfer levels at the maximum of the absorption of the exciton."""
    table = read("pair_rixs")
    if table is None:
        print("skip the cuts of the pair: pair_rixs.tsv is missing")
        return
    kept = table["cut"] == "own maximum of the exciton"
    part = {key: value[kept] for key, value in table.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label, _) in zip(axes, SYSTEMS):
        for name, text, color in PAIR_ENSEMBLES:
            if system == "coupled" and name == "exciton 2":
                # Same two parity partners, in reverse order.
                continue
            if system == "coupled" and name == "exciton 1":
                text = "lowest charge-transfer pair"
            chosen = (part["system"] == system) & (part["ensemble"] == name)
            if not chosen.any():
                continue
            y = part["intensity"][chosen]
            ax.plot(part["loss"][chosen], y / y.max(), color=color, label=text)
        for x, text in MEASURED:
            ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
        ax.axvline(0.0, color="tab:gray", lw=0.8)
        ax.set_xlim(-2.0, 2.0)
        incident = part["incident"][part["system"] == system]
        at = f"{incident[0]:.2f}" if len(incident) else "?"
        ax.set_title(f"{label},\nincident {at} eV, each cut at its maximum")
        ax.set_xlabel("energy loss (eV)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("scattering (at the maximum of the cut)")
    fig.savefig(FIGURES / "fig11_pair_cuts.png")
    plt.close(fig)


def pair_ligand():
    """The scattering of the ligand-hole cluster against the neutral pair, the same Lorentzian on the final states."""
    table = read("pair_ligand_rixs")
    if table is None:
        print("skip the ligand-hole cluster: pair_ligand_rixs.tsv is missing")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(table["loss"], table["neutral"] / table["neutral"].max(), color="black", label="neutral pair, ground level at L3")
    ax.plot(
        table["loss"],
        table["ligand hole"] / table["ligand hole"].max(),
        color="tab:blue",
        label="ligand-hole cluster, ground level at its own L3",
    )
    ax.axvline(0.0, color="tab:gray", lw=0.8)
    ax.set_xlim(-0.2, 3.0)
    ax.set_title("each cut at its maximum,\na Lorentzian of 0.25 eV on the final states")
    ax.set_xlabel("energy loss (eV)")
    ax.set_ylabel("scattering (at the maximum of the cut)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    fig.savefig(FIGURES / "fig12_pair_ligand.png")
    plt.close(fig)


#: The sets of states of the tables of the cluster: the column, the label
#: and the color.
CLUSTER_SETS = [
    ("ground", "ground level", "black"),
    ("from ground", "ground level", "black"),
    (
        "lowest transfer level",
        "lowest level with a hole on the ligand orbitals",
        "tab:orange",
    ),
    ("from exciton", "the exciton of the paper, tracked", "tab:red"),
    (
        "from lowest transfer",
        "the lowest charge-transfer term, tracked",
        "tab:purple",
    ),
]

#: The two clusters of the ``--cluster`` mode: the column and the label.
CLUSTER_SYSTEMS = [
    ("coupled", "second site coupled"),
    ("decoupled", "second site decoupled"),
]

#: The tracked decoupled sets: the name in the tables, the color and the
#: label.
TRACKED = [
    ("exciton", "tab:red", "exciton of the paper"),
    ("lowest transfer", "tab:purple", "lowest charge-transfer term"),
]


def cluster_levels():
    """The levels of the decoupled cluster, and those of the coupled one carrying the exciton of the paper and the lowest charge-transfer term."""
    levels = read("cluster_levels")
    tracking = read("cluster_tracking")
    decoupled = read("cluster_decoupled")
    if levels is None or tracking is None or decoupled is None:
        print("skip the levels of the cluster: a table is missing")
        return
    top = 8.5
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    ax = axes[0]
    kept = decoupled["energy"] <= top
    ligand = decoupled["transfer"] >= 0.5
    ionic = kept & ~ligand
    transfer = kept & ligand
    ax.plot(
        decoupled["first state"][ionic],
        decoupled["energy"][ionic],
        "|",
        ms=6,
        color="black",
        label="other levels",
    )
    ax.plot(
        decoupled["first state"][transfer],
        decoupled["energy"][transfer],
        "|",
        ms=6,
        color="tab:orange",
        label="a hole on the ligands for more than half of the weight",
    )
    for name, color, text in TRACKED:
        found = tracking["from"] == name
        at = tracking["energy decoupled"][found][0]
        ax.axhline(at, color=color, ls=":", lw=0.8, label=f"{text}, {at:.2f} eV")
    ax.set_xlim(-60, decoupled["first state"][kept].max() * 1.04)
    ax.set_ylim(-0.2, top)
    ax.set_title("second site decoupled, restricted to d8")
    ax.set_xlabel("state")
    # below the axes: inside, the legend would cover the levels
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)

    ax = axes[1]
    kept = levels["energy"] <= top
    ligand = levels["transfer"] >= 0.5
    ionic = kept & ~ligand
    transfer = kept & ligand
    ax.plot(levels["first state"][ionic], levels["energy"][ionic], "|", ms=6, color="black")
    ax.plot(
        levels["first state"][transfer],
        levels["energy"][transfer],
        "|",
        ms=6,
        color="tab:orange",
    )
    for name, color, text in TRACKED:
        weight = levels[f"from {name}"]
        found = kept & (weight > 0.0)
        ax.scatter(
            levels["first state"][found],
            levels["energy"][found],
            s=6.0 + 240.0 * weight[found],
            color=color,
            alpha=0.55,
            edgecolors="none",
            label=f"weight of the {text}, by the area of the dot",
        )
    ax.set_xlim(-60, 3000)
    ax.set_title("second site coupled")
    ax.set_xlabel("state")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("energy above the ground level (eV)")
    fig.savefig(FIGURES / "fig13_cluster_levels.png")
    plt.close(fig)


def cluster_absorption():
    """The pi absorption of the ground level and of the excited sets of the two clusters."""
    table = read("cluster_xas")
    if table is None:
        print("skip the absorption of the cluster: cluster_xas.tsv is missing")
        return
    columns = [
        ("coupled", "isotropic_ground", "ground level, isotropic average", "tab:gray"),
        ("coupled", "pi_ground", "ground level, pi", "black"),
        ("coupled", "pi_coupled_lowest_transfer_level", "lowest level with a hole on the ligands", "tab:orange"),
        ("coupled", "pi_coupled_from_exciton", "the exciton of the paper, tracked", "tab:red"),
        ("coupled", "pi_coupled_from_lowest_transfer", "the lowest charge-transfer term, tracked", "tab:purple"),
        ("decoupled", "isotropic_decoupled_ground", "ground level, isotropic average", "tab:gray"),
        ("decoupled", "pi_decoupled_from_ground", "ground level, pi", "black"),
        ("decoupled", "pi_decoupled_from_exciton", "the exciton of the paper", "tab:red"),
        ("decoupled", "pi_decoupled_from_lowest_transfer", "the lowest charge-transfer term", "tab:purple"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label) in zip(axes, CLUSTER_SYSTEMS):
        for (of, column, text, color) in columns:
            if of == system:
                isotropic = column.startswith("isotropic_")
                values = table[column] / 3.0 if isotropic else table[column]
                ax.plot(table["energy"], values, color=color, ls="--" if isotropic else "-", label=text)
        ax.set_xlim(845.0, 860.0)
        ax.set_title(label)
        ax.set_xlabel("photon energy (eV)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("absorption (arb. units)")
    fig.savefig(FIGURES / "fig14_cluster_absorption.png")
    plt.close(fig)


def cluster_cuts(cut, note, figure):
    """The cuts ``cut`` of the sets of the two clusters, each at its maximum."""
    table = read("cluster_rixs")
    if table is None:
        print("skip the cuts of the cluster: cluster_rixs.tsv is missing")
        return
    kept = table["cut"] == cut
    if not kept.any():
        print(f"skip the cuts of the cluster at {cut}: no such cut")
        return
    part = {key: value[kept] for key, value in table.items()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label) in zip(axes, CLUSTER_SYSTEMS):
        for name, text, color in CLUSTER_SETS:
            chosen = (part["system"] == system) & (part["ensemble"] == name)
            if not chosen.any():
                continue
            y = part["intensity"][chosen]
            ax.plot(part["loss"][chosen], y / y.max(), color=color, label=text)
        for x, _ in MEASURED:
            ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
        ax.axvline(0.0, color="tab:gray", lw=0.8)
        ax.set_xlim(-2.0, 2.0)
        ax.set_title(f"{label},\n{note}")
        ax.set_xlabel("energy loss (eV)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("scattering (at the maximum of the cut)")
    fig.savefig(FIGURES / figure)
    plt.close(fig)


def cluster_lines():
    """The lines of the scattering of the exciton of the paper at its own pre-edge, by the configuration of the final state."""
    path = DATA / "cluster_rixs_lines.tsv"
    if not path.exists():
        print("skip the lines of the cluster: cluster_rixs_lines.tsv is missing")
        return
    with path.open() as source:
        header = source.readline().split()
        if "initial" not in header:
            raise ValueError("Rerun --cluster: the lines have lost the initial index")
        part = np.loadtxt(
            (line for line in source if "\town pre-edge\tfrom exciton\t" in line),
            delimiter="\t", usecols=(0, 3, 4, 7, 8, 9),
            dtype=[("system", "U10"), ("loss", float), ("intensity", float),
                   ("P_8_10_8", float), ("P_9_9_8", float), ("P_8_9_9", float)],
        )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (system, label) in zip(axes, CLUSTER_SYSTEMS):
        found = part["system"] == system
        loss = part["loss"][found]
        weight = part["intensity"][found]
        if not len(weight) or weight.max() <= 0:
            raise ValueError(f"Missing {system} exciton lines; finish --cluster before plotting")
        top = weight.max()
        window = (loss >= -2.5) & (loss <= 2.0) & (weight >= top * 1e-4)
        ionic = part["P_8_10_8"][found] >= 0.5
        ct1, ct2 = part["P_9_9_8"][found], part["P_8_9_9"][found]
        transfer = ct1 + ct2 >= 0.5
        for mask, color, text in [
            (ionic, "black", "ionic final state"),
            (ct1 >= 0.5, "tab:red", "charge transfer to Ni1"),
            (ct2 >= 0.5, "tab:blue", "charge transfer to Ni2"),
            (transfer & (ct1 < 0.5) & (ct2 < 0.5), "tab:purple", "charge transfer shared between the two sites"),
            (~ionic & ~transfer, "tab:green", "other"),
        ]:
            chosen = window & mask
            ax.vlines(
                loss[chosen],
                0.0,
                weight[chosen] / top,
                color=color,
                lw=1.2,
                label=text,
            )
        ax.axhline(0.0, color="tab:gray", lw=0.8)
        for x, _ in MEASURED:
            ax.axvline(x, color="tab:gray", ls=":", lw=0.8)
        ax.set_xlim(-2.5, 2.0)
        ax.set_title(f"{label},\nthe exciton of the paper at its own pre-edge")
        ax.set_xlabel("energy loss (eV)")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.16), frameon=False)
    axes[0].set_ylabel("line intensity / maximum in view (above 0.0001)")
    fig.savefig(FIGURES / "fig17_cluster_lines.png")
    plt.close(fig)


def mechanism_cuts():
    """Ten-percent admixture, with no independent rescaling of the inputs."""
    xas = read("cluster_xas_difference")
    cuts = read("cluster_difference")
    if xas is None or cuts is None:
        return
    groups = [
        ("low dd", "dd: 0.75-0.82 eV", "#3274a1", ":"),
        ("middle dd", "dd: 0.96-0.98 eV", "#006c70", "-"),
        ("upper dd", "dd: 1.04-1.15 eV", "#6d53a2", "--"),
        ("lowest CT", "CT: 4.26 eV", "#a44d18", "--"),
        ("CT below pump", "CT: 4.62-4.63 eV", "#c1323f", "-"),
        ("CT above pump", "CT: 4.66-4.69 eV", "#d18b00", ":"),
        ("axial current", "axial current, 0 K", "#222222", "-."),
        ("thermal current", "axial current, 300 K", "#ca579a", "--"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), sharex="col")
    for row, site in enumerate(("Ni1", "Ni2")):
        for col, at in enumerate((None, 851.8, 853.0)):
            ax = axes[row, col]
            data = xas if at is None else cuts
            selected = data["site"] == site
            if at is not None:
                selected &= data["incident"] == at
            for name, text, color, style in groups:
                keep = selected & (data["set"] == name)
                if not keep.any():
                    continue
                xkey, ykey = ("energy", "difference/ground") if at is None else ("loss", "difference/dd1")
                ax.plot(data[xkey][keep], 100 * data[ykey][keep], color=color, ls=style, lw=1.3, label=text)
            ax.axhline(0.0, color="0.65", lw=0.7)
            if at is None:
                ax.axvline(851.8, color="0.5", lw=0.9, ls=":")
                ax.set_xlim(850, 854)
                ax.set_ylabel(f"{site}   change / ground peak (%)")
            else:
                for x, _ in MEASURED:
                    ax.axvspan(x-0.045, x+0.045, color="0.86", alpha=0.6, zorder=-2)
                ax.set_xlim(-1.3, 1.3)
                ax.set_ylabel("change / mixed dd1 peak (%)")
            if row == 0:
                ax.set_title("XAS, pi" if at is None else f"RIXS at {at:.1f} eV")
            else:
                ax.set_xlabel("photon energy (eV)" if at is None else "energy loss (eV)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.subplots_adjust(wspace=0.36, hspace=0.2, bottom=0.18)
    fig.savefig(FIGURES / "fig18_mechanisms.png")
    plt.close(fig)


def optical_window():
    """Separate optical selection from the existence of levels at the pump."""
    optical = read("cluster_optical")
    levels = read("cluster_levels")
    if optical is None or levels is None:
        return
    if not np.array_equal(levels["level"], optical["level"]):
        raise ValueError("Mismatched optical and neutral levels")
    energy = optical["energy"]
    weight = optical["fraction"]
    ct = levels["transfer"]
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.8), sharex=True)
    for ax in axes:
        ax.axvspan(4.61, 4.71, color="#eee2c1", zorder=-2)
        ax.axvline(4.66, ls=":", color="#766337", lw=1)
        ax.set_xlim(4.1, 5.65)
    ax = axes[0]
    axial = levels[next(c for c in levels if c.startswith("class ") and levels[c][0] > 0)] > 0.0
    for ok, text, color in [
        (~axial, "different rotation class", "#9dabb5"),
        (axial, "same class as the ground state", "#1b5961"),
    ]:
        ax.plot(energy[ok], ct[ok], ".", ms=4, color=color, label=text)
    ax.axhline(0.5, lw=0.8, color="#9e3b38", ls="--", label="CT threshold")
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("CT weight")
    ax.set_title("Axial bridge current   /   pump at 4.66 eV, shaded window ±0.05 eV")
    ax.legend(loc="upper left", fontsize=8, ncol=3, frameon=False)
    ax = axes[1]
    ax.set_ylim(1e-12, 1)
    ax.set_yscale("log")
    for ok, color, text in [
        (ct < 0.5, "#1b5961", "other levels"),
        (ct >= 0.5, "#b93e49", "CT-dominated levels"),
    ]:
        visible = ok & (weight > 1e-12)
        ax.vlines(energy[visible], 1e-12, weight[visible], color=color, lw=1.3, label=text)
    ax.set_xlabel("energy above the ground state (eV)")
    ax.set_ylabel("fraction of total $|J_z|^2$")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.savefig(FIGURES / "fig19_optical.png")
    plt.close(fig)


def static_control():
    """Compare both negative-delay traces to phase-independent lower bounds."""
    bounds = read("cluster_static_bound")
    experiment = read("merzoni_static")
    if bounds is None or experiment is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey="row")
    axes[0, 0].set_title("+0.75 eV / dd1 maximum")
    axes[0, 1].set_title("0.65-0.85 eV / 0.90-1.20 eV, integrated")
    for row, label, at, top in [(axes[0], "P", 851.8, 76), (axes[1], "M", 853.0, 10)]:
        row[0].set_ylabel(f"{label} at {at:.1f} eV\nstatic intensity ratio (%)")
        for ax, measure in zip(row, ("point", "area")):
            for temperature, style, color in [(0, "o-", "#194f62"), (300, "s--", "#c66c19")]:
                keep = (bounds["incident"] == at) & (bounds["temperature K"] == temperature)
                ax.plot(1000 * bounds["FWHM"][keep], 100 * bounds[f"{measure} lower"][keep],
                        style, color=color, ms=4.5, label=f"model lower bound, {temperature} K")
            ratio = 100 * experiment[f"{measure} ratio"][experiment["incident"] == at]
            ax.axhspan(ratio.min(), ratio.max(), color="#ad3053", alpha=0.35)
            ax.axhline(ratio.mean(), color="#ad3053", lw=1.4, label="published trace, -2 ps")
            ax.set_ylim(0, top)
    for ax in axes[1]:
        ax.set_xlabel("total Gaussian FWHM in the model (meV)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False)
    fig.suptitle("Ni L3    /    equal local dipoles, arbitrary relative phase")
    fig.subplots_adjust(wspace=0.10, hspace=0.11, bottom=0.15, top=0.90)
    fig.savefig(FIGURES / "fig20_static_control.png")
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
    pair_levels()
    pair_absorption()
    pair_cuts()
    pair_ligand()
    cluster_levels()
    cluster_absorption()
    cluster_cuts("pre-edge of the experiment", "incident at the pre-edge of the experiment, 851.8 eV", "fig15_cluster_cuts_experiment.png")
    cluster_cuts("own pre-edge", "each set at its own pre-edge", "fig16_cluster_cuts_own.png")
    cluster_lines()
    mechanism_cuts()
    optical_window()
    static_control()


if __name__ == "__main__":
    main()
