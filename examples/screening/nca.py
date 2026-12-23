#!/usr/bin/env python3
"""The published NCA spectra against the exact spectra of this study.

Two published comparisons of the non-crossing approximation (NCA) with
an exact solution are repeated point by point, the exact spectra being
those of ``data/atomic_xas.tsv``:

* Fig. 8 of Golež, Paprotzki, Werner and Eckstein, PRB 111, 045147
  (2025), arXiv:2409.06314v1, page 11, a vector figure. Its exact (gray)
  and NCA (blue) curves are read from the paths of the PDF, the energy
  axis from the ticks of the figure and the intensity scale from the
  published exact curves against the table, which hold the same spectra.
  The NCA curves are at the temperature ``1/50`` and the exact ones at
  zero (the caption of the figure); the exact spectrum at ``1/50`` is
  added from the thermal Franck-Condon weights.
* Fig. 9 of Paprotzki and Eckstein, PRB 112, 205126 (2025): the figure
  data of the ZFDM repository, record 18067, ``fig_data.zip``, the NCA,
  OCA and third order spectra of its four points, all at ``T = 1/50``,
  against the independent boson form of the table (its column
  ``reference``), after the subtraction of their constant far from the
  lines and a common area on the window.

Neither source is in the repository; both are published under CC BY.
With the defaults they are looked up in ``/tmp/opencode/screening/nca``::

    curl -L https://arxiv.org/pdf/2409.06314v1 -o golez_v1.pdf
    curl -L "https://www.fdr.uni-hamburg.de/record/18067/files/fig_data.zip?download=1" -o fig_data.zip
    python3 examples/screening/nca.py [--pdf PATH] [--zip PATH] [--data DIR]

A missing source leaves its part out. The digitized curves go to
``data/nca_golez.tsv`` and ``data/nca_paprotzki.tsv``, the measures of
the deviation to ``data/nca_metrics.tsv``, the figures to
``figures/fig11`` to ``figures/fig13``.

The measures of a curve against the exact one on the window: ``d1`` the
weight moved, the integral of the difference over that of the exact
curve; ``d1_smooth`` the same once both are broadened by a Gaussian of
the width ``SMOOTHING``, which makes the positions of the lines within
that width not count and the distribution of the weight over the lines
count (two Lorentzians of the half width 0.1 displaced by 0.1 alone
move 0.59); ``peak_shift`` the peak of the curve minus the peak of the
exact one; ``height`` the ratio of the heights; ``mean_shift`` the
difference of the first moments on the window; ``spacing`` the distance
of the strongest maximum above the peak in units of the line spacing
(Fig. 8); ``floor`` how far the published exact curve is from the table,
the floor of everything read from the figure.
"""

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.special import ive
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import plot  # noqa: E402

CACHE = Path("/tmp/opencode/screening/nca")
PDF_SHA256 = "19de2e5ad57d21499b6fd08de1b43339b29ab9272f7912878b26e2747f0a8f3c"
ZIP_SHA256 = "30c9531b6df32fe51491a05df17b8d2d3eaf729cc8292d73b61a392072df7dab"
METHODS = [("nca", "NCA"), ("oca", "OCA"), ("thirdorder", "third order")]
COLUMNS = ("paper", "case", "method", "d1", "d1_smooth", "d1_thermal", "peak_shift", "height", "mean_shift", "spacing", "floor")
# the half width of the core-hole line, the temperature of the NCA curves
# of both figures, the width of the broadening of `d1_smooth`
GAMMA = 0.1
TEMPERATURE = 1.0 / 50.0
SMOOTHING = 0.2
# the windows of the comparison: the axes of Fig. 8, and around the lines
# of Fig. 9, in units of gamma^2 / omega0 and of omega
WINDOW_GOLEZ = (-2.0, 5.0)
WINDOW_PAPROTZKI = (-3.0, 6.0)


def checked(path, sha256):
    """The path of an unchanged source, or None with a message."""
    if path is None or not Path(path).exists():
        print(f"{path} is missing: its part is left out (see the docstring)")
        return None
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha256:
        print(f"{path} is not the source this script was written for: its part is left out")
        return None
    return path


def write(name, columns, rows):
    """The `rows` of a table of `data/`, floats in the exponent of the rest."""

    def cell(value):
        return f"{value:.10e}" if isinstance(value, float) else str(value)

    lines = ["\t".join(columns)]
    lines += ["\t".join(cell(value) for value in row) for row in rows]
    (plot.DATA / f"{name}.tsv").write_text("\n".join(lines) + "\n")
    print(f"{name}.tsv written, {len(rows)} rows")


def franck_condon(lam, omega, temperature):
    """The phonon numbers `m` left in a displaced oscillator of
    `lam = (g / omega)^2` by the absorption and their Franck-Condon
    weights: a Poisson distribution in the vacuum, at the temperature
    `temperature` the Skellam distribution of the means `lam (n + 1)`
    and `lam n`, `n` the Bose occupation."""
    cold = temperature == 0.0 or omega / temperature > 700.0
    occupation = 0.0 if cold else 1.0 / np.expm1(omega / temperature)
    width = np.sqrt(lam * (2.0 * occupation + 1.0))
    spread = int(np.ceil(lam * (2.0 * occupation + 1.0) + 10.0 * width + 20.0))
    if occupation < 1e-300:
        numbers = np.arange(spread + 1)
        return numbers, poisson.pmf(numbers, lam)
    numbers = np.arange(-spread, spread + 1)
    x = omega / temperature
    argument = lam / np.sinh(x / 2.0)
    # the Skellam weights in the logarithm: ive is I_m(z) e^{-z}, zero
    # in the far tail
    with np.errstate(divide="ignore"):
        logarithm = -lam / np.tanh(x / 2.0) + numbers * x / 2.0 + np.log(ive(numbers, argument)) + argument
    return numbers, np.exp(logarithm)


def series(energy, omega, temperature):
    """The absorption of the minimal model of Golež et al., their Eq. (15)
    and its thermal form: the lines `-1 + m omega` of the Franck-Condon
    weights of `lam = 1 / omega`, each a unit Lorentzian of the half
    width `GAMMA`, in the unit of energy `gamma^2 / omega`, which is 1."""
    numbers, weights = franck_condon(1.0 / omega, omega, temperature)
    positions = -1.0 + numbers * omega
    lines = (weights / np.pi)[:, None] * GAMMA / ((energy[None, :] - positions[:, None]) ** 2 + GAMMA**2)
    return lines.sum(axis=0)


def refined_peak(x, y):
    """The abscissa of the maximum of the polyline `(x, y)`: the vertex
    of the parabola through the top three points."""
    k = int(np.argmax(y))
    if 0 < k < len(x) - 1:
        (x0, x1, x2), (y0, y1, y2) = x[k - 1 : k + 2], y[k - 1 : k + 2]
        denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
        curvature = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
        slope = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denominator
        if curvature < 0.0:
            return -slope / (2.0 * curvature)
    return x[k]


def smoothed_distance(x, curve, reference_x, reference, window):
    """The weight moved between the two polylines once both are broadened
    by a Gaussian of the width `SMOOTHING`."""
    low, high = window
    step = SMOOTHING / 10.0
    grid = np.arange(low - 5.0 * SMOOTHING, high + 5.0 * SMOOTHING + step / 2.0, step)
    kernel = np.exp(-0.5 * (np.arange(-50, 51) * step / SMOOTHING) ** 2)
    kernel /= kernel.sum()
    on_grid = np.convolve(np.interp(grid, x, curve), kernel, mode="same")
    of_reference = np.convolve(np.interp(grid, reference_x, reference), kernel, mode="same")
    inside = (grid >= low) & (grid <= high)
    return np.trapezoid(np.abs(on_grid - of_reference)[inside], grid[inside]) / np.trapezoid(of_reference[inside], grid[inside])


def measures(x, curve, reference_x, reference, window):
    """How far the polyline `curve` of the abscissae `x` departs from the
    polyline `reference` on the window: the weight moved with and without
    the broadening, the peak positions, the ratio of the heights and the
    first moments, the last on the window for both."""
    low, high = window
    grid = np.unique(np.r_[low, x[(x > low) & (x < high)], reference_x[(reference_x > low) & (reference_x < high)], high])
    on_grid = np.interp(grid, x, curve)
    of_reference = np.interp(grid, reference_x, reference)
    area = np.trapezoid(of_reference, grid)
    return {
        "d1": np.trapezoid(np.abs(on_grid - of_reference), grid) / area,
        "d1_smooth": smoothed_distance(x, curve, reference_x, reference, window),
        "peak": refined_peak(x, curve),
        "peak_exact": refined_peak(reference_x, reference),
        "height": on_grid.max() / of_reference.max(),
        "mean": np.trapezoid(grid * on_grid, grid) / np.trapezoid(on_grid, grid),
        "mean_exact": np.trapezoid(grid * of_reference, grid) / area,
    }


def entry(paper, case, method, found, warmed, spacing, floor):
    """A row of the table of the measures, in the order of `COLUMNS`."""
    return (paper, case, method, found["d1"], found["d1_smooth"], warmed, found["peak"] - found["peak_exact"], found["height"], found["mean"] - found["mean_exact"], spacing, floor)


def spacing(x, curve, peak, distance):
    """The distance of the strongest local maximum of the polyline above
    `peak + 0.6 distance`, in units of `distance`; NaN without one above
    a twentieth of the main maximum (the NCA of Fig. 8 at `Omega0 = 0.09`
    has only a shoulder above its main peak)."""
    curve = np.asarray(curve)
    maximum = np.zeros(curve.shape, dtype=bool)
    maximum[1:-1] = (np.diff(curve)[:-1] > 0) & (np.diff(curve)[1:] < 0)
    inside = (x > peak + 0.6 * distance) & (curve > 0.05 * curve.max()) & maximum
    if not inside.any():
        return float("nan")
    k = np.flatnonzero(inside)[np.argmax(curve[inside])]
    return (x[k] - peak) / distance


def polyline(drawing):
    """The vertices of a path of straight segments."""
    points = []
    for item in drawing["items"]:
        if item[0] == "l":
            if not points:
                points.append((item[1].x, item[1].y))
            points.append((item[2].x, item[2].y))
    return np.array(points)


def fig8(pdf):
    """The panels of Fig. 8 of Golež et al., in the order of `omega0`: the
    energy axis from the labelled ticks of the left axis, the baseline
    of every spectrum at its tick of `omega0`, the published exact curve
    and the NCA curve as the energies and the points left of that
    baseline, the energy of the dot of the NCA mean."""
    import pymupdf

    page = pymupdf.open(str(pdf))[10]
    drawings = page.get_drawings()
    words = page.get_text("words")
    # the ticks of the frame: single segments of the width of a tick
    ticks = [d for d in drawings if d["type"] == "fs" and len(d["items"]) == 1 and d["items"][0][0] == "l" and abs(d["width"] - 0.3268) < 1e-3]
    horizontal = [d for d in ticks if d["rect"].y0 == d["rect"].y1]
    edge = min(d["rect"].x0 for d in horizontal)
    labelled = []
    for tick in horizontal:
        if tick["rect"].x0 != edge:
            continue
        near = [w for w in words if len(w[4]) == 1 and w[4] in "0123456789" and w[2] <= edge + 0.5 and abs((w[1] + w[3]) / 2.0 - tick["rect"].y0) < 2.5]
        if near:
            labelled.append((tick["rect"].y0, float(near[0][4])))
    # the labels grow by one from a tick to the next above (the smaller y
    # of the PDF); the ticks below the zero carry a minus sign drawn as a
    # path, which the words do not hold, so the longest run of such
    # labels is the energy axis
    labelled.sort(reverse=True)
    step = -np.median(np.diff([y for y, _ in labelled]))
    runs = [[labelled[0]]]
    for below, above in zip(labelled, labelled[1:]):
        if abs(above[0] - below[0] + step) < 0.5 and above[1] - below[1] == 1.0:
            runs[-1].append(above)
        else:
            runs.append([above])
    labelled = max(runs, key=len)
    y = np.array([y for y, _ in labelled])
    value = np.array([v for _, v in labelled])
    slope, centre = np.polyfit(y - y.mean(), value, 1)
    intercept = centre - slope * y.mean()
    if len(labelled) < 2 or np.abs(slope * y + intercept - value).max() > 1e-3:
        raise SystemExit(f"the energy axis of Fig. 8 is not read from its ticks: {labelled}")

    def energy(ordinate):
        return slope * ordinate + intercept

    # the ticks of omega0 at the bottom and their labels
    frequencies = []
    for tick in sorted((d for d in ticks if d["rect"].x0 == d["rect"].x1), key=lambda d: d["rect"].x0):
        near = [w for w in words if abs((w[0] + w[2]) / 2.0 - tick["rect"].x0) < 1.5 and w[4].replace(".", "").isdigit()]
        frequencies.append((float(near[0][4]), tick["rect"].x0))
    # the curves, from the left to the right
    exact = sorted((d for d in drawings if d["type"] == "fs" and len(d["items"]) > 100), key=lambda d: d["rect"].x0)
    nca = sorted((d for d in drawings if d["type"] == "s" and tuple(np.round(d["color"], 3)) == (0.0, 0.0, 1.0) and len(d["items"]) > 10), key=lambda d: d["rect"].x0)
    dots = sorted((d for d in drawings if d["type"] == "fs" and tuple(np.round(d["fill"], 3)) == (0.0, 0.0, 0.545)), key=lambda d: d["rect"].x0)
    if not (len(exact) == len(nca) == len(dots) == len(frequencies) == 7):
        raise SystemExit(f"Fig. 8 is not the figure of seven frequencies: {len(exact)} exact, {len(nca)} NCA, {len(dots)} dots, {len(frequencies)} ticks")
    panels = []
    for (omega0, baseline), published, approximation, dot in zip(frequencies, exact, nca, dots):
        # the published exact curve is a closed shape: from the baseline at
        # the energy zero down to its bottom, up along the curve, and back
        points = polyline(published)
        energies = energy(points[:, 1])
        top = int(np.argmax(energies))
        curve = polyline(approximation)
        panels.append(
            {
                "omega0": omega0,
                "baseline": baseline,
                "exact": (energies[2 : top + 1], baseline - points[2 : top + 1, 0]),
                "nca": (energy(curve[:, 1]), baseline - curve[:, 0]),
                "dot": energy((dot["rect"].y0 + dot["rect"].y1) / 2.0),
            }
        )
    return panels


def golez(pdf):
    """The NCA of Fig. 8 of Golež et al. against the exact spectra."""
    xas = plot.table("atomic_xas", "case", "omega", "reference")
    if xas is None or pdf is None:
        return [], ([], [])
    rows, metrics = [], []
    panels = fig8(pdf)
    for panel in panels:
        omega0 = panel["omega0"]
        part = plot.select(xas, case=f"golez_omega{omega0:.2f}")
        if plot.empty(part):
            continue
        grid = part["omega"] - 4.0  # E_ex
        exact = part["reference"]
        thermal = series(grid, omega0, TEMPERATURE)
        # the scale of the intensity in points per unit of the table: the
        # published exact curve against the table, and how far the two
        # are, the floor of everything read from the figure
        energy, points = panel["exact"]
        inside = (energy >= grid[0]) & (energy <= grid[-1])
        published = np.interp(energy[inside], grid, exact)
        scale = (points[inside] * published).sum() / (published**2).sum()
        floor = np.abs(points[inside] - scale * published).max() / (scale * published).max()
        if floor > 2e-3:
            raise SystemExit(f"the published exact curve at omega0 = {omega0} is not the table: {floor:.1e} of the peak")
        energy_nca, nca = panel["nca"]
        nca = nca / scale
        found = measures(energy_nca, nca, grid, exact, WINDOW_GOLEZ)
        warmed = measures(energy_nca, nca, grid, thermal, WINDOW_GOLEZ)["d1"]
        for e, i in zip(energy_nca, nca):
            rows.append((omega0, "nca", e, i, np.interp(e, grid, exact), np.interp(e, grid, thermal)))
        for e, i in zip(energy[inside], points[inside] / scale):
            rows.append((omega0, "exact_published", e, i, np.interp(e, grid, exact), np.interp(e, grid, thermal)))
        rows.append((omega0, "mean_nca", panel["dot"], float("nan"), float("nan"), float("nan")))
        metrics.append(entry("golez", f"golez_omega{omega0:.2f}", "nca", found, warmed, spacing(energy_nca, nca, found["peak"], omega0), floor))
        panel.update({"grid": grid, "exact_table": exact, "thermal": thermal, "scale": scale, "nca_xy": (energy_nca, nca)})
    return rows, (metrics, panels)


def paprotzki(source):
    """The NCA, OCA and third order spectra of Fig. 9 of Paprotzki and
    Eckstein against the independent boson form of the table."""
    xas = plot.table("atomic_xas", "case", "omega", "reference")
    if xas is None or source is None:
        return [], ([], [])
    rows, metrics, panels = [], [], []
    low, high = WINDOW_PAPROTZKI
    with zipfile.ZipFile(source) as archive:
        for letter in "abcd":
            panel = None
            for method, name in METHODS:
                text = archive.read(f"fig9/fig9{letter}_{method}.txt").decode()
                # "# Omega0=0.4, gamma=0.716, delta=0.5, Gamma=0.1"
                values = {key.strip(): float(value) for key, value in (item.split("=") for item in text.splitlines()[0].lstrip("# ").split(","))}
                data = np.array([[float(v) for v in line.split()] for line in text.splitlines() if line.strip() and not line.startswith("#")])
                omega, intensity = data[:, 3], data[:, 4]
                part = plot.select(xas, case=f"bath_omega{values['Omega0']:.1f}_gamma{values['gamma']:.3f}_delta{values['delta']:.1f}")
                if plot.empty(part):
                    continue
                exact = part["reference"]
                # a constant of the Fourier transform far from the lines,
                # then the area of the exact curve on the window
                intensity = intensity - np.median(intensity[np.abs(omega) > 20.0])
                grid = np.unique(np.r_[low, omega[(omega > low) & (omega < high)], part["omega"][(part["omega"] > low) & (part["omega"] < high)], high])
                intensity = intensity * np.trapezoid(np.interp(grid, part["omega"], exact), grid) / np.trapezoid(np.interp(grid, omega, intensity), grid)
                found = measures(omega, intensity, part["omega"], exact, WINDOW_PAPROTZKI)
                if panel is None:
                    panel = {"letter": letter, "values": values, "grid": part["omega"], "exact": exact, "curves": []}
                    panels.append(panel)
                panel["curves"].append((name, omega, intensity))
                inside = (omega > low) & (omega < high)
                for e, i in zip(omega[inside], intensity[inside]):
                    rows.append((letter, name, e, i, np.interp(e, part["omega"], exact)))
                metrics.append(entry("paprotzki", f"fig9{letter}", name, found, float("nan"), float("nan"), float("nan")))
    return rows, (metrics, panels)


def figure_golez(panels, metrics):
    """Fig. 11: the published NCA of Golež et al. against the exact spectra,
    and the weight it moves against the screening frequency."""
    fig, axes = plot.plt.subplots(2, 4, figsize=(17, 8))
    for ax, panel in zip(axes.flat, panels):
        grid = panel["grid"]
        ax.plot(grid, panel["exact_table"], color="black", lw=1.2, label="exact, T = 0 (table)")
        ax.plot(grid, panel["thermal"], color="gray", ls="--", lw=1.0, label="exact, T = 1/50 (thermal)")
        energy, published = panel["exact"]
        ax.plot(energy, published / panel["scale"], ".", color="black", ms=3, label="exact published (read)")
        ax.plot(*panel["nca_xy"], "-o", color="tab:blue", ms=3, lw=1.2, label="NCA published, T = 1/50 (read)")
        ax.axvline(-1.0, color="0.8", lw=3)
        ax.set_xlim(*WINDOW_GOLEZ)
        ax.set_title(rf"$\Omega_0 = {panel['omega0']:g}$")
        ax.set_xlabel(r"$\omega_{in} - E_{ex}$  [$\gamma^2/\Omega_0$]")
        ax.set_ylabel("XAS")
    axes[0][0].legend(fontsize=7)
    ax = axes.flat[len(panels)]
    frequency = np.array([float(m[COLUMNS.index("case")].removeprefix("golez_omega")) for m in metrics])
    for column, style, label in (("d1", "o--", "weight moved"), ("d1_smooth", "s-", "weight moved, both broadened by 0.2")):
        ax.semilogx(frequency, [m[COLUMNS.index(column)] for m in metrics], style, color="tab:blue", ms=4, label=label)
    ax.set_xlabel(r"$\Omega_0$  [$\gamma^2/\Omega_0$]")
    ax.set_ylabel("NCA against exact")
    ax.set_title("the NCA against the exact spectrum")
    ax.legend(fontsize=7)
    plot.save(fig, "fig11_nca_golez.png")


def figure_golez_peaks(metrics):
    """Fig. 12: the peak of the published NCA of Golež et al. against that
    of the exact spectrum, and the ratio of the heights."""
    frequency = np.array([float(m[COLUMNS.index("case")].removeprefix("golez_omega")) for m in metrics])
    fig, axes = plot.plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].semilogx(frequency, [m[COLUMNS.index("peak_shift")] for m in metrics], "o-", color="tab:blue")
    axes[0].axhline(0.0, color="k", lw=0.5)
    axes[0].set_ylabel(r"NCA peak minus exact peak  [$\gamma^2/\Omega_0$]")
    axes[1].semilogx(frequency, [m[COLUMNS.index("height")] for m in metrics], "o-", color="tab:blue")
    axes[1].axhline(1.0, color="k", lw=0.5)
    axes[1].set_ylabel("NCA height / exact height")
    for ax in axes:
        ax.set_xlabel(r"$\Omega_0$  [$\gamma^2/\Omega_0$]")
    plot.save(fig, "fig12_nca_golez_peaks.png")


def figure_paprotzki(panels):
    """Fig. 13: the published strong-coupling spectra of Fig. 9 of
    Paprotzki and Eckstein against the exact spectrum, on the axes of
    the figure."""
    fig, axes = plot.plt.subplots(2, 2, figsize=(12, 9))
    colors = {"NCA": "tab:blue", "OCA": "tab:orange", "third order": "tab:green"}
    for ax, panel in zip(axes.flat, panels):
        v = panel["values"]
        ax.semilogy(panel["grid"], panel["exact"], color="black", lw=1.5, label="exact (independent boson form)")
        for name, omega, curve in panel["curves"]:
            ax.semilogy(omega, curve, color=colors[name], lw=1.0, label=name)
        shown = (panel["grid"] > -1.0) & (panel["grid"] < 2.5)
        top = max(panel["exact"][shown].max(), *(curve.max() for _, _, curve in panel["curves"]))
        ax.set_xlim(-1.0, 2.5)
        ax.set_ylim(1e-3 * top, 3.0 * top)
        ax.set_title(rf"({panel['letter']})  $\Omega_0 = {v['Omega0']:g}$, $\gamma = {v['gamma']:g}$, $\delta = {v['delta']:g}$")
        ax.set_xlabel(r"$\omega_{in} - E_{ex}$")
        ax.set_ylabel("XAS (units of the table)")
    axes[0][0].legend(fontsize=7)
    plot.save(fig, "fig13_nca_paprotzki.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf", type=Path, default=CACHE / "golez_v1.pdf", help="arXiv:2409.06314v1")
    parser.add_argument("--zip", type=Path, default=CACHE / "fig_data.zip", help="the figure data of the ZFDM record 18067")
    parser.add_argument("--data", type=Path, default=plot.DATA, help="the directory of the tables")
    options = parser.parse_args()
    plot.DATA = options.data
    # the thermal form against the Poisson series at a vanishing temperature
    energy = np.linspace(-2.0, 5.0, 7001)
    cold = np.abs(series(energy, 1.0, 1e-3) - series(energy, 1.0, 0.0)).max() / series(energy, 1.0, 0.0).max()
    print(f"the thermal Franck-Condon weights against the Poisson series at T = 1e-3: {cold:.1e} of the peak")
    rows_golez, (metrics_golez, panels_golez) = golez(checked(options.pdf, PDF_SHA256))
    rows_pe, (metrics_pe, panels_pe) = paprotzki(checked(options.zip, ZIP_SHA256))
    if rows_golez:
        write("nca_golez", ("omega0", "curve", "energy", "intensity", "exact_t0", "exact_t"), rows_golez)
    if rows_pe:
        write("nca_paprotzki", ("panel", "method", "energy", "intensity", "exact"), rows_pe)
    if metrics_golez or metrics_pe:
        write("nca_metrics", COLUMNS, metrics_golez + metrics_pe)
    for m in metrics_golez + metrics_pe:
        take = COLUMNS.index
        print(f"  {m[take('case')]:16s} {m[take('method')]:11s} weight moved {m[take('d1')]:.3f}, broadened {m[take('d1_smooth')]:.3f}; peak shift {m[take('peak_shift')]:+.3f}; height {m[take('height')]:.3f}; mean shift {m[take('mean_shift')]:+.4f}")
    if panels_golez:
        figure_golez(panels_golez, metrics_golez)
        figure_golez_peaks(metrics_golez)
    if panels_pe:
        figure_paprotzki(panels_pe)


if __name__ == "__main__":
    main()
