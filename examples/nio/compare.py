"""Compare conditional Ni L3 responses without peak-normalizing the inputs.

Run after --cluster. A common 10% admixture is an intensity diagnostic,
not an estimate of any level's optical population. The two sites are
resolved separately; no relative scattering phase is assumed.
"""

import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
INCIDENT = (851.8, 853.0)
TARGETS = (-0.75, 0.60)
FRACTION = 0.10
HALF_RESOLUTION = 0.045
KB = 8.617333262e-5


def rows(name):
    with (DATA / f"cluster_{name}.tsv").open() as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def spectra(name, header, size):
    """Read contiguous equal-grid cuts; reject incomplete or duplicate cuts."""
    table = np.loadtxt(DATA / f"cluster_probe_{name}.tsv", delimiter="\t", skiprows=1, dtype=header)
    cuts = {}
    grid = table[:size]["x"]
    if len(grid) != size or not np.all(np.diff(grid) > 0):
        raise ValueError(f"Invalid {name} grid")
    for block in table.reshape(-1, size):
        key = tuple(block[0][col] for col in header.names[:-2])
        if key in cuts or any(np.any(block[col] != val) for col, val in zip(header.names, key)):
            raise ValueError(f"Duplicate or misaligned {name} cut {key}")
        if not np.array_equal(grid, block["x"]) or not np.all(np.isfinite(block["y"])):
            raise ValueError(f"Invalid {name} cut {key}")
        cuts[key] = block["y"]
    return grid, cuts


def maximum(x, y, lo, hi):
    """Strongest positive local maximum strictly inside the requested window."""
    peaks = np.flatnonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:])) + 1
    inside = peaks[(x[peaks] > lo) & (x[peaks] < hi) & (y[peaks] > 0)]
    if not len(inside):
        return np.nan, 0.0
    k = inside[np.argmax(y[inside])]
    return x[k], y[k]


def scenarios(site, states, optical, thermal):
    """A whole energy level at a time, then explicit population controls."""
    level = np.array([int(r["level"]) for r in states])
    energy = np.array([float(r["energy"]) for r in states])
    ct = np.array([float(r["CT1"]) + float(r["CT2"]) for r in states])
    for j in np.unique(level):
        mask = level == j
        if energy[mask].min() < 0.30:
            continue
        yield f"level {j}", mask
    if site == "ion":
        yield "ion dd", (energy > 1.0) & (energy < 1.12)
        yield "ion CT", energy > 6.8
        return
    yield "low dd", (energy >= 0.70) & (energy < 0.90)
    yield "middle dd", (energy >= 0.90) & (energy < 1.00)
    yield "upper dd", (energy >= 1.00) & (energy <= 1.15)
    yield "lowest CT", (ct >= 0.5) & (energy < 4.6)
    yield "CT below pump", (ct >= 0.5) & (energy >= 4.61) & (energy <= 4.66)
    yield "CT above pump", (ct >= 0.5) & (energy > 4.66) & (energy <= 4.71)
    # Conditional, flat incident spectral density in a diagnostic window.
    # Weights are on levels, distributed equally among degenerate partners.
    strengths = np.array([optical[j] / np.count_nonzero(level == j) for j in level])
    near = strengths * (np.abs(energy - 4.66) <= 0.05)
    if near.sum() > 1e-12:
        yield "axial current", near
    warmed = np.array([thermal.get(j, 0.0) / np.count_nonzero(level == j) for j in level])
    if not np.isclose(warmed.sum(), sum(thermal.values()), rtol=1e-9, atol=1e-15):
        raise ValueError("A thermally accessible pump level was not probed")
    if warmed.sum() > 1e-12:
        yield "thermal current", warmed


def metrics(x, ground, excited):
    """The amplitudes all retain their common incident-flux normalization."""
    delta = FRACTION * (excited - ground)
    mixture = ground + delta
    dd = mixture[(x >= 0.9) & (x <= 1.2)].max()
    values = [dd]
    for target, bounds in zip(TARGETS, [(-1.5, -0.2), (0.3, 0.9)]):
        strongest, height = maximum(x, delta, *bounds)
        local, local_height = maximum(
            x, delta, target - HALF_RESOLUTION - 1e-8, target + HALF_RESOLUTION + 1e-8
        )
        inside = np.abs(x - target) <= HALF_RESOLUTION + 1e-8
        area = np.trapezoid(delta[inside], x[inside])
        values.extend([strongest, height / dd, local, local_height / dd, area])
    return delta / dd, values


def pump_weights():
    """The Peierls current is a selection diagnostic, not a population model."""
    transitions = list(rows("pump"))
    starts = {
        int(r["initial"]): (float(r["start energy"]), float(r["norm squared"])) for r in transitions
    }
    if len(starts) != 9:
        raise ValueError("Missing thermal initial states")
    with (DATA / "cluster_pump_windows.tsv").open("w") as handle:
        handle.write("temperature K\thalf window\tfraction\tCT fraction\n")
        for temperature in (0, 300):
            p = {
                i: (np.exp(-e / (KB * temperature)) if temperature else float(i == 0))
                for i, (e, _) in starts.items()
            }
            norm = sum(p[i] * entry[1] for i, entry in starts.items())
            for width in (0.025, 0.05, 0.1, 0.25):
                total = ct = 0.0
                selected = {}
                for row in transitions:
                    if abs(float(row["gap"]) - 4.66) > width:
                        continue
                    w = float(row["current squared"]) * p[int(row["initial"])] / norm
                    total += w
                    if float(row["transfer"]) >= 0.5:
                        ct += w
                    j = int(row["level"])
                    selected[j] = selected.get(j, 0.0) + w
                handle.write(f"{temperature}\t{width}\t{total:.10e}\t{ct:.10e}\n")
                if temperature == 300 and width == 0.05:
                    thermal = selected
    return thermal


def static_bounds(initial, loss, rixs):
    """Phase-independent bounds for two equal local dipoles on the same grid.

    Apply triangle inequalities before averaging over thermal populations
    or broadening. Upper-bound the denominator, lower-bound the numerator.
    """
    states = [r for r in initial if r["site"] == "Ni1" and float(r["energy"]) < 0.30]
    indices = [int(r["initial"]) for r in states]
    energies = np.array([float(r["energy"]) for r in states])
    if indices != list(range(9)):
        raise ValueError("Incomplete thermal manifold")
    dd = (loss >= 0.90) & (loss <= 1.20)
    partner = (loss >= 0.65) & (loss <= 0.85)
    with (DATA / "cluster_static_bound.tsv").open("w") as handle:
        handle.write(
            "incident\ttemperature K\tFWHM\tpoint lower\tarea lower"
            "\tNi1 partner area\tNi2 partner area\tNi1 dd1 area\tNi2 dd1 area\n"
        )
        for at in INCIDENT:
            a, b = [np.sqrt([rixs[site, i, at] for i in indices]) for site in ("Ni1", "Ni2")]
            for temperature in (0, 300):
                weights = np.exp(-energies / (KB * temperature)) if temperature else energies == 0.0
                # The two local spectra also bound any common relative amplitude
                # by the triangle inequality applied to the integrated windows.
                spectra = [
                    np.average(v**2, axis=0, weights=weights) for v in (a - b, a + b, a, b)
                ]
                for width in (0.09, 0.15, 0.20, 0.25, 0.30, 0.35):
                    curves = spectra
                    if width > 0.09:
                        sigma = np.sqrt(width**2 / (8 * np.log(2)) - 0.0382**2)
                        shifts = np.arange(-240, 241) * (loss[1] - loss[0])
                        kernel = np.exp(-0.5 * (shifts / sigma) ** 2)
                        curves = [
                            np.convolve(y, kernel / kernel.sum(), mode="same") for y in spectra
                        ]
                    lower, upper, first, second = curves
                    point = np.interp(0.75, loss, lower) / upper[dd].max()
                    area = np.trapezoid(lower[partner], loss[partner]) / np.trapezoid(
                        upper[dd], loss[dd]
                    )
                    local = [
                        np.trapezoid(y[window], loss[window])
                        for window in (partner, dd)
                        for y in (first, second)
                    ]
                    values = "\t".join(f"{v:.10e}" for v in (point, area, *local))
                    handle.write(f"{at}\t{temperature}\t{width}\t{values}\n")


def main():
    with (DATA / "checks_cluster.tsv").open() as handle:
        checks = list(csv.DictReader(handle, delimiter="\t"))
    covered = sum("conditional absorption curves" in r["check"] for r in checks)
    if covered != 3 or any(r["passed"] != "yes" for r in checks):
        raise ValueError("Run --cluster successfully before interpreting spectra")
    keys = [("site", "U3"), ("initial", int)]
    xy = [("x", float), ("y", float)]
    omega, xas = spectra("xas", np.dtype(keys + xy), 1501)
    loss, rixs = spectra("rixs", np.dtype(keys + [("incident", float)] + xy), 1201)
    optical = {int(r["level"]): float(r["fraction"]) for r in rows("optical")}
    initial = list(rows("probe_initial"))
    thermal = pump_weights()
    static_bounds(initial, loss, rixs)
    header = [
        "site",
        "set",
        "states",
        "initial energy",
        "initial CT",
        "delta XAS peak",
        "mixture XAS peak",
        "delta XAS at P",
        "incident",
        "dd1 height",
    ]
    for prefix in ("gain", "positive"):
        header.extend(
            [
                f"{prefix} peak",
                f"{prefix} height/dd1",
                f"{prefix} near target",
                f"{prefix} near height/dd1",
                f"{prefix} target area",
            ]
        )
    with (DATA / "cluster_comparison.tsv").open("w") as summary, (
        DATA / "cluster_difference.tsv"
    ).open("w") as curves, (DATA / "cluster_xas_difference.tsv").open("w") as absorption:
        writer = csv.writer(summary, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        curves.write("site\tset\tincident\tloss\tdifference/dd1\n")
        absorption.write("site\tset\tenergy\tdifference/ground\n")
        for site in ("ion", "Ni1", "Ni2"):
            states = [r for r in initial if r["site"] == site]
            indices = [int(r["initial"]) for r in states]
            ground = np.array([int(r["level"]) == 0 for r in states])
            energies = [float(r["energy"]) for r in states]
            ct = [float(r["CT1"]) + float(r["CT2"]) for r in states]
            a = np.array([xas[site, m] for m in indices])
            cuts = {at: np.array([rixs[site, m, at] for m in indices]) for at in INCIDENT}
            for label, weights in scenarios(site, states, optical, thermal):
                reference = ground
                if label == "thermal current":
                    en = np.array(energies)
                    reference = np.exp(-en / (KB * 300)) * (en < 0.30)
                g = np.average(a, axis=0, weights=reference)
                if not weights.any():
                    raise ValueError(f"Empty set: {site} {label}")
                dx = FRACTION * (np.average(a, axis=0, weights=weights) - g)
                x_peak = maximum(omega, dx, 849, 852.5)[0]
                mix_peak = maximum(omega, g + dx, 849, 852.5)[0]
                common = [
                    np.average(energies, weights=weights),
                    np.average(ct, weights=weights),
                    x_peak,
                    mix_peak,
                    np.interp(INCIDENT[0], omega, dx),
                ]
                if not label.startswith("level "):
                    for x, y in zip(omega, dx / g.max()):
                        absorption.write(f"{site}\t{label}\t{x:.2f}\t{y:.10e}\n")
                for at, data in cuts.items():
                    base = np.average(data, axis=0, weights=reference)
                    excited = np.average(data, axis=0, weights=weights)
                    normalized, values = metrics(loss, base, excited)
                    numbers = [*common, at, *values]
                    writer.writerow(
                        [site, label, np.count_nonzero(weights), *(f"{x:.10g}" for x in numbers)]
                    )
                    if not label.startswith("level "):
                        for x, y in zip(loss, normalized):
                            curves.write(f"{site}\t{label}\t{at}\t{x:.3f}\t{y:.10e}\n")


if __name__ == "__main__":
    main()
