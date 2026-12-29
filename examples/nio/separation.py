"""Conditional phase-risk bounds for balanced Cu M-edge counting experiments.

This is an exploratory design calculation, NOT part of the frozen holdout.
The visibility of a preparation may vary between delays, but is shared by
all its bins and all four pump/arm combinations at a given delay.
"""

from itertools import combinations

import validation as v

import numpy as np


COUNT = 372_074
FLOOR = 0.65
TURN = np.deg2rad(6.0)
TOL = np.deg2rad(10.0)
SIGNS = np.array([1.0, -1.0])


def unit(angle):
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1)


def model(parts):
    """Bin probabilities w and signed contrast rows a, before visibility loss.

    Sum equal-mean pump/arm cells of the same sign. Their conditional split is
    a fair coin independent of the unknown phase. This loses no information.
    """
    dc = parts[:2, :, 0].real.sum(axis=0)
    cross = parts[2, :, 0] * 0.8 * np.sqrt(np.prod(v.POP) / 2)
    w = dc / dc.sum(axis=-1, keepdims=True)
    a = 2 * np.stack([cross.real, -cross.imag], axis=-1) / dc[..., None]
    if np.any(w <= 0) or np.max(np.linalg.norm(a, axis=-1)) >= 1:
        raise ValueError("nonpositive photon intensity")
    return w, a


def probabilities(w, a, z):
    contrast = (a * z[..., None, :]).sum(axis=-1)
    return w[..., None] * (1 + contrast[..., None] * SIGNS) / 2


def gram(w, a):
    return (a.swapaxes(-2, -1) * w[..., None, :]) @ a


def verify_signs(parts):
    # Start with the four physical exposures in the challenge, undo their
    # known unequal gains, and compare all signs and all retained bins.
    basis = v.counts_basis(parts, v.Challenge("reference"))
    phases = np.array([-1.33, 0.0, 0.97])
    raw = v.simulate(basis, phases)
    raw /= np.outer([1.005, 0.995], [0.7, 1.3])[:, :, None, None]
    counts = np.stack(
        [raw[:, :, 0, 0] + raw[:, :, 1, 1], raw[:, :, 0, 1] + raw[:, :, 1, 0]], axis=-1
    )
    counts /= counts.sum(axis=(-2, -1), keepdims=True)
    w, a = model(parts)
    v.check("sign aggregation", probabilities(w, a, unit(phases)[:, None, None]) - counts)


def hard_pair(w, a, floor, directions):
    """Two phases of ONE preparation with equal major-axis projections.

    The other preparation exchanges the alternatives, so the two possible
    relative phases are 4*TURN apart. Different start phases are allowed.
    """
    blind = np.arctan2(directions[:, 1], directions[:, 0]) % np.pi
    ordered = np.sort(blind)
    extended = np.r_[ordered, ordered[0] + np.pi]
    j = np.argmax(np.diff(extended))
    phase = extended[j : j + 2].mean() + TURN * SIGNS
    projection = np.sin(phase[:, None] - blind)
    visibility = floor * np.max(abs(projection), axis=0) / abs(projection)
    if visibility.min() < floor - 1e-12 or visibility.max() > 1 + 1e-12:
        raise ValueError("adversarial visibility outside the allowed range")
    z = visibility[..., None] * unit(phase)[:, None]
    v.check("major component matched", np.sum((z[0] - z[1]) * directions[:, ::-1] * SIGNS, axis=1))
    return phase, visibility, probabilities(w, a, z)


def distance(pair):
    # Squared distance of the square-root Poisson means, not a chi-square.
    return np.sum((np.sqrt(pair[0]) - np.sqrt(pair[1])) ** 2, axis=(-2, -1))


def lower(d):
    return 0.5 * np.exp(-d) / (1 + np.sqrt(-np.expm1(-d)))


def interval(t, plain, probes, chirps, delays):
    """Enclose the unchirped templates between delays, not just at the grid points.

    Factor out the common decay and rotate away free precession. Bound the
    missing pre-creation field in absolute value, BEFORE detector averaging.
    """
    g = t.gain
    mass = -0.002 * np.diff(v.ndtr((v.EDGES[:, None] - g.axis) / v.DETECTOR), axis=0)
    masks = (t.mask.any(axis=1), t.mask.any(axis=0))
    r = v.RATES
    q = r.mean()
    omega = t.gap / v.HBAR
    var = v.JITTER**2
    width = v.BANDWIDTH
    field_var = (v.HBAR / width) ** 2 / 2
    envelope = (2 * np.pi * width**2) ** (-0.25) * np.exp((r * v.HBAR / (4 * width)) ** 2)

    def tail(rate, tilt):
        return v.ndtr((-v.FIRST + field_var * rate / 2 + tilt * var) / np.sqrt(field_var + var))

    profiles, population, missing = [], [], []
    for j, mask in enumerate(masks):
        x = g.x[:, np.flatnonzero(mask)[0]] - 0.5j * v.HBAR * r[j]
        profiles.append(v.rd.packet(x, 0.0, width, None, np.inf))
        diagonal = np.diagonal(g.gram, axis1=1, axis2=2)[:, mask].mean(axis=1).real
        k = v.POP[j] * np.exp(-r[j] * v.FIRST + var * r[j] ** 2 / 2)
        population.append(k * (mass @ (diagonal * abs(profiles[j]) ** 2)))
        missing.append(k * (mass @ diagonal) * envelope[j] ** 2 * 2 * tail(r[j], r[j]))
    c, eps = np.array(population), np.array(missing)
    path = g.gram[:, t.mask] @ t.unit.conj()
    factor = 1.6 * np.sqrt(np.prod(v.POP) / 2)
    z = q - 1j * omega
    y = (
        factor
        * (mass @ (path * profiles[0] * profiles[1].conj()))
        * np.exp(-z * v.FIRST + var * z**2 / 2)
    )
    error = (
        factor
        * (mass @ abs(path))
        * np.prod(envelope)
        * tail(r, q).sum()
        * np.exp(-q * v.FIRST + var * q**2 / 2)
    )
    dt = delays - v.FIRST
    residual = plain[:2, :, 0, 0] * np.exp(np.outer(r, dt))[:, :, None] - c[:, None]
    v.check("population tail envelope", max(0.0, v.peak(residual / eps[:, None]) - 1))
    residual = factor * plain[2, :, 0, 0] * np.exp(z * dt[:, None]) - y
    v.check("complex tail envelope", max(0.0, v.peak(residual / error) - 1))

    # Check the shaped pulse separately with the causal energy-domain kernel.
    nodes, weights = v.rd.roots_hermitenorm(32)
    lifetime = np.where(masks[0], 1 / r[0], 1 / r[1])
    matrix = np.zeros_like(g.gram)
    for node, weight in zip(nodes, weights):
        delay = v.FIRST + node * v.JITTER
        a = v.rd.packet(g.x, -1.0, width, delay, lifetime)
        matrix += (
            weight
            / np.sqrt(2 * np.pi)
            * g.gram
            * a[:, :, None]
            * a[:, None, :].conj()
            * np.exp(-1j * t.phase * delay)
        )
    dc = [mass @ v.rd.contract(matrix, np.diag(m * v.POP[j] / 2)) for j, m in enumerate(masks)]
    expected = np.array(dc + [mass @ (matrix[:, t.mask] @ t.unit.conj())])
    v.check(
        "negative chirp vs causal erfc",
        (expected - probes[:, 0, 0, chirps.index(-1.0)]) / v.peak(expected),
        2e-6,
    )

    # Each term is monotone in each subinterval, in opposite directions.
    d = np.linspace(0.0, (r[0] - q) * dt[-1], 257)
    floor = (c[0] - eps[0]) * np.exp(-d[1:, None]) + (c[1] - eps[1]) * np.exp(d[:-1, None])
    if np.any(floor <= abs(y) + error):
        raise ValueError("continuous probability enclosure failed")
    return floor, y, error


def unshaped(w, a, floor, times, envelope):
    """Bound for any preselected allocation over at most `times` delays.

    Compute an analytic envelope, then check it by enumerating all layouts.
    The two preparations may even use different subsets of the delay grid.
    """
    h = np.pi / (2 * times)
    largest = floor * np.sin(h + TURN) / np.sin(h - TURN)
    if largest > 1:
        raise ValueError("not enough freedom in visibility for this construction")
    length = floor * np.sin(2 * TURN) / np.sin(h - TURN)
    weight = w / (1 - largest**2 * np.sum(a**2, axis=-1))
    values, axes = np.linalg.eigh(gram(weight, a))
    # Test the Rayleigh quotient along the first weak axis, co-rotated
    # at every delay. Bounds on both denominators hold on entire intervals.
    minimum, y, error = envelope
    axis = axes[0, :, 0]
    component = abs(y.real * axis[0] - y.imag * axis[1]) + error
    divisor = minimum * (1 - (largest * (abs(y) + error) / minimum) ** 2)
    weak = np.max(np.sum(component**2 / divisor, axis=1) / minimum.sum(axis=1))
    v.check("continuous vs sampled weak axis", max(0.0, values[:, 0].max() - weak))
    ceiling = length**2 * weak / 4
    worst = 0.0
    layouts = 0
    for ids in combinations(range(len(w)), times):
        idx = list(ids)
        _, _, pair = hard_pair(w[idx], a[idx], floor, axes[idx, :, 0])
        worst = max(worst, distance(pair).max())
        layouts += 1
    v.check("analytic root distance envelope", max(0.0, worst / ceiling - 1))
    return layouts, largest, ceiling, worst


def projection(w, a):
    """Linear signed-bin estimator. Identity response, covariance G^-1 per photon."""
    g = gram(w, a)
    l = np.linalg.solve(g, a.T)
    v.check("calibrated phase response", (l * w) @ a - np.eye(2))
    v.check("Poisson covariance", ((l * w) @ l.T) @ g - np.eye(2))
    return l, np.linalg.eigvalsh(g)[0], np.linalg.norm(l, axis=0).max()


def upper(eigenvalue, maximum, count, floor, bias=0.0):
    """Bernstein bounds for Poisson sums, then condition on preparation A's error."""

    def tail(angle):
        x = np.maximum(0.0, floor * np.sin(angle) - bias)
        return np.exp(-(count / 2) * x**2 / (2 / eigenvalue + 2 * maximum * x / 3))

    # Upper staircase, not midpoint quadrature: a deterministic inequality.
    grid = np.linspace(0, TOL, 401)
    survival = np.minimum(1.0, 2 * tail(grid))
    conditional = np.minimum(1.0, tail(TOL) + tail(TOL - grid))
    return min(1.0, conditional[0] + np.diff(conditional) @ survival[:-1])


def design(t, step):
    case = v.Challenge("reference")
    omega = t.gap / v.HBAR
    delays = v.FIRST + np.arange(13) * np.pi / (12 * omega)
    plain = v.forward(t, delays, case, step=step, chirps=(0.0,))
    verify_signs(plain)
    w, a = (x[:, 0] for x in model(plain))
    chirps = (-1.5, -1.25, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5)
    probes = v.forward(t, delays[:1], case, step=step, chirps=chirps)
    verify_signs(probes)
    envelope = interval(t, plain, probes, chirps, delays)
    weights, contrasts = model(probes)
    templates = []
    for b, weight, contrast in zip(chirps, weights[0], contrasts[0]):
        l, weak, maximum = projection(weight, contrast)
        templates.append((b, weak, maximum, upper(weak, maximum, COUNT, FLOOR)))
        if b == -1.0:
            response = l
            selected = (weak, maximum)
    # Contrast is constant within a preparation for this comparison only.
    # Stack the two unchirped templates, allocating equal counts to both.
    _, stable, cap = projection(w[[0, 6]].ravel() / 2, a[[0, 6]].reshape(-1, 2))
    rows = []
    for floor in (0.4, 0.6, FLOOR):
        bounds = [unshaped(w, a, floor, m, envelope) for m in (2, 3)]
        for count in (100_000, COUNT, 500_000, 1_000_000, 1_500_000):
            shaped = upper(*selected, count, floor)
            constant = upper(stable, cap, count, floor)
            for m, (layouts, largest, ceiling, exact) in enumerate(bounds, start=2):
                rows.append(
                    (
                        floor,
                        count,
                        m,
                        layouts,
                        largest,
                        ceiling,
                        exact,
                        lower(count * ceiling),
                        lower(count * exact),
                        shaped,
                        constant,
                    )
                )
    return np.array(templates), np.array(rows), response, delays, w, a


def third_time(t, delays, w, a):
    """First keep the two-delay adversary fixed, then allow it to change."""
    axes = np.linalg.eigh(gram(w, a))[1][:, :, 0]
    ids = [0, 6]
    phase, visibility, two = hard_pair(w[ids], a[ids], FLOOR, axes[ids])
    mid = [0, 3, 6]
    _, _, three = hard_pair(w[mid], a[mid], FLOOR, axes[mid])
    extra = np.insert(visibility, 1, FLOOR, axis=1)
    z = extra[..., None] * unit(phase)[:, None]
    original = probabilities(w[mid], a[mid], z)
    v.check("middle point preserves endpoints", original[:, [0, 2]] - two)
    shaped = v.forward(t, delays[:1], v.Challenge("reference"), step=0.5, chirps=(-1.0,))
    ws, cs = model(shaped)
    one = probabilities(ws[0], cs[0], z[:, :1])
    rows = []
    for label, pair in [
        ("two", two),
        ("add_midpoint", original),
        ("new_pair", three),
        ("chirped", one),
    ]:
        # Same total mean in every protocol, equal shares across times.
        d = COUNT * distance(pair).mean()
        # The two alternatives exchange A and B. Each has the opposite
        # relative phase. These are bounds on the optimal binary error only.
        affinity = np.exp(-d / 2)
        rows.append((label, d, affinity, lower(d), 0.5 * affinity))
    v.save("third_time", "case root_distance affinity binary_lower binary_upper", rows)


def offset_control(w, a):
    """Paired comparison at fixed exposure. A flat sign gain is not a flat spectrum."""
    rng = np.random.default_rng(5373)
    phase = rng.uniform(-np.pi, np.pi, (2, 32768))
    actual = np.exp(1j * (phase[1] - phase[0]))
    rows = []
    for gain in (0.0, 0.0001, 0.0003, 0.0005, 0.001, 0.005, 0.01, 0.03):
        mu = COUNT / 2 * probabilities(w, a, FLOOR * unit(phase)) * (1 + gain * SIGNS)
        data = rng.poisson(mu) @ SIGNS
        for mode, contrast in [("nominal", a), ("centered", a - w @ a)]:
            l, weak, cap = projection(w, contrast)
            v.check("unit response with flat gain", (l * w) @ a - np.eye(2))
            offset = np.linalg.norm(l @ w)
            if mode == "centered":
                v.check("flat drift rejection", offset)
            variance = 1 + gain * np.linalg.norm(a, axis=1).max()
            bound = upper(weak / variance, cap, COUNT, FLOOR, gain * offset)
            xy = data @ l.T
            z = xy[..., 0] + 1j * xy[..., 1]
            ratio = z[1] * z[0].conj() / actual
            err = np.where(ratio == 0.0, 180.0, abs(np.angle(ratio, deg=True)))
            rows.append((mode, gain, offset, bound, np.percentile(err, 90), np.mean(err > 10.0)))
    v.save("offset", "filter gain offset_norm upper p90_deg above10", rows)


def stress(t, l):
    """Freeze the nominal signed-bin templates; vary the physical response."""
    ref = v.Challenge("reference")
    cases = [
        ref,
        v.Challenge("clock_3", clock=3.0),
        v.Challenge("spread_16", spread=16.0),
        v.Challenge("transfer_150", transfer=1 / 150),
        v.Challenge("dephase_100", dephase=0.01),
        v.Challenge("wings_5", wing=0.05),
        v.Challenge("joint_1", gain=0.01),
        v.Challenge("sweep_15", slope=0.00015),
    ]
    trials = 16384
    rows = []
    rng = np.random.default_rng(291700)
    phase = rng.uniform(-np.pi, np.pi, (2, trials))
    actual = np.exp(1j * (phase[1] - phase[0]))
    for j, case in enumerate(cases):
        w, a = model(v.forward(t, [v.FIRST], case, step=0.5, chirps=(-1.0,)))
        w, a = w[0, 0], a[0, 0]
        if j == 0:
            standard = (w, a, 0.0)
            offset_control(w, a)
        changed = (w, a, case.gain)
        for label, first in [("common", changed), ("differential", standard)]:
            if j == 0 and label == "differential":
                continue
            estimates, clean, totals = [], [], []
            for i, (mass, contrast, gain) in enumerate((first, changed)):
                # Both samples are at the lower visibility bound. Unknown
                # yield is normalized to equal phase-averaged detected counts.
                mu = (
                    COUNT
                    / 2
                    * probabilities(mass, contrast, FLOOR * unit(phase[i]))
                    * (1 + gain * SIGNS)
                )
                totals.append(mu.sum(axis=(-1, -2)).mean())
                for data, values in ((mu, clean), (rng.poisson(mu), estimates)):
                    xy = (data @ SIGNS) @ l.T
                    values.append(xy[:, 0] + 1j * xy[:, 1])

            def error(pair):
                ratio = pair[1] * pair[0].conj() / actual
                return np.where(ratio == 0.0, 180.0, abs(np.angle(ratio, deg=True)))

            err = error(estimates)
            rows.append(
                (
                    case.name,
                    label,
                    sum(totals),
                    np.max(error(clean)),
                    np.percentile(err, 90),
                    np.mean(err > 10.0),
                )
            )
    v.save("calibration", "case change counts clean_sample_max_deg p90_deg above10", rows)


def main():
    v.OUT.mkdir(parents=True, exist_ok=True)
    t = v.rd.Test(v.rd.co.Ion("cu"), cu=True, angle=np.pi / 4).calibrate()
    coarse, first, *_ = design(t, 1.0)
    templates, rows, l, delays, w, a = design(t, 0.5)
    v.check("risk under time-grid refinement", rows[:, 7:] - first[:, 7:], 1e-5)
    v.check("probe choice under refinement", templates[:, -1] - coarse[:, -1], 1e-5)
    v.save("template", "chirp weak_eigenvalue max_photon_weight upper", templates)
    v.save(
        "risk",
        "visibility counts times layouts max_visibility analytical_D_per_photon grid_D_per_photon TL_lower grid_lower shaped_upper stable_TL_upper",
        rows,
    )
    v.save("filter", "upper_eV lower_eV real imag", zip(v.EDGES[:-1], v.EDGES[1:], *l))
    third_time(t, delays, w, a)
    stress(t, l)
    checks = {}
    for name, error, tol in v.rd.co.CHECKS:
        checks.setdefault((name, tol), []).append(error)
    v.save(
        "design_checks",
        "check n max_error tolerance",
        [(name, len(err), max(err), tol) for (name, tol), err in checks.items()],
    )
    print(f"{len(checks)} groups passed, {len(v.rd.co.CHECKS)} checks. Tables: {v.OUT}")


if __name__ == "__main__":
    main()
