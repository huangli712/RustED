"""Exploratory interleaved reference after the fixed validation benchmark.

Estimate a relative phase using two times and two signed energy channels,
without feeding decay rates or detector tensors to the inverse. This is not
an extra training step for the absolute-phase benchmark.
"""

from copy import copy
from dataclasses import replace

from validation import Challenge, Forecast, OUT, PHOTONS, counts_basis, forward, rd, save, simulate

import numpy as np


N = 4096


def area(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def oriented(x, y, hand):
    # If noise reverses one determinant near a node, project its product
    # onto the physical nonnegative half-line. Keep the trial in the score.
    return np.sign((x + y) * hand) * np.sqrt(np.maximum(0.0, x * y))


def relative(a, b):
    """Each array: trial x two delays x chirp x two measured energy channels."""
    u, v = a[:, 0], a[:, 1]
    w, x = b[:, 0], b[:, 1]
    hand = area(u, v) + area(w, x)
    cosine = oriented(area(u, x), area(w, v), hand)
    sine = oriented(area(u, w), area(v, x), hand)
    return np.sum(cosine + 1j * sine, axis=1)


def invariant_test():
    # Different, unknown, full-rank real maps for the two chirps. Each
    # preparation and time can have its own positive attenuation.
    rng = np.random.default_rng(95032)
    theta, delta = rng.uniform(-np.pi, np.pi, (2, N))
    matrix = rng.normal(size=(N, 2, 2, 2))

    def vectors(phase):
        angle = phase[:, None] + np.array([0.0, np.pi / 2])
        unit = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        v = np.einsum("ntj,nbjk->ntbk", unit, matrix)
        return v * np.exp(rng.uniform(-2.0, 2.0, size=(N, 2, 2, 1)))

    value = relative(vectors(theta), vectors(theta + delta))
    rd.check("area identity with unknown linear maps", np.angle(value * np.exp(-1j * delta)), 1e-9)


def channels(counts):
    n = len(counts)
    flat = counts.reshape(2 * n, 2, 2, 2, 6)
    _, s = rd.swap(flat)
    return s.reshape(n, 2, 2, 2, 3).sum(axis=-1)


def delay_only(counts):
    # Ordinary transform-limited sum measured at the same two times.
    # With no relative amplitude correction, the two times need not have
    # equal contrast. The minus sign compensates the positive beat phase.
    trace = channels(counts).sum(axis=(2, 3))
    return trace[:, 0] - 1j * trace[:, 1]


def errors(value, delta):
    err = np.abs(np.angle(value * np.exp(-1j * delta), deg=True))
    err[value == 0] = 180.0
    return err


def samples(t, delays, case, chirp):
    # Matched nominal count budgets. Duplicate b=0 instead of adding
    # exposures. The ordinary and shaped experiments have independent shots.
    positive = forward(t, delays, case, step=0.5, chirps=(chirp, -chirp, 0.0))
    return [counts_basis(positive[:, :, :, [i, j]], case) for i, j in [(0, 1), (2, 2)]]


def run(t, fit, case, other, scale, seed, *, dilute=False, gap=None, chirp=1.5):
    rng = np.random.default_rng(seed)
    theta, delta = rng.uniform(-np.pi, np.pi, (2, N))
    if gap is not None:
        # Change only the bright splitting in the forward dynamics, not
        # the clock, the estimator, the midpoint or the core matrix elements.
        t = copy(t)
        t.gap = gap
    left = samples(t, fit.delays[:2], case, chirp)
    right = samples(t, fit.delays[:2], other, chirp) if case != other else [x.copy() for x in left]
    for basis in right:
        basis[1:] *= 0.75
    if dilute:
        # Independent fractions of phase-randomized shots at each preparation
        # and delay. All arms and chirps see the same mixture at a setting.
        for arm in (left, right):
            fractions = rng.uniform(0.4, 1.0, size=(N, 2, 1, 1, 1, 1))
            for j, form in enumerate(arm):
                phase = theta if arm is left else theta + delta
                arm[j] = form[0] + fractions * (simulate(form, phase) - form[0])
    else:
        left = [simulate(x, theta) for x in left]
        right = [simulate(x, theta + delta) for x in right]
    a, b = left[0] * scale, right[0] * scale
    clean = relative(channels(a), channels(b))
    if gap is not None:
        # At actual separation alpha the normalized product gives
        # sin^2(delta)/sin^2(alpha), clipped to [0,1] by the estimator.
        sine = np.sin(delta) / np.sin(gap * (fit.delays[1] - fit.delays[0]) / rd.HBAR)
        rd.check("wrong gap sine law", np.sin(np.angle(clean)) - np.clip(sine, -1.0, 1.0), 0.001)
    if case.name == "reference" and case == other:
        rd.check("causal quarter-period area phase in degrees", errors(clean, delta), 0.01)
    if case.name == "reference" and other.clock:
        rd.check(
            "differential timing bias in degrees",
            errors(clean, delta + fit.omega * other.clock),
            0.01,
        )
    total = (a + b).sum() / N
    first, second = rng.poisson(a), rng.poisson(b)
    observed = relative(channels(first), channels(second))
    # Same counts: subtract the phases obtained with the old absolute fit
    # at each delay, then average the two unit phasors. The second fit also
    # uses the old long-delay kernels, without the injected relative phase.
    ratios = []
    for j in range(2):
        za, _ = fit.predict(first[:, j])
        zb, _ = fit.predict(second[:, j])
        ratios.append(np.exp(1j * np.angle(zb * za.conj())))
    a0, b0 = left[1], right[1]
    budget = total * N / (a0 + b0).sum()
    conventional = (
        delay_only(rng.poisson(b0 * budget)) * delay_only(rng.poisson(a0 * budget)).conj()
    )
    phase = errors(observed, delta)
    return (
        case.name,
        other.name,
        scale * PHOTONS,
        total,
        np.median(np.angle(clean * np.exp(-1j * delta), deg=True)),
        np.max(errors(clean, delta)),
        np.median(phase),
        np.percentile(phase, 90),
        np.mean(phase > 10),
        np.percentile(errors(sum(ratios), delta), 90),
        np.percentile(errors(conventional, delta), 90),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    invariant_test()
    t = rd.Test(rd.co.Ion("cu"), cu=True, angle=np.pi / 4).calibrate()
    fit = Forecast(t)
    reference = Challenge("reference")
    clock = Challenge("clock_3", clock=3.0)
    spread = Challenge("spread_16", spread=16.0)
    rows = []
    for i, case in enumerate(
        [
            reference,
            clock,
            spread,
            Challenge("transfer_150", transfer=1 / 150),
            Challenge("dephase_400", dephase=1 / 400),
            Challenge("wings_5", wing=0.05),
            Challenge("sweep_15", slope=0.00015),
            Challenge("joint_1", gain=0.01),
            Challenge("mixed", clock=3.0, transfer=1 / 150, wing=0.05),
        ]
    ):
        rows.append(run(t, fit, case, case, 1.0, 317000 + i))
    for i, other in enumerate(
        [clock, spread, replace(reference, name="transfer_150", transfer=1 / 150)]
    ):
        rows.append(run(t, fit, reference, other, 1.0, 317100 + i))
    for i, scale in enumerate([0.1, 0.3, 3.0]):
        rows.append(run(t, fit, reference, reference, scale, 317200 + i))
    for i, scale in enumerate((1.0, 3.0)):
        case = Challenge("dilution")
        rows.append(run(t, fit, case, case, scale, 317300 + i, dilute=True))
    for i, gap in enumerate((0.052, 0.045)):
        case = Challenge(f"gap_{1000*gap:g}")
        rows.append(run(t, fit, case, case, 1.0, 317400 + i, gap=gap))
    for i, chirp in enumerate((1.0, 2.0)):
        case = Challenge(f"chirp_{chirp:g}")
        rows.append(run(t, fit, case, case, 1.0, 317500 + i, chirp=chirp))
    save(
        "relative",
        "ref target photons_per_start total bias_deg clean_max_deg median_deg p90_deg above10 fitted_p90_deg unchirped_p90_deg",
        rows,
    )
    print(
        f"{len(rows)} interleaved tests of {N} phases; invariant error {rd.co.CHECKS[0][1]:.3g} rad"
    )


if __name__ == "__main__":
    main()
