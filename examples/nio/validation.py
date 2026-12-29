"""Blinded three-delay Cu gain benchmark. See VALIDATION.md for conventions."""

from dataclasses import dataclass

import readout as rd
from coherence import BANDWIDTH, DETECTOR, FWHM, HBAR, check, peak

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import expm
from scipy.special import ndtr
from scipy.stats import chi2


FIRST = 120.0
RATES = np.array([1 / 50, 1 / 140])
POP = np.array([0.44, 0.56])
CHIRPS = (1.5, -1.5)
EDGES = np.linspace(0.15, -0.15, 7)
JITTER = 25 / FWHM
PHOTONS = 100_000
TRIALS = 2048
OUT = rd.co.OUT / "validation"


def save(name, header, rows):
    rd.co.save(f"validation/{name}", header, rows)


@dataclass(frozen=True)
class Challenge:
    name: str
    retain: float = 0.8
    dephase: float = 0.0  # Projector jump rate per fs, per doublet.
    transfer: float = 0.0  # Incoherent upper to lower, per fs.
    slope: float = 0.0  # Gap drift in eV/fs about the first nominal delay.
    wing: float = 0.0  # Fraction of detector response with 80 meV sigma.
    clock: float = 0.0  # Unreported offset in fs, common to all settings.
    spread: float = 0.0  # Extra rms group delay in fs.
    gain: float = 0.0  # Joint pump-arm multiplier 1 +/- gain.


def populations(time, transfer):
    """Analytic solution of the trace-decreasing bright population equations."""
    a, b = RATES + [0.0, transfer]
    delta = a - b
    fed = time if delta == 0 else np.expm1(delta * time) / delta
    low = np.exp(-a * time) * (POP[0] + transfer * POP[1] * fed)
    return np.array([low, POP[1] * np.exp(-b * time)])


def time_correlations(time, case, gap):
    """Two absorption times, not a wave packet evaluated at the trigger.

    A resolved bright jump before both absorptions resets the electronic level.
    After the earlier absorption that jump distinguishes the two histories.
    The bath acts on the bright levels only, never the core or ground states.
    Kramers partners within a doublet have the same rates.
    """
    rates = RATES + [0.0, case.transfer] + case.dephase
    energy_phase = (gap * time + case.slope * (time - FIRST) ** 2 / 2) / HBAR
    phases = np.exp(0.5j * np.outer([1.0, -1.0], energy_phase))
    earliest = np.minimum.outer(np.arange(len(time)), np.arange(len(time)))
    lag = abs(np.subtract.outer(time, time))
    correlations = []
    for p, rate, phase in zip(populations(time, case.transfer), rates, phases):
        correlations.append(p[earliest] * np.exp(-rate * lag / 2) * np.outer(phase, phase.conj()))
    surviving = phases * np.exp(-np.outer(rates, time) / 2)
    correlations.append(np.outer(surviving[0], surviving[1].conj()))
    return np.array(correlations)


def probe(time, delay, chirp, spread):
    """Average the complex field at t times its conjugate at t' over timing errors."""
    variance = JITTER**2 + spread**2
    z = (BANDWIDTH / HBAR) ** 2 / (1 - 1j * chirp)
    tau = time - delay
    c = z * tau**2
    linear = z * tau
    scale = 1 + 4 * z.real * variance
    exponent = (
        -np.add.outer(c, c.conj()) + 2 * variance / scale * np.add.outer(linear, linear.conj()) ** 2
    )
    norm = abs(z) / (np.pi * BANDWIDTH * np.sqrt(2 * np.pi * scale))
    return norm * np.exp(exponent)


def detector(t, lag, wing):
    """Transform RustED ground-return path products to the time-difference grid."""
    ion = t.ion
    axis = t.gain.axis
    mass = 0.0
    for fraction, width in [(1 - wing, DETECTOR), (wing, 0.08)]:
        mass -= fraction * 0.002 * np.diff(ndtr((EDGES[:, None] - axis) / width), axis=0)
    # Two independent arm calculations; sum photon probabilities over the
    # final doublet and the two analysed linear polarizations of each arm.
    z = ion.edge - axis[:, None] - ion.h + 1j * t.gamma
    matrices = []
    levels = np.concatenate(ion.groups[2:4])
    for arm in (t.analyzers, t.mirror):
        amp = np.stack(
            [
                np.einsum(
                    "ng,ln,ni->lgi",
                    ion.dipole(out)[:, ion.g].conj(),
                    1 / z,
                    ion.dipole(t.incoming)[:, levels],
                    optimize=True,
                )
                for out in arm
            ]
        )
        low, high = amp[:, :, :, :2], amp[:, :, :, 2:]
        matrices.append(
            [
                np.sum(abs(low) ** 2, axis=(0, 2, 3)) / 2,
                np.sum(abs(high) ** 2, axis=(0, 2, 3)) / 2,
                np.einsum(
                    "algi,algj,ij->l", low, high.conj(), t.unit.conj().reshape(2, 2), optimize=True
                ),
            ]
        )
    phases = np.exp(-1j * np.outer(axis, lag) / HBAR)
    return (np.array(matrices)[:, :, None, :] * mass) @ phases


def forward(t, delays, case, step=1.0, chirps=CHIRPS):
    """Direct two-time trapezoid rule, with detector weights cached by lag."""
    time = np.arange(0.0, 380.0 + step / 2, step)
    weight = np.full(len(time), step, dtype=float)
    weight[[0, -1]] *= 0.5
    clock = time_correlations(time, case, t.gap) * np.outer(weight, weight)
    offsets = np.arange(1 - len(time), len(time))
    paths = detector(t, step * offsets, case.wing)
    indices = (
        np.subtract.outer(np.arange(len(time)), np.arange(len(time))) + len(time) - 1
    ).ravel()
    result = []
    for nominal in delays:
        rows = []
        for chirp in chirps:
            fields = probe(time, nominal + case.clock, chirp, case.spread)
            sums = []
            for matrix in clock:
                v = (fields * matrix).ravel()
                sums.append(np.bincount(indices, v.real) + 1j * np.bincount(indices, v.imag))
            rows.append(np.einsum("arlk,rk->ral", paths, sums))
        result.append(rows)
    # Term, delay, arm, chirp, bin. The third coefficient multiplies the
    # signed cross block at preparation, with its conjugate added afterwards.
    parts = np.array(result).transpose(2, 0, 3, 1, 4)
    check("real populations", parts[:2].imag / peak(parts))
    check("mirror populations", (parts[:2, :, 0] - parts[:2, :, 1]) / peak(parts))
    check("mirror interference", (parts[2, :, 0] + parts[2, :, 1]) / peak(parts))
    return parts


def counts_basis(parts, case):
    """Three coefficients: constant and two phase quadratures. No background subtraction."""
    dc = parts[:2].real.sum(axis=0)
    interference = parts[2] * case.retain * np.sqrt(np.prod(POP) / 2)
    sign = np.array([1.0, -1.0])
    pair = sign[:, None] * sign
    gains = np.outer([1.005, 0.995], [0.7, 1.3]) * (1 + case.gain * pair)
    raw = np.stack(
        [
            np.repeat(dc[:, None], 2, axis=1),
            2 * interference.real[:, None] * sign[:, None, None, None],
            -2 * interference.imag[:, None] * sign[:, None, None, None],
        ]
    )
    raw *= gains[:, :, None, None]
    if np.any(raw[0] <= np.hypot(raw[1], raw[2])):
        raise ValueError("nonpositive photon means")
    return raw * (PHOTONS / raw[0, 0].sum())


def simulate(basis, phases):
    return (
        basis[0]
        + np.cos(phases)[:, None, None, None, None, None] * basis[1]
        + np.sin(phases)[:, None, None, None, None, None] * basis[2]
    )


def reference_test(t, basis):
    """Check the time integral against the old analytic erfc + arrival quadrature."""
    nodes, weights = rd.roots_hermitenorm(16)
    diag = [t.mask.any(axis=1), t.mask.any(axis=0)]
    times = np.where(diag[0], 1 / RATES[0], 1 / RATES[1])
    kernel = 0
    for offset, w in zip(nodes * JITTER, weights / np.sqrt(2 * np.pi)):
        k = rd.mirror_bins(t, FIRST + offset, times)
        kernel += w * k * np.exp(-1j * t.phase * (FIRST + offset))
    dc = [rd.contract(kernel, np.diag(level * pop / 2)) for level, pop in zip(diag, POP)]
    cross = kernel[..., t.mask] @ t.unit.conj()
    check("time grid vs causal erfc", (basis[:, 0] - np.array(dc + [cross])) / peak(basis), 2e-6)
    # The maximal allowed cross coordinate for scalar populations follows
    # from the two equal singular values of the calibrated unit tensor.
    check(
        "isotropic singular values",
        np.linalg.svd(t.unit.reshape(2, 2), compute_uv=False) - 1 / np.sqrt(2),
    )


class Forecast:
    """Only counts and nominal calibration enter. No challenge, true rates or phase."""

    def __init__(self, t):
        self.omega = t.gap / HBAR
        self.delays = FIRST + np.arange(3) * np.pi / (2 * self.omega)
        self.initial = rd.RateFit(t)
        t.gain.mass = -0.002 * np.diff(ndtr((EDGES[:, None] - t.gain.axis) / DETECTOR), axis=0)
        self.fit = rd.ResolvedFit(t)
        rates = np.arange(len(self.fit.pop)) * self.fit.dr
        self.cross = RegularGridInterpolator((rates, rates), self.fit.interference)

    def predict(self, training):
        coarse = training.reshape(len(training), 2, 2, 2, 2, 3).sum(axis=-1)
        rate, p, _, _ = self.initial.fit(*rd.swap(coarse))
        params, z = self.fit.recover(*rd.swap(training), rate, p, False)
        cross = self.cross(params[:, :2])
        predictions = []
        for dt in self.delays[1:] - FIRST:
            survival = np.exp(-params[:, :2] * dt)
            pop = params[:, 2]
            remaining = pop * survival[:, 0] + (1 - pop) * survival[:, 1]
            then = params.copy()
            then[:, 2] = pop * survival[:, 0] / remaining
            mean, _, norm, _ = self.fit.system(then, False)
            coordinate = (
                z * np.sqrt(survival.prod(axis=1)) * np.exp(1j * self.omega * dt) / remaining
            )
            signed = 2 * (coordinate[:, None, None] * cross).real / norm
            predictions.append(np.stack((mean, signed), axis=1))
        return z, np.stack(predictions, axis=1)


def residual(predictions, held):
    """Shape and contrast, with normalization within each chirp and delay."""
    data = np.stack(rd.swap(held.reshape(-1, 2, 2, 2, 6)), axis=1).reshape(len(held), 2, 2, 2, 6)
    if data.shape != predictions.shape:
        raise ValueError("expected trial x delay x mean/signed x chirp x energy")
    weight = held.sum(axis=(2, 3, 5))[:, :, None, :, None] / predictions[:, :, :1]
    return np.sum((predictions - data) ** 2 * weight, axis=(1, 2, 3, 4))


def drift_bound(low, high):
    """Smallest interaction consistent with the log odds intervals over time."""
    span = low.max(axis=1) - high.min(axis=1)
    return np.tanh(np.maximum(0.0, span.max(axis=(1, 2))) / 8)


def log_odds(num, den):
    with np.errstate(divide="ignore"):
        return (
            np.log(num[:, :, 0, 0])
            + np.log(num[:, :, 1, 1])
            - np.log(den[:, :, 0, 1])
            - np.log(den[:, :, 1, 0])
        )


def certificate(counts):
    # All 96 Poisson means in the central four bins simultaneously. An empty
    # bin has a zero lower endpoint; no pseudocount is added to make a claim.
    observed = counts[..., 1:-1]
    tail = 0.01 / (2 * observed[0].size)
    n = np.arange(observed.max() + 1)
    lo = np.zeros_like(n, dtype=float)
    lo[1:] = chi2.ppf(tail, 2 * n[1:]) / 2
    hi = chi2.isf(tail, 2 * n + 2) / 2
    lower = log_odds(lo[observed], hi[observed])
    upper = log_odds(hi[observed], lo[observed])
    return drift_bound(lower, upper)


def calibrate(forecast, basis):
    rng = np.random.default_rng(241228)
    scores = []
    for _ in range(8):
        means = simulate(basis, rng.uniform(-np.pi, np.pi, 1024))
        counts = rng.poisson(means)
        _, predict = forecast.predict(counts[:, 0])
        scores.extend(residual(predict, counts[:, 1:]))
    return np.quantile(scores, 0.99, method="higher")


def evaluate(forecast, counts):
    z, predict = forecast.predict(counts[:, 0])
    scores = residual(predict, counts[:, 1:])
    bound = certificate(counts)
    # Compare with a conventional first-delay independence test, using
    # exactly the same four central bins, without any fitted phases.
    m = counts[:, 0, :, :, :, 1:-1].astype(float)
    expected = (
        m.sum(axis=1, keepdims=True)
        * m.sum(axis=2, keepdims=True)
        / m.sum(axis=(1, 2), keepdims=True)
    )
    pearson = ((m - expected) ** 2 / expected).sum(axis=(1, 2, 3, 4))
    return z, scores, bound, pearson > chi2.isf(0.01, 8)


def challenge(forecast, basis, case, cutoff, seed):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(-np.pi, np.pi, TRIALS)
    means = simulate(basis, phase)
    counts = rng.poisson(means)
    z, score, bound, single = evaluate(forecast, counts)
    # Only now unseal simulation truth. Positive phase is lower to upper.
    truth = np.exp(1j * (phase + forecast.omega * FIRST))
    error = np.abs(np.angle(z / truth, deg=True))
    accepted = score <= cutoff
    claim = accepted & (bound > 0.01)
    odds = log_odds(means[..., 1:-1], means[..., 1:-1])
    needed = drift_bound(odds, odds)
    noiseless, _ = forecast.predict(means[:, 0])
    exact_error = np.angle(noiseless / truth, deg=True)
    row = [
        case.name,
        single.mean(),
        (~accepted).mean(),
        (bound > 0).mean(),
        (bound > 0.01).mean(),
        claim.mean(),
        np.median(needed),
        np.median(bound),
        np.median(score),
    ]
    if case.retain:
        row.extend(
            [
                np.median(exact_error),
                np.percentile(error, 90),
                np.mean((error > 10) & accepted),
                np.mean((error > 10) & claim),
                np.percentile(error[claim], 90) if claim.any() else "NA",
            ]
        )
    else:
        row.extend(["NA"] * 5)
    return row


def poisson_bound(a, b):
    # Uniform in the common phase: D_KL <= sum((mu - nu)^2 / nu).
    diff = a - b
    worst = abs(diff[0]) + np.hypot(diff[1], diff[2])
    floor = b[0] - np.hypot(b[1], b[2])
    return np.max(worst / floor), (worst**2 / floor).sum()


def clock_pair(t, forecast):
    """Two physical preparations observed with opposite time-zero errors."""
    case = Challenge("nominal")
    rates = np.array([-RATES[0], -RATES[1], -RATES.mean() + 1j * forecast.omega])
    phase_deg = np.degrees(6 * forecast.omega)
    rows = []
    for step in (1.0, 0.5, 0.25):
        worlds = []
        initial = []
        for offset in (-3.0, 3.0):
            parts = forward(t, forecast.delays, Challenge("shift", clock=offset), step=step)
            # Undo the offset on the three prepared coefficients, not on the pulse.
            undo = np.exp(-rates * offset)
            check("clock pair positivity", abs(undo[2]) ** 2 - (undo[0] * undo[1]).real)
            worlds.append(counts_basis(parts * undo[:, None, None, None, None], case))
            pop = POP * undo[:2].real
            initial.append(pop[0] / pop.sum())
        cell, kl = poisson_bound(*worlds)
        tv = np.sqrt(kl / 2)
        rows.append((step, *initial, phase_deg, cell, kl, tv, (1 - tv) / 2))
    save(
        "clock_pair",
        "step_fs low_minus low_plus phase_gap_deg cell_upper KL_upper TV_upper risk_lower",
        rows,
    )


def timing_alias(forecast, base, case, actual):
    """Replace unknown Gaussian timing errors by an alternative prepared state."""
    rate = RATES.mean()
    slope = -rate + 1j * forecast.omega

    def multiplier(z):
        return np.exp(z * case.clock + (z * case.spread) ** 2 / 2)

    surrogate = (
        base * multiplier(np.array([-RATES[0], -RATES[1], slope]))[:, None, None, None, None]
    )
    cell, kl = poisson_bound(counts_basis(actual, case), counts_basis(surrogate, case))
    check(
        "timing alias remains physical",
        max(0.0, abs(multiplier(slope)) ** 2 - np.prod(multiplier(-RATES))),
    )
    check("causal alias count distance", np.sqrt(kl / 2), 0.06)
    return (
        case.name,
        case.clock,
        case.spread,
        np.exp(-0.5 * (case.spread * forecast.omega) ** 2),
        np.angle(multiplier(slope), deg=True),
        cell,
        kl,
        np.sqrt(kl / 2),
    )


def adversary(basis):
    """Construct a no-coherence alternative on all bins and all delays."""
    rows = []
    phase = np.arange(512) * 2 * np.pi / 512
    for retained in (0.8, 0.08, 0.024):
        strength = retained / 0.8
        population = basis[0]
        alt = basis.copy()
        alt[1:] *= strength
        target = simulate(alt, phase)
        gain = target / population
        check(
            "same Poisson law for population times joint response",
            (gain * population - target) / population,
        )
        # Exact worst case also covers phases off this grid.
        limit = strength * np.max(np.hypot(basis[1], basis[2]) / population)
        check("analytic envelope for gain mimic", max(0.0, peak(gain - 1) - limit))
        log = log_odds(target, target)
        rows.append((retained, limit, peak(gain - 1), np.median(drift_bound(log, log))))
    save("mimic", "retention max_gain_change sampled_max median_min_with_static", rows)


def verify_controls(gap):
    # Independently integrate over the last unresolved jump into a level.
    # Neither the population formula nor a propagated ket suffices here.
    case = Challenge("jump", dephase=0.01, transfer=1 / 150)
    generator = np.diag(-RATES)
    generator[:, 1] += [case.transfer, -case.transfer]
    times = np.array([0.0, 82.0, FIRST, 157.0, 240.0])
    grid = time_correlations(times, case, gap)
    nodes, weights = rd.roots_legendre(32)
    rates = RATES + [0.0, case.transfer] + case.dephase
    jump = generator + np.diag(rates)
    for j, start in enumerate(times):
        s = (nodes + 1) * start / 2
        injection = np.array([jump @ expm(generator * u) @ POP for u in s])
        for k, end in enumerate(times[j:], j):
            mean = (start + end) / 2
            reset = weights @ (injection * np.exp(np.outer(s - mean, rates))) * start / 2
            amplitude = POP * np.exp(-rates * mean) + reset
            check("last bright jump integral", amplitude - abs(grid[:2, j, k]))
    # Attain the interaction bound with unknown static bias and separable gains.
    direction = np.array([[1.0, -1.0], [-1.0, 1.0]])
    gains = (1 + 0.23 * direction) * np.outer([0.3, 1.7], [1.8, 0.5])
    intensity = (1 + np.array([-0.03, 0.0, 0.03])[:, None, None] * direction) * gains
    cells = intensity[None, :, :, :, None, None]
    odds = log_odds(cells, cells)
    check("attained interaction bound", drift_bound(odds, odds) - 0.03)
    check("zero counts are inconclusive", certificate(np.zeros((1, 3, 2, 2, 2, 6), dtype=int)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = rd.Test(rd.co.Ion("cu"), cu=True, angle=np.pi / 4).calibrate()
    forecast = Forecast(t)
    verify_controls(t.gap)
    clock_pair(t, forecast)
    cases = [
        Challenge("reference"),
        Challenge("dephase_400", dephase=1 / 400),
        Challenge("dephase_100", dephase=1 / 100),
        Challenge("transfer_500", transfer=1 / 500),
        Challenge("transfer_150", transfer=1 / 150),
        Challenge("sweep_5", slope=0.00005),
        Challenge("sweep_15", slope=0.00015),
        Challenge("wings_1", wing=0.01),
        Challenge("wings_5", wing=0.05),
        Challenge("clock_3", clock=3.0),
        Challenge("spread_10", spread=10.0),
        Challenge("spread_16", spread=16.0),
        Challenge("joint_1", gain=0.01),
        Challenge("weak", retain=0.08),
        Challenge("population", retain=0.0),
        Challenge("population_joint_1", retain=0.0, gain=0.01),
        Challenge("population_joint_3", retain=0.0, gain=0.03),
        Challenge(
            "population_mixed",
            retain=0.0,
            gain=0.01,
            dephase=0.01,
            transfer=1 / 150,
            slope=0.00005,
            wing=0.01,
        ),
    ]
    rows, settings, aliases = [], [], []
    for j, case in enumerate(cases):
        parts = forward(t, forecast.delays, case, step=0.5)
        if j == 0:
            reference_test(t, parts)
            reference = parts
            adversary(counts_basis(parts, case))
            cutoff = calibrate(forecast, counts_basis(parts, case))
        if case.name in ("reference", "population_mixed", "spread_16"):
            coarse = forward(t, forecast.delays, case, step=1.0)
            check("two-time grid refinement", (coarse - parts) / peak(parts), 2e-4)
        if case.clock or case.spread:
            aliases.append(timing_alias(forecast, reference, case, parts))
        basis = counts_basis(parts, case)
        rows.append(challenge(forecast, basis, case, cutoff, 801200 + j))
        settings.append((*vars(case).values(), *basis[0].sum(axis=(1, 2, 3, 4)), cutoff))
    save("alias", "case clock spread coherence phase_deg max_relative KL_upper TV_upper", aliases)
    save(
        "challenge",
        "case one_time reject above_zero above_1pct accepted_certified true_min_median lower_median score_median noiseless_bias_deg phase_p90_deg missed_bad missed_bad_certified certified_p90_deg",
        rows,
    )
    save(
        "settings",
        "case retention dephase transfer gap_slope wing clock spread gain train quarter half cutoff",
        settings,
    )
    checks = {}
    for name, error, tol in rd.co.CHECKS:
        checks.setdefault((name, tol), []).append(error)
    save(
        "checks",
        "test n max_error tolerance",
        [(name, len(v), max(v), tol) for (name, tol), v in checks.items()],
    )
    print(
        f"{len(checks)} groups passed, {len(rd.co.CHECKS)} checks, cutoff {cutoff:.5f}. Tables: {OUT}"
    )


if __name__ == "__main__":
    main()
