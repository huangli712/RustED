"""Fair-cost and correlated-visibility checks for the Cu phase-readout design.

This is an exploratory follow-up to separation.py. It does not alter the locked
holdout. The first part compares deterministic risk bounds after charging each
acquisition setting and the chirp calibration a common time budget. The second
part generates temporally correlated visibility drift and fits the phase while
allowing one bounded visibility per setting.
"""

from csv import writer
from itertools import product
import numpy as np

import separation as s
import validation as v


OUT = v.OUT / "fair_cost"
BASE_COUNT = 372_074.0
FLOOR = 0.65
TOTAL_TIME = 2.0
FIRST = v.FIRST
TRIALS = 1024
ANGLE_GRID = 1024
CYCLES = 4
MEAN_VISIBILITY = 0.82


checks = []


def save(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.tsv").open("w", newline="") as file:
        output = writer(file, delimiter="\t", lineterminator="\n")
        output.writerow(header.split())
        for row in rows:
            values = []
            for value in row:
                if isinstance(value, np.generic):
                    value = value.item()
                values.append(f"{value:.12g}" if isinstance(value, float) else value)
            output.writerow(values)


def check(name, error, tolerance=1e-10):
    error = float(np.max(np.abs(error)))
    if error > tolerance:
        raise ValueError(f"{name}: {error} > {tolerance}")
    checks.append((name, error, tolerance))


def effective_counts(settings, setting_overhead, fixed_overhead):
    productive = TOTAL_TIME - settings * setting_overhead - fixed_overhead
    return BASE_COUNT * max(0.0, productive) / TOTAL_TIME


def response(t, bins, delays, chirp):
    old_edges = v.EDGES
    v.EDGES = np.linspace(0.15, -0.15, bins + 1)
    try:
        parts = v.forward(t, delays, v.Challenge("reference"), step=0.5, chirps=(chirp,))
        weights, contrasts = s.model(parts)
    finally:
        v.EDGES = old_edges
    if len(delays) > 1:
        weights, contrasts = weights[:, 0], contrasts[:, 0]
    else:
        weights, contrasts = weights[0, 0][None], contrasts[0, 0][None]
    check("response normalization", weights.sum(axis=-1) - 1.0, 2e-10)
    if np.any(weights <= 0.0):
        raise ValueError("nonpositive response weight")
    return weights, contrasts


def design_responses(t, bins):
    omega = t.gap / v.HBAR
    delay_grid = FIRST + np.arange(13) * np.pi / (12 * omega)
    plain = response(t, bins, delay_grid, 0.0)
    shaped = response(t, bins, [FIRST], -1.0)
    return delay_grid, plain, shaped


def envelope_for(t, bins, delays):
    old_edges = v.EDGES
    v.EDGES = np.linspace(0.15, -0.15, bins + 1)
    try:
        plain = v.forward(t, delays, v.Challenge("reference"), step=0.5, chirps=(0.0,))
        chirps = (-1.5, -1.25, -1.0, -0.75, -0.5, 0.0, 0.5, 0.75, 1.0, 1.25, 1.5)
        probes = v.forward(t, [FIRST], v.Challenge("reference"), step=0.5, chirps=chirps)
        envelope = s.interval(t, plain, probes, chirps, delays)
    finally:
        v.EDGES = old_edges
    return envelope


def fair_bounds(t):
    rows = []
    summary = []
    for bins in (6, 12, 24, 48):
        delay_grid, plain, shaped = design_responses(t, bins)
        envelope = envelope_for(t, bins, delay_grid)
        _, chirp_weak, chirp_max = s.projection(shaped[0][0], shaped[1][0])
        unchirped = {}
        old_turn = s.TURN
        s.TURN = np.deg2rad(5.0)
        try:
            for times in (2, 3, 4):
                _, _, ceiling, grid = s.unshaped(plain[0], plain[1], FLOOR, times, envelope)
                unchirped[times] = (ceiling, grid)
        finally:
            s.TURN = old_turn
        for setting_overhead in (0.0, 0.005, 0.01, 0.02, 0.04):
            for chirp_setup in (0.0, 0.05, 0.10, 0.20, 0.40):
                for common_calibration in (0.0, 0.10):
                    n_chirp = effective_counts(
                        2, setting_overhead, chirp_setup + common_calibration
                    )
                    chirp_risk = s.upper(chirp_weak, chirp_max, n_chirp, FLOOR)
                    for times, (ceiling, grid) in unchirped.items():
                        n_tl = effective_counts(2 * times, setting_overhead, common_calibration)
                        tl_risk = s.lower(n_tl * ceiling)
                        rows.append(
                            (
                                bins,
                                setting_overhead,
                                chirp_setup,
                                common_calibration,
                                times,
                                n_chirp,
                                n_tl,
                                chirp_risk,
                                tl_risk,
                                bool(chirp_risk < tl_risk),
                                s.lower(n_tl * grid),
                            )
                        )
        for times in (2, 3, 4):
            ceiling, grid = unchirped[times]
            n_chirp = effective_counts(2, 0.01, 0.20)
            n_tl = effective_counts(2 * times, 0.01, 0.10)
            summary.append(
                (
                    bins,
                    times,
                    n_chirp,
                    n_tl,
                    s.upper(chirp_weak, chirp_max, n_chirp, FLOOR),
                    s.lower(n_tl * ceiling),
                    s.lower(n_tl * grid),
                    chirp_weak,
                )
            )
    save(
        "bounds",
        "bins setting_overhead chirp_setup common_calibration delays n_chirp n_tl chirp_upper tl_lower strict_separation tl_grid_lower",
        rows,
    )
    save(
        "summary",
        "bins delays n_chirp n_tl chirp_upper tl_continuous_lower tl_grid_lower chirp_weak_eigenvalue",
        summary,
    )


def ou(length, tau, rng):
    if tau == np.inf:
        return np.full(length, rng.normal())
    rho = np.exp(-1.0 / tau)
    values = np.empty(length)
    values[0] = rng.normal()
    for index in range(1, length):
        values[index] = rho * values[index - 1] + np.sqrt(1.0 - rho * rho) * rng.normal()
    return values


def schedule(preparations, delays, cycles, mode, rng):
    settings = list(product(range(preparations), range(delays)))
    result = []
    for _ in range(cycles):
        block = settings.copy()
        if mode == "interleaved":
            rng.shuffle(block)
        elif mode != "grouped":
            raise ValueError(f"unknown acquisition mode {mode}")
        result.extend(block)
    return result


def drift_visibility(length, tau, sigma_common, sigma_difference, rng):
    common = ou(length, tau, rng) * sigma_common
    difference = np.stack([ou(length, tau, rng) * sigma_difference for _ in range(2)], axis=0)
    return np.clip(MEAN_VISIBILITY * np.exp(common[None] + difference), FLOOR, 1.0)


def counts_for(protocol, phases, total, mode, tau, sigma_common, sigma_difference, rng, clock=0.0):
    weights, contrasts = protocol
    preparations, delays, bins = 2, len(weights), len(weights[0])
    counts = np.zeros((preparations, delays, bins, 2), dtype=int)
    order = schedule(preparations, delays, CYCLES, mode, rng)
    visibility = drift_visibility(len(order), tau, sigma_common, sigma_difference, rng)
    chunk = total / (CYCLES * preparations * delays)
    for block, (preparation, delay) in enumerate(order):
        phase = phases[preparation] + (clock if preparation else 0.0)
        z = visibility[preparation, block] * s.unit(phase)
        mean = chunk * s.probabilities(weights[delay], contrasts[delay], z)
        counts[preparation, delay] += rng.poisson(mean)
    return counts


def phase_fit(counts, weights, contrasts):
    """Fit one common phase with an independent bounded visibility per setting."""
    total = counts.sum(axis=(-1, -2)).astype(float)
    differences = counts[..., 0] - counts[..., 1]
    normalized = differences / np.maximum(total[..., None], 1.0)
    h = np.einsum("mkq,nmk->nmq", contrasts, normalized)
    gram = np.einsum("mk,mkq,mkr->mqr", weights, contrasts, contrasts)
    angles = np.linspace(-np.pi, np.pi, ANGLE_GRID, endpoint=False)
    units = s.unit(angles)
    projection = np.einsum("aq,ntq->nat", units, h)
    denominator = np.einsum("aq,tqr,ar->at", units, gram, units)
    visibility = np.clip(projection / np.maximum(denominator[None], 1e-30), FLOOR, 1.0)
    loss = np.sum(
        total[:, None, :] * (-2.0 * visibility * projection + visibility**2 * denominator[None]),
        axis=-1,
    )
    best = np.argmin(loss, axis=1)
    return angles[best]


def correlated_trials(
    t,
    bins,
    times,
    mode,
    tau,
    sigma_common,
    sigma_difference,
    clock_sigma,
    reference_cost,
    seed,
):
    omega = t.gap / v.HBAR
    if times == 1:
        weights, contrasts = response(t, bins, [FIRST], -1.0)
        name = "chirp"
    else:
        delays = np.linspace(FIRST, FIRST + np.pi / omega, times)
        weights, contrasts = response(t, bins, delays, 0.0)
        name = f"tl_{times}"
    total = effective_counts(2 * times, 0.01, reference_cost + (0.10 if times == 1 else 0.0))
    rng = np.random.default_rng(seed)
    phases = rng.uniform(-np.pi, np.pi, (TRIALS, 2))
    clock_shift = rng.normal(0.0, clock_sigma, TRIALS)
    estimated = np.empty((TRIALS, 2))
    for trial in range(TRIALS):
        counts = counts_for(
            (weights, contrasts),
            phases[trial],
            total,
            mode,
            tau,
            sigma_common,
            sigma_difference,
            rng,
            clock=t.gap / v.HBAR * clock_shift[trial],
        )
        estimated[trial, 0] = phase_fit(counts[0:1], weights, contrasts)[0]
        estimated[trial, 1] = phase_fit(counts[1:2], weights, contrasts)[0]
    target_relative = phases[:, 1] - phases[:, 0]
    error = np.abs(np.angle(np.exp(1j * (estimated[:, 1] - estimated[:, 0] - target_relative))))
    return (
        name,
        bins,
        times,
        mode,
        tau,
        sigma_common,
        sigma_difference,
        clock_sigma,
        reference_cost,
        total,
        np.percentile(np.degrees(error), 90),
        np.mean(np.degrees(error) > 10.0),
    )


def drift_scan(t):
    rows = []
    cases = [
        ("stable", np.inf, 0.0, 0.0, 0.0, 0.10),
        ("slow_common", 16.0, 0.10, 0.0, 0.0, 0.10),
        ("slow_differential", 16.0, 0.06, 0.08, 0.0, 0.10),
        ("fast_differential", 2.0, 0.06, 0.08, 0.0, 0.10),
        ("differential_clock", 16.0, 0.06, 0.08, 3.0, 0.10),
        ("referenced_clock", 16.0, 0.06, 0.08, 0.5, 0.30),
    ]
    for case_index, (
        label,
        tau,
        sigma_common,
        sigma_difference,
        clock_sigma,
        reference_cost,
    ) in enumerate(cases):
        for protocol_index, times in enumerate((1, 2, 3, 4, 6)):
            mode = "interleaved" if times > 1 else "grouped"
            result = correlated_trials(
                t,
                6,
                times,
                mode,
                tau,
                sigma_common,
                sigma_difference,
                clock_sigma,
                reference_cost,
                641200 + case_index * 20 + protocol_index,
            )
            rows.append((label, *result[1:]))
            if times in (3, 6) and label in ("slow_differential", "fast_differential"):
                result = correlated_trials(
                    t,
                    6,
                    times,
                    "grouped",
                    tau,
                    sigma_common,
                    sigma_difference,
                    clock_sigma,
                    reference_cost,
                    641400 + case_index * 20 + protocol_index,
                )
                rows.append((label + "_grouped", *result[1:]))
    save(
        "correlated_drift",
        "case bins delays mode tau_blocks sigma_common sigma_difference differential_clock_fs reference_cost useful_counts phase_p90_deg above10",
        rows,
    )


def main():
    t = v.rd.Test(v.rd.co.Ion("cu"), cu=True, angle=np.pi / 4).calibrate()
    fair_bounds(t)
    drift_scan(t)
    save(
        "checks",
        "check n max_error tolerance",
        [(name, 1, error, tolerance) for name, error, tolerance in checks],
    )
    print(f"{len(checks)} checks passed; tables: {OUT}")


if __name__ == "__main__":
    main()
