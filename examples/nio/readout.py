"""Stress-test conditional RIXS readout with relaxation and photon counts.

Run nio_coherence_time first. See READOUT.md for the null hypotheses, units,
calibration and limitations. No tables from coherence.py are used as input.
"""

from copy import copy

import coherence as co
from coherence import BANDWIDTH, DETECTOR, FWHM, HBAR, X, Y, Z, check, contract, dephase, pair

import numpy as np
from scipy.constants import c, hbar, mu_0, physical_constants
from scipy.optimize import brentq
from scipy.special import erfc, erfi, ndtr, roots_hermitenorm, roots_legendre


# Columns are upper, lower in energy loss at each spectral phase.
NICKEL = np.array([[1, 1, -0.5, -0.5, -0.5, -0.5], [0, 0, 0.5, -0.5, -0.5, 0.5]])
COPPER = np.array([[1, 1], [1, -1]])
OUT = co.OUT / "readout"


def save(name, header, rows):
    co.save(f"readout/{name}", header, rows)


def moment_preparation(ion, center, angle, width, split):
    """Single weak transform-limited pulse. Rotate its magnetic field by 90 degrees."""
    moments = [ion.matrix(key) for key in ("mx", "my")]
    if split:
        # Diagonalize in the complete RustED d9 basis. The trace-free
        # distortion vanishes on d10. Do not retune the pump or window.
        ion = copy(ion)
        energies, u = np.linalg.eigh(np.diag(ion.e) + split * ion.matrix("orthorhombic"))
        ion.e = energies - energies[0]
        ion.h = ion.h - energies[0]
        ion.edge -= energies[0]
        ion.d = ion.d @ u
        ion.rot = u.conj().T @ ion.rot @ u
        moments = [u.conj().T @ mat @ u for mat in moments]
        check("Kramers pairs after distortion", np.diff(ion.e)[::2])
    x, y = [mat[:, ion.g] for mat in moments]
    envelope = np.exp(-0.25 * ((ion.e[:, None] - center) / width) ** 2)
    states = []
    for phi in (angle, angle + np.pi / 2):
        a = (x * np.cos(phi) + y * np.sin(phi)) * envelope
        states.append(a @ a.conj().T / len(ion.g))
    scale = np.trace(sum(states)).real / 2
    # Vacuum plane wave, fluence 1 mJ/cm^2 = 10 J/m^2. Total B is the
    # real part of the complex carrier; absorption takes its positive part.
    mu = physical_constants["Bohr magneton"][0]
    yield_m1 = 10 * mu_0 / c * (mu / hbar) ** 2 * np.sqrt(np.pi / 2) * HBAR * 1e-15 / width * scale
    return ion, sum(states) / (2 * scale), (states[0] - states[1]) / (2 * scale), yield_m1


def packet(x, b, sigma, delay, lifetime):
    """Amplitude for a bright state born at zero and lost to a dark sink.

    delay=None is the free reference. For a finite delay, a no-jump ket
    survives up to absorption. Keep the causal lower limit of the transform.
    x is loss - E_final + E_initial; times are in fs.
    """
    a = 1 - 1j * b
    norm = (2 * np.pi * sigma**2) ** (-0.25)
    if delay is None:
        return norm * np.exp(-a * (x / sigma) ** 2 / 4)
    z = x - 0.5j * HBAR / lifetime
    limit = -sigma * delay / (HBAR * np.sqrt(a)) + 0.5j * z * np.sqrt(a) / sigma
    return norm * np.exp(-delay / (2 * lifetime) - a * (z / sigma) ** 2 / 4) * erfc(limit) / 2


def time_reference():
    nodes, weights = roots_legendre(600)
    x = np.array([-0.14, -0.05, 0.0, 0.05, 0.14])
    for b in (0.0, 1.0, -1.0, 1.5):
        a = 1 - 1j * b
        t0, t1 = -80 / HBAR, 12 * abs(a) / BANDWIDTH
        t = (t1 - t0) * nodes / 2 + (t0 + t1) / 2
        field = (
            (2 * np.pi * BANDWIDTH**2) ** (-0.25)
            * BANDWIDTH
            / np.sqrt(np.pi * a)
            * np.exp(-((BANDWIDTH * t) ** 2) / a)
        )
        amp = (
            np.exp(-1j * x[:, None] * t)
            @ (field * weights * np.exp(-(80 + HBAR * t) / 100))
            * (t1 - t0)
            / 2
        )
        check("causal transform vs direct integration", amp - packet(x, b, BANDWIDTH, 80.0, 50.0))


class Gain:
    """Ground-return gain window. Compare to all final states in the free limit."""

    def __init__(self, ion, use, center, incoming, analyzers, gamma, step=0.002, offset=0.0):
        self.e = ion.e[use]
        axis = np.arange(-0.45, 0.45 + step / 2, step)
        self.axis = axis
        self.x = axis[:, None] - center + self.e
        upper, middle, lower = [ndtr((x - axis) / DETECTOR) for x in (0.15, 0.0, -0.15)]
        self.mass = step * np.array([upper - middle, middle - lower])
        # E_g = 0 in every exported model. All core states contribute.
        z = ion.edge + offset - axis[:, None, None] - ion.h + 1j * gamma
        din = ion.dipole(incoming)[:, use]
        self.gram = 0
        for pol in analyzers:
            emit = ion.dipole(pol)[:, ion.g].conj().T
            amplitude = (emit / z) @ din
            self.gram = self.gram + amplitude.transpose(0, 2, 1) @ amplitude.conj()

    def bins(self, chirps, delay=None, lifetime=np.inf, sigma=BANDWIDTH):
        result = []
        for b in chirps:
            f = packet(self.x, b, sigma, delay, lifetime)
            k = self.gram * f[:, :, None] * f[:, None, :].conj()
            result.extend(np.einsum("rl,lij->rij", self.mass, k))
        return np.array(result)


def project(weights, bins):
    return np.einsum("rb,bij->rij", weights, bins)


class Test:
    def __init__(self, ion, cu=False, angle=0.0, width=0.035, chirp=1.5, gamma=None, split=0.0):
        self.cu = cu
        self.label = "Cu" if cu else "Ni"
        self.weights = COPPER if cu else NICKEL
        self.chirps = [chirp] if cu else [0.0, 1.0, -1.0]
        self.gamma = gamma if gamma is not None else (0.8 if cu else co.GAMMA)
        self.center = np.mean([ion.e[g[0]] for g in ion.groups[2:4]])
        if cu:
            ion, mean, signed, self.yield_m1 = moment_preparation(
                ion, self.center, angle, width, split
            )
            x = np.cos(angle) * X + np.sin(angle) * Y
            self.incoming, self.analyzers = Z, [x, Z]
            self.mirror = [np.cross(Z, x), Z]
        else:
            _, mean, signed = co.preparation(ion, self.center)
            self.incoming, self.analyzers = X, [Y]
        self.ion = ion
        a, b = [ion.e[g[0]] for g in ion.groups[2:4]]
        self.gap = b - a
        self.use = ion.active(mean)
        self.e = ion.e[self.use]
        self.mask = pair(self.e, a, b)
        ix = np.ix_(self.use, self.use)
        self.mean, self.signed = mean[ix], signed[ix]
        self.gain = Gain(ion, self.use, self.center, self.incoming, self.analyzers, self.gamma)
        self.bins = self.gain.bins(self.chirps)
        self.ref = contract(self.bins[:2].sum(axis=0), dephase(self.e, self.mean))
        self.blocks = project(self.weights, self.bins)
        self.phase = np.subtract.outer(self.e, self.e) / HBAR
        for sign in (1, -1):
            check(
                "positive prepared ensemble",
                min(0.0, np.linalg.eigvalsh(self.mean + sign * self.signed)[0]),
            )

    def calibrate(self):
        # Project the DETECTOR only. No simulated pump amplitudes enter this fit.
        def blocks(incoming, outgoing):
            gain = Gain(self.ion, self.use, self.center, incoming, outgoing, self.gamma)
            return project(self.weights, gain.bins(self.chirps))

        if self.cu:
            projected = (self.blocks - blocks(Z, self.mirror)) / 2
        else:
            ordered = [blocks(co.XYZ[i], [co.XYZ[j]]) for i, j in co.CYCLE + co.REVERSE]
            projected = (sum(ordered[:3]) - sum(ordered[3:])) / 6
        detector = projected[:, self.mask]
        self.unit = detector[0] / np.linalg.norm(detector[0])
        gains = detector @ self.unit.conj()
        check("single detector tensor", detector - gains[:, None] * self.unit)
        self.matrix = 2 * np.column_stack([gains.real, -gains.imag])
        self.inverse = np.linalg.inv(self.matrix)
        self.norm = np.linalg.norm(self.signed[self.mask])
        check(
            "independent projected norm",
            abs(np.sum(self.unit * self.signed[self.mask])) - self.norm,
        )
        return self

    def validate(self):
        for j, b in enumerate(self.chirps):
            pair_bins = self.bins[2 * j : 2 * j + 2]
            for split, window in [
                (False, pair_bins.sum(axis=0)),
                (True, pair_bins[0] - pair_bins[1]),
            ]:
                full = co.band_kernel(
                    self.ion,
                    self.use,
                    self.center,
                    self.incoming,
                    self.analyzers,
                    gamma=self.gamma,
                    chirp=b,
                    split=split,
                )
                check("gain vs all finals", window - full, 1e-9)
        fine = Gain(
            self.ion, self.use, self.center, self.incoming, self.analyzers, self.gamma, step=0.001
        )
        check("gain integration step", fine.bins(self.chirps) - self.bins)
        check("positive detector bins", min(0.0, np.linalg.eigvalsh(self.bins).min()))
        if self.cu:
            rot = self.ion.rot[np.ix_(self.use, self.use)]
            check("Cu C4-odd preparation", rot @ self.signed @ rot.conj().T + self.signed)
            check("Cu stationary null", dephase(self.e, self.signed))
        else:
            for k in self.blocks:
                check("Ni stationary null", dephase(self.e, k))

    def signals(self):
        return np.array([co.harmonic(k, self.signed, self.mask) for k in self.blocks]) / self.ref


def loss_tests(test):
    """No coherence between different energies, including during the probe."""
    s = dephase(test.e, test.signed)
    m = dephase(test.e, test.mean)
    controls = [("prepared", m, s)]
    if not test.cu:
        # Maximal opposite populations of the first non-Kramers E doublet
        # in its signed eigenbasis. Both preparations are bona fide states.
        inside = abs(test.e - test.e[0]) < co.TOL
        signed = s * np.outer(inside, inside)
        controls.append(
            ("E_only", np.diag(inside.astype(float)) / 2, signed / (2 * np.linalg.norm(signed, 2)))
        )
    rows = []
    for label, mean, signed in controls:
        for sign in (1, -1):
            check("physical null state", min(0.0, np.linalg.eigvalsh(mean + sign * signed)[0]))
        for delay in [80.0, 120.0, 200.0]:
            for tau in [20.0, 40.0, 80.0, 160.0, 400.0, np.inf]:
                bins = test.gain.bins(test.chirps, delay, tau)
                blocks = project(test.weights, bins)
                reference = contract(bins[:2].sum(axis=0), mean)
                y = contract(blocks, signed)
                spurious = np.linalg.norm(test.inverse @ y) / test.norm
                if test.cu:
                    check("decaying Cu null", y / reference)
                # Scale to the same number of observed reference photons.
                local = spurious * test.ref / reference
                rows.append(
                    (
                        test.label,
                        label,
                        delay,
                        0.0 if tau == np.inf else 1 / tau,
                        reference / test.ref,
                        *list(y / reference),
                        spurious,
                        local,
                    )
                )
    return rows


def symmetry_tests(copper):
    ion = copper.ion
    levels = []
    # Products of the C4 eigenvalues classify all intra-doublet operators.
    for g in ion.groups:
        v = np.linalg.eigvals(ion.rot[np.ix_(g, g)])
        forbidden_distance = np.min(abs(1 + np.outer(v, v.conj())))
        check("no C4-odd operator within a Kramers level", forbidden_distance - np.sqrt(2))
        levels.append((g[0], ion.e[g[0]], *np.sort(np.angle(v) / np.pi), forbidden_distance))
    save(
        "copper_levels",
        "index energy rotation_phase_min_pi rotation_phase_max_pi distance_to_odd",
        levels,
    )
    check("Cu core-hole splitting", np.ptp(ion.h) - 2.41)
    # Independent complex-harmonic one-hole spectrum in m=-2,...,2 order.
    lz = np.diag(np.arange(-2, 3))
    lp = np.diag(np.sqrt([4.0, 6.0, 6.0, 4.0]), -1)
    ls = (
        np.kron(lz, np.diag([1, -1]))
        + np.kron(lp, [[0, 0], [1, 0]])
        + np.kron(lp.T, [[0, 1], [0, 0]])
    ) / 2
    # The +/-2 symmetric combination is x^2-y^2, antisymmetric is xy.
    cf = np.diag([0.79, 1.77, 1.832, 1.77, 0.79])
    cf[0, 4] = cf[4, 0] = -0.79
    holes = np.linalg.eigvalsh(np.kron(cf, np.eye(2)) - 0.102 * ls)
    check("Cu eigenvalues in a complex one-hole reference", ion.e - (holes - holes[0]))
    rows = []
    for split in (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1):
        for angle in (0.0, np.pi / 4):
            t = Test(ion, cu=True, angle=angle, split=split)
            stationary = dephase(t.e, t.signed)
            contrast = contract(t.blocks, stationary) / t.ref
            sig = t.signals()
            if angle:
                check("diagonal pump axes: mirror-related stationary states", stationary)
            rows.append(
                (
                    split,
                    np.degrees(angle),
                    t.gap,
                    np.linalg.norm(stationary),
                    *contrast,
                    np.linalg.norm(copper.inverse @ contrast) * copper.ref / copper.norm,
                    *abs(sig),
                    np.degrees(np.angle(sig[1] / sig[0])),
                )
            )
    save(
        "distortion",
        "bare_split pump_angle_deg gap pinched_norm dc_sum dc_split false_fraction sum_amp split_amp phase_deg",
        rows,
    )
    rows = []
    for width in (0.025, 0.035, 0.05, 0.075):
        t = Test(ion, cu=True, width=width)
        inside = t.mask.any(axis=0) | t.mask.any(axis=1)
        other = [
            sum(abs(row[-1]) for row in co.beats(t.e, t.signed, k) if abs(row[2] - t.gap) > co.TOL)
            / t.ref
            for k in t.blocks
        ]
        rows.append(
            (
                width,
                FWHM * HBAR / (2 * width),
                t.yield_m1,
                np.trace(t.mean[~inside][:, ~inside]).real,
                *other,
            )
        )
    save(
        "optical",
        "pump_sigma pump_FWHM_fs excited_per_mJ_cm2 off_target_population other_sum_bound other_split_bound",
        rows,
    )
    rows = []
    for gamma in (0.4, 0.8, 1.2):
        for b in (0.0, 0.5, 1.0, 1.5, 2.0):
            t = Test(ion, cu=True, chirp=b, gamma=gamma)
            sig = t.signals()
            mat = np.column_stack((sig.real, -sig.imag))
            rows.append(
                (
                    gamma,
                    b,
                    FWHM * HBAR * np.hypot(1, b) / (2 * BANDWIDTH),
                    *abs(sig),
                    np.degrees(np.angle(sig[1] / sig[0])),
                    np.linalg.cond(mat),
                )
            )
    save("copper_chirp", "gamma chirp probe_FWHM_fs sum_amp split_amp phase_deg condition", rows)


def blind_test(t):
    """Prepare phases unknown to the detector calibration, using all retained gaps."""
    rows = []
    unchanging = dephase(t.e, t.signed)
    for delay in (100.0, 120.0, 160.0, 200.0):
        for fraction, shift in [(1.0, 0.0), (0.37, 1.17)]:
            phase = np.exp(-1j * t.phase * (delay + HBAR * shift / t.gap))
            state = unchanging + fraction * (t.signed - unchanging) * phase
            # Start with two sets of nonnegative spectra, not the signed observable.
            intensity = [
                contract(
                    t.bins,
                    dephase(t.e, t.mean)
                    + fraction * (t.mean - dephase(t.e, t.mean)) * phase
                    + s * state,
                )
                for s in (1, -1)
            ]
            check("positive bin intensities", min(0.0, np.min(intensity)))
            y = t.weights @ ((intensity[0] - intensity[1]) / 2)
            estimate = t.inverse @ y
            target = np.sum(t.unit * state[t.mask])
            error = abs(complex(*estimate) - target) / t.norm
            check("held-out complex coordinate relative to full scale", error, 1e-6)
            rows.append(
                (
                    t.label,
                    delay,
                    fraction,
                    shift,
                    *(y / t.ref),
                    target.real,
                    target.imag,
                    *estimate,
                    error,
                )
            )
    return rows


def drift_bins(t, offset):
    """Differential carrier offsets between the two pump groups, loss axes recentered."""
    return np.array(
        [
            Gain(
                t.ion, t.use, t.center, t.incoming, t.analyzers, t.gamma, offset=sign * offset / 2
            ).bins(t.chirps)
            for sign in (1, -1)
        ]
    )


def count_means(t, delays, jitter, offset):
    # Average over many weak shots at each delay. Jitter is Gaussian FWHM in
    # fs, independent of photon statistics. Do not undo it in the estimator.
    p = np.exp(-1j * np.outer(delays, t.e) / HBAR)
    transfer = np.exp(-0.5 * (jitter * t.phase / FWHM) ** 2)
    dc = []
    ac = []
    for sign, bins in zip((1, -1), drift_bins(t, offset)):
        state = t.mean + sign * t.signed
        static = dephase(t.e, state)
        dc.append(contract(bins, static))
        oscillating = bins * (state - static) * transfer
        ac.append(np.einsum("ni,bij,nj->nb", p, oscillating, p.conj(), optimize=True).real)
    # Probabilities relative to a separately calibrated, unpumped-background
    # subtracted gain reference. No signed number is used as a Poisson mean.
    return np.array(dc) / t.ref, np.stack(ac, axis=1) / t.ref


def noise(t):
    """Poisson simulation with an unknown uniform phase, and a separate null draw."""
    rng = np.random.default_rng(128919 if t.cu else 810721)
    n = 12000
    delays = 120 + rng.uniform(0.0, 2 * np.pi * HBAR / t.gap, n)
    angle = np.exp(1j * delays * t.gap / HBAR)
    truth = angle * np.sum(t.unit * t.signed[t.mask]) / t.norm
    rows = []
    # f is the fraction of counts due to the prepared branch; the rest is
    # flat and identical in the two pump settings, including when detuned.
    cases = [
        ("ideal", 0, 1.0, 0.0, 0.0),
        ("jitter25", 25, 1.0, 0.0, 0.0),
        ("jitter50", 50, 1.0, 0.0, 0.0),
        ("diluted", 25, 0.1, 0.0, 0.0),
        ("carrier", 0, 1.0, 0.01, 0.0),
        ("imbalance", 0, 1.0, 0.0, 0.01),
    ]
    for label, jitter, f, offset, imbalance in cases:
        dc, ac = count_means(t, delays, jitter, offset)
        atten = np.exp(-0.5 * (t.gap * jitter / HBAR / FWHM) ** 2)
        for retention in (0.0, 0.5, 1.0):
            rates = (dc + retention * ac) * f + (1 - f) / 2
            rates *= np.array([1 + imbalance / 2, 1 - imbalance / 2])[None, :, None]
            check("nonnegative Poisson parameters", min(0.0, rates.min()))
            for total in (1000, 10000, 100000, 1000000):
                # total is the expected number in the reference across all
                # settings; equal exposure, no normalization of individual cuts.
                scale = total / (2 * len(t.chirps))
                counts = rng.poisson(scale * np.maximum(rates, 0.0))
                difference = counts[:, 0] - counts[:, 1]
                signal = difference @ t.weights.T
                # Under the null, independent Poisson variances add. Use the
                # observed sum, not the simulated means, to studentize.
                cov = np.einsum("ai,ni,bi->nab", t.weights, counts.sum(axis=1), t.weights)
                score = (signal * np.linalg.solve(cov, signal[:, :, None])[:, :, 0]).sum(axis=1)
                detection = (score > -2 * np.log(0.01)).mean()
                xy = signal @ t.inverse.T * t.ref / (2 * scale * t.norm)
                z = xy[:, 0] + 1j * xy[:, 1]
                target = truth * retention * f * atten
                rms = np.sqrt(np.mean(abs(z - target) ** 2))
                amplitude_rms = np.sqrt(np.mean((abs(z) - abs(target)) ** 2))
                if retention:
                    phase_error = np.abs(np.angle(z / truth, deg=True))
                    med, p90 = np.percentile(phase_error, [50, 90])
                else:
                    med = p90 = "NA"
                    if offset == 0 and imbalance == 0:
                        check("99 percent null calibration", detection - 0.01, 0.006)
                rows.append(
                    (
                        t.label,
                        label,
                        total,
                        retention,
                        retention * f * atten,
                        detection,
                        rms,
                        amplitude_rms,
                        med,
                        p90,
                    )
                )
    return rows


def chirp_design(t):
    """The full/split ratio in the wide-window, flat-resolvent limit."""
    width = np.hypot(BANDWIDTH, DETECTOR)
    optimum = 2 * np.sqrt(2) * width * brentq(lambda x: erfi(x) - 1, 0, 2) / t.gap
    rows = []
    for b in (0.5, 1.0, optimum, 1.5, 2.0):
        expected = -1j * erfi(b * t.gap / (2 * np.sqrt(2) * width))
        first, second = project(COPPER, t.gain.bins([b]))
        z = np.array([co.harmonic(k, t.signed, t.mask) for k in (first, second)])
        ratio = z[1] / z[0]
        # Integrate the Gaussian and the detector sign independently.
        x = np.linspace(-0.4, 0.4, 4001)
        profile = co.gaussian(x, BANDWIDTH) * np.exp(-0.5j * b * t.gap * x / BANDWIDTH**2)
        check(
            "Gaussian chirp design",
            np.sum(profile * (2 * ndtr(x / DETECTOR) - 1)) / profile.sum() - expected,
        )
        rows.append(
            (
                t.label,
                b,
                int(b == optimum),
                expected.imag,
                ratio.real,
                ratio.imag,
                np.linalg.cond([z.real, -z.imag]),
                *abs(z / t.ref),
            )
        )
    return rows


def mirror_bins(t, delay=None, lifetime=np.inf):
    other = Gain(t.ion, t.use, t.center, Z, t.mirror, t.gamma)
    other.mass = t.gain.mass
    return np.array(
        [
            g.bins([1.5, -1.5], delay, lifetime).reshape(2, -1, len(t.e), len(t.e))
            for g in (t.gain, other)
        ]
    )


def average_arrival(t, times, order):
    # Average intensities at the actual arrival times. The bright population
    # is larger for early shots; jitter changes phase as well as contrast.
    nodes, weights = roots_hermitenorm(order)
    result = 0
    for dt, weight in zip(nodes * 25 / FWHM, weights / np.sqrt(2 * np.pi)):
        result = result + weight * mirror_bins(t, 120.0 + dt, times) * np.exp(-1j * t.phase * dt)
    return result


def observations(t, bins, phases, population, fraction, delay=120.0, jitter=0.0):
    """Full pump x arm x chirp x half-band count means, with other gaps retained."""
    low, high = t.mask.any(axis=1), t.mask.any(axis=0)
    pop = np.diag(t.mean).real
    scale = np.ones(len(pop))
    total = pop[low | high].sum()
    scale[low] = np.sqrt(population * total / pop[low].sum())
    scale[high] = np.sqrt((1 - population) * total / pop[high].sum())
    # An independent phase on the lower level, not a shift of the decay clock.
    phase = np.exp(1j * np.outer(phases, low) - 1j * t.e * delay / HBAR) * scale
    visibility = np.exp(-0.5 * (jitter * t.phase / FWHM) ** 2)
    rates = []
    for s in (1, -1):
        rho = t.mean + s * t.signed
        dc = dephase(t.e, rho)
        state = dc + fraction * (rho - dc) * visibility
        signals = np.einsum(
            "ni,...ij,nj->n...", phase, bins * state, phase.conj(), optimize=True
        ).real
        rates.append(signals)
    truth = (
        fraction
        * (phase[:, low, None] * phase[:, None, high].conj()).reshape(len(phases), -1)
        * (t.signed * visibility)[t.mask]
    )
    rates = np.stack(rates, axis=1)
    check("positive swapped spectra", min(0.0, rates.min()))
    return rates, truth


def swap(counts):
    # Indices: trial, pump, arm, chirp, loss half. Geometric means remove
    # factorizable exposure and efficiency gains before normalization.
    a = np.sqrt(counts[:, 0, 0] * counts[:, 1, 1])
    b = np.sqrt(counts[:, 0, 1] * counts[:, 1, 0])
    norm = (a + b).sum(axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("empty paired spectrum")
    return (a + b) / norm, (a - b) / norm


def swap_test(ion):
    rng = np.random.default_rng(9825)
    phases = rng.uniform(-np.pi, np.pi, 12000)
    rows = []
    for split, angle in [(0.0, 45.0), (0.025, 45.0), (0.025, 0.0), (0.025, 46.0)]:
        t = Test(ion, cu=True, split=split, angle=np.deg2rad(angle))
        bins = mirror_bins(t)
        pop = np.diag(t.mean).real
        p = pop[t.mask.any(axis=1)].sum() / pop[t.mask.any(axis=0) | t.mask.any(axis=1)].sum()
        factors = np.outer([1.005, 0.995], [0.7, 1.3])[None, :, :, None, None]
        for fraction in (0.0, 1.0):
            rates, _ = observations(t, bins, phases, p, fraction, jitter=25.0)
            rates = rates[:, :, :, :1, :]
            if angle == 45.0:
                check("simultaneous pump and arm exchange", rates - rates[:, ::-1, ::-1])
            expected = swap(rates)[1]
            check("factorizable gain invariance", swap(rates * factors)[1] - expected)
            for defect in (0.0, 0.01):
                gains = factors * (
                    1 + defect / 2 * np.array([[1.0, -1.0], [-1.0, 1.0]])[None, :, :, None, None]
                )
                for photons in (1000, 10000, 100000, 1000000):
                    counts = rng.poisson(photons * rates * gains / (4 * t.ref))
                    # Pearson independence in each 2x2 table. Two independent
                    # energy bins, hence 2 degrees of freedom under the null.
                    fit = (
                        counts.sum(axis=1, keepdims=True)
                        * counts.sum(axis=2, keepdims=True)
                        / counts.sum(axis=(1, 2), keepdims=True)
                    )
                    score = ((counts - fit) ** 2 / fit).sum(axis=(1, 2, 3, 4))
                    power = (score > -2 * np.log(0.01)).mean()
                    measurement = swap(counts)[1]
                    rms = np.sqrt(np.mean((measurement - expected) ** 2))
                    if not fraction and not defect and angle == 45.0:
                        check("swapped null calibration", power - 0.01, 0.006)
                    rows.append((split, angle, defect, photons, fraction, power, rms))
    save(
        "swap", "bare_split angle_deg nonfactorizing_gain photons retained detection bin_rmse", rows
    )


class RateFit:
    """Two isolated doublets, unknown population ratio, one common loss rate."""

    def __init__(self, t, phase_only=False):
        self.grid = np.linspace(0.0, 0.06, 241)
        templates = []
        for rate in self.grid:
            k = t.gain.bins([1.5, -1.5], 120.0, 1 / rate if rate else np.inf)
            # Long-delay Gaussian average. The synthetic data use a separate
            # causal quadrature, including the tail at the preparation time.
            slope = 1j * t.phase if phase_only else rate + 1j * t.phase
            k *= np.exp(0.5 * (25 / FWHM * slope) ** 2)
            pop = [
                contract(k, np.diag(mask * 0.5))
                for mask in (t.mask.any(axis=1), t.mask.any(axis=0))
            ]
            z = k[:, t.mask] @ t.unit.conj()
            template = np.column_stack((*pop, 2 * z.real, -2 * z.imag)).reshape(2, 2, 4)
            templates.append(template / template[:, :, :2].sum(axis=(1, 2))[:, None, None])
        self.templates = np.array(templates)
        # The two levels must be distinguishable in the mean upper fractions.
        frac = self.templates[:, :, 0, :2] / self.templates[:, :, :, :2].sum(axis=2)
        if np.any(frac[:, :, 0] <= frac[:, :, 1]):
            raise ValueError("population contrast changed sign")

    def at(self, rate):
        pos = rate / self.grid[1]
        lo = np.minimum(pos.astype(int), len(self.grid) - 2)
        return self.templates[lo] + (pos - lo)[:, None, None, None] * (
            self.templates[lo + 1] - self.templates[lo]
        )

    def fit(self, mean, signal, frozen=False):
        # At a trial rate each chirp gives an independent population estimate.
        # Bisection matches the two, without using the signed counts.
        def estimates(rate):
            part = self.at(rate)[:, :, :, :2]
            diff = part[:, :, 0] - mean[:, :, 0, None] * part.sum(axis=2)
            return diff[:, :, 1] / (diff[:, :, 1] - diff[:, :, 0])

        lo = np.zeros(len(mean))
        hi = np.full_like(lo, self.grid[-1])
        if not frozen:
            for _ in range(28):
                mid = (lo + hi) / 2
                p = estimates(mid)
                higher = p[:, 0] > p[:, 1]
                lo[higher] = mid[higher]
                hi[~higher] = mid[~higher]
        p = np.clip(estimates(lo).mean(axis=1), 0.0, 1.0)
        k = self.at(lo)
        reference = np.einsum("nbui,ni->nb", k[:, :, :, :2], np.column_stack([p, 1 - p]))
        design = (k[:, :, :, 2:] / reference[:, :, None, None]).reshape(-1, 4, 2)
        data = signal.reshape(-1, 4, 1)
        transpose = design.transpose(0, 2, 1)
        xy = np.linalg.solve(transpose @ design, transpose @ data)
        residual = np.linalg.norm(design @ xy - data, axis=(1, 2))
        return lo, p, xy[:, 0, 0] + 1j * xy[:, 1, 0], residual


def kinetic_test(ion):
    rng = np.random.default_rng(74118)
    phases = rng.uniform(-np.pi, np.pi, 4096)
    rows = []
    for split in (0.0, 0.025):
        t = Test(ion, cu=True, angle=np.pi / 4, split=split).calibrate()
        estimator = RateFit(t)
        phase_only = RateFit(t, phase_only=True)
        for ta, tb, population in [
            (np.inf, np.inf, 0.44),
            (225.0, 225.0, 0.30),
            (83.0, 83.0, 0.65),
            (37.0, 37.0, 0.44),
            (50.0, 140.0, 0.44),
            (140.0, 50.0, 0.44),
        ]:
            times = np.where(t.mask.any(axis=1), ta, tb)
            bins = average_arrival(t, times, 18)
            check(
                "arrival-time quadrature",
                (bins - average_arrival(t, times, 14)) / co.peak(bins),
                1e-8,
            )
            rates, block = observations(t, bins, phases, population, 0.8)
            truth = block @ t.unit
            check("two-chirp pump/arm swap", rates - rates[:, ::-1, ::-1])
            # Compare at equal detected statistics. Record the photon cost
            # separately, not as an unphysical gain in postselected signal.
            scale = rates.sum(axis=(1, 2, 3, 4)).mean()
            detected = scale / (8 * t.ref)
            base = rates / scale * np.outer([1.005, 0.995], [0.7, 1.3])[None, :, :, None, None]
            for photons in (0, 10000, 100000):
                counts = rng.poisson(photons * base) if photons else base
                mean, signal = swap(counts)
                for mode in ["frozen", "phase_only", "joint"]:
                    solver = phase_only if mode == "phase_only" else estimator
                    rate, p, z, residual = solver.fit(mean, signal, mode == "frozen")
                    error = np.abs(np.angle(z / truth, deg=True))
                    if mode == "joint" and not photons and split == 0 and ta == tb:
                        check("noise-free lifetime fit", rate - 1 / ta, 2e-6)
                        check("noise-free population fit", p - population, 2e-5)
                        check("noise-free corrected phase in degrees", error, 0.01)
                    rows.append(
                        (
                            split,
                            1 / ta,
                            1 / tb,
                            population,
                            detected,
                            photons,
                            mode,
                            np.median(rate),
                            np.median(p),
                            np.median(residual),
                            np.sqrt(np.mean(abs(z - truth) ** 2)) / t.norm,
                            *np.percentile(error, [50, 90]),
                        )
                    )
    save(
        "kinetics",
        "bare_split rate_a rate_b lower_population relative_counts photons fit median_rate median_population median_residual rms_fraction phase_median_deg phase_p90_deg",
        rows,
    )


class ResolvedFit:
    """Calibrate separate doublet lifetimes using only normalized mean spectra."""

    def __init__(self, t):
        # Parameterize populations at the probe center, not before loss.
        # Store a one-dimensional grid per doublet; interpolate the response,
        # not the complex coordinate or a known preparation phase.
        self.dr = 0.00025
        rates = np.arange(241) * self.dr
        self.pop = np.empty((len(rates), 2, 6, 2))
        self.interference = np.empty((len(rates), len(rates), 2, 6), complex)
        g = t.gain
        jitter = 25 / FWHM
        low, high = t.mask.any(axis=1), t.mask.any(axis=0)
        gram = g.gram[:, t.mask] @ t.unit.conj()
        slope = (rates[:, None] + rates) / 2 - 1j * t.gap / HBAR
        for j, b in enumerate((1.5, -1.5)):
            paths = []
            for a, mask in enumerate((low, high)):
                x = g.x[:, np.flatnonzero(mask)[0]]
                z = x - 0.5j * HBAR * rates[:, None]
                amp = packet(z, b, BANDWIDTH, None, np.inf)
                paths.append(amp)
                diagonal = np.diagonal(g.gram, axis1=1, axis2=2)[:, mask].mean(axis=1).real
                self.pop[:, j, :, a] = ((abs(amp) ** 2 * diagonal) @ g.mass.T) * np.exp(
                    0.5 * (jitter * rates[:, None]) ** 2
                )
            for k, mass in enumerate(g.mass):
                self.interference[:, :, j, k] = (
                    (paths[0] * (gram * mass)) @ paths[1].conj().T
                ) * np.exp(0.5 * (jitter * slope) ** 2)

    def system(self, x, shared):
        p = x[:, 2, None, None]
        u = x[:, :2] / self.dr
        index = np.minimum(u.astype(int), len(self.pop) - 2)
        rem = u - index
        i, j = index.T
        a, b = rem.T[:, :, None, None]
        la, lb = self.pop[i, :, :, 0], self.pop[j, :, :, 1]
        da, db = self.pop[i + 1, :, :, 0] - la, self.pop[j + 1, :, :, 1] - lb
        pa, pb = la + a * da, lb + b * db
        intensity = p * pa + (1 - p) * pb
        norm = intensity.sum(axis=2, keepdims=True)
        pred = intensity / norm
        deriv = [p * da / self.dr, (1 - p) * db / self.dr, pa - pb]
        if shared:
            deriv = [deriv[0] + deriv[1], deriv[2]]
        jac = np.stack([(d - pred * d.sum(axis=2, keepdims=True)) / norm for d in deriv], axis=-1)
        return pred, jac, norm, (i, j, a, b)

    def recover(self, mean, signal, rate, p, shared):
        x = np.column_stack((rate, rate, p))
        x[:, 2] = np.clip(p, 0.02, 0.98)
        for _ in range(10):
            pred, jac, _, _ = self.system(x, shared)
            # Weighted fit to the unsigned means; no signed counts in this step.
            lhs = (jac / np.sqrt(pred[:, :, :, None])).reshape(len(x), -1, jac.shape[-1])
            rhs = ((mean - pred) / np.sqrt(pred)).reshape(len(x), -1, 1)
            trans = lhs.transpose(0, 2, 1)
            update = np.linalg.solve(trans @ lhs, trans @ rhs)[:, :, 0]
            x[:, :2] = np.clip(x[:, :2] + np.clip(update[:, :-1], -0.01, 0.01), 0.0, 0.06)
            x[:, 2] = np.clip(x[:, 2] + update[:, -1], 0.02, 0.98)
        pred, _, norm, (i, j, a, b) = self.system(x, shared)
        m = self.interference
        z = (
            (1 - a) * ((1 - b) * m[i, j] + b * m[i, j + 1])
            + a * ((1 - b) * m[i + 1, j] + b * m[i + 1, j + 1])
        ) / norm
        design = (2 * np.stack([z.real, -z.imag], axis=-1) / np.sqrt(pred[..., None])).reshape(
            len(x), -1, 2
        )
        trans = design.transpose(0, 2, 1)
        measured = (signal / np.sqrt(pred)).reshape(len(x), -1, 1)
        xy = np.linalg.solve(trans @ design, trans @ measured)
        return x, xy[:, 0, 0] + 1j * xy[:, 1, 0]


def resolved_test(ion):
    t = Test(ion, cu=True, angle=np.pi / 4).calibrate()
    common = RateFit(t)
    edges = np.linspace(0.15, -0.15, 7)
    t.gain.mass = -0.002 * np.diff(ndtr((edges[:, None] - t.gain.axis) / DETECTOR), axis=0)
    calibrated = ResolvedFit(t)
    rng = np.random.default_rng(80230)
    phases = rng.uniform(-np.pi, np.pi, 2048)
    rows = []
    for ta, tb, p0 in [(83.0, 83.0, 0.65), (50.0, 140.0, 0.44), (140.0, 50.0, 0.44)]:
        times = np.where(t.mask.any(axis=1), ta, tb)
        bins = average_arrival(t, times, 18)
        spectra, block = observations(t, bins, phases, p0, 0.8)
        truth = block @ t.unit
        base = (
            spectra
            / spectra.sum(axis=(1, 2, 3, 4)).mean()
            * np.outer([1.005, 0.995], [0.7, 1.3])[None, :, :, None, None]
        )
        pT = p0 / (p0 + (1 - p0) * np.exp(120 * (1 / ta - 1 / tb)))
        _, jac, _, _ = calibrated.system(np.array([[1 / ta, 1 / tb, pT]]), False)
        check(
            "two halves underdetermine two rates",
            np.linalg.matrix_rank(jac[0].reshape(2, 2, 3, 3).sum(axis=2)[:, 0, :]) - 2,
        )
        check("six bins identify rates locally", np.linalg.matrix_rank(jac.reshape(-1, 3)) - 3)
        for photons in (0, 10000, 100000):
            counts = rng.poisson(photons * base) if photons else base
            # Same events: combine the three bins per half before any division.
            coarse = counts.reshape(len(phases), 2, 2, 2, 2, 3).sum(axis=-1)
            rate, p, z, _ = common.fit(*swap(coarse))
            p = np.clip(p, 0.02, 0.98)
            for name in ("two_common", "six_common", "six_separate"):
                if name == "two_common":
                    fitted = np.column_stack((rate, rate, p))
                    value = z
                else:
                    fitted, value = calibrated.recover(*swap(counts), rate, p, name == "six_common")
                error = np.abs(np.angle(value / truth, deg=True))
                at_limit = (
                    np.any((fitted[:, :2] <= 0) | (fitted[:, :2] >= 0.06), axis=1)
                    | (fitted[:, 2] <= 0.02)
                    | (fitted[:, 2] >= 0.98)
                )
                if name == "six_separate" and not photons:
                    check("two-rate recovered phase in degrees", error, 0.02)
                    check("two-rate recovered parameters", fitted - [1 / ta, 1 / tb, pT], 1e-4)
                rows.append(
                    (
                        ta,
                        tb,
                        pT,
                        photons,
                        name,
                        *np.median(fitted, axis=0),
                        np.mean(at_limit),
                        *np.percentile(error, [50, 90]),
                    )
                )
    save(
        "resolved",
        "tau_a tau_b lower_at_probe photons fit rate_a rate_b population boundary_fraction phase_median_deg phase_p90_deg",
        rows,
    )


def leakage_bound(t):
    """Absolute error over ALL normalized states after the four-rotation cycle."""
    ion = t.ion
    rng = np.random.default_rng(4071)
    use = np.arange(len(ion.e))
    target = pair(ion.e, ion.e[4], ion.e[6])
    states = rng.normal(size=(1024, len(use))) + 1j * rng.normal(size=(1024, len(use)))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    rho = states[:, :, None] * states[:, None, :].conj()
    rotations = [np.linalg.matrix_power(ion.rot, i) for i in range(4)]
    signed = sum((-1) ** i * (r @ rho @ r.conj().T) for i, r in enumerate(rotations)) / 4
    check("random cycle stationary null", dephase(ion.e, signed))
    rows = []
    for width in (BANDWIDTH, 0.05, 0.08, 0.12):
        # Use the original all-final-state solver, not the ground-return shortcut.
        kernels = np.array(
            [
                co.band_kernel(
                    ion,
                    use,
                    t.center,
                    Z,
                    [X, Z],
                    gamma=t.gamma,
                    sigma=width,
                    chirp=1.5,
                    split=split,
                )
                for split in (False, True)
            ]
        )
        # Move the rotation cycle onto the detector. The contraction convention
        # is sum(K_ij rho_ij), so the observable is K transposed.
        projected = (
            sum(
                (-1) ** i * (r.conj().T @ kernels.transpose(0, 2, 1) @ r)
                for i, r in enumerate(rotations)
            )
            / 4
        )
        pair_rows = projected.transpose(0, 2, 1)[:, target]
        unit = pair_rows[0] / np.linalg.norm(pair_rows[0])
        gains = pair_rows @ unit.conj()
        design = 2 * np.column_stack([gains.real, -gains.imag])
        dual = np.zeros_like(ion.rot)
        dual[target] = unit
        exact = (dual.T + dual.conj()) / 2, (dual.T - dual.conj()) / (2j)
        err = np.einsum("ij,jkl->ikl", np.linalg.inv(design), projected) - np.array(exact)
        check("Hermitian leakage operators", err - err.conj().transpose(0, 2, 1))
        theta = 2 * np.pi * np.arange(1024) / 1024
        directions = np.cos(theta)[:, None, None] * err[0] + np.sin(theta)[:, None, None] * err[1]
        eigenvalues, vectors = np.linalg.eigh(directions)
        lower = eigenvalues[:, -1].max()
        upper = lower / np.cos(np.pi / len(theta))
        worst = vectors[eigenvalues[:, -1].argmax(), :, -1]
        check(
            "constructive leakage witness",
            max(0.0, lower - np.linalg.norm(worst.conj() @ err @ worst)),
        )
        truth = signed[:, target] @ unit
        data = np.einsum("bij,nij->bn", kernels, signed).real
        x, y = np.linalg.solve(design, data)
        errors = abs(x + 1j * y - truth)
        check("random states inside leakage bound", max(0.0, errors.max() - upper))
        rows.append((width, np.linalg.cond(design), lower, upper, np.median(errors), errors.max()))
    save("leakage", "sigma condition worst_lower worst_upper random_median random_max", rows)


def preparation_controls(ion):
    """A competing phonon-assisted electric dipole, with no fitted strength."""
    t = Test(ion, cu=True, angle=np.pi / 4).calibrate()
    u = t.use
    vx, vy = [ion.matrix(key) for key in ("vib_x", "vib_y")]
    check("C4 rotates the vibronic dipoles", ion.rot @ vx @ ion.rot.conj().T - vy)
    # An incident beam along z has E proportional to (B_y,-B_x,0).
    # Trace over phonon creation and annihilation *after* the amplitudes
    # from the two Cartesian components have reached the same final mode.
    rows = []
    for wn in (131.0, 478.0):
        omega = wn * 1.239841984e-4
        for temperature in (8.0, 300.0):
            thermal = 1 / np.expm1(omega / (temperature * 8.617333262e-5))
            for overlap in (0.0, 0.5, 1.0):
                mean = np.zeros_like(t.mean)
                signed = np.zeros_like(mean)
                for shift, occupation in ((omega, thermal + 1), (-omega, thermal)):
                    envelope = np.exp(-0.25 * ((t.e[:, None] + shift - t.center) / 0.035) ** 2)
                    a, b = [d[np.ix_(u, ion.g)] * envelope for d in (vx, vy)]
                    mean += occupation * (a @ a.conj().T + b @ b.conj().T) / 4
                    signed -= occupation * overlap * (a @ b.conj().T + b @ a.conj().T) / 4
                scale = np.trace(mean).real
                mean /= scale
                signed /= scale
                for s in (1, -1):
                    check(
                        "positive vibronic reduction",
                        min(0.0, np.linalg.eigvalsh(mean + s * signed)[0]),
                    )
                check("vibronic pinching null", dephase(t.e, signed))
                ref = contract(t.blocks[0], dephase(t.e, mean))
                y = np.array([co.harmonic(k, signed, t.mask) for k in t.blocks]) / ref
                other = [
                    sum(abs(r[-1]) for r in co.beats(t.e, signed, k) if abs(r[2] - t.gap) > co.TOL)
                    / ref
                    for k in t.blocks
                ]
                phase = np.degrees(np.angle(y[0] / t.signals()[0])) if overlap else "NA"
                rows.append((wn, temperature, overlap, *abs(y), phase, *other))
    save(
        "phonon",
        "wavenumber_cm_inv temperature_K path_overlap sum_amp split_amp phase_vs_M1_deg other_sum_bound other_split_bound",
        rows,
    )
    # The Cu contrast need not be XAS-dark. These are absorption probabilities
    # for an unchirped pulse; the equilibrium denominator includes all ground partners.
    rows = []
    for axis, pol in [
        ("x", X),
        ("y", Y),
        ("z", Z),
        ("xy_plus", (X + Y) / np.sqrt(2)),
        ("xy_minus", (X - Y) / np.sqrt(2)),
    ]:

        def absorb(use, state):
            return co.absorption(ion, use, state, ion.edge - t.center, pol, t.gamma, BANDWIDTH)[0]

        equilibrium = absorb(ion.g, np.eye(2) / 2)
        dc = absorb(u, dephase(t.e, t.mean))
        a = t.signed * t.mask
        real = absorb(u, a + a.conj().T)
        imag = absorb(u, 1j * (a - a.conj().T))
        if axis in ("x", "y", "z"):
            check("axial XAS extinction", np.hypot(real, imag) / dc)
        rows.append(
            (
                axis,
                equilibrium,
                dc,
                real / dc,
                imag / dc,
                t.yield_m1 * np.hypot(real, imag) / equilibrium,
            )
        )
    save("copper_xas", "probe equilibrium prepared cosine sine modulation_per_mJ_cm2", rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    time_reference()
    ni = Test(co.Ion()).calibrate()
    cu = Test(co.Ion("cu"), cu=True).calibrate()
    for t in (ni, cu):
        t.validate()
    symmetry_tests(cu)
    preparation_controls(cu.ion)
    leakage_bound(cu)
    save(
        "design",
        "model chirp predicted flat_ratio_im real imag condition sum_amp split_amp",
        chirp_design(ni) + chirp_design(cu),
    )
    swap_test(cu.ion)
    kinetic_test(cu.ion)
    resolved_test(cu.ion)
    save(
        "loss",
        "model initial delay_fs rate_fs_inv relative_counts contrast_1 contrast_2 false_per_launch false_equal_counts",
        loss_tests(ni) + loss_tests(cu),
    )
    save(
        "blind",
        "model delay_fs retained shift_rad contrast_1 contrast_2 true_re true_im fit_re fit_im fractional_error",
        blind_test(ni) + blind_test(cu),
    )
    save(
        "counts",
        "model case photons retained expected_fraction detection rms_complex rms_amplitude phase_median_deg phase_p90_deg",
        noise(ni) + noise(cu),
    )
    results = {}
    for name, error, limit in co.CHECKS:
        results.setdefault((name.strip(), limit), []).append(error)
    save(
        "checks",
        "test n max_error limit",
        [(k, len(v), max(v), tol) for (k, tol), v in results.items()],
    )
    print(f"{len(results)} groups passed, {len(co.CHECKS)} checks. Output: {OUT}")


if __name__ == "__main__":
    main()
