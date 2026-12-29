"""Post-pump Ni L-edge signals from the RustED nio_coherence_time example.

Use spectral-intensity standard deviations and HWHM core widths in eV,
Hamiltonian times in 1/eV, and delay in fs. All polarizations are Jones
vectors in fixed crystal axes. See RESEARCH_DIRECTION.md for assumptions.
"""

import csv
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, roots_legendre, voigt_profile

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "target/nio-coherence"
OUT = HERE / "data/coherence"
HBAR = 0.6582119569
TOL = 1e-8
XYZ = np.eye(3)
X, Y, Z = XYZ
ANGLE = np.deg2rad(125)
INC = np.deg2rad(23.6)
PI_IN = X * np.cos(INC) + Z * np.sin(INC)
PI_OUT = X * np.cos(INC + ANGLE) + Z * np.sin(INC + ANGLE)
ANALYZERS = [Y, PI_OUT]
LOSSES = np.arange(-150, 201) / 100
FIXED = [-0.54, 0.0, 0.34, 0.55, 1.06]
P = -5.94  # The raw energy used in the original snapshot; do not realign per width.
CHECKS = []


def save(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow([f"{x:.12g}" if isinstance(x, float) else x for x in row])


def peak(values):
    return float(np.max(np.abs(values)))


def check(name, error, limit=1e-10):
    error = peak(error)
    if not error <= limit:
        raise ValueError(f"{name}: {error} > {limit}")
    CHECKS.append((name, error, limit))


class Ion:
    def __init__(self, name=""):
        self.path = RAW / name
        self.e = np.loadtxt(self.path / "valence.txt")
        self.h = np.loadtxt(self.path / "core.txt")
        self.d = np.stack([self.matrix(k) for k in "xyz"])
        self.groups = np.split(np.arange(len(self.e)), np.flatnonzero(np.diff(self.e) > TOL) + 1)
        # Sum over the entire ground level, never a selected numerical eigenvector.
        self.g = self.groups[0]
        grid = self.h.min() + np.arange(-500, 6001) * 0.001
        strengths = np.sum(abs(self.d[:, :, self.g]) ** 2, axis=(0, 2))
        self.edge = grid[np.argmax((1 / ((grid[:, None] - self.h) ** 2 + 0.24**2)) @ strengths)]
        self.rot = expm(-0.5j * np.pi * self.matrix("jz"))
        check(f"C4 commutator {name}", self.rot * np.subtract.outer(self.e, self.e))
        check(
            f"isotropic dipole {name}",
            sum(t.conj().T @ t for t in self.d)
            - 0.4 * (10 * np.eye(len(self.e)) - self.matrix("nd")),
        )

    def matrix(self, key):
        return np.fromfile(self.path / f"{key}.bin", "<c16").reshape(-1, len(self.e))

    def dipole(self, pol):
        return np.einsum("a,anm->nm", pol, self.d)

    def active(self, *states):
        # Compress only input columns. Neither intermediate nor final states are truncated.
        used = np.concatenate(
            [g for g in self.groups if any(np.trace(r[np.ix_(g, g)]).real > 1e-17 for r in states)]
        )
        for r in states:
            check("discarded trace", np.trace(r) - np.trace(r[np.ix_(used, used)]), 1e-13)
            dropped = r.copy()
            dropped[np.ix_(used, used)] = 0
            check("discarded density norm", np.linalg.norm(dropped), 1e-8)
        return used


def dephase(e, rho):
    return rho * (abs(np.subtract.outer(e, e)) < TOL)


def contract(kernel, rho):
    return np.einsum("...ij,ij->...", kernel, rho).real


def gaussian(x, sigma):
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def absorption(ion, use, rho, w, pol, gamma, sigma=None):
    """Snapshot resolvent product, or a Gaussian incident pulse with core decay."""
    e, d = ion.e[use], ion.dipole(pol)[:, use]
    w = np.atleast_1d(w)
    if sigma is None:
        out = []
        for part in np.array_split(w, (len(w) + 63) // 64):
            a = d / (part[:, None, None] - ion.h[:, None] + e + 1j * gamma)
            out.extend((gamma / np.pi * np.sum((a @ rho) * a.conj(), axis=(1, 2))).real)
        return np.asarray(out)
    # Sum degenerate initial levels before evaluating the real Voigt profile.
    groups = np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > TOL) + 1)
    out = np.zeros(len(w))
    for k, i in enumerate(groups):
        for j in groups[: k + 1]:
            overlap = np.exp(-(((e[i[0]] - e[j[0]]) / sigma) ** 2) / 8)
            if overlap < 1e-18:
                continue
            mean = (e[i[0]] + e[j[0]]) / 2
            coeff = np.sum((d[:, i] @ rho[np.ix_(i, j)]) * d[:, j].conj(), axis=1).real
            profile = voigt_profile(w[:, None] - ion.h + mean, sigma, gamma)
            out += (1 if i[0] == j[0] else 2) * overlap * (profile @ coeff)
    return out


def scattering(
    ion, use, w, loss, incoming, analyzers, gamma, sigma, *, finite, elastic=True, chirp=0.0
):
    """Return K[l,i,j] to be contracted with rho[i,j], before detector smearing.

    No gate on emission. The emitted frequency fixes the intermediate
    resolvent in the finite incident pulse case, not the carrier frequency.
    """
    ei = ion.e[use]
    delta = ion.e[:, None] - ei
    mask = np.ones_like(delta, bool) if elastic else abs(delta) > TOL
    din = ion.dipole(incoming)[:, use]
    result = np.zeros((len(loss), len(use), len(use)), complex)
    for pol in analyzers:
        emit = ion.dipole(pol).conj().T
        if not finite:
            stick = emit @ (din / (w - ion.h[:, None] + ei + 1j * gamma))
        for start in range(0, len(loss), 32):
            cut = slice(start, start + 32)
            ell = np.asarray(loss[cut])[:, None, None]
            g = np.sqrt(gaussian(ell - delta, sigma)) * mask
            if chirp:
                g = g * np.exp(0.25j * chirp * ((ell - delta) / sigma) ** 2)
            if finite:
                z = w - ell + ion.e[:, None] - ion.h + 1j * gamma
                a = (emit / z @ din) * g
            else:
                a = stick * g
            result[cut] += a.transpose(0, 2, 1) @ a.conj()
    return result


def synthetic(ion, frequency, sign, half_duration, midpoint=False):
    """Independent propagation in the energy basis, hbar=1, center at zero."""
    e = ion.e
    drive = ion.matrix("drive")
    initial = np.eye(len(e), dtype=complex)[:, ion.g]

    def pulse(u):
        return sign * 0.05 * np.exp(-(u**2) / 3) * np.sin(frequency * u)

    if midpoint:
        # A unitary split into the two exactly diagonalized generators does
        # not generally equal the exponential of their sum. Use the series
        # of that sum to check the RustED midpoint trajectory instead.
        psi = initial.copy()
        for u in (np.arange(800) + 0.5) * 0.01 - 4:
            c = pulse(u)
            term = psi.copy()
            for order in range(1, 14):
                term = (-0.01j / order) * (e[:, None] * term + c * (drive @ term))
                psi += term
    else:

        def rhs(u, state):
            phase = np.exp(-1j * e[:, None] * u)
            return (
                -1j * pulse(u) * phase.conj() * (drive @ (phase * state.reshape(initial.shape)))
            ).ravel()

        sol = solve_ivp(
            rhs,
            (-half_duration, half_duration),
            initial.ravel(),
            method="DOP853",
            rtol=2e-11,
            atol=2e-14,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        psi = np.exp(-1j * e[:, None] * half_duration) * sol.y[:, -1].reshape(initial.shape)
    check("propagated orthonormality", psi.conj().T @ psi - np.eye(len(ion.g)))
    return psi @ psi.conj().T / len(ion.g)


def calibration(ion):
    r = ion.matrix("mixed")
    use = ion.active(r)
    mixed = r[np.ix_(use, use)]
    stationary = np.zeros_like(mixed)
    stationary[ion.g, ion.g] = 1 / len(ion.g)
    check("midpoint propagation", synthetic(ion, 6.826, 1, 4, True) - r)
    check(
        "scalar commutator", ion.matrix("drive") - 1j * ion.matrix("nd") * (ion.e - ion.e[:, None])
    )
    # Sum the unanalysed outgoing channels, not their amplitudes.
    ref = {}
    with (RAW / "reference.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            key = (row["kind"], *(float(row[k]) for k in ("gamma", "sigma", "incident", "loss")))
            ref[key] = ref.get(key, 0) + float(row["intensity"])
    errors = {"thermal": [], "xas": [], "rixs": []}
    for (kind, gamma, sigma, w, ell), value in ref.items():
        if kind == "thermal":
            y = absorption(ion, use, stationary, w, PI_IN, gamma, sigma)[0]
        elif kind == "xas":
            y = absorption(ion, use, mixed, w, PI_IN, gamma)[0]
        else:
            k = scattering(
                ion, use, w, [ell], PI_IN, ANALYZERS, gamma, sigma, finite=False, elastic=False
            )
            y = contract(k, mixed)[0]
        errors[kind].append(y - value)
    for key, error in errors.items():
        check(f"RustED {key} fixed cuts", error)


def original(ion):
    rows = []
    for tag in ("pure", "mixed"):
        r = ion.matrix(tag)
        use = ion.active(r)
        e = ion.e[use]
        r = r[np.ix_(use, use)]
        same = dephase(e, r)
        diag = np.diag(np.diag(r))
        for gamma in (0.12, 0.24, 0.48):
            for sigma in (0.045, 0.09, 0.18):
                k = scattering(
                    ion, use, P, LOSSES, PI_IN, ANALYZERS, gamma, sigma, finite=False, elastic=False
                )
                scale = peak(contract(k, r))
                old = contract(k, r - diag)
                c = contract(k, r - same)
                fixed = [c[np.flatnonzero(LOSSES == ell)[0]] for ell in FIXED]
                rows.append(
                    (
                        tag,
                        gamma,
                        sigma,
                        scale,
                        peak(old) / scale,
                        peak(c) / scale,
                        peak(old - c) / scale,
                        *fixed,
                    )
                )
                if gamma == 0.24 and sigma == 0.09:
                    # Turn the degenerate levels to diagonalize rho within each one.
                    u = np.zeros_like(r)
                    for g in np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > TOL) + 1):
                        u[np.ix_(g, g)] = np.linalg.eigh(same[np.ix_(g, g)])[1]
                    new = u.conj().T @ r @ u
                    back = u @ np.diag(np.diag(new)) @ u.conj().T
                    check(f"{tag} invariant under basis rotation", back - same)
                    check(f"{tag} rotated cut", contract(k, r - back) - c)
    save(
        "snapshot",
        "state gamma sigma peak legacy inter_energy same_energy C_m054 C_000 C_034 C_055 C_106",
        rows,
    )


# The two counter-cycles of ordered Cartesian directions. Positive means
# x incident and y outgoing, or a cyclic permutation thereof.
CYCLE = [(i, (i + 1) % 3) for i in range(3)]
REVERSE = [(j, i) for i, j in CYCLE]


def branch(ion, center, width, gamma, i, j, step, field):
    """Weak stimulated Raman branch, not a normalized pump yield.

    Absorption from the high colour and stimulated emission into the low
    colour. Integrate amplitudes (including the complex resonant denominators)
    before forming a density matrix. Retain every neutral final state.
    """
    g = np.arange(3) if field else ion.g
    detuning = np.arange(-np.ceil(12 * width / step), np.ceil(12 * width / step) + 1) * step
    win = ion.edge + detuning
    high = np.sqrt(gaussian(detuning, width))
    amp = np.zeros((len(ion.e), len(g)), complex)
    for k, m in enumerate(g):
        frequency = win + ion.e[m]
        core = ion.d[i, :, m, None] / (frequency - ion.h[:, None] + 1j * gamma)
        low = np.sqrt(gaussian(frequency - ion.e[:, None] - ion.edge + center, width))
        amp[:, k] = ((ion.d[j].conj().T @ core) * low) @ high * step
    weights = np.exp(-ion.e[g] / (300 * 8.617333262e-5))
    return (amp * (weights / weights.sum())) @ amp.conj().T


def preparation(ion, center, width=0.05, gamma=0.24, step=0.005, field=False):
    states = [branch(ion, center, width, gamma, i, j, step, field) for i, j in CYCLE + REVERSE]
    mean = sum(states) / 6
    scale = np.trace(mean).real
    return states[0] / scale, mean / scale, (sum(states[:3]) - sum(states[3:])) / (6 * scale)


def pair(e, a, b):
    return (abs(e - a) < TOL)[:, None] & (abs(e - b) < TOL)


def harmonic(k, rho, mask):
    return 2 * np.einsum("...ij,ij->...", k, rho * mask)


def sum_rules(ion):
    """Integrate on the full line after shifting each core energy out of omega."""
    state = ion.matrix("mixed")
    use = ion.active(state)
    e = ion.e[use]
    r = state[np.ix_(use, use)]
    c = r - dephase(e, r)
    d = ion.dipole(PI_IN)[:, use]
    coeff = (d.T @ d.conj()) * c
    delta = e[:, None] - e
    rows = []
    # omega - E_n = 10 tan(t); the infinite line has no dropped Lorentzian tail.
    points = 16384
    t = (np.arange(points) + 0.5) * np.pi / points - np.pi / 2
    x = 10 * np.tan(t)[:, None] + e
    weight = 10 * np.pi / (points * np.cos(t) ** 2)
    for gamma in [0.12, 0.24, 0.48]:
        a = np.sqrt(gamma / np.pi) / (x + 1j * gamma)
        factors = 2j * gamma / (delta + 2j * gamma)
        numeric = a.T @ (weight[:, None] * a.conj())
        check("snapshot XAS integrated kernel", numeric - factors)
        rows.append(
            (
                "snapshot",
                gamma,
                0.0,
                np.sum(factors * coeff).real,
                np.sum(numeric * coeff).real,
                peak(numeric - factors),
            )
        )
    for sigma in [0.09, 0.5, 1.0, 2.0]:
        a = np.sqrt(gaussian(x, sigma))
        factors = np.exp(-(delta**2) / (8 * sigma**2))
        numeric = a.T @ (weight[:, None] * a)
        check("pulse XAS integrated kernel", numeric - factors)
        rows.append(
            (
                "pulse",
                0.0,
                sigma,
                np.sum(factors * coeff).real,
                np.sum(numeric * coeff).real,
                peak(numeric - factors),
            )
        )
    save("integral", "type gamma sigma analytical_C numerical_C max_kernel_error", rows)
    # Independent check with lifetime: average the *intensity* of undamped
    # Gaussian amplitudes over common Cauchy shifts instead of using a Voigt.
    sigma, gamma = 0.5, 0.24
    w = np.array([P, -4.74, 1.04])
    v = absorption(ion, use, c, w, PI_IN, gamma, sigma)
    nodes, weights = roots_legendre(80)
    # Integrate shift over adjacent short panels, without sampling the
    # narrow Lorentzian at a single point.
    shift = (np.arange(-40, 40)[:, None] + (nodes + 1) / 2).ravel()
    mass = np.tile(weights / 2, 80) * (gamma / np.pi) / (shift**2 + gamma**2)
    answer = np.zeros(len(w))
    for n, energy in enumerate(ion.h):
        for j, point in enumerate(w):
            center = point - energy + e
            keep = (shift > center.min() - 10 * sigma) & (shift < center.max() + 10 * sigma)
            a = d[n] * np.sqrt(gaussian(center - shift[keep, None], sigma))
            answer[j] += mass[keep] @ np.sum((a @ c) * a.conj(), axis=1).real
    check("finite XAS lifetime vs shift integration", answer - v, 1e-11)


def pulse_controls(ion):
    """Same synthetic drive at both signs. Use a full +/-8 pulse, not pump overlap."""
    rows = []
    for freq in [4.66, 6.826]:
        plus, minus = [synthetic(ion, freq, s, 8.0) for s in (1, -1)]
        use = ion.active(plus, minus)
        e = ion.e[use]
        rect = np.ix_(use, use)
        # Free evolution from the end of the pump to a non-overlapping delay.
        phase = np.exp(-1j * np.subtract.outer(e, e) * (120 / HBAR - 8))
        plus, minus = plus[rect] * phase, minus[rect] * phase
        even, odd = (plus + minus) / 2, (plus - minus) / 2
        c = plus - dephase(e, plus)
        p = np.diag(plus).real[(e > 5.5) & (e < 8.5)].sum()
        for sigma in [0.04, 0.09, 0.18, 0.5, 1.0, 2.0]:
            k = scattering(ion, use, P, LOSSES, PI_IN, ANALYZERS, 0.24, sigma, finite=True)

            def a(rho):
                return absorption(ion, use, rho, np.arange(-974, 527, 2) / 100, PI_IN, 0.24, sigma)

            def r(rho):
                return contract(k, rho)

            xa, ri = peak(a(even)), peak(r(even))
            rows.append(
                (
                    freq,
                    sigma,
                    p,
                    peak(a(c)) / xa,
                    peak(a(odd)) / xa,
                    peak(r(c)) / ri,
                    peak(r(odd)) / ri,
                    np.exp(-(6.826371**2) / (8 * sigma**2)),
                )
            )
    save(
        "pump_sign",
        "drive sigma band_population XAS_C XAS_odd RIXS_C RIXS_odd ground_CT_overlap",
        rows,
    )


FWHM = np.sqrt(8 * np.log(2))
DETECTOR = 0.025
BANDWIDTH = np.sqrt((0.09 / FWHM) ** 2 - DETECTOR**2)
GAMMA = 0.24


def band_kernel(
    ion,
    use,
    center,
    incoming,
    analyzers,
    gamma=GAMMA,
    sigma=BANDWIDTH,
    detector=DETECTOR,
    step=0.002,
    detuning=0.0,
    chirp=0.0,
    split=False,
    finite=True,
):
    # A fixed gain window of width 0.30 eV. The output spectrometer
    # convolves probabilities, not amplitudes. Include the elastic paths.
    ell = np.arange(-0.45, 0.45 + step / 2, step)
    mass = step * (ndtr((0.15 - ell) / detector) - ndtr((-0.15 - ell) / detector))
    if split:
        mass -= 2 * step * (ndtr(-ell / detector) - ndtr((-0.15 - ell) / detector))
    k = scattering(
        ion,
        use,
        ion.edge - center + detuning,
        ell - center,
        incoming,
        analyzers,
        gamma,
        sigma,
        finite=finite,
        chirp=chirp,
    )
    return np.einsum("l,lij->ij", mass, k)


def time_check(ion, use, center, chirp):
    """Quadrature of the ordered absorption and emission amplitude.

    s=(t-T)*sigma and u=gamma*(t'-t); no stationary resolvent is used.
    This also checks the phase, not just the one-path absolute square.
    """
    gamma, sigma = GAMMA, BANDWIDTH
    w = ion.edge - center
    ei = ion.e[use]
    x, y, _ = ion.d
    # Exponential decay through u=32. Only Fourier amplitudes within 20
    # standard deviations of their line are resolved by quadrature.
    nodes, weights = roots_legendre(2400)
    u = (nodes + 1) * 16
    propagation = -1j * 16 / gamma * weights * np.exp(-u)
    nodes, weights = roots_legendre(300)
    s = nodes * 9
    # Fourier transform of exp[-(1-i b) nu^2/(4 sigma^2)].
    factor = 1 - 1j * chirp
    field = (
        (9 / np.sqrt(np.pi * factor))
        * weights
        * np.exp(-(s**2) / factor)
        * np.sqrt(gaussian(0.0, sigma))
    )
    for ell in [-center - 0.015, -center + 0.025, -0.03]:
        outgoing = w - ell
        total = np.zeros((len(use), len(use)), complex)
        for f, energy in enumerate(ion.e):
            arg = (ell - energy + ei) / sigma
            keep = abs(arg) < 20
            if not np.any(keep):
                continue
            incident = np.zeros(len(ei), complex)
            incident[keep] = np.exp(1j * arg[keep, None] * s) @ field
            core = np.exp(1j * (outgoing + energy - ion.h[:, None]) * u / gamma) @ propagation
            path = ((y[:, f].conj() * core) @ x[:, use]) * incident
            total += np.outer(path, path.conj())
        freq = scattering(ion, use, w, [ell], X, [Y], gamma, sigma, finite=True, chirp=chirp)[0]
        check(
            "ordered two-time amplitude squared vs finite RIXS", (total - freq) / peak(freq), 1e-8
        )


def xas_tensor(ion, use, density):
    """Maximum of all nine E1 tensor elements for every (Ei,Ej,Hn)."""
    e = ion.e[use]
    groups = np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > TOL) + 1)
    holes = np.split(np.arange(len(ion.h)), np.flatnonzero(np.diff(ion.h) > TOL) + 1)
    d = ion.d[:, :, use]
    worst = 0.0
    for i in groups:
        for j in groups:
            coeff = np.einsum(
                "ani,ij,bnj->nab",
                d[:, :, i],
                density[np.ix_(i, j)],
                d[:, :, j].conj(),
                optimize=True,
            )
            worst = max(worst, peak(np.add.reduceat(coeff, [g[0] for g in holes], axis=0)))
    return worst


def beats(e, rho, k):
    """Complex Fourier coefficients for positive gaps, keeping degenerate partners together."""
    groups = np.split(np.arange(len(e)), np.flatnonzero(np.diff(e) > TOL) + 1)
    terms = []
    for a, i in enumerate(groups):
        for j in groups[a + 1 :]:
            gap = e[j[0]] - e[i[0]]
            coef = 2 * np.sum((k * rho)[np.ix_(i, j)])
            terms.append((e[i[0]], e[j[0]], gap, coef))
    return sorted(terms, key=lambda row: -abs(row[3]))


def response(ion, use, center, incoming, outgoing, **kwargs):
    """Three spectral phases, two stationary-free contrasts at one delay."""

    def kernel(b, split=False):
        return band_kernel(ion, use, center, incoming, outgoing, chirp=b, split=split, **kwargs)

    unshaped = kernel(0)
    even = unshaped - (kernel(1) + kernel(-1)) / 2
    odd = (kernel(1, True) - kernel(-1, True)) / 2
    check("chirp-even difference on stationary blocks", dephase(ion.e[use], even))
    check("chirp-odd difference on stationary blocks", dephase(ion.e[use], odd))
    check("Hermitian intensity", unshaped - unshaped.conj().T)
    check("positive intensity", min(0.0, np.linalg.eigvalsh(unshaped)[0]))
    return unshaped, even, odd


def block_test(ion, use, center, raw, mean, signed, target):
    """Independently project the probe instead of the preparation."""
    channels = [response(ion, use, center, XYZ[i], [XYZ[j]]) for i, j in CYCLE + REVERSE]
    rows = []
    projected = []
    for label, kernels in zip(("plain", "even", "odd"), zip(*channels)):
        k = kernels[0]
        minus = (sum(kernels[:3]) - sum(kernels[3:])) / 6
        plus = sum(kernels) / 6
        z = harmonic(k, signed, target)
        check("projection on either side", harmonic(minus, raw, target) - z)
        check("cyclic average on either side", contract(plus, raw) - contract(k, mean))
        # The A2g irrep occurs once in T1g x T2g. Therefore the Frobenius
        # bound saturates for the projected pair; it need not for the full pair.
        projected.append(minus[target])
        visibility = np.linalg.norm(minus[target])
        estimate = abs(z) / (2 * visibility)
        exact = np.linalg.norm(signed[target])
        check("unique A2g pair norm", estimate - exact)
        rows.append((label, abs(z), visibility, estimate, exact, np.linalg.norm(raw[target])))
        check(
            "projected amplitude is odd under C4",
            ion.rot[np.ix_(use, use)] @ signed @ ion.rot[np.ix_(use, use)].conj().T + signed,
        )
    save(
        "inversion", "channel amplitude kernel_norm inferred_norm exact_norm unprojected_norm", rows
    )
    # Independent spin-orbit triplets must be complete and have the opposite C4 characters.
    for g, expected in zip((np.any(target, axis=1), np.any(target, axis=0)), (1, -1)):
        check("triplet dimension", int(g.sum()) - 3)
        check("triplet C4 character", np.trace(ion.rot[np.ix_(use[g], use[g])]) - expected)
    # Calibrate using the detector alone, not the wave packet or its phase.
    unit = projected[0] / np.linalg.norm(projected[0])
    gains = np.array([np.vdot(unit, q) for q in projected])
    check("joint rank-one response", np.array(projected) - gains[:, None] * unit)
    return channels[0], unit, gains[1:]


def polarization(ion, use, center, mean, signed, target, reference):
    e = ion.e[use]
    # A transverse circular Jones vector for the same scattering plane as pi.
    transverse = -Y
    cp, cm = [(PI_IN + h * 1j * transverse) / np.sqrt(2) for h in [1, -1]]
    rp, rm = [(transverse + h * 1j * PI_OUT) / np.sqrt(2) for h in [1, -1]]

    # k_in=(0,1,1)/sqrt(2). Rotate within yz; sum both outgoing polarizations.
    def unanalysed(phi):
        return [X, Y * np.sin(phi) - Z * np.cos(phi)]

    settings = [
        ("xy", X, [Y]),
        ("yx", Y, [X]),
        ("xx", X, [X]),
        ("pi_sigma", PI_IN, [Y]),
        ("pi_pi", PI_IN, [PI_OUT]),
        ("pi_total", PI_IN, ANALYZERS),
        ("pi_right", PI_IN, [rp]),
        ("pi_left", PI_IN, [rm]),
        ("right_total", cp, ANALYZERS),
        ("left_total", cm, ANALYZERS),
        ("sigma_total", Y, ANALYZERS),
        ("no_analyzer", X, unanalysed(np.pi / 4 + ANGLE)),
        ("mirror", X, unanalysed(np.pi / 4 - ANGLE)),
        ("blind", X, unanalysed(np.pi / 4 + np.pi / 2)),
    ]
    rows, signals = [], {}
    for name, incoming, analyzers in settings:
        kernels = reference if name == "xy" else response(ion, use, center, incoming, analyzers)
        k = kernels[0]
        den = contract(k, dephase(e, mean))
        amplitude, even, odd = [harmonic(matrix, signed, target) for matrix in kernels]
        signals[name] = np.array([den, amplitude, even, odd])
        rows.append(
            (
                name,
                den,
                contract(k, dephase(e, signed)) / den,
                abs(amplitude) / den,
                amplitude.real / den,
                amplitude.imag / den,
                abs(even) / den,
                even.real / den,
                even.imag / den,
                abs(odd) / den,
                odd.real / den,
                odd.imag / den,
            )
        )
    check("crossed order reversal", signals["xy"][1:] + signals["yx"][1:])
    check("parallel extinction", signals["xx"][1:])
    check("unanalysed extinction", signals["blind"][1:])
    check("mirror sign reversal", signals["mirror"][1:] + signals["no_analyzer"][1:])
    check(
        "unanalysed angle law", signals["no_analyzer"][1:] - np.sin(2 * ANGLE) * signals["xy"][1:]
    )
    check(
        "sum of outgoing linear polarizations",
        signals["pi_total"] - signals["pi_sigma"] - signals["pi_pi"],
    )
    check(
        "sum of outgoing circular polarizations",
        signals["pi_total"] - signals["pi_left"] - signals["pi_right"],
    )
    check(
        "incident helicity completeness",
        signals["left_total"]
        + signals["right_total"]
        - signals["pi_total"]
        - signals["sigma_total"],
    )
    save(
        "polarization",
        "channel reference dc amplitude real imag even_amplitude even_real even_imag odd_amplitude odd_real odd_imag",
        rows,
    )


def delay_scan(e, mean, signed, target, kernels, gap):
    k, q, h = kernels
    den = contract(k, dephase(e, mean))
    diff = e[:, None] - e
    rows = []
    for t in np.arange(80.0, 401.0, 2.0):
        phase = np.exp(-1j * diff * t / HBAR)
        base = contract(k, mean * phase) / den
        full = contract(k, signed * phase) / den
        even = contract(q, signed * phase) / den
        odd = contract(h, signed * phase) / den
        check("nonnegative cycle intensities", min(0.0, base - abs(full)))
        rows.append((t, base, full, even, odd))
    save("delay", "delay_fs mean plain even odd", rows)
    # Fit both quadratures of the complete time trace, with a free dc offset.
    data = np.asarray(rows)

    # A second extraction does not use the known level spacing as input.
    def residual(freq):
        phase = 2 * np.pi * freq * data[:, 0]
        fit = np.column_stack((np.ones(len(phase)), np.sin(phase), np.cos(phase)))
        signals = data[:, 2:]
        return np.linalg.norm(fit @ np.linalg.lstsq(fit, signals, rcond=None)[0] - signals)

    scan = np.arange(0.001, 0.1, 0.0001)
    f = min(scan, key=residual)
    result = minimize_scalar(
        residual, bounds=(f - 0.00015, f + 0.00015), method="bounded", options={"xatol": 1e-14}
    )
    if not result.success:
        raise RuntimeError(result.message)
    check("free-frequency fit in eV", 2 * np.pi * HBAR * result.x - gap, 1e-8)
    phase = gap * data[:, 0] / HBAR
    design = np.column_stack([np.ones(len(phase)), np.cos(phase), -np.sin(phase)])
    for j, matrix in enumerate(kernels):
        z = harmonic(matrix, signed, target) / den
        fit = np.linalg.lstsq(design, data[:, 2 + j], rcond=None)[0]
        check("delay fit vs gap coefficient", fit[1] + 1j * fit[2] - z, 1e-8)
    rows = []
    for jitter in (0, 10, 25, 50, 100):
        factor = np.exp(-0.5 * (gap * jitter / (HBAR * FWHM)) ** 2)
        rows.append(
            (
                jitter,
                factor,
                *[factor * abs(harmonic(matrix, signed, target)) / den for matrix in kernels],
            )
        )
    save("timing", "extra_FWHM_fs attenuation amplitude even_amplitude odd_amplitude", rows)


def sensitivity(ion, use, center, mean, signed, target, kernels):
    e = ion.e[use]
    rows = []
    for gamma in (0.12, GAMMA, 0.48):
        for sigma in (0.01, 0.02, BANDWIDTH, 0.04, 0.08, 0.16):
            k, q, h = response(ion, use, center, X, [Y], gamma=gamma, sigma=sigma)
            den = contract(k, dephase(e, mean))
            snapshot = band_kernel(ion, use, center, X, [Y], gamma=gamma, sigma=sigma, finite=False)
            frozen = harmonic(snapshot, signed, target)
            z = harmonic(k, signed, target)
            rows.append(
                (
                    gamma,
                    sigma,
                    FWHM * np.hypot(DETECTOR, sigma),
                    FWHM * HBAR / (2 * sigma),
                    den,
                    abs(z) / den,
                    abs(harmonic(q, signed, target)) / den,
                    abs(harmonic(h, signed, target)) / den,
                    abs(frozen) / contract(snapshot, dephase(e, mean)),
                    abs(frozen / z - 1),
                    np.degrees(np.angle(frozen / z)),
                )
            )
    save(
        "widths",
        "gamma sigma combined_FWHM TL_FWHM_fs reference amplitude even_amplitude odd_amplitude snapshot_amplitude complex_relative_error phase_bias_deg",
        rows,
    )
    # Perturb just one experimental setting at a time. All states, including
    # those outside the nominal dd multiplet, remain in the preparation.
    rows = []
    for width, detuning, detector in [
        (0.025, 0.0, DETECTOR),
        (0.05, 0.0, DETECTOR),
        (0.10, 0.0, DETECTOR),
        (0.05, 0.10, DETECTOR),
        (0.05, -0.10, DETECTOR),
        (0.05, 0.0, 0.06),
        (0.05, 0.0, 0.01),
    ]:
        _, avg, signal = preparation(ion, center, width)
        active = ion.active(avg)
        ids = np.ix_(active, active)
        en = ion.e[active]
        sel = pair(en, *[e[m][0] for m in (target.any(axis=1), target.any(axis=0))])
        settings = response(ion, active, center, X, [Y], detector=detector, detuning=detuning)
        den = contract(settings[0], dephase(en, avg[ids]))
        rows.append(
            (
                width,
                detuning,
                detector,
                den,
                *[abs(harmonic(mat, signal[ids], sel)) / den for mat in settings],
            )
        )
    save(
        "settings",
        "pump_sigma probe_detuning detector_sigma reference amplitude even_amplitude odd_amplitude",
        rows,
    )
    refined = response(ion, use, center, X, [Y], step=0.001)
    for a, b in zip(kernels, refined):
        check("half detector step", a - b)


def practical(ion, use, center, mean, signed, target, kernels, unit, gains):
    """Instrumental and dephasing controls on the conditional Raman branch."""
    e = ion.e[use]
    k, q, h = kernels
    stationary = dephase(e, mean)
    den = contract(k, stationary)
    z = harmonic(k, signed, target)
    rows = []
    for b in (0.25, 0.5, 1.0, 1.25, 1.5, 2.0, 3.0):
        values = []
        even = 0j
        for split in (False, True):
            kp, km = [
                band_kernel(ion, use, center, X, [Y], chirp=sign * b, split=split)
                for sign in (1, -1)
            ]
            if not split:
                even = harmonic(k - (kp + km) / 2, signed, target)
            diff = (kp - km) / 2
            check("equal power chirp cancellation", dephase(e, diff))
            a = harmonic(diff, signed, target)
            values.extend((abs(a) / den, np.degrees(np.angle(a / z))))
        matrix = np.array([[even.real, -even.imag], [a.real, -a.imag]])
        rows.append(
            (
                b,
                FWHM * HBAR * np.hypot(1, b) / (2 * BANDWIDTH),
                *values,
                abs(even) / den,
                np.degrees(np.angle(a / even)),
                np.linalg.cond(matrix),
            )
        )
    save(
        "chirp",
        "chirp FWHM_fs unsplit phase_unsplit_deg split phase_split_deg even_amplitude relative_angle_deg condition",
        rows,
    )
    # A simple loss of coherence BEFORE a free probe, not an open-system
    # calculation of decay during the pump and core-hole propagation.
    rows = []
    fixed = dephase(e, signed)
    for eta in (0.0, 0.1, 0.25, 0.5, 1.0):
        state = fixed + eta * (signed - fixed)
        for matrix in (q, h):
            check("incoherent limit", contract(matrix, fixed))
            check(
                "interlevel attenuation",
                harmonic(matrix, state, target) - eta * harmonic(matrix, signed, target),
            )
        rows.append(
            (
                eta,
                *[abs(harmonic(mat, state, target)) / den for mat in kernels],
                *[contract(mat, fixed) / den for mat in kernels],
            )
        )
    save("dephasing", "retained amplitude even_amplitude odd_amplitude dc even_dc odd_dc", rows)
    # Opposite chirps with a known residual mismatch. Loss is recalibrated
    # to each carrier. Include a single-channel stationary control as well
    # as the full signed preparation; these are different null tests.
    rows = []
    for delta, relative in [
        (0.0, 0.0),
        (0.001, 0.0),
        (0.005, 0.0),
        (0.01, 0.0),
        (0.0, 0.01),
        (0.0, 0.05),
    ]:
        values = []
        for split in (False, True):
            kp, km = [
                band_kernel(
                    ion,
                    use,
                    center,
                    X,
                    [Y],
                    sigma=BANDWIDTH * (1 + b * relative / 2),
                    detuning=b * delta / 2,
                    chirp=b,
                    split=split,
                )
                for b in (1, -1)
            ]
            diff = (kp - km) / 2 if split else k - (kp + km) / 2
            values.extend(
                (
                    contract(diff, stationary) / den,
                    contract(diff, fixed) / den,
                    abs(harmonic(diff, signed, target)) / den,
                )
            )
        rows.append((delta, relative, *values))
    save(
        "mismatch",
        "carrier_delta relative_width_delta even_mean even_signed even_amplitude odd_mean odd_signed odd_amplitude",
        rows,
    )
    # No dc estimate or second delay. Test a phase and partial dephasing
    # not used in calibrating the detector. Keep all excited-state gaps.
    quadratures = 2 * np.column_stack((gains.real, -gains.imag))
    angle = np.degrees(np.angle(gains[1] / gains[0]))
    rows = []
    gap = e[target.any(axis=0)][0] - e[target.any(axis=1)][0]
    for fraction, shift in [(1.0, 0.0), (0.37, 1.17)]:
        for delay in (80.0, 120.0, 160.0, 200.0):
            evolved = fixed + fraction * (signed - fixed) * np.exp(
                -1j * np.subtract.outer(e, e) * (delay / HBAR + shift / gap)
            )
            readout = [contract(matrix, evolved) for matrix in (q, h)]
            coordinates = np.linalg.solve(quadratures, readout)
            error = abs(complex(*coordinates) - np.sum(unit * evolved[target]))
            check("two-quadrature inversion", error, 1e-8)
            rows.append(
                (delay, fraction, shift, angle, np.linalg.cond(quadratures), *coordinates, error)
            )
    save(
        "quadratures",
        "delay_fs retained phase_shift_rad relative_angle_deg condition real imag complex_error",
        rows,
    )


def experiment(ion):
    # Use the first two excited triplets, not a fit to a transient peak.
    triplets = [g for g in ion.groups[1:] if len(g) == 3]
    a, b = (ion.e[g[0]] for g in triplets[:2])
    center = (a + b) / 2
    results = []
    for label in ("cubic", "ionic", "no_soc", "half_soc", "strong_soc", "weak", "exchange"):
        model = ion if label == "cubic" else Ion(label)
        field = label in ("weak", "exchange")
        # Only the ionic control has a new reference and gain window.
        midpoint = center
        if label == "ionic":
            exc = [g for g in model.groups[1:] if len(g) == 3]
            midpoint = np.mean([model.e[g[0]] for g in exc[:2]])
        raw, avg, signed = preparation(model, midpoint, field=field)
        active = model.active(avg)
        ids = np.ix_(active, active)
        e = model.e[active]
        raw, avg, signed = raw[ids], avg[ids], signed[ids]
        for state in [avg + signed, avg - signed]:
            check("positive cycle ensemble", min(0.0, np.linalg.eigvalsh(state)[0]))
        leakage = xas_tensor(model, active, signed) / xas_tensor(model, active, avg)
        if not field:
            check(f"{label} XAS null, all polarizations", leakage, 1e-9)
        if label == "cubic":
            check("pump step halving", preparation(ion, center, step=0.0025)[2][ids] - signed)
            target = pair(e, a, b)
            kernels, unit, gains = block_test(ion, active, center, raw, avg, signed, target)
            for chirp in (0.0, 1.0, -1.0):
                time_check(ion, active, center, chirp)
            polarization(ion, active, center, avg, signed, target, kernels)
            delay_scan(e, avg, signed, target, kernels, b - a)
            practical(ion, active, center, avg, signed, target, kernels, unit, gains)
            sensitivity(ion, active, center, avg, signed, target, kernels)
        else:
            kernels = response(model, active, midpoint, X, [Y])
        k, q, h = kernels
        den = contract(k, dephase(e, avg))
        dc = contract(k, dephase(e, signed)) / den
        for rank, (low, high, gap, amplitude) in enumerate(beats(e, signed, k)[:3], 1):
            mask = pair(e, low, high)
            results.append(
                (
                    label,
                    rank,
                    midpoint,
                    low,
                    high,
                    gap,
                    2 * np.pi * HBAR / gap,
                    den,
                    dc,
                    abs(amplitude) / den,
                    abs(harmonic(q, signed, mask)) / den,
                    abs(harmonic(h, signed, mask)) / den,
                    leakage,
                )
            )
    save(
        "controls",
        "model rank center low high gap period_fs reference dc amplitude even_amplitude odd_amplitude XAS_tensor_ratio",
        results,
    )


def main():
    ion = Ion()
    calibration(ion)
    original(ion)
    sum_rules(ion)
    pulse_controls(ion)
    experiment(ion)
    # Group repeated checks such as the positivity check at every delay.
    grouped = {}
    for name, error, limit in CHECKS:
        errors = grouped.setdefault((name.strip(), limit), [])
        errors.append(error)
    save(
        "checks",
        "check n max_error limit",
        [(name, len(err), max(err), limit) for (name, limit), err in grouped.items()],
    )
    print(f"{len(grouped)} groups of checks passed. Tables: {OUT}")


if __name__ == "__main__":
    main()
