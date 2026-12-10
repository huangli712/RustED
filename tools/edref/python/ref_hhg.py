#!/usr/bin/env python
"""Reference for the high-harmonic generation (step 23).

The Hubbard chain without the interaction, in its closed-shell ground
state, under the Peierls pulse of Murakami, PRB 103, 035110 (2021):
``E(t) = E0 exp[-u^2 / (2 s^2)] [cos(w u) - (u / (w s^2)) sin(w u)]``,
``u = t - t0``, ``A(t) = -(E0 / w) sin(w u) exp[-u^2 / (2 s^2)]`` and
``E = -dA/dt``. A bond ``(i, j)`` of the displacement ``d`` along the
axis carries the Peierls phase ``A(t) d`` on top of the hopping
``t (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)``, the current
being ``dH / dA``.

numpy and scipy only, and nothing of RustED: the orbitals are evolved
by a Runge-Kutta scheme of the fourth order under the single-particle
Hamiltonian, the Hamiltonian of a step being taken at the midpoint of
the step as in RustED. The Fock space of the chain is built apart with
the Jordan-Wigner signs, the mode ``2 i + s``, to check the picture of
the independent particles against.

Usage::

    python ref_hhg.py --case check
    python ref_hhg.py --case chain4
    python ref_hhg.py --case dimer

``check`` verifies the current against the derivative of the hopping,
the field against the derivative of the vector potential, the
Runge-Kutta stepping against the exponentials of the steps and the
independent particles against the Fock space, on the dimer and on the
open chain of 4 sites. ``chain4`` prints the current of the open chain
of 4 sites every 25th step; ``dimer`` prints the harmonic intensities
of the dimer, both in the shortest form that round trips.
"""

import argparse

import numpy as np
import scipy.linalg as sla

CHAIN4 = {
    "sites": 4,
    "t": 1.0,
    "e0": 0.8,
    "omega": 1.5,
    "t0": 5.0,
    "sigma": 1.5,
    "dt": 0.025,
    "nt": 400,
    "stride": 25,
}
# the record of the dimer outlasts the pulse by six windows: the dimer
# keeps oscillating after the pulse, and a record cut while the window is
# still open spreads that oscillation over every frequency
DIMER = {
    "sites": 2,
    "t": 1.0,
    "e0": 0.2,
    "omega": 2.5,
    "t0": 20.0,
    "sigma": 8.0,
    "dt": 0.02,
    "nt": 2200,
    "window": 4.0,
}


def vector_potential(case, t):
    """``A(t)`` of the pulse."""
    u = t - case["t0"]
    envelope = np.exp(-u * u / (2.0 * case["sigma"] ** 2))
    return -(case["e0"] / case["omega"]) * np.sin(case["omega"] * u) * envelope


def field(case, t):
    """``E(t) = -dA/dt``."""
    u = t - case["t0"]
    envelope = np.exp(-u * u / (2.0 * case["sigma"] ** 2))
    bracket = np.cos(case["omega"] * u)
    bracket -= u / (case["omega"] * case["sigma"] ** 2) * np.sin(case["omega"] * u)
    return case["e0"] * envelope * bracket


def bonds(sites):
    """The bonds ``(i, i + 1, +1)`` of the open chain along the axis."""
    return [(i, i + 1, 1.0) for i in range(sites - 1)]


def phases(case, a, d, order):
    """The amplitudes of ``c^dag_i c_j`` and of ``c^dag_j c_i`` on a bond
    of the displacement ``d`` at ``A = a``: ``order`` ``0`` the hopping,
    ``1`` its first derivative, the current."""
    forward = case["t"] * np.exp(1j * a * d)
    backward = forward.conjugate()
    if order == 1:
        forward, backward = 1j * d * forward, -1j * d * backward
    return forward, backward


def hopping(case, a, order=0):
    """The single-particle Hamiltonian at ``A = a``; ``order`` ``1`` its
    first derivative, the current."""
    out = np.zeros((case["sites"], case["sites"]), dtype=complex)
    for one, other, d in bonds(case["sites"]):
        forward, backward = phases(case, a, d, order)
        out[one, other] += forward
        out[other, one] += backward
    return out


def ladders(modes):
    """The annihilation operators of ``modes`` Jordan-Wigner fermions on
    the whole Fock space, the sign that of the modes below."""
    dim = 1 << modes
    out = []
    for j in range(modes):
        c = np.zeros((dim, dim))
        for s in range(dim):
            if (s >> j) & 1:
                sign = -1.0 if bin(s & ((1 << j) - 1)).count("1") % 2 else 1.0
                c[s ^ (1 << j), s] = sign
        out.append(c)
    return out


def sector(case):
    """The Fock states of the closed shell: ``sites`` electrons, as many
    up as down, the modes ``2 i + s``."""
    sites = case["sites"]
    ups = sum(1 << (2 * i) for i in range(sites))
    return [
        s
        for s in range(1 << (2 * sites))
        if bin(s).count("1") == sites and bin(s & ups).count("1") * 2 == sites
    ]


def bond_operators(case):
    """On the Fock sector, for every bond and spin, the displacement of
    the bond and the restricted ``c^dag_i c_j``, the mode ``2 i + s``."""
    c = ladders(2 * case["sites"])
    states = sector(case)
    out = []
    for one, other, d in bonds(case["sites"]):
        for spin in range(2):
            i, j = 2 * one + spin, 2 * other + spin
            hop = (c[i].conj().T @ c[j])[np.ix_(states, states)]
            out.append((d, hop))
    return out


def sector_hamiltonian(operators, case, a, order=0):
    """The Hamiltonian (``order`` ``0``), or the current (``order``
    ``1``), of the sector at ``A = a``."""
    out = np.zeros((len(operators[0][1]),) * 2, dtype=complex)
    for d, hop in operators:
        forward, backward = phases(case, a, d, order)
        out = out + forward * hop + backward * hop.conj().T
    return out


def exponential(h, dt):
    """``exp(-i h dt)`` through the eigendecomposition of the Hermitian
    ``h``."""
    energy, vectors = sla.eigh(h)
    return (vectors * np.exp(-1j * energy * dt)) @ vectors.conj().T


def fock_current(case, operators):
    """``<J(t_k)>`` of the closed-shell ground state on the Fock sector,
    ``t_k = k dt``: every step an exact exponential of the Hamiltonian
    taken at the midpoint of the step, the current operator that of the
    instant of the record."""
    energy, vectors = sla.eigh(sector_hamiltonian(operators, case, 0.0).real)
    psi = vectors[:, 0]
    out = []
    for k in range(case["nt"] + 1):
        t = k * case["dt"]
        current = sector_hamiltonian(operators, case, vector_potential(case, t), 1)
        out.append(np.vdot(psi, current @ psi).real)
        if k < case["nt"]:
            mid = vector_potential(case, (k + 0.5) * case["dt"])
            psi = exponential(sector_hamiltonian(operators, case, mid), case["dt"]) @ psi
    return np.array(out)


def rk4(h, phi, dt, sub):
    """``phi`` after ``dt`` under ``d phi / dt = -i h phi`` by ``sub``
    steps of the Runge-Kutta scheme of the fourth order."""
    step = dt / sub
    rhs = lambda p: -1j * (h @ p)
    for _ in range(sub):
        k1 = rhs(phi)
        k2 = rhs(phi + 0.5 * step * k1)
        k3 = rhs(phi + 0.5 * step * k2)
        k4 = rhs(phi + step * k3)
        phi = phi + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return phi


def orbital_current(case, sub=16, exact=False):
    """``<J(t_k)>`` from the independent particles: the ``sites // 2``
    lowest orbitals of the Hamiltonian without the vector potential,
    each with two spins, propagated inside every step by the Runge-Kutta
    scheme or, with ``exact``, by the exponential of the step."""
    energy, vectors = np.linalg.eigh(hopping(case, 0.0).real)
    orbitals = vectors[:, : case["sites"] // 2]
    out = []
    for k in range(case["nt"] + 1):
        t = k * case["dt"]
        current = hopping(case, vector_potential(case, t), 1)
        value = 2.0 * np.einsum("ai,ab,bi->", orbitals.conj(), current, orbitals)
        out.append(value.real)
        if k < case["nt"]:
            h = hopping(case, vector_potential(case, (k + 0.5) * case["dt"]))
            if exact:
                orbitals = exponential(h, case["dt"]) @ orbitals
            else:
                orbitals = rk4(h, orbitals, case["dt"], sub)
    return np.array(out)


def spectrum(case, current, omegas):
    """``I(omega) = omega^2 |sum_k (J_k - J_bar) w(t_k) exp(i omega t_k)
    dt|^2`` with the window ``w(t) = exp[-(t - t0)^2 / (2 window^2)]``."""
    times = np.arange(current.size) * case["dt"]
    window = np.exp(-((times - case["t0"]) ** 2) / (2.0 * case["window"] ** 2))
    drift = (current - current.mean()) * window * case["dt"]
    out = []
    for omega in omegas:
        amplitude = np.sum(drift * np.exp(1j * omega * times))
        out.append(omega * omega * abs(amplitude) ** 2)
    return np.array(out)


def literal(value):
    """The shortest form of ``value`` that round trips."""
    text = repr(float(value))
    return text if "." in text or "e" in text else text + ".0"


def case_check():
    """The machinery against its own definitions."""
    for name in ("CHAIN4", "DIMER"):
        case = globals()[name]
        operators = bond_operators(case)
        # the current is the derivative of the hopping with respect to
        # the vector potential, the field minus the derivative of A
        worst = 0.0
        for a in np.linspace(-0.3, 0.3, 13):
            h = 1e-6
            derivative = (hopping(case, a + h) - hopping(case, a - h)) / (2.0 * h)
            whole = (
                sector_hamiltonian(operators, case, a + h)
                - sector_hamiltonian(operators, case, a - h)
            ) / (2.0 * h)
            worst = max(
                worst,
                np.abs(derivative - hopping(case, a, 1)).max(),
                np.abs(whole - sector_hamiltonian(operators, case, a, 1)).max(),
            )
        print(f"{name}: the current against the derivative of the hopping, {worst:.3e}")
        assert worst < 1e-9, worst
        worst = 0.0
        for t in np.linspace(0.0, 2.0 * case["t0"], 41):
            h = 1e-5
            plus = vector_potential(case, t + h)
            minus = vector_potential(case, t - h)
            derivative = (plus - minus) / (2.0 * h)
            worst = max(worst, abs(-derivative - field(case, t)) / case["e0"])
        print(f"{name}: the field against minus the derivative of A, {worst:.3e}")
        assert worst < 1e-9, worst
        # the ground state of the sector is the closed shell, alone
        single = np.linalg.eigvalsh(hopping(case, 0.0).real)
        filled = case["sites"] // 2
        fock = sla.eigvalsh(sector_hamiltonian(operators, case, 0.0).real)
        closed = 2.0 * single[:filled].sum()
        print(
            f"{name}: the Fock ground energy {fock[0]:.9f} against the closed shell "
            f"{closed:.9f}, the gap {fock[1] - fock[0]:.6f}, above the closed shell "
            f"{single[filled] - single[filled - 1]:.6f}"
        )
        assert abs(fock[0] - closed) < 1e-12
        assert fock[1] - fock[0] > 0.5
        # the stepping and the picture of the independent particles
        fock_values = fock_current(case, operators)
        for sub in (4, 8, 16):
            gap = np.abs(orbital_current(case, sub=sub) - fock_values).max()
            print(f"{name}: Runge-Kutta with {sub} steps against the Fock space, {gap:.3e}")
        gap = np.abs(orbital_current(case, exact=True) - fock_values).max()
        largest = np.abs(fock_values).max()
        print(
            f"{name}: the exponentials against the Fock space, {gap:.3e}, "
            f"the largest |J| {largest:.6f}, the last |J| {abs(fock_values[-1]):.3e}"
        )
        assert np.abs(orbital_current(case, sub=16) - fock_values).max() < 1e-8
        assert gap < 1e-11
    return 0


def case_chain4():
    """The current of the open chain of 4 sites, for the test of RustED."""
    case = CHAIN4
    current = orbital_current(case)
    picked = [current[k] for k in range(0, case["nt"] + 1, case["stride"])]
    print(f"== Open chain of 4 sites, U = 0, every {case['stride']}th step, {len(picked)} values")
    for value in picked:
        print(f"    {literal(value)},")
    print(f"largest {literal(np.abs(current).max())}")
    return 0


def case_dimer():
    """The harmonics of the dimer, for the test of RustED."""
    case = DIMER
    current = orbital_current(case)
    omegas = [n * case["omega"] for n in range(1, 6)] + [3.5 * case["omega"]]
    found = spectrum(case, current, omegas)
    print(f"== Dimer, U = 0, Omega = {case['omega']}, the first five harmonics and 3.5 Omega")
    for omega, value in zip(omegas, found):
        print(f"    ({literal(omega)}, {literal(value)}),")
    print(f"ratio {found[-1] / found[2]:.6e}")
    for omega, value in zip((8.5, 8.75, 9.0, 9.25), spectrum(case, current, (8.5, 8.75, 9.0, 9.25))):
        print(f"    ({literal(omega)}, {literal(value)}),")
    mirror = spectrum(case, current, [-case["omega"], case["omega"]])
    print(f"the spectrum even in omega: {abs(mirror[0] - mirror[1]) / mirror[1]:.3e}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("check", "chain4", "dimer"), required=True)
    args = parser.parse_args()
    return {"check": case_check, "chain4": case_chain4, "dimer": case_dimer}[args.case]()


if __name__ == "__main__":
    raise SystemExit(main())
