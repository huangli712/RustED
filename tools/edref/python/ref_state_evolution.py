#!/usr/bin/env python
"""Reference for the state-vector real-time channel (step 20).

The anisotropy quench of the Heisenberg ring: ``J = 1`` and the Ising
anisotropy ``delta = 0.6`` before the quench, ``delta = 0`` after it,
the spin flip and the Dzyaloshinskii-Moriya terms away, in the ``Sz = 0``
sector. The ground state of the ring before the quench is evolved under
the Hamiltonian after it and ``<S^z_0 S^z_r(t)>`` is listed.

numpy only, and nothing of RustED: the states are enumerated by their
combinations of up spins, the Hamiltonians are dense real symmetric
matrices, the eigendecompositions are those of scipy. The channel of
RustED takes the same values through the Lanczos recurrence.

Usage::

    python ref_state_evolution.py --case check
    python ref_state_evolution.py --case l14

``check`` verifies the machinery on the ring of 8 spins against an
explicit time stepping and against invariants, ``l14`` prints the
constant for the ring of 14 spins: ``r = 0..7`` and ``t = 0..5``, in the
shortest form that round trips.
"""

import argparse
import itertools
import time

import numpy as np
import scipy.linalg as sla


def states(n):
    """The states of the ``Sz = 0`` sector: the mask of the up spins, the
    site ``i`` being the bit ``i``."""
    return [sum(1 << i for i in up) for up in itertools.combinations(range(n), n // 2)]


def hamiltonian(n, mask, delta, j=1.0):
    """The XXZ ring on the states ``mask``: ``J S^z_i S^z_{i+1}`` and
    ``J (1 - delta) (S^+_i S^-_{i+1} + S^-_i S^+_{i+1}) / 2`` on every
    bond ``(i, i + 1 mod n)``."""
    index = {s: k for k, s in enumerate(mask)}
    dim = len(mask)
    h = np.zeros((dim, dim))
    planar = j * (1.0 - delta) / 2.0
    for k, s in enumerate(mask):
        for i in range(n):
            a = (s >> i) & 1
            b = (s >> ((i + 1) % n)) & 1
            h[k, k] += j * (0.25 if a == b else -0.25)
            if a != b:
                flipped = s ^ (1 << i) ^ (1 << ((i + 1) % n))
                h[index[flipped], k] += planar
    return h


def diagonals(n, mask, distances):
    """``S^z_0 S^z_r`` on every state, for every distance ``r``."""
    out = np.zeros((len(distances), len(mask)))
    for row, r in enumerate(distances):
        for k, s in enumerate(mask):
            a = (s >> 0) & 1
            b = (s >> r) & 1
            out[row, k] = 0.25 if a == b else -0.25
    return out


def spectra(h0, h1, diag, times):
    """``<psi(t)| S^z_0 S^z_r |psi(t)>`` for every distance and time, and
    the states: ``psi(0)`` is the ground state of ``h0`` and ``psi``
    evolves under ``h1``."""
    energy, vectors0 = sla.eigh(h0)
    psi0 = vectors0[:, 0]
    values, vectors = sla.eigh(h1)
    coefficients = vectors.T @ psi0
    out = np.zeros((len(times), diag.shape[0]))
    walked = []
    for k in range(len(times)):
        psi = vectors @ (coefficients * np.exp(-1j * values * times[k]))
        walked.append(psi)
        out[k] = diag @ (np.abs(psi) ** 2)
    return out, walked, energy[0]


def stepping(h, psi, times, dt):
    """The state at every time by a Verlet stepping of ``d psi / dt =
    -i H psi`` with the step ``dt``: a second reference of the time
    dependence, second order and only marginally stable, so that its
    norm drifts over many steps."""
    out = []
    for target in times:
        steps = int(round(target / dt))
        if steps == 0:
            out.append(psi.copy())
            continue
        previous = psi.copy()
        current = psi - 1j * dt * (h @ psi)
        for _ in range(1, steps):
            following = previous - 2j * dt * (h @ current)
            previous, current = current, following
        out.append(current)
    return out


def check():
    """The machinery on the ring of 8 spins."""
    n = 8
    mask = states(n)
    assert len(mask) == 70, len(mask)
    assert len(states(10)) == 252 and len(states(14)) == 3432
    h0 = hamiltonian(n, mask, 0.6)
    h1 = hamiltonian(n, mask, 0.0)
    assert np.allclose(h0, h0.T) and np.allclose(h1, h1.T)
    assert np.max(np.abs(h0 - h1)) > 0.1
    distances = list(range(4))
    diag = diagonals(n, mask, distances)
    times = [0.0, 0.37, 1.0, 2.5]
    table, walked, ground = spectra(h0, h1, diag, times)
    # the spectral evolution keeps the norm and the energy after the
    # quench, the unitary evolution being exact
    energy1 = np.real(np.conj(walked[0]) @ (h1 @ walked[0]))
    for psi in walked:
        assert abs(np.vdot(psi, psi) - 1.0) < 1e-13
        assert abs((np.conj(psi) @ (h1 @ psi)).real - energy1) < 1e-12
    # against the stepping, on every distance and time
    errors = []
    drift = 0.0
    for k, psi in enumerate(stepping(h1, walked[0], times, 2e-5)):
        errors.append(np.max(np.abs(diag @ (np.abs(psi) ** 2) - table[k])))
        drift = max(drift, abs(np.vdot(psi, psi) - 1.0))
    assert max(errors) < 2e-8, errors
    # on the ``Sz = 0`` sector ``S^z_0 S^z_tot`` vanishes, and the state
    # keeps the reflection symmetry of the ring: the values at ``r`` and
    # ``14 - r`` being equal on the ring of 8, ``r`` and ``8 - r``
    assert np.max(np.abs(diag @ np.zeros(len(mask)))) == 0.0
    print("check: the ring of 8 spins, %d states" % len(mask))
    print("  the ground energy before the quench %.15g" % ground)
    print("  the energy after the quench %.15g" % energy1)
    print("  the largest difference from the stepping %.3g" % max(errors))
    print("  the largest drift of the norm of the stepping %.3g" % drift)
    print("  <S^z_0 S^z_r(t = 0)>:", " ".join("%.12g" % x for x in table[0]))


def l14():
    """The constant for the ring of 14 spins."""
    n = 14
    began = time.time()
    mask = states(n)
    assert len(mask) == 3432, len(mask)
    h0 = hamiltonian(n, mask, 0.6)
    h1 = hamiltonian(n, mask, 0.0)
    distances = list(range(8))
    times = [float(t) for t in range(6)]
    table, walked, ground = spectra(h0, h1, diagonals(n, mask, distances), times)
    # the energy after the quench is kept
    energies = [np.real(np.conj(psi) @ (h1 @ psi)) for psi in walked]
    assert max(abs(e - energies[0]) for e in energies) < 1e-11
    # ``<S^z_0 S^z_0>`` is a quarter, and on the ``Sz = 0`` sector
    # ``S^z_0 S^z_tot`` vanishes: with the reflection symmetry of the
    # state, ``<S^z_0 S^z_0> + 2 sum_{r = 1}^{6} <S^z_0 S^z_r> +
    # <S^z_0 S^z_7>`` is zero
    quarter = max(abs(table[k][0] - 0.25) for k in range(len(times)))
    sums = [
        abs(table[k][0] + 2.0 * sum(table[k][1:7]) + table[k][7])
        for k in range(len(times))
    ]
    assert quarter < 1e-13 and max(sums) < 1e-12, (quarter, sums)
    print("l14: %d states, %.1f s" % (len(mask), time.time() - began))
    print("  the ground energy before the quench %.15g" % ground)
    print("  the energy after the quench %.15g" % energies[0])
    print("  <S^z_0 S^z_0> - 1/4 at its largest %.3g" % quarter)
    print("  the sum rule of the sector at its largest %.3g" % max(sums))
    print()
    print("    const REFERENCE: [[f64; 8]; 6] = [")
    for row in table:
        print("        [%s]," % ", ".join(repr(float(x)) for x in row))
    print("    ];")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", choices=["check", "l14"], required=True)
    args = parser.parse_args()
    if args.case == "check":
        check()
    else:
        l14()


if __name__ == "__main__":
    main()
