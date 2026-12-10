#!/usr/bin/env python3
"""Independent Lanczos reference for the dynamical structure factor of a
Heisenberg ring.

Usage:
    python3 -B ref_dynamics.py [--l L] [--m M] [--eta ETA] [--check]

Model: ``H = sum_<ij> S_i . S_j`` on a ring of ``L`` spin-1/2 sites with
the exchange ``J = 1``, in the sector of total ``S^z = 0``. The operator
is ``a = sqrt(3 / L) sum_j (-1)^j S^z_j``, so that ``<a^2>`` is the static
structure factor ``S(pi)`` in the convention of ``spin_structure_factor``,
``(1 / N) sum_ij e^{i q (r_i - r_j)} <S_i . S_j>``: the ground state is a
singlet and the three spin components contribute alike.

Method: the states of the sector are enumerated directly, the
Hamiltonian acts through index arrays, the Lanczos method runs with full
reorthogonalization (twice) on the ground state until its lowest Ritz
pair converges and then, with ``M`` vectors, on ``a |0>``; the spectral
function is the sum of the Ritz lines broadened with a Lorentzian. With
``--check`` the Lanczos run is compared with a dense diagonalization
built by another way on a small ring. Nothing is taken from RustED.
"""

import argparse
import itertools
import sys
import time

import numpy as np


def sector(l):
    """The states of the sector, as sorted integers: ``l / 2`` bits set."""
    half = l // 2
    states = np.fromiter(
        (sum(1 << p for p in picked) for picked in itertools.combinations(range(l), half)),
        dtype=np.int64,
    )
    return np.sort(states)


def sparse(states, l):
    """The Hamiltonian on the states: its diagonal, and the rows, the
    columns and the amplitude of its off-diagonal entries."""
    count = states.size
    diagonal = np.zeros(count)
    rows = []
    columns = []
    for i in range(l):
        j = (i + 1) % l
        up_i = (states >> i) & 1
        up_j = (states >> j) & 1
        same = up_i == up_j
        diagonal += np.where(same, 0.25, -0.25)
        flipped = states[~same] ^ ((1 << i) | (1 << j))
        rows.append(np.nonzero(~same)[0])
        columns.append(np.searchsorted(states, flipped))
    return diagonal, np.concatenate(rows), np.concatenate(columns)


def product(sparse_h, x):
    """``H x`` through the index arrays."""
    diagonal, rows, columns = sparse_h
    return diagonal * x + 0.5 * np.bincount(rows, weights=x[columns], minlength=x.size)


def tridiagonal(alphas, betas):
    """The Jacobi matrix of the Lanczos coefficients."""
    matrix = np.diag(alphas)
    matrix += np.diag(betas, 1) + np.diag(betas, -1)
    return matrix


def lanczos(sparse_h, start, steps, residual=0.0, report=None):
    """The Lanczos method with full reorthogonalization from ``start``:
    the coefficients, the basis and the lowest Ritz pair met. It stops at
    ``steps`` vectors, on a breakdown, or once the residual of the lowest
    Ritz pair is below ``residual`` (every ten steps when it is asked)."""
    count = start.size
    basis = np.empty((steps, count))
    vector = start / np.linalg.norm(start)
    previous = np.zeros(count)
    alphas = []
    betas = []
    beta = 0.0
    lowest = None
    for k in range(steps):
        basis[k] = vector
        image = product(sparse_h, vector)
        alpha = vector @ image
        alphas.append(alpha)
        image -= alpha * vector + beta * previous
        for _ in range(2):
            image -= basis[: k + 1].T @ (basis[: k + 1] @ image)
        beta = np.linalg.norm(image)
        if beta < 1e-12:
            break
        betas.append(beta)
        if residual > 0.0 and (k + 1) % 10 == 0:
            ritz, vectors = np.linalg.eigh(tridiagonal(alphas, betas[:-1]))
            lowest = (ritz[0], beta * abs(vectors[-1, 0]))
            if report is not None:
                report(k + 1, lowest)
            if lowest[1] < residual:
                break
        previous = vector
        vector = image / beta
    alphas = np.array(alphas)
    betas = np.array(betas[: alphas.size - 1])
    return alphas, betas, basis[: alphas.size]


def spectral(alphas, betas, weight, omegas, eta, origin):
    """The spectral function of the Krylov space: the Ritz lines, the Ritz
    values above the ``origin`` (the ground energy: the Ritz values are
    eigenvalues of the Hamiltonian, the lines sit at the transitions), of
    total weight ``weight``, broadened with a Lorentzian of half width
    ``eta``."""
    ritz, vectors = np.linalg.eigh(tridiagonal(alphas, betas))
    masses = weight * vectors[0, :] ** 2
    transitions = ritz - origin
    lines = masses[:, None] * (eta / np.pi) / (
        (omegas[None, :] - transitions[:, None]) ** 2 + eta * eta
    )
    return transitions, masses, lines.sum(axis=0)


def applied(vector, states, l):
    """``a x`` with ``a = sqrt(3 / L) sum_j (-1)^j S^z_j``, a diagonal
    operator in the basis of the sector: every state is multiplied by its
    own moment."""
    signs = (-1.0) ** np.arange(l)
    moments = np.array([(states >> j) & 1 for j in range(l)], dtype=float).T - 0.5
    return np.sqrt(3.0 / l) * ((signs * moments).sum(axis=1) * vector)


def dense_reference(l, states, sparse_h, eta):
    """The dense Hamiltonian built state by state, by another way than the
    index arrays, with the dense ground state and its structure factor."""
    count = states.size
    matrix = np.zeros((count, count))
    where = {int(s): n for n, s in enumerate(states)}
    for n, s in enumerate(states):
        s = int(s)
        for i in range(l):
            j = (i + 1) % l
            up_i = (s >> i) & 1
            up_j = (s >> j) & 1
            if up_i == up_j:
                matrix[n, n] += 0.25
            else:
                matrix[n, n] -= 0.25
                matrix[where[s ^ ((1 << i) | (1 << j))], n] += 0.5
    # the sparse path must be the same operator
    dense_of_sparse = np.zeros((count, count))
    diagonal, rows, columns = sparse_h
    dense_of_sparse[rows, columns] = 0.5
    np.fill_diagonal(dense_of_sparse, diagonal)
    assert np.allclose(dense_of_sparse, matrix, atol=1e-14)
    energies, vectors = np.linalg.eigh(matrix)
    ground = vectors[:, 0]
    image = applied(ground, states, l)
    # the dense spectral function on the grid of the test
    omegas = np.arange(0.0, 4.0 + 1e-9, 0.02)
    amplitudes = (vectors.T @ image) ** 2
    spectrum = (amplitudes[:, None] * (eta / np.pi) / (
        (omegas[None, :] - (energies - energies[0])[:, None]) ** 2 + eta * eta
    )).sum(axis=0)
    return energies[0], image @ image, spectrum


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--l", type=int, default=22, help="sites of the ring")
    parser.add_argument("--m", type=int, default=300, help="Krylov dimension of a|0>")
    parser.add_argument("--eta", type=float, default=0.1, help="half width of the Lorentzian")
    parser.add_argument("--check", action="store_true", help="compare with a dense diagonalization")
    args = parser.parse_args()
    l, m, eta = args.l, args.m, args.eta

    began = time.time()
    states = sector(l)
    sparse_h = sparse(states, l)
    print(f"sector {states.size} states, {sparse_h[1].size} off-diagonal entries, "
          f"{time.time() - began:.1f} s", flush=True)

    if args.check:
        dense_energy, dense_weight, dense_spectrum = dense_reference(l, states, sparse_h, eta)
        print(f"dense reference: E0 {dense_energy:.15f}, S(pi) {dense_weight:.15f}", flush=True)

    # the ground state
    generator = np.random.default_rng(20261209)
    start = generator.standard_normal(states.size)

    def report(steps, lowest):
        print(f"  ground state, {steps} vectors: Ritz value {lowest[0]:.15f}, "
              f"residual {lowest[1]:.3e}", flush=True)

    alphas, betas, basis = lanczos(sparse_h, start, m, 1e-11, report)
    ritz, vectors = np.linalg.eigh(tridiagonal(alphas, betas))
    ground = vectors[:, 0] @ basis
    ground /= np.linalg.norm(ground)
    energy = ground @ product(sparse_h, ground)
    residual = np.linalg.norm(product(sparse_h, ground) - energy * ground)
    print(f"ground state: E0 {energy:.15f}, residual {residual:.3e}, "
          f"{alphas.size} vectors, {time.time() - began:.1f} s", flush=True)
    del basis, start

    # a|0>, a = sqrt(3 / L) sum_j (-1)^j S^z_j
    image = applied(ground, states, l)
    weight = image @ image
    print(f"S(pi) = <a^2> = {weight:.15f}", flush=True)

    alphas, betas, basis = lanczos(sparse_h, image, m)
    del basis
    transitions, masses, _ = spectral(alphas, betas, weight, np.array([0.0]), eta, energy)
    # the lowest line that carries weight: a Ritz value at the ground
    # energy itself is the rounding of the Krylov space, of no weight
    lowest = transitions[masses > 1e-12 * weight][0]
    print(f"spectrum: {alphas.size} vectors, lowest transition {lowest:.6f}, "
          f"sum of the Ritz weights {masses.sum():.15f}, {time.time() - began:.1f} s",
          flush=True)
    if args.check:
        assert abs(energy - dense_energy) < 1e-11, (energy, dense_energy)
        assert abs(weight - dense_weight) < 1e-10, (weight, dense_weight)

    # the integral of the broadened spectrum over a wide symmetric grid,
    # the tails of the lines running on both sides of zero
    wide = np.arange(-8.0, 12.0 + 1e-9, 0.02)
    _, _, spectrum = spectral(alphas, betas, weight, wide, eta, energy)
    integral = spectrum.sum() * (wide[1] - wide[0])
    print(f"integral of the broadened spectrum from -8 to 12: {integral:.12f} "
          f"against S(pi) {weight:.12f}", flush=True)

    # the spectrum on the grid of the Rust test, and what the test takes of it
    omegas = np.arange(0.0, 4.0 + 1e-9, 0.02)
    _, _, spectrum = spectral(alphas, betas, weight, omegas, eta, energy)
    peak = spectrum.max()
    print(f"grid: {omegas.size} points from 0 to 4, eta {eta}, maximum {peak:.15f}",
          flush=True)
    if args.check:
        missed = np.abs(spectrum - dense_spectrum).max()
        print(f"the Lanczos spectrum against the dense one: largest missed {missed:.3e}",
              flush=True)
        assert missed < 1e-8 * max(peak, 1e-300), missed
    print("table for the test (omega, spectrum) every tenth point:")
    for n in range(0, omegas.size, 10):
        print(f"    [{omegas[n]:.1e}, {spectrum[n]:.16e}],")
    print(f"done in {time.time() - began:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
