#!/usr/bin/env python
"""Finite-temperature references for the RustED scale-up acceptance.

Independent of RustED (numpy and scipy only). Run with the project
environment, from the root of the repository::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_thermal.py

The output is kept as ``tests/fixtures/scale/ref_thermal.txt``. Two
questions the acceptance gates of the plan need answered from outside:

1. On the k = pi block of the L = 26 Heisenberg ring, how far is the
   lowest Ritz value of a plain (unrestarted, unreorthogonalized) Lanczos
   run from a random start above the ground state after 40 and 50 steps?
2. What do `energy(beta) = Tr[H exp(-beta H)] / Tr[exp(-beta H)]` and the
   entropy estimate of a finite-temperature Lanczos (FTLM) with random
   starts give for the FULL Sz = 0 sector at beta = 5 and 20? The gates
   of the plan are upper bounds on the four-sample mean, so the per-sample
   spread is printed as well.
"""

import time

import numpy as np

from ref_scale_e0 import heisenberg_orbit_matrix, heisenberg_states
from ref_scale_table import assemble


def lowest_ritz(alphas, betas):
    if len(alphas) == 1:
        return alphas[0]
    tridiag = np.diag(alphas) + np.diag(betas, 1) + np.diag(betas, -1)
    return np.linalg.eigvalsh(tridiag)[0]


def ritz_after_steps():
    start = time.time()
    length = 26
    reps, matvec = heisenberg_orbit_matrix(length, length // 2)
    rng = np.random.default_rng(2024)
    q = rng.normal(size=reps.size)
    q /= np.linalg.norm(q)
    previous = np.zeros(reps.size)
    beta = 0.0
    alphas, betas = [], []
    for step in range(1, 51):
        w = matvec(q)
        alpha = q @ w
        w = w - alpha * q - beta * previous
        beta = np.linalg.norm(w)
        alphas.append(alpha)
        if step in (30, 40, 50):
            ritz = lowest_ritz(alphas, np.array(betas))
            print(f"   lowest Ritz value after {step} steps: {ritz:.12f} (excess over the reference E0 {ritz - E0:+.2e})", flush=True)
        betas.append(beta)
        previous, q = q, w / beta
    print(f"[Ritz values] {time.time() - start:.1f} s", flush=True)


def full_sector_table():
    """Diagonal part and flip entries of the Heisenberg ring on the Sz=0 sector (CSR)."""
    length = 26
    states = heisenberg_states(length)
    n = states.size

    def diagonal(rows, cols, values, offset):
        diag = np.zeros(n)
        for i in range(length):
            j = (i + 1) % length
            same = ((states >> i) & 1) == ((states >> j) & 1)
            diag += np.where(same, 0.25, -0.25)
        if rows is not None:
            rows[offset : offset + n] = np.arange(n)
            cols[offset : offset + n] = np.arange(n)
            values[offset : offset + n] = diag
        return n

    def flip(i):
        j = (i + 1) % length
        mask = (1 << i) | (1 << j)

        def piece(rows, cols, values, offset):
            same = ((states >> i) & 1) == ((states >> j) & 1)
            target = states[~same] ^ mask
            found = np.searchsorted(states, target)
            count = found.size
            if rows is not None:
                if not (states[found] == target).all():
                    raise RuntimeError("a flip left the sector")
                rows[offset : offset + count] = found
                cols[offset : offset + count] = np.flatnonzero(~same)
                values[offset : offset + count] = 0.5
            return count

        return piece

    matrix = assemble(n, [diagonal] + [flip(i) for i in range(length)])
    return n, matrix


def ftlm(n, matvec, betas, starts, steps):
    rng = np.random.default_rng(99)
    energies = {beta: [] for beta in betas}
    entropies = {beta: [] for beta in betas}
    # the ratio estimator of RustED: sums of A = z <H - E0>... over the starts, then A / Z
    sum_z = {beta: 0.0 for beta in betas}
    sum_a = {beta: 0.0 for beta in betas}
    for sample in range(starts):
        q = rng.normal(size=n)
        q /= np.linalg.norm(q)
        previous = np.zeros(n)
        beta = 0.0
        alphas, betas_ = [], []
        for _ in range(steps):
            w = matvec(q)
            alpha = q @ w
            w = w - alpha * q - beta * previous
            beta = np.linalg.norm(w)
            alphas.append(alpha)
            betas_.append(beta)
            previous, q = q, w / beta
        tridiag = np.diag(alphas) + np.diag(betas_[:-1], 1) + np.diag(betas_[:-1], -1)
        theta, vectors = np.linalg.eigh(tridiag)
        weights = vectors[0] ** 2
        shift = theta[0]
        gap = theta - shift
        for beta in betas:
            boltzmann = weights * np.exp(-beta * gap)
            z = boltzmann.sum()
            mean = (gap * boltzmann).sum() / z
            energies[beta].append(shift + mean)
            # S = ln Z + beta <H>  with the same shifted partition sum
            ln_z = np.log(z)  # up to exp(-beta shift), which cancels in S
            entropies[beta].append(ln_z + beta * mean)
            # RustED's `a` carries the shift: a = shift * z + sum((theta - shift) w),
            # referred to the absolute zero of energy (the factor exp(-beta shift))
            factor = np.exp(-beta * shift)
            sum_z[beta] += z * factor
            sum_a[beta] += (shift * z + (gap * boltzmann).sum()) * factor
        print(f"   sample {sample}: shift {shift:.9f}, E(5) = {energies[5.0][-1]:.6f}, E(20) = {energies[20.0][-1]:.6f}", flush=True)
    for beta in betas:
        e = np.array(energies[beta])
        s = np.array(entropies[beta])
        print(f"beta = {beta}: energy mean {e.mean():.6f}, sd {e.std(ddof=1):.6f}, min {e.min():.6f}, max {e.max():.6f}  |  S mean {s.mean():.6f}, sd {s.std(ddof=1):.6f}", flush=True)
        print(f"beta = {beta}: ratio estimator sum(A) / sum(Z) = {sum_a[beta] / sum_z[beta]:.6f} ({sum_a[beta] / sum_z[beta] - E0:+.6f} above E0; the form RustED's ftlm uses)", flush=True)


if __name__ == "__main__":
    E0 = -11.553638852185
    ritz_after_steps()
    start = time.time()
    n, matrix = full_sector_table()
    matvec = lambda x: matrix @ x  # noqa: E731
    print(f"Sz=0 sector: {n} states, {matrix.nnz} entries, table built in {time.time() - start:.1f} s", flush=True)
    t0 = time.time()
    matvec(np.zeros(n))
    print(f"one product: {time.time() - t0:.2f} s", flush=True)
    ftlm(n, matvec, [0.0, 5.0, 20.0], starts=6, steps=60)
    print(f"[FTLM full sector] {time.time() - start:.1f} s", flush=True)
