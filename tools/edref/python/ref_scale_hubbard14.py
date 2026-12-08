#!/usr/bin/env python
"""Reference ground-state energy and momentum of the L = 14 Hubbard ring
with 7 up and 7 down electrons (11,778,624 states), t = 1, U = 4, mu = 0.

Run with the project environment, from the root of the repository::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_hubbard14.py

The output is kept as ``tests/fixtures/scale/ref_hubbard14.txt``.
Independent of RustED (numpy only). The Hamiltonian is applied through a
per-term
index table (mode 2 * site + spin, Jordan-Wigner signs). Lanczos runs
the three-term recurrence without reorthogonalization and regenerates
its basis in a second pass to form the Ritz vector, whose residual is
checked against the Hamiltonian. The momentum of the ground state is
read from <psi| T |psi>, T the translation by one site.
"""

import time
from itertools import combinations

import numpy as np

LENGTH, HOP, REPULSION, STEPS = 14, 1.0, 4.0, 110


def masks(positions, k):
    out = []
    for choice in combinations(range(LENGTH), k):
        mask = 0
        for i in choice:
            mask |= 1 << int(positions[i])
        out.append(mask)
    return np.array(out, dtype=np.int64)


def main():
    start = time.time()
    sites = np.arange(0, 2 * LENGTH, 2)
    up, dn = masks(sites, LENGTH // 2), masks(sites + 1, LENGTH // 2)
    states = np.sort((up[:, None] + dn[None, :]).ravel())
    n = states.size
    print(f"(7 up, 7 down) sector of the L=14 ring: {n} states", flush=True)
    diag = np.zeros(n)
    for site in range(LENGTH):
        diag += REPULSION * ((states >> (2 * site)) & 1) * ((states >> (2 * site + 1)) & 1)
    rows, targets, signs = [], [], []
    for site in range(LENGTH):
        nxt = (site + 1) % LENGTH
        for sigma in (0, 1):
            for src, dst in (
                (2 * site + sigma, 2 * nxt + sigma),
                (2 * nxt + sigma, 2 * site + sigma),
            ):
                move = (((states >> src) & 1) == 1) & (((states >> dst) & 1) == 0)
                source = states[move]
                target = source ^ ((1 << src) | (1 << dst))
                below = np.bitwise_count(source & ((1 << src) - 1)).astype(np.int64)
                below += np.bitwise_count(target & ((1 << dst) - 1)).astype(np.int64)
                found = np.searchsorted(states, target)
                if not (states[found] == target).all():
                    raise RuntimeError("a hop left the sector")
                rows.append(np.flatnonzero(move).astype(np.int32))
                targets.append(found.astype(np.int32))
                signs.append(np.where(below % 2 == 0, 1.0, -1.0).astype(np.float32))
    print(f"[table] {time.time() - start:.1f} s, {sum(r.size for r in rows)} hops", flush=True)

    def matvec(x):
        y = diag * x
        for r, c, s in zip(rows, targets, signs):
            y[c] += s * x[r]
        return y

    check = np.random.default_rng(11)
    x, y = check.standard_normal(n), check.standard_normal(n)
    defect = abs(y @ matvec(x) - x @ matvec(y)) / abs(y @ matvec(x))
    print(f"one-sided Hermiticity defect {defect:.2e}", flush=True)
    if defect > 1e-12:
        raise RuntimeError("not Hermitian")

    def lanczos(sink=None):
        """One pass; `sink(step, vector)` sees each basis vector in turn."""
        rng = np.random.default_rng(3)
        v = rng.standard_normal(n)
        v /= np.linalg.norm(v)
        previous = np.zeros(n)
        beta = 0.0
        alphas, betas = [], []
        for step in range(STEPS):
            if sink is not None:
                sink(step, v)
            w = matvec(v)
            alpha = v @ w
            w -= alpha * v + beta * previous
            beta = float(np.linalg.norm(w))
            alphas.append(alpha)
            if beta < 1e-12:
                break
            betas.append(beta)
            previous, v = v, w / beta
            if sink is None and (step + 1) in (40, 60, 80, 100, STEPS):
                k = len(alphas)
                tridiag = np.diag(alphas) + np.diag(betas[: k - 1], 1) + np.diag(betas[: k - 1], -1)
                print(f"   step {k}: lowest Ritz value {np.linalg.eigvalsh(tridiag)[0]:.12f}", flush=True)
        return alphas, betas

    tick = time.time()
    alphas, betas = lanczos(None)
    print(f"[first pass] {time.time() - tick:.1f} s for {len(alphas)} steps", flush=True)
    tridiag = np.diag(alphas) + np.diag(betas[: len(alphas) - 1], 1) + np.diag(betas[: len(alphas) - 1], -1)
    values, vectors = np.linalg.eigh(tridiag)
    energy = values[0]
    coordinates = vectors[:, 0]

    # second pass: regenerate the basis and accumulate the Ritz vector
    # on the fly (four vectors alive at any time)
    psi = np.zeros(n)

    def accumulate(step, vector):
        psi[...] += coordinates[step] * vector

    lanczos(accumulate)
    residual = np.linalg.norm(matvec(psi) - energy * psi)
    norm = np.linalg.norm(psi)
    gap = values[1] - values[0]
    bound = residual * residual / gap
    print(f"L=14 Hubbard ring (7,7), t=1 U=4 mu=0: E0 = {energy:.12f}, residual {residual:.2e}, |psi| = {norm:.12f}", flush=True)
    print(f"   the Ritz gap to the next value is {gap:.6f}; residual^2 / gap = {bound:.1e} is an error estimate (the gap is taken from the Ritz values), not a bound", flush=True)

    # translation by one site: the modes of the last site move to the first
    occupied = ((states >> 26) & 1) + ((states >> 27) & 1)
    total = np.bitwise_count(states).astype(np.int64)
    sign = np.where((occupied * (total - occupied)) % 2 == 0, 1.0, -1.0)
    shifted = ((states << 2) | (states >> 26)) & ((1 << 28) - 1)
    moved = sign * psi[np.searchsorted(states, shifted)]
    overlap = np.vdot(psi, moved) / (norm * norm)
    momentum = -np.angle(overlap) / np.pi
    print(f"<psi| T |psi> = {overlap.real:+.9f} {overlap.imag:+.9f} i, that is the momentum k = pi * {momentum:+.6f} "
          f"(k = 2 pi m / 14 means m = {momentum * 7:+.4f})", flush=True)
    print(f"[Hubbard L=14] {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
