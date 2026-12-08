#!/usr/bin/env python
"""Reference energies for the RustED scale-up acceptance.

Independent of RustED (numpy and scipy only). Run with the project
environment, from the root of the repository::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_e0.py [ring] [heisenberg] [chain]

The output of the default run is kept as
``tests/fixtures/scale/ref_e0.txt``.

1. S=1/2 Heisenberg ring, L = 26, Sz = 0: the ground state through the
   translation orbits at momentum k = pi. The orbit construction is
   checked against the explicit projected dense matrix for L = 6, 8, 10
   and every momentum before it is used.
2. Hubbard cluster, L = 12, N_up = N_down = 6, t = 1, U = 4, mu = 0, mode
   2 * site + spin, Jordan-Wigner signs in that mode order: the chain and
   the ring; the ring is the reference of the acceptance, the chain is
   kept as a comparison of its own.
"""


import sys
import time
from itertools import combinations

import numpy as np
from scipy.sparse.linalg import eigsh


def rotl(s, r, n):
    r %= n
    return ((s << r) | (s >> (n - r))) & ((1 << n) - 1)


def csr_matvec(row, col, val, n):
    order = np.lexsort((col, row))
    row, col, val = row[order], col[order], val[order]
    start = np.searchsorted(row, np.arange(n + 1))
    return lambda x: np.add.reduceat(val * x[col], start[:-1])


def lowest(n, matvec, real=True):
    class wrap:
        def __init__(self):
            self.shape = (n, n)
            self.dtype = np.float64 if real else np.complex128

        def matvec(self, v):
            return matvec(np.asarray(v).ravel())

    energy, vector = eigsh(wrap(), k=1, which="SA", tol=1e-13, ncv=80, return_eigenvectors=True)
    vector = vector[:, 0]
    residual = np.linalg.norm(matvec(vector) - energy[0] * vector)
    return energy[0], residual


# ---------------------------------------------------------------- Heisenberg


def heisenberg_states(length):
    count = np.bitwise_count(np.arange(1 << (length // 2), dtype=np.int64))
    half = length // 2
    parts = [np.flatnonzero(count == j) for j in range(half + 1)]
    return np.sort(
        np.concatenate(
            [(parts[j][:, None] + (parts[half - j][None, :] << half)).ravel() for j in range(half + 1)]
        )
    )


def heisenberg_orbits(length):
    states = heisenberg_states(length)
    rep = states.copy()
    for r in range(1, length):
        rep = np.minimum(rep, rotl(states, r, length))
    reps = states[rep == states]
    period = np.array([next(p for p in range(1, length + 1) if rotl(int(a), p, length) == a) for a in reps])
    return states, reps, period


def heisenberg_gold(length, k):
    """`T^dag H T` with the projected vectors built explicitly."""
    states = heisenberg_states(length)
    where = {int(s): i for i, s in enumerate(states)}
    n = states.size
    hamiltonian = np.zeros((n, n))
    for c, s in enumerate(states):
        s = int(s)
        for i in range(length):
            j = (i + 1) % length
            if ((s >> i) & 1) == ((s >> j) & 1):
                hamiltonian[c, c] += 0.25
            else:
                hamiltonian[c, c] -= 0.25
                hamiltonian[where[s ^ ((1 << i) | (1 << j))], c] += 0.5
    _, reps, period = heisenberg_orbits(length)
    cols = []
    for a, p in zip(reps, period):
        if (k * p) % length != 0:
            continue
        v = np.zeros(n, dtype=complex)
        for r in range(int(p)):
            v[where[rotl(int(a), r, length)]] += np.exp(-2j * np.pi * k * r / length) / np.sqrt(int(p))
        cols.append(v)
    basis = np.array(cols).T
    return basis.conj().T @ hamiltonian @ basis


def heisenberg_orbit_matrix(length, k):
    """The closed form: <b(k)| H |a(k)> = (1/2) e^{ik l} sqrt(p_a / p_b)."""
    _, reps_all, period_all = heisenberg_orbits(length)
    keep = (k * period_all) % length == 0
    reps, period = reps_all[keep], period_all[keep]
    n = reps.size
    where = {int(s): i for i, s in enumerate(reps)}
    rows = [np.arange(n)]
    cols = [np.arange(n)]
    diag = np.zeros(n)
    values = [diag]
    for i in range(length):
        j = (i + 1) % length
        same = ((reps >> i) & 1) == ((reps >> j) & 1)
        diag += np.where(same, 0.25, -0.25)
        flip = reps[~same] ^ ((1 << i) | (1 << j))
        least = flip.copy()
        for r in range(1, length):
            least = np.minimum(least, rotl(flip, r, length))
        orbit = np.array([where.get(int(x), -1) for x in least], dtype=np.int64)
        held = orbit >= 0
        source = np.flatnonzero(~same)
        flip, orbit, source = flip[held], orbit[held], source[held]
        turn = np.zeros(flip.size, dtype=np.int64)
        if flip.size:
            current = reps[orbit].copy()
            pending = current != flip
            for step in range(1, length):
                current = rotl(current, 1, length)
                hit = pending & (current == flip)
                turn[hit] = step
                pending &= ~hit
            if pending.any():
                raise RuntimeError("rotation lookup failed")
        values.append(0.5 * np.exp(2j * np.pi * k * turn / length) * np.sqrt(period[source] / period[orbit]))
        rows.append(orbit)
        cols.append(source)
    row = np.concatenate(rows)
    col = np.concatenate(cols)
    val = np.concatenate(values)
    return reps, csr_matvec(row, col, val, n)


def heisenberg_check():
    for length in (6, 8, 10):
        for k in range(length):
            gold = heisenberg_gold(length, k)
            reps, matvec = heisenberg_orbit_matrix(length, k)
            n = reps.size
            if n != gold.shape[0]:
                raise RuntimeError(f"L={length} k={k}: {n} orbits, gold {gold.shape[0]}")
            dense = np.array([matvec(np.eye(n, dtype=complex)[c]) for c in range(n)]).T
            error = abs(dense - gold).max()
            if error > 1e-12:
                raise RuntimeError(f"L={length} k={k}: closed form differs by {error:.2e}")
    print("orbit construction agrees with the explicit projection for L = 6, 8, 10, every momentum", flush=True)


def heisenberg_l26():
    start = time.time()
    heisenberg_check()
    length = 26
    states = heisenberg_states(length)
    _, reps, period = heisenberg_orbits(length)
    kept = (period * (length // 2)) % length == 0
    reps_k = reps[kept]
    print(f"Sz=0 sector of L=26: {states.size} states, {reps.size} translation orbits, {reps_k.size} held at k=pi", flush=True)
    reps, matvec = heisenberg_orbit_matrix(length, length // 2)
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=reps.size), rng.normal(size=reps.size)
    asym = abs(y @ matvec(x) - x @ matvec(y)) / abs(y @ matvec(x))
    energy, residual = lowest(reps.size, matvec)
    print(f"L=26 Heisenberg ring, k=pi block of {reps.size} states: E0 = {energy:.12f}, residual {residual:.2e}, defect {asym:.1e}", flush=True)
    print(f"[Heisenberg L=26] {time.time() - start:.1f} s", flush=True)


# ------------------------------------------------------------------- Hubbard


def hubbard(length=12, ring=False):
    start = time.time()
    hop, repulsion = 1.0, 4.0
    up_pos = np.arange(0, 2 * length, 2)
    dn_pos = up_pos + 1

    def masks(positions, k):
        out = []
        for choice in combinations(range(length), k):
            mask = 0
            for i in choice:
                mask |= 1 << int(positions[i])
            out.append(mask)
        return np.array(out, dtype=np.int64)

    up = masks(up_pos, length // 2)
    dn = masks(dn_pos, length // 2)
    states = np.sort((up[:, None] + dn[None, :]).ravel())
    n = states.size
    bonds = [(i, i + 1) for i in range(length - 1)] + ([(length - 1, 0)] if ring else [])
    rows = [np.arange(n)]
    cols = [np.arange(n)]
    diag = np.zeros(n)
    for site in range(length):
        a, b = 2 * site, 2 * site + 1
        na, nb = (states >> a) & 1, (states >> b) & 1
        diag += repulsion * na * nb
    values = [diag]
    for site, nxt in bonds:
        for sigma in (0, 1):
            for src, dst in ((2 * site + sigma, 2 * nxt + sigma), (2 * nxt + sigma, 2 * site + sigma)):
                move = (((states >> src) & 1) == 1) & (((states >> dst) & 1) == 0)
                source = states[move]
                target = source ^ ((1 << src) | (1 << dst))
                below = np.bitwise_count(source & ((1 << src) - 1)).astype(np.int64)
                below += np.bitwise_count(target & ((1 << dst) - 1)).astype(np.int64)
                found = np.searchsorted(states, target)
                if not (states[np.minimum(found, n - 1)] == target).all():
                    raise RuntimeError("a hop left the sector")
                rows.append(found)
                cols.append(np.flatnonzero(move))
                values.append(hop * np.where(below % 2 == 0, 1.0, -1.0))
    matvec = csr_matvec(np.concatenate(rows), np.concatenate(cols), np.concatenate(values), n)
    rng = np.random.default_rng(11)
    x, y = rng.normal(size=n), rng.normal(size=n)
    asym = abs(y @ matvec(x) - x @ matvec(y)) / abs(y @ matvec(x))
    if asym > 1e-12:
        raise RuntimeError(f"not Hermitian: {asym:.2e}")
    energy, residual = lowest(n, matvec)
    kind = "ring" if ring else "chain"
    print(f"L=12 Hubbard {kind} (6 up, 6 down), {n} states, t=1 U=4 mu=0: E0 = {energy:.12f}, residual {residual:.2e}", flush=True)
    print(f"[Hubbard {kind}] {time.time() - start:.1f} s", flush=True)


if __name__ == "__main__":
    for which in sys.argv[1:] or ["ring", "heisenberg"]:
        if which == "chain":
            hubbard(ring=False)
        elif which == "ring":
            hubbard(ring=True)
        elif which == "heisenberg":
            heisenberg_l26()
