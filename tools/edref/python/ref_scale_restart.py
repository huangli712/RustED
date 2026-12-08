#!/usr/bin/env python
"""Product counts of thick-restart Lanczos on the 1e7-dimensional sectors.

Independent of RustED (numpy and scipy only). Run with the project
environment, from the root of the repository, twice::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_restart.py
    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_restart.py hubbard15

The outputs are kept, one after the other, as
``tests/fixtures/scale/ref_restart.txt``: the first run covers the
lowest state of the Heisenberg ring under two budgets and its second
state, the lowest state of the Hubbard ring under one budget; the
second runs the cap of the parity block of the Hubbard ring on the
whole sector, its proxy. Mirrors the design of the plan (todo 7): basis
cap `m`, `k = min(2 n_eigen + 2, m / 2)` retained Ritz vectors at every
thick restart, the Ritz pair accepted when its true residual is at most
`tol` and at least `MIN_KRYLOV` recursion steps were made since the last
fresh direction. The budgets are those of the acceptance cases:

    5 GiB on 10,400,600 states -> m = 25 (Heisenberg, lowest state)
    4 GiB on 10,400,600 states -> m = 18 (Heisenberg, thermal, parity block)
    5 GiB on 11,778,624 states -> m = 21 (Hubbard ring, lowest state)
    2 GiB on 11,778,624 states -> m = 15 (Hubbard ring, parity block)

Reported: recursion products (`iterations` of the plan), the products of
the true-residual checks, thick restarts, the final residual and the time
of one product (scipy, one thread).
"""

import time
from itertools import combinations

import numpy as np

from ref_scale_e0 import heisenberg_states
from ref_scale_table import assemble

TOL = 1e-10
MIN_KRYLOV = 20
GIBI = 1 << 30


def heisenberg_matrix(length=26):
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

    return assemble(n, [diagonal] + [flip(i) for i in range(length)])


def hubbard_matrix(length=14):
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

    up, dn = masks(up_pos, length // 2), masks(dn_pos, length // 2)
    states = np.sort((up[:, None] + dn[None, :]).ravel())
    n = states.size

    def diagonal(rows, cols, values, offset):
        diag = np.zeros(n)
        for site in range(length):
            diag += repulsion * ((states >> (2 * site)) & 1) * ((states >> (2 * site + 1)) & 1)
        if rows is not None:
            rows[offset : offset + n] = np.arange(n)
            cols[offset : offset + n] = np.arange(n)
            values[offset : offset + n] = diag
        return n

    def hopping(src, dst):
        def piece(rows, cols, values, offset):
            move = (((states >> src) & 1) == 1) & (((states >> dst) & 1) == 0)
            source = states[move]
            target = source ^ ((1 << src) | (1 << dst))
            found = np.searchsorted(states, target)
            count = found.size
            if rows is not None:
                if not (states[found] == target).all():
                    raise RuntimeError("a hop left the sector")
                below = np.bitwise_count(source & ((1 << src) - 1)).astype(np.int64)
                below += np.bitwise_count(target & ((1 << dst) - 1)).astype(np.int64)
                rows[offset : offset + count] = found
                cols[offset : offset + count] = np.flatnonzero(move)
                values[offset : offset + count] = hop * np.where(below % 2 == 0, 1.0, -1.0)
            return count

        return piece

    pieces = [diagonal]
    for site in range(length):
        nxt = (site + 1) % length
        for sigma in (0, 1):
            pieces.append(hopping(2 * site + sigma, 2 * nxt + sigma))
            pieces.append(hopping(2 * nxt + sigma, 2 * site + sigma))
    return assemble(n, pieces)


def basis_capacity(budget, n, n_eigen):
    """The largest `m` with `m + k(m) + 3 <= cap`, as in the plan."""
    cap = budget // (n * 16)

    def k(m):
        return min(2 * n_eigen + 2, m // 2)

    m = 0
    for candidate in range(1, cap + 1):
        if candidate + k(candidate) + 3 <= cap:
            m = candidate
    return cap, m


def thick_restart(n, matvec, m, n_eigen, deflate, seed, label):
    keep = min(2 * n_eigen + 2, m // 2)
    rng = np.random.default_rng(seed)
    basis = np.empty((m, n))
    held = 0  # number of vectors in `basis[:held]`
    fresh = 0  # vectors of the current block that are not retained Ritz vectors

    def against_deflate(x):
        for d in deflate:
            x -= (d @ x) * d
        return x

    v = against_deflate(rng.normal(size=n))
    basis[0] = v / np.linalg.norm(v)
    held, fresh = 1, 1
    space = n - len(deflate)
    retained = []  # Ritz values of the retained vectors
    couplings = []
    alphas, betas = [], []
    iterations = checks = restarts = 0
    depth = 0
    products_time = 0.0
    start = time.time()

    def product(x):
        nonlocal products_time
        t0 = time.time()
        y = matvec(x)
        products_time += time.time() - t0
        return y

    def projected():
        first = len(retained)
        size = first + fresh
        t = np.zeros((size, size))
        for i, value in enumerate(retained):
            t[i, i] = value
        for i in range(first):
            t[i, first] = t[first, i] = couplings[i]
        for i, a in enumerate(alphas):
            t[first + i, first + i] = a
        for i, b in enumerate(betas):
            t[first + i, first + i + 1] = t[first + i + 1, first + i] = b
        return t

    def ritz_vector(y):
        return y @ basis[:held]

    while True:
        w = product(basis[held - 1])
        iterations += 1
        depth += 1
        alpha = basis[held - 1] @ w
        w -= alpha * basis[held - 1]
        first = len(retained)
        if fresh >= 2:
            w -= betas[-1] * basis[held - 2]
        for i in range(first):
            w -= couplings[i] * basis[i]
        alphas.append(alpha)
        for _ in range(2):
            w -= basis[:held].T @ (basis[:held] @ w)
            against_deflate(w)
        beta = np.linalg.norm(w)
        t = projected()
        theta, vectors = np.linalg.eigh(t)
        estimate = beta * abs(vectors[-1, 0])
        due = (iterations % 5 == 0) or held == m or held == space or beta < 1e-13
        accepted = False
        if due and estimate <= 4 * TOL:
            x = ritz_vector(vectors[:, 0])
            true = np.linalg.norm(product(x) - theta[0] * x)
            checks += 1
            accepted = true <= TOL and (depth >= MIN_KRYLOV or held == space)
        if accepted:
            break
        if held == space:
            raise RuntimeError(f"{label}: the deflated space is spanned without convergence")
        if held == m:
            restarts += 1
            y = vectors[:, :keep]
            basis[:keep] = y.T @ basis[:held]
            couplings = [beta * y[-1, i] for i in range(keep)]
            retained = list(theta[:keep])
            alphas, betas = [], []
            for i in range(keep):
                w -= (basis[i] @ w) * basis[i]
            basis[keep] = w / np.linalg.norm(w)
            held, fresh = keep + 1, 1
            continue
        if beta < 1e-13:
            w = against_deflate(rng.normal(size=n))
            w -= basis[:held].T @ (basis[:held] @ w)
            betas.append(0.0)
            depth = 0
        else:
            betas.append(beta)
        basis[held] = w / np.linalg.norm(w)
        held += 1
        fresh += 1
        if iterations > 5000:
            raise RuntimeError(f"{label}: no convergence")
    x = ritz_vector(vectors[:, 0])
    if deflate:
        against_deflate(x)
    residual = np.linalg.norm(matvec(x) - theta[0] * x)
    products = iterations + checks
    print(
        f"{label}: dim {n}, m {m}, k {keep}, deflated {len(deflate)}: E = {theta[0]:.12f}, residual {residual:.2e}, "
        f"iterations {iterations}, checks {checks}, restarts {restarts}, "
        f"one product {products_time / products:.2f} s, wall {time.time() - start:.0f} s",
        flush=True,
    )
    return x


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["hubbard15"]:
        # the budget of the parity block (5,891,028 states, 2 GiB) is m = 15; run
        # that cap on the full sector as its proxy
        t0 = time.time()
        h = hubbard_matrix()
        n = h.shape[0]
        print(f"Hubbard L=14 (7,7): {n} states, {h.nnz} entries, built in {time.time() - t0:.0f} s", flush=True)
        print(f"parity block 5,891,028 states, 2 GiB: cap {basis_capacity(2 * GIBI, 5891028, 1)[0]}, m {basis_capacity(2 * GIBI, 5891028, 1)[1]}", flush=True)
        thick_restart(n, lambda x: h @ x, 15, 1, [], 7, "Hubbard lowest, m 15 (the cap of the parity block)")
        raise SystemExit
    t0 = time.time()
    h = heisenberg_matrix()
    n = h.shape[0]
    print(f"Heisenberg L=26 Sz=0: {n} states, {h.nnz} entries, built in {time.time() - t0:.0f} s", flush=True)
    cap, m = basis_capacity(5 * GIBI, n, 1)
    ground = thick_restart(n, lambda x: h @ x, m, 1, [], 5, f"Heisenberg lowest, 5 GiB (cap {cap})")
    cap, m = basis_capacity(4 * GIBI, n, 1)
    thick_restart(n, lambda x: h @ x, m, 1, [], 5, f"Heisenberg lowest, 4 GiB (cap {cap})")
    thick_restart(n, lambda x: h @ x, m, 1, [ground], 6, f"Heisenberg second state, 4 GiB (cap {cap})")
    del h, ground
    t0 = time.time()
    h = hubbard_matrix()
    n = h.shape[0]
    print(f"Hubbard L=14 (7,7): {n} states, {h.nnz} entries, built in {time.time() - t0:.0f} s", flush=True)
    cap, m = basis_capacity(5 * GIBI, n, 1)
    thick_restart(n, lambda x: h @ x, m, 1, [], 7, f"Hubbard lowest, 5 GiB (cap {cap})")
