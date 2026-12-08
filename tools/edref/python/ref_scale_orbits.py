#!/usr/bin/env python
"""Dimensions of the momentum blocks of the half-filled Hubbard ring.

Run with the project environment, from the root of the repository::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_scale_orbits.py

The output is kept as ``tests/fixtures/scale/ref_orbits.txt``. For
L = 12 (6 up, 6 down) and L = 14 (7 up, 7 down): the states of the
sector, their image under the translation by one site (modes 2 * site +
spin, Jordan-Wigner sign), the period and stabilizer sign of every
orbit, and the number of orbits lying in each momentum 2 pi m / L.
Independent of RustED.
"""

from itertools import combinations

import numpy as np


def masks(length, positions, k):
    out = []
    for choice in combinations(range(length), k):
        mask = 0
        for i in choice:
            mask |= 1 << int(positions[i])
        out.append(mask)
    return np.array(out, dtype=np.int64)


def momentum_dimensions(length):
    sites = np.arange(0, 2 * length, 2)
    up, dn = masks(length, sites, length // 2), masks(length, sites + 1, length // 2)
    states = np.sort((up[:, None] + dn[None, :]).ravel())
    n = states.size
    top = 2 * (length - 1)
    occupied = ((states >> top) & 1) + ((states >> (top + 1)) & 1)
    total = np.bitwise_count(states).astype(np.int64)
    sign = np.where((occupied * (total - occupied)) % 2 == 0, 1.0, -1.0)
    shifted = ((states << 2) | (states >> top)) & ((1 << (2 * length)) - 1)
    image = np.searchsorted(states, shifted)
    if not (states[image] == shifted).all():
        raise RuntimeError("the translation left the sector")
    start = np.arange(n)
    current, running = start.copy(), np.ones(n)
    period = np.zeros(n, dtype=np.int64)
    stabilizer = np.ones(n)
    done = np.zeros(n, dtype=bool)
    for step in range(1, length + 1):
        previous = current
        current = image[previous]
        running *= sign[previous]
        fresh = (~done) & (current == start)
        period[fresh] = step
        stabilizer[fresh] = running[fresh]
        done |= fresh
    if not done.all() or (np.abs(stabilizer) != 1).any():
        raise RuntimeError("not every orbit closed, or the stabilizer is not a sign")
    # `T^L` maps every state onto itself up to one sign: after `p` steps an
    # orbit is back with its stabilizer sign, so the sign is that of
    # stabilizer^(L // p), and `L` must be a multiple of every period.
    if (length % period != 0).any():
        raise RuntimeError("some period does not divide L: T^L is not a sign on the sector")
    full = np.where(stabilizer == 1, 1.0, np.where((length // period) % 2 == 0, 1.0, -1.0))
    if not (full == full[0]).all():
        raise RuntimeError("T^L is not a single sign on the sector")
    print(f"   T^L multiplies the sector by {full[0]:+.0f} (N = {length}, L = {length})")
    # the lowest position of every orbit, by L rounds of neighbour sweeps
    representative = start.copy()
    for _ in range(length):
        representative = np.minimum(representative, representative[image])
    dimensions = []
    for m in range(length):
        plus = (stabilizer == 1) & ((m * period) % length == 0)
        minus = (stabilizer == -1) & ((2 * m * period) % (2 * length) == length)
        dimensions.append(int(((plus | minus) & (representative == start)).sum()))
    print(f"L={length}, ({length // 2} up, {length // 2} down), {n} states, {int((representative == start).sum())} orbits")
    print(f"   momentum block dimensions for m = 0 .. {length - 1}: {dimensions}")
    print(f"   sum of the block dimensions: {sum(dimensions)} (sector: {n})")
    if sum(dimensions) != n:
        raise RuntimeError("the blocks do not add up to the sector")


if __name__ == "__main__":
    momentum_dimensions(12)
    momentum_dimensions(14)
