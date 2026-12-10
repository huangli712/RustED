#!/usr/bin/env python
# Reference count, with numpy alone, of the orbits of the Fock states of a
# Hubbard sector that each momentum of the two translations of a periodic
# square torus holds. It is independent of RustED: no orbit is followed for
# the large torus, the dimension of a momentum is taken from the traces of
# the elements of the group `Z_lx x Z_ly`,
#
#     dim(kx, ky) = (1 / (lx ly)) sum_{a, b} e^{-2 pi i (kx a / lx + ky b / ly)}
#                                   Tr U(x^a y^b),
#
# the trace of an element being the sum, over the states it maps onto
# themselves, of the sign of the permutation of their occupied modes. On
# the small torus every orbit is also followed one by one in pure
# Python, the stabilizer signs being exact integers, as a second count. The
# number of orbits comes from Burnside's lemma.
#
# Usage:
#     tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_orbits2d.py
#
# Conventions shared with RustED: the site `(i, j)` of the `lx` by `ly`
# torus has the index `ly * i + j`, the spin `s` on the site `n` is the
# mode `2 n + s`, a state of the sector is a pair of occupation masks, one
# per spin, and the sign of a translation is the parity of the permutation
# that sorts the images of the occupied modes taken in the order of the
# modes: one inversion for every pair of occupied modes whose sites the
# translation puts in the other order.

import itertools
import time

import numpy as np


def occupations(sites, particles):
    """The masks of the `particles` occupied sites among `sites`, as an
    array of 64-bit integers."""
    masks = [sum(1 << site for site in chosen) for chosen in itertools.combinations(range(sites), particles)]
    return np.array(masks, dtype=np.int64)


def translation(sites, image):
    """The image of every mask under the permutation `image` of the sites,
    and the sign of it: `+1` or `-1`, the parity of the inversions among
    the images of the occupied sites."""
    masks = np.arange(1 << sites, dtype=np.int64)
    bits = (masks[:, None] >> np.arange(sites)) & 1
    moved = np.zeros_like(masks)
    parity = np.zeros_like(masks)
    for a in range(sites):
        moved |= bits[:, a] << np.asarray(image[a], dtype=np.int64)
        for b in range(a + 1, sites):
            if image[a] > image[b]:
                parity ^= bits[:, a] & bits[:, b]
    return moved, 1 - 2 * parity


def move(up, down, sign, table, signs):
    """The states `(up, down)` of the two spins and their accumulated sign
    `sign` after one application of a translation of the lookup `table`
    and the signs `signs`."""
    return table[up], table[down], sign * signs[up] * signs[down]


def by_traces(lx, ly, particles):
    """The dimensions of the momenta from the traces of the elements of
    the group, and the number of orbits from Burnside's lemma."""
    sites = lx * ly
    up = occupations(sites, particles)
    down = up
    x = [ly * ((i + 1) % lx) + j for i in range(lx) for j in range(ly)]
    y = [ly * i + (j + 1) % ly for i in range(lx) for j in range(ly)]
    xt, xs = translation(sites, x)
    yt, ys = translation(sites, y)
    shape = (down.size, up.size)
    traces = np.zeros((lx, ly), dtype=np.int64)
    fixes = np.zeros((lx, ly), dtype=np.int64)
    for a in range(lx):
        for b in range(ly):
            spins = (
                np.broadcast_to(up[None, :], shape),
                np.broadcast_to(down[:, None], shape),
                np.ones(shape, dtype=np.int64),
            )
            for _ in range(a):
                spins = move(*spins, xt, xs)
            for _ in range(b):
                spins = move(*spins, yt, ys)
            fixed = (spins[0] == up[None, :]) & (spins[1] == down[:, None])
            traces[a, b] = spins[2][fixed].sum()
            fixes[a, b] = fixed.sum()
    dimensions = []
    for kx in range(lx):
        row = []
        for ky in range(ly):
            phases = [
                np.exp(-2j * np.pi * (kx * a / lx + ky * b / ly)) for a in range(lx) for b in range(ly)
            ]
            value = sum(phase * traces[a, b] for phase, (a, b) in zip(phases, itertools.product(range(lx), range(ly))))
            value = value.real / (lx * ly)
            assert abs(value - round(value)) < 1e-6, value
            row.append(int(round(value)))
        dimensions.append(row)
    orbits = fixes.sum() // (lx * ly)
    assert fixes.sum() % (lx * ly) == 0
    return dimensions, int(orbits), up.size * down.size


def by_following(lx, ly, particles):
    """The dimensions of the momenta from every orbit followed one by one
    in pure Python, the stabilizer signs as exact integers, and the number
    of orbits. Slow: for the small torus."""
    sites = lx * ly
    x = [ly * ((i + 1) % lx) + j for i in range(lx) for j in range(ly)]
    y = [ly * i + (j + 1) % ly for i in range(lx) for j in range(ly)]

    def shifted(mask, image):
        moved, parity = 0, 0
        occupied = [site for site in range(sites) if mask >> site & 1]
        for index, site in enumerate(occupied):
            moved |= 1 << image[site]
            for other in occupied[:index]:
                if image[other] > image[site]:
                    parity ^= 1
        return moved, 1 - 2 * parity

    xt = [shifted(mask, x) for mask in range(1 << sites)]
    yt = [shifted(mask, y) for mask in range(1 << sites)]
    masks = [sum(1 << site for site in chosen) for chosen in itertools.combinations(range(sites), particles)]
    states = [(up, down) for up in masks for down in masks]
    index = {state: k for k, state in enumerate(states)}
    seen = [False] * len(states)
    dimensions = [[0] * ly for _ in range(lx)]
    orbits = 0
    for first, (u0, d0) in enumerate(states):
        if seen[first]:
            continue
        orbits += 1
        members = {}
        stabilizer = []
        up, down, sign = u0, d0, 1
        for a in range(lx):
            v, w, total = up, down, sign
            for b in range(ly):
                state = (v, w)
                if state == (u0, d0):
                    stabilizer.append((a, b, total))
                if state not in members:
                    members[state] = (a, b)
                    seen[index[state]] = True
                nv, sv = yt[v]
                nw, sw = yt[w]
                v, w, total = nv, nw, total * sv * sw
            nup, su = xt[up]
            ndown, sd = xt[down]
            up, down, sign = nup, ndown, sign * su * sd
        for kx in range(lx):
            for ky in range(ly):
                held = True
                for a, b, sigma in stabilizer:
                    rest = 2 * (kx * a * ly + ky * b * lx) % (2 * lx * ly)
                    if rest != (lx * ly if sigma < 0 else 0):
                        held = False
                if held:
                    dimensions[kx][ky] += 1
    return dimensions, orbits, len(states)


def main():
    for (lx, ly, particles) in [(2, 2, 1), (2, 2, 2), (3, 3, 2), (4, 4, 4)]:
        started = time.time()
        dimensions, orbits, states = by_traces(lx, ly, particles)
        print(f"square {lx} x {ly}, periodic, ({particles}, {particles}) sector: {states} states")
        print("  dimensions by the traces of the group elements, kx a row, ky a column:")
        for row in dimensions:
            print(f"    {row}")
        assert sum(sum(row) for row in dimensions) == states
        print(f"  sum of the dimensions: {sum(sum(row) for row in dimensions)}")
        print(f"  orbits by Burnside's lemma: {orbits}")
        if states <= 100_000:
            followed, count, _ = by_following(lx, ly, particles)
            print("  dimensions by following every orbit, stabilizer signs as exact integers:")
            for row in followed:
                print(f"    {row}")
            print(f"  the two counts agree: {followed == dimensions and count == orbits}")
            assert followed == dimensions and count == orbits
        print(f"  {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
