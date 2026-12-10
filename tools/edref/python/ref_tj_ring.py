#!/usr/bin/env python
"""Spectrum of the t-J ring of four sites, for the tests of ``builders``.

Run with the project environment, from the root of the repository::

    tools/edref/env-edrixs/bin/python tools/edref/python/ref_tj_ring.py

The ring of four sites with the hopping ``t = -1`` and the exchange
``J = 0.3`` on its four bonds, ``mu = 0``. The Hamiltonian
``P_G (H_hop + sum_bonds J (S_i . S_j - n_i n_j / 4)) P_G`` is built in
the full Fock space of 256 states with Jordan-Wigner operators, ``P_G``
being the Gutzwiller projection ``prod_i (1 - n_iup n_idown)``, then
restricted to the sectors ``(2, 2)`` and ``(2, 1)`` of up and down
electrons. The mode ``2 * site + spin`` is the bit ``2 * site + spin``
of a state, the spin 0 up and 1 down. Independent of RustED.
"""

import numpy as np

LENGTH = 4
T = -1.0
J = 0.3


def annihilators(n_modes):
    """The Jordan-Wigner annihilation operators of ``n_modes`` modes."""
    dim = 1 << n_modes
    c = np.zeros((n_modes, dim, dim))
    for p in range(n_modes):
        below = (1 << p) - 1
        for s in range(dim):
            if (s >> p) & 1:
                sign = (-1) ** bin(s & below).count("1")
                c[p, s ^ (1 << p), s] = sign
    return c


def main():
    n = 2 * LENGTH
    c = annihilators(n)
    cd = c.conj().transpose(0, 2, 1)
    number = cd @ c
    up = [2 * i for i in range(LENGTH)]
    dn = [2 * i + 1 for i in range(LENGTH)]
    identity = np.eye(1 << n)
    hopping = np.zeros_like(identity)
    exchange = np.zeros_like(identity)
    for i in range(LENGTH):
        j = (i + 1) % LENGTH
        for spin in (up, dn):
            hopping += T * (cd[spin[i]] @ c[spin[j]] + cd[spin[j]] @ c[spin[i]])
        sz_i = (number[up[i]] - number[dn[i]]) / 2
        sz_j = (number[up[j]] - number[dn[j]]) / 2
        sp_i = cd[up[i]] @ c[dn[i]]
        sp_j = cd[up[j]] @ c[dn[j]]
        sm_i = cd[dn[i]] @ c[up[i]]
        sm_j = cd[dn[j]] @ c[up[j]]
        n_i = number[up[i]] + number[dn[i]]
        n_j = number[up[j]] + number[dn[j]]
        exchange += J * (sz_i @ sz_j + (sp_i @ sm_j + sm_i @ sp_j) / 2 - n_i @ n_j / 4)
    projector = identity
    for i in range(LENGTH):
        projector = projector @ (identity - number[up[i]] @ number[dn[i]])
    h = projector @ (hopping + exchange) @ projector
    print(f"t-J ring of {LENGTH} sites, t = {T}, J = {J}, mu = 0")
    for (n_up, n_dn) in [(2, 2), (2, 1)]:
        states = [
            s
            for s in range(1 << n)
            if sum((s >> p) & 1 for p in up) == n_up
            and sum((s >> p) & 1 for p in dn) == n_dn
            and all(not ((s >> up[i]) & 1 and (s >> dn[i]) & 1) for i in range(LENGTH))
        ]
        block = h[np.ix_(states, states)]
        values = np.linalg.eigvalsh(block)
        print(
            f"sector ({n_up}, {n_dn}) without double occupancy, "
            f"{len(states)} states, trace {np.trace(block):.1f}:"
        )
        for value in values:
            print(f"  {value:.17g}")


if __name__ == "__main__":
    main()
