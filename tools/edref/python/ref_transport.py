#!/usr/bin/env python3
"""Independent reference for the optical conductivity, the Drude weight
and the dynamical structure factor.

Usage:
    python3 -B ref_transport.py

Conventions, those of RustED with ``hbar = e = k_B = 1``: a bond taken
from the site ``i`` to the site ``j`` carries the Peierls phase ``phi``,
``t (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)``; under
``phi -> phi + A`` on a ring the first derivative of the hopping is the
current ``J = sum_j i t (c^dag_j c_{j+1} - c^dag_{j+1} c_j)`` and the
second one the kinetic energy of the bonds
``tau = sum_j -t (c^dag_j c_{j+1} + c^dag_{j+1} c_j)``, the indices taken
modulo the length. The regular conductivity is made of unbroadened
lines: from a kept state ``n`` of weight ``p_n`` to a state ``m`` the
line ``pi (p_n - p_m) |J_nm|^2 / (V Delta)`` at ``Delta = E_m - E_n``,
the weight of a state that is not kept being zero, and a transition to
a state left out giving the two lines ``+Delta`` and ``-Delta``;
``D_opt = (<tau> / 2 - sum_n p_n S_n) / V`` with
``S_n = sum_{|E_m - E_n| > delta} |J_nm|^2 / (E_m - E_n)``, and
``D_deg = beta / (2 V) sum_n p_n |P_{E_n} J|n>|^2``.

Models: the ring of six spinless fermions at the filling ``1 / 2``,
``t = -1``; the Hubbard ring of four sites at half filling, ``U = 4`` and the
chemical potential ``mu = U / 2``, at zero temperature and at ``beta = 5``
with every state kept; the open
Heisenberg chain of eight sites and the structure factor of
``S^z_q = (1 / sqrt(L)) sum_j e^{i q j} S^z_j`` at ``q = 0, pi / 2, pi``.

Method: the fermions are enumerated by their occupations, the ladder
operators are the Jordan-Wigner ones, the Hamiltonians are diagonalized
densely and every quantity is an explicit Lehmann sum. Nothing is taken
from RustED. The numbers come as literals of the shortest round-trip
representation.
"""

import sys

import numpy as np

# the degeneracy, that of the options of RustED by default
DELTA = 1e-8
# two lines closer than this are printed as one
MERGE = 1e-9
# a line of a weight below this is not printed
LEAST = 1e-14
# the half width of the lines of the chain, convolved at their positions
ETA = 0.05
# a line of a conductivity printed by its position and weight above this
STRONG = 1e-6
# the conductivity is printed on the grid `-RANGE .. RANGE` by `STEP`,
# its lines broadened by the half width `WIDTH`
RANGE = 6.0
STEP = 0.25
WIDTH = 0.1


def occupied(state):
    """The number of occupied modes of the `state`."""
    return bin(state).count("1")


def ladders(modes):
    """The annihilation operators of `modes` Jordan-Wigner fermions on the
    whole Fock space."""
    dim = 1 << modes
    out = []
    for j in range(modes):
        c = np.zeros((dim, dim))
        for s in range(dim):
            if (s >> j) & 1:
                sign = -1.0 if occupied(s & ((1 << j) - 1)) % 2 else 1.0
                c[s ^ (1 << j), s] = sign
        out.append(c)
    return out


def restricted(matrix, states):
    """The `matrix` on the states `states` of the Fock space."""
    return matrix[np.ix_(states, states)]


def hopping(c, bonds, t):
    """`sum t (c^dag_i c_j + c^dag_j c_i)` over the `bonds` `(i, j)`."""
    out = 0.0
    for i, j in bonds:
        out = out + t * (c[i].conj().T @ c[j] + c[j].conj().T @ c[i])
    return out


def current(c, bonds, t):
    """`dH / dA` at `A = 0` over the `bonds`."""
    out = 0.0
    for i, j in bonds:
        out = out + 1j * t * (c[i].conj().T @ c[j] - c[j].conj().T @ c[i])
    return out


def kinetic(c, bonds, t):
    """`d^2H / dA^2` at `A = 0` over the `bonds`."""
    out = 0.0
    for i, j in bonds:
        out = out - t * (c[i].conj().T @ c[j] + c[j].conj().T @ c[i])
    return out


def merged(lines):
    """The `lines` sorted by position, those closer than `MERGE` to the
    first of their group summed, and the weights below `LEAST` left
    out."""
    groups = []
    for at, weight in sorted(lines):
        if groups and at - groups[-1][0] <= MERGE:
            groups[-1][1] += weight
        else:
            groups.append([at, weight])
    return [(at, weight) for at, weight in groups if abs(weight) > LEAST]


def at_zero(h, j, tau, volume):
    """The conductivity at zero temperature: the ground level, every
    state of it with the weight `1 / g`; the transitions to the states
    left out of it give both lines."""
    e, v = np.linalg.eigh(h)
    ground = [n for n in range(e.size) if e[n] - e[0] <= DELTA]
    g = len(ground)
    je = v.T @ j @ v
    te = v.T @ tau @ v
    energy = sum(te[n, n].real for n in ground) / g
    s = 0.0
    lines = []
    for n in ground:
        for m in range(e.size):
            gap = e[m] - e[n]
            if abs(gap) <= DELTA:
                continue
            strength = abs(je[m, n]) ** 2
            if strength == 0.0:
                continue
            s += strength / gap / g
            weight = np.pi * strength / (g * volume * gap)
            lines += [(gap, weight), (-gap, weight)]
    d_opt = (energy / 2.0 - s) / volume
    lines = merged(lines)
    left = 2.0 * np.pi * d_opt + sum(w for _, w in lines)
    right = np.pi * energy / volume
    return dict(
        tau=energy,
        s=s,
        d_opt=d_opt,
        d_deg=0.0,
        left=left,
        right=right,
        lines=lines,
    )


def canonical(h, j, tau, volume, beta):
    """The conductivity at the inverse temperature `beta` with every
    state kept: one line per ordered pair of states."""
    e, v = np.linalg.eigh(h)
    je = v.T @ j @ v
    te = v.T @ tau @ v
    weights = np.exp(-beta * (e - e[0]))
    p = weights / weights.sum()
    energy = sum(p[n] * te[n, n].real for n in range(e.size))
    s = 0.0
    degenerate = 0.0
    lines = []
    for n in range(e.size):
        for m in range(e.size):
            strength = abs(je[m, n]) ** 2
            if strength == 0.0:
                continue
            gap = e[m] - e[n]
            if abs(gap) <= DELTA:
                # the projection on the multiplet of `n`, `n` included
                degenerate += p[n] * strength
                continue
            s += p[n] * strength / gap
            lines.append(
                (gap, np.pi * (p[n] - p[m]) * strength / (volume * gap))
            )
    d_opt = (energy / 2.0 - s) / volume
    d_deg = beta * degenerate / (2.0 * volume)
    lines = merged(lines)
    left = 2.0 * np.pi * d_opt + sum(w for _, w in lines)
    right = np.pi * energy / volume
    return dict(
        tau=energy,
        s=s,
        d_opt=d_opt,
        d_deg=d_deg,
        left=left,
        right=right,
        lines=lines,
    )


def spinless(length, t):
    """The ring of `length` spinless fermions at half filling: the
    Hamiltonian, the current and the kinetic energy of the bonds on the
    states of the sector."""
    c = ladders(length)
    bonds = [(j, (j + 1) % length) for j in range(length)]
    states = [s for s in range(1 << length) if occupied(s) == length // 2]
    of = lambda matrix: restricted(matrix, states)
    return (
        of(hopping(c, bonds, t)),
        of(current(c, bonds, t)),
        of(kinetic(c, bonds, t)),
    )


def hubbard(length, t, u, mu):
    """The Hubbard ring of `length` sites, the mode `2 i + s`, at the
    chemical potential `mu`: the Hamiltonian, the current and the kinetic
    energy of the bonds on the whole Fock space. The weights are those of
    the grand canonical ensemble, the energies counted with `- mu N`; at
    `mu = U / 2` the ground state lies at half filling."""
    c = ladders(2 * length)
    bonds = [
        (2 * j + spin, 2 * ((j + 1) % length) + spin)
        for j in range(length)
        for spin in range(2)
    ]
    h = hopping(c, bonds, t)
    for site in range(length):
        up = c[2 * site].conj().T @ c[2 * site]
        down = c[2 * site + 1].conj().T @ c[2 * site + 1]
        h = h + u * (up @ down)
    for mode in range(2 * length):
        h = h - mu * (c[mode].conj().T @ c[mode])
    return h, current(c, bonds, t), kinetic(c, bonds, t)


def heisenberg(length):
    """The open Heisenberg chain of `length` spins `1 / 2` in the sector
    `S^z = 0`: its states and its Hamiltonian."""
    states = [s for s in range(1 << length) if occupied(s) == length // 2]
    where = {s: n for n, s in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    for n, s in enumerate(states):
        for j in range(length - 1):
            a = (s >> j) & 1
            b = (s >> (j + 1)) & 1
            h[n, n] += 0.25 if a == b else -0.25
            if a != b:
                h[where[s ^ ((1 << j) | (1 << (j + 1)))], n] += 0.5
    return states, h


def sz_q(states, length, q):
    """`S^z_q = (1 / sqrt(L)) sum_j e^{i q j} S^z_j`, a diagonal operator
    at the positions `j`."""
    scale = 1.0 / np.sqrt(length)
    return np.array([
        scale
        * sum(
            np.exp(1j * q * j) * (0.5 if (s >> j) & 1 else -0.5)
            for j in range(length)
        )
        for s in states
    ])


def chain_case(states, h, length, q):
    """The structure factor of `S^z_q` at zero temperature: its lines,
    their convolution at their positions, and its integral
    `<O_q^dag O_q>`, a third of the static structure factor of
    `spin_structure_factor` on the ground state."""
    e, v = np.linalg.eigh(h)
    ground = [n for n in range(e.size) if e[n] - e[0] <= DELTA]
    g = len(ground)
    operator = v.T @ (sz_q(states, length, q)[:, None] * v)
    lines = []
    total = 0.0
    for n in ground:
        for m in range(e.size):
            strength = abs(operator[m, n]) ** 2
            total += strength / g
            lines.append((e[m] - e[n], strength / g))
    lines = merged(lines)
    at = [
        sum(w * (ETA / np.pi) / ((x - at) ** 2 + ETA * ETA) for at, w in lines)
        for x, _ in lines
    ]
    return dict(lines=lines, at=at, norm=total)


def literal(x):
    """The shortest literal that round-trips."""
    return repr(float(x))


def show(name, case):
    """A case of conductivity: its scalars, its lines above `STRONG` and
    its regular conductivity on the grid, every line broadened."""
    print(f"== {name}")
    for key in ("tau", "s", "d_opt", "d_deg", "left", "right"):
        print(f"{key} {literal(case[key])}")
    strong = [line for line in case["lines"] if abs(line[1]) > STRONG]
    print(f"lines {len(case['lines'])}, above {STRONG:g}: {len(strong)}")
    for at, weight in strong:
        print(f"    ({literal(at)}, {literal(weight)}),")
    count = int(round(2.0 * RANGE / STEP)) + 1
    grid = [-RANGE + STEP * n for n in range(count)]
    print(f"sigma {count}")
    for omega in grid:
        value = sum(
            weight * (WIDTH / np.pi) / ((omega - at) ** 2 + WIDTH * WIDTH)
            for at, weight in case["lines"]
        )
        print(f"    {literal(value)},")


def main():
    # the ring of six spinless fermions, t = -1, V = 6
    length, t = 6, -1.0
    h, j, tau = spinless(length, t)
    case = at_zero(h, j, tau, float(length))
    show("spinless ring L = 6, N = 3, t = -1, zero temperature", case)

    # the Hubbard ring of four sites, U = 4, mu = U / 2, t = 1, V = 4
    h, j, tau = hubbard(4, 1.0, 4.0, 2.0)
    case = at_zero(h, j, tau, 4.0)
    show("Hubbard ring L = 4, U = 4, mu = 2, zero temperature", case)
    case = canonical(h, j, tau, 4.0, 5.0)
    show("Hubbard ring L = 4, U = 4, mu = 2, beta = 5, every state kept", case)

    # the open Heisenberg chain of eight sites
    length = 8
    states, h = heisenberg(length)
    for q in (0.0, np.pi / 2, np.pi):
        case = chain_case(states, h, length, q)
        print(f"== Heisenberg chain L = 8, q = {literal(q)}")
        print(f"norm {literal(case['norm'])}")
        print(f"lines {len(case['lines'])}")
        for (at, weight), value in zip(case["lines"], case["at"]):
            print(f"    ({literal(at)}, {literal(weight)}),")
        print(f"at {len(case['at'])}")
        for value in case["at"]:
            print(f"    {literal(value)},")
    return 0


if __name__ == "__main__":
    sys.exit(main())
