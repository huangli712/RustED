#!/usr/bin/env python3
"""The reference of the Lanczos impurity solver from dense diagonalization.

`tests/fixtures/dmft_lanczos.json` holds the Matsubara Green's function
and the occupations of the single impurity Anderson model on a star bath
of eight levels per spin: eighteen modes and `2 ** 18 = 262144` states,
`U = 4`, `mu = 2`, `beta = 20`, the levels `-1.75 .. 1.75` by `0.5`
with the weights of a semicircle of radius `2`, on the first thirty-two
Matsubara points; the largest block holds 15,876 states.
`tests/fixtures/dmft_lanczos_six.json` holds the same for six levels per
spin, fourteen modes and 16384 states, the levels `-1.25 .. 1.25` by
`0.5`, the weights of a semicircle of radius `1.5`, the largest block of
1,225 states.

The model is treated block by block, the blocks the sectors of the
particle numbers of the two spins (the largest holds 15,876 states),
with dense real linear algebra: every block is reduced by Householder,
`H = Q T Q^T`, and the sum over the states of a block reached by a mode
is a banded solve in the tridiagonal basis, exact and without an
eigenvector. The Green's function is
the Lehmann sum over the states of weight at least `1e-10`, both
weights at the origin, which is what a solver that keeps exactly those
states sums:

    G_ab(z) = (1 / Z_K) sum_p w_p sum_q [
        <p|c_a|q><q|c_b^dag|p> / (z - (E_q - E_p))
      + <p|c_b^dag|q><q|c_a|p> / (z + E_q - E_p) ],

the states `q` running over every state of the blocks the creation and
the annihilation of the modes send the block of `p` to. The occupation
is checked against the number operator in the eigenbasis of every
block.

The case `check` runs the same block code on a bath of four levels with
every state an origin and compares it with the Lehmann sum `(w_m + w_n)`
written on the whole Fock space of the model, with the Jordan-Wigner
sign carried across the two spins.

Run with the project environment, from the root of the repository:

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_dmft_lanczos.py --case check
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_dmft_lanczos.py --case write

`--case write` takes about two hours; `--case write --levels 6` writes
the fixture of six levels per spin instead, in three seconds.
"""

import argparse
import json
import os
import pathlib
import time

# on the machine of the repository the default count of threads of
# OpenBLAS, eighteen on a processor of two kinds of cores, makes the
# Householder reduction four times slower than eight threads; the
# variable has to be set before NumPy loads the library
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import lapack

FIXTURES = pathlib.Path(__file__).resolve().parents[3] / "tests" / "fixtures"

U = 4.0
MU = 2.0
BETA = 20.0
POINTS = 32
THRESHOLD = 1e-10


def levels(count):
    """The energies and the weights of `count` bath levels: a semicircle
    of radius `count / 4` sampled at the centers of `count` equal
    intervals; six levels give `-1.25 .. 1.25` by `0.5`, eight levels
    `-1.75 .. 1.75`."""
    half = count / 4.0
    step = 2.0 * half / count
    energy = np.array([-half + step * (k + 0.5) for k in range(count)])
    weight = np.sqrt(half**2 - energy**2)
    return energy, weight / weight.sum()


def annihilate(size):
    """The annihilation operators of `size` orbitals on their Fock space
    of `2 ** size` states, the Jordan-Wigner sign of the orbitals of a
    smaller index."""
    dim = 1 << size
    table = [bin(state).count("1") for state in range(dim)]
    operators = []
    for orbital in range(size):
        rows, cols, values = [], [], []
        for state in range(dim):
            if state >> orbital & 1:
                rows.append(state ^ (1 << orbital))
                cols.append(state)
                values.append(-1.0 if table[state & ((1 << orbital) - 1)] % 2 else 1.0)
        operators.append(sp.csr_matrix((values, (rows, cols)), shape=(dim, dim)))
    return operators


def states(size):
    """The states of `size` orbitals by particle number."""
    table = [[] for _ in range(size + 1)]
    for state in range(1 << size):
        table[bin(state).count("1")].append(state)
    return table


def matsubara(beta, points):
    """The first `points` Matsubara frequencies of the fermions."""
    return 1j * np.pi * (2.0 * np.arange(points) + 1.0) / beta


class Model:
    """The single impurity Anderson model on a star bath: per spin the
    impurity orbital `0` and the bath orbitals `1 ..`, the blocks the
    sectors of the particle numbers of the two spins, the spin `up` the
    first index. The two spins are treated as independent fermions: the
    operators of the model conserve the number of each."""

    def __init__(self, count, u, mu):
        self.count, self.u, self.mu = count, u, mu
        self.size = count + 1
        self.energy, self.weight = levels(count)
        self.one = np.diag(np.concatenate(([0.0], self.energy)))
        self.one[0, 1:] = self.one[1:, 0] = np.sqrt(self.weight)
        # the bath levels are measured from the chemical potential, which
        # shifts the impurity level only: `mu = U / 2` is half filling
        self.one[0, 0] -= mu
        self.c = annihilate(self.size)
        self.table = states(self.size)
        # the one-body Hamiltonian on the Fock space of a spin
        dim = 1 << self.size
        self.many = sp.csr_matrix((dim, dim))
        for i in range(self.size):
            for j in range(self.size):
                if self.one[i, j]:
                    self.many += self.one[i, j] * (self.c[i].T @ self.c[j])

    def basis(self, nup, ndown):
        """The states of the two spins of the block `(nup, ndown)`."""
        return np.array(self.table[nup]), np.array(self.table[ndown])

    def hamiltonian(self, nup, ndown):
        """The Hamiltonian of the block, a sparse real matrix."""
        iup, idn = self.basis(nup, ndown)
        one = self.many
        kinetic = sp.kron(one[iup][:, iup], sp.identity(len(idn)), format="csr")
        kinetic += sp.kron(sp.identity(len(iup)), one[idn][:, idn], format="csr")
        repulsion = self.u * np.array(
            [(a & 1) * (b & 1) for a in iup for b in idn], dtype=float
        )
        return kinetic + sp.diags(repulsion, format="csr")

    def neighbour(self, block, mode, more):
        """The block the impurity mode of the spin `mode` (`0` for `up`,
        `1` for `down`) sends the block to by its annihilation, or by
        its creation with `more`; `None` when that block is empty."""
        counts = list(block)
        counts[mode] += 1 if more else -1
        if not 0 <= counts[mode] <= self.size:
            return None
        return tuple(counts)

    def operator(self, block, mode, more):
        """The annihilation operator of the impurity orbital of the spin
        `mode` from the block to the block its annihilation sends it to,
        the creation by `more` (its transpose), rows the states reached."""
        first, second = self.basis(*block)
        if mode == 1:
            first, second = second, first
        reached = np.array(self.table[block[mode] + (1 if more else -1)])
        if more:
            change = self.c[0][np.ix_(first, reached)].T.tocsr()
        else:
            change = self.c[0][np.ix_(reached, first)]
        other = sp.identity(len(second))
        if mode == 0:
            return sp.kron(change, other, format="csr")
        return sp.kron(other, change, format="csr")

    def number(self, block, mode, columns):
        """`<p | n_mode | p>` for the columns `p` of eigenvectors of the
        block."""
        iup, idn = self.basis(*block)
        if mode == 0:
            flag = np.array([a & 1 for a in iup for _ in idn], dtype=float)
        else:
            flag = np.array([b & 1 for _ in iup for b in idn], dtype=float)
        return np.einsum("ip,i,ip->p", columns, flag, columns)


def lowest(model):
    """The lowest eigenvalue of every block."""
    found = {}
    for nup in range(model.size + 1):
        for ndown in range(model.size + 1):
            h = model.hamiltonian(nup, ndown)
            if h.shape[0] <= 256:
                found[(nup, ndown)] = float(sla.eigvalsh(h.toarray())[0])
            else:
                value = spla.eigsh(h, k=1, which="SA", tol=1e-12, return_eigenvectors=False)
                found[(nup, ndown)] = float(value[0])
    return found


def reduce(h):
    """The Householder reduction `H = Q T Q^T` of the dense symmetric
    `h`, which it overwrites: the compact reflectors, the matrix and
    `tau`, the diagonal `d` and the off-diagonal `e` of `T`."""
    c, d, e, tau, info = lapack.dsytrd(h, lower=0, overwrite_a=1)
    assert info == 0, info
    return c, d, e, tau


def reflect(vectors, c, tau, transpose):
    """`Q x` for every column `x` of `vectors`, or `Q^T x` with
    `transpose`: the elementary reflectors of the reduction applied one
    after another. With the upper triangle reduced `Q = H(n-1) ... H(1)`
    and the reflector `i` acting on the first `i` components,
    `v = (c[:i-1, i], 1)`: LAPACK keeps the unit of the upper case in the
    last component, the one of the superdiagonal."""
    x = np.array(vectors, dtype=float, order="F")
    n = c.shape[0]
    order = range(n - 1, 0, -1) if transpose else range(1, n)
    for i in order:
        v = np.empty(i)
        v[-1] = 1.0
        v[:-1] = c[: i - 1, i]
        x[:i] -= tau[i - 1] * np.outer(v, v @ x[:i])
    return x


def resolvent(d, e, zeta, rhs):
    """`(zeta - T)^-1 rhs` for the tridiagonal `(d, e)` and the complex
    `zeta`: a banded complex system."""
    band = np.zeros((3, len(d)), dtype=complex)
    band[0, 1:] = -e
    band[1] = zeta - d
    band[2, :-1] = -e
    return sla.solve_banded(
        (1, 1),
        band,
        np.array(rhs, dtype=complex),
        check_finite=False,
        overwrite_ab=True,
        overwrite_b=True,
    )


def solve(model, beta, points, threshold):
    """The Matsubara Green's function of the two spins on the first
    `points` frequencies and their occupations, summed over the states
    of weight at least `threshold` (every state with zero), and the
    occupations by the number operator; the weights and the bookkeeping
    of the origins follow.

    Every block is reduced by Householder, `H = Q T Q^T`: no eigenvector
    of a block reached is formed, the sum over its states is a banded
    solve in the tridiagonal basis,
    `sum_q |<q|c|p>|^2 / (zeta - E_q) = (Q^T c |p>)^T (zeta - T)^-1
    (Q^T c |p>)`. The modes of the two spins end in different blocks,
    so the function is diagonal in the spin."""
    clock = time.time()
    floors = lowest(model)
    ground = min(floors.values())
    window = -np.log(threshold) / beta if threshold > 0.0 else np.inf
    sources = [block for block, energy in floors.items() if energy - ground < window]

    def size(block):
        return len(model.table[block[0]]) * len(model.table[block[1]])

    sources.sort(key=lambda block: (size(block), block))
    print(f"the ground state at {ground:.12f}", flush=True)
    print(f"{len(sources)} blocks hold an origin: {sources}", flush=True)

    # the channels of every source, and every block they reach
    channels = {}
    needed = set(sources)
    for block in sources:
        for mode in (0, 1):
            for more in (False, True):
                target = model.neighbour(block, mode, more)
                if target is not None:
                    channels[(block, mode, more)] = target
                    needed.add(target)
    by_target = {}
    for (source, mode, more), target in channels.items():
        by_target.setdefault(target, []).append((source, mode, more))

    # the origins of every source: the lowest eigenvectors of its
    # tridiagonal form brought back by `Q`
    origins = {}
    for block in sources:
        c, d, e, tau = reduce(model.hamiltonian(*block).toarray(order="F"))
        energies = sla.eigh_tridiagonal(d, e, eigvals_only=True, check_finite=False)
        weight = np.exp(-beta * (energies - ground))
        kept = np.flatnonzero(weight >= threshold) if threshold > 0.0 else np.arange(len(energies))
        _, vectors = sla.eigh_tridiagonal(
            d, e, select="i", select_range=(0, kept[-1]), check_finite=False
        )
        columns = reflect(vectors[:, kept], c, tau, transpose=False)
        number = [float(model.number(block, mode, columns) @ weight[kept]) for mode in (0, 1)]
        origins[block] = (energies[kept], weight[kept], columns, number)
        print(
            f"block {block}: {len(energies)} states, {len(kept)} origins, "
            f"the lowest at {energies[0]:.6f}, {time.time() - clock:.1f} s",
            flush=True,
        )
        del c, vectors

    # every block reached, once, as the target of the channels ending in it
    partition = sum(float(origin[1].sum()) for origin in origins.values())
    # the Matsubara points and one point far away, for the sum rule `z G -> 1`
    z = np.concatenate([matsubara(beta, points), [1e6 * (1.0 + 1j)]])
    green = np.zeros((points + 1, 2, 2), dtype=complex)
    occupation = np.zeros(2)
    for target in sorted(needed, key=lambda block: (size(block), block)):
        c, d, e, tau = reduce(model.hamiltonian(*target).toarray(order="F"))
        for source, mode, more in by_target.get(target, []):
            energies, weight, columns, _ = origins[source]
            image = reflect(
                model.operator(source, mode, more) @ columns, c, tau, transpose=True
            )
            for p, energy in enumerate(energies):
                w = weight[p] / partition
                column = image[:, p]
                if not more:
                    occupation[mode] += w * float(column @ column)
                for k in range(points + 1):
                    # `z - (E_q - E_p)` by the creation, `z + E_q - E_p` by the annihilation
                    zeta = z[k] + energy if more else energy - z[k]
                    value = w * (column @ resolvent(d, e, zeta, column))
                    green[k, mode, mode] += value if more else -value
        print(
            f"block {target}: {len(d)} states as a target of "
            f"{len(by_target.get(target, []))} channels, {time.time() - clock:.1f} s",
            flush=True,
        )
        del c

    direct = np.sum([origin[3] for origin in origins.values()], axis=0) / partition
    tail = [abs(z[-1] * green[-1, a, a] - 1.0) for a in (0, 1)]
    green = green[:-1]
    kept = sum(len(origin[0]) for origin in origins.values())
    print(f"the partition function of the origins {partition:.12f}", flush=True)
    print(f"{kept} origins in {len(origins)} blocks", flush=True)
    print(f"the occupations {occupation[0]:.12f} and {occupation[1]:.12f}", flush=True)
    print(f"by the number operator {direct[0]:.12f} and {direct[1]:.12f}", flush=True)
    print(f"|z G - 1| at z = 1e6 (1 + i) {tail[0]:.3e} and {tail[1]:.3e}", flush=True)
    print(f"{time.time() - clock:.1f} s in all", flush=True)
    return green, occupation, direct, tail, (origins, partition, ground)


def textbook(model, beta, points):
    """The Lehmann sum `(w_m + w_n)` on the whole Fock space of the
    model, `2 ** (2 size)` states, the Jordan-Wigner sign carried across
    the two spins: the orbitals of `up` then those of `down`."""
    size, count = model.size, model.count
    operators = annihilate(2 * size)
    dim = 1 << (2 * size)

    def dense(operator):
        return operator.toarray()

    impurity = (operators[0], operators[size])
    h = np.zeros((dim, dim))
    for offset, imp in ((0, impurity[0]), (size, impurity[1])):
        for k in range(size):
            orbital = operators[offset + k]
            energy = model.energy[k - 1] if k else -model.mu
            h += energy * dense(orbital.T @ orbital)
            if k:
                hopping = np.sqrt(model.weight[k - 1]) * (
                    dense(orbital.T @ imp) + dense(imp.T @ orbital)
                )
                h += hopping
    h += model.u * dense(impurity[0].T @ impurity[0] @ impurity[1].T @ impurity[1])
    energies, vectors = sla.eigh(h)
    weight = np.exp(-beta * (energies - energies[0]))
    partition = weight.sum()
    z = matsubara(beta, points)
    green = np.zeros((points, 2, 2), dtype=complex)
    changes = [vectors.T @ dense(imp) @ vectors for imp in impurity]
    for k in range(points):
        pole = z[k] - (energies[None, :] - energies[:, None])
        for a in (0, 1):
            for b in (0, 1):
                kernel = (weight[:, None] + weight[None, :]) * changes[a] * changes[b]
                green[k, a, b] = (kernel / pole).sum() / partition
    occupation = [
        float(weight @ (change * change).sum(axis=0)) / partition for change in changes
    ]
    return green, occupation


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=("check", "write"), required=True)
    parser.add_argument("--levels", type=int, choices=(6, 8), default=8)
    args = parser.parse_args()
    case = args.case

    if case == "check":
        # the reflectors of the reduction against the tridiagonal form
        dim = 240
        a = np.random.default_rng(7).standard_normal((dim, dim))
        h = np.asfortranarray(a + a.T)
        c, d, e, tau = reduce(h.copy(order="F"))
        # `Q^T H Q` against the tridiagonal form: the two directions
        y = reflect(h, c, tau, True)
        form = reflect(y.T, c, tau, True).T
        tridiagonal = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
        gap = abs(form - tridiagonal).max() / abs(h).max()
        # and `Q` brings it back
        back = abs(reflect(y, c, tau, False) - h).max() / abs(h).max()
        print(f"Q^T H Q against T {gap:.3e}, Q Q^T H against H {back:.3e}")
        assert max(gap, back) <= 1e-14, (gap, back)
        # a bath of four levels at half filling: every state an origin
        model = Model(4, U, 0.0)
        green, occupation, direct, tail, _ = solve(model, BETA, POINTS, 0.0)
        exact, number = textbook(model, BETA, POINTS)
        gap = float(abs(green - exact).max())
        print(f"every state an origin: the Green's function against `(w_m + w_n)` {gap:.3e}")
        print(f"the occupations against it {abs(occupation - number).max():.3e}")
        print(f"the occupations by the number operator {abs(occupation - direct).max():.3e}")
        assert gap <= 1e-12, gap
        assert abs(occupation - number).max() <= 1e-12
        assert abs(occupation - direct).max() <= 1e-12
        assert max(tail) <= 1e-5, tail
        # a few states left out: the two agree again once they are summed
        green, occupation, direct, tail, _ = solve(model, BETA, POINTS, 1e-6)
        gap = abs(green - exact).max()
        print(f"the states above 1e-6 left out: against `(w_m + w_n)` {gap:.3e}")
        assert abs(occupation - direct).max() <= 1e-12
        assert max(tail) <= 1e-5, tail
        return

    model = Model(args.levels, U, MU)
    green, occupation, direct, tail, (origins, partition, ground) = solve(
        model, BETA, POINTS, THRESHOLD
    )
    assert abs(occupation - direct).max() <= 1e-12, abs(occupation - direct).max()
    assert max(tail) <= 1e-5, tail
    data = {
        "model": {
            "levels": [[float(e), float(w)] for e, w in zip(model.energy, model.weight)],
            "u": U,
            "mu": MU,
            "beta": BETA,
        },
        "points": POINTS,
        "threshold": THRESHOLD,
        "origins": sum(len(origin[0]) for origin in origins.values()),
        "partition": partition,
        "ground": ground,
        "blocks": [
            [nup, ndown, len(origins[(nup, ndown)][0])] for (nup, ndown) in sorted(origins)
        ],
        "g_iw": [
            [
                [float(green[k, a, b].real), float(green[k, a, b].imag)]
                for b in (0, 1)
            ]
            for k in range(POINTS)
            for a in (0, 1)
        ],
        "occupations": [float(value) for value in occupation],
        "sum_rule": [float(value) for value in tail],
    }
    name = "dmft_lanczos.json" if args.levels == 8 else "dmft_lanczos_six.json"
    fixture = FIXTURES / name
    fixture.write_text(json.dumps(data) + "\n")
    print(f"wrote {fixture}")


if __name__ == "__main__":
    main()
