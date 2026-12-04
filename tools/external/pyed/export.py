#!/usr/bin/env python3
#
# Project : RustED (风荷)
# File    : tools/external/pyed/export.py
# Author  : Li Huang (email: huangli at caep.cn)
# Purpose : write the imaginary time one-, two- and three-time Green's
#           functions of the Hubbard atom with two bath sites, the
#           benchmark of PyED, into
#           tests/fixtures/external/pyed_hubbard_atom_two_bathsites.json
#
# Usage: export.py COMMIT CHECKSUM
#
# The benchmark benchmark/hubbard_atom_two_bathsites/calc.py drives PyED
# through TRIQS, which is not installed here. Its class
# TriqsExactDiagonalization only turns TRIQS operators into sparse
# matrices and leaves every calculation to SparseExactDiagonalization,
# so this script builds the same sparse matrices with
# SparseMatrixCreationOperators and calls that class along the lines of
# the methods set_g2_tau, set_g3_tau and set_g4_tau, on uniform grids of
# the sizes of the meshes of the benchmark.
#
# The points of the outer planes (a time zero) and of the equal-time
# planes of the two- and three-time functions are left out: the time
# ordering does not define them.
#
# Every case carries two checks of its multi-time functions: the largest
# distance to a direct evaluation of their definition, on a sample of
# the points, and, without interaction, the largest distance to the
# product of one-time functions that the Wick theorem makes of them.

import json
import pathlib
import sys

# no bytecode cache is written into the reference source
sys.dont_write_bytecode = True

import numpy as np

here = pathlib.Path(__file__).resolve().parent
root = here.parents[2]
sys.path.insert(0, str(here / "src"))

from pyed.CubeTetras import CubeTetras
from pyed.SparseExactDiagonalization import SparseExactDiagonalization
from pyed.SparseMatrixFockStates import SparseMatrixCreationOperators

# the parameters of calc.py: the inverse temperature, the hybridization
# of the atom with the bath sites 1 and 2, their levels and the chemical
# potential; the interaction of calc.py is zero
beta, v1, v2, epsilon1, epsilon2, mu = 2.0, 2.0, 5.0, 0.0, 4.0, 2.0
cases = [
    ("hubbard_atom_two_bathsites", 0.0),
    ("hubbard_atom_two_bathsites_u2.6", 2.6),
]

# the points of the meshes of calc.py: 50 of the one-time mesh, 10 of
# the Matsubara mesh and 20 of every axis of the multi-time meshes
ntau_g, niw, ntau = 50, 10, 20

# the points of one call of the Lehmann sums, and the number of the
# points of the comparison with the direct evaluation
block, sample = 256, 96

# the spin of a mode in the order of the fundamental operators of calc.py
up, do = 0, 1

# a mode is `2 * site + spin`
operators = SparseMatrixCreationOperators(6)
cdag = operators.c_dag
c = [op.getH() for op in cdag]


def number(site, spin):
    """The occupation `c^dag c` of a mode."""
    mode = 2 * site + spin
    return cdag[mode] @ c[mode]


def hamiltonian(u):
    """The Hamiltonian of calc.py: the chemical potential on the atom (the site 0), the levels of the bath sites (1 and 2), the repulsion on the atom and its hybridization with the bath sites."""
    atom = number(0, up) + number(0, do)
    bath1 = number(1, up) + number(1, do)
    bath2 = number(2, up) + number(2, do)
    hybridization = 0.0 * operators.I
    for site, v in ((1, v1), (2, v2)):
        for spin in (up, do):
            bath = 2 * site + spin
            hybridization = hybridization + v * (
                cdag[spin] @ c[bath] + cdag[bath] @ c[spin]
            )
    return (
        -mu * atom
        + epsilon1 * bath1
        + epsilon2 * bath2
        + u * (number(0, up) @ number(0, do))
        + hybridization
    )


def three_time(ed, tau, ops):
    """`<T O1(t1) O2(t2) O3(t3) O4(0)>` on the grid `tau`, filled as set_g4_tau does: every tetrahedron of CubeTetras takes the function of PyED for the times in decreasing order, the operators in the matching order and the sign of the permutation."""
    values = np.full((ntau, ntau, ntau), np.nan, dtype=complex)
    for index, taus, perm, sign in CubeTetras(tau):
        i1, i2, i3 = index
        inside = (i1 != i2) & (i2 != i3) & (i1 != i3) & (i1 > 0) & (i2 > 0) & (i3 > 0)
        i1, i2, i3 = i1[inside], i2[inside], i3[inside]
        ordered = taus[:, inside][perm]
        for start in range(0, len(i1), block):
            window = slice(start, start + block)
            values[i1[window], i2[window], i3[window]] = (
                sign
                * ed.get_timeordered_three_tau_greens_function(
                    ordered[:, window], [ops[k] for k in perm + [3]]
                )
            )
    return values


def two_time(ed, tau, ops):
    """`<T O1(t1) O2(t2) O3(0)>` on the grid `tau`, filled as set_g3_tau does: the two triangles of SquareTriangles."""
    values = np.full((ntau, ntau), np.nan, dtype=complex)
    i1, i2 = np.meshgrid(np.arange(ntau), np.arange(ntau), indexing="ij")
    for later, perm, sign in ((i1 > i2, [0, 1], 1), (i1 < i2, [1, 0], -1)):
        a, b = i1[later], i2[later]
        inside = (a > 0) & (b > 0)
        a, b = a[inside], b[inside]
        ordered = np.vstack([tau[a], tau[b]])[perm]
        for start in range(0, len(a), block):
            window = slice(start, start + block)
            values[a[window], b[window]] = sign * (
                ed.get_timeordered_two_tau_greens_function(
                    ordered[:, window], [ops[k] for k in perm + [2]]
                )
            )
    return values


def definition(ed, ops, times):
    """`<T O1(t1) ... O_k(t_k) O_{k+1}(0)>` straight from its definition at the points `times`: the operators by decreasing time with the sign of their permutation, every operator carrying the evolution of its own time."""
    energies = ed.E
    evolved = [
        np.asarray(ed.U.T.conjugate() @ np.asarray(op.todense()) @ ed.U) for op in ops
    ]
    weights = np.exp(-beta * energies)
    found = []
    for row in times:
        order = np.argsort(-row, kind="stable")
        sign = (-1) ** sum(
            order[a] > order[b] for a in range(len(order)) for b in range(a + 1, len(order))
        )
        product = evolved[-1]
        for position in order[::-1]:
            evolution = np.exp(-row[position] * (energies[None, :] - energies[:, None]))
            product = (evolved[position] * evolution) @ product
        found.append(sign * np.sum(weights * np.diag(product)) / ed.Z)
    return np.array(found)


def rows(values, indices):
    """The points of a multi-time function on the grid: their indices and the value."""
    found = values[tuple(indices.T)]
    return [
        list(map(int, index)) + [float(value.real), float(value.imag)]
        for index, value in zip(indices, found)
    ]


def case(name, u):
    """One case: the parameters, the spectrum, the checks and the functions."""
    ed = SparseExactDiagonalization(hamiltonian(u), beta)
    tau_g = np.arange(ntau_g) * beta / ntau_g
    tau = np.arange(ntau) * beta / ntau
    ns = np.arange(-(niw // 2), niw // 2)

    # the mode 0, its creation operator, and their product `c c^dag`
    one, pair, trio = (
        [c[0], cdag[0]],
        [c[0], cdag[0], c[0], cdag[0]],
        [c[0], cdag[0], c[0] @ cdag[0]],
    )
    g_tau = ed.get_tau_greens_function_component(tau_g, *one)
    g_iwn = ed.get_frequency_greens_function_component(
        1j * np.pi * (2 * ns + 1) / beta, *one, -1.0
    )
    g4, g3 = three_time(ed, tau, pair), two_time(ed, tau, trio)

    # the points of pairwise distinct non-zero times alone are defined
    indices4 = np.argwhere(~np.isnan(g4))
    indices3 = np.argwhere(~np.isnan(g3))
    assert len(indices4) == (ntau - 1) * (ntau - 2) * (ntau - 3)
    assert len(indices3) == (ntau - 1) * (ntau - 2)
    assert all(len(set(index)) == 3 and min(index) > 0 for index in indices4)
    assert all(len(set(index)) == 2 and min(index) > 0 for index in indices3)

    # the direct evaluation of the definition on a sample of the points
    chosen = indices4[:: max(len(indices4) // sample, 1)]
    direct4 = float(
        np.max(np.abs(g4[tuple(chosen.T)] - definition(ed, pair, tau[chosen])))
    )
    chosen = indices3[:: max(len(indices3) // sample, 1)]
    direct3 = float(
        np.max(np.abs(g3[tuple(chosen.T)] - definition(ed, trio, tau[chosen])))
    )

    # without interaction the Wick theorem makes a product of `g`
    wick = None
    if u == 0.0:
        t1, t2, t3 = (tau[indices4[:, axis]] for axis in range(3))
        arguments = np.concatenate([t1 - t2, t3, t1, t3 - t2])
        negative = arguments < 0
        arguments[negative] += beta
        one_time = ed.get_tau_greens_function_component(arguments, *one)
        one_time[negative] *= -1.0
        g12, g_third, g_first, g32 = np.split(one_time, 4)
        wick = float(
            np.max(np.abs(g4[tuple(indices4.T)] - (g12 * g_third - g_first * g32)))
        )

    return {
        "name": name,
        "U": u,
        "beta": beta,
        "v1": v1,
        "v2": v2,
        "epsilon1": epsilon1,
        "epsilon2": epsilon2,
        "mu": mu,
        "ground_energy": float(ed.E0),
        "spectrum": [float(e) for e in ed.E + ed.E0],
        "partition_function": float(ed.Z),
        "free_energy": float(ed.get_free_energy()),
        "occupations": [
            float(np.real(ed.get_expectation_value(number(site, up) + number(site, do))))
            for site in range(3)
        ],
        "double_occupancy": float(
            np.real(ed.get_expectation_value(number(0, up) @ number(0, do)))
        ),
        "tau_g": [float(t) for t in tau_g],
        "g_tau": [[float(g.real), float(g.imag)] for g in g_tau],
        "ns": [int(n) for n in ns],
        "g_iwn": [[float(g.real), float(g.imag)] for g in g_iwn],
        "tau": [float(t) for t in tau],
        "g4": {"points": rows(g4, indices4), "direct": direct4, "wick": wick},
        "g3": {"points": rows(g3, indices3), "direct": direct3},
    }


def main():
    commit, checksum = sys.argv[1], sys.argv[2]
    document = {
        "meta": {
            "tool": "pyed",
            "repository": "https://github.com/HugoStrand/pyed",
            "commit": commit,
            "archive_sha256": checksum,
            "path": (
                "SparseExactDiagonalization, which the benchmark drives through "
                "TRIQS; TRIQS is not installed, the sparse matrices are built with "
                "SparseMatrixCreationOperators instead"
            ),
            "conventions": {
                "index": "mode = 2 * site + spin, spin 0 = up and 1 = down",
                "hamiltonian": (
                    "-mu n_A + epsilon1 n_B + epsilon2 n_C + U n_up n_down "
                    "+ V1 (c^dag_A c_B + h.c.) + V2 (c^dag_A c_C + h.c.) for each "
                    "spin, the atom A being the site 0"
                ),
                "g_tau": (
                    "g(tau) = -<T c(tau) c^dag(0)> of the mode 0 at "
                    "tau_i = i beta / 50, i = 0..49; tau = 0 holds the limit from above"
                ),
                "g_iwn": "the Matsubara indices -5..4 of the same function",
                "g4": (
                    "<T c(t1) c^dag(t2) c(t3) c^dag(0)> of the mode 0 at "
                    "tau_i = i beta / 20, on the points of pairwise distinct "
                    "non-zero times: (i, j, k, Re, Im)"
                ),
                "g3": (
                    "<T c(t1) c^dag(t2) (c c^dag)(0)> on the same grid, on the "
                    "points of distinct non-zero times: (i, j, Re, Im)"
                ),
                "time_ordering": (
                    "the operators by decreasing time with the sign of their "
                    "permutation and no further sign"
                ),
                "checks": (
                    "the largest distance of the multi-time functions to a direct "
                    "evaluation of their definition on a sample of the points, and, "
                    "without interaction, to the product "
                    "g(t1 - t2) g(t3) - g(t1) g(t3 - t2) of the Wick theorem"
                ),
            },
        },
        "cases": [case(name, u) for name, u in cases],
    }
    path = root / "tests/fixtures/external/pyed_hubbard_atom_two_bathsites.json"
    path.write_text(json.dumps(document) + "\n")
    print(f"wrote {path}: {len(document['cases'])} cases")
    for entry in document["cases"]:
        print(
            f"  {entry['name']}: g4 {len(entry['g4']['points'])} points, "
            f"direct {entry['g4']['direct']:.2e}, wick {entry['g4']['wick']}; "
            f"g3 {len(entry['g3']['points'])} points, direct {entry['g3']['direct']:.2e}"
        )


if __name__ == "__main__":
    main()
