#!/usr/bin/env python3
"""The reference Green's function on the contour of RustED.

`tests/fixtures/contour.json` holds what the tests of
`ContourGreen::component` compare with, computed by the definition of
the function and by nothing else:

    G_c(z_1, z_2) = -i Tr[rho T_c c_a(z_1) c_b^dag(z_2)],
    c(z) = e^{i z H} c e^{-i z H},

on the Hubbard dimer `t = 0.5`, `U = 1`, `mu = 0.3` at `beta = 5`, its
four modes numbered `2 site + spin`, the spin up first. The states are
the sixteen occupations of the Fock space, the annihilation operators
carry the Jordan-Wigner signs, the Hamiltonian is a dense real
symmetric matrix,

    H = t sum_sigma (c^dag_{0 sigma} c_{1 sigma} + h.c.)
        + U sum_i n_{i up} n_{i down} - mu N,

the form of `hubbard_chain`. No spectral formula enters.

`e^{i z H}` is taken through the eigendecomposition of `H`, as the
explicit matrix it is, in the basis where `H` is diagonal and the
energies are counted from the ground state. So that no large number
appears, the trace of a pair of points is written with the later point
`z_l`, the earlier one `z_e` and `dz = z_l - z_e`,

    Tr[rho c_a(z_l) c_b^dag(z_e)]
        = Tr[c_a D(-i dz) c_b^dag D(-beta + i dz)] / Z,

`D(x) = e^{x H}`: the exponential `e^{tau_l H}` of the later point
would grow, and it is merged with `e^{-beta H}` of the thermal seam
into `D(-beta + i dz)`, whose real part `-(beta - tau_l) - tau_e` never
exceeds zero, as the real part `-(tau_l - tau_e)` of `D(-i dz)`.

Run with the project environment, from the root of the repository:

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_contour.py --case check
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_contour.py --case write

`check` compares the function with the definition evaluated at 40
digits by `mpmath`, without any arrangement: `e^{i z H}` and `e^{-i z H}`
as they are, in the Fock basis, the energies unshifted and nothing
merged; and with the greater, the lesser and the Matsubara functions,
each taken by its own definition, through the identities between them,
within `1e-12`.
`write` writes the fixture: the channels `(0, 0)` and `(0, 2)` among the
modes, the nine pairs of branches and three pairs of points each, the
values as `[re, im]` in the order of the channels.
"""

import argparse
import json
import pathlib

import mpmath as mp
import numpy as np
import scipy.linalg as sla

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "contour.json"
)

# the dimer and its temperature
SITES, T, U, MU, BETA = 2, 0.5, 1.0, 0.3, 5.0
# the channels among the modes
CHANNELS = [[0, 0], [0, 2]]
# the pairs of points on every pair of branches: three pairs of real
# times `t`, negative ones among them, and three pairs of imaginary
# times `tau` in `[0, beta]`, a point taking its value from the list of
# its branch
REAL = [[0.3, 1.1], [-0.7, 0.4], [4.9, -1.3]]
IMAGINARY = [[0.3, 1.1], [3.6, 4.4], [4.9, 2.2]]
BRANCHES = ["Forward", "Backward", "Imaginary"]


def points(branch1, branch2):
    """The three pairs of points of a pair of branches, the times of the
    imaginary branch in `[0, beta]`."""
    lists = (REAL, IMAGINARY)
    return [
        [
            lists[branch1 == "Imaginary"][k][0],
            lists[branch2 == "Imaginary"][k][1],
        ]
        for k in range(len(REAL))
    ]


def annihilate(n_modes, mode):
    """The annihilation operator of the `mode` on the `2 ** n_modes`
    occupations: a mode is annihilated with the sign of the occupied
    modes below it, the Jordan-Wigner sign."""
    dim = 1 << n_modes
    c = np.zeros((dim, dim))
    for state in range(dim):
        if (state >> mode) & 1:
            sign = (-1) ** bin(state & ((1 << mode) - 1)).count("1")
            c[state ^ (1 << mode), state] = sign
    return c


def hamiltonian(n_sites, t, u, mu):
    """The Hubbard chain of RustED, a chain of `n_sites` sites."""
    n_modes = 2 * n_sites
    c = [annihilate(n_modes, mode) for mode in range(n_modes)]
    n = [x.T @ x for x in c]
    h = np.zeros((1 << n_modes, 1 << n_modes))
    for site in range(n_sites):
        h -= mu * (n[2 * site] + n[2 * site + 1])
        h += u * n[2 * site] @ n[2 * site + 1]
        if site + 1 < n_sites:
            for spin in range(2):
                here, there = c[2 * site + spin], c[2 * (site + 1) + spin]
                h += t * (here.T @ there + there.T @ here)
    return h


def later(branch1, time1, branch2, time2):
    """Whether the first point lies later on the contour than the second
    one: the backward branch is walked towards the smaller times, the
    two other branches towards the larger arguments, and every point of
    the imaginary branch lies after every point of a real one."""
    if branch1 == branch2:
        return time1 < time2 if branch1 == "Backward" else time1 > time2
    return BRANCHES.index(branch1) > BRANCHES.index(branch2)


def point(branch, time):
    """The complex time of a point of the contour."""
    return -1j * time if branch == "Imaginary" else time + 0.0j


class Dimer:
    """The dimer diagonalized: the energies counted from the ground
    state and the annihilation operators of the modes in the eigenbasis,
    where the exponentials of `H` are diagonal matrices."""

    def __init__(self):
        self.h = hamiltonian(SITES, T, U, MU)
        assert np.allclose(self.h, self.h.T)
        energy, vectors = sla.eigh(self.h)
        self.energy = energy - energy[0]
        self.z = np.exp(-BETA * self.energy).sum()
        n_modes = 2 * SITES
        self.c = [vectors.T @ annihilate(n_modes, mode) @ vectors for mode in range(n_modes)]

    def decay(self, x):
        """The diagonal matrix `D(x) = e^{x H}` of the eigenbasis, every
        exponent of the calls below with a real part not above zero."""
        return np.diag(np.exp(x * self.energy))

    def greater(self, a, b, t):
        """`G^>(t) = -i Tr[rho c_a(t) c_b^dag]`."""
        trace = np.trace(self.c[a] @ self.decay(-1j * t) @ self.c[b].T @ self.decay(-BETA + 1j * t))
        return -1j * trace / self.z

    def lesser(self, a, b, t):
        """`G^<(t) = +i Tr[rho c_b^dag c_a(t)]`."""
        trace = np.trace(self.c[b].T @ self.decay(1j * t) @ self.c[a] @ self.decay(-BETA - 1j * t))
        return 1j * trace / self.z

    def matsubara(self, a, b, tau):
        """`G(tau) = -Tr[rho c_a(tau) c_b^dag]`, `tau` in `(0, beta]`,
        with `c(tau) = e^{tau H} c e^{-tau H}`."""
        trace = np.trace(self.c[a] @ self.decay(-tau) @ self.c[b].T @ self.decay(-(BETA - tau)))
        return -trace / self.z

    def contour(self, a, b, branch1, time1, branch2, time2):
        """`G_c(z_1, z_2)` by the definition, the exponentials arranged
        as told in the docstring of the module."""
        for (branch, time) in ((branch1, time1), (branch2, time2)):
            assert branch != "Imaginary" or 0.0 <= time <= BETA, (branch, time)
        assert (branch1, time1) != (branch2, time2), "the same point twice"
        (z1, z2) = (point(branch1, time1), point(branch2, time2))
        if later(branch1, time1, branch2, time2):
            (first, second, sign, dz) = (self.c[a], self.c[b].T, -1j, z1 - z2)
        else:
            (first, second, sign, dz) = (self.c[b].T, self.c[a], 1j, z2 - z1)
        trace = np.trace(first @ self.decay(-1j * dz) @ second @ self.decay(-BETA + 1j * dz))
        return sign * trace / self.z

class Exact:
    """The definition at 40 digits, by `mpmath`: `c(z) = e^{i z H} c
    e^{-i z H}` with the two exponentials taken as they are, the density
    matrix `e^{-beta H} / Z`, in the Fock basis with the energies
    unshifted and nothing merged, so that the arrangement of `Dimer` is
    checked against the definition and not against another arrangement.
    """

    def __init__(self):
        n_modes = 2 * SITES
        self.dim = 1 << n_modes
        with mp.workdps(40):
            self.h = mp.matrix(hamiltonian(SITES, T, U, MU).tolist())
            rho = mp.expm(-BETA * self.h)
            self.rho = rho / sum(rho[i, i] for i in range(self.dim))
            self.c = [mp.matrix(annihilate(n_modes, mode).tolist()) for mode in range(n_modes)]
        # the exponentials of a point, taken once
        self.exponentials = {}

    def exponential(self, z):
        """`e^{i z H}` and `e^{-i z H}` of the complex time `z`."""
        if z not in self.exponentials:
            with mp.workdps(40):
                time = mp.mpc(z.real, z.imag)
                self.exponentials[z] = (
                    mp.expm(1j * time * self.h),
                    mp.expm(-1j * time * self.h),
                )
        return self.exponentials[z]

    def contour(self, a, b, branch1, time1, branch2, time2):
        """`-i Tr[rho T_c c_a(z_1) c_b^dag(z_2)]`, literally: the operator
        of the later point on the left, the exchange giving a minus
        sign."""
        (z1, z2) = (point(branch1, time1), point(branch2, time2))
        if later(branch1, time1, branch2, time2):
            (first, second, sign, zl, ze) = (self.c[a], self.c[b].T, -1j, z1, z2)
        else:
            (first, second, sign, zl, ze) = (self.c[b].T, self.c[a], 1j, z2, z1)
        (forward, back) = self.exponential(zl)
        (forward_e, back_e) = self.exponential(ze)
        with mp.workdps(40):
            product = self.rho * (forward * first * back) * (forward_e * second * back_e)
            value = sign * sum(product[i, i] for i in range(self.dim))
        return complex(value)


def check(dimer, exact):
    """The arrangement against the definition at 40 digits, and the
    identities between the branches, each side by its own definition."""
    worst = {"the definition at 40 digits": 0.0, "the ends of the contour": 0.0,
             "the Matsubara branch": 0.0, "the antiperiodicity": 0.0,
             "the real branches": 0.0}
    for (a, b) in CHANNELS:

        def g(*point_):
            return dimer.contour(a, b, *point_)

        for branch1 in BRANCHES:
            for branch2 in BRANCHES:
                for (time1, time2) in points(branch1, branch2):
                    args = (branch1, time1, branch2, time2)
                    worst["the definition at 40 digits"] = max(
                        worst["the definition at 40 digits"],
                        abs(g(*args) - exact.contour(a, b, *args)))
        times = [-2.3, -0.8, 0.0, 0.6, 1.9]
        for t in times:
            for branch in ("Forward", "Backward"):
                value = g(branch, t, "Imaginary", 0.0) - dimer.lesser(a, b, t)
                worst["the ends of the contour"] = max(worst["the ends of the contour"], abs(value))
            for value in (
                g("Forward", t, "Imaginary", BETA) + dimer.greater(a, b, t),
                g("Imaginary", 0.0, "Forward", t) - dimer.greater(a, b, -t),
                g("Imaginary", BETA, "Forward", t) + dimer.lesser(a, b, -t),
            ):
                worst["the ends of the contour"] = max(worst["the ends of the contour"], abs(value))
        # `G(x)` of the Matsubara axis on `-beta < x < beta` through the
        # contour: `-i G(-i max(x, 0), -i max(-x, 0))`
        def matsubara(x):
            return -1j * g("Imaginary", max(x, 0.0), "Imaginary", max(-x, 0.0))

        taus = [0.0, 0.9, 2.7, 4.3, 5.0]
        for tau1 in taus:
            for tau2 in taus:
                if tau1 == tau2:
                    continue
                if tau1 > tau2:
                    expected = 1j * dimer.matsubara(a, b, tau1 - tau2)
                else:
                    expected = -1j * dimer.matsubara(a, b, BETA + tau1 - tau2)
                value = g("Imaginary", tau1, "Imaginary", tau2) - expected
                worst["the Matsubara branch"] = max(worst["the Matsubara branch"], abs(value))
        for x in (0.4, 1.7, 3.9):
            value = matsubara(x) - dimer.matsubara(a, b, x)
            worst["the antiperiodicity"] = max(worst["the antiperiodicity"], abs(value))
            value = matsubara(x - BETA) + dimer.matsubara(a, b, x)
            worst["the antiperiodicity"] = max(worst["the antiperiodicity"], abs(value))
        for (t1, t2) in ((1.3, -0.6), (-0.4, 2.1)):
            gap = t1 - t2
            # the time-ordered values of the two real branches
            ordered = dimer.greater(a, b, gap) if t1 > t2 else dimer.lesser(a, b, gap)
            reverse = dimer.lesser(a, b, gap) if t1 > t2 else dimer.greater(a, b, gap)
            for value in (
                g("Forward", t1, "Forward", t2) - ordered,
                g("Backward", t1, "Backward", t2) - reverse,
                g("Forward", t1, "Backward", t2) - dimer.lesser(a, b, gap),
                g("Backward", t1, "Forward", t2) - dimer.greater(a, b, gap),
            ):
                worst["the real branches"] = max(worst["the real branches"], abs(value))
    for name, value in worst.items():
        print("  %-24s %.3e" % (name, value))
        assert value < 1e-12, (name, value)


def write(dimer):
    """The fixture: every channel on every pair of branches and points."""
    cases = []
    for branch1 in BRANCHES:
        for branch2 in BRANCHES:
            for (time1, time2) in points(branch1, branch2):
                values = []
                for (a, b) in CHANNELS:
                    value = dimer.contour(a, b, branch1, time1, branch2, time2)
                    values.append([float(value.real), float(value.imag)])
                cases.append({"branches": [branch1, branch2], "times": [time1, time2],
                              "values": values})
    data = {"t": T, "u": U, "mu": MU, "beta": BETA, "channels": CHANNELS, "cases": cases}
    FIXTURE.write_text(json.dumps(data) + "\n")
    moduli = [abs(complex(*value)) for case in cases for value in case["values"]]
    print("write: %d cases, %d values, the modulus from %.3e to %.3f" % (
        len(cases), len(moduli), min(moduli), max(moduli)))
    print("  %s" % FIXTURE)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", choices=["check", "write"], required=True)
    args = parser.parse_args()
    dimer = Dimer()
    if args.case == "check":
        check(dimer, Exact())
    else:
        write(dimer)


if __name__ == "__main__":
    main()
