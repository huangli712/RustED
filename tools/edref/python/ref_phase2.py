#!/usr/bin/env python3
"""Reference values of the acceptance of the second phase of RustED.

Independent of RustED: numpy and scipy only. Every Hamiltonian is built
by hand, the spin ring by its flips, the Hubbard lattices by hops with
Jordan-Wigner signs in the order of the modes, and assembled in CSR form
by `assemble` of `ref_scale_table` (two passes, 32 bytes an entry at the
peak); the translations are handled through their orbits. Every Lanczos
recurrence keeps its basis and orthogonalizes each new vector against
it, and against the low states it deflates, twice. Run with the project
environment, from the root of the repository, one case at a time; a
case stays under 8 GiB:

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case ltlm
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case tpq
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case momentum2d
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case time_reversal
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case conductivity
    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_phase2.py --case conductivity_pi

The cases, the references of `tests/scale_phase2.rs`:

* `ltlm`: the low-temperature Lanczos correction on the `Sz = 0` sector
  of the ring of 22 spins `1/2`, 705,432 states, four low states kept
  and eight Gaussian start vectors of a Krylov space of 100, at
  `beta = 10` and `20`: the energy and the entropy, with the standard
  error of a delete-one jackknife over the start vectors.
* `tpq`: the reference of the canonical thermal pure quantum states is
  the value of `ltlm`: the same numbers with the window of the gate.
* `momentum2d`: the lowest eigenvalue of the block of the momentum
  `(0, 0)` of the `(4, 4)` sector of the Hubbard model on the `4 x 4`
  torus, 3,312,400 states, through the orbits of the two translations,
  and the dimension of the block, counted twice.
* `time_reversal`: the deviation `T H T^-1 - H` on the `(2, 2)` sector
  of the Hubbard model on the `4 x 3` torus under the flux `0.5`, and
  the one under the flux `0.25`, which breaks the symmetry.
* `conductivity`: on the block of the momentum `0` of the `(6, 6)`
  sector of the Hubbard ring of 12 sites, the ground state, `<tau>`, and
  `S = sum_m |J_0m|^2 / (E_m - E_0)` by the Krylov spectral measure of
  `J|0>` at growing dimensions, the Drude weight
  `D_opt = (<tau> / 2 - S) / V` and the two sides of the sum rule.
* `conductivity_pi`: the same on the block of the momentum `pi`, which
  holds the ground state of the ring; it is the block of the momentum
  zero of the translations `g` taken with the sign `(-1)^g`.

`--case check` runs the machinery against dense constructions on small
lattices before it is used. The output goes into `benches/log.md`.

Conventions shared with RustED: the mode of the spin `s` on the site
`n` is `2 n + s`; the site `(i, j)` of the `lx` by `ly` torus has the
index `ly i + j`; the chain is the ring of the sites `0 .. length - 1`;
the current is `dH / dA` and `tau` the kinetic energy of the bonds under
the Peierls substitution, a bond `(i, j)` taken from its site of the
smaller index carrying `t (e^{i phi} c^dag_i c_j + h.c.)`; on the square
lattice the flux sits in the Landau gauge, `f x` on a bond along `+y`
in the column `x` and `f lx y` on a bond along `+x` across the boundary
in the row `y`, `f = 2 pi flux`.
"""

import argparse
import resource
import time
from itertools import combinations

import numpy as np

from ref_orbits2d import by_traces
from ref_scale_e0 import heisenberg_states
from ref_scale_table import assemble


def peak():
    """The peak resident set of the process, in GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def clock(text, start):
    """A line on the seconds since `start` and the peak."""
    print(f"{text}: {time.time() - start:.1f} s, the peak {peak():.2f} GiB", flush=True)
    return time.time()


def spread(bits):
    """The bits of `bits`, kept in one position out of two from the least
    significant one: the mask of the modes of a spin over the sites."""
    x = np.asarray(bits, dtype=np.int64)
    x = (x | (x << 16)) & 0x0000FFFF0000FFFF
    x = (x | (x << 8)) & 0x00FF00FF00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x << 2)) & 0x3333333333333333
    return (x | (x << 1)) & 0x5555555555555555


def compact(bits):
    """The bits of `bits` one position out of two from the least
    significant one, the others dropped, put together: the mask of the
    occupied sites of a spin."""
    x = np.asarray(bits, dtype=np.int64) & 0x5555555555555555
    x = (x | (x >> 1)) & 0x3333333333333333
    x = (x | (x >> 2)) & 0x0F0F0F0F0F0F0F0F
    x = (x | (x >> 4)) & 0x00FF00FF00FF00FF
    x = (x | (x >> 8)) & 0x0000FFFF0000FFFF
    return (x | (x >> 16)) & 0x000000000000FFFF


class Hubbard:
    """The `(n, n)` sector of `sites` sites: the state of the index
    `n_up count + n_down` carries the occupation mask number `n_up` of
    the up electrons and the mask number `n_down` of the down ones, the
    masks being those of `n` occupied sites in the order of
    `itertools.combinations`; the mode of the spin `s` on the site `i`
    is `2 i + s`."""

    def __init__(self, sites, n):
        self.sites, self.n = sites, n
        self.chosen = np.array(list(combinations(range(sites), n)), dtype=np.int64)
        self.masks = (1 << self.chosen).sum(axis=1)
        self.where = np.full(1 << sites, -1, dtype=np.int64)
        self.where[self.masks] = np.arange(self.masks.size)
        self.count = self.masks.size
        self.size = self.count * self.count
        self.up, self.down = spread(self.masks), spread(self.masks) << 1
        self.states = (self.up[:, None] + self.down[None, :]).ravel()

    def index(self, mask):
        """The indices of the states of the occupations `mask`, the up
        electrons on the even bits and the down ones on the odd bits."""
        up, down = self.where[compact(mask)], self.where[compact(mask >> 1)]
        if (up < 0).any() or (down < 0).any():
            raise RuntimeError("a state outside the sector")
        return up * self.count + down

    def mask(self, index):
        """The occupations of the states of these indices."""
        return self.up[index // self.count] + self.down[index % self.count]

    def occupied(self, index):
        """The occupied sites, ascending, of the up and of the down
        electrons of the states of these indices."""
        return self.chosen[index // self.count], self.chosen[index % self.count]

    def diagonal(self, u):
        """The piece of the diagonal, `u` on a doubly occupied site."""
        states = self.states

        def piece(rows, cols, values, offset):
            if rows is None:
                return self.size
            diag = np.zeros(self.size)
            for site in range(self.sites):
                diag += u * ((states >> (2 * site)) & 1) * ((states >> (2 * site + 1)) & 1)
            span = slice(offset, offset + self.size)
            rows[span] = np.arange(self.size)
            cols[span] = np.arange(self.size)
            values[span] = diag
            return self.size

        return piece

    def hop(self, src, dst, amplitude=1.0):
        """The piece of `amplitude c^dag_dst c_src`, with the Jordan-Wigner
        signs in the order of the modes."""
        states = self.states

        def piece(rows, cols, values, offset):
            move = ((states >> src) & 1 == 1) & ((states >> dst) & 1 == 0)
            if rows is None:
                return int(move.sum())
            source = np.flatnonzero(move)
            target = states[source] ^ ((1 << src) | (1 << dst))
            span = slice(offset, offset + source.size)
            rows[span] = self.index(target)
            cols[span] = source
            below = np.bitwise_count(states[source] & ((1 << src) - 1)).astype(np.int64)
            below += np.bitwise_count(target & ((1 << dst) - 1)).astype(np.int64)
            values[span] = amplitude * np.where(below % 2 == 0, 1.0, -1.0)
            return source.size

        return piece


def dense(n, pieces, complex_amplitudes=False):
    """The dense matrix of pieces of the form `assemble` takes."""
    sizes = [f(None, None, None, 0) for f in pieces]
    total = sum(sizes)
    rows, cols = np.empty(total, dtype=np.int64), np.empty(total, dtype=np.int64)
    values = np.empty(total, dtype=np.complex128 if complex_amplitudes else np.float64)
    offset = 0
    for f, size in zip(pieces, sizes):
        f(rows, cols, values, offset)
        offset += size
    out = np.zeros((n, n), dtype=values.dtype)
    np.add.at(out, (rows, cols), values)
    return out


def bond(sector, one, other, amplitude):
    """The pieces of the hopping over a bond,
    `amplitude c^dag_one c_other + conj(amplitude) c^dag_other c_one`, for
    the two spins."""
    pieces = []
    for spin in (0, 1):
        (a, b) = (2 * one + spin, 2 * other + spin)
        pieces.append(sector.hop(b, a, amplitude))
        pieces.append(sector.hop(a, b, np.conj(amplitude)))
    return pieces


def ring_bonds(length):
    """The bonds of the ring, `(from, to, amplitude)`: the last one lies
    across the boundary and is taken from the site `0`."""
    return [(site, site + 1, 1.0) for site in range(length - 1)] + [(0, length - 1, 1.0)]


def torus_bonds(lx, ly, flux):
    """The bonds along `+x` and `+y` of the periodic torus, `(from, to,
    amplitude)`, the flux in the Landau gauge of RustED: the term
    `c^dag_from c_to` carries `f x` on a bond along `+y` in the column
    `x`, `- f x` on the one across the boundary, and `f lx y` on a bond
    along `+x` across the boundary in the row `y`."""
    f = 2 * np.pi * flux
    bonds = []
    for i in range(lx):
        for j in range(ly):
            here = ly * i + j
            east = ly * ((i + 1) % lx) + j
            north = ly * i + (j + 1) % ly
            across = np.exp(1j * f * lx * j)
            bonds.append((east, here, across) if i + 1 == lx else (here, east, 1.0))
            across = np.exp(-1j * f * i)
            ahead = np.exp(1j * f * i)
            bonds.append((north, here, across) if j + 1 == ly else (here, north, ahead))
    return [
        (a, b, phase.real if abs(phase.imag) < 1e-12 else phase) for a, b, phase in bonds
    ]


def orthogonal(vector, deflate):
    """`vector` off the rows of `deflate`, twice."""
    if deflate is not None and len(deflate):
        for _ in range(2):
            vector = vector - deflate.T @ (deflate @ vector)
    return vector


def ritz(alphas, betas):
    """The eigenpairs of the tridiagonal matrix of a Lanczos recurrence
    of `len(alphas)` steps."""
    matrix = np.diag(alphas)
    if len(alphas) > 1:
        matrix += np.diag(betas[: len(alphas) - 1], 1) + np.diag(betas[: len(alphas) - 1], -1)
    return np.linalg.eigh(matrix)


def recurse(matvec, start, most, deflate=None, converge=None):
    """The Lanczos recurrence from `start`: the basis is kept and every
    new vector is orthogonalized against it, and against the rows of
    `deflate`, twice. `converge(step, alphas, betas, basis)` is called
    every ten steps from the fortieth; a value of its own, not `None`,
    ends the recurrence and is returned in its turn."""
    basis = np.empty((most, start.size))
    v = orthogonal(np.array(start, dtype=np.float64), deflate)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        raise RuntimeError("a start vector without a component off the deflating ones")
    v /= norm
    previous = np.zeros_like(v)
    (beta, alphas, betas, value) = (0.0, [], [], None)
    for step in range(most):
        basis[step] = v
        w = matvec(v)
        alpha = float(v @ w)
        w = w - alpha * v - beta * previous
        active = basis[: step + 1]
        for _ in range(2):
            w = w - active.T @ (active @ w)
        w = orthogonal(w, deflate)
        alphas.append(alpha)
        beta = float(np.linalg.norm(w))
        if beta < 1e-12:
            break
        betas.append(beta)
        previous, v = v, w / beta
        if converge is not None and step + 1 >= 40 and (step + 1) % 10 == 0:
            value = converge(step + 1, alphas, betas, basis[: step + 1])
            if value is not None:
                break
    return alphas, betas, basis[: len(alphas)], value


def lowest(matvec, size, rng, most=300, tolerance=1e-10, deflate=None):
    """The lowest eigenpair of the symmetric `matvec` on the complement
    of the rows of `deflate`: `(energy, vector, steps, residual)`."""

    def converge(step, alphas, betas, basis):
        theta, vectors = ritz(alphas, betas)
        y = basis.T @ vectors[:, 0]
        residual = float(np.linalg.norm(matvec(y) - theta[0] * y))
        if residual <= tolerance:
            return theta[0], y, step, residual
        return None

    alphas, _, _, found = recurse(matvec, rng.normal(size=size), most, deflate, converge)
    if found is None:
        raise RuntimeError(f"no lowest state within the tolerance after {len(alphas)} steps")
    return found


def ring_elements(length, sector):
    """The translations by `0, 1, ...` sites of the ring: the index of
    the image of every state and the sign of it, the modes of the last
    site passing all the other occupied ones."""
    current = np.arange(sector.size, dtype=np.int64)
    sign = np.ones(sector.size, dtype=np.int8)
    elements = []
    for _ in range(length):
        elements.append((current.astype(np.int32), sign))
        mask = sector.mask(current)
        last = np.bitwise_count(mask >> (2 * (length - 1))).astype(np.int64)
        total = np.bitwise_count(mask).astype(np.int64)
        turned = ((mask << 2) | (mask >> (2 * length - 2))) & ((1 << (2 * length)) - 1)
        current = sector.index(turned)
        sign = sign * np.where(last * (total - last) % 2 == 0, 1, -1).astype(np.int8)
    return elements


def torus_elements(lx, ly, sector):
    """The `lx ly` translations `x^a y^b` of the torus: the index of the
    image of every state and the sign of it, the parity of the inversions
    among the images of the occupied modes in the order of the modes."""
    up, down = sector.occupied(np.arange(sector.size))
    elements = []
    for a in range(lx):
        for b in range(ly):
            image = np.array(
                [ly * ((i + a) % lx) + (j + b) % ly for i in range(lx) for j in range(ly)]
            )
            mask = np.zeros(sector.size, dtype=np.int64)
            parity = np.zeros(sector.size, dtype=np.int64)
            for sites, spin in ((up, 0), (down, 1)):
                moved = image[sites]
                for x in range(sector.n):
                    mask |= np.int64(1) << (2 * moved[:, x] + spin)
                    for y in range(x + 1, sector.n):
                        parity += moved[:, x] > moved[:, y]
            # the modes of the two spins interleave in the order of the
            # modes: an inversion for every pair of an up and a down
            # electron whose order, the up one first on a site they share,
            # the images reverse
            moved_up, moved_down = image[up], image[down]
            for x in range(sector.n):
                for y in range(sector.n):
                    before = up[:, x] <= down[:, y]
                    after = moved_up[:, x] <= moved_down[:, y]
                    parity += before != after
            found, sign = sector.index(mask).astype(np.int32), 1 - 2 * (parity & 1)
            elements.append((found, sign.astype(np.int8)))
    return elements


class Block:
    """The block of the momentum zero of the orbits of a group of
    translations on a sector: the orbits whose stabilizer acts with the
    sign `+1` only. `lift` scatters the coefficients of a block vector
    over the images of the orbits and `restrict` gathers a vector of the
    sector back; both use one slot a state."""

    def __init__(self, size, elements):
        images = [image for image, _ in elements]
        signs = [sign for _, sign in elements]
        least = images[0].copy()
        for image in images[1:]:
            least = np.minimum(least, image)
        self.reps, _ = np.unique(least, return_inverse=True)
        self.size, self.sector = None, size
        same = np.array([image[self.reps] == self.reps for image in images])
        minus = np.array([sign[self.reps] == -1 for sign in signs]) & same
        keep = ~minus.any(axis=0)
        self.kept = np.flatnonzero(keep)
        # the period of an orbit: the order of the group over its stabilizer
        self.period = (len(elements) // same.sum(axis=0))[keep]
        order = len(elements)
        state = np.array([image[self.reps] for image in images])[:, keep].ravel()
        sign = np.array([sign[self.reps] for sign in signs])[:, keep].ravel()
        orbit = np.tile(np.arange(self.kept.size), order)
        _, first = np.unique(state, return_index=True)
        (self.state, self.sign, self.orbit) = state[first], sign[first], orbit[first]
        self.size = self.kept.size

    def lift(self, x):
        u = np.zeros(self.sector)
        u[self.state] = self.sign * x[self.orbit] / np.sqrt(self.period[self.orbit])
        return u

    def restrict(self, u):
        gathered = np.bincount(self.orbit, weights=self.sign * u[self.state], minlength=self.size)
        return gathered / np.sqrt(self.period)


def block_defect(block, elements, matvec):
    """The largest of three defects: `T^dag T` off the identity, a group
    element off fixing the block, the Hamiltonian off leaving it."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=block.size)
    lifted = block.lift(x)
    defects = [float(np.linalg.norm(block.restrict(lifted) - x))]
    for image, sign in elements:
        moved = np.zeros(block.sector)
        moved[image] = sign * lifted
        defects.append(float(np.linalg.norm(moved - lifted)))
    acted = matvec(lifted)
    defects.append(float(np.linalg.norm(block.lift(block.restrict(acted)) - acted)))
    return max(defects)


def by_fixed_points(elements):
    """The dimension of the momentum zero: the traces of the elements
    over their order."""
    states = np.arange(elements[0][0].size)
    return sum(int(sign[image == states].sum()) for image, sign in elements) // len(elements)


def heisenberg_table(length, states):
    """The spin ring on its `Sz = 0` sector, in CSR form."""
    n = states.size

    def diagonal(rows, cols, values, offset):
        diag = np.zeros(n)
        for i in range(length):
            j = (i + 1) % length
            diag += np.where(((states >> i) & 1) == ((states >> j) & 1), 0.25, -0.25)
        if rows is not None:
            span = slice(offset, offset + n)
            rows[span] = np.arange(n)
            cols[span] = np.arange(n)
            values[span] = diag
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


def low_states(matvec, size, kept, rng, report=True):
    """The `kept` lowest states, each the lowest one in the complement of
    the ones before it: their energies and their vectors, the rows of an
    array."""
    energies, vectors = [], []
    for k in range(kept):
        deflate = np.array(vectors) if vectors else None
        energy, vector, steps, residual = lowest(matvec, size, rng, deflate=deflate)
        energies.append(energy)
        vectors.append(vector)
        if report:
            print(
                f"[ltlm] the low state {k}: E = {energy:.12f}, "
                f"residual {residual:.1e}, {steps} steps",
                flush=True,
            )
    return energies, np.array(vectors)


def ltlm(matvec, size, betas, energies, low, krylov, starts):
    """The low-temperature Lanczos correction: the part of the low states,
    the vectors `low` of the energies `energies`, is exact; the other
    states are estimated over the start vectors `starts`, isotropic in
    their average and already in the complement of the low states, in
    which the Krylov space of each is built. With `Z_kept` and `N_kept`
    the sums of the low states, `w_j` and `theta_j` the spectral measure
    of a start vector of unit norm and `Z_r = sum_j w_j e^{-beta (theta_j
    - E_ref)}`, `N_r = sum_j w_j theta_j e^{-beta (theta_j - E_ref)}`,
    `E_ref` the lowest of their energies and `M` their number,

    `Z = Z_kept + (size - M) / R sum_r Z_r`,  `N = N_kept + (size - M) / R sum_r N_r`,

    the energy `N / Z` and the entropy `ln Z + beta (N / Z - E_ref)`.
    The standard errors come from a delete-one jackknife over the start
    vectors. Returns `{beta: (energy, its error, entropy, its error)}`."""
    reference = energies[0]
    rows = []
    for drawn in starts:
        alphas, couplings, _, _ = recurse(matvec, drawn, krylov, deflate=low)
        theta, columns = ritz(alphas, couplings)
        rows.append((columns[0] ** 2, theta))
    samples = len(starts)
    results = {}
    for beta in betas:
        weights = np.exp(-beta * (np.array(energies) - reference))
        kept_z, kept_e = float(weights.sum()), float(weights @ energies)
        share = (size - len(energies)) / samples

        def sums(measure, theta):
            boltzmann = measure * np.exp(-beta * (theta - reference))
            return share * float(boltzmann.sum()), share * float(boltzmann @ theta)

        random = np.array([sums(measure, theta) for measure, theta in rows])

        def thermo(z, e):
            energy = e / z
            return energy, np.log(z) + beta * (energy - reference)

        energy, entropy = thermo(
            kept_z + random[:, 0].sum(), kept_e + random[:, 1].sum()
        )
        # a start vector left out: the others carry its share
        left = np.array(
            [
                thermo(
                    kept_z + samples / (samples - 1) * (random[:, 0].sum() - random[r, 0]),
                    kept_e + samples / (samples - 1) * (random[:, 1].sum() - random[r, 1]),
                )
                for r in range(samples)
            ]
        )
        spread = left - left.mean(axis=0)
        errors = np.sqrt((samples - 1) / samples * (spread**2).sum(axis=0))
        results[beta] = (energy, float(errors[0]), entropy, float(errors[1]))
    return results


# ------------------------------------------------------------------- cases


def case_ltlm(own):
    """`ltlm` and `tpq`: the ring of 22 spins at `beta = 10` and `20`."""
    start = time.time()
    (length, kept, samples, krylov, betas) = (22, 4, 8, 100, (10.0, 20.0))
    states = heisenberg_states(length)
    n = states.size
    matrix = heisenberg_table(length, states)
    matvec = lambda x: matrix @ x  # noqa: E731
    rng = np.random.default_rng(20261209)
    (x, y) = (rng.normal(size=n), rng.normal(size=n))
    defect = abs(y @ matvec(x) - x @ matvec(y)) / abs(y @ matvec(x))
    print(
        f"[ltlm] the Sz = 0 sector of the ring of {length} spins: {n} states, "
        f"{matrix.nnz} entries, one-sided Hermiticity defect {defect:.1e}",
        flush=True,
    )
    start = clock("[ltlm] the table", start)
    energies, low = low_states(matvec, n, kept, rng, report=own)
    starts = []
    for _ in range(samples):
        drawn = orthogonal(rng.normal(size=n), low)
        squared = float(drawn @ drawn)
        if own:
            print(
                f"[ltlm] a start vector: {squared:.6f} of its norm off the low states",
                flush=True,
            )
        starts.append(drawn)
    results = ltlm(matvec, n, betas, energies, low, krylov, starts)
    if own:
        clock("[ltlm] the recursion products", start)
    for beta in betas:
        (energy, error_e, entropy, error_s) = results[beta]
        print(
            f"[ltlm] beta = {beta:g}: energy {energy:.12f} +- {error_e:.3e}, "
            f"entropy {entropy:.12f} +- {error_s:.3e}",
            flush=True,
        )
    for beta in betas:
        (energy, _, _, _) = results[beta]
        print(
            f"[tpq] beta = {beta:g}: the energy of reference {energy:.12f}, "
            f"the window 5e-3 max(1, |E|) = {5e-3 * max(1.0, abs(energy)):.3e}",
            flush=True,
        )
    clock("[ltlm] the whole case", start)


def case_momentum2d():
    """The block `(0, 0)` of the `(4, 4)` sector of the `4 x 4` torus."""
    start = time.time()
    (lx, ly) = (4, 4)
    sector = Hubbard(lx * ly, 4)
    pieces = [sector.diagonal(4.0)]
    for one, other, amplitude in torus_bonds(lx, ly, 0.0):
        pieces += bond(sector, one, other, amplitude)
    matrix = assemble(sector.size, pieces)
    start = clock(
        f"[momentum2d] the sector: {sector.size} states, the table {matrix.nnz} entries", start
    )
    elements = torus_elements(lx, ly, sector)
    block = Block(sector.size, elements)
    start = clock("[momentum2d] the orbits", start)
    matvec = lambda u: matrix @ u  # noqa: E731
    rng = np.random.default_rng(11)
    (x, y) = (rng.normal(size=sector.size), rng.normal(size=sector.size))
    defect = abs(y @ matvec(x) - x @ matvec(y)) / abs(y @ matvec(x))
    invariance = block_defect(block, elements, matvec)
    print(
        f"[momentum2d] one-sided Hermiticity defect {defect:.1e}, "
        f"the defect of the block {invariance:.1e}",
        flush=True,
    )
    counted = by_traces(lx, ly, 4)
    print(
        f"[momentum2d] the dimension of the block (0, 0): {block.size} by the orbits, "
        f"{counted[0][0][0]} by the traces; {counted[1]} orbits, {counted[2]} states",
        flush=True,
    )
    act = lambda v: block.restrict(matvec(block.lift(v)))  # noqa: E731
    start = clock("[momentum2d] the checks", start)
    (energy, _, steps, residual) = lowest(act, block.size, rng, most=300)
    print(
        f"[momentum2d] the lowest eigenvalue of the block (0, 0), {block.size} states: "
        f"{energy:.12f}, residual {residual:.1e}, {steps} steps",
        flush=True,
    )
    clock("[momentum2d] the whole case", start)


def case_time_reversal():
    """`T H T^-1 - H` on the `(2, 2)` sector of the `4 x 3` torus."""
    start = time.time()
    (lx, ly) = (4, 3)
    sector = Hubbard(lx * ly, 2)
    states = sector.states
    # the up modes lie on the even bits and the down ones on the odd:
    # the reversal exchanges them
    even = int("01" * sector.sites, 2)
    flipped = sector.index(((states & (even << 1)) >> 1) + ((states & even) << 1))
    # the modes taken ascending: an up mode becomes the down mode of its
    # site, with the sign `-1` from `T c^dag_down T^-1 = - c^dag_up`, then
    # the images are put back in ascending order
    image = np.array([m + 1 if m % 2 == 0 else m - 1 for m in range(2 * sector.sites)])
    inversions = np.zeros(sector.size, dtype=np.int64)
    for m in range(2 * sector.sites):
        for k in range(m + 1, 2 * sector.sites):
            if image[m] > image[k]:
                inversions += ((states >> m) & 1) * ((states >> k) & 1)
    sign = np.where((sector.n + inversions) % 2 == 0, 1.0, -1.0)
    squares = sign * sign[flipped]
    print(
        f"[time_reversal] the (2, 2) sector of the {lx} by {ly} torus: {sector.size} states, "
        f"T^2 = {squares[0]:+.0f} on {int((squares == 1).sum())} of them",
        flush=True,
    )
    for flux in (0.5, 0.25):
        pieces = [sector.diagonal(4.0)]
        for one, other, amplitude in torus_bonds(lx, ly, flux):
            pieces += bond(sector, one, other, amplitude)
        h = dense(sector.size, pieces, complex_amplitudes=abs(flux - 0.5) > 1e-12)
        moved = h[np.ix_(flipped, flipped)] * sign[:, None] * sign[None, :]
        deviation = float(np.abs(moved.conj() - h).max())
        scale = float(np.abs(h).max())
        print(
            f"[time_reversal] the flux {flux:g}, {flux * lx * ly:g} flux quanta on {lx * ly} "
            f"plaquettes: the largest element of H {scale:.1f}, of T H T^-1 - H {deviation:.1e}",
            flush=True,
        )
    clock("[time_reversal] the whole case", start)


def case_conductivity(momentum=0):
    """The ground state, `<tau>` and the Drude weight of the block of the
    momentum `0` (`momentum = 0`) or `pi` (`momentum = 1`) of the `(6, 6)`
    sector of the ring of 12 sites."""
    tag, name = ("[conductivity_pi]", "pi") if momentum else ("[conductivity]", "0")
    start = time.time()
    (length, krylov) = (12, 300)
    sector = Hubbard(length, length // 2)
    symmetric, antisymmetric = [], []
    for one, other, _ in ring_bonds(length):
        for spin in (0, 1):
            (a, b) = (2 * one + spin, 2 * other + spin)
            # `c^dag_one c_other` and its conjugate: the hopping; their
            # difference over `i`: the current, oriented as the vector
            # potential orients the bond, by its displacement: the bond
            # across the boundary of the ring runs from the site `length
            # - 1` onto the site `0`
            symmetric += [sector.hop(b, a), sector.hop(a, b)]
            way = 1.0 if other - one == 1 else -1.0
            antisymmetric += [sector.hop(b, a, way), sector.hop(a, b, -way)]
    hopping = assemble(sector.size, symmetric)
    current = assemble(sector.size, antisymmetric)
    start = clock(f"{tag} the tables: {sector.size} states, {hopping.nnz} entries", start)
    elements = ring_elements(length, sector)
    # the block of the momentum `pi`: the block of the momentum zero of
    # the translations `g` taken with the sign `(-1)^g`
    if momentum:
        elements = [
            (image, sign * np.int8(1 - 2 * (g % 2)))
            for g, (image, sign) in enumerate(elements)
        ]
    block = Block(sector.size, elements)
    # the Hamiltonian: the hopping and `U` on a doubly occupied site
    doubly = np.zeros(sector.size)
    for site in range(length):
        doubly += ((sector.states >> (2 * site)) & 1) * ((sector.states >> (2 * site + 1)) & 1)
    diagonal = 4.0 * doubly
    hamiltonian = lambda u: hopping @ u + diagonal * u  # noqa: E731
    act = lambda v: block.restrict(hamiltonian(block.lift(v)))  # noqa: E731
    defect = block_defect(block, elements, hamiltonian)
    print(
        f"{tag} the block of the momentum {name}: {block.size} states, "
        f"{by_fixed_points(elements)} by the traces, the defect of the block {defect:.1e}",
        flush=True,
    )
    rng = np.random.default_rng(7)
    (energy, ground, steps, residual) = lowest(act, block.size, rng, most=200)
    lifted = block.lift(ground)
    whole = float(lifted @ hamiltonian(lifted))
    kinetic = -float(lifted @ (hopping @ lifted))
    image = block.restrict(current @ lifted)
    squared = float(image @ image)
    print(
        f"{tag} the ground state: E0 = {energy:.12f} (the Hamiltonian on the sector "
        f"{whole:.12f}), residual {residual:.1e}, {steps} steps",
        flush=True,
    )
    print(f"{tag} <tau> = {kinetic:.12f}, <J^2> = {squared:.9f}", flush=True)
    start = clock(f"{tag} the ground state", start)
    alphas, betas, _, _ = recurse(act, image, krylov, deflate=ground[None, :])
    for m in (40, 60, 80, 100, 120, 150, 200, 250, 300):
        if m > len(alphas):
            break
        (theta, vectors) = ritz(alphas[:m], betas[: m - 1])
        weights = squared * vectors[0] ** 2
        gap = theta - energy
        apart = np.abs(gap) > 1e-8
        s = float((weights[apart] / gap[apart]).sum())
        print(
            f"{tag} the dimension {m}: the measure sums to {weights.sum():.9f}, "
            f"S = {s:.9f}, D_opt = {(kinetic / 2 - s) / length:.9f}",
            flush=True,
        )
    # the two sides of the sum rule
    closed = np.pi * (kinetic - 2 * s) / length + 2 * np.pi * s / length
    print(
        f"{tag} pi <tau> / V = {np.pi * kinetic / length:.9f}, "
        f"2 pi D_opt + 2 pi S / V = {closed:.9f}",
        flush=True,
    )
    clock(f"{tag} the whole case", start)


# ------------------------------------------------------------------ checks


def check_tensors():
    """The hops against the Jordan-Wigner operators written as tensor
    products, on the rings of 3 and 4 sites."""
    for (sites, bonds) in ((3, ring_bonds(3)), (4, torus_bonds(2, 2, 0.0))):
        modes = 2 * sites
        eye, z = np.eye(2), np.diag([1.0, -1.0])
        lower = np.array([[0.0, 1.0], [0.0, 0.0]])

        def kron(factors):
            out = np.array([[1.0]])
            for factor in factors:
                out = np.kron(out, factor)
            return out

        annihilation = [kron([z] * j + [lower] + [eye] * (modes - j - 1)) for j in range(modes)]
        full = np.zeros((2**modes, 2**modes))
        for site in range(sites):
            (a, b) = (2 * site, 2 * site + 1)
            full += 4.0 * annihilation[a].T @ annihilation[a] @ annihilation[b].T @ annihilation[b]
        for one, other, amplitude in bonds:
            for spin in (0, 1):
                (a, b) = (2 * one + spin, 2 * other + spin)
                full += amplitude * annihilation[a].T @ annihilation[b]
                full += np.conj(amplitude) * annihilation[b].T @ annihilation[a]
        # the qubit of the mode `j` is the `j`-th factor, the first one
        # the most significant: the index of a state in the order of the
        # tensor product is its bitmask read backwards
        order = [int(f"{state:0{modes}b}"[::-1], 2) for state in range(2**modes)]
        full = full[np.ix_(order, order)]
        for n in (1, sites // 2):
            sector = Hubbard(sites, n)
            pieces = [sector.diagonal(4.0)]
            for one, other, amplitude in bonds:
                pieces += bond(sector, one, other, amplitude)
            kept = sector.states
            error = float(np.abs(dense(sector.size, pieces) - full[np.ix_(kept, kept)]).max())
            if error > 1e-12:
                raise RuntimeError(
                    f"the hops of {sites} sites differ from the tensor products by {error:.1e}"
                )
    print(
        "the hops agree with the Jordan-Wigner tensor products on the rings of 3 and 4 sites",
        flush=True,
    )


def check_blocks():
    """The blocks against their dimensions by the traces, on a ring and on
    two small tori."""
    for (length, n) in ((6, 3),):
        sector = Hubbard(length, n)
        pieces = [sector.diagonal(4.0)]
        for one, other, _ in ring_bonds(length):
            pieces += bond(sector, one, other, 1.0)
        matrix = dense(sector.size, pieces)
        elements = ring_elements(length, sector)
        block = Block(sector.size, elements)
        defect = block_defect(block, elements, lambda u: matrix @ u)
        if block.size != by_fixed_points(elements) or defect > 1e-12:
            raise RuntimeError(
                f"the ring of {length} sites: {block.size} states, "
                f"{by_fixed_points(elements)} by the traces, defect {defect:.1e}"
            )
        print(
            f"the block of the momentum 0 of the ({n}, {n}) sector of the ring of {length} sites: "
            f"{block.size} states, the defect {defect:.1e}",
            flush=True,
        )
    for (lx, ly, n) in ((2, 2, 1), (3, 3, 2)):
        sector = Hubbard(lx * ly, n)
        pieces = [sector.diagonal(4.0)]
        for one, other, amplitude in torus_bonds(lx, ly, 0.0):
            pieces += bond(sector, one, other, amplitude)
        matrix = dense(sector.size, pieces)
        elements = torus_elements(lx, ly, sector)
        block = Block(sector.size, elements)
        defect = block_defect(block, elements, lambda u: matrix @ u)
        counted = by_traces(lx, ly, n)[0][0][0]
        if block.size != counted or defect > 1e-12:
            raise RuntimeError(
                f"the torus {lx}x{ly}: {block.size} states, {counted} by the traces, "
                f"defect {defect:.1e}"
            )
        print(
            f"the block (0, 0) of the ({n}, {n}) sector of the torus {lx}x{ly}: "
            f"{block.size} states, the defect {defect:.1e}",
            flush=True,
        )


def check_ltlm():
    """The correction against the exact spectrum on a small ring: the low
    states the lowest two eigenvectors, the start vectors all the other
    ones, an orthonormal basis of the complement, which makes the trace
    estimate exact."""
    (length, kept) = (12, 2)
    states = heisenberg_states(length)
    n = states.size
    matrix = heisenberg_table(length, states).toarray()
    matvec = lambda x: matrix @ x  # noqa: E731
    values, vectors = np.linalg.eigh(matrix)
    energies, low = low_states(matvec, n, kept, np.random.default_rng(5), report=False)
    if max(abs(energies[k] - values[k]) for k in range(kept)) > 1e-9:
        raise RuntimeError(f"the low states {energies} against the exact {values[:kept]}")
    starts = [vectors[:, k] for k in range(kept, n)]
    results = ltlm(matvec, n, (5.0, 20.0), energies, low, n, starts)
    for beta, (energy, _, entropy, _) in results.items():
        weights = np.exp(-beta * (values - values[0]))
        exact = (weights @ values) / weights.sum()
        exact_s = np.log(weights.sum()) + beta * (exact - values[0])
        if abs(energy - exact) > 1e-9 or abs(entropy - exact_s) > 1e-9:
            raise RuntimeError(
                f"beta = {beta}: {energy:.12f} against {exact:.12f}, "
                f"{entropy:.12f} against {exact_s:.12f}"
            )
    print(
        "the correction meets the exact spectrum on the ring of 12 sites, "
        "its start vectors the eigenvectors of the complement",
        flush=True,
    )


def case_check():
    start = time.time()
    check_tensors()
    check_blocks()
    check_ltlm()
    clock("[check] the whole case", start)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--case",
        choices=(
            "ltlm",
            "tpq",
            "momentum2d",
            "time_reversal",
            "conductivity",
            "conductivity_pi",
            "check",
        ),
        required=True,
    )
    case = parser.parse_args().case
    if case == "check":
        case_check()
    elif case == "ltlm":
        case_ltlm(own=True)
    elif case == "tpq":
        case_ltlm(own=False)
    elif case == "momentum2d":
        case_momentum2d()
    elif case == "time_reversal":
        case_time_reversal()
    elif case == "conductivity":
        case_conductivity()
    else:
        case_conductivity(momentum=1)


if __name__ == "__main__":
    main()
