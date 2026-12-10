#!/usr/bin/env python
"""Reference data of the core-level photoemission for the tests of RustED.

Run with the project environment::

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_xps.py

Writes ``tests/fixtures/xps.json``: the photoemission of two models, the
lines by a dense diagonalization and an explicit Lehmann sum of numpy,
``I(Omega) = sum_c sum_n p_n sum_f |<f| c |n>|^2 L(Omega - edge - E_f +
E_n)``, the channels ``c`` summed incoherently:

- ``hubbard``: a ring of two Hubbard sites, the hopping ``t = 1`` on
  each of its two bonds, ``U = 4``, ``mu = 0``, at ``beta = 5``, a
  valence electron removed by the four operators ``c_{j sigma}``: the
  initial states hold two electrons, the final ones one; the lines under
  a Gaussian of the standard deviation ``0.2``, the edge ``0.5``;
- ``siam``: the impurity of the case ``spectra_siam`` of
  ``edrixs_ref.py``, an ``s`` valence orbital holding one electron over
  a full ``p`` core shell, at its 300 K, a core electron removed by the
  six operators ``c_a`` of the core spin orbitals: the initial states
  ``v^1 c^6``, the final ones ``v^0 c^5`` and ``v^1 c^5``. The one-body
  and two-body matrices and the Fock bases are those of
  ``edrixs.model_siam``, in the basis of the complex spherical harmonics;
  the removals are built by bit arithmetic and checked against the
  transition operators of EDRIXS. The lines under a Lorentzian of the
  half width ``0.2``, the edge ``16``: the states with a core hole lie
  below the initial ones in this model, the core level of ``-16`` being
  shallower than the Coulomb energy of the full shell, and the edge puts
  the level back. The sum over the six channels is the same in any basis
  of the core shell.

The line shape is evaluated on a grid of a quarter of the step of the
case and sampled at its points. The lines are merged at equal positions
and written too, with their total weight, which is ``<c^dag c>_T`` summed
over the channels.
"""

import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np

import edrixs

ROOT = Path(__file__).resolve().parents[3] / 'tests' / 'fixtures'

COMMAND = 'tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_xps.py'

# the Slater integrals of the case `spectra_siam` of edrixs_ref.py:
# F0_vv, F0_vc, G1_vc, F0_cc, F2_cc
SIAM_INTEGRALS = [3.0, 1.5, 0.8, 4.0, 2.0]

# the spin orbitals of the core shell in the orbital list of the model
CORE = range(2, 8)

CONVENTIONS = {
    'lines': 'I(Omega) = sum_c sum_n p_n sum_f |<f| c |n>|^2 L(Omega - edge - E_f + E_n), the channels c of the removals summed incoherently, p_n the Boltzmann weights of the initial eigenstates, E the absolute eigenvalues; lines: [position, weight] merged at equal positions (1e-9), their weight the total intensity of the line',
    'hubbard': "a ring of two Hubbard sites, the spin s of the site i the orbital 2 i + s: the hopping t (c^dag_i c_j + c^dag_j c_i) on each of the two bonds (0, 1) and (1, 0), U on a doubly occupied site, - mu per electron; the initial states of two electrons, the final ones of one; the removals c_{j sigma}; a Gaussian exp(-x^2 / 2 sigma^2) / (sigma sqrt(2 pi))",
    'siam': "edrixs.model_siam(('s', 'p'), 0, v_noccu = 1, imp_mat = 0.5 I, slater = (F0_vv, F0_vc, G1_vc, F0_cc, F2_cc), c_level = -16, c_soc = 0.5): the initial states v^1 c^6 by emat_i and umat_i, the final ones v^0 c^5 and v^1 c^5 by emat_n and umat_n, the Fock states of EDRIXS with the orbital 0 the lowest bit, the removal c_a of a core spin orbital of the sign (-1)^k, k the occupied orbitals below; the removals of the six core spin orbitals, their sum the same in the real spherical harmonics of RustED; a Lorentzian (eta / pi) / (x^2 + eta^2)",
    'grid': 'the grid of the step 0.01 from the lowest to the highest line of a weight above 1e-12 of the largest, 1 on either side; the line shape on a grid of a quarter of the step, sampled at the points of the grid',
}


def removal(target, source, orbital):
    """The matrix ``<t| c_orbital |s>`` of the removal of the electron
    of ``orbital`` between the Fock states ``source`` (the columns) and
    ``target`` (the rows), their integer encodings holding the orbital 0
    in the lowest bit: the sign is ``(-1)^k``, ``k`` the occupied
    orbitals below, as EDRIXS counts them."""
    place = {state: i for i, state in enumerate(target)}
    bit = 1 << orbital
    matrix = np.zeros((len(target), len(source)))
    for column, state in enumerate(source):
        if state & bit:
            row = place[state ^ bit]
            matrix[row, column] = (-1.0) ** (state & (bit - 1)).bit_count()
    return matrix


def lines(h_initial, h_final, removals, beta, edge):
    """The lines ``[edge + E_f - E_n, p_n |<f| c |n>|^2]`` of the
    channels ``removals``, by the dense diagonalization of the two
    Hamiltonians."""
    energies_n, vectors_n = np.linalg.eigh(h_initial)
    energies_f, vectors_f = np.linalg.eigh(h_final)
    weights = np.exp(-beta * (energies_n - energies_n.min()))
    weights = weights / weights.sum()
    found = []
    for c in removals:
        amplitudes = vectors_f.conj().T @ c @ vectors_n
        strength = np.abs(amplitudes) ** 2 * weights[None, :]
        for f, n in zip(*np.nonzero(strength > 0.0)):
            found.append([edge + energies_f[f] - energies_n[n], strength[f, n]])
    return found


def merged(found, tolerance=1e-9):
    """The lines within ``tolerance`` of a position as one of the summed
    weight, by position."""
    out = []
    for position, weight in sorted(found):
        if out and abs(position - out[-1][0]) <= tolerance:
            out[-1][1] += weight
        else:
            out.append([position, weight])
    return out


def broaden(found, omega, shape):
    """The lines under the line shape ``shape`` on the grid ``omega``:
    evaluated on a grid of a quarter of its step and sampled at its
    points."""
    step = omega[1] - omega[0]
    fine = omega[0] + np.arange(4 * (len(omega) - 1) + 1) * (step / 4.0)
    total = np.zeros_like(fine)
    for position, weight in found:
        total += weight * shape(fine - position)
    return total[::4]


def gaussian(sigma):
    """The Gaussian of the standard deviation ``sigma``, of unit integral."""
    return lambda x: np.exp(-x**2 / (2.0 * sigma**2)) / (sigma * np.sqrt(2.0 * np.pi))


def lorentzian(eta):
    """The Lorentzian of the half width ``eta``, of unit integral."""
    return lambda x: (eta / np.pi) / (x**2 + eta**2)


def grid(found, step=0.01, margin=1.0):
    """The grid of ``step`` from the lowest to the highest line of a
    weight above ``1e-12`` of the largest, ``margin`` on either side."""
    largest = max(weight for _, weight in found)
    carried = [position for position, weight in found if weight > 1e-12 * largest]
    count = int(np.ceil((max(carried) - min(carried) + 2.0 * margin) / step))
    return np.linspace(min(carried) - margin, max(carried) + margin, count + 1)


def hubbard_ring(sites, hopping, u, mu):
    """The Hubbard ring on all of its Fock states, the spin ``s`` of the
    site ``i`` the orbital ``2 i + s``: the hopping
    ``t (c^dag_i c_j + c^dag_j c_i)`` on the bonds ``(j, (j + 1) %
    sites)``, ``u`` on a doubly occupied site and ``- mu`` per electron,
    the Jordan-Wigner signs by bit arithmetic."""
    states = list(range(1 << (2 * sites)))
    place = {state: i for i, state in enumerate(states)}
    h = np.zeros((len(states), len(states)))
    for column, state in enumerate(states):
        h[column, column] += -mu * state.bit_count()
        for site in range(sites):
            if state & (1 << (2 * site)) and state & (1 << (2 * site + 1)):
                h[column, column] += u
        for site in range(sites):
            other = (site + 1) % sites
            for spin in range(2):
                a, b = 2 * site + spin, 2 * other + spin
                for down, up in ((a, b), (b, a)):
                    if state >> down & 1 and not (state >> up & 1):
                        # `c_down`, then `c^dag_up`
                        first = state ^ (1 << down)
                        sign = (-1.0) ** ((state & ((1 << down) - 1)).bit_count()
                                          + (first & ((1 << up) - 1)).bit_count())
                        h[place[first ^ (1 << up)], column] += hopping * sign
    return states, h


def case_hubbard():
    """The ring of two Hubbard sites, a valence electron removed."""
    sites, hopping, u, mu, beta, edge, sigma = 2, 1.0, 4.0, 0.0, 5.0, 0.5, 0.2
    states, h = hubbard_ring(sites, hopping, u, mu)
    initial = [i for i, s in enumerate(states) if s.bit_count() == 2]
    final = [i for i, s in enumerate(states) if s.bit_count() == 1]
    source, target = ([states[i] for i in initial], [states[i] for i in final])
    removals = [removal(target, source, 2 * site + spin)
                for site in range(sites) for spin in range(2)]
    found = lines(h[np.ix_(initial, initial)], h[np.ix_(final, final)], removals, beta, edge)
    omega = grid(found)
    return {
        'omega': omega.tolist(),
        'intensity': broaden(found, omega, gaussian(sigma)).tolist(),
        'lines': merged(found),
        'edge': edge,
        'beta': beta,
        'hopping': hopping,
        'u': u,
        'mu': mu,
        'sigma': sigma,
    }


def siam_definition():
    """The definition of the impurity, as `get_ops` of EDRIXS takes it:
    the one-body and two-body matrices and the bases of the initial and
    of the intermediate states, the transition matrices."""
    model = edrixs.model_siam(('s', 'p'), 0, v_noccu=1, imp_mat=np.eye(2) * 0.5,
                              slater=(SIAM_INTEGRALS, SIAM_INTEGRALS),
                              c_level=-16.0, c_soc=0.5)
    return model[:7]


def states_of(spec):
    """The integer encodings of the Fock states of the specification
    ``spec``, in the order of the matrix indices."""
    basis = edrixs.build_fock_basis(spec)
    return [int(basis.decode(i)) for i in range(basis.dim)]


def check_removals(definition):
    """The removals against the transition operators of EDRIXS between
    its initial and its intermediate basis,
    ``T_k = sum_{v c} r[k, v, c] c^dag_v c_c``, by the two orders of the
    indices of ``r``: the better one is returned, and must agree."""
    basis_i, basis_n, trans_mat = definition[2], definition[5], definition[6]
    middle = edrixs.FockBasisSpec(shapes=((2, 1), (6, 5)))
    first, mid, last = states_of(basis_i), states_of(middle), states_of(basis_n)
    # `c_c` from the initial states to the middle ones, `c^dag_v` from
    # them to the intermediate ones
    down = {c: removal(mid, first, c) for c in CORE}
    up = {v: removal(mid, last, v).conj().T for v in range(2)}
    *_, trans_ops = edrixs.get_ops(*definition, backend='dense')
    theirs = [np.asarray(op()) for op in trans_ops]
    worst = []
    for order in (0, 1):
        mine = []
        for k in range(len(theirs)):
            total = np.zeros_like(theirs[k])
            for v in range(2):
                for c in CORE:
                    r = trans_mat[k][v, c] if order == 0 else trans_mat[k][c, v]
                    total = total + r * (up[v] @ down[c])
            mine.append(total)
        worst.append(max(float(np.abs(a - b).max()) for a, b in zip(mine, theirs)))
    assert min(worst) <= 1e-12, f'the removals leave the operators of EDRIXS by {min(worst)}'
    return min(worst)


def case_siam(definition):
    """The impurity of `spectra_siam`, a core electron removed."""
    emat_i, umat_i, basis_i, emat_n, umat_n = definition[:5]
    # the edge puts the core level back: the states with a core hole lie
    # below the initial ones of this model, the core level of -16 being
    # shallower than the Coulomb energy of the full shell
    beta, edge, eta = float(edrixs.kelvin_to_beta(300.0)), -(-16.0), 0.2
    source = states_of(basis_i)
    specs = [edrixs.FockBasisSpec(shapes=((2, n), (6, 5))) for n in (0, 1)]
    target = [state for spec in specs for state in states_of(spec)]
    h_initial = np.asarray(edrixs.build_op(emat_i, umat_i, basis_i, backend='dense')())
    h_final = np.zeros((len(target), len(target)), dtype=complex)
    at = 0
    for spec in specs:
        block = np.asarray(edrixs.build_op(emat_n, umat_n, spec, backend='dense')())
        h_final[at:at + block.shape[0], at:at + block.shape[0]] = block
        at += block.shape[0]
    removals = [removal(target, source, c) for c in CORE]
    found = lines(h_initial, h_final, removals, beta, edge)
    omega = grid(found)
    return {
        'omega': omega.tolist(),
        'intensity': broaden(found, omega, lorentzian(eta)).tolist(),
        'lines': merged(found),
        'edge': edge,
        'beta': beta,
        'temperature': 300.0,
        'eta': eta,
        'slater': SIAM_INTEGRALS,
        'impurity': 0.5,
        'c_level': -16.0,
        'c_soc': 0.5,
    }


def main():
    definition = siam_definition()
    worst = check_removals(definition)
    hubbard, siam = case_hubbard(), case_siam(definition)
    entry = {
        'source': 'numpy',
        'version': f"numpy {np.__version__}, edrixs {version('edrixs')}",
        'command': COMMAND,
        'generated': date.today().isoformat(),
        'conventions': CONVENTIONS,
        'atol': 1e-10,
        'rtol': 1e-10,
        'hubbard': hubbard,
        'siam': siam,
    }
    (ROOT / 'xps.json').write_text(json.dumps(entry) + '\n')
    for name, case in (('hubbard', hubbard), ('siam', siam)):
        weight = sum(w for _, w in case['lines'])
        print(f"{name}: {len(case['omega'])} points from {case['omega'][0]:.2f} to "
              f"{case['omega'][-1]:.2f}, {len(case['lines'])} lines, their weight {weight:.12f}, "
              f"the peak {max(case['intensity']):.6f}")
    print(f'the removals leave the transition operators of EDRIXS by {worst:.3e}')


if __name__ == '__main__':
    main()
