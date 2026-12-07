#!/usr/bin/env python
"""Reference data of EDRIXS for the tests of RustED.

Run with the project environment::

    tools/edref/env-edrixs/bin/python tools/edref/python/edrixs_ref.py

Every case goes to ``tests/fixtures/edrixs/<case>/{meta.json,data.json}``,
in the layout of ``tests/fixtures/README.md``. The data are the outputs of
the EDRIXS functions, untouched apart from dropping the elements of
magnitude at most ``KEEP``:

- matrices in the basis of the complex spherical harmonics
  ``m = -l ... l``, the spin orbital of the orbital ``i`` and the spin
  ``s`` being ``2 i + s`` (``s = 0`` up, ``1`` down);
- Coulomb tensors ``umat[i, j, k, l]`` of ``f^dag_i f^dag_j f_k f_l``, the
  factor ``1/2`` of EDRIXS included, as the rows ``[i, j, k, l, re, im]``
  of their non-zero elements;
- two-electron Hamiltonians on the occupation-number states of two spin
  orbitals, as the rows ``[row, column, re, im]`` of their non-zero
  elements; a basis state is the list of its occupied spin orbitals;
- transition operators between the spin orbitals of the valence shell
  (the rows) and of the core shell (the columns), in the basis of the
  complex spherical harmonics;
- the absorption and the scattering spectra of three models (one valence
  orbital over a ``p`` core shell, ``d^8`` over a ``p`` core shell, the
  ``d`` and ``p`` valence shells over an ``s`` core shell) by
  ``edrixs.xas`` and ``edrixs.rixs`` of the dense backend, as plain lists
  of floats: ``xas[<channel>]`` on the grid ``ominc``, ``rixs[<channel>]``
  on the incident energies ``inc`` and the energy losses ``eloss``, the
  peaks ``xas_peak[<channel>]`` and ``rixs_peak[<channel>][<incident
  energy>]``, and the eigenvalues ``energies_initial`` and
  ``energies_intermediate`` of the two Hamiltonians relative to the
  initial ground state.
"""

import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np

import edrixs

ROOT = Path(__file__).resolve().parents[3] / 'tests' / 'fixtures' / 'edrixs'

COMMAND = 'tools/edref/env-edrixs/bin/python tools/edref/python/edrixs_ref.py'

# the elements of a smaller magnitude are not written
KEEP = 1e-15

CONVENTIONS = {
    'basis': 'complex spherical harmonics m = -l ... l, the shells one after the other',
    'spin_orbital': '2 i + s: the orbital i, the spin s (0 up, 1 down)',
    'fock_state': 'occupation bit string, the spin orbital 0 the lowest bit; the Jordan-Wigner sign counts the occupied spin orbitals below the operator',
    'umat': 'umat[i, j, k, l] multiplies f^dag_i f^dag_j f_k f_l, the factor 1/2 included',
    'crystal_field': '10Dq > 0 puts e_g above t2g; the real order dz2, dzx, dzy, dx2-y2, dxy; tetragonal d1 = E(dxy) - E(dzx), d3 = E(dx2-y2) - E(dz2)',
    'spin_orbit': "atom_hsoc(case, soc) is soc L.S for 'p', 'd' and 'f', and -soc L_eff.S for 't2g' (T-P equivalence dzx ~ py, dzy ~ px, dxy ~ pz)",
    'transition': 'dipole_trans_oper(l_v, l_c)[pol] and quadrupole_trans_oper(l_v, l_c)[i]: the valence shell l_v in the rows, the core shell l_c in the columns, the spin orbitals 2 a + s; dipole_<vv><cc>_<pol> with the valence shell <vv> and the core shell <cc>, pol x, y or z; quadrupole_polvec_<tag> is quadrupole_polvec(epsilon, k) of the polarization epsilon and the direction k of the tag xz (epsilon x, k z) or diag (epsilon (x - y)/sqrt(2), k (x + y)/sqrt(2))',
    'spectra': 'edrixs.xas and edrixs.rixs of the dense backend at 300 K, the Boltzmann weights over all the initial eigenstates; I(omega) = sum_i p_i sum_n |<n| T |i>|^2 gamma_c / pi / ((omega - E_n + E_i)^2 + gamma_c^2), the energies absolute, the edge at 0; the emission through conj(outgoing), the final states those of the initial Hamiltonian, no elastic line removed; inc: the strongest local maxima of the isotropic absorption and the flanks of the strongest one; ominc: the excitation energies towards the intermediate states carrying more than 1e-8 of the largest strength, and 1 eV on either side; the dipole approximation: zero momentum transfer, no site phase',
    'spectra_geometry': "thin = pi/2: k_in = (0, 0, -1), e_x = (-1, 0, 0), e_y = (0, 1, 0), e_x cross e_y = k_in; pi = ('linear', 0), sigma = ('linear', pi/2), left = (e_x + i e_y)/sqrt(2), right = (e_x - i e_y)/sqrt(2), isotropic = the average of x, y and z; thout = pi/3: k_out = (-1/2, 0, sqrt(3)/2), the scattering angle thin + thout, the outgoing pi = ('linear', 0) = (sqrt(3)/2, 0, 1/2), sigma = ('linear', pi/2) = e_y; rusted: Light::Linear, Light::Circular of handedness 1 for left and -1 for right of the axis k_in, Light::Isotropic, Geometry::pi and Geometry::sigma of the angle thin + thout, the operator radial sqrt((2 l_c + 1)/(2 l_v + 1)) C(l_c 0 1 0 | l_v 0) times the one of EDRIXS",
    'transition_normalization': 'rusted = sqrt((2 l_c + 1)/(2 l_v + 1)) C(l_c 0 k 0 | l_v 0) * edrixs for the dipole; rusted = 2/3 sqrt((2 l_c + 1)/(2 l_v + 1)) C(l_c 0 2 0 | l_v 0) * sum_i quadrupole_polvec(epsilon, k)[i] quadrupole_trans_oper[l_v, l_c][i] for the quadrupole',
}


def matrix(array):
    """The complex matrix as the rows of its ``[re, im]`` entries."""
    return [[[float(z.real), float(z.imag)] for z in row] for row in array]


def tensor(array):
    """The non-zero elements of the rank-4 tensor as ``[i, j, k, l, re, im]``."""
    rows = []
    for index, z in np.ndenumerate(array):
        if abs(z) > KEEP:
            rows.append([int(index[0]), int(index[1]), int(index[2]), int(index[3]),
                         float(z.real), float(z.imag)])
    return rows


def sparse(array):
    """The non-zero elements of the matrix as ``[row, column, re, im]``."""
    rows = []
    for index, z in np.ndenumerate(array):
        if abs(z) > KEEP:
            rows.append([int(index[0]), int(index[1]), float(z.real), float(z.imag)])
    return rows


def write(name, hamiltonian, data, meta=None):
    """Write the case `name`, `meta` adding to its metadata."""
    entry = {
        'source': 'edrixs',
        'version': version('edrixs'),
        'hamiltonian': hamiltonian,
        'command': COMMAND,
        'generated': date.today().isoformat(),
        'conventions': CONVENTIONS,
        'atol': 1e-12,
        'rtol': 1e-12,
    }
    entry.update(meta or {})
    directory = ROOT / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'meta.json').write_text(json.dumps(entry, indent=2) + '\n')
    (directory / 'data.json').write_text(json.dumps(data) + '\n')
    print(f'{name}: ' + ', '.join(f'{key}[{len(np.atleast_1d(value))}]' for key, value in data.items()))


def two_electron(umat):
    """The two-electron states and the Hamiltonian of `umat` on them."""
    norb = umat.shape[0]
    basis = edrixs.fock_bin(norb, 2)
    hamiltonian = edrixs.build_opers(4, umat, basis)
    states = [[i for i, occupied in enumerate(state) if occupied] for state in basis]
    return states, sparse(hamiltonian)


def slater(name, case, args):
    """The Slater tensor of the `case` and its two-electron Hamiltonian."""
    umat = edrixs.get_umat_slater(case, *args)
    states, hamiltonian = two_electron(umat)
    write(name, f'get_umat_slater({case!r}, {", ".join(str(a) for a in args)})', {
        'parameters': args,
        'order': [umat.shape[0]],
        'umat': tensor(umat),
        'basis': states,
        'hamiltonian': hamiltonian,
    })


def three_shells(name, shell_name, args):
    """The Slater tensor of the three shells `shell_name` and its two-electron Hamiltonian."""
    umat = edrixs.get_umat_slater_3shells(shell_name, *args)
    states, hamiltonian = two_electron(umat)
    write(name, f'get_umat_slater_3shells({shell_name!r}, {", ".join(str(a) for a in args)})', {
        'parameters': args,
        'order': [umat.shape[0]],
        'umat': tensor(umat),
        'basis': states,
        'hamiltonian': hamiltonian,
    })


# the polarization channels of the spectra: XAS, the name and the channel
# of edrixs.xas
XAS_CHANNELS = [
    ('pi', ('linear', 0.0)),
    ('sigma', ('linear', np.pi / 2)),
    ('left', ('left', 0.0)),
    ('right', ('right', 0.0)),
    ('isotropic', ('isotropic', 0.0)),
]

# RIXS, the name and the incoming and the outgoing polarization of
# edrixs.rixs
RIXS_CHANNELS = [
    ('pi_pi', ('linear', 0.0, 'linear', 0.0)),
    ('pi_sigma', ('linear', 0.0, 'linear', np.pi / 2)),
    ('left_pi', ('left', 0.0, 'linear', 0.0)),
    ('left_sigma', ('left', 0.0, 'linear', np.pi / 2)),
]


def strengths(hamiltonian_n, transitions, vectors_i, probabilities):
    """The energies of the intermediate eigenstates and the strength each one carries, ``sum_i p_i sum_k |<n| T_k |i>|^2``."""
    energies_n, vectors_n = np.linalg.eigh(hamiltonian_n)
    amplitudes = np.einsum('an,kab,bi->kni', vectors_n.conj(), transitions, vectors_i, optimize=True)
    return energies_n, np.sum(np.abs(amplitudes) ** 2 * probabilities[None, None, :], axis=(0, 2))


def resonances(omega, spectrum, count=6, flank=15):
    """The energies of the strongest `count` local maxima of the `spectrum`, and of the flanks of the strongest one, `flank` points away."""
    maxima = [i for i in range(1, len(spectrum) - 1) if spectrum[i - 1] < spectrum[i] >= spectrum[i + 1]]
    chosen = set(sorted(maxima, key=lambda i: -spectrum[i])[:count])
    if chosen:
        best = max(chosen, key=lambda i: spectrum[i])
        chosen |= {max(best - flank, 0), min(best + flank, len(spectrum) - 1)}
    return omega[sorted(chosen)]


def spectra(name, source, problem, slater, eloss, gamma_c, gamma_f, thin, thout, temperature, filling):
    """The absorption and the scattering of the model `problem`, the outputs of a model function of EDRIXS, with the Slater integrals `slater`."""
    *definition, shift = problem
    n_i = len(edrixs.build_fock_basis(definition[2]))
    hmat_i, hmat_n, trans_ops = edrixs.get_ops(*definition, backend='dense')
    eval_i, evec_i = edrixs.solvers.ed(hmat_i, n_i, shift=shift)
    probabilities = edrixs.boltz_dist(eval_i, temperature)
    # the excitation energies towards the intermediate states carrying strength span the incident energies
    energies_n, strength = strengths(np.asarray(hmat_n()), np.asarray([op() for op in trans_ops]), evec_i, probabilities)
    carried = energies_n[strength > 1e-8 * strength.max()]
    populated = eval_i[probabilities > 1e-12]
    ominc = np.linspace(carried.min() - populated.max() - 1.0, carried.max() - populated.min() + 1.0, 501)
    xas = edrixs.xas(eval_i, evec_i, hmat_n, trans_ops, ominc, gamma_c=gamma_c, thin=thin, phi=0.0,
                     pol_type=[channel for _, channel in XAS_CHANNELS], temperature=temperature)
    inc = resonances(ominc, xas[:, -1])
    rixs = edrixs.rixs(eval_i, evec_i, hmat_i, hmat_n, trans_ops, inc, eloss, gamma_c=gamma_c, gamma_f=gamma_f,
                       thin=thin, thout=thout, phi=0.0,
                       pol_type=[channel for _, channel in RIXS_CHANNELS], temperature=temperature)
    write(name, source, {
        'beta': float(edrixs.kelvin_to_beta(temperature)),
        'gamma_c': gamma_c,
        'gamma_f': gamma_f,
        'thin': float(thin),
        'thout': float(thout),
        'slater': slater,
        'energies_initial': (eval_i - eval_i.min()).tolist(),
        'energies_intermediate': (energies_n - eval_i.min()).tolist(),
        'ominc': ominc.tolist(),
        'inc': inc.tolist(),
        'eloss': eloss.tolist(),
        'xas': {key: xas[:, k].tolist() for k, (key, _) in enumerate(XAS_CHANNELS)},
        'rixs': {key: rixs[:, :, k].tolist() for k, (key, _) in enumerate(RIXS_CHANNELS)},
        # the peak of every channel and, in RIXS, of every incident energy
        'xas_peak': {key: float(xas[:, k].max()) for k, (key, _) in enumerate(XAS_CHANNELS)},
        'rixs_peak': {key: rixs[:, :, k].max(axis=1).tolist() for k, (key, _) in enumerate(RIXS_CHANNELS)},
    }, {
        'filling': filling,
        'dimensions': {'initial': n_i, 'intermediate': int(len(energies_n)), 'with_strength': int(len(carried))},
        'temperature_K': float(temperature),
        'momentum_transfer': 'zero: the dipole approximation, no site phase',
        'tolerance': 'the diagonalized spectra within 1e-8 of the peak of their channel (XAS) or of their incident energy (RIXS), the Lanczos ones within 1e-6; a channel without a peak is rounding, 1e-12',
    })


def main():
    write('basis_change', 'tmat_c2r of the p, d, f and t2g shells, without spin', {
        'tmat_c2r_p': matrix(edrixs.tmat_c2r('p')),
        'tmat_c2r_d': matrix(edrixs.tmat_c2r('d')),
        'tmat_c2r_f': matrix(edrixs.tmat_c2r('f')),
        'tmat_c2r_t2g': matrix(edrixs.tmat_c2r('t2g')),
    })

    data = {}
    for l in range(4):
        data[f'lz_{l}'] = matrix(edrixs.get_lz(l))
    for l in range(1, 4):
        data[f'ladd_{l}'] = matrix(edrixs.get_ladd(l))
        data[f'lminus_{l}'] = matrix(edrixs.get_lminus(l))
    write('angular_momentum', 'L_z, L_+ and L_- of the p, d and f shells, without spin', data)

    write('crystal_field', 'cf_cubic_d(2.5); cf_tetragonal_d(2.0, 0.7, -0.4); '
          'cf_square_planar_d(2.0, 0.3); cf_trigonal_t2g(0.25), all with spin', {
        'cf_cubic_d': matrix(edrixs.cf_cubic_d(2.5)),
        'cf_tetragonal_d': matrix(edrixs.cf_tetragonal_d(2.0, 0.7, -0.4)),
        'cf_square_planar_d': matrix(edrixs.cf_square_planar_d(2.0, 0.3)),
        'cf_trigonal_t2g': matrix(edrixs.cf_trigonal_t2g(0.25)),
    })

    write('spin_orbit', "atom_hsoc('p', 0.3), ('t2g', 0.2), ('d', 0.15), ('f', 0.1)", {
        'hsoc_p': matrix(edrixs.atom_hsoc('p', 0.3)),
        'hsoc_t2g': matrix(edrixs.atom_hsoc('t2g', 0.2)),
        'hsoc_d': matrix(edrixs.atom_hsoc('d', 0.15)),
        'hsoc_f': matrix(edrixs.atom_hsoc('f', 0.1)),
    })

    slater('umat_slater_d', 'd', [5.0, 4.0, 2.0])
    slater('umat_slater_t2g', 't2g', [5.0, 4.0, 2.0])
    slater('umat_slater_dp', 'dp', [5.0, 4.0, 2.0, 4.0, 2.0, 2.0, 1.0, 2.0, 1.0])
    slater('umat_slater_sp', 'sp', [3.0, 1.5, 0.8, 4.0, 2.0])
    three_shells('umat_slater_dps', ('d', 'p', 's'), [6.0, 5.0, 3.5, 4.0, 2.0, 2.0, 1.0, 4.0, 2.0, 1.0, 1.0, 1.0, 0.5, 3.0])

    umat = edrixs.get_umat_kanamori(6, 4.0, 0.5)
    states, hamiltonian = two_electron(umat)
    write('umat_kanamori', 'get_umat_kanamori(6, 4.0, 0.5)', {
        'parameters': [4.0, 0.5],
        'order': [umat.shape[0]],
        'umat': tensor(umat),
        'basis': states,
        'hamiltonian': hamiltonian,
    })

    data = {}
    for name, lv, lc in [('dp', 2, 1), ('ps', 1, 0), ('fp', 3, 1)]:
        op = edrixs.dipole_trans_oper(lv, lc)
        for pol, i in (('x', 0), ('y', 1), ('z', 2)):
            data[f'dipole_{name}_{pol}'] = matrix(op[i])
    for name, lv, lc in [('ds', 2, 0), ('fp', 3, 1)]:
        op = edrixs.quadrupole_trans_oper(lv, lc)
        for i in range(5):
            data[f'quadrupole_{name}_{i}'] = matrix(op[i])
    # the quadrupole polarization tensors of two geometries
    for tag, (epsilon, k) in {'xz': ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                              'diag': ([2 ** -0.5, -2 ** -0.5, 0.0], [2 ** -0.5, 2 ** -0.5, 0.0])}.items():
        quad_vec = edrixs.quadrupole_polvec(epsilon, k)
        data[f'quadrupole_polvec_{tag}'] = [[float(z.real), float(z.imag)] for z in quad_vec]
    write('transitions', 'dipole_trans_oper(l_v, l_c) for the valence shell l_v and the core '
          'shell l_c, the polarizations x, y, z; quadrupole_trans_oper(l_v, l_c), the five '
          'components; quadrupole_polvec(epsilon, k) of the tags xz (epsilon x, k z) and '
          'diag (epsilon (x - y) / sqrt(2), k (x + y) / sqrt(2))', data)

    # the spectra: 300 K, the core-hole lifetime 0.2 and the one of the final states 0.1,
    # the normal incidence and the scattering at 150 degrees
    eloss = np.linspace(-1.0, 5.0, 121)
    thin, thout = np.pi / 2, np.pi / 3
    cf = edrixs.cf_cubic_d(1.5)
    integrals = {
        'sp': [3.0, 1.5, 0.8, 4.0, 2.0],
        'dp': [6.0, 5.0, 3.5, 4.0, 2.0, 2.0, 1.0, 6.0, 3.0],
        'dps': [6.0, 5.0, 3.5, 4.0, 2.0, 2.0, 1.0, 4.0, 2.0, 1.0, 1.0, 1.0, 0.5, 3.0],
    }
    kinds = {'sp': (('s', 'p'), ('v', 'c')), 'dp': (('d', 'p'), ('v', 'c')), 'dps': (('d', 'p', 's'), ('v1', 'v2', 'c1'))}
    named = {case: dict(zip([str(name) for name in edrixs.slater_integrals_name(*kinds[case])], values))
             for case, values in integrals.items()}

    spectra('spectra_siam', "model_siam(('s', 'p'), 0, imp_mat = 0.5 I, slater = (s, s), c_level = -16, c_soc = 0.5, v_noccu = 1)",
            edrixs.model_siam(('s', 'p'), 0, v_noccu=1, imp_mat=np.eye(2) * 0.5,
                              slater=(integrals['sp'], integrals['sp']), c_level=-16.0, c_soc=0.5),
            named['sp'], eloss, 0.2, 0.1, thin, thout, 300.0, 'one electron on the valence orbital, the core shell full')
    spectra('spectra_1v1c', "model_1v1c(('d', 'p'), shell_level = (0, -7), v_soc = (0.08, 0.08), c_soc = 0.6, v_noccu = 8, "
            "slater = (s, s), ext_B = (0, 0, 0.02), v_cfmat = cf_cubic_d(1.5))",
            edrixs.model_1v1c(('d', 'p'), shell_level=(0.0, -7.0), v_soc=(0.08, 0.08), c_soc=0.6, v_noccu=8,
                              slater=(integrals['dp'], integrals['dp']), ext_B=np.array([0.0, 0.0, 0.02]), v_cfmat=cf),
            named['dp'], eloss, 0.2, 0.1, thin, thout, 300.0, 'eight electrons in the valence shell, the core shell full')
    spectra('spectra_2v1c', "model_2v1c(('d', 'p', 's'), shell_level = (0, 2.5, -7), v1_soc = (0.08, 0.08), v2_soc = (0.1, 0.1), "
            "v_tot_noccu = 1, slater = (s, s), trans_to_which = 2, v1_cfmat = cf_cubic_d(1.5))",
            edrixs.model_2v1c(('d', 'p', 's'), shell_level=(0.0, 2.5, -7.0), v1_soc=(0.08, 0.08), v2_soc=(0.1, 0.1),
                              v_tot_noccu=1, slater=(integrals['dps'], integrals['dps']), trans_to_which=2, v1_cfmat=cf),
            named['dps'], eloss, 0.2, 0.1, thin, thout, 300.0,
            'one electron in the first valence shell, none in the second, the core shell full')


if __name__ == '__main__':
    main()
