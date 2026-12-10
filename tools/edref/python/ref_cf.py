#!/usr/bin/env python
"""Reference data of the crystal field in the form of Wybourne.

Run with the project environment::

    tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_cf.py

Writes ``tests/fixtures/cf_f.json``:

- ``cases``: ten crystal fields of an ``f`` shell, ``B^k_q`` random for
  ``k = 2, 4, 6`` and ``0 <= q <= k``, complex but for ``B^k_0``. The
  matrix ``<l m'| V |l m>`` in the complex spherical harmonics is the
  numerical integral of ``Y^*_{l m'} V Y_{l m}`` over the sphere, with
  ``V = sum_{k q} B^k_q sqrt(4 pi / (2 k + 1)) Y_kq`` and the partners
  ``B^k_{-q} = (-1)^q conj(B^k_q)`` of ``q > 0`` (``complex``), and the
  same in the real harmonics of EDRIXS by its ``tmat_c2r`` (``real``).
  One case is recomputed by the formula of three Wigner 3j symbols with
  exact arithmetic of sympy, the formula RustED implements;
- ``d_tetragonal`` and ``d_trigonal``: the parameters of the form of
  Wybourne of the fields ``CrystalField::Tetragonal { ten_dq, ds, dt }``
  and ``CrystalField::Trigonal { dq, dsigma, dtau }`` of RustED, a
  linear form of the parameters of RustED, the matrices of
  ``crystal_field`` of RustED being transcribed here. The field of
  Wybourne is traceless and the one of RustED is not: ``shift`` is the
  mean to take off the matrix of RustED. The trigonal field of RustED
  has its threefold axis along ``[111]`` of the cubic axes and the form
  of Wybourne along ``z``: ``rotation`` carries the matrix of RustED to
  the frame of the form of Wybourne,
  ``V = rotation^T (V_RustED - shift I) rotation``, its azimuth chosen
  so that the parameters are real.
"""

import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import sph_harm_y
from sympy import S, nsimplify, simplify
from sympy.physics.wigner import wigner_3j

import edrixs

ROOT = Path(__file__).resolve().parents[3] / 'tests' / 'fixtures'

COMMAND = 'tools/edref/env-edrixs/bin/python -B tools/edref/python/ref_cf.py'

CONVENTIONS = {
    'cf_f': "cases[i]: l = 3; terms [k, q, Re B^k_q, Im B^k_q] of 0 <= q <= k, the partners B^k_{-q} = (-1)^q conj(B^k_q) understood; complex: <l m'| V |l m> in the complex spherical harmonics Y_l^m with the Condon-Shortley phase, the row m' + 3 and the column m + 3, V = sum_{k q} B^k_q sqrt(4 pi / (2 k + 1)) Y_kq, a real field; real: tmat_c2r('f')^dag complex tmat_c2r('f'), the real harmonics in the order of EDRIXS; the entries are [Re, Im]",
    'd_tetragonal': "the field of Wybourne of l = 2 with the real terms B^2_0, B^4_0 and B^4_4: parameters[name] is their list, the coefficients of the parameter `name` of RustED; the field is crystal_field(Tetragonal { ten_dq, ds, dt }) minus shift ten_dq on the diagonal",
    'd_trigonal': "the field of Wybourne of l = 2 with the real terms B^2_0, B^4_0, B^4_3 = parameters[dq] dq + parameters[dsigma] dsigma + parameters[dtau] dtau; it is rotation^T (crystal_field(Trigonal { dq, dsigma, dtau }) - shift dq I) rotation, rotation the d orbitals of the frame of z along [111] in the cubic ones (3z^2 - r^2, zx, zy, x^2 - y^2, xy), its azimuth being such that the terms are real; the entries of the rotation are [Re, Im]",
}


def sphere(points=16, azimuth=32):
    """The polar angles, the azimuths and the weights of the rule on the
    sphere: the Gauss-Legendre rule of ``points`` points in the cosine
    of the polar angle and the trapezoidal one of ``azimuth`` points in
    the azimuth, exact for the products of harmonics up to ``l = 9``."""
    nodes, weights = np.polynomial.legendre.leggauss(points)
    phi = 2.0 * np.pi * np.arange(azimuth) / azimuth
    cos, phi = np.meshgrid(nodes, phi, indexing='ij')
    return (np.arccos(cos), phi,
            np.repeat(weights[:, None], azimuth, axis=1) * (2.0 * np.pi / azimuth))


def potential(terms, theta, phi):
    """``V = sum B^k_q C^k_q``, ``C^k_q = sqrt(4 pi / (2 k + 1)) Y_kq``,
    with the partners of a negative ``q``, ``q = 0`` once."""
    out = np.zeros(theta.shape, dtype=complex)
    for k, q, re, im in terms:
        norm = np.sqrt(4.0 * np.pi / (2 * k + 1))
        out += complex(re, im) * norm * sph_harm_y(k, q, theta, phi)
        if q > 0:
            out += ((-1) ** q) * complex(re, -im) * norm * sph_harm_y(k, -q, theta, phi)
    return out


def in_complex(l, terms, theta, phi, w):
    """``<l m'| V |l m>`` in the complex harmonics, the row ``m' + l``
    and the column ``m + l``."""
    v = potential(terms, theta, phi)
    n = 2 * l + 1
    out = np.zeros((n, n), dtype=complex)
    weight = v * w
    for i in range(n):
        bra = np.conj(sph_harm_y(l, i - l, theta, phi))
        for j in range(n):
            out[i, j] = np.sum(bra * weight * sph_harm_y(l, j - l, theta, phi))
    return out


def by_symbols(l, terms):
    """The matrix of the integral by the formula of three Wigner 3j
    symbols, with exact arithmetic: ``(2 l + 1) sum B^k_q (-1)^{m'}
    (l 0 k 0 | l 0) (l -m' k q | l m)``, the parameters read as the
    decimals they were written as."""
    n = 2 * l + 1
    parts = [[[S.Zero] * n for _ in range(n)] for _ in range(2)]
    for k, q, re, im in terms:
        both = [(q, nsimplify(re, rational=True), nsimplify(im, rational=True))]
        if q > 0:
            # the partner `(-1)^q conj(B^k_q)`
            both.append((-q, ((-1) ** q) * nsimplify(re, rational=True),
                         ((-1) ** (q + 1)) * nsimplify(im, rational=True)))
        for qq, b_re, b_im in both:
            triangle = wigner_3j(l, k, l, 0, 0, 0)
            for i in range(n):
                sign = (-1) ** (i - l)
                for j in range(n):
                    value = (2 * l + 1) * sign * triangle * wigner_3j(l, k, l, l - i, qq, j - l)
                    parts[0][i][j] += b_re * value
                    parts[1][i][j] += b_im * value
    return np.array([[float(simplify(a)) + 1j * float(simplify(b)) for a, b in zip(ra, rb)]
                     for ra, rb in zip(*parts)])


def matrix(a):
    """The matrix as the lists of its entries ``[Re, Im]``."""
    return [[[float(x.real), float(x.imag)] for x in row] for row in np.atleast_2d(a)]


def cases(theta, phi, w):
    """The ten fields of the ``f`` shell."""
    rng = np.random.default_rng(2026)
    found = []
    for _ in range(10):
        terms = [(k, q, float(rng.normal()), 0.0 if q == 0 else float(rng.normal()))
                 for k in (2, 4, 6) for q in range(k + 1)]
        complex_field = in_complex(3, terms, theta, phi, w)
        assert np.abs(complex_field - complex_field.conj().T).max() <= 1e-13
        change = np.array(edrixs.tmat_c2r('f'), dtype=complex)
        real = change.conj().T @ complex_field @ change
        assert np.abs(real.imag).max() <= 1e-13, np.abs(real.imag).max()
        found.append({'terms': [[k, q, re, im] for k, q, re, im in terms],
                      'complex': matrix(complex_field),
                      'real': matrix(real)})
    # the formula of the three symbols is the integral: one field by
    # exact arithmetic, a few terms of each rank, against the integral
    few = [(2, 0, 0.3, 0.0), (2, 1, -0.7, 0.2), (4, 3, 0.5, -0.4), (6, 5, -0.2, 0.6),
           (6, 6, 0.9, 0.1)]
    exact = by_symbols(3, few)
    integrated = in_complex(3, few, theta, phi, w)
    difference = np.abs(exact - integrated).max()
    assert difference <= 1e-14, f'the formula of the symbols leaves the integral by {difference}'
    for d in (2, 3):
        few = [(2, 0, 0.3, 0.0), (2, 1, -0.7, 0.2), (4, 3, 0.5, -0.4), (4, 2, 0.5, 0.0)]
        exact = by_symbols(d, few)
        integrated = in_complex(d, few, theta, phi, w)
        difference = np.abs(exact - integrated).max()
        assert difference <= 1e-14, f'l = {d}: the formula leaves the integral by {difference}'
    return found


# the `d` orbitals of RustED as the symmetric traceless forms `x^T Q x`
FORMS = {
    # the forms of one norm, `tr Q^2 = 2`
    'dz2': np.diag([-1.0, -1.0, 2.0]) / np.sqrt(3.0),
    'dzx': np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    'dzy': np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]),
    'dx2-y2': np.diag([1.0, -1.0, 0.0]),
    'dxy': np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
}
ORDER = ['dz2', 'dzx', 'dzy', 'dx2-y2', 'dxy']


def rusted_tetragonal(ten_dq, ds, dt):
    """`crystal_field(CrystalField::Tetragonal { ten_dq, ds, dt })` of RustED, transcribed."""
    h = np.zeros((5, 5))
    h[0, 0] = 0.6 * ten_dq - 2.0 * ds - 6.0 * dt
    h[3, 3] = 0.6 * ten_dq + 2.0 * ds - dt
    h[4, 4] = -0.4 * ten_dq + 2.0 * ds - dt
    for a in (1, 2):
        h[a, a] = -0.4 * ten_dq - ds + 4.0 * dt
    return h


def rusted_trigonal(dq, dsigma, dtau):
    """`crystal_field(CrystalField::Trigonal { dq, dsigma, dtau })` of RustED, transcribed."""
    mixing = 3.0 * dsigma - 5.0 * dtau
    eg = 6.0 * dq + 7.0 * dtau / 3.0
    t2g = -4.0 * dq - 14.0 * dtau / 9.0
    split = -dsigma - 20.0 * dtau / 9.0
    h = np.zeros((5, 5))
    for a in (0, 3):
        h[a, a] = eg
    for a in (1, 2, 4):
        h[a, a] = t2g
    for a, b in ((1, 2), (1, 4), (2, 4)):
        h[a, b] = h[b, a] = split
    for b, value in ((1, -1.0), (2, -1.0), (4, 2.0)):
        z = value * mixing / (3.0 * np.sqrt(3.0))
        h[0, b] = h[b, 0] = z
    for b, value in ((1, -1.0), (2, 1.0)):
        z = value * mixing / 3.0
        h[3, b] = h[b, 3] = z
    return h


def frame(azimuth):
    """The matrix of the `d` orbitals of the frame of `z` along `[111]`,
    turned by the `azimuth` about it, in the `d` orbitals of the cubic
    axes: the columns, in the order of RustED."""
    axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    first = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    second = np.cross(axis, first)
    one = np.cos(azimuth) * first + np.sin(azimuth) * second
    two = -np.sin(azimuth) * first + np.cos(azimuth) * second
    r = np.column_stack([one, two, axis])
    columns = []
    for name in ORDER:
        turned = r @ FORMS[name] @ r.T
        columns.append([np.trace(FORMS[other] @ turned) / np.trace(FORMS[other] @ FORMS[other])
                        for other in ORDER])
    change = np.array(columns).T
    assert np.abs(change.T @ change - np.eye(5)).max() <= 1e-14
    return change


def wybourne(l, terms, theta, phi, w):
    """The field of Wybourne of the terms in the real harmonics of
    EDRIXS."""
    change = np.array(edrixs.tmat_c2r('d' if l == 2 else 'f'), dtype=complex)
    real = change.conj().T @ in_complex(l, terms, theta, phi, w) @ change
    return real.real


def solve(basis, targets):
    """The coefficients of the linear forms that give the `targets` by
    the `basis`, and the largest residual."""
    a = np.column_stack([b.flatten() for b in basis])
    coefficients = []
    residual = 0.0
    for target in targets:
        solution, *_ = np.linalg.lstsq(a, target.flatten(), rcond=None)
        coefficients.append(solution)
        residual = max(residual, np.abs(a @ solution - target.flatten()).max())
    return np.array(coefficients), residual


def tetragonal(theta, phi, w):
    """The parameters of the form of Wybourne of the tetragonal field of
    RustED, `B^2_0`, `B^4_0` and `B^4_4`: `(10Dq, Ds, Dt)`."""
    names = ('ten_dq', 'ds', 'dt')
    fields = [rusted_tetragonal(*[float(i == k) for i in range(3)]) for k in range(3)]
    shifts = [float(np.trace(h) / 5.0) for h in fields]
    targets = [h - s * np.eye(5) for h, s in zip(fields, shifts)]
    basis = [wybourne(2, [(2, 0, 1.0, 0.0)], theta, phi, w),
             wybourne(2, [(4, 0, 1.0, 0.0)], theta, phi, w),
             wybourne(2, [(4, 4, 1.0, 0.0)], theta, phi, w)]
    coefficients, residual = solve(basis, targets)
    assert residual <= 1e-12, f'tetragonal: the residual {residual}'
    return {'parameters': {name: coefficients[k].tolist() for k, name in enumerate(names)},
            'shift': dict(zip(names, shifts)),
            'residual': residual}


def trigonal(theta, phi, w):
    """The parameters of the form of Wybourne of the trigonal field of
    RustED, `B^2_0`, `B^4_0` and `B^4_3`, and the rotation of the
    frame: `(Dq, Dsigma, Dtau)`."""
    names = ('dq', 'dsigma', 'dtau')
    fields = [rusted_trigonal(*[float(i == k) for i in range(3)]) for k in range(3)]
    shifts = [float(np.trace(h) / 5.0) for h in fields]
    targets = [h - s * np.eye(5) for h, s in zip(fields, shifts)]
    # the azimuth making the terms of `q = 3` real
    # `|q| <= k`: the threefold axis leaves `B^2_0`, `B^4_0` and `B^4_3`
    real_basis = [wybourne(2, [(2, 0, 1.0, 0.0)], theta, phi, w),
                  wybourne(2, [(4, 0, 1.0, 0.0)], theta, phi, w),
                  wybourne(2, [(4, 3, 1.0, 0.0)], theta, phi, w)]
    full_basis = real_basis + [wybourne(2, [(4, 3, 0.0, 1.0)], theta, phi, w)]
    best = None
    for step in range(180):
        azimuth = np.pi * step / 540.0
        change = frame(azimuth)
        moved = [change.T @ target @ change for target in targets]
        coefficients, residual = solve(full_basis, moved)
        assert residual <= 1e-11, f'trigonal: the residual {residual} at the azimuth {azimuth}'
        imaginary = float(np.abs(coefficients[:, 3:]).sum())
        if best is None or imaginary < best[0]:
            best = (imaginary, azimuth, change, moved)
    imaginary, azimuth, change, moved = best
    assert imaginary <= 1e-10, f'trigonal: the imaginary parts {imaginary}'
    coefficients, residual = solve(real_basis, moved)
    assert residual <= 1e-12, f'trigonal: the residual {residual}'
    return {'parameters': {name: coefficients[k].tolist() for k, name in enumerate(names)},
            'shift': dict(zip(names, shifts)),
            'rotation': matrix(change),
            'azimuth': float(azimuth),
            'residual': residual}


def main():
    theta, phi, w = sphere()
    data = {
        'source': 'numerical integration',
        'version': f'numpy {np.__version__}',
        'command': COMMAND,
        'generated': date.today().isoformat(),
        'conventions': CONVENTIONS,
        'atol': 1e-12,
        'rtol': 1e-12,
        'cases': cases(theta, phi, w),
        'd_tetragonal': tetragonal(theta, phi, w),
        'd_trigonal': trigonal(theta, phi, w),
    }
    (ROOT / 'cf_f.json').write_text(json.dumps(data) + '\n')
    for name in ('d_tetragonal', 'd_trigonal'):
        print(f"{name}:")
        for parameter, values in data[name]['parameters'].items():
            print(f"  {parameter}: {' '.join(f'{v:+.15f}' for v in values)}")
        print(f"  shift: {data[name]['shift']}")
    print(f"  the azimuth of the trigonal frame: {data['d_trigonal']['azimuth']:.15f} rad")
    print(f"  the residuals: {data['d_tetragonal']['residual']:.3e} "
          f"{data['d_trigonal']['residual']:.3e}")


if __name__ == '__main__':
    main()
