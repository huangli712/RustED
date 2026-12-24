//
// Project : RustED (风荷)
// File    : src/xray/angular.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the matrix elements of the X-ray transitions: the multipole
//           operators from the angular momentum and the Gaunt coefficients
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::ops::{Elem, Expr, Term};
use crate::xray::transition::{Transition, TransitionKind};

use crate::xray::transition::CARTESIAN;

use crate::atomic::{angular_momentum, gaunt, real_order};

/// The cross product `k x epsilon` of a real and a complex vector.
fn crossed(k: [f64; 3], epsilon: [Complex; 3]) -> [Complex; 3] {
    std::array::from_fn(|i| {
        epsilon[(i + 2) % 3].scale(k[(i + 1) % 3]) - epsilon[(i + 1) % 3].scale(k[(i + 2) % 3])
    })
}

/// The matrix `<v| T |c>` over the spin orbitals of the valence shell
/// (the rows) and of the core shell (the columns), without the radial
/// matrix element: `T` is `epsilon . r^` for a dipole transition,
/// `(epsilon . r^)(k . r^)` for a quadrupole one and the rank three part
/// of `(epsilon . r^)(k . r^)^2` for an octupole one, the photon
/// traveling along `k`.
fn angular(
    transition: &Transition,
    lc: usize,
    lv: usize,
    harmonics: &[usize],
    epsilon: [Complex; 3],
    k: [f64; 3],
) -> Vec<Vec<Complex>> {
    let orbital = |mv: isize, mc: isize| -> Complex {
        match transition.kind {
            TransitionKind::Dipole { .. } => CARTESIAN
                .iter()
                .zip(epsilon)
                .map(|(&mi, e)| e.scale((4.0 * PI / 3.0).sqrt() * gaunt(lv, mv, 1, mi, lc, mc)))
                .sum(),
            TransitionKind::Quadrupole { .. } => {
                // the real quadrupole harmonics: the component
                // `sum_ij epsilon_i k_j G(2 M, 1 i, 1 j)` of the
                // symmetrized `epsilon (x) k` tensor times `<v| Y_2M |c>`
                real_order(2)
                    .iter()
                    .map(|&m2| {
                        let tensor: Complex = (0..3)
                            .flat_map(|i| (0..3).map(move |j| (i, j)))
                            .map(|(i, j)| {
                                epsilon[i]
                                    .scale(k[j] * gaunt(2, m2, 1, CARTESIAN[i], 1, CARTESIAN[j]))
                            })
                            .sum();
                        // `r_i = sqrt(4 pi / 3) Y_{1 i}` on the unit sphere
                        tensor
                            .scale(4.0 * PI / 3.0)
                            .scale(gaunt(lv, mv, 2, m2, lc, mc))
                    })
                    .sum()
            }
            TransitionKind::Octupole { .. } => octupole(epsilon, k, lv, mv, lc, mc),
            // the magnetic dipole acts within a shell, by `magnetic`
            TransitionKind::MagneticDipole { .. } => {
                unreachable!("the magnetic dipole is built by `magnetic`")
            }
        }
    };
    let (core, shell) = (real_order(lc), real_order(lv));
    // the real harmonic of every valence orbital by its index in the shell
    let valence: Vec<isize> = harmonics.iter().map(|&h| shell[h]).collect();
    // the spin orbital `2 i + s` of the valence list carries the spin `s`
    (0..2 * valence.len())
        .map(|v| {
            (0..2 * core.len())
                .map(|c| {
                    if v % 2 == c % 2 {
                        orbital(valence[v / 2], core[c / 2])
                    } else {
                        Complex::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// `<v| (epsilon . r^)(k . r^)^2 |c>` in its rank three part, without
/// `radial`: the two factors `k . r^` go to the rank two, the component
/// `sum_jk k_j k_k gaunt(2, m, 1, j, 1, k)` of the symmetrized `k (x) k`
/// tensor, then with `epsilon . r^` to the rank three; the sums over the
/// Cartesian components follow `CARTESIAN`, and `r^ = sqrt(4 pi / 3) Y_1`
/// three times gives the factor. The selection rules are those of the
/// last Gaunt coefficient, `|l_v - l_c| <= 3 <= l_v + l_c` and `l_v + l_c
/// + 3` even.
fn octupole(
    epsilon: [Complex; 3],
    k: [f64; 3],
    lv: usize,
    mv: isize,
    lc: usize,
    mc: isize,
) -> Complex {
    let mut total = Complex::ZERO;
    for &m3 in real_order(3).iter() {
        let mut rank = Complex::ZERO;
        for &m in real_order(2).iter() {
            // the component `m` of the rank two of `k (x) k`
            let tensor: f64 = (0..3)
                .flat_map(|j| (0..3).map(move |n| (j, n)))
                .map(|(j, n)| k[j] * k[n] * gaunt(2, m, 1, CARTESIAN[j], 1, CARTESIAN[n]))
                .sum();
            let vector: Complex = (0..3)
                .map(|i| epsilon[i].scale(tensor * gaunt(3, m3, 2, m, 1, CARTESIAN[i])))
                .sum();
            rank += vector;
        }
        total += rank.scale(gaunt(lv, mv, 3, m3, lc, mc));
    }
    total.scale((4.0 * PI / 3.0).powf(1.5))
}

/// The matrix `<v| (L + 2 S) . n |c>` over the spin orbitals of the
/// valence shell (the rows) and of the core shell (the columns), the two
/// shells of the angular momentum `l` and `n = k x epsilon`: `L` acts on
/// the orbital, `L_x = (L_+ + L_-) / 2` and `L_y = (L_+ - L_-) / 2 i` in
/// the basis of the real harmonics, `2 S` on the spin by the Pauli
/// matrices, the radial elements `radial_l` of `L` and `radial_s` of
/// `2 S`.
fn magnetic(l: usize, n: [Complex; 3], radial_l: f64, radial_s: f64) -> Vec<Vec<Complex>> {
    let (lz, ladd, lminus) = angular_momentum(l);
    let two_i = Complex::new(0.0, 2.0);
    let mut rows = Vec::new();
    for a in 0..lz.nrows() {
        for s in 0..2 {
            let mut row = Vec::new();
            for b in 0..lz.nrows() {
                for t in 0..2 {
                    let orbital = n[0].scale(0.5) * (ladd.get(a, b) + lminus.get(a, b))
                        + (n[1] / two_i) * (ladd.get(a, b) - lminus.get(a, b))
                        + n[2] * lz.get(a, b);
                    // `2 S . n` between the spins `s` and `t`, up and down:
                    // `n_z (1 - 2 s)` on the diagonal, off it
                    // `n_x + i (2 s - 1) n_y`, the Pauli matrices
                    let spin = if s == t {
                        n[2].scale(1.0 - 2.0 * f64::from(s))
                    } else {
                        n[0] + Complex::I.scale(f64::from(2 * s - 1)) * n[1]
                    };
                    // `L` keeps the spin, `S` the orbital
                    let value = if s == t {
                        orbital.scale(radial_l)
                    } else {
                        Complex::ZERO
                    };
                    let value = value
                        + if a == b {
                            spin.scale(radial_s)
                        } else {
                            Complex::ZERO
                        };
                    row.push(value);
                }
            }
            rows.push(row);
        }
    }
    rows
}

/// The absorption operator of the polarization `epsilon`, the photon
/// traveling along `k`:
/// `sum_{vc} radial <v| T |c> c_v^dag c_c`.
pub(super) fn absorption(
    transition: &Transition,
    lc: usize,
    lv: usize,
    harmonics: &[usize],
    epsilon: [Complex; 3],
    k: [f64; 3],
) -> Expr {
    let (radial, matrix) = match transition.kind {
        TransitionKind::Dipole { radial }
        | TransitionKind::Quadrupole { radial }
        | TransitionKind::Octupole { radial } => {
            (radial, angular(transition, lc, lv, harmonics, epsilon, k))
        }
        // the radial elements of the magnetic dipole are within its matrix
        TransitionKind::MagneticDipole { radial_l, radial_s } => {
            (1.0, magnetic(lc, crossed(k, epsilon), radial_l, radial_s))
        }
    };
    let mut terms = Vec::new();
    for (v, valence) in transition.valence.iter().enumerate() {
        // the magnetic dipole is built over the whole shell: the row of a
        // valence orbital is the one of its real harmonic
        let row = if matches!(transition.kind, TransitionKind::MagneticDipole { .. }) {
            2 * harmonics[v / 2] + v % 2
        } else {
            v
        };
        for (c, core) in transition.core.iter().enumerate() {
            let value = matrix[row][c].scale(radial);
            if value != Complex::ZERO {
                terms.push(Term::new(
                    value,
                    vec![Elem::Create(*valence), Elem::Annihilate(*core)],
                ));
            }
        }
    }
    Expr::from_terms(terms)
}
