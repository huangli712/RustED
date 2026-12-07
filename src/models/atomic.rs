//
// Project : RustED (风荷)
// File    : src/models/atomic.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbital angular momentum, the spin-orbit coupling and the
//           crystal fields of an atomic shell in the real spherical
//           harmonics
//

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::models::angular::real_transform;

/// The entries of a smaller magnitude are the rounding residue of an
/// exact zero.
const RESIDUE: f64 = 1e-12;

/// The magnetic quantum numbers of the orbitals of the shell `l` in the
/// basis of the real spherical harmonics, in the order of EDRIXS:
/// `-1, 1, 0` for the `p` shell, then `0, -1, 1, -2, 2, ...` for the
/// others, the cosine-like orbital of a pair before the sine-like one.
pub(crate) fn real_order(l: usize) -> Vec<isize> {
    if l == 1 {
        return vec![-1, 1, 0];
    }
    let mut order = vec![0];
    for k in 1..=l as isize {
        order.push(-k);
        order.push(k);
    }
    order
}

/// The operator `op` of the complex spherical harmonics in the basis of
/// the real ones.
fn to_real(l: usize, op: &Matrix) -> Matrix {
    let order = real_order(l);
    let n = order.len();
    // `Y_{l,m} = sum_mu t[mu][a] Y_l^mu`
    let mut t = Matrix::zeros(n);
    for (a, &m) in order.iter().enumerate() {
        for mu in 0..n {
            t.set(mu, a, real_transform(l, m, mu as isize - l as isize));
        }
    }
    let mut real = t.adjoint().matmul(op).matmul(&t);
    for i in 0..n {
        for j in 0..n {
            if real.get(i, j).abs() < RESIDUE {
                real.set(i, j, Complex::ZERO);
            }
        }
    }
    real
}

/// The trigonal field of `Dq`, `Dsigma` and `Dtau` of a `d` shell, see
/// `crystal_field`.
fn trigonal(dq: f64, dsigma: f64, dtau: f64) -> Matrix {
    let mixing = 3.0 * dsigma - 5.0 * dtau;
    let eg = Complex::from(6.0 * dq + 7.0 * dtau / 3.0);
    let t2g = Complex::from(-4.0 * dq - 14.0 * dtau / 9.0);
    let split = Complex::from(-dsigma - 20.0 * dtau / 9.0);
    let mut h = Matrix::zeros(5);
    for a in [0, 3] {
        h.set(a, a, eg);
    }
    for a in [1, 2, 4] {
        h.set(a, a, t2g);
    }
    for (a, b) in [(1, 2), (1, 4), (2, 4)] {
        h.set(a, b, split);
        h.set(b, a, split);
    }
    // `3z^2 - r^2` with `zx`, `zy`, `xy`: `sqrt(2) / 3` of the mixing
    for (b, value) in [(1, -1.0), (2, -1.0), (4, 2.0)] {
        let z = Complex::from(value * mixing / (3.0 * 3.0_f64.sqrt()));
        h.set(0, b, z);
        h.set(b, 0, z);
    }
    // `x^2 - y^2` with `zx` and `zy`
    for (b, value) in [(1, -1.0), (2, 1.0)] {
        let z = Complex::from(value * mixing / 3.0);
        h.set(3, b, z);
        h.set(b, 3, z);
    }
    h
}

/// A crystal field of a `d` shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrystalField {
    /// The cubic field of `10Dq`: `e_g` is `10Dq` above `t_2g` for
    /// `10Dq > 0`.
    Cubic {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,
    },

    /// The tetragonal field `D4h` of `10Dq`, `Ds` and `Dt`.
    Tetragonal {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,

        /// The tetragonal `Ds`.
        ds: f64,

        /// The tetragonal `Dt`.
        dt: f64,
    },

    /// The trigonal field of `Dq`, `Dsigma` and `Dtau`, the threefold
    /// axis along the `[111]` direction of the cubic axes.
    Trigonal {
        /// The cubic splitting is `10Dq`.
        dq: f64,

        /// The trigonal `Dsigma`.
        dsigma: f64,

        /// The trigonal `Dtau`.
        dtau: f64,
    },

    /// The square planar field, the tetragonal field of `10Dq` and `Ds`
    /// with the two axial ligands removed.
    SquarePlanar {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,

        /// The tetragonal `Ds`.
        ds: f64,
    },
}

/// The orbital angular momentum operators `L_z`, `L_+` and `L_-` of the
/// shell `l`, in the basis of the real spherical harmonics, in the order
/// `real_order` gives: the `p` shell is `(x, y, z)`, the `d` shell
/// `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`.
pub fn angular_momentum(l: usize) -> (Matrix, Matrix, Matrix) {
    let n = 2 * l + 1;
    let mut lz = Matrix::zeros(n);
    let mut ladd = Matrix::zeros(n);
    // the complex spherical harmonics, `mu` from `-l` to `l`
    for mu in 0..n {
        let m = mu as isize - l as isize;
        lz.set(mu, mu, Complex::from(m as f64));
        if m < l as isize {
            let norm = (l * l + l) as isize - m * (m + 1);
            ladd.set(mu + 1, mu, Complex::from((norm as f64).sqrt()));
        }
    }
    (
        to_real(l, &lz),
        to_real(l, &ladd),
        to_real(l, &ladd.adjoint()),
    )
}

/// The spin-orbit coupling `zeta [L_z S_z + (L_+ S_- + L_- S_+) / 2]` of
/// the shell `l`, in the spin orbitals `2 a + s`: the orbital `a` in the
/// order `real_order` gives, the spin `s` (0 up, 1 down).
pub fn spin_orbit(l: usize, zeta: f64) -> Matrix {
    let (lz, ladd, lminus) = angular_momentum(l);
    let n = lz.nrows();
    let mut h = Matrix::zeros(2 * n);
    for a in 0..n {
        for b in 0..n {
            // `S_z` is `+1 / 2` up and `-1 / 2` down, `S_+ |down> = |up>`
            h.set(2 * a, 2 * b, lz.get(a, b).scale(0.5 * zeta));
            h.set(2 * a + 1, 2 * b + 1, lz.get(a, b).scale(-0.5 * zeta));
            h.set(2 * a, 2 * b + 1, lminus.get(a, b).scale(0.5 * zeta));
            h.set(2 * a + 1, 2 * b, ladd.get(a, b).scale(0.5 * zeta));
        }
    }
    h
}

/// The crystal field `kind` of a `d` shell, in the basis of the real
/// spherical harmonics `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`, without the
/// spin.
///
/// The cubic field puts `e_g` at `0.6 10Dq` and `t_2g` at `-0.4 10Dq`.
/// The tetragonal field adds `- 2 Ds - 6 Dt` to `3z^2 - r^2`,
/// `- Ds + 4 Dt` to `zx` and `zy`, `2 Ds - Dt` to `x^2 - y^2` and `xy`:
/// the `d1` and `d3` of EDRIXS are `E(xy) - E(zx) = 3 Ds - 5 Dt` and
/// `E(x^2 - y^2) - E(3z^2 - r^2) = 4 Ds + 5 Dt`. The square planar field
/// is the tetragonal one at `Dt = 2 10Dq / 35`.
///
/// The trigonal field is the one of Sugano, Tanabe and Kamimura with the
/// threefold axis along `[111]`: `t_2g` at `- 14 Dtau / 9` on the
/// diagonal and `- Dsigma - 20 Dtau / 9` between its orbitals, `e_g` at
/// `7 Dtau / 3`, and `3 Dsigma - 5 Dtau` times `sqrt(2) / 3` between the
/// `e` orbitals that descend from `t_2g` and from `e_g`. Its levels are
/// the singlet `- 4 Dq - 2 Dsigma - 6 Dtau` and two doublets.
///
/// # Errors
/// Returns `Error::InvalidInput` for a parameter that is not finite.
pub fn crystal_field(kind: CrystalField) -> Result<Matrix, Error> {
    // the cubic, tetragonal and square planar fields as `(10Dq, Ds, Dt)`
    let (ten_dq, ds, dt) = match kind {
        CrystalField::Cubic { ten_dq } => (ten_dq, 0.0, 0.0),
        CrystalField::Tetragonal { ten_dq, ds, dt } => (ten_dq, ds, dt),
        CrystalField::SquarePlanar { ten_dq, ds } => (ten_dq, ds, 2.0 * ten_dq / 35.0),
        CrystalField::Trigonal { dq, dsigma, dtau } => {
            for (name, value) in [("Dq", dq), ("Dsigma", dsigma), ("Dtau", dtau)] {
                if !value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "crystal_field: {name} is not finite"
                    )));
                }
            }
            return Ok(trigonal(dq, dsigma, dtau));
        }
    };
    for (name, value) in [("10Dq", ten_dq), ("Ds", ds), ("Dt", dt)] {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "crystal_field: {name} is not finite"
            )));
        }
    }
    let mut h = Matrix::zeros(5);
    // `3z^2 - r^2` and `x^2 - y^2`
    for (a, energy) in [
        (0, 0.6 * ten_dq - 2.0 * ds - 6.0 * dt),
        (3, 0.6 * ten_dq + 2.0 * ds - dt),
        (4, -0.4 * ten_dq + 2.0 * ds - dt),
    ] {
        h.set(a, a, Complex::from(energy));
    }
    // `zx` and `zy`
    for a in [1, 2] {
        h.set(a, a, Complex::from(-0.4 * ten_dq - ds + 4.0 * dt));
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::eigh;

    /// The largest `|a_ij - b_ij|`.
    fn deviation(a: &Matrix, b: &Matrix) -> f64 {
        let mut largest: f64 = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                largest = largest.max((a.get(i, j) - b.get(i, j)).abs());
            }
        }
        largest
    }

    /// `a - b`.
    fn difference(a: &Matrix, b: &Matrix) -> Matrix {
        let mut d = a.clone();
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                d.add_to(i, j, b.get(i, j).scale(-1.0));
            }
        }
        d
    }

    /// The eigenvalues of the Hermitian matrix `h`, in ascending order.
    fn eigenvalues(h: &Matrix) -> Vec<f64> {
        eigh(h).expect("eigh").0
    }

    /// Every `a` is `b` within `1e-12`, absolute and relative.
    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= 1e-12 * (1.0 + y.abs()))
    }

    /// The orbital matrix `h` in the spin orbitals `2 a + s`, the same
    /// for the spin up and down.
    fn with_spin(h: &Matrix) -> Matrix {
        let n = h.nrows();
        let mut full = Matrix::zeros(2 * n);
        for a in 0..n {
            for b in 0..n {
                full.set(2 * a, 2 * b, h.get(a, b));
                full.set(2 * a + 1, 2 * b + 1, h.get(a, b));
            }
        }
        full
    }

    /// The angular momentum operators of the shells `s` to `g` obey the
    /// commutation relations of the angular momentum and `L^2` is
    /// `l (l + 1)`: `L_-` is the adjoint of `L_+` and `L_z` is
    /// Hermitian.
    #[test]
    fn the_angular_momentum_obey_the_commutation_relations() {
        for l in 0..5 {
            let (lz, ladd, lminus) = angular_momentum(l);
            let n = 2 * l + 1;
            assert!(deviation(&lz, &lz.adjoint()) <= 1e-12);
            assert!(deviation(&lminus, &ladd.adjoint()) <= 1e-12);
            // `[L_z, L_+] = L_+` and `[L_z, L_-] = -L_-`
            let plus = difference(&lz.matmul(&ladd), &ladd.matmul(&lz));
            let minus = difference(&lz.matmul(&lminus), &lminus.matmul(&lz));
            assert!(deviation(&plus, &ladd) <= 1e-12, "l = {l}");
            assert!(
                deviation(&minus, &lminus.scale(Complex::from(-1.0))) <= 1e-12,
                "l = {l}"
            );
            // `L_z^2 + (L_+ L_- + L_- L_+) / 2 = l (l + 1)`
            let mut squared = lz.matmul(&lz);
            let up_down = ladd.matmul(&lminus);
            let down_up = lminus.matmul(&ladd);
            for i in 0..n {
                for j in 0..n {
                    let mixed = (up_down.get(i, j) + down_up.get(i, j)).scale(0.5);
                    squared.add_to(i, j, mixed);
                }
            }
            let mut expected = Matrix::zeros(n);
            for a in 0..n {
                expected.set(a, a, Complex::from((l * l + l) as f64));
            }
            assert!(deviation(&squared, &expected) <= 1e-12, "l = {l}");
        }
    }

    /// The spin-orbit coupling splits the shell `l` into the levels
    /// `j = l - 1 / 2` and `j = l + 1 / 2`.
    #[test]
    fn the_spin_orbit_coupling_splits_the_shell_into_the_j_levels() {
        for l in 0..4 {
            let zeta = 0.37;
            let values = eigenvalues(&spin_orbit(l, zeta));
            let mut expected = vec![-(l as f64 + 1.0) * zeta / 2.0; 2 * l];
            expected.extend(vec![l as f64 * zeta / 2.0; 2 * l + 2]);
            assert!(close(&values, &expected), "l = {l}: {values:?}");
        }
    }

    /// The cubic field puts `e_g` `10Dq` above `t_2g`.
    #[test]
    fn the_cubic_field_separates_eg_from_t2g() {
        let h = crystal_field(CrystalField::Cubic { ten_dq: 2.5 }).expect("cubic");
        let diagonal = (0..5).map(|a| h.get(a, a).re).collect::<Vec<_>>();
        assert_eq!(diagonal, [1.5, -1.0, -1.0, 1.5, -1.0]);
        assert!(close(&eigenvalues(&h), &[-1.0, -1.0, -1.0, 1.5, 1.5]));
    }

    /// The tetragonal and trigonal fields without their own parameters
    /// are the cubic one, the square planar field is the tetragonal one
    /// at `Dt = 2 10Dq / 35`, and the `d1` and `d3` of EDRIXS are
    /// `3 Ds - 5 Dt` and `4 Ds + 5 Dt`.
    #[test]
    fn the_lower_symmetry_fields_reduce_to_the_cubic_one() {
        let cubic = crystal_field(CrystalField::Cubic { ten_dq: 2.5 }).expect("cubic");
        let tetragonal = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.5,
            ds: 0.0,
            dt: 0.0,
        })
        .expect("tetragonal");
        let trigonal = crystal_field(CrystalField::Trigonal {
            dq: 0.25,
            dsigma: 0.0,
            dtau: 0.0,
        })
        .expect("trigonal");
        assert!(deviation(&tetragonal, &cubic) <= 1e-12);
        assert!(deviation(&trigonal, &cubic) <= 1e-12);
        // the square planar field is the tetragonal one at `Dt = 2 10Dq / 35`
        let square = crystal_field(CrystalField::SquarePlanar {
            ten_dq: 2.5,
            ds: 0.3,
        })
        .expect("square planar");
        let reference = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.5,
            ds: 0.3,
            dt: 2.0 * 2.5 / 35.0,
        })
        .expect("tetragonal");
        assert!(deviation(&square, &reference) <= 1e-12);
        // `d1 = 3 Ds - 5 Dt` and `d3 = 4 Ds + 5 Dt`
        let (d1, d3) = (0.7, -0.4);
        let h = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.0,
            ds: (d1 + d3) / 7.0,
            dt: (3.0 * d3 - 4.0 * d1) / 35.0,
        })
        .expect("tetragonal");
        assert!((h.get(4, 4).re - h.get(1, 1).re - d1).abs() <= 1e-12);
        assert!((h.get(3, 3).re - h.get(0, 0).re - d3).abs() <= 1e-12);
    }

    /// The trigonal field has the singlet `- 4 Dq - 2 Dsigma - 6 Dtau`
    /// and the two doublets of the literature, without a trace.
    #[test]
    fn the_trigonal_field_has_the_levels_of_the_literature() {
        let (dq, dsigma, dtau) = (0.2, 0.03, -0.05);
        let h = crystal_field(CrystalField::Trigonal { dq, dsigma, dtau }).expect("trigonal");
        let singlet = -4.0 * dq - 2.0 * dsigma - 6.0 * dtau;
        let eg = 6.0 * dq + 7.0 * dtau / 3.0;
        let t2g = -4.0 * dq + dsigma + 2.0 * dtau / 3.0;
        let mixing = 2.0_f64.sqrt() / 3.0 * (3.0 * dsigma - 5.0 * dtau);
        let half = 0.5 * ((eg - t2g).powi(2) + 4.0 * mixing * mixing).sqrt();
        let mut expected = vec![singlet];
        expected.extend(vec![(eg + t2g) / 2.0 + half; 2]);
        expected.extend(vec![(eg + t2g) / 2.0 - half; 2]);
        expected.sort_by(f64::total_cmp);
        assert!(close(&eigenvalues(&h), &expected));
        let trace: f64 = (0..5).map(|a| h.get(a, a).re).sum();
        assert!(trace.abs() <= 1e-12);
    }

    /// The `t_2g` block of the trigonal field at `Dq = Dtau = 0` is the
    /// single-parameter matrix of EDRIXS: `Dsigma` between the orbitals
    /// and nothing on the diagonal.
    #[test]
    fn the_trigonal_t2g_block_is_the_single_parameter_matrix() {
        let delta = 0.25;
        let h = crystal_field(CrystalField::Trigonal {
            dq: 0.0,
            dsigma: -delta,
            dtau: 0.0,
        })
        .expect("trigonal");
        for a in [1, 2, 4] {
            assert!(h.get(a, a).abs() <= 1e-12);
            for b in [1, 2, 4] {
                if a != b {
                    assert!((h.get(a, b).re - delta).abs() <= 1e-12);
                }
            }
        }
    }

    /// The `d^1` ion in a cubic field with the spin-orbit coupling: the
    /// levels are the doublet `- 4 Dq + zeta` and the two quartets
    /// `(a + t) / 2 - zeta / 4 +- sqrt((a - t + zeta / 2)^2 + 6 zeta^2) / 2`
    /// with `a = 6 Dq` and `t = - 4 Dq`.
    #[test]
    fn the_d1_ion_in_a_cubic_field_with_the_spin_orbit_coupling() {
        for (ten_dq, zeta) in [
            (2.5, 0.0),
            (2.5, 0.37),
            (2.5, -0.37),
            (0.0, 0.5),
            (1.0, 3.0),
        ] {
            let field = crystal_field(CrystalField::Cubic { ten_dq }).expect("cubic");
            let mut h = spin_orbit(2, zeta);
            let full = with_spin(&field);
            for i in 0..10 {
                for j in 0..10 {
                    h.add_to(i, j, full.get(i, j));
                }
            }
            let (a, t) = (0.6 * ten_dq, -0.4 * ten_dq);
            let doublet = t + zeta;
            let half = 0.5 * ((a - t + zeta / 2.0).powi(2) + 6.0 * zeta * zeta).sqrt();
            let mut expected = vec![doublet; 2];
            expected.extend(vec![(a + t) / 2.0 - zeta / 4.0 + half; 4]);
            expected.extend(vec![(a + t) / 2.0 - zeta / 4.0 - half; 4]);
            expected.sort_by(f64::total_cmp);
            assert!(
                close(&eigenvalues(&h), &expected),
                "10Dq = {ten_dq}, zeta = {zeta}"
            );
        }
    }

    /// A parameter that is not finite is refused.
    #[test]
    fn a_parameter_that_is_not_finite_is_refused() {
        let kinds = [
            CrystalField::Cubic { ten_dq: f64::NAN },
            CrystalField::Tetragonal {
                ten_dq: 1.0,
                ds: f64::INFINITY,
                dt: 0.0,
            },
            CrystalField::Trigonal {
                dq: 0.0,
                dsigma: f64::NAN,
                dtau: 0.0,
            },
            CrystalField::SquarePlanar {
                ten_dq: f64::NEG_INFINITY,
                ds: 0.0,
            },
        ];
        for kind in kinds {
            assert!(matches!(crystal_field(kind), Err(Error::InvalidInput(_))));
        }
    }
}
