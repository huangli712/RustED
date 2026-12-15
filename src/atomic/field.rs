//
// Project : RustED (风荷)
// File    : src/atomic/field.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the crystal field of a `d` shell in the real spherical harmonics,
//           parameterized by its symmetry and its strengths
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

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

    use crate::testing::{deviation, eigenvalues, values_close};

    use crate::atomic::shell::spin_orbit;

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

    /// The cubic field puts `e_g` `10Dq` above `t_2g`.
    #[test]
    fn the_cubic_field_separates_eg_from_t2g() {
        let h = crystal_field(CrystalField::Cubic { ten_dq: 2.5 }).expect("cubic");
        let diagonal = (0..5).map(|a| h.get(a, a).re).collect::<Vec<_>>();
        assert_eq!(diagonal, [1.5, -1.0, -1.0, 1.5, -1.0]);
        assert!(values_close(
            &eigenvalues(&h),
            &[-1.0, -1.0, -1.0, 1.5, 1.5]
        ));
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
        assert!(values_close(&eigenvalues(&h), &expected));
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
                values_close(&eigenvalues(&h), &expected),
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
