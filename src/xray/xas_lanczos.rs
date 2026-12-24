//
// Project : RustED (风荷)
// File    : src/xray/xas_lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of the core-hole Hamiltonian by the Lanczos
//           tridiagonalization: the absorption through the path
//

use std::f64::consts::PI;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::krylov::ResolventOpts;
use crate::lineshape::Broadening;
use crate::ops::Expr;
use crate::thermal::ThermalState;
use crate::xray::common::SpectralCurve;
use crate::xray::path::Path;
use crate::xray::xas::XasOpts;

use crate::blocks::check_blocks;
use crate::lineshape::line;
use crate::vector::inner;
use crate::xray::common::{check_common, check_grid};

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d`, the one-core-hole Hamiltonian `h_hole`
/// resolved by the Lanczos tridiagonalization instead of the
/// diagonalization: the resolvent of every initial state `m` is taken at
/// the complex energies `omega - edge + E_m + i gamma`, the Lorentzian
/// of the broadening being the line of the core hole,
/// `I(omega) = sum_m p_m -(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>`,
/// with `gamma` the half width at the energy, the one of the Lorentzian
/// or the one a table of widths interpolates there. A Gaussian or a
/// Voigt profile takes the lines of the Ritz states of the Krylov bases
/// the resolvent certifies at the energies, `I(omega) = sum_m p_m sum_j
/// w_j L(omega - edge - theta_j + E_m)`. The hole blocks are Fock
/// blocks, the blocks of the `initial` spectrum
/// may be projected. The populations, the `cutoff` and the `edge` are
/// those of `xas`; `lanczos` certifies the solutions of the resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for a hole block without a state, for
/// the errors of `xas` about the options, the errors of the Lanczos path
/// about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `lanczos.krylov`
/// vectors, and the errors of `Expr::transitions`.
pub fn xas_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d: &Expr,
    opts: &XasOpts,
    lanczos: &ResolventOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    opts.width.check(opts.broadening)?;
    check_blocks(hole_blocks, "xas_lanczos")?;
    let path = Path::new(initial, h_hole, space, hole_blocks, opts.edge, *lanczos)?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![0.0; opts.omega.len()];
    // a Lorentzian is taken at the complex energies, its half width the
    // imaginary part of the shifts; a Gaussian or a Voigt profile from
    // the lines of the Ritz states of the bases certified at the scale
    // of the line, the narrower of its two widths
    let (scale, by_lines) = match opts.broadening {
        Broadening::Lorentzian(gamma) => (gamma, false),
        Broadening::Gaussian(sigma) => (sigma, true),
        Broadening::Voigt { sigma, gamma } => (sigma.min(gamma), true),
    };
    for (p, block) in first.blocks().iter().enumerate() {
        let absorption = path.absorption(d, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            if by_lines {
                let shifts = path.shifts(&opts.omega, energy, scale);
                let measures =
                    path.measures(&absorption, &block.basis, &block.evecs, m, &shifts)?;
                for (theta, mass) in measures {
                    for (x, &omega) in intensity.iter_mut().zip(&opts.omega) {
                        *x += population
                            * mass
                            * line(opts.broadening, omega - (theta - energy + opts.edge));
                    }
                }
            } else {
                // the half width at every energy of the grid: the one of
                // the broadening, or the one a table gives there
                let half_widths: Vec<f64> = opts
                    .omega
                    .iter()
                    .map(|&omega| match opts.width.at(opts.broadening, omega) {
                        Broadening::Lorentzian(gamma) => gamma,
                        _ => scale,
                    })
                    .collect();
                let shifts = path.shifts_at(&opts.omega, energy, &half_widths);
                let (lifted, solutions) =
                    path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
                for (i, x) in solutions.iter().enumerate() {
                    intensity[i] -= population * inner(&lifted, x).im / PI;
                }
            }
        }
    }
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::rng::Xorshift64;

    use fir::math::{max_abs_diff_rel, stepped_grid};
    use fir::testing::is_close_slices;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::blocks::Projection;
    use crate::dense::Matrix;
    use crate::diagonalization::DiagOpts;
    use crate::lineshape::LineWidth;
    use crate::ops::{Elem, Term};
    use crate::xray::IncidentLight;

    use crate::diagonalization::diagonalize;
    use crate::xray::{incoming_operators, spectroscopy_sectors, xas};

    use crate::testing::{blocks, excitation, fermions, ion, number_operator, random};

    /// The sparse product of a Hamiltonian on a Fock block is the dense
    /// matrix product.
    #[test]
    fn the_sparse_product_is_the_dense_product() {
        let space = fermions(4);
        let h = excitation(0, 1)
            + excitation(1, 0)
            + number_operator(-0.7, 0)
            + number_operator(0.3, 2)
            + Expr::from_terms(vec![Term::new(
                Complex::from(4.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            )]);
        let sector = Sector::new(&space, &[]).expect("sector");
        let n = sector.len();
        let mut rng = Xorshift64::new(3);
        let x = random(n, &mut rng);
        let sparse = h
            .transitions(&space, &sector, &sector, 0.0)
            .expect("transitions")
            .to_csr(n, n)
            .expect("csr")
            .matvec(&x)
            .expect("matvec");
        let a = h.assemble(&space, &sector, &sector, 0.0).expect("assemble");
        let mut dense = vec![Complex::ZERO; n];
        for (r, y) in dense.iter_mut().enumerate() {
            for (c, &x_c) in x.iter().enumerate() {
                *y += a.get(r, c) * x_c;
            }
        }
        assert!(max_abs_diff_rel(&sparse, &dense) < 1e-13);
    }

    /// What cannot serve is refused: a non-Hermitian Hamiltonian, a
    /// projected hole block, a hole block without a state, hole blocks
    /// sharing a state, a spectrum of another space and a tolerance no
    /// rounding reaches.
    #[test]
    fn bad_requests_are_refused() {
        let (space, h, transition) = ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let d_in = incoming_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let xas_opts = XasOpts {
            omega: stepped_grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
        };
        // a projected hole block: the first state of the sector alone
        let n = holes[0].len();
        let mut column = Matrix::zeros_shape(n, 1);
        column.set(0, 0, Complex::ONE);
        let projected = vec![BlockBasis::Projected(
            Projection::new(holes[0].clone(), column).expect("projection"),
        )];
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &projected,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a hole block without a state
        let void = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(void.is_empty());
        let err = xas_lanczos(
            &initial,
            &h,
            &space,
            std::slice::from_ref(&void),
            &d_in,
            &xas_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect_err("an empty hole block");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "xas_lanczos: the block 0 holds no state"),
            "{err:?}"
        );
        // hole blocks sharing a state
        let twice = blocks(&[holes[0].clone(), holes[0].clone()]);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &twice,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a Hamiltonian that is not Hermitian
        let tilted = h.clone() + excitation(0, 2);
        assert!(
            xas_lanczos(
                &initial,
                &tilted,
                &space,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            )
            .is_err()
        );
        // a spectrum of another space
        let other = fermions(4);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &other,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a tolerance no rounding reaches
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &XasOpts { ..xas_opts.clone() },
                &ResolventOpts {
                    tolerance: 1e-20,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::NotConverged { .. })
        ));
    }

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// expected value.
    fn agree(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        is_close_slices(found, expected, tolerance * peak, 0.0)
    }

    /// A Gaussian and a Voigt profile on the Lanczos path are those of
    /// the diagonalization, the lines of the Ritz states of the certified
    /// bases; a table of half widths constant is the Lorentzian of its
    /// half width, and one that varies broadens the lines of the higher
    /// energies: the curve differs from the constant one and loses height
    /// there, the weight spreading beyond the grid.
    #[test]
    fn the_gaussian_the_voigt_and_the_table_are_the_diagonalized_ones() {
        let (space, h, transition) = ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let hole = diagonalize(&h, &space, &blocks(&holes), &opts).expect("hole");
        let d_in = incoming_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let lanczos = ResolventOpts {
            tolerance: 1e-11,
            krylov: 270,
            ..ResolventOpts::default()
        };
        let flat = LineWidth::Table(vec![(7.5, 0.3), (9.5, 0.3)]);
        let rising = LineWidth::Table(vec![(7.5, 0.1), (9.5, 0.6)]);
        let cases = [
            (Broadening::Gaussian(0.3), LineWidth::Constant),
            (
                Broadening::Voigt {
                    sigma: 0.2,
                    gamma: 0.15,
                },
                LineWidth::Constant,
            ),
            (Broadening::Lorentzian(0.3), flat.clone()),
        ];
        let mut curves = Vec::new();
        for (broadening, width) in cases {
            let xas_opts = XasOpts {
                omega: stepped_grid(8.5, 0.1, 60),
                edge: 0.0,
                cutoff: 0.0,
                broadening,
                width,
            };
            let expected = xas(&initial, &hole, &d_in, &xas_opts).expect("xas");
            let found = xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &lanczos,
            )
            .expect("xas_lanczos");
            assert!(expected.intensity.iter().all(|i| i.is_finite()));
            assert!(
                agree(&found.intensity, &expected.intensity, 1e-8),
                "{broadening:?}"
            );
            curves.push(found);
        }

        let rising = xas_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &XasOpts {
                omega: stepped_grid(8.5, 0.1, 60),
                edge: 0.0,
                cutoff: 0.0,
                broadening: Broadening::Lorentzian(0.3),
                width: rising,
            },
            &lanczos,
        )
        .expect("xas_lanczos");
        let flat = &curves[2];
        assert!(!agree(&rising.intensity, &flat.intensity, 1e-3));
        // the higher energies are the broader ones: lower there
        let high = |curve: &SpectralCurve| -> f64 {
            curve
                .intensity
                .iter()
                .zip(&curve.omega)
                .filter(|&(_, omega)| *omega > 9.3)
                .map(|(x, _)| *x)
                .sum()
        };
        assert!(high(&rising) < high(flat));
    }
}
