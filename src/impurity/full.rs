//
// Project : RustED (风荷)
// File    : src/impurity/full.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver of the finite-temperature full spectrum
//

use fir::linalg::DenseMat;

use crate::diagonalization::DiagonalizationOpts;
use crate::error::Error;
use crate::greens::LehmannOpts;
use crate::hilbert::FactorId;
use crate::impurity::input::ImpurityInput;
use crate::impurity::output::ImpurityOutput;
use crate::impurity::problem::ImpurityProblem;
use crate::impurity::solver::ImpuritySolver;
use crate::thermal::ThermalState;

use crate::diagonalization::diagonalize;
use crate::greens::lehmann_single;
use crate::impurity::output::complete;
use crate::impurity::problem::impurity_problem;
use crate::symmetry::conserved_blocks;

/// The solver on the finite-temperature full spectrum: the Hamiltonian
/// of the impurity and the discrete bath specified by `ImpurityInput::bath`
/// is diagonalized on its whole Fock
/// space, block by block on the particle-number sectors its terms keep
/// (`N_up` and `N_down`, else `N`, else the fermion parity), and the
/// Green's function comes from the Lehmann representation.
#[derive(Clone, Copy, Debug, Default)]
pub struct FullSpectrumSolver;

impl ImpuritySolver for FullSpectrumSolver {
    /// # Errors
    /// Returns the errors of `build`, of the diagonalization and of the
    /// Lehmann representation.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        let orbitals = input.modes.len();
        let ImpurityProblem {
            space,
            hamiltonian,
            bath,
        } = impurity_problem(input)?;
        let blocks = conserved_blocks(&space, &hamiltonian)?;
        let diagonalized = diagonalize(
            &hamiltonian,
            &space,
            &blocks,
            &DiagonalizationOpts::default(),
        )?;
        let state = ThermalState::new(diagonalized, input.beta)?;
        // `G_ab` for every pair of impurity modes, without pruning
        let channels: Vec<(FactorId, FactorId)> = input
            .modes
            .iter()
            .flat_map(|a| input.modes.iter().map(move |b| (*a, *b)))
            .collect();
        let opts = LehmannOpts {
            channels,
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts)?;
        let count = input.delta_iw.len();
        let ns: Vec<i64> = (0..count).map(|n| n as i64).collect();
        let mut g = vec![DenseMat::zeros_shape(orbitals, orbitals); count];
        for a in 0..orbitals {
            for b in 0..orbitals {
                for (n, &z) in lehmann
                    .terms(a, b, &Default::default())?
                    .imfreq(&ns)?
                    .iter()
                    .enumerate()
                {
                    g[n].set(a, b, z);
                }
            }
        }
        // the retarded Green's function on the real axis
        let points = input.omega.len();
        let mut ret = vec![DenseMat::zeros_shape(orbitals, orbitals); points];
        if points > 0 {
            for a in 0..orbitals {
                for b in 0..orbitals {
                    let values = lehmann
                        .terms(a, b, &Default::default())?
                        .retarded(input.omega, input.eta)?;
                    for (k, &z) in values.iter().enumerate() {
                        ret[k].set(a, b, z);
                    }
                }
            }
        }
        // the occupations are read once the self-energies are found
        let mut found = complete(input, bath, g, ret, None, || {
            input
                .modes
                .iter()
                .map(|mode| state.occupation(*mode))
                .collect::<Result<Vec<f64>, Error>>()
        })?;
        found.lehmann = Some(lehmann);
        found.thermal = Some(state);
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    use fir::complex::Complex;

    use fir::math::{iomega, linspace};

    use crate::hilbert::{Factor, Space, Spin};
    use crate::impurity::{BathMethod, ImpurityBath};
    use crate::operators::{Elem, Expr};

    use crate::impurity::problem::impurity_problem;
    use crate::operators::constant;
    use crate::testing::{hubbard_site, matrix_lists_close, modes, zero_hybridization};

    /// The half-filled Hubbard atom has the atomic self-energy
    /// `Sigma(i omega) = U / 2 + U^2 / (4 i omega)`, the occupation
    /// `1 / 2` and no bath.
    #[test]
    fn the_half_filled_atom_has_the_atomic_self_energy() {
        let (u, beta, n) = (1.7, 12.0, 128);
        let (space, ids) = hubbard_site();
        let h_int = Expr::new(
            Complex::from(u),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        );
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(2, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: u / 2.0,
            h_int,
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        let ImpurityBath::Chains(chains) = &output.bath else {
            panic!("expected chains")
        };
        assert!(chains.iter().all(Option::is_none));
        for a in 0..2 {
            assert!((output.occupations[a] - 0.5).abs() < 1e-12);
        }
        let exact: Vec<DenseMat> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = DenseMat::zeros_shape(2, 2);
                for a in 0..2 {
                    matrix.set(
                        a,
                        a,
                        Complex::from(u / 2.0) + Complex::from(u * u / 4.0) / z,
                    );
                }
                matrix
            })
            .collect();
        assert!(
            matrix_lists_close(&output.sigma_iw, &exact, 1e-12),
            "{:?}",
            output.sigma_iw[0]
        );
    }

    /// An off-diagonal hybridization, a wrong matrix shape, no data, a
    /// duplicated mode, a non-fermionic mode and inconsistent
    /// imaginary-time data are refused.
    #[test]
    fn invalid_inputs_are_refused() {
        let (beta, n, mu) = (10.0, 32, 0.3);
        let grid = linspace(-4.0, 4.0, 41);
        let (space, ids) = modes(2);
        let mut off_diagonal = zero_hybridization(2, n);
        off_diagonal[0].set(0, 1, Complex::ONE);
        let wrong_shapes = vec![DenseMat::zeros_shape(1, 1); n];
        let two = zero_hybridization(2, n);
        let one = zero_hybridization(1, n);
        let empty: [DenseMat; 0] = [];
        let no_taus: [f64; 0] = [];
        let mut on_tau = zero_hybridization(2, 4);
        on_tau[1].set(0, 0, Complex::ONE);
        let duplicated = [ids[0], ids[0]];
        let single = [FactorId::new(0)];
        let bad_taus = [0.0, beta, 1.0, 2.0];
        /// One input: the modes, the hybridization function on the
        /// Matsubara axis and on the imaginary time, and the times.
        type Case<'a> = (&'a [FactorId], &'a [DenseMat], &'a [DenseMat], &'a [f64]);
        let cases: [Case; 5] = [
            (&ids, &off_diagonal, &empty, &no_taus),
            (&ids, &wrong_shapes, &empty, &no_taus),
            (&ids, &empty, &empty, &no_taus),
            (&duplicated, &two, &empty, &no_taus),
            (&single, &one, &on_tau, &bad_taus),
        ];
        for (modes, delta_iw, delta_tau, taus) in cases {
            let input = ImpurityInput {
                omega: &[],
                eta: 0.0,
                bath: BathMethod::Grid,
                space: &space,
                modes,
                delta_iw,
                delta_tau,
                taus,
                grid: &grid,
                beta,
                mu,
                h_int: constant(Complex::ZERO),
                ensemble: &[],
            };
            assert!(matches!(
                FullSpectrumSolver.solve(&input),
                Err(Error::InvalidInput(_))
            ));
        }
        let spin = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &spin,
            modes: &single,
            delta_iw: &one,
            delta_tau: &empty,
            taus: &no_taus,
            grid: &grid,
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        assert!(matches!(
            FullSpectrumSolver.solve(&input),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A bath given directly gives the solution of the bath discretized
    /// on the grid holding its levels: a single bath level on one mode
    /// from `BathMethod::Star`, without any data in the input, the Weiss
    /// field of the self-energy being the one of the bath.
    #[test]
    fn a_star_bath_given_directly_is_the_one_on_the_grid() {
        let (beta, n, mu) = (10.0, 128, 0.3);
        let grid = linspace(-4.0, 4.0, 41);
        let (eps, v) = (0.4, 0.5f64.sqrt());
        let (space, ids) = modes(1);
        let delta: Vec<DenseMat> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = DenseMat::zeros_shape(1, 1);
                matrix.set(0, 0, Complex::from(v * v) / (z - Complex::from(eps)));
                matrix
            })
            .collect();
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &grid,
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let on_grid = FullSpectrumSolver.solve(&input).expect("solution");
        // the level given directly, a weight that counts for nothing
        // beside it, and no data at all
        let given = ImpurityInput {
            bath: BathMethod::Star(&[vec![(3.0, 0.0), (eps, v * v)]]),
            delta_iw: &zero_hybridization(1, n),
            grid: &[],
            ..input.clone()
        };
        let direct = FullSpectrumSolver.solve(&given).expect("solution");
        let ImpurityBath::Chains(chains) = &direct.bath else {
            panic!("expected chains")
        };
        let bath = chains[0].as_ref().expect("a bath");
        assert_eq!(bath.energies.len(), 1);
        assert_eq!(bath.residual, 0.0);
        assert!(matrix_lists_close(&direct.g_iw, &on_grid.g_iw, 1e-12));
        assert!(matrix_lists_close(
            &direct.sigma_iw,
            &on_grid.sigma_iw,
            1e-12
        ));
        assert!((direct.occupations[0] - on_grid.occupations[0]).abs() < 1e-12);
    }

    /// The output of the full spectrum carries the Lehmann representation
    /// and the thermal state of the impurity with its bath: for a level
    /// coupled to one bath level, `G(tau)` on a grid, `G(i omega_n)` on
    /// any points, the energy, `ln Z` and the occupation are those of the
    /// two by two single-particle problem. The problem is public: its
    /// space holds the impurity mode and the bath level.
    #[test]
    fn the_output_carries_the_lehmann_representation_and_the_thermal_state() {
        let (beta, n, mu) = (10.0, 8, 0.3);
        let (eps, weight) = (0.4, 0.5);
        let (space, ids) = modes(1);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Star(&[vec![(eps, weight)]]),
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        // the single-particle problem `[[eps_d - mu, V], [V, eps]]` with
        // `eps_d = 0` and `V^2 = weight`: its two levels and the weight
        // of the impurity mode on each
        let (a, b) = (-mu, eps);
        let half = (a - b) / 2.0;
        let away = (half * half + weight).sqrt();
        let levels = [(a + b) / 2.0 - away, (a + b) / 2.0 + away];
        let on_mode = [0.5 * (1.0 - half / away), 0.5 * (1.0 + half / away)];
        let fermi = |energy: f64| 1.0 / (1.0 + (beta * energy).exp());
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        let lehmann = output.lehmann.as_ref().expect("the Lehmann representation");
        let taus = [0.0, beta / 4.0, beta / 2.0, 3.0 * beta / 4.0, beta];
        let found = lehmann.tau(0, 0, &taus).expect("tau");
        for (&tau, &found) in taus.iter().zip(&found) {
            // the kernel of `G(tau) = -<T c(tau) c^dag>` summed over the
            // levels
            let exact: f64 = -levels
                .iter()
                .zip(on_mode)
                .map(|(&energy, w)| w * (-tau * energy).exp() / (1.0 + (-beta * energy).exp()))
                .sum::<f64>();
            assert!(
                (found.re - exact).abs() < 1e-12,
                "{tau}: {found:?} against {exact}"
            );
            assert!(found.im.abs() < 1e-12, "{tau}: {found:?}");
        }
        let ns = [0, 3, 20];
        let terms = lehmann.terms(0, 0, &Default::default()).expect("the terms");
        let found = terms.imfreq(&ns).expect("imfreq");
        for (&n, &found) in ns.iter().zip(&found) {
            let exact = levels
                .iter()
                .zip(on_mode)
                .fold(Complex::ZERO, |sum, (&energy, w)| {
                    sum + Complex::from(w)
                        / (Complex::new(0.0, iomega(beta, n)) - Complex::from(energy))
                });
            assert!(
                (found - exact).abs() < 1e-12,
                "{n}: {found:?} against {exact:?}"
            );
        }
        let thermal = output.thermal.as_ref().expect("the thermal state");
        let energy: f64 = levels.iter().map(|&energy| fermi(energy) * energy).sum();
        assert!((thermal.energy() - energy).abs() < 1e-12);
        let ln_z: f64 = levels
            .iter()
            .map(|&energy| (1.0 + (-beta * energy).exp()).ln())
            .sum();
        assert!((thermal.ln_partition_function() - ln_z).abs() < 1e-12);
        let occupation: f64 = levels
            .iter()
            .zip(on_mode)
            .map(|(&energy, w)| w * fermi(energy))
            .sum();
        assert!((thermal.occupation(ids[0]).expect("the occupation") - occupation).abs() < 1e-12);
        assert!((output.occupations[0] - occupation).abs() < 1e-12);
        // the impurity with its bath, as the solver builds it
        let problem = impurity_problem(&input).expect("the problem");
        assert_eq!(problem.space.n_factors(), 2);
        let ImpurityBath::Chains(chains) = &problem.bath else {
            panic!("expected chains, not a matrix bath")
        };
        assert_eq!(chains.len(), 1);
        assert_eq!(chains[0].as_ref().expect("a bath").energies, [eps]);
    }

    /// A star bath without a list per mode or with a negative weight is
    /// refused.
    #[test]
    fn invalid_bath_methods_are_refused() {
        let (beta, n) = (10.0, 32);
        let (space, ids) = modes(2);
        let delta = zero_hybridization(2, n);
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 0.0,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let one_list = ImpurityInput {
            bath: BathMethod::Star(&[vec![(0.0, 1.0)]]),
            ..input.clone()
        };
        let negative = ImpurityInput {
            bath: BathMethod::Star(&[vec![(0.0, -1.0)], vec![]]),
            ..input.clone()
        };
        for input in [&one_list, &negative] {
            assert!(
                matches!(FullSpectrumSolver.solve(input), Err(Error::InvalidInput(_))),
                "{:?}",
                FullSpectrumSolver.solve(input)
            );
        }
    }

    /// The real axis of the output: a non-interacting impurity with a
    /// star bath given directly has the retarded Green's function
    /// `(z + mu - eps - Delta(z))^{-1}` at `z = omega + i eta`, the
    /// spectral function `-Im G^R / pi` and the self-energy `eps`, the
    /// Weiss field on the real axis being the one of the bath. No
    /// frequency gives no matrix; a frequency without a positive
    /// broadening or one that is not a number is refused.
    #[test]
    fn the_real_axis_is_the_retarded_function_of_the_bath() {
        let (beta, n, mu) = (10.0, 64, 0.3);
        let (eps, v) = (-0.6, 0.5f64.sqrt());
        let (space, ids) = modes(1);
        let levels = [vec![(-1.0, 0.25), (0.4, v * v)]];
        let omega = [-2.0, -1.0, -0.3, 0.0, 0.7, 2.5];
        let eta = 0.2;
        let input = ImpurityInput {
            omega: &omega,
            eta,
            bath: BathMethod::Star(&levels),
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: Expr::new(Complex::from(eps), vec![Elem::Number(ids[0])]),
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        assert_eq!(output.g_omega.len(), omega.len());
        let pi = PI;
        for (k, &w) in omega.iter().enumerate() {
            let z = Complex::new(w, eta);
            let delta = levels[0].iter().fold(Complex::ZERO, |acc, &(e, weight)| {
                acc + Complex::from(weight) / (z - Complex::from(e))
            });
            let green = Complex::ONE / (z + Complex::from(mu) - Complex::from(eps) - delta);
            assert!(
                (output.g_omega[k].get(0, 0) - green).abs() < 1e-10,
                "{green}"
            );
            let spectral = Complex::from(-green.im / pi);
            assert!((output.a_omega[k].get(0, 0) - spectral).abs() < 1e-10);
            assert!((output.sigma_omega[k].get(0, 0) - Complex::from(eps)).abs() < 1e-9);
        }
        // no frequency: no matrix
        let quiet = ImpurityInput {
            omega: &[],
            eta: 0.0,
            ..input.clone()
        };
        let output = FullSpectrumSolver.solve(&quiet).expect("solution");
        assert!(output.g_omega.is_empty());
        assert!(output.a_omega.is_empty());
        assert!(output.sigma_omega.is_empty());
        // a frequency without a broadening, one that is not a number
        let not_a_number = [f64::NAN];
        for (omega, eta) in [(&omega[..], 0.0), (&not_a_number[..], 0.1)] {
            let input = ImpurityInput {
                omega,
                eta,
                ..input.clone()
            };
            assert!(
                matches!(
                    FullSpectrumSolver.solve(&input),
                    Err(Error::InvalidInput(_))
                ),
                "{:?}",
                FullSpectrumSolver.solve(&input)
            );
        }
    }

    /// A star bath of matrix weights couples the impurity modes by the
    /// positions of the modes among themselves, not by their
    /// identifiers: with a mode of the space ahead of the impurity ones
    /// the bath is built and the non-interacting Green's function is
    /// `G_00 = 1 / (z + mu - Delta)`.
    #[test]
    fn a_matrix_star_bath_follows_the_positions_of_the_modes() {
        let (beta, n, mu) = (10.0, 32, 0.3);
        // an idle mode first, the impurity mode at the identifier `1`
        let space = Space::new(vec![
            Factor::Fermion {
                site: 9,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("space");
        let ids = [FactorId::new(1)];
        let (eps, v) = (-0.6, 0.5f64.sqrt());
        let levels = [vec![(-1.0, 0.25), (eps, v * v)]];
        let star: Vec<(f64, DenseMat)> = levels[0]
            .iter()
            .map(|&(e, w)| {
                let mut weight = DenseMat::zeros(1);
                weight.set(0, 0, Complex::from(w));
                (e, weight)
            })
            .collect();
        let z = Complex::new(-0.3, 0.2);
        let delta = star.iter().fold(Complex::ZERO, |acc, &(e, ref w)| {
            acc + w.get(0, 0) / (z - Complex::from(e))
        });
        let green = Complex::ONE / (z + Complex::from(mu) - delta);
        let input = ImpurityInput {
            omega: &[z.re],
            eta: z.im,
            bath: BathMethod::MatrixStar(&star),
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        let found = output.g_omega[0].get(0, 0);
        assert!((found - green).abs() < 1e-12, "{found} against {green}");
    }
}
