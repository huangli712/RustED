//
// Project : RustED (风荷)
// File    : src/solver/full_spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity solver of the finite-temperature full spectrum
//

use crate::basis::FactorId;
use crate::dense::Matrix;
use crate::diagonalization::{DiagOpts, ThermalState};
use crate::error::Error;
use crate::greens::LehmannOpts;
use crate::solver::types::{ImpurityInput, ImpurityOutput, ImpuritySolver};

use crate::diagonalization::diagonalize;
use crate::greens::lehmann_single;
use crate::solver::dyson::output;
use crate::solver::problem::{build, conserved_blocks};

/// The solver on the finite-temperature full spectrum: the bath of
/// every impurity mode is a chain discretized as `ImpurityInput::bath`
/// says, the Hamiltonian of the impurity, of the
/// chains and of their couplings is diagonalized on its whole Fock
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
        let (space, hamiltonian, baths, matrix_bath) = build(input)?;
        let blocks = conserved_blocks(&space, &hamiltonian)?;
        let diagonalized = diagonalize(&hamiltonian, &space, &blocks, &DiagOpts::default())?;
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
        let lehmann = lehmann_single(&state, opts.clone())?;
        let count = input.delta_iw.len();
        let ns: Vec<i64> = (0..count).map(|n| n as i64).collect();
        let mut g = vec![Matrix::zeros_shape(orbitals, orbitals); count];
        for a in 0..orbitals {
            for b in 0..orbitals {
                for (n, &z) in lehmann
                    .term_list(a, b, &opts)?
                    .imfreq(&ns)
                    .iter()
                    .enumerate()
                {
                    g[n].set(a, b, z);
                }
            }
        }
        // the retarded Green's function on the real axis
        let points = input.omega.len();
        let mut ret = vec![Matrix::zeros_shape(orbitals, orbitals); points];
        if points > 0 {
            for a in 0..orbitals {
                for b in 0..orbitals {
                    let values = lehmann
                        .term_list(a, b, &opts)?
                        .retarded(input.omega, input.eta)?;
                    for (k, &z) in values.iter().enumerate() {
                        ret[k].set(a, b, z);
                    }
                }
            }
        }
        // the occupations are read once the self-energies are found
        output(input, baths, matrix_bath, g, ret, || {
            input
                .modes
                .iter()
                .map(|mode| state.n(*mode))
                .collect::<Result<Vec<f64>, Error>>()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::basis::{Factor, Space, Spin};
    use crate::ops::{Elem, Expr};
    use crate::solver::types::{BathMethod, SolverMode};

    use crate::greens::iomega;
    use crate::grid::uniform_grid;
    use crate::ops::constant;

    /// The space of `count` spinless fermionic modes and their ids.
    fn modes(count: usize) -> (Space, Vec<FactorId>) {
        let space = Space::new(
            (0..count)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let ids = (0..count).map(FactorId::new).collect();
        (space, ids)
    }

    /// The space of one Hubbard site, the modes `(up, down)`, and their
    /// ids.
    fn atom() -> (Space, Vec<FactorId>) {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("space");
        (space, vec![FactorId::new(0), FactorId::new(1)])
    }

    /// The hybridization function vanishing identically: `count`
    /// matrices of `orbitals x orbitals`.
    fn none(orbitals: usize, count: usize) -> Vec<Matrix> {
        vec![Matrix::zeros_shape(orbitals, orbitals); count]
    }

    /// Whether two lists of matrices agree entry by entry.
    fn agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                f.nrows() == e.nrows()
                    && f.ncols() == e.ncols()
                    && (0..f.nrows()).all(|i| {
                        (0..f.ncols()).all(|j| (f.get(i, j) - e.get(i, j)).abs() < tolerance)
                    })
            })
    }

    /// The half-filled Hubbard atom has the atomic self-energy
    /// `Sigma(i omega) = U / 2 + U^2 / (4 i omega)`, the occupation
    /// `1 / 2` and no bath.
    #[test]
    fn the_half_filled_atom_has_the_atomic_self_energy() {
        let (u, beta, n) = (1.7, 12.0, 128);
        let (space, ids) = atom();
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
            delta_iw: &none(2, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: u / 2.0,
            h_int,
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        assert!(output.baths.iter().all(Option::is_none));
        for a in 0..2 {
            assert!((output.occupations[a] - 0.5).abs() < 1e-12);
        }
        let exact: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(2, 2);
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
            agree(&output.sigma_iw, &exact, 1e-12),
            "{:?}",
            output.sigma_iw[0]
        );
    }

    /// An off-diagonal hybridization, a wrong matrix shape, no data, a
    /// duplicated mode, a non-fermionic mode and inconsistent
    /// imaginary-time data are rejected.
    #[test]
    fn invalid_inputs_are_rejected() {
        let (beta, n, mu) = (10.0, 32, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let (space, ids) = modes(2);
        let mut off_diagonal = none(2, n);
        off_diagonal[0].set(0, 1, Complex::ONE);
        let wrong_shapes = vec![Matrix::zeros_shape(1, 1); n];
        let two = none(2, n);
        let one = none(1, n);
        let empty: [Matrix; 0] = [];
        let no_taus: [f64; 0] = [];
        let mut on_tau = none(2, 4);
        on_tau[1].set(0, 0, Complex::ONE);
        let duplicated = [ids[0], ids[0]];
        let single = [FactorId::new(0)];
        let bad_taus = [0.0, beta, 1.0, 2.0];
        /// One input: the modes, the hybridization function on the
        /// Matsubara axis and on the imaginary time, and the times.
        type Case<'a> = (&'a [FactorId], &'a [Matrix], &'a [Matrix], &'a [f64]);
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
                mode: SolverMode::Spectrum,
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
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        assert!(matches!(
            FullSpectrumSolver.solve(&input),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A bath given directly and a fitted one give the solution of the
    /// bath discretized on the grid holding its levels: a single bath
    /// level on one mode from `BathMethod::Star`, without any data in
    /// the input, and from `BathMethod::Fitted`, the Weiss field of the
    /// self-energy being the one of the bath.
    #[test]
    fn a_star_bath_given_directly_and_a_fitted_one_are_the_one_on_the_grid() {
        let (beta, n, mu) = (10.0, 128, 0.3);
        let grid = uniform_grid(-4.0, 4.0, 41).expect("grid");
        let (eps, v) = (0.4, 0.5f64.sqrt());
        let (space, ids) = modes(1);
        let delta: Vec<Matrix> = (0..n)
            .map(|k| {
                let z = Complex::new(0.0, iomega(beta, k as i64));
                let mut matrix = Matrix::zeros_shape(1, 1);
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
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let on_grid = FullSpectrumSolver.solve(&input).expect("solution");
        // the level given directly, a weight that counts for nothing
        // beside it, and no data at all
        let given = ImpurityInput {
            bath: BathMethod::Star(&[vec![(3.0, 0.0), (eps, v * v)]]),
            delta_iw: &none(1, n),
            grid: &[],
            ..input.clone()
        };
        let direct = FullSpectrumSolver.solve(&given).expect("solution");
        let bath = direct.baths[0].as_ref().expect("a bath");
        assert_eq!(bath.energies.len(), 1);
        assert_eq!(bath.residual, 0.0);
        assert!(agree(&direct.g_iw, &on_grid.g_iw, 1e-12));
        assert!(agree(&direct.sigma_iw, &on_grid.sigma_iw, 1e-12));
        assert!((direct.occupations[0] - on_grid.occupations[0]).abs() < 1e-12);
        // the level fitted to the data, started from the grid
        let fitted = ImpurityInput {
            bath: BathMethod::Fitted(1),
            ..input.clone()
        };
        let output = FullSpectrumSolver.solve(&fitted).expect("solution");
        let bath = output.baths[0].as_ref().expect("a bath");
        assert_eq!(bath.energies.len(), 1);
        assert!(bath.residual < 1e-8, "{}", bath.residual);
        assert!(agree(&output.g_iw, &on_grid.g_iw, 1e-6));
        assert!(agree(&output.sigma_iw, &on_grid.sigma_iw, 1e-6));
    }

    /// A star bath without a list per mode or with a negative weight, a
    /// fitted bath without a level or on the imaginary time are
    /// rejected.
    #[test]
    fn invalid_bath_methods_are_rejected() {
        let (beta, n) = (10.0, 32);
        let (space, ids) = modes(2);
        let delta = none(2, n);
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
            mode: SolverMode::Spectrum,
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
        let no_level = ImpurityInput {
            bath: BathMethod::Fitted(0),
            ..input.clone()
        };
        let taus: Vec<f64> = (0..n).map(|j| beta * (j as f64 + 0.5) / n as f64).collect();
        let on_tau = ImpurityInput {
            bath: BathMethod::Fitted(2),
            delta_tau: &delta,
            taus: &taus,
            ..input.clone()
        };
        for input in [&one_list, &negative, &no_level, &on_tau] {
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
    /// broadening or one that is not a number is rejected.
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
            delta_iw: &none(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: Expr::new(Complex::from(eps), vec![Elem::Number(ids[0])]),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        assert_eq!(output.g_omega.len(), omega.len());
        let pi = std::f64::consts::PI;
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
        let star: Vec<(f64, Matrix)> = levels[0]
            .iter()
            .map(|&(e, w)| {
                let mut weight = Matrix::zeros(1);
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
            delta_iw: &none(1, n),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            mode: SolverMode::Spectrum,
            ensemble: &[],
        };
        let output = FullSpectrumSolver.solve(&input).expect("solution");
        let found = output.g_omega[0].get(0, 0);
        assert!((found - green).abs() < 1e-12, "{found} against {green}");
    }
}
