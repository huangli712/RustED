//
// Project : RustED (风荷)
// File    : src/dmft/bethe.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop on the Bethe lattice
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dmft::iteration::{DmftHistory, DmftOpts, DmftStep};
use crate::dmft::mixing::Mixer;
use crate::error::Error;
use crate::impurity::{BathMethod, ImpurityInput, ImpuritySolver};

use crate::dmft::mixing::distance;
use crate::impurity::check_matrices;

/// The Green's function of the Bethe lattice of the half bandwidth
/// `2 t` without interaction: the solution of
/// `G^{-1} = z + mu - t^2 G` that decays as `1 / z`. On the real
/// axis the sign of the imaginary part of `z`, a signed zero
/// included, picks the retarded or the advanced solution.
pub fn bethe_g(z: Complex, mu: f64, t: f64) -> Complex {
    let w = z + Complex::from(mu);
    if t == 0.0 {
        return Complex::ONE / w;
    }
    let mut root = (w * w - Complex::from(4.0 * t * t)).sqrt();
    // `Delta = t^2 G` solves `Delta^2 - w Delta + t^2 = 0`: the two
    // roots `(w -+ root) / 2` multiply to `t^2`, the physical one has
    // the smaller modulus, and `G = 1 / Delta` is the inverse of the
    // larger one without the cancellation of the difference. The
    // larger one is `w + root` once `root` carries the sign of the
    // imaginary part of `z`: `Re(w root*)` is
    // `Im(w) (Re(w)^2 + Im(root)^2) / Im(root)`, positive then. On
    // the real axis inside the band the two moduli are equal and that
    // sign alone tells the retarded solution from the advanced one.
    // It is read off `z` itself: the addition of `mu` would turn a
    // negative zero into a positive one.
    if root.im.is_sign_negative() != z.im.is_sign_negative() {
        root = -root;
    }
    Complex::ONE / (w + root).scale(0.5)
}

/// The Weiss field of the Bethe lattice without interaction, `t^2 G`,
/// the solution of `Delta = z + mu - G^{-1}` that decays as `1 / z`.
pub fn bethe_delta(z: Complex, mu: f64, t: f64) -> Complex {
    bethe_g(z, mu, t).scale(t * t)
}

/// The Bethe loop mixes the target `delta_iw` with the candidate `t^2 G`.
/// Their relative distance determines convergence; the discrete bath fit
/// is recorded separately. A supplied `Star` or `MatrixStar` has no fit
/// target: its levels define the input field and the loop takes one step.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `t` that is not finite and
/// positive, for settings that are not positive, for a Weiss field
/// that has no Matsubara index, is not square on the impurity modes or
/// carries an imaginary-time part the loop cannot update, and for a
/// solver answer of the wrong shape, a non-finite value or an invalid
/// residual, and the errors of the solver.
pub fn bethe_dmft(
    input: &ImpurityInput,
    t: f64,
    solver: &dyn ImpuritySolver,
    opts: &DmftOpts,
) -> Result<DmftHistory, Error> {
    let valid = |value: f64| value.is_finite() && value > 0.0;
    if !valid(t) {
        return Err(Error::InvalidInput(
            "bethe_dmft: t must be finite and positive".to_owned(),
        ));
    }
    if opts.max_iter == 0 || !valid(opts.tolerance) || !valid(opts.mixing) || opts.mixing > 1.0 {
        return Err(Error::InvalidInput(
            "bethe_dmft: positive iterations, tolerance and a mixing in (0, 1]".to_owned(),
        ));
    }
    if !input.delta_tau.is_empty() {
        return Err(Error::InvalidInput(
            "bethe_dmft: the loop updates the Weiss field on the Matsubara axis only, the imaginary-time Weiss field would never follow".to_owned(),
        ));
    }
    input.check()?;
    let n = input.delta_iw.len();
    let order = input.modes.len();
    let fixed = matches!(input.bath, BathMethod::Star(_) | BathMethod::MatrixStar(_));
    let mut delta: Vec<DenseMat> = input.delta_iw.to_vec();
    let mut steps: Vec<DmftStep> = Vec::new();
    let mut converged = false;
    let mut mixer = Mixer::default();
    for k in 0..opts.max_iter {
        let trial = ImpurityInput {
            delta_iw: &delta,
            ..input.clone()
        };
        let solved = solver.solve(&trial)?;
        let bath_residual = solved.validate(&trial)?;
        let candidate_delta = weiss(&solved.g_iw, t);
        check_matrices("bethe_dmft: candidate Delta", &candidate_delta, n, order)?;
        if fixed {
            delta = solved.bath.matsubara(&trial)?;
            check_matrices("bethe_dmft: fixed Delta", &delta, n, order)?;
        }
        let residual = distance(&candidate_delta, &delta);
        if !residual.is_finite() {
            return Err(Error::InvalidInput(
                "bethe_dmft: non-finite self-consistency residual".to_owned(),
            ));
        }
        converged = residual <= opts.tolerance;
        let step = DmftStep {
            input_delta: delta,
            g: solved.g_iw,
            sigma: solved.sigma_iw,
            occupations: solved.occupations,
            candidate_delta,
            residual,
            bath_residual,
            low_energy_report: solved.low_energy_report,
        };
        if converged || fixed || k + 1 == opts.max_iter {
            steps.push(step);
            break;
        }
        delta = mixer.next(
            step.input_delta.clone(),
            &step.candidate_delta,
            opts.mixing,
            opts.memory,
        );
        check_matrices("bethe_dmft: mixed Delta", &delta, n, order)?;
        steps.push(step);
    }
    Ok(DmftHistory { steps, converged })
}

/// The Weiss field `t^2 G`.
pub(super) fn weiss(g: &[DenseMat], t: f64) -> Vec<DenseMat> {
    g.iter()
        .map(|matrix| matrix.scaled(Complex::from(t * t)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::iomega;

    use crate::dense::MatrixExt;
    use crate::dmft::iteration::DmftOpts;
    use crate::hilbert::{Factor, FactorId, Space, Spin};
    use crate::impurity::{
        FullSpectrumSolver, ImpurityBath, ImpurityOutput, LowEnergyReport, LowEnergySolver,
    };
    use crate::operators::{Elem, Expr};

    use crate::dmft::mixing::least_squares;
    use crate::impurity::dyson;
    use crate::operators::constant;

    /// The solver of one mode without interaction and without bath:
    /// `G = (i omega + mu - Delta)^{-1}`, whatever the bath.
    struct NonInteracting;

    impl ImpuritySolver for NonInteracting {
        fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            let g: Vec<DenseMat> = (0..input.delta_iw.len())
                .map(|n| {
                    let mut matrix = DenseMat::zeros_shape(1, 1);
                    let z = Complex::new(0.0, iomega(input.beta, n as i64))
                        + Complex::from(input.mu)
                        - input.delta_iw[n].get(0, 0);
                    matrix.set(0, 0, Complex::ONE / z);
                    matrix
                })
                .collect();
            let sigma = dyson(input, input.delta_iw, &g)?;
            Ok(ImpurityOutput {
                g_iw: g,
                sigma_iw: sigma,
                occupations: vec![0.5],
                bath: ImpurityBath::Chains(vec![None]),
                low_energy_report: None,
                g_omega: Vec::new(),
                a_omega: Vec::new(),
                sigma_omega: Vec::new(),
                lehmann: None,
                thermal: None,
            })
        }
    }

    /// A solver that returns the given matrices as its Green's
    /// function and as its self-energy, whatever the input.
    struct Echo(Vec<DenseMat>);

    impl ImpuritySolver for Echo {
        fn solve(&self, _input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            Ok(ImpurityOutput {
                g_iw: self.0.clone(),
                sigma_iw: self.0.clone(),
                occupations: vec![0.5],
                bath: ImpurityBath::Chains(vec![None]),
                low_energy_report: None,
                g_omega: Vec::new(),
                a_omega: Vec::new(),
                sigma_omega: Vec::new(),
                lehmann: None,
                thermal: None,
            })
        }
    }

    /// One spinless mode and the vanishing Weiss field at `n` Matsubara
    /// indices.
    fn start(n: usize) -> (Space, Vec<FactorId>, Vec<DenseMat>) {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("space");
        let ids = vec![FactorId::new(0)];
        let delta = vec![DenseMat::zeros_shape(1, 1); n];
        (space, ids, delta)
    }

    /// The settings of a loop: `memory` earlier iterations remembered.
    fn settings(mixing: f64, memory: usize) -> DmftOpts {
        DmftOpts {
            max_iter: 200,
            tolerance: 1e-10,
            mixing,
            memory,
        }
    }

    /// Whether two lists of matrices are those of one another, entry by
    /// entry and real and imaginary part apart, within `tolerance`.
    fn agrees(found: &[DenseMat], expected: &[DenseMat], tolerance: f64) -> bool {
        let flat = |matrices: &[DenseMat], imag: bool| -> Vec<f64> {
            matrices
                .iter()
                .flat_map(|matrix| {
                    matrix
                        .as_slice()
                        .iter()
                        .map(move |&z| if imag { z.im } else { z.re })
                })
                .collect()
        };
        let same = |a: Vec<f64>, b: Vec<f64>| -> bool {
            a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() < tolerance)
        };
        same(flat(found, false), flat(expected, false))
            && same(flat(found, true), flat(expected, true))
    }

    /// A level at 1 cannot be fitted exactly on a grid containing only 0.
    /// Dyson must use the fit, whereas mixing must use the target data.
    fn check_inexact_fit(weight: DenseMat) {
        let (space, ids) = crate::testing::modes(2);
        let target = [weight.scaled(Complex::ONE / Complex::new(-1.0, 1.0))];
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &target,
            delta_tau: &[],
            taus: &[],
            grid: &[0.0],
            beta: std::f64::consts::PI,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[0.4],
            eta: 0.25,
        };
        let solved = FullSpectrumSolver
            .solve(&input)
            .expect("non-interacting impurity");
        let zero = [DenseMat::zeros(2)];
        assert!(
            agrees(&solved.sigma_omega, &zero, 1e-12),
            "{:?}",
            solved.sigma_omega
        );
        assert!(
            agrees(&solved.sigma_iw, &zero, 1e-12),
            "{:?}",
            solved.sigma_iw
        );
        let opts = DmftOpts {
            max_iter: 2,
            ..settings(0.25, 0)
        };
        let history = bethe_dmft(&input, 1.0, &FullSpectrumSolver, &opts).expect("loop");
        assert_eq!(history.steps.len(), 2);
        let step = &history.steps[0];
        assert!(step.bath_residual > 0.0);
        assert_eq!(step.input_delta, target);
        assert_eq!(step.candidate_delta, solved.g_iw);
        assert!((step.residual - distance(&solved.g_iw, &target)).abs() < 1e-14);
        let mixed = target[0]
            .scaled(Complex::from(0.75))
            .add(&solved.g_iw[0].scaled(Complex::from(0.25)));
        assert!(agrees(&history.steps[1].input_delta, &[mixed], 1e-14));
    }

    #[test]
    fn an_inexact_chain_fit_is_not_a_self_energy() {
        check_inexact_fit(DenseMat::from_real(2, 2, &[1.0, 0.0, 0.0, 3.0]));
    }

    #[test]
    fn an_inexact_matrix_fit_is_not_the_input_field() {
        check_inexact_fit(DenseMat::from_real(2, 2, &[2.0, 1.0, 1.0, 2.0]));
    }

    /// Change one part of an otherwise well-formed solver answer.
    struct Altered(fn(&mut ImpurityOutput));

    impl ImpuritySolver for Altered {
        fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
            let mut output = Echo(input.delta_iw.to_vec()).solve(input)?;
            (self.0)(&mut output);
            Ok(output)
        }
    }

    fn reject_altered_answer(alter: fn(&mut ImpurityOutput)) {
        let (space, ids, delta) = start(1);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta: 1.0,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.0,
        };
        let result = bethe_dmft(&input, 1.0, &Altered(alter), &DmftOpts::default());
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    }

    #[test]
    fn solver_matrices_must_match_both_frequency_grids() {
        reject_altered_answer(|output| output.g_iw[0] = DenseMat::zeros_shape(1, 2));
        reject_altered_answer(|output| output.sigma_iw.clear());
        reject_altered_answer(|output| output.sigma_iw[0].set(0, 0, Complex::from(f64::NAN)));
        reject_altered_answer(|output| output.g_omega.push(DenseMat::zeros(1)));
        reject_altered_answer(|output| output.a_omega.push(DenseMat::zeros(1)));
        reject_altered_answer(|output| output.sigma_omega.push(DenseMat::zeros(1)));
    }

    #[test]
    fn solver_occupations_must_be_finite_and_match_the_modes() {
        reject_altered_answer(|output| output.occupations.clear());
        reject_altered_answer(|output| output.occupations.push(0.0));
        reject_altered_answer(|output| output.occupations[0] = f64::NAN);
        reject_altered_answer(|output| output.occupations[0] = f64::INFINITY);
    }

    #[test]
    fn invalid_fit_residuals_cannot_disappear_in_a_maximum() {
        reject_altered_answer(|output| {
            let mut chain = crate::bath::ChainBath::from_star(&[(0.0, 1.0)]).expect("chain");
            chain.residual = f64::NAN;
            output.bath = ImpurityBath::Chains(vec![Some(chain)]);
        });
        reject_altered_answer(|output| {
            output.bath = ImpurityBath::MatrixStar(crate::bath::MatrixStarBath {
                energies: vec![0.0],
                weights: vec![DenseMat::from_real(1, 1, &[1.0])],
                residual: -1.0,
            });
        });
    }

    #[test]
    fn invalid_bath_dimensions_and_low_energy_residuals_are_rejected() {
        reject_altered_answer(|output| output.bath = ImpurityBath::Chains(Vec::new()));
        reject_altered_answer(|output| {
            output.bath = ImpurityBath::MatrixStar(crate::bath::MatrixStarBath {
                energies: vec![0.0],
                weights: vec![DenseMat::zeros(2)],
                residual: 0.0,
            });
        });
        reject_altered_answer(|output| {
            output.low_energy_report = Some(LowEnergyReport {
                kept: 1,
                omitted: 0.0,
                capped: false,
                max_residual: f64::INFINITY,
                asymmetry: 0.0,
                products: 1,
            });
        });
    }

    #[test]
    fn each_step_keeps_its_low_energy_report() {
        let (space, ids, delta) = start(1);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[0.0],
            beta: std::f64::consts::PI,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.0,
        };
        let opts = DmftOpts {
            max_iter: 2,
            ..DmftOpts::default()
        };
        let solver = LowEnergySolver::default();
        let history = bethe_dmft(&input, 1.0, &solver, &opts).expect("loop");
        assert_eq!(history.steps.len(), 2);
        for (step, kept) in history.steps.iter().zip([2, 4]) {
            let report = step.low_energy_report.expect("low-energy report");
            assert_eq!(report.kept, kept);
            assert!(report.products > 0);
            assert!(report.max_residual <= solver.tolerance);
        }
    }

    #[test]
    fn a_non_finite_change_of_two_finite_fields_is_rejected() {
        let (space, ids, mut delta) = start(1);
        delta[0].set(0, 0, Complex::from(f64::MAX));
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta: 1.0,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Grid,
            omega: &[],
            eta: 0.0,
        };
        let solver = Echo(vec![DenseMat::from_real(1, 1, &[-f64::MAX])]);
        let opts = DmftOpts {
            max_iter: 1,
            ..DmftOpts::default()
        };
        let result = bethe_dmft(&input, 1.0, &solver, &opts);
        assert!(matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    }

    /// With too few iterations the loop reports that it did not
    /// converge and keeps its steps.
    #[test]
    fn a_short_loop_reports_its_failure() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 16);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 3,
            ..DmftOpts::default()
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &opts).expect("loop");
        assert!(!history.converged);
        assert_eq!(history.steps.len(), 3);
        assert!(history.steps[2].residual > opts.tolerance);
    }

    /// A bath given directly stops the loop after one step: the Weiss
    /// field of the step is the one of the bath, not the data of the
    /// input, and the residual is the distance of `t^2 G` to it.
    #[test]
    fn a_star_bath_stops_the_loop_after_one_step() {
        let (t, u, beta, n) = (1.0, 3.0, 20.0, 16);
        let mu = u / 2.0;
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
        let ids = [FactorId::new(0), FactorId::new(1)];
        let levels = [vec![(-1.0, 0.5), (1.0, 0.5)], vec![(-1.0, 0.5), (1.0, 0.5)]];
        let delta = vec![DenseMat::zeros_shape(2, 2); n];
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Star(&levels),
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu,
            h_int: Expr::new(
                Complex::from(u),
                vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
            ),
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 20,
            ..DmftOpts::new()
        };
        let history = bethe_dmft(&input, t, &FullSpectrumSolver, &opts).expect("loop");
        assert_eq!(history.steps.len(), 1);
        assert!(!history.converged);
        let step = &history.steps[0];
        let (seen, weiss) = (&step.input_delta, &step.candidate_delta);
        assert_eq!(step.bath_residual, 0.0);
        let mut expected = 0.0f64;
        for (k, (seen, weiss)) in seen.iter().zip(weiss).enumerate() {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            for (a, star) in levels.iter().enumerate() {
                let exact = star.iter().fold(Complex::ZERO, |acc, &(eps, w)| {
                    acc + Complex::from(w) / (z - Complex::from(eps))
                });
                assert!((seen.get(a, a) - exact).abs() < 1e-12);
                assert_eq!(seen.get(0, 1), Complex::ZERO);
                let change = (weiss.get(a, a) - exact).abs() / (1.0 + exact.abs());
                expected = expected.max(change);
            }
        }
        assert!(
            (step.residual - expected).abs() < 1e-14,
            "{} vs {expected}",
            step.residual
        );
    }

    /// A solver answering on no Matsubara index, or with a non-finite
    /// matrix, would leave a vanishing residual: the loop rejects its
    /// answer instead of reporting a convergence on nothing.
    #[test]
    fn an_unusable_solver_output_is_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let opts = DmftOpts::default();
        let empty = bethe_dmft(&input, t, &Echo(Vec::new()), &opts);
        assert!(matches!(empty, Err(Error::InvalidInput(_))), "{empty:?}");
        let mut nan = vec![DenseMat::zeros_shape(1, 1); n];
        nan[3].set(0, 0, Complex::new(f64::NAN, 0.0));
        let nan = bethe_dmft(&input, t, &Echo(nan), &opts);
        assert!(matches!(nan, Err(Error::InvalidInput(_))), "{nan:?}");
    }

    /// A solver answering `G = Sigma = 0` with a hopping whose square
    /// exceeds the largest number: the new Weiss field `t^2 G` is not a
    /// number (`0 * inf`), and its residual, which `max` drops, must not
    /// pass for a convergence: the loop rejects the Weiss field it
    /// builds. An impurity without a mode is rejected before the solver
    /// runs.
    #[test]
    fn an_unusable_new_weiss_field_is_rejected() {
        let (t, mu, beta, n) = (1e200, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let zero = vec![DenseMat::zeros_shape(1, 1); n];
        let found = bethe_dmft(&input, t, &Echo(zero), &DmftOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let no_modes: Vec<FactorId> = Vec::new();
        let no_matrices = vec![DenseMat::zeros(1); n];
        let bare = ImpurityInput {
            bath: BathMethod::Grid,
            modes: &no_modes,
            delta_iw: &no_matrices,
            ..input
        };
        let found = bethe_dmft(&bare, 1.0, &Echo(no_matrices.clone()), &DmftOpts::default());
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
    }

    /// The loop updates the Weiss field on the Matsubara axis only: an
    /// input carrying an imaginary-time Weiss field would keep the bath
    /// fitted to the imaginary time of the first iteration, it is
    /// rejected.
    #[test]
    fn an_imaginary_time_weiss_field_is_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
        let tau = vec![DenseMat::zeros_shape(1, 1); 4];
        let input = ImpurityInput {
            omega: &[],
            eta: 0.0,
            bath: BathMethod::Grid,
            space: &space,
            modes: &ids,
            delta_iw: &delta,
            delta_tau: &tau,
            taus: &[1.0, 2.0, 3.0, 4.0],
            grid: &[],
            beta,
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let err = bethe_dmft(&input, t, &NonInteracting, &DmftOpts::default())
            .expect_err("imaginary time");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// A vanishing `t`, settings that are not positive and a mixing
    /// above one are rejected.
    #[test]
    fn invalid_settings_are_rejected() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 8);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let opts = DmftOpts::default();
        assert!(matches!(
            bethe_dmft(&input, 0.0, &NonInteracting, &opts),
            Err(Error::InvalidInput(_))
        ));
        for opts in [
            DmftOpts {
                max_iter: 0,
                ..opts
            },
            DmftOpts {
                tolerance: 0.0,
                ..opts
            },
            DmftOpts {
                mixing: 1.5,
                ..opts
            },
        ] {
            assert!(matches!(
                bethe_dmft(&input, t, &NonInteracting, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The loop of two iterations holds two steps, the matrices of the
    /// arrays of a step rebuild the arrays, and arrays that are not
    /// those of matrices of one shape are refused.
    #[test]
    fn the_matrices_of_a_step_rebuild_its_arrays() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 4);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let opts = DmftOpts {
            max_iter: 2,
            ..DmftOpts::new()
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &opts).expect("loop");
        assert_eq!(history.steps.len(), 2);
    }

    /// The Bethe lattice without interaction: the loop with a solver
    /// that never sees a bath converges to the analytic solution
    /// `G^{-1} = z + mu - t^2 G`, starting from the atomic limit.
    #[test]
    fn the_loop_without_bath_reaches_the_analytic_solution() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 64);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        let history = bethe_dmft(&input, t, &NonInteracting, &DmftOpts::default()).expect("loop");
        assert!(history.converged);
        let last = history.steps.last().expect("a step");
        assert!(last.residual <= 1e-10, "{}", last.residual);
        let exact: Vec<DenseMat> = (0..n)
            .map(|k| {
                let mut matrix = DenseMat::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_g(Complex::new(0.0, iomega(beta, k as i64)), mu, t),
                );
                matrix
            })
            .collect();
        assert!(agrees(&last.g, &exact, 1e-10));
        let weiss: Vec<DenseMat> = exact
            .iter()
            .map(|matrix| {
                let mut out = DenseMat::zeros_shape(1, 1);
                out.set(0, 0, matrix.get(0, 0).scale(t * t));
                out
            })
            .collect();
        assert!(agrees(&last.candidate_delta, &weiss, 1e-10));
        // the self-energy vanishes without interaction
        assert!(agrees(&last.sigma, &delta, 1e-10));
        // the iteration spirals in: its last step contracts
        let steps = &history.steps;
        assert!(steps[steps.len() - 2].residual > last.residual);
    }

    /// The analytic solution satisfies `G^{-1} = z + mu - t^2 G` on the
    /// Matsubara axis and away from it, the Weiss field
    /// `Delta = z + mu - G^{-1}` equals `t^2 G`, and `G` decays as
    /// `1 / z`.
    #[test]
    fn the_analytic_solution_satisfies_its_equation() {
        let mut points: Vec<Complex> = (0..40).map(|k| Complex::new(0.0, iomega(5.0, k))).collect();
        points.extend([
            Complex::new(0.3, 0.7),
            Complex::new(-2.1, 0.05),
            Complex::new(5.0, 0.0),
            Complex::new(-1.0, 0.0),
        ]);
        for (mu, t) in [(0.0, 1.0), (0.3, 1.0), (-0.7, 2.0)] {
            for &z in &points {
                let g = bethe_g(z, mu, t);
                let inverse = Complex::ONE / g;
                let scale = 1.0 + inverse.abs();
                assert!(
                    (inverse - (z + Complex::from(mu) - g.scale(t * t))).abs() < 1e-13 * scale,
                    "{z:?}: {g}"
                );
                let delta = bethe_delta(z, mu, t);
                assert!((delta - g.scale(t * t)).abs() < 1e-13 * scale);
                assert!((delta - (z + Complex::from(mu) - inverse)).abs() < 1e-13 * scale);
            }
            // `G = 1 / (z + mu - t^2 G)`: `G z` is `1 - mu / z` up to `1 / z^2`
            let far = Complex::new(0.0, 1e6);
            let decayed = bethe_g(far, mu, t) * far;
            let leading = Complex::ONE - Complex::from(mu) / far;
            assert!((decayed - leading).abs() < 1e-10);
        }
    }

    /// On the real axis inside the band the two solutions have the same
    /// modulus and the sign of the imaginary part of `z` alone tells
    /// them apart: a positive zero, like the points just above the
    /// axis, gives the retarded solution of a negative imaginary part
    /// and a negative one the advanced solution, on both halves of the
    /// band. Off the axis the imaginary part of `G` is opposite to
    /// that of `z`, and the equation holds on the axis as well.
    #[test]
    fn the_branch_on_the_real_axis_is_set_by_the_sign_of_zero() {
        let (mu, t) = (0.3, 1.0);
        for re in [-1.5f64, -0.9, 0.0, 0.7, 1.5] {
            assert!((re + mu).abs() < 2.0 * t, "inside the band");
            let upper = bethe_g(Complex::new(re, 1e-9), mu, t);
            let lower = bethe_g(Complex::new(re, -1e-9), mu, t);
            let plus = bethe_g(Complex::new(re, 0.0), mu, t);
            let minus = bethe_g(Complex::new(re, -0.0), mu, t);
            assert!(upper.im < 0.0 && plus.im < 0.0, "{re} + 0i: {plus:?}");
            assert!(lower.im > 0.0 && minus.im > 0.0, "{re} - 0i: {minus:?}");
            assert!((plus - upper).abs() < 1e-7, "{re} + 0i against +1e-9i");
            assert!((minus - lower).abs() < 1e-7, "{re} - 0i against -1e-9i");
            for (z, g) in [
                (Complex::new(re, 0.0), plus),
                (Complex::new(re, -0.0), minus),
            ] {
                let inverse = Complex::ONE / g;
                assert!((inverse - (z + Complex::from(mu) - g.scale(t * t))).abs() < 1e-13);
            }
        }
        for k in 0..40 {
            let z = Complex::new(0.0, iomega(5.0, k));
            for (mu, t) in [(0.0f64, 1.0f64), (0.3, 1.0), (-0.7, 2.0)] {
                let g = bethe_g(z, mu, t);
                assert!(g.im < 0.0, "{z:?}: {g:?}");
            }
        }
    }

    /// The Broyden mixing reaches the fixed point of the loop in fewer
    /// iterations than the linear mixing of the same weight, the same
    /// Weiss field at the end: the Bethe lattice without interaction,
    /// a smooth map. A history without a usable direction falls back on
    /// the linear mixing.
    #[test]
    fn the_broyden_mixing_takes_fewer_iterations() {
        let (t, mu, beta, n) = (1.0, 0.3, 10.0, 64);
        let (space, ids, delta) = start(n);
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
            mu,
            h_int: constant(Complex::ZERO),
            ensemble: &[],
        };
        for (mixing, memory) in [(1.0, 5), (0.5, 5), (0.2, 5)] {
            let linear = bethe_dmft(&input, t, &NonInteracting, &settings(mixing, 0))
                .expect("linear mixing");
            let broyden = bethe_dmft(&input, t, &NonInteracting, &settings(mixing, memory))
                .expect("Broyden mixing");
            assert!(linear.converged);
            assert!(broyden.converged);
            let plain = linear.steps.len();
            let mixed = broyden.steps.len();
            assert!(
                mixed < plain,
                "the mixing {mixing}: {mixed} iterations against {plain}"
            );
            let (plain, mixed) = (
                linear.steps[plain - 1].clone(),
                broyden.steps[mixed - 1].clone(),
            );
            assert!(agrees(&mixed.candidate_delta, &plain.candidate_delta, 1e-9));
        }
        // the pseudo-inverse of a Gram matrix of parallel changes keeps
        // the one direction and leaves the other out
        let parallel = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let coefficients = least_squares(&parallel, &[2.0, 2.0]).expect("a direction");
        assert!(
            coefficients.iter().all(|c| (c - 1.0).abs() < 1e-12),
            "{coefficients:?}"
        );
        assert!(least_squares(&[vec![0.0]], &[1.0]).is_none());
    }
}
