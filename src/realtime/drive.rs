//
// Project : RustED (风荷)
// File    : src/realtime/drive.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : evolution under a driven Hamiltonian by the midpoint rule
//           and by the fourth-order Magnus rule, with the error
//           estimate of a halved step
//

use super::{OperatorEvolution, OperatorEvolutionOpts, TrackSpec};
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;

/// The step Hamiltonians of the midpoint rule for the driven
/// Hamiltonian `h(t)`: the step `k` of the `nt` steps of width `dt`
/// carries the constant `h(t_k + dt / 2)`, `t_k = k dt`. The
/// coefficients of `h(t)` are frozen at the midpoints: a coefficient
/// that is itself a function of the time is read there and held.
pub fn midpoint_steps(nt: usize, dt: f64, h: impl Fn(f64) -> Expr) -> Vec<Expr> {
    (0..nt)
        .map(|k| {
            let t = (k as f64 + 0.5) * dt;
            h(t).frozen(t)
        })
        .collect()
}

/// The evolution of the thermal state of `h0` under the driven
/// Hamiltonian `h(t)` for the `nt` steps of width `opts.dt` of
/// `OperatorEvolution::piecewise`: the step `k` is the constant
/// `h(t_k + dt / 2)`, a rule of second order in `dt`.
///
/// # Errors
/// Returns the errors of `OperatorEvolution::piecewise`, among them
/// `Error::CapacityExceeded` when the stored operator blocks exceed
/// the budget of `opts`.
pub fn drive(
    h0: &Expr,
    h: impl Fn(f64) -> Expr,
    nt: usize,
    space: &Space,
    blocks: &[BlockBasis],
    tracked: TrackSpec<Expr>,
    opts: &OperatorEvolutionOpts,
) -> Result<OperatorEvolution, Error> {
    let steps = midpoint_steps(nt, opts.dt, h);
    OperatorEvolution::piecewise(h0, &steps, space, blocks, tracked, opts)
}

/// The error estimate of a halved step: the largest distance, over the
/// tracked observables and the times `t_n` common to both evolutions,
/// between the expectation values of the `coarse` evolution and of the
/// `fine` one, which must have run with half the step over the same
/// time. The distance is of the order of the rule, second for the
/// midpoint rule of `drive`, fourth for the rule of `drive_fourth_order`:
/// the finer evolution lies a third of it away from the limit under the
/// first rule, a fifteenth under the second.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `fine` evolution that does not
/// halve the step of the `coarse` one over the same time, and the
/// errors of `OperatorEvolution::expectation`.
pub fn halving_error(coarse: &OperatorEvolution, fine: &OperatorEvolution) -> Result<f64, Error> {
    let dt = coarse.dt();
    if fine.n_steps() != 2 * coarse.n_steps()
        || fine.dt() <= 0.0
        || (2.0 * fine.dt() - dt).abs() > 1e-9 * dt
    {
        return Err(Error::InvalidInput(
            "halving_error: the fine evolution must halve the step of the coarse one".to_owned(),
        ));
    }
    let mut error: f64 = 0.0;
    for index in 0..coarse.n_observables() {
        for n in 0..=coarse.n_steps() {
            let difference =
                (coarse.expectation(index, n)? - fine.expectation(index, 2 * n)?).abs();
            error = error.max(difference);
        }
    }
    Ok(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use fir::complex::Complex;

    use crate::hilbert::{Factor, FactorId, Sector};
    use crate::operators::{Coef, Term};

    use crate::realtime::magnus::{NODES, WEIGHTS};

    use crate::operators::{spin_sminus, spin_splus, spin_sz};
    use crate::realtime::magnus::{drive_fourth_order, drive_refined, fourth_order_steps};
    use crate::testing::whole_sector;

    /// The angular frequency of the drive.
    const OMEGA: f64 = 2.5;

    /// The spin-1/2 site of the tests with its whole-space sector and
    /// its Pauli matrices.
    struct Site {
        space: Space,
        sector: Sector,
        sx: Expr,
        sz: Expr,
    }

    /// The amplitude `a(t)` of the `sigma^x` component of the drive.
    fn amplitude(t: f64) -> f64 {
        (OMEGA * t).cos() + 0.3
    }

    /// The amplitude `b(t)` of the `sigma^z` component of the drive.
    fn field(t: f64) -> f64 {
        (0.7 * OMEGA * t).sin() - 0.2
    }

    /// The spin-1/2 site of the tests.
    fn site() -> Site {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let sector = whole_sector(&space);
        let id = FactorId::new(0);
        Site {
            space,
            sector,
            sx: spin_splus(id) + spin_sminus(id),
            sz: spin_sz(id).scale(Complex::from(2.0)),
        }
    }

    /// The driven Hamiltonian `a(t) sigma^x + b(t) sigma^z`, which does
    /// not commute with itself at different times.
    fn driven(site: &Site, t: f64) -> Expr {
        site.sx.clone().scale(Complex::from(amplitude(t)))
            + site.sz.clone().scale(Complex::from(field(t)))
    }

    /// The evolution of the site under the drive for the `nt` steps of
    /// the total time `total`, from the thermal state at the inverse
    /// temperature `beta` of `h(0)`, tracking `sigma^z` and `sigma^x`,
    /// by the midpoint rule or by the fourth-order one.
    fn run(
        site: &Site,
        fourth: bool,
        nt: usize,
        total: f64,
        beta: f64,
        budget: usize,
    ) -> Result<OperatorEvolution, Error> {
        let observables = [site.sz.clone(), site.sx.clone()];
        let tracked = TrackSpec {
            modes: &[],
            observables: &observables,
        };
        let opts = OperatorEvolutionOpts {
            dt: total / nt as f64,
            beta,
            budget,
        };
        let (space, blocks) = (&site.space, [BlockBasis::Fock(site.sector.clone())]);
        let h0 = driven(site, 0.0);
        if fourth {
            drive_fourth_order(&h0, |t| driven(site, t), nt, space, &blocks, tracked, &opts)
        } else {
            drive(&h0, |t| driven(site, t), nt, space, &blocks, tracked, &opts)
        }
    }

    /// `<sigma^z>` and `<sigma^x>` at the time `total` in the state
    /// evolved by the fourth-order Runge-Kutta method under the drive
    /// from the thermal state at the inverse temperature `beta` of
    /// `h(0)`: `200000` steps of the Schrodinger equation.
    fn reference(total: f64, beta: f64) -> [f64; 2] {
        // the eigenstates of `a(0) sigma^x + b(0) sigma^z` and their weights
        let (a0, b0) = (amplitude(0.0), field(0.0));
        let r = (a0 * a0 + b0 * b0).sqrt();
        let (cos, sin) = (b0 / r, a0 / r);
        let half = ((1.0 + cos) / 2.0).sqrt();
        let other = ((1.0 - cos) / 2.0).sqrt().copysign(sin);
        let states = [(half, other), (-other, half)];
        let (hot, cold) = ((beta * r).exp(), (-beta * r).exp());
        let weights = [cold / (hot + cold), hot / (hot + cold)];
        // `d psi / dt = -i (a(t) sigma^x + b(t) sigma^z) psi`
        let f = |t: f64, p: Complex, q: Complex| {
            let (a, b) = (Complex::from(amplitude(t)), Complex::from(field(t)));
            let i = Complex::new(0.0, -1.0);
            (i * (b * p + a * q), i * (a * p - b * q))
        };
        let steps = 200_000;
        let h = total / steps as f64;
        let mut values = [0.0; 2];
        for (state, &weight) in states.iter().zip(&weights) {
            let (mut p, mut q) = (Complex::from(state.0), Complex::from(state.1));
            for k in 0..steps {
                let t = k as f64 * h;
                let (k1p, k1q) = f(t, p, q);
                let (k2p, k2q) = f(t + h / 2.0, p + k1p.scale(h / 2.0), q + k1q.scale(h / 2.0));
                let (k3p, k3q) = f(t + h / 2.0, p + k2p.scale(h / 2.0), q + k2q.scale(h / 2.0));
                let (k4p, k4q) = f(t + h, p + k3p.scale(h), q + k3q.scale(h));
                p += (k1p + (k2p + k3p).scale(2.0) + k4p).scale(h / 6.0);
                q += (k1q + (k2q + k3q).scale(2.0) + k4q).scale(h / 6.0);
            }
            values[0] += weight * (p.re * p.re + p.im * p.im - q.re * q.re - q.im * q.im);
            values[1] += weight * 2.0 * (p.conj() * q).re;
        }
        values
    }

    /// Under the non-commuting drive `a(t) sigma^x + b(t) sigma^z` the
    /// distance of two evolutions shrinks by four at each halving of the
    /// step: the midpoint rule is of second order. The finer of the two
    /// finest evolutions lies a third of their distance away from the
    /// Runge-Kutta reference.
    #[test]
    fn the_midpoint_rule_converges_at_second_order() {
        let (total, beta) = (1.6, 0.8);
        let site = site();
        let runs: Vec<OperatorEvolution> = [20usize, 40, 80, 160, 320]
            .iter()
            .map(|&nt| run(&site, false, nt, total, beta, usize::MAX).expect("evolution"))
            .collect();
        let errors: Vec<f64> = runs
            .windows(2)
            .map(|pair| halving_error(&pair[0], &pair[1]).expect("halving error"))
            .collect();
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.5 && ratio < 4.5, "{errors:?}");
        }
        let exact = reference(total, beta);
        let (coarse, fine) = (&runs[runs.len() - 2], &runs[runs.len() - 1]);
        for (index, &value) in exact.iter().enumerate() {
            let coarse_value = coarse
                .expectation(index, coarse.n_steps())
                .expect("value")
                .re;
            let fine_value = fine.expectation(index, fine.n_steps()).expect("value").re;
            let ratio = (fine_value - value).abs() / (coarse_value - fine_value).abs();
            assert!(
                ratio > 0.25 && ratio < 0.42,
                "{index}: {fine_value} vs {value}, ratio {ratio}"
            );
        }
    }

    /// The stored operator blocks are bounded by the budget of the
    /// settings.
    #[test]
    fn the_budget_bounds_the_stored_operators() {
        let site = site();
        assert!(matches!(
            run(&site, false, 20, 1.6, 0.8, 16),
            Err(Error::CapacityExceeded { .. })
        ));
        let evolution = run(&site, false, 20, 1.6, 0.8, usize::MAX).expect("evolution");
        assert!(evolution.history_bytes() > 16);
    }

    /// The error estimate needs a fine evolution with half the step of
    /// the coarse one.
    #[test]
    fn a_mismatched_pair_is_refused() {
        let site = site();
        let coarse = run(&site, false, 20, 1.6, 0.8, usize::MAX).expect("evolution");
        let fine = run(&site, false, 40, 1.6, 0.8, usize::MAX).expect("evolution");
        assert!(halving_error(&coarse, &fine).expect("error") > 0.0);
        assert!(matches!(
            halving_error(&fine, &coarse),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            halving_error(&coarse, &coarse),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The steps carry the drive frozen at the midpoints of the steps.
    #[test]
    fn the_steps_carry_the_midpoints() {
        let site = site();
        let steps = midpoint_steps(3, 0.5, |t| site.sz.clone().scale(Complex::from(t)));
        assert_eq!(steps.len(), 3);
        for (k, step) in steps.iter().enumerate() {
            let matrix = step
                .assemble(&site.space, &site.sector, &site.sector, 0.0)
                .expect("matrix");
            let t = (k as f64 + 0.5) * 0.5;
            assert!((matrix.get(0, 0).re + t).abs() < 1e-14);
            assert!((matrix.get(1, 1).re - t).abs() < 1e-14);
        }
    }

    /// The expression with its coefficients made functions of the time,
    /// `f(t)` times each of them: the time dependence carried by the
    /// coefficients of the expression and not by the closure `h(t)`.
    fn timed(expr: &Expr, f: fn(f64) -> f64) -> Expr {
        Expr::from_terms(
            expr.terms()
                .iter()
                .map(|term| {
                    let c = term.coef.at(0.0);
                    Term {
                        coef: Coef::Time(Arc::new(move |t| c * Complex::from(f(t)))),
                        ops: term.ops.clone(),
                    }
                })
                .collect(),
        )
    }

    /// A drive that carries its time dependence in its coefficients is
    /// frozen at the midpoints too: whatever the time a step is
    /// assembled at, it is the Hamiltonian of its midpoint.
    #[test]
    fn a_drive_in_the_coefficients_is_frozen_at_the_midpoints() {
        let site = site();
        let steps = midpoint_steps(3, 0.5, |_| {
            timed(&site.sx, amplitude) + timed(&site.sz, field)
        });
        for (k, step) in steps.iter().enumerate() {
            let t = (k as f64 + 0.5) * 0.5;
            let found = step
                .assemble(&site.space, &site.sector, &site.sector, t + 7.0)
                .expect("matrix");
            let exact = driven(&site, t)
                .assemble(&site.space, &site.sector, &site.sector, 0.0)
                .expect("matrix");
            assert_eq!(found, exact, "the step {k}");
        }
    }

    /// The same drive with its time dependence in the coefficients of
    /// the expression: sampled at the midpoints, the rule is of second
    /// order as well, while a coefficient read at the start of a step
    /// makes it of the first one.
    #[test]
    fn a_drive_in_the_coefficients_converges_at_second_order() {
        let (total, beta) = (1.6, 0.8);
        let site = site();
        let run = |nt: usize| {
            let observables = [site.sz.clone(), site.sx.clone()];
            let tracked = TrackSpec {
                modes: &[],
                observables: &observables,
            };
            let opts = OperatorEvolutionOpts {
                dt: total / nt as f64,
                beta,
                budget: usize::MAX,
            };
            drive(
                &driven(&site, 0.0),
                |_| timed(&site.sx, amplitude) + timed(&site.sz, field),
                nt,
                &site.space,
                &[BlockBasis::Fock(site.sector.clone())],
                tracked,
                &opts,
            )
        };
        let runs: Vec<OperatorEvolution> = [20usize, 40, 80, 160, 320]
            .iter()
            .map(|&nt| run(nt).expect("evolution"))
            .collect();
        let errors: Vec<f64> = runs
            .windows(2)
            .map(|pair| halving_error(&pair[0], &pair[1]).expect("halving error"))
            .collect();
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 3.5 && ratio < 4.5, "{errors:?}");
        }
    }

    /// Under the non-commuting drive `a(t) sigma^x + b(t) sigma^z` the
    /// distance of two fourth-order evolutions shrinks by sixteen at
    /// each halving of the step: the rule is of fourth order. The finer
    /// of the two finest evolutions lies a fifteenth of their distance
    /// away from the Runge-Kutta reference.
    #[test]
    fn the_fourth_order_rule_converges_at_fourth_order() {
        let (total, beta) = (1.6, 0.8);
        let site = site();
        let runs: Vec<OperatorEvolution> = [20usize, 40, 80, 160]
            .iter()
            .map(|&nt| run(&site, true, nt, total, beta, usize::MAX).expect("evolution"))
            .collect();
        let errors: Vec<f64> = runs
            .windows(2)
            .map(|pair| halving_error(&pair[0], &pair[1]).expect("halving error"))
            .collect();
        for pair in errors.windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(ratio > 14.0 && ratio < 18.0, "{errors:?}");
        }
        let exact = reference(total, beta);
        let (coarse, fine) = (&runs[runs.len() - 2], &runs[runs.len() - 1]);
        for (index, &value) in exact.iter().enumerate() {
            let coarse_value = coarse
                .expectation(index, coarse.n_steps())
                .expect("value")
                .re;
            let fine_value = fine.expectation(index, fine.n_steps()).expect("value").re;
            let ratio = (fine_value - value).abs() / (coarse_value - fine_value).abs();
            assert!(
                ratio > 0.05 && ratio < 0.09,
                "{index}: {fine_value} vs {value}, ratio {ratio}"
            );
        }
    }

    /// A drive that carries its time dependence in its coefficients is
    /// frozen at the two Gauss nodes of every step and combined with
    /// the weights of the rule: whatever the time a step is assembled
    /// at, it is the effective Hamiltonian of its half step.
    #[test]
    fn a_drive_in_the_coefficients_is_frozen_at_the_nodes() {
        let site = site();
        let (dt, nt) = (0.5, 2);
        let steps = fourth_order_steps(nt, dt, |_| {
            timed(&site.sx, amplitude) + timed(&site.sz, field)
        });
        assert_eq!(steps.len(), 2 * nt);
        let ((c1, c2), (a, b)) = (NODES, WEIGHTS);
        let matrix = |time: f64| {
            driven(&site, time)
                .assemble(&site.space, &site.sector, &site.sector, 0.0)
                .expect("matrix")
        };
        for k in 0..nt {
            let t = k as f64 * dt;
            let (h1, h2) = (matrix(t + c1 * dt), matrix(t + c2 * dt));
            for (step, (p, q)) in steps[2 * k..2 * k + 2].iter().zip([(b, a), (a, b)]) {
                let found = step
                    .assemble(&site.space, &site.sector, &site.sector, t + 7.0)
                    .expect("matrix");
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let expected =
                        h1.get(i, j) * Complex::from(p) + h2.get(i, j) * Complex::from(q);
                    assert!(
                        (found.get(i, j) - expected).abs() < 1e-14,
                        "the step {k}, ({i}, {j}): {} against {expected}",
                        found.get(i, j)
                    );
                }
            }
        }
    }

    /// A drive that commutes with itself at every time, `f(t) sigma^z`,
    /// is integrated by its integral `theta(t) = int_0^t f`: from the
    /// thermal state of `sigma^x`, `<sigma^x>(t_n)` is
    /// `-tanh(beta) cos(2 theta(t_n))` within `1e-11` for `800` steps of
    /// the fourth-order rule, stored at the `800` steps alone.
    #[test]
    fn a_commuting_drive_follows_its_integral() {
        let (total, beta, nt) = (1.6, 0.8, 800);
        let site = site();
        let observables = [site.sx.clone()];
        let tracked = TrackSpec {
            modes: &[],
            observables: &observables,
        };
        let opts = OperatorEvolutionOpts {
            dt: total / nt as f64,
            beta,
            budget: usize::MAX,
        };
        let evolution = drive_fourth_order(
            &site.sx,
            |t| site.sz.clone().scale(Complex::from(amplitude(t))),
            nt,
            &site.space,
            &[BlockBasis::Fock(site.sector.clone())],
            tracked,
            &opts,
        )
        .expect("evolution");
        assert_eq!(evolution.n_steps(), nt);
        assert!((evolution.dt() - total / nt as f64).abs() < 1e-18);
        for n in 0..=evolution.n_steps() {
            let t = n as f64 * evolution.dt();
            let theta = (OMEGA * t).sin() / OMEGA + 0.3 * t;
            let expected = -beta.tanh() * (2.0 * theta).cos();
            let found = evolution.expectation(0, n).expect("value").re;
            assert!(
                (found - expected).abs() < 1e-11,
                "{t}: {found} against {expected}"
            );
        }
    }

    /// The refined drive halves its step until the halving error of the
    /// tracked observables falls below the tolerance and returns the
    /// finer evolution of the pair with that error, at the Runge-Kutta
    /// reference within the tolerance. A tolerance that cannot be met
    /// leaves the finest evolution and the error of its pair, infinite
    /// without a halving and zero without a tracked observable; a
    /// negative tolerance is refused.
    #[test]
    fn the_refined_drive_meets_the_tolerance() {
        let (total, beta) = (1.6, 0.8);
        let site = site();
        let observables = [site.sz.clone(), site.sx.clone()];
        let tracked = TrackSpec {
            modes: &[],
            observables: &observables,
        };
        let opts = OperatorEvolutionOpts {
            dt: total / 5.0,
            beta,
            budget: usize::MAX,
        };
        let (space, blocks) = (&site.space, [BlockBasis::Fock(site.sector.clone())]);
        let (h0, h) = (driven(&site, 0.0), |t: f64| driven(&site, t));
        let (evolution, error) =
            drive_refined(&h0, h, 5, 1e-9, 10, space, &blocks, tracked, &opts).expect("refined");
        assert!(error <= 1e-9 && error > 0.0, "{error:e}");
        for (index, &value) in reference(total, beta).iter().enumerate() {
            let found = evolution
                .expectation(index, evolution.n_steps())
                .expect("value")
                .re;
            assert!((found - value).abs() < 1e-9, "{index}: {found} vs {value}");
        }
        // a tolerance that cannot be met
        let (last, error) =
            drive_refined(&h0, h, 5, 0.0, 2, space, &blocks, tracked, &opts).expect("refined");
        assert_eq!(last.n_steps(), 4 * 5);
        assert!(error > 0.0);
        // no halving
        let (first, error) =
            drive_refined(&h0, h, 5, 1e-9, 0, space, &blocks, tracked, &opts).expect("refined");
        assert_eq!(first.n_steps(), 5);
        assert!(error.is_infinite());
        // no tracked observable
        let tracked = TrackSpec {
            modes: &[],
            observables: &[],
        };
        let (_, error) =
            drive_refined(&h0, h, 5, 0.0, 10, space, &blocks, tracked, &opts).expect("refined");
        assert_eq!(error, 0.0);
        // a negative tolerance, and no step
        assert!(drive_refined(&h0, h, 5, -1.0, 1, space, &blocks, tracked, &opts).is_err());
        assert_eq!(
            drive_refined(&h0, h, 0, 1e-9, 1, space, &blocks, tracked, &opts)
                .expect_err("no step")
                .to_string(),
            "invalid input: drive_refined: at least one step is needed"
        );
    }
}
