//
// Project : RustED (风荷)
// File    : src/greens/wigner.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Wigner transform of the two-time Green's functions of
//           an evolution
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::FactorId;
use crate::realtime::OperatorEvolution;

/// The distributions are zeros where the spectral function is below
/// this cutoff.
const CUTOFF: f64 = 1e-12;

/// The transformed lesser component on the central times and on the
/// frequencies, the rows the central times.
type Lesser = Vec<Vec<Complex>>;

/// The window `g(tau)` of the Wigner transform on `[0, tau_max]`: even
/// in `tau` and `1` at `tau = 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WignerWindow {
    /// `1`: a frequency resolution of about `pi / tau_max`, the side
    /// lobes of `sin(x) / x`.
    Rectangular,

    /// `exp(-tau^2 / (2 sigma^2))`: a Gaussian kernel of the standard
    /// deviation `1 / sigma`.
    Gaussian {
        /// The width `sigma`, positive.
        sigma: f64,
    },

    /// `1` up to `tau_max - taper`, then
    /// `cos^2(pi (tau - tau_max + taper) / (2 taper))`: side lobes
    /// falling as `1 / omega^3`.
    CosineTaper {
        /// The length `taper` of the taper, in `(0, tau_max]`.
        taper: f64,
    },
}

impl WignerWindow {
    /// The window at `tau` of the support `[0, tau_max]`.
    fn value(self, tau: f64, tau_max: f64) -> f64 {
        match self {
            WignerWindow::Rectangular => 1.0,
            WignerWindow::Gaussian { sigma } => (-tau * tau / (2.0 * sigma * sigma)).exp(),
            WignerWindow::CosineTaper { taper } => {
                let start = tau_max - taper;
                if tau <= start {
                    1.0
                } else {
                    (PI * (tau - start) / (2.0 * taper)).cos().powi(2)
                }
            }
        }
    }

    /// The window on the support `[0, tau_max]`, or the reason it is not
    /// defined there.
    fn check(self, tau_max: f64) -> Result<(), Error> {
        let refuse = |what: &str| Error::InvalidInput(format!("WignerTransform::new: {what}"));
        match self {
            WignerWindow::Rectangular => Ok(()),
            WignerWindow::Gaussian { sigma } if sigma.is_finite() && sigma > 0.0 => Ok(()),
            WignerWindow::Gaussian { .. } => Err(refuse(
                "the Gaussian window needs a finite positive width sigma",
            )),
            WignerWindow::CosineTaper { taper }
                if taper.is_finite() && taper > 0.0 && taper <= tau_max =>
            {
                Ok(())
            }
            WignerWindow::CosineTaper { .. } => Err(refuse(
                "the cosine taper needs a finite length taper in (0, tau_max]",
            )),
        }
    }
}

/// The Wigner transform of the Green's functions of a tracked `mode` of
/// an `OperatorEvolution`: on the central times `T_j = j dt` and the differences
/// `tau_k = 2 k dt`,
/// `G^W(T_j, tau_k) = G(t_{j+k}, t_{j-k})`, for the centers
/// `k_max <= j <= nsteps - k_max`, where the window
/// `[0, tau_max]`, `tau_max = 2 k_max dt`, is complete.
///
/// The retarded component is defined on `tau >= 0` alone and is
/// transformed on that side; the lesser one on both, the two times
/// exchanged for `tau < 0`. Both take the trapezoid rule of the step
/// `2 dt`, half a weight at the ends, under the same even window.
#[derive(Clone, Debug)]
pub struct WignerTransform<'a> {
    /// The evolution.
    evolution: &'a OperatorEvolution,

    /// The tracked mode.
    mode: FactorId,

    /// The half width of the window of differences, in steps.
    k_max: usize,

    /// The window.
    window: WignerWindow,
}

impl<'a> WignerTransform<'a> {
    /// The transform of the tracked `mode` of the `evolution` over the
    /// differences `[0, 2 k_max dt]` under the `window`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for no step of difference, a window
    /// that needs more steps than the evolution holds, a mode that is
    /// not tracked and a window of a wrong parameter.
    pub fn new(
        evolution: &'a OperatorEvolution,
        mode: FactorId,
        k_max: usize,
        window: WignerWindow,
    ) -> Result<WignerTransform<'a>, Error> {
        let refuse = |what: String| Error::InvalidInput(format!("WignerTransform::new: {what}"));
        if k_max == 0 {
            return Err(refuse("at least one step of difference".to_owned()));
        }
        let nsteps = evolution.n_steps();
        if k_max > nsteps / 2 {
            return Err(refuse(format!(
                "the window of {k_max} steps of difference needs {} steps, the evolution holds {nsteps}",
                2 * k_max
            )));
        }
        // the mode must be tracked
        evolution.greens_ret(mode, k_max, k_max)?;
        let tau_max = 2.0 * k_max as f64 * evolution.dt();
        window.check(tau_max)?;
        Ok(WignerTransform {
            evolution,
            mode,
            k_max,
            window,
        })
    }

    /// The central times `T_j = j dt` of the transform, in ascending
    /// order.
    pub fn times(&self) -> Vec<f64> {
        (self.k_max..=self.evolution.n_steps() - self.k_max)
            .map(|j| j as f64 * self.evolution.dt())
            .collect()
    }

    /// The largest difference `tau_max = 2 k_max dt`.
    pub fn tau_max(&self) -> f64 {
        self.tau_step() * self.k_max as f64
    }

    /// The step `2 dt` of the differences.
    fn tau_step(&self) -> f64 {
        2.0 * self.evolution.dt()
    }

    /// `G(T_j + k dt, T_j - k dt)` for every center `j` and every `k` of
    /// `0..=k_max`: the rows the centers, `g` the component.
    fn samples(
        &self,
        g: impl Fn(usize, usize) -> Result<Complex, Error>,
    ) -> Result<Vec<Vec<Complex>>, Error> {
        let k_max = self.k_max;
        (k_max..=self.evolution.n_steps() - k_max)
            .map(|j| (0..=k_max).map(|k| g(j + k, j - k)).collect())
            .collect()
    }

    /// `A^W` and `G^{<,W}` on the `omega`, the rows the central times.
    fn resolve(&self, omega: &[f64]) -> Result<(Vec<Vec<f64>>, Lesser), Error> {
        if omega.iter().any(|w| !w.is_finite()) {
            return Err(Error::InvalidInput(
                "WignerTransform: a frequency is not finite".to_owned(),
            ));
        }
        let (evolution, mode) = (self.evolution, self.mode);
        let retarded = self.samples(|n, np| evolution.greens_ret(mode, n, np))?;
        let positive = self.samples(|n, np| evolution.greens_les(mode, n, np))?;
        let negative = self.samples(|n, np| evolution.greens_les(mode, np, n))?;
        // the weights `h w_k g(tau_k)` of the trapezoid rule on
        // `[0, tau_max]`, half at the two ends
        let (step, tau_max) = (self.tau_step(), self.tau_max());
        let weights: Vec<f64> = (0..=self.k_max)
            .map(|k| {
                let end = k == 0 || k == self.k_max;
                step * if end { 0.5 } else { 1.0 } * self.window.value(k as f64 * step, tau_max)
            })
            .collect();
        let mut spectral = Vec::with_capacity(retarded.len());
        let mut lesser: Lesser = Vec::with_capacity(retarded.len());
        for ((row, plus), minus) in retarded.iter().zip(&positive).zip(&negative) {
            let mut a = Vec::with_capacity(omega.len());
            let mut g = Vec::with_capacity(omega.len());
            for &w in omega {
                let mut transform_r = Complex::ZERO;
                let mut transform_l = Complex::ZERO;
                for k in 0..=self.k_max {
                    let phase = Complex::from_polar(1.0, w * k as f64 * step);
                    transform_r += (row[k] * phase).scale(weights[k]);
                    // the two sides of `tau`: the point `tau = 0` lies within
                    if k == 0 {
                        transform_l += plus[0].scale(2.0 * weights[0]);
                    } else {
                        transform_l +=
                            (plus[k] * phase + minus[k] * phase.conj()).scale(weights[k]);
                    }
                }
                a.push(-transform_r.im / PI);
                g.push(transform_l);
            }
            spectral.push(a);
            lesser.push(g);
        }
        Ok((spectral, lesser))
    }

    /// `A^W(T_j, omega) = -(1 / pi) Im int_0^inf e^{i omega tau}
    /// G^{R,W}(T_j, tau) g(tau) dtau`, the rows the central times of
    /// `WignerTransform::times`: the spectral function smeared by the kernel
    /// `A^g` of the discrete window, `A^W = sum_l A_l A^g(omega - E_l)`
    /// on a stationary state.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a frequency that is not finite.
    pub fn spectral_function(&self, omega: &[f64]) -> Result<Vec<Vec<f64>>, Error> {
        Ok(self.resolve(omega)?.0)
    }

    /// `f^W(T_j, omega) = G^{<,W}(T_j, omega) / (2 pi i A^W(T_j, omega))`,
    /// `0` where `A^W` is below `1e-12`: on a stationary state the
    /// occupations of the poles averaged with the weights
    /// `A_l A^g(omega - E_l)`, a constant on the support of a single
    /// pole, the Fermi function at the pole alone.
    ///
    /// # Errors
    /// Returns the errors of `WignerTransform::spectral_function`.
    pub fn distribution(&self, omega: &[f64]) -> Result<Vec<Vec<f64>>, Error> {
        let (spectral, lesser) = self.resolve(omega)?;
        Ok(spectral
            .iter()
            .zip(&lesser)
            .map(|(a, g)| {
                a.iter()
                    .zip(g)
                    .map(|(&x, z)| {
                        if x < CUTOFF {
                            0.0
                        } else {
                            z.im / (2.0 * PI * x)
                        }
                    })
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice::from_ref;

    use crate::hilbert::{Factor, Space, Spin};
    use crate::operators::{Elem, Expr, Term};
    use crate::realtime::{OperatorEvolutionOpts, TrackSpec};
    use crate::thermal::ThermalState;

    use crate::realtime::midpoint_steps;
    use crate::testing::{fock_blocks, hubbard, quarter_level, thermal};

    /// The windows of the tests.
    const WINDOWS: [WignerWindow; 3] = [
        WignerWindow::Rectangular,
        WignerWindow::Gaussian { sigma: 0.35 },
        WignerWindow::CosineTaper { taper: 0.6 },
    ];

    /// The window `g(tau)` of the tests, written out once more.
    fn g(kind: WignerWindow, tau: f64, tau_max: f64) -> f64 {
        match kind {
            WignerWindow::Rectangular => 1.0,
            WignerWindow::Gaussian { sigma } => (-tau * tau / (2.0 * sigma * sigma)).exp(),
            WignerWindow::CosineTaper { taper } => {
                if tau <= tau_max - taper {
                    1.0
                } else {
                    0.5 * (1.0 + (PI * (tau - tau_max + taper) / taper).cos())
                }
            }
        }
    }

    /// The kernel `A^g(x) = (h / pi) [g(0) / 2 + sum g(k h) cos(x k h) +
    /// g(tau_max) cos(x tau_max) / 2]` of the window on the grid of the
    /// step `h`.
    fn kernel(kind: WignerWindow, h: f64, tau_max: f64, x: f64) -> f64 {
        let steps = (tau_max / h + 0.5) as usize;
        let mut sum = 0.5 * g(kind, 0.0, tau_max);
        for k in 1..steps {
            sum += g(kind, k as f64 * h, tau_max) * (x * k as f64 * h).cos();
        }
        sum += 0.5 * g(kind, tau_max, tau_max) * (x * tau_max).cos();
        h * sum / PI
    }

    /// The evolution of the thermal state of `h0` under the constant
    /// `h1` for `nt` steps, the `mode` tracked.
    fn quench(
        h0: &Expr,
        h1: &Expr,
        nt: usize,
        dt: f64,
        beta: f64,
        space: &Space,
        mode: FactorId,
    ) -> OperatorEvolution {
        OperatorEvolution::quench(
            h0,
            h1,
            nt,
            space,
            &fock_blocks(space),
            TrackSpec {
                modes: from_ref(&mode),
                observables: &[],
            },
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution")
    }

    /// The poles of the Green's function of the `mode` on the thermal
    /// `state` diagonalized on the particle-number blocks `0..=n`: the
    /// energy, the weight `A_l` of the spectral function and the
    /// occupation `f_l` of the lesser component,
    /// `G^R(t) = -i sum_l A_l e^{-i E_l t}` and
    /// `G^<(t) = i sum_l A_l f_l e^{-i E_l t}` for `t > 0`.
    fn poles(state: &ThermalState, mode: FactorId) -> Vec<(f64, f64, f64)> {
        let diag = state.diagonalized();
        // the Boltzmann weights, normalized
        let z = state.shifted_partition_function();
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]);
        let mut out = Vec::new();
        // `c` maps the block of one more particle into the next one
        for t in 1..diag.blocks().len() {
            let (fewer, more) = (&diag.blocks()[t - 1], &diag.blocks()[t]);
            // `<fewer| c |more>`
            let block = diag
                .op_in_eigenbasis(&c, &more.basis, &fewer.basis, 0.0)
                .expect("operator");
            for (m, &em) in fewer.evals.iter().enumerate() {
                for (n, &en) in more.evals.iter().enumerate() {
                    let (pm, pn) = (state.weights(t - 1)[m] / z, state.weights(t)[n] / z);
                    let weight = block.get(m, n).abs_sqr() * (pm + pn);
                    if weight > 1e-14 {
                        out.push((en - em, weight, pn / (pm + pn)));
                    }
                }
            }
        }
        out
    }

    /// `A^W(omega)` of the poles under the window.
    fn reference(
        poles: &[(f64, f64, f64)],
        kind: WignerWindow,
        h: f64,
        tau_max: f64,
        omega: f64,
    ) -> f64 {
        poles
            .iter()
            .map(|&(e, a, _)| a * kernel(kind, h, tau_max, omega - e))
            .sum()
    }

    /// `f^W(omega)` of the poles: the occupations averaged with the
    /// weights `A_l A^g_l`.
    fn averaged(
        poles: &[(f64, f64, f64)],
        kind: WignerWindow,
        h: f64,
        tau_max: f64,
        omega: f64,
    ) -> f64 {
        let (mut top, mut bottom) = (0.0, 0.0);
        for &(e, a, f) in poles {
            let smeared = a * kernel(kind, h, tau_max, omega - e);
            top += f * smeared;
            bottom += smeared;
        }
        top / bottom
    }

    /// The Hubbard atom, the level `eps` and the repulsion `u`: its
    /// space and Hamiltonian.
    fn atom(eps: f64, u: f64) -> (Space, Expr) {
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
        .expect("Space::new");
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(eps), vec![Elem::Number(FactorId::new(0))]),
            Term::new(Complex::from(eps), vec![Elem::Number(FactorId::new(1))]),
            Term::new(
                Complex::from(u),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            ),
        ])
        .canonical_form(&space);
        (space, h)
    }

    /// The largest change of the rows after the first against the first.
    fn drift(rows: &[Vec<f64>]) -> f64 {
        let first = &rows[0];
        rows[1..]
            .iter()
            .flatten()
            .zip(first.iter().cycle())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// On a stationary state the spectral function is the cosine sum of
    /// the poles under the same discrete window, whoever the window, and
    /// does not depend on the central time.
    #[test]
    fn a_stationary_state_is_the_cosine_sum_of_the_poles() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (nt, dt, beta, k_max) = (120, 0.05, 5.0, 20);
        let mode = FactorId::new(0);
        let evolution = quench(&h, &h, nt, dt, beta, &space, mode);
        let poles = poles(&thermal(&h, &space, beta), mode);
        assert!(poles.len() >= 3, "{poles:?}");
        let omega: Vec<f64> = (-120..=120).map(|k| 0.05 * k as f64).collect();
        for kind in WINDOWS {
            let wigner = WignerTransform::new(&evolution, mode, k_max, kind).expect("wigner");
            let (step, tau_max) = (wigner.tau_step(), wigner.tau_max());
            let found = wigner.spectral_function(&omega).expect("spectral function");
            let worst = found
                .iter()
                .flatten()
                .zip(omega.iter().cycle())
                .map(|(x, &w)| (x - reference(&poles, kind, step, tau_max, w)).abs())
                .fold(0.0, f64::max);
            assert!(worst <= 1e-10, "{kind:?}: {worst}");
            assert!(drift(&found) <= 1e-12, "{kind:?}: {}", drift(&found));
        }
    }

    /// A single pole: the distribution is the constant `f(eps)` on the
    /// support of the spectral function, where it is the Fermi function
    /// at the pole alone.
    #[test]
    fn a_single_level_has_the_constant_distribution() {
        let beta = 5.0;
        let (space, h, mode) = quarter_level(beta);
        let eps = 4f64.ln() / beta;
        let (nt, dt, k_max) = (120, 0.05, 20);
        let evolution = quench(&h, &h, nt, dt, beta, &space, mode);
        let wigner = WignerTransform::new(
            &evolution,
            mode,
            k_max,
            WignerWindow::Gaussian { sigma: 0.35 },
        )
        .expect("wigner");
        let omega: Vec<f64> = (-300..=300).map(|k| eps + 0.01 * k as f64).collect();
        let spectral = wigner.spectral_function(&omega).expect("spectral function");
        let found = wigner.distribution(&omega).expect("distribution");
        let fermi = |w: f64| 1.0 / (1.0 + (beta * w).exp());
        assert_eq!(spectral.len(), wigner.times().len());
        for (a, f) in spectral.iter().zip(&found) {
            let mut supported = 0;
            for k in 0..omega.len() {
                if a[k] > 1e-6 {
                    supported += 1;
                    let missed = (f[k] - fermi(eps)).abs();
                    assert!(missed <= 1e-10, "omega {}: {missed}", omega[k]);
                }
            }
            assert!(supported > 100, "{supported} supported frequencies");
            // `omega[300]` is the pole itself
            let missed = (f[300] - fermi(omega[300])).abs();
            assert!(missed <= 1e-10, "at the pole: {missed}");
        }
    }

    /// The Hubbard atom: two poles, the distribution is their analytic
    /// window-weighted average and the spectral function their cosine
    /// sum, whoever the window.
    #[test]
    fn the_atom_has_the_weighted_average_of_its_two_poles() {
        let (eps, u, beta) = (-0.7, 1.9, 4.0);
        let (space, h) = atom(eps, u);
        let (nt, dt, k_max) = (120, 0.05, 20);
        let mode = FactorId::new(0);
        let evolution = quench(&h, &h, nt, dt, beta, &space, mode);
        // the Boltzmann weights of `|0>`, of one `|sigma>` and of `|2>`
        let (p0, ps, p2) = (1.0, (-beta * eps).exp(), (-beta * (2.0 * eps + u)).exp());
        let z = p0 + 2.0 * ps + p2;
        let (p0, ps, p2) = (p0 / z, ps / z, p2 / z);
        // the particle pole at `eps` and the hole pole at `eps + u`
        let poles = [
            (eps, p0 + ps, ps / (p0 + ps)),
            (eps + u, ps + p2, p2 / (ps + p2)),
        ];
        let omega: Vec<f64> = (-200..=200).map(|k| 0.3 + 0.02 * k as f64).collect();
        for kind in WINDOWS {
            let wigner = WignerTransform::new(&evolution, mode, k_max, kind).expect("wigner");
            let (step, tau_max) = (wigner.tau_step(), wigner.tau_max());
            let spectral = wigner.spectral_function(&omega).expect("spectral function");
            let found = wigner.distribution(&omega).expect("distribution");
            let worst = spectral
                .iter()
                .flatten()
                .zip(omega.iter().cycle())
                .map(|(x, &w)| (x - reference(&poles, kind, step, tau_max, w)).abs())
                .fold(0.0, f64::max);
            assert!(worst <= 1e-10, "{kind:?}: {worst}");
            for (a, f) in spectral.iter().zip(&found) {
                for k in 0..omega.len() {
                    if a[k] > 1e-6 {
                        let expected = averaged(&poles, kind, step, tau_max, omega[k]);
                        let missed = (f[k] - expected).abs();
                        assert!(missed <= 1e-10, "{kind:?}, omega {}: {missed}", omega[k]);
                    }
                }
            }
        }
    }

    /// The sum rule of the spectral function: `int A^W d omega = 1`.
    #[test]
    fn the_spectral_function_integrates_to_one() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (nt, dt, beta, k_max) = (120, 0.05, 5.0, 20);
        let mode = FactorId::new(0);
        let evolution = quench(&h, &h, nt, dt, beta, &space, mode);
        let (step, count) = (0.01, 6001);
        let omega: Vec<f64> = (0..count).map(|k| (k as f64 - 3000.0) * step).collect();
        for kind in [WINDOWS[1], WINDOWS[2]] {
            let wigner = WignerTransform::new(&evolution, mode, k_max, kind).expect("wigner");
            let found = wigner.spectral_function(&omega).expect("spectral function");
            for row in &found {
                let sum: f64 = row.iter().sum::<f64>() - 0.5 * (row[0] + row[count - 1]);
                let integral = step * sum;
                assert!((integral - 1.0).abs() <= 1e-3, "{kind:?}: {integral}");
            }
        }
    }

    /// The spectral function drifts with the central time under a quench
    /// that does not commute with the initial Hamiltonian, the `U`
    /// quench of a three-site Hubbard chain, and does not under one that
    /// does, the `U` quench of the Hubbard atom. The Hubbard dimer keeps
    /// a stationary spectral function under its `U` quench although the
    /// two Hamiltonians do not commute: there the time dependence sits in
    /// the lesser component alone, and the distribution drifts.
    #[test]
    fn the_spectral_function_drifts_under_a_noncommuting_quench() {
        let (nt, dt, beta, k_max) = (120, 0.05, 5.0, 20);
        let omega: Vec<f64> = (-120..=120).map(|k| 0.05 * k as f64).collect();
        let drifts = |h0: &Expr, h1: &Expr, space: &Space| {
            let mode = FactorId::new(0);
            let evolution = quench(h0, h1, nt, dt, beta, space, mode);
            let wigner = WignerTransform::new(
                &evolution,
                mode,
                k_max,
                WignerWindow::Gaussian { sigma: 0.35 },
            )
            .expect("wigner");
            let spectral = wigner.spectral_function(&omega).expect("spectral function");
            let distribution = wigner.distribution(&omega).expect("distribution");
            (drift(&spectral), drift(&distribution))
        };
        // the three-site chain, `U` from 0 to 1.4
        let (space, free) = hubbard(3, -0.6, 0.0, 0.2);
        let (_, interacting) = hubbard(3, -0.6, 1.4, 0.2);
        let (found, _) = drifts(&free, &interacting, &space);
        assert!(found > 1e-6, "the chain: {found}");
        // the atom: the two Hamiltonians commute
        let (space, bare) = atom(-0.7, 0.0);
        let (_, repulsive) = atom(-0.7, 1.9);
        let (found, _) = drifts(&bare, &repulsive, &space);
        assert!(found <= 1e-12, "the atom: {found}");
        // the dimer: they do not commute, the spectral function stays put
        let (space, free) = hubbard(2, -0.6, 0.0, 0.2);
        let (_, interacting) = hubbard(2, -0.6, 1.4, 0.2);
        let (found, distributed) = drifts(&free, &interacting, &space);
        assert!(found <= 1e-12, "the dimer, the spectral function: {found}");
        assert!(
            distributed > 1e-6,
            "the dimer, the distribution: {distributed}"
        );
    }

    /// A driven evolution: the transform is the sum of its definition,
    /// written out from the stored Green's functions.
    #[test]
    fn a_driven_evolution_is_the_sum_of_its_definition() {
        let (space, h0) = hubbard(2, -0.6, 1.4, 0.2);
        let (nt, dt, beta, k_max) = (160, 0.05, 5.0, 16);
        let (frequency, amplitude) = (1.7, 0.4);
        let steps = midpoint_steps(nt, dt, |t| {
            hubbard(
                2,
                -0.6 * (1.0 + amplitude * (frequency * t).cos()),
                1.4,
                0.2,
            )
            .1
        });
        let mode = FactorId::new(0);
        let evolution = OperatorEvolution::piecewise(
            &h0,
            &steps,
            &space,
            &fock_blocks(&space),
            TrackSpec {
                modes: &[mode],
                observables: &[],
            },
            &OperatorEvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        let kind = WignerWindow::Gaussian { sigma: 0.3 };
        let wigner = WignerTransform::new(&evolution, mode, k_max, kind).expect("wigner");
        let (h, tau_max) = (wigner.tau_step(), wigner.tau_max());
        let omega: Vec<f64> = (-100..=100).map(|k| 0.05 * k as f64).collect();
        let spectral = wigner.spectral_function(&omega).expect("spectral function");
        let distribution = wigner.distribution(&omega).expect("distribution");
        // the transform does depend on time under a drive
        assert!(drift(&spectral) > 1e-6);
        for (j, &t) in wigner.times().iter().enumerate() {
            assert!((t - (k_max + j) as f64 * dt).abs() <= 1e-12);
            for (column, &w) in omega.iter().enumerate() {
                let (mut retarded, mut lesser) = (Complex::ZERO, Complex::ZERO);
                for k in 0..=k_max {
                    let tau = k as f64 * h;
                    let weight =
                        h * if k == 0 || k == k_max { 0.5 } else { 1.0 } * g(kind, tau, tau_max);
                    let phase = Complex::from_polar(1.0, w * tau);
                    let (n, np) = (k_max + j + k, k_max + j - k);
                    retarded += (evolution.greens_ret(mode, n, np).expect("retarded") * phase)
                        .scale(weight);
                    let both = if k == 0 {
                        evolution
                            .greens_les(mode, n, np)
                            .expect("lesser")
                            .scale(2.0)
                    } else {
                        evolution.greens_les(mode, n, np).expect("lesser") * phase
                            + evolution.greens_les(mode, np, n).expect("lesser") * phase.conj()
                    };
                    lesser += both.scale(weight);
                }
                let a = -retarded.im / PI;
                let missed = (spectral[j][column] - a).abs();
                assert!(missed <= 1e-14, "T {t}, omega {w}: {missed}");
                let f = if a < 1e-12 {
                    0.0
                } else {
                    lesser.im / (2.0 * PI * a)
                };
                let missed = (distribution[j][column] - f).abs();
                assert!(missed <= 1e-14, "T {t}, omega {w}: {missed}");
            }
        }
    }

    /// A window without a step of difference, beyond the evolution, on a
    /// mode that is not tracked or of a wrong parameter is refused.
    #[test]
    fn the_impossible_windows_are_refused() {
        let (space, h, mode) = quarter_level(5.0);
        let evolution = quench(&h, &h, 40, 0.05, 5.0, &space, mode);
        assert!(WignerTransform::new(&evolution, mode, 0, WignerWindow::Rectangular).is_err());
        assert!(WignerTransform::new(&evolution, mode, 21, WignerWindow::Rectangular).is_err());
        assert!(WignerTransform::new(&evolution, mode, 20, WignerWindow::Rectangular).is_ok());
        assert!(
            WignerTransform::new(&evolution, FactorId::new(7), 10, WignerWindow::Rectangular)
                .is_err()
        );
        assert!(
            WignerTransform::new(&evolution, mode, 10, WignerWindow::Gaussian { sigma: 0.0 })
                .is_err()
        );
        assert!(
            WignerTransform::new(
                &evolution,
                mode,
                10,
                WignerWindow::Gaussian { sigma: f64::NAN }
            )
            .is_err()
        );
        // `tau_max = 2 * 10 * 0.05 = 1`
        assert!(
            WignerTransform::new(
                &evolution,
                mode,
                10,
                WignerWindow::CosineTaper { taper: 1.1 }
            )
            .is_err()
        );
        assert!(
            WignerTransform::new(
                &evolution,
                mode,
                10,
                WignerWindow::CosineTaper { taper: 0.0 }
            )
            .is_err()
        );
        assert!(
            WignerTransform::new(
                &evolution,
                mode,
                10,
                WignerWindow::CosineTaper { taper: 1.0 }
            )
            .is_ok()
        );
    }
}
