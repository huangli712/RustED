//
// Project : RustED (风荷)
// File    : src/greens/term_list.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the materialized Lehmann terms of one channel and their
//           evaluation
//

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::error::Error;

/// The terms of one channel of a Lehmann representation, materialized
/// row by row, with the approximations of the options applied and
/// their error bounds. A zero tolerance switches its approximation
/// off: the evaluations are then those of `SingleParticleGreen`, bit by bit. The
/// weights are taken as stored, a merged term is not one of a single
/// pair of eigenstates.
///
/// A state whose weight is masked (`ThermalState::truncate`) keeps
/// its terms with the weight zero: they count for `retarded`,
/// `spectral_function` and `moment`, which weight both ends, and are
/// left out by `tau` and `imfreq`, which take it as the origin of the
/// trace; the poles touching a masked state are not merged.
#[derive(Clone, Debug)]
pub struct LehmannTerms {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The shifted partition function.
    pub(super) z_shift: f64,

    /// The rows, in the traversal order of the representation.
    pub(super) rows: Vec<Row>,

    /// Number of terms before the approximations.
    pub(super) original: usize,

    /// Sum of `|c| (w_m + w_n)` over the pruned terms.
    pub(super) pruned: f64,

    /// Sum over the merged groups of their pole spread, times
    /// `exp(beta * spread)` and the sum of `|c| (w_m + w_n)` over the
    /// group.
    pub(super) merged: f64,

    /// Sum of `w_m + w_n` over the terms dropped by the thermal cutoff.
    pub(super) omitted: f64,
}

impl LehmannTerms {
    /// Number of terms, the approximations applied.
    pub fn len(&self) -> usize {
        self.rows.iter().map(|row| row.terms.len()).sum()
    }

    /// Whether the list holds no term.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Number of terms before the approximations.
    pub fn original_len(&self) -> usize {
        self.original
    }

    /// Upper bound of the error of `Self::tau` on `[0, beta]`: the
    /// pruned coefficients and `beta` times the merged-pole bound. The
    /// thermal cutoff is not covered, it guarantees `Self::omitted_weight`
    /// only.
    pub fn tau_error(&self) -> f64 {
        (self.pruned + self.beta * self.merged) / self.z_shift
    }

    /// Upper bound of the error of `Self::spectral_function` with the
    /// half width `eta`: the pruned coefficients times the bound `1 /
    /// eta` of the Lorentzian kernel and the merged-pole bound times
    /// the smaller of the bounds `1 / eta^2` of the derivative of the
    /// retarded kernel and `3 sqrt(3) / (8 eta^2)` of the derivative of
    /// the Lorentzian, over `pi`. The thermal cutoff is not covered.
    pub fn spectral_error(&self, eta: f64) -> f64 {
        // the merged weights and the slope of the Lorentzian are divided
        // by `eta` one after the other: `eta^2` may underflow
        let slope = 0.649_519_052_838_329 / eta;
        (self.pruned / eta + (self.merged / eta) * slope) / (PI * self.z_shift)
    }

    /// The pruned coefficients `sum |c| (w_m + w_n) / Z_shift`.
    pub fn prune_bound(&self) -> f64 {
        self.pruned / self.z_shift
    }

    /// The merged-pole bound: the sum over the groups of their pole
    /// spread times the coefficient sum, divided by `Z_shift`.
    pub fn merge_bound(&self) -> f64 {
        self.merged / self.z_shift
    }

    /// The thermal weight dropped by the cutoff,
    /// `sum (w_m + w_n) / Z_shift` over the dropped terms.
    pub fn omitted_weight(&self) -> f64 {
        self.omitted / self.z_shift
    }

    /// `G(tau)` on the `grid`, as `SingleParticleGreen::tau` evaluates it: the
    /// values are independent sums, evaluated at the same time with the
    /// feature `parallel`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `tau` outside `[0, beta]`.
    pub fn tau(&self, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        for &tau in grid {
            if !tau.is_finite() || tau < 0.0 || tau > self.beta {
                return Err(Error::InvalidInput(format!(
                    "LehmannTerms::tau: tau = {tau} is outside [0, {}]",
                    self.beta
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<Complex> = grid.par_iter().map(|&tau| self.at(tau)).collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<Complex> = grid.iter().map(|&tau| self.at(tau)).collect();
        Ok(out)
    }

    /// `G(tau)` at one `tau`: the sum over the rows of terms.
    fn at(&self, tau: f64) -> Complex {
        let mut sum = Complex::ZERO;
        for pair in &self.rows {
            // a masked state is no origin of a trace
            if pair.masked {
                continue;
            }
            let row = (-(self.beta - tau) * pair.em).exp();
            if row == 0.0 {
                continue;
            }
            let mut acc = Complex::ZERO;
            for term in &pair.terms {
                acc += term.coeff.scale((-tau * term.en).exp());
            }
            sum += acc.scale(row);
        }
        sum.scale(-1.0 / self.z_shift)
    }

    /// The spectral function on the `grid` with a Lorentzian of the
    /// half width `eta`, as `SingleParticleGreen::spectral_function` evaluates it.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a non-positive or non-finite
    /// `eta` or a non-finite frequency.
    pub fn spectral_function(&self, grid: &[f64], eta: f64) -> Result<Vec<f64>, Error> {
        if !eta.is_finite() || eta <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "LehmannTerms::spectral_function: eta must be finite and positive, got {eta}"
            )));
        }
        for &omega in grid {
            if !omega.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "LehmannTerms::spectral_function: the frequency {omega} is not finite"
                )));
            }
        }
        #[cfg(feature = "parallel")]
        let out: Vec<f64> = grid
            .par_iter()
            .map(|&omega| self.spectral_at(omega, eta))
            .collect();
        #[cfg(not(feature = "parallel"))]
        let out: Vec<f64> = grid
            .iter()
            .map(|&omega| self.spectral_at(omega, eta))
            .collect();
        Ok(out)
    }

    /// The spectral function at one `omega` with the Lorentzian of the
    /// half width `eta`: the sum over the terms.
    fn spectral_at(&self, omega: f64, eta: f64) -> f64 {
        let mut acc = 0.0f64;
        for pair in &self.rows {
            for term in &pair.terms {
                let strength = term.strength.re;
                if strength == 0.0 {
                    continue;
                }
                let d = omega + (pair.em - term.en);
                acc += strength * eta / (d * d + eta * eta);
            }
        }
        acc / (PI * self.z_shift)
    }
}

/// The terms of one target eigenstate with its weight.
#[derive(Clone, Debug)]
pub(super) struct Row {
    /// Shifted energy `E_m - E_min` of the target eigenstate.
    pub(super) em: f64,

    /// Its thermal weight `exp(-beta (E_m - E_min))`, zero when masked.
    pub(super) wm: f64,

    /// Whether the weight of the target eigenstate is masked: the row
    /// is then no origin of a trace.
    pub(super) masked: bool,

    /// One term per source eigenstate.
    pub(super) terms: Vec<Term>,
}

/// The term `c exp(-(beta - tau) (E_m - E_min)) exp(-tau (E_n -
/// E_min))` of the imaginary-time Green's function, a pole at
/// `E_n - E_m`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Term {
    /// Shifted energy `E_n - E_min` of the source eigenstate.
    pub(super) en: f64,

    /// The kernel element `<m|c_a|n><n|c^dag_b|m>`.
    pub(super) coeff: Complex,

    /// The thermal weight `w_m + w_n`, a masked end counting zero.
    pub(super) weight: f64,

    /// The coefficient times the weight: the residue at the pole, the
    /// real part being the strength in the spectral function.
    pub(super) strength: Complex,

    /// The coefficient times the weight before the masking: the
    /// residue of the pole in the Matsubara transform of `LehmannTerms::tau`,
    /// which leaves the weights of the states met on the way unchanged.
    pub(super) matsubara: Complex,

    /// Whether the weight of the source eigenstate is masked.
    pub(super) masked: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::FactorId;
    use crate::greens::LehmannOpts;

    use crate::greens::lehmann_single;

    use crate::testing::{hubbard, thermal};

    /// `n` points on `[0, beta]`.
    fn grid(beta: f64, n: usize) -> Vec<f64> {
        (0..n).map(|k| beta * k as f64 / (n - 1) as f64).collect()
    }

    /// Assert two lists are equal bit by bit.
    fn assert_same_bits(a: &[Complex], b: &[Complex]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert_eq!(
                (x.re.to_bits(), x.im.to_bits()),
                (y.re.to_bits(), y.im.to_bits()),
                "{x} vs {y}"
            );
        }
    }

    /// With every tolerance zero the term list is the `SingleParticleGreen`
    /// representation bit by bit, on the imaginary-time and the
    /// frequency axes, also for a channel that vanishes exactly.
    #[test]
    fn default_terms_are_the_lehmann_representation() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let beta = 5.0;
        let state = thermal(&h, &space, beta);
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let channels = modes
            .iter()
            .flat_map(|a| modes.iter().map(move |b| (*a, *b)))
            .collect();
        let opts = LehmannOpts {
            channels,
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts.clone()).expect("lehmann");
        let taus = grid(beta, 11);
        let omegas: Vec<f64> = (-10..=10).map(|k| k as f64).collect();
        for a in 0..6 {
            for b in 0..6 {
                let terms = lehmann.term_list(a, b, &opts).expect("terms");
                assert_eq!(terms.len(), terms.original_len());
                assert_eq!(terms.tau_error(), 0.0);
                assert_eq!(terms.omitted_weight(), 0.0);
                assert_same_bits(
                    &terms.tau(&taus).expect("tau"),
                    &lehmann.tau(a, b, &taus).expect("lehmann"),
                );
                assert_eq!(
                    terms.spectral_function(&omegas, 0.3).expect("spectral"),
                    lehmann
                        .spectral_function(a, b, &omegas, 0.3)
                        .expect("lehmann")
                );
            }
        }
    }

    /// With the feature `parallel`, the values of a grid evaluated at
    /// the same time are those of the sums done alone, bit by bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_evaluation_is_the_serial_one() {
        let beta = 5.0;
        let (space, h) = hubbard(2, 1.0, 4.0, 0.7);
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![
                    (FactorId::new(0), FactorId::new(0)),
                    (FactorId::new(0), FactorId::new(2)),
                ],
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        for (a, b) in [(0, 0), (0, 1)] {
            let list = lehmann
                .term_list(a, b, &LehmannOpts::default())
                .expect("term list");
            let times = grid(beta, 200);
            let found = list.tau(&times).expect("tau");
            let expected: Vec<Complex> = times.iter().map(|&tau| list.at(tau)).collect();
            assert_same_bits(&found, &expected);
            let frequencies: Vec<f64> = (-50..50).map(|k| k as f64 / 7.0).collect();
            let found = list
                .spectral_function(&frequencies, 0.1)
                .expect("spectral function");
            let expected: Vec<f64> = frequencies
                .iter()
                .map(|&omega| list.spectral_at(omega, 0.1))
                .collect();
            assert_eq!(found, expected);
        }
    }
}
