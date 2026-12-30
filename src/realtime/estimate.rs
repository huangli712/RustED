//
// Project : RustED (风荷)
// File    : src/realtime/estimate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : two-time trace estimates and their streaming Jackknife errors
//

use fir::complex::Complex;

/// A two-time correlator and its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoTimeEstimate {
    /// The correlator.
    pub mean: Complex,

    /// The leave-one-out Jackknife error of the thermal trace ratio,
    /// combining its real and imaginary parts in quadrature. Zero for
    /// one draw and for the other initial states.
    pub error: f64,
}

/// Moments of the leave-one-out ratios, one record per correlator, not
/// one per draw per correlator. Center on the largest draw for accuracy.
#[derive(Clone, Copy, Default)]
pub(super) struct RatioMoments {
    first: Complex,
    without_first: Complex,
    linear: Complex,
    quadratic: Complex,
    squares: f64,
}

impl RatioMoments {
    pub(super) fn add(&mut self, draw: usize, value: Complex, odds: f64, tail: f64) {
        if draw == 0 {
            self.first = value;
            return;
        }
        let centered = value - self.first;
        self.without_first += centered.scale(tail);
        self.linear += centered.scale(odds);
        self.quadratic += centered.scale(odds * odds);
        self.squares += odds * odds * centered.abs_sqr();
    }

    /// For normalized weights w, deleting i shifts the mean by
    /// d_i = w_i / (1 - w_i) * (mean - value_i). The largest draw is
    /// deleted separately, without subtracting nearly equal weights.
    pub(super) fn error(&self, mean: Complex, draws: f64, odds: f64, squares: f64) -> f64 {
        let centered = mean - self.first;
        let first = self.without_first - centered;
        let sum = first + centered.scale(odds) - self.linear;
        let norm = first.abs_sqr() + squares * centered.abs_sqr()
            - 2.0 * (centered.conj() * self.quadratic).re
            + self.squares;
        ((draws - 1.0) / draws * (norm - sum.abs_sqr() / draws).max(0.0)).sqrt()
    }
}
