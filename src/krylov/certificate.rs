//
// Project : RustED (风荷)
// File    : src/krylov/certificate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the certificate of the Krylov exponential action: a bound of
//           the integral of what leaves the basis
//

use fir::complex::Complex;

use fir::math::max_abs_real;

/// The number of the pieces of `[0, T]` on which the bound of the error
/// is formed.
pub(super) const PIECES: usize = 256;

/// The largest number of terms of a series summed on a piece.
const TERMS: usize = 1 << 20;

/// A bound of `int_0^T f(s) ds`, `f(s) = |sum_i c_i e^{-i theta_i s}`:
/// the interval in `PIECES` equal pieces and, on each, the smaller of
/// the bound of the energy and the bound of the series. One
/// Cauchy-Schwarz inequality on the whole interval is one to three
/// times looser.
pub(super) fn integral(c: &[Complex], theta: &[f64], span: f64) -> f64 {
    if span == 0.0 {
        return 0.0;
    }
    let largest = max_abs_real(theta);
    let h = span / PIECES as f64;
    let mut total = 0.0;
    for piece in 0..PIECES {
        let a = piece as f64 * h;
        let b = if piece + 1 == PIECES {
            span
        } else {
            (piece + 1) as f64 * h
        };
        total += by_energy(c, theta, a, b, h).min(by_series(theta.len(), largest, a, b, h));
    }
    total
}

/// `int_a^b f ds` by the Cauchy-Schwarz inequality, the root of
/// `h int_a^b f(s)^2 ds`, the square integrated in closed form:
/// `Re sum_{i j} c_i conj(c_j) h e^{-i omega (a + b) / 2}
/// sinc(omega h / 2)`, `omega = theta_i - theta_j`.
///
/// The double sum cancels: `f(0)` is zero from two vectors on and a
/// piece is short, so its terms are far larger than its result and the
/// result could round to anything. The terms are therefore summed with
/// their loss compensated, and the envelope of what is left, `16 eps h
/// (sum_i |c_i|)^2`, is added to the integral before the root. The
/// integral is also at most `h (sum_i |c_i|)^2`, `f` being at most
/// `sum_i |c_i|`.
pub(super) fn by_energy(c: &[Complex], theta: &[f64], a: f64, b: f64, h: f64) -> f64 {
    let middle = 0.5 * (a + b);
    let half = 0.5 * h;
    let mut total = 0.0;
    let mut lost = 0.0;
    let mut absolute = 0.0;
    for (i, &c_i) in c.iter().enumerate() {
        absolute += c_i.abs();
        for (j, &c_j) in c.iter().enumerate().skip(i) {
            let omega = theta[i] - theta[j];
            let x = omega * half;
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            let term = c_i
                * c_j.conj()
                * Complex::new((omega * middle).cos(), -(omega * middle).sin())
                * sinc;
            // a diagonal term once, a pair once more for its other order
            let real = if i == j { term.re } else { 2.0 * term.re };
            // Neumaier's sum: what the addition loses is kept apart
            let next = total + real;
            if total.abs() >= real.abs() {
                lost += (total - next) + real;
            } else {
                lost += (real - next) + total;
            }
            total = next;
        }
    }
    let square = (h * (total + lost)).max(0.0) + 16.0 * f64::EPSILON * h * absolute * absolute;
    (h * square.min(h * absolute * absolute)).sqrt()
}

/// `int_a^b f ds` from the series of the exponential, `a` and `b` the
/// ends of a piece of the width `h`: `(T^k)_{m 1}` is zero for
/// `k < m - 1` and at most `theta_max^k` in absolute value, so
/// `f(s)` is at most `sum_{k >= m - 1} (s theta_max)^k / k!` and its
/// integral is at most
///
/// `(1 / theta_max) sum_{j >= m} [(b theta_max)^j - (a theta_max)^j] / j!`.
///
/// The difference of the two ends is not formed, it would cancel and
/// could turn negative: each term is `(b theta_max)^j / j! (1 - (a / b)^j)`,
/// the terms are non-negative and their sum stops once the remainder is
/// bounded. Subnormal numbers defeat that arithmetic, a partial sum
/// that is not zero with a threshold and a next term that round to
/// zero, or a term rounded down that underestimates the bound: whatever
/// cannot be resolved gives `h`, the integral being at most that since
/// `f` is at most one. The bound has no cancellation: on a short time
/// it is far below the envelope of the bound of the energy.
fn by_series(m: usize, theta_max: f64, a: f64, b: f64, h: f64) -> f64 {
    // `f` is identically one from a single vector, whatever `T_1` is
    if m == 1 {
        return h;
    }
    if theta_max == 0.0 {
        return 0.0;
    }
    let x = b * theta_max;
    let ceiling = h * theta_max;
    if unusable(x) || unusable(ceiling) {
        return h;
    }
    let mut term = (m as f64 * x.ln() - ln_factorial(m)).exp();
    if unusable(term) {
        return h;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut j = m;
    loop {
        // `1 - (a / b)^j`, one on the first piece
        let bracket = if a == 0.0 {
            1.0
        } else {
            -(j as f64 * (-h / b).ln_1p()).exp_m1()
        };
        let part = term * bracket;
        if unusable(part) {
            return h;
        }
        sum += part;
        count += 1;
        if !sum.is_finite() {
            return h;
        }
        // `f` is at most one: the piece contributes at most `h`
        if sum >= ceiling {
            return h;
        }
        let next = term * (x / (j + 1) as f64);
        // every term to come is below this many times the last one
        let ratio = x / ((j + 1) as f64 * bracket);
        let threshold = f64::EPSILON * sum;
        if ratio < 1.0 && !unusable(next) && !unusable(threshold) && next <= threshold {
            let rest = next / (1.0 - ratio);
            let rounding = 64.0 * f64::EPSILON * sum * count as f64;
            return (sum + rounding + rest) / theta_max;
        }
        if j >= TERMS {
            return h;
        }
        term = next;
        if unusable(term) {
            return h;
        }
        j += 1;
    }
}

/// A number the series cannot work with: zero, subnormal or not finite.
fn unusable(x: f64) -> bool {
    x == 0.0 || x.is_subnormal() || !x.is_finite()
}

/// The natural logarithm of the factorial of `m`.
fn ln_factorial(m: usize) -> f64 {
    (2..=m).map(|k| (k as f64).ln()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The series gives the whole piece on what it cannot resolve, and
    /// the closed form where the numbers are ordinary.
    #[test]
    fn the_series_bound_on_what_it_cannot_resolve() {
        // one vector: `f` is one, whatever `T_1` is
        assert_eq!(by_series(1, f64::from_bits(1), 0.0, 1.25, 1.25), 1.25);
        assert_eq!(by_series(1, 0.0, 8.75, 10.0, 1.25), 1.25);
        // a zero matrix from two vectors on: nothing leaves
        assert_eq!(by_series(2, 0.0, 0.0, 1.25, 1.25), 0.0);
        // `b theta_max` subnormal
        assert_eq!(by_series(2, f64::from_bits(1), 0.0, 1.25, 1.25), 1.25);
        // `b theta_max = 2^-600`: its square, the first term, is
        // subnormal
        assert_eq!(by_series(2, 2.0f64.powi(-600), 0.0, 1.0, 1.0), 1.0);
        // the first term ordinary, the next one below the smallest
        // number
        assert_eq!(by_series(2, 1e-150, 0.0, 1.0, 1.0), 1.0);
        // the partial sum reaches the ceiling: `f` is at most one
        assert_eq!(by_series(2, 10.0, 0.0, 1.25, 1.25), 1.25);
        // the closed form: the terms summed over the pieces of
        // `[0, 320]` are `T^2 theta_max / 2`
        let theta_max = 2.0f64.powi(-49);
        let h = 320.0 / PIECES as f64;
        let total: f64 = (0..PIECES)
            .map(|k| by_series(2, theta_max, k as f64 * h, (k + 1) as f64 * h, h))
            .sum();
        let closed = 320.0f64.powi(2) * theta_max / 2.0;
        assert!(
            (total / closed - 1.0).abs() <= 1e-12,
            "the sum is {total:e}, the closed form {closed:e}"
        );
    }

    /// The bound is above the integrals known in closed form, and close
    /// to them on a time of the order of the period: a single vector
    /// leaves `f` equal to one, two vectors on one eigenvalue leave
    /// nothing, and the chain of three sites from its end leaves
    /// `f(s) = sin s`, of the integral `1 - cos t`; on a long time the
    /// bound follows the envelope of the oscillations, not their average.
    #[test]
    fn the_bound_is_above_the_closed_integrals() {
        // one vector: the bound is the time
        assert_eq!(integral(&[Complex::ONE], &[3.0], 1.25), 1.25);
        assert_eq!(integral(&[Complex::ONE], &[3.0], 0.0), 0.0);
        // two vectors on one eigenvalue: `f` is zero
        let zero = [Complex::from(0.5), Complex::from(-0.5)];
        assert_eq!(integral(&zero, &[0.0, 0.0], 1.25), 0.0);
        // `T_2 = [[0, 1], [1, 0]]`, `beta_2 = 1`: `c = (i / 2, -i / 2)`
        // gives `f(s) = sin s`
        let sine = [Complex::new(0.0, 0.5), Complex::new(0.0, -0.5)];
        let theta = [-1.0, 1.0];
        for t in [1e-9, 1e-3, 0.5, 1.0, 3.0, 320.0] {
            let bound = integral(&sine, &theta, t);
            // `1 - cos t`, its series where the difference would cancel
            let closed = if t < 1e-2 {
                t * t / 2.0 * (1.0 - t * t / 12.0)
            } else {
                1.0 - t.cos()
            };
            assert!(
                bound >= closed * (1.0 - 1e-12),
                "t = {t}: the bound {bound:e} is below the integral {closed:e}"
            );
            // `f` is at most one: the bound never exceeds the time
            assert!(bound <= t, "t = {t}: the bound {bound:e} exceeds the time");
            // close to the integral on a time of the order of the
            // period; on a long one the bound follows the envelope of
            // the oscillations, not their average
            if (1e-6..=3.0).contains(&t) && closed >= 1e-6 * t {
                let ratio = bound / closed;
                assert!(
                    (1.0..=1.2).contains(&ratio),
                    "t = {t}: the bound is {ratio:.6} times the integral"
                );
            }
        }
        // the first sliver of time: the estimate of the propagator, the
        // bound and its margin, lies in `5e-19..=1e-18`
        assert!(
            (5e-19..=1e-18).contains(&integral(&sine, &theta, 1e-9)),
            "the bound is {:e}",
            integral(&sine, &theta, 1e-9)
        );
    }
}
