//
// Project : RustED (风荷)
// File    : src/correlation/triangle.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the integral of an exponential over the triangle of two
//           imaginary times, finite at a low temperature
//

use fir::complex::Complex;

/// Below it the triangle integral is evaluated by its series: the
/// largest of `|a beta|`, `|c beta|` and `|(a + c) beta|`.
const SERIES_LIMIT: f64 = 0.25;

/// The total order of the series of the triangle integral.
const SERIES_ORDER: usize = 14;

/// The logarithm above which an exponential is a normal number: below
/// it a Boltzmann weight has underflowed into a subnormal number or into
/// zero and carries no precision.
pub(super) const NORMAL: f64 = -708.0;

/// A rate times `beta` and its endpoint phase `exp(i Im z)`. The
/// fermionic phases are exactly `-1`, their product exactly `1`; taking
/// sines and cosines of the rounded high frequencies would lose them.
#[derive(Clone, Copy)]
pub(super) struct Endpoint {
    pub(super) z: Complex,

    pub(super) phase: Complex,
}

impl Endpoint {
    fn exponential(self, log_weight: f64) -> Complex {
        self.phase.scale((log_weight + self.z.re).exp())
    }

    fn exprel(self) -> Complex {
        if self.z == Complex::ZERO {
            return Complex::ONE;
        }
        if self.z.im == 0.0 {
            // A tiny real gap can have an unrepresentable reciprocal.
            return Complex::from(self.z.re.exp_m1() / self.z.re);
        }
        (self.phase.scale(self.z.re.exp_m1()) + (self.phase - Complex::ONE)) / self.z
    }
}

/// The triangle integral over `beta^2` by its series:
/// `sum_{m, n} x^m y^n / ((m + n + 2) (n + 1) m! n!)`.
fn series(x: Complex, y: Complex) -> Complex {
    let mut sum = Complex::ZERO;
    let mut power_x = Complex::ONE;
    for m in 0..=SERIES_ORDER {
        let mut power_y = Complex::ONE;
        for n in 0..=SERIES_ORDER - m {
            sum += power_x * power_y / Complex::from(((m + n + 2) * (n + 1)) as f64);
            power_y = power_y * y / Complex::from((n + 1) as f64);
        }
        power_x = power_x * x / Complex::from((m + 1) as f64);
    }
    sum
}

/// `int_0^beta dT int_0^T dt exp(a T + c t)`.
///
/// The closed form is a difference divided by one of `c`, `a` and
/// `a + c`. Its three equivalent forms differ by that denominator and
/// the one with the largest is evaluated: the vanishing of any of the
/// three, on a degenerate pair of levels with matching frequencies,
/// needs no special case. Close to the origin, where all three are
/// small, the series is summed.
pub(super) fn triangle(beta: f64, [x, y, p]: [Endpoint; 3]) -> Complex {
    let (dx, dy, dp) = (x.z.abs(), y.z.abs(), p.z.abs());
    if dx.max(dy).max(dp) < SERIES_LIMIT {
        return series(x.z, y.z).scale(beta * beta);
    }
    let (e_x, g_x, g_y, g_p) = (x.exponential(0.0), x.exprel(), y.exprel(), p.exprel());
    let scaled = if dp >= dx && dp >= dy {
        (e_x * g_y - g_x) / p.z
    } else if dx >= dy {
        (e_x * g_y - g_p) / x.z
    } else {
        (g_p - g_x) / y.z
    };
    scaled.scale(beta * beta)
}

/// `e^{log_weight}` times the integral of `triangle`, for a chain whose
/// closed form overflows or underflows at a low temperature or whose
/// weight is not a normal number. The weight of the origin of the chain
/// is taken into every exponential, `w e^q` being `e^{log_weight + q}`.
/// The weight is the Boltzmann factor of the origin and the rates the
/// differences of the energies of its states, so these exponentials are
/// Boltzmann factors of the states of the chain and never overflow: an
/// origin whose weight underflowed gives the factor of the state the
/// chain reaches, and no `0 * inf` arises. A relative exponential or a
/// product is taken as it is while it is finite and its weight a normal
/// number, and as the difference it stands for otherwise, whose terms
/// are then too far apart for the subtraction to lose anything. The
/// forms of the closed form are those of `triangle`.
pub(super) fn weighted(beta: f64, [x, y, p]: [Endpoint; 3], log_weight: f64) -> Complex {
    let (dx, dy, dp) = (x.z.abs(), y.z.abs(), p.z.abs());
    let weight = log_weight.exp();
    let origin = Complex::from(weight);
    // `w exprel(q)`, `(w e^q - w) / q` once `exprel(q)` overflows or the
    // weight is not a normal number
    let relative = |q: Endpoint| {
        let direct = q.exprel();
        if direct.is_finite() && log_weight > NORMAL {
            direct.scale(weight)
        } else if q.z == Complex::ZERO {
            origin
        } else {
            (q.exponential(log_weight) - origin) / q.z
        }
    };
    // `w e^x exprel(y)`, `(w e^{x + y} - w e^x) / y` once `exprel(y)`
    // overflows or `w e^x` is not a normal number
    let product = || {
        let direct = y.exprel();
        if direct.is_finite() && (y.z == Complex::ZERO || log_weight + x.z.re > NORMAL) {
            x.exponential(log_weight) * direct
        } else {
            (p.exponential(log_weight) - x.exponential(log_weight)) / y.z
        }
    };
    let scaled = if dp >= dx && dp >= dy {
        (product() - relative(x)) / p.z
    } else if dx >= dy {
        (product() - relative(p)) / x.z
    } else {
        (relative(p) - relative(x)) / y.z
    };
    scaled.scale(beta * beta)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::testing::gauss;

    /// The general test rates have no Matsubara phase constraint.
    fn endpoints(beta: f64, a: Complex, c: Complex) -> [Endpoint; 3] {
        let (x, y) = (a.scale(beta), c.scale(beta));
        [x, y, x + y].map(|z| Endpoint {
            z,
            phase: Complex::from_polar(1.0, z.im),
        })
    }

    /// The triangle integral is the quadrature of its integrand, on
    /// generic, resonant, small, large and vanishing arguments.
    #[test]
    fn the_triangle_integral_agrees_with_the_quadrature() {
        let beta = 5.0;
        let (nodes, weights) = gauss(48);
        let zero = Complex::new(0.0, 0.0);
        for (a, c) in [
            (Complex::new(0.3, -1.2), Complex::new(-0.7, 0.9)),
            // `a + c` vanishes
            (Complex::new(0.8, 2.0), Complex::new(-0.8, -2.0)),
            // the series
            (Complex::new(0.01, 0.02), Complex::new(-0.03, 0.01)),
            // large
            (Complex::new(-6.0, 2.0), Complex::new(6.0, -2.01)),
            // only `a` nearly vanishes
            (Complex::new(1e-9, 0.5), Complex::new(0.7, -0.3)),
            (zero, zero),
            (Complex::new(1e-9, 0.0), Complex::new(-1e-9, 0.0)),
        ] {
            let mut expected = Complex::ZERO;
            for (&outer, &w_outer) in nodes.iter().zip(&weights) {
                let big = beta * outer;
                for (&inner, &w_inner) in nodes.iter().zip(&weights) {
                    let exponent = a * Complex::from(big) + c * Complex::from(big * inner);
                    expected += exponent.exp().scale(w_outer * w_inner * beta * big);
                }
            }
            let found = triangle(beta, endpoints(beta, a, c));
            let error = (found - expected).abs() / expected.abs().max(1e-300);
            assert!(error < 1e-13, "({a:?}, {c:?}): {found:?} vs {expected:?}");
        }
    }

    /// The weighted triangle integral at the rates that make the closed
    /// form of `triangle` overflow, with the weight taken into the
    /// exponentials: a weight that is a normal number gives the closed
    /// form again, here by its form in `c`, which stays finite, and an
    /// origin whose weight underflowed, to `-1600` and to `-900`, gives
    /// the integral in 80 digits. All are `w (exprel(a + c) - exprel(a))
    /// / c` over `beta^2`.
    #[test]
    fn the_weighted_integral_takes_the_weight_into_the_exponentials() {
        let beta = 2.0;
        let a = Complex::new(-1000.0, 0.7).scale(1.0 / beta);
        let c = Complex::new(1000.0, 0.7).scale(1.0 / beta);
        assert!(!triangle(beta, endpoints(beta, a, c)).is_finite());
        // the weight outside: `(exprel(a + c) - exprel(a)) / c` over
        // `beta^2`
        let (x, y) = (a.scale(beta), c.scale(beta));
        let expected = Complex::from(0.3) * ((x + y).exprel() - x.exprel()) / y;
        let expected = expected.scale(beta * beta);
        let found = weighted(beta, endpoints(beta, a, c), 0.3_f64.ln());
        assert!(
            (found - expected).abs() < 1e-13 * expected.abs(),
            "{found} vs {expected}"
        );

        // `a beta`, `c beta` and the logarithm of a weight that
        // underflowed
        for (x, y, log_weight, expected) in [
            (
                Complex::new(1600.0, 0.7),
                Complex::new(-500.0, 0.3),
                -1600.0,
                Complex::new(3.823686405002087e-6, 3.221708939530671e-6),
            ),
            (
                Complex::new(1600.0, 0.7),
                Complex::new(-1600.0, -0.7),
                -1600.0,
                Complex::new(1.195945997435077e-6, 1.005543876028519e-6),
            ),
            (
                Complex::new(900.0, 0.7),
                Complex::new(-800.0, 0.3),
                -900.0,
                Complex::new(4.250562869446804e-6, 3.57727407568204e-6),
            ),
        ] {
            let (a, c) = (x.scale(1.0 / beta), y.scale(1.0 / beta));
            assert!(!triangle(beta, endpoints(beta, a, c)).is_finite());
            let found = weighted(beta, endpoints(beta, a, c), log_weight);
            let error = (found - expected).abs() / expected.abs();
            assert!(error < 1e-12, "{found} vs {expected}");
        }
        // an origin whose whole chain weighs `e^{-800}`: nothing
        assert!(weighted(beta, endpoints(beta, a, c), -800.0).abs() == 0.0);
    }
}
