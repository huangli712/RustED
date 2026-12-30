//
// Project : RustED (风荷)
// File    : src/dense/hermiticity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hermiticity tests and the scaled norms of the dense
//           matrices, shared by the whole crate
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

/// Hermiticity tolerance relative to the Frobenius norm.
pub(crate) const HERMITICITY_TOLERANCE: f64 = 1e-12;

/// The largest magnitude `scale` of the `values` and the Frobenius
/// norm over it, `sqrt(sum (|z| / scale)^2)`: both are finite for
/// finite values, where the norm itself may exceed the largest number.
fn norm_scale<'a>(values: impl Iterator<Item = &'a Complex> + Clone) -> (f64, f64) {
    let scale = values.clone().map(|z| z.abs()).fold(0.0, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return (scale, 0.0);
    }
    (
        scale,
        values
            .map(|z| (z.abs() / scale).powi(2))
            .sum::<f64>()
            .sqrt(),
    )
}

/// Frobenius norm `sqrt(sum |z|^2)` of the `values`, scaled by their
/// largest magnitude so that the squares neither overflow nor
/// underflow.
fn frobenius<'a>(values: impl Iterator<Item = &'a Complex> + Clone) -> f64 {
    let (scale, normalized) = norm_scale(values);
    if normalized == 0.0 {
        scale
    } else {
        scale * normalized
    }
}

/// The Hermiticity test of a block: the violation and the tolerance it
/// is compared with, `tolerance` times the Frobenius norm of the
/// `values`. When that norm exceeds the largest number, both are taken
/// over the largest magnitude of the values instead, which changes
/// neither the comparison nor its outcome.
pub(crate) fn hermiticity<'a>(
    worst: f64,
    tolerance: f64,
    values: impl Iterator<Item = &'a Complex> + Clone,
) -> (f64, f64) {
    let norm = frobenius(values.clone());
    if norm.is_finite() {
        return (worst, tolerance * norm);
    }
    let (scale, normalized) = norm_scale(values);
    scaled(worst, tolerance, scale, normalized)
}

/// The Hermiticity test over the largest magnitude `scale` of the values
/// and the norm over it: the branch of `hermiticity` for values whose
/// norm exceeds the largest number.
fn scaled(worst: f64, tolerance: f64, scale: f64, normalized: f64) -> (f64, f64) {
    (worst / scale, tolerance * normalized)
}

/// The Frobenius norm of values met one by one: their largest magnitude
/// and the sum of the squared magnitudes over its square, scaled afresh
/// when a larger magnitude comes, as `norm_scale` scales them. The sums
/// of the threads of a streaming check are merged the same way.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ScaledSquares {
    /// Largest magnitude met.
    scale: f64,

    /// Sum of the squared magnitudes over the square of `scale`.
    total: f64,
}

impl ScaledSquares {
    /// Take the value into the sum.
    pub(crate) fn add(&mut self, value: &Complex) {
        let magnitude = value.abs();
        if magnitude == 0.0 {
            return;
        }
        if !magnitude.is_finite() {
            // beyond the largest number the normalized sum stays empty
            self.scale = magnitude;
            self.total = 0.0;
        } else if self.scale.is_finite() {
            if self.scale == 0.0 {
                self.scale = magnitude;
                self.total = 1.0;
            } else if magnitude <= self.scale {
                self.total += (magnitude / self.scale).powi(2);
            } else {
                self.total = self.total * (self.scale / magnitude).powi(2) + 1.0;
                self.scale = magnitude;
            }
        }
    }

    /// Take the values of `other` into the sum.
    pub(crate) fn merge(&mut self, other: ScaledSquares) {
        if other.scale == 0.0 {
            return;
        }
        if self.scale == 0.0 || !other.scale.is_finite() {
            *self = other;
        } else if self.scale.is_finite() && other.scale <= self.scale {
            self.total += other.total * (other.scale / self.scale).powi(2);
        } else if self.scale.is_finite() {
            self.total = self.total * (self.scale / other.scale).powi(2) + other.total;
            self.scale = other.scale;
        }
    }

    /// The Hermiticity test over the values met so far: the violation and
    /// the tolerance it is compared with, `tolerance` times the Frobenius
    /// norm of the values, as `hermiticity` gives them for a block. When
    /// that norm exceeds the largest number, both are taken over the
    /// largest magnitude of the values instead.
    pub(crate) fn hermiticity(&self, worst: f64, tolerance: f64) -> (f64, f64) {
        let norm = self.norm();
        if norm.is_finite() {
            (worst, tolerance * norm)
        } else {
            scaled(worst, tolerance, self.scale, self.normalized())
        }
    }

    /// The norm `scale sqrt(total)`.
    fn norm(&self) -> f64 {
        if self.total == 0.0 {
            self.scale
        } else {
            self.scale * self.total.sqrt()
        }
    }

    /// The norm over `scale`, `sqrt(total)`.
    fn normalized(&self) -> f64 {
        self.total.sqrt()
    }
}

/// Hermiticity violation of `a`, `max |a_ij - a_ji^*|` over all the
/// entries, the diagonal ones included, over one plus the Frobenius
/// norm.
pub(super) fn hermiticity_violation(a: &DenseMat) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..a.nrows() {
        // a diagonal entry differs from its conjugate by twice its
        // imaginary part
        worst = worst.max(2.0 * a.get(i, i).im.abs());
        for j in 0..i {
            worst = worst.max((a.get(i, j) - a.get(j, i).conj()).abs());
        }
    }
    let norm = frobenius(a.as_slice().iter());
    if norm.is_finite() {
        return worst / (1.0 + norm);
    }
    // the norm exceeds the largest number: over the largest magnitude
    let (scale, normalized) = norm_scale(a.as_slice().iter());
    (worst / scale) / (1.0 / scale + normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::testing::hermitian;

    /// The Hermiticity violation is relative to the norm.
    #[test]
    fn the_violation_is_relative_to_the_norm() {
        let mut rng = Xorshift64::new(2);
        let a = hermitian(5, false, &mut rng);
        assert_eq!(hermiticity_violation(&a), 0.0);
        let mut b = a.clone();
        b.set(0, 1, b.get(0, 1) * 2.0);
        assert!(hermiticity_violation(&b) > 1e-13);
    }

    /// An imaginary diagonal entry is a Hermiticity violation of twice
    /// its magnitude, and the violation stays relative to the norm also
    /// when the squares of the entries would overflow.
    #[test]
    fn an_imaginary_diagonal_entry_is_a_violation_of_twice_its_magnitude_and_the_violation_stays_relative_to_the_norm()
     {
        let mut a = DenseMat::zeros(2);
        a.set(0, 0, Complex::new(0.0, 0.5));
        a.set(1, 1, Complex::ONE);
        let expected = 1.0 / (1.0 + 1.25f64.sqrt());
        assert!((hermiticity_violation(&a) - expected).abs() < 1e-15);
        let mut b = DenseMat::zeros(2);
        b.set(0, 0, Complex::from(1e200));
        b.set(1, 1, Complex::from(1e200));
        b.set(0, 1, Complex::from(2e200));
        assert!(hermiticity_violation(&b) > 1e-13);
    }

    /// A norm beyond the largest number: the violation stays relative to
    /// the entries and a non-Hermitian block is still caught.
    #[test]
    fn beyond_the_largest_norm_the_violation_stays_relative_to_the_entries() {
        let mut a = DenseMat::zeros(2);
        a.set(0, 0, Complex::from(1.4e308));
        a.set(1, 1, Complex::from(1.4e308));
        assert_eq!(hermiticity_violation(&a), 0.0);
        a.set(0, 1, Complex::from(1e307));
        assert!(hermiticity_violation(&a) > 1e-13);
    }

    /// The values met one by one give the Hermiticity test of the block
    /// they form, the sums of two threads merged as one: up to the
    /// rounding of the rescaling for finite values, bit for bit for
    /// values whose norm exceeds the largest number.
    #[test]
    fn streamed_squares_are_the_block() {
        let (worst, tolerance) = (2.5e-13, 1e-12);
        let values = [
            Complex::new(0.3, -0.2),
            Complex::ONE,
            Complex::new(-1.5, 0.7),
            Complex::ZERO,
            Complex::new(0.1, 0.9),
        ];
        for (values, alike) in [
            (values, false),
            (
                [
                    Complex::from(1.4e308),
                    Complex::from(1.4e308),
                    Complex::from(1.4e308),
                    Complex::ZERO,
                    Complex::ZERO,
                ],
                true,
            ),
        ] {
            let mut squares = ScaledSquares::default();
            for value in &values[..2] {
                squares.add(value);
            }
            let mut other = ScaledSquares::default();
            for value in &values[2..] {
                other.add(value);
            }
            squares.merge(other);
            let streamed = squares.hermiticity(worst, tolerance);
            let block = hermiticity(worst, tolerance, values.iter());
            if alike {
                assert_eq!(streamed, block);
            } else {
                for (a, b) in [(streamed.0, block.0), (streamed.1, block.1)] {
                    assert!((a - b).abs() <= 1e-15 * b.abs(), "{a} vs {b}");
                }
            }
        }
    }
}
