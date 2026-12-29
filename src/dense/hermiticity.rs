//
// Project : RustED (风荷)
// File    : src/dense/hermiticity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hermiticity tests and the scaled norms of the dense
//           matrices, shared by the whole crate
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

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

/// Hermiticity tolerance relative to the Frobenius norm.
pub(crate) const HERMITICITY_TOLERANCE: f64 = 1e-12;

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
    (worst / scale, tolerance * normalized)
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
    fn imaginary_diagonal_and_large_entries() {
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
    fn hermiticity_of_huge_entries() {
        let mut a = DenseMat::zeros(2);
        a.set(0, 0, Complex::from(1.4e308));
        a.set(1, 1, Complex::from(1.4e308));
        assert_eq!(hermiticity_violation(&a), 0.0);
        a.set(0, 1, Complex::from(1e307));
        assert!(hermiticity_violation(&a) > 1e-13);
    }
}
