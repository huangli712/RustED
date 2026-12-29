//
// Project : RustED (风荷)
// File    : src/dense/common.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the norms, the Hermiticity test and the ascending order
//           the dense eigensolvers share
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

/// The largest magnitude `scale` of the `values` and the Frobenius
/// norm over it, `sqrt(sum (|z| / scale)^2)`: both are finite for
/// finite values, where the norm itself may exceed the largest number.
pub(crate) fn norm_scale<'a>(values: impl Iterator<Item = &'a Complex> + Clone) -> (f64, f64) {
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
pub(crate) fn frobenius<'a>(values: impl Iterator<Item = &'a Complex> + Clone) -> f64 {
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
pub(crate) fn hermiticity_violation(a: &DenseMat) -> f64 {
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

/// The `values` in ascending order and, second, the vectors whose
/// columns are permuted accordingly: `column(r, c)` is the element of
/// row `r` of the vector `c`.
pub(super) fn ascending(
    values: &[f64],
    column: impl Fn(usize, usize) -> Complex,
) -> (Vec<f64>, DenseMat) {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut vectors = DenseMat::zeros(n);
    for (col, &i) in order.iter().enumerate() {
        for r in 0..n {
            vectors.set(r, col, column(r, i));
        }
    }
    (order.iter().map(|&i| values[i]).collect(), vectors)
}
