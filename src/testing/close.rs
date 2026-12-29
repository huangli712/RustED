//
// Project : RustED (风荷)
// File    : src/testing/close.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the closeness checks of the unit tests
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::max_abs_diff;
use fir::testing::{is_close, is_close_complex, is_close_complex_slices, is_close_slices};

use crate::xray::SpectralCurve2D;

/// Whether two matrices agree entry by entry.
pub(crate) fn matrices_close(a: &DenseMat, b: &DenseMat, tolerance: f64) -> bool {
    a.nrows() == b.nrows() && a.ncols() == b.ncols() && near(a.as_slice(), b.as_slice(), tolerance)
}

/// Whether two lists of matrices agree entry by entry.
pub(crate) fn matrices_agree(found: &[DenseMat], exact: &[DenseMat], tolerance: f64) -> bool {
    found.len() == exact.len()
        && found
            .iter()
            .zip(exact)
            .all(|(f, e)| matrices_close(f, e, tolerance))
}

/// Whether two sorted lists of eigenvalues agree value by value.
pub(crate) fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    is_close_slices(a, b, tolerance, 0.0)
}

/// Whether every `found` is its `expected` one within `tolerance`,
/// absolute and relative to the expected value.
pub(crate) fn slices_agree(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
    is_close_slices(found, expected, tolerance, tolerance)
}

/// Whether every `found` is its `expected` one within `tolerance` times
/// the largest expected value.
pub(crate) fn agree_within_peak(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
    let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
    is_close_slices(found, expected, tolerance * peak, 0.0)
}

/// Whether every intensity of `found` is its `expected` one within
/// `tolerance`, absolute and relative to the expected value, on the same
/// grid; the intensity of a curve is `(&[f64], expected, tolerance)` by
/// `slices_agree`.
pub(crate) fn curves_agree(
    found: &SpectralCurve2D,
    expected: &SpectralCurve2D,
    tolerance: f64,
) -> bool {
    found.omega_in == expected.omega_in
        && found.loss == expected.loss
        && found
            .intensity
            .iter()
            .zip(&expected.intensity)
            .all(|(a, b)| slices_agree(a, b, tolerance))
}

/// The largest `|a_ij - b_ij|`.
pub(crate) fn deviation(a: &DenseMat, b: &DenseMat) -> f64 {
    max_abs_diff(a.as_slice(), b.as_slice())
}

/// The given `value` is within `1e-12` relative of `expected`.
pub(crate) fn close(value: f64, expected: f64, what: &str) {
    let missed = (value - expected).abs();
    assert!(
        is_close(value, expected, 1e-12, 1e-12),
        "{what}: {value} against {expected}, missed {missed:e}"
    );
}

/// Every `a` is `b` within `1e-12`, absolute and relative.
pub(crate) fn values_close(a: &[f64], b: &[f64]) -> bool {
    is_close_slices(a, b, 1e-12, 1e-12)
}

/// Assert two matrices agree entry by entry.
pub(crate) fn assert_close(a: &DenseMat, b: &DenseMat, tol: f64) {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert!(
                is_close_complex(a.get(i, j), b.get(i, j), tol, 0.0),
                "({i}, {j}): {} vs {}",
                a.get(i, j),
                b.get(i, j)
            );
        }
    }
}

/// Assert `y` is the `expected` product up to the rounding of the
/// summation: every difference within `1e-13 (1 + |y|_inf)`.
pub(crate) fn assert_vectors_close(y: &[Complex], expected: &[Complex]) {
    assert_eq!(y.len(), expected.len());
    let scale: f64 = 1.0 + y.iter().map(|z| z.abs()).fold(0.0, f64::max);
    for (a, b) in y.iter().zip(expected) {
        assert!((*a - *b).abs() <= 1e-13 * scale, "{a} against {b}");
    }
}

/// The given `value` is within `1e-11` relative of `expected`.
pub(crate) fn close_loosely(value: f64, expected: f64, what: &str) {
    assert!(
        is_close(value, expected, 1e-11, 1e-11),
        "{what}: {value} against {expected}"
    );
}

/// The given `value` is within `1e-9` relative of `expected`.
pub(crate) fn within_relative(value: f64, expected: f64, what: &str) {
    assert!(
        (value - expected).abs() <= 1e-9 * value.abs(),
        "{what}: {value} against {expected}"
    );
}

/// Whether every element of `a` is within `tolerance` of the one of
/// `b`.
pub(crate) fn near(a: &[Complex], b: &[Complex], tolerance: f64) -> bool {
    is_close_complex_slices(a, b, tolerance, 0.0)
}

/// Every number of `found` within `tolerance` of the one of
/// `expected` at its side.
pub(crate) fn agree_real(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}: the lengths");
    for (n, (x, y)) in found.iter().zip(expected).enumerate() {
        assert!(
            is_close(*x, *y, tolerance, 0.0),
            "{what} at {n}: {x} against {y}, missed {}",
            (x - y).abs()
        );
    }
}

/// Every number of `value` within `tolerance` of `expected`, number
/// by number.
pub(crate) fn agree_complex(value: &[Complex], expected: &[Complex], tolerance: f64, what: &str) {
    assert_eq!(value.len(), expected.len(), "{what}: the lengths");
    for (n, (x, y)) in value.iter().zip(expected).enumerate() {
        let missed = (*x - *y).abs();
        assert!(
            is_close_complex(*x, *y, tolerance, 0.0),
            "{what} at {n}: {x} against {y}, missed {missed:e}"
        );
    }
}

/// The lines of `found` by position: those within `1e-9` of the
/// first of their group one line, and those of a weight above
/// `least`.
pub(crate) fn strong(found: &[(f64, f64)], least: f64) -> Vec<(f64, f64)> {
    let mut sorted = found.to_vec();
    sorted.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut groups: Vec<(f64, f64)> = Vec::new();
    for &(at, weight) in &sorted {
        match groups.last_mut() {
            Some(last) if at - last.0 <= 1e-9 => last.1 += weight,
            _ => groups.push((at, weight)),
        }
    }
    groups
        .into_iter()
        .filter(|line| line.1.abs() > least)
        .collect()
}
