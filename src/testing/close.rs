//
// Project : RustED (风荷)
// File    : src/testing/close.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the closeness checks of the unit tests
//

use fir::complex::Complex;

use fir::math::max_abs_diff;
use fir::testing::{is_close, is_close_complex, is_close_complex_slices, is_close_slices};

use crate::dense::Matrix;

/// Whether two lists of matrices agree entry by entry.
pub(crate) fn matrices_agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
    found.len() == exact.len()
        && found.iter().zip(exact).all(|(f, e)| {
            f.nrows() == e.nrows()
                && f.ncols() == e.ncols()
                && (0..f.nrows()).all(|i| {
                    (0..f.ncols())
                        .all(|j| is_close_complex(f.get(i, j), e.get(i, j), tolerance, 0.0))
                })
        })
}

/// Whether two sorted lists of eigenvalues agree value by value.
pub(crate) fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    is_close_slices(a, b, tolerance, 0.0)
}

/// The largest `|a_ij - b_ij|`.
pub(crate) fn deviation(a: &Matrix, b: &Matrix) -> f64 {
    max_abs_diff(a.raw(), b.raw())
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
pub(crate) fn assert_close(a: &Matrix, b: &Matrix, tol: f64) {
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
