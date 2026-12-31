//
// Project : RustED (风荷)
// File    : src/testing/close.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the closeness checks and the assertions of the unit tests
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::{slice_dotc, slice_norm};
use fir::math::max_abs_diff;
use fir::testing::{is_close, is_close_complex, is_close_complex_slices, is_close_slices};

use crate::dense::MatrixExt;
use crate::krylov::{Eigenpairs, Product};

/// Whether two matrices agree entry by entry.
pub(crate) fn matrices_close(a: &DenseMat, b: &DenseMat, tolerance: f64) -> bool {
    a.nrows() == b.nrows()
        && a.ncols() == b.ncols()
        && slices_close(a.as_slice(), b.as_slice(), tolerance)
}

/// Whether two lists of matrices agree entry by entry.
pub(crate) fn matrix_lists_close(found: &[DenseMat], exact: &[DenseMat], tolerance: f64) -> bool {
    found.len() == exact.len()
        && found
            .iter()
            .zip(exact)
            .all(|(f, e)| matrices_close(f, e, tolerance))
}

/// Whether two sorted lists of eigenvalues agree value by value.
pub(crate) fn eigenvalues_close(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    is_close_slices(a, b, tolerance, 0.0)
}

/// Whether every `found` is its `expected` one within `tolerance`,
/// absolute and relative to the expected value.
pub(crate) fn reals_close(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
    is_close_slices(found, expected, tolerance, tolerance)
}

/// Whether every `found` is its `expected` one within `tolerance` times
/// the largest expected value.
pub(crate) fn close_within_peak(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
    let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
    is_close_slices(found, expected, tolerance * peak, 0.0)
}

/// The largest `|a_ij - b_ij|`.
pub(crate) fn deviation(a: &DenseMat, b: &DenseMat) -> f64 {
    max_abs_diff(a.as_slice(), b.as_slice())
}

/// The given `value` is within `1e-12` relative of `expected`.
pub(crate) fn assert_close(value: f64, expected: f64, what: &str) {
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
pub(crate) fn assert_close_loosely(value: f64, expected: f64, what: &str) {
    assert!(
        is_close(value, expected, 1e-11, 1e-11),
        "{what}: {value} against {expected}"
    );
}

/// The given `value` is within `1e-9` relative of itself: two results of the same kind.
pub(crate) fn assert_within_relative(value: f64, expected: f64, what: &str) {
    assert!(
        (value - expected).abs() <= 1e-9 * value.abs(),
        "{what}: {value} against {expected}"
    );
}

/// Whether every element of `a` is within `tolerance` of the one of
/// `b`.
pub(crate) fn slices_close(a: &[Complex], b: &[Complex], tolerance: f64) -> bool {
    is_close_complex_slices(a, b, tolerance, 0.0)
}

/// Every number of `found` within `tolerance` of the one of
/// `expected` at its side.
pub(crate) fn assert_reals_close(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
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
pub(crate) fn assert_complexes_close(
    value: &[Complex],
    expected: &[Complex],
    tolerance: f64,
    what: &str,
) {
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

/// Whether the `found` are as many as the `expected` and each one
/// within `tolerance` of that of its rank; `what` names the
/// comparison in the failure.
pub(crate) fn assert_close_within(what: &str, found: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(
        found.len(),
        expected.len(),
        "{what}: {found:?} against {expected:?}"
    );
    for (a, b) in found.iter().zip(expected) {
        assert!(
            is_close(*a, *b, tolerance, tolerance),
            "{what}: {a} against {b}, the whole lists {found:?} and {expected:?}"
        );
    }
}

/// Whether the eigenvalues `found` by a search are the lowest ones
/// of the ascending `evals` of the dense spectrum: a search gives
/// one Ritz vector per distinct eigenvalue at least, a degenerate
/// partner may come with it or from `ground_level`, so the distinct
/// values of `found` are the first of the distinct values of
/// `evals`; `what` names the comparison in the failure.
pub(crate) fn assert_lowest_eigenvalues(what: &str, found: &[f64], evals: &[f64], tolerance: f64) {
    let found = distinct(found);
    let expected = distinct(evals);
    assert_close_within(what, &found, &expected[..found.len()], tolerance);
}

/// Assert the pairs found are the `expected` lowest dense ones within
/// `tol`, their residuals within `tol` and the true ones.
pub(crate) fn assert_lowest(found: &Eigenpairs, expected: &[f64], matvec: &Product, tol: f64) {
    assert_eq!(found.eigenvalues().len(), expected.len());
    for (i, (&theta, &expected)) in found.eigenvalues().iter().zip(expected).enumerate() {
        assert!(
            (theta - expected).abs() <= tol,
            "eigenvalue {i}: {theta} against {expected}"
        );
        assert!(
            found.residuals()[i] <= tol,
            "residual {i}: {}",
            found.residuals()[i]
        );
        let v = found.eigenvector(i);
        let hv = matvec(v).expect("matvec");
        assert_eq!(hv.len(), v.len());
        let residual = v
            .iter()
            .zip(&hv)
            .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(residual <= tol, "the true residual {i}: {residual}");
        assert!(
            (residual - found.residuals()[i]).abs() <= 1e-12,
            "the reported residual {i}: {} against {residual}",
            found.residuals()[i]
        );
    }
}

/// Assert what `assert_lowest` asserts and, besides, that every vector
/// of the pairs found is of the unit norm and equals the dense one up
/// to a phase: the modulus of their overlap within `1e-8` of `1`.
pub(crate) fn assert_lowest_with_vectors(
    found: &Eigenpairs,
    expected: &[f64],
    vectors: &[Vec<Complex>],
    matvec: &Product,
    tol: f64,
) {
    assert_lowest(found, expected, matvec, tol);
    assert_eq!(vectors.len(), expected.len());
    let found_vectors = (0..expected.len()).map(|i| found.eigenvector(i));
    for (i, (v, reference)) in found_vectors.zip(vectors).enumerate() {
        assert!(
            (slice_norm(v) - 1.0).abs() < 1e-12,
            "the norm of the vector {i}"
        );
        let overlap = slice_dotc(reference, v).abs();
        assert!((overlap - 1.0).abs() < 1e-8, "the vector {i}: {overlap}");
    }
}

/// Assert the columns of `m` are orthonormal: `m^dag m` is the
/// identity within `tolerance`, entry by entry.
pub(crate) fn assert_columns_orthonormal(m: &DenseMat, tolerance: f64) {
    let product = m.adjoint().matmul(m);
    for row in 0..product.nrows() {
        for col in 0..product.ncols() {
            let expected = f64::from(row == col);
            assert!(
                (product.get(row, col) - Complex::from(expected)).abs() < tolerance,
                "the entry ({row}, {col}) of the Gram matrix"
            );
        }
    }
}

/// The values of the ascending `evals` that differ from the one kept
/// before, two within `1e-8` of each other counted once: what a
/// search from one start vector reports.
pub(crate) fn distinct(evals: &[f64]) -> Vec<f64> {
    let mut kept: Vec<f64> = Vec::new();
    for &e in evals {
        if kept
            .last()
            .is_none_or(|&last| (e - last).abs() > 1e-8 * (1.0 + e.abs()))
        {
            kept.push(e);
        }
    }
    kept
}
