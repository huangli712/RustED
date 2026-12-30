//
// Project : RustED (风荷)
// File    : src/dense/eig.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hermitian eigendecomposition entry points
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};
use crate::dense::hermiticity::HERMITICITY_TOLERANCE;

use crate::budget::ensure;
use crate::dense::hermiticity::hermiticity_violation;
use crate::dense::householder::eigh_complex as householder_complex;
use crate::dense::householder::eigh_real as householder_real;
use crate::dense::jacobi::{eigh_complex, eigh_real};

/// The largest matrix order that takes the Jacobi path in `eigh`; a
/// larger one takes the Householder path. A routing threshold set by a
/// timing of the two paths against the matrix order, not a limit: the
/// byte budget alone decides what `eigh` admits.
const JACOBI_THRESHOLD: usize = 3;

/// The path of an eigendecomposition.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    Jacobi,
    Householder,
}

/// Eigen-decomposition `A = V diag(w) V^dag` of the Hermitian matrix
/// `a`: the eigenvalues `w` in ascending order and the unitary matrix
/// `V` of eigenvectors (columns). The path follows the matrix order:
/// cyclic Jacobi sweeps up to the routing threshold, Householder
/// reduction and implicit QL above. With the feature `parallel` the rows
/// of the large steps of the Householder reduction are shared among the
/// threads: the results are those of the single-threaded computation bit
/// for bit.
///
/// # Errors
/// Returns `Error::InvalidInput` when `a` is not square or holds a
/// non-finite element, `Error::HermiticityViolation` when the violation
/// `max |a_ij - a_ji^*| / (1 + ||a||)` exceeds `1e-12`,
/// `Error::CapacityExceeded` when the dense matrices of the
/// decomposition exceed the default budget of 2 GiB, and
/// `Error::NotConverged` when the iterations do not converge.
pub fn eigh(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
    solve("eigh", a, DENSE_BUDGET, route, cfg!(feature = "parallel"))
}

/// `eigh` with the budget of `budget` bytes for the dense matrices of
/// the decomposition in place of the default 2 GiB.
///
/// # Errors
/// Returns the errors of `eigh`.
pub fn eigh_with_budget(a: &DenseMat, budget: usize) -> Result<(Vec<f64>, DenseMat), Error> {
    solve("eigh", a, budget, route, cfg!(feature = "parallel"))
}

/// `eigh` with the rows of the Householder reduction shared among the
/// threads only when `threads` is on, whatever the features.
///
/// # Errors
/// Returns the errors of `eigh`.
pub(crate) fn eigh_threaded(a: &DenseMat, threads: bool) -> Result<(Vec<f64>, DenseMat), Error> {
    solve("eigh", a, DENSE_BUDGET, route, threads)
}

/// Eigen-decomposition of the Hermitian matrix `a` by cyclic Jacobi
/// sweeps whatever its order; the results as those of `eigh`.
///
/// # Errors
/// Returns the errors of `eigh`.
pub fn eigh_jacobi(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
    solve(
        "eigh_jacobi",
        a,
        DENSE_BUDGET,
        |_| Path::Jacobi,
        cfg!(feature = "parallel"),
    )
}

/// Eigen-decomposition of the Hermitian matrix `a` by Householder
/// reduction to a tridiagonal matrix and implicit QL iterations with
/// shifts whatever its order; the results as those of `eigh`.
///
/// # Errors
/// Returns the errors of `eigh`.
pub fn eigh_householder(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
    solve(
        "eigh_householder",
        a,
        DENSE_BUDGET,
        |_| Path::Householder,
        cfg!(feature = "parallel"),
    )
}

/// The path `eigh` takes for a matrix of order `n`.
fn route(n: usize) -> Path {
    if n <= JACOBI_THRESHOLD {
        Path::Jacobi
    } else {
        Path::Householder
    }
}

/// The eigendecomposition of the Hermitian matrix `a` on the path
/// `route(n)` selects for its order `n`, admitted when its dense
/// matrices fit in `budget` bytes, the rows of the Householder reduction
/// shared among the threads when `threads` is on: the eigenvalues in
/// ascending order and the eigenvectors as the columns.
fn solve(
    name: &str,
    a: &DenseMat,
    budget: usize,
    route: impl Fn(usize) -> Path,
    threads: bool,
) -> Result<(Vec<f64>, DenseMat), Error> {
    check(name, a)?;
    let complex = a.as_slice().iter().any(|z| z.im != 0.0);
    let width = if complex {
        size_of::<Complex>()
    } else {
        size_of::<f64>()
    };
    ensure(EIGH_COPIES * a.as_slice().len() * width, budget)?;
    match (route(a.nrows()), complex) {
        (Path::Jacobi, false) => eigh_real(a),
        (Path::Jacobi, true) => eigh_complex(a),
        (Path::Householder, false) => householder_real(a, threads),
        (Path::Householder, true) => householder_complex(a, threads),
    }
    .map(|(values, vectors)| ascending(&values, &vectors))
}

/// The eigenpairs in ascending order of the eigenvalues: `values` and
/// the columns of `vectors` permuted alike. The eigensolvers leave
/// their pairs in the order of their sweeps and iterations.
fn ascending(values: &[f64], vectors: &DenseMat) -> (Vec<f64>, DenseMat) {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let mut sorted = DenseMat::zeros(n);
    for (col, &i) in order.iter().enumerate() {
        for r in 0..n {
            sorted.set(r, col, vectors.get(r, i));
        }
    }
    (order.iter().map(|&i| values[i]).collect(), sorted)
}

/// The input checks shared by the eigensolvers: `a` is square, holds
/// only finite elements and is Hermitian within `HERMITICITY_TOLERANCE`.
fn check(name: &str, a: &DenseMat) -> Result<(), Error> {
    if a.nrows() != a.ncols() {
        return Err(Error::InvalidInput(format!(
            "{name}: the matrix is {}x{}",
            a.nrows(),
            a.ncols()
        )));
    }
    if a.as_slice().iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{name}: the matrix holds a non-finite element"
        )));
    }
    let violation = hermiticity_violation(a);
    if violation > HERMITICITY_TOLERANCE {
        return Err(Error::HermiticityViolation {
            violation,
            tolerance: HERMITICITY_TOLERANCE,
        });
    }
    Ok(())
}

/// The solution `x` of the symmetric system `a x = right` through the
/// eigenpairs `(values, vectors)` of `a`: the component along every
/// eigenvector whose eigenvalue `keep` takes,
/// `x = sum_k (q_k . right) q_k / lambda_k`. `None` when no eigenvalue is
/// kept.
pub(crate) fn spectral_solve(
    values: &[f64],
    vectors: &DenseMat,
    right: &[f64],
    keep: impl Fn(f64) -> bool,
) -> Option<Vec<f64>> {
    let size = right.len();
    let mut out = vec![0.0; size];
    let mut kept = false;
    for (k, &value) in values.iter().enumerate() {
        if !keep(value) {
            continue;
        }
        kept = true;
        // the component `(q_k . right) / lambda_k` of the solution along
        // the eigenvector `q_k`
        let projection: f64 = (0..size).map(|i| vectors.get(i, k).re * right[i]).sum();
        for (i, slot) in out.iter_mut().enumerate() {
            *slot += projection / value * vectors.get(i, k).re;
        }
    }
    kept.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::complex::Complex;
    use fir::rng::Xorshift64;

    use crate::dense::MatrixExt;

    use crate::testing::hermitian;

    /// An eigensolver of this module.
    type Solver = fn(&DenseMat) -> Result<(Vec<f64>, DenseMat), Error>;

    /// A graded matrix of order `n`: the Fourier matrix, a unitary
    /// whatever the order, carrying the eigenvalues `ratio^i`, so that
    /// the spectrum runs from `1` down to `ratio^{n-1}`. Hermitian to the
    /// bit, the lower triangle mirroring the upper.
    fn graded(n: usize, ratio: f64) -> DenseMat {
        let mut v = DenseMat::zeros(n);
        for j in 0..n {
            for k in 0..n {
                let angle = 2.0 * PI * (j as f64) * (k as f64) / n as f64;
                v.set(
                    j,
                    k,
                    Complex::new(angle.cos(), angle.sin()).scale(1.0 / (n as f64).sqrt()),
                );
            }
        }
        let mut lambda = DenseMat::zeros(n);
        for i in 0..n {
            lambda.set(i, i, Complex::from(ratio.powi(i as i32)));
        }
        let full = v.matmul(&lambda).matmul(&v.adjoint());
        let mut a = DenseMat::zeros(n);
        for i in 0..n {
            for j in i..n {
                let z = full.get(i, j);
                a.set(i, j, z);
                a.set(j, i, z.conj());
            }
        }
        a
    }

    /// The traces of the first three powers equal the power sums of the
    /// eigenvalues, for real and complex matrices.
    #[test]
    fn the_traces_of_the_first_three_powers_equal_the_power_sums_of_the_eigenvalues() {
        let mut rng = Xorshift64::new(77);
        for real in [true, false] {
            let a = hermitian(9, real, &mut rng);
            let (w, _) = eigh(&a).expect("eigh");
            let mut power = a.clone();
            for k in 1..=3i32 {
                let trace = power.trace().re;
                let sum: f64 = w.iter().map(|e| e.powi(k)).sum();
                assert!((trace - sum).abs() < 1e-12, "moment {k}: {trace} vs {sum}");
                power = power.matmul(&a);
            }
        }
    }

    /// A real matrix takes the real path and a complex one the complex
    /// path; both reproduce the matrix.
    #[test]
    fn dispatch_reproduces_the_matrix() {
        let mut rng = Xorshift64::new(3);
        for real in [true, false] {
            let a = hermitian(7, real, &mut rng);
            let (w, v) = eigh(&a).expect("eigh");
            let mut d = DenseMat::zeros(7);
            for (i, value) in w.iter().enumerate() {
                d.set(i, i, Complex::from(*value));
            }
            let back = v.matmul(&d).matmul(&v.adjoint());
            for i in 0..7 {
                for j in 0..7 {
                    assert!((back.get(i, j) - a.get(i, j)).abs() < 1e-13);
                }
            }
        }
    }

    /// Non-square, non-finite and non-Hermitian matrices are refused,
    /// by both eigensolvers.
    #[test]
    fn non_square_non_finite_and_non_hermitian_matrices_are_refused() {
        let mut a = DenseMat::zeros(2);
        a.set(0, 0, Complex::new(f64::NAN, 0.0));
        let mut b = DenseMat::zeros(2);
        b.set(0, 1, Complex::ONE);
        let mut c = DenseMat::zeros(2);
        c.set(0, 1, Complex::new(0.0, 0.5));
        c.set(1, 0, Complex::new(0.0, 0.5));
        let mut d = DenseMat::zeros(2);
        d.set(0, 0, Complex::new(0.0, 0.5));
        d.set(1, 1, Complex::ONE);
        let mut e = DenseMat::zeros(2);
        e.set(0, 0, Complex::from(1.4e308));
        e.set(1, 1, Complex::from(1.4e308));
        e.set(0, 1, Complex::from(1e307));
        for solve in [
            eigh as Solver,
            eigh_jacobi as Solver,
            eigh_householder as Solver,
        ] {
            let err = solve(&DenseMat::zeros_shape(2, 3)).expect_err("shape");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
            let err = solve(&a).expect_err("nan");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
            for (what, bad) in [
                ("not hermitian", &b),
                ("not hermitian, complex", &c),
                ("imaginary diagonal", &d),
                ("not hermitian, huge entries", &e),
            ] {
                let err = solve(bad).expect_err(what);
                assert!(
                    matches!(err, Error::HermiticityViolation { violation, tolerance } if violation > tolerance),
                    "{what}: {err:?}"
                );
            }
        }
    }

    /// `eigh_householder` agrees with `eigh_jacobi` on real and complex
    /// matrices within `1e-13` and reproduces the matrix.
    #[test]
    fn householder_agrees_with_jacobi() {
        let mut rng = Xorshift64::new(11);
        for real in [true, false] {
            let a = hermitian(13, real, &mut rng);
            let (w, v) = eigh_householder(&a).expect("eigh_householder");
            let (reference, _) = eigh_jacobi(&a).expect("eigh_jacobi");
            for (mine, theirs) in w.iter().zip(&reference) {
                assert!((mine - theirs).abs() < 1e-13, "{mine} vs {theirs}");
            }
            let mut d = DenseMat::zeros(13);
            for (i, value) in w.iter().enumerate() {
                d.set(i, i, Complex::from(*value));
            }
            let back = v.matmul(&d).matmul(&v.adjoint());
            for i in 0..13 {
                for j in 0..13 {
                    assert!((back.get(i, j) - a.get(i, j)).abs() < 1e-13);
                }
            }
        }
    }

    /// A graded matrix converges: the eigenvalues of the matrix of order
    /// 64 run from `1` down to `1e-63`, the rounding of the matrix from
    /// about the sixteenth on. An off-diagonal is negligible below the
    /// rounding of the matrix: against its two neighbours alone the ones
    /// among the smallest eigenvalues never were, and the Householder
    /// path gave up after 61 sweeps.
    #[test]
    fn graded_matrices_converge() {
        let a = graded(64, 0.1);
        let trace = a.trace().re;
        let (reference, _) = eigh_jacobi(&a).expect("eigh_jacobi");
        for solve in [eigh as Solver, eigh_householder as Solver] {
            let (w, v) = solve(&a).expect("the eigensolver");
            for (mine, theirs) in w.iter().zip(&reference) {
                assert!((mine - theirs).abs() < 1e-13, "{mine} vs {theirs}");
            }
            assert!((w.iter().sum::<f64>() - trace).abs() < 1e-13, "the trace");
            let mut d = DenseMat::zeros(64);
            for (i, value) in w.iter().enumerate() {
                d.set(i, i, Complex::from(*value));
            }
            let back = v.matmul(&d).matmul(&v.adjoint());
            for i in 0..64 {
                for j in 0..64 {
                    assert!((back.get(i, j) - a.get(i, j)).abs() < 1e-13);
                }
            }
        }
    }

    /// The route of `eigh` follows the matrix order: Jacobi up to the
    /// routing threshold, Householder above.
    #[test]
    fn the_route_of_eigh_follows_the_matrix_order() {
        assert_eq!(route(1), Path::Jacobi);
        assert_eq!(route(JACOBI_THRESHOLD), Path::Jacobi);
        assert_eq!(route(JACOBI_THRESHOLD + 1), Path::Householder);
        assert_eq!(route(usize::MAX), Path::Householder);
    }

    /// The eigenvalues of the three entry points ascend on both paths,
    /// real and complex, and the column of every eigenvalue is its
    /// eigenvector: `|a v - v diag(w)| <= 1e-13 |a|`.
    #[test]
    fn the_eigenvalues_ascend_and_every_column_is_its_eigenvector() {
        let mut rng = Xorshift64::new(23);
        for real in [true, false] {
            for n in [1, 2, 3, 7, 20] {
                let a = hermitian(n, real, &mut rng);
                let norm = a.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
                for solve in [
                    eigh as Solver,
                    eigh_jacobi as Solver,
                    eigh_householder as Solver,
                ] {
                    let (w, v) = solve(&a).expect("the eigensolver");
                    assert!(w.windows(2).all(|pair| pair[0] <= pair[1]), "{w:?}");
                    let av = a.matmul(&v);
                    for (j, &value) in w.iter().enumerate() {
                        for i in 0..n {
                            let defect = (av.get(i, j) - v.get(i, j).scale(value)).abs();
                            assert!(defect <= 1e-13 * norm, "{defect:e} at ({i}, {j})");
                        }
                    }
                }
            }
        }
    }

    /// The dense matrices are billed before the decomposition runs: a
    /// budget below their size refuses the matrix, and the default
    /// budget admits the complex matrices of the orders 4900 and 5000.
    #[test]
    fn a_budget_below_their_size_refuses_the_matrix_and_the_default_admits_the_orders_4900_and_5000()
     {
        let mut rng = Xorshift64::new(5);
        let a = hermitian(8, false, &mut rng);
        let requested = EIGH_COPIES * 64 * size_of::<Complex>();
        let err = eigh_with_budget(&a, requested - 1).expect_err("over the budget");
        assert!(
            matches!(
                err,
                Error::CapacityExceeded { requested: r, limit }
                    if r == requested && limit == requested - 1
            ),
            "{err:?}"
        );
        let (w, _) = eigh_with_budget(&a, requested).expect("within the budget");
        assert_eq!(w.len(), 8);
        let admitted = |n: usize| EIGH_COPIES * n * n * size_of::<Complex>() <= DENSE_BUDGET;
        assert!(admitted(4900));
        assert!(admitted(5000));
        assert!(!admitted(6000));
    }
}
