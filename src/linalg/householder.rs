//
// Project : RustED (风荷)
// File    : src/linalg/householder.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Householder tridiagonalization and implicit QL for real
//           symmetric and complex Hermitian matrices
//

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

/// Maximum number of QL iterations per eigenvalue.
const MAX_ITERATIONS: usize = 60;

/// Eigen-decomposition of the real symmetric matrix `a` (only the real
/// parts are read): Householder reduction to a tridiagonal matrix,
/// implicit QL with shifts on it and the back transformation; the
/// eigenvalues in ascending order and the orthonormal eigenvectors as
/// the columns of the second result.
///
/// # Errors
/// Returns `Error::NotConverged` when the QL iterations do not make
/// the off-diagonal elements of some eigenvalue negligible within
/// `MAX_ITERATIONS` iterations.
pub(crate) fn eigh_real(a: &Matrix) -> Result<(Vec<f64>, Matrix), Error> {
    let n = a.nrows();
    let m: Vec<f64> = a.raw().iter().map(|z| z.re).collect();
    let (mut d, mut e, mut z) = tridiagonal_real(&m, n);
    ql(&mut d, &mut e, &mut z)?;
    Ok(sorted(&d, &Matrix::from_real(n, n, &z)))
}

/// Eigen-decomposition of the complex Hermitian matrix `a`: Householder
/// reflections with a fixed phase reduce `a` to a real symmetric
/// tridiagonal matrix, the real QL with shifts runs on it and the back
/// transformation gives the eigenvectors; the eigenvalues in ascending
/// order and the unitary eigenvectors as the columns of the second
/// result.
///
/// # Errors
/// Returns the errors of `eigh_real`.
pub(crate) fn eigh_complex(a: &Matrix) -> Result<(Vec<f64>, Matrix), Error> {
    let n = a.nrows();
    let (mut d, mut e, q) = tridiagonal_complex(a, n);
    let mut z = vec![0.0; n * n];
    for i in 0..n {
        z[i * n + i] = 1.0;
    }
    ql(&mut d, &mut e, &mut z)?;
    Ok(sorted(&d, &q.matmul(&Matrix::from_real(n, n, &z))))
}

/// The eigenvalues `d` in ascending order with the columns of `v`
/// permuted accordingly.
fn sorted(d: &[f64], v: &Matrix) -> (Vec<f64>, Matrix) {
    let n = d.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let mut w = Matrix::zeros(n);
    for (column, &source) in order.iter().enumerate() {
        for r in 0..n {
            w.set(r, column, v.get(r, source));
        }
    }
    (order.iter().map(|&i| d[i]).collect(), w)
}

/// Reduce the real symmetric `n * n` matrix `a` (row-major) to a
/// tridiagonal matrix: the diagonal `d`, the off-diagonal `e` (`e[i]`
/// couples `i` and `i + 1`, `e[n - 1]` is zero) and the accumulated
/// orthogonal transformation `q` (row-major) with `a = q t q^T`.
fn tridiagonal_real(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut t = a.to_vec();
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    for k in 0..n.saturating_sub(2) {
        let m = n - k - 1;
        let x: Vec<f64> = (0..m).map(|i| t[(k + 1 + i) * n + k]).collect();
        let length = norm(&x);
        if length == 0.0 {
            continue;
        }
        // the reflector `i - 2 v v^T` maps the column to `alpha e_1`
        let alpha = if x[0] >= 0.0 { -length } else { length };
        let mut v = x;
        v[0] -= alpha;
        let vnorm = norm(&v);
        for value in &mut v {
            *value /= vnorm;
        }
        // the trailing block `t22 - v w^T - w v^T` with
        // `w = 2 p - 2 (v^T p) v` and `p = t22 v`
        let mut p = vec![0.0; m];
        for i in 0..m {
            for j in 0..m {
                p[i] += t[(k + 1 + i) * n + (k + 1 + j)] * v[j];
            }
        }
        let dot: f64 = v.iter().zip(&p).map(|(value, p)| value * p).sum();
        let w: Vec<f64> = (0..m).map(|i| 2.0 * (p[i] - dot * v[i])).collect();
        for i in 0..m {
            for j in 0..m {
                t[(k + 1 + i) * n + (k + 1 + j)] -= v[i] * w[j] + w[i] * v[j];
            }
        }
        // the column and the row of the step
        t[(k + 1) * n + k] = alpha;
        t[k * n + (k + 1)] = alpha;
        for i in k + 2..n {
            t[i * n + k] = 0.0;
            t[k * n + i] = 0.0;
        }
        // `q diag(1, i - 2 v v^T)` on the columns `k + 1..n`
        for row in q.chunks_mut(n) {
            let s: f64 = row[k + 1..].iter().zip(&v).map(|(q, v)| q * v).sum();
            for (value, v) in row[k + 1..].iter_mut().zip(&v) {
                *value -= 2.0 * s * v;
            }
        }
    }
    for i in 0..n {
        d[i] = t[i * n + i];
        if i + 1 < n {
            e[i] = t[(i + 1) * n + i];
        }
    }
    (d, e, q)
}

/// Reduce the Hermitian `n * n` matrix `a` to a real symmetric
/// tridiagonal matrix: the diagonal `d`, the off-diagonal `e` (`e[i]`
/// couples `i` and `i + 1`) and the unitary `q` with `a = q t q^dag`.
/// A phase on the row and the column of each step turns the new
/// off-diagonal into a real number.
fn tridiagonal_complex(a: &Matrix, n: usize) -> (Vec<f64>, Vec<f64>, Matrix) {
    let mut t = a.clone();
    let mut q = Matrix::identity(n);
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    // the last step only fixes the phase of the last off-diagonal
    for k in 0..n.saturating_sub(1) {
        let m = n - k - 1;
        let x: Vec<Complex> = (0..m).map(|i| t.get(k + 1 + i, k)).collect();
        let length = norm_complex(&x);
        if length == 0.0 {
            continue;
        }
        // the reflector `i - 2 v v^dag` maps the column to
        // `alpha e_1`, `alpha` of the phase of `x_0` to avoid
        // cancellation
        let phase = if x[0].abs() == 0.0 {
            Complex::ONE
        } else {
            x[0].scale(1.0 / x[0].abs())
        };
        let alpha = phase.scale(-length);
        let mut v = x;
        v[0] -= alpha;
        let vnorm = norm_complex(&v);
        for value in &mut v {
            *value = value.scale(1.0 / vnorm);
        }
        // the trailing block `t22 - v w^dag - w v^dag` with
        // `w = 2 p - 2 (v^dag p) v` and `p = t22 v`
        let mut p = vec![Complex::ZERO; m];
        for (i, slot) in p.iter_mut().enumerate() {
            for (j, &vj) in v.iter().enumerate() {
                *slot += t.get(k + 1 + i, k + 1 + j) * vj;
            }
        }
        let dot: f64 = v.iter().zip(&p).map(|(&vi, &pi)| (vi.conj() * pi).re).sum();
        let w: Vec<Complex> = v
            .iter()
            .zip(&p)
            .map(|(&vi, &pi)| (pi - vi.scale(dot)).scale(2.0))
            .collect();
        for (i, (&vi, &wi)) in v.iter().zip(&w).enumerate() {
            for (j, (&vj, &wj)) in v.iter().zip(&w).enumerate() {
                let value = t.get(k + 1 + i, k + 1 + j) - vi * wj.conj() - wi * vj.conj();
                t.set(k + 1 + i, k + 1 + j, value);
            }
        }
        // the phase `-exp(-i theta)` on the row and the column `k + 1`
        // makes the new off-diagonal real
        let turn = phase.conj().scale(-1.0);
        for j in 0..n {
            if j == k + 1 {
                continue;
            }
            t.set(k + 1, j, t.get(k + 1, j) * turn);
            t.set(j, k + 1, t.get(j, k + 1) * turn.conj());
        }
        t.set(k + 1, k, Complex::from(length));
        t.set(k, k + 1, Complex::from(length));
        for i in k + 2..n {
            t.set(i, k, Complex::ZERO);
            t.set(k, i, Complex::ZERO);
        }
        // `q` gathers the adjoint of the transformation from the right,
        // `q h' d^dag`: the reflector on the columns `k + 1..n`, then
        // the column `k + 1` by `turn^*`
        for row in 0..n {
            let mut s = Complex::ZERO;
            for (i, &vi) in v.iter().enumerate() {
                s += q.get(row, k + 1 + i) * vi;
            }
            for (i, &vi) in v.iter().enumerate() {
                let value = q.get(row, k + 1 + i) - s.scale(2.0) * vi.conj();
                q.set(row, k + 1 + i, value);
            }
        }
        for row in 0..n {
            q.set(row, k + 1, q.get(row, k + 1) * turn.conj());
        }
    }
    for i in 0..n {
        d[i] = t.get(i, i).re;
        if i + 1 < n {
            e[i] = t.get(i + 1, i).re;
        }
    }
    (d, e, q)
}

/// Implicit QL iterations with shifts on the real symmetric tridiagonal
/// matrix (`d`, `e`): the eigenvalues replace `d` and the rotations
/// multiply `z` (row-major) from the right, so that `z` holds the
/// eigenvectors of `q t q^T` as its columns when it enters as `q`.
fn ql(d: &mut [f64], e: &mut [f64], z: &mut [f64]) -> Result<(), Error> {
    let n = d.len();
    for l in 0..n {
        let mut iterations = 0;
        loop {
            // `l..=m` is the unreduced part: `e[m]` is negligible
            let mut m = l;
            while m + 1 < n {
                let scale = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * scale {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iterations += 1;
            if iterations > MAX_ITERATIONS {
                let residual = e[l..m]
                    .iter()
                    .fold(0.0f64, |worst, &value| worst.max(value.abs()));
                return Err(Error::NotConverged {
                    iterations,
                    residual,
                });
            }
            // the Wilkinson-like shift
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut negligible = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    negligible = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                let next = (d[i] - g) * s + 2.0 * c * b;
                d[i + 1] = g + s * next;
                p = s * next;
                g = c * next - b;
                // the rotation on the columns `i` and `i + 1`
                for row in z.chunks_mut(n) {
                    let zi = row[i];
                    let zi1 = row[i + 1];
                    row[i + 1] = s * zi + c * zi1;
                    row[i] = c * zi - s * zi1;
                }
            }
            if negligible {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok(())
}

/// Euclidean norm of `x`, without overflow in the squares.
fn norm(x: &[f64]) -> f64 {
    let scale = x.iter().fold(0.0f64, |s, &value| s.max(value.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    let squares: f64 = x
        .iter()
        .map(|value| (value / scale) * (value / scale))
        .sum();
    scale * squares.sqrt()
}

/// Euclidean norm of the complex vector `x`, without overflow in the
/// squares.
fn norm_complex(x: &[Complex]) -> f64 {
    let scale = x.iter().fold(0.0f64, |s, &value| s.max(value.abs()));
    if scale == 0.0 {
        return 0.0;
    }
    let squares: f64 = x
        .iter()
        .map(|value| (value.abs() / scale) * (value.abs() / scale))
        .sum();
    scale * squares.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::jacobi::eigh_complex as jacobi_complex;
    use crate::linalg::jacobi::eigh_real as jacobi_real;

    use crate::testing::Rng;

    use crate::testing::hermitian;

    /// An eigensolver of this module.
    type Solver = fn(&Matrix) -> Result<(Vec<f64>, Matrix), Error>;

    /// Frobenius norm of `a`.
    fn frobenius(a: &Matrix) -> f64 {
        a.raw().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
    }

    /// Largest entry of `a v - v diag(w)` and of `v^dag v - 1`.
    fn defects(a: &Matrix, w: &[f64], v: &Matrix) -> (f64, f64) {
        let n = a.nrows();
        let av = a.matmul(v);
        let mut residual = 0.0f64;
        for (j, &wj) in w.iter().enumerate() {
            for i in 0..n {
                residual = residual.max((av.get(i, j) - v.get(i, j).scale(wj)).abs());
            }
        }
        let gram = v.adjoint().matmul(v);
        let mut unitary = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                unitary = unitary.max((gram.get(i, j) - want).abs());
            }
        }
        (residual, unitary)
    }

    /// The full check of one decomposition by `solve`: the eigenvalues
    /// ascend and lie within `tol` of the Jacobi ones,
    /// `|a v - v w| <= 1e-13 |a|` and `|v^dag v - 1| <= 1e-13`.
    fn check_with(a: &Matrix, solve: Solver, tol: f64) {
        let (w, v) = solve(a).expect("converged");
        assert!(w.windows(2).all(|pair| pair[0] <= pair[1]));
        let reference = if a.raw().iter().all(|z| z.im == 0.0) {
            jacobi_real(a)
        } else {
            jacobi_complex(a)
        }
        .expect("jacobi")
        .0;
        for (mine, theirs) in w.iter().zip(&reference) {
            assert!((mine - theirs).abs() < tol, "{mine} vs {theirs}");
        }
        let (residual, unitary) = defects(a, &w, &v);
        assert!(
            residual <= 1e-13 * frobenius(a),
            "a v = v w: {residual:.3e}"
        );
        assert!(unitary <= 1e-13, "v^dag v = 1: {unitary:.3e}");
    }

    /// `check_with` at the absolute eigenvalue tolerance `1e-13`.
    fn check(a: &Matrix, solve: Solver) {
        check_with(a, solve, 1e-13);
    }

    /// Real matrices of several sizes agree with the Jacobi solver.
    #[test]
    fn real_matrices_match_jacobi() {
        let mut rng = Rng(17);
        for n in [1, 2, 3, 7, 20, 40] {
            check(&hermitian(n, true, &mut rng), eigh_real);
        }
    }

    /// Complex matrices of several sizes agree with the Jacobi solver,
    /// a real-valued matrix included.
    #[test]
    fn complex_matrices_match_jacobi() {
        let mut rng = Rng(19);
        for n in [1, 2, 3, 7, 20, 40] {
            check(&hermitian(n, false, &mut rng), eigh_complex);
        }
        check(&hermitian(9, true, &mut rng), eigh_complex);
    }

    /// The traces of the first four powers equal the power sums of the
    /// eigenvalues, for both solvers.
    #[test]
    fn spectral_moments() {
        let mut rng = Rng(41);
        for (real, solve) in [(true, eigh_real as Solver), (false, eigh_complex as Solver)] {
            let a = hermitian(30, real, &mut rng).scale(Complex::from(1.0 / 3.0));
            let (w, _) = solve(&a).expect("converged");
            let mut power = a.clone();
            for k in 1..=4i32 {
                let trace = power.trace().re;
                let sum: f64 = w.iter().map(|e| e.powi(k)).sum();
                assert!((trace - sum).abs() < 1e-12, "moment {k}: {trace} vs {sum}");
                power = power.matmul(&a);
            }
        }
    }

    /// Degenerate eigenvalues, the zero matrix, the identity, tiny
    /// sizes, an isolated basis vector and a large diagonal shift.
    #[test]
    fn degenerate_and_structured() {
        let mut rng = Rng(5);
        let mut a = hermitian(6, true, &mut rng);
        for k in 1..6 {
            a.set(0, k, Complex::ZERO);
            a.set(k, 0, Complex::ZERO);
        }
        for k in 2..6 {
            a.set(1, k, Complex::ZERO);
            a.set(k, 1, Complex::ZERO);
        }
        a.set(0, 0, Complex::from(0.25));
        a.set(1, 1, Complex::from(0.25));
        let (w, v) = eigh_real(&a).expect("converged");
        check(&a, eigh_real);
        assert_eq!(w.iter().filter(|e| (**e - 0.25).abs() < 1e-13).count(), 2);
        // the eigenspace of the degenerate value is the span of the
        // first two basis vectors
        for (j, &value) in w.iter().enumerate() {
            let weight = v.get(0, j).abs_sqr() + v.get(1, j).abs_sqr();
            if (value - 0.25).abs() < 1e-13 {
                assert!((weight - 1.0).abs() < 1e-13, "weight {weight}");
            } else {
                assert!(weight < 1e-26, "weight {weight}");
            }
        }

        check(&Matrix::zeros(5), eigh_real);
        let (w, v) = eigh_real(&Matrix::zeros(3)).expect("zero");
        assert_eq!(w, [0.0, 0.0, 0.0]);
        assert_eq!(v, Matrix::identity(3));
        check(&Matrix::identity(4), eigh_real);
        let (w, _) = eigh_real(&Matrix::identity(4)).expect("identity");
        assert_eq!(w, [1.0, 1.0, 1.0, 1.0]);
        let mut one = Matrix::zeros(1);
        one.set(0, 0, Complex::from(-2.5));
        assert_eq!(eigh_real(&one).expect("1x1").0, [-2.5]);
        let mut two = Matrix::zeros(2);
        two.set(0, 0, Complex::from(1.5));
        two.set(1, 1, Complex::from(1.5));
        two.set(0, 1, Complex::from(-0.25));
        two.set(1, 0, Complex::from(-0.25));
        let (w, _) = eigh_real(&two).expect("2x2");
        assert_eq!(w, [1.25, 1.75]);

        let mut isolated = hermitian(7, true, &mut rng);
        for k in 0..7 {
            isolated.set(0, k, Complex::ZERO);
            isolated.set(k, 0, Complex::ZERO);
        }
        check(&isolated, eigh_real);

        // the shift of `1e6` sets the scale of the eigenvalue error
        let mut shifted = hermitian(10, true, &mut rng).scale(Complex::from(1.0e-3));
        for i in 0..10 {
            shifted.set(i, i, shifted.get(i, i) + Complex::from(1.0e6));
        }
        check_with(&shifted, eigh_real, 1.0e-7);

        // the complex solver on a diagonal matrix with tiny blocks
        let mut block = Matrix::zeros(5);
        for (i, &value) in [0.5, 0.5, -1.0, 2.0, 2.0].iter().enumerate() {
            block.set(i, i, Complex::from(value));
        }
        check(&block, eigh_complex);
    }

    /// Degenerate clusters of a complex matrix: the eigenvectors of a
    /// cluster span its exact eigenspace, `|P v - v| <= 1e-13` for the
    /// exact projector `P` of the cluster.
    #[test]
    fn degenerate_clusters() {
        let n = 12;
        let values = [
            -1.0, -1.0, 0.25, 0.25, 0.25, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0,
        ];
        let mut rng = Rng(23);
        let (_, q) = jacobi_complex(&hermitian(n, false, &mut rng)).expect("basis");
        let mut diag = Matrix::zeros(n);
        for (i, &value) in values.iter().enumerate() {
            diag.set(i, i, Complex::from(value));
        }
        let a = q.matmul(&diag).matmul(&q.adjoint());
        check(&a, eigh_complex);
        let (w, v) = eigh_complex(&a).expect("converged");
        for value in [-1.0, 0.25] {
            let exact: Vec<usize> = (0..n).filter(|&i| values[i] == value).collect();
            let found: Vec<usize> = (0..n).filter(|&j| (w[j] - value).abs() < 1e-9).collect();
            assert_eq!(found.len(), exact.len());
            for &j in &found {
                let mut projected = vec![Complex::ZERO; n];
                for &i in &exact {
                    let overlap: Complex = (0..n).map(|r| q.get(r, i).conj() * v.get(r, j)).sum();
                    for (r, slot) in projected.iter_mut().enumerate() {
                        *slot += q.get(r, i) * overlap;
                    }
                }
                for (r, &projected) in projected.iter().enumerate() {
                    let gap = (projected - v.get(r, j)).abs();
                    assert!(gap < 1e-13, "P v = v: {gap:.3e}");
                }
            }
        }
    }

    /// The Wilkinson matrix `W21^-`: the traces of the first two powers
    /// are `110` and `810`.
    #[test]
    fn wilkinson_matrix() {
        let n = 21;
        let mut a = Matrix::zeros(n);
        for i in 0..n {
            let distance = (i as f64 - 10.0).abs();
            a.set(i, i, Complex::from(distance));
            if i + 1 < n {
                a.set(i, i + 1, Complex::ONE);
                a.set(i + 1, i, Complex::ONE);
            }
        }
        check(&a, eigh_real);
        let (w, _) = eigh_real(&a).expect("converged");
        assert_eq!(w.len(), 21);
        let sum: f64 = w.iter().sum();
        let squares: f64 = w.iter().map(|e| e * e).sum();
        assert!((sum - 110.0).abs() < 1e-12, "trace {sum}");
        assert!(
            (squares - 810.0).abs() < 1e-12,
            "trace of the square {squares}"
        );
    }
}
