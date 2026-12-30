//
// Project : RustED (风荷)
// File    : src/dense/householder.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Householder tridiagonalization and implicit QL for real
//           symmetric and complex Hermitian matrices
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::{max_abs, max_abs_real};

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, for_chunks_of, map_indices};

use crate::error::Error;

/// Maximum number of QL iterations per eigenvalue under one deflation
/// test.
const MAX_ITERATIONS: usize = 60;

/// Side of the blocks the in-place transpose exchanges.
const TRANSPOSE_BLOCK: usize = 16;

/// Smallest number of elements a loop touches before the threads share
/// its rows: starting them costs about as much as this many elements
/// take on one thread, a timing against the order of the matrix. The
/// tests take a smaller number, so that their matrices reach the shared
/// path.
#[cfg(feature = "parallel")]
const WORK_FROM: usize = if cfg!(test) { 1 << 14 } else { 1 << 19 };

/// Eigen-decomposition of the real symmetric matrix `a` (only the real
/// parts are read): Householder reduction to a tridiagonal matrix,
/// implicit QL with shifts on it and the back transformation; the
/// eigenvalues in the order the iterations leave them and the
/// orthonormal eigenvectors as the columns of the second result,
/// ascending once `solve` in `eig` orders them. With `threads` the rows
/// of the reduction are shared among the threads: the results are those
/// of the single-threaded computation bit for bit.
///
/// # Errors
/// Returns `Error::NotConverged` when the QL iterations do not make
/// the off-diagonal elements of some eigenvalue negligible within
/// `MAX_ITERATIONS` iterations, under the test of the neighbours and
/// again once it is lenient.
pub(crate) fn eigh_real(a: &DenseMat, threads: bool) -> Result<(Vec<f64>, DenseMat), Error> {
    let n = a.nrows();
    let m: Vec<f64> = a.as_slice().iter().map(|z| z.re).collect();
    let (mut d, mut e, mut z) = tridiagonal_real(&m, n, threads);
    // the QL rotates two columns at a time: stored column by column
    // they are contiguous
    transpose(&mut z, n);
    ql(&mut d, &mut e, &mut z)?;
    transpose(&mut z, n);
    let vectors = DenseMat::from_real(n, n, &z);
    Ok((d, vectors))
}

/// Eigen-decomposition of the complex Hermitian matrix `a`: Householder
/// reflections with a fixed phase reduce `a` to a real symmetric
/// tridiagonal matrix, the real QL with shifts runs on it and the back
/// transformation gives the eigenvectors; the eigenvalues in the order
/// the iterations leave them and the unitary eigenvectors as the
/// columns of the second result, ascending once `solve` in `eig`
/// orders them. With `threads` the rows of the reduction and of the back
/// transformation are shared among the threads: the results are those
/// of the single-threaded computation bit for bit.
///
/// # Errors
/// Returns the errors of `eigh_real`.
pub(crate) fn eigh_complex(a: &DenseMat, threads: bool) -> Result<(Vec<f64>, DenseMat), Error> {
    let n = a.nrows();
    let (mut d, mut e, q) = tridiagonal_complex(a, n, threads);
    // the identity, the same stored row by row or column by column
    let mut z = vec![0.0; n * n];
    for i in 0..n {
        z[i * n + i] = 1.0;
    }
    // the QL rotates two columns at a time: stored column by column
    // they are contiguous
    ql(&mut d, &mut e, &mut z)?;
    transpose(&mut z, n);
    let vectors = product(&q, &z, threads);
    Ok((d, vectors))
}

/// Reduce the real symmetric `n * n` matrix `a` (row-major) to a
/// tridiagonal matrix: the diagonal `d`, the off-diagonal `e` (`e[i]`
/// couples `i` and `i + 1`, `e[n - 1]` is zero) and the accumulated
/// orthogonal transformation `q` (row-major) with `a = q t q^T`. With
/// `threads` the rows of every step are shared among the threads.
fn tridiagonal_real(a: &[f64], n: usize, threads: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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
        let p: Vec<f64> = per_row(m, m * m, threads, |i| {
            let row = &t[(k + 1 + i) * n..(k + 2 + i) * n];
            let mut sum = 0.0;
            for j in 0..m {
                sum += row[k + 1 + j] * v[j];
            }
            sum
        });
        let dot: f64 = v.iter().zip(&p).map(|(value, p)| value * p).sum();
        let w: Vec<f64> = (0..m).map(|i| 2.0 * (p[i] - dot * v[i])).collect();
        let (v, w) = (&v, &w);
        rows_mut(&mut t, n, k + 1, m * m, threads, |i, row| {
            for (j, value) in row[k + 1..].iter_mut().enumerate() {
                *value -= v[i] * w[j] + w[i] * v[j];
            }
        });
        // the column and the row of the step
        t[(k + 1) * n + k] = alpha;
        t[k * n + (k + 1)] = alpha;
        for i in k + 2..n {
            t[i * n + k] = 0.0;
            t[k * n + i] = 0.0;
        }
        // `q diag(1, i - 2 v v^T)` on the columns `k + 1..n`
        rows_mut(&mut q, n, 0, m * n, threads, |_, row| {
            let s: f64 = row[k + 1..].iter().zip(v).map(|(q, v)| q * v).sum();
            for (value, v) in row[k + 1..].iter_mut().zip(v) {
                *value -= 2.0 * s * v;
            }
        });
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
/// off-diagonal into a real number. With `threads` the rows of every
/// step are shared among the threads.
fn tridiagonal_complex(a: &DenseMat, n: usize, threads: bool) -> (Vec<f64>, Vec<f64>, DenseMat) {
    let mut t = a.clone();
    let mut q = DenseMat::identity(n);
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
        let p: Vec<Complex> = per_row(m, m * m, threads, |i| {
            let row = &t.as_slice()[(k + 1 + i) * n..(k + 2 + i) * n];
            let mut sum = Complex::ZERO;
            for (j, &vj) in v.iter().enumerate() {
                sum += row[k + 1 + j] * vj;
            }
            sum
        });
        let dot: f64 = v.iter().zip(&p).map(|(&vi, &pi)| (vi.conj() * pi).re).sum();
        let w: Vec<Complex> = v
            .iter()
            .zip(&p)
            .map(|(&vi, &pi)| (pi - vi.scale(dot)).scale(2.0))
            .collect();
        let (v, w) = (&v, &w);
        rows_mut(t.as_slice_mut(), n, k + 1, m * m, threads, |i, row| {
            for (j, (&vj, &wj)) in v.iter().zip(w).enumerate() {
                let (vi, wi) = (v[i], w[i]);
                row[k + 1 + j] = row[k + 1 + j] - vi * wj.conj() - wi * vj.conj();
            }
        });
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
        rows_mut(q.as_slice_mut(), n, 0, m * n, threads, |_, row| {
            let mut s = Complex::ZERO;
            for (i, &vi) in v.iter().enumerate() {
                s += row[k + 1 + i] * vi;
            }
            for (i, &vi) in v.iter().enumerate() {
                row[k + 1 + i] -= s.scale(2.0) * vi.conj();
            }
        });
        for row in q.as_slice_mut().chunks_exact_mut(n) {
            row[k + 1] *= turn.conj();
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
/// multiply `z` (column-major) from the right, so that `z` holds the
/// eigenvectors of `q t q^T` as its columns when it enters as `q`. The
/// two columns a rotation acts on are contiguous: the whole pair
/// streams through the cache once per rotation.
///
/// An off-diagonal is negligible below `EPSILON` times the sum of its
/// two neighbours. A block that this test does not split within
/// `MAX_ITERATIONS` sweeps makes the test lenient for the rest of the
/// matrix: an off-diagonal below `EPSILON` times the largest entry of
/// the matrix is negligible as well, the rounding of the matrix, and the
/// block counts its sweeps anew, `MAX_ITERATIONS` under the lenient
/// test: a block the lenient test does not split at once still needs a
/// sweep, as the density matrix of an exact eigenvector does, a unit
/// entry on a tail of rounding. A graded matrix, whose smallest
/// eigenvalues lie far below that entry, asks for it: the off-diagonals
/// among its small eigenvalues are rounding that never passes the test
/// of the neighbours, and the iterations did not end. What converged
/// before is unchanged to the bit.
fn ql(d: &mut [f64], e: &mut [f64], z: &mut [f64]) -> Result<(), Error> {
    let n = d.len();
    // the largest entry of the matrix, the scale of its rounding
    let largest = d
        .iter()
        .chain(e.iter())
        .fold(0.0f64, |largest, &value| largest.max(value.abs()));
    // whether the rounding of the matrix counts as negligible too
    let mut lenient = false;
    for l in 0..n {
        let mut iterations = 0;
        loop {
            // `l..=m` is the unreduced part: `e[m]` is negligible
            let mut m = l;
            while m + 1 < n {
                let mut scale = d[m].abs() + d[m + 1].abs();
                if lenient {
                    scale = scale.max(largest);
                }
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
                if lenient {
                    let residual = max_abs_real(&e[l..m]);
                    return Err(Error::NotConverged {
                        iterations,
                        residual,
                    });
                }
                // the neighbours alone do not split this block: from here
                // the rounding of the matrix counts, and the block counts
                // its sweeps anew under the lenient test
                lenient = true;
                iterations = 0;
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
                let (column, next) = z[i * n..(i + 2) * n].split_at_mut(n);
                for (a, b) in column.iter_mut().zip(next) {
                    let (zi, zi1) = (*a, *b);
                    *b = s * zi + c * zi1;
                    *a = c * zi - s * zi1;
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

/// `each(i)` over the rows `0..rows`, in order, the rows shared among
/// the threads when `threads` is on and the loop touches at least
/// `WORK_FROM` elements.
#[cfg(feature = "parallel")]
fn per_row<T: Send>(
    rows: usize,
    work: usize,
    threads: bool,
    each: impl Fn(usize) -> T + Send + Sync,
) -> Vec<T> {
    if threads && work >= WORK_FROM {
        map_indices(available_threads(), rows, each)
    } else {
        (0..rows).map(each).collect()
    }
}

/// The same without a pool of threads: the flag has no effect.
#[cfg(not(feature = "parallel"))]
fn per_row<T>(rows: usize, _work: usize, _threads: bool, each: impl Fn(usize) -> T) -> Vec<T> {
    (0..rows).map(each).collect()
}

/// `each(index, row)` over the rows `first..` of the row-major matrix
/// `t`, `width` elements a row, every row its own slice, the rows
/// shared among the threads when `threads` is on and the loop touches
/// at least `WORK_FROM` elements.
///
/// # Panics
/// Panics when `width` is zero.
#[cfg(feature = "parallel")]
fn rows_mut<T: Send>(
    t: &mut [T],
    width: usize,
    first: usize,
    work: usize,
    threads: bool,
    each: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    if threads && work >= WORK_FROM && first < t.len() / width {
        let whole = t.len() / width * width;
        for_chunks_of(
            available_threads(),
            &mut t[first * width..whole],
            width,
            |start, row| {
                each(start / width, row);
            },
        );
    } else {
        t.chunks_exact_mut(width)
            .skip(first)
            .enumerate()
            .for_each(|(i, row)| each(i, row));
    }
}

/// The same without a pool of threads: the flag has no effect.
///
/// # Panics
/// Panics when `width` is zero.
#[cfg(not(feature = "parallel"))]
fn rows_mut<T>(
    t: &mut [T],
    width: usize,
    first: usize,
    _work: usize,
    _threads: bool,
    each: impl Fn(usize, &mut [T]),
) {
    t.chunks_exact_mut(width)
        .skip(first)
        .enumerate()
        .for_each(|(i, row)| each(i, row));
}

/// Transpose the `n * n` matrix `a` in place, by blocks of
/// `TRANSPOSE_BLOCK` rows so that the exchanged elements stay close.
fn transpose(a: &mut [f64], n: usize) {
    for i0 in (0..n).step_by(TRANSPOSE_BLOCK) {
        let i1 = (i0 + TRANSPOSE_BLOCK).min(n);
        for j0 in (i0..n).step_by(TRANSPOSE_BLOCK) {
            let j1 = (j0 + TRANSPOSE_BLOCK).min(n);
            for i in i0..i1 {
                // the diagonal block holds its lower triangle only
                let start = if j0 == i0 { i + 1 } else { j0 };
                for j in start..j1 {
                    a.swap(i * n + j, j * n + i);
                }
            }
        }
    }
}

/// The product of the `n * n` matrix `q` by the real matrix `z`
/// (row-major): the sums of `DenseMat::matmul` in the same order, bit for
/// bit, the rows of the product shared among the threads when `threads`
/// is on.
fn product(q: &DenseMat, z: &[f64], threads: bool) -> DenseMat {
    let n = q.nrows();
    let (q, mut out) = (q.as_slice(), vec![Complex::ZERO; n * n]);
    rows_mut(&mut out, n, 0, n * n * n, threads, |i, row| {
        for k in 0..n {
            let a = q[i * n + k];
            if a == Complex::ZERO {
                continue;
            }
            for (j, value) in row.iter_mut().enumerate() {
                *value += a * Complex::from(z[k * n + j]);
            }
        }
    });
    DenseMat::from_vec(n, n, out)
}

/// Euclidean norm of `x`, without overflow in the squares.
fn norm(x: &[f64]) -> f64 {
    let scale = max_abs_real(x);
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
    let scale = max_abs(x);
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

    use fir::rng::Xorshift64;

    use crate::dense::MatrixExt;

    use crate::dense::jacobi::eigh_complex as jacobi_complex;
    use crate::dense::jacobi::eigh_real as jacobi_real;
    use crate::testing::hermitian;

    /// An eigensolver of this module.
    type Solver = fn(&DenseMat) -> Result<(Vec<f64>, DenseMat), Error>;

    /// An eigensolver of this module on the threads asked for.
    type Threads = fn(&DenseMat, bool) -> Result<(Vec<f64>, DenseMat), Error>;

    /// The single-threaded real solver, the signature of `Solver`.
    fn eigh_real(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
        super::eigh_real(a, false)
    }

    /// The single-threaded complex solver, the signature of `Solver`.
    fn eigh_complex(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
        super::eigh_complex(a, false)
    }

    /// The rows of the reduction and of the back transformation shared
    /// among the threads give the single-threaded results bit for bit,
    /// real and complex, with enough rows for the threads to step in.
    #[test]
    fn threads_do_not_change_a_bit() {
        let order = 150;
        // the first steps of the reduction reach the shared path
        #[cfg(feature = "parallel")]
        assert!(order * (order - 1) >= WORK_FROM);
        let mut rng = Xorshift64::new(77);
        for (real, solve) in [
            (true, super::eigh_real as Threads),
            (false, super::eigh_complex as Threads),
        ] {
            let a = hermitian(order, real, &mut rng);
            let (alone, vectors) = solve(&a, false).expect("one thread");
            let (shared, others) = solve(&a, true).expect("the threads");
            assert_eq!(alone, shared);
            assert_eq!(vectors.as_slice(), others.as_slice());
        }
    }

    /// Frobenius norm of `a`.
    fn frobenius(a: &DenseMat) -> f64 {
        a.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
    }

    /// Largest entry of `a v - v diag(w)` and of `v^dag v - 1`.
    fn defects(a: &DenseMat, w: &[f64], v: &DenseMat) -> (f64, f64) {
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
    /// lie within `tol` of the Jacobi ones once both are sorted (the
    /// ascending order is the work of `eig::solve`),
    /// `|a v - v w| <= 1e-13 |a|` and `|v^dag v - 1| <= 1e-13`.
    fn check_with(a: &DenseMat, solve: Solver, tol: f64) {
        let (w, v) = solve(a).expect("converged");
        let mut mine = w.clone();
        mine.sort_by(f64::total_cmp);
        let mut theirs = if a.as_slice().iter().all(|z| z.im == 0.0) {
            jacobi_real(a)
        } else {
            jacobi_complex(a)
        }
        .expect("jacobi")
        .0;
        theirs.sort_by(f64::total_cmp);
        for (mine, theirs) in mine.iter().zip(&theirs) {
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
    fn check(a: &DenseMat, solve: Solver) {
        check_with(a, solve, 1e-13);
    }

    /// The in-place transpose exchanges `i j` with `j i` and is its
    /// own inverse, partial blocks included.
    #[test]
    fn the_in_place_transpose_is_its_own_inverse() {
        for n in [1usize, 16, 37] {
            let original: Vec<f64> = (0..n * n).map(|k| k as f64).collect();
            let mut a = original.clone();
            transpose(&mut a, n);
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(a[i * n + j], (j * n + i) as f64, "({i}, {j})");
                }
            }
            transpose(&mut a, n);
            assert_eq!(a, original);
        }
    }

    /// Real matrices of several sizes agree with the Jacobi solver.
    #[test]
    fn real_matrices_match_jacobi() {
        let mut rng = Xorshift64::new(17);
        for n in [1, 2, 3, 7, 20, 40] {
            check(&hermitian(n, true, &mut rng), eigh_real);
        }
    }

    /// Complex matrices of several sizes agree with the Jacobi solver,
    /// a real-valued matrix included.
    #[test]
    fn complex_matrices_match_jacobi() {
        let mut rng = Xorshift64::new(19);
        for n in [1, 2, 3, 7, 20, 40] {
            check(&hermitian(n, false, &mut rng), eigh_complex);
        }
        check(&hermitian(9, true, &mut rng), eigh_complex);
    }

    /// The traces of the first four powers equal the power sums of the
    /// eigenvalues, for both solvers.
    #[test]
    fn the_traces_of_the_first_four_powers_equal_the_power_sums_of_the_eigenvalues_for_both_solvers()
     {
        let mut rng = Xorshift64::new(41);
        for (real, solve) in [(true, eigh_real as Solver), (false, eigh_complex as Solver)] {
            let a = hermitian(30, real, &mut rng).scaled(Complex::from(1.0 / 3.0));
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
    fn degenerate_eigenvalues_and_structured_matrices_give_their_eigenvalues() {
        let mut rng = Xorshift64::new(5);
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

        check(&DenseMat::zeros(5), eigh_real);
        let (w, v) = eigh_real(&DenseMat::zeros(3)).expect("zero");
        assert_eq!(w, [0.0, 0.0, 0.0]);
        assert_eq!(v, DenseMat::identity(3));
        check(&DenseMat::identity(4), eigh_real);
        let (w, _) = eigh_real(&DenseMat::identity(4)).expect("identity");
        assert_eq!(w, [1.0, 1.0, 1.0, 1.0]);
        let mut one = DenseMat::zeros(1);
        one.set(0, 0, Complex::from(-2.5));
        assert_eq!(eigh_real(&one).expect("1x1").0, [-2.5]);
        let mut two = DenseMat::zeros(2);
        two.set(0, 0, Complex::from(1.5));
        two.set(1, 1, Complex::from(1.5));
        two.set(0, 1, Complex::from(-0.25));
        two.set(1, 0, Complex::from(-0.25));
        let (mut w, _) = eigh_real(&two).expect("2x2");
        w.sort_by(f64::total_cmp);
        assert_eq!(w, [1.25, 1.75]);

        let mut isolated = hermitian(7, true, &mut rng);
        for k in 0..7 {
            isolated.set(0, k, Complex::ZERO);
            isolated.set(k, 0, Complex::ZERO);
        }
        check(&isolated, eigh_real);

        // the shift of `1e6` sets the scale of the eigenvalue error
        let mut shifted = hermitian(10, true, &mut rng).scaled(Complex::from(1.0e-3));
        for i in 0..10 {
            shifted.set(i, i, shifted.get(i, i) + Complex::from(1.0e6));
        }
        check_with(&shifted, eigh_real, 1.0e-7);

        // the complex solver on a diagonal matrix with tiny blocks
        let mut block = DenseMat::zeros(5);
        for (i, &value) in [0.5, 0.5, -1.0, 2.0, 2.0].iter().enumerate() {
            block.set(i, i, Complex::from(value));
        }
        check(&block, eigh_complex);
    }

    /// Degenerate clusters of a complex matrix: the eigenvectors of a
    /// cluster span its exact eigenspace, `|P v - v| <= 1e-13` for the
    /// exact projector `P` of the cluster.
    #[test]
    fn the_eigenvectors_of_a_degenerate_cluster_of_a_complex_matrix_span_its_eigenspace() {
        let n = 12;
        let values = [
            -1.0, -1.0, 0.25, 0.25, 0.25, 2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0,
        ];
        let mut rng = Xorshift64::new(23);
        let (_, q) = jacobi_complex(&hermitian(n, false, &mut rng)).expect("basis");
        let mut diag = DenseMat::zeros(n);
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
    fn the_wilkinson_matrix_w21_minus_has_the_power_sums_110_and_810() {
        let n = 21;
        let mut a = DenseMat::zeros(n);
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

    /// The density matrix of an exact eigenvector in the eigenbasis of
    /// its block, as `TransientState::from_states` hands to `eigh` its
    /// check of positivity: the unit entry, below it the rounding of the
    /// products of the eigenvectors, 28 real entries below `1.5 eps`,
    /// and the exact zeros beyond (the ground state of a ring of four
    /// metal ions with a core-hole phonon it does not couple to, on 128
    /// of its 324 states). The reduction leaves a block of the
    /// eigenvalues 1 and 0 on a tail of rounding at which the sweeps
    /// under the test of the neighbours turn the matrix over, sign for
    /// sign, without end; the lenient test splits it in one sweep. The
    /// decomposition by the public `eigh`, with the threads of the
    /// reduction: before the block counted its sweeps anew it failed
    /// after 62 of them at the residual `8.7e-16`.
    #[test]
    fn the_density_matrix_of_an_exact_eigenvector_converges() {
        let n = 128;
        let entries: [(usize, f64); 28] = [
            (1, -3.068315222084212e-16),
            (3, -2.3722343533982847e-16),
            (4, -2.466019315718033e-16),
            (5, -2.993288907551205e-16),
            (9, 1.426705456188277e-16),
            (13, -1.0660385971707445e-16),
            (24, -8.791766073850712e-17),
            (25, -1.7400341254182035e-17),
            (26, -2.044216640991167e-16),
            (27, -6.575996792648898e-18),
            (31, 1.2400991592164745e-16),
            (35, -1.899522206194605e-16),
            (42, -3.261280134836399e-16),
            (43, 4.7813315806610776e-17),
            (51, 2.1535967122705512e-16),
            (53, 3.0066001128223813e-17),
            (55, -7.053532751151302e-17),
            (56, -1.2301157434444231e-17),
            (57, -2.06033122238151e-16),
            (61, -1.4026747508749377e-17),
            (69, -2.2205712185198334e-16),
            (70, -3.4413392883807344e-17),
            (85, -2.2724877535296183e-16),
            (93, 9.915409053886411e-17),
            (100, 1.2063523858624182e-17),
            (103, 6.614007752727723e-17),
            (110, -2.9274055518186855e-17),
            (113, 1.1099474711012304e-17),
        ];
        let mut c = vec![0.0f64; n];
        c[0] = 0.9999999999999989;
        for &(k, x) in &entries {
            c[k] = x;
        }
        let mut a = DenseMat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, Complex::from(c[i] * c[j]));
            }
        }
        let (values, vectors) = crate::dense::eigh(&a).expect("the density matrix converges");
        let (residual, unitary) = defects(&a, &values, &vectors);
        assert!(residual <= 1e-14, "the residual {residual:e}");
        assert!(unitary <= 1e-13, "the orthogonality defect {unitary:e}");
        // the eigenvalues: the square of the unit entry, to rounding, and
        // rounding
        let largest = values.iter().copied().fold(0.0f64, f64::max);
        let unit = c[0] * c[0];
        assert!(
            (largest - unit).abs() <= 1e-14,
            "the eigenvalue of the eigenvector {largest:e} against {unit:e}"
        );
        assert!(
            values
                .iter()
                .all(|&x| x.abs() <= 1e-28 || (x - unit).abs() <= 1e-14),
            "the eigenvalues {values:?}"
        );
    }
}
