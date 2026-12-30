//
// Project : RustED (风荷)
// File    : src/dense/jacobi.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : cyclic Jacobi eigensolvers for real symmetric and complex
//           Hermitian matrices
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;

/// Maximum number of Jacobi sweeps.
const MAX_SWEEPS: usize = 100;

/// Off-diagonal norm of the real symmetric `n * n` matrix `m`.
fn off_real(m: &[f64], n: usize) -> f64 {
    let mut off = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            off += m[i * n + j] * m[i * n + j];
        }
    }
    off.sqrt()
}

/// Off-diagonal norm of the Hermitian matrix `a`.
fn off_complex(a: &DenseMat) -> f64 {
    let mut off = 0.0;
    for i in 0..a.nrows() {
        for j in i + 1..a.ncols() {
            off += a.get(i, j).abs_sqr();
        }
    }
    (2.0 * off).sqrt()
}

/// Eigen-decomposition of the real symmetric matrix `a` (only the real
/// parts are read): the eigenvalues in the order the sweeps leave them
/// and the orthonormal eigenvectors as the columns of the second
/// result; `solve` in `eig` puts both in ascending order.
pub(crate) fn eigh_real(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
    let n = a.nrows();
    let mut m: Vec<f64> = a.as_slice().iter().map(|z| z.re).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let norm = m.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    for _sweep in 0..MAX_SWEEPS {
        if off_real(&m, n) <= 1e-15 * norm {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() <= 1e-18 * norm {
                    continue;
                }
                let (app, aqq) = (m[p * n + p], m[q * n + q]);
                let theta = 0.5 * (2.0 * apq).atan2(aqq - app);
                let (c, s) = (theta.cos(), theta.sin());
                for k in 0..n {
                    let (kp, kq) = (m[k * n + p], m[k * n + q]);
                    m[k * n + p] = c * kp - s * kq;
                    m[k * n + q] = s * kp + c * kq;
                }
                for k in 0..n {
                    let (pk, qk) = (m[p * n + k], m[q * n + k]);
                    m[p * n + k] = c * pk - s * qk;
                    m[q * n + k] = s * pk + c * qk;
                }
                for k in 0..n {
                    let (vp, vq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vp - s * vq;
                    v[k * n + q] = s * vp + c * vq;
                }
            }
        }
    }
    let residual = off_real(&m, n) / norm;
    if residual > 1e-12 {
        return Err(Error::NotConverged {
            iterations: MAX_SWEEPS,
            residual,
        });
    }

    let diagonal: Vec<f64> = (0..n).map(|i| m[i * n + i]).collect();
    Ok((diagonal, DenseMat::from_real(n, n, &v)))
}

/// Eigen-decomposition of the Hermitian matrix `a`: the eigenvalues in
/// the order the sweeps leave them and the unitary matrix of
/// eigenvectors (columns); `solve` in `eig` puts both in ascending order.
pub(crate) fn eigh_complex(a: &DenseMat) -> Result<(Vec<f64>, DenseMat), Error> {
    let n = a.nrows();
    let mut work = a.clone();
    let mut v = DenseMat::identity(n);
    let norm = a.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt();
    if norm == 0.0 {
        return Ok((vec![0.0; n], v));
    }

    for _sweep in 0..MAX_SWEEPS {
        if off_complex(&work) <= 1e-15 * norm {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                rotate(&mut work, &mut v, p, q);
            }
        }
    }
    let residual = off_complex(&work) / norm;
    if residual > 1e-12 {
        return Err(Error::NotConverged {
            iterations: MAX_SWEEPS,
            residual,
        });
    }

    let diagonal: Vec<f64> = (0..n).map(|i| work.get(i, i).re).collect();
    Ok((diagonal, v))
}

/// One unitary Jacobi rotation on the `(p, q)` plane that annihilates
/// `a[p][q]`, accumulated into the eigenvectors `v`.
fn rotate(a: &mut DenseMat, v: &mut DenseMat, p: usize, q: usize) {
    let apq = a.get(p, q);
    let r = apq.abs();
    if r == 0.0 {
        return;
    }
    let app = a.get(p, p).re;
    let aqq = a.get(q, q).re;
    let phase = Complex::from_polar(1.0, apq.arg());
    let tau = (aqq - app) / (2.0 * r);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;
    let emi = phase.conj().scale(s);
    let epi = phase.scale(s);
    for k in 0..a.nrows() {
        let akp = a.get(k, p);
        let akq = a.get(k, q);
        a.set(k, p, akp.scale(c) - emi * akq);
        a.set(k, q, epi * akp + akq.scale(c));
    }
    for k in 0..a.nrows() {
        let apk = a.get(p, k);
        let aqk = a.get(q, k);
        a.set(p, k, apk.scale(c) - epi * aqk);
        a.set(q, k, emi * apk + aqk.scale(c));
    }
    for k in 0..v.nrows() {
        let vkp = v.get(k, p);
        let vkq = v.get(k, q);
        v.set(k, p, vkp.scale(c) - emi * vkq);
        v.set(k, q, epi * vkp + vkq.scale(c));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::testing::hermitian;

    /// Largest entry of `a v - v diag(w)` and of `v^dag v - 1`.
    fn defects(a: &DenseMat, w: &[f64], v: &DenseMat) -> (f64, f64) {
        let n = a.nrows();
        let mut residual = 0.0f64;
        let mut unitary = 0.0f64;
        for (j, wj) in w.iter().enumerate() {
            for i in 0..n {
                let mut av = Complex::ZERO;
                for k in 0..n {
                    av += a.get(i, k) * v.get(k, j);
                }
                residual = residual.max((av - v.get(i, j).scale(*wj)).abs());
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut dot = Complex::ZERO;
                for k in 0..n {
                    dot += v.get(k, i).conj() * v.get(k, j);
                }
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                unitary = unitary.max((dot - want).abs());
            }
        }
        (residual, unitary)
    }

    /// A real symmetric matrix with a degenerate pair: `A v = w v`,
    /// `v^T v = 1` and the degenerate value twice.
    #[test]
    fn a_real_symmetric_matrix_with_a_degenerate_pair_gives_its_eigenvector_and_the_degenerate_value_twice()
     {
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
        let (residual, unitary) = defects(&a, &w, &v);
        assert!(residual < 1e-13, "A v = w v: {residual:.3e}");
        assert!(unitary < 1e-13, "v^T v = 1: {unitary:.3e}");
        let twice = w.iter().filter(|e| (**e - 0.25).abs() < 1e-13).count();
        assert_eq!(twice, 2);
    }

    /// A complex Hermitian matrix with degenerate entries: `A v = w v`
    /// and `v^dag v = 1`.
    #[test]
    fn a_complex_hermitian_matrix_with_degenerate_entries_gives_a_normalized_eigenvector() {
        let mut rng = Xorshift64::new(9);
        let mut a = hermitian(8, false, &mut rng);
        for i in [0, 1, 2] {
            a.set(i, i, Complex::from(-0.5));
        }
        let (w, v) = eigh_complex(&a).expect("converged");
        let (residual, unitary) = defects(&a, &w, &v);
        assert!(residual < 1e-13, "A v = w v: {residual:.3e}");
        assert!(unitary < 1e-13, "v^dag v = 1: {unitary:.3e}");
        let zero = DenseMat::zeros(3);
        assert_eq!(eigh_complex(&zero).expect("zero").0, [0.0, 0.0, 0.0]);
    }
}
