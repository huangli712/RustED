//
// Project : RustED (风荷)
// File    : src/atomic/harmonics.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the real spherical harmonics of the atomic shells: the order
//           of their orbitals and the change from the complex ones
//

use std::f64::consts::FRAC_1_SQRT_2;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;

/// The entries of a smaller magnitude are the rounding residue of an
/// exact zero.
const RESIDUE: f64 = 1e-12;

/// The magnetic quantum numbers of the orbitals of the shell `l` in the
/// basis of the real spherical harmonics, in the order of EDRIXS:
/// `-1, 1, 0` for the `p` shell, then `0, -1, 1, -2, 2, ...` for the
/// others, the cosine-like orbital of a pair before the sine-like one.
pub(crate) fn real_order(l: usize) -> Vec<isize> {
    if l == 1 {
        return vec![-1, 1, 0];
    }
    let mut order = vec![0];
    for k in 1..=l as isize {
        order.push(-k);
        order.push(k);
    }
    order
}

/// The element of the unitary change from the complex spherical
/// harmonics `Y_l^mu` to the real ones:
/// `Y_{l,m} = sum_mu real_transform(l, m, mu) Y_l^mu`, zero where `mu`
/// does not meet `m`.
pub(super) fn real_transform(l: usize, m: isize, mu: isize) -> Complex {
    if m.abs() > l as isize || mu.abs() > l as isize {
        return Complex::ZERO;
    }
    if m == 0 {
        return if mu == 0 { Complex::ONE } else { Complex::ZERO };
    }
    // `(-1)^m`, the same for `m` and `-m`
    let sign = if m.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    if m < 0 {
        // `(Y_l^m + (-1)^m Y_l^{-m}) / sqrt(2)`
        if mu == m {
            Complex::from(FRAC_1_SQRT_2)
        } else if mu == -m {
            Complex::from(sign * FRAC_1_SQRT_2)
        } else {
            Complex::ZERO
        }
    } else {
        // `i (Y_l^{-m} - (-1)^m Y_l^m) / sqrt(2)`
        if mu == -m {
            Complex::new(0.0, FRAC_1_SQRT_2)
        } else if mu == m {
            Complex::new(0.0, -sign * FRAC_1_SQRT_2)
        } else {
            Complex::ZERO
        }
    }
}

/// The matrix `t` of the real spherical harmonics in the complex ones,
/// `Y_{l,m} = sum_mu t[mu][a] Y_l^mu`: the column `a` is the orbital
/// `real_order(l)[a]`, the row `mu` the harmonic `Y_l^{mu - l}`; an
/// operator `op` of the complex ones is `t^dag op t` in the real ones.
pub(super) fn real_basis_transform(l: usize) -> DenseMat {
    let order = real_order(l);
    let n = order.len();
    let mut t = DenseMat::zeros(n);
    for (a, &m) in order.iter().enumerate() {
        for mu in 0..n {
            t.set(mu, a, real_transform(l, m, mu as isize - l as isize));
        }
    }
    t
}

/// The operator `op` of the complex spherical harmonics in the basis of
/// the real ones.
pub(super) fn to_real(l: usize, op: &DenseMat) -> DenseMat {
    let n = 2 * l + 1;
    let t = real_basis_transform(l);
    let mut real = t.adjoint().matmul(op).matmul(&t);
    for i in 0..n {
        for j in 0..n {
            if real.get(i, j).abs() < RESIDUE {
                real.set(i, j, Complex::ZERO);
            }
        }
    }
    real
}
