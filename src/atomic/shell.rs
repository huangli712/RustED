//
// Project : RustED (风荷)
// File    : src/atomic/shell.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbital angular momentum, the spin-orbit coupling and the
//           jj basis of an atomic shell in the real spherical harmonics
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::atomic::angular::{clebsch_gordan, real_transform};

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

/// The matrix `t` of the real spherical harmonics in the complex ones,
/// `Y_{l,m} = sum_mu t[mu][a] Y_l^mu`: the column `a` is the orbital
/// `real_order(l)[a]`, the row `mu` the harmonic `Y_l^{mu - l}`; an
/// operator `op` of the complex ones is `t^dag op t` in the real ones.
pub(super) fn real_basis_transform(l: usize) -> Matrix {
    let order = real_order(l);
    let n = order.len();
    let mut t = Matrix::zeros(n);
    for (a, &m) in order.iter().enumerate() {
        for mu in 0..n {
            t.set(mu, a, real_transform(l, m, mu as isize - l as isize));
        }
    }
    t
}

/// The operator `op` of the complex spherical harmonics in the basis of
/// the real ones.
pub(super) fn to_real(l: usize, op: &Matrix) -> Matrix {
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

/// The orbital angular momentum operators `L_z`, `L_+` and `L_-` of the
/// shell `l`, in the basis of the real spherical harmonics, in the order
/// `real_order` gives: the `p` shell is `(x, y, z)`, the `d` shell
/// `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`.
pub fn angular_momentum(l: usize) -> (Matrix, Matrix, Matrix) {
    let n = 2 * l + 1;
    let mut lz = Matrix::zeros(n);
    let mut ladd = Matrix::zeros(n);
    // the complex spherical harmonics, `mu` from `-l` to `l`
    for mu in 0..n {
        let m = mu as isize - l as isize;
        lz.set(mu, mu, Complex::from(m as f64));
        if m < l as isize {
            let norm = (l * l + l) as isize - m * (m + 1);
            ladd.set(mu + 1, mu, Complex::from((norm as f64).sqrt()));
        }
    }
    (
        to_real(l, &lz),
        to_real(l, &ladd),
        to_real(l, &ladd.adjoint()),
    )
}

/// The spin-orbit coupling `zeta [L_z S_z + (L_+ S_- + L_- S_+) / 2]` of
/// the shell `l`, in the spin orbitals `2 a + s`: the orbital `a` in the
/// order `real_order` gives, the spin `s` (0 up, 1 down).
pub fn spin_orbit(l: usize, zeta: f64) -> Matrix {
    let (lz, ladd, lminus) = angular_momentum(l);
    let n = lz.nrows();
    let mut h = Matrix::zeros(2 * n);
    for a in 0..n {
        for b in 0..n {
            // `S_z` is `+1 / 2` up and `-1 / 2` down, `S_+ |down> = |up>`
            h.set(2 * a, 2 * b, lz.get(a, b).scale(0.5 * zeta));
            h.set(2 * a + 1, 2 * b + 1, lz.get(a, b).scale(-0.5 * zeta));
            h.set(2 * a, 2 * b + 1, lminus.get(a, b).scale(0.5 * zeta));
            h.set(2 * a + 1, 2 * b, ladd.get(a, b).scale(0.5 * zeta));
        }
    }
    h
}

/// The basis of the eigenstates `|j m>` of `l . S` of one electron of
/// the orbital angular momentum `l` and the spin `s2 / 2`: the columns
/// are the states, `j` from `|l - s|` to `l + s` and `m` from `j` down
/// to `- j` within a `j`; the rows are the spin orbitals, the orbital
/// `a` in the order `real_order` and the spin `s` of the projection
/// `s2 / 2 - s` in `2 a + s`, those of `spin_orbit` for `s2 = 1`. A
/// state is `sum T[row][column] |spin orbital>`, and `T^dag H T`
/// carries an operator `H` of the spin orbitals to the `jj` basis. The
/// coefficients are those of `clebsch_gordan` in the complex harmonics,
/// the orbital rows changed to the real ones.
///
/// # Errors
/// Never: a coefficient that a selection rule forbids is zero.
pub fn jj_basis(l: usize, s2: usize) -> Result<Matrix, Error> {
    let n = 2 * l + 1;
    let spin = s2 + 1;
    // the columns: `j` ascending, `m` descending within a `j`
    let mut columns = Vec::new();
    let mut big = (2 * l).abs_diff(s2);
    while big <= 2 * l + s2 {
        let mut m = big as isize;
        while m >= -(big as isize) {
            columns.push((big as i64, m as i64));
            m -= 2;
        }
        big += 2;
    }
    let mut cg = Matrix::zeros(n * spin);
    for (c, &(big, m)) in columns.iter().enumerate() {
        for mu in 0..n {
            for s in 0..spin {
                // `<l m_l, s m_s | j m>`, the projections twice `mu - l`
                // and `s2 - 2 s`
                let coefficient = clebsch_gordan(
                    2 * l as i64,
                    2 * mu as i64 - 2 * l as i64,
                    s2 as i64,
                    s2 as i64 - 2 * s as i64,
                    big,
                    m,
                )?;
                cg.set(spin * mu + s, c, Complex::from(coefficient));
            }
        }
    }
    // the orbital rows to the real harmonics: `(t^dag (x) 1) cg`
    let t = real_basis_transform(l);
    let mut jj = Matrix::zeros(n * spin);
    for c in 0..cg.ncols() {
        for a in 0..n {
            for s in 0..spin {
                let mut value = Complex::ZERO;
                for mu in 0..n {
                    value += t.get(mu, a).conj() * cg.get(spin * mu + s, c);
                }
                jj.set(spin * a + s, c, value);
            }
        }
    }
    Ok(jj)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dense::eigh;

    /// The largest `|a_ij - b_ij|`.
    fn deviation(a: &Matrix, b: &Matrix) -> f64 {
        let mut largest: f64 = 0.0;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                largest = largest.max((a.get(i, j) - b.get(i, j)).abs());
            }
        }
        largest
    }

    /// `a - b`.
    fn difference(a: &Matrix, b: &Matrix) -> Matrix {
        let mut d = a.clone();
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                d.add_to(i, j, b.get(i, j).scale(-1.0));
            }
        }
        d
    }

    /// The eigenvalues of the Hermitian matrix `h`, in ascending order.
    fn eigenvalues(h: &Matrix) -> Vec<f64> {
        eigh(h).expect("eigh").0
    }

    /// Every `a` is `b` within `1e-12`, absolute and relative.
    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| (x - y).abs() <= 1e-12 * (1.0 + y.abs()))
    }

    /// The angular momentum operators of the shells `s` to `g` obey the
    /// commutation relations of the angular momentum and `L^2` is
    /// `l (l + 1)`: `L_-` is the adjoint of `L_+` and `L_z` is
    /// Hermitian.
    #[test]
    fn the_angular_momentum_obey_the_commutation_relations() {
        for l in 0..5 {
            let (lz, ladd, lminus) = angular_momentum(l);
            let n = 2 * l + 1;
            assert!(deviation(&lz, &lz.adjoint()) <= 1e-12);
            assert!(deviation(&lminus, &ladd.adjoint()) <= 1e-12);
            // `[L_z, L_+] = L_+` and `[L_z, L_-] = -L_-`
            let plus = difference(&lz.matmul(&ladd), &ladd.matmul(&lz));
            let minus = difference(&lz.matmul(&lminus), &lminus.matmul(&lz));
            assert!(deviation(&plus, &ladd) <= 1e-12, "l = {l}");
            assert!(
                deviation(&minus, &lminus.scale(Complex::from(-1.0))) <= 1e-12,
                "l = {l}"
            );
            // `L_z^2 + (L_+ L_- + L_- L_+) / 2 = l (l + 1)`
            let mut squared = lz.matmul(&lz);
            let up_down = ladd.matmul(&lminus);
            let down_up = lminus.matmul(&ladd);
            for i in 0..n {
                for j in 0..n {
                    let mixed = (up_down.get(i, j) + down_up.get(i, j)).scale(0.5);
                    squared.add_to(i, j, mixed);
                }
            }
            let mut expected = Matrix::zeros(n);
            for a in 0..n {
                expected.set(a, a, Complex::from((l * l + l) as f64));
            }
            assert!(deviation(&squared, &expected) <= 1e-12, "l = {l}");
        }
    }

    /// The spin-orbit coupling splits the shell `l` into the levels
    /// `j = l - 1 / 2` and `j = l + 1 / 2`.
    #[test]
    fn the_spin_orbit_coupling_splits_the_shell_into_the_j_levels() {
        for l in 0..4 {
            let zeta = 0.37;
            let values = eigenvalues(&spin_orbit(l, zeta));
            let mut expected = vec![-(l as f64 + 1.0) * zeta / 2.0; 2 * l];
            expected.extend(vec![l as f64 * zeta / 2.0; 2 * l + 2]);
            assert!(close(&values, &expected), "l = {l}: {values:?}");
        }
    }

    /// The `jj` basis is the basis of the eigenstates of `l . S`: for
    /// the `f` shell and the spin 1/2 a `14 x 14` unitary matrix, and
    /// `T^dag spin_orbit T` the diagonal of `l / 2` for the eight states
    /// of `j = 7 / 2` and `-(l + 1) / 2` for the six of `j = 5 / 2`,
    /// within `1e-14`; unitary for other shells and spins.
    #[test]
    fn the_jj_basis_diagonalizes_the_spin_orbit_coupling() {
        for (l, s2) in [(0usize, 1usize), (1, 1), (2, 1), (3, 1), (2, 3), (4, 1)] {
            let t = jj_basis(l, s2).expect("the basis");
            let n = 2 * l + 1;
            assert_eq!(t.nrows(), n * (s2 + 1));
            assert_eq!(t.ncols(), n * (s2 + 1));
            let mut unit = t.adjoint().matmul(&t);
            for i in 0..unit.nrows() {
                unit.add_to(i, i, Complex::from(-1.0));
            }
            assert!(
                deviation(&unit, &Matrix::zeros(unit.nrows())) <= 1e-14,
                "l = {l}"
            );
        }
        let t = jj_basis(3, 1).expect("the basis");
        let h = t.adjoint().matmul(&spin_orbit(3, 1.0)).matmul(&t);
        let mut diagonal = h.clone();
        let mut off = 0.0_f64;
        for i in 0..14 {
            diagonal.set(i, i, Complex::ZERO);
            // `j` ascending: `5 / 2` first, six states, then `7 / 2`
            let expected = if i < 6 { -2.0 } else { 1.5 };
            assert!(
                (h.get(i, i).re - expected).abs() <= 1e-14,
                "{i}: {}",
                h.get(i, i)
            );
            assert!(h.get(i, i).im.abs() <= 1e-14);
        }
        for i in 0..14 {
            for j in 0..14 {
                if i != j {
                    off = off.max(h.get(i, j).abs());
                }
            }
        }
        assert!(off <= 1e-14, "off the diagonal: {off}");
        assert!(deviation(&diagonal, &Matrix::zeros(14)) <= 1e-14);
    }
}
