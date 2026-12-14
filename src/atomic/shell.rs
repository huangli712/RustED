//
// Project : RustED (风荷)
// File    : src/atomic/shell.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbital angular momentum, the spin-orbit coupling and the
//           crystal fields of an atomic shell in the real spherical
//           harmonics
//

use fir::complex::Complex;

use crate::dense::Matrix;
use crate::error::Error;

use crate::atomic::angular::{clebsch_gordan, real_transform, wigner_3j};

/// The entries of a smaller magnitude are the rounding residue of an
/// exact zero.
const RESIDUE: f64 = 1e-12;

/// A crystal field of a `d` shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrystalField {
    /// The cubic field of `10Dq`: `e_g` is `10Dq` above `t_2g` for
    /// `10Dq > 0`.
    Cubic {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,
    },

    /// The tetragonal field `D4h` of `10Dq`, `Ds` and `Dt`.
    Tetragonal {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,

        /// The tetragonal `Ds`.
        ds: f64,

        /// The tetragonal `Dt`.
        dt: f64,
    },

    /// The trigonal field of `Dq`, `Dsigma` and `Dtau`, the threefold
    /// axis along the `[111]` direction of the cubic axes.
    Trigonal {
        /// The cubic splitting is `10Dq`.
        dq: f64,

        /// The trigonal `Dsigma`.
        dsigma: f64,

        /// The trigonal `Dtau`.
        dtau: f64,
    },

    /// The square planar field, the tetragonal field of `10Dq` and `Ds`
    /// with the two axial ligands removed.
    SquarePlanar {
        /// The cubic splitting `10Dq`.
        ten_dq: f64,

        /// The tetragonal `Ds`.
        ds: f64,
    },
}

/// A crystal field in the form of Wybourne, `sum_{k q} B^k_q C^k_q`
/// with `C^k_q = sqrt(4 pi / (2 k + 1)) Y_kq`, over the shell `l`: a
/// real field gives the terms of `q >= 0` alone, a term of `q > 0`
/// standing with its partner `B^k_{-q} = (-1)^q conj(B^k_q)`.
#[derive(Clone, Debug, PartialEq)]
pub struct Wybourne {
    /// The shell `l`: an `s`, a `p`, a `d` or an `f` shell.
    pub l: usize,

    /// The terms `(k, q, Re B^k_q, Im B^k_q)` of `q >= 0`.
    pub terms: Vec<(usize, isize, f64, f64)>,
}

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
fn real_basis_transform(l: usize) -> Matrix {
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
fn to_real(l: usize, op: &Matrix) -> Matrix {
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

/// The trigonal field of `Dq`, `Dsigma` and `Dtau` of a `d` shell, see
/// `crystal_field`.
fn trigonal(dq: f64, dsigma: f64, dtau: f64) -> Matrix {
    let mixing = 3.0 * dsigma - 5.0 * dtau;
    let eg = Complex::from(6.0 * dq + 7.0 * dtau / 3.0);
    let t2g = Complex::from(-4.0 * dq - 14.0 * dtau / 9.0);
    let split = Complex::from(-dsigma - 20.0 * dtau / 9.0);
    let mut h = Matrix::zeros(5);
    for a in [0, 3] {
        h.set(a, a, eg);
    }
    for a in [1, 2, 4] {
        h.set(a, a, t2g);
    }
    for (a, b) in [(1, 2), (1, 4), (2, 4)] {
        h.set(a, b, split);
        h.set(b, a, split);
    }
    // `3z^2 - r^2` with `zx`, `zy`, `xy`: `sqrt(2) / 3` of the mixing
    for (b, value) in [(1, -1.0), (2, -1.0), (4, 2.0)] {
        let z = Complex::from(value * mixing / (3.0 * 3.0_f64.sqrt()));
        h.set(0, b, z);
        h.set(b, 0, z);
    }
    // `x^2 - y^2` with `zx` and `zy`
    for (b, value) in [(1, -1.0), (2, 1.0)] {
        let z = Complex::from(value * mixing / 3.0);
        h.set(3, b, z);
        h.set(b, 3, z);
    }
    h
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

/// The crystal field `kind` of a `d` shell, in the basis of the real
/// spherical harmonics `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`, without the
/// spin.
///
/// The cubic field puts `e_g` at `0.6 10Dq` and `t_2g` at `-0.4 10Dq`.
/// The tetragonal field adds `- 2 Ds - 6 Dt` to `3z^2 - r^2`,
/// `- Ds + 4 Dt` to `zx` and `zy`, `2 Ds - Dt` to `x^2 - y^2` and `xy`:
/// the `d1` and `d3` of EDRIXS are `E(xy) - E(zx) = 3 Ds - 5 Dt` and
/// `E(x^2 - y^2) - E(3z^2 - r^2) = 4 Ds + 5 Dt`. The square planar field
/// is the tetragonal one at `Dt = 2 10Dq / 35`.
///
/// The trigonal field is the one of Sugano, Tanabe and Kamimura with the
/// threefold axis along `[111]`: `t_2g` at `- 14 Dtau / 9` on the
/// diagonal and `- Dsigma - 20 Dtau / 9` between its orbitals, `e_g` at
/// `7 Dtau / 3`, and `3 Dsigma - 5 Dtau` times `sqrt(2) / 3` between the
/// `e` orbitals that descend from `t_2g` and from `e_g`. Its levels are
/// the singlet `- 4 Dq - 2 Dsigma - 6 Dtau` and two doublets.
///
/// # Errors
/// Returns `Error::InvalidInput` for a parameter that is not finite.
pub fn crystal_field(kind: CrystalField) -> Result<Matrix, Error> {
    // the cubic, tetragonal and square planar fields as `(10Dq, Ds, Dt)`
    let (ten_dq, ds, dt) = match kind {
        CrystalField::Cubic { ten_dq } => (ten_dq, 0.0, 0.0),
        CrystalField::Tetragonal { ten_dq, ds, dt } => (ten_dq, ds, dt),
        CrystalField::SquarePlanar { ten_dq, ds } => (ten_dq, ds, 2.0 * ten_dq / 35.0),
        CrystalField::Trigonal { dq, dsigma, dtau } => {
            for (name, value) in [("Dq", dq), ("Dsigma", dsigma), ("Dtau", dtau)] {
                if !value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "crystal_field: {name} is not finite"
                    )));
                }
            }
            return Ok(trigonal(dq, dsigma, dtau));
        }
    };
    for (name, value) in [("10Dq", ten_dq), ("Ds", ds), ("Dt", dt)] {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "crystal_field: {name} is not finite"
            )));
        }
    }
    let mut h = Matrix::zeros(5);
    // `3z^2 - r^2` and `x^2 - y^2`
    for (a, energy) in [
        (0, 0.6 * ten_dq - 2.0 * ds - 6.0 * dt),
        (3, 0.6 * ten_dq + 2.0 * ds - dt),
        (4, -0.4 * ten_dq + 2.0 * ds - dt),
    ] {
        h.set(a, a, Complex::from(energy));
    }
    // `zx` and `zy`
    for a in [1, 2] {
        h.set(a, a, Complex::from(-0.4 * ten_dq - ds + 4.0 * dt));
    }
    Ok(h)
}

/// The crystal field `w` in the form of Wybourne of an `s`, a `p`, a
/// `d` or an `f` shell, in the basis of the real spherical harmonics of
/// `real_order`, without the spin. In the complex harmonics
/// `(V)_{m' m} = (2 l + 1) sum_{k q} B^k_q (-1)^{m'} (l 0 k 0 | l 0)
/// (l -m' k q | l m)`, the integral of the three spherical harmonics,
/// then `to_real`. The field is Hermitian, real and of zero trace, its
/// terms of `k >= 2` having no scalar part.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shell beyond `f`, a `k` that is
/// not a positive even number at most `2 l`, a `q` outside `0 ..= k`, a
/// `B^k_q` that is not finite, a `B^k_0` with an imaginary part, and
/// for a matrix that is not Hermitian, real or of zero trace within
/// `1e-14`, with the deviations.
pub fn crystal_field_wybourne(w: &Wybourne) -> Result<Matrix, Error> {
    let l = w.l;
    let refuse = |what: String| Error::InvalidInput(format!("crystal_field_wybourne: {what}"));
    if l > 3 {
        return Err(refuse(format!(
            "the shell is at most an `f` shell, got l = {l}"
        )));
    }
    let n = 2 * l + 1;
    let mut complex = Matrix::zeros(n);
    for &(k, q, re, im) in &w.terms {
        if k == 0 || k % 2 != 0 || k > 2 * l {
            return Err(refuse(format!(
                "k is a positive even number at most {}, got {k}",
                2 * l
            )));
        }
        if q < 0 || q as usize > k {
            return Err(refuse(format!("q lies in 0 ..= {k}, got {q}")));
        }
        if !re.is_finite() || !im.is_finite() {
            return Err(refuse(format!("B^{k}_{q} is not finite")));
        }
        if q == 0 && im != 0.0 {
            return Err(refuse(format!(
                "B^{k}_0 is real, got an imaginary part of {im}"
            )));
        }
        // the term and, for `q > 0`, its partner of the opposite `q`,
        // `(-1)^q` and conjugated: `B^k_{-q} = (-1)^q conj(B^k_q)`
        let mut partners = vec![(q, Complex::new(re, im))];
        if q > 0 {
            let sign = if q % 2 == 0 { 1.0 } else { -1.0 };
            partners.push((-q, Complex::new(re * sign, -im * sign)));
        }
        let triangle = wigner_3j(2 * l as i64, 0, 2 * k as i64, 0, 2 * l as i64, 0);
        for &(qq, b) in &partners {
            for m in -(l as i64)..=l as i64 {
                for other in -(l as i64)..=l as i64 {
                    let three = wigner_3j(
                        2 * l as i64,
                        -2 * other,
                        2 * k as i64,
                        2 * qq as i64,
                        2 * l as i64,
                        2 * m,
                    );
                    // `(-1)^{m'}`
                    let factor = if other % 2 == 0 { 1.0 } else { -1.0 };
                    let value = b.scale((2 * l + 1) as f64 * triangle * three * factor);
                    complex.add_to((other + l as i64) as usize, (m + l as i64) as usize, value);
                }
            }
        }
    }
    let real = to_real(l, &complex);
    let (mut hermitian, mut imaginary, mut trace) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        for j in 0..n {
            hermitian = hermitian.max((real.get(i, j) - real.get(j, i).conj()).abs());
            imaginary = imaginary.max(real.get(i, j).im.abs());
        }
        trace += real.get(i, i).re;
    }
    if hermitian > 1e-14 || imaginary > 1e-14 || trace.abs() > 1e-14 {
        return Err(refuse(format!(
            "the field leaves the symmetry by {hermitian}, reality by {imaginary} \
             and the trace by {trace}"
        )));
    }
    Ok(real)
}

/// The cubic field of an `f` shell in the form of Wybourne, of the
/// quartic part `b4 = B^4_0` and the sextic one `b6 = B^6_0`:
/// `B^4_4 = sqrt(5 / 14) B^4_0` and `B^6_4 = - sqrt(7 / 2) B^6_0`, the
/// ratios of the cube; its levels are a triplet, a singlet and a
/// triplet, the trace zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for a parameter that is not finite.
pub fn cubic_f_wybourne(b4: f64, b6: f64) -> Result<Wybourne, Error> {
    for (name, value) in [("B^4_0", b4), ("B^6_0", b6)] {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "cubic_f_wybourne: {name} is not finite"
            )));
        }
    }
    Ok(Wybourne {
        l: 3,
        terms: vec![
            (4, 0, b4, 0.0),
            (4, 4, (5.0_f64 / 14.0).sqrt() * b4, 0.0),
            (6, 0, b6, 0.0),
            (6, 4, -(7.0_f64 / 2.0).sqrt() * b6, 0.0),
        ],
    })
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

    /// The orbital matrix `h` in the spin orbitals `2 a + s`, the same
    /// for the spin up and down.
    fn with_spin(h: &Matrix) -> Matrix {
        let n = h.nrows();
        let mut full = Matrix::zeros(2 * n);
        for a in 0..n {
            for b in 0..n {
                full.set(2 * a, 2 * b, h.get(a, b));
                full.set(2 * a + 1, 2 * b + 1, h.get(a, b));
            }
        }
        full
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

    /// The cubic field puts `e_g` `10Dq` above `t_2g`.
    #[test]
    fn the_cubic_field_separates_eg_from_t2g() {
        let h = crystal_field(CrystalField::Cubic { ten_dq: 2.5 }).expect("cubic");
        let diagonal = (0..5).map(|a| h.get(a, a).re).collect::<Vec<_>>();
        assert_eq!(diagonal, [1.5, -1.0, -1.0, 1.5, -1.0]);
        assert!(close(&eigenvalues(&h), &[-1.0, -1.0, -1.0, 1.5, 1.5]));
    }

    /// The tetragonal and trigonal fields without their own parameters
    /// are the cubic one, the square planar field is the tetragonal one
    /// at `Dt = 2 10Dq / 35`, and the `d1` and `d3` of EDRIXS are
    /// `3 Ds - 5 Dt` and `4 Ds + 5 Dt`.
    #[test]
    fn the_lower_symmetry_fields_reduce_to_the_cubic_one() {
        let cubic = crystal_field(CrystalField::Cubic { ten_dq: 2.5 }).expect("cubic");
        let tetragonal = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.5,
            ds: 0.0,
            dt: 0.0,
        })
        .expect("tetragonal");
        let trigonal = crystal_field(CrystalField::Trigonal {
            dq: 0.25,
            dsigma: 0.0,
            dtau: 0.0,
        })
        .expect("trigonal");
        assert!(deviation(&tetragonal, &cubic) <= 1e-12);
        assert!(deviation(&trigonal, &cubic) <= 1e-12);
        // the square planar field is the tetragonal one at `Dt = 2 10Dq / 35`
        let square = crystal_field(CrystalField::SquarePlanar {
            ten_dq: 2.5,
            ds: 0.3,
        })
        .expect("square planar");
        let reference = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.5,
            ds: 0.3,
            dt: 2.0 * 2.5 / 35.0,
        })
        .expect("tetragonal");
        assert!(deviation(&square, &reference) <= 1e-12);
        // `d1 = 3 Ds - 5 Dt` and `d3 = 4 Ds + 5 Dt`
        let (d1, d3) = (0.7, -0.4);
        let h = crystal_field(CrystalField::Tetragonal {
            ten_dq: 2.0,
            ds: (d1 + d3) / 7.0,
            dt: (3.0 * d3 - 4.0 * d1) / 35.0,
        })
        .expect("tetragonal");
        assert!((h.get(4, 4).re - h.get(1, 1).re - d1).abs() <= 1e-12);
        assert!((h.get(3, 3).re - h.get(0, 0).re - d3).abs() <= 1e-12);
    }

    /// The trigonal field has the singlet `- 4 Dq - 2 Dsigma - 6 Dtau`
    /// and the two doublets of the literature, without a trace.
    #[test]
    fn the_trigonal_field_has_the_levels_of_the_literature() {
        let (dq, dsigma, dtau) = (0.2, 0.03, -0.05);
        let h = crystal_field(CrystalField::Trigonal { dq, dsigma, dtau }).expect("trigonal");
        let singlet = -4.0 * dq - 2.0 * dsigma - 6.0 * dtau;
        let eg = 6.0 * dq + 7.0 * dtau / 3.0;
        let t2g = -4.0 * dq + dsigma + 2.0 * dtau / 3.0;
        let mixing = 2.0_f64.sqrt() / 3.0 * (3.0 * dsigma - 5.0 * dtau);
        let half = 0.5 * ((eg - t2g).powi(2) + 4.0 * mixing * mixing).sqrt();
        let mut expected = vec![singlet];
        expected.extend(vec![(eg + t2g) / 2.0 + half; 2]);
        expected.extend(vec![(eg + t2g) / 2.0 - half; 2]);
        expected.sort_by(f64::total_cmp);
        assert!(close(&eigenvalues(&h), &expected));
        let trace: f64 = (0..5).map(|a| h.get(a, a).re).sum();
        assert!(trace.abs() <= 1e-12);
    }

    /// The `t_2g` block of the trigonal field at `Dq = Dtau = 0` is the
    /// single-parameter matrix of EDRIXS: `Dsigma` between the orbitals
    /// and nothing on the diagonal.
    #[test]
    fn the_trigonal_t2g_block_is_the_single_parameter_matrix() {
        let delta = 0.25;
        let h = crystal_field(CrystalField::Trigonal {
            dq: 0.0,
            dsigma: -delta,
            dtau: 0.0,
        })
        .expect("trigonal");
        for a in [1, 2, 4] {
            assert!(h.get(a, a).abs() <= 1e-12);
            for b in [1, 2, 4] {
                if a != b {
                    assert!((h.get(a, b).re - delta).abs() <= 1e-12);
                }
            }
        }
    }

    /// The `d^1` ion in a cubic field with the spin-orbit coupling: the
    /// levels are the doublet `- 4 Dq + zeta` and the two quartets
    /// `(a + t) / 2 - zeta / 4 +- sqrt((a - t + zeta / 2)^2 + 6 zeta^2) / 2`
    /// with `a = 6 Dq` and `t = - 4 Dq`.
    #[test]
    fn the_d1_ion_in_a_cubic_field_with_the_spin_orbit_coupling() {
        for (ten_dq, zeta) in [
            (2.5, 0.0),
            (2.5, 0.37),
            (2.5, -0.37),
            (0.0, 0.5),
            (1.0, 3.0),
        ] {
            let field = crystal_field(CrystalField::Cubic { ten_dq }).expect("cubic");
            let mut h = spin_orbit(2, zeta);
            let full = with_spin(&field);
            for i in 0..10 {
                for j in 0..10 {
                    h.add_to(i, j, full.get(i, j));
                }
            }
            let (a, t) = (0.6 * ten_dq, -0.4 * ten_dq);
            let doublet = t + zeta;
            let half = 0.5 * ((a - t + zeta / 2.0).powi(2) + 6.0 * zeta * zeta).sqrt();
            let mut expected = vec![doublet; 2];
            expected.extend(vec![(a + t) / 2.0 - zeta / 4.0 + half; 4]);
            expected.extend(vec![(a + t) / 2.0 - zeta / 4.0 - half; 4]);
            expected.sort_by(f64::total_cmp);
            assert!(
                close(&eigenvalues(&h), &expected),
                "10Dq = {ten_dq}, zeta = {zeta}"
            );
        }
    }

    /// A parameter that is not finite is refused.
    #[test]
    fn a_parameter_that_is_not_finite_is_refused() {
        let kinds = [
            CrystalField::Cubic { ten_dq: f64::NAN },
            CrystalField::Tetragonal {
                ten_dq: 1.0,
                ds: f64::INFINITY,
                dt: 0.0,
            },
            CrystalField::Trigonal {
                dq: 0.0,
                dsigma: f64::NAN,
                dtau: 0.0,
            },
            CrystalField::SquarePlanar {
                ten_dq: f64::NEG_INFINITY,
                ds: 0.0,
            },
        ];
        for kind in kinds {
            assert!(matches!(crystal_field(kind), Err(Error::InvalidInput(_))));
        }
    }

    /// The reference of `ref_cf.py`.
    const REFERENCE: &str = include_str!("../../tests/fixtures/cf_f.json");

    /// The reference of the crystal field in the form of Wybourne.
    fn reference() -> serde_json::Value {
        serde_json::from_str(REFERENCE).expect("the reference parses")
    }

    /// The matrix of the `value`, the lists of its entries `[Re, Im]`.
    fn dense(value: &serde_json::Value) -> Matrix {
        let rows = value.as_array().expect("rows");
        let mut found = Matrix::zeros(rows.len());
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_array().expect("a row");
            assert_eq!(row.len(), rows.len());
            for (j, entry) in row.iter().enumerate() {
                let pair = entry.as_array().expect("an entry");
                found.set(
                    i,
                    j,
                    Complex::new(
                        pair[0].as_f64().expect("the real part"),
                        pair[1].as_f64().expect("the imaginary part"),
                    ),
                );
            }
        }
        found
    }

    /// The list of the `value`.
    fn list(value: &serde_json::Value) -> Vec<f64> {
        value
            .as_array()
            .expect("a list")
            .iter()
            .map(|x| x.as_f64().expect("a number"))
            .collect()
    }

    /// The terms `(k, q, Re, Im)` of the `value` of the reference.
    fn terms(value: &serde_json::Value) -> Vec<(usize, isize, f64, f64)> {
        value
            .as_array()
            .expect("terms")
            .iter()
            .map(|term| {
                let term = list(term);
                (term[0] as usize, term[1] as isize, term[2], term[3])
            })
            .collect()
    }

    /// The largest `|a_ij - b_ij| - atol - rtol |b_ij|`: at most zero
    /// when `a` is `b` within the tolerances.
    fn miss(a: &Matrix, b: &Matrix, atol: f64, rtol: f64) -> f64 {
        let mut largest = f64::NEG_INFINITY;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                largest = largest
                    .max((a.get(i, j) - b.get(i, j)).abs() - atol - rtol * b.get(i, j).abs());
            }
        }
        largest
    }

    /// The mean of the diagonal of the square `h`.
    fn mean(h: &Matrix) -> f64 {
        (0..h.nrows()).map(|i| h.get(i, i).re).sum::<f64>() / h.nrows() as f64
    }

    /// `h` less its mean on the diagonal.
    fn centered(h: &Matrix) -> Matrix {
        let mut found = h.clone();
        for i in 0..h.nrows() {
            found.add_to(i, i, Complex::from(-mean(h)));
        }
        found
    }

    /// The numbers of the eigenvalues of one value, the levels of close
    /// eigenvalues counted together, in ascending order.
    fn degeneracies(levels: &[f64]) -> Vec<usize> {
        let mut groups: Vec<(f64, usize)> = Vec::new();
        for &level in levels {
            match groups.last_mut() {
                Some(last) if (level - last.0).abs() <= 1e-10 => last.1 += 1,
                _ => groups.push((level, 1)),
            }
        }
        groups.into_iter().map(|(_, count)| count).collect()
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

    /// The field in the form of Wybourne is the numerical integral over
    /// the sphere of the reference, for ten fields of the `f` shell of
    /// complex `B^k_q`: in the real harmonics and, by
    /// `real_basis_transform`, back in the complex ones, within the
    /// tolerances of the reference.
    #[test]
    fn the_wybourne_field_is_the_numerical_integral() {
        let reference = reference();
        let (atol, rtol) = (
            reference["atol"].as_f64().expect("atol"),
            reference["rtol"].as_f64().expect("rtol"),
        );
        let change = real_basis_transform(3);
        let mut worst = f64::NEG_INFINITY;
        let mut count = 0;
        for case in reference["cases"].as_array().expect("the cases") {
            let w = Wybourne {
                l: 3,
                terms: terms(&case["terms"]),
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let back = change.matmul(&found).matmul(&change.adjoint());
            for (a, b) in [(&found, &case["real"]), (&back, &case["complex"])] {
                let value = miss(a, &dense(b), atol, rtol);
                worst = worst.max(value);
                assert!(value <= 0.0, "the case {count}: {value}");
            }
            count += 1;
        }
        assert_eq!(count, 10);
    }

    /// The cubic fields split the shell as the cube does: for a `d`
    /// shell `t_2g` at `-4 / 21` and `e_g` at `6 / 21` when
    /// `B^4_0 = 21 Dq` with `B^4_4 = sqrt(5 / 14) B^4_0`, the
    /// degeneracies `{3, 2}`; for an `f` shell with `cubic_f_wybourne(1.0, 0.5)`
    /// a triplet, a singlet and a triplet, the trace zero.
    #[test]
    fn the_cubic_fields_split_as_the_cube_does() {
        let cubic = Wybourne {
            l: 2,
            terms: vec![(4, 0, 1.0, 0.0), (4, 4, (5.0_f64 / 14.0).sqrt(), 0.0)],
        };
        let h = crystal_field_wybourne(&cubic).expect("the field");
        let mut expected = vec![-4.0 / 21.0; 3];
        expected.extend(vec![6.0 / 21.0; 2]);
        assert!(close(&eigenvalues(&h), &expected));
        assert_eq!(degeneracies(&eigenvalues(&h)), vec![3, 2]);
        assert!((mean(&h)).abs() <= 1e-14);

        let cubic = cubic_f_wybourne(1.0, 0.5).expect("the parameters");
        let h = crystal_field_wybourne(&cubic).expect("the field");
        assert_eq!(h.nrows(), 7);
        let levels = eigenvalues(&h);
        // a triplet, a singlet and a triplet, whatever their order
        let mut counts = degeneracies(&levels);
        counts.sort_unstable();
        assert_eq!(counts, vec![1, 3, 3]);
        assert!((mean(&h)).abs() <= 1e-14);
        assert!(cubic_f_wybourne(f64::NAN, 0.5).is_err());
    }

    /// The field in the form of Wybourne is the field of a `d` shell of
    /// `crystal_field` under the conversion the reference script gives:
    /// a tetragonal field `10Dq, Ds, Dt` is `B^2_0 = -7 Ds`,
    /// `B^4_0 = 2.1 10Dq - 21 Dt` and `B^4_4 = sqrt(5 / 14) 2.1 10Dq`,
    /// the matrix of RustED being traceless; a trigonal field
    /// `Dq, Dsigma, Dtau` is, in the frame of its threefold axis turned
    /// to `z` by the rotation of the reference, `B^2_0 = -7 Dsigma`,
    /// `B^4_0 = -21 Dtau` and `B^4_3 = -2 sqrt(70) Dq`: `|q| <= k`
    /// leaves no `B^2_3` to a threefold axis, three parameters for
    /// three.
    #[test]
    fn the_wybourne_field_is_the_field_of_a_d_shell() {
        let reference = reference();
        // the linear form `parameters` of the reference, at the `values`
        let form = |part: &str, names: &[&str], values: &[f64]| -> Vec<f64> {
            let width = list(&reference[part]["parameters"][names[0]]).len();
            (0..width)
                .map(|k| {
                    names
                        .iter()
                        .zip(values)
                        .map(|(name, value)| list(&reference[part]["parameters"][name])[k] * value)
                        .sum()
                })
                .collect()
        };
        for (ten_dq, ds, dt) in [(1.0, 0.0, 0.0), (0.7, -0.3, 0.2), (-0.4, 0.5, -0.1)] {
            let b = form("d_tetragonal", &["ten_dq", "ds", "dt"], &[ten_dq, ds, dt]);
            let w = Wybourne {
                l: 2,
                terms: vec![(2, 0, b[0], 0.0), (4, 0, b[1], 0.0), (4, 4, b[2], 0.0)],
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let theirs = crystal_field(CrystalField::Tetragonal { ten_dq, ds, dt })
                .expect("the field of RustED");
            assert!(
                deviation(&found, &centered(&theirs)) <= 1e-12,
                "10Dq {ten_dq} Ds {ds} Dt {dt}"
            );
            // the shift of the reference: the mean of the matrix of RustED
            let shift: f64 = ["ten_dq", "ds", "dt"]
                .iter()
                .zip([ten_dq, ds, dt])
                .map(|(name, value)| {
                    reference["d_tetragonal"]["shift"][name]
                        .as_f64()
                        .expect("a shift")
                        * value
                })
                .sum();
            assert!((mean(&theirs) - shift).abs() <= 1e-12);
        }
        let rotation = dense(&reference["d_trigonal"]["rotation"]);
        let mut unit = rotation.adjoint().matmul(&rotation);
        for i in 0..5 {
            unit.add_to(i, i, Complex::from(-1.0));
        }
        assert!(deviation(&unit, &Matrix::zeros(5)) <= 1e-12);
        for (dq, dsigma, dtau) in [(1.0, 0.0, 0.0), (0.6, 0.3, -0.2), (0.5, -0.4, 0.1)] {
            let b = form("d_trigonal", &["dq", "dsigma", "dtau"], &[dq, dsigma, dtau]);
            let w = Wybourne {
                l: 2,
                terms: vec![(2, 0, b[0], 0.0), (4, 0, b[1], 0.0), (4, 3, b[2], 0.0)],
            };
            let found = crystal_field_wybourne(&w).expect("the field");
            let theirs = crystal_field(CrystalField::Trigonal { dq, dsigma, dtau })
                .expect("the field of RustED");
            let moved = rotation
                .adjoint()
                .matmul(&centered(&theirs))
                .matmul(&rotation);
            assert!(
                deviation(&found, &moved) <= 1e-12,
                "Dq {dq} Dsigma {dsigma} Dtau {dtau}"
            );
            // and the levels are the same, the rotation aside
            assert!(close(
                &eigenvalues(&found),
                &eigenvalues(&centered(&theirs))
            ));
        }
    }

    /// What cannot serve is refused: a shell beyond `f`, `k` of zero, odd
    /// or beyond `2 l`, `q` beyond `k` or negative, a `B^k_q` that is not
    /// finite, and an imaginary `B^k_0`.
    #[test]
    fn a_wybourne_field_out_of_place_is_refused() {
        let field = |l: usize, terms: Vec<(usize, isize, f64, f64)>| {
            crystal_field_wybourne(&Wybourne { l, terms })
        };
        let refused = |found: Result<Matrix, Error>| matches!(found, Err(Error::InvalidInput(_)));
        for bad in [
            Wybourne {
                l: 4,
                terms: vec![(4, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(0, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(3, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 2,
                terms: vec![(6, 0, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 5, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, -1, 1.0, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 2, f64::NAN, 0.0)],
            },
            Wybourne {
                l: 3,
                terms: vec![(4, 2, 1.0, f64::INFINITY)],
            },
            Wybourne {
                l: 3,
                terms: vec![(6, 0, 1.0, 0.1)],
            },
            // one good term does not save a bad one
            Wybourne {
                l: 3,
                terms: vec![(4, 0, 1.0, 0.0), (2, 3, 1.0, 0.0)],
            },
        ] {
            assert!(refused(crystal_field_wybourne(&bad)), "{bad:?}");
        }
        assert!(field(3, vec![(4, 3, 1.0, 0.0), (2, 0, 1.0, 0.0)]).is_ok());
        assert!(field(2, vec![]).is_ok());
    }
}
