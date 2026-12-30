//
// Project : RustED (风荷)
// File    : src/krylov/arnoldi.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Arnoldi factorization of a linear operator and the shifted solves
//           on its basis
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::{slice_dotc, slice_norm};

use crate::error::Error;

use crate::krylov::product::image;

/// A direction left below this multiple of the norm of the vector it was
/// taken from spans nothing new: the basis built so far is invariant.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// A pivot of the projected system below this makes it singular.
const SINGULAR: f64 = 1e-300;

/// The Arnoldi factorization of a linear operator given by its product
/// `matvec(x) = H x` on the Krylov space of the vector `b`: the
/// orthonormal basis `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k H_k + h q_{k+1} e_k^T`, `H_k` the upper Hessenberg matrix
/// of the entries `<q_i, H q_j>`, the operator Hermitian or not. The
/// basis is built by the modified Gram-Schmidt process and
/// reorthogonalized twice at every step.
pub(super) struct Arnoldi {
    /// The vectors of the basis, each of the dimension of the space.
    basis: Vec<Vec<Complex>>,

    /// The upper Hessenberg matrix `H_k`.
    hessenberg: DenseMat,

    /// The norm `h` of the direction that leaves the basis, zero when the
    /// basis spans an invariant subspace.
    residual: f64,

    /// The norm of `b`.
    norm: f64,
}
impl Arnoldi {
    /// The number of the vectors of the basis.
    pub(super) fn steps(&self) -> usize {
        self.basis.len()
    }

    /// The norm of the direction that leaves the basis: zero when the
    /// basis spans an invariant subspace.
    pub(super) fn residual(&self) -> f64 {
        self.residual
    }

    /// `x(z) = Q_k y`, `y` the solution of `(z I - H_k) y = |b| e_1`, and
    /// the residual `h |y_k|` the identity `b - (z - H) x = h y_k q_{k+1}`
    /// announces, for every `z` of `zs`, in their order. The identity is
    /// the one of an exact recursion: the norm `h` is dropped below the
    /// threshold of a breakdown, and the elimination that gives `y` loses
    /// of its precision near a pole, so the residual announced is no
    /// certificate; `arnoldi_resolvent` takes the true one.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `z` that is not finite or
    /// makes `z I - H_k` singular, a Ritz value of the projected operator.
    pub(super) fn shifts(&self, zs: &[Complex]) -> Result<Vec<(Vec<Complex>, f64)>, Error> {
        let mut out = Vec::with_capacity(zs.len());
        for &z in zs {
            if !z.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "arnoldi: the shift {z} is not finite"
                )));
            }
            let y = solve_shifted(&self.hessenberg, z, Complex::from(self.norm))?;
            let mut x = vec![Complex::ZERO; self.basis[0].len()];
            for (coordinate, q) in y.iter().zip(&self.basis) {
                for (value, &entry) in x.iter_mut().zip(q) {
                    *value += *coordinate * entry;
                }
            }
            let announced = self.residual * y[y.len() - 1].abs();
            out.push((x, announced));
        }
        Ok(out)
    }
}

/// The Arnoldi factorization of the operator given by its product
/// `matvec(x) = H x` on the Krylov space of the vector `b`: at most `m`
/// vectors, the dimension of the space at most. The direction `H q_j` is
/// orthogonalized against the whole basis twice, what the second pass
/// finds being added to the entries of `H_k`. A direction left below
/// `BREAKDOWN` times the norm of the vector it was taken from ends the
/// recursion: the basis spans an invariant subspace and `residual` is
/// zero. With the `m`-th vector built the norm of the direction that
/// leaves the basis is kept as `residual`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, `m = 0`, a `b` of
/// another length than the space, zero or not finite, and when `matvec`
/// returns a vector of another length; the errors of `matvec` pass on.
pub(super) fn arnoldi<F>(dim: usize, matvec: F, b: &[Complex], m: usize) -> Result<Arnoldi, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    if dim == 0 {
        return Err(Error::InvalidInput(
            "arnoldi: the space has the dimension 0".to_owned(),
        ));
    }
    if m == 0 {
        return Err(Error::InvalidInput(
            "arnoldi: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if b.len() != dim {
        return Err(Error::InvalidInput(format!(
            "arnoldi: the vector b has {} elements on a space of dimension {dim}",
            b.len()
        )));
    }
    if b.iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(
            "arnoldi: the vector b must be finite and non-zero".to_owned(),
        ));
    }
    let norm_b = slice_norm(b);
    if norm_b == 0.0 {
        return Err(Error::InvalidInput(
            "arnoldi: the vector b must be finite and non-zero".to_owned(),
        ));
    }
    let m = m.min(dim);
    let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(m);
    let mut entries = vec![vec![Complex::ZERO; m]; m];
    let mut v: Vec<Complex> = b.iter().map(|z| z.scale(norm_b.recip())).collect();
    let mut residual = 0.0;
    let mut steps = 0;
    while steps < m {
        basis.push(v.clone());
        steps += 1;
        let mut w = image(&matvec, &v, "arnoldi")?;
        // the norm of the direction taken, the scale of the breakdown
        let taken = slice_norm(&w).max(f64::MIN_POSITIVE);
        // modified Gram-Schmidt, twice: the second pass adds what the
        // first one left in `w` to the entries
        for _ in 0..2 {
            for (i, q) in basis.iter().enumerate() {
                let h = slice_dotc(q, &w);
                for (x, &y) in w.iter_mut().zip(q) {
                    *x -= y * h;
                }
                entries[i][steps - 1] += h;
            }
        }
        let h = slice_norm(&w);
        if h <= BREAKDOWN * taken {
            // an invariant subspace: `residual` stays zero
            break;
        }
        if steps == m {
            // the direction that leaves the basis is not kept
            residual = h;
            break;
        }
        entries[steps][steps - 1] = Complex::from(h);
        for x in w.iter_mut() {
            *x = x.scale(h.recip());
        }
        v = w;
    }
    let k = basis.len();
    let mut hessenberg = DenseMat::zeros_shape(k, k);
    for (i, row) in entries.iter().enumerate().take(k) {
        for (j, &entry) in row.iter().enumerate().take(k) {
            hessenberg.set(i, j, entry);
        }
    }
    Ok(Arnoldi {
        basis,
        hessenberg,
        residual,
        norm: norm_b,
    })
}

/// The solution `y` of `(z I - H) y = rhs e_1`, `H` an upper Hessenberg
/// matrix of order `k`: the elimination with partial pivoting that the
/// form allows, a work of the order `k^2`. At the column `col` the two
/// rows that can hold it, `col` and `col + 1`, are compared and the one
/// of the larger entry taken as the pivot row; the entry below the
/// diagonal is annihilated, and the upper triangular result is solved
/// backwards.
///
/// # Errors
/// Returns `Error::InvalidInput` when a pivot is below `SINGULAR`.
fn solve_shifted(h: &DenseMat, z: Complex, rhs: Complex) -> Result<Vec<Complex>, Error> {
    let k = h.nrows();
    let mut work = DenseMat::zeros_shape(k, k);
    for i in 0..k {
        for j in 0..k {
            work.set(i, j, -h.get(i, j));
        }
        work.add_to(i, i, z);
    }
    let mut y = vec![Complex::ZERO; k];
    y[0] = rhs;
    let raw = work.as_slice_mut();
    for col in 0..k.saturating_sub(1) {
        let (lead, below) = (raw[col * k + col], raw[(col + 1) * k + col]);
        if lead.abs() < below.abs() {
            let (head, tail) = raw.split_at_mut((col + 1) * k);
            let (_, upper) = head.split_at_mut(col * k);
            let (lower, _) = tail.split_at_mut(k);
            upper.swap_with_slice(lower);
            y.swap(col, col + 1);
        }
        let lead = raw[col * k + col];
        if lead.abs() <= SINGULAR {
            return Err(Error::InvalidInput(format!(
                "arnoldi: the shift {z} makes the projected system singular"
            )));
        }
        let factor = raw[(col + 1) * k + col] / lead;
        if factor != Complex::ZERO {
            let (head, tail) = raw.split_at_mut((col + 1) * k);
            let (_, upper) = head.split_at_mut(col * k);
            let (_, upper) = upper.split_at_mut(col);
            let (lower, _) = tail.split_at_mut(k);
            let (_, lower) = lower.split_at_mut(col);
            for (entry, &value) in lower.iter_mut().zip(upper.iter()) {
                *entry -= factor * value;
            }
            y[col + 1] = y[col + 1] - factor * y[col];
        }
    }
    for i in (0..k).rev() {
        let lead = raw[i * k + i];
        if lead.abs() <= SINGULAR {
            return Err(Error::InvalidInput(format!(
                "arnoldi: the shift {z} makes the projected system singular"
            )));
        }
        let mut sum = y[i];
        for (entry, &value) in y[i + 1..].iter().zip(&raw[i * k + i + 1..(i + 1) * k]) {
            sum -= value * *entry;
        }
        y[i] = sum / lead;
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    use fir::rng::{Rng, Xorshift64};

    use super::super::shifted::{ArnoldiOpts, ArnoldiResolvent};

    use super::super::shifted::arnoldi_resolvent;
        use crate::dense::eigh;
        use crate::krylov::tridiagonalize;
        use crate::testing::{hermitian, near, product_by, random};

    /// `(z - a)^-1 b` by the spectral decomposition, `a` Hermitian.
    pub(crate) fn spectral(a: &DenseMat, b: &[Complex], z: Complex) -> Vec<Complex> {
        let (values, vectors) = eigh(a).expect("eigh");
        let n = a.nrows();
        let mut x = vec![Complex::ZERO; n];
        for (k, &value) in values.iter().enumerate() {
            let overlap: Complex = b
                .iter()
                .enumerate()
                .map(|(i, &b_i)| vectors.get(i, k).conj() * b_i)
                .sum();
            let weight = overlap / (z - Complex::from(value));
            for (i, x_i) in x.iter_mut().enumerate() {
                *x_i += weight * vectors.get(i, k);
            }
        }
        x
    }

    /// `x` of `(z - a) x = b` by the LU decomposition with partial
    /// pivoting, a way apart from the elimination of the module: the
    /// factors in place under and above the diagonal, the forward and the
    /// backward substitution.
    fn lu(a: &DenseMat, b: &[Complex], z: Complex) -> Vec<Complex> {
        let n = a.nrows();
        let mut m: Vec<Vec<Complex>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            z - a.get(i, j)
                        } else {
                            -a.get(i, j)
                        }
                    })
                    .collect()
            })
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&x, &y| m[x][col].abs().total_cmp(&m[y][col].abs()))
                .expect("a column");
            m.swap(col, pivot);
            order.swap(col, pivot);
            let (_, from_col) = m.split_at_mut(col);
            let (pivot_row, below) = from_col.split_at_mut(1);
            for row in below {
                let factor = row[col] / pivot_row[0][col];
                for (entry, &value) in row.iter_mut().zip(&pivot_row[0]).skip(col) {
                    *entry -= factor * value;
                }
                row[col] = factor;
            }
        }
        let mut y: Vec<Complex> = order.iter().map(|&p| b[p]).collect();
        for r in 0..n {
            for j in 0..r {
                y[r] = y[r] - m[r][j] * y[j];
            }
        }
        let mut x = vec![Complex::ZERO; n];
        for r in (0..n).rev() {
            let mut sum = y[r];
            for j in r + 1..n {
                sum -= m[r][j] * x[j];
            }
            x[r] = sum / m[r][r];
        }
        x
    }

    /// The true residual `|b - (z - a) x|`.
    fn residual(a: &DenseMat, b: &[Complex], z: Complex, x: &[Complex]) -> f64 {
        let hx = product_by(a)(x).expect("the product");
        b.iter()
            .zip(x)
            .zip(&hx)
            .map(|((&b, &x), &hx)| (b + hx - z * x).abs_sqr())
            .sum::<f64>()
            .sqrt()
    }

    /// The diagonal operator `0.1 diag(0, ..., n - 1)`.
    fn ladder(n: usize) -> DenseMat {
        let mut a = DenseMat::zeros(n);
        for i in 0..n {
            a.set(i, i, Complex::from(0.1 * i as f64));
        }
        a
    }

    /// A random Hermitian operator, the vector `b` and three shifts, the
    /// second one in the lower half plane.
    fn hermitian_case() -> (DenseMat, Vec<Complex>, [Complex; 3]) {
        let mut rng = Xorshift64::new(2026_1210);
        let a = hermitian(60, false, &mut rng);
        let b = random(60, &mut rng);
        let zs = [
            Complex::new(-0.7, 0.3),
            Complex::new(0.2, 1.1),
            Complex::new(0.2, -1.1),
        ];
        (a, b, zs)
    }

    /// The Hermitian operator gives a tridiagonal `H_m` and the solutions
    /// of the Lanczos path, of the spectral decomposition and of the
    /// Arnoldi factorization are the same.
    #[test]
    fn a_hermitian_operator_agrees_with_the_lanczos_path_and_the_inverse() {
        let (a, b, zs) = hermitian_case();
        let out = arnoldi_resolvent(60, product_by(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        let krylov = tridiagonalize(60, &product_by(&a), &b, 60).expect("the Lanczos basis");
        let lanczos = krylov.resolvents(&zs).expect("the Lanczos resolvents");
        for (k, &z) in zs.iter().enumerate() {
            let inverse = spectral(&a, &b, z);
            assert!(
                near(&out.solutions[k], &inverse, 1e-12),
                "the inverse, the shift {k}"
            );
            assert!(
                near(&out.solutions[k], &lanczos[k], 1e-12),
                "Lanczos, the shift {k}"
            );
        }
        let factorization = arnoldi(60, product_by(&a), &b, 60).expect("the factorization");
        assert_eq!(factorization.steps(), 60);
        // tridiagonal: nothing beyond the first off-diagonals
        for i in 0usize..60 {
            for j in 0..60 {
                if i.abs_diff(j) > 1 {
                    let entry = factorization.hessenberg.get(i, j).abs();
                    assert!(entry <= 1e-12, "H_{i}{j} is {entry:e}");
                }
            }
        }
        // orthonormal to the rounding
        for (i, q_i) in factorization.basis.iter().enumerate() {
            for (j, q_j) in factorization.basis.iter().enumerate() {
                let overlap: Complex = q_i.iter().zip(q_j).map(|(x, y)| x.conj() * *y).sum();
                let unit = if i == j { 1.0 } else { 0.0 };
                let defect = (overlap - Complex::from(unit)).abs();
                assert!(defect <= 1e-14, "q_{i} against q_{j}: {defect:e}");
            }
        }
    }

    /// The operator `H + 0.3 S`, `S` real and antisymmetric, is not
    /// Hermitian: `H_m` is a full Hessenberg matrix and the solutions
    /// are those of the LU decomposition of the dense system.
    #[test]
    fn a_non_hermitian_operator_agrees_with_the_inverse() {
        let mut rng = Xorshift64::new(2026_1210);
        let mut a = hermitian(60, true, &mut rng);
        for i in 0..60 {
            for j in i + 1..60 {
                let s = Complex::from(0.3 * (rng.next_f64() - 0.5));
                a.set(i, j, a.get(i, j) + s);
                a.set(j, i, a.get(j, i) - s);
            }
        }
        let b = random(60, &mut rng);
        let zs = [
            Complex::new(-0.4, 0.5),
            Complex::new(0.6, -0.2),
            Complex::new(0.1, 2.0),
        ];
        let out = arnoldi_resolvent(60, product_by(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        for (k, &z) in zs.iter().enumerate() {
            let inverse = lu(&a, &b, z);
            assert!(near(&out.solutions[k], &inverse, 1e-10), "the shift {k}");
        }
        let factorization = arnoldi(60, product_by(&a), &b, 60).expect("the factorization");
        // upper Hessenberg, and not tridiagonal: the operator is not Hermitian
        let mut beyond = 0.0f64;
        for i in 0..60 {
            for j in 0..60 {
                let entry = factorization.hessenberg.get(i, j).abs();
                if i > j + 1 {
                    assert!(entry == 0.0, "H_{i}{j} is {entry:e}");
                }
                if i + 1 < j {
                    beyond = beyond.max(entry);
                }
            }
        }
        assert!(beyond > 1e-3, "the upper part is {beyond:e}");
    }

    /// A vector of an invariant subspace of three dimensions: the
    /// recursion ends at the third vector, the residual is zero, the
    /// solution is the exact one and its true residual is zero.
    #[test]
    fn an_invariant_subspace_ends_the_recursion() {
        fn block(a: &mut DenseMat, rng: &mut Xorshift64, lo: usize, hi: usize) {
            for i in lo..hi {
                for j in lo..hi {
                    a.set(
                        i,
                        j,
                        Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                    );
                }
            }
        }
        let mut rng = Xorshift64::new(7);
        let mut a = DenseMat::zeros(6);
        block(&mut a, &mut rng, 0, 3);
        block(&mut a, &mut rng, 3, 6);
        let mut b = vec![Complex::ZERO; 6];
        for x in &mut b[..3] {
            *x = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
        }
        let z = Complex::new(0.3, 0.9);
        let factorization = arnoldi(6, product_by(&a), &b, 6).expect("the factorization");
        assert_eq!(factorization.steps(), 3);
        assert_eq!(factorization.residual(), 0.0);
        let out = arnoldi_resolvent(6, product_by(&a), &b, &[z], &ArnoldiOpts::default())
            .expect("the shifted solve");
        assert_eq!(out.iterations, 3);
        let inverse = lu(&a, &b, z);
        assert!(near(&out.solutions[0], &inverse, 1e-14));
        assert!(
            out.residuals[0] <= 1e-14,
            "the true residual {}",
            out.residuals[0]
        );
    }

    /// The breakdown is relative to the scale of the operator: the same
    /// operator scaled by `1e-15` keeps its invariant subspace of three
    /// dimensions, the recursion ending at the third vector as it does at
    /// the scale of one, and the solution is the exact one.
    #[test]
    fn the_breakdown_follows_the_scale_of_the_operator() {
        let mut rng = Xorshift64::new(7);
        let mut a = DenseMat::zeros(6);
        for i in 0..3 {
            for j in 0..3 {
                a.set(
                    i,
                    j,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
                a.set(
                    i + 3,
                    j + 3,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
            }
        }
        let mut b = vec![Complex::ZERO; 6];
        for x in &mut b[..3] {
            *x = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
        }
        let scaled = a.scaled(Complex::from(1e-15));
        let z = Complex::new(0.3, 0.9).scale(1e-15);
        let factorization = arnoldi(6, product_by(&scaled), &b, 6).expect("the factorization");
        assert_eq!(
            factorization.steps(),
            3,
            "the scale of the operator is no breakdown"
        );
        assert_eq!(factorization.residual(), 0.0);
        let out = arnoldi_resolvent(6, product_by(&scaled), &b, &[z], &ArnoldiOpts::default())
            .expect("the shifted solve");
        let inverse = lu(&scaled, &b, z);
        let size = inverse.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        assert!(
            near(&out.solutions[0], &inverse, 1e-12 * size),
            "the solution against the inverse"
        );
    }

    /// The residuals returned are the true ones, to their relative
    /// rounding; a shift at the rounding of a Ritz value has an announced
    /// residual of zero and a true one far above the tolerance, and it is
    /// the true one that decides.
    #[test]
    fn the_residuals_are_the_true_ones() {
        let (a, b, zs) = hermitian_case();
        let out = arnoldi_resolvent(60, product_by(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        for (k, &z) in zs.iter().enumerate() {
            let found = residual(&a, &b, z, &out.solutions[k]);
            assert!(
                (out.residuals[k] - found).abs() <= 1e-10 * found,
                "the shift {k}, {} against {found:e}",
                out.residuals[k]
            );
        }
        // the residual the identity announces is the true one for a shift
        // far from the poles
        let five = arnoldi(60, product_by(&a), &b, 5).expect("the factorization");
        let (x, announced) = five
            .shifts(&zs[1..2])
            .expect("the shifted solve")
            .into_iter()
            .next()
            .expect("a solution");
        let found = residual(&a, &b, zs[1], &x);
        assert!(
            (announced - found).abs() <= 1e-10 * found,
            "{announced:e} against {found:e}"
        );
        let a = ladder(10);
        let b: Vec<Complex> = vec![Complex::from(1.0 / 10.0f64.sqrt()); 10];
        let z = Complex::from(0.5 + 1e-13);
        let factorization = arnoldi(10, product_by(&a), &b, 10).expect("the factorization");
        assert_eq!(factorization.residual(), 0.0);
        let (x, announced) = factorization
            .shifts(&[z])
            .expect("the shifted solve")
            .into_iter()
            .next()
            .expect("a solution");
        assert_eq!(announced, 0.0);
        let found = residual(&a, &b, z, &x);
        assert!(found > 1e-6, "the true residual is {found:e}");
        let error = arnoldi_resolvent(10, product_by(&a), &b, &[z], &ArnoldiOpts::default())
            .expect_err("the true residual refuses the shift");
        assert!(
            matches!(error, Error::NotConverged { iterations: 10, residual } if residual > 1e-6),
            "{error}"
        );
    }

    /// Refused: too few vectors on a wide spectrum, a budget too small
    /// for the first basis (nothing starts), a shift on a Ritz value, and
    /// the inputs of `arnoldi` and of `arnoldi_resolvent`.
    #[test]
    fn what_is_refused() {
        let (wide, right, zs) = hermitian_case();
        let opts = ArnoldiOpts {
            krylov: 3,
            ..ArnoldiOpts::default()
        };
        // three vectors on a wide spectrum
        let error = arnoldi_resolvent(60, product_by(&wide), &right, &zs[..1], &opts)
            .expect_err("three vectors certify nothing");
        assert!(
            matches!(error, Error::NotConverged { iterations: 3, residual } if residual > 1e-10),
            "{error}"
        );
        // a budget of two vectors: nothing starts
        let started = Cell::new(false);
        let counting = |x: &[Complex]| {
            started.set(true);
            product_by(&wide)(x)
        };
        let opts = ArnoldiOpts {
            budget: 2 * 16 * 60,
            ..ArnoldiOpts::default()
        };
        let error = arnoldi_resolvent(60, counting, &right, &zs, &opts)
            .expect_err("no room for the first basis");
        assert!(
            matches!(error, Error::CapacityExceeded { requested, limit } if requested > limit),
            "{error}"
        );
        assert!(!started.get(), "the product was taken");
        // a budget of twenty vectors holds ten of the basis once the two
        // of the recursion, the solution and its candidate are counted:
        // the basis stops there, uncertified
        let opts = ArnoldiOpts {
            budget: 20 * 16 * 60,
            ..ArnoldiOpts::default()
        };
        let error = arnoldi_resolvent(60, product_by(&wide), &right, &zs[..1], &opts)
            .expect_err("ten vectors certify nothing");
        assert!(
            matches!(error, Error::NotConverged { iterations: 10, residual } if residual > 1e-10),
            "{error}"
        );
        // a shift on a Ritz value: the Krylov space of the first unit
        // vector of a diagonal operator is of dimension one
        let ladder = ladder(10);
        let unit: Vec<Complex> = (0..10)
            .map(|i| if i == 0 { Complex::ONE } else { Complex::ZERO })
            .collect();
        let opts = ArnoldiOpts::default();
        let error = arnoldi_resolvent(10, product_by(&ladder), &unit, &[Complex::ZERO], &opts)
            .expect_err("a singular projected system");
        assert!(matches!(error, Error::InvalidInput(_)), "{error}");
        // the inputs of `arnoldi`
        let zero = vec![Complex::ZERO; 60];
        let short = |_: &[Complex]| Ok(vec![Complex::ZERO; 59]);
        let mut infinite = right.clone();
        infinite[3] = Complex::new(f64::NAN, 0.0);
        let refused = |found: Result<Arnoldi, Error>, what: &str| {
            assert!(
                matches!(found.err().expect(what), Error::InvalidInput(_)),
                "{what}"
            )
        };
        refused(arnoldi(0, product_by(&wide), &[], 4), "an empty space");
        refused(arnoldi(60, product_by(&wide), &right, 0), "no vector");
        refused(arnoldi(60, product_by(&wide), &right[..59], 4), "a short b");
        refused(arnoldi(60, product_by(&wide), &zero, 4), "a zero b");
        refused(
            arnoldi(60, product_by(&wide), &infinite, 4),
            "a b not finite",
        );
        refused(arnoldi(60, short, &right, 4), "a short product");
        // the inputs of `arnoldi_resolvent`
        let refused = |found: Result<ArnoldiResolvent, Error>, what: &str| {
            assert!(
                matches!(found.expect_err(what), Error::InvalidInput(_)),
                "{what}"
            )
        };
        refused(
            arnoldi_resolvent(0, product_by(&wide), &[], &zs, &opts),
            "an empty space",
        );
        refused(
            arnoldi_resolvent(60, product_by(&wide), &right[..59], &zs, &opts),
            "a short b",
        );
        refused(
            arnoldi_resolvent(60, product_by(&wide), &zero, &zs, &opts),
            "a zero b",
        );
        let nowhere = [Complex::new(0.0, f64::INFINITY)];
        refused(
            arnoldi_resolvent(60, product_by(&wide), &right, &nowhere, &opts),
            "a z not finite",
        );
        let opts = ArnoldiOpts {
            tolerance: 0.0,
            ..ArnoldiOpts::default()
        };
        refused(
            arnoldi_resolvent(60, product_by(&wide), &right, &zs, &opts),
            "the tolerance",
        );
    }

    /// The solution `y` of `(z I - H) y = rhs e_1` by the Gauss-Jordan
    /// elimination with partial pivoting on the whole matrix, whatever its
    /// form: the reference of `solve_shifted`, which uses the Hessenberg
    /// form of `H`.
    fn gauss_jordan(h: &DenseMat, z: Complex, rhs: Complex) -> Result<Vec<Complex>, Error> {
        let k = h.nrows();
        let mut work = DenseMat::zeros_shape(k, k);
        for i in 0..k {
            for j in 0..k {
                let entry = if i == j {
                    z - h.get(i, j)
                } else {
                    -h.get(i, j)
                };
                work.set(i, j, entry);
            }
        }
        let mut y = vec![Complex::ZERO; k];
        y[0] = rhs;
        let raw = work.as_slice_mut();
        for col in 0..k {
            let pivot = (col..k)
                .max_by(|&a, &b| raw[a * k + col].abs().total_cmp(&raw[b * k + col].abs()))
                .expect("a column");
            let lead = raw[pivot * k + col];
            if lead.abs() <= SINGULAR {
                return Err(Error::InvalidInput(format!(
                    "arnoldi: the shift {z} makes the projected system singular"
                )));
            }
            if pivot != col {
                let (head, from_pivot) = raw.split_at_mut(pivot * k);
                let (pivot_row, _) = from_pivot.split_at_mut(k);
                let (_, from_col) = head.split_at_mut(col * k);
                let (row, _) = from_col.split_at_mut(k);
                pivot_row.swap_with_slice(row);
                y.swap(pivot, col);
            }
            for entry in &mut raw[col * k..col * k + k] {
                *entry /= lead;
            }
            y[col] /= lead;
            let scaled: Vec<Complex> = raw[col * k..col * k + k].to_vec();
            for (r, row) in raw.chunks_exact_mut(k).enumerate() {
                if r != col {
                    let factor = row[col];
                    if factor != Complex::ZERO {
                        for (entry, &value) in row.iter_mut().zip(&scaled) {
                            *entry -= factor * value;
                        }
                        y[r] = y[r] - factor * y[col];
                    }
                }
            }
        }
        Ok(y)
    }

    /// The solve of a Hessenberg matrix is the full Gauss-Jordan
    /// elimination on every order and shift tried, and both refuse a
    /// shift that makes the system singular.
    #[test]
    fn the_hessenberg_solve_is_the_full_elimination() {
        let mut rng = Xorshift64::new(0x5A17F);
        for &k in &[1usize, 2, 3, 7, 16, 60] {
            let mut h = DenseMat::zeros_shape(k, k);
            for row in 0..k {
                for column in row.saturating_sub(1)..k {
                    h.set(
                        row,
                        column,
                        Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                    );
                }
            }
            let rhs = Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            for shift in 0..8u32 {
                let z = Complex::new(
                    2.0 * f64::from(shift) - 8.0 + 0.125 * rng.next_f64(),
                    -1.0 + 0.25 * rng.next_f64(),
                );
                let full = gauss_jordan(&h, z, rhs).expect("the full elimination");
                let hessenberg = solve_shifted(&h, z, rhs).expect("the Hessenberg solve");
                let worst = full
                    .iter()
                    .zip(&hessenberg)
                    .map(|(a, b)| (*a - *b).abs())
                    .fold(0.0, f64::max);
                let scale = full.iter().map(|c| c.abs()).fold(0.0, f64::max).max(1.0);
                assert!(
                    worst <= 1e-12 * scale,
                    "k {k}, z {z}: {worst:e} against the scale {scale:e}"
                );
            }
            if k == 1 {
                let singular = h.get(0, 0);
                assert!(matches!(
                    solve_shifted(&h, singular, rhs),
                    Err(Error::InvalidInput(_))
                ));
                assert!(matches!(
                    gauss_jordan(&h, singular, rhs),
                    Err(Error::InvalidInput(_))
                ));
            }
        }
        // a pivot of zero, then one of `1e-200`, above an entry of one: the
        // rows are compared, and the full elimination is the reference
        for diagonal in [0.0, 1e-200] {
            let mut h = DenseMat::zeros_shape(2, 2);
            h.set(0, 0, Complex::from(diagonal));
            h.set(0, 1, Complex::ONE);
            h.set(1, 0, Complex::ONE);
            h.set(1, 1, Complex::ONE);
            let full = gauss_jordan(&h, Complex::ZERO, Complex::ONE).expect("the full elimination");
            let hessenberg =
                solve_shifted(&h, Complex::ZERO, Complex::ONE).expect("the Hessenberg solve");
            let worst = full
                .iter()
                .zip(&hessenberg)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0, f64::max);
            assert!(worst <= 1e-12, "the diagonal {diagonal:e}: {worst:e}");
        }
        // the shift on the first diagonal entry leaves a column of zeros
        // below a zero pivot
        let mut h = DenseMat::zeros_shape(2, 2);
        for (at, value) in [(0, 1.0), (1, 1.0), (3, 2.0)] {
            h.set(at / 2, at % 2, Complex::from(value));
        }
        assert!(matches!(
            solve_shifted(&h, Complex::ONE, Complex::ONE),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The certification pairs the product with its candidate component
    /// by component: a product of another length is refused, an empty one
    /// would make the residual `|b - (z - H) x|` vanish and certify any
    /// solution.
    #[test]
    fn a_product_of_the_wrong_length_cannot_certify_a_solution() {
        let z = Complex::new(0.5, 1.0);
        // the solution of `(z - H) x = b` for `H = diag(1, 2)` and `b = (1, 1)`
        let exact = [
            Complex::ONE / (z - Complex::ONE),
            Complex::ONE / (z - Complex::from(2.0)),
        ];
        // right for the vectors of the basis, empty for the candidate
        let matvec = |x: &[Complex]| -> Result<Vec<Complex>, Error> {
            let candidate = x.iter().zip(exact).all(|(&a, b)| (a - b).abs_sqr() < 1e-18);
            if candidate {
                return Ok(Vec::new());
            }
            Ok(vec![x[0], Complex::from(2.0) * x[1]])
        };
        let b = [Complex::ONE, Complex::ONE];
        let found = arnoldi_resolvent(2, matvec, &b, &[z], &ArnoldiOpts::default());
        let Err(err) = found else {
            panic!("certified by an empty product");
        };
        let Error::InvalidInput(text) = err else {
            panic!("refused by {err:?}")
        };
        assert_eq!(
            text,
            "arnoldi: the product returns 0 elements on a space of dimension 2"
        );
    }

    /// The basis starts with eight vectors and doubles: a shift far from
    /// the spectrum is certified on the first basis, a nearer one on the
    /// second, a third on the fourth, and what was certified on a smaller
    /// basis is kept as it was computed there.
    #[test]
    fn the_basis_doubles_and_what_is_certified_early_is_kept() {
        let mut rng = Xorshift64::new(2026_1211);
        let a = hermitian(40, false, &mut rng);
        let b = random(40, &mut rng);
        let zs = [
            Complex::new(0.0, 100.0),
            Complex::new(0.0, 10.0),
            Complex::new(0.0, 5.0),
        ];
        let out = arnoldi_resolvent(40, product_by(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        assert_eq!(out.iterations, 32);
        for (k, &z) in zs.iter().enumerate() {
            // within the bound the residual certifies: the error of a
            // solution is at most its residual over the distance of `z` to
            // the spectrum, `|Im z|` for these shifts off the real axis
            let inverse = spectral(&a, &b, z);
            let bound = out.residuals[k] / z.im.abs() + 1e-14;
            assert!(near(&out.solutions[k], &inverse, bound), "the shift {k}");
        }
        for (k, krylov) in [(0usize, 8usize), (1, 16), (2, 32)] {
            let opts = ArnoldiOpts {
                krylov,
                ..ArnoldiOpts::default()
            };
            let alone = arnoldi_resolvent(40, product_by(&a), &b, &zs[k..k + 1], &opts)
                .expect("certified on the basis of that size");
            assert_eq!(alone.iterations, krylov, "the shift {k}");
            assert_eq!(out.solutions[k], alone.solutions[0], "the shift {k}");
        }
    }
}
