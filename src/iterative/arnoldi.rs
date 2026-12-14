//
// Project : RustED (风荷)
// File    : src/iterative/arnoldi.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Arnoldi factorization of a linear operator with the
//           shifted solves certified by their true residuals
//

use fir::complex::Complex;

use crate::budget::DENSE_BUDGET;
use crate::dense::Matrix;
use crate::error::Error;

use super::krylov::{image, vector_bytes};
use crate::budget::{dense, ensure};
use crate::vector::{inner, norm};

/// A direction left below this multiple of the norm of the vector it was
/// taken from spans nothing new: the basis built so far is invariant.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// The number of Krylov vectors the shifted solves start with.
const START: usize = 8;

/// A pivot of the projected system below this makes it singular.
const SINGULAR: f64 = 1e-300;

/// The solutions of the shifted systems and what certifies them.
#[derive(Clone, Debug)]
pub struct ArnoldiResolvent {
    /// `x(z)` for every `z` of `zs`, in their order.
    pub solutions: Vec<Vec<Complex>>,

    /// The true residual `|b - (z - H) x(z)|` of every solution, at most
    /// the tolerance times the norm of `b`.
    pub residuals: Vec<f64>,

    /// The number of the vectors of the last basis built: a solution
    /// certified on a smaller basis is kept as it was.
    pub iterations: usize,
}

/// The Arnoldi factorization of a linear operator given by its product
/// `matvec(x) = H x` on the Krylov space of the vector `b`: the
/// orthonormal basis `q_1, ..., q_k` of that space, `q_1 = b / |b|`, with
/// `H Q_k = Q_k H_k + h q_{k+1} e_k^T`, `H_k` the upper Hessenberg matrix
/// of the entries `<q_i, H q_j>`, the operator Hermitian or not. The
/// basis is built by the modified Gram-Schmidt process and
/// reorthogonalized twice at every step.
struct Arnoldi {
    /// The vectors of the basis, each of the dimension of the space.
    basis: Vec<Vec<Complex>>,

    /// The upper Hessenberg matrix `H_k`.
    hessenberg: Matrix,

    /// The norm `h` of the direction that leaves the basis, zero when the
    /// basis spans an invariant subspace.
    residual: f64,

    /// The norm of `b`.
    norm: f64,
}

impl Arnoldi {
    /// The number of the vectors of the basis.
    fn steps(&self) -> usize {
        self.basis.len()
    }

    /// The norm of the direction that leaves the basis: zero when the
    /// basis spans an invariant subspace.
    fn residual(&self) -> f64 {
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
    fn shifts(&self, zs: &[Complex]) -> Result<Vec<(Vec<Complex>, f64)>, Error> {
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

/// The options of the shifted solves.
#[derive(Clone, Copy, Debug)]
pub struct ArnoldiOpts {
    /// The largest number of Krylov vectors, the dimension of the space
    /// at most. `0` leaves it to the budget: the basis doubles from `8`
    /// vectors up to what the budget holds.
    pub krylov: usize,

    /// The true residual a solution is certified to: `|b - (z - H) x|` is
    /// at most this times the norm of `b`.
    pub tolerance: f64,

    /// The bytes the basis, the projected matrix and the solutions may
    /// take: `16 dim` a vector of the space, the basis, the two of the
    /// recursion and, a shift, the solution kept, the candidate and its
    /// product; `16 m^2` each for the entries, the projected matrix and
    /// the copy the elimination works on.
    pub budget: usize,
}

impl Default for ArnoldiOpts {
    /// A `krylov` of `0`, a `tolerance` of `1e-10` and the `DENSE_BUDGET`.
    fn default() -> Self {
        ArnoldiOpts {
            krylov: 0,
            tolerance: 1e-10,
            budget: DENSE_BUDGET,
        }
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
fn arnoldi<F>(dim: usize, matvec: F, b: &[Complex], m: usize) -> Result<Arnoldi, Error>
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
    let norm_b = norm(b);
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
        let mut w = matvec(&v)?;
        if w.len() != dim {
            return Err(Error::InvalidInput(format!(
                "arnoldi: the product returns {} elements on a space of dimension {dim}",
                w.len()
            )));
        }
        // the norm of the direction taken, the scale of the breakdown
        let taken = norm(&w).max(f64::MIN_POSITIVE);
        // modified Gram-Schmidt, twice: the second pass adds what the
        // first one left in `w` to the entries
        for _ in 0..2 {
            for (i, q) in basis.iter().enumerate() {
                let h = inner(q, &w);
                for (x, &y) in w.iter_mut().zip(q) {
                    *x -= y * h;
                }
                entries[i][steps - 1] += h;
            }
        }
        let h = norm(&w);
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
    let mut hessenberg = Matrix::zeros_shape(k, k);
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
fn solve_shifted(h: &Matrix, z: Complex, rhs: Complex) -> Result<Vec<Complex>, Error> {
    let k = h.nrows();
    let mut work = Matrix::zeros_shape(k, k);
    for i in 0..k {
        for j in 0..k {
            work.set(i, j, -h.get(i, j));
        }
        work.add_to(i, i, z);
    }
    let mut y = vec![Complex::ZERO; k];
    y[0] = rhs;
    let raw = work.raw_mut();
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

/// The solutions of `(z - H) x = b` for every `z` of `zs`, `H` a linear
/// operator on the space of the dimension `dim`, given by its product
/// `matvec(x) = H x`: one Arnoldi basis of `b` serves every `z`. It
/// starts with `8` vectors, the dimension of the space at most, and
/// doubles up to `opts.krylov` vectors, or up to what `opts.budget`
/// holds when `opts.krylov` is `0`. A solution is returned once its true
/// residual `|b - (z - H) x|`, one more product, is at most
/// `opts.tolerance` times the norm of `b`: the residual the identity of
/// the recursion announces is no certificate, it is far below the true
/// one for a `z` near a Ritz value. Every `z` is admitted, on the real
/// axis too.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, a `b` of another
/// length than `dim` or zero or not finite, a `tolerance` that is not
/// finite and positive, a `z` that is not finite, a `z` on a Ritz value
/// of the projected operator and a `matvec` that returns a vector of
/// another length than its argument; `Error::CapacityExceeded` when the
/// first basis, its matrix and the solutions do not fit the budget,
/// before anything is allocated; `Error::NotConverged`, with the size of
/// the last basis and the worst true residual over the norm of `b`, when
/// a `z` is still uncertified on a basis that cannot grow: `opts.krylov`
/// vectors, the whole space, the invariant subspace of `b` or what the
/// budget holds; the errors of the product pass on.
pub fn arnoldi_resolvent<F>(
    dim: usize,
    matvec: F,
    b: &[Complex],
    zs: &[Complex],
    opts: &ArnoldiOpts,
) -> Result<ArnoldiResolvent, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    if dim == 0 {
        return Err(Error::InvalidInput(
            "arnoldi: the space has the dimension 0".to_owned(),
        ));
    }
    if b.len() != dim {
        return Err(Error::InvalidInput(format!(
            "arnoldi: the vector b has {} elements on a space of dimension {dim}",
            b.len()
        )));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "arnoldi: the tolerance must be finite and positive, got {}",
            opts.tolerance
        )));
    }
    for z in zs {
        if !z.is_finite() {
            return Err(Error::InvalidInput(format!(
                "arnoldi: the shift {z} is not finite"
            )));
        }
    }
    // the largest basis the budget holds: a vector at a time off the
    // bound of the bytes of one, the matrix following the basis
    let mut cap = dim.min(opts.budget / vector_bytes(dim));
    while cap > 0 && bytes(cap, zs.len(), dim) > opts.budget {
        cap -= 1;
    }
    let max = if opts.krylov == 0 {
        cap
    } else {
        opts.krylov.min(cap)
    };
    let mut m = if opts.krylov == 0 { START } else { opts.krylov }.min(dim);
    ensure(bytes(m, zs.len(), dim), opts.budget)?;
    let norm_b = norm(b);
    let mut done: Vec<Option<(Vec<Complex>, f64)>> = zs.iter().map(|_| None).collect();
    let mut steps = 0;
    loop {
        let pending: Vec<usize> = (0..zs.len()).filter(|k| done[*k].is_none()).collect();
        if pending.is_empty() {
            break;
        }
        // a basis that grows is billed before it is built
        ensure(bytes(m, pending.len(), dim), opts.budget)?;
        let factorization: Arnoldi = arnoldi(dim, &matvec, b, m)?;
        steps = factorization.steps();
        let shifts: Vec<Complex> = pending.iter().map(|&k| zs[k]).collect();
        let candidates = factorization.shifts(&shifts)?;
        let mut worst = 0.0f64;
        for (&k, (x, _)) in pending.iter().zip(candidates) {
            let product = image(&matvec, &x, "arnoldi")?;
            // `b - (z - H) x`
            let residual: Vec<Complex> = b
                .iter()
                .zip(&x)
                .zip(&product)
                .map(|((&b, &x), &hx)| b + hx - zs[k] * x)
                .collect();
            let found = norm(&residual);
            if found <= opts.tolerance * norm_b {
                done[k] = Some((x, found));
            } else {
                worst = worst.max(found / norm_b);
            }
        }
        if done.iter().all(Option::is_some) {
            break;
        }
        // the basis cannot grow: what is left is not certified
        if factorization.residual() == 0.0 || m == max {
            return Err(Error::NotConverged {
                iterations: steps,
                residual: worst,
            });
        }
        m = max.min(m.saturating_mul(2));
    }
    let (solutions, residuals): (Vec<Vec<Complex>>, Vec<f64>) = done
        .into_iter()
        .map(|solved| solved.expect("a certified solution"))
        .unzip();
    Ok(ArnoldiResolvent {
        solutions,
        residuals,
        iterations: steps,
    })
}

/// The bytes of a round on a basis of `m` vectors: the basis, the two
/// vectors of the recursion and, a shift, the solution kept, the
/// candidate and its product, `16 dim` each; the entries, the projected
/// matrix and the copy of the elimination, `m x m` complex numbers each.
fn bytes(m: usize, shifts: usize, dim: usize) -> usize {
    vector_bytes(dim)
        .saturating_mul(m.saturating_add(2).saturating_add(shifts.saturating_mul(3)))
        .saturating_add(dense(m, m, 3))
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    use crate::testing::Rng;

    use crate::dense::eigh;
    use crate::iterative::tridiagonalize;
    use crate::testing::hermitian;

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

    /// The product by the matrix `a`.
    fn product(a: &Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
        move |x| {
            let mut y = vec![Complex::ZERO; a.nrows()];
            for (i, y_i) in y.iter_mut().enumerate() {
                for (j, &x_j) in x.iter().enumerate() {
                    *y_i += a.get(i, j) * x_j;
                }
            }
            Ok(y)
        }
    }

    /// A vector of `n` numbers of both parts in `[-0.5, 0.5)`.
    fn vector(n: usize, rng: &mut Rng) -> Vec<Complex> {
        (0..n)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect()
    }

    /// Whether every element of `a` is within `tolerance` of the one of
    /// `b`.
    fn near(a: &[Complex], b: &[Complex], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (*x - *y).abs() <= tolerance)
    }

    /// `(z - a)^-1 b` by the spectral decomposition, `a` Hermitian.
    fn spectral(a: &Matrix, b: &[Complex], z: Complex) -> Vec<Complex> {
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
    fn lu(a: &Matrix, b: &[Complex], z: Complex) -> Vec<Complex> {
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
    fn residual(a: &Matrix, b: &[Complex], z: Complex, x: &[Complex]) -> f64 {
        let hx = product(a)(x).expect("the product");
        b.iter()
            .zip(x)
            .zip(&hx)
            .map(|((&b, &x), &hx)| (b + hx - z * x).abs_sqr())
            .sum::<f64>()
            .sqrt()
    }

    /// The diagonal operator `0.1 diag(0, ..., n - 1)`.
    fn ladder(n: usize) -> Matrix {
        let mut a = Matrix::zeros(n);
        for i in 0..n {
            a.set(i, i, Complex::from(0.1 * i as f64));
        }
        a
    }

    /// A random Hermitian operator, the vector `b` and three shifts, the
    /// second one in the lower half plane.
    fn hermitian_case() -> (Matrix, Vec<Complex>, [Complex; 3]) {
        let mut rng = Rng(2026_1210);
        let a = hermitian(60, false, &mut rng);
        let b = vector(60, &mut rng);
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
        let out = arnoldi_resolvent(60, product(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        let krylov = tridiagonalize(60, &product(&a), &b, 60).expect("the Lanczos basis");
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
        let factorization = arnoldi(60, product(&a), &b, 60).expect("the factorization");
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
        let mut rng = Rng(2026_1210);
        let mut a = hermitian(60, true, &mut rng);
        for i in 0..60 {
            for j in i + 1..60 {
                let s = Complex::from(0.3 * (rng.next() - 0.5));
                a.set(i, j, a.get(i, j) + s);
                a.set(j, i, a.get(j, i) - s);
            }
        }
        let b = vector(60, &mut rng);
        let zs = [
            Complex::new(-0.4, 0.5),
            Complex::new(0.6, -0.2),
            Complex::new(0.1, 2.0),
        ];
        let out = arnoldi_resolvent(60, product(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        for (k, &z) in zs.iter().enumerate() {
            let inverse = lu(&a, &b, z);
            assert!(near(&out.solutions[k], &inverse, 1e-10), "the shift {k}");
        }
        let factorization = arnoldi(60, product(&a), &b, 60).expect("the factorization");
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
        fn block(a: &mut Matrix, rng: &mut Rng, lo: usize, hi: usize) {
            for i in lo..hi {
                for j in lo..hi {
                    a.set(i, j, Complex::new(rng.next() - 0.5, rng.next() - 0.5));
                }
            }
        }
        let mut rng = Rng(7);
        let mut a = Matrix::zeros(6);
        block(&mut a, &mut rng, 0, 3);
        block(&mut a, &mut rng, 3, 6);
        let mut b = vec![Complex::ZERO; 6];
        for x in &mut b[..3] {
            *x = Complex::new(rng.next() - 0.5, rng.next() - 0.5);
        }
        let z = Complex::new(0.3, 0.9);
        let factorization = arnoldi(6, product(&a), &b, 6).expect("the factorization");
        assert_eq!(factorization.steps(), 3);
        assert_eq!(factorization.residual(), 0.0);
        let out = arnoldi_resolvent(6, product(&a), &b, &[z], &ArnoldiOpts::default())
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
        let mut rng = Rng(7);
        let mut a = Matrix::zeros(6);
        for i in 0..3 {
            for j in 0..3 {
                a.set(i, j, Complex::new(rng.next() - 0.5, rng.next() - 0.5));
                a.set(
                    i + 3,
                    j + 3,
                    Complex::new(rng.next() - 0.5, rng.next() - 0.5),
                );
            }
        }
        let mut b = vec![Complex::ZERO; 6];
        for x in &mut b[..3] {
            *x = Complex::new(rng.next() - 0.5, rng.next() - 0.5);
        }
        let scaled = a.scale(Complex::from(1e-15));
        let z = Complex::new(0.3, 0.9).scale(1e-15);
        let factorization = arnoldi(6, product(&scaled), &b, 6).expect("the factorization");
        assert_eq!(
            factorization.steps(),
            3,
            "the scale of the operator is no breakdown"
        );
        assert_eq!(factorization.residual(), 0.0);
        let out = arnoldi_resolvent(6, product(&scaled), &b, &[z], &ArnoldiOpts::default())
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
        let out = arnoldi_resolvent(60, product(&a), &b, &zs, &ArnoldiOpts::default())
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
        let five = arnoldi(60, product(&a), &b, 5).expect("the factorization");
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
        let factorization = arnoldi(10, product(&a), &b, 10).expect("the factorization");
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
        let error = arnoldi_resolvent(10, product(&a), &b, &[z], &ArnoldiOpts::default())
            .expect_err("the true residual refuses the shift");
        assert!(
            matches!(error, Error::NotConverged { iterations: 10, residual } if residual > 1e-6),
            "{error}"
        );
    }

    /// The basis starts with eight vectors and doubles: a shift far from
    /// the spectrum is certified on the first basis, a nearer one on the
    /// second, a third on the fourth, and what was certified on a smaller
    /// basis is kept as it was computed there.
    #[test]
    fn the_basis_doubles_and_what_is_certified_early_is_kept() {
        let mut rng = Rng(2026_1211);
        let a = hermitian(40, false, &mut rng);
        let b = vector(40, &mut rng);
        let zs = [
            Complex::new(0.0, 100.0),
            Complex::new(0.0, 10.0),
            Complex::new(0.0, 5.0),
        ];
        let out = arnoldi_resolvent(40, product(&a), &b, &zs, &ArnoldiOpts::default())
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
            let alone = arnoldi_resolvent(40, product(&a), &b, &zs[k..k + 1], &opts)
                .expect("certified on the basis of that size");
            assert_eq!(alone.iterations, krylov, "the shift {k}");
            assert_eq!(out.solutions[k], alone.solutions[0], "the shift {k}");
        }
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
        let error = arnoldi_resolvent(60, product(&wide), &right, &zs[..1], &opts)
            .expect_err("three vectors certify nothing");
        assert!(
            matches!(error, Error::NotConverged { iterations: 3, residual } if residual > 1e-10),
            "{error}"
        );
        // a budget of two vectors: nothing starts
        let started = Cell::new(false);
        let counting = |x: &[Complex]| {
            started.set(true);
            product(&wide)(x)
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
        let error = arnoldi_resolvent(60, product(&wide), &right, &zs[..1], &opts)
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
        let error = arnoldi_resolvent(10, product(&ladder), &unit, &[Complex::ZERO], &opts)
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
        refused(arnoldi(0, product(&wide), &[], 4), "an empty space");
        refused(arnoldi(60, product(&wide), &right, 0), "no vector");
        refused(arnoldi(60, product(&wide), &right[..59], 4), "a short b");
        refused(arnoldi(60, product(&wide), &zero, 4), "a zero b");
        refused(arnoldi(60, product(&wide), &infinite, 4), "a b not finite");
        refused(arnoldi(60, short, &right, 4), "a short product");
        // the inputs of `arnoldi_resolvent`
        let refused = |found: Result<ArnoldiResolvent, Error>, what: &str| {
            assert!(
                matches!(found.expect_err(what), Error::InvalidInput(_)),
                "{what}"
            )
        };
        refused(
            arnoldi_resolvent(0, product(&wide), &[], &zs, &opts),
            "an empty space",
        );
        refused(
            arnoldi_resolvent(60, product(&wide), &right[..59], &zs, &opts),
            "a short b",
        );
        refused(
            arnoldi_resolvent(60, product(&wide), &zero, &zs, &opts),
            "a zero b",
        );
        let nowhere = [Complex::new(0.0, f64::INFINITY)];
        refused(
            arnoldi_resolvent(60, product(&wide), &right, &nowhere, &opts),
            "a z not finite",
        );
        let opts = ArnoldiOpts {
            tolerance: 0.0,
            ..ArnoldiOpts::default()
        };
        refused(
            arnoldi_resolvent(60, product(&wide), &right, &zs, &opts),
            "the tolerance",
        );
    }

    /// The solution `y` of `(z I - H) y = rhs e_1` by the Gauss-Jordan
    /// elimination with partial pivoting on the whole matrix, whatever its
    /// form: the reference of `solve_shifted`, which uses the Hessenberg
    /// form of `H`.
    fn gauss_jordan(h: &Matrix, z: Complex, rhs: Complex) -> Result<Vec<Complex>, Error> {
        let k = h.nrows();
        let mut work = Matrix::zeros_shape(k, k);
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
        let raw = work.raw_mut();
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
        let mut rng = Rng(0x5A17F);
        for &k in &[1usize, 2, 3, 7, 16, 60] {
            let mut h = Matrix::zeros_shape(k, k);
            for row in 0..k {
                for column in row.saturating_sub(1)..k {
                    h.set(
                        row,
                        column,
                        Complex::new(rng.next() - 0.5, rng.next() - 0.5),
                    );
                }
            }
            let rhs = Complex::new(rng.next() - 0.5, rng.next() - 0.5);
            for shift in 0..8u32 {
                let z = Complex::new(
                    2.0 * f64::from(shift) - 8.0 + 0.125 * rng.next(),
                    -1.0 + 0.25 * rng.next(),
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
            let mut h = Matrix::zeros_shape(2, 2);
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
        let mut h = Matrix::zeros_shape(2, 2);
        for (at, value) in [(0, 1.0), (1, 1.0), (3, 2.0)] {
            h.set(at / 2, at % 2, Complex::from(value));
        }
        assert!(matches!(
            solve_shifted(&h, Complex::ONE, Complex::ONE),
            Err(Error::InvalidInput(_))
        ));
    }
}
