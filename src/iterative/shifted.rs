//
// Project : RustED (风荷)
// File    : src/iterative/shifted.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the shifted solves `(z - H) x = b` certified by their true residuals,
//           on the Arnoldi factorization of `H`
//

use fir::complex::Complex;

use crate::budget::DENSE_BUDGET;
use crate::error::Error;
use crate::iterative::arnoldi::Arnoldi;

use crate::budget::{dense, ensure};
use crate::iterative::arnoldi::arnoldi;
use crate::iterative::krylov::{image, vector_bytes};
use crate::vector::norm;

/// The number of Krylov vectors the shifted solves start with.
const START: usize = 8;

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
    use super::*;

    use crate::testing::Rng;
    use crate::testing::product_by;

    use crate::dense::eigh;
    use crate::testing::hermitian;

    use crate::dense::Matrix;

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
