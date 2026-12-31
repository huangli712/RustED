//
// Project : RustED (风荷)
// File    : src/krylov/shifted.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of a linear operator on the Krylov space of its
//           Arnoldi factorization: the systems on the shifted energies solved
//           at once
//

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::error::Error;
use crate::krylov::arnoldi::Arnoldi;

use crate::budget::VECTOR_BUDGET;
use crate::krylov::workspace::START;

use crate::budget::{dense_bytes, ensure};
use crate::krylov::arnoldi::arnoldi;
use crate::krylov::product::{check_space, check_start, image};
use crate::krylov::workspace::vector_bytes;

/// The solutions of the shifted systems and what certifies them.
#[derive(Clone, Debug)]
pub struct Solved {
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
    /// A `krylov` of `0`, a `tolerance` of `1e-10` and the `VECTOR_BUDGET`.
    fn default() -> Self {
        ArnoldiOpts {
            krylov: 0,
            tolerance: 1e-10,
            budget: VECTOR_BUDGET,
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
) -> Result<Solved, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    check_space("arnoldi", dim)?;
    check_start("arnoldi", dim, b)?;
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
    let norm_b = slice_norm(b);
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
        let candidates = factorization.solve(&shifts)?;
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
            let found = slice_norm(&residual);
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
        if factorization.terminal() == 0.0 || m == max {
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
    Ok(Solved {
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
        .saturating_add(dense_bytes(m, m, 3))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    use fir::linalg::DenseMat;
    use fir::rng::{Rng, Xorshift64};

    use crate::krylov::arnoldi::arnoldi;

    use crate::krylov::arnoldi::tests::{hermitian_case, ladder, lu, residual, spectral};
    use crate::krylov::tridiagonalize;
    use crate::testing::{hermitian, product_by, random, slices_close};

    /// Refused: too few vectors on a wide spectrum, a budget too small
    /// for the first basis (nothing starts), a budget that stops the
    /// basis short of the certificate, a shift on a Ritz value, and the
    /// inputs of `arnoldi_resolvent`.
    #[test]
    fn unusable_budgets_and_shifts_are_refused() {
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
        // the inputs of `arnoldi_resolvent`
        let zero = vec![Complex::ZERO; 60];
        let mut infinite = right.clone();
        infinite[3] = Complex::new(f64::NAN, 0.0);
        let refused = |found: Result<Solved, Error>, what: &str| {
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
        refused(
            arnoldi_resolvent(60, product_by(&wide), &infinite, &zs, &opts),
            "a b not finite",
        );
    }

    /// The solutions of the shifted solves on a Hermitian operator are
    /// those of the Lanczos path and of the spectral decomposition.
    #[test]
    fn the_solutions_agree_with_the_lanczos_path_and_the_inverse() {
        let (a, b, zs) = hermitian_case();
        let out = arnoldi_resolvent(60, product_by(&a), &b, &zs, &ArnoldiOpts::default())
            .expect("the shifted solves");
        let krylov = tridiagonalize(60, &product_by(&a), &b, 60).expect("the Lanczos basis");
        let lanczos = krylov.resolvents(&zs).expect("the Lanczos resolvents");
        for (k, &z) in zs.iter().enumerate() {
            let inverse = spectral(&a, &b, z);
            assert!(
                slices_close(&out.solutions[k], &inverse, 1e-12),
                "the inverse, the shift {k}"
            );
            assert!(
                slices_close(&out.solutions[k], &lanczos[k], 1e-12),
                "Lanczos, the shift {k}"
            );
        }
    }

    /// The operator `H + 0.3 S`, `S` real and antisymmetric, is not
    /// Hermitian: the solutions are those of the LU decomposition of
    /// the dense system.
    #[test]
    fn the_solutions_of_a_non_hermitian_operator_agree_with_the_inverse() {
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
            assert!(
                slices_close(&out.solutions[k], &inverse, 1e-10),
                "the shift {k}"
            );
        }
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

    /// A vector of an invariant subspace of three dimensions: the
    /// solution is the exact one and its true residual is zero.
    #[test]
    fn an_invariant_subspace_is_solved_exactly() {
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
        let out = arnoldi_resolvent(6, product_by(&a), &b, &[z], &ArnoldiOpts::default())
            .expect("the shifted solve");
        assert_eq!(out.iterations, 3);
        let inverse = lu(&a, &b, z);
        assert!(slices_close(&out.solutions[0], &inverse, 1e-14));
        assert!(
            out.residuals[0] <= 1e-14,
            "the true residual {}",
            out.residuals[0]
        );
    }

    /// The breakdown is relative to the scale of the operator: the same
    /// operator scaled by `1e-15` is solved exactly as well.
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
        let out = arnoldi_resolvent(6, product_by(&scaled), &b, &[z], &ArnoldiOpts::default())
            .expect("the shifted solve");
        let inverse = lu(&scaled, &b, z);
        let size = inverse.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        assert!(
            slices_close(&out.solutions[0], &inverse, 1e-12 * size),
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
            .solve(&zs[1..2])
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
        assert_eq!(factorization.terminal(), 0.0);
        let (x, announced) = factorization
            .solve(&[z])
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
            assert!(
                slices_close(&out.solutions[k], &inverse, bound),
                "the shift {k}"
            );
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
