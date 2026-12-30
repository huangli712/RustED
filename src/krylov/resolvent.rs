//
// Project : RustED (风荷)
// File    : src/krylov/resolvent.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of a Hermitian operator by the Lanczos
//           tridiagonalization, with certified solutions
//

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::error::Error;
use crate::krylov::{LanczosBasis, Product};

use crate::budget::VECTOR_BUDGET;
use crate::krylov::workspace::START;

use crate::budget::ensure;
use crate::krylov::product::image;
use crate::krylov::tridiagonalize;
use crate::krylov::workspace::vector_bytes;

/// The options of the resolvent.
#[derive(Clone, Copy, Debug)]
pub struct ResolventOpts {
    /// The largest number of Krylov vectors, the dimension of the space
    /// at most. `0` leaves it to the budget: the basis doubles from `8`
    /// vectors up to what the budget holds.
    pub krylov: usize,

    /// The relative error a solution is certified to: the bound of its
    /// error, its residual over `|Im z|`, is at most this times the norm
    /// of the solution.
    pub tolerance: f64,

    /// The bytes the Krylov basis may take, one vector of `dim` complex
    /// numbers, `16 dim` bytes, per Krylov vector.
    pub budget: usize,
}

impl Default for ResolventOpts {
    /// A `krylov` of `0`, a `tolerance` of `1e-10` and the `VECTOR_BUDGET`.
    fn default() -> Self {
        ResolventOpts {
            krylov: 0,
            tolerance: 1e-10,
            budget: VECTOR_BUDGET,
        }
    }
}

/// `(z - H)^-1 b` for every `z` of `zs`, in their order: `H` a Hermitian
/// operator on the space of the dimension `dim`, given by its product
/// `matvec(x) = H x`. One Krylov basis of `b` serves every `z`; it
/// starts with `8` vectors, the dimension of the space at most, and
/// doubles up to `opts.krylov` vectors, or up to what `opts.budget`
/// holds when `opts.krylov` is `0`, `opts.budget / (16 dim)` vectors. A
/// solution is returned once its true residual bounds its error by
/// `opts.tolerance` times its norm, in either half plane. A `b` that is
/// zero has the zero solution.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `b` of another length than `dim`
/// or not finite, a `tolerance` that is not finite and positive, a
/// `z` that is not finite or lies on the real axis and a `matvec` that
/// returns a vector of another length than its argument;
/// `Error::CapacityExceeded` when the budget holds fewer vectors than
/// the basis starts with, before anything is allocated;
/// `Error::NotConverged`, with the size of the basis and the largest
/// relative bound left, when a `z` is not certified on a basis that
/// cannot grow; the errors of the product pass on.
pub fn resolvent<F>(
    dim: usize,
    matvec: F,
    b: &[Complex],
    zs: &[Complex],
    opts: &ResolventOpts,
) -> Result<Vec<Vec<Complex>>, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    let max = basis_limit("resolvent", dim, b, opts)?;
    // a zero right-hand side has the zero solution
    if slice_norm(b) == 0.0 {
        return Ok(zs.iter().map(|_| vec![Complex::ZERO; dim]).collect());
    }
    solve_with("resolvent", &matvec, b, zs, opts.tolerance, max, solutions)
}

/// What `solve_with` hands on once every `z` is certified: the
/// solutions, in the order of the `zs`.
fn solutions(
    _: &LanczosBasis,
    done: Vec<Option<Vec<Complex>>>,
) -> Result<Vec<Vec<Complex>>, Error> {
    Ok(done
        .into_iter()
        .map(|s| s.expect("a certified solution"))
        .collect())
}

/// The spectral measure of the Krylov space of `b` that certifies the
/// solutions of `resolvent` at the `zs`: `(theta, weights)`, the
/// eigenvalues of the Jacobi matrix of the space with the weights
/// `|b|^2 |<e_1, v_i>|^2`, of sum `|b|^2`; none for a `b` that is zero.
/// The Lorentzian spectrum `-(1 / pi) Im <b| (z - H)^-1 |b>` at
/// `z = omega + i eta` is the sum of the lines `weights_j L_eta(omega -
/// theta_j)` over that measure, so that another line shape takes the
/// same sum with its own line.
///
/// # Errors
/// Returns what `resolvent` returns, under the name of this entry.
pub(crate) fn spectral_measure<F>(
    dim: usize,
    matvec: F,
    b: &[Complex],
    zs: &[Complex],
    opts: &ResolventOpts,
) -> Result<(Vec<f64>, Vec<f64>), Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    let caller = "spectral_measure";
    let max = basis_limit(caller, dim, b, opts)?;
    if slice_norm(b) == 0.0 {
        return Ok((Vec::new(), Vec::new()));
    }
    solve_with(caller, &matvec, b, zs, opts.tolerance, max, |krylov, _| {
        krylov.spectral_measure()
    })
}

/// The largest number of Krylov vectors the basis of `b` may hold, the
/// basis it starts with admitted within the `opts.budget` before anything
/// is allocated: `opts.krylov` vectors, the dimension of the space at
/// most, and what the budget holds, `opts.budget / (16 dim)` vectors,
/// when `opts.krylov` is `0`. The `caller` names the entry in the errors.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `b` of another length than `dim`
/// or not finite, and for a `tolerance` that is not finite or positive;
/// `Error::CapacityExceeded` when the budget holds fewer vectors than
/// the basis starts with, before anything is allocated.
fn basis_limit(
    caller: &str,
    dim: usize,
    b: &[Complex],
    opts: &ResolventOpts,
) -> Result<usize, Error> {
    if b.len() != dim {
        return Err(Error::InvalidInput(format!(
            "{caller}: the right-hand side has {} elements on a space of dimension {dim}",
            b.len()
        )));
    }
    if b.iter().any(|z| !z.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the right-hand side is not finite"
        )));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the tolerance must be finite and positive, got {}",
            opts.tolerance
        )));
    }
    // the basis starts with `START` vectors, fewer under a smaller fixed
    // `krylov` or on a smaller space; it never exceeds what the budget
    // holds
    let held = if dim == 0 {
        0
    } else {
        opts.budget / vector_bytes(dim)
    };
    let cap = held.min(dim);
    let max = if opts.krylov == 0 {
        cap
    } else {
        opts.krylov.min(cap)
    };
    let first = if opts.krylov == 0 { START } else { opts.krylov }.min(dim);
    ensure(first * vector_bytes(dim), opts.budget)?;
    Ok(max)
}

/// The solutions of `(z - H) x = b` for every `z` of `zs`, `H` given by
/// its product `matvec(x) = H x`: the Lanczos tridiagonalization of the
/// Krylov space of `b`, from `START` vectors doubled up to `max` (the
/// dimension of the space at most), shared by every `z`. Every `z` lies
/// off the real axis: `|(z - H)^-1| = 1 / min_j |z - E_j| <= 1 /
/// |Im z|`, so the true residual bounds the error,
/// `|x - x_m| <= |b - (z - H) x_m| / |Im z|`, computed with one more
/// product per `z` at every size of the basis. A `z` is accepted once
/// the bound is at most `tolerance` times the norm of its solution; the
/// closeness of two successive approximations is no criterion. The
/// `caller` names the entry in the errors.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, no Krylov vector,
/// a `tolerance` that is not finite and positive and a `z` that is not
/// finite or lies on the real axis;
/// `Error::NotConverged`, with the largest relative bound left, when a
/// `z` is still uncertified on a basis that cannot grow: `max` vectors, the whole space, or the
/// invariant subspace of `b`; the errors of the product and of the
/// eigendecompositions pass on. Once every `z` is certified, `finish`
/// reads the basis and what each `z` solved to; `b` is not zero.
fn solve_with<R>(
    caller: &str,
    matvec: &Product,
    b: &[Complex],
    zs: &[Complex],
    tolerance: f64,
    max: usize,
    finish: impl FnOnce(&LanczosBasis, Vec<Option<Vec<Complex>>>) -> Result<R, Error>,
) -> Result<R, Error> {
    let dim = b.len();
    if dim == 0 || max == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: an empty space or no Krylov vector"
        )));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the tolerance must be finite and positive, got {tolerance}"
        )));
    }
    for z in zs {
        if !z.is_finite() || z.im == 0.0 {
            return Err(Error::InvalidInput(format!(
                "{caller}: the shift {z} is not finite or lies on the real axis"
            )));
        }
    }
    let cap = max.min(dim);
    let mut done: Vec<Option<Vec<Complex>>> = zs.iter().map(|_| None).collect();
    let mut m = START.min(cap);
    loop {
        let krylov: LanczosBasis = tridiagonalize(dim, matvec, b, m)?;
        let pending: Vec<usize> = (0..zs.len()).filter(|k| done[*k].is_none()).collect();
        let shifts: Vec<Complex> = pending.iter().map(|&k| zs[k]).collect();
        let candidates = krylov.resolvents(&shifts)?;
        let mut worst: f64 = 0.0;
        for (k, x) in pending.iter().zip(candidates) {
            let product = image(matvec, &x, caller)?;
            // `b - (z - H) x`, its norm over `|Im z|` bounds the error
            let residual: Vec<Complex> = b
                .iter()
                .zip(&x)
                .zip(&product)
                .map(|((&b, &x), &hx)| b + hx - zs[*k] * x)
                .collect();
            let bound = slice_norm(&residual) / zs[*k].im.abs();
            if bound <= tolerance * slice_norm(&x) {
                done[*k] = Some(x);
            } else {
                worst = worst.max(bound / slice_norm(&x).max(f64::MIN_POSITIVE));
            }
        }
        if done.iter().all(Option::is_some) {
            return finish(&krylov, done);
        }
        // the basis cannot grow: what is left is not certified
        if krylov.invariant() || m == cap {
            return Err(Error::NotConverged {
                iterations: m,
                residual: worst,
            });
        }
        m = cap.min(m.saturating_mul(2));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;
    use fir::rng::Xorshift64;

    use fir::math::max_abs_diff_rel;

    /// The solutions on the certified basis, as `resolvent` returns
    /// them, a zero right-hand side having the zero solution.
    fn solve(
        matvec: &Product,
        b: &[Complex],
        zs: &[Complex],
        tolerance: f64,
        max: usize,
    ) -> Result<Vec<Vec<Complex>>, Error> {
        if slice_norm(b) == 0.0 {
            return Ok(zs.iter().map(|_| vec![Complex::ZERO; b.len()]).collect());
        }
        solve_with("resolvent", matvec, b, zs, tolerance, max, solutions)
    }

    use crate::dense::eigh;
    use crate::testing::{hermitian, product_by, random};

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
        let found = resolvent(2, matvec, &b, &[z], &ResolventOpts::default());
        let Err(err) = found else {
            panic!("certified by an empty product");
        };
        let Error::InvalidInput(text) = err else {
            panic!("refused by {err:?}")
        };
        assert_eq!(
            text,
            "resolvent: the product returns 0 elements on a space of dimension 2"
        );
    }

    /// `(z - A)^-1 b` by the dense spectral decomposition.
    fn dense(a: &DenseMat, b: &[Complex], z: Complex) -> Vec<Complex> {
        let (values, vectors) = eigh(a).expect("eigh");
        let n = a.nrows();
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|i| {
                        let overlap: Complex =
                            (0..n).map(|c| vectors.get(c, i).conj() * b[c]).sum();
                        vectors.get(r, i) * overlap / (z - Complex::from(values[i]))
                    })
                    .sum()
            })
            .collect()
    }

    /// `b - (z - A) x`.
    fn residual(a: &DenseMat, b: &[Complex], z: Complex, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|r| {
                let row: Complex = (0..a.ncols()).map(|c| a.get(r, c) * x[c]).sum();
                b[r] + row - z * x[r]
            })
            .collect()
    }

    /// A matrix of a wide spectrum, `60` by `60`, and a right-hand side.
    fn wide() -> (DenseMat, Vec<Complex>) {
        let mut rng = Xorshift64::new(2026_1209);
        let a = hermitian(60, false, &mut rng);
        let b = random(60, &mut rng);
        (a, b)
    }

    /// The solutions in both half planes are those of the dense spectral
    /// decomposition, and the certificate holds.
    #[test]
    fn both_half_planes_are_solved() {
        let (a, b) = wide();
        let zs = [
            Complex::new(-3.0, 0.4),
            Complex::new(2.5, 0.02),
            Complex::new(0.3, -0.5),
            Complex::new(-1.0, -1.0),
        ];
        let solved =
            resolvent(60, product_by(&a), &b, &zs, &ResolventOpts::default()).expect("resolvent");
        assert_eq!(solved.len(), zs.len());
        for (x, &z) in solved.iter().zip(&zs) {
            assert!(max_abs_diff_rel(x, &dense(&a, &b, z)) < 1e-12, "z = {z}");
            let bound = slice_norm(&residual(&a, &b, z, x)) / z.im.abs();
            assert!(bound <= 1e-10 * slice_norm(x), "z = {z}: {bound}");
        }
    }

    /// Three vectors certify nothing on a wide spectrum, in either half
    /// plane: the bound of a shift below the real axis is positive.
    #[test]
    fn a_small_basis_certifies_nothing_in_either_half_plane() {
        let (a, b) = wide();
        let opts = ResolventOpts {
            krylov: 3,
            ..ResolventOpts::default()
        };
        for sign in [1.0, -1.0] {
            let zs = [Complex::new(0.4, 0.3 * sign)];
            assert!(
                matches!(
                    resolvent(60, product_by(&a), &b, &zs, &opts),
                    Err(Error::NotConverged {
                        iterations: 3,
                        residual
                    }) if residual > 0.0
                ),
                "sign = {sign}"
            );
        }
    }

    /// What cannot be solved is refused: a shift on the real axis or not
    /// finite, a tolerance that is not positive, a right-hand side of
    /// another length, an empty space, and a budget that holds fewer
    /// vectors than the basis starts with.
    #[test]
    fn what_cannot_be_solved_is_refused() {
        let (a, b) = wide();
        let n = b.len();
        let vector = vector_bytes(n);
        let z = [Complex::new(0.5, 0.2)];
        for (b, zs, opts) in [
            (
                b.as_slice(),
                [Complex::new(0.5, 0.0)].as_slice(),
                ResolventOpts::default(),
            ),
            (
                b.as_slice(),
                [Complex::new(f64::NAN, 0.2)].as_slice(),
                ResolventOpts::default(),
            ),
            (
                b.as_slice(),
                [Complex::new(f64::INFINITY, -0.2)].as_slice(),
                ResolventOpts::default(),
            ),
            (
                b.as_slice(),
                z.as_slice(),
                ResolventOpts {
                    tolerance: 0.0,
                    ..ResolventOpts::default()
                },
            ),
            (
                b.as_slice(),
                z.as_slice(),
                ResolventOpts {
                    tolerance: f64::NAN,
                    ..ResolventOpts::default()
                },
            ),
            (&b[..n - 1], z.as_slice(), ResolventOpts::default()),
            ([].as_slice(), [].as_slice(), ResolventOpts::default()),
        ] {
            assert!(matches!(
                resolvent(n, product_by(&a), b, zs, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        // a budget of two vectors
        let opts = ResolventOpts {
            budget: 2 * vector,
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product_by(&a), &b, &z, &opts),
            Err(Error::CapacityExceeded {
                requested,
                limit
            }) if requested == 8 * vector && limit == 2 * vector
        ));
        let opts = ResolventOpts {
            krylov: 3,
            budget: 2 * vector,
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product_by(&a), &b, &z, &opts),
            Err(Error::CapacityExceeded {
                requested,
                limit
            }) if requested == 3 * vector && limit == 2 * vector
        ));
        // the errors of the product pass on
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5,
            })
        };
        assert!(matches!(
            resolvent(n, failing, &b, &z, &ResolventOpts::default()),
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5
            })
        ));
    }

    /// The budget bounds the basis: with a budget of the whole space the
    /// solutions are exact, whatever `krylov` asks above it; a budget
    /// that holds fewer vectors than the basis starts with is refused;
    /// what is not certified on the basis of the size of the budget is
    /// an error.
    #[test]
    fn the_budget_and_the_option_bound_the_basis() {
        let mut rng = Xorshift64::new(31);
        let n = 12;
        let a = hermitian(n, false, &mut rng);
        let b = random(n, &mut rng);
        let zs = [Complex::new(0.4, 0.3), Complex::new(-0.6, -0.2)];
        let exact: Vec<Vec<Complex>> = zs.iter().map(|&z| dense(&a, &b, z)).collect();
        let whole = ResolventOpts {
            budget: n * vector_bytes(n),
            ..ResolventOpts::default()
        };
        for (krylov, budget) in [(0, whole.budget), (n, whole.budget), (50, whole.budget)] {
            let opts = ResolventOpts {
                krylov,
                budget,
                ..ResolventOpts::default()
            };
            let solved = resolvent(n, product_by(&a), &b, &zs, &opts).expect("resolvent");
            for (x, y) in solved.iter().zip(&exact) {
                assert!(max_abs_diff_rel(x, y) < 1e-12, "krylov = {krylov}");
            }
        }
        // a budget of six vectors holds fewer than the basis starts with
        let opts = ResolventOpts {
            budget: 6 * vector_bytes(n),
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product_by(&a), &b, &zs, &opts),
            Err(Error::CapacityExceeded {
                requested,
                limit
            }) if requested == 8 * vector_bytes(n) && limit == 6 * vector_bytes(n)
        ));
        // a budget of eight vectors: what a tolerance out of reach leaves
        // is not certified on a basis that cannot grow past that size
        let opts = ResolventOpts {
            budget: 8 * vector_bytes(n),
            tolerance: 1e-20,
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product_by(&a), &b, &zs, &opts),
            Err(Error::NotConverged { iterations: 8, .. })
        ));
    }
    /// With `max` the dimension of the space every shift is solved: the
    /// solutions are those of the dense spectral decomposition.
    #[test]
    fn a_complete_basis_solves_every_shift() {
        let mut rng = Xorshift64::new(2026_1206);
        let zs = [
            Complex::new(1.3, 0.4),
            Complex::new(-0.7, 0.05),
            Complex::new(2.2, 2.0),
        ];
        for (n, real) in [(12, true), (20, false)] {
            let a = hermitian(n, real, &mut rng);
            let b = random(n, &mut rng);
            let matvec = product_by(&a);
            let solved = solve(&matvec, &b, &zs, 1e-12, n).expect("solve");
            assert_eq!(solved.len(), zs.len());
            for (x, &z) in solved.iter().zip(&zs) {
                assert!(
                    max_abs_diff_rel(x, &dense(&a, &b, z)) < 1e-12,
                    "n = {n}, z = {z}"
                );
            }
        }
    }

    /// The certificate holds: the error of a solution is at most its
    /// residual over `Im z`, which is at most the tolerance times the
    /// norm of the solution.
    #[test]
    fn the_certificate_bounds_the_error() {
        let mut rng = Xorshift64::new(77);
        let n = 24;
        let a = hermitian(n, false, &mut rng);
        let b = random(n, &mut rng);
        let gamma = 0.3;
        let zs: Vec<Complex> = [-2.0, -0.5, 0.0, 1.1, 3.0]
            .iter()
            .map(|&re| Complex::new(re, gamma))
            .collect();
        let matvec = product_by(&a);
        let solved = solve(&matvec, &b, &zs, 1e-6, n).expect("solve");
        for (x, &z) in solved.iter().zip(&zs) {
            let expected = dense(&a, &b, z);
            let error = max_abs_diff_rel(x, &expected) * slice_norm(&expected);
            // the residual of the solution, taken again by its definition
            let bound = slice_norm(&residual(&a, &b, z, x)) / gamma;
            assert!(
                error <= bound + 1e-12 * slice_norm(&expected),
                "z = {z}: {error} vs {bound}"
            );
            assert!(bound <= 1e-6 * slice_norm(x), "z = {z}");
        }
    }

    /// A start vector in an invariant subspace is solved by one vector;
    /// a zero right-hand side has the zero solution.
    #[test]
    fn an_eigenstate_is_solved_by_one_vector() {
        let mut rng = Xorshift64::new(5);
        let n = 16;
        let a = hermitian(n, true, &mut rng);
        let (values, vectors) = eigh(&a).expect("eigh");
        let b: Vec<Complex> = (0..n).map(|r| vectors.get(r, 3)).collect();
        let z = Complex::new(0.9, 0.2);
        let matvec = product_by(&a);
        let solved = solve(&matvec, &b, &[z], 1e-12, n).expect("solve");
        let expected: Vec<Complex> = b
            .iter()
            .map(|x| *x / (z - Complex::from(values[3])))
            .collect();
        assert!(max_abs_diff_rel(&solved[0], &expected) < 1e-12);
        let zero = solve(&matvec, &vec![Complex::ZERO; n], &[z], 1e-12, n).expect("solve");
        assert!(zero[0].iter().all(|x| *x == Complex::ZERO));
    }

    /// A tolerance no rounding reaches is not certified on a basis that
    /// cannot grow: `NotConverged` carries the size of the basis and the
    /// bound left; a cap below the dimension ends the same way, and the
    /// error of the product passes on.
    #[test]
    fn what_is_not_certified_is_an_error() {
        let mut rng = Xorshift64::new(9);
        let n = 16;
        let a = hermitian(n, false, &mut rng);
        let b = random(n, &mut rng);
        let zs = [Complex::new(0.4, 0.3)];
        let matvec = product_by(&a);
        assert!(matches!(
            solve(&matvec, &b, &zs, 1e-20, n),
            Err(Error::NotConverged {
                iterations,
                residual
            }) if iterations == n && residual > 0.0
        ));
        assert!(matches!(
            solve(&matvec, &b, &zs, 1e-14, 2),
            Err(Error::NotConverged {
                iterations,
                residual
            }) if iterations == 2 && residual > 0.0
        ));
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5,
            })
        };
        assert!(matches!(
            solve(&failing, &b, &zs, 1e-6, 4),
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5
            })
        ));
    }

    /// Asked directly, the solver refuses no Krylov vector, a tolerance
    /// that is not positive or not a number, a shift on the real axis and
    /// a shift that is not finite; through the public entry a `krylov`
    /// of zero is the whole space, not an error.
    #[test]
    fn what_the_solver_refuses_before_it_starts() {
        let mut rng = Xorshift64::new(11);
        let a = hermitian(6, true, &mut rng);
        let b = random(6, &mut rng);
        let z = [Complex::new(0.5, 0.2)];
        let matvec = product_by(&a);
        for (zs, tolerance, max) in [
            (z, 1e-6, 0),
            (z, 0.0, 6),
            (z, f64::NAN, 6),
            ([Complex::new(0.5, 0.0)], 1e-6, 6),
            ([Complex::new(f64::INFINITY, 0.2)], 1e-6, 6),
        ] {
            assert!(matches!(
                solve(&matvec, &b, &zs, tolerance, max),
                Err(Error::InvalidInput(_))
            ));
        }
        // a right-hand side that is not finite is refused by the entries
        let mut bad = b.clone();
        bad[2] = Complex::new(f64::NAN, 0.0);
        let opts = ResolventOpts::default();
        for found in [
            resolvent(6, &matvec, &bad, &z, &opts).map(|_| ()),
            spectral_measure(6, &matvec, &bad, &z, &opts).map(|_| ()),
        ] {
            let Err(Error::InvalidInput(message)) = found else {
                panic!("a right-hand side that is not finite was accepted");
            };
            assert!(
                message.ends_with(": the right-hand side is not finite"),
                "{message}"
            );
        }
    }
}
