//
// Project : RustED (风荷)
// File    : src/linalg/iterative/resolvent.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of a Hermitian operator by the Lanczos
//           tridiagonalization, with certified solutions
//

use crate::capacity::DENSE_BUDGET;
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::{Krylov, Product};

use crate::capacity::ensure;
use crate::linalg::{norm, tridiagonalize};

/// The number of Krylov vectors the resolvent starts with.
const START: usize = 8;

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
    /// A `krylov` of `0`, a `tolerance` of `1e-10` and the `DENSE_BUDGET`.
    fn default() -> Self {
        ResolventOpts {
            krylov: 0,
            tolerance: 1e-10,
            budget: DENSE_BUDGET,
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
/// `opts.tolerance` times its norm, in either half plane.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, a `b` of another
/// length than `dim`, a `tolerance` that is not finite and positive and
/// a `z` that is not finite or lies on the real axis;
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
    if b.len() != dim {
        return Err(Error::InvalidInput(format!(
            "resolvent: the right-hand side has {} elements on a space of dimension {dim}",
            b.len()
        )));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "resolvent: the tolerance must be finite and positive, got {}",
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
    solve(&matvec, b, zs, opts.tolerance, max)
}

/// The bytes of one vector of the dimension `dim`.
fn vector_bytes(dim: usize) -> usize {
    dim.saturating_mul(size_of::<Complex>())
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
/// closeness of two successive approximations is no criterion. A zero
/// `b` has the zero solution.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, `max = 0`, a
/// `tolerance` that is not finite and positive and a `z` that is not
/// finite or lies on the real axis; `Error::NotConverged`, with
/// the largest relative bound left, when a `z` is still uncertified on a
/// basis that cannot grow: `max` vectors, the whole space, or the
/// invariant subspace of `b`; the errors of the product and of the
/// eigendecompositions pass on.
pub(crate) fn solve(
    matvec: &Product,
    b: &[Complex],
    zs: &[Complex],
    tolerance: f64,
    max: usize,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = b.len();
    if dim == 0 || max == 0 {
        return Err(Error::InvalidInput(
            "resolvent: an empty space or no Krylov vector".to_owned(),
        ));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "resolvent: the tolerance must be finite and positive, got {tolerance}"
        )));
    }
    for z in zs {
        if !z.is_finite() || z.im == 0.0 {
            return Err(Error::InvalidInput(format!(
                "resolvent: the shift {z} is not finite or lies on the real axis"
            )));
        }
    }
    // a zero right-hand side has the zero solution
    if norm(b) == 0.0 {
        return Ok(zs.iter().map(|_| vec![Complex::ZERO; dim]).collect());
    }
    let cap = max.min(dim);
    let mut done: Vec<Option<Vec<Complex>>> = zs.iter().map(|_| None).collect();
    let mut m = START.min(cap);
    loop {
        let krylov: Krylov = tridiagonalize(dim, matvec, b, m)?;
        let pending: Vec<usize> = (0..zs.len()).filter(|k| done[*k].is_none()).collect();
        let shifts: Vec<Complex> = pending.iter().map(|&k| zs[k]).collect();
        let candidates = krylov.resolvents(&shifts)?;
        let mut worst: f64 = 0.0;
        for (k, x) in pending.iter().zip(candidates) {
            let product = matvec(&x)?;
            // `b - (z - H) x`, its norm over `|Im z|` bounds the error
            let residual: Vec<Complex> = b
                .iter()
                .zip(&x)
                .zip(&product)
                .map(|((&b, &x), &hx)| b + hx - zs[*k] * x)
                .collect();
            let bound = norm(&residual) / zs[*k].im.abs();
            if bound <= tolerance * norm(&x) {
                done[*k] = Some(x);
            } else {
                worst = worst.max(bound / norm(&x).max(f64::MIN_POSITIVE));
            }
        }
        if done.iter().all(Option::is_some) {
            return Ok(done
                .into_iter()
                .map(|s| s.expect("a certified solution"))
                .collect());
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

    use crate::linalg::Matrix;
    use crate::testing::Rng;

    use crate::linalg::eigh;
    use crate::testing::hermitian;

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

    /// `(z - A)^-1 b` by the dense spectral decomposition.
    fn dense(a: &Matrix, b: &[Complex], z: Complex) -> Vec<Complex> {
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
    fn residual(a: &Matrix, b: &[Complex], z: Complex, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|r| {
                let row: Complex = (0..a.ncols()).map(|c| a.get(r, c) * x[c]).sum();
                b[r] + row - z * x[r]
            })
            .collect()
    }

    /// The largest distance of the values `found` to `expected`,
    /// relative to the largest expected value.
    fn gap(found: &[Complex], expected: &[Complex]) -> f64 {
        let scale = expected
            .iter()
            .map(|z| z.abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
            / scale
    }

    /// A random vector.
    fn random(n: usize, rng: &mut Rng) -> Vec<Complex> {
        (0..n)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect()
    }

    /// A matrix of a wide spectrum, `60` by `60`, and a right-hand side.
    fn wide() -> (Matrix, Vec<Complex>) {
        let mut rng = Rng(2026_1209);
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
            resolvent(60, product(&a), &b, &zs, &ResolventOpts::default()).expect("resolvent");
        assert_eq!(solved.len(), zs.len());
        for (x, &z) in solved.iter().zip(&zs) {
            assert!(gap(x, &dense(&a, &b, z)) < 1e-12, "z = {z}");
            let bound = norm(&residual(&a, &b, z, x)) / z.im.abs();
            assert!(bound <= 1e-10 * norm(x), "z = {z}: {bound}");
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
                    resolvent(60, product(&a), &b, &zs, &opts),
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
                resolvent(n, product(&a), b, zs, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        // a budget of two vectors
        let opts = ResolventOpts {
            budget: 2 * vector,
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product(&a), &b, &z, &opts),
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
            resolvent(n, product(&a), &b, &z, &opts),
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
        let mut rng = Rng(31);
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
            let solved = resolvent(n, product(&a), &b, &zs, &opts).expect("resolvent");
            for (x, y) in solved.iter().zip(&exact) {
                assert!(gap(x, y) < 1e-12, "krylov = {krylov}");
            }
        }
        // a budget of six vectors holds fewer than the basis starts with
        let opts = ResolventOpts {
            budget: 6 * vector_bytes(n),
            ..ResolventOpts::default()
        };
        assert!(matches!(
            resolvent(n, product(&a), &b, &zs, &opts),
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
            resolvent(n, product(&a), &b, &zs, &opts),
            Err(Error::NotConverged { iterations: 8, .. })
        ));
    }
}
