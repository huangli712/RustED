//
// Project : RustED (风荷)
// File    : src/krylov/arnoldi_resolvent.rs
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

use crate::budget::{dense, ensure};
use crate::krylov::arnoldi::arnoldi;
use crate::krylov::product::image;
use crate::krylov::workspace::vector_bytes;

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
