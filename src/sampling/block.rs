//
// Project : RustED (风荷)
// File    : src/sampling/block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : how a call of the stochastic methods takes its blocks: the limits
//           of a call and what it holds, the start vectors handled at once and the
//           tasks run over them
//

use std::f64::consts::TAU;

use std::mem::size_of;

use fir::complex::Complex;
use fir::rng::{Rng, Xorshift64};

use fir::linalg::slice_normalize;
#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, try_map_items};
use fir::rng::mix_seed;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::types::{Held, Limits};

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::budget::dense;
use crate::vector::project;

/// The operators of a block of a call, the Hamiltonian and the
/// observables, built one at a time within what the call holds and
/// charged to it while the block lasts.
pub(crate) struct Operators<'a> {
    /// The Hamiltonian of the block.
    pub(crate) action: Action<'a>,

    /// The observables of the block, in the order of the call.
    pub(crate) ops: Vec<Action<'a>>,

    /// Bytes of the Hamiltonian charged to what the call holds.
    action_bytes: usize,

    /// Bytes of the list of the observables charged to what it keeps.
    ops_bytes: usize,

    /// Bytes of the observables charged to what the call holds.
    ops_resident: usize,
}
impl Operators<'_> {
    /// The Hamiltonian `h`, then the `observables`, each built within
    /// what the call `held` holds already against the `limits`; the
    /// operator of an observable that is refused is reported by `refuse`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block_within`, those of an
    /// observable through `refuse`.
    pub(crate) fn build<'a>(
        space: &Space,
        h: &Expr,
        observables: &[Expr],
        basis: &'a BlockBasis,
        held: &mut Held,
        limits: Limits,
        refuse: impl Fn(usize, Error) -> Error,
    ) -> Result<Operators<'a>, Error> {
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, true)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let mut ops: Vec<Action> = Vec::with_capacity(observables.len());
        let ops_bytes = ops.capacity() * size_of::<Action>();
        held.kept += ops_bytes;
        // what the observables hold, released with the block
        let mut ops_resident = 0usize;
        for (o, expr) in observables.iter().enumerate() {
            let (peak, resident) = held.allowances(limits)?;
            let built = Action::on_block_within(space, expr, basis, true, peak, resident, true)
                .map_err(|error| refuse(o, error))?;
            let bytes = built.bytes();
            held.resident += bytes;
            ops_resident += bytes;
            ops.push(built);
        }
        Ok(Operators {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        })
    }

    /// The operators go with the block: their bytes are refunded.
    pub(crate) fn release(self, held: &mut Held) {
        let Self {
            action,
            ops,
            action_bytes,
            ops_bytes,
            ops_resident,
        } = self;
        drop(ops);
        drop(action);
        held.resident -= action_bytes + ops_resident;
        held.kept -= ops_bytes;
    }
}

/// `Error::CapacityExceeded` for a count that does not fit a `usize`:
/// the largest number of bytes against the `limit`.
pub(crate) fn uncountable(limit: usize) -> Error {
    Error::CapacityExceeded {
        requested: usize::MAX,
        limit,
    }
}

/// The block vectors of a start vector that the small dense problem of
/// the spectral measure needs, with the copies of `eigh`: refused before
/// the recurrence starts when it exceeds the dense budget.
///
/// # Errors
/// Returns `Error::CapacityExceeded` with the bytes of the small problem
/// against the dense budget.
pub(crate) fn small_problem(krylov: usize) -> Result<usize, Error> {
    let small = dense(krylov, krylov, EIGH_COPIES + 1);
    if small > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: small,
            limit: DENSE_BUDGET,
        });
    }
    Ok(small)
}

/// A vector of the unit norm whose direction is isotropic: every
/// component a Gaussian number `N(0, 1) + i N(0, 1)`, by the Box-Muller
/// transform of two numbers of the `rng`, the vector normalized then.
/// Projected onto a subspace and normalized again the vector is isotropic
/// in that subspace too, which the vectors of `random_unit`, uniform in
/// the cube, are not: `ltlm` starts from them.
pub(crate) fn gaussian_unit(dim: usize, rng: &mut Xorshift64) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| {
            // the radius `sqrt(-2 ln u)` of a number `u` in `(0, 1]` and
            // the angle `2 pi w` of a number `w` in `[0, 1)`
            let radius = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
            Complex::from_polar(radius, TAU * rng.next_f64())
        })
        .collect();
    slice_normalize(&mut v);
    v
}

/// The Gaussian start vector `r` of the block `b`: the vector of the
/// generator of the `seed` for it, projected onto the complement of the
/// `low` states and normalized, isotropic in that complement. Without
/// `low` states it is the Gaussian vector itself, the start of
/// `canonical_tpq`.
pub(crate) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mut rng = Xorshift64::new(mix_seed(seed, b, r) | 1);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    slice_normalize(&mut v);
    v
}

/// The results of the `task` over `0..count`, in their order: over the
/// indices in parallel when the feature `parallel` is on, `at_once` of
/// them at the same time at most.
pub(crate) fn over<T: Send>(
    count: usize,
    at_once: usize,
    task: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    #[cfg(feature = "parallel")]
    {
        try_map_items(
            at_once.min(available_threads()),
            (0..count).collect(),
            |_, i| task(i),
        )
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = at_once;
        (0..count).map(&task).collect()
    }
}

/// Number of start vectors to handle at the same time: every thread when
/// the feature `parallel` is on, as many as the `budget` holds the
/// admitted vectors of `basis_bytes` of.
pub(crate) fn at_once(basis_bytes: usize, budget: usize) -> usize {
    #[cfg(feature = "parallel")]
    let threads = available_threads();
    #[cfg(not(feature = "parallel"))]
    let threads = 1;
    (budget / basis_bytes.max(1)).clamp(1, threads.max(1))
}
