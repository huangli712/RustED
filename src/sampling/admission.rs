//
// Project : RustED (风荷)
// File    : src/sampling/admission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Krylov workspace checks and the number of samples admitted together
//

use std::mem::size_of;

use fir::complex::Complex;

#[cfg(feature = "parallel")]
use fir::parallel::available_threads;

use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::krylov::EigensolverOpts;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::budget::{dense, uncountable};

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

/// Admit the records and workspace of a block before the first sample.
/// Limit concurrency by the available threads and both memory budgets.
pub(crate) fn admit_samples(
    held: &MemoryUsage,
    kept: usize,
    peak: usize,
    budget: usize,
    limits: MemoryLimits,
) -> Result<usize, Error> {
    let capacity = held.admit(kept, peak, limits)?;
    Ok(at_once(peak, budget).min(capacity))
}

/// Refuse a call without a Krylov vector.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when no Krylov vector is asked for.
pub(crate) fn check_krylov(caller: &str, krylov: usize) -> Result<(), Error> {
    if krylov == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one Krylov vector is needed"
        )));
    }
    Ok(())
}

/// Refuse the shard of the Lanczos options: the ground level and the low
/// states are taken over the whole list.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when the Lanczos options name a shard.
pub(crate) fn check_whole(caller: &str, lanczos: &EigensolverOpts) -> Result<(), Error> {
    if let Some(shard) = &lanczos.shard {
        return Err(Error::InvalidInput(format!(
            "{caller}: the Lanczos options name the shard {} of {}; every block is taken",
            shard.index(),
            shard.count()
        )));
    }
    Ok(())
}

/// The bytes one sample holds at its peak: for every Krylov basis, of
/// `krylov` vectors on a block of `dim` states, its vectors and six
/// working ones on the same block, and besides them the small dense
/// problems and what the products lift.
fn peak(bases: &[(usize, usize)], small: usize, lifted: usize) -> Option<usize> {
    let mut peak = small.checked_add(lifted)?;
    for &(krylov, dim) in bases {
        let vectors = (krylov + 6)
            .checked_mul(dim)?
            .checked_mul(size_of::<Complex>())?;
        peak = peak.checked_add(vectors)?;
    }
    Some(peak)
}

/// Admit one sample before anything large is allocated, and give its
/// peak: its Krylov bases must fit the budget of the options, and their
/// vectors with the working ones, the small dense problems and what the
/// products lift must fit the limit of the call.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` when the Krylov bases, the small dense
/// problems or what the products lift do not fit the limit of the call, or
/// through `uncountable` for a number of bytes no `usize` can hold, and the
/// errors of `small_problem` and of `vectors`.
pub(crate) fn admitted(
    budget: usize,
    limit: usize,
    bases: &[(usize, usize)],
    small: usize,
    lifted: usize,
) -> Result<usize, Error> {
    let vectors = |krylov: usize, dim: usize| {
        krylov
            .checked_mul(dim)
            .ok_or(uncountable(limit))
            .and_then(|n| {
                n.checked_mul(size_of::<Complex>())
                    .ok_or(uncountable(limit))
            })
    };
    let mut basis = 0usize;
    for &(krylov, dim) in bases {
        small_problem(krylov)?;
        basis = basis
            .checked_add(vectors(krylov, dim)?)
            .ok_or(uncountable(limit))?;
    }
    if basis > budget {
        return Err(Error::CapacityExceeded {
            requested: basis,
            limit: budget,
        });
    }
    let peak = peak(bases, small, lifted).ok_or(uncountable(limit))?;
    if peak > limit {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit,
        });
    }
    Ok(peak)
}
