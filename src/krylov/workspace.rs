//
// Project : RustED (风荷)
// File    : src/krylov/workspace.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : memory requirements of Krylov bases and their small dense problems
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::budget::{dense, uncountable};

/// The bytes of one vector of the dimension `dim`.
pub(super) fn vector_bytes(dim: usize) -> usize {
    dim.saturating_mul(size_of::<Complex>())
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
