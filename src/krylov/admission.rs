//
// Project : RustED (风荷)
// File    : src/krylov/admission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : what the dynamical correlation functions check of a call and the
//           budget a block is admitted under
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
use crate::iterative::EigensolverOpts;
use crate::lineshape::Broadening;

use crate::krylov::dynamics::Call;

use crate::krylov::block::{small_problem, uncountable};

/// Refuse unusable frequencies.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite.
pub(crate) fn check_frequency(caller: &str, omega: &[f64]) -> Result<(), Error> {
    if omega.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one frequency is needed"
        )));
    }
    if omega.iter().any(|omega| !omega.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the frequencies must be finite"
        )));
    }
    Ok(())
}

/// Refuse an unusable broadening.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a half width or a standard
/// deviation of the line shape that is not finite and positive.
pub(crate) fn check_broadening(caller: &str, broadening: Broadening) -> Result<(), Error> {
    let widths: [(&str, f64); 2] = match broadening {
        Broadening::Lorentzian(eta) => [("broadening", eta), ("", 1.0)],
        Broadening::Gaussian(sigma) => [("sigma of the broadening", sigma), ("", 1.0)],
        Broadening::Voigt { sigma, gamma } => [
            ("sigma of the broadening", sigma),
            ("gamma of the broadening", gamma),
        ],
    };
    for (what, value) in widths {
        if !what.is_empty() && (!value.is_finite() || value <= 0.0) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the {what} must be finite and positive, got {value}"
            )));
        }
    }
    Ok(())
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

/// Reject unusable inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an inverse temperature that is not
/// usable.
pub(crate) fn check_betas(caller: &str, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one inverse temperature is needed"
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the inverse temperatures must be finite and non-negative"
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

/// A number of bytes no `usize` can hold is refused as beyond the
/// `limit`.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` through `uncountable` for a number of
/// bytes no `usize` can hold.
pub(crate) fn counted(limit: usize, bytes: Option<usize>) -> Result<usize, Error> {
    bytes.ok_or(uncountable(limit))
}

/// The bytes one sample holds at its peak: for every Krylov basis, of
/// `krylov` vectors on a block of `dim` states, its vectors and six
/// working ones on the same block, and besides them the small dense
/// problems and what the products lift.
pub(super) fn peak(bases: &[(usize, usize)], small: usize, lifted: usize) -> Option<usize> {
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
    call: &Call<'_>,
    bases: &[(usize, usize)],
    small: usize,
    lifted: usize,
) -> Result<usize, Error> {
    let limit = call.limits.total;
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
    if basis > call.opts.budget {
        return Err(Error::CapacityExceeded {
            requested: basis,
            limit: call.opts.budget,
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
