//
// Project : RustED (风荷)
// File    : src/thermal/storage.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the path of a block of the stochastic methods: how its start vectors
//           are handled, chosen by what the budget holds
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::assembly::Action;
use crate::error::Error;

use crate::budget::EIGH_COPIES;

use crate::budget::dense_bytes;

/// How the start vectors of a block are handled: the Krylov basis kept,
/// or the three-term recurrence without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BasisStorage {
    /// The Krylov basis of every start vector is kept and
    /// reorthogonalized: the exponentials are exact for a Krylov
    /// dimension equal to the dimension of the block.
    Basis,

    /// The three-term recurrence alone, the vectors regenerated for the
    /// exponentials: the approximation of `Tridiagonalization`.
    Free,
}
impl BasisStorage {
    /// Block vectors one start vector holds at its peak: the stored
    /// basis and its working vectors, `krylov + max(6, betas +
    /// observables + 2)` of them; the start vector, the three vectors of
    /// the free recurrence and a working one, five, with every
    /// exponential and every image of an observable added when there are
    /// observables.
    fn vectors(self, krylov: usize, betas: usize, observables: usize) -> usize {
        match self {
            BasisStorage::Basis => krylov + 6.max(betas + observables + 2),
            BasisStorage::Free => {
                5 + if observables == 0 {
                    0
                } else {
                    betas + observables
                }
            }
        }
    }

    /// Block vectors the admission of the path counts against the
    /// budget: the Krylov basis of the stored path; the vectors of the
    /// free recurrence that it allocates, the exponentials and the images
    /// included when there are observables.
    pub(super) fn admitted(self, krylov: usize, betas: usize, observables: usize) -> usize {
        match self {
            BasisStorage::Basis => krylov,
            BasisStorage::Free => self.vectors(krylov, betas, observables),
        }
    }

    /// The bytes of the admitted vectors of a start vector of a block of
    /// `dim` states, saturated.
    pub(super) fn bytes(
        self,
        dim: usize,
        krylov: usize,
        betas: usize,
        observables: usize,
    ) -> usize {
        self.admitted(krylov, betas, observables)
            .saturating_mul(dim)
            .saturating_mul(size_of::<Complex>())
    }
}

/// The path of a block of `dim` states whose start vectors take at most
/// `krylov` Krylov vectors, `betas` inverse temperatures and
/// `observables` observables: the stored basis when it fits the
/// `budget`, otherwise the free recurrence when its vectors do.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when neither fits, the Krylov basis
/// requested against the budget.
pub(super) fn path(
    dim: usize,
    krylov: usize,
    betas: usize,
    observables: usize,
    budget: usize,
) -> Result<BasisStorage, Error> {
    let basis = BasisStorage::Basis.bytes(dim, krylov, betas, observables);
    if basis <= budget {
        return Ok(BasisStorage::Basis);
    }
    let free = BasisStorage::Free.bytes(dim, krylov, betas, observables);
    if free <= budget {
        return Ok(BasisStorage::Free);
    }
    Err(Error::CapacityExceeded {
        requested: basis,
        limit: budget,
    })
}

/// The bytes one start vector of the block holds at its peak: the
/// vectors of its path, each of the dimension of the block, the
/// small dense problem of the spectral measure with the copies of
/// `eigh`, and for a block projected by a structured form the two
/// vectors over the states of its sector the product needs, the lifted
/// start vector and its image.
///
/// Returns `None` when it does not fit a `usize`.
pub(super) fn sample_peak(
    action: &Action,
    krylov: usize,
    path: BasisStorage,
    betas: usize,
    observables: usize,
) -> Option<usize> {
    path.vectors(krylov, betas, observables)
        .checked_mul(action.dim())?
        .checked_mul(size_of::<Complex>())?
        .checked_add(dense_bytes(krylov, krylov, EIGH_COPIES + 1))?
        .checked_add(action.lifted_bytes()?)
}
