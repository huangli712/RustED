//
// Project : RustED (风荷)
// File    : src/thermal/ftlm_contribute.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the contribution of one start vector of a block to the
//           finite-temperature Lanczos sums, and what the call without
//           shards holds
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::assembly::Action;
use crate::budget::MemoryLimits;
use crate::error::Error;
use crate::sampling::BasisStorage;

use crate::krylov::{tridiagonalize, tridiagonalize_free};

/// What one start vector `r` adds to the traces, per inverse
/// temperature: `<r| e^{-beta (H - shift)} |r>`, the first two moments of
/// the shifted energy and `<r| O e^{-beta (H - shift)} |r>` per
/// observable, `shift` the lowest Ritz value of the vector.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Contribution {
    /// The lowest Ritz value of the start vector.
    pub(super) shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    pub(super) rows: Vec<Vec<f64>>,
}

/// What the call without shards holds before the block under way of a
/// shard: the records of the blocks and the contributions of the blocks
/// before it, with every one of their samples, and what the operators of
/// the block hold meanwhile. It serves the choice of the representation
/// of the operators of the shard alone, so that a block is represented
/// as it is when the call is not cut.
#[derive(Debug, Default)]
pub(super) struct Whole {
    /// Bytes held by the operators.
    pub(super) resident: usize,

    /// Bytes held by the kept contributions and the records of the
    /// blocks.
    pub(super) kept: usize,
}

impl Whole {
    /// The allowances of the next operator of the block as the call
    /// without shards sees them: by subtractions that stop at zero,
    /// since a call that could not hold what it holds already keeps no
    /// transition table.
    pub(super) fn allowances(&self, limits: MemoryLimits) -> (usize, usize) {
        (
            limits
                .total
                .saturating_sub(self.resident.saturating_add(self.kept)),
            limits.resident.saturating_sub(self.resident),
        )
    }
}

/// The bytes one start vector adds to the contributions kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `3 + observables` numbers.
///
/// Returns `None` when it does not fit a `usize`.
pub(super) fn contribution_bytes(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(3)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Contribution>())
}

/// The contribution of the `start` vector of a block: the spectral
/// measure of its Krylov space for the traces of the Hamiltonian, the
/// exponentials of the shifted Hamiltonian for the observables. By the
/// `path` of the block: the stored basis, or the free recurrence, whose
/// second pass is made only when an observable needs the exponentials.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`,
/// of `eigh` and of the products.
pub(super) fn contribute(
    action: &Action,
    observables: &[Action],
    start: &[Complex],
    krylov: usize,
    betas: &[f64],
    path: BasisStorage,
) -> Result<Contribution, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    match path {
        BasisStorage::Basis => {
            let space = tridiagonalize(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let exponentials = space.exp_minus(betas, shift)?;
            // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
                .collect::<Result<_, _>>()?;
            let rows = betas
                .iter()
                .zip(exponentials)
                .map(|(&beta, exponential)| {
                    let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (&theta, &weight) in values.iter().zip(&weights) {
                        let energy = theta - shift;
                        let boltzmann = weight * (-beta * energy).exp();
                        z += boltzmann;
                        a += energy * boltzmann;
                        b += energy * energy * boltzmann;
                    }
                    let mut row = Vec::with_capacity(3 + images.len());
                    row.extend([z, a, b]);
                    row.extend(images.iter().map(|image| {
                        image
                            .iter()
                            .zip(&exponential)
                            .map(|(x, y)| x.conj() * *y)
                            .sum::<Complex>()
                            .re
                    }));
                    row
                })
                .collect();
            Ok(Contribution { shift, rows })
        }
        BasisStorage::Free => {
            // no exponential without an observable: `z`, `a` and `b`
            // need the spectral measure alone
            let space = tridiagonalize_free(dim, &matvec, start, krylov)?;
            let (values, weights) = space.spectral_measure()?;
            let shift = values[0];
            let images: Vec<Vec<Complex>> = observables
                .iter()
                .map(|obs| obs.apply(start))
                .collect::<Result<_, _>>()?;
            let exponentials: Vec<Vec<Complex>> = if observables.is_empty() {
                Vec::new()
            } else {
                space.exp_minus(dim, &matvec, start, betas, shift)?
            };
            let rows = betas
                .iter()
                .enumerate()
                .map(|(k, &beta)| {
                    let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
                    for (&theta, &weight) in values.iter().zip(&weights) {
                        let energy = theta - shift;
                        let boltzmann = weight * (-beta * energy).exp();
                        z += boltzmann;
                        a += energy * boltzmann;
                        b += energy * energy * boltzmann;
                    }
                    let mut row = Vec::with_capacity(3 + images.len());
                    row.extend([z, a, b]);
                    // `<r| O e^{-beta H} |r> = <O r| e^{-beta H} r>` for a Hermitian `O`
                    row.extend(images.iter().map(|image| {
                        image
                            .iter()
                            .zip(&exponentials[k])
                            .map(|(x, y)| x.conj() * *y)
                            .sum::<Complex>()
                            .re
                    }));
                    row
                })
                .collect();
            Ok(Contribution { shift, rows })
        }
    }
}
