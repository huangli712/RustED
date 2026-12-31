//
// Project : RustED (风荷)
// File    : src/greens/transitions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : addition and removal images of thermally retained states
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{BlockTransition, HamiltonianCache};
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;
use crate::greens::kernel::{Branch, LowKernelBuilder};
use crate::greens::lehmann::BlockPairTerms;
use crate::hilbert::{FactorId, Space};
use crate::krylov::LanczosBasis;
use crate::operators::{Elem, Expr};

use crate::budget::EIGH_COPIES;

use crate::assembly::jump_of;
use crate::budget::{dense_bytes, uncountable};
use crate::krylov::{peak_within, tridiagonalize_deflated};
use crate::vector::project_out;

/// The entry point named in the errors of the low pairs.
const CALLER: &str = "lehmann_low";

/// A remainder below `1e-8` of the image in norm is rounding noise.
const LEFTOVER: f64 = 1e-16;

/// The jumps of the `ops` from the block `source`, their bytes held
/// resident in `held` for as long as they live.
///
/// # Errors
/// Returns the errors of `jump_of` and `Error::CapacityExceeded` when
/// the jumps do not fit the allowances.
fn block_jumps<'a>(
    space: &'a Space,
    blocks: &'a [BlockBasis],
    source: usize,
    ops: &'a [Expr],
    held: &mut MemoryUsage,
    limits: MemoryLimits,
) -> Result<Vec<BlockTransition<'a>>, Error> {
    let mut jumps = Vec::with_capacity(ops.len());
    for op in ops {
        let (peak, resident) = held.allowances(limits)?;
        let jump = jump_of(CALLER, space, blocks, source, op, peak, resident)?;
        held.resident = held.resident.saturating_add(jump.bytes());
        jumps.push(jump);
    }
    held.allowances(limits)?;
    Ok(jumps)
}

/// Keep the whole recurrence, not just its start, outside the exact subspace.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the basis does not fit beside
/// what is held and the errors of `tridiagonalize_deflated`.
fn remainder_basis(
    image: &[Complex],
    kept: &[Vec<Complex>],
    to: usize,
    hamiltonians: &mut HamiltonianCache<'_>,
    held: &mut MemoryUsage,
    limits: MemoryLimits,
    max_basis: usize,
) -> Result<Option<LanczosBasis>, Error> {
    let dim = image.len();
    let krylov = max_basis.min(dim - kept.len());
    if krylov == 0 {
        return Ok(None);
    }
    let mut rest = image.to_vec();
    project_out(&mut rest, kept);
    if slice_dotc(&rest, &rest).re <= LEFTOVER * slice_dotc(image, image).re {
        return Ok(None);
    }
    hamiltonians.ensure(to, held)?;
    let target = hamiltonians.at(to)?;
    let (peak, _) = held.allowances(limits)?;
    peak_within(
        limits.peak - limits.resident - held.kept,
        peak,
        &[(krylov, dim)],
        dense_bytes(krylov, krylov, EIGH_COPIES + 1),
        target.hamiltonian.lifted_bytes().ok_or(uncountable(peak))?,
    )?;
    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
    tridiagonalize_deflated(dim, &matvec, &rest, krylov, kept).map(Some)
}

/// The pairs of blocks of the channels of `modes` over the low states
/// `found` of the Hamiltonian `h` on the `blocks`, within the `limits`:
/// the two images of every kept state resolved separately, a Krylov
/// basis serving only the channels whose first mode produced its start
/// vector, of at most `max_basis` vectors.
///
/// # Errors
/// Returns the errors of `jump_of` and `BlockTransition::apply` and
/// `Error::CapacityExceeded` when a basis or a kernel does not fit.
pub(super) fn low_pairs(
    h: &Expr,
    blocks: &[BlockBasis],
    found: &ThermalSpectrum,
    modes: &[FactorId],
    channels: &[(usize, usize)],
    max_basis: usize,
    limits: MemoryLimits,
) -> Result<Vec<BlockPairTerms>, Error> {
    let budget = limits.peak - limits.resident;
    let mut pairs = Vec::new();
    let mut held = MemoryUsage::default();
    let mut hamiltonians = HamiltonianCache::new(h, &found.space, blocks, limits);
    for branch in [Branch::Addition, Branch::Removal] {
        let ops: Vec<_> = modes
            .iter()
            .map(|&id| {
                let op = match branch {
                    Branch::Addition => Elem::Create(id),
                    Branch::Removal => Elem::Annihilate(id),
                };
                Expr::new(Complex::ONE, vec![op])
            })
            .collect();
        for (source, block) in found.blocks.iter().enumerate() {
            if block.evecs.is_empty() {
                continue;
            }
            let before = held.resident;
            let jumps = block_jumps(&found.space, blocks, source, &ops, &mut held, limits)?;
            let jump_bytes = held.resident - before;
            let targets: Vec<_> = jumps
                .iter()
                .map(|jump| {
                    jump.target(source).filter(|&to| {
                        branch == Branch::Addition
                            || found.blocks[to].evals.len() < blocks[to].len()
                    })
                })
                .collect();
            // The two images of a channel must lie in the same block.
            let mut groups = BTreeMap::new();
            for (k, &(a, b)) in channels.iter().enumerate() {
                if let Some(to) = targets[a]
                    && targets[b] == Some(to)
                {
                    let (partners, _) = groups.entry((to, a)).or_insert_with(|| {
                        (Vec::new(), LowKernelBuilder::new(branch, &found.blocks[to]))
                    });
                    partners.push((k, b));
                }
            }
            for (n, state) in block.evecs.iter().enumerate() {
                let images: Vec<_> = jumps
                    .iter()
                    .zip(&targets)
                    .map(|(jump, &to)| match to {
                        Some(to) => jump.apply(CALLER, state, &blocks[source], &blocks[to]),
                        None => Ok(Vec::new()),
                    })
                    .collect::<Result<_, Error>>()?;
                for (&(to, a), (partners, builder)) in &mut groups {
                    let basis = remainder_basis(
                        &images[a],
                        &found.blocks[to].evecs,
                        to,
                        &mut hamiltonians,
                        &mut held,
                        limits,
                        max_basis,
                    )?;
                    builder.push_row(
                        n,
                        &images[a],
                        partners.iter().map(|&(k, b)| (k, images[b].as_slice())),
                        basis.as_ref(),
                        &mut held,
                        budget,
                    )?;
                }
            }
            drop(jumps);
            held.resident -= jump_bytes;
            for (_, builder) in groups.into_values() {
                if let Some(pair) =
                    builder.finish(&block.evals, found.emin, channels.len(), &mut held, budget)?
                {
                    pairs.push(pair);
                }
            }
        }
    }
    Ok(pairs)
}
