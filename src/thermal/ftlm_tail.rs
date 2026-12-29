//
// Project : RustED (风荷)
// File    : src/thermal/ftlm_tail.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the tail of the spectral mass of a partial thermal
//           enumeration, estimated as the finite-temperature
//           Lanczos method does
//

use fir::complex::Complex;

use crate::assembly::Action;
use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::{SampleEstimate, StartKind};
use crate::thermal::basis_storage::BasisStorage;
use crate::thermal::ftlm_options::FtlmOpts;
use crate::thermal::ftlm_plan::FtlmRunPolicy;

use crate::budget::uncountable;
use crate::krylov::{small_problem, tridiagonalize, tridiagonalize_free};
use crate::sampling::{admit_samples, over, uniform_or_basis_start};
use crate::thermal::basis_storage::{path, sample_peak};
use crate::thermal::ftlm_plan::{check_ftlm, note};

/// What `ftlm_tail` measures: the threshold of every block, the shift
/// `e_ref` with the denominator `z_kept` of the enumeration the
/// thresholds come from, and the inverse temperature.
#[derive(Clone, Copy)]
pub(super) struct Tail<'a> {
    /// The largest eigenvalue kept in every block, or below its lowest
    /// one when it kept none.
    pub(super) above: &'a [f64],

    /// The shift `e_ref` and the denominator `z_kept`.
    pub(super) reference: (f64, f64),

    /// The inverse temperature.
    pub(super) beta: f64,
}

/// The spectral mass above the thresholds, a diagnostic of what a
/// partial thermal enumeration left out:
/// `sum_p sum_{E_j > above[p]} e^{-beta (E_j - e_ref)} / z_kept`,
/// estimated over the start vectors of the blocks as `ftlm` does, the
/// block applied through its transition table when it fits the budget,
/// on the fly otherwise, one start vector at a time on a large block,
/// with its standard error. `reference` is the shift `e_ref` and the
/// denominator `z_kept`, those of the `ThermalSpectrum` the thresholds
/// come from: `above[p]` the largest eigenvalue the enumeration kept in
/// the block `p`, or below its lowest one when it kept none. The
/// comparison with the `bound` of the enumeration holds only when the
/// degenerate cluster at a threshold is kept as a whole; the standard
/// error covers the sampling alone and not the bias a Krylov dimension
/// below the dimension of a block gives to a step function.
///
/// The tail is not cut into shards: it takes the blocks it is given in
/// one call.
///
/// # Errors
/// Returns the errors of `ftlm`, and `Error::InvalidInput` for a
/// threshold list of another length than the blocks and a reference that
/// is not finite with a positive denominator.
pub fn ftlm_tail(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    above: &[f64],
    reference: (f64, f64),
    beta: f64,
    opts: &FtlmOpts,
) -> Result<SampleEstimate, Error> {
    tail_as(
        h,
        space,
        blocks,
        Tail {
            above,
            reference,
            beta,
        },
        opts,
        true,
    )
}

/// `ftlm_tail` with the transition-table representation refused
/// when `table` is false.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
pub(super) fn tail_as(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    table: bool,
) -> Result<SampleEstimate, Error> {
    BlockDecomposition::check(space, blocks, "ftlm_tail")?;
    tail_within(
        h,
        space,
        blocks,
        tail,
        opts,
        FtlmRunPolicy {
            limits: MemoryLimits::new(opts.budget)?,
            table,
        },
    )
}

/// `tail_as` within the `limits` of the whole call. Every block is
/// reduced and released before the next one is built, so only the
/// operator of the block under way and its masses are held; the masses
/// of the block are `count` numbers.
///
/// # Errors
/// Returns the errors of `ftlm_tail`.
pub(super) fn tail_within(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    tail: Tail<'_>,
    opts: &FtlmOpts,
    run: FtlmRunPolicy,
) -> Result<SampleEstimate, Error> {
    let FtlmRunPolicy { limits, table } = run;
    let Tail {
        above,
        reference,
        beta,
    } = tail;
    let (e_ref, z_kept) = reference;
    check_ftlm(opts, &[beta])?;
    if above.len() != blocks.len() {
        return Err(Error::InvalidInput(format!(
            "ftlm_tail: {} thresholds for {} blocks",
            above.len(),
            blocks.len()
        )));
    }
    if !e_ref.is_finite() || !z_kept.is_finite() || z_kept <= 0.0 {
        return Err(Error::InvalidInput(
            "ftlm_tail: the reference must be finite with a positive denominator".to_owned(),
        ));
    }
    let mut held = MemoryUsage::default();
    let mut total = 0.0f64;
    let mut variance = 0.0f64;
    for (b, (basis, &threshold)) in blocks.iter().zip(above).enumerate() {
        // the Hamiltonian of the block: the samples and the operator of
        // the block passed are released
        let (peak, resident) = held.allowances(limits)?;
        let action = Action::on_block_within(space, h, basis, true, peak, resident, table)?;
        let action_bytes = action.bytes();
        held.resident += action_bytes;
        let dim = action.dim();
        let count = match opts.start {
            StartKind::Random => opts.samples,
            StartKind::Basis => dim,
        };
        let krylov = opts.krylov.min(dim);
        small_problem(krylov)?;
        let path = path(dim, krylov, 1, 0, opts.budget)?;
        let peak = sample_peak(&action, krylov, path, 1, 0).ok_or(uncountable(limits.total))?;
        if peak > limits.total {
            return Err(Error::CapacityExceeded {
                requested: peak,
                limit: limits.total,
            });
        }
        let at_once = admit_samples(
            &held,
            count.checked_mul(8).ok_or(uncountable(limits.total))?,
            peak,
            opts.budget,
            limits,
        )?;
        let start = |i: usize| uniform_or_basis_start(opts.start, dim, opts.seed, b, i);
        let masses = if action.rows_parallel() {
            // the product of the rows of the block takes the threads: the
            // start vectors one at a time, outside the pools of `over`
            note(path, 1);
            (0..count)
                .map(|i| mass(&action, &start(i), krylov, path, threshold, e_ref, beta))
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            note(path, at_once);
            over(count, at_once, |i| {
                mass(&action, &start(i), krylov, path, threshold, e_ref, beta)
            })?
        };
        let gain = dim as f64 / count as f64;
        total += gain * masses.iter().sum::<f64>();
        if opts.start == StartKind::Random && count > 1 {
            let mean = masses.iter().sum::<f64>() / count as f64;
            variance += gain * gain * count as f64 / (count as f64 - 1.0)
                * masses.iter().map(|m| (m - mean).powi(2)).sum::<f64>();
        }
        drop(action);
        held.resident -= action_bytes;
    }
    Ok(SampleEstimate {
        mean: total / z_kept,
        error: variance.max(0.0).sqrt() / z_kept,
    })
}

/// The spectral mass of the `start` vector of a block above the
/// `threshold`, by the `path` of the block.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`
/// and of `eigh`.
fn mass(
    action: &Action,
    start: &[Complex],
    krylov: usize,
    path: BasisStorage,
    threshold: f64,
    e_ref: f64,
    beta: f64,
) -> Result<f64, Error> {
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    let (values, weights) = match path {
        BasisStorage::Basis => tridiagonalize(dim, &matvec, start, krylov)?.spectral_measure()?,
        BasisStorage::Free => {
            tridiagonalize_free(dim, &matvec, start, krylov)?.spectral_measure()?
        }
    };
    Ok(values
        .iter()
        .copied()
        .zip(weights)
        .filter(|&(theta, _)| theta > threshold)
        .map(|(theta, weight)| weight * (-beta * (theta - e_ref)).exp())
        .sum::<f64>())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::assembly::Action;
    use crate::blocks::BlockBasis;
    use crate::testing::Allocations;

    use super::super::ftlm_plan::DISPATCHED;
    use crate::budget::DENSE_BUDGET;

    use crate::dense::eigh;
    use crate::testing::{allocations, forget_allocations};
    use crate::testing::{close_loosely, fock_blocks, hubbard, table_bytes};

    /// The tail is the dense mass above the thresholds: exact with the
    /// unit basis vectors, within four standard errors with random starts
    /// of a complete Krylov space; a short Krylov space biases the step
    /// function, the estimate stays a finite positive mass.
    #[test]
    fn the_tail_is_the_dense_mass_above_the_thresholds() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let beta = 2.0;
        // the thresholds and the dense mass: above the lowest distinct level of every block
        let mut above = Vec::new();
        let (mut z, mut mass) = (0.0f64, 0.0f64);
        let mut e_ref = f64::INFINITY;
        let mut levels = Vec::new();
        for basis in &blocks {
            let sector = basis.sector();
            let e = if sector.is_empty() {
                Vec::new()
            } else {
                eigh(&h.assemble(&space, sector, sector, 0.0).expect("assemble"))
                    .expect("eigh")
                    .0
            };
            e_ref = e_ref.min(e.first().copied().unwrap_or(f64::INFINITY));
            levels.push(e);
        }
        for e in &levels {
            for &energy in e.iter() {
                z += (-beta * (energy - e_ref)).exp();
            }
            above.push(match e.iter().position(|energy| *energy > e[0] + 1e-8) {
                // between two distinct levels
                Some(k) => 0.5 * (e[k - 1] + e[k]),
                None => f64::INFINITY,
            });
        }
        for (e, &threshold) in levels.iter().zip(&above) {
            for &energy in e.iter().filter(|&&energy| energy > threshold) {
                mass += (-beta * (energy - e_ref)).exp();
            }
        }
        let expected = mass / z;
        let exact = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                start: StartKind::Basis,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        close_loosely(exact.mean, expected, "the tail");
        assert_eq!(exact.error, 0.0);
        let sampled = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 16,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        let missed = (sampled.mean - expected).abs();
        assert!(
            missed <= 4.0 * sampled.error,
            "{missed} against the bar {}",
            sampled.error
        );
        let short = ftlm_tail(
            &h,
            &space,
            &blocks,
            &above,
            (e_ref, z),
            beta,
            &FtlmOpts {
                samples: 64,
                krylov: 3,
                seed: 3,
                ..FtlmOpts::default()
            },
        )
        .expect("tail");
        assert!(
            short.mean.is_finite() && short.mean >= 0.0,
            "{}",
            short.mean
        );
    }

    /// The path and the number of samples at a time of every block whose
    /// samples were started since the last `forget`.
    fn dispatched() -> Vec<(BasisStorage, usize)> {
        DISPATCHED.with(|dispatched| dispatched.borrow().clone())
    }

    /// Forget the blocks dispatched and the allocations started so far.
    fn forget() {
        DISPATCHED.with(|dispatched| dispatched.borrow_mut().clear());
        forget_allocations();
    }

    /// The memory planner reduces and releases every block: with the total limit
    /// of exactly one block's operator, masses and sample, two identical
    /// blocks both pass; with nothing to construct with, the first
    /// Hamiltonian is refused before any buffer.
    #[test]
    fn the_tail_releases_every_block() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let sector = fock_blocks(&space)[3].sector().clone();
        let blocks = [BlockBasis::Fock(sector.clone()), BlockBasis::Fock(sector)];
        let opts = FtlmOpts {
            samples: 2,
            krylov: 20,
            ..FtlmOpts::default()
        };
        // Exercise the public trace check separately from the allocation
        // test, which deliberately dispatches the same workspace twice.
        assert!(matches!(
            ftlm_tail(&h, &space, &blocks, &[0.0, 0.0], (0.0, 1.0), 1.0, &opts),
            Err(Error::InvalidInput(message)) if message.contains("overlap")
        ));
        let action = Action::hermitian(&space, &h, blocks[0].sector()).expect("action");
        let peak = sample_peak(&action, 20, BasisStorage::Basis, 1, 0).expect("peak");
        let resident = table_bytes(&space, &h, blocks[0].sector());
        let limits = MemoryLimits {
            total: resident + 2 * 2 * 8 + peak,
            resident: DENSE_BUDGET,
        };
        let tail = Tail {
            above: &[f64::INFINITY, f64::INFINITY],
            reference: (0.0, 1.0),
            beta: 1.0,
        };
        forget();
        tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            FtlmRunPolicy {
                limits,
                table: true,
            },
        )
        .expect("both blocks");
        assert_eq!(dispatched().len(), 2);

        forget();
        let err = tail_within(
            &h,
            &space,
            &blocks,
            tail,
            &opts,
            FtlmRunPolicy {
                limits: MemoryLimits {
                    total: 0,
                    resident: DENSE_BUDGET,
                },
                table: true,
            },
        )
        .expect_err("refused");
        assert!(matches!(err, Error::CapacityExceeded { limit: 0, .. }));
        assert_eq!(allocations(), Allocations::default());
    }
}
