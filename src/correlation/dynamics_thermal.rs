//
// Project : RustED (风荷)
// File    : src/correlation/dynamics_thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the correlation functions at a finite temperature: the
//           estimate cut into shards and merged again
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::parallel::Shard;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::correlation::Dynamics;
use crate::error::Error;
use crate::ops::Expr;

use crate::budget::DENSE_BUDGET;

use crate::sampling::SampleEstimate;

use crate::blocks::check_blocks;
use crate::sampling::uncountable;
use crate::thermal::stratified::{stratified, stratum_totals};

use crate::correlation::dynamics_sampling::{DynamicsThermalOpts, Sample};
use crate::sampling::{Call, DynamicsTerminator, Engine, Limits};
use crate::sampling::{Kept, Part, Words};

use crate::correlation::dynamics_sampling::take_blocks;
use crate::sampling::{check_betas, check_broadening, check_frequency, check_krylov};
use crate::sampling::{distinct, splice};

/// How `dynamics_merge` names a start vector and its rows.
const DYNAMICS_WORDS: Words = Words {
    one: "a start vector",
    rows: "rows",
    row: "a row",
    per: "frequencies",
};

impl Kept for Sample {
    fn place(&self) -> (usize, usize) {
        (self.b, self.i)
    }

    fn shift(&self) -> f64 {
        self.lines.shift
    }

    fn rows(&self) -> &[Vec<f64>] {
        &self.lines.rows
    }
}

/// One shard's share of a finite-temperature correlation function, what
/// `dynamics_thermal_part` returns and `dynamics_merge` takes: the
/// shard, the inverse temperatures, the frequencies, the list of every
/// block of the input, and what every start vector the shard took adds,
/// in the order of the blocks and of the start vectors.
///
/// `dynamics_merge` checks that the parts of a run agree on the inverse
/// temperatures, on the frequencies and on the blocks, and that every
/// start vector of every block comes exactly once; that they come of one
/// Hamiltonian, one operator and one seed is for the caller to make
/// sure of.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsPart {
    /// The shard the part is one of.
    shard: Shard,

    /// The inverse temperatures of the estimate.
    betas: Vec<f64>,

    /// The frequencies of the estimate.
    omega: Vec<f64>,

    /// Every block of the input, in its order.
    blocks: Vec<ThermalManifest>,

    /// What the start vectors of the shard add, by block and by number
    /// of the start vector.
    pub(crate) samples: Vec<Sample>,
}

/// One block of the complete list of the input as every part names it:
/// with the inverse temperatures and the frequencies, the identity of
/// the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThermalManifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block.
    count: usize,
}

/// Every block of the input as a part names it.
fn manifest_of(blocks: &[BlockBasis], samples: usize) -> Vec<ThermalManifest> {
    blocks
        .iter()
        .map(|basis| ThermalManifest {
            dim: basis.len(),
            count: samples,
        })
        .collect()
}

/// The bytes the reduction of `count` samples of `width` frequencies at
/// `betas` inverse temperatures takes beside the `held` bytes: the real
/// and the imaginary rows of one inverse temperature, `8` bytes a
/// number, the two lists that hold them and a sample pointer a sample,
/// and the outputs, a spectrum of `width` complex numbers, its norm and
/// an estimate an inverse temperature.
///
/// # Errors
/// Returns `Error::CapacityExceeded` for a byte count no `usize` can
/// hold.
fn dynamics_reduction_bytes(
    limit: usize,
    width: usize,
    betas: usize,
    count: usize,
    held: usize,
) -> Result<usize, Error> {
    let row = width
        .checked_add(2)
        .and_then(|n| n.checked_mul(16))
        .and_then(|n| n.checked_add(2 * size_of::<Vec<f64>>() + size_of::<&Sample>()));
    let outputs = width
        .checked_mul(size_of::<Complex>() + size_of::<f64>())
        .and_then(|n| n.checked_add(size_of::<SampleEstimate>()))
        .and_then(|n| n.checked_mul(betas));
    row.and_then(|row| row.checked_mul(count))
        .and_then(|rows| outputs.and_then(|outputs| rows.checked_add(outputs)))
        .and_then(|n| n.checked_add(held))
        .ok_or(uncountable(limit))
}

/// The correlation function at every inverse temperature from what the
/// start vectors add: every start vector rescaled to the reference
/// energy, the lowest Ritz value met, and weighted by `D_b / R_b`; the
/// ratios of the numerators to the denominators, with the standard
/// errors of the stratified Jackknife over the start vectors. The `held`
/// bytes the call keeps are counted beside the rows of the reduction,
/// one inverse temperature at a time, and the outputs, within the
/// `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no start vector is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
fn reduce_dynamics(
    caller: &str,
    betas: &[f64],
    omega: &[f64],
    held: usize,
    limit: usize,
    dims: &[usize],
    samples: &[&Sample],
) -> Result<Dynamics, Error> {
    // the reference energy: the lowest Ritz value met
    let e_0 = samples
        .iter()
        .map(|sample| sample.lines.shift)
        .fold(f64::INFINITY, f64::min);
    if !e_0.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the blocks hold no start vector"
        )));
    }
    let width = omega.len();
    // the rows of one inverse temperature, and the outputs
    let needed = dynamics_reduction_bytes(limit, width, betas.len(), samples.len(), held)?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let mut value = Vec::with_capacity(betas.len());
    let mut error = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        // every start vector rescaled to the reference energy, by block:
        // the real rows and the imaginary ones
        let real = rescaled(samples, dims, beta, e_0, k, |sample, k| {
            &sample.lines.rows[k]
        });
        let imaginary = rescaled(samples, dims, beta, e_0, k, |sample, k| {
            &sample.lines.imaginary[k]
        });
        let strata: Vec<(f64, &[Vec<f64>])> = real
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let other: Vec<(f64, &[Vec<f64>])> = imaginary
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let base = vec![0.0; width + 2];
        let totals = stratum_totals(&base, &strata);
        let other_totals = stratum_totals(&base, &other);
        // the numerators over the denominator
        let z = totals[width + 1];
        let of =
            |t: &[f64]| -> Vec<f64> { t[..=width].iter().map(|&x| x / t[width + 1]).collect() };
        let variances = stratified(&base, &strata, of);
        let other_variances = stratified(&base, &other, of);
        value.push(
            (0..width)
                .map(|w| Complex::new(totals[w] / z, other_totals[w] / z))
                .collect(),
        );
        // the larger standard error of the two parts
        error.push(
            (0..width)
                .map(|w| variances[w].max(other_variances[w]).sqrt())
                .collect(),
        );
        norm.push(SampleEstimate {
            mean: totals[width] / z,
            error: variances[width].sqrt(),
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error,
        norm,
    })
}

/// The rows of every start vector at the inverse temperature of the row
/// `k`, rescaled to the reference energy `e_0` and gathered by block:
/// `pick` the real or the imaginary row of a start vector.
fn rescaled<'a>(
    samples: &[&'a Sample],
    dims: &[usize],
    beta: f64,
    e_0: f64,
    k: usize,
    pick: impl Fn(&'a Sample, usize) -> &'a Vec<f64>,
) -> Vec<(f64, Vec<Vec<f64>>)> {
    let mut scaled: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
    let mut last = usize::MAX;
    for &sample in samples {
        let scale = (-beta * (sample.lines.shift - e_0)).exp();
        let row = pick(sample, k)
            .iter()
            .map(|&x| scale * x)
            .collect::<Vec<f64>>();
        if sample.b != last {
            scaled.push((dims[sample.b] as f64, Vec::new()));
            last = sample.b;
        }
        let block = scaled.len() - 1;
        scaled[block].1.push(row);
    }
    scaled
}

/// The correlation function of the operators `a` and `b` over the states
/// of the `blocks` of `space` at every inverse temperature of `betas` and
/// every frequency of `omega`, in their order, by the finite-temperature
/// Lanczos method in its spectral form:
///
/// `C_ba(omega) = sum_b (D_b / R_b) sum_r sum_{ij} <r|i> <i|b|j~> <j~| a r>
/// e^{-beta (eps_i - s_r)} L_eta(omega - (eps~_j - eps_i)) / Z`,
///
/// with `Z` the same sum without the amplitudes and the Lorentzian, over
/// `R_b` Gaussian start vectors `|r>` of every block; `|i>` the Ritz
/// vectors of the Krylov space of `|r>`, of the energies `eps_i` and
/// `s_r` the lowest of them, `|j~>` those of the Krylov space of
/// `a|r>`, of the energies `eps~_j`, in the block `a` maps the block
/// into. With `b` unset it is `a^dag`: the self-correlation of `a`,
/// `<a^dag a>`, real and positive. With `b` set the function is complex:
/// `value` holds both parts, `error` the larger standard error of the
/// two, and `norm`, the integral of the unbroadened function, its real
/// part alone, as in `dynamics_zero`. A `b` that maps a block elsewhere
/// than `a` adds the denominators of the block alone, the function being
/// zero there. With complete Krylov spaces the integral of the spectrum
/// is `<b a>` over the thermal state; the trace runs over the `blocks`
/// given.
///
/// Every start vector is tridiagonalized once in each of the two
/// blocks, at most `opts.krylov` vectors, and the two bases are kept:
/// there is no path without a stored basis, and no continued fraction is
/// closed: the terminator of `dynamics_zero` has no counterpart here. A
/// block `a` maps to nothing adds its denominators alone. The standard
/// errors are the stratified Jackknife of `ltlm`; a block of fewer than
/// two start vectors gives none. `a` and `b` need not be Hermitian, and
/// no Hermiticity is checked.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses beyond
/// the shard, for no inverse temperature or one that is not finite and
/// non-negative, for a block without a state, no sample, and the errors
/// of the operators;
/// `Error::CapacityExceeded` when the two bases of a sample do not fit
/// `opts.budget`, or a sample beside what the call holds.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsThermalOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_thermal";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts.samples)?;
    let engine = Engine::enumerated(
        opts.krylov,
        opts.broadening,
        DynamicsTerminator::Open,
        opts.budget,
    )
    .sampled(opts.samples, opts.seed);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, b, |_, _| true)?;
    let dims: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
    let gathered: Vec<&Sample> = samples.iter().collect();
    reduce_dynamics(
        CALLER,
        betas,
        omega,
        size_of::<Sample>() * samples.len(),
        limits.total,
        &dims,
        &gathered,
    )
}

/// One shard of `dynamics_thermal`: the start vectors of the `(block,
/// sample)` pairs the `shard` holds among those of the complete input,
/// a block at the position `b` and the start vector number
/// `i` when `shard.holds(b + i)`. Every start vector is that of
/// `dynamics_thermal` for the same `(seed, b, i)`, bit for bit, so that
/// `dynamics_merge` of the parts of every shard gives the estimate of
/// `dynamics_thermal` itself. Only the blocks the shard takes a start
/// vector of are built.
///
/// The part keeps the numerators and the denominators of every start
/// vector it took, their real and their imaginary parts: the caller holds
/// that memory. The parts must come of one pair of operators.
///
/// # Errors
/// Returns the errors of `dynamics_thermal`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsThermalOpts,
    shard: Shard,
) -> Result<DynamicsPart, Error> {
    const CALLER: &str = "dynamics_thermal_part";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts.samples)?;
    let engine = Engine::enumerated(
        opts.krylov,
        opts.broadening,
        DynamicsTerminator::Open,
        opts.budget,
    )
    .sampled(opts.samples, opts.seed);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, b, |b, i| shard.holds(b + i))?;
    Ok(DynamicsPart {
        shard,
        betas: betas.to_vec(),
        omega: omega.to_vec(),
        blocks: manifest_of(blocks, opts.samples),
        samples,
    })
}

/// Refuse a call without start vectors.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when `samples` is zero.
fn check_samples(caller: &str, samples: usize) -> Result<(), Error> {
    if samples == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one sample is needed"
        )));
    }
    Ok(())
}

/// The estimate of `dynamics_thermal` from the `parts` of its shards:
/// the parts checked, spliced back in the order of the blocks and of the
/// start vectors, and summed as `dynamics_thermal` sums them. With the
/// parts of every shard of one call the result is that of the call
/// itself, bit for bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures, on the frequencies or
/// on the blocks of the input, when two parts are the same shard, when a
/// part holds a start vector outside the list of the blocks or not one of
/// its own shard's, when the start vectors of a block are not all here or come
/// twice, or when what a start vector adds is not a finite row per
/// inverse temperature. The parts must come of one Hamiltonian, one
/// operator and one seed: that is for the caller to make sure of.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts and the outputs do not fit the dense budget.
pub fn dynamics_merge(parts: &[DynamicsPart]) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_merge";
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(format!("{CALLER}: no part to merge")));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count() != first.shard.count() {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is one of {} shards, the first part of {}",
                part.shard.count(),
                first.shard.count()
            )));
        }
        let other = if part.betas != first.betas {
            Some("other inverse temperatures than the first part".to_owned())
        } else if part.omega != first.omega {
            Some("other frequencies than the first part".to_owned())
        } else if part.blocks.len() != first.blocks.len() {
            Some(format!(
                "{} blocks against {}",
                part.blocks.len(),
                first.blocks.len()
            ))
        } else {
            part.blocks
                .iter()
                .zip(&first.blocks)
                .enumerate()
                .find(|(_, (one, other))| one != other)
                .map(|(b, (one, other))| {
                    format!(
                        "the block {b} of {} states, {} start vectors against {}, {}",
                        one.dim, one.count, other.dim, other.count
                    )
                })
        };
        if let Some(other) = other {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} was taken on {other}"
            )));
        }
    }
    let counts: Vec<Vec<usize>> = parts
        .iter()
        .map(|part| part.blocks.iter().map(|block| block.count).collect())
        .collect();
    let read: Vec<Part<'_, '_, Sample>> = parts
        .iter()
        .zip(&counts)
        .map(|(part, counts)| Part {
            shard: part.shard,
            counts,
            samples: &part.samples,
        })
        .collect();
    let width = first.omega.len();
    distinct(CALLER, &read)?;
    // the imaginary rows beside the real ones: one finite row of the same
    // shape per inverse temperature
    for (k, part) in parts.iter().enumerate() {
        for sample in &part.samples {
            let (b, i) = sample.place();
            let found = &sample.lines.imaginary;
            if found.len() != first.betas.len()
                || found
                    .iter()
                    .any(|row| row.len() != width + 2 || row.iter().any(|x| !x.is_finite()))
            {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds the start vector {i} of the block {b} whose \
                     imaginary rows are not one of {} finite numbers per inverse temperature",
                    width + 2
                )));
            }
        }
    }
    // the rows of the reduction of all the parts and the outputs: within
    // the dense budget, checked before the samples are read
    let count: usize = parts
        .iter()
        .try_fold(0usize, |n, part| n.checked_add(part.samples.len()))
        .ok_or(uncountable(DENSE_BUDGET))?;
    let reduction = dynamics_reduction_bytes(DENSE_BUDGET, width, first.betas.len(), count, 0)?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    let spliced = splice(
        CALLER,
        DYNAMICS_WORDS,
        &read,
        first.betas.len(),
        width + 2,
        width,
    )?;
    let gathered: Vec<&Sample> = spliced.into_iter().flatten().collect();
    let dims: Vec<usize> = first.blocks.iter().map(|block| block.dim).collect();
    reduce_dynamics(
        CALLER,
        &first.betas,
        &first.omega,
        size_of::<&Sample>(),
        DENSE_BUDGET,
        &dims,
        &gathered,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::grid;

    use crate::basis::{Charge, Sector};
    use crate::lineshape::Broadening;
    use crate::sampling::{DynamicsLowOpts, DynamicsZeroOpts};
    use crate::testing::{chain, splus, sz};

    use crate::krylov::EigensolverOpts;

    use crate::correlation::{dynamics_low, dynamics_zero};

    /// What cannot be taken is refused, with the name of the function
    /// first: no frequency or one that is not finite, a broadening that
    /// is not positive, no Krylov vector, a shard in the Lanczos
    /// options, no inverse temperature or one that is negative, no
    /// sample, and a part that another part
    /// contradicts, that repeats a shard, that holds a start vector not
    /// its own, that is not finite or whose start vectors are not all
    /// here.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(even.len(), 20);
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 1.0, 0.1);
        let opts = DynamicsZeroOpts::default();
        let refused = |found: Result<Dynamics, Error>, message: &str| match found {
            Err(Error::InvalidInput(found)) if found == message => {}
            other => panic!("{other:?}, wanted {message:?}"),
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[], &opts),
            "dynamics_zero: at least one frequency is needed",
        );
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[0.0, f64::NAN], &opts),
            "dynamics_zero: the frequencies must be finite",
        );
        for (broadening, told) in [(0.0, "0"), (-0.1, "-0.1")] {
            refused(
                dynamics_zero(
                    h,
                    space,
                    &blocks,
                    &a,
                    None,
                    &omega,
                    &DynamicsZeroOpts {
                        broadening: Broadening::Lorentzian(broadening),
                        ..opts.clone()
                    },
                ),
                &format!("dynamics_zero: the broadening must be finite and positive, got {told}"),
            );
        }
        refused(
            dynamics_zero(
                h,
                space,
                &blocks,
                &a,
                None,
                &omega,
                &DynamicsZeroOpts {
                    krylov: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_zero: at least one Krylov vector is needed",
        );
        let sharded = DynamicsZeroOpts {
            lanczos: EigensolverOpts {
                shard: Some(Shard::new(0, 2)),
                ..EigensolverOpts::default()
            },
            ..opts.clone()
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &omega, &sharded),
            "dynamics_zero: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[],
                &a,
                None,
                &omega,
                &DynamicsLowOpts::default(),
            ),
            "dynamics_low: at least one inverse temperature is needed",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[2.0, -1.0],
                &a,
                None,
                &omega,
                &DynamicsLowOpts::default(),
            ),
            "dynamics_low: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_low(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &DynamicsLowOpts {
                    lanczos: sharded.lanczos.clone(),
                    ..DynamicsLowOpts::default()
                },
            ),
            "dynamics_low: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: at least one inverse temperature is needed",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[f64::INFINITY],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &DynamicsThermalOpts {
                    samples: 0,
                    ..DynamicsThermalOpts::default()
                },
            ),
            "dynamics_thermal: at least one sample is needed",
        );
        // the target block not in the list
        refused(
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts),
            "dynamics_zero: the block the operator maps the block 0 into is not among the blocks",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &splus(0),
                None,
                &omega,
                &DynamicsThermalOpts::default(),
            ),
            "dynamics_thermal: the block the operator maps the block 0 into is not among the \
             blocks",
        );

        // the parts
        refused(dynamics_merge(&[]), "dynamics_merge: no part to merge");
        let opts = DynamicsThermalOpts {
            samples: 4,
            ..DynamicsThermalOpts::default()
        };
        let part = |index: usize| {
            dynamics_thermal_part(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                None,
                &omega,
                &opts,
                Shard::new(index, 2),
            )
            .expect("part")
        };
        let (first, second) = (part(0), part(1));
        dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        refused(
            dynamics_merge(std::slice::from_ref(&first)),
            "dynamics_merge: the start vectors are not all here: the block 0 misses 2 of its 4 \
             start vectors, the numbers [1, 3]",
        );
        refused(
            dynamics_merge(&[first.clone(), first.clone()]),
            "dynamics_merge: the part 1 is the shard 0 of 2 a second time",
        );
        let mut other = second.clone();
        other.omega[0] += 0.5;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other frequencies than the first part",
        );
        let mut other = second.clone();
        other.betas[0] = 3.0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other inverse temperatures than the first \
             part",
        );
        let mut other = second.clone();
        other.blocks[0].dim += 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on the block 0 of 21 states, 4 start vectors \
             against 20, 4",
        );
        let mut other = second.clone();
        other.shard = Shard::new(1, 3);
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 is one of 3 shards, the first part of 2",
        );
        let mut other = second.clone();
        other.samples[0].i = 0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1, the shard 1 of 2, holds the start vector 0 of the block \
             0, not one of its own",
        );
        let mut other = second.clone();
        other.samples[0].i = 4;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds the start vector 4 of the block 0, which has 4",
        );
        let mut other = second.clone();
        other.samples[0].b = 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a sample of the block 1, the input has 1 blocks",
        );
        let mut other = second.clone();
        other.samples[0].lines.shift = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 whose Ritz value is \
             not finite",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows.clear();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with 0 rows for 1 \
             inverse temperatures",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0].pop();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row of 22 \
             numbers for 21 frequencies",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0][0] = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row that is not \
             finite",
        );
        // the imaginary rows beside the real ones
        let told = "dynamics_merge: the part 1 holds the start vector 1 of the block 0 whose imaginary rows are not one of 23 finite numbers per inverse temperature";
        let mut other = second.clone();
        other.samples[0].lines.imaginary.clear();
        refused(dynamics_merge(&[first.clone(), other]), told);
        let mut other = second.clone();
        other.samples[0].lines.imaginary[0][0] = f64::NAN;
        refused(dynamics_merge(&[first.clone(), other]), told);
        let mut other = second.clone();
        other.samples.swap(0, 1);
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the samples of the part 1 are not in the order of the blocks and of \
             the start vectors, from the sample 1",
        );
    }
}
