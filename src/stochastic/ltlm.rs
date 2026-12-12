//
// Project : RustED (风荷)
// File    : src/stochastic/ltlm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the low-temperature Lanczos correction: the thermally
//           relevant states enumerated, the rest of every block
//           estimated over Gaussian start vectors
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::Space;
use crate::diagonalization::{PartialBlock, PartialThermal};
use crate::error::Error;
use crate::iterative::{Krylov, LanczosOpts, Product, Rng, Tridiagonal};
use crate::ops::{Action, Expr};
use crate::symmetry::BlockBasis;

use crate::capacity::DENSE_BUDGET;

use crate::diagonalization::diagonalize_thermal;
use crate::iterative::{inner, normalize, project, tridiagonalize_deflated, tridiagonalize_free};

use super::{Estimate, Ftlm, Held, Limits, Path};

use super::{gaussian_unit, over, path, sample_peak, small_problem, uncountable};

/// The options of the low-temperature Lanczos correction.
#[derive(Clone, Debug, PartialEq)]
pub struct LtlmOpts {
    /// The bound on the omitted weight of the enumeration, its `cutoff`:
    /// the enumeration ends once the shifted weight of the states it left
    /// out is at most `cutoff` times that of the states it kept. In
    /// `[0, 1)`; not used when `max_states` is `0`.
    pub cutoff: f64,

    /// The largest number of low states the enumeration keeps over all
    /// the blocks, its `max_states`. `0` for no enumeration: every block
    /// is estimated over its start vectors alone.
    pub max_states: usize,

    /// The options of the Lanczos searches of the enumeration. Not used
    /// when `max_states` is `0`; a shard is refused, every block is taken.
    pub lanczos: LanczosOpts,

    /// Start vectors per block, for the states that are no low states.
    /// A block of fewer than two gives no standard error.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the number of the
    /// states that are no low states of the block at most: the vectors
    /// `|psi>` are exact for a complete Krylov space on the path that
    /// keeps the Krylov bases.
    pub krylov: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time, as `FtlmOpts::budget`. The
    /// eigenvectors of the low states are kept for the whole call and
    /// count against the budget of the call.
    pub budget: usize,
}

impl Default for LtlmOpts {
    /// The cutoff `1e-9`, twenty low states and twenty start vectors per
    /// block, two hundred Krylov vectors, the seed `1`, the default
    /// options of the Lanczos searches and the dense budget.
    fn default() -> Self {
        Self {
            cutoff: 1e-9,
            max_states: 20,
            lanczos: LanczosOpts::default(),
            samples: 20,
            krylov: 200,
            seed: 1,
            budget: DENSE_BUDGET,
        }
    }
}

/// The estimate by the low-temperature Lanczos correction, at every
/// inverse temperature given.
#[derive(Clone, Debug)]
pub struct Ltlm {
    /// The low states the exact part is built on, with what
    /// `diagonalize_thermal` reports of the enumeration; `None` when
    /// `max_states` is `0`.
    pub low: Option<PartialThermal>,

    /// The estimate at every inverse temperature, in the order given: the
    /// rows of `ftlm`, `emin` the reference energy `E_ref`.
    pub results: Vec<Ftlm>,

    /// The share of the low states in the partition function at every
    /// inverse temperature, `sum_b sum_k w_b k / Z`, with its standard
    /// error; zero when `max_states` is `0`.
    pub kept: Vec<Estimate>,
}

/// A low state of a block and what it adds to the numerators: its
/// energy, `<v|H|v>`, `<v|H^2|v>` and `<v|O|v>` for every observable.
struct Kept {
    /// The energy `E_b k`.
    energy: f64,

    /// `<v|H|v>`.
    hamiltonian: f64,

    /// `<v|H^2|v>`.
    square: f64,

    /// `<v|O|v>` for every observable, in the order they are given.
    observables: Vec<f64>,
}

/// What one start vector adds to the sums of a thermal estimate, per
/// inverse temperature, on the scale of its `shift`: the rows of
/// `observables + 4` numbers. The partition function
/// `<r| e^{-beta (H - shift)} |r>`, the first two moments of the energy,
/// `<psi|O|psi>` per observable for
/// `|psi> = e^{-beta (H - shift) / 2} |r>`, and a zero in the place of
/// the share of the low states of `ltlm`. The moments are taken in the
/// form of the method: `<psi|H|psi>` and `<psi|H^2|psi>` by `ltlm`, the
/// spectral measure of the Krylov space by `canonical_tpq`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Draw {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(super) shift: f64,

    /// One row per inverse temperature.
    pub(super) rows: Vec<Vec<f64>>,
}

/// What a block adds to the sums: its low states, the number of its
/// other states and what the start vectors taken among them add.
struct Taken {
    /// The low states, in the order the enumeration kept them.
    kept: Vec<Kept>,

    /// The states that are no low states, `D_b - M_b`.
    complement: usize,

    /// The start vectors, in their order.
    draws: Vec<Draw>,
}

/// The inverse temperatures of a call, and their halves: the exponents of
/// the vectors `|psi>`.
#[derive(Clone, Copy)]
pub(super) struct Temperatures<'a> {
    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// Their halves, `beta / 2`.
    pub(super) halves: &'a [f64],
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
struct Call<'a> {
    /// The Hamiltonian.
    h: &'a Expr,

    /// The space.
    space: &'a Space,

    /// The observables.
    observables: &'a [Expr],

    /// The options.
    opts: &'a LtlmOpts,

    /// The limits of the whole call.
    limits: Limits,
}

/// What the Krylov space of a start vector gives for its rows: the lowest
/// Ritz value, the partition function of the start vector from the
/// spectral measure, and the vectors `|psi>`.
struct Propagated {
    /// The lowest Ritz value, the shift of the rows.
    shift: f64,

    /// `<r| e^{-beta (H - shift)} |r>`, one per inverse temperature.
    traces: Vec<f64>,

    /// `|psi> = e^{-beta (H - shift) / 2} |r>`, one per inverse
    /// temperature.
    psis: Vec<Vec<Complex>>,
}

/// Reject unusable options and inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or an inverse temperature that
/// is not usable.
fn check(opts: &LtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(
            "ltlm: at least one inverse temperature is needed".to_owned(),
        ));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ltlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    if opts.samples == 0 {
        return Err(Error::InvalidInput(
            "ltlm: at least one sample is needed".to_owned(),
        ));
    }
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ltlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.max_states > 0
        && let Some(shard) = &opts.lanczos.shard
    {
        return Err(Error::InvalidInput(format!(
            "ltlm: the Lanczos options name the shard {} of {}; every block is taken",
            shard.index, shard.count
        )));
    }
    Ok(())
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `4 + observables` numbers.
pub(super) fn per_draw(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(4)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Draw>())
}

/// The bytes of the eigenvectors of the low states of the enumeration,
/// by the capacity of their allocations, saturated.
fn vectors_of(low: &PartialThermal) -> usize {
    let mut bytes = 0usize;
    for block in &low.blocks {
        bytes = bytes
            .saturating_add(
                block
                    .evecs
                    .capacity()
                    .saturating_mul(size_of::<Vec<Complex>>()),
            )
            .saturating_add(block.evecs.iter().fold(0usize, |held, v| {
                held.saturating_add(v.capacity().saturating_mul(size_of::<Complex>()))
            }));
    }
    bytes
}

/// The Gaussian start vector `r` of the block `b`: the vector of the
/// generator of the `seed` for it, projected onto the complement of the
/// `low` states and normalized, isotropic in that complement. Without
/// `low` states it is the Gaussian vector itself, the start of
/// `canonical_tpq`.
pub(super) fn gaussian_start(
    seed: u64,
    b: usize,
    r: usize,
    dim: usize,
    low: &[Vec<Complex>],
) -> Vec<Complex> {
    // mixed as `ftlm` mixes the seeds of its start vectors, and never
    // zero: a state of zero is one the generator would keep
    let mixed = (seed
        ^ (b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (r as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        | 1;
    let mut rng = Rng(mixed);
    let mut v = gaussian_unit(dim, &mut rng);
    project(&mut v, low);
    normalize(&mut v);
    v
}

/// `<r| e^{-beta (H - shift)} |r>` for every inverse temperature, from
/// the spectral measure of the Krylov space of `r`.
fn spectral_traces(values: &[f64], weights: &[f64], betas: &[f64], shift: f64) -> Vec<f64> {
    betas
        .iter()
        .map(|&beta| {
            values
                .iter()
                .zip(weights)
                .map(|(&theta, &weight)| weight * (-beta * (theta - shift)).exp())
                .sum()
        })
        .collect()
}

/// `Propagated` through the Krylov basis kept, deflated from the low
/// states: one eigendecomposition for every inverse temperature.
///
/// # Errors
///
/// Returns the errors of the spectral measure of the Krylov space.
fn from_basis(space: &Krylov, temperatures: &Temperatures<'_>) -> Result<Propagated, Error> {
    let (values, weights) = space.spectral_measure()?;
    let shift = values[0];
    Ok(Propagated {
        traces: spectral_traces(&values, &weights, temperatures.betas, shift),
        psis: space.exp_minus(temperatures.halves, shift)?,
        shift,
    })
}

/// `Propagated` through the recurrence without its basis: the second pass
/// regenerates the vectors with the `deflated` product of the first pass.
///
/// # Errors
///
/// Returns the errors of the spectral measure of the Krylov space.
fn from_recurrence(
    space: &Tridiagonal,
    dim: usize,
    deflated: &Product,
    start: &[Complex],
    temperatures: &Temperatures<'_>,
) -> Result<Propagated, Error> {
    let (values, weights) = space.spectral_measure()?;
    let shift = values[0];
    Ok(Propagated {
        traces: spectral_traces(&values, &weights, temperatures.betas, shift),
        psis: space.exp_minus(dim, deflated, start, temperatures.halves, shift)?,
        shift,
    })
}

/// The rows of the start vector `start` of a block on the `path`: the
/// Krylov space of the complement of the `low` states, at most `krylov`
/// vectors, gives the shift, the partition function and the vectors
/// `|psi>`; the Hamiltonian and the `ops` act on every `|psi>` for the
/// diagonal forms, `<psi|H^2|psi>` being `|H psi|^2`.
///
/// # Errors
/// Returns the errors of `tridiagonalize_deflated` or of
/// `tridiagonalize_free`, of `eigh` and of the products.
fn draw(
    action: &Action,
    ops: &[Action],
    low: &[Vec<Complex>],
    start: &[Complex],
    krylov: usize,
    temperatures: &Temperatures<'_>,
    path: Path,
) -> Result<Draw, Error> {
    let Temperatures { betas, halves: _ } = *temperatures;
    let dim = action.dim();
    // `P H P`, `P` the projector onto the complement of the low states:
    // the product of the path without a stored basis, the same one in its
    // two passes
    let deflated = |x: &[Complex]| -> Result<Vec<Complex>, Error> {
        let mut y = action.apply(x)?;
        project(&mut y, low);
        project(&mut y, low);
        Ok(y)
    };
    let Propagated {
        shift,
        traces,
        psis,
    } = match path {
        Path::Basis => {
            let matvec = |x: &[Complex]| action.apply(x);
            from_basis(
                &tridiagonalize_deflated(dim, &matvec, start, krylov, low)?,
                temperatures,
            )?
        }
        Path::Free => from_recurrence(
            &tridiagonalize_free(dim, &deflated, start, krylov)?,
            dim,
            &deflated,
            start,
            temperatures,
        )?,
    };
    let mut rows = Vec::with_capacity(betas.len());
    for (trace, psi) in traces.into_iter().zip(&psis) {
        let acted = action.apply(psi)?;
        let mut row = Vec::with_capacity(4 + ops.len());
        row.extend([trace, inner(psi, &acted).re, inner(&acted, &acted).re]);
        for op in ops {
            row.push(inner(psi, &op.apply(psi)?).re);
        }
        row.push(0.0);
        rows.push(row);
    }
    Ok(Draw { shift, rows })
}

/// The refusal of the observable `o` on the block `b`, reported for the
/// `caller`: what is not a question of memory is reported as an input
/// the caller cannot take, its cause in the message.
pub(super) fn refused(caller: &str, o: usize, b: usize, error: Error) -> Error {
    match error {
        Error::CapacityExceeded { .. } => error,
        error => Error::InvalidInput(format!(
            "{caller}: the observable {o} cannot be taken on the block {b}: {error}"
        )),
    }
}

/// The block `basis` at the position `b` of the list, with the `low`
/// states the enumeration kept in it: the operators built one at a time,
/// each within what the call holds already (`held`), their bytes charged
/// while the block lasts; what the low states add, then the start vectors
/// of the other states, started once their records, the rows of the
/// reduction and one sample fit beside the operators and what is kept.
///
/// # Errors
/// Returns the errors of `ltlm`.
fn take_block(
    call: &Call<'_>,
    basis: &BlockBasis,
    low: Option<&PartialBlock>,
    b: usize,
    temperatures: &Temperatures<'_>,
    held: &mut Held,
) -> Result<Taken, Error> {
    let Call {
        h,
        space,
        observables,
        opts,
        limits,
    } = *call;
    let betas = temperatures.betas.len();
    // the Hamiltonian, then the observables, one at a time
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
            .map_err(|error| refused("ltlm", o, b, error))?;
        let bytes = built.bytes();
        held.resident += bytes;
        ops_resident += bytes;
        ops.push(built);
    }

    // the low states with what they add to the numerators
    let states: &[Vec<Complex>] = low.map_or(&[], |low| &low.evecs);
    let energies: &[f64] = low.map_or(&[], |low| &low.evals);
    let mut kept = Vec::with_capacity(states.len());
    for (&energy, state) in energies.iter().zip(states) {
        let acted = action.apply(state)?;
        let values = ops
            .iter()
            .map(|op| Ok(inner(state, &op.apply(state)?).re))
            .collect::<Result<Vec<f64>, Error>>()?;
        kept.push(Kept {
            energy,
            hamiltonian: inner(state, &acted).re,
            square: inner(&acted, &acted).re,
            observables: values,
        });
    }

    let dim = action.dim();
    let complement = dim - states.len();
    let draws = if complement == 0 {
        Vec::new()
    } else {
        let krylov = opts.krylov.min(complement);
        // the Hamiltonian has its image beside the observables, for the
        // energy: counted as one more of them
        let images = observables.len() + 1;
        // the small dense problem of every start vector, then the path
        // of the block and the peak of one sample: refused before any
        // large allocation
        small_problem(krylov)?;
        let path = path(dim, krylov, betas, images, opts.budget)?;
        let peak =
            sample_peak(&action, krylov, path, betas, images).ok_or(uncountable(limits.total))?;
        if peak > limits.total {
            return Err(Error::CapacityExceeded {
                requested: peak,
                limit: limits.total,
            });
        }
        // the records of the block are reserved before its start vectors
        // start
        let records = per_draw(betas, observables.len())
            .and_then(|per| per.checked_mul(opts.samples))
            .ok_or(uncountable(limits.total))?;
        let at_once = held.admit(records, peak, opts.budget, limits)?;
        let one = |r: usize| {
            draw(
                &action,
                &ops,
                states,
                &gaussian_start(opts.seed, b, r, dim, states),
                krylov,
                temperatures,
                path,
            )
        };
        let draws = if action.rows_parallel() {
            // the product of the rows of the block takes the threads: the
            // start vectors one at a time, outside the pools of `over`
            (0..opts.samples)
                .map(one)
                .collect::<Result<Vec<_>, Error>>()?
        } else {
            over(opts.samples, at_once, one)?
        };
        held.kept += records;
        draws
    };
    // the low states and what they add are kept for the reduction
    held.kept += kept
        .iter()
        .fold(kept.capacity() * size_of::<Kept>(), |bytes, state| {
            bytes + state.observables.capacity() * size_of::<f64>()
        });
    // the operators of the block go with the block
    drop(ops);
    drop(action);
    held.resident -= action_bytes + ops_resident;
    held.kept -= ops_bytes;
    Ok(Taken {
        kept,
        complement,
        draws,
    })
}

/// Every quantity of the totals `t` at the inverse temperature `beta`,
/// the sums shifted by `e_ref`: the partition function, the energy, the
/// heat capacity, the entropy, the observables and the share of the low
/// states. The free energy is taken from the partition function apart.
pub(super) fn quantities(beta: f64, e_ref: f64, t: &[f64]) -> Vec<f64> {
    let (z, a, b) = (t[0], t[1], t[2]);
    let u = a / z;
    let mut found = vec![
        z,
        u,
        beta * beta * (b / z - u * u),
        z.ln() + beta * (u - e_ref),
    ];
    found.extend(t[3..t.len() - 1].iter().map(|&value| value / z));
    found.push(t[t.len() - 1] / z);
    found
}

/// The variances of the quantities by the stratified Jackknife over the
/// start vectors. `base` is the exact part of the totals, the low states;
/// `strata` the weight of one start vector of every block, `D_b - M_b`,
/// with the rows of its start vectors on the scale of the reference
/// energy; `quantities` gives the quantities of the totals. For every
/// start vector `r` of a block of `R` start vectors the totals without
/// it, the random part of the block rescaled to `R - 1` start vectors,
/// give `theta_{b,-r}`, and the variance of a quantity is
/// `sum_b (R - 1) / R sum_r (theta_{b,-r} - mean_r theta_{b,-r})^2`. A
/// block of fewer than two start vectors contributes nothing.
pub(super) fn stratified(
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    quantities: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let mut totals = base.to_vec();
    for (weight, rows) in strata {
        for row in rows.iter() {
            for (total, &value) in totals.iter_mut().zip(row.iter()) {
                *total += weight / rows.len() as f64 * value;
            }
        }
    }
    let mut variances = vec![0.0; quantities(&totals).len()];
    for (weight, rows) in strata {
        let count = rows.len();
        if count < 2 {
            continue;
        }
        let sums: Vec<f64> = (0..totals.len())
            .map(|w| rows.iter().map(|row| row[w]).sum())
            .collect();
        let deviations: Vec<Vec<f64>> = rows
            .iter()
            .map(|row| {
                let mut without = totals.clone();
                for ((total, &sum), &value) in without.iter_mut().zip(&sums).zip(row.iter()) {
                    // the random part of the block without the start
                    // vector, rescaled to `count - 1` of them
                    *total += weight * ((sum - value) / (count - 1) as f64 - sum / count as f64);
                }
                quantities(&without)
            })
            .collect();
        for (q, variance) in variances.iter_mut().enumerate() {
            let mean = deviations.iter().map(|d| d[q]).sum::<f64>() / count as f64;
            *variance += (count - 1) as f64 / count as f64
                * deviations
                    .iter()
                    .map(|d| (d[q] - mean) * (d[q] - mean))
                    .sum::<f64>();
        }
    }
    variances
}

/// The rows and the share of the low states at every inverse temperature:
/// the sums shifted by the reference energy, summed as `ltlm` sums them,
/// every quantity with the standard error of the stratified Jackknife.
/// The `held` bytes the call keeps are counted beside the rows of the
/// reduction, one inverse temperature at a time, and the outputs, within
/// the `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no state is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
fn reduce(
    betas: &[f64],
    observables: usize,
    held: usize,
    limit: usize,
    low: Option<&PartialThermal>,
    data: &[Taken],
) -> Result<(Vec<Ftlm>, Vec<Estimate>), Error> {
    // the reference energy: the lowest energy of the enumeration over
    // every block, the lowest Ritz value met without an enumeration
    let e_ref = low.map_or_else(
        || {
            data.iter()
                .flat_map(|block| &block.draws)
                .map(|draw| draw.shift)
                .fold(f64::INFINITY, f64::min)
        },
        |low| low.emin,
    );
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "ltlm: the blocks hold no state".to_owned(),
        ));
    }
    let width = observables + 4;
    let count = data
        .iter()
        .try_fold(0usize, |n, block| n.checked_add(block.draws.len()))
        .ok_or(uncountable(limit))?;
    // the rows of one inverse temperature, and the outputs
    let row = width
        .checked_mul(8)
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>()))
        .ok_or(uncountable(limit))?;
    let rows = count.checked_mul(row).ok_or(uncountable(limit))?;
    let outputs = betas
        .len()
        .checked_mul(size_of::<Ftlm>() + size_of::<Estimate>())
        .ok_or(uncountable(limit))?;
    let needed = held
        .checked_add(rows)
        .and_then(|n| n.checked_add(outputs))
        .ok_or(uncountable(limit))?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let mut results = Vec::with_capacity(betas.len());
    let mut shares = Vec::with_capacity(betas.len());
    for (j, &beta) in betas.iter().enumerate() {
        // the exact part, and the start vectors of every block rescaled to
        // the reference energy
        let mut base = vec![0.0; width];
        let mut kept_rows: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
        for block in data {
            for state in &block.kept {
                let weight = (-beta * (state.energy - e_ref)).exp();
                let mut row = vec![weight, weight * state.hamiltonian, weight * state.square];
                row.extend(state.observables.iter().map(|&value| weight * value));
                row.push(weight);
                for (total, &value) in base.iter_mut().zip(row.iter()) {
                    *total += value;
                }
            }
            if block.draws.is_empty() {
                continue;
            }
            let rows = block
                .draws
                .iter()
                .map(|draw| {
                    let scale = (-beta * (draw.shift - e_ref)).exp();
                    draw.rows[j]
                        .iter()
                        .map(|&value| scale * value)
                        .collect::<Vec<f64>>()
                })
                .collect();
            kept_rows.push((block.complement as f64, rows));
        }
        let strata: Vec<(f64, &[Vec<f64>])> = kept_rows
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        // the totals, their quantities, then the Jackknife over the strata
        let mut totals = base.clone();
        for (weight, rows) in &strata {
            for row in rows.iter() {
                for (total, &value) in totals.iter_mut().zip(row.iter()) {
                    *total += weight / rows.len() as f64 * value;
                }
            }
        }
        let of = |t: &[f64]| quantities(beta, e_ref, t);
        let found = of(&totals);
        let variances = stratified(&base, &strata, of);
        let estimate = |q: usize| Estimate {
            mean: found[q],
            error: variances[q].sqrt(),
        };
        let free = if beta == 0.0 {
            None
        } else {
            Some(Estimate {
                mean: e_ref - found[0].ln() / beta,
                error: variances[0].sqrt() / (beta * found[0]),
            })
        };
        let values: Vec<Estimate> = (0..observables).map(|o| estimate(4 + o)).collect();
        results.push(Ftlm {
            beta,
            emin: e_ref,
            partition: estimate(0),
            energy: estimate(1),
            free,
            entropy: estimate(3),
            heat: estimate(2),
            observables: values,
        });
        shares.push(estimate(4 + observables));
    }
    Ok((results, shares))
}

/// The thermodynamic sums and the expectation values of the Hermitian
/// `observables` of the Hamiltonian `h` on the `blocks` of `space` at
/// every inverse temperature of `betas`, in their order, by the
/// low-temperature Lanczos correction of the finite-temperature Lanczos
/// method, in its symmetric form.
///
/// The states of a block `b` of `D_b` states are split in two. The `M_b`
/// low states `|b k>`, of the energies `E_b k`, are enumerated once, at
/// the largest inverse temperature, by `diagonalize_thermal` with
/// `opts.cutoff`, `opts.max_states` and `opts.lanczos`: their part of
/// every sum is exact. The other states are estimated over `opts.samples`
/// start vectors `|b r>`, Gaussian and projected onto the orthogonal
/// complement of the low states, where they are isotropic: `E |r><r|` is
/// `P_b / (D_b - M_b)`, `P_b` the projector onto that complement. With
/// `E_ref` the lowest energy found, `|psi_b r>` the vector
/// `e^{-beta (H - E_ref) / 2} |b r>` and `w_b k` the weight
/// `e^{-beta (E_b k - E_ref)}`,
///
/// `Z = sum_b [ sum_k w_b k + ((D_b - M_b) / R_b) sum_r <psi_b r|psi_b r> ]`
///
/// `N[O] = sum_b [ sum_k w_b k <b k|O|b k> + ((D_b - M_b) / R_b) sum_r <psi_b r|O|psi_b r> ]`
///
/// and `<O> = N[O] / Z`. Every numerator is a diagonal form, the
/// Hamiltonian among the observables: the estimate is exact for any `O`,
/// commuting with `H` or not, once every state is a low state. The vector
/// `|psi>` and the partition function of a start vector come from the
/// Krylov space of that vector in the complement of the low states,
/// through one eigendecomposition for all the inverse temperatures; every
/// start vector shifts its own sums by its lowest Ritz value, rescaled to
/// `E_ref` at the end.
///
/// The rows are those of `ftlm`, with `E_min` the reference energy
/// `E_ref`: the lowest energy the enumeration found over every block, or
/// the lowest Ritz value met without an enumeration (`max_states = 0`).
/// `kept` is the share of the low states in the partition function. The
/// standard errors are a stratified Jackknife over the start vectors of
/// every block; a block of fewer than two start vectors gives none, and
/// `Estimate.error` is the sampling error alone: the ratio `N / Z` of two
/// estimates is biased by `O(1 / R)`, and a block whose Krylov bases do
/// not fit `opts.budget` is handled by the three-term recurrence without
/// them, on `P H P`, an approximation (see `Tridiagonal`) of the same
/// kind as in `ftlm`.
///
/// The path of a block, the memory of its samples, the admission of the
/// whole call and the samples handled at the same time are those of
/// `ftlm`; the eigenvectors of the low states are kept for the whole call
/// and counted in it. Observables must not leave a block.
///
/// # Errors
/// Returns `Error::InvalidInput` for no inverse temperature or one that
/// is not finite and non-negative, no sample, no Krylov vector, a shard
/// in `opts.lanczos`, an observable that is not Hermitian on a block or
/// leaves it, and blocks without a state; the errors of
/// `diagonalize_thermal` for the enumeration; `Error::HermiticityViolation`
/// when `h` is not Hermitian on a block; `Error::CapacityExceeded` as
/// `ftlm` returns it, and when the eigenvectors of the low states, the
/// rows of the reduction or the outputs do not fit the budget of the
/// call; and the errors of `tridiagonalize_deflated`, of
/// `tridiagonalize_free` and of `eigh`.
pub fn ltlm(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    observables: &[Expr],
    opts: &LtlmOpts,
) -> Result<Ltlm, Error> {
    check(opts, betas)?;
    let limits = Limits::new(opts.budget)?;
    // the low states, enumerated once at the largest inverse temperature
    let low = if opts.max_states == 0 {
        None
    } else {
        let largest = betas.iter().copied().fold(0.0, f64::max);
        Some(diagonalize_thermal(
            h,
            space,
            blocks,
            largest,
            opts.cutoff,
            opts.max_states,
            &opts.lanczos,
        )?)
    };
    let halves: Vec<f64> = betas.iter().map(|beta| beta / 2.0).collect();
    let temperatures = Temperatures {
        betas,
        halves: &halves,
    };
    let call = Call {
        h,
        space,
        observables,
        opts,
        limits,
    };
    // the records of the blocks and the eigenvectors of the low states
    // are kept for the whole call
    let mut held = Held {
        kept: size_of::<Taken>()
            .checked_mul(blocks.len())
            .and_then(|n| n.checked_add(low.as_ref().map_or(0, vectors_of)))
            .ok_or(uncountable(limits.total))?,
        ..Held::default()
    };
    let mut data: Vec<Taken> = Vec::with_capacity(blocks.len());
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        // the enumeration keeps one entry per block, in the order of the
        // list
        let kept = low.as_ref().and_then(|low| low.blocks.get(b));
        data.push(take_block(&call, basis, kept, b, &temperatures, &mut held)?);
    }
    let (results, kept) = reduce(
        betas,
        observables.len(),
        held.kept,
        limits.total,
        low.as_ref(),
        &data,
    )?;
    Ok(Ltlm { low, results, kept })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::dense::Matrix;
    use crate::iterative::Shard;
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Elem, Term};
    use crate::stochastic::FtlmOpts;

    use crate::dense::eigh;
    use crate::models::heisenberg_model;
    use crate::stochastic::ftlm;
    use crate::testing::{atom, fock_blocks, hubbard, thermal};

    /// The given `value` is within `1e-12` relative of `expected`.
    fn close(value: f64, expected: f64, what: &str) {
        let missed = (value - expected).abs();
        assert!(
            missed <= 1e-12 * (1.0 + expected.abs()),
            "{what}: {value} against {expected}, missed {missed:e}"
        );
    }

    /// `a x` for the dense `a`.
    fn applied(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|i| x.iter().enumerate().map(|(j, &xj)| a.get(i, j) * xj).sum())
            .collect()
    }

    /// `<x|y>`.
    fn overlap(x: &[Complex], y: &[Complex]) -> Complex {
        x.iter().zip(y).map(|(&a, &b)| a.conj() * b).sum()
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites, open bonds of the
    /// exchange `1`, in the field `field` along `S^z`.
    fn chain(sites: usize, field: f64) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..sites - 1).map(|i| (i, i + 1, 1.0, 1.0)).collect(),
            field,
        })
        .expect("model")
    }

    /// `S^z_0 S^z_1` between the first two sites of a chain of spins.
    fn bond() -> Expr {
        Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(0)), Elem::Sz(FactorId::new(1))],
        )
    }

    /// The hopping `c^dag_{i up} c_{j up} + h.c.` between the sites `i`
    /// and `j`: Hermitian, not commuting with a Hubbard Hamiltonian of a
    /// finite `U`.
    fn hopping(i: usize, j: usize) -> Expr {
        Expr::from_terms(vec![
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(2 * i)),
                    Elem::Annihilate(FactorId::new(2 * j)),
                ],
            ),
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(2 * j)),
                    Elem::Annihilate(FactorId::new(2 * i)),
                ],
            ),
        ])
    }

    /// The dense thermodynamics of the Fock `sector` at the inverse
    /// temperature `beta`, by `eigh`: the energy, the entropy, the heat
    /// capacity and `<O>` of every operator of `observables`.
    fn dense(
        h: &Expr,
        observables: &[Expr],
        space: &Space,
        sector: &Sector,
        beta: f64,
    ) -> (f64, f64, f64, Vec<f64>) {
        let block = h.assemble(space, sector, sector, 0.0).expect("assemble");
        let (e, v) = eigh(&block).expect("eigh");
        let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mean = |f: &dyn Fn(f64) -> f64| {
            weights.iter().zip(&e).map(|(w, x)| w * f(*x)).sum::<f64>() / z
        };
        let energy = mean(&|x| x);
        let second = mean(&|x| x * x);
        let values = observables
            .iter()
            .map(|op| {
                let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
                let rotated = v.adjoint().matmul(&dense).matmul(&v);
                (0..e.len())
                    .map(|n| weights[n] * rotated.get(n, n).re)
                    .sum::<f64>()
                    / z
            })
            .collect();
        (
            energy,
            z.ln() + beta * (energy - e[0]),
            beta * beta * (second - energy * energy),
            values,
        )
    }

    /// With every state a low state (`cutoff = 0`, `max_states` the
    /// number of the states) the correction is the thermal state: on the
    /// Hubbard atom and on the dimer, block by block, the partition
    /// function, the energy, the entropy, the heat capacity and the free
    /// energy are those of `ThermalState` to `1e-12`, every standard
    /// error is zero and the share of the low states is one.
    #[test]
    fn with_every_state_kept_the_correction_is_the_thermal_state() {
        let (atom_space, atom_h, _, _) = atom(4.0, 2.0);
        let (dimer_space, dimer_h) = hubbard(2, 0.5, 1.0, 0.0);
        for (space, h, states) in [
            (&atom_space, &atom_h, 4usize),
            (&dimer_space, &dimer_h, 16usize),
        ] {
            let blocks = fock_blocks(space);
            let opts = LtlmOpts {
                cutoff: 0.0,
                max_states: states,
                ..LtlmOpts::default()
            };
            let betas = [0.0, 0.7, 3.0, 20.0];
            let found = ltlm(h, space, &blocks, &betas, &[], &opts).expect("ltlm");
            let low = found.low.as_ref().expect("enumerated");
            assert!(!low.capped);
            assert_eq!(low.bound, 0.0);
            let kept: usize = low.blocks.iter().map(|block| block.evals.len()).sum();
            assert_eq!(kept, states);
            for (j, &beta) in betas.iter().enumerate() {
                let exact = thermal(h, space, beta);
                let row = &found.results[j];
                let partition = (exact.ln_partition_function() + beta * exact.energy_min()).exp();
                close(row.partition.mean, partition, "the partition function");
                close(row.energy.mean, exact.energy(), "the energy");
                close(row.entropy.mean, exact.entropy(), "the entropy");
                close(row.heat.mean, exact.heat_capacity(), "the heat capacity");
                assert_eq!(
                    (
                        row.partition.error,
                        row.energy.error,
                        row.entropy.error,
                        row.heat.error
                    ),
                    (0.0, 0.0, 0.0, 0.0)
                );
                assert_eq!((found.kept[j].mean, found.kept[j].error), (1.0, 0.0));
                if beta == 0.0 {
                    assert!(row.free.is_none());
                } else {
                    let free = row.free.as_ref().expect("the free energy");
                    close(
                        free.mean,
                        exact.free_energy().expect("free energy"),
                        "the free energy",
                    );
                    assert_eq!(free.error, 0.0);
                }
            }
        }
    }

    /// On the dimer, every state a low state, an observable that does not
    /// commute with the Hamiltonian beside the total number that does: the
    /// symmetric form gives both expectation values exactly, to `1e-12`,
    /// with a zero error.
    #[test]
    fn an_observable_that_does_not_commute_is_taken_exactly() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let number = Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        );
        let observables = [hopping(0, 1), number];
        let whole = Sector::new(&space, &[]).expect("sector");
        for beta in [0.5, 6.0] {
            let opts = LtlmOpts {
                cutoff: 0.0,
                max_states: 16,
                ..LtlmOpts::default()
            };
            let found = ltlm(&h, &space, &blocks, &[beta], &observables, &opts).expect("ltlm");
            let (_, _, _, values) = dense(&h, &observables, &space, &whole, beta);
            for (o, &value) in values.iter().enumerate() {
                close(
                    found.results[0].observables[o].mean,
                    value,
                    "the observable {o}",
                );
                assert_eq!(found.results[0].observables[o].error, 0.0);
            }
        }
    }

    /// The dimer as one block of sixteen states, one low state, a
    /// complete Krylov space and two start vectors: the estimate is, to
    /// `1e-12`, what the same Gaussian start vectors give when they are
    /// propagated by the dense eigendecomposition of the block,
    /// `e^{-beta (H - E_ref) / 2} r` computed here with `eigh`. The search
    /// of the low state is held to `1e-14`: the residual of that state is
    /// what separates `H` from `P H P` on the start vectors. With two
    /// start vectors the standard error of the partition function is the
    /// Jackknife by hand, `(D - M) |z_1 - z_0| / 2`.
    #[test]
    fn the_start_vectors_propagated_by_the_dense_decomposition_give_the_sums() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let whole = Sector::new(&space, &[]).expect("sector");
        let dim = whole.len();
        assert_eq!(dim, 16);
        let blocks = [BlockBasis::Fock(whole.clone())];
        let observable = hopping(0, 1);
        let betas = [0.0, 1.0, 7.0];
        let opts = LtlmOpts {
            cutoff: 0.0,
            max_states: 1,
            samples: 2,
            krylov: dim,
            seed: 7,
            lanczos: LanczosOpts {
                tol: 1e-14,
                ..LanczosOpts::default()
            },
            ..LtlmOpts::default()
        };
        let found = ltlm(
            &h,
            &space,
            &blocks,
            &betas,
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("ltlm");
        let low = found.low.as_ref().expect("enumerated");
        assert_eq!(low.blocks[0].evals.len(), 1);
        let (energy, state) = (low.blocks[0].evals[0], low.blocks[0].evecs[0].clone());
        let e_ref = low.emin;
        // the dense matrices and the eigendecomposition
        let matrix = h.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let matrix_o = observable
            .assemble(&space, &whole, &whole, 0.0)
            .expect("assemble");
        let (e, v) = eigh(&matrix).expect("eigh");
        // the same start vectors as the call took
        let starts: Vec<Vec<Complex>> = (0..opts.samples)
            .map(|r| gaussian_start(opts.seed, 0, r, dim, std::slice::from_ref(&state)))
            .collect();
        // what every start vector adds at every inverse temperature: the
        // partition function, `<psi|H|psi>`, `<psi|H^2|psi>` and
        // `<psi|O|psi>`
        let mut rows: Vec<Vec<[f64; 4]>> = Vec::new();
        for &beta in &betas {
            let mut at = Vec::new();
            for r in &starts {
                // `e^{-beta (H - E_ref) / 2} r` through the dense
                // eigendecomposition
                let mut psi = vec![Complex::ZERO; dim];
                for (n, &en) in e.iter().enumerate() {
                    let component: Complex = (0..dim).map(|i| v.get(i, n).conj() * r[i]).sum();
                    let factor = component * Complex::from((-beta * (en - e_ref) / 2.0).exp());
                    for (x, i) in psi.iter_mut().zip(0..dim) {
                        *x += factor * v.get(i, n);
                    }
                }
                let acted = applied(&matrix, &psi);
                at.push([
                    overlap(&psi, &psi).re,
                    overlap(&psi, &acted).re,
                    overlap(&acted, &acted).re,
                    overlap(&psi, &applied(&matrix_o, &psi)).re,
                ]);
            }
            rows.push(at);
        }
        // the low state, through the dense matrices
        let acted = applied(&matrix, &state);
        let low_row = [
            overlap(&state, &acted).re,
            overlap(&acted, &acted).re,
            overlap(&state, &applied(&matrix_o, &state)).re,
        ];
        let gain = (dim - 1) as f64 / opts.samples as f64;
        for (j, &beta) in betas.iter().enumerate() {
            let weight = (-beta * (energy - e_ref)).exp();
            let mut totals = [
                weight,
                weight * low_row[0],
                weight * low_row[1],
                weight * low_row[2],
                weight,
            ];
            for row in &rows[j] {
                for (total, &value) in totals.iter_mut().zip(row.iter()) {
                    *total += gain * value;
                }
            }
            let [z, a, b, o, low_z] = totals;
            let u = a / z;
            let row = &found.results[j];
            close(row.partition.mean, z, "the partition function");
            close(row.energy.mean, u, "the energy");
            close(
                row.heat.mean,
                beta * beta * (b / z - u * u),
                "the heat capacity",
            );
            close(row.entropy.mean, z.ln() + beta * (u - e_ref), "the entropy");
            close(row.observables[0].mean, o / z, "the observable");
            close(found.kept[j].mean, low_z / z, "the share of the low states");
            let missed = (rows[j][0][0] - rows[j][1][0]).abs();
            close(
                row.partition.error,
                (dim - 1) as f64 * missed / 2.0,
                "the error of the partition function",
            );
        }
    }

    /// The sector of twice the spin projection `0` of the spin-1/2 chain
    /// of ten sites, 252 states, against the dense spectrum: four low
    /// states, eight start vectors of a complete Krylov space, at
    /// `beta = 5` and at `beta = 20`. The energy comes within three
    /// standard errors of the dense value and `1e-12`, the entropy within
    /// three, and the share of the low states within three of the dense
    /// share of the four lowest states.
    #[test]
    fn the_heisenberg_sector_comes_within_the_error_bars() {
        let model = chain(10, 0.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 252);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let opts = LtlmOpts {
            max_states: 4,
            samples: 8,
            krylov: 252,
            ..LtlmOpts::default()
        };
        let betas = [5.0, 20.0];
        let found = ltlm(h, space, &blocks, &betas, &[], &opts).expect("ltlm");
        let low = found.low.as_ref().expect("enumerated");
        assert_eq!(low.blocks[0].evals.len(), 4);
        assert!(low.capped);
        let matrix = h.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let (e, _) = eigh(&matrix).expect("eigh");
        for (j, &beta) in betas.iter().enumerate() {
            let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
            let z: f64 = weights.iter().sum();
            let energy = weights.iter().zip(&e).map(|(w, x)| w * x).sum::<f64>() / z;
            let row = &found.results[j];
            let missed = (row.energy.mean - energy).abs();
            assert!(
                missed <= 3.0 * row.energy.error + 1e-12,
                "beta {beta}: the energy {missed:e} against the bar {}",
                row.energy.error
            );
            let entropy = z.ln() + beta * (energy - e[0]);
            let missed = (row.entropy.mean - entropy).abs();
            assert!(
                missed <= 3.0 * row.entropy.error,
                "beta {beta}: the entropy {missed:e} against the bar {}",
                row.entropy.error
            );
            let share = weights[..4].iter().sum::<f64>() / z;
            let missed = (found.kept[j].mean - share).abs();
            assert!(
                missed <= 3.0 * found.kept[j].error,
                "beta {beta}: the share {missed:e} against the bar {}",
                found.kept[j].error
            );
        }
    }

    /// Without the enumeration (`max_states = 0`) and with a complete
    /// Krylov space the estimate is the one of `ftlm` over its random
    /// start vectors, to the statistical accuracy of both: the sector of
    /// twice the spin projection `1` of the chain of nine sites, 126
    /// states, forty start vectors, one seed. The two estimates are
    /// unbiased, their start vectors of another distribution: the energy,
    /// the entropy, the heat capacity and the bond correlation come within
    /// four standard errors of the dense values and within four of their
    /// combined ones of each other.
    #[test]
    fn without_the_enumeration_the_estimate_is_that_of_ftlm() {
        let model = chain(9, 0.3);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(1)]).expect("sector");
        assert_eq!(sector.len(), 126);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let observables = [bond()];
        let beta = 4.0;
        let corrected = ltlm(
            h,
            space,
            &blocks,
            &[beta],
            &observables,
            &LtlmOpts {
                max_states: 0,
                samples: 40,
                krylov: 126,
                seed: 11,
                ..LtlmOpts::default()
            },
        )
        .expect("ltlm");
        assert!(corrected.low.is_none());
        assert_eq!(
            (corrected.kept[0].mean, corrected.kept[0].error),
            (0.0, 0.0)
        );
        let plain = ftlm(
            h,
            space,
            &blocks,
            &[beta],
            &observables,
            &FtlmOpts {
                samples: 40,
                krylov: 126,
                seed: 11,
                ..FtlmOpts::default()
            },
        )
        .expect("ftlm")[0]
            .clone();
        let row = &corrected.results[0];
        let (energy, entropy, heat, values) = dense(h, &observables, space, &sector, beta);
        for (a, b, exact, what) in [
            (
                row.energy.clone(),
                plain.energy.clone(),
                energy,
                "the energy",
            ),
            (
                row.entropy.clone(),
                plain.entropy.clone(),
                entropy,
                "the entropy",
            ),
            (
                row.heat.clone(),
                plain.heat.clone(),
                heat,
                "the heat capacity",
            ),
            (
                row.observables[0].clone(),
                plain.observables[0].clone(),
                values[0],
                "the bond",
            ),
        ] {
            let missed = (a.mean - exact).abs();
            assert!(
                missed <= 4.0 * a.error,
                "{what} against the dense value: {missed:e} against the bar {}",
                a.error
            );
            let combined = (a.error * a.error + b.error * b.error).sqrt();
            let missed = (a.mean - b.mean).abs();
            assert!(
                missed <= 4.0 * combined,
                "{what} against ftlm: {} against {}, the bars {} and {}",
                a.mean,
                b.mean,
                a.error,
                b.error
            );
        }
    }

    /// The stratified Jackknife on data by hand: two blocks of three
    /// start vectors, of the weights `2` and `1`, over the totals `1`.
    /// For the first total the estimate is `23 / 3`, without a start
    /// vector of the first block `26 / 3`, `20 / 3` and `23 / 3`, without
    /// one of the second `7`, `51 / 6` and `45 / 6`: the variance
    /// `2 / 3 (1 + 1 + 0) + 2 / 3 (4 / 9 + 25 / 36 + 1 / 36)`,
    /// `4 / 3 + 7 / 9 = 19 / 9`. For the ratio of the two totals it is
    /// `0.0563032 + 0.0387765 = 0.0950797`. A block of one start vector
    /// changes the totals and contributes no variance.
    #[test]
    fn the_stratified_jackknife_is_the_hand_formula() {
        let first = [vec![1.0, 2.0], vec![3.0, 5.0], vec![2.0, 1.0]];
        let second = [vec![4.0, 1.0], vec![1.0, 3.0], vec![3.0, 2.0]];
        let base = [1.0, 1.0];
        let of = |t: &[f64]| vec![t[0], t[1] / t[0]];
        let strata = [(2.0, first.as_slice()), (1.0, second.as_slice())];
        let found = stratified(&base, &strata, of);
        let linear = 19.0 / 9.0;
        assert!(
            (found[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            found[0]
        );
        let ratio = 0.056_303_2 + 0.038_776_5;
        assert!(
            (found[1] - ratio).abs() <= 1e-6,
            "{} against {ratio}",
            found[1]
        );
        // a block of one start vector contributes nothing: the first
        // total keeps its variance
        let single = [vec![5.0, 5.0]];
        let strata = [
            (2.0, first.as_slice()),
            (1.0, second.as_slice()),
            (3.0, single.as_slice()),
        ];
        let again = stratified(&base, &strata, of);
        assert!(
            (again[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            again[0]
        );
    }

    /// What cannot be taken is refused: no inverse temperature, a negative
    /// or a non-finite one, no sample, no Krylov vector, a shard in the
    /// options of the searches when the low states are enumerated, no
    /// state, an observable that is not Hermitian on a block or leaves
    /// it. The budget of eight bytes is refused as `ftlm` refuses it, the
    /// same two numbers; with a low state kept too, the Krylov basis of
    /// the fifteen other states against the budget. One start vector gives
    /// an estimate without error bars.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let one = [0.5];
        let refused =
            |betas: &[f64], observables: &[Expr], opts: &LtlmOpts, fragment: &str| match ltlm(
                &h,
                &space,
                &blocks,
                betas,
                observables,
                opts,
            ) {
                Err(Error::InvalidInput(message)) => {
                    message.starts_with("ltlm:") && message.contains(fragment)
                }
                _ => false,
            };
        let none: &[f64] = &[];
        for (betas, fragment) in [
            (none, "at least one inverse temperature"),
            (&[-1.0][..], "finite and non-negative"),
            (&[f64::NAN][..], "finite and non-negative"),
            (&[f64::INFINITY][..], "finite and non-negative"),
        ] {
            assert!(
                refused(betas, &[], &LtlmOpts::default(), fragment),
                "{fragment}"
            );
        }
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                samples: 0,
                ..LtlmOpts::default()
            },
            "at least one sample"
        ));
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                krylov: 0,
                ..LtlmOpts::default()
            },
            "at least one Krylov vector"
        ));
        let shard = || LanczosOpts {
            shard: Some(Shard { index: 0, count: 2 }),
            ..LanczosOpts::default()
        };
        assert!(refused(
            &one,
            &[],
            &LtlmOpts {
                lanczos: shard(),
                ..LtlmOpts::default()
            },
            "the shard 0 of 2"
        ));
        // without an enumeration the options of the searches are not read
        let unsharded = LtlmOpts {
            max_states: 0,
            lanczos: shard(),
            ..LtlmOpts::default()
        };
        assert!(ltlm(&h, &space, &blocks, &one, &[], &unsharded).is_ok());

        // no state
        let empty = LtlmOpts {
            max_states: 0,
            ..LtlmOpts::default()
        };
        match ltlm(&h, &space, &[], &one, &[], &empty) {
            Err(Error::InvalidInput(message)) => {
                assert_eq!(message, "ltlm: the blocks hold no state");
            }
            other => panic!("{other:?}"),
        }

        // an observable that is not Hermitian on a block, and one that
        // leaves it
        let not_hermitian = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))])
            + Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(0)),
                    Elem::Annihilate(FactorId::new(2)),
                ],
            );
        match ltlm(
            &h,
            &space,
            &blocks,
            &one,
            std::slice::from_ref(&not_hermitian),
            &LtlmOpts::default(),
        ) {
            Err(Error::InvalidInput(message)) => {
                assert!(
                    message.starts_with("ltlm: the observable 0 cannot be taken on the block 1"),
                    "{message}"
                );
                assert!(message.contains("hermiticity violation"), "{message}");
            }
            other => panic!("{other:?}"),
        }
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))]);
        assert!(refused(
            &one,
            std::slice::from_ref(&leaving),
            &LtlmOpts::default(),
            "ltlm: the observable 0 cannot be taken"
        ));

        // the budget of eight bytes: as `ftlm` refuses it
        let tight = LtlmOpts {
            max_states: 0,
            budget: 8,
            ..LtlmOpts::default()
        };
        let corrected = ltlm(&h, &space, &blocks, &one, &[], &tight).expect_err("refused");
        let plain = ftlm(
            &h,
            &space,
            &blocks,
            &one,
            &[],
            &FtlmOpts {
                budget: 8,
                ..FtlmOpts::default()
            },
        )
        .expect_err("refused");
        assert_eq!(corrected, plain);
        assert!(matches!(
            corrected,
            Error::CapacityExceeded {
                requested: 16,
                limit: 8
            }
        ));

        // with a low state kept: the basis of the fifteen other states
        let whole = [BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let tight = LtlmOpts {
            max_states: 1,
            budget: 8,
            ..LtlmOpts::default()
        };
        let found = ltlm(&h, &space, &whole, &one, &[], &tight).expect_err("refused");
        assert!(matches!(
            found,
            Error::CapacityExceeded {
                requested: 3840,
                limit: 8
            }
        ));

        // one start vector: an estimate without error bars
        let single = LtlmOpts {
            max_states: 0,
            samples: 1,
            ..LtlmOpts::default()
        };
        let found = ltlm(&h, &space, &whole, &one, &[], &single).expect("ltlm");
        let row = &found.results[0];
        assert_eq!(
            (
                row.partition.error,
                row.energy.error,
                row.entropy.error,
                row.heat.error
            ),
            (0.0, 0.0, 0.0, 0.0)
        );
    }

    /// A block whose Krylov bases do not fit the budget goes through the
    /// recurrence without them, on `P H P`: the sector of twice the spin
    /// projection `0` of the chain of eight sites, 70 states, two low
    /// states, four start vectors of thirty Krylov vectors. Thirty vectors
    /// of seventy states are 33,600 bytes, above a budget of ten kilobytes;
    /// the eight vectors of the free recurrence 8,960. The free path is an
    /// approximation: its sums are those of the stored bases within
    /// `1e-8`.
    #[test]
    fn the_free_recurrence_of_the_deflated_operator_agrees_with_the_stored_bases() {
        let model = chain(8, 0.2);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector)];
        let observable = bond();
        let opts = LtlmOpts {
            max_states: 2,
            samples: 4,
            krylov: 30,
            ..LtlmOpts::default()
        };
        let stored = ltlm(
            h,
            space,
            &blocks,
            &[6.0],
            std::slice::from_ref(&observable),
            &opts,
        )
        .expect("ltlm");
        let free = ltlm(
            h,
            space,
            &blocks,
            &[6.0],
            std::slice::from_ref(&observable),
            &LtlmOpts {
                budget: 10_000,
                ..opts.clone()
            },
        )
        .expect("ltlm");
        // the enumeration does not depend on the budget of the samples
        assert_eq!(
            free.low.as_ref().expect("enumerated").blocks[0].evals,
            stored.low.as_ref().expect("enumerated").blocks[0].evals
        );
        let (a, b) = (&free.results[0], &stored.results[0]);
        for (x, y, what) in [
            (a.partition.mean, b.partition.mean, "the partition function"),
            (a.energy.mean, b.energy.mean, "the energy"),
            (a.entropy.mean, b.entropy.mean, "the entropy"),
            (a.heat.mean, b.heat.mean, "the heat capacity"),
            (
                a.observables[0].mean,
                b.observables[0].mean,
                "the observable",
            ),
        ] {
            assert!(
                (x - y).abs() <= 1e-8 * (1.0 + y.abs()),
                "{what}: {x} against {y}"
            );
        }
    }
}
