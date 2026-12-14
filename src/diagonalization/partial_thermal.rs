//
// Project : RustED (风荷)
// File    : src/diagonalization/partial_thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal weights from the lowest eigenpairs: the states
//           enumerated by their Boltzmann weight, the thermal state and
//           its observables
//

#[cfg(test)]
use std::cell::Cell;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::EigensolverOpts;

use crate::ops::{Action, Expr};

use super::partial::{Lowest, PartialBlock};

use super::partial::{FALLBACKS, LEVEL};

use super::partial::{generic, orthogonalize, search, shard_of, shifted};

// The blocks the enumeration by weight entered on the thread, for its
// tests: a block left out as a whole is never entered.
#[cfg(test)]
thread_local! {
    pub(super) static ENTERED: Cell<usize> = const { Cell::new(0) };
}

/// The thermally relevant eigenpairs of a Hamiltonian on Fock blocks,
/// found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct PartialThermalState {
    /// The space.
    pub space: Space,

    /// The kept eigenpairs of every block, ascending in a block, none
    /// in a block without a kept state.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: EigensolverOpts,

    /// The inverse temperature.
    pub beta: f64,

    /// The lowest eigenvalue found, `E_ref`, the reference of the
    /// shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over `Z_K`: a conditional estimate, not a certificate, see
    /// `diagonalize_thermal`.
    pub bound: f64,

    /// The largest eigenvalue among the kept states.
    pub last: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left: false when every block is exhausted or the rule of the tail
    /// ended the enumeration.
    pub capped: bool,

    /// The blocks without a kept state, with the lowest eigenvalue of
    /// their probe: skipped as a whole by the rule of the block, or not
    /// reached when the enumeration ended.
    pub skipped: Vec<(usize, f64)>,
}

impl PartialThermalState {
    /// `<O> = sum_n w_n <n|O|n> / Z_K` over the kept states, the weights
    /// `e^{-beta (E_n - E_ref)}`, by the action of `O` on the block
    /// through its transition table when it fits the budget, on the fly
    /// otherwise. The
    /// omitted states change the thermal average by at most
    /// `2 max_n |<n|O|n>| bound / (1 + bound)`, `n` over every state,
    /// under the premise of `diagonalize_thermal`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, op: &Expr) -> Result<Complex, Error> {
        self.expectation_as(op, true)
    }

    /// `expectation` with the transition-table representation refused
    /// when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `expectation`.
    pub(super) fn expectation_as(&self, op: &Expr, table: bool) -> Result<Complex, Error> {
        let mut sum = Complex::ZERO;
        for block in &self.blocks {
            if block.evals.is_empty() {
                continue;
            }
            let action = Action::on_block_as(&self.space, op, &block.basis, false, table)?;
            for (energy, state) in block.evals.iter().zip(&block.evecs) {
                let weight = (-self.beta * (energy - self.emin)).exp();
                sum += action.quadratic(state)?.scale(weight);
            }
        }
        Ok(sum.scale(1.0 / self.z_kept))
    }
}

/// The rules of the thermal enumeration.
pub(super) struct Rule {
    /// The inverse temperature.
    pub(super) beta: f64,

    /// The bound on the omitted shifted weight over `Z_K`.
    pub(super) cutoff: f64,

    /// The largest number of kept states.
    pub(super) max_states: usize,
}

impl Rule {
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a `beta` that is not finite and
    /// non-negative, a `cutoff` that is not finite and in `[0, 1)`, and
    /// no state allowed.
    fn check(&self) -> Result<(), Error> {
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: beta must be finite and non-negative, got {}",
                self.beta
            )));
        }
        if !self.cutoff.is_finite() || self.cutoff < 0.0 || self.cutoff >= 1.0 {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: cutoff must be finite and in [0, 1), got {}",
                self.cutoff
            )));
        }
        if self.max_states == 0 {
            return Err(Error::InvalidInput(
                "diagonalize_thermal: at least one state must be allowed".to_owned(),
            ));
        }
        Ok(())
    }
}

/// The states kept so far and the weight omitted per block.
struct Tally {
    /// `Z_K`.
    z_kept: f64,

    /// Number of the kept states.
    count: usize,

    /// The largest kept eigenvalue.
    last: f64,

    /// The omitted weight `b_p` of every block.
    tails: Vec<f64>,

    /// Whether the rule of the tail ended the enumeration.
    settled: bool,
}

impl Tally {
    /// The block `b` of `dim` states holds `kept` states once the state
    /// of the eigenvalue `energy` is kept.
    fn keep(&mut self, rule: &Rule, e_ref: f64, b: usize, dim: usize, kept: usize, energy: f64) {
        self.z_kept += (-rule.beta * (energy - e_ref)).exp();
        self.count += 1;
        self.last = energy;
        self.tails[b] = shifted((dim - kept) as f64, -rule.beta * (self.last - e_ref));
        if self.tails.iter().sum::<f64>() <= rule.cutoff * self.z_kept {
            self.settled = true;
        }
    }
}

/// The blocks of the `held` bases, empty until a state is kept.
fn kept_blocks(held: &[(usize, &BlockBasis)]) -> Vec<PartialBlock> {
    held.iter()
        .map(|(_, basis)| PartialBlock {
            basis: (*basis).clone(),
            evals: Vec::new(),
            evecs: Vec::new(),
            residuals: Vec::new(),
            iterations: 0,
        })
        .collect()
}

/// A generic vector of the `dim` elements of the block `b`, orthogonal
/// to the `known` states: `starts(block, taken, dim, fallback)` is drawn
/// again at every fallback, a start vector that lies in the span of the
/// known states.
///
/// # Errors
/// Returns `Error::InvalidInput` when no such vector was drawn.
fn fresh_start(
    b: usize,
    known: &[Vec<Complex>],
    dim: usize,
    mut starts: impl FnMut(usize, usize, usize, usize) -> Vec<Complex>,
) -> Result<Vec<Complex>, Error> {
    let mut fallbacks = 0;
    let mut start = starts(b, known.len(), dim, fallbacks);
    while orthogonalize(&mut start, known) < 1e-8 {
        fallbacks += 1;
        if fallbacks == FALLBACKS {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: no generic vector orthogonal to the kept states of block {b}"
            )));
        }
        start = starts(b, known.len(), dim, fallbacks);
    }
    Ok(start)
}

/// Keep the state `low` in its `block`: its eigenvalue, its vector, its
/// residual and the products of its search.
fn record(block: &mut PartialBlock, low: &Lowest) {
    block.evals.push(low.energy);
    block.evecs.push(low.state.clone());
    block.residuals.push(low.residual);
    block.iterations += low.iterations;
}

/// The thermally relevant eigenpairs of the Hermitian `h` on the Fock
/// `blocks` of `space` at the inverse temperature `beta`: the states of
/// a block in ascending order, each one the lowest state in the
/// orthogonal complement of the ones kept before, by a Lanczos search
/// from a generic vector, the block applied through its transition table
/// when it fits the budget, on the fly otherwise. A first pass probes
/// the lowest state `E_p^0`
/// of every block, `E_ref` their minimum. A block is then skipped as a
/// whole when its shifted weight `D_p e^{-beta (E_p^0 - E_ref)}` is at
/// most `cutoff Z_K`, `Z_K` the shifted partition function of the states
/// kept so far, and the enumeration ends once the omitted weight is at
/// most `cutoff Z_K`: `(D_p - k_p) e^{-beta (E_p,last - E_ref)}` in the
/// block under enumeration, the whole weight of the blocks not started
/// or skipped. Every state of normalized weight above `cutoff` is then
/// kept, and the omitted weight is at most `bound Z_K`.
///
/// The first state of a block that is not skipped is always kept; the
/// other ones count against `max_states`, and `capped` tells that the
/// limit ended the enumeration. The blocks are taken in the order they
/// are listed.
///
/// The bound holds when every search returns the lowest state of its
/// complement, which a generic start vector makes likely but proves
/// neither for a state orthogonal to the start nor for a search that
/// ends before the space is complete: `bound` is a conditional estimate
/// and not a certificate. No start vector can be given here.
///
/// The shard `opts.shard` names, when there is one, enumerates the
/// blocks at the positions it holds in the list given, alone, and the
/// result holds those blocks, in their order, `skipped` pointing into
/// them. The start vectors keep the seeds of the positions in the
/// complete list, so the result is not what a call on these blocks as a
/// list of their own gives, and the reference energy, the omitted
/// weights and the rules of skipping and of the limit couple the blocks
/// of the shard alone: the enumeration of a shard is not a piece of the
/// enumeration without shards. A shard that holds no state is refused as
/// a list of empty blocks is.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `beta` that is
/// not finite and non-negative, a `cutoff` that is not finite and in
/// `[0, 1)`, no state allowed, and when `max_states` cannot hold the
/// first state of every block that is not skipped;
/// `Error::HermiticityViolation` when `h` is not Hermitian on a block,
/// `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis a search needs, `Error::NotConverged` when a search ends without a
/// pair within `opts.tolerance` of the sparse matrix, and the errors of
/// `lanczos`.
pub fn diagonalize_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    cutoff: f64,
    max_states: usize,
    opts: &EigensolverOpts,
) -> Result<PartialThermalState, Error> {
    let rule = Rule {
        beta,
        cutoff,
        max_states,
    };
    enumerate(h, space, blocks, &rule, opts, true, &mut generic)
}

/// The thermally relevant eigenpairs by the rule of the weight, in the
/// order of the lowest states of the blocks: the searches are those of
/// `diagonalize_thermal`. A first pass probes the lowest state `E_p^0` of
/// every block, `E_ref` their minimum, `Z_0` the sum of the shifted
/// weights `e^{-beta (E_p^0 - E_ref)}` and `N` the number of the blocks.
/// The blocks are then taken by `E_p^0`, ascending, and a block is entered
/// unless the limit was reached or its shifted weight
/// `D_p e^{-beta (E_p^0 - E_ref)}` is at most `cutoff Z_0 / N`: the blocks
/// left out owe less than `cutoff Z_0` together. In an entered block the
/// states come in ascending order, and the first one of shifted weight at
/// most `cutoff Z_0` that is not the partner of a state kept ends the
/// block: the states kept are the ones below, a level with every
/// partner, and the block owes `(D_p - k_p)` times the weight of that
/// state. The
/// partition function `Z_K` of the kept states is at least
/// `Z_0 (1 - N cutoff)`, so every state of normalized weight above
/// `cutoff / (1 - N cutoff)` is kept; `bound` is the
/// weight owed over `Z_K`, about `cutoff D_p` in a block of `D_p` states
/// that ends by the rule: a conditional estimate and not a certificate,
/// on the premise of `diagonalize_thermal`. A limit `max_states` reached
/// leaves out the state found and the blocks left, each with the weight
/// owed, and `capped` tells it; no limit is refused. The lowest state of
/// all is always kept.
///
/// The rule does not depend on the order the blocks are listed in, and
/// neither does the result: the seeds of the start vectors keep the
/// positions in the list given. The shard `opts.shard` names, when there
/// is one, takes the blocks at the positions it holds, alone, as in
/// `diagonalize_thermal`.
///
/// # Errors
///
/// Returns the errors of `diagonalize_thermal`, but for a limit too
/// small.
pub(crate) fn enumerate_by_weight(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    cutoff: f64,
    max_states: usize,
    opts: &EigensolverOpts,
) -> Result<PartialThermalState, Error> {
    let rule = Rule {
        beta,
        cutoff,
        max_states,
    };
    rule.check()?;
    let shard = shard_of(opts, "diagonalize_thermal")?;
    // the blocks of the shard with their positions in the complete list
    let held: Vec<(usize, &BlockBasis)> = blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| shard.holds(*b))
        .collect();
    // the lowest state of every block, with its position among them
    let mut probes: Vec<(usize, Lowest)> = Vec::new();
    for (l, &(b, basis)) in held.iter().enumerate() {
        if !basis.is_empty() {
            let action = Action::on_block_as(space, h, basis, true, true)?;
            let start = generic(b, 0, action.dim(), 0);
            probes.push((l, search(&action, &[], start, opts)?));
        }
    }
    let e_ref = probes
        .iter()
        .map(|(_, low)| low.energy)
        .fold(f64::INFINITY, f64::min);
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "diagonalize_thermal: the blocks hold no state".to_owned(),
        ));
    }
    let weight = |energy: f64| shifted(1.0, -beta * (energy - e_ref));
    // `Z_0`, and what a block left out as a whole may owe
    let z0: f64 = probes.iter().map(|(_, low)| weight(low.energy)).sum();
    let share = cutoff * z0 / probes.len() as f64;
    // the blocks by their lowest state, the listed order among equals
    let mut order: Vec<usize> = (0..probes.len()).collect();
    order.sort_by(|&a, &c| probes[a].1.energy.total_cmp(&probes[c].1.energy));

    let mut kept: Vec<PartialBlock> = kept_blocks(&held);
    // the weight every block owes, its whole weight until it is entered
    let mut owed: Vec<f64> = probes
        .iter()
        .map(|(l, low)| shifted(held[*l].1.len() as f64, -beta * (low.energy - e_ref)))
        .collect();
    let (mut z_kept, mut count, mut last) = (0.0, 0usize, e_ref);
    let mut capped = false;
    for p in order {
        let (l, probe) = &probes[p];
        let (b, basis) = held[*l];
        let dim = basis.len();
        if capped || owed[p] <= share {
            continue;
        }
        #[cfg(test)]
        ENTERED.with(|count| count.set(count.get() + 1));
        let action = Action::on_block_as(space, h, basis, true, true)?;
        let block = &mut kept[*l];
        let mut known: Vec<Vec<Complex>> = Vec::new();
        // the state found, the probe first, and the eigenvalue of the
        // last state kept in the block
        let mut found = probe.clone();
        let mut previous = f64::NEG_INFINITY;
        loop {
            let found_weight = weight(found.energy);
            // the rule of the weight ends the block at the first state
            // below the cutoff that is not the partner of a state kept
            let below = count > 0
                && found_weight <= cutoff * z0
                && found.energy - previous > LEVEL * (1.0 + found.energy.abs());
            if below || count == max_states {
                // the rule of the weight, or the limit: the states left
                // weigh at most as much as the one found
                capped |= count == max_states && !below;
                owed[p] = shifted((dim - known.len()) as f64, -beta * (found.energy - e_ref));
                break;
            }
            record(block, &found);
            known.push(found.state.clone());
            z_kept += found_weight;
            count += 1;
            last = last.max(found.energy);
            previous = found.energy;
            if known.len() == dim {
                // the block is exhausted
                owed[p] = 0.0;
                break;
            }
            // a generic vector orthogonal to the kept states, another
            // one at every fallback
            let start = fresh_start(b, &known, dim, generic)?;
            found = search(&action, &known, start, opts)?;
        }
    }
    // the blocks without a kept state, with the lowest eigenvalue of
    // their probe
    let skipped: Vec<(usize, f64)> = probes
        .iter()
        .filter(|(l, _)| kept[*l].evals.is_empty())
        .map(|(l, low)| (*l, low.energy))
        .collect();
    Ok(PartialThermalState {
        space: space.clone(),
        blocks: kept,
        opts: opts.clone(),
        beta,
        emin: e_ref,
        z_kept,
        bound: owed.iter().sum::<f64>() / z_kept,
        last,
        capped,
        skipped,
    })
}

/// `diagonalize_thermal` with the `starts` of the searches and the
/// transition-table representation refused when `table` is false:
/// `starts(block, taken, dim, fallback)` is a generic vector of `dim`
/// elements for the block `block` that holds `taken` kept states, made
/// orthogonal to them before the search; `fallback` counts the draws
/// before it, a start vector that lies in the span of the kept states
/// being drawn again.
///
/// # Errors
/// Returns the errors of `diagonalize_thermal`, and
/// `Error::InvalidInput` when no generic vector orthogonal to the kept
/// states can be drawn.
pub(super) fn enumerate(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    rule: &Rule,
    opts: &EigensolverOpts,
    table: bool,
    starts: &mut dyn FnMut(usize, usize, usize, usize) -> Vec<Complex>,
) -> Result<PartialThermalState, Error> {
    rule.check()?;
    // the lowest state of every block: a probe, kept only once its block is entered
    // the blocks of the shard with their positions in the complete
    // list, the seeds of their start vectors taken from those: what
    // follows counts the blocks of the shard alone, by their order `l`
    let shard = shard_of(opts, "diagonalize_thermal")?;
    let held: Vec<(usize, &BlockBasis)> = blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| shard.holds(*b))
        .collect();
    let mut lowest: Vec<Option<Lowest>> = Vec::with_capacity(held.len());
    for &(b, basis) in &held {
        lowest.push(if basis.is_empty() {
            None
        } else {
            let action = Action::on_block_as(space, h, basis, true, table)?;
            Some(search(&action, &[], starts(b, 0, action.dim(), 0), opts)?)
        });
    }
    let e_ref = lowest
        .iter()
        .flatten()
        .map(|low| low.energy)
        .fold(f64::INFINITY, f64::min);
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "diagonalize_thermal: the blocks hold no state".to_owned(),
        ));
    }

    let mut kept: Vec<PartialBlock> = kept_blocks(&held);
    let mut tally = Tally {
        z_kept: 0.0,
        count: 0,
        last: e_ref,
        // every block owes its whole weight until it is entered
        tails: lowest
            .iter()
            .zip(&held)
            .map(|(low, (_, basis))| {
                low.as_ref().map_or(0.0, |low| {
                    shifted(basis.len() as f64, -rule.beta * (low.energy - e_ref))
                })
            })
            .collect(),
        settled: false,
    };
    let (mut capped, mut skipped) = (false, Vec::new());
    for (l, probe) in lowest.into_iter().enumerate() {
        // an empty block holds no state and no omitted weight
        let Some(probe) = probe else {
            continue;
        };
        // the position in the complete list, for the seeds
        let (b, basis) = held[l];
        let dim = basis.len();
        // the block owes its whole weight unless it is entered
        let whole = shifted(dim as f64, -rule.beta * (probe.energy - e_ref));
        if tally.settled || capped || whole <= rule.cutoff * tally.z_kept {
            // the position among the blocks the shard returns
            skipped.push((l, probe.energy));
            continue;
        }
        // the first state of an entered block is kept, whatever the limit
        if tally.count == rule.max_states {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: max_states {} cannot hold the first state of every block that carries weight",
                rule.max_states
            )));
        }
        let action = Action::on_block_as(space, h, basis, true, table)?;
        let block = &mut kept[l];
        record(block, &probe);
        let mut known: Vec<Vec<Complex>> = vec![probe.state];
        tally.keep(rule, e_ref, l, dim, known.len(), probe.energy);
        while known.len() < dim && !tally.settled {
            // the limit is checked before every state but the first of a block
            if tally.count == rule.max_states {
                capped = true;
                break;
            }
            // a generic vector orthogonal to the kept states, another
            // one at every fallback
            let start = fresh_start(b, &known, dim, &mut *starts)?;
            let low = search(&action, &known, start, opts)?;
            record(block, &low);
            known.push(low.state);
            tally.keep(rule, e_ref, l, dim, known.len(), low.energy);
        }
        if known.len() == dim {
            // the block is exhausted
            tally.tails[l] = 0.0;
        }
    }
    Ok(PartialThermalState {
        space: space.clone(),
        blocks: kept,
        opts: opts.clone(),
        beta: rule.beta,
        emin: e_ref,
        z_kept: tally.z_kept,
        bound: tally.tails.iter().sum::<f64>() / tally.z_kept,
        last: tally.last,
        capped,
        skipped,
    })
}
