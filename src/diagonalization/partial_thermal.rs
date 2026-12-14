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

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Sector, Spin};
    use crate::blocks::Projection;
    use crate::diagonalization::{DiagOpts, Diagonalized, ThermalState};
    use crate::ops::{Elem, Term};
    use crate::shard::Shard;

    use crate::dense::{Matrix, eigh};
    use crate::diagonalization::diagonalize;

    use crate::testing::fock_blocks;
    use crate::testing::hubbard;

    /// A space of `n` fermionic modes.
    fn modes(n: usize) -> Space {
        Space::new(
            (0..n)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }

    /// Number of the states kept by the thermal enumeration `found`.
    fn kept(found: &PartialThermalState) -> usize {
        found.blocks.iter().map(|block| block.evals.len()).sum()
    }

    /// The dense spectra of the `blocks`, ascending.
    fn spectra(h: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<Vec<f64>> {
        blocks
            .iter()
            .map(|basis| {
                let sector = basis.sector();
                if sector.is_empty() {
                    return Vec::new();
                }
                let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
                eigh(&dense).expect("eigh").0
            })
            .collect()
    }

    /// The largest `|<n|O|n>|` over the eigenstates of the dense `spectrum`.
    fn peak(op: &Expr, space: &Space, spectrum: &Diagonalized) -> f64 {
        let mut peak = 0.0f64;
        for block in spectrum.blocks().iter() {
            let sector = block.basis.sector();
            let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
            let values = block.evecs.adjoint().matmul(&dense).matmul(&block.evecs);
            for n in 0..values.nrows() {
                peak = peak.max(values.get(n, n).abs());
            }
        }
        peak
    }

    /// The operator of the total number of fermions of the `space`.
    fn number(space: &Space) -> Expr {
        Expr::from_terms(
            (0..space.n_factors())
                .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
                .collect(),
        )
    }

    /// Whether the `found` are as many as the `expected` and each one
    /// within `tolerance` of that of its rank; `what` names the
    /// comparison in the failure.
    fn agree_within(what: &str, found: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(
            found.len(),
            expected.len(),
            "{what}: {found:?} against {expected:?}"
        );
        for (a, b) in found.iter().zip(expected) {
            assert!(
                (a - b).abs() <= tolerance * (1.0 + b.abs()),
                "{what}: {a} against {b}, the whole lists {found:?} and {expected:?}"
            );
        }
    }

    /// The sectors of 1 to 4 particles of the 6-site Hubbard chain: the
    /// blocks of 12, 66, 220 and 495 states.
    fn sharded_chain() -> (Space, Expr, Vec<BlockBasis>) {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        let blocks: Vec<BlockBasis> = (1..=4)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        assert_eq!(
            blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [12, 66, 220, 495]
        );
        (space, h, blocks)
    }

    /// The positions of the blocks the shard `index` of `count` holds in
    /// a list of `len` blocks.
    fn held_of(len: usize, index: usize, count: usize) -> Vec<usize> {
        (0..len).filter(|b| b % count == index).collect()
    }

    /// The diagonal Hamiltonian `sum_i levels[i] n_i`.
    fn diagonal(levels: &[f64]) -> Expr {
        Expr::from_terms(
            levels
                .iter()
                .enumerate()
                .map(|(i, level)| {
                    Term::new(Complex::from(*level), vec![Elem::Number(FactorId::new(i))])
                })
                .collect(),
        )
    }

    /// The Fock block of the fermion number `n` of the `space`.
    fn charged(space: &Space, n: usize) -> BlockBasis {
        BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(n)]).expect("sector"))
    }

    /// What the thermal enumeration keeps, replayed on dense spectra.
    struct Replay {
        /// The kept states of every block.
        kept: Vec<usize>,

        /// The blocks without a kept state.
        skipped: Vec<usize>,

        /// Whether the limit ended the enumeration.
        capped: bool,

        /// `Z_K`.
        z_kept: f64,

        /// The bound.
        bound: f64,
    }

    /// Replay the thermal enumeration on the dense `spectra`: the blocks
    /// in order, a block skipped as a whole when its weight is at most
    /// `cutoff Z_K`, every state of a block that is entered kept in
    /// ascending order, the limit checked before every state but the
    /// first, the rule of the tail after every state.
    fn replay(
        spectra: &[Vec<f64>],
        beta: f64,
        cutoff: f64,
        max_states: usize,
    ) -> Result<Replay, Error> {
        let e_ref = spectra
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let mut kept = vec![0usize; spectra.len()];
        // every block owes its whole weight until it is entered
        let mut tails: Vec<f64> = spectra
            .iter()
            .map(|levels| {
                if levels.is_empty() {
                    0.0
                } else {
                    shifted(levels.len() as f64, -beta * (levels[0] - e_ref))
                }
            })
            .collect();
        let (mut skipped, mut z_kept) = (Vec::new(), 0.0f64);
        let (mut capped, mut done) = (false, false);
        for (b, levels) in spectra.iter().enumerate() {
            if levels.is_empty() {
                continue;
            }
            let whole = shifted(levels.len() as f64, -beta * (levels[0] - e_ref));
            if done || whole <= cutoff * z_kept {
                tails[b] = whole;
                skipped.push(b);
                continue;
            }
            if kept.iter().sum::<usize>() == max_states {
                return Err(Error::InvalidInput("replay: the limit".to_owned()));
            }
            while kept[b] < levels.len() && !done {
                if kept.iter().sum::<usize>() == max_states {
                    capped = true;
                    done = true;
                    break;
                }
                z_kept += (-beta * (levels[kept[b]] - e_ref)).exp();
                kept[b] += 1;
                let last = levels[kept[b] - 1];
                tails[b] = shifted((levels.len() - kept[b]) as f64, -beta * (last - e_ref));
                if tails.iter().sum::<f64>() <= cutoff * z_kept {
                    done = true;
                }
            }
            if kept[b] == levels.len() {
                tails[b] = 0.0;
            }
        }
        Ok(Replay {
            kept,
            skipped,
            capped,
            z_kept,
            bound: tails.iter().sum::<f64>() / z_kept,
        })
    }

    /// The largest distance between the kept eigenvalues of `found` and
    /// the lowest dense ones, once the kept states, the skipped blocks,
    /// `capped`, `Z_K` and the bound are those of the `replay`.
    fn against_replay(found: &PartialThermalState, spectra: &[Vec<f64>], replay: &Replay) -> f64 {
        let kept: Vec<usize> = found.blocks.iter().map(|block| block.evals.len()).collect();
        assert_eq!(kept, replay.kept, "the kept states of every block");
        let skipped: Vec<usize> = found.skipped.iter().map(|(b, _)| *b).collect();
        assert_eq!(skipped, replay.skipped, "the skipped blocks");
        assert_eq!(found.capped, replay.capped, "capped");
        assert!(
            (found.z_kept - replay.z_kept).abs() <= 1e-9 * replay.z_kept,
            "{} against {}",
            found.z_kept,
            replay.z_kept
        );
        assert!(
            (found.bound - replay.bound).abs() <= 1e-6 * replay.bound + 1e-15,
            "{} against {}",
            found.bound,
            replay.bound
        );
        let mut worst = 0.0f64;
        for (block, levels) in found.blocks.iter().zip(spectra) {
            for ((kept, level), residual) in block.evals.iter().zip(levels).zip(&block.residuals) {
                worst = worst.max((kept - level).abs());
                assert!(*residual <= found.opts.tolerance, "{}", residual);
            }
        }
        worst
    }

    /// Two Hubbard dimers without a bond between them, on the modes
    /// `(site, spin)`.
    fn two_dimers(t: f64, u: f64) -> (Space, Expr) {
        let factors: Vec<Factor> = (0..4)
            .flat_map(|site| {
                [Spin::Up, Spin::Down].map(move |spin| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin,
                })
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let mut terms = Vec::new();
        for (a, b) in [(0usize, 2), (1, 3), (4, 6), (5, 7)] {
            for (x, y) in [(a, b), (b, a)] {
                terms.push(Term::new(
                    Complex::from(t),
                    vec![
                        Elem::Create(FactorId::new(x)),
                        Elem::Annihilate(FactorId::new(y)),
                    ],
                ));
            }
        }
        for a in [0usize, 2, 4, 6] {
            terms.push(Term::new(
                Complex::from(u),
                vec![
                    Elem::Number(FactorId::new(a)),
                    Elem::Number(FactorId::new(a + 1)),
                ],
            ));
        }
        (space, Expr::from_terms(terms))
    }

    /// The levels of a block come one by one, each the lowest one of the
    /// complement of those kept before: `diag(1, 2, 3)` is enumerated as
    /// `1, 2, 3`, the last search in a complement of dimension one, and
    /// a negative level in the complement is no obstacle.
    #[test]
    fn the_levels_of_a_block_come_one_by_one() {
        let space = modes(3);
        let blocks = vec![charged(&space, 1)];
        let opts = EigensolverOpts::default();
        for levels in [[1.0, 2.0, 3.0], [-2.0, -1.0, 3.0]] {
            let h = diagonal(&levels);
            let found =
                diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
            let kept = &found.blocks[0];
            assert_eq!(kept.evals.len(), 3);
            for (k, &level) in levels.iter().enumerate() {
                let missed = (kept.evals[k] - level).abs();
                assert!(missed <= 1e-12, "state {k}: {missed}");
            }
            assert!(!found.capped);
            assert!(found.skipped.is_empty());
            // at infinite temperature every weight is one
            assert_eq!((found.bound, found.z_kept), (0.0, 3.0));
            for (got, expected) in [(found.emin, levels[0]), (found.last, levels[2])] {
                assert!((got - expected).abs() <= 1e-12, "{got} against {expected}");
            }
        }
    }

    /// The Hubbard atom, the dimer and the three-site chain keep what the
    /// dense replay of the rules keeps, every state of normalized weight
    /// above the cutoff, with the omitted weight and the error of the
    /// expectation values within their bounds; the kept energies and
    /// weights are those of the thermal state.
    #[test]
    fn the_kept_states_are_the_dense_replay() {
        let (beta, cutoff, limit) = (20.0, 1e-6, 64);
        let opts = EigensolverOpts::default();
        for (sites, t, u, mu) in [(1, 0.0, 4.0, 2.0), (2, 0.5, 1.0, 0.0), (3, 1.0, 4.0, 2.0)] {
            let (space, h) = hubbard(sites, t, u, mu);
            let blocks = fock_blocks(&space);
            let found = diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts)
                .expect("thermal");
            let dense = spectra(&h, &space, &blocks);
            let replay = replay(&dense, beta, cutoff, limit).expect("replay");
            let worst = against_replay(&found, &dense, &replay);
            assert!(worst <= 1e-9, "{sites} sites: {worst}");
            // every state of normalized weight above the cutoff is kept
            let full: f64 = dense
                .iter()
                .flatten()
                .map(|e| (-beta * (e - found.emin)).exp())
                .sum();
            for (b, levels) in dense.iter().enumerate() {
                for (k, e) in levels.iter().enumerate() {
                    let weight = (-beta * (e - found.emin)).exp() / full;
                    if weight > cutoff {
                        assert!(
                            k < found.blocks[b].evals.len(),
                            "{sites} sites, block {b}, state {k} of weight {weight}"
                        );
                    }
                }
            }
            // the weight actually omitted is within the bound
            let omitted: f64 = dense
                .iter()
                .enumerate()
                .map(|(b, levels)| {
                    levels[found.blocks[b].evals.len()..]
                        .iter()
                        .map(|e| (-beta * (e - found.emin)).exp())
                        .sum::<f64>()
                })
                .sum();
            assert!(
                omitted <= found.bound * found.z_kept * (1.0 + 1e-9),
                "{sites} sites: {omitted} omitted, {} bounded",
                found.bound * found.z_kept
            );
            // the kept energies and weights are those of the thermal state
            let spectrum = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
            let z = spectrum
                .blocks()
                .iter()
                .map(|block| block.evals.len())
                .sum::<usize>();
            assert!(kept(&found) <= z);
            let state = ThermalState::new(spectrum, beta).expect("thermal state");
            for (b, block) in found.blocks.iter().enumerate() {
                for k in 0..block.evals.len() {
                    let energy = state.diagonalized().blocks()[b].evals[k];
                    let missed = (block.evals[k] - energy).abs();
                    assert!(
                        missed <= 1e-12 * (1.0 + energy.abs()),
                        "{sites} sites: {missed}"
                    );
                    let weight = (-beta * (block.evals[k] - found.emin)).exp();
                    let reference = state.weights(b)[k];
                    let missed = (weight - reference).abs();
                    assert!(
                        missed <= 1e-12 * reference,
                        "{sites} sites, block {b}, state {k}: {weight} against {reference}"
                    );
                }
            }
            // the expectation value of the number is within its bound
            let op = number(&space);
            let bound =
                2.0 * peak(&op, &space, state.diagonalized()) * found.bound / (1.0 + found.bound);
            let missed = (found.expectation(&op).expect("partial")
                - state.expectation(&op).expect("full"))
            .abs();
            assert!(
                missed <= bound + 1e-12,
                "{sites} sites: {missed} against {bound}"
            );
        }
    }

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the partners of every level kept come one by one, as many
    /// as the dense spectrum holds.
    #[test]
    fn the_partners_of_an_excited_level_are_all_taken() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = EigensolverOpts::default();
        let found =
            diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts).expect("thermal");
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, beta, cutoff, limit).expect("replay");
        let worst = against_replay(&found, &dense, &replay);
        assert!(worst <= 1e-9, "{worst}");
        // the multiplicity of every kept level but the last is that of
        // the dense spectrum: the rule of the tail may stop the
        // enumeration inside the last one
        let kept = &found.blocks[0].evals;
        let mut complete = 0;
        let mut start = 0;
        while start < kept.len() {
            let mut end = start + 1;
            while end < kept.len() && kept[end] - kept[start] <= 1e-8 {
                end += 1;
            }
            if end < kept.len() {
                let partners = dense[0]
                    .iter()
                    .filter(|e| (**e - kept[start]).abs() <= 1e-8)
                    .count();
                assert_eq!(end - start, partners, "the level {}", kept[start]);
                if kept[start] > kept[0] + 1e-6 && end - start >= 2 {
                    complete += 1;
                }
            }
            start = end;
        }
        // an excited level is held with its partners
        assert!(complete >= 1, "{kept:?}");
    }

    /// At infinite temperature every weight is one: the rule of the tail
    /// never ends the enumeration, a small model is exhausted with no
    /// bound, and a limit cuts the block it reaches.
    #[test]
    fn at_infinite_temperature_only_the_limit_ends_the_enumeration() {
        let opts = EigensolverOpts::default();
        // the atom: every block is exhausted
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 4, &opts).expect("thermal");
        assert_eq!(kept(&found), 4);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
        // the dimer under a limit of three states
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
        assert!(found.capped);
        assert_eq!(kept(&found), 3);
        let per_block: Vec<usize> = found.blocks.iter().map(|b| b.evals.len()).collect();
        assert_eq!(per_block, vec![1, 2, 0, 0, 0]);
        // `(4 - 2) + 6 + 4 + 1` omitted states over three kept ones
        assert!((found.bound - 13.0 / 3.0).abs() <= 1e-12, "{}", found.bound);
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, 0.0, 1e-6, 3).expect("replay");
        against_replay(&found, &dense, &replay);
    }

    /// Two blocks of one state at the same energy: the first state of a
    /// block that carries weight is always kept, so a limit of one state
    /// is refused and one of two keeps both.
    #[test]
    fn two_blocks_at_the_same_energy_need_two_states() {
        let space = modes(2);
        // `E(N = 0) = E(N = 2) = 0`
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(0))]),
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(1))]),
            Term::new(
                Complex::from(2.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            ),
        ]);
        let blocks = vec![charged(&space, 0), charged(&space, 2)];
        let opts = EigensolverOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 2, &opts).expect("thermal");
        assert_eq!(kept(&found), 2);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
    }

    /// A block whose weight underflows is skipped as a whole, whatever
    /// its place: it takes no state of the limit.
    #[test]
    fn a_block_whose_weight_underflows_is_skipped() {
        let space = modes(1);
        let h = diagonal(&[1000.0]);
        // by the index of the blocks: the level `1000` first, the empty state then
        let blocks = vec![charged(&space, 1), charged(&space, 0)];
        let opts = EigensolverOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts).expect("thermal");
        assert_eq!(found.skipped, vec![(0, 1000.0)]);
        assert_eq!(kept(&found), 1);
        assert!(!found.capped);
        let got = (found.emin, found.last, found.z_kept, found.bound);
        assert_eq!(got, (0.0, 0.0, 1.0, 0.0));
    }

    /// The limitation the bound rests on: a start vector orthogonal to a
    /// state keeps the search from finding it when the search ends
    /// before the space is complete, and the lowest state of the
    /// complement passes for the lowest one. `bound` is no certificate.
    #[test]
    fn a_state_orthogonal_to_the_starts_is_not_found() {
        // the one-particle block of 22 modes, `diag(0, 1, 50, 51, .., 69)`
        let space = modes(22);
        let mut levels = vec![0.0, 1.0];
        levels.extend((50..70).map(f64::from));
        let h = diagonal(&levels);
        let blocks = vec![charged(&space, 1)];
        let sector = blocks[0].sector();
        let dense = h.assemble(&space, sector, sector, 0.0).expect("assemble");
        // the ground state and the component on it of a fixed generic vector
        let (_, vectors) = eigh(&dense).expect("eigh");
        let ground: Vec<Complex> = (0..22).map(|i| vectors.get(i, 0)).collect();
        let generic: Vec<Complex> = (0..22).map(|i| Complex::new(i as f64 + 1.0, 0.5)).collect();
        let overlap: Complex = ground
            .iter()
            .zip(&generic)
            .map(|(g, r)| g.conj() * *r)
            .sum();
        // twenty iterations of a block of 22 states: the search ends before the space is complete
        let opts = EigensolverOpts {
            max_iter: 20,
            ..EigensolverOpts::default()
        };
        let rule = Rule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 1,
        };
        let found = enumerate(
            &h,
            &space,
            &blocks,
            &rule,
            &opts,
            true,
            &mut |_, _, _, _| {
                generic
                    .iter()
                    .zip(&ground)
                    .map(|(r, g)| *r - *g * overlap)
                    .collect()
            },
        )
        .expect("thermal");
        assert!((found.emin - 1.0).abs() <= 1e-8, "{}", found.emin);
        assert!(found.blocks[0].evals.iter().all(|e| *e > 0.5));
    }

    /// A `beta` that is not finite and non-negative, a `cutoff` outside
    /// `[0, 1)` and no state allowed are refused; a block of a dense
    /// transform is taken, the identity giving the Fock sector.
    #[test]
    fn the_thermal_enumeration_rejects_what_it_cannot_take() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let opts = EigensolverOpts::default();
        for (beta, cutoff, max_states) in [
            (-1.0, 1e-6, 8),
            (f64::NAN, 1e-6, 8),
            (5.0, 1.0, 8),
            (5.0, -1e-6, 8),
            (5.0, f64::INFINITY, 8),
            (5.0, 1e-6, 0),
        ] {
            assert!(
                diagonalize_thermal(&h, &space, &blocks, beta, cutoff, max_states, &opts).is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        // the identity projection is a block of a dense transform: the
        // enumeration of the Fock sector, by another path
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projection = Projection::new(sector.clone(), Matrix::identity(6)).expect("projection");
        let projected = vec![BlockBasis::Projected(projection)];
        let through =
            diagonalize_thermal(&h, &space, &projected, 5.0, 1e-6, 8, &opts).expect("thermal");
        let fock = vec![BlockBasis::Fock(sector)];
        let fock = diagonalize_thermal(&h, &space, &fock, 5.0, 1e-6, 8, &opts).expect("thermal");
        agree_within(
            "the identity projection",
            &through.blocks[0].evals,
            &fock.blocks[0].evals,
            1e-10,
        );
        // blocks without a state
        let found = diagonalize_thermal(&h, &space, &[], 5.0, 1e-6, 8, &opts);
        assert!(found.is_err());
    }

    /// The Hubbard atom, the dimer and the three-site chain keep what
    /// the rule of the weight keeps, whatever the order of the blocks:
    /// the head of the dense spectrum of every block, down to the first
    /// level of shifted weight at most `cutoff Z_0`, `Z_0` the sum over
    /// the blocks of the weights of their lowest states and not their
    /// largest one. The weight actually omitted is within the bound,
    /// and the bound is what the blocks without a kept state and the
    /// states left in the others owe.
    #[test]
    fn the_states_above_the_cutoff_come_in_any_order() {
        let limit = 64;
        let opts = EigensolverOpts::default();
        for (sites, t, u, mu) in [(1, 0.0, 4.0, 2.0), (2, 0.5, 1.0, 0.0), (3, 1.0, 4.0, 2.0)] {
            let (space, h) = hubbard(sites, t, u, mu);
            let blocks = fock_blocks(&space);
            let dense = spectra(&h, &space, &blocks);
            let total: usize = blocks.iter().map(BlockBasis::len).sum();
            let emin = dense
                .iter()
                .map(|levels| &levels[0])
                .copied()
                .fold(f64::INFINITY, f64::min);
            let ground = dense
                .iter()
                .position(|levels| (levels[0] - emin).abs() <= 1e-12)
                .expect("the block of the ground state");
            let level = |a: f64, b: f64| (b - a).abs() <= 1e-8 * (1.0 + b.abs());
            // the inverse temperature of the second pass: the largest
            // of four at which `Z_0` is well above its largest term
            let weights = |beta: f64| -> Vec<f64> {
                dense
                    .iter()
                    .map(|levels| (-beta * (levels[0] - emin)).exp())
                    .collect()
            };
            let beta2 = [2.0, 1.0, 0.5, 0.25]
                .into_iter()
                .find(|&beta| {
                    let lowest = weights(beta);
                    let z0: f64 = lowest.iter().sum();
                    z0 >= 1.5 * lowest.iter().copied().fold(0.0, f64::max)
                })
                .expect("an inverse temperature of blocks of one weight");
            let lowest = weights(beta2);
            let z0: f64 = lowest.iter().sum();
            let top = lowest.iter().copied().fold(0.0, f64::max);
            // the heaviest level above the lowest of its block
            let weight = |e: f64| (-beta2 * (e - emin)).exp();
            let heaviest = dense
                .iter()
                .flat_map(|levels| {
                    levels[1..]
                        .iter()
                        .copied()
                        .filter(|e| !level(levels[0], *e))
                })
                .map(weight)
                .fold(0.0, f64::max);
            // the cutoff of the second pass: `1e-3` for the atom, whose
            // levels are single or degenerate with the lowest; else one
            // that lies between the heaviest level over `Z_0` and over
            // its largest term, left out by the sum and kept by the
            // largest term
            let split = if heaviest > 0.0 {
                heaviest * (1.0 / z0 + 1.0 / top) / 2.0
            } else {
                1e-3
            };
            for (beta, cutoff) in [(20.0, 1e-6), (beta2, split)] {
                let found = enumerate_by_weight(&h, &space, &blocks, beta, cutoff, limit, &opts)
                    .expect("by weight");
                assert!(!found.capped, "{sites} sites, beta {beta}");
                // `Z_0`: the lowest state of every block
                let weight = |e: f64| (-beta * (e - emin)).exp();
                let z0: f64 = dense.iter().map(|levels| weight(levels[0])).sum();
                let mut omitted = 0.0;
                let mut owed = 0.0;
                for (b, levels) in dense.iter().enumerate() {
                    let kept = found.blocks[b].evals.len();
                    agree_within(
                        "the kept energies",
                        &found.blocks[b].evals,
                        &levels[..kept],
                        1e-10,
                    );
                    // the rule: a state is kept when its shifted weight
                    // is above `cutoff Z_0`, or it is the first of the
                    // ground block, or the partner of one kept; a level
                    // is never cut
                    let above = |k: usize| weight(levels[k]) > cutoff * z0;
                    let mut expect = usize::from(above(0) || b == ground);
                    while expect < levels.len()
                        && (above(expect)
                            || (expect > 0 && level(levels[expect - 1], levels[expect])))
                    {
                        expect += 1;
                    }
                    assert_eq!(kept, expect, "{sites} sites, beta {beta}, block {b}");
                    omitted += levels[kept..].iter().map(|e| weight(*e)).sum::<f64>();
                    // a block without a kept state owes its whole
                    // weight, one ended by the rule the states left in
                    // it at the weight of the one found
                    owed += match kept {
                        0 => levels.len() as f64 * weight(levels[0]),
                        k if k < levels.len() => (levels.len() - k) as f64 * weight(levels[k]),
                        _ => 0.0,
                    };
                }
                assert!(
                    omitted <= owed * (1.0 + 1e-9),
                    "{sites} sites, beta {beta}: {omitted} omitted, {owed} owed"
                );
                if owed > 0.0 {
                    assert!(
                        (found.bound * found.z_kept / owed - 1.0).abs() <= 1e-9,
                        "{sites} sites, beta {beta}: {} owed against {owed}",
                        found.bound * found.z_kept
                    );
                } else {
                    // nothing is left out
                    assert_eq!(found.bound, 0.0, "{sites} sites, beta {beta}");
                }
                // the blocks without a kept state, in their order
                assert_eq!(
                    found.skipped.iter().map(|&(b, _)| b).collect::<Vec<_>>(),
                    (0..blocks.len())
                        .filter(|&b| found.blocks[b].evals.is_empty())
                        .collect::<Vec<_>>(),
                    "{sites} sites, beta {beta}"
                );
                assert!(
                    found.bound <= 2.0 * cutoff * total as f64,
                    "{sites} sites, beta {beta}: {}",
                    found.bound
                );
                // the blocks in the opposite order keep the same states
                let mut reversed = blocks.clone();
                reversed.reverse();
                let other = enumerate_by_weight(&h, &space, &reversed, beta, cutoff, limit, &opts)
                    .expect("by weight");
                let last = blocks.len() - 1;
                for (b, block) in found.blocks.iter().enumerate() {
                    agree_within(
                        "the opposite order",
                        &block.evals,
                        &other.blocks[last - b].evals,
                        1e-10,
                    );
                }
                assert_eq!(other.capped, found.capped, "{sites} sites");
                assert!(
                    (other.z_kept / found.z_kept - 1.0).abs() <= 1e-12,
                    "{sites} sites: {} against {}",
                    other.z_kept,
                    found.z_kept
                );
                assert!(
                    (other.bound - found.bound).abs() <= 1e-9 * found.bound,
                    "{sites} sites: {} against {}",
                    other.bound,
                    found.bound
                );
            }
        }
    }

    /// A block whose whole weight is negligible is not entered: the
    /// enumeration builds the operator of the blocks that carry weight
    /// alone. Without the rule that leaves a block out as a whole the
    /// states kept are the same, and only this count tells.
    #[test]
    fn a_block_of_negligible_weight_is_not_entered() {
        let (beta, cutoff, limit) = (20.0, 1e-6, 64);
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let dense = spectra(&h, &space, &blocks);
        let emin = dense
            .iter()
            .map(|levels| &levels[0])
            .copied()
            .fold(f64::INFINITY, f64::min);
        let weight = |e: f64| (-beta * (e - emin)).exp();
        let z0: f64 = dense.iter().map(|levels| weight(levels[0])).sum();
        // what a block left out as a whole may owe
        let share = cutoff * z0 / dense.len() as f64;
        let carried = dense
            .iter()
            .filter(|levels| levels.len() as f64 * weight(levels[0]) > share)
            .count();
        ENTERED.with(|count| count.set(0));
        let found = enumerate_by_weight(
            &h,
            &space,
            &blocks,
            beta,
            cutoff,
            limit,
            &EigensolverOpts::default(),
        )
        .expect("by weight");
        assert!(!found.capped);
        assert!(carried < dense.len(), "no block is left out");
        assert_eq!(
            ENTERED.with(|count| count.get()),
            carried,
            "the blocks entered against those that carry weight"
        );
    }

    /// The limit leaves out the states of the least weight, whatever
    /// the block they lie in: at infinite temperature one state kept
    /// out of the sixteen of the dimer owes the other fifteen. The
    /// lowest state of all is kept under a cutoff no state is above.
    #[test]
    fn the_limit_leaves_out_the_least_weight() {
        let opts = EigensolverOpts::default();
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found =
            enumerate_by_weight(&h, &space, &blocks, 0.0, 1e-6, 1, &opts).expect("by weight");
        assert_eq!(kept(&found), 1);
        assert!(found.capped);
        // fifteen states of weight one over the one kept
        assert!((found.bound - 15.0).abs() <= 1e-12, "{}", found.bound);
        assert_eq!(found.skipped.len(), blocks.len() - 1);
        // the state kept is the ground state, in its block
        let dense = spectra(&h, &space, &blocks);
        let ground = dense
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        for block in &found.blocks {
            for energy in &block.evals {
                assert!(
                    (energy - ground).abs() <= 1e-12,
                    "{energy} against {ground}"
                );
            }
        }
        // the ground state survives a cutoff above every normalized weight
        let found =
            enumerate_by_weight(&h, &space, &blocks, 5.0, 0.9, 64, &opts).expect("by weight");
        assert_eq!(kept(&found), 1);
        assert!(!found.capped);
        assert!((found.emin - ground).abs() <= 1e-12);
        assert!((found.z_kept - 1.0).abs() <= 1e-12);
        assert!((found.last - ground).abs() <= 1e-12);
        assert!(found.bound > 0.1);
        // the partner of a kept state comes with it: the atom at
        // `beta = 2`, its ground level a doublet under a cutoff above
        // every normalized weight, owes the two blocks of one state
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let found =
            enumerate_by_weight(&h, &space, &blocks, 2.0, 0.99, 64, &opts).expect("by weight");
        assert_eq!(kept(&found), 2);
        assert!(!found.capped);
        let dense = spectra(&h, &space, &blocks);
        agree_within("the doublet", &found.blocks[1].evals, &dense[1][..2], 1e-10);
        assert_eq!(found.skipped.len(), blocks.len() - 1);
        let owed = 2.0 * (-2.0 * (dense[0][0] - dense[1][0])).exp();
        assert!((found.z_kept - 2.0).abs() <= 1e-12);
        assert!((found.bound * found.z_kept / owed - 1.0).abs() <= 1e-12);
    }

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the states of a level are of one weight, so the rule of
    /// the weight keeps a level with every partner, as the dense
    /// spectrum holds them.
    #[test]
    fn the_partners_of_a_level_come_with_it_by_weight() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = EigensolverOpts::default();
        let found = enumerate_by_weight(&h, &space, &blocks, beta, cutoff, limit, &opts)
            .expect("by weight");
        let dense = spectra(&h, &space, &blocks);
        let kept = &found.blocks[0].evals;
        let mut doublets = 0;
        let mut start = 0;
        while start < kept.len() {
            let mut end = start + 1;
            while end < kept.len() && kept[end] - kept[start] <= 1e-8 {
                end += 1;
            }
            let partners = dense[0]
                .iter()
                .filter(|e| (**e - kept[start]).abs() <= 1e-8)
                .count();
            assert_eq!(end - start, partners, "the level {}", kept[start]);
            if kept[start] > kept[0] + 1e-6 && end - start >= 2 {
                doublets += 1;
            }
            start = end;
        }
        // an excited level is held with its partners
        assert!(doublets >= 1, "{kept:?}");
    }

    /// A `beta` that is not finite and non-negative, a `cutoff` outside
    /// `[0, 1)`, no state allowed and no block are refused. A shard
    /// enumerates the blocks it holds alone: as a list of their own.
    #[test]
    fn the_enumeration_by_weight_refuses_what_it_cannot_take() {
        let (space, h, blocks) = sharded_chain();
        for (beta, cutoff, max_states) in [
            (-1.0, 1e-6, 8),
            (f64::NAN, 1e-6, 8),
            (5.0, 1.0, 8),
            (5.0, -1e-6, 8),
            (5.0, f64::INFINITY, 8),
            (5.0, 1e-6, 0),
        ] {
            assert!(
                enumerate_by_weight(
                    &h,
                    &space,
                    &blocks,
                    beta,
                    cutoff,
                    max_states,
                    &EigensolverOpts::default()
                )
                .is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        assert!(
            enumerate_by_weight(&h, &space, &[], 5.0, 1e-6, 8, &EigensolverOpts::default())
                .is_err()
        );
        // the shard 1 of 2 holds the blocks of 66 and 495 states
        let held = held_of(blocks.len(), 1, 2);
        let alone: Vec<BlockBasis> = held.iter().map(|&b| blocks[b].clone()).collect();
        let whole = enumerate_by_weight(
            &h,
            &space,
            &alone,
            5.0,
            1e-8,
            6,
            &EigensolverOpts::default(),
        )
        .expect("the list");
        let part = enumerate_by_weight(
            &h,
            &space,
            &blocks,
            5.0,
            1e-8,
            6,
            &EigensolverOpts {
                shard: Some(Shard::new(1, 2).expect("shard")),
                ..EigensolverOpts::default()
            },
        )
        .expect("the shard");
        assert_eq!(part.blocks.len(), held.len());
        for (one, other) in part.blocks.iter().zip(&whole.blocks) {
            assert_eq!(one.basis, other.basis);
            agree_within("the shard", &one.evals, &other.evals, 1e-10);
        }
        assert_eq!(part.capped, whole.capped);
        assert!((part.emin - whole.emin).abs() <= 1e-12);
        assert!((part.z_kept / whole.z_kept - 1.0).abs() <= 1e-12);
        assert!(
            (part.bound / whole.bound - 1.0).abs() <= 1e-9,
            "{} against {}",
            part.bound,
            whole.bound
        );
        for (l, _) in &part.skipped {
            assert!(*l < part.blocks.len(), "the skipped block {l}");
        }
    }

    /// The shards of the thermal enumeration count the blocks of the
    /// shard alone: on the same sectors, for one, two, three and five
    /// shards, the lowest eigenvalue met over all the shards is that of
    /// the call without shards, every state a shard keeps is an
    /// eigenvalue of the dense spectrum of its block, the result holds
    /// the blocks of the shard and `skipped` points into them; a shard
    /// that holds no state is refused as a list of empty blocks is.
    #[test]
    fn the_shards_of_the_thermal_enumeration_count_their_blocks_alone() {
        let (space, h, blocks) = sharded_chain();
        let opts = EigensolverOpts::default();
        let whole = diagonalize_thermal(&h, &space, &blocks, 5.0, 1e-8, 6, &opts).expect("whole");
        let dense: Vec<Vec<f64>> = blocks
            .iter()
            .map(|basis| {
                let found = diagonalize(
                    &h,
                    &space,
                    std::slice::from_ref(basis),
                    &DiagOpts::default(),
                )
                .expect("dense");
                found.blocks()[0].evals.clone()
            })
            .collect();
        let mut kept = 0usize;
        for count in [1usize, 2, 3, 5] {
            let mut emin = f64::INFINITY;
            for index in 0..count {
                let held = held_of(blocks.len(), index, count);
                let what = format!("the shard {index} of {count}");
                let found = diagonalize_thermal(
                    &h,
                    &space,
                    &blocks,
                    5.0,
                    1e-8,
                    6,
                    &EigensolverOpts {
                        shard: Some(Shard::new(index, count).expect("shard")),
                        ..opts.clone()
                    },
                );
                if held.is_empty() {
                    match found {
                        Err(Error::InvalidInput(message)) => {
                            assert!(message.contains("hold no state"), "{what}: {message}")
                        }
                        other => panic!("{what}: {other:?}"),
                    }
                    continue;
                }
                let part = found.expect("part");
                assert_eq!(part.blocks.len(), held.len(), "{what}");
                for (one, &b) in part.blocks.iter().zip(&held) {
                    assert_eq!(one.basis, blocks[b], "{what}");
                    assert_eq!(one.evals.len(), one.evecs.len(), "{what}, the block {b}");
                    for e in &one.evals {
                        kept += 1;
                        assert!(
                            dense[b]
                                .iter()
                                .any(|&d| (e - d).abs() <= 1e-10 * (1.0 + d.abs())),
                            "{what}, the block {b}: the eigenvalue {e} is not in the dense spectrum"
                        );
                    }
                }
                for (l, _) in &part.skipped {
                    assert!(*l < part.blocks.len(), "{what}: the skipped block {l}");
                }
                emin = emin.min(part.emin);
            }
            assert!(
                (emin - whole.emin).abs() <= 1e-10,
                "{count} shards: {emin} against {}",
                whole.emin
            );
        }
        assert!(kept > 0);
    }
}
