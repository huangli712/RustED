//
// Project : RustED (风荷)
// File    : src/diagonalization/partial.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lowest eigenpairs of Fock blocks by the Lanczos method
//           on their sparse matrices, and the ground level
//

#[cfg(test)]
use std::cell::Cell;

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::iterative::Shard;
use crate::iterative::{Eigensolver, LanczosOpts};

use crate::iterative::solve;
use crate::ops::{Action, Expr};

/// Seed of the generic vectors of the searches for the partners of a
/// level.
const SEED: u64 = 0x2545_F491_4F6C_DD1D;

/// Searches of a block that fell back onto a known state before the
/// searches for the partners of a level end.
const FALLBACKS: usize = 3;

/// Two eigenvalues are of one level in the enumeration by weight when
/// they differ by at most `LEVEL (1 + |E|)`.
const LEVEL: f64 = 1e-8;

/// The lowest eigenpairs of a Hamiltonian on Fock blocks, found by
/// `diagonalize_lowest`.
#[derive(Clone, Debug)]
pub struct PartialSpectrum {
    /// The space.
    pub space: Space,

    /// The lowest eigenpairs of every block.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: LanczosOpts,
}

impl PartialSpectrum {
    /// The ground level: the lowest eigenvalue over the blocks and the
    /// orthonormal states of that level, two eigenvalues of one level
    /// when they differ by at most `degeneracy (1 + |E|)`. Inside a
    /// block the partners of the level come from searches of `h` from
    /// generic vectors orthogonal to the states found.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `degeneracy` that is not
    /// finite and non-negative or a spectrum without a state, and the
    /// errors of `diagonalize_lowest` for the blocks of the level.
    pub fn ground_level(&self, h: &Expr, degeneracy: f64) -> Result<GroundLevel, Error> {
        if !degeneracy.is_finite() || degeneracy < 0.0 {
            return Err(Error::InvalidInput(
                "PartialSpectrum::ground_level: degeneracy must be finite and non-negative"
                    .to_owned(),
            ));
        }
        let energy = self
            .blocks
            .iter()
            .filter_map(|block| block.evals.first())
            .copied()
            .fold(f64::INFINITY, f64::min);
        if !energy.is_finite() {
            return Err(Error::InvalidInput(
                "PartialSpectrum::ground_level: the spectrum holds no state".to_owned(),
            ));
        }
        let width = degeneracy * (1.0 + energy.abs());
        let shard = shard_of(&self.opts, "PartialSpectrum::ground_level")?;
        let mut states = Vec::new();
        for (local, block) in self.blocks.iter().enumerate() {
            // the position of the block in the complete list the shard
            // was taken of, the seed of the search for its partners: the
            // shard keeps the blocks in their order
            let b = shard
                .index
                .saturating_add(shard.count.saturating_mul(local));
            if block
                .evals
                .first()
                .is_none_or(|e| (e - energy).abs() > width)
            {
                continue;
            }
            let action = Action::on_block(&self.space, h, &block.basis, true)?;
            let known: Vec<Vec<Complex>> = block
                .evals
                .iter()
                .zip(&block.evecs)
                .filter(|(e, _)| (**e - energy).abs() <= width)
                .map(|(_, v)| v.clone())
                .collect();
            let complete =
                complete_level(&action, energy, width, known, &self.opts, SEED ^ b as u64);
            states.extend(complete?.into_iter().map(|state| (local, state)));
        }
        Ok(GroundLevel { energy, states })
    }

    /// `<psi|O|psi>` averaged over the orthonormal states of the
    /// `level`: the expectation value of `O` at zero temperature, the
    /// operator applied to the block through its transition table when it
    /// fits the budget, on the fly otherwise.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a level without a state, and
    /// the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, level: &GroundLevel, op: &Expr) -> Result<Complex, Error> {
        self.expectation_as(level, op, true)
    }

    /// `expectation` with the transition-table representation refused
    /// when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `expectation`.
    fn expectation_as(
        &self,
        level: &GroundLevel,
        op: &Expr,
        table: bool,
    ) -> Result<Complex, Error> {
        if level.states.is_empty() {
            return Err(Error::InvalidInput(
                "PartialSpectrum::expectation: the level holds no state".to_owned(),
            ));
        }
        let mut sum = Complex::ZERO;
        for (b, state) in &level.states {
            let block = self.blocks.get(*b).ok_or_else(|| {
                Error::InvalidInput(format!("PartialSpectrum::expectation: no block {b}"))
            })?;
            let action = Action::on_block_as(&self.space, op, &block.basis, false, table)?;
            sum += action.quadratic(state)?;
        }
        Ok(sum.scale(1.0 / level.states.len() as f64))
    }
}

/// The lowest state of a block in the complement of the states kept
/// before.
#[derive(Clone)]
struct Lowest {
    /// The eigenvalue.
    energy: f64,

    /// The eigenvector, of unit norm.
    state: Vec<Complex>,

    /// The residual `|H v - E v|` against the sparse matrix.
    residual: f64,

    /// Krylov iterations of the search.
    iterations: usize,
}

/// The lowest eigenpairs of one Fock block.
#[derive(Clone, Debug)]
pub struct PartialBlock {
    /// The Fock block.
    pub basis: BlockBasis,

    /// The eigenvalues found, ascending: fewer than asked for in a
    /// block of smaller dimension, none in an empty one.
    pub evals: Vec<f64>,

    /// The eigenvectors in the basis of the block, of unit norm and
    /// orthogonal to each other, one per eigenvalue.
    pub evecs: Vec<Vec<Complex>>,

    /// The residual `|H v - theta v|` of every pair.
    pub residuals: Vec<f64>,

    /// Krylov iterations of the block, restarts included.
    pub iterations: usize,
}

/// The ground level of a partial spectrum.
#[derive(Clone, Debug)]
pub struct GroundLevel {
    /// The lowest eigenvalue over the blocks.
    pub energy: f64,

    /// The orthonormal states of the level: the block and the vector in
    /// the basis of the block.
    pub states: Vec<(usize, Vec<Complex>)>,
}

/// The thermally relevant eigenpairs of a Hamiltonian on Fock blocks,
/// found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct PartialThermal {
    /// The space.
    pub space: Space,

    /// The kept eigenpairs of every block, ascending in a block, none
    /// in a block without a kept state.
    pub blocks: Vec<PartialBlock>,

    /// The options of the Lanczos searches.
    pub opts: LanczosOpts,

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

impl PartialThermal {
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
    fn expectation_as(&self, op: &Expr, table: bool) -> Result<Complex, Error> {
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
struct Rule {
    /// The inverse temperature.
    beta: f64,

    /// The bound on the omitted shifted weight over `Z_K`.
    cutoff: f64,

    /// The largest number of kept states.
    max_states: usize,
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

/// A small linear congruential generator, for the generic vectors.
pub(crate) struct Noise(pub(crate) u64);

impl Noise {
    /// The next complex number, both parts uniform in `[-1, 1)`.
    pub(crate) fn next(&mut self) -> Complex {
        Complex::new(self.uniform() * 2.0 - 1.0, self.uniform() * 2.0 - 1.0)
    }

    /// The next uniform number in `[0, 1)`: the high 53 bits of the next
    /// state of the generator.
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The `opts.n_eigen` lowest eigenpairs of the Hermitian `h` on the
/// Fock `blocks` of `space`, block by block: the block is applied
/// through its transition table when it fits the budget, on the fly
/// otherwise, the Lanczos method on it. Every
/// pair comes with its residual, the certificate the Lanczos method
/// gives: it is a pair of `diagonalize` within that residual. A search
/// reports one Ritz vector per distinct eigenvalue: the partners of a
/// degenerate level come from `PartialSpectrum::ground_level`.
///
/// The shard `opts.shard` names, when there is one, takes the blocks at
/// the positions it holds in the list given, alone: the spectrum holds
/// those blocks, in their order, each one the pairs the call without
/// shards gives it, bit for bit, since a block is searched on its own. A
/// shard that holds no block gives a spectrum without blocks.
///
/// # Errors
/// Returns `Error::InvalidInput` when no eigenpair is wanted,
/// `Error::HermiticityViolation` when `h` is not Hermitian on a
/// block, `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis the search needs, and the errors of `lanczos`.
pub fn diagonalize_lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &LanczosOpts,
) -> Result<PartialSpectrum, Error> {
    lowest(h, space, blocks, opts, true)
}

/// The shard of the blocks the options name, the whole list when they
/// name none: judged here, since a shard built through its fields does
/// not come through `lanczos`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number.
fn shard_of(opts: &LanczosOpts, what: &str) -> Result<Shard, Error> {
    match opts.shard {
        None => Ok(Shard::whole()),
        Some(shard) if shard.count > 0 && shard.index < shard.count => Ok(shard),
        Some(shard) => Err(Error::InvalidInput(format!(
            "{what}: the shard {} of {} shards",
            shard.index, shard.count
        ))),
    }
}

/// `diagonalize_lowest` with the transition-table representation
/// refused when `table` is false.
///
/// # Errors
/// Returns the errors of `diagonalize_lowest`.
fn lowest(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &LanczosOpts,
    table: bool,
) -> Result<PartialSpectrum, Error> {
    if opts.n_eigen == 0 {
        return Err(Error::InvalidInput(
            "diagonalize_lowest: at least one eigenpair is wanted".to_owned(),
        ));
    }
    let shard = shard_of(opts, "diagonalize_lowest")?;
    let mut found = Vec::with_capacity(blocks.len());
    for (b, basis) in blocks.iter().enumerate() {
        // the blocks of the shard alone
        if !shard.holds(b) {
            continue;
        }
        let pairs = if basis.is_empty() {
            None
        } else {
            let action = Action::on_block_as(space, h, basis, true, table)?;
            let dim = action.dim();
            let search = LanczosOpts {
                n_eigen: opts.n_eigen.min(dim),
                ..opts.clone()
            };
            Some(solve(
                dim,
                |x| action.apply(x),
                block_diagonal(&action, opts),
                &search,
                &[],
            )?)
        };
        let (evals, evecs, residuals, iterations) = match pairs {
            Some(pairs) => {
                let evecs = (0..pairs.eigenvalues().len())
                    .map(|k| pairs.eigenvector(k).to_vec())
                    .collect();
                (
                    pairs.eigenvalues().to_vec(),
                    evecs,
                    pairs.residuals().to_vec(),
                    pairs.iterations(),
                )
            }
            None => (Vec::new(), Vec::new(), Vec::new(), 0),
        };
        found.push(PartialBlock {
            basis: basis.clone(),
            evals,
            evecs,
            residuals,
            iterations,
        });
    }
    Ok(PartialSpectrum {
        space: space.clone(),
        blocks: found,
        opts: opts.clone(),
    })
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
/// pair within `opts.tol` of the sparse matrix, and the errors of
/// `lanczos`.
pub fn diagonalize_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    cutoff: f64,
    max_states: usize,
    opts: &LanczosOpts,
) -> Result<PartialThermal, Error> {
    let rule = Rule {
        beta,
        cutoff,
        max_states,
    };
    enumerate(
        h,
        space,
        blocks,
        &rule,
        opts,
        true,
        &mut |block, taken, dim| {
            let mut noise = Noise(
                SEED ^ (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (taken as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
            );
            (0..dim).map(|_| noise.next()).collect()
        },
    )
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
    opts: &LanczosOpts,
) -> Result<PartialThermal, Error> {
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
            let start = generic(b, 0, action.dim());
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

    let mut kept: Vec<PartialBlock> = held
        .iter()
        .map(|(_, basis)| PartialBlock {
            basis: (*basis).clone(),
            evals: Vec::new(),
            evecs: Vec::new(),
            residuals: Vec::new(),
            iterations: 0,
        })
        .collect();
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
            block.evals.push(found.energy);
            block.evecs.push(found.state.clone());
            block.residuals.push(found.residual);
            block.iterations += found.iterations;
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
            // a generic vector orthogonal to the kept states
            let mut start = generic(b, known.len(), dim);
            let mut fallbacks = 0;
            while orthogonalize(&mut start, &known) < 1e-8 {
                fallbacks += 1;
                if fallbacks == FALLBACKS {
                    return Err(Error::InvalidInput(format!(
                        "diagonalize_thermal: no generic vector orthogonal to the kept states of block {b}"
                    )));
                }
                start = generic(b, known.len(), dim);
            }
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
    Ok(PartialThermal {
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

// The blocks `enumerate_by_weight` entered on the thread, for its
// tests: a block left out as a whole is never entered.
#[cfg(test)]
thread_local! {
    static ENTERED: Cell<usize> = const { Cell::new(0) };
}

/// `diagonalize_thermal` with the `starts` of the searches and the
/// transition-table representation refused when `table` is false:
/// `starts(block, taken, dim)` is a generic vector of `dim` elements for
/// the block `block` that holds `taken` kept states, made orthogonal to
/// them before the search.
///
/// # Errors
/// Returns the errors of `diagonalize_thermal`, and
/// `Error::InvalidInput` when no generic vector orthogonal to the kept
/// states can be drawn.
fn enumerate(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    rule: &Rule,
    opts: &LanczosOpts,
    table: bool,
    starts: &mut dyn FnMut(usize, usize, usize) -> Vec<Complex>,
) -> Result<PartialThermal, Error> {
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
            Some(search(&action, &[], starts(b, 0, action.dim()), opts)?)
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

    let mut kept: Vec<PartialBlock> = held
        .iter()
        .map(|(_, basis)| PartialBlock {
            basis: (*basis).clone(),
            evals: Vec::new(),
            evecs: Vec::new(),
            residuals: Vec::new(),
            iterations: 0,
        })
        .collect();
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
        block.iterations = probe.iterations;
        block.evals.push(probe.energy);
        block.evecs.push(probe.state.clone());
        block.residuals.push(probe.residual);
        let mut known: Vec<Vec<Complex>> = vec![probe.state];
        tally.keep(rule, e_ref, l, dim, known.len(), probe.energy);
        while known.len() < dim && !tally.settled {
            // the limit is checked before every state but the first of a block
            if tally.count == rule.max_states {
                capped = true;
                break;
            }
            // a generic vector orthogonal to the kept states
            let mut start = starts(b, known.len(), dim);
            let mut fallbacks = 0;
            while orthogonalize(&mut start, &known) < 1e-8 {
                fallbacks += 1;
                if fallbacks == FALLBACKS {
                    return Err(Error::InvalidInput(format!(
                        "diagonalize_thermal: no generic vector orthogonal to the kept states of block {b}"
                    )));
                }
                start = starts(b, known.len(), dim);
            }
            let low = search(&action, &known, start, opts)?;
            block.evals.push(low.energy);
            block.evecs.push(low.state.clone());
            block.residuals.push(low.residual);
            block.iterations += low.iterations;
            known.push(low.state);
            tally.keep(rule, e_ref, l, dim, known.len(), low.energy);
        }
        if known.len() == dim {
            // the block is exhausted
            tally.tails[l] = 0.0;
        }
    }
    Ok(PartialThermal {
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

/// The diagonal of the block for the Davidson method, `None` for the
/// Lanczos one.
fn block_diagonal<'a>(action: &'a Action, opts: &LanczosOpts) -> Option<&'a [f64]> {
    (opts.method == Eigensolver::Davidson).then(|| action.diagonal())
}

/// The lowest state of the block applied through `action` in the
/// orthogonal complement of the orthonormal `known`, from the generic
/// `start`: the residual of the pair is taken against the block itself.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when `opts.budget` cannot hold the
/// smallest basis the search needs, `Error::NotConverged` when the residual
/// exceeds `opts.tol`, and the errors of `lanczos` and of the product.
fn search(
    action: &Action,
    known: &[Vec<Complex>],
    start: Vec<Complex>,
    opts: &LanczosOpts,
) -> Result<Lowest, Error> {
    let dim = action.dim();
    let found = solve(
        dim,
        |x| action.apply(x),
        block_diagonal(action, opts),
        &LanczosOpts {
            n_eigen: 1,
            start: Some(start),
            ..opts.clone()
        },
        known,
    )?;
    let energy = found.eigenvalues()[0];
    let state = found.eigenvector(0).to_vec();
    let image = action.apply(&state)?;
    let residual = state
        .iter()
        .zip(&image)
        .map(|(x, hx)| (*hx - *x * Complex::from(energy)).abs_sqr())
        .sum::<f64>()
        .sqrt();
    if residual > opts.tol {
        return Err(Error::NotConverged {
            iterations: found.iterations(),
            residual,
        });
    }
    Ok(Lowest {
        energy,
        state,
        residual,
        iterations: found.iterations(),
    })
}

/// A generic vector of the `dim` elements of the block at the position
/// `block` of the complete list, for the search of the state that follows
/// `taken` kept ones: the seeds of `diagonalize_thermal`.
fn generic(block: usize, taken: usize, dim: usize) -> Vec<Complex> {
    let mut noise = Noise(
        SEED ^ (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (taken as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
    );
    (0..dim).map(|_| noise.next()).collect()
}

/// The shifted weight `count e^{exponent}` as one exponential: the
/// states of a block that underflow one by one still weigh what the
/// block holds.
fn shifted(count: f64, exponent: f64) -> f64 {
    (exponent + count.ln()).exp()
}

/// The orthonormal states of the level `energy`, of the half width
/// `width`, of the block: the `known` ones completed by Lanczos searches
/// from generic vectors orthogonal to them, until a search ends on
/// another level or falls back onto a known state `FALLBACKS` times.
///
/// The known partners are deflated: the start vector is orthogonal to
/// them, and so is every vector of the search, the start of the
/// verification search of a thick-restarted one included, which would
/// find a known partner again.
///
/// # Errors
/// Returns the errors of `deflated`.
fn complete_level(
    action: &Action,
    energy: f64,
    width: f64,
    mut known: Vec<Vec<Complex>>,
    opts: &LanczosOpts,
    seed: u64,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = action.dim();
    let mut noise = Noise(seed);
    let mut fallbacks = 0;
    while known.len() < dim && fallbacks < FALLBACKS {
        let mut start: Vec<Complex> = (0..dim).map(|_| noise.next()).collect();
        if orthogonalize(&mut start, &known) < 1e-8 {
            // a generic vector on the known states: the next one
            fallbacks += 1;
            continue;
        }
        let found = solve(
            dim,
            |x| action.apply(x),
            block_diagonal(action, opts),
            &LanczosOpts {
                n_eigen: 1,
                start: Some(start),
                ..opts.clone()
            },
            &known,
        )?;
        if (found.eigenvalues()[0] - energy).abs() > width {
            break;
        }
        let mut state = found.eigenvector(0).to_vec();
        let norm = orthogonalize(&mut state, &known);
        if norm * norm < 0.5 {
            // the search ended on a known state
            fallbacks += 1;
            continue;
        }
        for z in &mut state {
            *z = z.scale(1.0 / norm);
        }
        known.push(state);
        fallbacks = 0;
    }
    Ok(known)
}

/// Remove from `v` its components on the orthonormal `known` vectors,
/// twice for the rounding; the norm left.
fn orthogonalize(v: &mut [Complex], known: &[Vec<Complex>]) -> f64 {
    for _ in 0..2 {
        for k in known {
            let overlap: Complex = k.iter().zip(v.iter()).map(|(k, v)| k.conj() * *v).sum();
            for (x, k) in v.iter_mut().zip(k) {
                *x -= *k * overlap;
            }
        }
    }
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Sector, Spin};
    use crate::blocks::{Kind, Parity, Projection, Translation};
    use crate::diagonalization::{DiagOpts, Diagonalized, ThermalState};
    use crate::iterative::Shard;
    use crate::ops::{Elem, Term};
    use crate::symmetry::{Method, PointGroup, Z2};

    use crate::dense::{Matrix, eigh};
    use crate::diagonalization::diagonalize;
    use crate::symmetry::build_blocks;

    use crate::testing::hubbard;
    use crate::testing::hubbard_ring;
    use crate::testing::{
        fock_blocks, ring_particle_hole, ring_symmetries, ring_translation, structured,
    };

    /// Largest distance between the `low` eigenpairs of the blocks and
    /// the dense ones.
    fn against_dense(partial: &PartialSpectrum, dense: &Diagonalized) -> f64 {
        let mut worst = 0.0f64;
        for (low, full) in partial.blocks.iter().zip(&dense.blocks) {
            assert_eq!(low.basis, full.basis);
            for k in 0..low.evals.len() {
                worst = worst.max((low.evals[k] - full.evals[k]).abs());
                assert!(low.residuals[k] <= partial.opts.tol, "{}", low.residuals[k]);
            }
            for (i, u) in low.evecs.iter().enumerate() {
                for (j, v) in low.evecs.iter().enumerate() {
                    let dot: Complex = u.iter().zip(v).map(|(a, b)| a.conj() * *b).sum();
                    let want = if i == j { Complex::ONE } else { Complex::ZERO };
                    assert!((dot - want).abs() < 1e-12, "({i}, {j}): {dot}");
                }
            }
        }
        worst
    }

    /// The lowest pairs of every particle-number sector of the 3-site
    /// chain are those of the dense diagonalization, with their
    /// residual at most the tolerance and orthonormal vectors.
    #[test]
    fn the_lowest_pairs_are_those_of_the_dense_spectrum() {
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let opts = LanczosOpts {
            n_eigen: 3,
            ..LanczosOpts::default()
        };
        let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        assert!(against_dense(&partial, &dense) < 1e-10);
    }

    /// The Hubbard atom at half filling has a twofold ground level, the
    /// spin up and the spin down state: the level holds both whatever
    /// the blocks are, one for the whole space, the particle-number
    /// sectors or the spin-resolved ones, and its average has one
    /// fermion and half of it spin up.
    #[test]
    fn the_ground_level_holds_every_state() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let modes: Vec<FactorId> = (0..2).map(FactorId::new).collect();
        let n_up = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])]);
        let n = Expr::new(Complex::ONE, vec![Elem::Number(modes[0])])
            + Expr::new(Complex::ONE, vec![Elem::Number(modes[1])]);
        let opts = LanczosOpts::default();
        let whole = vec![BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let numbers = fock_blocks(&space);
        let mut spins = Vec::new();
        for up in 0..2 {
            for down in 0..2 {
                let sector =
                    Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector");
                spins.push(BlockBasis::Fock(sector));
            }
        }
        // the blocks holding the two states of the level, in the order of
        // the blocks: the same one for the whole space and for the
        // particle-number sectors, two different ones once the spin is
        // resolved
        for (blocks, places) in [
            (whole, vec![0, 0]),
            (numbers, vec![1, 1]),
            (spins, vec![1, 2]),
        ] {
            let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
            let level = partial.ground_level(&h, 1e-8).expect("level");
            assert!((level.energy + 2.0).abs() < 1e-12, "{}", level.energy);
            let found: Vec<usize> = level.states.iter().map(|(b, _)| *b).collect();
            assert_eq!(found, places, "{places:?}");
            let up = partial.expectation(&level, &n_up).expect("expectation");
            let all = partial.expectation(&level, &n).expect("expectation");
            assert!((up - Complex::from(0.5)).abs() < 1e-12, "{up}");
            assert!((all - Complex::ONE).abs() < 1e-12, "{all}");
        }
    }

    /// The dimer has a unique ground state: its level holds one state,
    /// its energy is the lowest dense eigenvalue and its expectation
    /// value is the thermal one at a low temperature.
    #[test]
    fn a_unique_ground_state_matches_the_thermal_state() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let partial =
            diagonalize_lowest(&h, &space, &blocks, &LanczosOpts::default()).expect("lowest");
        let level = partial
            .ground_level(&h, 1e-8)
            .expect("a unique ground state");
        assert_eq!(level.states.len(), 1);
        let dense = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("dense");
        let lowest = dense
            .blocks
            .iter()
            .map(|block| block.evals[0])
            .fold(f64::INFINITY, f64::min);
        assert!((level.energy - lowest).abs() < 1e-10);
        let thermal = ThermalState::new(dense, 400.0).expect("thermal state");
        let d = thermal.d(FactorId::new(0), FactorId::new(1)).expect("d");
        let pair = Expr::new(
            Complex::ONE,
            vec![
                Elem::Number(FactorId::new(0)),
                Elem::Number(FactorId::new(1)),
            ],
        );
        let value = partial.expectation(&level, &pair).expect("expectation");
        assert!((value - Complex::from(d)).abs() < 1e-12, "{value} vs {d}");
    }

    /// No eigenpair, a negative degeneracy and a Hamiltonian that is not
    /// Hermitian are rejected; a block of a dense transform is taken, the
    /// identity giving the Fock block.
    #[test]
    fn rejects_what_it_cannot_take() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        assert!(empty.is_empty());
        let blocks = fock_blocks(&space);
        let opts = LanczosOpts::default();
        // an empty block holds no pair and stops nothing
        let mut with_empty = blocks.clone();
        with_empty.push(BlockBasis::Fock(empty));
        let partial = diagonalize_lowest(&h, &space, &with_empty, &opts).expect("lowest");
        assert_eq!(partial.blocks.last().expect("block").evals.len(), 0);
        // the identity projection is a block of a dense transform: the
        // spectrum of the Fock block, by another path
        let all = Sector::new(&space, &[]).expect("sector");
        let projected = BlockBasis::Projected(Projection::identity(all.clone()));
        let through = diagonalize_lowest(&h, &space, &[projected], &opts).expect("projected");
        let fock =
            diagonalize_lowest(&h, &space, &[BlockBasis::Fock(all.clone())], &opts).expect("fock");
        agree_within(
            "the identity projection",
            &through.blocks[0].evals,
            &fock.blocks[0].evals,
            1e-10,
        );
        let err = diagonalize_lowest(
            &h,
            &space,
            &blocks,
            &LanczosOpts {
                n_eigen: 0,
                ..opts.clone()
            },
        )
        .expect_err("no eigenpair");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let partial = diagonalize_lowest(&h, &space, &blocks, &opts).expect("lowest");
        let err = partial
            .ground_level(&h, -1.0)
            .expect_err("negative degeneracy");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let odd = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        // on the whole space the creation stays inside the block
        let err = diagonalize_lowest(&odd, &space, &[BlockBasis::Fock(all)], &opts)
            .expect_err("not Hermitian");
        assert!(matches!(err, Error::HermiticityViolation { .. }), "{err:?}");
    }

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

    /// Number of the states kept by the thermal enumeration `found`.
    fn kept(found: &PartialThermal) -> usize {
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
    fn against_replay(found: &PartialThermal, spectra: &[Vec<f64>], replay: &Replay) -> f64 {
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
                assert!(*residual <= found.opts.tol, "{}", residual);
            }
        }
        worst
    }

    /// The largest `|<n|O|n>|` over the eigenstates of the dense `spectrum`.
    fn peak(op: &Expr, space: &Space, spectrum: &Diagonalized) -> f64 {
        let mut peak = 0.0f64;
        for block in &spectrum.blocks {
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

    /// The levels of a block come one by one, each the lowest one of the
    /// complement of those kept before: `diag(1, 2, 3)` is enumerated as
    /// `1, 2, 3`, the last search in a complement of dimension one, and
    /// a negative level in the complement is no obstacle.
    #[test]
    fn the_levels_of_a_block_come_one_by_one() {
        let space = modes(3);
        let blocks = vec![charged(&space, 1)];
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
                .blocks
                .iter()
                .map(|block| block.evals.len())
                .sum::<usize>();
            assert!(kept(&found) <= z);
            let state = ThermalState::new(spectrum, beta).expect("thermal state");
            for (b, block) in found.blocks.iter().enumerate() {
                for k in 0..block.evals.len() {
                    let energy = state.diagonalized().blocks[b].evals[k];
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

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the partners of every level kept come one by one, as many
    /// as the dense spectrum holds.
    #[test]
    fn the_partners_of_an_excited_level_are_all_taken() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts {
            max_iter: 20,
            ..LanczosOpts::default()
        };
        let rule = Rule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 1,
        };
        let found = enumerate(&h, &space, &blocks, &rule, &opts, true, &mut |_, _, _| {
            generic
                .iter()
                .zip(&ground)
                .map(|(r, g)| *r - *g * overlap)
                .collect()
        })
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
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
            &LanczosOpts::default(),
        )
        .expect("by weight");
        assert!(!found.capped);
        assert!(carried < dense.len(), "no block is left out");
        assert_eq!(
            ENTERED.with(Cell::get),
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
        let opts = LanczosOpts::default();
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
        let opts = LanczosOpts::default();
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
                    &LanczosOpts::default()
                )
                .is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        assert!(
            enumerate_by_weight(&h, &space, &[], 5.0, 1e-6, 8, &LanczosOpts::default()).is_err()
        );
        // the shard 1 of 2 holds the blocks of 66 and 495 states
        let held = held_of(blocks.len(), 1, 2);
        let alone: Vec<BlockBasis> = held.iter().map(|&b| blocks[b].clone()).collect();
        let whole = enumerate_by_weight(&h, &space, &alone, 5.0, 1e-8, 6, &LanczosOpts::default())
            .expect("the list");
        let part = enumerate_by_weight(
            &h,
            &space,
            &blocks,
            5.0,
            1e-8,
            6,
            &LanczosOpts {
                shard: Some(Shard::new(1, 2).expect("shard")),
                ..LanczosOpts::default()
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

    /// Through the entries the rows path and the transition table give
    /// the same spectrum of the 6-site chain: the lowest eigenvalues, the
    /// thermal enumeration and the expectation values, with an observable
    /// of complex matrix elements beside a real one; a non-Hermitian
    /// Hamiltonian and an operator leaving the blocks are refused on the
    /// rows path too.
    #[test]
    fn the_entries_agree_between_the_rows_path_and_the_table() {
        let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
        // the sectors of two, three and four fermions
        let blocks: Vec<BlockBasis> = fock_blocks(&space)[2..=4].to_vec();
        let opts = LanczosOpts {
            n_eigen: 2,
            ..LanczosOpts::default()
        };
        let table = lowest(&h, &space, &blocks, &opts, true).expect("table");
        let rows = lowest(&h, &space, &blocks, &opts, false).expect("rows");
        for (a, b) in table.blocks.iter().zip(&rows.blocks) {
            assert_eq!(a.basis, b.basis);
            for (x, y) in a.evals.iter().zip(&b.evals) {
                assert!((x - y).abs() <= 1e-10, "{x} against {y}");
            }
        }

        let rule = Rule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 4,
        };
        let mut starts = |block: usize, taken: usize, dim: usize| {
            let mut noise = Noise(
                SEED ^ (block as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (taken as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F),
            );
            (0..dim).map(|_| noise.next()).collect()
        };
        let heat_table =
            enumerate(&h, &space, &blocks, &rule, &opts, true, &mut starts).expect("table");
        let heat_rows =
            enumerate(&h, &space, &blocks, &rule, &opts, false, &mut starts).expect("rows");
        for (x, y) in [
            (heat_table.emin, heat_rows.emin),
            (heat_table.z_kept, heat_rows.z_kept),
            (heat_table.bound, heat_rows.bound),
        ] {
            assert!((x - y).abs() <= 1e-9 * x.abs(), "{x} against {y}");
        }

        // an observable of complex matrix elements beside a real one, on
        // the same spectrum
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let density = Expr::new(Complex::ONE, vec![Elem::Number(a)]);
        let current = Expr::new(Complex::I, vec![Elem::Create(a), Elem::Annihilate(b)])
            + Expr::new(-Complex::I, vec![Elem::Create(b), Elem::Annihilate(a)]);
        let level = table.ground_level(&h, 1e-8).expect("level");
        for op in [&density, &current] {
            let x = table.expectation(&level, op).expect("table");
            let y = table.expectation_as(&level, op, false).expect("rows");
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
            let x = heat_table.expectation(op).expect("table");
            let y = heat_table.expectation_as(op, false).expect("rows");
            assert!((x - y).abs() <= 1e-12, "{x} against {y}");
        }

        // refused on the rows path as on the table
        let one_way = Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)]);
        let lifting = Expr::new(Complex::ONE, vec![Elem::Create(a)]);
        for table in [true, false] {
            assert!(matches!(
                lowest(&one_way, &space, &blocks, &opts, table),
                Err(Error::HermiticityViolation { .. })
            ));
            let spectrum = lowest(&h, &space, &blocks, &opts, table).expect("spectrum");
            assert!(matches!(
                spectrum.expectation_as(&level, &lifting, table),
                Err(Error::InvalidInput(_))
            ));
            assert!(matches!(
                enumerate(&one_way, &space, &blocks, &rule, &opts, table, &mut starts),
                Err(Error::HermiticityViolation { .. })
            ));
        }
    }

    /// The Davidson method through the entry: on every block the lowest
    /// pair is that of the Lanczos method within `1e-9`, every pair lies
    /// between the lowest level and the distinct level of its rank (a
    /// degenerate partner is a pair of its own here, where the Lanczos
    /// search reports one pair per distinct level), and every residual is
    /// the true one within the tolerance.
    #[test]
    fn the_davidson_method_through_the_entry() {
        let (space, h) = hubbard(4, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let by_lanczos = diagonalize_lowest(
            &h,
            &space,
            &blocks,
            &LanczosOpts {
                n_eigen: 2,
                ..Default::default()
            },
        )
        .expect("lanczos");
        let opts = LanczosOpts {
            n_eigen: 2,
            block: 2,
            method: Eigensolver::Davidson,
            ..Default::default()
        };
        let by_davidson = diagonalize_lowest(&h, &space, &blocks, &opts).expect("davidson");
        assert_eq!(by_lanczos.blocks.len(), by_davidson.blocks.len());
        for (by_lanczos, by_davidson) in by_lanczos.blocks.iter().zip(&by_davidson.blocks) {
            assert_eq!(by_lanczos.evals.len(), by_davidson.evals.len());
            let sector = by_davidson.basis.sector();
            let action = Action::hermitian(&space, &h, sector).expect("action");
            let lowest = by_lanczos.evals[0];
            for (i, ((level, &theta), (state, &residual))) in by_lanczos
                .evals
                .iter()
                .zip(&by_davidson.evals)
                .zip(by_davidson.evecs.iter().zip(&by_davidson.residuals))
                .enumerate()
            {
                // no pair below the lowest level, the first one on it, and
                // the pair of a rank at most the distinct level of it
                assert!(
                    theta >= lowest - 1e-9,
                    "the pair {i}: {theta} below {lowest}"
                );
                if i == 0 {
                    assert!((theta - lowest).abs() <= 1e-9, "the lowest pair: {theta}");
                }
                assert!(
                    theta <= level + 1e-9,
                    "the pair {i}: {theta} above the level {level}"
                );
                let image = action.apply(state).expect("apply");
                let true_residual = state
                    .iter()
                    .zip(&image)
                    .map(|(&s, &hx)| (hx - s * Complex::from(theta)).abs_sqr())
                    .sum::<f64>()
                    .sqrt();
                assert!(true_residual <= opts.tol, "the pair {i}: {true_residual}");
                assert!((true_residual - residual).abs() <= 1e-12);
            }
        }
    }

    /// The dense spectrum of the `block` of `h`: the dense path on a
    /// clone of the block, so that the dense form of the block itself is
    /// never asked for.
    fn dense_spectrum(space: &Space, h: &Expr, block: &BlockBasis) -> Diagonalized {
        let reference = block.clone();
        diagonalize(
            h,
            space,
            std::slice::from_ref(&reference),
            &DiagOpts::default(),
        )
        .expect("dense")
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

    /// Whether the eigenvalues `found` by a search are the lowest ones
    /// of the ascending `evals` of the dense spectrum: a search gives
    /// one Ritz vector per distinct eigenvalue at least, a degenerate
    /// partner may come with it or from `ground_level`, so the distinct
    /// values of `found` are the first of the distinct values of
    /// `evals`; `what` names the comparison in the failure.
    fn agree_lowest(what: &str, found: &[f64], evals: &[f64], tolerance: f64) {
        let found = distinct(found);
        let expected = distinct(evals);
        agree_within(what, &found, &expected[..found.len()], tolerance);
    }

    /// The values of the ascending `evals` that differ from the one kept
    /// before, two within `1e-8` of each other counted once: what a
    /// search from one start vector reports.
    fn distinct(evals: &[f64]) -> Vec<f64> {
        let mut kept: Vec<f64> = Vec::new();
        for &e in evals {
            if kept
                .last()
                .is_none_or(|&last| (e - last).abs() > 1e-8 * (1.0 + e.abs()))
            {
                kept.push(e);
            }
        }
        kept
    }

    /// `<v|a|v>` for the dense `a` and the vector `v`.
    fn quadratic(a: &Matrix, v: &[Complex]) -> Complex {
        (0..a.nrows())
            .map(|r| v[r].conj() * (0..a.ncols()).map(|c| a.get(r, c) * v[c]).sum::<Complex>())
            .sum()
    }

    /// The structured `block` of `h` through `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level`: the two lowest
    /// eigenpairs are those of the dense spectrum within `1e-10` (a
    /// search gives one Ritz vector per distinct eigenvalue at least, a
    /// degenerate partner may come with it or from `ground_level`), and
    /// so are the three states the thermal enumeration keeps, degenerate
    /// partners included; the ground level
    /// returns vectors of the dimension of the block and as many
    /// partners as the dense spectrum counts, the expectation of the
    /// `op` over the level is the one of the dense eigenvectors within
    /// `1e-10`, and the dense form of the block was never generated.
    fn check_entries(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let dense = dense_spectrum(space, h, block);
        let expected = &dense.blocks[0].evals;
        assert_eq!(dense.blocks[0].evecs.nrows(), dim);
        let opts = LanczosOpts {
            n_eigen: 2,
            ..LanczosOpts::default()
        };
        let low = diagonalize_lowest(h, space, std::slice::from_ref(block), &opts).expect("lowest");
        let found = &low.blocks[0];
        assert_eq!(found.evals.len(), 2);
        assert_eq!(found.evecs[0].len(), dim);
        agree_lowest("the lowest", &found.evals, expected, 1e-10);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= 1e-10 * (1.0 + e.abs()), "the residual {r}");
        }
        let thermal =
            diagonalize_thermal(h, space, std::slice::from_ref(block), 5.0, 1e-8, 3, &opts)
                .expect("thermal");
        let kept = &thermal.blocks[0];
        assert!(
            !kept.evals.is_empty() && kept.evals.len() <= 3,
            "{} states kept",
            kept.evals.len()
        );
        assert_eq!(kept.evecs[0].len(), dim);
        agree_within(
            "the thermal states",
            &kept.evals,
            &expected[..kept.evals.len()],
            1e-10,
        );
        // the ground level and its partners
        let level = low.ground_level(h, 1e-8).expect("level");
        let width = 1e-8 * (1.0 + level.energy.abs());
        let of_the_level: Vec<usize> = (0..expected.len())
            .filter(|&k| (expected[k] - level.energy).abs() <= width)
            .collect();
        assert_eq!(
            level.states.len(),
            of_the_level.len(),
            "the partners of the level"
        );
        for (_, state) in &level.states {
            assert_eq!(state.len(), dim);
        }
        // the expectation over the level against the dense eigenvectors
        let reference = block.clone();
        let dense_op = op
            .assemble_projected(space, &reference, &reference, 0.0)
            .expect("dense");
        let mut average = Complex::ZERO;
        for &k in &of_the_level {
            let v: Vec<Complex> = (0..dim).map(|r| dense.blocks[0].evecs.get(r, k)).collect();
            average += quadratic(&dense_op, &v);
        }
        let average = average.scale(1.0 / of_the_level.len() as f64);
        let value = low.expectation(&level, op).expect("expectation");
        assert!(
            (value - average).abs() <= 1e-10 * (1.0 + average.abs()),
            "{value} against {average}"
        );
        let BlockBasis::Projected(projection) = block else {
            panic!("a structured block");
        };
        assert!(
            projection.dense.get().is_none(),
            "the dense form was generated"
        );
    }

    /// The full thermal enumeration of a small structured `block` and
    /// the dense `ThermalState`: the expectations of the Hamiltonian and
    /// of the `op` agree within `1e-12`.
    fn check_thermal(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let full = diagonalize_thermal(
            h,
            space,
            std::slice::from_ref(block),
            5.0,
            0.0,
            dim,
            &LanczosOpts::default(),
        )
        .expect("thermal");
        assert_eq!(full.blocks[0].evals.len(), dim);
        let state = ThermalState::new(dense_spectrum(space, h, block), 5.0).expect("state");
        for expr in [h, op] {
            let a = full.expectation(expr).expect("expectation");
            let b = state.expectation(expr).expect("expectation");
            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    /// The structured blocks of the 6-site Hubbard ring near half
    /// filling and the parity blocks of the 5-site ring through the
    /// entries: on every momentum block of the sectors `(3, 3)` and
    /// `(3, 2)`, on the parity blocks of the spin inversion of `(2, 2)`
    /// and `(3, 3)`, of the particle-hole transformation at half filling
    /// and of the spin inversion of the small sectors of the 5-site ring,
    /// `diagonalize_lowest`, `diagonalize_thermal` and `ground_level`
    /// agree with the dense `diagonalize`; the lowest eigenvalue of a
    /// sector is the lowest of its momentum blocks; the expectations of
    /// the full enumeration are those of the dense `ThermalState`;
    /// Davidson and Lanczos agree on the momentum blocks of a complex
    /// phase within `1e-9`; the dense form of no block was generated.
    #[test]
    fn the_structured_blocks_through_the_entries() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let opts = LanczosOpts {
            n_eigen: 2,
            ..LanczosOpts::default()
        };
        for numbers in [[3usize, 3], [3, 2]] {
            let sector = Sector::new(space, &[Charge::NUp(numbers[0]), Charge::NDown(numbers[1])])
                .expect("sector");
            let translation = Translation::new(space, &sector, &ring_translation(&model, sites))
                .expect("translation");
            let mut lowest = f64::INFINITY;
            let mut momenta = 0;
            for k in 0..translation.order() {
                let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
                if block.is_empty() {
                    continue;
                }
                momenta += 1;
                let low = diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts)
                    .expect("lowest");
                lowest = lowest.min(low.blocks[0].evals[0]);
                check_entries(space, h, &block, &n0);
                if numbers == [3, 2] && k < 2 {
                    check_thermal(space, h, &block, &n0);
                }
            }
            assert_eq!(momenta, sites, "the momentum blocks of {numbers:?}");
            // the lowest eigenvalue of the sector is the lowest of its
            // momentum blocks
            let whole = BlockBasis::Fock(sector.clone());
            let full = diagonalize_lowest(h, space, &[whole], &opts).expect("lowest");
            assert!(
                (lowest - full.blocks[0].evals[0]).abs() <= 1e-10,
                "{lowest} against {}",
                full.blocks[0].evals[0]
            );
        }
        // Davidson and Lanczos on the momentum blocks of a complex phase
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let translation =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        for k in [1usize, 2] {
            let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
            let lanczos =
                diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts).expect("lanczos");
            let davidson = LanczosOpts {
                n_eigen: 2,
                method: Eigensolver::Davidson,
                block: 2,
                ..opts.clone()
            };
            let davidson = diagonalize_lowest(h, space, std::slice::from_ref(&block), &davidson)
                .expect("davidson");
            let (by_davidson, by_lanczos) = (
                distinct(&davidson.blocks[0].evals),
                distinct(&lanczos.blocks[0].evals),
            );
            let common = by_davidson.len().min(by_lanczos.len());
            agree_within(
                "Davidson against Lanczos",
                &by_davidson[..common],
                &by_lanczos[..common],
                1e-9,
            );
        }
        // the parity blocks of the spin inversion and of the particle-hole
        // transformation, of at most 250 states
        let mut parities = Vec::new();
        for n in [2usize, 3] {
            let sector = Sector::new(space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let symmetry = Z2::new(space, &sector, &symmetries.involution).expect("symmetry");
            for parity in [Parity::Even, Parity::Odd] {
                parities.push(BlockBasis::Projected(
                    symmetry.projection(parity).expect("projection"),
                ));
            }
        }
        let symmetry = Z2::new(space, &half, &ring_particle_hole(&model, sites)).expect("symmetry");
        for parity in [Parity::Even, Parity::Odd] {
            parities.push(BlockBasis::Projected(
                symmetry.projection(parity).expect("projection"),
            ));
        }
        assert!(parities.iter().all(|b| (4..=250).contains(&b.len())));
        for block in &parities {
            check_entries(space, h, block, &n0);
        }
        // the small parity blocks of the 5-site ring
        let five = hubbard_ring(5, 1.0, 4.0, 2.0);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(five.mode(0, Spin::Up))]);
        let small = structured(
            build_blocks(
                &five.space,
                &five.hamiltonian,
                &ring_symmetries(&five, 5),
                &[Method::Numbers, Method::Involution],
            )
            .expect("blocks"),
        );
        assert!(small.len() >= 6, "{} small parity blocks", small.len());
        for block in &small {
            if block.len() >= 4 {
                check_entries(&five.space, &five.hamiltonian, block, &n0);
            }
            if block.len() <= 20 {
                check_thermal(&five.space, &five.hamiltonian, block, &n0);
            }
        }
    }

    /// The momentum block `6` of the sector of 6 spin-up and 6 spin-down
    /// electrons of the 13-site Hubbard ring, 2,944,656 states, through
    /// `diagonalize_lowest` on its structured projection: recorded only
    /// (the seconds, the iterations, the peak memory), the peak under
    /// 8 GiB. In release.
    #[test]
    #[ignore = "minutes and some GiB in release: the (6, 6) sector of the 13-site Hubbard ring"]
    fn the_momentum_block_of_the_thirteen_site_ring() {
        let sites = 13;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let start = Instant::now();
        let sector =
            Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
        assert_eq!(sector.len(), 2_944_656);
        eprintln!("the sector: {:.3} s", start.elapsed().as_secs_f64());
        let start = Instant::now();
        let translation = Translation::new(&model.space, &sector, &ring_translation(&model, sites))
            .expect("translation");
        let block = BlockBasis::Projected(translation.projection(6).expect("projection"));
        eprintln!(
            "the translation and the block: {:.3} s, {} states in the block",
            start.elapsed().as_secs_f64(),
            block.len()
        );
        let start = Instant::now();
        let found = diagonalize_lowest(
            &model.hamiltonian,
            &model.space,
            std::slice::from_ref(&block),
            &LanczosOpts::default(),
        )
        .expect("lowest");
        let found = &found.blocks[0];
        eprintln!(
            "diagonalize_lowest: {:.3} s, {} iterations, E0 = {:.9}, residual {:.3e}",
            start.elapsed().as_secs_f64(),
            found.iterations,
            found.evals[0],
            found.residuals[0]
        );
        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
        assert!(peak < 8 * 1_048_576, "{peak} kB");
    }

    /// The number of ways to choose `k` among `n`.
    fn choose(n: usize, k: usize) -> usize {
        (1..=k).fold(1, |count, i| count * (n - k + i) / i)
    }

    /// The block of the multiplets of total spin `spin` of the sector
    /// `(n, n)` of a ring of `sites` sites among the `blocks` of
    /// `[Method::Numbers, Method::Su2]`: a block that keeps its
    /// transform in a dense form, told by its number of states, the
    /// number of the states of `S_z = spin` less that of `S_z = spin + 1`
    /// (the singlets are `C(s, n)^2 - C(s, n + 1) C(s, n - 1)`).
    fn multiplets_of(sites: usize, n: usize, spin: usize, blocks: &[BlockBasis]) -> BlockBasis {
        let count = |dz: usize| choose(sites, n + dz) * choose(sites, n - dz);
        let dimension = count(spin) - count(spin + 1);
        blocks
            .iter()
            .find(|block| {
                matches!(
                    block,
                    BlockBasis::Projected(projection)
                        if matches!(projection.kind(), Kind::Dense(_))
                            && projection.from().len() == count(0)
                            && projection.len() == dimension
                )
            })
            .cloned()
            .unwrap_or_else(|| panic!("the block of S = {spin}, {dimension} states"))
    }

    /// The blocks of `S^2` that keep their transform in a dense form
    /// through the entries: the singlets of `(2, 2)` on the ring of 5
    /// sites (50 states) and the singlets (175) and the triplets (189)
    /// of `(3, 3)` on the ring of 6 sites. Every eigenvalue of the full
    /// enumeration is that of the dense `diagonalize` within `1e-10`, the
    /// expectations of the full enumeration are those of the dense
    /// `ThermalState` within `1e-12`, and `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level` agree as on the
    /// structured blocks.
    #[test]
    fn the_dense_blocks_through_the_entries() {
        for (sites, n, spins) in [(5usize, 2usize, &[0usize][..]), (6, 3, &[0, 1][..])] {
            let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
            let (space, h) = (&model.space, &model.hamiltonian);
            let blocks = build_blocks(
                space,
                h,
                &ring_symmetries(&model, sites),
                &[Method::Numbers, Method::Su2],
            )
            .expect("blocks");
            let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
            for spin in spins {
                let block = multiplets_of(sites, n, *spin, &blocks);
                check_entries(space, h, &block, &n0);
                let dim = block.len();
                let full = diagonalize_thermal(
                    h,
                    space,
                    std::slice::from_ref(&block),
                    5.0,
                    0.0,
                    dim,
                    &LanczosOpts::default(),
                )
                .expect("thermal");
                let mut found = full.blocks[0].evals.clone();
                found.sort_by(f64::total_cmp);
                let dense = dense_spectrum(space, h, &block);
                agree_within("every eigenvalue", &found, &dense.blocks[0].evals, 1e-10);
                let state = ThermalState::new(dense, 5.0).expect("state");
                for expr in [h, &n0] {
                    let a = full.expectation(expr).expect("expectation");
                    let b = state.expectation(expr).expect("expectation");
                    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
                }
            }
        }
    }

    /// `diagonalize_lowest` on a block of a dense transform of the
    /// 4,900-state sector against the dense path: the eigenvalues within
    /// `1e-10`, the residuals within the tolerance, and no thick
    /// restart, at most `max_iter` products.
    fn check_eight(space: &Space, h: &Expr, block: &BlockBasis, opts: &LanczosOpts) {
        let start = Instant::now();
        let dense = dense_spectrum(space, h, block);
        let reference = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let found =
            diagonalize_lowest(h, space, std::slice::from_ref(block), opts).expect("lowest");
        let found = &found.blocks[0];
        eprintln!(
            "  a block of {} states: the dense path {reference:.1} s, the search {:.1} s, {} products",
            block.len(),
            start.elapsed().as_secs_f64(),
            found.iterations
        );
        agree_lowest("the block", &found.evals, &dense.blocks[0].evals, 1e-10);
        assert_eq!(found.evals.len(), opts.n_eigen);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= opts.tol * (1.0 + e.abs()), "the residual {r}");
        }
        assert!(
            found.iterations <= opts.max_iter,
            "{} products: a thick restart",
            found.iterations
        );
    }

    /// The blocks of the half-filled `(4, 4)` sector of the 8-site
    /// Hubbard ring, 4,900 states, that keep their transform in a dense
    /// form: every block of the point group, and the singlets (1,764
    /// states) and the triplets (2,352 states) of `S^2`.
    /// `diagonalize_lowest` gives the eigenvalues of the dense path
    /// within `1e-10` with its residuals within the tolerance; the lowest
    /// eigenvalue of the singlets is that of the sector; the searches of
    /// four pairs run without a thick restart. In release: the dense
    /// references of 4,900 states take minutes.
    #[test]
    #[ignore = "minutes in release: the dense references of the 4,900 states of the half-filled 8-site ring"]
    fn the_dense_blocks_of_the_eight_site_ring() {
        let sites = 8;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let sector = Sector::new(space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
        assert_eq!(sector.len(), 4900);
        let start = Instant::now();
        // the point group: every block of every irrep
        let group = PointGroup::new(space, &sector, &symmetries.rotation, &symmetries.reflection)
            .expect("point group");
        let point_group: Vec<BlockBasis> = group
            .irreps()
            .iter()
            .flat_map(|irrep| group.project(irrep).expect("subspaces"))
            .filter(|projection| !projection.is_empty())
            .map(BlockBasis::Projected)
            .collect();
        assert_eq!(point_group.iter().map(BlockBasis::len).sum::<usize>(), 4900);
        eprintln!(
            "the point group: {} blocks, {:.1} s",
            point_group.len(),
            start.elapsed().as_secs_f64()
        );
        let start = Instant::now();
        let blocks =
            build_blocks(space, h, &symmetries, &[Method::Numbers, Method::Su2]).expect("blocks");
        let spin = [
            multiplets_of(sites, 4, 0, &blocks),
            multiplets_of(sites, 4, 1, &blocks),
        ];
        assert_eq!(
            spin.iter().map(BlockBasis::len).collect::<Vec<_>>(),
            [1764, 2352]
        );
        eprintln!("S^2: {:.1} s", start.elapsed().as_secs_f64());
        let low = LanczosOpts {
            n_eigen: 2,
            ..LanczosOpts::default()
        };
        let four = LanczosOpts {
            n_eigen: 4,
            ..LanczosOpts::default()
        };
        for block in &point_group {
            check_eight(space, h, block, &low);
        }
        for block in &spin {
            check_eight(space, h, block, &four);
        }
        // the lowest eigenvalue of the singlets is that of the sector
        let singlets =
            diagonalize_lowest(h, space, std::slice::from_ref(&spin[0]), &low).expect("lowest");
        let whole = diagonalize_lowest(h, space, &[BlockBasis::Fock(sector.clone())], &low)
            .expect("lowest");
        assert!(
            (singlets.blocks[0].evals[0] - whole.blocks[0].evals[0]).abs() <= 1e-10,
            "{} against {}",
            singlets.blocks[0].evals[0],
            whole.blocks[0].evals[0]
        );
        // the peak resident memory of the process, in kB
        let status = std::fs::read_to_string("/proc/self/status").expect("status");
        let peak: usize = status
            .lines()
            .find_map(|line| line.strip_prefix("VmHWM:"))
            .expect("VmHWM")
            .trim()
            .trim_end_matches(" kB")
            .parse()
            .expect("kB");
        eprintln!("peak resident memory: {:.3} GiB", peak as f64 / 1_048_576.0);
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

    /// The pairs of one block are those of the other: the basis, the
    /// eigenvalues, the vectors, the residuals and the iterations.
    fn same_pairs(one: &PartialBlock, other: &PartialBlock, what: &str) {
        assert_eq!(one.basis, other.basis, "{what}");
        assert_eq!(one.evals, other.evals, "{what}");
        assert_eq!(one.evecs, other.evecs, "{what}");
        assert_eq!(one.residuals, other.residuals, "{what}");
        assert_eq!(one.iterations, other.iterations, "{what}");
    }

    /// The shards of the lowest pairs are the spectrum cut in pieces:
    /// on the sectors of 1 to 4 particles of the 6-site Hubbard chain,
    /// for one, two, three and five shards, the spectrum of a shard
    /// holds the blocks at the positions of its residue class, in their
    /// order, and each block the pairs the call without shards gives,
    /// bit for bit; a shard that holds no block holds none, and its
    /// ground level is refused. The ground level of a shard is the
    /// lowest level among its blocks: on the shard that holds the lowest
    /// block of all, its states are those of the whole, bit for bit, the
    /// seed of the search for the partners coming from the position in
    /// the complete list; on another shard, it has as many states as
    /// that level has.
    #[test]
    fn the_shards_of_the_lowest_pairs_are_the_whole() {
        let (space, h, blocks) = sharded_chain();
        let opts = LanczosOpts {
            n_eigen: 2,
            ..LanczosOpts::default()
        };
        let whole = diagonalize_lowest(&h, &space, &blocks, &opts).expect("whole");
        let level = whole.ground_level(&h, 1e-8).expect("level");
        for count in [1usize, 2, 3, 5] {
            for index in 0..count {
                let part = diagonalize_lowest(
                    &h,
                    &space,
                    &blocks,
                    &LanczosOpts {
                        shard: Some(Shard::new(index, count).expect("shard")),
                        ..opts.clone()
                    },
                )
                .expect("part");
                let held = held_of(blocks.len(), index, count);
                let what = format!("the shard {index} of {count}");
                assert_eq!(part.blocks.len(), held.len(), "{what}");
                for (one, &b) in part.blocks.iter().zip(&held) {
                    same_pairs(one, &whole.blocks[b], &format!("{what}, the block {b}"));
                }
                let own = part.ground_level(&h, 1e-8);
                if held.is_empty() {
                    assert!(matches!(own, Err(Error::InvalidInput(_))), "{what}");
                    continue;
                }
                let own = own.expect("level");
                let lowest = held
                    .iter()
                    .map(|&b| whole.blocks[b].evals[0])
                    .fold(f64::INFINITY, f64::min);
                assert_eq!(own.energy, lowest, "{what}");
                if lowest == level.energy {
                    assert_eq!(own.states.len(), level.states.len(), "{what}");
                    for ((one, state), (b, expected)) in own.states.iter().zip(&level.states) {
                        assert_eq!(held[*one], *b, "{what}");
                        assert_eq!(state, expected, "{what}, the block {b}");
                    }
                } else {
                    // the level of the lowest block of the shard has as
                    // many states on the same blocks as a list of their own
                    let listed: Vec<BlockBasis> = held.iter().map(|&b| blocks[b].clone()).collect();
                    let fresh = diagonalize_lowest(&h, &space, &listed, &opts).expect("fresh");
                    let fresh = fresh.ground_level(&h, 1e-8).expect("level");
                    assert_eq!(fresh.energy, own.energy, "{what}");
                    assert_eq!(fresh.states.len(), own.states.len(), "{what}");
                }
            }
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
        let opts = LanczosOpts::default();
        let whole = diagonalize_thermal(&h, &space, &blocks, 5.0, 1e-8, 6, &opts).expect("whole");
        let dense: Vec<Vec<f64>> = blocks
            .iter()
            .map(|basis| {
                let mut found = diagonalize(
                    &h,
                    &space,
                    std::slice::from_ref(basis),
                    &DiagOpts::default(),
                )
                .expect("dense");
                found.blocks.remove(0).evals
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
                    &LanczosOpts {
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

    /// A shard without a block gives a spectrum without blocks; a shard
    /// whose blocks are all empty gives their empty pairs, and its
    /// thermal enumeration is refused as that of a list of empty blocks;
    /// a shard built through its fields, without shards or with an index
    /// beyond their number, is refused by both entries.
    #[test]
    fn a_shard_without_a_block_or_a_state() {
        let (space, h, blocks) = sharded_chain();
        let opts = LanczosOpts::default();
        let refused = |found: Result<PartialThermal, Error>, what: &str| match found {
            Err(Error::InvalidInput(message)) => {
                assert!(message.contains("hold no state"), "{what}: {message}")
            }
            other => panic!("{what}: {other:?}"),
        };
        // no block
        let shard = LanczosOpts {
            shard: Some(Shard::new(1, 2).expect("shard")),
            ..opts.clone()
        };
        let none = diagonalize_lowest(&h, &space, &blocks[..1], &shard).expect("lowest");
        assert!(none.blocks.is_empty());
        refused(
            diagonalize_thermal(&h, &space, &blocks[..1], 5.0, 1e-6, 6, &shard),
            "no block",
        );
        // empty blocks alone
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(13)]).expect("sector"));
        assert!(empty.is_empty());
        let listed = [empty.clone(), blocks[0].clone()];
        let shard = LanczosOpts {
            shard: Some(Shard::new(0, 2).expect("shard")),
            ..opts.clone()
        };
        let bare = diagonalize_lowest(&h, &space, &listed, &shard).expect("lowest");
        assert_eq!(bare.blocks.len(), 1);
        assert_eq!(bare.blocks[0].basis, empty);
        assert!(bare.blocks[0].evals.is_empty());
        refused(
            diagonalize_thermal(&h, &space, &listed, 5.0, 1e-6, 6, &shard),
            "empty blocks",
        );
        // shards built through their fields
        for shard in [Shard { index: 0, count: 0 }, Shard { index: 3, count: 2 }] {
            let opts = LanczosOpts {
                shard: Some(shard),
                ..opts.clone()
            };
            let lowest = diagonalize_lowest(&h, &space, &blocks, &opts).map(|_| ());
            let thermal = diagonalize_thermal(&h, &space, &blocks, 5.0, 1e-6, 6, &opts).map(|_| ());
            for (what, found) in [
                ("diagonalize_lowest:", lowest),
                ("diagonalize_thermal:", thermal),
            ] {
                match found {
                    Err(Error::InvalidInput(message)) => {
                        assert!(message.starts_with(what), "{message}");
                        assert!(
                            message.contains(&format!(
                                "the shard {} of {} shards",
                                shard.index, shard.count
                            )),
                            "{message}"
                        );
                    }
                    other => panic!("{what}: {other:?}"),
                }
            }
        }
    }

    /// The shards of projected blocks: a momentum block of `(3, 3)` on
    /// the 6-site ring held as orbits, the singlets of the same sector
    /// held as a dense transform, and the Fock sector `(3, 2)`: the
    /// spectra of the two shards, set side by side, are the spectrum
    /// without shards, bit for bit.
    #[test]
    fn the_shards_of_projected_blocks_are_the_whole() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let momentum =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        let singlets =
            build_blocks(space, h, &symmetries, &[Method::Numbers, Method::Su2]).expect("blocks");
        let blocks = vec![
            BlockBasis::Fock(
                Sector::new(space, &[Charge::NUp(3), Charge::NDown(2)]).expect("sector"),
            ),
            BlockBasis::Projected(momentum.projection(1).expect("projection")),
            singlets
                .iter()
                .find(|block| block.len() == 175)
                .cloned()
                .expect("the singlets"),
        ];
        let BlockBasis::Projected(orbits) = &blocks[1] else {
            panic!("a projected block");
        };
        assert!(matches!(orbits.kind(), Kind::Orbits(_)));
        let BlockBasis::Projected(dense) = &blocks[2] else {
            panic!("a projected block");
        };
        assert!(matches!(dense.kind(), Kind::Dense(_)));
        let opts = LanczosOpts {
            n_eigen: 3,
            ..LanczosOpts::default()
        };
        let whole = diagonalize_lowest(h, space, &blocks, &opts).expect("whole");
        for index in 0..2 {
            let part = diagonalize_lowest(
                h,
                space,
                &blocks,
                &LanczosOpts {
                    shard: Some(Shard::new(index, 2).expect("shard")),
                    ..opts.clone()
                },
            )
            .expect("part");
            let held = held_of(blocks.len(), index, 2);
            assert_eq!(part.blocks.len(), held.len());
            for (one, &b) in part.blocks.iter().zip(&held) {
                same_pairs(one, &whole.blocks[b], "the projected blocks");
            }
        }
    }
}
