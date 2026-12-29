//
// Project : RustED (风荷)
// File    : src/diagonalization/partial_spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lowest eigenpairs of a Hamiltonian on Fock blocks: the partial
//           spectrum, its levels and its states
//

use fir::complex::Complex;
use fir::parallel::Shard;

use crate::assembly::Action;
use crate::diagonalization::partial_block::PartialBlock;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::diagonalization::search::SEED;

use crate::diagonalization::search::complete_level;

/// The ground level of a partial spectrum.
#[derive(Clone, Debug)]
pub struct GroundSubspace {
    /// The lowest eigenvalue over the blocks.
    pub energy: f64,

    /// The orthonormal states of the level: the block and the vector in
    /// the basis of the block.
    pub states: Vec<(usize, Vec<Complex>)>,
}

/// The lowest eigenpairs of a Hamiltonian on Fock blocks, found by
/// `diagonalize_lowest`.
#[derive(Clone, Debug)]
pub struct PartialSpectrum {
    /// The space.
    pub space: Space,

    /// The lowest eigenpairs of every block.
    pub blocks: Vec<PartialBlock>,

    /// The options of the single-block searches.
    pub opts: EigensolverOpts,

    /// The original block indices determine the seeds for level completion.
    pub shard: Shard,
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
    pub fn ground_level(&self, h: &Expr, degeneracy: f64) -> Result<GroundSubspace, Error> {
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
        let shard = self.shard;
        let mut states = Vec::new();
        for (local, block) in self.blocks.iter().enumerate() {
            // the position of the block in the complete list the shard
            // was taken of, the seed of the search for its partners: the
            // shard keeps the blocks in their order
            let b = shard
                .index()
                .saturating_add(shard.count().saturating_mul(local));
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
        Ok(GroundSubspace { energy, states })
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
    pub fn expectation(&self, level: &GroundSubspace, op: &Expr) -> Result<Complex, Error> {
        self.expectation_as(level, op, true)
    }

    /// `expectation` with the transition-table representation refused
    /// when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `expectation`.
    pub(super) fn expectation_as(
        &self,
        level: &GroundSubspace,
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
            let action = Action::on_block_with_table(&self.space, op, &block.basis, false, table)?;
            sum += action.quadratic(state)?;
        }
        Ok(sum.scale(1.0 / level.states.len() as f64))
    }
}
