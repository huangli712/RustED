//
// Project : RustED (风荷)
// File    : src/diagonalization/thermal_spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal state on the lowest eigenpairs of the blocks and its
//           observables
//

use fir::complex::Complex;

use crate::assembly::Action;
use crate::diagonalization::partial_block::PartialBlock;
use crate::diagonalization::retention::Tail;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::diagonalization::retention::omitted_weight;

/// Thermal trace diagnostics on a retained set of eigenstates. The
/// omitted bound assumes each search found the lowest remaining level;
/// it is neither a residual nor a statistical error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalTruncation {
    /// Inverse temperature of this trace.
    pub beta: f64,
    /// Reference energy of the shifted Boltzmann weights.
    pub emin: f64,
    /// Shifted partition sum of the retained states.
    pub z_kept: f64,
    /// Conditional upper bound on omitted weight divided by `z_kept`.
    pub omitted_bound: f64,
    /// Number of retained states over all blocks.
    pub kept_states: usize,
    /// Whether the state limit stopped the underlying search.
    pub capped: bool,
}

/// The thermally relevant eigenpairs of a Hamiltonian on Fock blocks,
/// found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct ThermalSpectrum {
    /// The space.
    pub space: Space,

    /// The kept eigenpairs of every block, ascending in a block, none
    /// in a block without a kept state.
    pub blocks: Vec<PartialBlock>,

    /// The numerical options of the single-block searches.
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

    /// The blocks not reached before the global cutoff or state limit,
    /// each with its lowest probed eigenvalue.
    pub skipped: Vec<(usize, f64)>,

    pub(super) tails: Vec<Tail>,
}

impl ThermalSpectrum {
    /// Reweight both the retained states and the omitted tails at an
    /// inverse temperature already validated by the observable.
    pub(crate) fn truncation_at(&self, beta: f64) -> ThermalTruncation {
        let (z_kept, omitted_bound) = if beta == self.beta {
            (self.z_kept, self.bound)
        } else {
            let z = self
                .blocks
                .iter()
                .flat_map(|b| &b.evals)
                .map(|e| (-beta * (e - self.emin)).exp())
                .sum::<f64>();
            (z, omitted_weight(&self.tails, beta, self.emin) / z)
        };
        ThermalTruncation {
            beta,
            emin: self.emin,
            z_kept,
            omitted_bound,
            kept_states: self.blocks.iter().map(|b| b.evals.len()).sum(),
            capped: self.capped,
        }
    }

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
            let action = Action::on_block_with_table(&self.space, op, &block.basis, false, table)?;
            for (energy, state) in block.evals.iter().zip(&block.evecs) {
                let weight = (-self.beta * (energy - self.emin)).exp();
                sum += action.quadratic(state)?.scale(weight);
            }
        }
        Ok(sum.scale(1.0 / self.z_kept))
    }
}
