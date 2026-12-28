//
// Project : RustED
// File    : src/diagonalization/retention.rs
// Purpose : stopping rules for a thermal trace across all blocks
//

use crate::error::Error;

use crate::diagonalization::search::LEVEL;

use crate::diagonalization::search::shifted;

/// A limit on the entire trace, not on each individual block.
pub(super) struct RetentionRule {
    pub(super) beta: f64,
    pub(super) cutoff: f64,
    pub(super) max_states: usize,
}

impl RetentionRule {
    pub(super) fn check(&self) -> Result<(), Error> {
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: beta must be finite and non-negative, got {}",
                self.beta
            )));
        }
        if !self.cutoff.is_finite() || !(0.0..1.0).contains(&self.cutoff) {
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

    /// A cutoff never discards a partner of a retained level. A hard
    /// state limit can still cut a level, which is reported separately.
    pub(super) fn settled(&self, last: f64, next: f64, omitted: f64, z_kept: f64) -> bool {
        self.cutoff > 0.0
            && next - last > LEVEL * (1.0 + next.abs())
            && omitted <= self.cutoff * z_kept
    }
}

/// The number of levels still missing from a block and a lower estimate
/// of their energy. Keep the latter rather than an underflowed weight so
/// the same retained spectrum can be evaluated at other temperatures.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tail {
    pub(super) count: usize,
    pub(super) energy: f64,
}

pub(super) fn omitted_weight(tails: &[Tail], beta: f64, emin: f64) -> f64 {
    tails
        .iter()
        .filter(|t| t.count != 0)
        .map(|t| shifted(t.count as f64, -beta * (t.energy - emin)))
        .sum()
}
