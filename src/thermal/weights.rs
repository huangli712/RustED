//
// Project : RustED (风荷)
// File    : src/thermal/weights.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : shifted Boltzmann weights and cumulative trace masks
//

use crate::diagonalization::Diagonalized;
use crate::error::Error;

/// The weights of the eigenstates and their original normalization.
#[derive(Clone, Debug)]
pub(super) struct ThermalWeights {
    /// `e^{-beta (E_n - E_min)}` per block, zero for masked states.
    pub(super) rows: Vec<Vec<f64>>,

    /// A masked state is no longer a trace origin.
    pub(super) masked: Vec<Vec<bool>>,

    /// The partition sum before any masking.
    pub(super) z_shift: f64,

    /// The unnormalized mass removed by all cuts so far.
    omitted: f64,
}

impl ThermalWeights {
    /// Form the weights before any masking.
    pub(super) fn new(diag: &Diagonalized, beta: f64) -> Result<Self, Error> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "ThermalState::new: beta must be finite and non-negative, got {beta}"
            )));
        }
        let rows: Vec<Vec<f64>> = diag
            .blocks()
            .iter()
            .map(|block| {
                block
                    .evals
                    .iter()
                    .map(|e| (-beta * (e - diag.emin)).exp())
                    .collect()
            })
            .collect();
        let z_shift: f64 = rows.iter().flatten().sum();
        if z_shift == 0.0 {
            return Err(Error::InvalidInput(
                "ThermalState::new: the spectrum holds no state".to_owned(),
            ));
        }
        let masked = rows.iter().map(|w| vec![false; w.len()]).collect();
        Ok(Self {
            rows,
            masked,
            z_shift,
            omitted: 0.0,
        })
    }

    /// Extend the mask and return its total fraction of the original sum.
    /// Accumulate removed weights directly: even their sum can be too small
    /// to recover by subtracting the remaining weights from `z_shift`.
    pub(super) fn truncate(&mut self, cutoff: f64) -> Result<f64, Error> {
        if !(0.0..1.0).contains(&cutoff) {
            return Err(Error::InvalidInput(format!(
                "ThermalState::truncate: cutoff must be finite and in [0, 1), got {cutoff}"
            )));
        }
        if cutoff == 0.0 {
            return Ok(self.omitted / self.z_shift);
        }
        let mut kept = false;
        for (weights, masked) in self.rows.iter_mut().zip(&mut self.masked) {
            for (weight, masked) in weights.iter_mut().zip(masked) {
                if *weight / self.z_shift < cutoff {
                    *masked = true;
                    self.omitted += *weight;
                    *weight = 0.0;
                } else {
                    kept = true;
                }
            }
        }
        if !kept {
            return Err(Error::InvalidInput(format!(
                "ThermalState::truncate: the cutoff {cutoff} masks every state"
            )));
        }
        Ok(self.omitted / self.z_shift)
    }
}
