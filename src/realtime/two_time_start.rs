//
// Project : RustED (风荷)
// File    : src/realtime/two_time_start.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the initial ensemble of a two-time evolution from TPQ
//           samples, low states or states given by the caller
//

use std::slice::from_ref;

use fir::complex::Complex;

use fir::linalg::slice_norm;
use fir::rng::mix_seed;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::realtime::two_time_request::TwoTimeStart;
use crate::thermal::TpqOpts;

use crate::realtime::two_time_request::NAME;

use crate::diagonalization::diagonalize_thermal;
use crate::sampling::gaussian_start;
use crate::thermal::canonical_tpq;

/// The initial state as the evolution takes it.
pub(super) struct InitialEnsemble {
    /// The states on the block of the state.
    pub(super) states: Vec<Vec<Complex>>,

    /// Their weights, summing to one.
    pub(super) weights: Vec<f64>,

    /// Whether a standard error is taken over the states.
    pub(super) spread: bool,

    /// The bound on the weight the low states omit, zero for the other
    /// initial states.
    pub(super) bound: f64,

    /// Whether `max_states` ended the enumeration of the low states with
    /// states left.
    pub(super) capped: bool,
}

/// The initial state on the block of the state.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an initial state that cannot be
/// taken, and the errors of `canonical_tpq` and of `diagonalize_thermal`.
pub(super) fn taken(
    space: &Space,
    state: &BlockBasis,
    start: &TwoTimeStart<'_>,
    budget: usize,
) -> Result<InitialEnsemble, Error> {
    match start {
        TwoTimeStart::Thermal {
            h0,
            beta,
            samples,
            seed,
            krylov,
        } => {
            if !beta.is_finite() || *beta < 0.0 {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: beta must be finite and non-negative, got {beta}"
                )));
            }
            if *samples == 0 {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: at least one start vector is needed"
                )));
            }
            let mut states = Vec::with_capacity(*samples);
            if *beta == 0.0 {
                // the start vector is the thermal pure quantum state
                for r in 0..*samples {
                    states.push(gaussian_start(*seed, 0, r, state.len(), &[]));
                }
            } else {
                for r in 0..*samples {
                    let opts = TpqOpts {
                        samples: 1,
                        krylov: *krylov,
                        seed: mix_seed(*seed, 0, r),
                        budget,
                        keep: Some((0, 0)),
                        ..TpqOpts::default()
                    };
                    let found = canonical_tpq(h0, space, from_ref(state), &[*beta], &[], &opts)?;
                    states.push(
                        found
                            .states
                            .into_iter()
                            .next()
                            .expect("the kept state")
                            .vector,
                    );
                }
            }
            let weights = vec![1.0 / *samples as f64; *samples];
            Ok(InitialEnsemble {
                states,
                weights,
                spread: *samples > 1,
                bound: 0.0,
                capped: false,
            })
        }
        TwoTimeStart::Low {
            h0,
            beta,
            cutoff,
            max_states,
            eigensolver,
        } => {
            if matches!(state, BlockBasis::Projected(_)) {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: the low states need a Fock sector as the block of the state"
                )));
            }
            let found = diagonalize_thermal(
                h0,
                space,
                from_ref(state),
                *beta,
                *cutoff,
                *max_states,
                eigensolver,
            )?;
            let block = found.blocks.first().ok_or_else(|| {
                Error::InvalidInput(format!(
                    "{NAME}: no state of the block of the state is kept"
                ))
            })?;
            let weights = block
                .evals
                .iter()
                .map(|e| (-*beta * (e - found.emin)).exp() / found.z_kept)
                .collect();
            Ok(InitialEnsemble {
                states: block.evecs.clone(),
                weights,
                spread: false,
                bound: found.bound,
                capped: found.capped,
            })
        }
        TwoTimeStart::States(list) => {
            if list.is_empty() {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: at least one state is needed"
                )));
            }
            let mut total = 0.0;
            for (weight, psi) in list {
                if !weight.is_finite() || *weight < 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: the weights must be finite and non-negative, got {weight}"
                    )));
                }
                if psi.len() != state.len() {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: a state has {} amplitudes for the {} states of the block",
                        psi.len(),
                        state.len()
                    )));
                }
                if psi.iter().any(|z| !z.is_finite()) || slice_norm(psi) == 0.0 {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: every state must be finite and non-zero"
                    )));
                }
                total += weight;
            }
            if !(total.is_finite() && total > 0.0) {
                return Err(Error::InvalidInput(format!(
                    "{NAME}: the weights must sum to a positive number, got {total}"
                )));
            }
            let (weights, states): (Vec<f64>, Vec<Vec<Complex>>) = list
                .iter()
                .map(|(weight, psi)| (weight / total, psi.clone()))
                .unzip();
            Ok(InitialEnsemble {
                states,
                weights,
                spread: false,
                bound: 0.0,
                capped: false,
            })
        }
    }
}
