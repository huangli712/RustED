//
// Project : RustED (风荷)
// File    : src/realtime/two_time_start.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the initial ensemble of a two-time evolution from TPQ
//           samples, low states or states given by the caller
//

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::realtime::two_time_request::TwoTimeStart;
use crate::thermal::{InitialEnsemble, TpqOpts};

use crate::realtime::two_time_request::NAME;

/// Prepare the admitted state on the first block. The ensemble itself
/// is already charged; `budget` is the remaining preparation workspace.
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
        } => InitialEnsemble::sampled(
            space,
            state,
            h0,
            *beta,
            &TpqOpts {
                samples: *samples,
                krylov: *krylov,
                seed: *seed,
                budget,
                ..TpqOpts::default()
            },
        ),
        TwoTimeStart::Low {
            h0,
            beta,
            cutoff,
            max_states,
            eigensolver,
        } => InitialEnsemble::low(
            space,
            state,
            h0,
            *beta,
            *cutoff,
            *max_states,
            &EigensolverOpts {
                budget: budget.min(eigensolver.budget),
                ..eigensolver.clone()
            },
        ),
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
                let norm = slice_norm(psi);
                if !norm.is_finite() || norm == 0.0 || psi.iter().any(|z| !z.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "{NAME}: every state must have a finite non-zero norm"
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
                without_first: Vec::new(),
                bound: 0.0,
                capped: false,
            })
        }
    }
}
