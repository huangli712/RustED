//
// Project : RustED (风荷)
// File    : src/thermal/tpq_types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options, the result and the per-block records of the
//           canonical thermal pure quantum states
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::{Limits, SampleEstimate, StartKind};
use crate::thermal::types::Draw;

use crate::budget::VECTOR_BUDGET;

/// The options of the canonical thermal pure quantum states.
#[derive(Clone, Debug, PartialEq)]
pub struct TpqOpts {
    /// The start vectors: Gaussian ones, or the unit vectors of the basis
    /// of every block, whose sums are the exact traces and carry no
    /// sampling error.
    pub start: StartKind,

    /// Start vectors per block for `StartKind::Random`, ignored for
    /// `StartKind::Basis`. A block of fewer than two gives no standard error:
    /// the accuracy of one random start vector is that of a typical
    /// state, about the width of the spectrum over the square root of the
    /// dimension of the block up to factors that grow with the inverse
    /// temperature, with a probability close to one and not with
    /// certainty.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the states are exact for the dimension of the
    /// block on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The start vector whose states are kept: the position of its block
    /// in the list and its number among the start vectors of the block.
    pub keep: Option<(usize, usize)>,
}

impl Default for TpqOpts {
    /// One Gaussian start vector per block, two hundred Krylov vectors,
    /// the seed `1`, the budget of the vectors, no state kept.
    fn default() -> Self {
        Self {
            start: StartKind::Random,
            samples: 1,
            krylov: 200,
            seed: 1,
            budget: VECTOR_BUDGET,
            keep: None,
        }
    }
}

/// A thermal pure quantum state kept by `canonical_tpq`: a start vector
/// propagated by the exponential of the Hamiltonian at one inverse
/// temperature, of unit norm.
#[derive(Clone, Debug, PartialEq)]
pub struct TpqState {
    /// The state `|v_r> / |v_r>`,
    /// `|v_r> = e^{-beta (H - shift) / 2} |r>`, in the basis of the
    /// block.
    pub vector: Vec<Complex>,

    /// The lowest Ritz value of the Krylov space of the start vector,
    /// `shift`, the reference of the propagation.
    pub shift: f64,
}

/// The thermodynamics by the canonical thermal pure quantum states, at
/// every inverse temperature given.
#[derive(Clone, Debug, PartialEq)]
pub struct Tpq {
    /// The inverse temperatures, in the order given.
    pub beta: Vec<f64>,

    /// `Z e^{beta E_0}`, the partition function on the scale of the
    /// reference energy `E_0`, the lowest Ritz value met.
    pub partition: Vec<SampleEstimate>,

    /// The internal energy `U`.
    pub energy: Vec<SampleEstimate>,

    /// The free energy `F = E_0 - ln Z / beta`.
    pub free: Vec<SampleEstimate>,

    /// The entropy `S = ln Z + beta (U - E_0)`.
    pub entropy: Vec<SampleEstimate>,

    /// The heat capacity `C = beta^2 (<H^2> - U^2)`.
    pub heat: Vec<SampleEstimate>,

    /// `<O>` of every observable at every inverse temperature,
    /// `observables[k][o]`.
    pub observables: Vec<Vec<SampleEstimate>>,

    /// The kept state at every inverse temperature, in their order;
    /// empty without `TpqOpts::keep`.
    pub states: Vec<TpqState>,
}

/// The estimates at one inverse temperature.
pub(super) struct Row {
    /// `Z e^{beta E_0}`.
    pub(super) partition: SampleEstimate,

    /// `U`.
    pub(super) energy: SampleEstimate,

    /// `F`.
    pub(super) free: SampleEstimate,

    /// `S`.
    pub(super) entropy: SampleEstimate,

    /// `C`.
    pub(super) heat: SampleEstimate,

    /// `<O>` of every observable.
    pub(super) observables: Vec<SampleEstimate>,
}

/// What a block adds to the sums: its start vectors and, for the one
/// kept, its states.
pub(super) struct TpqTaken {
    /// The position of the block in the list given.
    pub(super) b: usize,

    /// The states of the block, `D_b`.
    pub(super) dim: usize,

    /// What the start vectors add, in their order.
    pub(super) draws: Vec<Draw>,

    /// The states of the kept start vector at every inverse temperature,
    /// in their order.
    pub(super) states: Option<Vec<TpqState>>,
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct TpqCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a TpqOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,
}

/// Reject unusable options and inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or an inverse temperature that
/// is not usable.
pub(super) fn check_tpq(opts: &TpqOpts, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one inverse temperature is needed".to_owned(),
        ));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta <= 0.0) {
        return Err(Error::InvalidInput(
            "canonical_tpq: the inverse temperatures must be finite and positive".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples == 0 {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one sample is needed".to_owned(),
        ));
    }
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "canonical_tpq: at least one Krylov vector is needed".to_owned(),
        ));
    }
    Ok(())
}
