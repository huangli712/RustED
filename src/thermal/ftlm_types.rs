//
// Project : RustED (风荷)
// File    : src/thermal/ftlm_types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options, the result and what one Fock block contributes
//           to the finite-temperature Lanczos method
//

#[cfg(test)]
use std::cell::RefCell;

use std::mem::size_of;

use fir::parallel::Shard;

use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::sampling::{Limits, Path, SampleEstimate, StartKind};

use crate::budget::VECTOR_BUDGET;

#[cfg(test)]
thread_local! {
    /// The path and the number of samples at a time of every block whose
    /// samples were started, in order, for the tests of the admission.
    pub(super) static DISPATCHED: RefCell<Vec<(Path, usize)>> = const { RefCell::new(Vec::new()) };
}

/// The options of the finite-temperature Lanczos method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FtlmOpts {
    /// Start vectors per block, ignored for `StartKind::Basis`: at least two
    /// for `StartKind::Random`, whose standard errors need them.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the exponentials of the Hamiltonian are exact for
    /// the dimension on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// The start vectors.
    pub start: StartKind,

    /// Seed of the pseudo-random generator of `StartKind::Random`.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time: the Krylov bases are kept when
    /// they fit, otherwise the three-term recurrence without them is used.
    pub budget: usize,
}

impl Default for FtlmOpts {
    fn default() -> Self {
        Self {
            samples: 100,
            krylov: 200,
            start: StartKind::Random,
            seed: 0x2545_F491_4F6C_DD1D,
            budget: VECTOR_BUDGET,
        }
    }
}

/// The thermodynamic sums and the expectation values at one inverse
/// temperature, by `ftlm`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ftlm {
    /// The inverse temperature.
    pub beta: f64,

    /// The lowest Ritz value met, `E_min`, the reference of the shifted
    /// sums.
    pub emin: f64,

    /// `Z e^{beta E_min}`: the partition function on the scale of the
    /// reference.
    pub partition: SampleEstimate,

    /// The internal energy `E = -d ln Z / d beta`.
    pub energy: SampleEstimate,

    /// The free energy `F = -ln Z / beta`; `None` at `beta = 0`.
    pub free: Option<SampleEstimate>,

    /// The entropy `S = ln Z + beta E`, in units of `k_B`.
    pub entropy: SampleEstimate,

    /// The heat capacity `C = beta^2 (<E^2> - <E>^2)`, in units of
    /// `k_B`.
    pub heat: SampleEstimate,

    /// `<O>` of every observable, in the order they are given.
    pub observables: Vec<SampleEstimate>,
}

/// What one start vector `r` adds to the traces, per inverse
/// temperature: `<r| e^{-beta (H - shift)} |r>`, the first two moments of
/// the shifted energy and `<r| O e^{-beta (H - shift)} |r>` per
/// observable, `shift` the lowest Ritz value of the vector.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Contribution {
    /// The lowest Ritz value of the start vector.
    pub(super) shift: f64,

    /// The traces of one inverse temperature per row: the partition
    /// function, the first and the second moment of the energy, then the
    /// observables.
    pub(super) rows: Vec<Vec<f64>>,
}

/// The way a call is run: within the `limits` of the whole call, with
/// the transition-table representation refused when `table` is false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Run {
    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct FtlmCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The inverse temperatures.
    pub(super) betas: &'a [f64],

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a FtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,

    /// Whether the transition-table representation may be chosen.
    pub(super) table: bool,
}

/// The start vectors of a block a run takes: the numbers
/// `first + k * step`, `k = 0..count`, among those of the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Progression {
    /// The smallest number taken.
    pub(super) first: usize,

    /// The step from one number taken to the next.
    pub(super) step: usize,

    /// The number of the start vectors taken.
    pub(super) count: usize,
}

impl Progression {
    /// The `k`-th number taken.
    pub(super) fn at(&self, k: usize) -> usize {
        self.first + k * self.step
    }

    /// The numbers of the start vectors the `shard` takes among the
    /// `count` of the block at the position `b` of the complete list:
    /// those with `(b + i) % shard.count == shard.index`, judged by a
    /// modular addition that cannot overflow.
    pub(super) fn of(b: usize, count: usize, shard: Shard) -> Progression {
        let step = shard.count();
        let first = (shard.index() + step - b % step) % step;
        Progression {
            first,
            step,
            count: if first < count {
                (count - first).div_ceil(step)
            } else {
                0
            },
        }
    }
}

/// The bytes one start vector adds to the contributions kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `3 + observables` numbers.
///
/// Returns `None` when it does not fit a `usize`.
pub(super) fn contribution_bytes(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(3)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Contribution>())
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(test)]
pub(super) fn note(path: Path, at_once: usize) {
    DISPATCHED.with(|dispatched| dispatched.borrow_mut().push((path, at_once)));
}

/// Note the path and the number of samples at a time of a block whose
/// samples start; nothing outside the tests.
#[cfg(not(test))]
pub(super) fn note(_: Path, _: usize) {}

/// Reject unusable options and inverse temperatures.
pub(super) fn check_ftlm(opts: &FtlmOpts, betas: &[f64]) -> Result<(), Error> {
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(
            "ftlm: at least one Krylov vector is needed".to_owned(),
        ));
    }
    if opts.start == StartKind::Random && opts.samples < 2 {
        return Err(Error::InvalidInput(format!(
            "ftlm: at least two samples for the standard errors of StartKind::Random, got {}",
            opts.samples
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(
            "ftlm: the inverse temperatures must be finite and non-negative".to_owned(),
        ));
    }
    Ok(())
}
