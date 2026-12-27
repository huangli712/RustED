//
// Project : RustED (风荷)
// File    : src/thermal/tpq_block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the propagation of the start vectors of one Fock block by
//           the exponential of its Hamiltonian, for the canonical thermal
//           pure quantum states
//

use std::mem::size_of;

use fir::complex::Complex;

use fir::linalg::{slice_dotc, slice_normalize};

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::{LanczosBasis, Product, Tridiagonal};
use crate::operators::Expr;
use crate::sampling::StartKind;
use crate::thermal::basis_storage::BasisStorage;
use crate::thermal::block_operators::BlockOperators;
use crate::thermal::draw::Draw;
use crate::thermal::draw_plan::{DrawPlan, Temperatures};
use crate::thermal::tpq_types::{TpqOpts, TpqState};

use crate::krylov::{tridiagonalize, tridiagonalize_free};
use crate::sampling::gaussian_start;
use crate::thermal::draw_block::{admit_draws, draw_all, refused};
use crate::thermal::draw_plan::samples_of;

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
    pub(super) limits: MemoryLimits,
}

/// What a block adds to the sums: its start vectors and, for the one
/// kept, its states.
pub(super) struct TpqBlock {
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

/// The spectral measure of a Krylov space: the Ritz values and the
/// weights, whose sum is the squared norm of the start vector.
type Measure = (Vec<f64>, Vec<f64>);

/// The start vector `r` of the block `b`: the unit vector `r` of the
/// block for `StartKind::Basis`, a Gaussian one otherwise.
fn gaussian_or_basis_start(
    kind: StartKind,
    dim: usize,
    seed: u64,
    b: usize,
    r: usize,
) -> Vec<Complex> {
    match kind {
        StartKind::Random => gaussian_start(seed, b, r, dim, &[]),
        StartKind::Basis => {
            let mut v = vec![Complex::ZERO; dim];
            v[r] = Complex::ONE;
            v
        }
    }
}

/// The spectral measure of the Krylov basis kept and, when `needed`, the
/// vectors `|v_r> = e^{-beta (H - shift) / 2} |r>` for every inverse
/// temperature, from one eigendecomposition.
///
/// # Errors
/// Returns the errors of `eigh`.
fn on_basis(
    space: &LanczosBasis,
    needed: bool,
    halves: &[f64],
) -> Result<(Measure, Vec<Vec<Complex>>), Error> {
    let measure = space.spectral_measure()?;
    if !needed {
        return Ok((measure, Vec::new()));
    }
    let psis = space.exp_minus(halves, measure.0[0])?;
    Ok((measure, psis))
}

/// The spectral measure of the recurrence without its basis and, when
/// `needed`, the vectors `|v_r>`: the second pass regenerates the vectors
/// with the `matvec` product of the first pass.
///
/// # Errors
/// Returns the errors of `eigh` and of `matvec`.
fn without_basis(
    space: &Tridiagonal,
    needed: bool,
    dim: usize,
    matvec: &Product,
    start: &[Complex],
    halves: &[f64],
) -> Result<(Measure, Vec<Vec<Complex>>), Error> {
    let measure = space.spectral_measure()?;
    if !needed {
        return Ok((measure, Vec::new()));
    }
    let psis = space.exp_minus(dim, matvec, start, halves, measure.0[0])?;
    Ok((measure, psis))
}

/// What the start vector `start` of a block adds on the `path`, and its
/// states of unit norm at every inverse temperature when it is the kept
/// one: one tridiagonalization of at most `krylov` vectors, whose
/// spectral measure gives the partition function and the first two
/// moments of the energy at every inverse temperature, on the scale of
/// the shift, and whose eigendecomposition the vectors `|v_r>` for the
/// observables and for `keep`.
///
/// # Errors
/// Returns the errors of `tridiagonalize` or of `tridiagonalize_free`,
/// of `eigh` and of the products.
fn draw_tpq(
    action: &Action,
    ops: &[Action],
    start: &[Complex],
    krylov: usize,
    temperatures: &Temperatures<'_>,
    path: BasisStorage,
    keep: bool,
) -> Result<(Draw, Option<Vec<TpqState>>), Error> {
    let Temperatures { betas, halves } = *temperatures;
    let dim = action.dim();
    let matvec = |x: &[Complex]| action.apply(x);
    // the vectors `|v_r>` are for the observables and for the kept state
    let needed = keep || !ops.is_empty();
    let ((values, weights), psis) = match path {
        BasisStorage::Basis => on_basis(
            &tridiagonalize(dim, &matvec, start, krylov)?,
            needed,
            halves,
        )?,
        BasisStorage::Free => without_basis(
            &tridiagonalize_free(dim, &matvec, start, krylov)?,
            needed,
            dim,
            &matvec,
            start,
            halves,
        )?,
    };
    let shift = values[0];
    let mut rows = Vec::with_capacity(betas.len());
    for (j, &beta) in betas.iter().enumerate() {
        // the partition function and the first two moments of the energy,
        // that of `H` itself, from the spectral measure
        let (mut z, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
        for (&theta, &weight) in values.iter().zip(&weights) {
            let boltzmann = weight * (-beta * (theta - shift)).exp();
            z += boltzmann;
            a += theta * boltzmann;
            b += theta * theta * boltzmann;
        }
        let mut row = Vec::with_capacity(4 + ops.len());
        row.extend([z, a, b]);
        if let Some(psi) = psis.get(j) {
            for op in ops {
                row.push(slice_dotc(psi, &op.apply(psi)?).re);
            }
        }
        row.push(0.0);
        rows.push(row);
    }
    let states = keep.then(|| {
        psis.iter()
            .map(|psi| {
                let mut vector = psi.clone();
                slice_normalize(&mut vector);
                TpqState { vector, shift }
            })
            .collect()
    });
    Ok((Draw { shift, rows }, states))
}

/// The block `basis` at the position `b` of the list: the operators built
/// one at a time, each within what the call holds already (`held`), their
/// bytes charged while the block lasts; the start vectors taken once
/// their records, the rows of the reduction and one sample fit beside the
/// operators and what is kept; `kept` the number of the start vector
/// whose states are kept in this block, when there is one.
///
/// # Errors
/// Returns the errors of `canonical_tpq`.
pub(super) fn take_block_tpq(
    call: &TpqCall<'_>,
    basis: &BlockBasis,
    b: usize,
    kept: Option<usize>,
    temperatures: &Temperatures<'_>,
    held: &mut MemoryUsage,
) -> Result<TpqBlock, Error> {
    let TpqCall {
        h,
        space,
        observables,
        opts,
        limits,
    } = *call;
    let betas = temperatures.betas.len();
    // the Hamiltonian, then the observables, one at a time
    let operators =
        BlockOperators::build(space, h, observables, basis, held, limits, |o, error| {
            refused("canonical_tpq", o, b, error)
        })?;
    let action = &operators.action;
    let ops = &operators.ops;

    let dim = action.dim();
    let count = samples_of(dim, opts.start, opts.samples);
    let krylov = opts.krylov.min(dim);
    // the states of the kept start vector are one image more
    let images = observables.len() + usize::from(kept.is_some());
    let (path, at_once, records) = admit_draws(
        held,
        action,
        DrawPlan {
            dim,
            krylov,
            betas,
            observables: observables.len(),
            images,
            samples: count,
        },
        opts.budget,
        limits,
    )?;
    let one = |r: usize| {
        let start = gaussian_or_basis_start(opts.start, dim, opts.seed, b, r);
        draw_tpq(
            action,
            ops,
            &start,
            krylov,
            temperatures,
            path,
            Some(r) == kept,
        )
    };
    let taken = draw_all(action, count, at_once, one)?;
    held.kept += records;
    let mut draws = Vec::with_capacity(count);
    let mut states = None;
    for (draw, kept_states) in taken {
        draws.push(draw);
        if let Some(found) = kept_states {
            states = Some(found);
        }
    }
    // the states of the kept start vector are kept for the result
    held.kept += states
        .iter()
        .flat_map(|states| states.iter())
        .map(|state| {
            state.vector.capacity() * size_of::<Complex>()
                + size_of::<Vec<Complex>>()
                + size_of::<TpqState>()
        })
        .fold(0usize, usize::saturating_add);
    // the operators of the block go with the block
    operators.release(held);
    Ok(TpqBlock {
        b,
        dim,
        draws,
        states,
    })
}
