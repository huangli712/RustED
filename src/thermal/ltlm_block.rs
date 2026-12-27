//
// Project : RustED (风荷)
// File    : src/thermal/ltlm_block.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the propagation of the start vectors of one Fock block by
//           the exponential of its Hamiltonian, for the low-temperature
//           Lanczos method
//

use std::mem::size_of;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::diagonalization::PartialBlock;
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::{LanczosBasis, Product, Tridiagonal};
use crate::operators::Expr;
use crate::thermal::basis_storage::BasisStorage;
use crate::thermal::block_operators::BlockOperators;
use crate::thermal::draw::Draw;
use crate::thermal::draw_plan::{DrawPlan, Temperatures};
use crate::thermal::ltlm_types::LtlmOpts;

use crate::krylov::{tridiagonalize_deflated, tridiagonalize_free};
use crate::sampling::gaussian_start;
use crate::thermal::draw_block::{admit_draws, draw_all, refused};
use crate::vector::project;

/// The inputs of a call as its blocks are taken one by one.
#[derive(Clone, Copy)]
pub(super) struct LtlmCall<'a> {
    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The observables.
    pub(super) observables: &'a [Expr],

    /// The options.
    pub(super) opts: &'a LtlmOpts,

    /// The limits of the whole call.
    pub(super) limits: MemoryLimits,
}

/// A low state of a block and what it adds to the numerators: its
/// energy, `<v|H|v>`, `<v|H^2|v>` and `<v|O|v>` for every observable.
pub(super) struct LowState {
    /// The energy `E_b k`.
    pub(super) energy: f64,

    /// `<v|H|v>`.
    pub(super) hamiltonian: f64,

    /// `<v|H^2|v>`.
    pub(super) square: f64,

    /// `<v|O|v>` for every observable, in the order they are given.
    pub(super) observables: Vec<f64>,
}

/// What a block adds to the sums: its low states, the number of its
/// other states and what the start vectors taken among them add.
pub(super) struct LtlmBlock {
    /// The low states, in the order the enumeration kept them.
    pub(super) kept: Vec<LowState>,

    /// The states that are no low states, `D_b - M_b`.
    pub(super) complement: usize,

    /// The start vectors, in their order.
    pub(super) draws: Vec<Draw>,
}

/// What the Krylov space of a start vector gives for its rows: the lowest
/// Ritz value, the partition function of the start vector from the
/// spectral measure, and the vectors `|psi>`.
struct PropagatedStart {
    /// The lowest Ritz value, the shift of the rows.
    shift: f64,

    /// `<r| e^{-beta (H - shift)} |r>`, one per inverse temperature.
    traces: Vec<f64>,

    /// `|psi> = e^{-beta (H - shift) / 2} |r>`, one per inverse
    /// temperature.
    psis: Vec<Vec<Complex>>,
}

/// `<r| e^{-beta (H - shift)} |r>` for every inverse temperature, from
/// the spectral measure of the Krylov space of `r`.
fn spectral_traces(values: &[f64], weights: &[f64], betas: &[f64], shift: f64) -> Vec<f64> {
    betas
        .iter()
        .map(|&beta| {
            values
                .iter()
                .zip(weights)
                .map(|(&theta, &weight)| weight * (-beta * (theta - shift)).exp())
                .sum()
        })
        .collect()
}

/// `PropagatedStart` through the Krylov basis kept, deflated from the low
/// states: one eigendecomposition for every inverse temperature.
///
/// # Errors
///
/// Returns the errors of the spectral measure of the Krylov space.
fn from_basis(
    space: &LanczosBasis,
    temperatures: &Temperatures<'_>,
) -> Result<PropagatedStart, Error> {
    let (values, weights) = space.spectral_measure()?;
    let shift = values[0];
    Ok(PropagatedStart {
        traces: spectral_traces(&values, &weights, temperatures.betas, shift),
        psis: space.exp_minus(temperatures.halves, shift)?,
        shift,
    })
}

/// `PropagatedStart` through the recurrence without its basis: the second pass
/// regenerates the vectors with the `deflated` product of the first pass.
///
/// # Errors
///
/// Returns the errors of the spectral measure of the Krylov space.
fn from_recurrence(
    space: &Tridiagonal,
    dim: usize,
    deflated: &Product,
    start: &[Complex],
    temperatures: &Temperatures<'_>,
) -> Result<PropagatedStart, Error> {
    let (values, weights) = space.spectral_measure()?;
    let shift = values[0];
    Ok(PropagatedStart {
        traces: spectral_traces(&values, &weights, temperatures.betas, shift),
        psis: space.exp_minus(dim, deflated, start, temperatures.halves, shift)?,
        shift,
    })
}

/// The rows of the start vector `start` of a block on the `path`: the
/// Krylov space of the complement of the `low` states, at most `krylov`
/// vectors, gives the shift, the partition function and the vectors
/// `|psi>`; the Hamiltonian and the `ops` act on every `|psi>` for the
/// diagonal forms, `<psi|H^2|psi>` being `|H psi|^2`.
///
/// # Errors
/// Returns the errors of `tridiagonalize_deflated` or of
/// `tridiagonalize_free`, of `eigh` and of the products.
fn draw_ltlm(
    action: &Action,
    ops: &[Action],
    low: &[Vec<Complex>],
    start: &[Complex],
    krylov: usize,
    temperatures: &Temperatures<'_>,
    path: BasisStorage,
) -> Result<Draw, Error> {
    let Temperatures { betas, halves: _ } = *temperatures;
    let dim = action.dim();
    // `P H P`, `P` the projector onto the complement of the low states:
    // the product of the path without a stored basis, the same one in its
    // two passes
    let deflated = |x: &[Complex]| -> Result<Vec<Complex>, Error> {
        let mut y = action.apply(x)?;
        project(&mut y, low);
        project(&mut y, low);
        Ok(y)
    };
    let PropagatedStart {
        shift,
        traces,
        psis,
    } = match path {
        BasisStorage::Basis => {
            let matvec = |x: &[Complex]| action.apply(x);
            from_basis(
                &tridiagonalize_deflated(dim, &matvec, start, krylov, low)?,
                temperatures,
            )?
        }
        BasisStorage::Free => from_recurrence(
            &tridiagonalize_free(dim, &deflated, start, krylov)?,
            dim,
            &deflated,
            start,
            temperatures,
        )?,
    };
    let mut rows = Vec::with_capacity(betas.len());
    for (trace, psi) in traces.into_iter().zip(&psis) {
        let acted = action.apply(psi)?;
        let mut row = Vec::with_capacity(4 + ops.len());
        row.extend([
            trace,
            slice_dotc(psi, &acted).re,
            slice_dotc(&acted, &acted).re,
        ]);
        for op in ops {
            row.push(slice_dotc(psi, &op.apply(psi)?).re);
        }
        row.push(0.0);
        rows.push(row);
    }
    Ok(Draw { shift, rows })
}

/// The block `basis` at the position `b` of the list, with the `low`
/// states the enumeration kept in it: the operators built one at a time,
/// each within what the call holds already (`held`), their bytes charged
/// while the block lasts; what the low states add, then the start vectors
/// of the other states, started once their records, the rows of the
/// reduction and one sample fit beside the operators and what is kept.
///
/// # Errors
/// Returns the errors of `ltlm`.
pub(super) fn take_block_ltlm(
    call: &LtlmCall<'_>,
    basis: &BlockBasis,
    low: Option<&PartialBlock>,
    b: usize,
    temperatures: &Temperatures<'_>,
    held: &mut MemoryUsage,
) -> Result<LtlmBlock, Error> {
    let LtlmCall {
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
            refused("ltlm", o, b, error)
        })?;
    let action = &operators.action;
    let ops = &operators.ops;

    // the low states with what they add to the numerators
    let states: &[Vec<Complex>] = low.map_or(&[], |low| &low.evecs);
    let energies: &[f64] = low.map_or(&[], |low| &low.evals);
    let mut kept = Vec::with_capacity(states.len());
    for (&energy, state) in energies.iter().zip(states) {
        let acted = action.apply(state)?;
        let values = ops
            .iter()
            .map(|op| Ok(slice_dotc(state, &op.apply(state)?).re))
            .collect::<Result<Vec<f64>, Error>>()?;
        kept.push(LowState {
            energy,
            hamiltonian: slice_dotc(state, &acted).re,
            square: slice_dotc(&acted, &acted).re,
            observables: values,
        });
    }

    let dim = action.dim();
    let complement = dim - states.len();
    let draws = if complement == 0 {
        Vec::new()
    } else {
        let krylov = opts.krylov.min(complement);
        // the Hamiltonian has its image beside the observables, for the
        // energy: counted as one more of them
        let images = observables.len() + 1;
        let (path, at_once, records) = admit_draws(
            held,
            action,
            DrawPlan {
                dim,
                krylov,
                betas,
                observables: observables.len(),
                images,
                samples: opts.samples,
            },
            opts.budget,
            limits,
        )?;
        let one = |r: usize| {
            draw_ltlm(
                action,
                ops,
                states,
                &gaussian_start(opts.seed, b, r, dim, states),
                krylov,
                temperatures,
                path,
            )
        };
        let draws = draw_all(action, opts.samples, at_once, one)?;
        held.kept += records;
        draws
    };
    // the low states and what they add are kept for the reduction
    held.kept += kept
        .iter()
        .fold(kept.capacity() * size_of::<LowState>(), |bytes, state| {
            bytes + state.observables.capacity() * size_of::<f64>()
        });
    // the operators of the block go with the block
    operators.release(held);
    Ok(LtlmBlock {
        kept,
        complement,
        draws,
    })
}
