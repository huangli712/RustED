//
// Project : RustED (风荷)
// File    : src/correlation/dynamics_thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the correlation functions at a finite temperature: the
//           estimate cut into shards
//

use std::mem::size_of;

use fir::parallel::Shard;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::correlation::Dynamics;
use crate::error::Error;
use crate::ops::Expr;

use crate::blocks::check_blocks;

use crate::correlation::dynamics_merge::DynamicsPart;
use crate::correlation::dynamics_sampling::Sample;
use crate::correlation::types::DynamicsThermalOpts;
use crate::sampling::Words;
use crate::sampling::{Call, DynamicsTerminator, Engine, Limits};

use crate::correlation::dynamics_merge::{manifest_of, reduce_dynamics};
use crate::correlation::dynamics_sampling::take_blocks;
use crate::sampling::{check_betas, check_broadening, check_frequency, check_krylov};

/// How `dynamics_merge` names a start vector and its rows.
pub(super) const DYNAMICS_WORDS: Words = Words {
    one: "a start vector",
    rows: "rows",
    row: "a row",
    per: "frequencies",
};

/// The correlation function of the operators `a` and `b` over the states
/// of the `blocks` of `space` at every inverse temperature of `betas` and
/// every frequency of `omega`, in their order, by the finite-temperature
/// Lanczos method in its spectral form:
///
/// `C_ba(omega) = sum_b (D_b / R_b) sum_r sum_{ij} <r|i> <i|b|j~> <j~| a r>
/// e^{-beta (eps_i - s_r)} L_eta(omega - (eps~_j - eps_i)) / Z`,
///
/// with `Z` the same sum without the amplitudes and the Lorentzian, over
/// `R_b` Gaussian start vectors `|r>` of every block; `|i>` the Ritz
/// vectors of the Krylov space of `|r>`, of the energies `eps_i` and
/// `s_r` the lowest of them, `|j~>` those of the Krylov space of
/// `a|r>`, of the energies `eps~_j`, in the block `a` maps the block
/// into. With `b` unset it is `a^dag`: the self-correlation of `a`,
/// `<a^dag a>`, real and positive. With `b` set the function is complex:
/// `value` holds both parts, `error` the larger standard error of the
/// two, and `norm`, the integral of the unbroadened function, its real
/// part alone, as in `dynamics_zero`. A `b` that maps a block elsewhere
/// than `a` adds the denominators of the block alone, the function being
/// zero there. With complete Krylov spaces the integral of the spectrum
/// is `<b a>` over the thermal state; the trace runs over the `blocks`
/// given.
///
/// Every start vector is tridiagonalized once in each of the two
/// blocks, at most `opts.krylov` vectors, and the two bases are kept:
/// there is no path without a stored basis, and no continued fraction is
/// closed: the terminator of `dynamics_zero` has no counterpart here. A
/// block `a` maps to nothing adds its denominators alone. The standard
/// errors are the stratified Jackknife of `ltlm`; a block of fewer than
/// two start vectors gives none. `a` and `b` need not be Hermitian, and
/// no Hermiticity is checked.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses beyond
/// the shard, for no inverse temperature or one that is not finite and
/// non-negative, for a block without a state, no sample, and the errors
/// of the operators;
/// `Error::CapacityExceeded` when the two bases of a sample do not fit
/// `opts.budget`, or a sample beside what the call holds.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsThermalOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_thermal";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts.samples)?;
    let engine = Engine::enumerated(
        opts.krylov,
        opts.broadening,
        DynamicsTerminator::Open,
        opts.budget,
    )
    .sampled(opts.samples, opts.seed);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, b, |_, _| true)?;
    let dims: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
    let gathered: Vec<&Sample> = samples.iter().collect();
    reduce_dynamics(
        CALLER,
        betas,
        omega,
        size_of::<Sample>() * samples.len(),
        limits.total,
        &dims,
        &gathered,
    )
}

/// One shard of `dynamics_thermal`: the start vectors of the `(block,
/// sample)` pairs the `shard` holds among those of the complete input,
/// a block at the position `b` and the start vector number
/// `i` when `shard.holds(b + i)`. Every start vector is that of
/// `dynamics_thermal` for the same `(seed, b, i)`, bit for bit, so that
/// `dynamics_merge` of the parts of every shard gives the estimate of
/// `dynamics_thermal` itself. Only the blocks the shard takes a start
/// vector of are built.
///
/// The part keeps the numerators and the denominators of every start
/// vector it took, their real and their imaginary parts: the caller holds
/// that memory. The parts must come of one pair of operators.
///
/// # Errors
/// Returns the errors of `dynamics_thermal`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsThermalOpts,
    shard: Shard,
) -> Result<DynamicsPart, Error> {
    const CALLER: &str = "dynamics_thermal_part";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts.samples)?;
    let engine = Engine::enumerated(
        opts.krylov,
        opts.broadening,
        DynamicsTerminator::Open,
        opts.budget,
    )
    .sampled(opts.samples, opts.seed);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, b, |b, i| shard.holds(b + i))?;
    Ok(DynamicsPart {
        shard,
        betas: betas.to_vec(),
        omega: omega.to_vec(),
        blocks: manifest_of(blocks, opts.samples),
        samples,
    })
}

/// Refuse a call without start vectors.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when `samples` is zero.
fn check_samples(caller: &str, samples: usize) -> Result<(), Error> {
    if samples == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one sample is needed"
        )));
    }
    Ok(())
}
