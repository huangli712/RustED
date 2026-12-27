//
// Project : RustED (风荷)
// File    : src/dynamics/thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the correlation functions at a finite temperature: the
//           estimate cut into shards
//

use std::mem::size_of;

use fir::parallel::Shard;

use crate::blocks::BlockBasis;
use crate::budget::MemoryLimits;
use crate::dynamics::DynamicalSpectrum;
use crate::dynamics::merge::DynamicsPart;
use crate::dynamics::sampling::{IndexedSample, SamplingRequest};
use crate::error::Error;
use crate::hilbert::Space;
use crate::lineshape::Broadening;
use crate::operators::Expr;

use crate::budget::VECTOR_BUDGET;

use crate::blocks::check_blocks;
use crate::budget::uncountable;
use crate::dynamics::merge::manifest_of;
use crate::dynamics::reduction::reduce_dynamics;
use crate::dynamics::sampling::take_blocks;
use crate::krylov::check_krylov;
use crate::lineshape::check_broadening;
use crate::spectral::{check_betas, check_frequency};

/// The options of `dynamics_thermal`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsThermalOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,

    /// Start vectors per block. A block of fewer than two gives no
    /// standard error.
    pub samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors of the start vectors handled at the same time, as
    /// `FtlmOpts::budget`.
    pub budget: usize,
}

impl Default for DynamicsThermalOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// twenty start vectors, the seed `1` and the budget of the vectors.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            samples: 20,
            seed: 1,
            budget: VECTOR_BUDGET,
        }
    }
}

impl DynamicsThermalOpts {
    /// Check all inputs before assembling any block of the trace.
    pub(super) fn request<'a>(
        &self,
        caller: &'a str,
        h: &'a Expr,
        space: &'a Space,
        blocks: &[BlockBasis],
        betas: &'a [f64],
        omega: &'a [f64],
    ) -> Result<SamplingRequest<'a>, Error> {
        check_frequency(caller, omega)?;
        check_broadening(caller, self.broadening)?;
        check_krylov(caller, self.krylov)?;
        check_blocks(space, blocks, caller)?;
        let limits = MemoryLimits::new(self.budget)?;
        check_betas(caller, betas)?;
        check_samples(caller, self.samples)?;
        Ok(SamplingRequest {
            caller,
            h,
            space,
            betas,
            omega,
            krylov: self.krylov,
            broadening: self.broadening,
            samples: self.samples,
            headers: blocks
                .len()
                .checked_mul(self.samples)
                .and_then(|n| n.checked_mul(size_of::<IndexedSample>()))
                .ok_or(uncountable(limits.total))?,
            seed: self.seed,
            budget: self.budget,
            limits,
        })
    }
}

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
) -> Result<DynamicalSpectrum, Error> {
    const CALLER: &str = "dynamics_thermal";
    let call = opts.request(CALLER, h, space, blocks, betas, omega)?;
    let samples = take_blocks(&call, blocks, a, b, |_, _| true)?;
    let dims: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
    let gathered: Vec<&IndexedSample> = samples.iter().collect();
    reduce_dynamics(
        CALLER,
        betas,
        omega,
        size_of::<IndexedSample>() * samples.len(),
        call.limits.total,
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
/// vector of are built. Operator storage is chosen against the records of
/// the full trace, even on a shard that skips entire earlier blocks.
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
    let call = opts.request(CALLER, h, space, blocks, betas, omega)?;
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
