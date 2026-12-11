//
// Project : RustED (风荷)
// File    : src/correlation/dynamics.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical correlation functions from the Krylov spaces of
//           the applied operators, at zero and at finite temperature
//

use std::f64::consts::PI;
use std::mem::size_of;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::basis::{BlockBasis, Shard, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::{LanczosOpts, Matrix};
use crate::ops::{Action, Expr};

use crate::capacity::{DENSE_BUDGET, EIGH_COPIES};

use crate::capacity::dense;
use crate::linalg::{inner, tridiagonalize};

use crate::spectrum::{Estimate, Held, Limits};

use super::Broadening;

use crate::spectrum::{
    diagonalize_lowest, diagonalize_thermal, gaussian_start, over, small_problem, stratified,
    uncountable,
};

use super::line;

/// Two eigenvalues of one level when they differ by at most this many
/// times `1 + |E|`: the ground multiplet of `dynamics_zero`.
const DEGENERACY: f64 = 1e-8;

/// The largest fraction of its weight the image of an operator may lose
/// when it is restricted to the block it is taken to.
const LOST: f64 = 1e-8;

/// The terminator of the continued fraction of a diagonal spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Terminator {
    /// None: the fraction ends where the tridiagonalization ended, and
    /// the spectrum is that of the Jacobi matrix of the Krylov space.
    #[default]
    None,

    /// The square root: beyond its last level the fraction is closed as
    /// a semi-infinite chain of the mean diagonal element and the mean
    /// coupling of the last quarter of the Jacobi matrix, not at all
    /// when every coupling there is zero.
    SquareRoot,
}

/// The options of the dynamical correlation functions.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The half width `eta` of the Lorentzian every spectral line is
    /// broadened with, of unit integral.
    pub broadening: f64,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used by `dynamics_zero` and `dynamics_low` when `b` is unset.
    pub terminator: Terminator,

    /// Start vectors per block for `dynamics_thermal`. A block of fewer
    /// than two gives no standard error.
    pub samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors of the start vectors handled at the same time, as
    /// `FtlmOpts::budget`.
    pub budget: usize,

    /// The bound on the omitted weight of the enumeration of
    /// `dynamics_low`, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states `dynamics_low` enumerates.
    pub max_states: usize,

    /// The options of the Lanczos searches of the ground level and of
    /// the low states.
    pub lanczos: LanczosOpts,
}

impl Default for DynamicsOpts {
    /// Three hundred Krylov vectors, the half width `0.1`, no
    /// terminator, twenty start vectors, the seed `1`, the dense budget,
    /// the cutoff `1e-9`, twenty low states and the default options of
    /// the Lanczos searches.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: 0.1,
            terminator: Terminator::None,
            samples: 20,
            seed: 1,
            budget: DENSE_BUDGET,
            cutoff: 1e-9,
            max_states: 20,
            lanczos: LanczosOpts::default(),
        }
    }
}

/// A dynamical correlation function on a grid of frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct Dynamics {
    /// The frequencies, in the order given.
    pub omega: Vec<f64>,

    /// `value[k][w]`: the correlation function of the `k`-th inverse
    /// temperature, one row for `dynamics_zero`, at `omega[w]`.
    pub value: Vec<Vec<Complex>>,

    /// `error[k][w]`: the standard error of `value[k][w]`, zero when no
    /// random start vector enters the trace.
    pub error: Vec<Vec<f64>>,

    /// `norm[k]`: the integral of the unbroadened spectrum of the `k`-th
    /// inverse temperature, `sum_n p_n <n|b a|n>` over the states the
    /// trace runs, with its standard error.
    pub norm: Vec<Estimate>,
}

/// One shard's share of a finite-temperature correlation function, what
/// `dynamics_thermal_part` returns and `dynamics_merge` takes: the
/// shard, the inverse temperatures, the frequencies, the list of every
/// block of the input, and what every start vector the shard took adds,
/// in the order of the blocks and of the start vectors. It is JSON.
///
/// `dynamics_merge` checks that the parts of a run agree on the inverse
/// temperatures, on the frequencies and on the blocks, and that every
/// start vector of every block comes exactly once; that they come of one
/// Hamiltonian, one operator and one seed is for the caller to make
/// sure of.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicsPart {
    /// The shard the part is one of.
    shard: Shard,

    /// The inverse temperatures of the estimate.
    betas: Vec<f64>,

    /// The frequencies of the estimate.
    omega: Vec<f64>,

    /// Every block of the input, in its order.
    blocks: Vec<Manifest>,

    /// What the start vectors of the shard add, by block and by number
    /// of the start vector.
    samples: Vec<Sample>,
}

/// One block of the complete list of the input as every part names it:
/// with the inverse temperatures and the frequencies, the identity of
/// the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Manifest {
    /// The number of the states of the block.
    dim: usize,

    /// The number of the start vectors of the block, none for a block
    /// without a state.
    count: usize,
}

/// What one start vector adds at every inverse temperature, on the scale
/// of its `shift`: per row, the numerators of the correlation function
/// at every frequency, their sum, and the denominator they are divided
/// by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Lines {
    /// The lowest Ritz value of the Krylov space of the start vector.
    shift: f64,

    /// One row per inverse temperature, of `2` numbers more than there
    /// are frequencies.
    rows: Vec<Vec<f64>>,
}

/// One start vector of a sharded estimate, as a part keeps it: the
/// position `b` of its block in the complete list of the blocks, its
/// number `i` among the start vectors of the block, and what it adds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Sample {
    /// The position of the block in the complete list of the blocks.
    b: usize,

    /// The number of the start vector among those of the block.
    i: usize,

    /// The lowest Ritz value of the start vector and what it adds.
    #[serde(flatten)]
    lines: Lines,
}

/// The inputs of a call.
#[derive(Clone, Copy)]
pub(super) struct Call<'a> {
    /// The public function, first in the messages of refusals.
    pub(super) caller: &'a str,

    /// The Hamiltonian.
    pub(super) h: &'a Expr,

    /// The space.
    pub(super) space: &'a Space,

    /// The inverse temperatures, none for `dynamics_zero`.
    pub(super) betas: &'a [f64],

    /// The frequencies.
    pub(super) omega: &'a [f64],

    /// The options.
    pub(super) opts: &'a DynamicsOpts,

    /// The limits of the whole call.
    pub(super) limits: Limits,
}

/// A block with the Hamiltonian on it.
pub(super) struct Place<'a> {
    /// The block.
    pub(super) basis: &'a BlockBasis,

    /// The Hamiltonian on the block.
    pub(super) hamiltonian: Action<'a>,
}

impl Place<'_> {
    /// What the Hamiltonian holds.
    fn bytes(&self) -> usize {
        self.hamiltonian.bytes()
    }
}

/// The blocks of a call with their Hamiltonians, built as the states or
/// the start vectors need them.
pub(super) struct Places<'a> {
    /// The blocks.
    pub(super) blocks: &'a [BlockBasis],

    /// The blocks built so far, by their position.
    pub(super) found: Vec<Option<Place<'a>>>,
}

impl<'a> Places<'a> {
    /// No block built.
    pub(super) fn new(blocks: &'a [BlockBasis]) -> Self {
        Self {
            blocks,
            found: blocks.iter().map(|_| None).collect(),
        }
    }

    /// The block at `b` with its Hamiltonian, built when it is the first
    /// time it is asked for, within what the call holds (`held`).
    ///
    /// # Errors
    ///
    /// Returns the errors of the allowances of the call and of
    /// `Action::on_block_within`.
    pub(super) fn ensure(
        &mut self,
        call: &Call<'_>,
        b: usize,
        held: &mut Held,
    ) -> Result<(), Error> {
        if self.found[b].is_none() {
            let (peak, resident) = held.allowances(call.limits)?;
            let hamiltonian = Action::on_block_within(
                call.space,
                call.h,
                &self.blocks[b],
                true,
                peak,
                resident,
                true,
            )?;
            held.resident += hamiltonian.bytes();
            self.found[b] = Some(Place {
                basis: &self.blocks[b],
                hamiltonian,
            });
        }
        Ok(())
    }

    /// The block at `b` with its Hamiltonian.
    ///
    /// # Errors
    ///
    /// Returns `Error::CapacityExceeded` through `uncountable` when the block
    /// is not held.
    pub(super) fn at(&self, b: usize, limit: usize) -> Result<&Place<'a>, Error> {
        self.found[b].as_ref().ok_or(uncountable(limit))
    }

    /// What the Hamiltonians hold.
    fn bytes(&self) -> usize {
        self.found.iter().flatten().map(Place::bytes).sum()
    }
}

/// How an operator acts from a block.
enum Jump<'a> {
    /// Into the block itself, a Fock sector the operator maps into
    /// itself.
    Within(Action<'a>),

    /// Into the block at the position `to` of the list, through the
    /// transition table between the two sectors.
    Leaves {
        /// The transition table.
        table: Action<'static>,

        /// The position of the target block.
        to: usize,
    },

    /// To nothing: every application vanishes.
    Vanishes,
}

impl Jump<'_> {
    /// The block the operator maps into, the block itself for one it
    /// maps into itself, none when every application vanishes.
    fn target(&self, source: usize) -> Option<usize> {
        match self {
            Jump::Within(_) => Some(source),
            Jump::Leaves { to, .. } => Some(*to),
            Jump::Vanishes => None,
        }
    }

    /// What the operator holds.
    fn bytes(&self) -> usize {
        match self {
            Jump::Within(action) => action.bytes(),
            Jump::Leaves { table, .. } => table.bytes(),
            Jump::Vanishes => 0,
        }
    }

    /// `x` of the source block under the operator, in its target block.
    /// A block that is not a Fock sector gives its vectors lifted by its
    /// Hamiltonian (`source`), and the image of the operator must lie in
    /// the target block: a restriction that loses of its weight is
    /// refused.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` when the image of the operator leaves the
    /// block it is taken to, and the errors of the lifting of the vector, of
    /// the transition table and of the restriction.
    fn apply(
        &self,
        caller: &str,
        x: &[Complex],
        source: Option<&Place<'_>>,
        target: &Place<'_>,
    ) -> Result<Vec<Complex>, Error> {
        match self {
            Jump::Within(action) => action.apply(x),
            Jump::Leaves { table, .. } => {
                let image = match source {
                    Some(source) => table.apply(&source.hamiltonian.lift(x)?)?,
                    None => table.apply(x)?,
                };
                let kept = target.hamiltonian.restrict(&image)?;
                let (whole, part) = (inner(&image, &image).re, inner(&kept, &kept).re);
                if part < (1.0 - LOST) * whole {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: the image of the operator leaves the block it is taken to"
                    )));
                }
                Ok(kept)
            }
            Jump::Vanishes => Ok(vec![Complex::ZERO; target.basis.len()]),
        }
    }
}

/// How `expr` acts from the block at `source` of the `blocks`: into the
/// block itself when the block is a Fock sector the operator maps into
/// itself, otherwise into the smallest block of the list whose sector
/// holds its whole image, through the transition table between the two
/// sectors; to nothing when every application vanishes. An operator
/// whose image is in none of the blocks is refused, as one whose image
/// spreads over several of them.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when the block the operator maps the block
/// `source` into is not among the `blocks`, and the errors of the operator on
/// the block and of the transition table.
fn jump_of<'a>(
    caller: &str,
    space: &'a Space,
    blocks: &'a [BlockBasis],
    source: usize,
    expr: &'a Expr,
    peak: usize,
    resident: usize,
) -> Result<Jump<'a>, Error> {
    let basis = &blocks[source];
    let sector = basis.sector();
    let fock = matches!(basis, BlockBasis::Fock(_));
    // the image of the sector stays in it: the operator is valid too
    let inside = sector.leaking(space, std::slice::from_ref(expr))? == 0;
    if fock && inside {
        return Ok(Jump::Within(Action::on_block_within(
            space, expr, basis, false, peak, resident, true,
        )?));
    }
    // the blocks that may hold the image, the smallest sector first; a
    // block that is no Fock sector may hold the image of its own sector
    let mut candidates: Vec<usize> = (0..blocks.len())
        .filter(|&to| (to != source || !fock) && !blocks[to].is_empty())
        .collect();
    candidates.sort_by_key(|&to| (blocks[to].sector().len(), blocks[to].len(), to));
    for to in candidates {
        match expr.transitions(space, sector, blocks[to].sector(), 0.0) {
            // a term maps outside that block
            Err(Error::InvalidInput(_)) => continue,
            Err(error) => return Err(error),
            Ok(table) if table.is_empty() => return Ok(Jump::Vanishes),
            Ok(table) => {
                return Ok(Jump::Leaves {
                    table: Action::Table {
                        matrix: table.to_csr(blocks[to].sector().len(), sector.len())?,
                        diagonal: OnceLock::new(),
                    },
                    to,
                });
            }
        }
    }
    Err(Error::InvalidInput(format!(
        "{caller}: the block the operator maps the block {source} into is not among the blocks"
    )))
}

/// The jump of the block at `b` as cached, built when it is the first
/// time it is asked for; what it holds is charged to the call.
///
/// # Errors
///
/// Returns the errors of `build` and `Error::CapacityExceeded` through
/// `uncountable` when the jump is not held.
fn cached<'a, 'x>(
    cache: &'x mut [Option<Jump<'a>>],
    b: usize,
    held: &mut Held,
    build: impl FnOnce() -> Result<Jump<'a>, Error>,
) -> Result<&'x Jump<'a>, Error> {
    if cache[b].is_none() {
        let jump = build()?;
        held.resident += jump.bytes();
        cache[b] = Some(jump);
    }
    cache[b]
        .as_ref()
        .ok_or(uncountable(held.kept.saturating_add(1)))
}

/// Reject unusable options and frequencies.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an option or a frequency that is not
/// usable.
fn check(caller: &str, opts: &DynamicsOpts, omega: &[f64]) -> Result<Limits, Error> {
    if omega.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one frequency is needed"
        )));
    }
    if omega.iter().any(|omega| !omega.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the frequencies must be finite"
        )));
    }
    if !opts.broadening.is_finite() || opts.broadening <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the broadening must be finite and positive, got {}",
            opts.broadening
        )));
    }
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one Krylov vector is needed"
        )));
    }
    Limits::new(opts.budget)
}

/// Reject unusable inverse temperatures.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an inverse temperature that is not
/// usable.
fn check_betas(caller: &str, betas: &[f64]) -> Result<(), Error> {
    if betas.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one inverse temperature is needed"
        )));
    }
    if betas.iter().any(|beta| !beta.is_finite() || *beta < 0.0) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the inverse temperatures must be finite and non-negative"
        )));
    }
    Ok(())
}

/// Refuse the shard of the Lanczos options: the ground level and the low
/// states are taken over the whole list.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when the Lanczos options name a shard.
pub(super) fn check_whole(caller: &str, opts: &DynamicsOpts) -> Result<(), Error> {
    if let Some(shard) = &opts.lanczos.shard {
        return Err(Error::InvalidInput(format!(
            "{caller}: the Lanczos options name the shard {} of {}; every block is taken",
            shard.index, shard.count
        )));
    }
    Ok(())
}

/// A number of bytes no `usize` can hold is refused as beyond the
/// `limit`.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` through `uncountable` for a number of
/// bytes no `usize` can hold.
fn counted(limit: usize, bytes: Option<usize>) -> Result<usize, Error> {
    bytes.ok_or(uncountable(limit))
}

/// The bytes one sample holds at its peak: for every Krylov basis, of
/// `krylov` vectors on a block of `dim` states, its vectors and six
/// working ones on the same block, and besides them the small dense
/// problems and what the products lift.
fn peak(bases: &[(usize, usize)], small: usize, lifted: usize) -> Option<usize> {
    let mut peak = small.checked_add(lifted)?;
    for &(krylov, dim) in bases {
        let vectors = (krylov + 6)
            .checked_mul(dim)?
            .checked_mul(size_of::<Complex>())?;
        peak = peak.checked_add(vectors)?;
    }
    Some(peak)
}

/// Admit one sample before anything large is allocated, and give its
/// peak: its Krylov bases must fit the budget of the options, and their
/// vectors with the working ones, the small dense problems and what the
/// products lift must fit the limit of the call.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` when the Krylov bases, the small dense
/// problems or what the products lift do not fit the limit of the call, or
/// through `uncountable` for a number of bytes no `usize` can hold, and the
/// errors of `small_problem` and of `vectors`.
pub(super) fn admitted(
    call: &Call<'_>,
    bases: &[(usize, usize)],
    small: usize,
    lifted: usize,
) -> Result<usize, Error> {
    let limit = call.limits.total;
    let vectors = |krylov: usize, dim: usize| {
        krylov
            .checked_mul(dim)
            .ok_or(uncountable(limit))
            .and_then(|n| {
                n.checked_mul(size_of::<Complex>())
                    .ok_or(uncountable(limit))
            })
    };
    let mut basis = 0usize;
    for &(krylov, dim) in bases {
        small_problem(krylov)?;
        basis = basis
            .checked_add(vectors(krylov, dim)?)
            .ok_or(uncountable(limit))?;
    }
    if basis > call.opts.budget {
        return Err(Error::CapacityExceeded {
            requested: basis,
            limit: call.opts.budget,
        });
    }
    let peak = peak(bases, small, lifted).ok_or(uncountable(limit))?;
    if peak > limit {
        return Err(Error::CapacityExceeded {
            requested: peak,
            limit,
        });
    }
    Ok(peak)
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its rows and their slots.
fn per_sample(omega: usize, betas: usize) -> Option<usize> {
    omega
        .checked_add(2)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Lines>())
}

/// Every block of the input as a part names it.
fn manifest_of(blocks: &[BlockBasis], samples: usize) -> Vec<Manifest> {
    blocks
        .iter()
        .map(|basis| Manifest {
            dim: basis.len(),
            count: if basis.is_empty() { 0 } else { samples },
        })
        .collect()
}

/// The square root of `z` in the right half-plane, the principal one.
fn principal(z: Complex) -> Complex {
    let r = z.abs();
    let re = ((r + z.re) / 2.0).max(0.0).sqrt();
    let im = ((r - z.re) / 2.0).max(0.0).sqrt();
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

/// The centre and the coupling of the square-root terminator: the means
/// of the diagonal elements and of the non-zero couplings of the last
/// quarter of the Jacobi matrix, of all of them below four levels;
/// `None` when every coupling there is zero, an invariant subspace.
fn effective(alphas: &[f64], betas: &[f64]) -> Option<(f64, f64)> {
    let n = alphas.len();
    let from = if n < 4 { 0 } else { n - n.div_ceil(4) };
    let couplings: Vec<f64> = betas[from..]
        .iter()
        .copied()
        .filter(|&beta| beta != 0.0)
        .collect();
    if couplings.is_empty() {
        return None;
    }
    let centre = alphas[from..].iter().sum::<f64>() / (n - from) as f64;
    let coupling = couplings.iter().sum::<f64>() / couplings.len() as f64;
    Some((centre, coupling))
}

/// The continued fraction of the Jacobi matrix of a Krylov space,
/// `G(z) = |v|^2 / (z - a_0 - b_1^2 / (z - a_1 - ... - b_{N-1}^2 /
/// (z - a_{N-1} - b_inf^2 t(z))))`, closed by the `terminator`: with
/// `t(z) = 2 / (E + d)`, `E = z - a_inf` and `d` the product of the
/// principal square roots of `E - 2 b_inf` and `E + 2 b_inf`, the branch
/// continued from the positive infinity; with no terminator at all for
/// `Terminator::None`. The spectrum is `-(1 / pi) Im G(omega + i eta)`.
fn continued(
    alphas: &[f64],
    betas: &[f64],
    weight: f64,
    z: Complex,
    terminator: Terminator,
) -> Complex {
    let Some((&last, before)) = alphas.split_last() else {
        return Complex::ZERO;
    };
    let tail = match terminator {
        Terminator::None => Complex::ZERO,
        Terminator::SquareRoot => match effective(alphas, betas) {
            None => Complex::ZERO,
            Some((centre, coupling)) => {
                let e = z - Complex::from(centre);
                let wide = Complex::from(2.0 * coupling);
                let d = principal(e - wide) * principal(e + wide);
                Complex::from(2.0 * coupling * coupling) / (e + d)
            }
        },
    };
    let mut denominator = z - Complex::from(last) - tail;
    for (&alpha, &beta) in before.iter().zip(betas).rev() {
        denominator = z - Complex::from(alpha) - Complex::from(beta * beta) / denominator;
    }
    Complex::from(weight) / denominator
}

/// The broadened spectrum of one state at every frequency, and the
/// weight of its unbroadened spectrum.
struct Spectrum {
    /// The spectrum at every frequency.
    value: Vec<Complex>,

    /// The integral of the unbroadened spectrum, `<w|v>`.
    weight: Complex,
}

/// The spectrum of the state of energy `energy` whose `v` and `w` are
/// taken in the block of `target`: from the Krylov space of `v` under
/// the Hamiltonian of that block. Without `w` it is the diagonal one,
/// `<v| L_eta(omega - (H - E_n)) |v>`, from the spectral measure of `v`
/// or from its continued fraction closed by the terminator; with `w` the
/// cross one, `<w| L_eta(omega - (H - E_n)) |v>`, from the resolvent
/// between `w` and `v` across the real axis. A vector `v` that is zero
/// gives nothing.
///
/// # Errors
///
/// Returns the errors of `admitted`, of `tridiagonalize`, of the spectral
/// measure and of the eigendecomposition of the Krylov space.
fn spectrum(
    call: &Call<'_>,
    target: &Place<'_>,
    v: &[Complex],
    w: Option<&[Complex]>,
    energy: f64,
) -> Result<Spectrum, Error> {
    let opts = call.opts;
    let dim = target.basis.len();
    let weight = Complex::from(inner(v, v).re.max(0.0));
    let nothing = || Spectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    if weight.re == 0.0 {
        return Ok(nothing());
    }
    let krylov = opts.krylov.min(dim);
    // the basis, its small dense problem and the working vectors:
    // admitted before anything large is allocated
    admitted(
        call,
        &[(krylov, dim)],
        dense(krylov, krylov, EIGH_COPIES + 1),
        target.hamiltonian.lifted_bytes().unwrap_or(0),
    )?;
    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
    let space = tridiagonalize(dim, &matvec, v, krylov)?;
    let lorentz = |x: f64| line(Broadening::Lorentzian(opts.broadening), x);
    let value: Vec<Complex> = match w {
        // the diagonal case
        None => match opts.terminator {
            Terminator::None => {
                let (theta, weights) = space.spectral_measure()?;
                call.omega
                    .iter()
                    .map(|&omega| {
                        Complex::from(
                            theta
                                .iter()
                                .zip(&weights)
                                .map(|(&theta, &mass)| mass * lorentz(omega - (theta - energy)))
                                .sum::<f64>(),
                        )
                    })
                    .collect()
            }
            Terminator::SquareRoot => call
                .omega
                .iter()
                .map(|&omega| {
                    let z = Complex::new(omega + energy, opts.broadening);
                    let g = continued(
                        space.alphas(),
                        space.betas(),
                        weight.re,
                        z,
                        Terminator::SquareRoot,
                    );
                    Complex::from(-g.im / PI)
                })
                .collect(),
        },
        // the cross case: the resolvent between `w` and `v` across the
        // real axis
        Some(w) => {
            let (theta, vectors) = space.eigen()?;
            // `w` on the basis of `v`, then on the Ritz vectors
            let on_basis: Vec<Complex> = space.basis().iter().map(|q| inner(q, w)).collect();
            let on_ritz: Vec<Complex> = (0..theta.len())
                .map(|j| {
                    on_basis
                        .iter()
                        .enumerate()
                        .map(|(k, &p)| p * vectors.get(k, j))
                        .sum()
                })
                .collect();
            let start = space.norm();
            let resolvent = |z: Complex| {
                start
                    * theta
                        .iter()
                        .enumerate()
                        .map(|(j, &theta)| {
                            vectors.get(0, j) * on_ritz[j].conj() / (z - Complex::from(theta))
                        })
                        .sum::<Complex>()
            };
            call.omega
                .iter()
                .map(|&omega| {
                    let real = Complex::new(omega + energy, 0.0);
                    let width = Complex::new(0.0, opts.broadening);
                    (resolvent(real - width) - resolvent(real + width))
                        / Complex::new(0.0, 2.0 * PI)
                })
                .collect()
        }
    };
    Ok(Spectrum {
        value,
        weight: match w {
            None => weight,
            Some(w) => inner(w, v),
        },
    })
}

/// The spectrum of every state of `states`, in their order with its
/// energy: each state is in the block at its position of the `blocks`,
/// `v = a|n>` is taken where `a` maps that block and, when `raised` is
/// given, `w = raised|n>` where it maps the block. A state whose images
/// vanish, or fall in different blocks, adds nothing.
///
/// # Errors
///
/// Returns the errors of the allowances of the call, of `jump_of`, of the
/// places of the blocks, of `Jump::apply` and of `spectrum`.
fn spectra(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    raised: Option<&Expr>,
    states: &[(usize, Vec<Complex>, f64)],
) -> Result<Vec<Spectrum>, Error> {
    let (caller, limits) = (call.caller, call.limits);
    let mut held = Held::default();
    let mut places = Places::new(blocks);
    let mut within: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut across: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut found = Vec::with_capacity(states.len());
    let nothing = || Spectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    for (b, state, energy) in states {
        let (b, energy) = (*b, *energy);
        let (peak, resident) = held.allowances(limits)?;
        let jump = cached(&mut within, b, &mut held, || {
            jump_of(caller, call.space, blocks, b, a, peak, resident)
        })?;
        let Some(to) = jump.target(b) else {
            found.push(nothing());
            continue;
        };
        let lift = match raised {
            None => None,
            Some(raised) => {
                let (peak, resident) = held.allowances(limits)?;
                Some(cached(&mut across, b, &mut held, || {
                    jump_of(caller, call.space, blocks, b, raised, peak, resident)
                })?)
            }
        };
        // the two images must live in the same block: in different
        // blocks the correlation function is zero
        if lift.is_some_and(|lift| lift.target(b) != Some(to)) {
            found.push(nothing());
            continue;
        }
        // the source block needs its Hamiltonian to lift its vectors
        // only when it is no Fock sector
        let lifted = !matches!(blocks[b], BlockBasis::Fock(_));
        if lifted {
            places.ensure(call, b, &mut held)?;
        }
        places.ensure(call, to, &mut held)?;
        let source = if lifted {
            Some(places.at(b, limits.total)?)
        } else {
            None
        };
        let target = places.at(to, limits.total)?;
        let v = jump.apply(caller, state, source, target)?;
        let w = match lift {
            None => None,
            Some(lift) => Some(lift.apply(caller, state, source, target)?),
        };
        found.push(spectrum(call, target, &v, w.as_deref(), energy)?);
    }
    Ok(found)
}

/// What the start vector number `i` of the block `b` adds, for the
/// operator `jump` from the block with its Hamiltonian (`source`) into
/// `target`: two Krylov spaces, that of the start vector and that of its
/// image under the operator, give the numerators and the denominators
/// of the finite-temperature Lanczos method in its spectral form.
///
/// # Errors
///
/// Returns the errors of the two tridiagonalizations, of their
/// eigendecompositions and of `Jump::apply`.
fn sample(
    call: &Call<'_>,
    seed: u64,
    b: usize,
    i: usize,
    source: &Place<'_>,
    jump: &Jump<'_>,
    target: Option<&Place<'_>>,
) -> Result<Lines, Error> {
    let opts = call.opts;
    let lifted = !matches!(source.basis, BlockBasis::Fock(_));
    let dim = source.basis.len();
    let krylov = opts.krylov.min(dim);
    let start = gaussian_start(seed, b, i, dim, &[]);
    let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
    let first = tridiagonalize(dim, &matvec, &start, krylov)?;
    let (eps, vectors) = first.eigen()?;
    let shift = eps[0];
    // the Boltzmann factors of the Ritz states of the start vector at
    // every inverse temperature, `e^{-beta (eps_i - shift)}`, and their
    // weights `|<r|i>|^2` in the partition function of the start vector
    let weights: Vec<Vec<f64>> = call
        .betas
        .iter()
        .map(|&beta| {
            (0..eps.len())
                .map(|k| (-beta * (eps[k] - shift)).exp())
                .collect()
        })
        .collect();
    let populations: Vec<f64> = (0..eps.len())
        .map(|k| vectors.get(0, k).abs_sqr())
        .collect();
    // the amplitude of every pair of Ritz states of the two spaces and
    // the transition between them
    let spectral = match target {
        // the operator maps the block to nothing: the denominators alone
        None => None,
        Some(target) => {
            let v = jump.apply(call.caller, &start, lifted.then_some(source), target)?;
            let norm = inner(&v, &v).re.sqrt();
            if norm == 0.0 {
                None
            } else {
                let wide = opts.krylov.min(target.basis.len());
                let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
                let second = tridiagonalize(target.basis.len(), &matvec, &v, wide)?;
                let (tilde, rotated) = second.eigen()?;
                // the overlap matrix `Q~^dag a Q`
                let mut overlap = Matrix::zeros_shape(wide, first.basis().len());
                for (k, q) in first.basis().iter().enumerate() {
                    let y = jump.apply(call.caller, q, lifted.then_some(source), target)?;
                    for (j, qt) in second.basis().iter().enumerate() {
                        overlap.set(j, k, inner(qt, &y));
                    }
                }
                // `<j~|a|i>` in the coordinates of the Ritz states
                let link = rotated.adjoint().matmul(&overlap).matmul(vectors);
                let mut amplitudes = vec![0.0; first.basis().len() * wide];
                let mut transitions = vec![0.0; first.basis().len() * wide];
                for k in 0..first.basis().len() {
                    for j in 0..wide {
                        // `Re[ <r|i> <i|a^dag|j~> <j~| a r> ]`
                        amplitudes[k * wide + j] = (vectors.get(0, k)
                            * link.get(j, k).conj()
                            * Complex::from(rotated.get(0, j).re * norm))
                        .re;
                        transitions[k * wide + j] = tilde[j] - eps[k];
                    }
                }
                Some((amplitudes, transitions, wide))
            }
        }
    };
    let lorentz = |x: f64| line(Broadening::Lorentzian(opts.broadening), x);
    let width = call.omega.len();
    let mut rows = Vec::with_capacity(weights.len());
    for weights in &weights {
        let mut row = vec![0.0; width + 2];
        for (k, &boltzmann) in weights.iter().enumerate() {
            // the numerators: a line of the amplitude times the Boltzmann
            // factor at every transition, and their sum
            if let Some((amplitudes, transitions, wide)) = &spectral {
                for j in 0..*wide {
                    let value = boltzmann * amplitudes[k * wide + j];
                    if value == 0.0 {
                        continue;
                    }
                    let transition = transitions[k * wide + j];
                    for (x, &omega) in row[..width].iter_mut().zip(call.omega) {
                        *x += value * lorentz(omega - transition);
                    }
                    row[width] += value;
                }
            }
            // the denominator
            row[width + 1] += boltzmann * populations[k];
        }
        rows.push(row);
    }
    Ok(Lines { shift, rows })
}

/// The start vectors of the block `b` at the numbers `numbers` of the
/// `blocks`, taken one sample at a time or as many at a time as the
/// budget holds: the operators built within what the call holds
/// (`held`), the two bases of a sample admitted before they are built.
///
/// # Errors
///
/// Returns the errors of the places of the blocks, of `jump_of`, of `counted`,
/// of `admitted`, of `held.admit` and of `over`.
fn take_block(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    b: usize,
    a: &Expr,
    numbers: &[usize],
    held: &mut Held,
) -> Result<Vec<Lines>, Error> {
    let (caller, opts, limits) = (call.caller, call.opts, call.limits);
    let mut places = Places::new(blocks);
    places.ensure(call, b, held)?;
    // where `a` maps the block
    let (peak, resident) = held.allowances(limits)?;
    let jump = jump_of(caller, call.space, blocks, b, a, peak, resident)?;
    held.resident += jump.bytes();
    let target = jump.target(b);
    // the bases of one sample: one on the source block and, unless the
    // operator maps it to nothing, one on the block it maps it into
    let dim = blocks[b].len();
    let krylov = opts.krylov.min(dim);
    let mut bases = vec![(krylov, dim)];
    let mut small = dense(krylov, krylov, EIGH_COPIES + 1);
    let mut lifted = places
        .at(b, limits.total)?
        .hamiltonian
        .lifted_bytes()
        .unwrap_or(0);
    if let Some(to) = target {
        places.ensure(call, to, held)?;
        let wide = opts.krylov.min(blocks[to].len());
        bases.push((wide, blocks[to].len()));
        // the second eigendecomposition, the overlap matrix, its two
        // products and the amplitudes with the transitions
        let squared = counted(limits.total, wide.checked_mul(wide))?;
        let products = counted(limits.total, squared.checked_add(4 * wide * krylov))?
            .checked_mul(size_of::<Complex>())
            .ok_or(uncountable(limits.total))?;
        small = counted(
            limits.total,
            dense(wide, wide, EIGH_COPIES + 1).checked_add(products),
        )?;
        lifted = lifted.saturating_add(
            places
                .at(to, limits.total)?
                .hamiltonian
                .lifted_bytes()
                .unwrap_or(0),
        );
    }
    let peak = admitted(call, &bases, small, lifted)?;
    let records = per_sample(call.omega.len(), call.betas.len())
        .and_then(|per| per.checked_mul(numbers.len()))
        .ok_or(uncountable(limits.total))?;
    let at_once = held.admit(records, peak, opts.budget, limits)?;
    let source = places.at(b, limits.total)?;
    let place = target.map(|to| places.at(to, limits.total)).transpose()?;
    let one = |n: usize| sample(call, opts.seed, b, numbers[n], source, &jump, place);
    // the product of the rows of a block takes the threads: one start
    // vector at a time, outside the pools of `over`
    let taken = if source.hamiltonian.rows_parallel()
        || place.is_some_and(|place| place.hamiltonian.rows_parallel())
    {
        (0..numbers.len())
            .map(one)
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        over(numbers.len(), at_once, one)?
    };
    held.kept += records;
    held.resident -= jump.bytes() + places.bytes();
    Ok(taken)
}

/// The start vectors of every non-empty block the `keep` names, in the
/// order of the blocks and of their numbers.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` through `uncountable` for a count of
/// samples no `usize` can hold, and the errors of `take_block`.
fn take_blocks(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    keep: impl Fn(usize, usize) -> bool,
) -> Result<Vec<Sample>, Error> {
    let count = blocks.iter().filter(|basis| !basis.is_empty()).count();
    let mut held = Held {
        kept: size_of::<Sample>()
            .checked_mul(count)
            .and_then(|n| n.checked_mul(call.opts.samples))
            .ok_or(uncountable(call.limits.total))?,
        ..Held::default()
    };
    let mut samples = Vec::new();
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let numbers: Vec<usize> = (0..call.opts.samples).filter(|i| keep(b, *i)).collect();
        if numbers.is_empty() {
            continue;
        }
        let lines = take_block(call, blocks, b, a, &numbers, &mut held)?;
        samples.extend(
            numbers
                .into_iter()
                .zip(lines)
                .map(|(i, lines)| Sample { b, i, lines }),
        );
    }
    Ok(samples)
}

/// The correlation function at every inverse temperature from what the
/// start vectors add: every start vector rescaled to the reference
/// energy, the lowest Ritz value met, and weighted by `D_b / R_b`; the
/// ratios of the numerators to the denominators, with the standard
/// errors of the stratified Jackknife over the start vectors. The `held`
/// bytes the call keeps are counted beside the rows of the reduction,
/// one inverse temperature at a time, and the outputs, within the
/// `limit`.
///
/// # Errors
/// Returns `Error::InvalidInput` when no start vector is met, and
/// `Error::CapacityExceeded` when the rows of the reduction and the
/// outputs do not fit beside what is held.
fn reduce(
    caller: &str,
    betas: &[f64],
    omega: &[f64],
    held: usize,
    limit: usize,
    dims: &[usize],
    samples: &[&Sample],
) -> Result<Dynamics, Error> {
    // the reference energy: the lowest Ritz value met
    let e_0 = samples
        .iter()
        .map(|sample| sample.lines.shift)
        .fold(f64::INFINITY, f64::min);
    if !e_0.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the blocks hold no start vector"
        )));
    }
    let width = omega.len();
    // the rows of one inverse temperature, and the outputs
    let row = counted(
        limit,
        width
            .checked_add(2)
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(size_of::<Vec<f64>>() + size_of::<&Sample>())),
    )?;
    let outputs = counted(
        limit,
        width
            .checked_mul(size_of::<Complex>() + size_of::<f64>())
            .and_then(|n| n.checked_add(size_of::<Estimate>()))
            .and_then(|n| n.checked_mul(betas.len())),
    )?;
    let needed = counted(
        limit,
        row.checked_mul(samples.len())
            .and_then(|rows| rows.checked_add(outputs))
            .and_then(|n| n.checked_add(held)),
    )?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    let mut value = Vec::with_capacity(betas.len());
    let mut error = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        // every start vector rescaled to the reference energy, by block
        let mut scaled: Vec<(f64, Vec<Vec<f64>>)> = Vec::new();
        let mut last = usize::MAX;
        for sample in samples {
            let scale = (-beta * (sample.lines.shift - e_0)).exp();
            let row = sample.lines.rows[k]
                .iter()
                .map(|&x| scale * x)
                .collect::<Vec<f64>>();
            if sample.b != last {
                scaled.push((dims[sample.b] as f64, Vec::new()));
                last = sample.b;
            }
            let block = scaled.len() - 1;
            scaled[block].1.push(row);
        }
        let strata: Vec<(f64, &[Vec<f64>])> = scaled
            .iter()
            .map(|(weight, rows)| (*weight, rows.as_slice()))
            .collect();
        let base = vec![0.0; width + 2];
        let mut totals = base.clone();
        for (weight, rows) in &strata {
            for row in rows.iter() {
                for (total, &x) in totals.iter_mut().zip(row.iter()) {
                    *total += weight / rows.len() as f64 * x;
                }
            }
        }
        // the numerators over the denominator
        let z = totals[width + 1];
        let of =
            |t: &[f64]| -> Vec<f64> { t[..=width].iter().map(|&x| x / t[width + 1]).collect() };
        let variances = stratified(&base, &strata, of);
        value.push(
            totals[..width]
                .iter()
                .map(|&x| Complex::from(x / z))
                .collect(),
        );
        error.push(variances[..width].iter().map(|v| v.sqrt()).collect());
        norm.push(Estimate {
            mean: totals[width] / z,
            error: variances[width].sqrt(),
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error,
        norm,
    })
}

/// The dynamical correlation function of the operators `a` and `b` in
/// the ground level of the Hamiltonian `h` on the `blocks` of `space`,
/// at every frequency of `omega`, in their order,
///
/// `C_ba(omega) = sum_n p_n sum_m <n|b|m><m|a|n> L_eta(omega - (E_m - E_n))`,
///
/// over the states `|n>` of the ground level, each with the weight
/// `1 / g`: the level is that of `diagonalize_lowest` and of
/// `PartialSpectrum::ground_level`, the partners of a degenerate level
/// included. Every line is broadened with the Lorentzian `L_eta` of half
/// width `opts.broadening`. With `b` unset it is the self-correlation
/// of `a`, `<a^dag a>`, real and positive; `a` and `b` need not be
/// Hermitian, and no Hermiticity is checked.
///
/// The vector `v_n = a|n>` is taken in the block `a` maps the block of
/// the state into and `w_n = b^dag|n>` where `b` maps it: both blocks
/// must be among the `blocks`. In one block the Krylov space of `v_n`
/// under the Hamiltonian of that block, at most `opts.krylov` vectors,
/// gives the function: from its spectral measure when `b` is unset, or
/// from its continued fraction closed by `opts.terminator`, and from the
/// resolvent between `w_n` and `v_n` across the real axis otherwise. In
/// two different blocks the function is zero, the Hamiltonian mixing no
/// blocks. A vector that is zero adds nothing.
///
/// `norm` is `sum_n p_n <w_n|v_n>`, the integral of the unbroadened
/// spectrum. The errors are zero: no vector is random.
///
/// # Errors
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite, a broadening that is not finite and positive, no Krylov
/// vector, a shard in `opts.lanczos`, a block that an operator maps the
/// block of a state into and that is not among the `blocks`, and the
/// errors of `diagonalize_lowest`, of `PartialSpectrum::ground_level`
/// and of the operators; `Error::CapacityExceeded` when a Krylov basis
/// does not fit `opts.budget`.
pub fn dynamics_zero(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_zero";
    let limits = check(CALLER, opts, omega)?;
    check_whole(CALLER, opts)?;
    // the ground level: every state of it with the weight `1 / g`
    let found = diagonalize_lowest(h, space, blocks, &opts.lanczos)?;
    let level = found.ground_level(h, DEGENERACY)?;
    let energy = level.energy;
    let states: Vec<(usize, Vec<Complex>, f64)> = level
        .states
        .into_iter()
        .map(|(b, state)| (b, state, energy))
        .collect();
    let weight = 1.0 / states.len() as f64;
    let raised = b.map(|b| b.dagger());
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas: &[],
        omega,
        opts,
        limits,
    };
    let spectra = spectra(&call, blocks, a, raised.as_ref(), &states)?;
    let mut value = vec![Complex::ZERO; omega.len()];
    let mut norm = Complex::ZERO;
    for spectrum in &spectra {
        for (x, &y) in value.iter_mut().zip(&spectrum.value) {
            *x += y.scale(weight);
        }
        norm += spectrum.weight.scale(weight);
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value: vec![value],
        error: vec![vec![0.0; omega.len()]],
        norm: vec![Estimate {
            mean: norm.re,
            error: 0.0,
        }],
    })
}

/// The dynamical correlation function of the operators `a` and `b` over
/// the low states of the Hamiltonian `h` on the `blocks` of `space`, at
/// every inverse temperature of `betas` and every frequency of `omega`,
/// in their order: the function of `dynamics_zero` with the states `|n>`
/// the low states `diagonalize_thermal` keeps, at the largest inverse
/// temperature, and the weights
/// `p_n = e^{-beta e_n} / Z_kept`, `e_n` the energy above the lowest
/// one kept. Only the kept subspace is traced: what the enumeration left
/// out is left out, its `bound` telling how much that may weigh.
///
/// The blocks `a` and `b` map a block of the low states into must be
/// among the `blocks`; `norm` is `sum_n p_n <w_n|v_n>`; the errors are
/// zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses, for
/// no inverse temperature or one that is not finite and non-negative,
/// and the errors of `diagonalize_thermal`; `Error::CapacityExceeded`
/// when a Krylov basis does not fit `opts.budget`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_low";
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_whole(CALLER, opts)?;
    // the low states with their energies above the lowest one kept
    let largest = betas.iter().copied().fold(0.0, f64::max);
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        largest,
        opts.cutoff,
        opts.max_states,
        &opts.lanczos,
    )?;
    let states: Vec<(usize, Vec<Complex>, f64)> = found
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .evals
                .iter()
                .zip(&block.evecs)
                .map(move |(&energy, state)| (b, state.clone(), energy))
        })
        .collect();
    let energies: Vec<f64> = found
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    let raised = b.map(|b| b.dagger());
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let spectra = spectra(&call, blocks, a, raised.as_ref(), &states)?;
    // the weights of the low states at every inverse temperature, their
    // energies above the lowest one kept
    let mut value = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for &beta in betas {
        let weights: Vec<f64> = energies
            .iter()
            .map(|energy| (-beta * (energy - found.emin)).exp())
            .collect();
        let kept: f64 = weights.iter().sum();
        let mut at = vec![Complex::ZERO; omega.len()];
        let mut trace = Complex::ZERO;
        for (spectrum, &weight) in spectra.iter().zip(&weights) {
            // the weight of a state over the kept subspace
            for (x, &y) in at.iter_mut().zip(&spectrum.value) {
                *x += y.scale(weight / kept);
            }
            trace += spectrum.weight.scale(weight / kept);
        }
        value.push(at);
        norm.push(Estimate {
            mean: trace.re,
            error: 0.0,
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error: vec![vec![0.0; omega.len()]; betas.len()],
        norm,
    })
}

/// The self-correlation of the operator `a` over the states of the
/// `blocks` of `space` at every inverse temperature of `betas` and every
/// frequency of `omega`, in their order, by the finite-temperature
/// Lanczos method in its spectral form:
///
/// `C_aa(omega) = sum_b (D_b / R_b) sum_r sum_{ij} Re[
/// <r|i> <i|a^dag|j~> <j~| a r> ] e^{-beta (eps_i - s_r)}
/// L_eta(omega - (eps~_j - eps_i)) / Z`,
///
/// with `Z` the same sum without the amplitudes and the Lorentzian, over
/// `R_b` Gaussian start vectors `|r>` of every block; `|i>` the Ritz
/// vectors of the Krylov space of `|r>`, of the energies `eps_i` and
/// `s_r` the lowest of them, `|j~>` those of the Krylov space of
/// `a|r>`, of the energies `eps~_j`, in the block `a` maps the block
/// into. With complete Krylov spaces the integral of the spectrum is
/// `<a^dag a>` over the thermal state, `norm` its estimate; the trace
/// runs over the `blocks` given.
///
/// Every start vector is tridiagonalized once in each of the two
/// blocks, at most `opts.krylov` vectors, and the two bases are kept:
/// there is no path without a stored basis. A block `a` maps to nothing
/// adds its denominators alone. The standard errors are the stratified
/// Jackknife of `ltlm`; a block of fewer than two start vectors gives
/// none. `a` need not be Hermitian, and no Hermiticity is checked.
///
/// # Errors
/// Returns `Error::InvalidInput` for what `dynamics_zero` refuses beyond
/// the shard, for no inverse temperature or one that is not finite and
/// non-negative, no sample, and the errors of the operators;
/// `Error::CapacityExceeded` when the two bases of a sample do not fit
/// `opts.budget`, or a sample beside what the call holds.
pub fn dynamics_thermal(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    omega: &[f64],
    opts: &DynamicsOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_thermal";
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts)?;
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, |_, _| true)?;
    let dims: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
    let gathered: Vec<&Sample> = samples.iter().collect();
    reduce(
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
/// a non-empty block at the position `b` and the start vector number
/// `i` when `shard.holds(b + i)`. Every start vector is that of
/// `dynamics_thermal` for the same `(seed, b, i)`, bit for bit, so that
/// `dynamics_merge` of the parts of every shard gives the estimate of
/// `dynamics_thermal` itself. Only the blocks the shard takes a start
/// vector of are built.
///
/// The part keeps the numerators and the denominators of every start
/// vector it took, and is written as JSON: the caller holds that memory,
/// about three times the data while it is written.
///
/// # Errors
/// Returns `Error::InvalidInput` for a shard without shards or whose
/// index is not below their number, and the errors of
/// `dynamics_thermal`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_thermal_part(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    omega: &[f64],
    opts: &DynamicsOpts,
    shard: Shard,
) -> Result<DynamicsPart, Error> {
    const CALLER: &str = "dynamics_thermal_part";
    if shard.count == 0 || shard.index >= shard.count {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the shard {} of {} shards",
            shard.index, shard.count
        )));
    }
    let limits = check(CALLER, opts, omega)?;
    check_betas(CALLER, betas)?;
    check_samples(CALLER, opts)?;
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts,
        limits,
    };
    let samples = take_blocks(&call, blocks, a, |b, i| shard.holds(b + i))?;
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
fn check_samples(caller: &str, opts: &DynamicsOpts) -> Result<(), Error> {
    if opts.samples == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one sample is needed"
        )));
    }
    Ok(())
}

/// The estimate of `dynamics_thermal` from the `parts` of its shards:
/// the parts checked, spliced back in the order of the blocks and of the
/// start vectors, and summed as `dynamics_thermal` sums them. With the
/// parts of every shard of one call the result is that of the call
/// itself, bit for bit.
///
/// A part is refused, with a message telling what is wrong, when the
/// parts do not agree on the inverse temperatures, on the frequencies or
/// on the blocks of the input, when two parts are the same shard, when
/// the number of a shard is not below their number, when a part holds a
/// start vector outside the list of the blocks or not one of its own
/// shard's, when the start vectors of a block are not all here or come
/// twice, or when what a start vector adds is not a finite row per
/// inverse temperature. The parts must come of one Hamiltonian, one
/// operator and one seed: that is for the caller to make sure of.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, and
/// `Error::CapacityExceeded` when the rows of the reduction of all the
/// parts and the outputs do not fit the dense budget.
pub fn dynamics_merge(parts: &[DynamicsPart]) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_merge";
    let Some(first) = parts.first() else {
        return Err(Error::InvalidInput(format!("{CALLER}: no part to merge")));
    };
    for (k, part) in parts.iter().enumerate() {
        if part.shard.count == 0 || part.shard.index >= part.shard.count {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is the shard {} of {} shards, the index of a shard is \
                 below their number",
                part.shard.index, part.shard.count
            )));
        }
        if part.shard.count != first.shard.count {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is one of {} shards, the first part of {}",
                part.shard.count, first.shard.count
            )));
        }
        let other = if part.betas != first.betas {
            Some("other inverse temperatures than the first part".to_owned())
        } else if part.omega != first.omega {
            Some("other frequencies than the first part".to_owned())
        } else if part.blocks.len() != first.blocks.len() {
            Some(format!(
                "{} blocks against {}",
                part.blocks.len(),
                first.blocks.len()
            ))
        } else {
            part.blocks
                .iter()
                .zip(&first.blocks)
                .enumerate()
                .find(|(_, (one, other))| one != other)
                .map(|(b, (one, other))| {
                    format!(
                        "the block {b} of {} states, {} start vectors against {}, {}",
                        one.dim, one.count, other.dim, other.count
                    )
                })
        };
        if let Some(other) = other {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} was taken on {other}"
            )));
        }
    }
    for (k, part) in parts.iter().enumerate() {
        if parts[..k]
            .iter()
            .any(|other| other.shard.index == part.shard.index)
        {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the part {k} is the shard {} of {} a second time",
                part.shard.index, part.shard.count
            )));
        }
    }
    // the rows of the reduction of all the parts and the outputs: within
    // the dense budget, checked before the samples are read
    let width = first.omega.len();
    let count: usize = parts
        .iter()
        .try_fold(0usize, |n, part| n.checked_add(part.samples.len()))
        .ok_or(uncountable(DENSE_BUDGET))?;
    let reduction = width
        .checked_add(2)
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>() + size_of::<&Sample>()))
        .and_then(|n| n.checked_mul(count))
        .and_then(|n| {
            width
                .checked_mul(size_of::<Complex>() + size_of::<f64>())
                .and_then(|m| m.checked_add(size_of::<Estimate>()))
                .and_then(|m| m.checked_mul(first.betas.len()))
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(uncountable(DENSE_BUDGET))?;
    if reduction > DENSE_BUDGET {
        return Err(Error::CapacityExceeded {
            requested: reduction,
            limit: DENSE_BUDGET,
        });
    }
    for (k, part) in parts.iter().enumerate() {
        for (n, sample) in part.samples.iter().enumerate() {
            // the samples of a part come in the order of the blocks and
            // of the start vectors
            if n > 0 {
                let before = &part.samples[n - 1];
                if before.b > sample.b || (before.b == sample.b && before.i >= sample.i) {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the samples of the part {k} are not in the order of the blocks \
                         and of the start vectors, from the sample {n}"
                    )));
                }
            }
            let Some(block) = part.blocks.get(sample.b) else {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a sample of the block {}, the input has {} \
                     blocks",
                    sample.b,
                    part.blocks.len()
                )));
            };
            if sample.i >= block.count {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds the start vector {} of the block {}, which has \
                     {}",
                    sample.i, sample.b, block.count
                )));
            }
            if !part
                .shard
                .holds(sample.b % part.shard.count + sample.i % part.shard.count)
            {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k}, the shard {} of {}, holds the start vector {} of the \
                     block {}, not one of its own",
                    part.shard.index, part.shard.count, sample.i, sample.b
                )));
            }
            if !sample.lines.shift.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a start vector of the block {} whose Ritz value \
                     is not finite",
                    sample.b
                )));
            }
            if sample.lines.rows.len() != part.betas.len() {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the part {k} holds a start vector of the block {} with {} rows for \
                     {} inverse temperatures",
                    sample.b,
                    sample.lines.rows.len(),
                    part.betas.len()
                )));
            }
            for row in &sample.lines.rows {
                if row.len() != width + 2 {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the part {k} holds a start vector of the block {} with a row of \
                         {} numbers for {} frequencies",
                        sample.b,
                        row.len(),
                        width
                    )));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "{CALLER}: the part {k} holds a start vector of the block {} with a row \
                         that is not finite",
                        sample.b
                    )));
                }
            }
        }
    }
    // every block with start vectors: the samples of the parts put in
    // the order of the numbers of the start vectors, each one exactly
    // once; the blocks whose start vectors are not all here named together
    let mut gathered: Vec<&Sample> = Vec::new();
    let mut missing = Vec::new();
    for (b, block) in first.blocks.iter().enumerate() {
        if block.count == 0 {
            continue;
        }
        let mut merged: Vec<&Sample> = parts
            .iter()
            .flat_map(|part| part.samples.iter().filter(|sample| sample.b == b))
            .collect();
        merged.sort_by_key(|sample| sample.i);
        let numbers: Vec<usize> = merged.iter().map(|sample| sample.i).collect();
        let absent: Vec<usize> = (0..block.count)
            .filter(|i| numbers.binary_search(i).is_err())
            .collect();
        if !absent.is_empty() {
            let told = if absent.len() == block.count {
                ", none of them is here".to_owned()
            } else if absent.len() <= 16 {
                format!(", the numbers {absent:?}")
            } else {
                format!(", the first is {}", absent[0])
            };
            missing.push(format!(
                "the block {b} misses {} of its {} start vectors{told}",
                absent.len(),
                block.count
            ));
        }
        gathered.extend(merged);
    }
    if !missing.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the start vectors are not all here: {}",
            missing.join(", ")
        )));
    }
    let dims: Vec<usize> = first.blocks.iter().map(|block| block.dim).collect();
    reduce(
        CALLER,
        &first.betas,
        &first.omega,
        size_of::<&Sample>(),
        DENSE_BUDGET,
        &dims,
        &gathered,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Projection, Sector};
    use crate::linalg::Krylov;
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Elem, Term};

    use crate::linalg::Matrix;
    use crate::linalg::eigh;
    use crate::models::heisenberg_model;
    use crate::testing::{fock_blocks, hubbard};

    /// The frequencies from `first` to `last` by the step `step`, the
    /// last one included.
    fn grid(first: f64, last: f64, step: f64) -> Vec<f64> {
        let count = ((last - first) / step).round() as usize + 1;
        (0..count).map(|n| first + step * n as f64).collect()
    }

    /// `L_eta(x)`, the Lorentzian of the half width `eta`, of unit
    /// integral.
    fn lorentz(eta: f64, x: f64) -> f64 {
        eta / (PI * (x * x + eta * eta))
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites of the exchange
    /// `1`, open or a `ring`, in the `field` on `S^z`.
    fn chain(sites: usize, field: f64, ring: bool) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..if ring { sites } else { sites - 1 })
                .map(|i| (i, (i + 1) % sites, 1.0, 1.0))
                .collect(),
            field,
        })
        .expect("model")
    }

    /// `S^z` of the site `site`.
    fn sz(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
    }

    /// `S^+` of the site `site`.
    fn splus(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
    }

    /// `S^-` of the site `site`.
    fn sminus(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sminus(FactorId::new(site))])
    }

    /// `S^z_q = sum_j e^{i q j} S^z_j` on the sites `0..sites`.
    fn szq(sites: usize, q: f64) -> Expr {
        Expr::from_terms(
            (0..sites)
                .map(|j| {
                    Term::new(
                        Complex::from_polar(1.0, q * j as f64),
                        vec![Elem::Sz(FactorId::new(j))],
                    )
                })
                .collect(),
        )
    }

    /// `c^dag_{i up} c_{j up} + h.c.`
    fn hopping(i: usize, j: usize) -> Expr {
        let (one, two) = (2 * i, 2 * j);
        Expr::from_terms(vec![
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(one)),
                    Elem::Annihilate(FactorId::new(two)),
                ],
            ),
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(two)),
                    Elem::Annihilate(FactorId::new(one)),
                ],
            ),
        ])
    }

    /// `a x` for the dense `a`.
    fn applied(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|m| (0..a.ncols()).map(|n| a.get(m, n) * x[n]).sum())
            .collect()
    }

    /// The column `k` of the dense `a`.
    fn column(a: &Matrix, k: usize) -> Vec<Complex> {
        (0..a.nrows()).map(|m| a.get(m, k)).collect()
    }

    /// The eigenstates of the Hamiltonian on the Fock `sector`.
    fn eigen(h: &Expr, space: &Space, sector: &Sector) -> (Vec<f64>, Matrix) {
        let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
        let (energies, vectors) = eigh(&dense).expect("eigh");
        (energies, vectors)
    }

    /// The states of the ground level of the Fock `sector`, each with
    /// the weight `1 / g`.
    fn ground(h: &Expr, space: &Space, sector: &Sector) -> Vec<(Sector, Vec<Complex>, f64)> {
        let (energies, vectors) = eigen(h, space, sector);
        let states: Vec<Vec<Complex>> = energies
            .iter()
            .enumerate()
            .filter(|(_, energy)| (**energy - energies[0]).abs() <= 1e-8)
            .map(|(k, _)| column(&vectors, k))
            .collect();
        let weight = 1.0 / states.len() as f64;
        states
            .into_iter()
            .map(|state| (sector.clone(), state, weight))
            .collect()
    }

    /// Every state of the Fock `sector` at the inverse temperature
    /// `beta`, with the weight `e^{-beta (E - E_min)} / Z`.
    fn thermal_states(
        h: &Expr,
        space: &Space,
        sector: &Sector,
        beta: f64,
    ) -> Vec<(Sector, Vec<Complex>, f64)> {
        let (energies, vectors) = eigen(h, space, sector);
        let weights: Vec<f64> = energies
            .iter()
            .map(|energy| (-beta * (energy - energies[0])).exp())
            .collect();
        let kept: f64 = weights.iter().sum();
        energies
            .iter()
            .zip(&weights)
            .enumerate()
            .map(|(n, (_, weight))| (sector.clone(), column(&vectors, n), weight / kept))
            .collect()
    }

    /// Every number of `value` within `tolerance` of `expected`, number
    /// by number.
    fn agree(value: &[Complex], expected: &[Complex], tolerance: f64, what: &str) {
        assert_eq!(value.len(), expected.len(), "{what}: the lengths");
        for (n, (x, y)) in value.iter().zip(expected).enumerate() {
            let missed = (*x - *y).abs();
            assert!(
                missed <= tolerance,
                "{what} at {n}: {x} against {y}, missed {missed:e}"
            );
        }
    }

    /// The explicit Lehmann sum `sum_n p_n sum_m <n|b|m><m|a|n>
    /// L_eta(omega - (E_m - E_n))` over the `states`, each with its
    /// source sector, its vector and its weight, at every frequency of
    /// the `grid` with its broadening: `a` maps the source to the sector
    /// `to_a` and `b` maps `to_b` back to it; by dense matrices.
    fn lehmann(
        h: &Expr,
        a: &Expr,
        b: Option<&Expr>,
        space: &Space,
        states: &[(Sector, Vec<Complex>, f64)],
        targets: (&Sector, &Sector),
        grid: (&[f64], f64),
    ) -> Vec<Complex> {
        let (to_a, to_b) = targets;
        let (omega, eta) = grid;
        let (energies, vectors) = eigen(h, space, to_a);
        let mut found = vec![Complex::ZERO; omega.len()];
        for (source, state, weight) in states {
            // the energy of the state, in its own sector
            let dense = h.assemble(space, source, source, 0.0).expect("assemble");
            let energy = inner(state, &applied(&dense, state)).re;
            // `v = a|n>` on the eigenstates of the target of `a`
            let image = applied(
                &a.assemble(space, source, to_a, 0.0).expect("assemble"),
                state,
            );
            let v: Vec<Complex> = (0..energies.len())
                .map(|m| inner(&column(&vectors, m), &image))
                .collect();
            // `w = b^dag|n>` there: `b` maps `to_b` to the source, its
            // adjoint maps the source to `to_b`
            let raised = match b {
                None => image,
                Some(b) => {
                    let back = b
                        .assemble(space, to_b, source, 0.0)
                        .expect("assemble")
                        .adjoint();
                    applied(&back, state)
                }
            };
            let w: Vec<Complex> = (0..energies.len())
                .map(|m| inner(&column(&vectors, m), &raised))
                .collect();
            for m in 0..energies.len() {
                let strength = Complex::from(*weight) * (w[m].conj() * v[m]);
                for (x, &omega) in found.iter_mut().zip(omega) {
                    *x += strength * Complex::from(lorentz(eta, omega - (energies[m] - energy)));
                }
            }
        }
        found
    }

    /// `sum_j e^{-beta (theta_j - shift)} |j><j|` over the Ritz states
    /// of the Krylov `space`, densely on the states of its block.
    fn projected(space: &Krylov, beta: f64, shift: f64) -> Matrix {
        let (theta, vectors) = space.eigen().expect("eigen");
        let dim = space.basis()[0].len();
        let mut out = Matrix::zeros_shape(dim, dim);
        for (j, &theta) in theta.iter().enumerate() {
            let mut ritz = vec![Complex::ZERO; dim];
            for (n, q) in space.basis().iter().enumerate() {
                let c = vectors.get(n, j);
                for (x, &y) in ritz.iter_mut().zip(q) {
                    *x += c * y;
                }
            }
            let weight = Complex::from((-beta * (theta - shift)).exp());
            for (m, &up) in ritz.iter().enumerate() {
                for (n, &down) in ritz.iter().enumerate() {
                    out.add_to(m, n, weight * up * down.conj());
                }
            }
        }
        out
    }

    /// The peak of the resident set of the process, in bytes.
    fn peak() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .expect("status")
            .lines()
            .find_map(|line| {
                let kilo = line.strip_prefix("VmHWM:")?.trim();
                kilo.split_whitespace()
                    .next()
                    .map(|kb| kb.parse::<u64>().expect("kB") * 1024)
            })
            .expect("VmHWM")
    }

    /// The ground state of the `Sz = 0` sector of the spin-1/2 chain of
    /// ten sites, 252 states, `a = S^z_0` and `b` unset, at the half
    /// width `0.2`: on the complete Krylov space the spectrum is the
    /// explicit Lehmann sum to `1e-10`, on forty vectors within `1e-6`
    /// wherever the spectrum exceeds `1e-3`; `norm` is
    /// `<(S^z_0)^2> = 1 / 4`. Nothing is random and no error is
    /// reported.
    #[test]
    fn the_zero_temperature_spectrum_of_a_site_spin() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 252);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let opts = DynamicsOpts {
            broadening: 0.2,
            ..DynamicsOpts::default()
        };
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &ground(h, space, &sector),
            (&sector, &sector),
            (&omega, opts.broadening),
        );
        for (krylov, tolerance) in [(252, 1e-10), (40, 1e-6)] {
            let opts = DynamicsOpts {
                krylov,
                ..opts.clone()
            };
            let found =
                dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
            assert_eq!(found.omega, omega);
            assert_eq!(found.value.len(), 1);
            assert_eq!(found.error, vec![vec![0.0; omega.len()]]);
            for (n, (x, &y)) in found.value[0].iter().zip(&expected).enumerate() {
                // the forty vectors are judged where there is a spectrum
                if krylov == 40 && y.abs() <= 1e-3 {
                    continue;
                }
                assert!(
                    (*x - y).abs() <= tolerance,
                    "{n}: {x} against {y}, missed {}",
                    (*x - y).abs()
                );
            }
            // a real and positive spectrum
            assert!(found.value[0].iter().all(|x| x.im == 0.0 && x.re >= 0.0));
            assert!(
                (found.norm[0].mean - 0.25).abs() <= 1e-10,
                "{}",
                found.norm[0].mean
            );
            assert_eq!(found.norm[0].error, 0.0);
        }
    }

    /// The continued fraction of the Jacobi matrix of the Krylov space
    /// of `S^z_0|0>` on forty vectors: without a terminator it is the
    /// resolvent of the spectral measure at every point to `1e-12`; with
    /// the square root it falls as `|v|^2 / z` far from the real axis
    /// and takes the upper half-plane into the lower one. The terminator
    /// is the mean of the last quarter of the matrix, of all of it below
    /// four levels, and nothing without a coupling.
    #[test]
    fn the_continued_fraction_and_its_terminator() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        let block = BlockBasis::Fock(sector.clone());
        let states = ground(h, space, &sector);
        let state = &states[0].1;
        // `S^z_0 |0>` and the Krylov space it spans
        let action = Action::on_block(space, &sz(0), &block, false).expect("action");
        let v = action.apply(state).expect("apply");
        let weight = inner(&v, &v).re;
        let hamiltonian = Action::on_block(space, h, &block, true).expect("action");
        let matvec = |x: &[Complex]| hamiltonian.apply(x);
        let krylov = tridiagonalize(sector.len(), &matvec, &v, 40).expect("tridiagonalize");
        assert_eq!(krylov.alphas().len(), 40);
        assert_eq!(krylov.betas().len(), 40);
        assert_eq!(krylov.betas()[39], 0.0);
        assert!((krylov.norm() * krylov.norm() - weight).abs() <= 1e-12 * weight);
        let (theta, masses) = krylov.spectral_measure().expect("spectral measure");
        let resolvent = |z: Complex| {
            theta
                .iter()
                .zip(&masses)
                .map(|(&theta, &mass)| Complex::from(mass) / (z - Complex::from(theta)))
                .sum::<Complex>()
        };
        for z in [
            Complex::new(-4.3, 0.2),
            Complex::new(-4.0, 0.1),
            Complex::new(-3.75, 0.2),
            Complex::new(-2.0, 1.0),
        ] {
            let g = continued(krylov.alphas(), krylov.betas(), weight, z, Terminator::None);
            let expected = resolvent(z);
            assert!(
                (g - expected).abs() <= 1e-12 * expected.abs(),
                "{z}: {g} against {expected}"
            );
        }
        // the square-root terminator
        let z = Complex::new(1.0e8, 0.5e8);
        let g = continued(
            krylov.alphas(),
            krylov.betas(),
            weight,
            z,
            Terminator::SquareRoot,
        );
        let ratio = g * z / Complex::from(weight);
        assert!(
            (ratio - Complex::ONE).abs() <= 1e-6,
            "G z / |v|^2 at {z}: {ratio}"
        );
        for n in -40..=40 {
            for eta in [0.05, 0.2, 1.0] {
                let z = Complex::new(n as f64 / 20.0, eta);
                let g = continued(
                    krylov.alphas(),
                    krylov.betas(),
                    weight,
                    z,
                    Terminator::SquareRoot,
                );
                assert!(g.im <= 1e-12 * g.abs(), "Im G at {z}: {g}");
            }
        }
        // the terminator of a matrix by hand
        let alphas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let betas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0];
        assert_eq!(effective(&alphas, &betas), Some((6.5, 7.0)));
        assert_eq!(
            effective(&[0.0, 1.0, 2.0], &[1.0, 2.0, 0.0]),
            Some((1.0, 1.5))
        );
        assert_eq!(effective(&[0.0], &[0.0]), None);
    }

    /// The ground state of the `Sz = 0` sector of the chain of ten
    /// sites with `a = S^+_0` and `b = S^-_1`: both images fall in the
    /// `Sz = 1` block, which must be among the blocks, and the spectrum
    /// and `norm` are the explicit Lehmann sum to `1e-10`. The
    /// non-Hermitian `S^z_q` at `q = 2 pi / 5` with `b` unset gives its
    /// own correlation `<a^dag a>`. Two images in different blocks give
    /// nothing. A Krylov basis beyond the budget and a target block that
    /// is not in the list are refused.
    #[test]
    fn the_cross_spectrum() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        let odd = Sector::new(space, &[Charge::Sz(2)]).expect("sector");
        let lower = Sector::new(space, &[Charge::Sz(-2)]).expect("sector");
        assert_eq!((even.len(), odd.len(), lower.len()), (252, 210, 210));
        let omega = grid(0.0, 3.0, 0.05);
        let opts = DynamicsOpts {
            krylov: 210,
            broadening: 0.15,
            ..DynamicsOpts::default()
        };
        // `a = S^+_0` and `b = S^-_1`: `w = S^+_1|0>` and `v = S^+_0|0>`
        let blocks = [
            BlockBasis::Fock(even.clone()),
            BlockBasis::Fock(odd.clone()),
        ];
        let found = dynamics_zero(
            h,
            space,
            &blocks,
            &splus(0),
            Some(&sminus(1)),
            &omega,
            &opts,
        )
        .expect("dynamics_zero");
        let expected = lehmann(
            h,
            &splus(0),
            Some(&sminus(1)),
            space,
            &ground(h, space, &even),
            (&odd, &odd),
            (&omega, opts.broadening),
        );
        agree(&found.value[0], &expected, 1e-10, "the cross spectrum");
        assert!(expected.iter().any(|x| x.abs() > 0.1));
        let states = ground(h, space, &even);
        let state = &states[0].1;
        let to_odd = |op: &Expr| op.assemble(space, &even, &odd, 0.0).expect("assemble");
        let v = applied(&to_odd(&splus(0)), state);
        let w = applied(&to_odd(&splus(1)), state);
        assert!(
            (found.norm[0].mean - inner(&w, &v).re).abs() <= 1e-10,
            "{} against {}",
            found.norm[0].mean,
            inner(&w, &v).re
        );

        // `S^z_q` is not Hermitian: `b` unset is `<a^dag a>`
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = szq(10, 2.0 * PI / 5.0);
        let opts = DynamicsOpts {
            krylov: 252,
            ..opts.clone()
        };
        let found =
            dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &ground(h, space, &even),
            (&even, &even),
            (&omega, opts.broadening),
        );
        agree(
            &found.value[0],
            &expected,
            1e-10,
            "the correlation of S^z_q",
        );
        let dense = a.assemble(space, &even, &even, 0.0).expect("assemble");
        let norm = inner(state, &applied(&dense.adjoint(), &applied(&dense, state))).re;
        assert!((found.norm[0].mean - norm).abs() <= 1e-10);

        // the two images in two different blocks: nothing at all
        let blocks = [even.clone(), odd.clone(), lower.clone()].map(BlockBasis::Fock);
        let found = dynamics_zero(h, space, &blocks, &splus(0), Some(&splus(1)), &omega, &opts)
            .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| *x == Complex::ZERO));
        assert_eq!(found.norm[0].mean, 0.0);

        // the target block not in the list
        let blocks = [BlockBasis::Fock(even.clone())];
        let refused =
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts).expect_err("refused");
        assert!(
            matches!(
                &refused,
                Error::InvalidInput(message) if message
                    == "dynamics_zero: the block the operator maps the block 0 into is not among \
                        the blocks"
            ),
            "{refused:?}"
        );

        // a Krylov basis beyond the budget
        let blocks = [
            BlockBasis::Fock(even.clone()),
            BlockBasis::Fock(odd.clone()),
        ];
        let refused = dynamics_zero(
            h,
            space,
            &blocks,
            &splus(0),
            None,
            &omega,
            &DynamicsOpts {
                budget: 8,
                ..opts.clone()
            },
        )
        .expect_err("refused");
        assert!(
            matches!(
                refused,
                Error::CapacityExceeded { requested, limit }
                    if requested == 210 * 210 * 16 && limit == 8
            ),
            "{refused:?}"
        );
    }

    /// The low states: on the chain of ten sites, where three states
    /// carry the weight at `beta = 50`, `dynamics_low` is
    /// `dynamics_zero` within `1e-8`. On the Hubbard dimer, whose first
    /// excitation lies `1.53` above the ground state, at `beta = 2` with
    /// the cutoff `0` every one of the sixteen states is kept and the
    /// function is the thermal average over them to `1e-10`.
    #[test]
    fn the_low_states() {
        // the chain of ten sites: 252 states, more than the limit of the
        // states kept, so the rule of the weight decides
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let omega = grid(-1.0, 2.0, 0.05);
        let opts = DynamicsOpts {
            krylov: sector.len(),
            broadening: 0.2,
            ..DynamicsOpts::default()
        };
        let zero =
            dynamics_zero(h, space, &blocks, &sz(0), None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(h, space, &blocks, &[50.0], &sz(0), None, &omega, &opts)
            .expect("dynamics_low");
        agree(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the chain at beta = 50",
        );
        assert!((low.norm[0].mean - zero.norm[0].mean).abs() <= 1e-8);

        // the Hubbard dimer: sixteen states
        let (space, h) = hubbard(2, 2.0, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let a = hopping(0, 1);
        let omega = grid(-2.0, 2.0, 0.05);
        let opts = DynamicsOpts {
            krylov: 16,
            broadening: 0.1,
            ..DynamicsOpts::default()
        };
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(&h, &space, &blocks, &[50.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the dimer at beta = 50",
        );
        assert!((low.norm[0].mean - zero.norm[0].mean).abs() <= 1e-8);

        let whole = Sector::new(&space, &[]).expect("sector");
        assert_eq!(whole.len(), 16);
        let expected = lehmann(
            &h,
            &a,
            None,
            &space,
            &thermal_states(&h, &space, &whole, 2.0),
            (&whole, &whole),
            (&omega, opts.broadening),
        );
        let opts = DynamicsOpts {
            cutoff: 0.0,
            ..opts.clone()
        };
        let low = dynamics_low(&h, &space, &blocks, &[2.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree(
            &low.value[0],
            &expected,
            1e-10,
            "the thermal average at beta = 2",
        );
        let dense = a.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let squared = dense.matmul(&dense);
        let norm: f64 = thermal_states(&h, &space, &whole, 2.0)
            .iter()
            .map(|(_, state, weight)| weight * inner(state, &applied(&squared, state)).re)
            .sum();
        assert!(
            (low.norm[0].mean - norm).abs() <= 1e-10,
            "{} against {norm}",
            low.norm[0].mean
        );
    }

    /// The Hubbard atom at half filling has a twofold degenerate ground
    /// level: `a = n_up` maps one of its states onto itself and the
    /// other to nothing, so the trace over the level, each state with
    /// the weight `1 / 2`, is a line of weight `1 / 2` at zero
    /// frequency: by `dynamics_zero`, and by `dynamics_low` at `beta =
    /// 50`, where the other blocks are skipped.
    #[test]
    fn the_ground_level_is_traced_over_its_states() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let a = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let omega = grid(-1.0, 1.0, 0.05);
        let opts = DynamicsOpts::default();
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let expected: Vec<Complex> = omega
            .iter()
            .map(|&omega| Complex::from(0.5 * lorentz(opts.broadening, omega)))
            .collect();
        agree(&zero.value[0], &expected, 1e-12, "the line of weight 1 / 2");
        assert_eq!(zero.norm[0].mean, 0.5);
        let low = dynamics_low(&h, &space, &blocks, &[50.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree(
            &low.value[0],
            &zero.value[0],
            1e-10,
            "the low states at beta = 50",
        );
        assert!((low.norm[0].mean - 0.5).abs() <= 1e-10);
    }

    /// The `Sz = 0` sector of the chain of eight sites, 70 states, with
    /// `a = S^z_0` at `beta = 2` on the complete Krylov space, where what
    /// a start vector adds is exact: with 32 start vectors the spectrum
    /// is the explicit thermal Lehmann sum within three standard errors
    /// at every frequency, and `norm` is `<a^2> = 1 / 4` within three
    /// errors and `1e-12`; with eight start vectors in two shards the
    /// merge is the call itself, and through JSON within `1e-12`; a
    /// start vector of thirty vectors gives the numerator and the
    /// denominator of its two Krylov spaces, computed densely, to
    /// `1e-10`; with `a` the identity `norm` is `1`.
    #[test]
    fn the_thermal_spectrum() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let opts = DynamicsOpts {
            krylov: 70,
            broadening: 0.2,
            samples: 32,
            ..DynamicsOpts::default()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        assert_eq!(found.omega, omega);
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, opts.broadening),
        );
        assert_eq!(found.value.len(), 1);
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            let missed = (*x - *y).abs();
            assert!(
                missed <= 3.0 * bar,
                "at {n}: {x} against {y}, missed {missed:e}, the bar {bar}"
            );
        }
        assert!(found.error[0].iter().all(|&error| error > 0.0));
        assert!(
            (found.norm[0].mean - 0.25).abs() <= 3.0 * found.norm[0].error,
            "{} +- {}",
            found.norm[0].mean,
            found.norm[0].error
        );
        assert!((found.norm[0].mean - 0.25).abs() <= 1e-12);

        // eight start vectors in two shards: the merge is the call itself
        let opts = DynamicsOpts {
            samples: 8,
            ..opts.clone()
        };
        let whole = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        let first = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(0, 2).expect("shard"),
        )
        .expect("part");
        let second = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(1, 2).expect("shard"),
        )
        .expect("part");
        assert_eq!(first.samples.len(), 4);
        assert_eq!(second.samples.len(), 4);
        let merged = dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        assert_eq!(merged, whole);
        // and through JSON, both parts of it: a number read back need not
        // be the one written to the last bit
        let through = |part: &DynamicsPart| {
            let text = serde_json::to_string(part).expect("json");
            serde_json::from_str(&text).expect("json")
        };
        let from_json = dynamics_merge(&[through(&first), through(&second)]).expect("merge");
        agree(
            &from_json.value[0],
            &whole.value[0],
            1e-12,
            "the spectrum through JSON",
        );
        assert!((from_json.norm[0].mean - whole.norm[0].mean).abs() <= 1e-12);

        // one start vector of thirty vectors: its numerator and its
        // denominator are those of the two Krylov spaces, computed
        // densely
        let opts = DynamicsOpts {
            krylov: 30,
            ..opts.clone()
        };
        let call = Call {
            caller: "test",
            h,
            space,
            betas: &[beta],
            omega: &omega,
            opts: &opts,
            limits: Limits::new(opts.budget).expect("limits"),
        };
        let mut held = Held::default();
        let mut places = Places::new(&blocks);
        places.ensure(&call, 0, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jump = jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump");
        let target = jump.target(0).expect("target");
        places.ensure(&call, target, &mut held).expect("place");
        let source = places.at(0, call.limits.total).expect("place");
        let place = places.at(target, call.limits.total).expect("place");
        let lines = sample(&call, opts.seed, 0, 0, source, &jump, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, sector.len(), &[]);
        let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
        let first = tridiagonalize(sector.len(), &matvec, &start, 30).expect("tridiagonalize");
        let image = jump.apply("test", &start, None, place).expect("apply");
        let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
        let second = tridiagonalize(sector.len(), &matvec, &image, 30).expect("tridiagonalize");
        let dense = a.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let boltzmann = projected(&first, beta, lines.shift);
        let window = projected(&second, 0.0, 0.0);
        let numerator = inner(
            &start,
            &applied(
                &boltzmann,
                &applied(
                    &dense.adjoint(),
                    &applied(&window, &applied(&dense, &start)),
                ),
            ),
        )
        .re;
        let denominator = inner(&start, &applied(&boltzmann, &start)).re;
        assert!(
            (lines.rows[0][omega.len()] - numerator).abs() <= 1e-10 * numerator.abs(),
            "{} against {numerator}",
            lines.rows[0][omega.len()]
        );
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator.abs(),
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // `a` the identity: every numerator is its denominator
        let identity = Expr::new(Complex::ONE, vec![]);
        let opts = DynamicsOpts {
            krylov: 70,
            ..opts.clone()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &identity, &omega, &opts)
            .expect("dynamics_thermal");
        assert!(
            (found.norm[0].mean - 1.0).abs() <= 1e-12,
            "{}",
            found.norm[0].mean
        );
        // every numerator is its denominator: no standard error beyond
        // the rounding
        assert!(found.norm[0].error <= 1e-12, "{}", found.norm[0].error);
        assert!(found.error[0].iter().all(|&error| error <= 1e-12));
    }

    /// The standard errors are the spread over independent groups: on
    /// the `Sz = 0` sector of the chain of six sites, 20 states, `a =
    /// S^z_0`, `beta = 2`, forty groups of 32 start vectors of their own
    /// seeds each give an estimate of the explicit thermal Lehmann sum;
    /// over the groups the root mean square of the deviations in units of
    /// the standard error lies between `0.5` and `1.8` at every frequency
    /// and between `0.7` and `1.4` over all of them, and no group is
    /// pulled more than four. The Jackknife error of a heavy-tailed
    /// sample is an approximation: on the sector of 70 states eight start
    /// vectors, the number the plan names, miss the spread by up to a
    /// factor of three.
    #[test]
    fn the_standard_errors_are_the_spread_over_the_groups() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 20);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, 0.2),
        );
        let (groups, per) = (40, 32);
        let mut squares = vec![0.0; omega.len()];
        let (mut all, mut largest) = (0.0f64, 0.0f64);
        for group in 0..groups {
            let opts = DynamicsOpts {
                krylov: sector.len(),
                broadening: 0.2,
                samples: per,
                seed: 1 + group as u64,
                ..DynamicsOpts::default()
            };
            let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
                .expect("dynamics_thermal");
            for (n, (square, (x, y))) in squares
                .iter_mut()
                .zip(found.value[0].iter().zip(&expected))
                .enumerate()
            {
                let pulled = (x.re - y.re) / found.error[0][n];
                *square += pulled * pulled;
                all += pulled * pulled;
                largest = largest.max(pulled.abs());
            }
        }
        for (n, square) in squares.iter().enumerate() {
            let rms = (square / groups as f64).sqrt();
            assert!((0.5..=1.8).contains(&rms), "at {n}: {rms}");
        }
        let rms = (all / (groups * omega.len()) as f64).sqrt();
        assert!(
            (0.7..=1.4).contains(&rms),
            "over all the frequencies: {rms}"
        );
        assert!(
            largest <= 4.0,
            "the largest deviation in units of the standard error: {largest}"
        );
    }

    /// The `Sz = 3` and `Sz = 4` sectors of the chain of eight sites
    /// with `a = S^+_0`: the first is mapped into the second through the
    /// transition table, the second, one state with every spin up taken
    /// as a block of an identity transform, to nothing. What a start
    /// vector of the first adds is exact at every frequency, against the
    /// dense propagation; a start vector of the second adds a numerator
    /// of zero and a denominator of one; and the thermal
    /// self-correlation of 64 start vectors is the explicit Lehmann sum
    /// over both sectors, the extinguished state carrying its weight,
    /// within four standard errors.
    #[test]
    fn a_block_the_operator_extinguishes_keeps_its_denominator() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let lower = Sector::new(space, &[Charge::Sz(6)]).expect("sector");
        let upper = Sector::new(space, &[Charge::Sz(8)]).expect("sector");
        assert_eq!((lower.len(), upper.len()), (8, 1));
        let blocks = [
            BlockBasis::Fock(lower.clone()),
            BlockBasis::Projected(Projection::identity(upper.clone())),
        ];
        let a = splus(0);
        let omega = grid(0.0, 2.0, 0.05);
        let beta = 3.0;
        let opts = DynamicsOpts {
            krylov: 8,
            samples: 64,
            ..DynamicsOpts::default()
        };
        // how `a` leaves the first block and extinguishes the second
        let call = Call {
            caller: "test",
            h,
            space,
            betas: &[beta],
            omega: &omega,
            opts: &opts,
            limits: Limits::new(opts.budget).expect("limits"),
        };
        let mut held = Held::default();
        let mut places = Places::new(&blocks);
        places.ensure(&call, 0, &mut held).expect("place");
        places.ensure(&call, 1, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jumps = [
            jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump"),
            jump_of("test", space, &blocks, 1, &a, peak, resident).expect("jump"),
        ];
        assert_eq!(jumps[0].target(0), Some(1));
        assert_eq!(jumps[1].target(1), None);
        let source = places.at(0, call.limits.total).expect("place");
        let place = places.at(1, call.limits.total).expect("place");

        // the extinguished block: a numerator of zero and a denominator
        // of one
        let lines = sample(&call, opts.seed, 1, 0, place, &jumps[1], None).expect("sample");
        assert!(lines.rows[0][..=omega.len()].iter().all(|&x| x == 0.0));
        assert_eq!(lines.rows[0][omega.len() + 1], 1.0);

        // a start vector of the other block against the dense
        // propagation: the start vector on the eigenstates of its
        // sector, its image on the one state of the other
        let lines = sample(&call, opts.seed, 0, 0, source, &jumps[0], Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, lower.len(), &[]);
        let (e, vectors) = eigen(h, space, &lower);
        let (up, up_vectors) = eigen(h, space, &upper);
        let c: Vec<Complex> = (0..e.len())
            .map(|n| inner(&column(&vectors, n), &start))
            .collect();
        let dense = a.assemble(space, &lower, &upper, 0.0).expect("assemble");
        let amplitude = inner(&column(&up_vectors, 0), &applied(&dense, &start));
        let weights: Vec<f64> = e
            .iter()
            .map(|energy| (-beta * (energy - lines.shift)).exp())
            .collect();
        for (n, &omega) in omega.iter().enumerate() {
            let expected: f64 = (0..e.len())
                .map(|k| {
                    let a_k = inner(
                        &column(&up_vectors, 0),
                        &applied(&dense, &column(&vectors, k)),
                    );
                    weights[k]
                        * (c[k].conj() * a_k.conj() * amplitude).re
                        * lorentz(opts.broadening, omega - (up[0] - e[k]))
                })
                .sum();
            assert!(
                (lines.rows[0][n] - expected).abs() <= 1e-12,
                "at {n}: {} against {expected}",
                lines.rows[0][n]
            );
        }
        let denominator: f64 = (0..e.len()).map(|k| weights[k] * c[k].abs_sqr()).sum();
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator,
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // the thermal self-correlation: the explicit average over both
        // sectors, the extinguished state carrying its weight alone
        let origin = e[0].min(up[0]);
        let mut states: Vec<(Sector, Vec<Complex>, f64)> = e
            .iter()
            .enumerate()
            .map(|(k, &energy)| {
                (
                    lower.clone(),
                    column(&vectors, k),
                    (-beta * (energy - origin)).exp(),
                )
            })
            .collect();
        states.push((
            upper.clone(),
            column(&up_vectors, 0),
            (-beta * (up[0] - origin)).exp(),
        ));
        let kept: f64 = states.iter().map(|(_, _, weight)| weight).sum();
        let states: Vec<(Sector, Vec<Complex>, f64)> = states
            .into_iter()
            .map(|(sector, state, weight)| (sector, state, weight / kept))
            .collect();
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &states,
            (&upper, &upper),
            (&omega, opts.broadening),
        );
        assert!(expected.iter().any(|y| y.abs() > 0.01));
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            assert!(
                (*x - *y).abs() <= 4.0 * bar,
                "at {n}: {x} against {y}, the bar {bar}"
            );
        }
    }

    /// What cannot be taken is refused, with the name of the function
    /// first: no frequency or one that is not finite, a broadening that
    /// is not positive, no Krylov vector, a shard in the Lanczos
    /// options, no inverse temperature or one that is negative, no
    /// sample, an invalid shard, and a part that another part
    /// contradicts, that repeats a shard, that holds a start vector not
    /// its own, that is not finite or whose start vectors are not all
    /// here.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(even.len(), 20);
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 1.0, 0.1);
        let opts = DynamicsOpts::default();
        let refused = |found: Result<Dynamics, Error>, message: &str| match found {
            Err(Error::InvalidInput(found)) if found == message => {}
            other => panic!("{other:?}, wanted {message:?}"),
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[], &opts),
            "dynamics_zero: at least one frequency is needed",
        );
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &[0.0, f64::NAN], &opts),
            "dynamics_zero: the frequencies must be finite",
        );
        for (broadening, told) in [(0.0, "0"), (-0.1, "-0.1")] {
            refused(
                dynamics_zero(
                    h,
                    space,
                    &blocks,
                    &a,
                    None,
                    &omega,
                    &DynamicsOpts {
                        broadening,
                        ..opts.clone()
                    },
                ),
                &format!("dynamics_zero: the broadening must be finite and positive, got {told}"),
            );
        }
        refused(
            dynamics_zero(
                h,
                space,
                &blocks,
                &a,
                None,
                &omega,
                &DynamicsOpts {
                    krylov: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_zero: at least one Krylov vector is needed",
        );
        let sharded = DynamicsOpts {
            lanczos: LanczosOpts {
                shard: Some(Shard::new(0, 2).expect("shard")),
                ..LanczosOpts::default()
            },
            ..opts.clone()
        };
        refused(
            dynamics_zero(h, space, &blocks, &a, None, &omega, &sharded),
            "dynamics_zero: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_low(h, space, &blocks, &[], &a, None, &omega, &opts),
            "dynamics_low: at least one inverse temperature is needed",
        );
        refused(
            dynamics_low(h, space, &blocks, &[2.0, -1.0], &a, None, &omega, &opts),
            "dynamics_low: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_low(h, space, &blocks, &[2.0], &a, None, &omega, &sharded),
            "dynamics_low: the Lanczos options name the shard 0 of 2; every block is taken",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[], &a, &omega, &opts),
            "dynamics_thermal: at least one inverse temperature is needed",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[f64::INFINITY], &a, &omega, &opts),
            "dynamics_thermal: the inverse temperatures must be finite and non-negative",
        );
        refused(
            dynamics_thermal(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                &omega,
                &DynamicsOpts {
                    samples: 0,
                    ..opts.clone()
                },
            ),
            "dynamics_thermal: at least one sample is needed",
        );
        // the shard of a part
        let invalid = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[2.0],
            &a,
            &omega,
            &opts,
            Shard { index: 2, count: 2 },
        )
        .expect_err("refused");
        assert!(
            matches!(
                &invalid,
                Error::InvalidInput(message) if message == "dynamics_thermal_part: the shard 2 of \
                                                            2 shards"
            ),
            "{invalid:?}"
        );
        // the target block not in the list
        refused(
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts),
            "dynamics_zero: the block the operator maps the block 0 into is not among the blocks",
        );
        refused(
            dynamics_thermal(h, space, &blocks, &[2.0], &splus(0), &omega, &opts),
            "dynamics_thermal: the block the operator maps the block 0 into is not among the \
             blocks",
        );

        // the parts
        refused(dynamics_merge(&[]), "dynamics_merge: no part to merge");
        let opts = DynamicsOpts {
            samples: 4,
            ..opts.clone()
        };
        let part = |index: usize| {
            dynamics_thermal_part(
                h,
                space,
                &blocks,
                &[2.0],
                &a,
                &omega,
                &opts,
                Shard::new(index, 2).expect("shard"),
            )
            .expect("part")
        };
        let (first, second) = (part(0), part(1));
        dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        refused(
            dynamics_merge(std::slice::from_ref(&first)),
            "dynamics_merge: the start vectors are not all here: the block 0 misses 2 of its 4 \
             start vectors, the numbers [1, 3]",
        );
        refused(
            dynamics_merge(&[first.clone(), first.clone()]),
            "dynamics_merge: the part 1 is the shard 0 of 2 a second time",
        );
        let mut other = second.clone();
        other.omega[0] += 0.5;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other frequencies than the first part",
        );
        let mut other = second.clone();
        other.betas[0] = 3.0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on other inverse temperatures than the first \
             part",
        );
        let mut other = second.clone();
        other.blocks[0].dim += 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 was taken on the block 0 of 21 states, 4 start vectors \
             against 20, 4",
        );
        let mut other = second.clone();
        other.shard = Shard { index: 1, count: 3 };
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 is one of 3 shards, the first part of 2",
        );
        let mut other = second.clone();
        other.samples[0].i = 0;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1, the shard 1 of 2, holds the start vector 0 of the block \
             0, not one of its own",
        );
        let mut other = second.clone();
        other.samples[0].i = 4;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds the start vector 4 of the block 0, which has 4",
        );
        let mut other = second.clone();
        other.samples[0].b = 1;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a sample of the block 1, the input has 1 blocks",
        );
        let mut other = second.clone();
        other.samples[0].lines.shift = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 whose Ritz value is \
             not finite",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows.clear();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with 0 rows for 1 \
             inverse temperatures",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0].pop();
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row of 22 \
             numbers for 21 frequencies",
        );
        let mut other = second.clone();
        other.samples[0].lines.rows[0][0] = f64::NAN;
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the part 1 holds a start vector of the block 0 with a row that is not \
             finite",
        );
        let mut other = second.clone();
        other.samples.swap(0, 1);
        refused(
            dynamics_merge(&[first.clone(), other]),
            "dynamics_merge: the samples of the part 1 are not in the order of the blocks and of \
             the start vectors, from the sample 1",
        );
    }

    /// The `Sz = 0` sector of the Heisenberg ring of 22 sites, 705,432
    /// states, at zero temperature: `S(pi, omega)` from `a = sqrt(3 / 22)
    /// sum_j (-1)^j S^z_j`, whose square is the static structure factor
    /// of `spin_structure_factor`, the ground state being a singlet; on
    /// 300 Krylov vectors, at the half width `0.1`, on the grid from `0`
    /// to `4` by `0.02`. Against the Lanczos reference of
    /// `tools/edref/python/ref_dynamics.py`, an enumeration and a Lanczos
    /// of its own (numpy, full reorthogonalization, 300 vectors from `a
    /// |0>` itself): the weight within `1e-6` relative, the spectrum
    /// within `1e-6` of its maximum at every tenth point of the grid.
    /// Run in release:
    /// `cargo test --release --lib correlation::dynamics::tests::dynamics_heisenberg_l22 -- --ignored --exact --nocapture`.
    #[test]
    #[ignore]
    fn dynamics_heisenberg_l22() {
        /// The reference weight, `S(pi) = <a^2>`: 3.527175309866415 on
        /// the ground state of the reference.
        const WEIGHT: f64 = 3.527175309866415;
        /// The reference spectrum, every tenth point of the grid.
        const SPECTRUM: [(f64, f64); 21] = [
            (0.0, 1.739056725699087),
            (0.2, 8.548514083119983),
            (0.4, 1.7306308481680939),
            (0.6, 0.5825671303895066),
            (0.8, 0.4714429932724539),
            (1.0, 1.5067321199906465),
            (1.2, 0.5710646748970462),
            (1.4, 0.2171178608060437),
            (1.6, 0.2212340099773124),
            (1.8, 0.7348299644815748),
            (2.0, 0.20968671277715908),
            (2.2, 0.12005233133206095),
            (2.4, 0.29113750300847824),
            (2.6, 0.1324972016706324),
            (2.8, 0.09957673768660584),
            (3.0, 0.08086675056088125),
            (3.2, 0.04096434842676121),
            (3.4, 0.023213617498777536),
            (3.6, 0.017344141347511468),
            (3.8, 0.013709783431760441),
            (4.0, 0.011440408862095859),
        ];
        const MAXIMUM: f64 = 8.548514083119983;

        let model = chain(22, 0.0, true);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        assert_eq!(sector.len(), 705_432);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let scale = (3.0f64 / 22.0).sqrt();
        let a = Expr::from_terms(
            (0..22)
                .map(|j| {
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    Term::new(
                        Complex::from(sign * scale),
                        vec![Elem::Sz(FactorId::new(j))],
                    )
                })
                .collect(),
        );
        let omega = grid(0.0, 4.0, 0.02);
        assert_eq!(omega.len(), 201);
        // the basis of 300 vectors on 705,432 states holds 3.39 GB
        let opts = DynamicsOpts {
            krylov: 300,
            broadening: 0.1,
            budget: 4 << 30,
            ..DynamicsOpts::default()
        };
        let began = std::time::Instant::now();
        let found =
            dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        println!(
            "dynamics_heisenberg_l22: 705432 states, 300 Krylov vectors, {} s, peak {:.3} GiB",
            began.elapsed().as_secs_f64(),
            peak() as f64 / (1u64 << 30) as f64
        );
        println!(
            "dynamics_heisenberg_l22: S(pi) = norm = {:.15} against the reference {WEIGHT:.15}",
            found.norm[0].mean
        );
        assert!(
            (found.norm[0].mean - WEIGHT).abs() <= 1e-6 * WEIGHT,
            "{} against {WEIGHT}",
            found.norm[0].mean
        );
        for (n, &(at, expected)) in SPECTRUM.iter().enumerate() {
            let missed = (found.value[0][10 * n].re - expected).abs();
            println!(
                "dynamics_heisenberg_l22: S(pi, {:.1}) = {:.16e}, the reference {expected:.16e}, \
                 missed {missed:.3e}",
                at,
                found.value[0][10 * n].re
            );
            assert!(
                missed <= 1e-6 * MAXIMUM,
                "S(pi, {at}): {} against {expected}, missed {missed:e}",
                found.value[0][10 * n].re
            );
        }
    }
}
