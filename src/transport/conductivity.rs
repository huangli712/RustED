//
// Project : RustED (风荷)
// File    : src/transport/conductivity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the optical conductivity of a lattice and its Drude weight
//

use std::f64::consts::PI;

use std::mem::size_of;
use std::slice::from_ref;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::{Action, BlockHamiltonian, HamiltonianCache};
use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::budget::{MemoryLimits, MemoryUsage};
use crate::diagonalization::ThermalTruncation;
use crate::error::Error;
use crate::hilbert::Space;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::transport::optical::{ConductivityOpts, DrudeSums, OpticalConductivity};

use crate::budget::EIGH_COPIES;

use crate::assembly::leaks;
use crate::blocks::check_blocks;
use crate::budget::{dense_bytes, uncountable};
use crate::diagonalization::{diagonalize_lowest, diagonalize_thermal};
use crate::krylov::{check_krylov, peak_within, tridiagonalize_deflated};
use crate::spectral::{check_beta, check_frequencies};

const CALLER: &str = "conductivity";

/// The bytes one line of the regular conductivity keeps.
const LINE: usize = size_of::<(f64, f64)>();

/// The largest squared norm of the image of the current off the states
/// kept, against the squared norm of the image, below which the
/// transitions to the states left out are taken as none.
const NEGLIGIBLE: f64 = 1e-24;

/// The least squared norm of the image of the current off the states
/// kept, against the largest one the images of the basis vectors probed
/// have, below which it is that of an image that vanishes: what the
/// rounding leaves of such an image lies far below.
const VANISHING: f64 = 1e-20;

/// The basis vectors, spread over a block, the images of which give the
/// scale of the current on it.
const PROBES: usize = 8;

/// The orthonormal states kept in one block, in ascending energy order.
#[derive(Default)]
struct KeptStates {
    energies: Vec<f64>,
    states: Vec<Vec<Complex>>,
    /// Populations normalized over the kept states of all blocks.
    weights: Vec<f64>,
}

/// One block of the optical trace.
struct OpticalBlock<'a> {
    block: &'a BlockHamiltonian<'a>,
    kept: &'a KeptStates,
    opts: &'a ConductivityOpts,
    volume: f64,
    limits: MemoryLimits,
}

impl OpticalBlock<'_> {
    /// Trace the kinetic energy and both parts of the current image.
    fn accumulate(
        &self,
        current: &Action<'_>,
        kinetic: &Action<'_>,
        held: &mut MemoryUsage,
        sums: &mut DrudeSums,
        lines: &mut Vec<(f64, f64)>,
    ) -> Result<(), Error> {
        held.admit(0, self.vectors(2)?, self.limits)?;
        let scale = current_scale(current)?;
        for (n, state) in self.kept.states.iter().enumerate() {
            let image = current.apply(state)?;
            let bond = kinetic.apply(state)?;
            sums.kinetic += self.kept.weights[n] * slice_dotc(state, &bond).re;

            let found = self.to_kept(n, &image, sums);
            held.admit(LINE * found.len(), self.vectors(4)?, self.limits)?;
            held.kept += LINE * found.len();
            lines.extend(found);

            let found = self.to_omitted(n, image, scale, held, sums)?;
            held.kept += LINE * found.len();
            lines.extend(found);
        }
        Ok(())
    }

    /// Each kept pair contributes one direction here and the reverse
    /// direction from the other state. Degenerate pairs give no line.
    fn to_kept(&self, n: usize, image: &[Complex], sums: &mut DrudeSums) -> Vec<(f64, f64)> {
        let (energy, weight) = (self.kept.energies[n], self.kept.weights[n]);
        let mut within = 0.0;
        let mut found = Vec::new();
        for (m, other) in self.kept.states.iter().enumerate() {
            let element = slice_dotc(other, image);
            let gap = self.kept.energies[m] - energy;
            if gap.abs() > self.opts.degeneracy {
                let strength = element.abs_sqr();
                sums.inverse_gap += weight * strength / gap;
                if strength > 0.0 {
                    found.push((
                        gap,
                        PI * (weight - self.kept.weights[m]) * strength / (self.volume * gap),
                    ));
                }
            } else {
                // The projection includes the initial state itself.
                within += element.abs_sqr();
            }
        }
        sums.level += weight * within;
        found
    }

    /// The spectral measure of the current image projected twice off
    /// the kept states supplies both directions of each omitted pair.
    fn to_omitted(
        &self,
        n: usize,
        mut image: Vec<Complex>,
        scale: f64,
        held: &MemoryUsage,
        sums: &mut DrudeSums,
    ) -> Result<Vec<(f64, f64)>, Error> {
        let whole = slice_dotc(&image, &image).re;
        for _ in 0..2 {
            for other in &self.kept.states {
                let overlap = slice_dotc(other, &image);
                for (x, &y) in image.iter_mut().zip(other) {
                    *x -= overlap * y;
                }
            }
        }
        let strength = slice_dotc(&image, &image).re;
        if strength <= NEGLIGIBLE * whole || strength <= VANISHING * scale {
            return Ok(Vec::new());
        }

        // Admit the Krylov basis and dense problem before building them.
        let dim = self.block.basis.len();
        let krylov = self.opts.krylov.min(dim);
        let peak = peak_within(
            self.opts.budget,
            self.limits.peak,
            &[(krylov, dim)],
            dense_bytes(krylov, krylov, EIGH_COPIES + 1),
            self.vectors(self.kept.states.len())?,
        )?;
        held.admit(LINE * 2 * krylov, peak, self.limits)?;
        let matvec = |x: &[Complex]| self.block.hamiltonian.apply(x);
        let measure = tridiagonalize_deflated(dim, &matvec, &image, krylov, &self.kept.states)?;
        let (theta, masses) = measure.spectral_measure()?;
        let (energy, weight) = (self.kept.energies[n], self.kept.weights[n]);
        let mut found = Vec::new();
        for (&theta, &mass) in theta.iter().zip(&masses) {
            let gap = theta - energy;
            if mass > 0.0 && gap.abs() > self.opts.degeneracy {
                sums.inverse_gap += weight * mass / gap;
                let amount = PI * weight * mass / (self.volume * gap);
                found.push((gap, amount));
                found.push((-gap, amount));
            }
        }
        Ok(found)
    }

    /// Storage of `count` complex vectors on this block.
    fn vectors(&self, count: usize) -> Result<usize, Error> {
        count
            .checked_mul(self.block.basis.len())
            .and_then(|n| n.checked_mul(size_of::<Complex>()))
            .ok_or(uncountable(self.limits.peak))
    }
}

/// The optical conductivity of the current `J = dH / dA` and the kinetic
/// energy of the bonds `tau = d^2H / dA^2` on the `blocks` of `space` at
/// the frequencies `omega`, in units `hbar = e = k_B = 1` and for the
/// volume `volume`:
///
/// `sigma_reg(omega) = sum_lines w L_eta(omega - Delta)`,
///
/// an unbroadened line `(Delta, w)` for every pair of states. From a
/// kept state `n`, of the weight `p_n`, to a state `m` kept too, one line
/// `pi (p_n - p_m) |J_nm|^2 / (V Delta)` at `Delta = E_m - E_n`; to a
/// state left out, two lines, at `Delta` and at `-Delta`, each of the
/// weight `pi p_n |J_nm|^2 / (V Delta)`, the commutator counting both
/// directions of a pair. A pair of a gap within `degeneracy` gives none.
/// The populations are those of the kept subspace alone: the ground
/// level at zero temperature, every state of it with the weight `1 / g`,
/// otherwise the low states `diagonalize_thermal` keeps at `beta`, with
/// `p_n = e^{-beta (E_n - E_ref)} / Z_kept`. The result reports the
/// thermal truncation only at nonzero temperature. Over the whole canonical
/// ensemble and away from zero frequency this is
/// `pi (1 - e^{-beta omega}) C_JJ(omega) / (V omega)`, `C_JJ` the
/// correlation function of `J`, that `response` gives as
/// `-Im <<J; J>>^R(omega) / (pi (1 - e^{-beta omega}))` on its lines.
///
/// The Drude weight is that of Kohn,
/// `D_opt = (<tau> / 2 - sum_n p_n S_n) / V` with
/// `S_n = sum_{|E_m - E_n| > degeneracy} |J_nm|^2 / (E_m - E_n)`, split
/// into `regular = D_opt - D_deg` and
/// `D_deg = beta / (2 V) sum_n p_n |P_{E_n} J|n>|^2`, `P_{E_n}` the
/// projection on the kept states degenerate with `n`. The sum rule
/// `2 pi D_opt + sum_lines w = pi <tau> / V` holds on the unbroadened
/// lines; `residual` is what it misses, which the Lanczos approximations
/// and a degenerate multiplet cut by the truncation make non-zero.
///
/// The transitions to the states left out come from the Krylov spectral
/// measure of the image of `J` off the kept states, of at most
/// `opts.krylov` vectors, none to an image that vanishes to
/// the rounding, told from the scale of the current on a few basis
/// vectors of the block. `J` and `tau` must be Hermitian and map every
/// block into itself; only the kept subspace is traced.
///
/// # Errors
/// Returns `Error::InvalidInput` for a volume, a degeneracy or a width
/// that is not finite and positive, for an inverse temperature that is
/// not finite and positive, for no frequency or one that is not finite,
/// for no Krylov vector, for a
/// block without a state, for a current or a kinetic operator that maps
/// a block outside itself or is not Hermitian on it, and the errors of
/// `diagonalize_lowest`, of `ground_level` and of `diagonalize_thermal`;
/// `Error::CapacityExceeded` when a Krylov basis does not fit
/// `opts.budget`, or beside what the call holds.
#[allow(clippy::too_many_arguments)]
pub fn conductivity(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    current: &Expr,
    kinetic: &Expr,
    volume: f64,
    omega: &[f64],
    opts: &ConductivityOpts,
) -> Result<OpticalConductivity, Error> {
    check_inputs(space, blocks, volume, omega, opts)?;
    let limits = MemoryLimits::new(opts.budget)?;
    let mut held = MemoryUsage::default();
    // The outputs: a frequency and a value each.
    held.admit(0, 16 * omega.len(), limits)?;
    let (kept, truncation) = kept_states(h, space, blocks, opts)?;
    let mut hamiltonians = HamiltonianCache::new(h, space, blocks, limits);
    let mut sums = DrudeSums::default();
    let mut lines = Vec::new();
    for (b, kept) in kept.iter().enumerate() {
        if kept.states.is_empty() {
            continue;
        }
        hamiltonians.ensure(b, &mut held)?;
        let block = hamiltonians.at(b)?;
        let current = on_block(
            space,
            block.basis,
            current,
            "current",
            b,
            held.allowances(limits)?,
        )?;
        held.resident += current.bytes();
        let kinetic = on_block(
            space,
            block.basis,
            kinetic,
            "kinetic",
            b,
            held.allowances(limits)?,
        )?;
        held.resident += kinetic.bytes();
        OpticalBlock {
            block,
            kept,
            opts,
            volume,
            limits,
        }
        .accumulate(&current, &kinetic, &mut held, &mut sums, &mut lines)?;
        held.resident -= current.bytes() + kinetic.bytes();
    }
    lines.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
    let sigma_reg = regular(omega, &lines, opts.broadening);
    let (drude, sum_rule, residual) = sums.finish(opts.beta, volume, &lines);
    Ok(OpticalConductivity {
        omega: omega.to_vec(),
        sigma_reg,
        lines,
        drude,
        kinetic: sums.kinetic,
        sum_rule,
        residual,
        truncation,
    })
}

/// The largest squared norm of the current on a few basis vectors
/// spread over the block.
fn current_scale(current: &Action<'_>) -> Result<f64, Error> {
    let dim = current.dim();
    let probes = dim.min(PROBES);
    let mut scale = 0.0f64;
    for k in 0..probes {
        let mut probe = vec![Complex::ZERO; dim];
        probe[k * dim / probes] = Complex::ONE;
        let image = current.apply(&probe)?;
        scale = scale.max(slice_dotc(&image, &image).re);
    }
    Ok(scale)
}

/// The Lorentzian sum of the regular lines, in sorted order.
fn regular(omega: &[f64], lines: &[(f64, f64)], broadening: f64) -> Vec<f64> {
    let lorentz = |x: f64| Broadening::Lorentzian(broadening).profile(x);
    omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(at, weight)| weight * lorentz(omega - at))
                .sum()
        })
        .collect()
}

/// Validate the optical trace before building any block.
fn check_inputs(
    space: &Space,
    blocks: &[BlockBasis],
    volume: f64,
    omega: &[f64],
    opts: &ConductivityOpts,
) -> Result<(), Error> {
    if !volume.is_finite() || volume <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the volume must be finite and positive, got {volume}"
        )));
    }
    if !opts.degeneracy.is_finite() || opts.degeneracy <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the degeneracy must be finite and positive, got {}",
            opts.degeneracy
        )));
    }
    if !opts.broadening.is_finite() || opts.broadening <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the broadening must be finite and positive, got {}",
            opts.broadening
        )));
    }
    if let Some(beta) = opts.beta {
        check_beta(CALLER, beta)?;
    }
    check_frequencies(CALLER, omega)?;
    check_krylov(CALLER, opts.krylov)?;
    if opts.beta.is_none() {
        BlockDecomposition::check(space, blocks, CALLER)
    } else {
        check_blocks(space, blocks, CALLER)
    }
}

/// The states `conductivity` keeps in every block, and the weight of
/// every one of them: the ground level at zero temperature, every state
/// of it with the weight `1 / g`; otherwise the low states
/// `diagonalize_thermal` keeps at the inverse temperature, with the
/// weights `e^{-beta (E - E_ref)} / Z_kept` over the kept states alone.
///
/// # Errors
///
/// Returns the errors of `diagonalize_lowest`, of `ground_level` and of
/// `diagonalize_thermal`.
fn kept_states(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &ConductivityOpts,
) -> Result<(Vec<KeptStates>, Option<ThermalTruncation>), Error> {
    let Some(beta) = opts.beta else {
        let found = diagonalize_lowest(h, space, blocks, &opts.eigensolver)?;
        let level = found.ground_level(h, opts.degeneracy)?;
        let mut kept: Vec<KeptStates> = blocks.iter().map(|_| KeptStates::default()).collect();
        let weight = 1.0 / level.states.len() as f64;
        for (b, state) in level.states {
            kept[b].energies.push(level.energy);
            kept[b].states.push(state);
            kept[b].weights.push(weight);
        }
        return Ok((kept, None));
    };
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        beta,
        opts.cutoff,
        opts.max_states,
        &opts.eigensolver,
    )?;
    let truncation = found.truncation_at(beta);
    let mut kept: Vec<KeptStates> = found
        .blocks
        .into_iter()
        .map(|block| {
            let weights = block
                .evals
                .iter()
                .map(|energy| (-beta * (energy - found.emin)).exp())
                .collect();
            KeptStates {
                energies: block.evals,
                states: block.evecs,
                weights,
            }
        })
        .collect();
    let total: f64 = kept.iter().flat_map(|block| &block.weights).sum();
    for block in &mut kept {
        for weight in &mut block.weights {
            *weight /= total;
        }
    }
    Ok((kept, Some(truncation)))
}

/// The operator `expr`, the `what` one of the conductivity, on the block
/// at `b`: it must map the block into itself and be Hermitian on it,
/// which is checked.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an operator that maps the block outside
/// itself or that is not Hermitian on it within the tolerance, and the other
/// errors of `assembly::leaks` and of `Action::on_block_within`.
fn on_block<'a>(
    space: &'a Space,
    basis: &'a BlockBasis,
    expr: &'a Expr,
    what: &str,
    b: usize,
    allowances: (usize, usize),
) -> Result<Action<'a>, Error> {
    if leaks(space, basis.sector(), from_ref(expr))? != 0 {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the {what} operator maps the block {b} outside itself"
        )));
    }
    let (peak, resident) = allowances;
    match Action::on_block_within(space, expr, basis, true, peak, resident, true) {
        Err(Error::HermiticityViolation {
            violation,
            tolerance,
        }) => Err(Error::InvalidInput(format!(
            "{CALLER}: the {what} operator is not Hermitian on the block {b}: the violation \
             {violation} is above {tolerance}"
        ))),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::{LN_2, PI};

    use fir::complex::Complex;

    use fir::math::grid;

    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::krylov::EigensolverOpts;
    use crate::models::{Hopping, Lattice, Model};
    use crate::operators::Elem;
    use crate::transport::optical::{ConductivityOpts, OpticalConductivity};

    use crate::diagonalization::diagonalize;
    use crate::models::{hubbard_lattice, hubbard_peierls};
    use crate::transport::{bond_kinetic, lattice_current};

    use crate::testing::{
        assert_reals_close, excitation, fermions, fock_blocks, number_operator, spinless, strong,
    };

    /// The reference of the script for the ring of six spinless
    /// fermions at zero temperature, `t = -1`: `<tau>`, `S`, `D_opt`,
    /// `D_deg` and the two sides of the sum rule.
    const SPINLESS: [f64; 6] = [
        3.9999999999999996,
        4.805248831871272e-31,
        0.3333333333333333,
        0.0,
        2.0943951023931953,
        2.0943951023931953,
    ];

    /// The reference for the Hubbard ring of four sites at zero
    /// temperature, in the order of `SPINLESS`.
    const HUBBARD_ZERO: [f64; 6] = [
        3.2520499742222904,
        5.045146562830549,
        -0.8547803939298511,
        0.0,
        2.5541540770309066,
        2.5541540770309057,
    ];

    /// The lines of the Hubbard ring at zero temperature.
    const HUBBARD_ZERO_LINES: [(f64, f64); 6] = [
        (-11.909172335285177, 0.0004182631361563415),
        (-7.7148753505128145, 0.09979308276727118),
        (-2.6841977645882285, 3.8622374986146353),
        (2.684197764588225, 3.8622374986146353),
        (7.714875350512811, 0.09979308276727118),
        (11.909172335285174, 0.0004182631361563415),
    ];

    /// The regular conductivity of the Hubbard ring at zero temperature
    /// on the grid from `-6` to `6` by `0.25`, the half width `0.1`.
    const HUBBARD_ZERO_SIGMA: [f64; 49] = [
        0.013895386685876959,
        0.01563243916209542,
        0.0179858434788831,
        0.02113972570553201,
        0.025413175277135363,
        0.031346290914886485,
        0.03988390157685134,
        0.05278298610129726,
        0.07360475324902632,
        0.11047786787171407,
        0.18540576015501817,
        0.3760688322914843,
        1.1243395820616437,
        8.583482510119655,
        2.8033121089617232,
        0.6244388607505572,
        0.26285764185841015,
        0.14564618968427331,
        0.09418504465367646,
        0.0675325768332021,
        0.05235230784201385,
        0.04329914390252765,
        0.03793706923887865,
        0.03508318952949602,
        0.03418597765582567,
        0.03508318952949604,
        0.03793706923887871,
        0.04329914390252774,
        0.052352307842014015,
        0.06753257683320239,
        0.09418504465367694,
        0.14564618968427437,
        0.26285764185841276,
        0.624438860750567,
        2.8033121089618067,
        8.583482510119376,
        1.1243395820616209,
        0.3760688322914797,
        0.1854057601550166,
        0.11047786787171338,
        0.07360475324902595,
        0.05278298610129703,
        0.03988390157685119,
        0.03134629091488638,
        0.025413175277135294,
        0.02113972570553196,
        0.017985843478883063,
        0.01563243916209539,
        0.013895386685876938,
    ];

    /// The reference for the Hubbard ring at `beta = 5`, every state
    /// kept, in the order of `SPINLESS`.
    const HUBBARD_BETA: [f64; 6] = [
        3.1964840767987797,
        3.1385947145646584,
        -0.38508816904131715,
        0.010007961162888915,
        2.510512723246977,
        2.5105127232469497,
    ];

    /// The lines of the Hubbard ring at `beta = 5` of a weight above
    /// `1e-6`.
    const HUBBARD_BETA_LINES: [(f64, f64); 24] = [
        (-11.90917233528518, 0.00024496488703196656),
        (-9.504315913154063, 1.1437297117734408e-05),
        (-7.7148753505128145, 0.05844598563311747),
        (-6.828427124746204, 0.0004047253866352922),
        (-6.752157956577042, 0.0001670802618594403),
        (-5.942533845001213, 0.0005663360621142704),
        (-5.806423851823116, 0.13628344221019617),
        (-5.068140393445471, 0.0012068482966849103),
        (-3.561782068152861, 1.0440235949815585e-05),
        (-3.464101615137767, 9.84874498702078e-06),
        (-2.8284271247462036, 0.005694913588627103),
        (-2.6841977645882285, 2.26199989200597),
        (2.684197764588224, 2.26199989200597),
        (2.8284271247461694, 0.0056949135886270996),
        (3.4641016151377393, 9.84874498702078e-06),
        (3.5617820681528416, 1.0440235949815582e-05),
        (5.068140393445455, 0.0012068482966849094),
        (5.806423851823097, 0.13628344221019623),
        (5.942533845001193, 0.0005663360621142701),
        (6.7521579565770145, 0.00016708026185944052),
        (6.828427124746174, 0.0004047253866352921),
        (7.714875350512807, 0.05844598563311747),
        (9.504315913154045, 1.1437297117734413e-05),
        (11.909172335285174, 0.0002449648870319657),
    ];

    /// The regular conductivity of the Hubbard ring at `beta = 5` on the
    /// grid from `-6` to `6` by `0.25`, the half width `0.1`.
    const HUBBARD_BETA_SIGMA: [f64; 49] = [
        0.10099841867932184,
        0.3387391600966278,
        0.052644021164476106,
        0.026960126179352027,
        0.024181894260319747,
        0.02266568034283224,
        0.0261241313312412,
        0.03290035549514973,
        0.04465762047513926,
        0.06602899688718995,
        0.10992151362212514,
        0.2219639595692891,
        0.6637165459533645,
        5.038860462496684,
        1.643831955793035,
        0.3666669413908022,
        0.15459417078434415,
        0.08581019200862984,
        0.05559453598170301,
        0.03993697892713597,
        0.031014417297303247,
        0.025690763722759767,
        0.022536451545736552,
        0.020857174540768714,
        0.020329165764376385,
        0.020857174540768738,
        0.02253645154573659,
        0.025690763722759847,
        0.031014417297303375,
        0.03993697892713618,
        0.05559453598170337,
        0.08581019200863059,
        0.15459417078434612,
        0.3666669413908093,
        1.643831955793096,
        5.038860462496484,
        0.6637165459533462,
        0.22196395956928558,
        0.10992151362212396,
        0.06602899688718945,
        0.044657620475139,
        0.03290035549514962,
        0.026124131331241168,
        0.022665680342832336,
        0.024181894260320396,
        0.026960126179352752,
        0.05264402116448071,
        0.3387391600966804,
        0.10099841867930771,
    ];

    /// The Hubbard ring of four sites at half filling, `U = 4` and
    /// `mu = U / 2`: the model, the current, the kinetic energy of the
    /// bonds and the volume, by the builders of `models`.
    fn hubbard(t: f64) -> (Model, Expr, Expr, f64) {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let hopping = Hopping {
            t: vec![t],
            flux: 0.0,
        };
        let model = hubbard_lattice(&lattice, &hopping, &[4.0; 4], 2.0).expect("model");
        let j = lattice_current(&lattice, &hopping, 0).expect("current");
        let tau = bond_kinetic(&lattice, &hopping, 0).expect("bond_kinetic");
        (model, j, tau, lattice.volume())
    }

    /// Every line of `found` is one of `expected`: as many, the
    /// positions within `1e-9`, the weights within `tolerance`.
    fn assert_lines_close(
        found: &[(f64, f64)],
        expected: &[(f64, f64)],
        tolerance: f64,
        what: &str,
    ) {
        assert_eq!(found.len(), expected.len(), "{what}: the lines {found:?}");
        for (x, y) in found.iter().zip(expected) {
            assert!(
                (x.0 - y.0).abs() <= 1e-9 && (x.1 - y.1).abs() <= tolerance,
                "{what}: {x:?} against {y:?}"
            );
        }
    }

    /// What the script tells of a case of conductivity is met: `<tau>`,
    /// `D_opt`, `D_deg`, the right side of the sum rule, the lines above
    /// `1e-6`, the regular conductivity on the grid, and the sum rule.
    fn assert_meets_script(
        found: &OpticalConductivity,
        told: &[f64; 6],
        lines: &[(f64, f64)],
        sigma: &[f64],
        what: &str,
    ) {
        let d_opt = found.drude.regular + found.drude.degenerate;
        assert!(
            (found.kinetic - told[0]).abs() <= 1e-10,
            "{what}: <tau> {} against {}",
            found.kinetic,
            told[0]
        );
        assert!(
            (d_opt - told[2]).abs() <= 1e-10,
            "{what}: D_opt {} against {}",
            d_opt,
            told[2]
        );
        assert!(
            (found.drude.degenerate - told[3]).abs() <= 1e-10,
            "{what}: D_deg {} against {}",
            found.drude.degenerate,
            told[3]
        );
        assert!(
            (found.sum_rule - told[5]).abs() <= 1e-10,
            "{what}: pi <tau> / V {} against {}",
            found.sum_rule,
            told[5]
        );
        assert!(
            found.residual.abs() <= 1e-8 * found.sum_rule.abs(),
            "{what}: the residual {}",
            found.residual
        );
        assert_lines_close(&strong(&found.lines, 1e-6), lines, 1e-10, what);
        assert_reals_close(&found.sigma_reg, sigma, 1e-10, what);
    }

    /// The conductivity of the ring of six spinless fermions on the
    /// `omega`.
    fn spinless_case(omega: &[f64], opts: &ConductivityOpts) -> OpticalConductivity {
        let (space, h, j, tau) = spinless(6, -1.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"),
        )];
        conductivity(&h, &space, &blocks, &j, &tau, 6.0, omega, opts).expect("conductivity")
    }

    /// The conductivity of the Hubbard ring on the `omega`.
    fn hubbard_case(omega: &[f64], opts: &ConductivityOpts) -> OpticalConductivity {
        let (model, j, tau, volume) = hubbard(1.0);
        let blocks = fock_blocks(&model.space);
        conductivity(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &j,
            &tau,
            volume,
            omega,
            opts,
        )
        .expect("conductivity")
    }

    /// The options at the inverse temperature `5` with every state kept:
    /// the cutoff `0` and room for the 256 states of the Hubbard ring.
    fn kept_all() -> ConductivityOpts {
        ConductivityOpts {
            beta: Some(5.0),
            cutoff: 0.0,
            max_states: 256,
            ..ConductivityOpts::default()
        }
    }

    /// The ring of six spinless fermions at zero temperature against the
    /// script: `<tau> = 4`, `S = 0`, `D_opt = 1 / 3` with `D_deg = 0`,
    /// no line, the sum rule closed.
    #[test]
    fn the_spinless_ring_has_its_drude_weight_and_no_line() {
        let omega = grid(-6.0, 6.0, 0.25);
        let found = spinless_case(&omega, &ConductivityOpts::default());
        assert_eq!(found.omega, omega);
        assert_eq!(found.truncation, None);
        assert!((found.kinetic - 4.0).abs() <= 1e-12, "{}", found.kinetic);
        assert!(
            (found.drude.regular + found.drude.degenerate - 1.0 / 3.0).abs() <= 1e-12,
            "{}",
            found.drude.regular
        );
        assert_eq!(found.drude.degenerate, 0.0);
        assert!(found.lines.is_empty(), "{:?}", found.lines);
        assert!(found.sigma_reg.iter().all(|&x| x == 0.0));
        assert!((found.sum_rule - 2.0 * PI / 3.0).abs() <= 1e-12);
        assert!(found.residual.abs() <= 1e-12, "{}", found.residual);
        assert_meets_script(&found, &SPINLESS, &[], &[0.0; 49], "the spinless ring");
    }

    /// The Hubbard ring at zero temperature against the script, for
    /// either sign of the hopping: `<tau> = 3.252050`, `S = 5.045147`,
    /// `D_opt = -0.854780` with `D_deg = 0`, six lines, the conductivity
    /// on the grid.
    #[test]
    fn the_hubbard_ring_at_zero_temperature_meets_the_script() {
        let omega = grid(-6.0, 6.0, 0.25);
        for t in [1.0, -1.0] {
            let (model, j, tau, volume) = hubbard(t);
            let blocks = fock_blocks(&model.space);
            let found = conductivity(
                &model.hamiltonian,
                &model.space,
                &blocks,
                &j,
                &tau,
                volume,
                &omega,
                &ConductivityOpts::default(),
            )
            .expect("conductivity");
            assert_meets_script(
                &found,
                &HUBBARD_ZERO,
                &HUBBARD_ZERO_LINES,
                &HUBBARD_ZERO_SIGMA,
                &format!("the Hubbard ring at zero temperature, t = {t}"),
            );
            assert!((found.drude.regular + 0.854780).abs() <= 1e-6);
            assert_eq!(found.drude.degenerate, 0.0);
            assert_eq!(strong(&found.lines, 1e-6).len(), HUBBARD_ZERO_LINES.len());
        }
    }

    /// The Hubbard ring at `beta = 5` with every state kept against the
    /// script: `<tau>`, `S`, `D_opt` and `D_deg`, the lines above `1e-6`,
    /// the conductivity on the grid.
    #[test]
    fn the_hubbard_ring_at_beta_5_meets_the_script() {
        let omega = grid(-6.0, 6.0, 0.25);
        let found = hubbard_case(&omega, &kept_all());
        let trace = found.truncation.expect("thermal trace");
        assert_eq!(trace.beta, 5.0);
        assert_eq!(trace.kept_states, 256);
        assert!(!trace.capped);
        assert_eq!(trace.omitted_bound, 0.0);
        assert!(found.drude.degenerate > 0.0);
        assert_meets_script(
            &found,
            &HUBBARD_BETA,
            &HUBBARD_BETA_LINES,
            &HUBBARD_BETA_SIGMA,
            "the Hubbard ring at beta = 5",
        );
        // the lines of the two sides of zero frequency carry the same weight
        let strong = strong(&found.lines, 1e-6);
        let half = strong.len() / 2;
        assert_eq!(strong.len(), 2 * half);
        for n in 0..half {
            assert!((strong[n].0 + strong[strong.len() - 1 - n].0).abs() <= 1e-9);
            assert!((strong[n].1 - strong[strong.len() - 1 - n].1).abs() <= 1e-12);
        }
    }

    /// The two retained levels at `0` and `1` carry populations `2/3`
    /// and `1/3`. The third level at `3` takes no population but still
    /// contributes both directions of the transition from `1`.
    #[test]
    fn a_capped_trace_counts_kept_and_omitted_transitions() {
        let space = fermions(3);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(1)]).expect("sector"),
        )];
        let h = number_operator(1.0, 1) + number_operator(3.0, 2);
        let forward = excitation(0, 1) + excitation(1, 2);
        let current = forward.dagger() + forward;
        let kinetic = number_operator(2.0, 0);
        let opts = ConductivityOpts {
            beta: Some(LN_2),
            cutoff: 0.0,
            max_states: 2,
            ..ConductivityOpts::default()
        };
        let found = conductivity(&h, &space, &blocks, &current, &kinetic, 1.0, &[0.0], &opts)
            .expect("conductivity");
        assert_lines_close(
            &found.lines,
            &[
                (-2.0, PI / 6.0),
                (-1.0, PI / 3.0),
                (1.0, PI / 3.0),
                (2.0, PI / 6.0),
            ],
            1e-12,
            "the capped trace",
        );
        let trace = found.truncation.expect("capped thermal trace");
        assert_eq!(trace.beta, LN_2);
        assert_eq!(trace.kept_states, 2);
        assert!(trace.capped);
        assert!(trace.emin.abs() < 1e-12);
        assert!((trace.z_kept - 1.5).abs() < 1e-12);
        assert!(trace.omitted_bound > 0.0);
        assert!((found.kinetic - 4.0 / 3.0).abs() < 1e-12);
        assert!((found.drude.regular - 1.0 / 6.0).abs() < 1e-12);
        assert!(found.drude.degenerate.abs() < 1e-12);
        assert!(found.residual.abs() < 1e-12);
    }

    /// At zero temperature the Drude weight is the curvature of the
    /// lowest energy under the vector potential,
    /// `D_opt = d^2 E_0 / dA^2 / (2 V)`: on the Hubbard ring the second
    /// derivative of the lowest energy of `hubbard_peierls`, by the
    /// five-point formula over the step `1e-3` (the three-point one
    /// misses by its truncation, `2.8e-6` at that step), gives `D_opt`
    /// within `1e-8`. It is negative, the lowest energy of a ring of
    /// `4n` sites sitting at the flux `pi`.
    #[test]
    fn the_drude_weight_is_the_curvature_of_the_ground_energy() {
        let (model, j, tau, volume) = hubbard(1.0);
        let space = &model.space;
        let blocks = fock_blocks(space);
        let found = conductivity(
            &model.hamiltonian,
            space,
            &blocks,
            &j,
            &tau,
            volume,
            &[0.0],
            &ConductivityOpts::default(),
        )
        .expect("conductivity");
        let lattice = Lattice::chain(4, true).expect("lattice");
        let lowest = |flux: f64, a: f64| -> f64 {
            let hopping = Hopping { t: vec![1.0], flux };
            let under = hubbard_peierls(&lattice, &hopping, &[4.0; 4], 2.0, 0, a)
                .expect("the model under the vector potential");
            diagonalize(
                &under.hamiltonian,
                space,
                &blocks,
                &DiagonalizationOpts::default(),
            )
            .expect("diagonalize")
            .emin
        };
        // the flux `pi` over the ring: half a flux quantum
        assert!(
            lowest(0.5, 0.0) < lowest(0.0, 0.0),
            "the lowest energy at the flux pi {} against {} without",
            lowest(0.5, 0.0),
            lowest(0.0, 0.0)
        );
        // the second derivative by the five-point formula, of the fourth
        // order in the step
        let step = 1e-3;
        let curvature = (-lowest(0.0, 2.0 * step) + 16.0 * lowest(0.0, step)
            - 30.0 * lowest(0.0, 0.0)
            + 16.0 * lowest(0.0, -step)
            - lowest(0.0, -2.0 * step))
            / (12.0 * step * step);
        let d_opt = found.drude.regular + found.drude.degenerate;
        assert!(d_opt < 0.0, "{d_opt}");
        println!(
            "the curvature of the lowest energy over the vector potential {curvature}, over 2 V {} \
             against D_opt {d_opt}",
            curvature / (2.0 * volume)
        );
        assert!(
            (curvature / (2.0 * volume) - d_opt).abs() <= 1e-8,
            "the curvature over 2 V {} against D_opt {d_opt}",
            curvature / (2.0 * volume)
        );
    }

    /// The sum rule closes on the lines for the three models: the two
    /// sides miss each other by at most `1e-8` of the sum rule. The
    /// integral of the broadened conductivity on the grid is printed
    /// alone, a diagnostic that misses the lines outside the grid and the
    /// tails of the Lorentzians.
    #[test]
    fn the_sum_rule_closes_on_the_lines() {
        let omega = grid(-6.0, 6.0, 0.25);
        let cases = [
            (
                "the spinless ring",
                spinless_case(&omega, &ConductivityOpts::default()),
            ),
            (
                "the Hubbard ring at zero temperature",
                hubbard_case(&omega, &ConductivityOpts::default()),
            ),
            (
                "the Hubbard ring at beta = 5",
                hubbard_case(&omega, &kept_all()),
            ),
        ];
        for (what, found) in &cases {
            assert!(
                found.residual.abs() <= 1e-8 * found.sum_rule.abs(),
                "{what}: the residual {} against the sum rule {}",
                found.residual,
                found.sum_rule
            );
            let integral = (found.sigma_reg.iter().sum::<f64>()
                - (found.sigma_reg[0] + found.sigma_reg[omega.len() - 1]) / 2.0)
                * 0.25;
            let inside: f64 = found
                .lines
                .iter()
                .filter(|line| line.0.abs() <= 6.0)
                .map(|line| line.1)
                .sum();
            println!(
                "{what}: 2 pi D_opt + the lines {}, pi <tau> / V {}, the residual {:.3e}",
                found.sum_rule + found.residual,
                found.sum_rule,
                found.residual
            );
            println!(
                "{what}: inside the grid the lines {inside}, sigma_reg integrated by the \
                 trapezoidal rule {integral}"
            );
        }
    }

    /// The degeneracy changes nothing from `1e-6` down to `1e-10`: the
    /// two rings have no degenerate state the current reaches.
    #[test]
    fn the_degeneracy_changes_nothing_from_1e_6_to_1e_10() {
        let omega = grid(-6.0, 6.0, 0.25);
        for degeneracy in [1e-6, 1e-7, 1e-8, 1e-9, 1e-10] {
            let opts = ConductivityOpts {
                degeneracy,
                ..ConductivityOpts::default()
            };
            let what = format!("the degeneracy {degeneracy}");
            assert_eq!(
                spinless_case(&omega, &opts),
                spinless_case(&omega, &ConductivityOpts::default()),
                "{what}"
            );
            assert_eq!(
                hubbard_case(&omega, &opts),
                hubbard_case(&omega, &ConductivityOpts::default()),
                "{what}"
            );
        }
    }

    /// What cannot be taken is refused, with the name of the function
    /// first in the message.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h, j, tau) = spinless(6, -1.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"),
        )];
        let omega = [0.0];
        let told = |found: Result<OpticalConductivity, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("{other:?}, wanted a refusal"),
        };
        let at = |volume: f64, opts: &ConductivityOpts| {
            conductivity(&h, &space, &blocks, &j, &tau, volume, &omega, opts)
        };
        assert_eq!(
            told(at(0.0, &ConductivityOpts::default())),
            "conductivity: the volume must be finite and positive, got 0"
        );
        assert_eq!(
            told(at(f64::NAN, &ConductivityOpts::default())),
            "conductivity: the volume must be finite and positive, got NaN"
        );
        assert_eq!(
            told(at(
                1.0,
                &ConductivityOpts {
                    degeneracy: 0.0,
                    ..ConductivityOpts::default()
                }
            )),
            "conductivity: the degeneracy must be finite and positive, got 0"
        );
        assert_eq!(
            told(at(
                1.0,
                &ConductivityOpts {
                    broadening: 0.0,
                    ..ConductivityOpts::default()
                }
            )),
            "conductivity: the broadening must be finite and positive, got 0"
        );
        for beta in [-1.0, 0.0, f64::INFINITY] {
            let opts = ConductivityOpts {
                beta: Some(beta),
                ..ConductivityOpts::default()
            };
            assert_eq!(
                told(at(1.0, &opts)),
                format!(
                    "conductivity: the inverse temperature must be finite and positive, got {beta}"
                )
            );
        }
        let opts = ConductivityOpts {
            krylov: 0,
            ..ConductivityOpts::default()
        };
        assert_eq!(
            told(at(1.0, &opts)),
            "conductivity: at least one Krylov vector is needed"
        );
        assert_eq!(
            told(conductivity(&h, &space, &blocks, &j, &tau, 1.0, &[], &opts)),
            "conductivity: at least one frequency is needed"
        );
        assert_eq!(
            told(conductivity(
                &h,
                &space,
                &blocks,
                &j,
                &tau,
                1.0,
                &[f64::NAN],
                &ConductivityOpts::default()
            )),
            "conductivity: the frequencies must be finite"
        );
        let opts = ConductivityOpts {
            eigensolver: EigensolverOpts {
                max_basis: 0,
                ..EigensolverOpts::default()
            },
            ..ConductivityOpts::default()
        };
        assert_eq!(
            told(at(1.0, &opts)),
            "lanczos: a Krylov dimension of 0 for 1 eigenpairs"
        );

        // a current that leaves the block, a kinetic operator that is not Hermitian
        let opts = ConductivityOpts::default();
        let leaving = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))]);
        assert_eq!(
            told(conductivity(
                &h, &space, &blocks, &leaving, &tau, 1.0, &omega, &opts
            )),
            "conductivity: the current operator maps the block 0 outside itself"
        );
        let uneven = Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        );
        let message = told(conductivity(
            &h, &space, &blocks, &j, &uneven, 1.0, &omega, &opts,
        ));
        println!("a kinetic operator that is not Hermitian: {message}");
        assert!(
            message.starts_with(
                "conductivity: the kinetic operator is not Hermitian on the block 0: the violation "
            ),
            "{message}"
        );

        // a basis beyond the budget
        let (model, j, tau, volume) = hubbard(1.0);
        let blocks = fock_blocks(&model.space);
        let opts = ConductivityOpts {
            budget: 8,
            ..ConductivityOpts::default()
        };
        match conductivity(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &j,
            &tau,
            volume,
            &omega,
            &opts,
        ) {
            Err(Error::CapacityExceeded { limit: 8, .. }) => {}
            other => panic!("{other:?}, wanted a basis beyond the budget of 8 bytes"),
        }
    }
}
