//
// Project : RustED (风荷)
// File    : src/stochastic/transport.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the optical conductivity, the Drude weight and the operators
//           of the dynamical structure factor
//

use std::f64::consts::PI;
use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::{BlockBasis, Factor, FactorId, Space};
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::ops::{Action, Elem, Expr, Term};

use super::dynamics::{Call, Places};
use super::{DynamicsOpts, Held, Limits};

use crate::capacity::EIGH_COPIES;

use crate::capacity::dense;
use crate::diagonalization::{diagonalize_lowest, diagonalize_thermal};
use crate::iterative::{inner, tridiagonalize_deflated};
use crate::lineshape::line;

use super::dynamics::{admitted, check_whole};
use super::uncountable;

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

/// The component of the spin in the operator of the dynamical structure
/// factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinComponent {
    /// `S^z_j`.
    Z,

    /// `S^+_j`.
    Plus,
}

/// The Drude weight of a lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drude {
    /// The Drude weight without the part the states degenerate with
    /// those they are reached from carry, `D_opt - D_deg`: the part a
    /// thermodynamic limit may keep.
    pub kohn: f64,

    /// The part of `D_opt` the states degenerate with those they are
    /// reached from carry, `D_deg`: a diagnostic of the temperature,
    /// zero at zero temperature. It takes no part in the sum rule.
    pub degenerate: f64,
}

/// The optical conductivity of a lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Transport {
    /// The frequencies.
    pub omega: Vec<f64>,

    /// The regular conductivity `sigma_reg(omega)`: the lines below
    /// broadened with the Lorentzian of the half width `width`.
    pub sigma_reg: Vec<f64>,

    /// The unbroadened lines of the regular conductivity, `(position,
    /// weight)`, in ascending order of the position: the weight is what
    /// the line adds to the integral of the conductivity, a line at
    /// `-Delta` being counted apart from the one at `Delta`.
    pub lines: Vec<(f64, f64)>,

    /// The Drude weight.
    pub drude: Drude,

    /// The kinetic energy of the bonds `<tau>`, `tau = d^2H / dA^2`.
    pub kinetic: f64,

    /// The right side of the sum rule, `pi <tau> / V`.
    pub sum_rule: f64,

    /// What the two sides of the sum rule miss each other,
    /// `2 pi D_opt + sum of the lines - pi <tau> / V`.
    pub residual: f64,
}

/// The states a call keeps in one block, with their energies.
#[derive(Clone, Default)]
struct Kept {
    /// The energies of the Hamiltonian, in ascending order.
    energies: Vec<f64>,

    /// The states, orthonormal.
    states: Vec<Vec<Complex>>,
}

/// The options of `conductivity`.
#[derive(Clone, Debug, PartialEq)]
pub struct TransportOpts {
    /// The inverse temperature. `None`, the default, takes the ground
    /// level; otherwise the low states `diagonalize_thermal` keeps at
    /// that inverse temperature, over the kept subspace alone.
    pub beta: Option<f64>,

    /// The energy gap below which two states count as degenerate: the
    /// pairs of no gap give no line to the regular conductivity and no
    /// term to the sum of the Drude weight, `1e-8`.
    pub degeneracy: f64,

    /// The half width of the Lorentzian the lines of the regular
    /// conductivity are broadened with, `0.1`.
    pub width: f64,

    /// The options of the Krylov machinery: the vectors of a basis, the
    /// budget, the cutoff and the number of the low states and the
    /// Lanczos searches.
    pub dynamics: DynamicsOpts,
}

impl Default for TransportOpts {
    /// The ground level, the degeneracy `1e-8`, the half width `0.1` and
    /// the default options of the dynamics.
    fn default() -> Self {
        Self {
            beta: None,
            degeneracy: 1e-8,
            width: 0.1,
            dynamics: DynamicsOpts::default(),
        }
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
/// `p_n = e^{-beta (E_n - E_ref)} / Z_kept`. Over the whole canonical
/// ensemble and away from zero frequency this is
/// `pi (1 - e^{-beta omega}) C_JJ(omega) / (V omega)`, `C_JJ` the
/// correlation function of `J`, that `response` gives as
/// `-Im <<J; J>>^R(omega) / (pi (1 - e^{-beta omega}))` on its lines.
///
/// The Drude weight is that of Kohn,
/// `D_opt = (<tau> / 2 - sum_n p_n S_n) / V` with
/// `S_n = sum_{|E_m - E_n| > degeneracy} |J_nm|^2 / (E_m - E_n)`, split
/// into `kohn = D_opt - D_deg` and
/// `D_deg = beta / (2 V) sum_n p_n |P_{E_n} J|n>|^2`, `P_{E_n}` the
/// projection on the kept states degenerate with `n`. The sum rule
/// `2 pi D_opt + sum_lines w = pi <tau> / V` holds on the unbroadened
/// lines; `residual` is what it misses, which the Lanczos approximations
/// and a degenerate multiplet cut by the truncation make non-zero.
///
/// The transitions to the states left out come from the Krylov spectral
/// measure of the image of `J` off the kept states, of at most
/// `opts.dynamics.krylov` vectors, none to an image that vanishes to
/// the rounding, told from the scale of the current on a few basis
/// vectors of the block. `J` and `tau` must be Hermitian and map every
/// block into itself; only the kept subspace is traced.
///
/// # Errors
/// Returns `Error::InvalidInput` for a volume, a degeneracy or a width
/// that is not finite and positive, for an inverse temperature that is
/// not finite and positive, for no frequency or one that is not finite,
/// for no Krylov vector and for a shard in the Lanczos options, for a
/// current or a kinetic operator that maps a block outside itself or is
/// not Hermitian on it, and the errors of `diagonalize_lowest`, of
/// `ground_level` and of `diagonalize_thermal`;
/// `Error::CapacityExceeded` when a Krylov basis does not fit
/// `opts.dynamics.budget`, or beside what the call holds.
#[allow(clippy::too_many_arguments)]
pub fn conductivity(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    current: &Expr,
    kinetic: &Expr,
    volume: f64,
    omega: &[f64],
    opts: &TransportOpts,
) -> Result<Transport, Error> {
    const CALLER: &str = "conductivity";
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
    if !opts.width.is_finite() || opts.width <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the width must be finite and positive, got {}",
            opts.width
        )));
    }
    if let Some(beta) = opts.beta
        && (!beta.is_finite() || beta <= 0.0)
    {
        return Err(Error::InvalidInput(format!(
            "{CALLER}: the inverse temperature must be finite and positive, got {beta}"
        )));
    }
    check_whole(CALLER, &opts.dynamics)?;
    let limits = check(CALLER, &opts.dynamics, omega)?;
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas: &[],
        omega,
        opts: &opts.dynamics,
        limits,
    };
    let mut held = Held::default();
    // the outputs: a frequency and a value each
    held.admit(0, 16 * omega.len(), opts.dynamics.budget, limits)?;
    // the states kept and their weights
    let (kept, weights) = kept(h, space, blocks, opts)?;
    let mut places = Places::new(blocks);
    // `<tau>`, `sum_n p_n S_n` and `sum_n p_n |P_{E_n} J|n>|^2`
    let (mut average, mut sum, mut level) = (0.0, 0.0, 0.0);
    let mut lines = Vec::new();
    for (b, kept) in kept.iter().enumerate() {
        if kept.states.is_empty() {
            continue;
        }
        places.ensure(&call, b, &mut held)?;
        let place = places.at(b, limits.total)?;
        let (peak, resident) = held.allowances(limits)?;
        let current = on_block(
            CALLER,
            space,
            place.basis,
            current,
            "current",
            b,
            (peak, resident),
        )?;
        held.resident += current.bytes();
        let (peak, resident) = held.allowances(limits)?;
        let kinetic = on_block(
            CALLER,
            space,
            place.basis,
            kinetic,
            "kinetic",
            b,
            (peak, resident),
        )?;
        held.resident += kinetic.bytes();
        let dim = place.basis.len();
        let krylov = opts.dynamics.krylov.min(dim);
        // the vectors of the block a state works with: its images under
        // `J` and under `tau` and what is left of the first off the
        // states kept
        let vectors = |count: usize| {
            count
                .checked_mul(dim)
                .and_then(|n| n.checked_mul(size_of::<Complex>()))
                .ok_or(uncountable(limits.total))
        };
        // the scale of the current on the block: the largest squared norm
        // of its image of a few basis vectors, spread over the block
        let mut scale = 0.0f64;
        let probes = dim.min(PROBES);
        held.admit(0, vectors(2)?, opts.dynamics.budget, limits)?;
        for k in 0..probes {
            let mut probe = vec![Complex::ZERO; dim];
            probe[k * dim / probes] = Complex::ONE;
            let image = current.apply(&probe)?;
            scale = scale.max(inner(&image, &image).re);
        }
        for (n, state) in kept.states.iter().enumerate() {
            let (energy, weight) = (kept.energies[n], weights[b][n]);
            let image = current.apply(state)?;
            let bond = kinetic.apply(state)?;
            average += weight * inner(state, &bond).re;
            let whole = inner(&image, &image).re;
            // the states kept: the pairs of a gap give a line each, the
            // other direction being counted from the other state, and
            // the degenerate ones their strength
            let mut within = 0.0;
            let mut found = Vec::new();
            for (m, other) in kept.states.iter().enumerate() {
                let element = inner(other, &image);
                let gap = kept.energies[m] - energy;
                if gap.abs() > opts.degeneracy {
                    let strength = element.abs_sqr();
                    sum += weight * strength / gap;
                    if strength > 0.0 {
                        found.push((
                            gap,
                            PI * (weight - weights[b][m]) * strength / (volume * gap),
                        ));
                    }
                } else {
                    // the projection on the states degenerate with `n`,
                    // `n` itself included
                    within += element.abs_sqr();
                }
            }
            level += weight * within;
            held.admit(
                LINE * found.len(),
                vectors(4)?,
                opts.dynamics.budget,
                limits,
            )?;
            held.kept += LINE * found.len();
            lines.extend(found);

            // the image off the states kept: its Krylov spectral measure
            // gives the transitions to the states left out
            let mut omitted = image;
            for _ in 0..2 {
                for other in &kept.states {
                    let overlap = inner(other, &omitted);
                    for (x, &y) in omitted.iter_mut().zip(other) {
                        *x -= overlap * y;
                    }
                }
            }
            let strength = inner(&omitted, &omitted).re;
            if strength <= NEGLIGIBLE * whole || strength <= VANISHING * scale {
                continue;
            }
            // the basis with its working vectors and its small dense
            // problem, beside the states kept: admitted before anything
            // large is allocated
            let peak = admitted(
                &call,
                &[(krylov, dim)],
                dense(krylov, krylov, EIGH_COPIES + 1),
                vectors(kept.states.len())?,
            )?;
            held.admit(LINE * 2 * krylov, peak, opts.dynamics.budget, limits)?;
            let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
            let measure = tridiagonalize_deflated(dim, &matvec, &omitted, krylov, &kept.states)?;
            let (theta, masses) = measure.spectral_measure()?;
            let mut found = Vec::new();
            for (&theta, &mass) in theta.iter().zip(&masses) {
                let gap = theta - energy;
                if mass > 0.0 && gap.abs() > opts.degeneracy {
                    sum += weight * mass / gap;
                    // both directions of the pair: the state left out is
                    // not counted from itself
                    let amount = PI * weight * mass / (volume * gap);
                    found.push((gap, amount));
                    found.push((-gap, amount));
                }
            }
            held.kept += LINE * found.len();
            lines.extend(found);
        }
        // the operators of the block are dropped
        held.resident -= current.bytes() + kinetic.bytes();
    }
    lines.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
    let lorentz = |x: f64| line(Broadening::Lorentzian(opts.width), x);
    let sigma_reg = omega
        .iter()
        .map(|&omega| {
            lines
                .iter()
                .map(|&(at, weight)| weight * lorentz(omega - at))
                .sum()
        })
        .collect();
    let degenerate = match opts.beta {
        Some(beta) => beta * level / (2.0 * volume),
        None => 0.0,
    };
    let drude = Drude {
        kohn: (average / 2.0 - sum) / volume - degenerate,
        degenerate,
    };
    let sum_rule = PI * average / volume;
    let residual = 2.0 * PI * (drude.kohn + drude.degenerate)
        + lines.iter().map(|&(_, weight)| weight).sum::<f64>()
        - sum_rule;
    Ok(Transport {
        omega: omega.to_vec(),
        sigma_reg,
        lines,
        drude,
        kinetic: average,
        sum_rule,
        residual,
    })
}

/// The operator `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} O_j` of the
/// dynamical structure factor
/// `S_A(omega) = sum_n p_n sum_m |<m|A|n>|^2 delta(omega - (E_m - E_n))`
/// over the spin `sites` at the positions `x_j`, `O_j` being `S^z_j` or
/// `S^+_j`: `S(q, omega)` is the correlation function `dynamics_*` gives
/// for it. With `S^z_j` the integral of the spectrum is a third of the
/// static structure factor of `spin_structure_factor`,
/// `S(q) = (1 / N) sum_{ij} e^{iq (r_i - r_j)} <S_i . S_j>`, on a state
/// invariant under the rotations of the spin.
///
/// # Errors
/// Returns `Error::InvalidInput` without a site or without one position
/// per site, for a site that is not a spin site, and for a position or a
/// `q` that is not finite.
pub fn spin_scattering(
    space: &Space,
    sites: &[FactorId],
    positions: &[f64],
    q: f64,
    component: SpinComponent,
) -> Result<Expr, Error> {
    const CALLER: &str = "spin_scattering";
    let count = check_scattering(CALLER, sites.len(), positions, q)?;
    for &site in sites {
        if !matches!(space.factor(site), Factor::Spin { .. }) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the factor {site:?} is not a spin site"
            )));
        }
    }
    let scale = 1.0 / (count as f64).sqrt();
    Ok(Expr::from_terms(
        sites
            .iter()
            .zip(positions)
            .map(|(&site, &x)| {
                let elem = match component {
                    SpinComponent::Z => Elem::Sz(site),
                    SpinComponent::Plus => Elem::Splus(site),
                };
                Term::new(Complex::from_polar(scale, q * x), vec![elem])
            })
            .collect(),
    ))
}

/// The operator `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} n_j` of the
/// dynamical structure factor over the fermionic `modes` at the
/// positions `x_j`, `n_j` their number operators: `S(q, omega)` is the
/// correlation function `dynamics_*` gives for it.
///
/// # Errors
/// Returns `Error::InvalidInput` without a mode or without one position
/// per mode, for a mode that is not a fermionic one, and for a position
/// or a `q` that is not finite.
pub fn density_scattering(
    space: &Space,
    modes: &[FactorId],
    positions: &[f64],
    q: f64,
) -> Result<Expr, Error> {
    const CALLER: &str = "density_scattering";
    let count = check_scattering(CALLER, modes.len(), positions, q)?;
    for &mode in modes {
        if !matches!(space.factor(mode), Factor::Fermion { .. }) {
            return Err(Error::InvalidInput(format!(
                "{CALLER}: the factor {mode:?} is not a fermionic mode"
            )));
        }
    }
    let scale = 1.0 / (count as f64).sqrt();
    Ok(Expr::from_terms(
        modes
            .iter()
            .zip(positions)
            .map(|(&mode, &x)| {
                Term::new(Complex::from_polar(scale, q * x), vec![Elem::Number(mode)])
            })
            .collect(),
    ))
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
fn kept(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &TransportOpts,
) -> Result<(Vec<Kept>, Vec<Vec<f64>>), Error> {
    let Some(beta) = opts.beta else {
        let found = diagonalize_lowest(h, space, blocks, &opts.dynamics.lanczos)?;
        let level = found.ground_level(h, opts.degeneracy)?;
        let mut kept: Vec<Kept> = blocks.iter().map(|_| Kept::default()).collect();
        for (b, state) in level.states {
            kept[b].energies.push(level.energy);
            kept[b].states.push(state);
        }
        let count: usize = kept.iter().map(|kept| kept.states.len()).sum();
        let weights = kept
            .iter()
            .map(|kept| vec![1.0 / count as f64; kept.states.len()])
            .collect();
        return Ok((kept, weights));
    };
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        beta,
        opts.dynamics.cutoff,
        opts.dynamics.max_states,
        &opts.dynamics.lanczos,
    )?;
    let kept: Vec<Kept> = found
        .blocks
        .iter()
        .map(|block| Kept {
            energies: block.evals.clone(),
            states: block.evecs.clone(),
        })
        .collect();
    let weights: Vec<Vec<f64>> = kept
        .iter()
        .map(|kept| {
            kept.energies
                .iter()
                .map(|energy| (-beta * (energy - found.emin)).exp())
                .collect()
        })
        .collect();
    let total: f64 = weights.iter().flatten().sum();
    let weights = weights
        .into_iter()
        .map(|weights| weights.into_iter().map(|weight| weight / total).collect())
        .collect();
    Ok((kept, weights))
}

/// The operator `expr`, the `what` one of the conductivity, on the block
/// at `b`: it must map the block into itself and be Hermitian on it,
/// which is checked.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an operator that maps the block outside
/// itself or that is not Hermitian on it within the tolerance, and the other
/// errors of `Sector::leaking` and of `Action::on_block_within`.
fn on_block<'a>(
    caller: &str,
    space: &'a Space,
    basis: &'a BlockBasis,
    expr: &'a Expr,
    what: &str,
    b: usize,
    allowances: (usize, usize),
) -> Result<Action<'a>, Error> {
    if basis.sector().leaking(space, std::slice::from_ref(expr))? != 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the {what} operator maps the block {b} outside itself"
        )));
    }
    let (peak, resident) = allowances;
    match Action::on_block_within(space, expr, basis, true, peak, resident, true) {
        Err(Error::HermiticityViolation {
            violation,
            tolerance,
        }) => Err(Error::InvalidInput(format!(
            "{caller}: the {what} operator is not Hermitian on the block {b}: the violation \
             {violation} is above {tolerance}"
        ))),
        other => other,
    }
}

/// Check the lengths and the finiteness of a scattering operator, and
/// give its number of factors.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a length or a factor of the scattering
/// operator that is not usable.
fn check_scattering(
    caller: &str,
    factors: usize,
    positions: &[f64],
    q: f64,
) -> Result<usize, Error> {
    if factors == 0 || factors != positions.len() {
        return Err(Error::InvalidInput(format!(
            "{caller}: one position per factor, got {} for {factors}",
            positions.len()
        )));
    }
    if !q.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{caller}: q must be finite, got {q}"
        )));
    }
    if positions.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the positions must be finite"
        )));
    }
    Ok(factors)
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
    if opts.krylov == 0 {
        return Err(Error::InvalidInput(format!(
            "{caller}: at least one Krylov vector is needed"
        )));
    }
    Limits::new(opts.budget)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Sector, Spin};
    use crate::dense::Matrix;
    use crate::diagonalization::{DiagOpts, ThermalState};
    use crate::iterative::LanczosOpts;
    use crate::iterative::Shard;
    use crate::models::{Heisenberg, Hopping, Lattice, Model};

    use crate::dense::eigh;
    use crate::diagnostics::spin_structure_factor;
    use crate::diagonalization::diagonalize;
    use crate::models::{
        bond_kinetic, current, heisenberg_model, hubbard_lattice, hubbard_peierls,
    };
    use crate::ops::hermitian_pair;
    use crate::stochastic::{dynamics_low, dynamics_zero};
    use crate::testing::fock_blocks;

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

    /// The lines of the structure factor of `S^z_q` on the open
    /// Heisenberg chain of eight sites at zero temperature at
    /// `q = pi / 2`, of the script, and the spectrum at their positions
    /// with the half width `0.05`.
    const CHAIN_HALF_LINES: [(f64, f64); 28] = [
        (0.3926921109250032, 0.000726870930206195),
        (0.8712035293100744, 0.019117978770987244),
        (1.266803242415981, 0.0021563964411960286),
        (1.3181749969160461, 6.198361519928912e-08),
        (1.5260989805597742, 0.11593746130861007),
        (1.700226232249721, 0.006488337712948162),
        (1.9505173378853926, 0.032238951620552965),
        (2.1466586171438924, 0.003170937366995034),
        (2.3782409766616297, 1.1879863065894989e-05),
        (2.3921699413362956, 0.001000974738939094),
        (2.6457472405360463, 2.2094379361046885e-08),
        (2.6474824501067644, 0.00024865277334162124),
        (2.7582907461071673, 2.1024089313939426e-06),
        (2.8889386352811472, 0.00012824939050438614),
        (2.927729245852735, 1.4862616658012155e-06),
        (3.058179138567095, 1.3789020354330042e-09),
        (3.1578978035009366, 0.00011670122079947992),
        (3.25467484717294, 4.1792545808201526e-07),
        (3.5026268184697793, 1.8463084311409896e-07),
        (3.542987551812403, 6.2942688044160075e-06),
        (3.695756294781531, 7.1922460313250186e-06),
        (3.910283684204148, 8.729201757609159e-06),
        (3.974429024376839, 4.660164004959042e-07),
        (4.152057598572725, 5.39614783402373e-08),
        (4.3258524235473885, 1.71573889056935e-07),
        (4.5454005037017255, 7.701212659755856e-09),
        (4.69836132489282, 1.4240659466938838e-09),
        (4.868631466372846, 1.1897040612625354e-08),
    ];

    const CHAIN_HALF_AT: [f64; 28] = [
        0.007713615873866912,
        0.12688135781199603,
        0.04383288131689298,
        0.050605863419004714,
        0.745399845269587,
        0.10632220287536875,
        0.21859186542248008,
        0.03849577432767154,
        0.012639392415765522,
        0.012741817120416025,
        0.004822914683948561,
        0.004810453266278123,
        0.0028416808470670073,
        0.002806063426991355,
        0.002369792431422471,
        0.001671709255642715,
        0.002025888736647659,
        0.0012745132107631098,
        0.0008644840358451748,
        0.0008426834519031721,
        0.000727384584407787,
        0.0006086770369575094,
        0.0005443297152076287,
        0.00045009692866809927,
        0.00039223855878666494,
        0.0003334838637198633,
        0.00030065078921730014,
        0.0002697002383478404,
    ];

    /// The same at `q = pi`.
    const CHAIN_PI_LINES: [(f64, f64); 16] = [
        (0.3926921109250032, 0.5558112434902632),
        (1.266803242415981, 0.008052153122101674),
        (1.3181749969160461, 0.13875902910051993),
        (1.9505173378853926, 0.0023522430027254743),
        (2.1466586171438924, 0.05024648664912025),
        (2.3782409766616297, 4.9845830480853704e-05),
        (2.7582907461071673, 0.013620055577436275),
        (2.8889386352811472, 0.00012774975424082705),
        (2.927729245852735, 8.264130688551667e-05),
        (3.058179138567095, 2.9368382874595605e-05),
        (3.5026268184697793, 7.352234105900461e-05),
        (3.695756294781531, 5.44812734700347e-06),
        (3.974429024376839, 2.7983527427124044e-07),
        (4.3258524235473885, 6.953845586836827e-08),
        (4.5454005037017255, 2.2878657591087876e-08),
        (4.868631466372846, 2.8128838044416506e-08),
    ];

    const CHAIN_PI_AT: [f64; 16] = [
        3.541457105288644,
        0.4937425242294953,
        0.9199632325369048,
        0.04423582480629671,
        0.32763350649668355,
        0.02056241924430997,
        0.09174848826376585,
        0.01608936546622852,
        0.011628287098829456,
        0.005675981775955456,
        0.0027244805386350706,
        0.0018850366252728345,
        0.001426277296593281,
        0.0010971328644324054,
        0.0009520982103354389,
        0.0007894850062769481,
    ];

    /// The integral of the spectrum of `S^z_q`, `<O_q^dag O_q>`, a third
    /// of the static structure factor of `spin_structure_factor`, for
    /// `q = 0`, `pi / 2` and `pi`.
    const CHAIN_NORM: [f64; 3] = [0.0, 0.1813705971126216, 0.7692101870662805];

    /// The frequencies from `first` to `last` by the step `step`, the
    /// last one included.
    fn grid(first: f64, last: f64, step: f64) -> Vec<f64> {
        let count = ((last - first) / step).round() as usize + 1;
        (0..count).map(|n| first + step * n as f64).collect()
    }

    /// The Lorentzian of the half width `eta` at `x`.
    fn lorentz(eta: f64, x: f64) -> f64 {
        eta / (PI * (x * x + eta * eta))
    }

    /// The ring of `length` spinless fermions of the hopping `t`: its
    /// space, the Hamiltonian, the current and the kinetic energy of the
    /// bonds, a bond `(i, j)` as `builders` writes it,
    /// `t (e^{i phi} c^dag_i c_j + h.c.)`: the coefficient of the forward
    /// term is `t` for the Hamiltonian, `i t` for its first derivative
    /// and `- t` for its second one.
    fn spinless(length: usize, t: f64) -> (Space, Expr, Expr, Expr) {
        let space = Space::new(
            (0..length)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let bonds = |coef: Complex| -> Expr {
            (0..length)
                .map(|site| {
                    hermitian_pair(
                        &[
                            Elem::Create(FactorId::new(site)),
                            Elem::Annihilate(FactorId::new((site + 1) % length)),
                        ],
                        coef,
                    )
                })
                .reduce(|a, b| a + b)
                .expect("a ring")
        };
        (
            space,
            bonds(Complex::from(t)),
            bonds(Complex::new(0.0, t)),
            bonds(Complex::from(-t)),
        )
    }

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
        let j = current(&lattice, &hopping, 0).expect("current");
        let tau = bond_kinetic(&lattice, &hopping, 0).expect("bond_kinetic");
        (model, j, tau, lattice.volume())
    }

    /// The spin-`1 / 2` Heisenberg chain of `sites` sites of the
    /// exchange `1`, open.
    fn chain(sites: usize) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..sites - 1).map(|i| (i, i + 1, 1.0, 1.0)).collect(),
            field: 0.0,
        })
        .expect("model")
    }

    /// The lines of `found` by position: those within `1e-9` of the
    /// first of their group one line, and those of a weight above
    /// `least`.
    fn strong(found: &[(f64, f64)], least: f64) -> Vec<(f64, f64)> {
        let mut sorted = found.to_vec();
        sorted.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut groups: Vec<(f64, f64)> = Vec::new();
        for &(at, weight) in &sorted {
            match groups.last_mut() {
                Some(last) if at - last.0 <= 1e-9 => last.1 += weight,
                _ => groups.push((at, weight)),
            }
        }
        groups
            .into_iter()
            .filter(|line| line.1.abs() > least)
            .collect()
    }

    /// Every line of `found` is one of `expected`: as many, the
    /// positions within `1e-9`, the weights within `tolerance`.
    fn agree_lines(found: &[(f64, f64)], expected: &[(f64, f64)], tolerance: f64, what: &str) {
        assert_eq!(found.len(), expected.len(), "{what}: the lines {found:?}");
        for (x, y) in found.iter().zip(expected) {
            assert!(
                (x.0 - y.0).abs() <= 1e-9 && (x.1 - y.1).abs() <= tolerance,
                "{what}: {x:?} against {y:?}"
            );
        }
    }

    /// Every number of `found` within `tolerance` of the one of
    /// `expected` at its side.
    fn agree(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
        assert_eq!(found.len(), expected.len(), "{what}: the lengths");
        for (n, (x, y)) in found.iter().zip(expected).enumerate() {
            assert!(
                (x - y).abs() <= tolerance,
                "{what} at {n}: {x} against {y}, missed {}",
                (x - y).abs()
            );
        }
    }

    /// What the script tells of a case of conductivity is met: `<tau>`,
    /// `D_opt`, `D_deg`, the right side of the sum rule, the lines above
    /// `1e-6`, the regular conductivity on the grid, and the sum rule.
    fn meets(found: &Transport, told: &[f64; 6], lines: &[(f64, f64)], sigma: &[f64], what: &str) {
        let d_opt = found.drude.kohn + found.drude.degenerate;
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
        agree_lines(&strong(&found.lines, 1e-6), lines, 1e-10, what);
        agree(&found.sigma_reg, sigma, 1e-10, what);
    }

    /// The conductivity of the ring of six spinless fermions on the
    /// `omega`.
    fn spinless_case(omega: &[f64], opts: &TransportOpts) -> Transport {
        let (space, h, j, tau) = spinless(6, -1.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"),
        )];
        conductivity(&h, &space, &blocks, &j, &tau, 6.0, omega, opts).expect("conductivity")
    }

    /// The conductivity of the Hubbard ring on the `omega`.
    fn hubbard_case(omega: &[f64], opts: &TransportOpts) -> Transport {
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
    fn kept_all() -> TransportOpts {
        TransportOpts {
            beta: Some(5.0),
            dynamics: DynamicsOpts {
                cutoff: 0.0,
                max_states: 256,
                ..DynamicsOpts::default()
            },
            ..TransportOpts::default()
        }
    }

    /// The ring of six spinless fermions at zero temperature against the
    /// script: `<tau> = 4`, `S = 0`, `D_opt = 1 / 3` with `D_deg = 0`,
    /// no line, the sum rule closed.
    #[test]
    fn the_spinless_ring_has_its_drude_weight_and_no_line() {
        let omega = grid(-6.0, 6.0, 0.25);
        let found = spinless_case(&omega, &TransportOpts::default());
        assert_eq!(found.omega, omega);
        assert!((found.kinetic - 4.0).abs() <= 1e-12, "{}", found.kinetic);
        assert!(
            (found.drude.kohn + found.drude.degenerate - 1.0 / 3.0).abs() <= 1e-12,
            "{}",
            found.drude.kohn
        );
        assert_eq!(found.drude.degenerate, 0.0);
        assert!(found.lines.is_empty(), "{:?}", found.lines);
        assert!(found.sigma_reg.iter().all(|&x| x == 0.0));
        assert!((found.sum_rule - 2.0 * PI / 3.0).abs() <= 1e-12);
        assert!(found.residual.abs() <= 1e-12, "{}", found.residual);
        meets(&found, &SPINLESS, &[], &[0.0; 49], "the spinless ring");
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
                &TransportOpts::default(),
            )
            .expect("conductivity");
            meets(
                &found,
                &HUBBARD_ZERO,
                &HUBBARD_ZERO_LINES,
                &HUBBARD_ZERO_SIGMA,
                &format!("the Hubbard ring at zero temperature, t = {t}"),
            );
            assert!((found.drude.kohn + 0.854780).abs() <= 1e-6);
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
        assert!(found.drude.degenerate > 0.0);
        meets(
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
            &TransportOpts::default(),
        )
        .expect("conductivity");
        let lattice = Lattice::chain(4, true).expect("lattice");
        let lowest = |flux: f64, a: f64| -> f64 {
            let hopping = Hopping { t: vec![1.0], flux };
            let under = hubbard_peierls(&lattice, &hopping, &[4.0; 4], 2.0, 0, a)
                .expect("the model under the vector potential");
            diagonalize(&under.hamiltonian, space, &blocks, &DiagOpts::default())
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
        let d_opt = found.drude.kohn + found.drude.degenerate;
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
                spinless_case(&omega, &TransportOpts::default()),
            ),
            (
                "the Hubbard ring at zero temperature",
                hubbard_case(&omega, &TransportOpts::default()),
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
            let opts = TransportOpts {
                degeneracy,
                ..TransportOpts::default()
            };
            let what = format!("the degeneracy {degeneracy}");
            assert_eq!(
                spinless_case(&omega, &opts),
                spinless_case(&omega, &TransportOpts::default()),
                "{what}"
            );
            assert_eq!(
                hubbard_case(&omega, &opts),
                hubbard_case(&omega, &TransportOpts::default()),
                "{what}"
            );
        }
    }

    /// The structure factor of `S^z_q` on the open Heisenberg chain of
    /// eight sites at zero temperature against the script for `q = 0`,
    /// `pi / 2` and `pi`: the spectrum at the positions of the lines
    /// with the half width `0.05`, and its integral, a third of the
    /// static structure factor of `spin_structure_factor`.
    #[test]
    fn the_structure_factor_of_the_chain_meets_the_script() {
        let model = chain(8);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let sites: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..8).map(|site| site as f64).collect();
        // a thermal state whose weight lies on the ground state
        let diagonalized = diagonalize(
            h,
            space,
            &[BlockBasis::Fock(sector.clone())],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, 200.0).expect("thermal state");
        let opts = DynamicsOpts {
            krylov: sector.len(),
            broadening: 0.05,
            ..DynamicsOpts::default()
        };
        // `q = 0`: `S^z_q` is the total `S^z` over `sqrt(L)`, zero in the
        // sector of spin projection zero
        let zero =
            spin_scattering(space, &sites, &positions, 0.0, SpinComponent::Z).expect("operator");
        let found = dynamics_zero(h, space, &blocks, &zero, None, &[0.0, 1.0], &opts)
            .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| *x == Complex::ZERO));
        assert_eq!(found.norm[0].mean, 0.0);
        assert_eq!(CHAIN_NORM[0], 0.0);
        let statics = spin_structure_factor(&thermal, &sites, &positions, 0.0).expect("S(q)");
        assert!(statics.abs() <= 1e-12, "S(0) = {statics}");

        // `q` with the lines of the script and the spectrum at their
        // positions, the integral of the spectrum in `CHAIN_NORM`
        for (n, (q, lines, at)) in [
            (PI / 2.0, &CHAIN_HALF_LINES[..], &CHAIN_HALF_AT[..]),
            (PI, &CHAIN_PI_LINES[..], &CHAIN_PI_AT[..]),
        ]
        .into_iter()
        .enumerate()
        {
            let norm = CHAIN_NORM[n + 1];
            let a =
                spin_scattering(space, &sites, &positions, q, SpinComponent::Z).expect("operator");
            let omega: Vec<f64> = lines.iter().map(|line| line.0).collect();
            let found =
                dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
            let spectrum: Vec<f64> = found.value[0].iter().map(|x| x.re).collect();
            agree(&spectrum, at, 1e-10, "the spectrum at the lines");
            assert!(found.value[0].iter().all(|x| x.im == 0.0));
            assert!(
                (found.norm[0].mean - norm).abs() <= 1e-10,
                "q = {q}: {} against {norm}",
                found.norm[0].mean
            );
            let statics =
                spin_structure_factor(&thermal, &sites, &positions, q).expect("S(q)") / 3.0;
            assert!(
                (found.norm[0].mean - statics).abs() <= 1e-10,
                "q = {q}: {} against S(q) / 3 = {statics}",
                found.norm[0].mean
            );
        }
    }

    /// The density operator of the ring of six spinless fermions at half
    /// filling: the integral of its spectrum is the number of pairs of an
    /// occupied and a free momentum at the distance `q` over `L`. The
    /// occupied momenta are `0` and `+- pi / 3`: three pairs at `pi`, two
    /// at `2 pi / 3`, one at `pi / 3`; at `q = 0` the operator is
    /// `N / sqrt(L)` and the integral `N^2 / L = 9 / 6`.
    #[test]
    fn the_density_operator_counts_the_pairs_of_momenta() {
        let (space, h, _, _) = spinless(6, -1.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"),
        )];
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..6).map(|site| site as f64).collect();
        for (n, expected) in [1.5, 1.0 / 6.0, 1.0 / 3.0, 0.5].into_iter().enumerate() {
            let q = 2.0 * PI * n as f64 / 6.0;
            let a = density_scattering(&space, &modes, &positions, q).expect("operator");
            let found = dynamics_zero(
                &h,
                &space,
                &blocks,
                &a,
                None,
                &[0.0],
                &DynamicsOpts::default(),
            )
            .expect("dynamics_zero");
            assert!(
                (found.norm[0].mean - expected).abs() <= 1e-12,
                "q = {q}: {} against {expected}",
                found.norm[0].mean
            );
        }
    }

    /// Detailed balance on the lines of the open Heisenberg chain of
    /// eight sites at `beta = 2`, every state of its nine sectors of
    /// `S^z` kept, `q = pi / 2`:
    /// `S_a(-omega) = e^{-beta omega} S_{a^dag}(omega)` with
    /// `a = S^+_q`, so `a^dag = S^-_{-q}`. The spectra of `dynamics_low`
    /// at the positions of the lines, with the half width `1e-7`, are
    /// the Lehmann sums of the dense lines within `1e-10` of the largest
    /// value of a spectrum, which pins the weight of every line: the
    /// weight of a weak line is rounded as the square of the components
    /// of its eigenvector is, so the tolerance is not relative to each
    /// value. The dense lines balance.
    #[test]
    fn detailed_balance_holds_on_the_lines() {
        let model = chain(8);
        let (space, h) = (&model.space, &model.hamiltonian);
        // the nine sectors of the spin projection, from `- 4` to `4`
        let sectors: Vec<Sector> = (-4..=4)
            .map(|z| Sector::new(space, &[Charge::Sz(2 * z)]).expect("sector"))
            .collect();
        let blocks: Vec<BlockBasis> = sectors.iter().cloned().map(BlockBasis::Fock).collect();
        let sites: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..8).map(|site| site as f64).collect();
        let a = spin_scattering(space, &sites, &positions, PI / 2.0, SpinComponent::Plus)
            .expect("operator");
        let raised = a.dagger();
        let beta = 2.0;

        // the dense eigenstates of every sector and the canonical weights
        let dense: Vec<(Vec<f64>, Matrix)> = sectors
            .iter()
            .map(|sector| {
                let block = h.assemble(space, sector, sector, 0.0).expect("assemble");
                eigh(&block).expect("eigh")
            })
            .collect();
        let emin = dense
            .iter()
            .flat_map(|(e, _)| e.iter().copied())
            .fold(f64::INFINITY, f64::min);
        let weights: Vec<Vec<f64>> = dense
            .iter()
            .map(|(e, _)| {
                e.iter()
                    .map(|energy| (-beta * (energy - emin)).exp())
                    .collect()
            })
            .collect();
        let z: f64 = weights.iter().flatten().sum();
        // the lines of `sum_n p_n sum_m |<m|op|n>|^2 delta(omega - (E_m
        // - E_n))`, `op` taking every sector into the one above it or
        // into the one below it: a pair of states enters by its strength
        // alone, the same pair giving a line of each spectrum
        let lines = |op: &Expr, raising: bool| -> Vec<(f64, f64)> {
            let mut all = Vec::new();
            let pairs: Vec<(usize, usize)> = if raising {
                (0..sectors.len() - 1).map(|s| (s, s + 1)).collect()
            } else {
                (1..sectors.len()).map(|s| (s, s - 1)).collect()
            };
            for (s, t) in pairs {
                let link = op
                    .assemble(space, &sectors[s], &sectors[t], 0.0)
                    .expect("assemble");
                let on = dense[t].1.adjoint().matmul(&link).matmul(&dense[s].1);
                for (n, &energy_n) in dense[s].0.iter().enumerate() {
                    for (m, &energy_m) in dense[t].0.iter().enumerate() {
                        let strength = on.get(m, n).abs_sqr();
                        if strength > 1e-22 {
                            all.push((energy_m - energy_n, strength * weights[s][n] / z));
                        }
                    }
                }
            }
            strong(&all, 0.0)
        };
        // `a` raises the spin projection, `a^dag` lowers it
        let (of_a, of_raised) = (lines(&a, true), lines(&raised, false));
        assert!(!of_a.is_empty() && !of_raised.is_empty());

        // detailed balance on the dense lines: every line at `omega > 0`
        // of the one has its twin at `-omega` in the other
        let balance = |positive: &[(f64, f64)], negative: &[(f64, f64)], what: &str| {
            for &(omega, weight) in positive {
                if omega <= 0.0 {
                    continue;
                }
                let twin = negative
                    .iter()
                    .find(|&&(at, _)| (at + omega).abs() <= 1e-9)
                    .map(|line| line.1)
                    .expect("the twin line");
                assert!(
                    (twin - (-beta * omega).exp() * weight).abs() <= 1e-10 * weight,
                    "{what}: at {omega}: {twin} against {}",
                    (-beta * omega).exp() * weight
                );
            }
        };
        balance(
            &of_a,
            &of_raised,
            "S_a(-omega) against e^{-beta omega} S_{a^dag}(omega)",
        );
        balance(
            &of_raised,
            &of_a,
            "S_{a^dag}(-omega) against e^{-beta omega} S_a(omega)",
        );

        // the spectra of the library at the positions of the lines: each
        // is the Lehmann sum of the dense lines
        let mut at: Vec<f64> = of_a.iter().chain(&of_raised).map(|line| line.0).collect();
        at.sort_by(f64::total_cmp);
        at.dedup_by(|x, y| (*x - *y).abs() <= 1e-9);
        let opts = DynamicsOpts {
            krylov: 70,
            broadening: 1e-7,
            cutoff: 0.0,
            max_states: 256,
            ..DynamicsOpts::default()
        };
        for (op, told_lines, what) in [(&a, &of_a, "S_a"), (&raised, &of_raised, "S_{a^dag}")] {
            let found = dynamics_low(h, space, &blocks, &[beta], op, None, &at, &opts)
                .expect("dynamics_low");
            let expected: Vec<f64> = at
                .iter()
                .map(|&omega| {
                    told_lines
                        .iter()
                        .map(|&(position, weight)| weight * lorentz(1e-7, omega - position))
                        .sum()
                })
                .collect();
            let tolerance = 1e-10 * expected.iter().copied().fold(1.0, f64::max);
            let spectrum: Vec<f64> = found.value[0].iter().map(|x| x.re).collect();
            agree(&spectrum, &expected, tolerance, what);
        }
    }

    /// `sum_j e^{i q x_j} O_j / sqrt(L)` densely on the `sector`.
    fn told(
        space: &Space,
        sector: &Sector,
        modes: &[FactorId],
        positions: &[f64],
        q: f64,
        elem: fn(FactorId) -> Elem,
    ) -> Matrix {
        let scale = 1.0 / (modes.len() as f64).sqrt();
        Expr::from_terms(
            modes
                .iter()
                .zip(positions)
                .map(|(&mode, &x)| Term::new(Complex::from_polar(scale, q * x), vec![elem(mode)]))
                .collect(),
        )
        .assemble(space, sector, sector, 0.0)
        .expect("assemble")
    }

    /// Two dense blocks are the same, within `1e-14`.
    fn same(found: &Matrix, expected: &Matrix, what: &str) {
        assert_eq!(
            (found.nrows(), found.ncols()),
            (expected.nrows(), expected.ncols()),
            "{what}"
        );
        for m in 0..found.nrows() {
            for n in 0..found.ncols() {
                assert!(
                    (found.get(m, n) - expected.get(m, n)).abs() <= 1e-14,
                    "{what} at ({m}, {n}): {} against {}",
                    found.get(m, n),
                    expected.get(m, n)
                );
            }
        }
    }

    /// The operators of the structure factor are written as told:
    /// `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} O_j` for `S^z_j`, `S^+_j`
    /// and the density `n_j`, and the dagger of `S^+_q` is `S^-_{-q}`.
    #[test]
    fn the_operators_of_the_structure_factor_are_written_as_told() {
        let model = chain(4);
        let space = &model.space;
        let sector = Sector::new(space, &[]).expect("sector");
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0];
        let q = 2.0 * PI / 3.0;
        let dense = |found: Result<Expr, Error>| -> Matrix {
            found
                .expect("operator")
                .assemble(space, &sector, &sector, 0.0)
                .expect("assemble")
        };
        same(
            &dense(spin_scattering(
                space,
                &sites,
                &positions,
                q,
                SpinComponent::Z,
            )),
            &told(space, &sector, &sites, &positions, q, Elem::Sz),
            "S^z_q",
        );
        same(
            &dense(spin_scattering(
                space,
                &sites,
                &positions,
                q,
                SpinComponent::Plus,
            )),
            &told(space, &sector, &sites, &positions, q, Elem::Splus),
            "S^+_q",
        );
        let plus =
            spin_scattering(space, &sites, &positions, q, SpinComponent::Plus).expect("operator");
        same(
            &dense(Ok(plus.dagger())),
            &told(space, &sector, &sites, &positions, -q, Elem::Sminus),
            "the dagger of S^+_q",
        );

        // the density on the ring of six spinless fermions
        let (free, _, _, _) = spinless(6, -1.0);
        let sector = Sector::new(&free, &[]).expect("sector");
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        same(
            &density_scattering(&free, &modes, &positions, q)
                .expect("operator")
                .assemble(&free, &sector, &sector, 0.0)
                .expect("assemble"),
            &told(&free, &sector, &modes, &positions, q, Elem::Number),
            "n_q",
        );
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
        let told = |found: Result<Transport, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            other => panic!("{other:?}, wanted a refusal"),
        };
        let at = |volume: f64, opts: &TransportOpts| {
            conductivity(&h, &space, &blocks, &j, &tau, volume, &omega, opts)
        };
        assert_eq!(
            told(at(0.0, &TransportOpts::default())),
            "conductivity: the volume must be finite and positive, got 0"
        );
        assert_eq!(
            told(at(f64::NAN, &TransportOpts::default())),
            "conductivity: the volume must be finite and positive, got NaN"
        );
        assert_eq!(
            told(at(
                1.0,
                &TransportOpts {
                    degeneracy: 0.0,
                    ..TransportOpts::default()
                }
            )),
            "conductivity: the degeneracy must be finite and positive, got 0"
        );
        assert_eq!(
            told(at(
                1.0,
                &TransportOpts {
                    width: 0.0,
                    ..TransportOpts::default()
                }
            )),
            "conductivity: the width must be finite and positive, got 0"
        );
        for beta in [-1.0, 0.0, f64::INFINITY] {
            let opts = TransportOpts {
                beta: Some(beta),
                ..TransportOpts::default()
            };
            assert_eq!(
                told(at(1.0, &opts)),
                format!(
                    "conductivity: the inverse temperature must be finite and positive, got {beta}"
                )
            );
        }
        let dynamics = DynamicsOpts {
            krylov: 0,
            ..DynamicsOpts::default()
        };
        let opts = TransportOpts {
            dynamics: dynamics.clone(),
            ..TransportOpts::default()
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
                &TransportOpts::default()
            )),
            "conductivity: the frequencies must be finite"
        );
        let dynamics = DynamicsOpts {
            lanczos: LanczosOpts {
                shard: Some(Shard::new(0, 2).expect("shard")),
                ..LanczosOpts::default()
            },
            ..DynamicsOpts::default()
        };
        let opts = TransportOpts {
            dynamics,
            ..TransportOpts::default()
        };
        assert_eq!(
            told(at(1.0, &opts)),
            "conductivity: the Lanczos options name the shard 0 of 2; every block is taken"
        );

        // a current that leaves the block, a kinetic operator that is not Hermitian
        let opts = TransportOpts::default();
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
        let opts = TransportOpts {
            dynamics: DynamicsOpts {
                budget: 8,
                ..DynamicsOpts::default()
            },
            ..TransportOpts::default()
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

        // the operators of the structure factor
        let model = chain(4);
        let spin = &model.space;
        let sites: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let message = |found: Result<Expr, Error>| match found {
            Err(Error::InvalidInput(message)) => message,
            Err(other) => panic!("{other:?}, wanted a refusal"),
            Ok(_) => panic!("taken, wanted a refusal"),
        };
        assert_eq!(
            message(spin_scattering(spin, &[], &[], 0.0, SpinComponent::Z)),
            "spin_scattering: one position per factor, got 0 for 0"
        );
        assert_eq!(
            message(spin_scattering(spin, &sites, &[0.0], 0.0, SpinComponent::Z)),
            "spin_scattering: one position per factor, got 1 for 4"
        );
        let not_spin = message(spin_scattering(
            &space,
            &[FactorId::new(0)],
            &[0.0],
            0.0,
            SpinComponent::Z,
        ));
        assert!(
            not_spin.starts_with("spin_scattering: the factor ")
                && not_spin.ends_with(" is not a spin site"),
            "{not_spin}"
        );
        assert_eq!(
            message(spin_scattering(
                spin,
                &sites,
                &[0.0; 4],
                f64::NAN,
                SpinComponent::Plus
            )),
            "spin_scattering: q must be finite, got NaN"
        );
        assert_eq!(
            message(spin_scattering(
                spin,
                &sites,
                &[0.0, f64::NAN, 0.0, 0.0],
                0.0,
                SpinComponent::Z
            )),
            "spin_scattering: the positions must be finite"
        );
        assert_eq!(
            message(density_scattering(&space, &[], &[], 0.0)),
            "density_scattering: one position per factor, got 0 for 0"
        );
        let not_mode = message(density_scattering(spin, &sites, &[0.0; 4], 0.0));
        assert!(
            not_mode.starts_with("density_scattering: the factor ")
                && not_mode.ends_with(" is not a fermionic mode"),
            "{not_mode}"
        );
    }
}
