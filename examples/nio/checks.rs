//
// Project : RustED (风荷)
// File    : examples/nio/checks.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the checks of the study, their report and the checks of the
//           single-ion model and spectra
//

//! A check: a value that must not exceed a limit or must reach a floor.
//! The checks of the single-ion model: the sectors, the Hermiticity of
//! the two Hamiltonians, the conventions of the one-body terms, the
//! orbitals of the cubic field and the energies of the configurations,
//! each with the negative control that has to fail. The checks of its
//! static spectra: the terms of the levels, their parentage under the
//! spin-orbit coupling, the strength of the absorption and the peaks of
//! the absorption and of the scattering against the published ones.

use std::f64::consts::PI;
use std::ops::Range;
use std::sync::OnceLock;
use std::time::Instant;

use rusted::atomic::CrystalField;
use rusted::blocks::BlockBasis;
use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::operators::Expr;
use rusted::thermal::ThermalState;
use rusted::xray::SpectralCurve;

use crate::assignment::{Level, Term, Tracking};
use crate::model::{Field, Ion, Monopoles, Parameters};
use crate::spectra::{Broaden, Line, Scatter, Solved};
use crate::tables::Tables;

use crate::model::{EG, T2G};

use rusted::atomic::crystal_field;
use rusted::xray::spectroscopy_sectors;

use crate::assignment::{characters, levels, rotations, symmetry, terms, track};
use crate::model::{build, centroid, d_modes, hopping, l_modes, p_modes, rebuilt, valence_modes};
use crate::spectra::{
    absorption, channels, cut, gather, gaussian, geometry, lines, maxima, mean, mean_maps, peak,
    scattering, scattering_lines, stepped, sum, transfer, value_at,
};
use crate::spectra::{absorption_of, combine, scaled, scattering_of};
use crate::tables::{f, s, u};

/// The aligned energy of the maximum of the `L3` edge, in eV.
pub const L3: f64 = 853.0;

/// The inverse temperature that leaves the ground level alone, equally
/// populated, in `1 / eV`: a level 1 eV above it holds `e^{-10^4}` of
/// the weight, and the rounding of 1e-15 eV in the energies of a
/// degenerate level changes a weight by 1e-11.
pub const BETA_GROUND: f64 = 1.0e4;

/// The squared norm of the dipole summed over the polarization channels
/// `x`, `y` and `z`, from the full `2p` shell into a `3d` spin orbital,
/// whatever the orbital: the squared matrix elements of `e . r^` between
/// the normalized harmonics, the integrals of the products of three
/// solid harmonics, are in fifteenths `1, 1, 4` for `3z^2 - r^2`, `3,
/// 0, 3` for `zx`, `0, 3, 3` for `zy` and `3, 3, 0` for `x^2 - y^2` and
/// `xy`, for the channels `x`, `y`, `z`, each row summing to `2 / 5`.
const DIPOLE_NORM: f64 = 0.4;

/// The Boltzmann constant, in eV / K.
const K_B: f64 = 8.617333262e-5;

/// The half width of the Lorentzian of the core hole, in eV: the setting
/// of the study, then the two of its sensitivity.
pub const HALF_WIDTHS: [f64; 3] = [0.30, 0.20, 0.40];

/// The Gaussian width `sigma` of the final states of the scattering, in
/// eV: 90 meV at half maximum.
pub const SIGMA: f64 = 0.0382;

/// The incidence reported for the experiment, in degrees.
pub const INCIDENCE: f64 = 66.4;

/// The start of the run, the origin of the seconds of the checks.
static START: OnceLock<Instant> = OnceLock::new();

/// A number that may fail, with its error boxed.
type Outcome = Result<f64, Box<dyn std::error::Error>>;

/// The start of the run, taken once.
pub fn start() {
    START.get_or_init(Instant::now);
}

/// What a value has to do against its bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bound {
    /// The value does not exceed the limit.
    AtMost(f64),

    /// The value reaches the floor.
    AtLeast(f64),
}

/// A check: a value against its bound.
pub struct Check {
    /// The name of the check.
    pub name: String,

    /// The value of the check.
    pub value: f64,

    /// The bound of the value.
    pub bound: Bound,

    /// The seconds passed since the start of the run when the check was
    /// made.
    pub seconds: f64,
}

impl Check {
    /// The check that the `value` does not exceed the `limit`.
    pub fn at_most(name: &str, value: f64, limit: f64) -> Check {
        Check::new(name, value, Bound::AtMost(limit))
    }

    /// The check that the `value` reaches the `floor`.
    pub fn at_least(name: &str, value: f64, floor: f64) -> Check {
        Check::new(name, value, Bound::AtLeast(floor))
    }

    /// The check of the `value` against the `bound`.
    fn new(name: &str, value: f64, bound: Bound) -> Check {
        Check {
            name: name.to_owned(),
            value,
            bound,
            seconds: START.get_or_init(Instant::now).elapsed().as_secs_f64(),
        }
    }

    /// The value is finite and meets its bound.
    pub fn passed(&self) -> bool {
        if !self.value.is_finite() {
            return false;
        }
        match self.bound {
            Bound::AtMost(limit) => self.value <= limit,
            Bound::AtLeast(floor) => self.value >= floor,
        }
    }

    /// The number of the bound.
    fn bound_value(&self) -> f64 {
        match self.bound {
            Bound::AtMost(limit) => limit,
            Bound::AtLeast(floor) => floor,
        }
    }

    /// The sign of the bound.
    fn sign(&self) -> &'static str {
        match self.bound {
            Bound::AtMost(_) => "<=",
            Bound::AtLeast(_) => ">=",
        }
    }
}

/// Print the checks and write them to the table `name`, with the seconds
/// passed since the start of the run.
pub fn report(tables: &Tables, checks: &[Check], name: &str) -> std::io::Result<()> {
    let mut table = tables.open(
        name,
        &["check", "value", "sign", "bound", "passed", "seconds"],
    )?;
    for check in checks {
        println!(
            "{} {:10.3e} {} {:10.3e} {:8.1}s  {}",
            if check.passed() { "ok    " } else { "FAILED" },
            check.value,
            check.sign(),
            check.bound_value(),
            check.seconds,
            check.name
        );
        table.row(&[
            s(&check.name),
            f(check.value),
            s(check.sign()),
            f(check.bound_value()),
            s(if check.passed() { "yes" } else { "no" }),
            f(check.seconds),
        ])?;
    }
    Ok(())
}

/// The states of the `blocks`.
fn states(blocks: &[BlockBasis]) -> usize {
    blocks.iter().map(|block| block.sector().len()).sum()
}

/// `0` when `ok` holds, `1` when it does not.
fn held(ok: bool) -> f64 {
    if ok { 0.0 } else { 1.0 }
}

/// The distance of `x` from the interval `[lo, hi]`.
fn outside(x: f64, lo: f64, hi: f64) -> f64 {
    (lo - x).max(0.0) + (x - hi).max(0.0)
}

/// The checks of the single-ion model of the parameters of table S1. The
/// tables `parameters`, `sectors` and `configurations` are written.
pub fn model(tables: &Tables) -> Result<Vec<Check>, Box<dyn std::error::Error>> {
    let p = Parameters::merzoni();
    let mut table = tables.open("parameters", &["name", "value", "unit", "source"])?;
    for (name, value, source) in p.table() {
        table.row(&[s(name), f(value), s("eV"), s(source)])?;
    }

    let mut checks = Vec::new();
    let ion = build(&p, Monopoles::Slater, &EG, &T2G, 1.0)?;

    // the sectors: C(20, 18) states without a core hole, 6 C(20, 19) with one
    let mut table = tables.open("sectors", &["sector", "states", "expected"])?;
    for (name, blocks, expected) in [
        ("without a core hole", &ion.initial, 190),
        ("with one 2p hole", &ion.holes, 120),
    ] {
        let found = states(blocks);
        table.row(&[s(name), u(found), u(expected)])?;
        checks.push(Check::at_most(
            &format!("sector {name}: |states - {expected}|"),
            (found as f64 - expected as f64).abs(),
            0.0,
        ));
    }

    // the Hamiltonians are Hermitian on their sectors
    for (name, h, blocks) in [
        ("without a core hole", &ion.h_initial, &ion.initial),
        ("with one 2p hole", &ion.h_hole, &ion.holes),
    ] {
        let worst = blocks
            .iter()
            .map(|block| asymmetry(h, &ion.space, block.sector()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .fold(0.0, f64::max);
        checks.push(Check::at_most(
            &format!("Hermiticity of the Hamiltonian {name}"),
            worst,
            1e-12,
        ));
    }

    // the hopping lifted is the block assembled, in the one-electron
    // sector of the valence modes
    let (valence, core) = (valence_modes(), p_modes());
    let sector =
        Sector::from_occupations(&ion.space, &[(valence.as_slice(), 1), (core.as_slice(), 6)])?;
    let lifted = hopping(p.v_eg, p.v_t2g);
    let assembled = Expr::from_one_body(&ion.space, &valence, &lifted)?
        .assemble(&ion.space, &sector, &sector, 0.0)?;
    let (assembled, lifted) = (&assembled, &lifted);
    let worst = (0..20)
        .flat_map(|i| (0..20).map(move |j| (assembled.get(i, j) - lifted.get(i, j)).abs()))
        .fold(0.0, f64::max);
    checks.push(Check::at_most(
        "the hopping lifted is the block assembled",
        worst,
        1e-14,
    ));

    // the cubic field: the e_g orbitals 0 and 3 high, the t_2g ones low
    for (name, ten_dq, expected) in [
        ("3d", p.ten_dq, [0.45, -0.30, -0.30, 0.45, -0.30]),
        ("ligand", p.ten_dq_l, [0.864, -0.576, -0.576, 0.864, -0.576]),
    ] {
        let field = crystal_field(CrystalField::Cubic { ten_dq })?;
        let worst = (0..5)
            .map(|a| (field.get(a, a).re - expected[a]).abs())
            .fold(0.0, f64::max);
        checks.push(Check::at_most(
            &format!("the cubic field of the {name} shell, e_g 0 and 3 high"),
            worst,
            1e-12,
        ));
    }
    checks.push(Check::at_most(
        "the e_g list against the sign of the cubic field",
        mismatch(&EG)?,
        0.0,
    ));
    checks.push(Check::at_least(
        "control: the [0, 4] list of the documentation against the cubic field",
        mismatch(&[0, 4])?,
        1.0,
    ));

    // the hopping has no diagonal element: the trace of a complete sector
    // is the same with and without it, which lets the configurations be
    // taken with the hopping switched off
    let still = build(&p, Monopoles::Slater, &EG, &T2G, 0.0)?;
    for (name, with, without) in [
        (
            "without a core hole",
            traces(&ion.h_initial, &ion, &ion.initial)?,
            traces(&still.h_initial, &still, &still.initial)?,
        ),
        (
            "with one 2p hole",
            traces(&ion.h_hole, &ion, &ion.holes)?,
            traces(&still.h_hole, &still, &still.holes)?,
        ),
    ] {
        checks.push(Check::at_most(
            &format!("the hopping leaves the trace of the sector {name} alone"),
            (with - without).abs() / (1.0 + with.abs()),
            1e-10,
        ));
    }

    // the energies of the configurations: d9 L9 lies Delta above d8 L10,
    // and with a 2p hole 2p5 d10 L9 lies 3.5 eV above 2p5 d9 L10
    let (d, l) = (d_modes(), l_modes());
    let mut table = tables.open(
        "configurations",
        &[
            "monopoles",
            "hamiltonian",
            "configuration",
            "states",
            "centroid",
        ],
    )?;
    for monopoles in [Monopoles::Slater, Monopoles::Averages] {
        let ion = build(&p, monopoles, &EG, &T2G, 0.0)?;
        let mut average = |h: &Expr, n_p: usize, n_d: usize, n_l: usize| -> Outcome {
            let (count, energy) = centroid(
                h,
                &ion.space,
                &[
                    (d.as_slice(), n_d),
                    (l.as_slice(), n_l),
                    (core.as_slice(), n_p),
                ],
            )?;
            table.row(&[
                s(monopoles.name()),
                s(if n_p == 6 { "initial" } else { "hole" }),
                s(&format!("2p^{n_p} 3d^{n_d} L^{n_l}")),
                u(count),
                f(energy),
            ])?;
            Ok(energy)
        };
        for (label, gap, target) in [
            (
                "d9 L9 - d8 L10",
                average(&ion.h_initial, 6, 9, 9)? - average(&ion.h_initial, 6, 8, 10)?,
                4.7,
            ),
            (
                "2p5 d10 L9 - 2p5 d9 L10",
                average(&ion.h_hole, 5, 10, 9)? - average(&ion.h_hole, 5, 9, 10)?,
                3.5,
            ),
        ] {
            let departure = (gap - target).abs();
            let name = format!("{}, {label} against {target:.3} eV", monopoles.name());
            checks.push(match monopoles {
                Monopoles::Slater => Check::at_most(&name, departure, 1e-8),
                Monopoles::Averages => Check::at_least(&format!("control: {name}"), departure, 1.0),
            });
        }
    }

    // the control: the valence electrons resolved by spin, which the
    // spin-orbit coupling of the 3d shell does not keep
    let up: Vec<FactorId> = (0..26).filter(|k| k % 2 == 0).map(FactorId::new).collect();
    let down: Vec<FactorId> = (0..26).filter(|k| k % 2 == 1).map(FactorId::new).collect();
    let refused = spectroscopy_sectors(
        &ion.space,
        &ion.h_initial,
        &ion.h_hole,
        &ion.transition,
        &[(up.as_slice(), 9), (down.as_slice(), 9)],
    )
    .is_err();
    checks.push(Check::at_most(
        "control: valence electrons resolved by spin are refused",
        if refused { 0.0 } else { 1.0 },
        0.0,
    ));
    Ok(checks)
}

/// What became, at the full coupling, of the four levels the study
/// refers to: the ground level, the exciton, the `3T_2g` term of `d9 L`
/// and the lowest charge-transfer term.
pub struct Anchors {
    /// The mean energies of the exciton, of the `3T_2g` term and of the
    /// lowest charge-transfer term above the lowest level at the full
    /// coupling, in eV.
    pub exciton_energy: f64,
    pub t2g_energy: f64,
    pub lowest_energy: f64,

    /// The smallest matched squared overlap met on the way, of the four
    /// parents.
    pub smallest: [f64; 4],

    /// The steps taken on the way, of the four parents.
    pub steps: [usize; 4],

    /// The tracking of the four parents from vanishing coupling to the
    /// full one: the ground level, the exciton, the `3T_2g` term and the
    /// lowest charge-transfer term.
    pub parents: Vec<Tracking>,
}

/// The static spectra of the single ion of the parameters of table S1
/// and their checks: the terms of the levels and their parentage under
/// the spin-orbit coupling, the strength of the absorption, and the
/// peaks of the absorption and of the scattering against the published
/// ones. The tables `terms`, `tracking`, `levels`, `hole_states`,
/// `xas_lines`, `xas`, `rixs_lines`, `rixs_cuts`, `rixs_map` and `peaks`
/// are written. The parameters `p` are those of table S1 or a sensitivity
/// set derived from them.
pub fn single_ion(
    tables: &Tables,
    p: Parameters,
) -> Result<Vec<Check>, Box<dyn std::error::Error>> {
    let mut checks = Vec::new();
    let solved = Solved::new(build(&p, Monopoles::Slater, &EG, &T2G, 1.0)?)?;
    let still = Solved::new(rebuilt(
        &solved.ion,
        &Parameters { zeta_d: 0.0, ..p },
        Field::NONE,
    )?)?;
    let anchors = assignment(tables, &solved, &still, &p, &mut checks)?;
    spectra_of_ground(tables, &solved, &anchors, &p, &mut checks)?;
    Ok(checks)
}

/// The terms of the levels of the ion at vanishing spin-orbit coupling,
/// their parentage at the full coupling and the character of the
/// eigenstates, with their checks. The tables `terms`, `tracking`,
/// `levels` and `hole_states` are written.
fn assignment(
    tables: &Tables,
    solved: &Solved,
    still: &Solved,
    p: &Parameters,
    checks: &mut Vec<Check>,
) -> Result<Anchors, Box<dyn std::error::Error>> {
    if solved.first.blocks().len() != 1 || still.first.blocks().len() != 1 {
        return Err("the valence electrons do not form one block".into());
    }
    let (space, valence) = (&solved.ion.space, valence_modes());
    for (rotation, (unitarity, commutator)) in rotations().iter().zip(symmetry(
        space,
        &valence,
        &still.ion.h_initial,
        still.first.blocks()[0].basis.sector(),
    )?) {
        checks.push(Check::at_most(
            &format!("the rotation {} is unitary on the sector", rotation.0),
            unitarity,
            1e-12,
        ));
        checks.push(Check::at_most(
            &format!(
                "the rotation {} commutes with the Hamiltonian at zero coupling",
                rotation.0
            ),
            commutator,
            1e-11,
        ));
    }

    // the terms at vanishing coupling
    let zero = characters(space, &still.first);
    let spectroscopic_terms = terms(space, &valence, &still.first, &zero[0])?;
    let mean_weight = |level: &Level, n_d: usize, n_l: usize, n_p: usize| -> f64 {
        level
            .states
            .clone()
            .map(|m| zero[0][m].weight(n_d, n_l, n_p))
            .sum::<f64>()
            / level.states.len() as f64
    };
    let mean_count = |level: &Level| -> f64 {
        level.states.clone().map(|m| zero[0][m].n_d).sum::<f64>() / level.states.len() as f64
    };
    let mut table = tables.open(
        "terms",
        &[
            "level",
            "energy",
            "degeneracy",
            "spin_degeneracy",
            "chi_c3",
            "chi_c2z",
            "chi_c2prime",
            "term",
            "P_d8",
            "P_d9L",
            "P_d10L2",
            "n_d",
        ],
    )?;
    for (k, level) in spectroscopic_terms.iter().enumerate() {
        table.row(&[
            u(k),
            f(level.energy),
            u(level.states.len()),
            f(level.spin_degeneracy()),
            f(level.found[0]),
            f(level.found[1]),
            f(level.found[2]),
            s(level.term.map(Term::name).unwrap_or("unresolved")),
            f(mean_weight(level, 8, 10, 6)),
            f(mean_weight(level, 9, 9, 6)),
            f(mean_weight(level, 10, 8, 6)),
            f(mean_count(level)),
        ])?;
    }

    // the ground level: 3A2g of d8
    let ground = &spectroscopic_terms[0];
    let d8 = mean_weight(ground, 8, 10, 6);
    checks.push(Check::at_most(
        "at zero coupling: S (S + 1) of the ground level against 2",
        (ground.s2 - 2.0).abs(),
        1e-6,
    ));
    checks.push(Check::at_most(
        "at zero coupling: the ground level is A2g",
        held(ground.term == Some(Term::A2)),
        0.0,
    ));
    checks.push(Check::at_least(
        "at zero coupling: P(d8) of the ground level",
        d8,
        0.5,
    ));
    checks.push(Check::at_most(
        "at zero coupling: the ground level holds three states",
        (ground.states.len() as f64 - 3.0).abs(),
        0.0,
    ));

    // the exciton of the paper: the lowest triplet A2g of d9 L, the level
    // its 56th eigenstate belongs to. The lowest charge-transfer term lies
    // below it and the triplet T2g of d9 L above it.
    let exciton = spectroscopic_terms
        .iter()
        .find(|level| {
            (level.s2 - 2.0).abs() <= 1e-6
                && level.term == Some(Term::A2)
                && mean_weight(level, 9, 9, 6) > 0.5
        })
        .ok_or("no level of the ion is a triplet A2g of the charge-transfer configuration")?;
    checks.push(Check::at_most(
        "at zero coupling: the exciton level holds three states",
        (exciton.states.len() as f64 - 3.0).abs(),
        0.0,
    ));

    // the triplet T2g of d9 L
    let t2g = spectroscopic_terms
        .iter()
        .find(|level| {
            (level.s2 - 2.0).abs() <= 1e-6
                && level.term == Some(Term::T2)
                && mean_weight(level, 9, 9, 6) > 0.5
        })
        .ok_or("no level of the ion is a triplet T2g of the charge-transfer configuration")?;
    checks.push(Check::at_most(
        "at zero coupling: the 3T2g level holds nine states",
        (t2g.states.len() as f64 - 9.0).abs(),
        0.0,
    ));

    // the lowest charge-transfer term: the lowest level of more d9 L than
    // 3d8 character, of pure d9 L
    let term = spectroscopic_terms
        .iter()
        .find(|level| mean_weight(level, 9, 9, 6) > 0.99)
        .ok_or("no level of the ion is of the charge-transfer configuration")?;
    checks.push(Check::at_most(
        "at zero coupling: the lowest charge-transfer level is of pure d9 L",
        1.0 - mean_weight(term, 9, 9, 6),
        1e-9,
    ));
    checks.push(Check::at_least(
        "at zero coupling: the exciton parent lies above the lowest charge-transfer term",
        exciton.energy - term.energy,
        0.1,
    ));
    checks.push(Check::at_least(
        "at zero coupling: the 3T2g term lies above the exciton",
        t2g.energy - exciton.energy,
        0.1,
    ));

    // the four followed to the full coupling
    let followed = [
        track(&solved.ion, p, &still.first, &ground.states, 20)?,
        track(&solved.ion, p, &still.first, &exciton.states, 20)?,
        track(&solved.ion, p, &still.first, &t2g.states, 20)?,
        track(&solved.ion, p, &still.first, &term.states, 20)?,
    ];
    for (name, t) in ["ground", "exciton", "3T2g", "lowest term"]
        .iter()
        .zip(followed.iter())
    {
        checks.push(Check::at_least(
            &format!(
                "the {name} level followed to the full coupling: smallest matched squared overlap"
            ),
            t.smallest,
            0.90,
        ));
    }
    let evals = &solved.first.blocks()[0].evals;
    let physical = levels(evals, 1e-6);
    let lowest = &physical[0];
    checks.push(Check::at_most(
        "at full coupling: the lowest level holds three states",
        (lowest.len() as f64 - 3.0).abs(),
        0.0,
    ));
    checks.push(Check::at_least(
        "at full coupling: the gap above the lowest level in eV",
        evals[lowest.end] - evals[lowest.start],
        0.1,
    ));
    for (name, t, size) in [
        ("ground", &followed[0], 3.0),
        ("exciton", &followed[1], 3.0),
        ("3T2g", &followed[2], 9.0),
        ("lowest term", &followed[3], 10.0),
    ] {
        checks.push(Check::at_most(
            &format!("the weights of the {name} parent sum to the number of its states"),
            (t.weights.iter().sum::<f64>() - size).abs(),
            1e-9,
        ));
    }
    checks.push(Check::at_least(
        "at full coupling: the share of the ground parent on the lowest level",
        followed[0].weights[lowest.clone()].iter().sum::<f64>() / 3.0,
        0.9,
    ));
    // the level of the 56th eigenstate of the paper, the first index being
    // one, is the exciton's
    let paper = physical
        .iter()
        .find(|level| level.contains(&(PAPER_STATE - 1)))
        .ok_or("no level holds the 56th eigenstate")?;
    checks.push(Check::at_least(
        "at full coupling: the share of the exciton parent on the level of the 56th eigenstate",
        followed[1].weights[paper.clone()].iter().sum::<f64>() / 3.0,
        0.9,
    ));
    // the weights of a parent sum to the number of its states: its mean
    // energy is the weighted mean over the levels
    let mean = |t: &Tracking| -> f64 {
        physical
            .iter()
            .map(|level| {
                t.weights[level.clone()].iter().sum::<f64>() * (evals[level.start] - evals[0])
            })
            .sum::<f64>()
            / t.weights.iter().sum::<f64>()
    };
    let (exciton_energy, t2g_energy, lowest_energy) =
        (mean(&followed[1]), mean(&followed[2]), mean(&followed[3]));

    let mut table = tables.open(
        "tracking",
        &[
            "level",
            "energy",
            "degeneracy",
            "ground_parent",
            "exciton_parent",
            "t2g_parent",
            "lowest_parent",
        ],
    )?;
    for (k, level) in physical.iter().enumerate() {
        table.row(&[
            u(k),
            f(evals[level.start] - evals[0]),
            u(level.len()),
            f(followed[0].weights[level.clone()].iter().sum::<f64>()),
            f(followed[1].weights[level.clone()].iter().sum::<f64>()),
            f(followed[2].weights[level.clone()].iter().sum::<f64>()),
            f(followed[3].weights[level.clone()].iter().sum::<f64>()),
        ])?;
    }

    // the character of the eigenstates at the full coupling
    let full = characters(space, &solved.first);
    let mut table = tables.open(
        "levels",
        &[
            "index",
            "energy",
            "n_d",
            "n_l",
            "n_p",
            "sz2",
            "P_d8",
            "P_d9L",
            "P_d10L2",
            "ground_parent",
            "exciton_parent",
            "t2g_parent",
            "lowest_parent",
        ],
    )?;
    for m in 0..evals.len() {
        let c = &full[0][m];
        table.row(&[
            u(m),
            f(evals[m] - evals[0]),
            f(c.n_d),
            f(c.n_l),
            f(c.n_p),
            f(c.sz2),
            f(c.weight(8, 10, 6)),
            f(c.weight(9, 9, 6)),
            f(c.weight(10, 8, 6)),
            f(followed[0].weights[m]),
            f(followed[1].weights[m]),
            f(followed[2].weights[m]),
            f(followed[3].weights[m]),
        ])?;
    }
    let intermediate = characters(space, &solved.hole);
    let mut table = tables.open(
        "hole_states",
        &[
            "block", "index", "energy", "n_d", "n_l", "n_p", "P_d10L9", "P_d9L10", "P_d8L11",
        ],
    )?;
    for (q, block) in solved.hole.blocks().iter().enumerate() {
        for (n, &energy) in block.evals.iter().enumerate() {
            let c = &intermediate[q][n];
            table.row(&[
                u(q),
                u(n),
                f(energy),
                f(c.n_d),
                f(c.n_l),
                f(c.n_p),
                f(c.weight(10, 9, 5)),
                f(c.weight(9, 10, 5)),
                f(c.weight(8, 11, 5)),
            ])?;
        }
    }
    Ok(Anchors {
        exciton_energy,
        t2g_energy,
        lowest_energy,
        smallest: [
            followed[0].smallest,
            followed[1].smallest,
            followed[2].smallest,
            followed[3].smallest,
        ],
        steps: [
            followed[0].steps,
            followed[1].steps,
            followed[2].steps,
            followed[3].steps,
        ],
        parents: followed.into_iter().collect(),
    })
}

/// The fraction of the photo-excited sites in the mixture, that of the
/// experiment.
const EXCITED: f64 = 0.10;

/// The windows of the energy-gain peak and of the positive feature, in
/// eV of the loss.
pub const GAIN_WINDOW: (f64, f64) = (-1.5, -0.2);
const FEATURE_WINDOW: (f64, f64) = (0.3, 0.9);

/// The windows of the two energy-gain lines of the `3T_2g` term, towards
/// the exciton and towards the lowest charge-transfer term, in eV of the
/// loss.
const T2G_TO_EXCITON: (f64, f64) = (-0.8, -0.3);
const T2G_TO_LOWEST: (f64, f64) = (-1.4, -0.8);

/// The measured energies of the energy-gain peak and of the positive
/// feature, in eV of the loss.
const MEASURED: [f64; 2] = [-0.75, 0.60];

/// The pre-edge of the experiment and the window of the calculated one,
/// in eV.
pub const PRE_EDGE: f64 = 851.8;
pub const PRE_EDGE_WINDOW: (f64, f64) = (849.0, 852.5);

/// The eigenstate the paper took for its exciton, the first index being
/// one.
const PAPER_STATE: usize = 56;

/// The cuts of the ensembles at one incident energy, in the geometry of
/// the experiment.
struct Cut {
    /// The incident energy, in eV.
    at: f64,

    /// The cut of the ground level.
    ground: SpectralCurve,

    /// The cut of the exciton.
    exciton: SpectralCurve,

    /// The cut of the `3T_2g` term.
    t2g: SpectralCurve,

    /// The cut of the lowest charge-transfer term.
    lowest: SpectralCurve,

    /// The cut of the mixture.
    mixture: SpectralCurve,
}

/// The spectra of the charge-transfer exciton of the paper and their
/// checks: the components from the ground level, from the exciton, the
/// level holding the 56th eigenstate of the paper, from the `3T_2g` term
/// of `d9 L` and from the lowest charge-transfer term; the mixture of the
/// ground level and of the exciton in the proportion of the experiment;
/// and the cuts at the main resonance, at the pre-edge of the experiment
/// and at the calculated pre-edge. The edge offset is that of the
/// parameters of table S1, frozen for every parameter set. Besides the
/// tables of the assignment, `exciton_weights`, `exciton_xas`,
/// `exciton_rixs`, `exciton_rixs_lines`, `exciton_characters` and
/// `exciton_peaks` are written.
pub fn exciton(tables: &Tables, p: Parameters) -> Result<Vec<Check>, Box<dyn std::error::Error>> {
    let reference = Parameters::merzoni();
    let mut checks = Vec::new();

    // the edge offset of the parameters of table S1, frozen for every set
    let solved = Solved::new(build(&reference, Monopoles::Slater, &EG, &T2G, 1.0)?)?;
    let polarizations = channels(&solved.ion)?;
    let (_, population) = ground(&solved);
    let offset = edge_offset(&solved, &polarizations, &population)?;
    let solved = if p == reference {
        solved
    } else {
        Solved::new(build(&p, Monopoles::Slater, &EG, &T2G, 1.0)?)?
    };
    let polarizations = channels(&solved.ion)?;
    let still = Solved::new(rebuilt(
        &solved.ion,
        &Parameters { zeta_d: 0.0, ..p },
        Field::NONE,
    )?)?;
    let anchors = assignment(tables, &solved, &still, &p, &mut checks)?;

    // the ensembles: the populations of the eigenstates without a core hole
    let evals = &solved.first.blocks()[0].evals;
    let n = evals.len();
    let physical = levels(evals, 1e-6);
    let [ground_parent, exciton_parent, t2g_parent, lowest_parent] = &anchors.parents[..] else {
        return Err("four parents are tracked".into());
    };
    let carried =
        |t: &Tracking, level: &Range<usize>| -> f64 { t.weights[level.clone()].iter().sum() };
    let ground_population = ground(&solved).1.remove(0);
    // the levels that carry a parent at the full coupling hold at least a
    // tenth of a state of it; the population of a parent is its weights on
    // those levels alone, the leakage elsewhere dropped
    let restricted = |t: &Tracking| -> (Vec<f64>, f64) {
        let mut population = vec![0.0; n];
        let mut kept = 0.0;
        for level in physical.iter().filter(|level| carried(t, level) >= 0.10) {
            for m in level.clone() {
                population[m] = t.weights[m];
                kept += t.weights[m];
            }
        }
        for weight in &mut population {
            *weight /= kept;
        }
        (population, kept)
    };
    let (exciton_population, exciton_kept) = restricted(exciton_parent);
    let (t2g_population, t2g_kept) = restricted(t2g_parent);
    let (lowest_population, lowest_kept) = restricted(lowest_parent);
    let mixture: Vec<f64> = ground_population
        .iter()
        .zip(&exciton_population)
        .map(|(g, e)| (1.0 - EXCITED) * g + EXCITED * e)
        .collect();
    for (name, population) in [
        ("ground", &ground_population),
        ("exciton", &exciton_population),
        ("3T2g term", &t2g_population),
        ("lowest term", &lowest_population),
        ("mixture", &mixture),
    ] {
        checks.push(Check::at_most(
            &format!("the populations of the {name} ensemble sum to one"),
            (population.iter().sum::<f64>() - 1.0).abs(),
            1e-12,
        ));
    }
    let full = characters(&solved.ion.space, &solved.first);
    let mut table = tables.open(
        "exciton_weights",
        &[
            "state",
            "energy",
            "P_d8",
            "P_d9L",
            "ground_parent",
            "exciton_parent",
            "t2g_parent",
            "lowest_parent",
            "ground",
            "exciton",
            "t2g",
            "lowest",
            "mixture",
        ],
    )?;
    for m in 0..n {
        let c = &full[0][m];
        table.row(&[
            u(m),
            f(evals[m] - evals[0]),
            f(c.weight(8, 10, 6)),
            f(c.weight(9, 9, 6)),
            f(ground_parent.weights[m]),
            f(exciton_parent.weights[m]),
            f(t2g_parent.weights[m]),
            f(lowest_parent.weights[m]),
            f(ground_population[m]),
            f(exciton_population[m]),
            f(t2g_population[m]),
            f(lowest_population[m]),
            f(mixture[m]),
        ])?;
    }

    // the absorption of the ensembles on the aligned grid
    let aligned = stepped(845.0, 875.0, 0.01);
    let raw: Vec<f64> = aligned.iter().map(|e| e - offset).collect();
    let isotropic = |population: &[f64]| -> Result<SpectralCurve, Error> {
        let ensemble = solved.ensemble(&[population.to_vec()])?;
        Ok(mean(
            &polarizations
                .iter()
                .map(|d| absorption_of(&solved, &ensemble, d, &raw, HALF_WIDTHS[0]))
                .collect::<Result<Vec<_>, _>>()?,
        ))
    };
    let (xas_ground, xas_exciton, xas_t2g, xas_lowest, xas_mixture) = (
        isotropic(&ground_population)?,
        isotropic(&exciton_population)?,
        isotropic(&t2g_population)?,
        isotropic(&lowest_population)?,
        isotropic(&mixture)?,
    );
    let state = solved.thermal(BETA_GROUND)?;
    let thermal = mean(
        &polarizations
            .iter()
            .map(|d| absorption(&solved, &state, d, &raw, HALF_WIDTHS[0]))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let top = peak(&thermal, 851.0, 855.0).map_or(1.0, |(_, i)| i);
    checks.push(Check::at_most(
        "the ensemble of the ground level is the thermal absorption, at the peak",
        departure(&xas_ground, &thermal) / top,
        1e-8,
    ));
    let mixed = combine(&[&xas_ground, &xas_exciton], &[1.0 - EXCITED, EXCITED]);
    checks.push(Check::at_most(
        "the mixture of the absorption is the weighted sum of its components, at the peak",
        departure(&xas_mixture, &mixed) / top,
        1e-8,
    ));
    let (incoming, outgoing) = geometry(&solved.ion, (90.0 - INCIDENCE) * PI / 180.0)?;
    let polarized = |population: &[f64]| -> Result<SpectralCurve, Error> {
        let ensemble = solved.ensemble(&[population.to_vec()])?;
        absorption_of(&solved, &ensemble, &incoming, &raw, HALF_WIDTHS[0])
    };
    let (pi_ground, pi_exciton, pi_t2g, pi_lowest, pi_mixture) = (
        polarized(&ground_population)?,
        polarized(&exciton_population)?,
        polarized(&t2g_population)?,
        polarized(&lowest_population)?,
        polarized(&mixture)?,
    );
    let xas_difference = combine(&[&xas_mixture, &xas_ground], &[1.0, -1.0]);
    let pi_difference = combine(&[&pi_mixture, &pi_ground], &[1.0, -1.0]);
    let mut table = tables.open(
        "exciton_xas",
        &[
            "energy",
            "ground",
            "exciton",
            "t2g",
            "lowest",
            "mixture",
            "difference",
            "pi_ground",
            "pi_exciton",
            "pi_t2g",
            "pi_lowest",
            "pi_mixture",
            "pi_difference",
        ],
    )?;
    for (k, &energy) in aligned.iter().enumerate() {
        table.row(&[
            f(energy),
            f(xas_ground.intensity[k]),
            f(xas_exciton.intensity[k]),
            f(xas_t2g.intensity[k]),
            f(xas_lowest.intensity[k]),
            f(xas_mixture.intensity[k]),
            f(xas_difference.intensity[k]),
            f(pi_ground.intensity[k]),
            f(pi_exciton.intensity[k]),
            f(pi_t2g.intensity[k]),
            f(pi_lowest.intensity[k]),
            f(pi_mixture.intensity[k]),
            f(pi_difference.intensity[k]),
        ])?;
    }

    // the absorption of an ensemble: the strongest maximum of its
    // absorption below the main resonance. The curves sit on the raw grid,
    // the aligned one shifted by the edge offset.
    let pre_edge = |curve: &SpectralCurve| -> Option<f64> {
        maxima(
            curve,
            PRE_EDGE_WINDOW.0 - offset,
            PRE_EDGE_WINDOW.1 - offset,
        )
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(x, _)| x + offset)
    };
    let (exciton_pre, t2g_pre, lowest_pre, mixture_pre) = (
        pre_edge(&xas_exciton),
        pre_edge(&xas_t2g),
        pre_edge(&xas_lowest),
        pre_edge(&xas_mixture),
    );

    // the scattering of the ensembles at the incident energies
    let loss = stepped(-2.0, 4.0, 0.005);
    let keep = Broaden {
        gamma_h: HALF_WIDTHS[0],
        sigma: SIGMA,
        elastic: true,
    };
    let pi_cut = |population: &[f64], at: f64| -> Result<SpectralCurve, Error> {
        let ensemble = solved.ensemble(&[population.to_vec()])?;
        Ok(sum(&outgoing
            .iter()
            .map(|d| -> Result<SpectralCurve, Error> {
                Ok(cut(
                    &scattering_of(
                        &solved,
                        &ensemble,
                        &incoming,
                        d,
                        &[at - offset],
                        &loss,
                        keep,
                    )?,
                    0,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?))
    };
    let same: Vec<(Expr, Expr)> = polarizations
        .iter()
        .map(|d| (d.clone(), d.dagger()))
        .collect();
    let same_cut = |population: &[f64], at: f64| -> Result<SpectralCurve, Error> {
        let ensemble = solved.ensemble(&[population.to_vec()])?;
        Ok(mean(
            &same
                .iter()
                .map(|(d_in, d_out)| -> Result<SpectralCurve, Error> {
                    Ok(cut(
                        &scattering_of(
                            &solved,
                            &ensemble,
                            d_in,
                            d_out,
                            &[at - offset],
                            &loss,
                            keep,
                        )?,
                        0,
                    ))
                })
                .collect::<Result<Vec<_>, _>>()?,
        ))
    };
    let static_pi = |at: f64| -> Result<SpectralCurve, Error> {
        Ok(sum(&outgoing
            .iter()
            .map(|d| -> Result<SpectralCurve, Error> {
                Ok(cut(
                    &scattering(&solved, &state, &incoming, d, &[at - offset], &loss, keep)?,
                    0,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?))
    };
    let mut incidents: Vec<(&str, f64)> = vec![
        ("main resonance", L3),
        ("pre-edge of the experiment", PRE_EDGE),
    ];
    if let Some(pre) = exciton_pre
        && (pre - PRE_EDGE).abs() > 0.02
    {
        incidents.push(("calculated pre-edge", pre));
    }
    let mut table = tables.open(
        "exciton_rixs",
        &[
            "cut",
            "incident",
            "loss",
            "pi_ground",
            "pi_exciton",
            "pi_t2g",
            "pi_lowest",
            "pi_mixture",
            "pi_difference",
            "same_ground",
            "same_exciton",
            "same_mixture",
        ],
    )?;
    let mut cuts: Vec<Cut> = Vec::new();
    for (label, at) in &incidents {
        let (ground_cut, exciton_cut, t2g_cut, lowest_cut, mixture_cut) = (
            pi_cut(&ground_population, *at)?,
            pi_cut(&exciton_population, *at)?,
            pi_cut(&t2g_population, *at)?,
            pi_cut(&lowest_population, *at)?,
            pi_cut(&mixture, *at)?,
        );
        let difference = combine(&[&mixture_cut, &ground_cut], &[1.0, -1.0]);
        let (same_ground, same_exciton, same_mixture) = (
            same_cut(&ground_population, *at)?,
            same_cut(&exciton_population, *at)?,
            same_cut(&mixture, *at)?,
        );
        for (k, &x) in loss.iter().enumerate() {
            table.row(&[
                s(label),
                f(*at),
                f(x),
                f(ground_cut.intensity[k]),
                f(exciton_cut.intensity[k]),
                f(t2g_cut.intensity[k]),
                f(lowest_cut.intensity[k]),
                f(mixture_cut.intensity[k]),
                f(difference.intensity[k]),
                f(same_ground.intensity[k]),
                f(same_exciton.intensity[k]),
                f(same_mixture.intensity[k]),
            ])?;
        }
        cuts.push(Cut {
            at: *at,
            ground: ground_cut,
            exciton: exciton_cut,
            t2g: t2g_cut,
            lowest: lowest_cut,
            mixture: mixture_cut,
        });
    }

    // the ensembles against the thermal state, and the mixture against the
    // weighted sum of its components
    for at in [L3, PRE_EDGE] {
        let found = cuts.iter().find(|c| c.at == at).ok_or("a cut is missing")?;
        let top = peak(&found.ground, -2.0, 4.0).map_or(1.0, |(_, i)| i);
        let thermal_cut = static_pi(at)?;
        checks.push(Check::at_most(
            &format!(
                "the ensemble of the ground level is the thermal scattering at {at} eV, at the peak"
            ),
            departure(&found.ground, &thermal_cut) / top,
            1e-8,
        ));
        let mixed = combine(&[&found.ground, &found.exciton], &[1.0 - EXCITED, EXCITED]);
        checks.push(Check::at_most(
            &format!(
                "the mixture of the scattering at {at} eV is the weighted sum of its components, at the peak"
            ),
            departure(&found.mixture, &mixed) / top,
            1e-8,
        ));
    }
    let pre = cuts
        .iter()
        .find(|c| c.at == PRE_EDGE)
        .ok_or("the cut at the pre-edge is missing")?;
    let (ground_top, exciton_top) = (
        peak(&pre.ground, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        peak(&pre.exciton, -2.0, 4.0).map_or(1.0, |(_, i)| i),
    );
    let renormalized = combine(
        &[
            &scaled(&pre.ground, 1.0 / ground_top),
            &scaled(&pre.exciton, 1.0 / exciton_top),
        ],
        &[1.0 - EXCITED, EXCITED],
    );
    checks.push(Check::at_least(
        "control: the mixture of the peak-normalized components is not the mixture, at the peak",
        departure(&pre.mixture, &renormalized)
            / peak(&pre.mixture, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        1e-3,
    ));

    // the lines at the pre-edge, in the geometry of the experiment. The
    // energy-gain line of the exciton ends on the lowest charge-transfer
    // term, a level of pure d9 L that no hopping reaches, with its two
    // holes in e_g orbitals; the lowest term has none; the 3T2g term has
    // two, one on the exciton and one on the lowest term
    let pi_pairs: Vec<(Expr, Expr)> = outgoing
        .iter()
        .map(|d| (incoming.clone(), d.clone()))
        .collect();
    let exciton_lines = scattering_lines(
        &solved,
        &pi_pairs,
        std::slice::from_ref(&exciton_population),
        PRE_EDGE - offset,
        HALF_WIDTHS[0],
    )?;
    let t2g_lines = scattering_lines(
        &solved,
        &pi_pairs,
        std::slice::from_ref(&t2g_population),
        PRE_EDGE - offset,
        HALF_WIDTHS[0],
    )?;
    let lowest_lines = scattering_lines(
        &solved,
        &pi_pairs,
        std::slice::from_ref(&lowest_population),
        PRE_EDGE - offset,
        HALF_WIDTHS[0],
    )?;
    let weight = |line: &Scatter| -> f64 { line.intensity.iter().sum() };
    let within = |line: &Scatter, window: (f64, f64)| -> bool {
        window.0 <= line.loss && line.loss <= window.1
    };
    // the weight of the lines in the energy-gain window, and the parts of
    // it on the exciton parent, on the lowest term, on the charge-transfer
    // states and on the ground parent
    let split = |lines: &[Scatter]| -> (f64, f64, f64, f64, f64) {
        lines.iter().filter(|line| within(line, GAIN_WINDOW)).fold(
            (0.0, 0.0, 0.0, 0.0, 0.0),
            |parts, line| {
                let w = weight(line);
                let k = line.final_state.1;
                (
                    parts.0 + w,
                    parts.1
                        + if exciton_parent.weights[k] >= 0.5 {
                            w
                        } else {
                            0.0
                        },
                    parts.2
                        + if lowest_parent.weights[k] >= 0.5 {
                            w
                        } else {
                            0.0
                        },
                    parts.3
                        + if full[0][k].weight(9, 9, 6) >= 0.5 {
                            w
                        } else {
                            0.0
                        },
                    parts.4
                        + if ground_parent.weights[k] >= 0.5 {
                            w
                        } else {
                            0.0
                        },
                )
            },
        )
    };
    let (gain, _, to_lowest, to_transfer, to_ground) = split(&exciton_lines);
    let (t2g_gain, t2g_to_exciton, t2g_to_lowest, t2g_to_transfer, t2g_to_ground) =
        split(&t2g_lines);
    let (lowest_gain, _, _, _, _) = split(&lowest_lines);
    let lowest_total: f64 = lowest_lines.iter().map(weight).sum();
    checks.push(Check::at_least(
        "the energy-gain lines of the exciton at the pre-edge end on the lowest charge-transfer term",
        to_lowest / gain,
        0.90,
    ));
    checks.push(Check::at_most(
        "the energy-gain lines of the exciton at the pre-edge end on the ground parent",
        to_ground / gain,
        1e-6,
    ));
    // the lowest term has no energy-gain peak: its gain window holds at
    // most a percent of the intensity of its cut, the weak line left by
    // the spin-orbit mixing with the level of mixed character below it
    let lowest_ratio = peak(&pre.lowest, GAIN_WINDOW.0, GAIN_WINDOW.1).map_or(0.0, |(_, i)| i)
        / peak(&pre.lowest, -2.0, 4.0).map_or(1.0, |(_, i)| i);
    // a property of the parameters of table S1 alone: the weaker sets
    // move the level of mixed character closer and the peak appears
    if p == reference {
        checks.push(Check::at_most(
            "the lowest charge-transfer term has no energy-gain peak at the pre-edge, at a percent of its maximum",
            lowest_ratio,
            1e-2,
        ));
    }
    checks.push(Check::at_least(
        "the energy-gain lines of the 3T2g term at the pre-edge end on charge-transfer states",
        t2g_to_transfer / t2g_gain,
        0.90,
    ));
    checks.push(Check::at_most(
        "the energy-gain lines of the 3T2g term at the pre-edge end on the ground parent",
        t2g_to_ground / t2g_gain,
        1e-6,
    ));
    // the lines broadened against the library
    let sticks: Vec<(f64, f64)> = exciton_lines
        .iter()
        .map(|line| (line.loss, weight(line)))
        .collect();
    let mine = gaussian(&loss, &sticks, SIGMA);
    let worst = mine
        .iter()
        .zip(&pre.exciton.intensity)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
        / peak(&pre.exciton, -2.0, 4.0).map_or(1.0, |(_, i)| i);
    checks.push(Check::at_most(
        "the lines of the exciton at the pre-edge broadened against the library, at the peak",
        worst,
        1e-9,
    ));

    let mut table = tables.open(
        "exciton_rixs_lines",
        &[
            "ensemble",
            "loss",
            "intensity",
            "initial",
            "final",
            "final_energy",
            "P_d9L",
            "exciton_parent",
            "lowest_parent",
            "ground_parent",
        ],
    )?;
    for (name, lines) in [
        ("exciton", &exciton_lines),
        ("3T2g", &t2g_lines),
        ("lowest", &lowest_lines),
    ] {
        for line in lines {
            let k = line.final_state.1;
            table.row(&[
                s(name),
                f(line.loss),
                f(weight(line)),
                u(line.initial.1),
                u(k),
                f(evals[k] - evals[0]),
                f(full[0][k].weight(9, 9, 6)),
                f(exciton_parent.weights[k]),
                f(lowest_parent.weights[k]),
                f(ground_parent.weights[k]),
            ])?;
        }
    }
    let mut table = tables.open(
        "exciton_characters",
        &[
            "window",
            "rank",
            "final",
            "final_energy",
            "share",
            "P_d9L",
            "exciton_parent",
            "lowest_parent",
            "ground_parent",
        ],
    )?;
    for (name, bounds) in [
        ("energy gain", GAIN_WINDOW),
        ("positive feature", FEATURE_WINDOW),
    ] {
        let mut chosen: Vec<&Scatter> = exciton_lines
            .iter()
            .filter(|line| within(line, bounds))
            .collect();
        let total: f64 = chosen.iter().map(|line| weight(line)).sum();
        chosen.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
        for (rank, line) in chosen.iter().take(5).enumerate() {
            let k = line.final_state.1;
            table.row(&[
                s(name),
                u(rank + 1),
                u(k),
                f(evals[k] - evals[0]),
                f(weight(line) / total),
                f(full[0][k].weight(9, 9, 6)),
                f(exciton_parent.weights[k]),
                f(lowest_parent.weights[k]),
                f(ground_parent.weights[k]),
            ])?;
        }
    }

    // the reference numbers of the exciton at the pre-edge, and those of
    // the other ensembles
    let mut table = tables.open("exciton_peaks", &["quantity", "value", "note"])?;
    let mut row = |quantity: &str, value: f64, note: &str| -> std::io::Result<()> {
        table.row(&[s(quantity), f(value), s(note)])
    };
    let difference = combine(&[&pre.mixture, &pre.ground], &[1.0, -1.0]);
    for (name, bounds, measured) in [
        ("energy gain", GAIN_WINDOW, MEASURED[0]),
        ("positive feature", FEATURE_WINDOW, MEASURED[1]),
    ] {
        let found = window(&pre.exciton, bounds.0, bounds.1);
        let (position, centroid, area) = found.unwrap_or((f64::NAN, f64::NAN, 0.0));
        checks.push(Check::at_most(
            &format!("the exciton has a {name} at the pre-edge"),
            held(found.is_some()),
            0.0,
        ));
        row(
            &format!("exciton at {PRE_EDGE} eV: {name} peak"),
            position,
            "eV of the loss, the maximum of the pi cut",
        )?;
        row(
            &format!("exciton at {PRE_EDGE} eV: {name} centroid"),
            centroid,
            "eV of the loss, the centroid of the window",
        )?;
        row(
            &format!("exciton at {PRE_EDGE} eV: {name} area"),
            area,
            "the area of the window, arbitrary units",
        )?;
        row(
            &format!("exciton at {PRE_EDGE} eV: {name} peak minus the measured {measured} eV"),
            position - measured,
            "eV",
        )?;
    }
    for (name, bounds) in [
        ("towards the exciton", T2G_TO_EXCITON),
        ("towards the lowest term", T2G_TO_LOWEST),
    ] {
        row(
            &format!("3T2g term at {PRE_EDGE} eV: energy gain {name} peak"),
            window(&pre.t2g, bounds.0, bounds.1).map_or(f64::NAN, |w| w.0),
            "eV of the loss, the maximum of the pi cut",
        )?;
    }
    for (name, curve) in [
        ("3T2g term", &pre.t2g),
        ("lowest term", &pre.lowest),
        ("mixture", &pre.mixture),
        ("difference", &difference),
    ] {
        for (feature, bounds) in [
            ("energy-gain window", GAIN_WINDOW),
            ("positive feature window", FEATURE_WINDOW),
        ] {
            row(
                &format!("{name} at {PRE_EDGE} eV: maximum of the {feature}"),
                window(curve, bounds.0, bounds.1).map_or(f64::NAN, |w| w.0),
                "eV of the loss, the maximum of the pi cut",
            )?;
        }
    }
    row(
        &format!(
            "exciton at {PRE_EDGE} eV: share of the energy-gain window on the lowest charge-transfer term"
        ),
        to_lowest / gain,
        "the weight of its lines in the window, the geometry of the experiment",
    )?;
    row(
        &format!(
            "exciton at {PRE_EDGE} eV: share of the energy-gain window on the charge-transfer states"
        ),
        to_transfer / gain,
        "the lowest term and the other charge-transfer levels",
    )?;
    row(
        &format!("3T2g term at {PRE_EDGE} eV: share of the energy-gain window on the exciton"),
        t2g_to_exciton / t2g_gain,
        "the weight of its lines in the window",
    )?;
    row(
        &format!(
            "3T2g term at {PRE_EDGE} eV: share of the energy-gain window on the lowest charge-transfer term"
        ),
        t2g_to_lowest / t2g_gain,
        "the weight of its lines in the window",
    )?;
    row(
        &format!("lowest term at {PRE_EDGE} eV: share of its lines in the energy-gain window"),
        lowest_gain / lowest_total,
        "a weak line towards the level of mixed character below it",
    )?;
    row(
        &format!(
            "lowest term at {PRE_EDGE} eV: its maximum in the energy-gain window at its maximum"
        ),
        lowest_ratio,
        "no energy-gain peak",
    )?;
    for (name, pre) in [
        ("exciton", exciton_pre),
        ("3T2g term", t2g_pre),
        ("lowest term", lowest_pre),
        ("mixture", mixture_pre),
    ] {
        row(
            &format!("calculated pre-edge of the {name}"),
            pre.unwrap_or(f64::NAN),
            "eV, the strongest maximum of the absorption below the main resonance",
        )?;
    }
    row(
        "exciton above the ground: the level of the 56th eigenstate of the paper",
        anchors.exciton_energy,
        "eV, the mean energy of its parent",
    )?;
    row(
        "3T2g term above the ground",
        anchors.t2g_energy,
        "eV, the mean energy of its parent",
    )?;
    row(
        "lowest charge-transfer term above the ground",
        anchors.lowest_energy,
        "eV, the mean energy of its parent",
    )?;
    row(
        "exciton minus the lowest charge-transfer term",
        anchors.exciton_energy - anchors.lowest_energy,
        "eV, the energy-gain line of the exciton",
    )?;
    row(
        "3T2g term minus the exciton",
        anchors.t2g_energy - anchors.exciton_energy,
        "eV, the first energy-gain line of the 3T2g term",
    )?;
    row(
        "3T2g term minus the lowest charge-transfer term",
        anchors.t2g_energy - anchors.lowest_energy,
        "eV, the second energy-gain line of the 3T2g term",
    )?;
    row(
        "exciton parent weight kept on the levels that carry it, of 3",
        exciton_kept,
        "the leakage elsewhere is dropped from the ensemble",
    )?;
    row(
        "3T2g parent weight kept on the levels that carry it, of 9",
        t2g_kept,
        "the leakage elsewhere is dropped from the ensemble",
    )?;
    row(
        "lowest parent weight kept on the levels that carry it, of 10",
        lowest_kept,
        "the leakage elsewhere is dropped from the ensemble",
    )?;
    row("F2dd", p.f2_dd, "eV, of table S1 or of the --f2dd override")?;
    row(
        "Delta",
        p.delta,
        "eV, of table S1 or of the --delta override",
    )?;
    row(
        "10Dq",
        p.ten_dq,
        "eV, of table S1 or of the --ten-dq override",
    )?;
    Ok(checks)
}

/// The lowest level of the states without a core hole of the `solved`
/// ion and its population, equally shared by its states.
pub fn ground(solved: &Solved) -> (Range<usize>, Vec<Vec<f64>>) {
    let evals = &solved.first.blocks()[0].evals;
    let lowest = levels(evals, 1e-6).remove(0);
    let population = vec![
        evals
            .iter()
            .enumerate()
            .map(|(m, _)| {
                if lowest.contains(&m) {
                    1.0 / lowest.len() as f64
                } else {
                    0.0
                }
            })
            .collect::<Vec<f64>>(),
    ];
    (lowest, population)
}

/// The edge offset of the `solved` ion: the shift of the raw photon
/// energies that puts the maximum of the isotropic absorption of its
/// ground level at `L3`, read on a grid of a meV. One offset, frozen for
/// every cut of a parameter set.
pub fn edge_offset(
    solved: &Solved,
    polarizations: &[Expr; 3],
    population: &[Vec<f64>],
) -> Result<f64, Box<dyn std::error::Error>> {
    let state = solved.thermal(BETA_GROUND)?;
    let absorption_lines = lines(solved, polarizations, population)?;
    let lo = absorption_lines[0].position - 5.0;
    let coarse = stepped(lo, lo + 12.0, 0.001);
    let coarse_curves = polarizations
        .iter()
        .map(|d| absorption(solved, &state, d, &coarse, HALF_WIDTHS[0]))
        .collect::<Result<Vec<_>, _>>()?;
    let (l3_raw, _) = peak(&mean(&coarse_curves), lo, lo + 12.0)
        .ok_or("the absorption has no maximum in the L3 window")?;
    Ok(L3 - l3_raw)
}

/// The largest absolute difference of two curves on one grid.
pub fn departure(first: &SpectralCurve, second: &SpectralCurve) -> f64 {
    first
        .intensity
        .iter()
        .zip(&second.intensity)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The position of the maximum, the centroid and the area of the `curve`
/// between `lo` and `hi`: `None` without intensity there.
pub fn window(curve: &SpectralCurve, lo: f64, hi: f64) -> Option<(f64, f64, f64)> {
    let points: Vec<(f64, f64)> = curve
        .omega
        .iter()
        .copied()
        .zip(curve.intensity.iter().copied())
        .filter(|&(x, _)| lo <= x && x <= hi)
        .collect();
    let total: f64 = points.iter().map(|p| p.1).sum();
    if total <= 0.0 {
        return None;
    }
    let (position, _) = *points.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let centroid = points.iter().map(|p| p.0 * p.1).sum::<f64>() / total;
    let mut area = 0.0;
    for pair in points.windows(2) {
        area += (pair[1].0 - pair[0].0) * (pair[1].1 + pair[0].1) / 2.0;
    }
    Some((position, centroid, area))
}

/// The static absorption and scattering of the ground level at the full
/// coupling, with their checks. The tables `xas_lines`, `xas`,
/// `rixs_lines`, `rixs_cuts`, `rixs_map` and `peaks` are written.
fn spectra_of_ground(
    tables: &Tables,
    solved: &Solved,
    anchors: &Anchors,
    p: &Parameters,
    checks: &mut Vec<Check>,
) -> Result<(), Box<dyn std::error::Error>> {
    // the lowest level and its population; the thermal state holding it
    let (lowest, population) = ground(solved);
    let state = solved.thermal(BETA_GROUND)?;
    let z = state.shifted_partition_function();
    let worst = state
        .weights(0)
        .iter()
        .zip(&population[0])
        .map(|(w, pop)| (w / z - pop).abs())
        .fold(0.0, f64::max);
    checks.push(Check::at_most(
        "the thermal state at beta 1e4 is the ground level",
        worst,
        1e-9,
    ));

    // the strength of the absorption of a ground state, summed over the
    // polarization channels, against the dipole norm: `DIPOLE_NORM` of
    // the holes of the 3d shell. One channel alone is not compared: its
    // `D^dag D` holds off-diagonal elements of the 3d density, `3z^2 -
    // r^2` and `x^2 - y^2` both taking `p_x`, `3z^2 - r^2` and `xy` both
    // `p_y`, which cancel in the sum over the channels.
    let polarizations = channels(&solved.ion)?;
    let eigencharacters = characters(&solved.ion.space, &solved.first);
    let mut worst: f64 = 0.0;
    for m in lowest.clone() {
        let mut found: f64 = 0.0;
        for d in &polarizations {
            found += strength(solved, d, m)?;
        }
        let expected = DIPOLE_NORM * (10.0 - eigencharacters[0][m].n_d);
        worst = worst.max((found - expected).abs() / expected);
    }
    checks.push(Check::at_most(
        "the strength of the absorption of a ground state, summed over the channels, against the dipole norm",
        worst,
        1e-9,
    ));

    // the absorption: the edge from the maximum of L3, then the curves
    // on the aligned grid
    let absorption_lines = lines(solved, &polarizations, &population)?;
    let offset = edge_offset(solved, &polarizations, &population)?;
    let l3_raw = L3 - offset;
    let aligned = stepped(845.0, 875.0, 0.01);
    let raw: Vec<f64> = aligned.iter().map(|e| e - offset).collect();
    // the curves computed on the raw grid, labelled with the aligned
    // energies
    let curve = |state: &ThermalState, d: &Expr, gamma: f64| -> Result<SpectralCurve, Error> {
        Ok(SpectralCurve {
            omega: aligned.clone(),
            intensity: absorption(solved, state, d, &raw, gamma)?.intensity,
        })
    };
    let mut isotropic = Vec::new();
    for gamma in HALF_WIDTHS {
        isotropic.push(mean(
            &polarizations
                .iter()
                .map(|d| curve(&state, d, gamma))
                .collect::<Result<Vec<_>, _>>()?,
        ));
    }
    let single: Vec<SpectralCurve> = polarizations
        .iter()
        .map(|d| curve(&state, d, HALF_WIDTHS[0]))
        .collect::<Result<Vec<_>, _>>()?;
    let mut pi_curves = Vec::new();
    for incidence in [INCIDENCE, 90.0 - INCIDENCE] {
        let (incoming, _) = geometry(&solved.ion, incidence * PI / 180.0)?;
        pi_curves.push(curve(&state, &incoming, HALF_WIDTHS[0])?);
    }
    let exchanged = Solved::new(rebuilt(&solved.ion, p, Field::TUTORIAL)?)?;
    let exchanged_state = exchanged.thermal(BETA_GROUND)?;
    let exchanged_polarizations = channels(&exchanged.ion)?;
    let exchanged_curve = SpectralCurve {
        omega: aligned.clone(),
        intensity: mean(
            &exchanged_polarizations
                .iter()
                .map(|d| absorption(&exchanged, &exchanged_state, d, &raw, HALF_WIDTHS[0]))
                .collect::<Result<Vec<_>, _>>()?,
        )
        .intensity,
    };
    let warm = solved.thermal(1.0 / (K_B * 300.0))?;
    let warm_curve = mean(
        &polarizations
            .iter()
            .map(|d| curve(&warm, d, HALF_WIDTHS[0]))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let top = peak(&isotropic[0], 851.0, 855.0).map_or(1.0, |(_, i)| i);
    let deviation = |other: &SpectralCurve| -> f64 {
        other
            .intensity
            .iter()
            .zip(&isotropic[0].intensity)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / top
    };
    let field_deviation = deviation(&exchanged_curve);
    let warm_deviation = deviation(&warm_curve);
    checks.push(Check::at_most(
        "the absorption at 300 K against the ground level, at the peak",
        warm_deviation,
        1e-9,
    ));
    let mut table = tables.open(
        "xas",
        &[
            "energy",
            "isotropic_0.30",
            "x",
            "y",
            "z",
            "isotropic_0.20",
            "isotropic_0.40",
            "pi_66.4_from_normal",
            "pi_66.4_from_surface",
            "exchange_field",
            "temperature_300K",
        ],
    )?;
    for (k, &energy) in aligned.iter().enumerate() {
        table.row(&[
            f(energy),
            f(isotropic[0].intensity[k]),
            f(single[0].intensity[k]),
            f(single[1].intensity[k]),
            f(single[2].intensity[k]),
            f(isotropic[1].intensity[k]),
            f(isotropic[2].intensity[k]),
            f(pi_curves[0].intensity[k]),
            f(pi_curves[1].intensity[k]),
            f(exchanged_curve.intensity[k]),
            f(warm_curve.intensity[k]),
        ])?;
    }

    // the lines: the 2p5 3d9 multiplet at 854.5 eV and the charge
    // transfer satellite
    let hole = characters(&solved.ion.space, &solved.hole);
    let strength_of = |line: &Line| line.intensity.iter().sum::<f64>() / 3.0;
    let multiplet = |line: &Line| hole[line.intermediate.0][line.intermediate.1].weight(9, 10, 5);
    let transferred = |line: &Line| hole[line.intermediate.0][line.intermediate.1].weight(10, 9, 5);
    let mut table = tables.open(
        "xas_lines",
        &[
            "raw",
            "aligned",
            "x",
            "y",
            "z",
            "isotropic",
            "initial",
            "intermediate",
            "P_d9",
            "P_ct",
        ],
    )?;
    for line in &absorption_lines {
        let n = line.intermediate.1;
        table.row(&[
            f(line.position),
            f(line.position + offset),
            f(line.intensity[0]),
            f(line.intensity[1]),
            f(line.intensity[2]),
            f(strength_of(line)),
            u(line.initial.1),
            u(n),
            f(multiplet(line)),
            f(transferred(line)),
        ])?;
    }
    let window: f64 = absorption_lines
        .iter()
        .filter(|line| (850.0..=856.5).contains(&(line.position + offset)))
        .map(strength_of)
        .sum();
    let shoulder: f64 = absorption_lines
        .iter()
        .filter(|line| multiplet(line) > 0.5 && (854.2..=854.8).contains(&(line.position + offset)))
        .map(strength_of)
        .sum();
    let ratio = value_at(&isotropic[0], 854.5) / value_at(&isotropic[0], L3);
    let kind = if maxima(&isotropic[0], 854.2, 854.8).is_empty() {
        if ratio >= 0.1 { 1.0 } else { 0.0 }
    } else {
        2.0
    };
    checks.push(Check::at_least(
        "the 2p5 3d9 multiplet lines within 854.5 +- 0.3 eV against the L3 window strength",
        shoulder / window,
        0.01,
    ));
    checks.push(Check::at_least(
        "the contribution at 854.5 eV is a shoulder (1) or a resolved peak (2)",
        kind,
        1.0,
    ));
    let satellite: Vec<(f64, f64)> = absorption_lines
        .iter()
        .filter(|line| (855.0..=859.0).contains(&(line.position + offset)))
        .map(|line| {
            (
                line.position + offset,
                strength_of(line) * transferred(line),
            )
        })
        .collect();
    let ct_strength: f64 = satellite.iter().map(|c| c.1).sum();
    let ct_centroid = satellite.iter().map(|c| c.0 * c.1).sum::<f64>() / ct_strength;
    checks.push(Check::at_least(
        "the charge-transfer strength within 2 to 6 eV above L3 against the L3 window strength",
        ct_strength / window,
        1e-3,
    ));
    checks.push(Check::at_most(
        "the centroid of the charge-transfer lines against 2 to 6 eV above L3",
        outside(ct_centroid - L3, 2.0, 6.0),
        0.0,
    ));

    // the scattering at the maximum of L3
    let loss = stepped(-2.0, 4.0, 0.005);
    let at_l3 = L3 - offset;
    let keep = |gamma: f64| Broaden {
        gamma_h: gamma,
        sigma: SIGMA,
        elastic: true,
    };
    let off = Broaden {
        gamma_h: HALF_WIDTHS[0],
        sigma: SIGMA,
        elastic: false,
    };
    let scattered_curve = |s: &Solved,
                           initial: &ThermalState,
                           d_in: &Expr,
                           d_out: &Expr,
                           b: Broaden|
     -> Result<SpectralCurve, Error> {
        Ok(cut(
            &scattering(s, initial, d_in, d_out, &[at_l3], &loss, b)?,
            0,
        ))
    };
    let mut rixs_isotropic = Vec::new();
    for gamma in HALF_WIDTHS {
        rixs_isotropic.push(mean(
            &polarizations
                .iter()
                .map(|d| scattered_curve(solved, &state, d, &d.dagger(), keep(gamma)))
                .collect::<Result<Vec<_>, _>>()?,
        ));
    }
    let without_elastic = mean(
        &polarizations
            .iter()
            .map(|d| scattered_curve(solved, &state, d, &d.dagger(), off))
            .collect::<Result<Vec<_>, _>>()?,
    );
    let mut rixs_pi = Vec::new();
    for incidence in [INCIDENCE, 90.0 - INCIDENCE] {
        let (incoming, outgoing) = geometry(&solved.ion, incidence * PI / 180.0)?;
        let parts = outgoing
            .iter()
            .map(|d| scattered_curve(solved, &state, &incoming, d, keep(HALF_WIDTHS[0])))
            .collect::<Result<Vec<_>, _>>()?;
        rixs_pi.push(sum(&parts));
    }
    let q = transfer((90.0 - INCIDENCE) * PI / 180.0);
    checks.push(Check::at_most(
        "the momentum transfer of the incidence 66.4 from the surface lies within 5 degrees of the surface normal",
        q[0].abs().atan2(q[2]).to_degrees(),
        5.0,
    ));

    // the lines of the scattering: no loss below zero, the dd groups
    let same: Vec<(Expr, Expr)> = polarizations
        .iter()
        .map(|d| (d.clone(), d.dagger()))
        .collect();
    let scattered = scattering_lines(solved, &same, &population, at_l3, HALF_WIDTHS[0])?;
    let stick = |line: &Scatter| line.intensity.iter().sum::<f64>() / same.len() as f64;
    let strongest = scattered.iter().map(stick).fold(0.0, f64::max);
    let lowest_loss = scattered
        .iter()
        .filter(|line| stick(line) > 1e-12 * strongest)
        .map(|line| line.loss)
        .fold(f64::INFINITY, f64::min);
    checks.push(Check::at_least(
        "the smallest loss of a scattered line against the degeneracy tolerance",
        lowest_loss,
        -1e-6,
    ));
    let mut table = tables.open(
        "rixs_lines",
        &[
            "loss",
            "x",
            "y",
            "z",
            "isotropic",
            "initial",
            "final",
            "P_d8",
            "P_d9L",
        ],
    )?;
    for line in &scattered {
        let (r, final_state) = line.final_state;
        table.row(&[
            f(line.loss),
            f(line.intensity[0]),
            f(line.intensity[1]),
            f(line.intensity[2]),
            f(stick(line)),
            u(line.initial.1),
            u(final_state),
            f(eigencharacters[r][final_state].weight(8, 10, 6)),
            f(eigencharacters[r][final_state].weight(9, 9, 6)),
        ])?;
    }
    let dd: Vec<(f64, f64)> = scattered
        .iter()
        .filter(|line| (0.7..=3.3).contains(&line.loss))
        .map(|line| (line.loss, stick(line)))
        .collect();
    let mut groups = gather(dd, 0.15);
    groups.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut table = tables.open("dd_groups", &["rank", "centroid", "weight"])?;
    for (k, &(centroid, weight_of)) in groups.iter().enumerate() {
        table.row(&[u(k + 1), f(centroid), f(weight_of)])?;
    }
    let position = |k: usize| groups.get(k).map_or(f64::NAN, |g| g.0);
    let weight = |k: usize| groups.get(k).map_or(f64::NAN, |g| g.1);
    checks.push(Check::at_most(
        "the strongest dd group against 1.00 eV",
        (position(0) - 1.0).abs(),
        0.15,
    ));
    checks.push(Check::at_most(
        "the second dd group against 1.80 eV",
        (position(1) - 1.8).abs(),
        0.20,
    ));
    let dd_maxima = maxima(&rixs_isotropic[0], 0.7, 3.3);
    let pi_maxima = maxima(&rixs_pi[1], 0.7, 3.3);

    // the lines broadened against the curve of the library
    let sticks: Vec<(f64, f64)> = scattered
        .iter()
        .map(|line| (line.loss, stick(line)))
        .collect();
    let mine = gaussian(&loss, &sticks, SIGMA);
    let top = rixs_isotropic[0]
        .intensity
        .iter()
        .cloned()
        .fold(0.0, f64::max);
    let worst = mine
        .iter()
        .zip(&rixs_isotropic[0].intensity)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
        / top;
    checks.push(Check::at_most(
        "the scattered lines broadened against the curve of the library, at the peak",
        worst,
        1e-9,
    ));

    let mut table = tables.open(
        "rixs_cuts",
        &[
            "loss",
            "isotropic_0.30",
            "isotropic_0.20",
            "isotropic_0.40",
            "without_elastic",
            "pi_66.4_from_normal",
            "pi_66.4_from_surface",
        ],
    )?;
    for (k, &at) in loss.iter().enumerate() {
        table.row(&[
            f(at),
            f(rixs_isotropic[0].intensity[k]),
            f(rixs_isotropic[1].intensity[k]),
            f(rixs_isotropic[2].intensity[k]),
            f(without_elastic.intensity[k]),
            f(rixs_pi[0].intensity[k]),
            f(rixs_pi[1].intensity[k]),
        ])?;
    }
    let incident = stepped(850.0, 860.0, 0.25);
    let raw_incident: Vec<f64> = incident.iter().map(|e| e - offset).collect();
    let map = mean_maps(
        &polarizations
            .iter()
            .map(|d| {
                scattering(
                    solved,
                    &state,
                    d,
                    &d.dagger(),
                    &raw_incident,
                    &loss,
                    keep(HALF_WIDTHS[0]),
                )
            })
            .collect::<Result<Vec<_>, _>>()?,
    );
    let mut table = tables.open("rixs_map", &["incident", "loss", "isotropic"])?;
    for (i, &omega) in incident.iter().enumerate() {
        for (j, &l) in loss.iter().enumerate() {
            table.row(&[f(omega), f(l), f(map.intensity[i][j])])?;
        }
    }
    let mut table = tables.open("peaks", &["quantity", "value", "note"])?;
    let mut row = |quantity: &str, value: f64, note: &str| -> std::io::Result<()> {
        table.row(&[s(quantity), f(value), s(note)])
    };
    row(
        "edge offset",
        offset,
        "eV, added to the raw photon energies",
    )?;
    row("L3 maximum raw", l3_raw, "eV")?;
    row(
        "L3 maximum aligned",
        peak(&isotropic[0], 851.0, 855.0).map_or(f64::NAN, |m| m.0),
        "eV, at the half width 0.30 eV",
    )?;
    row(
        "I(854.5) / I(L3)",
        ratio,
        "isotropic, at the half width 0.30 eV",
    )?;
    row("shoulder kind", kind, "2 resolved peak, 1 shoulder, 0 none")?;
    row(
        "multiplet strength at 854.5 +- 0.3 eV over the L3 window",
        shoulder / window,
        "2p5 3d9 dominant lines",
    )?;
    row(
        "charge-transfer centroid aligned",
        ct_centroid,
        "eV, the lines 2 to 6 eV above L3",
    )?;
    row(
        "charge-transfer strength over the L3 window",
        ct_strength / window,
        "projected on 2p5 d10 L9",
    )?;
    row(
        "dd groups in 0.7 to 3.3 eV",
        groups.len() as f64,
        "gaps above 0.15 eV apart",
    )?;
    row(
        "dd group 1 centroid",
        position(0),
        "eV, sticks at L3, ranked by weight",
    )?;
    row("dd group 1 weight", weight(0), "arbitrary units, isotropic")?;
    row(
        "dd group 2 centroid",
        position(1),
        "eV, sticks at L3, ranked by weight",
    )?;
    row("dd group 2 weight", weight(1), "arbitrary units, isotropic")?;
    for (k, m) in dd_maxima.iter().enumerate() {
        row(
            &format!("dd curve maximum {}", k + 1),
            m.0,
            "eV, isotropic curve at L3",
        )?;
    }
    row(
        "exchange field: deviation from the field-free curve",
        field_deviation,
        "at the peak, isotropic",
    )?;
    row(
        "exciton parent energy",
        anchors.exciton_energy,
        "eV above the lowest level at the full coupling",
    )?;
    row(
        "ground parent: smallest matched squared overlap",
        anchors.smallest[0],
        "on the way to the full coupling",
    )?;
    row(
        "exciton parent: smallest matched squared overlap",
        anchors.smallest[1],
        "on the way to the full coupling",
    )?;
    row(
        "ground parent: steps taken",
        anchors.steps[0] as f64,
        "on the way to the full coupling, the halvings included",
    )?;
    row(
        "exciton parent: steps taken",
        anchors.steps[1] as f64,
        "on the way to the full coupling, the halvings included",
    )?;
    for (k, m) in pi_maxima.iter().enumerate() {
        row(
            &format!(
                "dd curve maximum {} at the incidence 66.4 from the surface",
                k + 1
            ),
            m.0,
            "eV, pi polarized incident light, both outgoing channels",
        )?;
    }
    for (convention, incidence) in [
        ("incidence 66.4 from the surface normal", INCIDENCE),
        ("incidence 66.4 from the surface", 90.0 - INCIDENCE),
    ] {
        let q = transfer(incidence * PI / 180.0);
        row(
            &format!("angle of the momentum transfer from the surface normal: {convention}"),
            q[0].abs().atan2(q[2]).to_degrees(),
            "degrees, the paper keeps q along (00L)",
        )?;
    }
    row("F2dd", p.f2_dd, "eV, of table S1 or of the --f2dd override")?;
    row("F0dd", p.f0_dd(), "eV, from U_dd, F2dd and F4dd")?;
    Ok(())
}

/// The strength of the absorption operator `d` from the eigenstate `m`
/// of the valence electrons into the states with one `2p` hole.
fn strength(solved: &Solved, d: &Expr, m: usize) -> Result<f64, Error> {
    Ok(solved
        .first
        .cross(&solved.hole, d, 0, 0.0)?
        .iter()
        .map(|(_, matrix)| {
            (0..matrix.nrows())
                .map(|n| matrix.get(n, m).abs_sqr())
                .sum::<f64>()
        })
        .sum())
}

/// The largest departure of the block of `h` on the `sector` from a
/// Hermitian matrix.
pub fn asymmetry(h: &Expr, space: &Space, sector: &Sector) -> Result<f64, Error> {
    let block = h.assemble(space, sector, sector, 0.0)?;
    let adjoint = block.adjoint();
    let (rows, cols) = (block.nrows(), block.ncols());
    let (block, adjoint) = (&block, &adjoint);
    Ok((0..rows)
        .flat_map(|i| (0..cols).map(move |j| (block.get(i, j) - adjoint.get(i, j)).abs()))
        .fold(0.0, f64::max))
}

/// The number of `d` orbitals whose membership in `eg` differs from the
/// sign of their energy in the cubic field.
fn mismatch(eg: &[usize]) -> Result<f64, Error> {
    let field = crystal_field(CrystalField::Cubic { ten_dq: 1.0 })?;
    Ok((0..5)
        .filter(|&a| eg.contains(&a) != (field.get(a, a).re > 0.0))
        .count() as f64)
}

/// The trace of the blocks of the `h` of the `ion` on the `blocks` of
/// the same ion.
fn traces(h: &Expr, ion: &Ion, blocks: &[BlockBasis]) -> Result<f64, Error> {
    blocks
        .iter()
        .map(|block| {
            h.assemble(&ion.space, block.sector(), block.sector(), 0.0)
                .map(|m| m.trace().re)
        })
        .sum()
}
