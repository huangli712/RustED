//
// Project : RustED (风荷)
// File    : examples/nio/pair_checks.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the checks of the two-site cluster and of its spectra
//

//! The checks of the pair of `pair`: its sectors, the Hermiticity of its
//! Hamiltonians, the energies of its configurations against those of the
//! single ion, the decoupled second site and the exchange symmetry; the
//! engine of `pair_spectra` against the library on the single ion; the
//! levels of the coupled and of the decoupled pair with their character;
//! the absorption and the scattering of the ground level and of the
//! lowest charge-transfer levels; the ligand-hole cluster.

use std::f64::consts::PI;
use std::ops::Range;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::blocks::BlockBasis;
use rusted::dense::MatrixExt;
use rusted::diagonalization::Diagonalized;
use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::krylov::{EigensolverOpts, ResolventOpts};
use rusted::operators::Expr;
use rusted::xray::SpectralCurve;

use crate::checks::{BETA_GROUND, Check, HALF_WIDTHS, INCIDENCE, L3, PRE_EDGE, SIGMA};
use crate::model::{EG, Field, Ion, Monopoles, Parameters, T2G};
use crate::pair::Character;
use crate::pair_spectra::{Channel, Finals, Line, Measures, Operator, Settling, State, Width};
use crate::pair_spectra::{DD_WINDOW, START};
use crate::spectra::{Broaden, Solved};
use crate::tables::{Table, Tables};

use rusted::dense::eigh;
use rusted::diagonalization::{DiagonalizationOpts, diagonalize, diagonalize_lowest};

use crate::assignment::levels;
use crate::checks::{asymmetry, departure, window};
use crate::model::{build as single, centroid, d_modes, l_modes, p_modes, rebuilt};
use crate::pair::{
    bridge_modes, build, characters, choose, core_modes, first_modes, full_sizes, hole_block,
    hopping_norms, image_map, ionic_block, ligand_hole_block, ligand_sector, monomer_hole_block,
    monomer_sector, neutral_sector, parity_blocks, second_modes,
};
use crate::pair_spectra::{absorption as resolved, lorentzian, measured, resolved_lines, settled};
use crate::spectra::{
    absorption as library_absorption, channels, cut, gaussian, geometry, mean, peak,
    scattering as library_scattering, scattering_of, stepped,
};
use crate::tables::{f, s, u};

/// The Lanczos measures a step settled: what each is, the steps it
/// took and the change of its last doubling at the peak.
type Record = Vec<(String, usize, f64)>;

/// The checks made, with their errors boxed.
type Outcome = Result<Vec<Check>, Box<dyn std::error::Error>>;

/// The options of the certified solutions of a run: the tolerance the
/// lines are read from and the strict one of the checks.
#[derive(Clone, Copy)]
struct Tolerances<'a> {
    /// The tolerance of the lines.
    lines: &'a ResolventOpts,

    /// The strict tolerance.
    strict: &'a ResolventOpts,
}

/// A step of the run, with its errors boxed.
type Step = Result<(), Box<dyn std::error::Error>>;

/// The ensembles of the lowest charge-transfer levels of a pair: the
/// states of each with those of its partner, and the splitting with the
/// size of the partner.
type Excitons = Vec<(Vec<usize>, Option<(f64, usize)>)>;

/// The lowest charge-transfer levels whose spectra are taken.
const EXCITONS: usize = 3;

/// The levels of the ligand-hole cluster the search for the lowest
/// eigenpairs asks for.
const LIGAND_LEVELS: usize = 12;

/// The half width of the Lorentzian on the final states of a curve, in
/// eV. The curve resolves the final states by a Lanczos measure, whose
/// steps grow with the inverse of the width: a tenth of a volt asks
/// thousands of steps on the ligand-hole cluster. The curves compare the
/// `dd` excitations of two clusters under the same line, a quarter volt
/// keeps them apart.
const ETA: f64 = 0.25;

/// The change of an absorption curve, at the peak, below which its
/// Lanczos measure is taken as settled.
const SETTLED: f64 = 1e-3;

/// The same for a curve of the scattering, whose line is narrower.
const SETTLED_CURVE: f64 = 3e-3;

/// The relative tolerance of the certified solutions the lines of the
/// scattering are read from.
const LINES: f64 = 1e-5;

/// The relative tolerance of the certified solutions the curves of the
/// ligand-hole cluster are read from. Its operator with a core hole holds
/// 43,890 states: a solution certified at the tolerance of the lines
/// asks thousands of Krylov vectors and minutes for every curve, and the
/// curves themselves are settled at three thousandths.
const LIGAND: f64 = 1e-3;

/// The exchange field of the pair: the one of the tutorial on the first
/// site and its converse on the second one, without the tie-breaker of
/// the tutorial, which the rotation of the symmetry of the pair does not
/// keep.
const PAIR_FIELD: Field = Field {
    b_z: 0.0,
    h_z: 0.120,
};

/// The incidence of the experiment, from the surface normal, in radians.
fn incidence() -> f64 {
    (90.0 - INCIDENCE) * PI / 180.0
}

/// A curve on the `omega`.
fn curve(omega: &[f64], intensity: Vec<f64>) -> SpectralCurve {
    SpectralCurve {
        omega: omega.to_vec(),
        intensity,
    }
}

/// The checks of the pair of table S1 and the tables of its levels and
/// of its spectra. The pair is built three times: with the second site
/// coupled to the bridge, with it decoupled and with both sites
/// decoupled. The tables `pair_parameters`, `pair_sectors`,
/// `pair_monomer`, `pair_levels`, `pair_xas`, `pair_rixs`,
/// `pair_rixs_lines`, `pair_peaks`, `pair_ligand_levels` and
/// `pair_ligand_rixs` are written.
pub fn pair(tables: &Tables) -> Outcome {
    let p = Parameters::merzoni();
    let mut checks = Vec::new();
    if let Err(error) = steps(tables, &p, &mut checks) {
        checks.push(Check::at_most(
            &format!("the run reached its end: {error}"),
            1.0,
            0.0,
        ));
    }
    Ok(checks)
}

/// The steps of the pair in their order: the model, the engine of the
/// spectra against the library, the levels of the coupled and of the
/// decoupled pair, their spectra, the ligand-hole cluster and the table
/// of the Lanczos measures.
fn steps(tables: &Tables, p: &Parameters, checks: &mut Vec<Check>) -> Step {
    let coupled = build(p, [1.0, 1.0], PAIR_FIELD)?;
    let loose = build(p, [1.0, 0.0], PAIR_FIELD)?;
    let still = build(p, [0.0, 0.0], PAIR_FIELD)?;
    let (lines, strict) = (
        ResolventOpts {
            tolerance: LINES,
            ..ResolventOpts::default()
        },
        ResolventOpts {
            tolerance: 1e-8,
            ..ResolventOpts::default()
        },
    );
    let tolerances = Tolerances {
        lines: &lines,
        strict: &strict,
    };
    model(tables, p, &coupled, &still, checks)?;
    certified(p, &strict, checks)?;
    let mut table = tables.open(
        "pair_levels",
        &[
            "system",
            "level",
            "first state",
            "states",
            "energy",
            "P_828",
            "P_918",
            "P_819",
            "P_927",
            "P_729",
            "n_first",
            "n_bridge",
            "n_second",
            "Sz2",
            "hopping",
            "parity",
            "transfer",
        ],
    )?;
    let couple = coupled_levels(&mut table, p, &coupled, &loose, checks)?;
    let alone = decoupled_levels(&mut table, p, &loose, checks)?;
    drop(table);
    let found = spectra_of(
        tables, &coupled, &loose, &couple, &alone, tolerances, checks,
    )?;
    let record = ligand(tables, &coupled, &found, checks)?;
    let mut table = tables.open("pair_measure", &["quantity", "steps", "change"])?;
    for (name, steps, change) in found.record.iter().chain(&record) {
        table.row(&[s(name), u(*steps), f(*change)])?;
    }
    Ok(())
}

/// The average energy of the configuration of the `groups` under `h`:
/// the trace of its block over its states, summed from the diagonal of
/// the transition table, so that a configuration a dense matrix cannot
/// hold is taken as well. The `h` handed in has to leave the
/// configuration sector: the hopping of the model, which has no diagonal
/// element, is switched off for it and the trace is the one of the full
/// Hamiltonian.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations` and of
/// `Expr::transitions`.
fn average(h: &Expr, space: &Space, groups: &[(&[FactorId], usize)]) -> Result<f64, Error> {
    let sector = Sector::from_occupations(space, groups)?;
    let table = h.transitions(space, &sector, &sector, 0.0)?;
    let trace: f64 = table
        .entries()
        .iter()
        .filter(|entry| entry.row == entry.col)
        .map(|entry| entry.value.re)
        .sum();
    Ok(trace / sector.len() as f64)
}

/// The parameters and the checks of the model of the pair: its sectors,
/// the Hermiticity of its Hamiltonians, the energies of its
/// configurations and the decoupled second site. The tables
/// `pair_parameters`, `pair_sectors` and `pair_monomer` are written.
fn model(
    tables: &Tables,
    p: &Parameters,
    coupled: &Ion,
    still: &Ion,
    checks: &mut Vec<Check>,
) -> Step {
    let space = &coupled.space;

    // the parameters, then the levels of the bridging orbital
    let mut table = tables.open("pair_parameters", &["quantity", "value", "source"])?;
    let ligand = 0.6 * p.ten_dq_l;
    for (name, value, source) in p.table() {
        table.row(&[s(name), f(value), s(source)])?;
    }
    for (name, value, source) in [
        (
            "bridge level",
            p.e_l() + ligand,
            "eV, e_L + 0.6 10Dq_L: an e_g ligand orbital of the single ion",
        ),
        (
            "bridge level with a 2p hole",
            p.e_l() + ligand,
            "eV, unchanged: the level of the tutorial moves the ligand and the 3d shell together",
        ),
        (
            "3d level of the second site with a 2p hole",
            p.e_d(),
            "eV, unchanged: the monopole between the core and the other site is neglected",
        ),
    ] {
        table.row(&[s(name), f(value), s(source)])?;
    }

    // the sectors against the binomial counts
    let mut table = tables.open("pair_sectors", &["sector", "states", "expected"])?;
    for (name, states, expected) in [
        (
            "without a core hole",
            neutral_sector(space)?.len(),
            choose(22, 18),
        ),
        (
            "with one 2p hole",
            hole_block(space)?.sector().len(),
            choose(22, 19) * choose(6, 5),
        ),
        (
            "with a ligand hole",
            ligand_sector(space)?.len(),
            choose(22, 17),
        ),
        (
            "with a ligand hole and one 2p hole",
            ligand_hole_block(space)?.sector().len(),
            choose(22, 18) * choose(6, 5),
        ),
        (
            "the configuration d8 d8 L2",
            ionic_block(space)?.sector().len(),
            choose(12, 10) * choose(10, 8),
        ),
    ] {
        table.row(&[s(name), u(states), u(expected)])?;
        checks.push(Check::at_most(
            &format!("the states of the pair {name} are the binomial count"),
            (states as f64 - expected as f64).abs(),
            0.0,
        ));
    }
    let (whole, holed) = full_sizes(coupled)?;
    checks.push(Check::at_most(
        "the library counts the sector of the pair without a core hole as the binomial count",
        (whole as f64 - choose(22, 18) as f64).abs(),
        0.0,
    ));
    checks.push(Check::at_most(
        "the library counts the sector of the pair with one 2p hole as the binomial count",
        (holed as f64 - (choose(22, 19) * choose(6, 5)) as f64).abs(),
        0.0,
    ));

    // the Hermiticity, on the blocks a dense matrix holds
    checks.push(Check::at_most(
        "the Hamiltonian of the pair without a core hole is Hermitian",
        asymmetry(&coupled.h_initial, space, &neutral_sector(space)?)?,
        1e-12,
    ));
    checks.push(Check::at_most(
        "the Hamiltonian of the pair with one 2p hole is Hermitian",
        asymmetry(&coupled.h_hole, space, hole_block(space)?.sector())?,
        1e-12,
    ));

    // the energies of the configurations without hopping, the core shell
    // fixed: the charge transfer from the bridge to a site is that of
    // the single ion from its ligands to the 3d shell, lowered by the
    // cubic field of an e_g ligand orbital, the bridge lying the higher;
    // the transfer of an electron
    // from one site to the other is U_dd; with a 2p hole the same
    // transfer against the single ion
    let (first, bridge, second, core) =
        (first_modes(), bridge_modes(), second_modes(), core_modes());
    let energy = |h: &Expr, n: [usize; 4]| -> Result<f64, Error> {
        let groups: Vec<(&[FactorId], usize)> = [
            (first.as_slice(), n[0]),
            (bridge.as_slice(), n[1]),
            (second.as_slice(), n[2]),
            (core.as_slice(), n[3]),
        ]
        .into_iter()
        .collect();
        average(h, space, &groups)
    };
    let ionic = [8, 2, 8, 6];
    for (site, n) in [("first", [9, 1, 8, 6]), ("second", [8, 1, 9, 6])] {
        let found = energy(&still.h_initial, n)? - energy(&still.h_initial, ionic)?;
        checks.push(Check::at_most(
            &format!(
                "without hopping, the charge transfer from the bridge to the {site} site is Delta lowered by the cubic field of an e_g ligand orbital"
            ),
            (found - (p.delta - ligand)).abs(),
            1e-10,
        ));
    }
    let found = energy(&still.h_initial, [9, 2, 7, 6])? - energy(&still.h_initial, ionic)?;
    checks.push(Check::at_most(
        "without hopping, the transfer of a 3d electron from the second site to the first is U_dd",
        (found - p.u_dd).abs(),
        1e-10,
    ));
    let ion = single(p, Monopoles::Slater, &EG, &T2G, 0.0)?;
    let (d, l, shell) = (d_modes(), l_modes(), p_modes());
    let expected = centroid(
        &ion.h_hole,
        &ion.space,
        &[(d.as_slice(), 9), (l.as_slice(), 9), (shell.as_slice(), 5)],
    )?
    .1 - centroid(
        &ion.h_hole,
        &ion.space,
        &[(d.as_slice(), 8), (l.as_slice(), 10), (shell.as_slice(), 5)],
    )?
    .1;
    let found = energy(&still.h_hole, [9, 1, 8, 5])? - energy(&still.h_hole, [8, 2, 8, 5])?;
    checks.push(Check::at_most(
        "without hopping, the charge transfer from the bridge with a 2p hole is that of the single ion lowered by the cubic field of an e_g ligand orbital",
        (found - (expected - ligand)).abs(),
        1e-10,
    ));

    separated(tables, p, still, checks)
}

/// The second site decoupled and the hopping of the first site to the
/// bridge switched off: on the configuration `d^8 d^8 L^2` the
/// Hamiltonian is the sum of a part on the first site and the bridge and
/// a part on the second site, the two partial traces of its block. The
/// part on the second site has the multiplets of `d^8` of the single ion
/// without hopping; the one on the first site has the levels of the
/// monomer without its hopping, written to `pair_monomer`.
fn separated(tables: &Tables, p: &Parameters, still: &Ion, checks: &mut Vec<Check>) -> Step {
    let space = &still.space;
    let sector = ionic_block(space)?.sector().clone();
    let h = still.h_initial.assemble(space, &sector, &sector, 0.0)?;

    // the occupations of the first twelve modes and of the next ten, and
    // the row of a state by them
    let bit = |k: usize| 1u128 << space.bit_offset(FactorId::new(k));
    let (first, second): (u128, u128) = ((0..12).map(&bit).sum(), (12..22).map(&bit).sum());
    let patterns = |mask: u128| -> Vec<u128> {
        let mut found: Vec<u128> = sector.states().iter().map(|s| s & mask).collect();
        found.sort_unstable();
        found.dedup();
        found
    };
    let (one, two) = (patterns(first), patterns(second));
    let (n1, n2) = (one.len(), two.len());
    checks.push(Check::at_most(
        "the configuration d8 d8 L2 holds the monomer beside the second site",
        (n1 * n2) as f64 - sector.len() as f64,
        0.0,
    ));
    let rank = |found: &[u128], value: u128| -> usize {
        found.binary_search(&value).expect("a known occupation")
    };
    let mut rows = vec![vec![0; n2]; n1];
    for (r, &state) in sector.states().iter().enumerate() {
        rows[rank(&one, state & first)][rank(&two, state & second)] = r;
    }

    // the partial traces, then the block against their sum
    let (mut a, mut b) = (DenseMat::zeros(n1), DenseMat::zeros(n2));
    for i in 0..n1 {
        for j in 0..n1 {
            let trace = (0..n2)
                .map(|k| h.get(rows[i][k], rows[j][k]))
                .sum::<Complex>()
                .scale(1.0 / n2 as f64);
            a.set(i, j, trace);
        }
    }
    for k in 0..n2 {
        for l in 0..n2 {
            let trace = (0..n1)
                .map(|i| h.get(rows[i][k], rows[i][l]))
                .sum::<Complex>()
                .scale(1.0 / n1 as f64);
            b.set(k, l, trace);
        }
    }
    let same =
        |x: usize, y: usize| -> Complex { if x == y { Complex::ONE } else { Complex::ZERO } };
    // the block is the sum of the two partial traces up to the identity:
    // each trace carries the mean energy of its part once more, so the
    // difference vanishes off the diagonal and is one number on it
    let (mut off, mut low, mut high): (f64, f64, f64) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n1 {
        for j in 0..n1 {
            for k in 0..n2 {
                for l in 0..n2 {
                    let sum = a.get(i, j) * same(k, l) + b.get(k, l) * same(i, j);
                    let rest = h.get(rows[i][k], rows[j][l]) - sum;
                    if i == j && k == l {
                        low = low.min(rest.re);
                        high = high.max(rest.re);
                    } else {
                        off = off.max(rest.abs());
                    }
                }
            }
        }
    }
    checks.push(Check::at_most(
        "with the hopping off, the Hamiltonian of d8 d8 L2 is the sum of its two partial traces up to the identity",
        off.max(high - low),
        1e-7,
    ));

    // the second site against the single ion without hopping: its d8 L10
    // configuration holds the multiplets of d8
    let (found, vectors) = eigh(&a)?;
    let (second_levels, _) = eigh(&b)?;
    let ion = single(p, Monopoles::Slater, &EG, &T2G, 1.0)?;
    let (d, l, shell) = (d_modes(), l_modes(), p_modes());
    let still = rebuilt(
        &ion,
        &Parameters {
            v_eg: 0.0,
            v_t2g: 0.0,
            ..*p
        },
        Field::TUTORIAL,
    )?;
    let configuration = Sector::from_occupations(
        &ion.space,
        &[(d.as_slice(), 8), (l.as_slice(), 10), (shell.as_slice(), 6)],
    )?;
    let reference = diagonalize(
        &still.h_initial,
        &ion.space,
        &[BlockBasis::Fock(configuration)],
        &DiagonalizationOpts::default(),
    )?;
    let lowest = &reference.blocks()[0].evals;
    checks.push(Check::at_most(
        "the second site decoupled holds as many states as the d8 shell",
        (n2 as f64 - lowest.len() as f64).abs(),
        0.0,
    ));
    checks.push(Check::at_most(
        "the second site decoupled has the multiplets of d8 of the single ion without hopping",
        second_levels
            .iter()
            .zip(lowest)
            .map(|(x, y)| (x - second_levels[0] - (y - lowest[0])).abs())
            .fold(0.0, f64::max),
        1e-5,
    ));

    // the monomer: its levels with the mean counts of the first site and
    // of the bridge
    let (count, link) = (
        (0..10).map(&bit).sum::<u128>(),
        (10..12).map(&bit).sum::<u128>(),
    );
    let counts: Vec<(f64, f64)> = one
        .iter()
        .map(|pattern| {
            (
                (pattern & count).count_ones() as f64,
                (pattern & link).count_ones() as f64,
            )
        })
        .collect();
    let mut table = tables.open(
        "pair_monomer",
        &[
            "level",
            "first state",
            "states",
            "energy",
            "n_first",
            "n_bridge",
        ],
    )?;
    for (k, level) in levels(&found, 1e-6).iter().enumerate() {
        let mean = |of: fn(&(f64, f64)) -> f64| -> f64 {
            level
                .clone()
                .map(|m| {
                    (0..n1)
                        .map(|i| vectors.get(i, m).abs_sqr() * of(&counts[i]))
                        .sum::<f64>()
                })
                .sum::<f64>()
                / level.len() as f64
        };
        table.row(&[
            u(k),
            u(level.start),
            u(level.len()),
            f(found[level.start] - found[0]),
            f(mean(|c| c.0)),
            f(mean(|c| c.1)),
        ])?;
    }
    Ok(())
}

/// The engine against the library on the single ion of the same
/// parameters: the absorption of the ground level, its scattering at the
/// main resonance, and the scattering by the second resolvent against
/// the lines.
fn certified(p: &Parameters, lanczos: &ResolventOpts, checks: &mut Vec<Check>) -> Step {
    let ion = single(p, Monopoles::Slater, &EG, &T2G, 1.0)?;
    let space = &ion.space;
    let (from, to) = (
        ion.initial[0].sector().clone(),
        ion.holes[0].sector().clone(),
    );
    let gamma = HALF_WIDTHS[0];
    let hamiltonian = Operator::new(&ion.h_hole, space, &to, &to)?;
    let polarizations = channels(&ion)?;
    let isotropic: Vec<Operator> = polarizations
        .iter()
        .map(|d| Operator::new(d, space, &from, &to))
        .collect::<Result<_, _>>()?;
    let (incoming, outgoing) = geometry(&ion, incidence())?;
    let absorb = Operator::new(&incoming, space, &from, &to)?;
    let emit: Vec<Operator> = outgoing
        .iter()
        .map(|d| Operator::new(d, space, &to, &from))
        .collect::<Result<_, _>>()?;
    let last = Operator::new(&ion.h_initial, space, &from, &from)?;
    let solved = Solved::new(ion)?;
    let state = solved.thermal(BETA_GROUND)?;
    let finals = Finals::of(&solved.first)?;
    let ground = levels(&finals.energies, 1e-6).remove(0);
    let states: Vec<State> = ground
        .clone()
        .map(|m| finals.state(m, 1.0 / ground.len() as f64))
        .collect();

    // the absorption of the ground level: the main resonance in raw
    // energies, then each polarization against the library
    let raw = stepped(-8.0, 24.0, 0.02);
    let mut mine = Vec::new();
    let mut theirs = Vec::new();
    for (d, operator) in polarizations.iter().zip(&isotropic) {
        mine.push(resolved(
            &hamiltonian,
            operator,
            &states,
            &raw,
            gamma,
            lanczos,
        )?);
        theirs.push(library_absorption(&solved, &state, d, &raw, gamma)?);
    }
    let (l3_raw, _) = peak(
        &mean(
            &mine
                .iter()
                .map(|i| curve(&raw, i.clone()))
                .collect::<Vec<_>>(),
        ),
        -8.0,
        24.0,
    )
    .ok_or("the absorption of the ground level of the single ion has no maximum")?;
    for (c, (found, library)) in mine.iter().zip(&theirs).enumerate() {
        checks.push(Check::at_most(
            &format!("on the single ion the resolved absorption of the ground level is the library one, polarization {c}, at the peak"),
            departure(&curve(&raw, found.clone()), library)
                / peak(library, -8.0, 24.0).map_or(1.0, |(_, i)| i),
            1e-6,
        ));
    }

    // the scattering at the main resonance: the lines of each outgoing
    // channel against the library, the curve of both against the lines
    let loss = stepped(-2.0, 4.0, 0.005);
    let mut sticks: Vec<(f64, f64)> = Vec::new();
    let mut first_sticks: Vec<(f64, f64)> = Vec::new();
    for state in &states {
        for (k, d) in emit.iter().enumerate() {
            let channel = Channel {
                hamiltonian: &hamiltonian,
                absorption: &absorb,
                emission: d,
            };
            let found: Vec<(f64, f64)> = channel
                .lines(state, l3_raw, gamma, &finals, lanczos)?
                .into_iter()
                .map(|(_, at, weight)| (at, weight))
                .collect();
            if k == 0 {
                first_sticks.extend(found.iter().copied());
            }
            sticks.extend(found);
        }
    }
    let library = library_scattering(
        &solved,
        &state,
        &incoming,
        &outgoing[0],
        &[l3_raw],
        &loss,
        Broaden {
            gamma_h: gamma,
            sigma: SIGMA,
            elastic: true,
        },
    )?;
    let first = cut(&library, 0);
    checks.push(Check::at_most(
        "on the single ion the resolved lines of the ground level are the library scattering at the main resonance, the first outgoing channel, at the peak",
        departure(
            &curve(&loss, gaussian(&loss, &first_sticks, SIGMA)),
            &first,
        ) / peak(&first, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        1e-6,
    ));
    // A nondegenerate, unequally weighted mixture. The reference is a sum
    // of separately broadened pure-state cuts from the dense library.
    let mixed = [finals.state(0, 0.7), finals.state(ground.end, 0.3)];
    let scatter = |states: &[State]| {
        resolved_lines(
            &hamiltonian,
            &absorb,
            &emit,
            states,
            Complex::new(l3_raw, gamma),
            &finals,
            lanczos,
        )
    };
    let broaden = |lines: &[Line]| {
        let sticks: Vec<_> = lines.iter().map(|l| (l.loss, l.weight)).collect();
        curve(&loss, gaussian(&loss, &sticks, SIGMA))
    };
    let lines = scatter(&mixed)?;
    let both = broaden(&lines);
    let top = peak(&both, -2.0, 4.0).ok_or("empty mixed cut")?.1;
    let shared = lines
        .iter()
        .filter(|line| line.initial == 0 && line.weight > 1e-12)
        .any(|a| {
            lines.iter().any(|b| {
                b.initial == ground.end
                    && b.weight > 1e-12
                    && a.end == b.end
                    && (a.loss - b.loss - (mixed[1].energy - mixed[0].energy)).abs() < 1e-10
            })
        });
    checks.push(Check::at_least(
        "two nondegenerate initial states reach a common final state at distinct losses",
        f64::from(shared),
        1.0,
    ));
    let mut reversed = mixed.clone();
    reversed.reverse();
    checks.push(Check::at_most(
        "the mixed cut is invariant under reversal of the initial states",
        departure(&both, &broaden(&scatter(&reversed)?)) / top,
        1e-10,
    ));
    let mut reference = vec![0.0; loss.len()];
    for state in &mixed {
        let mut population = vec![0.0; finals.energies.len()];
        population[state.index] = 1.0;
        let pure = solved.ensemble(&[population])?;
        for d in &outgoing {
            let dense = scattering_of(
                &solved,
                &pure,
                &incoming,
                d,
                &[l3_raw],
                &loss,
                Broaden {
                    gamma_h: gamma,
                    sigma: SIGMA,
                    elastic: true,
                },
            )?;
            for (sum, y) in reference.iter_mut().zip(cut(&dense, 0).intensity) {
                *sum += state.population * y;
            }
        }
    }
    checks.push(Check::at_most(
        "the mixed cut equals independently broadened dense pure-state spectra at weights 0.7 and 0.3",
        departure(&both, &curve(&loss, reference)) / top, 1e-6,
    ));
    let mut second = vec![0.0; loss.len()];
    for state in &states {
        for d in &emit {
            let channel = Channel {
                hamiltonian: &hamiltonian,
                absorption: &absorb,
                emission: d,
            };
            for (x, y) in second.iter_mut().zip(channel.curve(
                &last,
                state,
                l3_raw,
                Width {
                    hole: gamma,
                    last: ETA,
                },
                &loss,
                lanczos,
            )?) {
                *x += y;
            }
        }
    }
    let reference = curve(&loss, lorentzian(&loss, &sticks, ETA));
    checks.push(Check::at_most(
        "on the single ion the scattering of the ground level by the second resolvent is its lines broadened, at the peak",
        departure(&curve(&loss, second), &reference)
            / peak(&reference, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        1e-6,
    ));
    Ok(())
}

/// The transform of a projected block.
fn transform(block: &BlockBasis) -> Result<&DenseMat, Error> {
    match block {
        BlockBasis::Projected(projection) => Ok(projection.transform()),
        BlockBasis::Fock(_) => Err(Error::InvalidInput(
            "a Fock block has no transform".to_owned(),
        )),
    }
}

/// The largest element of the block of the `h` of the `ion` between the
/// two parity blocks of the `sector`, over the largest element of the
/// block: zero for a Hamiltonian that commutes with the exchange.
fn joined(ion: &Ion, sector: &Sector, blocks: &[BlockBasis; 2]) -> Result<f64, Error> {
    let h = ion.h_initial.assemble(&ion.space, sector, sector, 0.0)?;
    let between = transform(&blocks[0])?
        .adjoint()
        .matmul(&h)
        .matmul(transform(&blocks[1])?);
    let largest = |m: &DenseMat| m.as_slice().iter().map(|z| z.abs()).fold(0.0, f64::max);
    Ok(largest(&between) / largest(&h))
}

/// Every state without a core hole of one pair, by ascending energy,
/// with its character.
struct Levels {
    /// The name of the pair in the tables.
    name: &'static str,

    /// The Fock sector of the states.
    sector: Sector,

    /// The states.
    finals: Finals,

    /// The levels: the ranges of the states of one energy.
    groups: Vec<Range<usize>>,

    /// The character of every state.
    character: Vec<Character>,

    /// `<T^dag T>` over `V_eg^2`, for the hopping of the pair.
    hopping: Vec<f64>,

    /// The parity under the symmetry of `image_map`, `+1` or `-1`;
    /// `None` for the pair without the symmetry.
    parity: Option<Vec<f64>>,

    /// The sector with one `2p` hole the absorption reaches.
    holed: Sector,
}

impl Levels {
    /// The states of the `spectrum` of the `sector`: their character and
    /// their coupling to the hopping of the `scales`.
    fn new(
        name: &'static str,
        sector: Sector,
        spectrum: &Diagonalized,
        space: &Space,
        p: &Parameters,
        scales: [f64; 2],
        holed: Sector,
    ) -> Result<Levels, Error> {
        let finals = Finals::of(spectrum)?;
        let groups = levels(&finals.energies, 1e-6);
        let character = characters(space, &sector, &finals.vectors);
        let hopping = hopping_norms(space, p, scales, &sector, &finals.vectors)?;
        Ok(Levels {
            name,
            sector,
            finals,
            groups,
            character,
            hopping,
            parity: None,
            holed,
        })
    }

    /// The weight of the states of the `level` on the configurations with
    /// one hole on the bridge, averaged.
    fn transfer(&self, level: &Range<usize>) -> f64 {
        level
            .clone()
            .map(|m| self.character[m].transfer())
            .sum::<f64>()
            / level.len() as f64
    }

    /// The lowest charge-transfer levels: those with a hole on the bridge
    /// for more than half of their weight, by ascending energy.
    fn excitons(&self) -> Vec<Range<usize>> {
        self.groups
            .iter()
            .filter(|level| self.transfer(level) >= 0.5)
            .take(EXCITONS)
            .cloned()
            .collect()
    }

    /// The ensemble of the exciton `level`: its own states and, when the
    /// pair has the symmetry and the level is of one parity, those of the
    /// nearest charge-transfer level of the opposite parity, the
    /// dephased exciton localized on a site; the splitting of the two
    /// and the size of the partner.
    fn ensemble(&self, level: &Range<usize>) -> (Vec<usize>, Option<(f64, usize)>) {
        let energy = |of: &Range<usize>| self.finals.energies[of.start];
        let opposite = self.parity.as_ref().and_then(|parity| {
            let own = parity[level.start];
            let single = level.clone().all(|m| parity[m] == own);
            single
                .then(|| {
                    self.groups
                        .iter()
                        .filter(|other| {
                            other.start != level.start
                                && self.transfer(other) >= 0.5
                                && parity[other.start] == -own
                        })
                        .min_by(|a, b| {
                            (energy(a) - energy(level))
                                .abs()
                                .total_cmp(&(energy(b) - energy(level)).abs())
                        })
                })
                .flatten()
                .cloned()
        });
        let mut states: Vec<usize> = level.clone().collect();
        let found = opposite
            .as_ref()
            .map(|other| (energy(other) - energy(level), other.len()));
        if let Some(other) = opposite {
            states.extend(other);
        }
        (states, found)
    }

    /// The levels appended to the `table`.
    fn write(&self, table: &mut Table) -> std::io::Result<()> {
        let ground = self.finals.energies[0];
        for (k, level) in self.groups.iter().enumerate() {
            let mean = |of: &dyn Fn(&Character) -> f64| -> f64 {
                level.clone().map(|m| of(&self.character[m])).sum::<f64>() / level.len() as f64
            };
            let hop = level.clone().map(|m| self.hopping[m]).sum::<f64>() / level.len() as f64;
            let parity = self.parity.as_ref().map_or(f64::NAN, |found| {
                level.clone().map(|m| found[m]).sum::<f64>() / level.len() as f64
            });
            table.row(&[
                s(self.name),
                u(k),
                u(level.start),
                u(level.len()),
                f(self.finals.energies[level.start] - ground),
                f(mean(&|c| c.weight(8, 2, 8))),
                f(mean(&|c| c.weight(9, 1, 8))),
                f(mean(&|c| c.weight(8, 1, 9))),
                f(mean(&|c| c.weight(9, 2, 7))),
                f(mean(&|c| c.weight(7, 2, 9))),
                f(mean(&|c| c.n_first)),
                f(mean(&|c| c.n_bridge)),
                f(mean(&|c| c.n_second)),
                f(mean(&|c| c.sz2)),
                f(hop),
                f(parity),
                f(self.transfer(level)),
            ])?;
        }
        Ok(())
    }
}

/// The checks of the levels of the `found` pair: its ground level is
/// mostly ionic and it has a charge-transfer level.
fn checked(found: &Levels, checks: &mut Vec<Check>) -> Step {
    let ground = &found.groups[0];
    checks.push(Check::at_least(
        &format!(
            "the ground level of the {} pair is mostly d8 d8 L2",
            found.name
        ),
        ground
            .clone()
            .map(|m| found.character[m].weight(8, 2, 8))
            .sum::<f64>()
            / ground.len() as f64,
        0.5,
    ));
    let lowest = found
        .groups
        .iter()
        .find(|level| found.transfer(level) >= 0.5)
        .ok_or("the pair has no level of mostly d9 d8 L1 or d8 d9 L1")?;
    let energy = found.finals.energies[lowest.start] - found.finals.energies[0];
    checks.push(Check::at_most(
        &format!(
            "the lowest charge-transfer level of the {} pair lies between 0 and 10 eV",
            found.name
        ),
        (energy - 5.0).abs() - 5.0,
        0.0,
    ));
    Ok(())
}

/// The levels of the coupled pair: the symmetry of `image_map`, then
/// the two parity blocks diagonalized.
fn coupled_levels(
    table: &mut Table,
    p: &Parameters,
    coupled: &Ion,
    loose: &Ion,
    checks: &mut Vec<Check>,
) -> Result<Levels, Box<dyn std::error::Error>> {
    let space = &coupled.space;
    let sector = neutral_sector(space)?;
    let blocks = parity_blocks(space, &sector)?;

    // the symmetry is an involution and Hermitian on the Fock states
    let image = image_map(space, &sector)?;
    checks.push(Check::at_most(
        "the symmetry of the pair is an involution",
        image
            .iter()
            .enumerate()
            .map(|(s, &(t, phase))| {
                let (back, again) = image[t];
                f64::from(back != s) + (phase * again - 1.0).abs()
            })
            .fold(0.0, f64::max),
        1e-12,
    ));
    checks.push(Check::at_most(
        "the symmetry of the pair is Hermitian on the Fock states",
        image
            .iter()
            .enumerate()
            .map(|(s, &(t, phase))| f64::from(image[t].0 != s) + (phase - image[t].1).abs())
            .fold(0.0, f64::max),
        1e-12,
    ));
    checks.push(Check::at_most(
        "the Hamiltonian of the pair joins no state of the two parities, at the largest element",
        joined(coupled, &sector, &blocks)?,
        1e-10,
    ));
    checks.push(Check::at_least(
        "control: with the second site decoupled the Hamiltonian joins the two parities, at the largest element",
        joined(loose, &sector, &blocks)?,
        1e-3,
    ));
    checks.push(Check::at_most(
        "the two parity blocks hold every state of the pair without a core hole once",
        (blocks[0].len() + blocks[1].len()) as f64 - sector.len() as f64,
        0.0,
    ));
    let spectrum = diagonalize(
        &coupled.h_initial,
        space,
        &blocks,
        &DiagonalizationOpts::default(),
    )?;
    let mut found = Levels::new(
        "coupled",
        sector,
        &spectrum,
        space,
        p,
        [1.0, 1.0],
        hole_block(space)?.sector().clone(),
    )?;
    found.parity = Some(
        found
            .finals
            .blocks
            .iter()
            .map(|&b| if b == 0 { 1.0 } else { -1.0 })
            .collect(),
    );
    found.write(table)?;
    checked(&found, checks)?;
    Ok(found)
}

/// The levels of the pair with the second site decoupled, on the sector
/// of the monomer beside the second site.
fn decoupled_levels(
    table: &mut Table,
    p: &Parameters,
    loose: &Ion,
    checks: &mut Vec<Check>,
) -> Result<Levels, Box<dyn std::error::Error>> {
    let space = &loose.space;
    let block = BlockBasis::Fock(monomer_sector(space)?);
    let spectrum = diagonalize(
        &loose.h_initial,
        space,
        std::slice::from_ref(&block),
        &DiagonalizationOpts::default(),
    )?;
    let found = Levels::new(
        "decoupled",
        block.sector().clone(),
        &spectrum,
        space,
        p,
        [1.0, 0.0],
        monomer_hole_block(space)?.sector().clone(),
    )?;
    found.write(table)?;
    checked(&found, checks)?;
    Ok(found)
}

/// One pair seen from its first site: the operators of its spectra.
struct Side<'a> {
    /// The states without a core hole.
    levels: &'a Levels,

    /// The Hamiltonian with one `2p` hole.
    hamiltonian: Operator,

    /// The absorption of the incident `pi` light.
    absorb: Operator,

    /// The emission into the outgoing linear channels.
    emit: Vec<Operator>,
}

impl<'a> Side<'a> {
    /// The pair of the `ion` seen from its first site under the
    /// `incoming` and the `outgoing` light.
    ///
    /// # Errors
    /// Returns the errors of `hole_block` and `Operator::new`.
    fn new(
        levels: &'a Levels,
        ion: &Ion,
        incoming: &Expr,
        outgoing: &[Expr],
    ) -> Result<Side<'a>, Error> {
        let space = &ion.space;
        let holed = levels.holed.clone();
        Ok(Side {
            hamiltonian: Operator::new(&ion.h_hole, space, &holed, &holed)?,
            absorb: Operator::new(incoming, space, &levels.sector, &holed)?,
            emit: outgoing
                .iter()
                .map(|d| Operator::new(d, space, &holed, &levels.sector))
                .collect::<Result<_, _>>()?,
            levels,
        })
    }

    /// The pair of polarization channels of the outgoing operator `k`.
    fn channel(&self, k: usize) -> Channel<'_> {
        Channel {
            hamiltonian: &self.hamiltonian,
            absorption: &self.absorb,
            emission: &self.emit[k],
        }
    }

    /// The states of the `ensemble`, equally populated: a level, or a
    /// level with its partner.
    fn states(&self, ensemble: &[usize]) -> Vec<State> {
        ensemble
            .iter()
            .map(|&m| self.levels.finals.state(m, 1.0 / ensemble.len() as f64))
            .collect()
    }

    /// Lines for every initial and final state, summing only the outgoing channels.
    fn scattering(
        &self,
        states: &[State],
        at: f64,
        lanczos: &ResolventOpts,
    ) -> Result<Vec<Line>, Error> {
        resolved_lines(
            &self.hamiltonian,
            &self.absorb,
            &self.emit,
            states,
            Complex::new(at, HALF_WIDTHS[0]),
            &self.levels.finals,
            lanczos,
        )
    }

    /// The scattering of the `states` at `at` on the `loss`, what the
    /// emission carries back resolved by the Lanczos measure on the
    /// Hamiltonian `last` without a core hole, summed over the outgoing
    /// channels: the curve, the largest number of steps of its measures
    /// and the largest change of their last doubling.
    ///
    /// # Errors
    /// Returns the errors of `Channel::measured`.
    fn resolved(
        &self,
        last: &Operator,
        states: &[State],
        at: f64,
        loss: &[f64],
        lanczos: &ResolventOpts,
    ) -> Result<(Vec<f64>, usize, f64), Error> {
        let mut intensity = vec![0.0; loss.len()];
        let (mut steps, mut change): (usize, f64) = (0, 0.0);
        let width = Width {
            hole: HALF_WIDTHS[0],
            last: ETA,
        };
        for state in states {
            for k in 0..self.emit.len() {
                let settling = Settling {
                    lanczos,
                    steps: START,
                    tolerance: SETTLED_CURVE,
                };
                let (found, s, c) = self
                    .channel(k)
                    .measured(last, state, at, width, loss, settling)?;
                steps = steps.max(s);
                change = change.max(c);
                for (x, y) in intensity.iter_mut().zip(found) {
                    *x += y;
                }
            }
        }
        Ok((intensity, steps, change))
    }
}

/// What the ligand-hole cluster takes from the spectra of the coupled
/// pair: the raw edge, the light of the experiment and the cut of the
/// ground level at `L3` by the second resolvent.
struct Spectra {
    /// The raw photon energy of the maximum of the isotropic absorption
    /// of the ground level, the one put at `L3`.
    edge: f64,

    /// The incident `pi` light.
    incoming: Expr,

    /// The outgoing linear channels.
    outgoing: Vec<Expr>,

    /// The cut of the ground level at `L3`, a Lorentzian on the final
    /// states.
    reference: SpectralCurve,

    /// The steps and the change of the Lanczos measures of the spectra.
    record: Record,
}

/// The absorption of the `states` through the `absorption` under the
/// `hamiltonian` at the photon energies `omega`, a Lorentzian of the half
/// width `gamma`: `-(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>`, read
/// from the Lanczos measure of every `D |m>` (`settled`), the
/// populations weighed in. The curve, the largest number of steps of the
/// measures and the largest change of their last doubling are returned.
///
/// # Errors
/// Returns the errors of `Operator::apply` and `settled`.
fn absorbed(
    hamiltonian: &Operator,
    absorption: &Operator,
    states: &[State],
    omega: &[f64],
    gamma: f64,
) -> Result<(Vec<f64>, usize, f64), Error> {
    let mut intensity = vec![0.0; omega.len()];
    let (mut steps, mut change): (usize, f64) = (0, 0.0);
    for state in states {
        if state.population == 0.0 {
            continue;
        }
        let rhs = absorption.apply(&state.vector)?;
        let points: Vec<f64> = omega.iter().map(|&w| w + state.energy).collect();
        let (found, s, c) = settled(hamiltonian, &rhs, &points, gamma, START, SETTLED)?;
        steps = steps.max(s);
        change = change.max(c);
        for (x, y) in intensity.iter_mut().zip(found) {
            *x += state.population * y;
        }
    }
    Ok((intensity, steps, change))
}

/// The row of the measures in the table `pair_peaks`.
fn row_of(
    table: &mut Table,
    system: &str,
    cut: &str,
    ensemble: &str,
    incident: f64,
    found: &Measures,
) -> std::io::Result<()> {
    let optional = |x: Option<f64>| x.unwrap_or(f64::NAN);
    table.row(&[
        s(system),
        s(cut),
        s(ensemble),
        f(incident),
        f(found.maximum),
        f(optional(found.gain.map(|g| g.0))),
        f(optional(found.gain.map(|g| g.1))),
        f(optional(found.dd.map(|d| d.0))),
        f(optional(found.dd.map(|d| d.1))),
        f(optional(found.dd.map(|d| d.2))),
        f(found.shares[0]),
        f(found.shares[1]),
        f(found.shares[2]),
        f(found.shares[3]),
        f(found.gained[0]),
        f(found.gained[1]),
        f(found.gained[2]),
        f(found.gained[3]),
    ])
}

/// The absorption and the scattering of the coupled and of the decoupled
/// pair: of the ground level at the main resonance, at the pre-edge of
/// the experiment and at the maximum of the absorption of the coupled
/// exciton; of the lowest charge-transfer levels at that maximum. The tables `pair_xas`, `pair_rixs`,
/// `pair_rixs_lines` and `pair_peaks` are written.
fn spectra_of(
    tables: &Tables,
    coupled: &Ion,
    loose: &Ion,
    couple: &Levels,
    alone: &Levels,
    tolerances: Tolerances<'_>,
    checks: &mut Vec<Check>,
) -> Result<Spectra, Box<dyn std::error::Error>> {
    let space = &coupled.space;
    let (incoming, outgoing) = geometry(coupled, incidence())?;
    let pair = Side::new(couple, coupled, &incoming, &outgoing)?;
    let bare = Side::new(alone, loose, &incoming, &outgoing)?;
    let gamma = HALF_WIDTHS[0];
    let loss = stepped(-2.0, 4.0, 0.005);

    // the energy axis: the maximum of the isotropic absorption of the
    // ground level of the coupled pair at L3. The levels of the tutorial
    // with a core hole are tied to ten ligand electrons: with one
    // bridging orbital the raw edge of the pair lies far from the one of
    // the single ion, so the maximum is sought on a wide grid first and
    // on a fine one then
    let polarizations = channels(coupled)?;
    let isotropic: Vec<Operator> = polarizations
        .iter()
        .map(|d| Operator::new(d, space, &couple.sector, &couple.holed))
        .collect::<Result<_, _>>()?;
    let grounds = |levels: &Levels| -> Vec<usize> { (0..levels.groups[0].len()).collect() };
    let ground_pair = pair.states(&grounds(couple));
    let isotropic_of = |omega: &[f64]| -> Result<(Vec<f64>, usize, f64), Error> {
        let mut summed = vec![0.0; omega.len()];
        let (mut steps, mut change): (usize, f64) = (0, 0.0);
        for d in &isotropic {
            let (found, s, c) = absorbed(&pair.hamiltonian, d, &ground_pair, omega, gamma)?;
            steps = steps.max(s);
            change = change.max(c);
            for (x, y) in summed.iter_mut().zip(found) {
                *x += y;
            }
        }
        Ok((summed, steps, change))
    };
    let wide = stepped(-240.0, 40.0, 0.5);
    let top = wide[wide.len() - 1];
    let (l3_wide, _) = peak(&curve(&wide, isotropic_of(&wide)?.0), wide[0], top)
        .ok_or("the absorption of the ground level of the pair has no maximum on the wide grid")?;
    checks.push(Check::at_least(
        "the maximum of the absorption of the ground level lies five volts inside the wide grid",
        (l3_wide - wide[0]).min(top - l3_wide),
        5.0,
    ));
    let coarse = stepped(l3_wide - 1.0, l3_wide + 1.0, 0.02);
    let (l3_raw, _) = peak(
        &curve(&coarse, isotropic_of(&coarse)?.0),
        coarse[0],
        coarse[coarse.len() - 1],
    )
    .ok_or("the absorption of the ground level of the pair has no maximum on the fine grid")?;
    let offset = L3 - l3_raw;

    // the sum rule: the area of the isotropic absorption is two fifths
    // of the 3d holes of the first site
    let aligned = stepped(845.0, 875.0, 0.01);
    let raw: Vec<f64> = aligned.iter().map(|&e| e - offset).collect();
    let (xas, steps, change) = isotropic_of(&raw)?;
    let mut record: Record = Vec::new();
    record.push(("ground level, isotropic".to_owned(), steps, change));

    // the measure against the library: the pi absorption of the ground
    // level at shifts of the grid, solved and certified
    let probe: Vec<f64> = (0..raw.len())
        .step_by(raw.len() / 6)
        .take(6)
        .map(|k| raw[k])
        .collect();
    let strict = resolved(
        &pair.hamiltonian,
        &pair.absorb,
        &ground_pair,
        &probe,
        gamma,
        &ResolventOpts {
            tolerance: 1e-7,
            ..ResolventOpts::default()
        },
    )?;
    let (mine, _, _) = absorbed(&pair.hamiltonian, &pair.absorb, &ground_pair, &probe, gamma)?;
    checks.push(Check::at_most(
        "the Lanczos measure of the ground level agrees with the certified resolvent at six shifts, at the peak",
        mine.iter()
            .zip(&strict)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
            / strict.iter().fold(0.0f64, |largest, x| largest.max(*x)),
        1e-5,
    ));
    // the sum rule from the operator: the squared norms of the three
    // polarization right-hand sides of the ground level add up to two
    // fifths of the 3d holes of the first site. The area under the curves
    // is not taken: a grid cuts the Lorentzian tails of the lines, a tenth
    // of the weight over thirty volts
    let mut weight = 0.0;
    for d in &isotropic {
        for state in &ground_pair {
            weight += state.population * d.weight(state)?;
        }
    }
    let holes = 10.0
        - couple.groups[0]
            .clone()
            .map(|m| couple.character[m].n_first)
            .sum::<f64>()
            / couple.groups[0].len() as f64;
    checks.push(Check::at_most(
        "the squared norms of the polarization right-hand sides of the ground level add up to two fifths of the 3d holes of the first site",
        (weight - 0.4 * holes).abs() / (0.4 * holes),
        1e-10,
    ));

    // the excitons of the two pairs
    let excitons = |levels: &Levels| -> Excitons {
        levels
            .excitons()
            .iter()
            .map(|level| levels.ensemble(level))
            .collect()
    };
    let (pair_excitons, bare_excitons) = (excitons(couple), excitons(alone));
    let pi = |side: &Side,
              ensemble: &[usize],
              name: &str,
              record: &mut Record|
     -> Result<Vec<f64>, Error> {
        let (found, steps, change) = absorbed(
            &side.hamiltonian,
            &side.absorb,
            &side.states(ensemble),
            &raw,
            gamma,
        )?;
        record.push((name.to_owned(), steps, change));
        Ok(found)
    };

    // the absorption of the ground level and of the lowest exciton,
    // written before anything is read from it
    let (pi_pair_ground, pi_pair_exciton, pi_bare_ground, pi_bare_exciton) = (
        pi(&pair, &grounds(couple), "ground level, pi", &mut record)?,
        pi(
            &pair,
            &pair_excitons[0].0,
            "lowest exciton, pi",
            &mut record,
        )?,
        pi(
            &bare,
            &grounds(alone),
            "decoupled ground level, pi",
            &mut record,
        )?,
        pi(
            &bare,
            &bare_excitons[0].0,
            "decoupled lowest exciton, pi",
            &mut record,
        )?,
    );
    let mut table = tables.open(
        "pair_xas",
        &[
            "energy",
            "isotropic_ground",
            "pi_ground",
            "pi_exciton",
            "pi_decoupled_ground",
            "pi_decoupled_exciton",
        ],
    )?;
    for k in 0..aligned.len() {
        table.row(&[
            f(aligned[k]),
            f(xas[k]),
            f(pi_pair_ground[k]),
            f(pi_pair_exciton[k]),
            f(pi_bare_ground[k]),
            f(pi_bare_exciton[k]),
        ])?;
    }
    drop(table);

    // the maximum of the pi absorption of the lowest charge-transfer level
    // of the coupled pair: the core hole leaves the bridging orbital where
    // it is, so the exciton absorbs at the edge and not below it
    let own_maximum = |absorbed: &[f64]| -> Result<f64, Box<dyn std::error::Error>> {
        let found = curve(&raw, absorbed.to_vec());
        peak(&found, raw[0], raw[raw.len() - 1])
            .map(|(x, _)| x + offset)
            .ok_or_else(|| "the exciton absorbs nothing".into())
    };
    let at = own_maximum(&pi_pair_exciton)?;

    // the scattering
    let mut curves = tables.open(
        "pair_rixs",
        &["system", "cut", "ensemble", "incident", "loss", "intensity"],
    )?;
    let mut lines = tables.open(
        "pair_rixs_lines",
        &[
            "system",
            "cut",
            "ensemble",
            "loss",
            "intensity",
            "initial",
            "final",
            "P_828",
            "P_918",
            "P_819",
        ],
    )?;
    let mut peaks = tables.open(
        "pair_peaks",
        &[
            "system",
            "cut",
            "ensemble",
            "incident",
            "maximum",
            "gain",
            "gain ratio",
            "dd peak",
            "dd centroid",
            "dd area",
            "dd Ni1 CT",
            "dd Ni2 CT",
            "dd ionic",
            "dd other",
            "gain Ni1 CT",
            "gain Ni2 CT",
            "gain ionic",
            "gain other",
        ],
    )?;
    for (side, (name, excitons)) in [
        (&pair, ("coupled", &pair_excitons)),
        (&bare, ("decoupled", &bare_excitons)),
    ] {
        let ground = grounds(side.levels);
        let mut plans: Vec<(&'static str, f64, String, &Vec<usize>)> = vec![
            ("main resonance", L3 - offset, "ground".to_owned(), &ground),
            (
                "pre-edge of the experiment",
                PRE_EDGE - offset,
                "ground".to_owned(),
                &ground,
            ),
            (
                "own maximum of the exciton",
                at - offset,
                "ground".to_owned(),
                &ground,
            ),
        ];
        for (k, (states, _)) in excitons.iter().enumerate() {
            plans.push((
                "own maximum of the exciton",
                at - offset,
                format!("exciton {}", k + 1),
                states,
            ));
        }
        for (cut, incident, ensemble, chosen) in plans {
            let states = side.states(chosen);
            let found = side.scattering(&states, incident, tolerances.lines)?;
            let sticks: Vec<_> = found.iter().map(|line| (line.loss, line.weight)).collect();
            let broadened = curve(&loss, gaussian(&loss, &sticks, SIGMA));
            if name == "coupled" && ensemble == "exciton 1" {
                let strict = side.scattering(&states, incident, tolerances.strict)?;
                let reference: Vec<_> =
                    strict.iter().map(|line| (line.loss, line.weight)).collect();
                let reference = curve(&loss, gaussian(&loss, &reference, SIGMA));
                checks.push(Check::at_most(
                    "the lowest excited pair cut agrees with the stricter resolvent",
                    departure(&broadened, &reference)
                        / peak(&reference, -2.0, 4.0).ok_or("empty reference cut")?.1,
                    1e-3,
                ));
            }
            for (k, &x) in loss.iter().enumerate() {
                curves.row(&[
                    s(name),
                    s(cut),
                    s(&ensemble),
                    f(incident + offset),
                    f(x),
                    f(broadened.intensity[k]),
                ])?;
            }
            for line in &found {
                let c = &side.levels.character[line.end];
                lines.row(&[
                    s(name),
                    s(cut),
                    s(&ensemble),
                    f(line.loss),
                    f(line.weight),
                    u(line.initial),
                    u(line.end),
                    f(c.weight(8, 2, 8)),
                    f(c.weight(9, 1, 8)),
                    f(c.weight(8, 1, 9)),
                ])?;
            }
            row_of(
                &mut peaks,
                name,
                cut,
                &ensemble,
                incident + offset,
                &measured(&broadened, &found, |end| {
                    let c = &side.levels.character[end];
                    [c.weight(9, 1, 8), c.weight(8, 1, 9), c.weight(8, 2, 8)]
                }),
            )?;
        }
    }

    // the scattering by the second resolvent against the lines: the
    // reference of the ligand-hole cluster
    let last = Operator::new(&coupled.h_initial, space, &couple.sector, &couple.sector)?;
    let (reference, steps, change) =
        pair.resolved(&last, &ground_pair, L3 - offset, &loss, tolerances.lines)?;
    record.push(("ground level at L3, curve".to_owned(), steps, change));
    let sticks: Vec<(f64, f64)> = pair
        .scattering(&ground_pair, L3 - offset, tolerances.lines)?
        .into_iter()
        .map(|line| (line.loss, line.weight))
        .collect();
    let broadened = curve(&loss, lorentzian(&loss, &sticks, ETA));
    checks.push(Check::at_most(
        "the scattering of the ground level of the pair at L3 by its Lanczos measure is its lines broadened, at the peak",
        departure(&curve(&loss, reference.clone()), &broadened)
            / peak(&broadened, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        SETTLED_CURVE,
    ));

    // the lines read from the solutions of the tolerance of the run
    // against the ones of certified solutions
    let strict: Vec<(f64, f64)> = pair
        .scattering(&ground_pair, L3 - offset, tolerances.strict)?
        .into_iter()
        .map(|line| (line.loss, line.weight))
        .collect();
    let exact = curve(&loss, lorentzian(&loss, &strict, ETA));
    checks.push(Check::at_most(
        "the lines of the ground level of the pair at L3 from the tolerance of the run are the certified ones, at the peak",
        departure(&broadened, &exact)
            / peak(&exact, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        1e-3,
    ));
    Ok(Spectra {
        edge: l3_raw,
        incoming,
        outgoing,
        reference: curve(&loss, reference),
        record,
    })
}

/// The ligand-hole cluster: its lowest eigenpairs by the Lanczos method
/// with their character, and its scattering at `L3` by the second
/// resolvent against the cut of the neutral pair. The tables
/// `pair_ligand_levels`, `pair_ligand_rixs` and `pair_ligand` are
/// written.
fn ligand(
    tables: &Tables,
    coupled: &Ion,
    spectra: &Spectra,
    checks: &mut Vec<Check>,
) -> Result<Record, Box<dyn std::error::Error>> {
    let space = &coupled.space;
    let sector = ligand_sector(space)?;
    // the lowest part of the spectrum is dense: the next doublet lies
    // 41 meV above the ground one, and three hundred Krylov vectors end
    // at a residual of 0.13; two thousand certify the pairs
    let opts = EigensolverOpts {
        n_eigen: LIGAND_LEVELS,
        max_basis: 2000,
        ..EigensolverOpts::default()
    };
    let found = diagonalize_lowest(
        &coupled.h_initial,
        space,
        &[BlockBasis::Fock(sector.clone())],
        &opts,
    )?;
    let level = found.ground_level(&coupled.h_initial, 1e-8)?;
    let block = found
        .blocks
        .first()
        .ok_or("the search of the ligand-hole cluster returned no block")?;
    let mut vectors = DenseMat::zeros_shape(sector.len(), block.evals.len());
    for (m, state) in block.evecs.iter().enumerate() {
        for (s, &value) in state.iter().enumerate() {
            vectors.set(s, m, value);
        }
    }
    let character = characters(space, &sector, &vectors);
    let mut table = tables.open(
        "pair_ligand_levels",
        &[
            "state", "energy", "residual", "P_818", "n_first", "n_bridge", "n_second",
        ],
    )?;
    for (m, ((c, &energy), &residual)) in character
        .iter()
        .zip(&block.evals)
        .zip(&block.residuals)
        .enumerate()
    {
        table.row(&[
            u(m),
            f(energy - block.evals[0]),
            f(residual),
            f(c.weight(8, 1, 8)),
            f(c.n_first),
            f(c.n_bridge),
            f(c.n_second),
        ])?;
    }
    checks.push(Check::at_most(
        "the lowest eigenpairs of the ligand-hole cluster are certified",
        block.residuals.iter().copied().fold(0.0, f64::max),
        1e-8,
    ));
    checks.push(Check::at_least(
        "the ground level of the ligand-hole cluster is mostly d8 d8 L1",
        character[0].weight(8, 1, 8),
        0.5,
    ));

    // the ground level as states, equally populated
    let states: Vec<State> = level
        .states
        .iter()
        .enumerate()
        .map(|(index, (_, vector))| State {
            index,
            energy: level.energy,
            vector: vector.clone(),
            population: 1.0 / level.states.len() as f64,
        })
        .collect();

    // Scan the charged cluster's pi edge independently, then refine it
    // before comparing broad dd lines at the respective resonances.
    let holed = ligand_hole_block(space)?.sector().clone();
    let hamiltonian = Operator::new(&coupled.h_hole, space, &holed, &holed)?;
    let absorb = Operator::new(&spectra.incoming, space, &sector, &holed)?;
    let wide = stepped(spectra.edge - 60.0, spectra.edge + 30.0, 0.25);
    let top = wide[wide.len() - 1];
    let (absorption, steps, change) =
        absorbed(&hamiltonian, &absorb, &states, &wide, HALF_WIDTHS[0])?;
    let mut record = vec![("absorption".to_owned(), steps, change)];
    let (coarse, _) = peak(&curve(&wide, absorption), wide[0], top)
        .ok_or("the ligand-hole cluster has no maximum of its absorption on the wide grid")?;
    let fine = stepped(coarse - 0.25, coarse + 0.25, 0.005);
    let (fine_absorption, steps, change) =
        absorbed(&hamiltonian, &absorb, &states, &fine, HALF_WIDTHS[0])?;
    record.push(("absorption, refined edge".to_owned(), steps, change));
    let (l3_raw, _) = peak(&curve(&fine, fine_absorption), coarse - 0.25, coarse + 0.25)
        .ok_or("missing resolved ligand-hole resonance")?;
    checks.push(Check::at_least(
        "the maximum of the absorption of the ligand-hole cluster lies five volts inside the wide grid",
        (l3_raw - wide[0]).min(top - l3_raw),
        5.0,
    ));
    let last = Operator::new(&coupled.h_initial, space, &sector, &sector)?;
    let emit: Vec<Operator> = spectra
        .outgoing
        .iter()
        .map(|d| Operator::new(d, space, &holed, &sector))
        .collect::<Result<_, _>>()?;
    let loss = &spectra.reference.omega;
    let mut intensity = vec![0.0; loss.len()];
    let (mut steps, mut change): (usize, f64) = (0, 0.0);
    let width = Width {
        hole: HALF_WIDTHS[0],
        last: ETA,
    };
    for state in &states {
        for d in &emit {
            let channel = Channel {
                hamiltonian: &hamiltonian,
                absorption: &absorb,
                emission: d,
            };
            let loose = ResolventOpts {
                tolerance: LIGAND,
                ..ResolventOpts::default()
            };
            let settling = Settling {
                lanczos: &loose,
                steps: START,
                tolerance: SETTLED_CURVE,
            };
            let (found, s, c) = channel.measured(&last, state, l3_raw, width, loss, settling)?;
            steps = steps.max(s);
            change = change.max(c);
            for (x, y) in intensity.iter_mut().zip(found) {
                *x += y;
            }
        }
    }
    record.push(("ground level at its L3, curve".to_owned(), steps, change));
    let holed_curve = curve(loss, intensity);
    let mut table = tables.open("pair_ligand_rixs", &["loss", "ligand hole", "neutral"])?;
    for (k, &x) in loss.iter().enumerate() {
        table.row(&[
            f(x),
            f(holed_curve.intensity[k]),
            f(spectra.reference.intensity[k]),
        ])?;
    }

    // the dd window of the ligand-hole cluster against the neutral pair
    let dd_hole = window(&holed_curve, DD_WINDOW.0, DD_WINDOW.1)
        .ok_or("the ligand-hole cluster has no intensity in the dd window")?;
    let dd_neutral = window(&spectra.reference, DD_WINDOW.0, DD_WINDOW.1)
        .ok_or("the neutral pair has no intensity in the dd window")?;
    let mut table = tables.open(
        "pair_ligand",
        &["quantity", "ligand hole", "neutral", "shift"],
    )?;
    table.row(&[
        s("raw L3, the bookkeeping of the levels"),
        f(l3_raw),
        f(spectra.edge),
        f(l3_raw - spectra.edge),
    ])?;
    for (name, a, b) in [
        ("dd peak", dd_hole.0, dd_neutral.0),
        ("dd centroid", dd_hole.1, dd_neutral.1),
        ("dd area", dd_hole.2, dd_neutral.2),
    ] {
        table.row(&[s(name), f(a), f(b), f(a - b)])?;
    }
    checks.push(Check::at_most(
        "the ligand-hole cluster moves the dd window by less than a volt",
        (dd_hole.1 - dd_neutral.1).abs(),
        1.0,
    ));
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nondegenerate_mixture_matches_independent_dense_spectra() -> Step {
        let mut checks = Vec::new();
        let opts = ResolventOpts {
            tolerance: 1e-8,
            ..ResolventOpts::default()
        };
        certified(&Parameters::merzoni(), &opts, &mut checks)?;
        for check in checks {
            assert!(check.passed(), "{}: {}", check.name, check.value);
        }
        Ok(())
    }
}
