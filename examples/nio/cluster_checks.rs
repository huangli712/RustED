//
// Project : RustED (风荷)
// File    : examples/nio/cluster_checks.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the checks of the cluster of the single ion beside a second
//           nickel site and of its spectra
//

//! The checks of the cluster of `cluster`: its sectors and the classes
//! of the quarter turn about the bond, the symmetry of its Hamiltonians
//! with a control that breaks it, the energies of its configurations
//! against the formulas of the tutorial; the single ion inside the
//! decoupled cluster against the library, and the product states of the
//! two decoupled sites as its eigenstates; the levels of the coupled
//! cluster and the decoupled levels they come from; the absorption and
//! the scattering of the ground level, of the lowest levels with a hole
//! on the ligand orbitals and of the levels the exciton of the paper
//! goes over into, beside the same spectra of the decoupled cluster.

mod comparison;

use std::f64::consts::PI;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use fir::complex::Complex;

use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::krylov::ResolventOpts;
use rusted::operators::Expr;
use rusted::xray::SpectralCurve;

use crate::checks::Check;
use crate::cluster::Cluster;
use crate::cluster_levels::{Character, Levels, Products, Solved, Tracked};
use crate::model::{Field, Monopoles, Parameters};
use crate::pair_spectra::{Final, Line, Measure, Measures, Operator, State};

use crate::tables::{Table, Tables};

use crate::checks::{BETA_GROUND, HALF_WIDTHS, INCIDENCE, L3, PRE_EDGE, PRE_EDGE_WINDOW, SIGMA};
use crate::model::{EG, T2G};
use crate::pair_spectra::START;

use crate::cluster;
use crate::cluster_levels;
use crate::spectra;

use crate::checks::{asymmetry, departure};
use crate::cluster::{
    build, core_modes, first_modes, ligand_modes, second_modes, spin_x, valence_modes,
};
use crate::model::{build as single, centroid, d_modes, l_modes, p_modes, rebuilt};
use crate::pair_spectra::{
    absorption as resolved, measured, resolved_lines, scattered, settled_measure,
};

use crate::spectra::{
    absorption as library_absorption, channels, gaussian, geometry, maxima, peak, stepped,
};
use crate::tables::{f, s, u};

/// The Lanczos measures a step settled: what each is, the steps it took
/// and the change of its last doubling.
type Record = Vec<(String, usize, f64)>;

/// The checks made, with their errors boxed.
type Outcome = Result<Vec<Check>, Box<dyn std::error::Error>>;

/// A step of the run, with its errors boxed.
type Step = Result<(), Box<dyn std::error::Error>>;

/// A set of decoupled states the coupled ones come from: its name and
/// its states in the ion.
type Origin = (&'static str, Vec<usize>);

/// The decoupled states the coupled ones come from.
struct Origins {
    /// The decoupled sets of states of the ion.
    chosen: Vec<Origin>,

    /// The states of the ground level of the second site beside them.
    beside: Range<usize>,

    /// Their weights in the states of the coupled cluster.
    tracked: Tracked,
}

/// The Lanczos measures of a set of states, each with the change of its
/// last doubling, and for each the operator and the state.
type Settled = (Vec<(Measure, f64)>, Vec<(usize, usize)>);

/// The measures of the cuts taken, with the names of the system, of the
/// set and of the cut.
type Taken = Vec<(&'static str, String, String, Measures)>;

/// The change of an absorption curve, over the norm of the curve, below
/// which its Lanczos measure is taken as settled.
const SETTLED: f64 = 1e-3;

/// The vectors of the Lanczos recurrence a line of the scattering is
/// read from: at the half width of the core hole the curve of a measure
/// of the coupled cluster changes by a few thousandths at five hundred
/// and twelve steps and by about a tenth of that at twice as many.
const STEPS: usize = 1024;

/// The relative tolerance of the certified lines the Lanczos ones are
/// checked against: the resolvent of the library certifies the residual
/// of a solution, which a thousand vectors bring to a thousandth of the
/// norm on the core-hole sector of the cluster, and no sooner.
const CERTIFIED: f64 = 1e-3;

/// The energy within which the states of one term lie, in eV: without
/// an exchange field a term is degenerate, and the window keeps it
/// apart from the neighbouring terms.
const TERM: f64 = 0.15;

/// The incidence of the experiment, from the surface normal, in radians.
fn incidence() -> f64 {
    (90.0 - INCIDENCE) * PI / 180.0
}

/// Negligible Gaussian tails beyond thirteen standard deviations cannot
/// affect a plotted cut. Keep every weight inside the padded window.
fn broaden(loss: &[f64], lines: &[Line]) -> SpectralCurve {
    let sticks: Vec<_> = lines
        .iter()
        .filter(|l| {
            l.loss >= loss[0] - 13.0 * SIGMA && l.loss <= loss[loss.len() - 1] + 13.0 * SIGMA
        })
        .map(|l| (l.loss, l.weight))
        .collect();
    curve(loss, gaussian(loss, &sticks, SIGMA))
}

/// A curve on the `omega`.
fn curve(omega: &[f64], intensity: Vec<f64>) -> SpectralCurve {
    SpectralCurve {
        omega: omega.to_vec(),
        intensity,
    }
}

/// The `work` done for every index in `0..count` together, one thread
/// per core at most, the results in the order of the indices.
fn together<T: Send>(
    count: usize,
    work: impl Fn(usize) -> Result<T, rusted::error::Error> + Sync + Send,
) -> Result<Vec<T>, rusted::error::Error> {
    // one thread per core at most, the jobs taken as they come: a measure
    // holds a vector of the operator per step of its recurrence, and a
    // thread per job would ask for the memory of all of them at once
    // Limit simultaneous retained bases on the 24,360-state sector.
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(count)
        .min(6);
    let next = AtomicUsize::new(0);
    let found: Vec<Mutex<Option<Result<T, rusted::error::Error>>>> =
        (0..count).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (found, next, work) = (&found, &next, &work);
            scope.spawn(move || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= count {
                        break;
                    }
                    // a slot left poisoned by a thread that panicked
                    // before stays undone, and is reported below
                    if let Ok(mut slot) = found[k].lock() {
                        *slot = Some(work(k));
                    }
                }
            });
        }
    });
    found
        .into_iter()
        .map(|slot| {
            let taken = slot.into_inner().map_err(|_| {
                rusted::error::Error::InvalidInput("the slot of a job was poisoned".to_owned())
            })?;
            taken.ok_or_else(|| {
                rusted::error::Error::InvalidInput("a job was left undone".to_owned())
            })?
        })
        .collect()
}

/// The checks of the cluster of table S1 and the tables of its levels
/// and of its spectra. The cluster is built twice, with the second site
/// coupled to the sigma ligand orbital and with it decoupled.
pub fn cluster(tables: &Tables) -> Outcome {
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

/// The steps of the cluster in their order: the model, the single ion
/// inside the decoupled cluster against the library, the levels of the
/// coupled cluster and the decoupled levels they come from, the spectra.
fn steps(tables: &Tables, p: &Parameters, checks: &mut Vec<Check>) -> Step {
    let mut timing = tables.open("cluster_timing", &["step", "seconds"])?;
    let start = Instant::now();
    let mut mark = |what: &str| -> std::io::Result<()> {
        // the seconds since the start of the run
        let seconds = start.elapsed().as_secs_f64();
        eprintln!("cluster: {what} after {seconds:.0} s");
        timing.row(&[s(what), f(seconds)])
    };
    let coupled = build(p, 1.0, Field::NONE, incidence())?;
    let loose = build(p, 0.0, Field::NONE, incidence())?;
    let first_only = cluster::partial(p, [true, false], Field::NONE, incidence())?;
    let second_only = cluster::partial(p, [false, true], Field::NONE, incidence())?;
    mark("the clusters built")?;
    model(tables, p, &coupled, checks)?;
    mark("the model checked")?;
    let inside = certified(tables, p, &loose, &first_only, &second_only, checks)?;
    mark("the single ion inside the decoupled cluster checked")?;
    comparison::charge_sectors(tables, &first_only, &second_only, &loose, p, checks)?;
    mark("all charges of the decoupled cluster checked")?;
    let couple = Levels::coupled(&coupled)?;
    mark("the classes of the coupled cluster diagonalized")?;
    let origins = origins(tables, &inside, &loose, &couple, checks)?;
    mark("the decoupled levels tracked")?;
    comparison::optical(tables, &coupled, &couple, checks)?;
    spectra(tables, &coupled, &loose, &inside, &couple, &origins, checks)?;
    mark("the spectra taken")?;
    Ok(())
}

/// The average energy of the configuration of the `groups` under `h`:
/// the trace of its block over its states, summed from the diagonal of
/// the transition table, so that a configuration a dense matrix cannot
/// hold is taken as well. The hopping, which has no diagonal element, is
/// left in `h`: the trace is the one of the Hamiltonian without it.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations` and of
/// `Expr::transitions`.
fn average(
    h: &Expr,
    space: &Space,
    groups: &[(&[FactorId], usize)],
) -> Result<f64, rusted::error::Error> {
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

/// The largest element of the `h` between two different `parts` of a
/// sector over the largest element of its blocks: zero for an operator
/// the quarter turn keeps. Every pair of classes is taken as one sector,
/// so that the elements between the two are read from the table.
///
/// # Errors
/// Returns the errors of `Sector::from_states` and `Expr::transitions`,
/// the latter when a term carries a state of the pair outside it, which
/// is what an operator that joins the classes does.
fn joined(h: &Expr, space: &Space, parts: &[Sector; 4]) -> Result<f64, rusted::error::Error> {
    let (mut largest, mut between): (f64, f64) = (0.0, 0.0);
    for a in 0..4 {
        for b in a..4 {
            // the sector of the class alone, or of the two classes
            let both = if a == b {
                parts[a].clone()
            } else {
                let mut states = parts[a].states().to_vec();
                states.extend_from_slice(parts[b].states());
                Sector::from_states(space, states)?
            };
            // which of the two classes every state of the sector belongs to
            let side: Vec<usize> = both
                .states()
                .iter()
                .map(|&state| usize::from(parts[a].position(state).is_none()))
                .collect();
            for entry in h.transitions(space, &both, &both, 0.0)?.entries() {
                // whether the row and the column lie in the same class
                let same = side[entry.row] == side[entry.col];
                let value = entry.value.abs();
                if same {
                    largest = largest.max(value);
                } else {
                    between = between.max(value);
                }
            }
        }
    }
    Ok(between / largest)
}

/// The parameters and the checks of the model of the cluster: its
/// sectors, the classes of the quarter turn, the symmetry of its
/// Hamiltonians and a control that breaks it, their Hermiticity and the
/// energies of its configurations. The tables `cluster_sectors` and
/// `cluster_configurations` are written.
fn model(tables: &Tables, p: &Parameters, coupled: &Cluster, checks: &mut Vec<Check>) -> Step {
    let space = &coupled.space;
    let neutral = coupled.neutral.len();
    let holed = coupled.holed.len();
    let sizes: Vec<usize> = coupled.classes.iter().map(Sector::len).collect();
    let holed_sizes: Vec<usize> = crate::adapted::classes(space, &coupled.holed, &cluster::SHELLS)?
        .iter()
        .map(Sector::len)
        .collect();
    let mut table = tables.open("cluster_sectors", &["sector", "states"])?;
    table.row(&[s("without a core hole"), u(neutral)])?;
    table.row(&[s("with a 2p hole"), u(holed)])?;
    for (b, n) in sizes.iter().enumerate() {
        table.row(&[s(&format!("class {b}")), u(*n)])?;
    }
    for (b, n) in holed_sizes.iter().enumerate() {
        table.row(&[s(&format!("with a 2p hole, class {b}")), u(*n)])?;
    }
    drop(table);
    checks.push(Check::at_most(
        "the cluster without a core hole holds C(30, 26) = 27405 states",
        (neutral as f64 - 27405.0).abs(),
        0.0,
    ));
    checks.push(Check::at_most(
        "the cluster with a 2p hole holds 6 C(30, 27) = 24360 states",
        (holed as f64 - 24360.0).abs(),
        0.0,
    ));
    for (name, found, total) in [
        ("without a core hole", &sizes, neutral),
        ("with a 2p hole", &holed_sizes, holed),
    ] {
        checks.push(Check::at_most(
            &format!("the four classes hold every state of the cluster {name} once"),
            (found.iter().sum::<usize>() as f64 - total as f64).abs(),
            0.0,
        ));
        checks.push(Check::at_least(
            &format!("every class of the cluster {name} holds a fifth of its states, at least"),
            *found.iter().min().unwrap_or(&0) as f64 / total as f64,
            0.2,
        ));
        checks.push(Check::at_most(
            &format!("every class of the cluster {name} holds a third of its states, at most"),
            *found.iter().max().unwrap_or(&0) as f64 / total as f64,
            0.33,
        ));
    }

    // the Hamiltonians join no two classes; a field along x does
    checks.push(Check::at_most(
        "the Hamiltonian of the cluster joins no two classes, at the largest element",
        joined(&coupled.h_initial, space, &coupled.classes)?,
        1e-12,
    ));
    let with_hole = crate::adapted::classes(space, &coupled.holed, &cluster::SHELLS)?;
    checks.push(Check::at_most(
        "the Hamiltonian with a 2p hole joins no two classes, at the largest element",
        joined(&coupled.h_hole, space, &with_hole)?,
        1e-12,
    ));
    let broken = coupled.h_initial.clone() + spin_x(space)?.scale(Complex::from(1e-3));
    checks.push(Check::at_least(
        "control: an exchange field of a millivolt along x makes the Hamiltonian join the classes, or the library refuses the block",
        // a term that carries a state of a pair of classes outside it
        // joins them as well
        joined(&broken, space, &coupled.classes).unwrap_or(1.0),
        1e-4,
    ));
    checks.push(Check::at_most(
        "the Hamiltonian of the cluster is Hermitian on its first class",
        asymmetry(&coupled.h_initial, space, &coupled.classes[0])?,
        1e-12,
    ));
    checks.push(Check::at_most(
        "the Hamiltonian with a 2p hole is Hermitian on its first class",
        asymmetry(&coupled.h_hole, space, &with_hole[0])?,
        1e-12,
    ));

    // the energies of the configurations against the formulas of the tutorial
    let (d, ligand, second, core) = (first_modes(), ligand_modes(), second_modes(), core_modes());
    // the Hamiltonians without hopping: every configuration is a sector of
    // theirs, and the hopping has no diagonal element, so the trace of a
    // configuration is the one of the full Hamiltonian
    let (still, stilled) = cluster::frozen(p, Field::NONE, space)?;
    let energy = |h: &Expr, groups: &[(&[FactorId], usize)]| average(h, space, groups);
    let ionic = energy(
        &still,
        &[
            (d.as_slice(), 8),
            (ligand.as_slice(), 10),
            (second.as_slice(), 8),
            (core.as_slice(), 6),
        ],
    )?;
    let first = energy(
        &still,
        &[
            (d.as_slice(), 9),
            (ligand.as_slice(), 9),
            (second.as_slice(), 8),
            (core.as_slice(), 6),
        ],
    )? - ionic;
    let other = energy(
        &still,
        &[
            (d.as_slice(), 8),
            (ligand.as_slice(), 9),
            (second.as_slice(), 9),
            (core.as_slice(), 6),
        ],
    )? - ionic;
    let doublon = energy(
        &still,
        &[
            (d.as_slice(), 7),
            (ligand.as_slice(), 10),
            (second.as_slice(), 9),
            (core.as_slice(), 6),
        ],
    )? - ionic;
    let core_ionic = energy(
        &stilled,
        &[
            (d.as_slice(), 8),
            (ligand.as_slice(), 10),
            (second.as_slice(), 8),
            (core.as_slice(), 5),
        ],
    )?;
    let core_first = energy(
        &stilled,
        &[
            (d.as_slice(), 9),
            (ligand.as_slice(), 9),
            (second.as_slice(), 8),
            (core.as_slice(), 5),
        ],
    )? - core_ionic;
    let core_other = energy(
        &stilled,
        &[
            (d.as_slice(), 8),
            (ligand.as_slice(), 9),
            (second.as_slice(), 9),
            (core.as_slice(), 5),
        ],
    )? - core_ionic;
    // the same transfer of the single ion, by the library model without
    // hopping: its field, being diagonal, does not touch a trace
    let ion = single(p, Monopoles::Slater, &EG, &T2G, 0.0)?;
    let (di, li, pi) = (d_modes(), l_modes(), p_modes());
    let (ion_ionic, ion_first) = (
        centroid(
            &ion.h_hole,
            &ion.space,
            &[(di.as_slice(), 8), (li.as_slice(), 10), (pi.as_slice(), 5)],
        )?
        .1,
        centroid(
            &ion.h_hole,
            &ion.space,
            &[(di.as_slice(), 9), (li.as_slice(), 9), (pi.as_slice(), 5)],
        )?
        .1,
    );
    let ion_first = ion_first - ion_ionic;
    let mut table = tables.open(
        "cluster_configurations",
        &["transfer", "energy", "expected", "difference"],
    )?;
    for (name, found, expected) in [
        ("d9 L9 d8 - d8 L10 d8", first, p.delta),
        ("d8 L9 d9 - d8 L10 d8", other, p.delta),
        ("d7 L10 d9 - d8 L10 d8", doublon, p.u_dd),
        (
            "d9 L9 d8 - d8 L10 d8, with a 2p hole",
            core_first,
            ion_first,
        ),
        ("d8 L9 d9 - d8 L10 d8, with a 2p hole", core_other, p.delta),
    ] {
        table.row(&[s(name), f(found), f(expected), f(found - expected)])?;
        // the last one: the ligand level does not move with a core hole,
        // so the transfer to the second site costs what it costs without
        checks.push(Check::at_most(
            &format!("the energy of the transfer {name} is the expected one"),
            (found - expected).abs(),
            1e-9,
        ));
    }
    Ok(())
}

/// The single ion inside the decoupled cluster: its states without and
/// with a core hole on a spectator of the second site, the ion of the
/// second site on a spectator of the first one, the positions of their
/// product states, the energy the spectators add and the library ion.
struct Inside {
    /// The ion beside the full `2p` shell.
    ion: Solved,

    /// The second site beside the full `2p` shell.
    second: Solved,

    /// The positions of the product states of the Fock states of the two
    /// slices.
    positions: Vec<Vec<usize>>,

    /// The energy the passive sites add to the states of the two slices:
    /// the product states lie that much lower in the decoupled cluster.
    shift: f64,
}

/// The single ion inside the cluster `loose` with the second site
/// decoupled, read on the cluster `first_only` of the first site alone
/// and the cluster `second_only` of the second site alone: its slices,
/// their levels against the library, their absorption against the library
/// and the product states of the two sites as the eigenstates of the
/// decoupled cluster. The table `cluster_ion` is written.
fn certified(
    tables: &Tables,
    p: &Parameters,
    loose: &Cluster,
    first_only: &Cluster,
    second_only: &Cluster,
    checks: &mut Vec<Check>,
) -> Result<Inside, Box<dyn std::error::Error>> {
    let space = &loose.space;
    let second = second_modes();
    let ion_modes: Vec<FactorId> = valence_modes()[..20].to_vec();
    let frozen_second = cluster_levels::spectator(&loose.neutral, space, &second, 8)?;
    // eight electrons on the `3d` shell of the first site leave ten on
    // the ligand orbitals: a spectator of the ion in its lowest configuration
    let frozen_first = cluster_levels::spectator(&loose.neutral, space, &first_modes(), 8)?;
    let ion_sector = cluster_levels::slice(&loose.neutral, space, &second, frozen_second)?;
    let hole_sector = cluster_levels::slice(&loose.holed, space, &second, frozen_second)?;
    let second_sector = cluster_levels::slice(&loose.neutral, space, &ion_modes, frozen_first)?;
    let (first, rest): ([Range<usize>; 3], [Range<usize>; 3]) =
        ([0..10, 10..20, 0..0], [0..0, 0..0, 20..30]);
    let ion = Solved::solve(&first_only.h_initial, space, &ion_sector, &first)?;
    let hole = Solved::solve(&first_only.h_hole, space, &hole_sector, &first)?;
    let second = Solved::solve(&second_only.h_initial, space, &second_sector, &rest)?;
    let mut table = tables.open(
        "cluster_ion",
        &[
            "site",
            "level",
            "first state",
            "states",
            "energy",
            "library",
            "difference",
            "transfer",
        ],
    )?;
    for (site, found, wanted) in [
        ("first", ion_sector.len(), 190usize),
        ("first, with a 2p hole", hole_sector.len(), 120),
        ("second", second_sector.len(), 45),
    ] {
        table.row(&[
            s(site),
            u(0),
            u(0),
            u(found),
            f(0.0),
            f(0.0),
            f(0.0),
            f(0.0),
        ])?;
        checks.push(Check::at_most(
            &format!("the slice of the {site} site holds {wanted} states"),
            (found as f64 - wanted as f64).abs(),
            0.0,
        ));
    }
    drop(table);

    let library = spectra::Solved::new(rebuilt(
        &single(p, Monopoles::Slater, &EG, &T2G, 1.0)?,
        p,
        Field::NONE,
    )?)?;
    let (theirs, theirs_hole) = (
        library.first.blocks()[0].evals.clone(),
        library.hole.blocks()[0].evals.clone(),
    );
    let worst = |mine: &[f64], theirs: &[f64]| -> f64 {
        // the energies of a slice exceed those of the ion by a constant
        let shift = mine[0] - theirs[0];
        mine.iter()
            .zip(theirs)
            .map(|(a, b)| (a - b - shift).abs())
            .fold(0.0, f64::max)
    };
    checks.push(Check::at_most(
        "the levels of the single ion inside the decoupled cluster are the library ones, to a common shift",
        worst(&ion.energies, &theirs),
        1e-9,
    ));
    checks.push(Check::at_most(
        "the levels of the single ion with a 2p hole inside the decoupled cluster are the library ones, to a common shift",
        worst(&hole.energies, &theirs_hole),
        1e-9,
    ));
    // the passive sites: their levels are the constant the states of a
    // slice exceed those of its ion by
    let passive = 8.0 * p.e_d();
    checks.push(Check::at_most(
        "the levels of the single ion inside the cluster exceed the library ones by the level of the passive second site",
        ((ion.energies[0] - theirs[0]) - passive).abs(),
        1e-9,
    ));
    // with a core hole the levels of the ion inside the cluster differ
    // from the library ones by one more constant: the nineteen electrons
    // of the `3d` and ligand shells lose the shift of the tutorial, the
    // five `2p` electrons take twice it
    checks.push(Check::at_most(
        "the levels of the single ion with a 2p hole inside the cluster exceed the library ones by the level of the passive second site, less nine times the common shift of the core-hole levels",
        ((hole.energies[0] - theirs_hole[0]) - (passive - 9.0 * p.core_levels_shift())).abs(),
        1e-9,
    ));
    // the absorption of the slice lies that much below the one of the
    // ion: the bookkeeping of its levels with a core hole, the levels
    // without one being those of the ion
    let between = (hole.energies[0] - theirs_hole[0]) - (ion.energies[0] - theirs[0]);
    let shift = passive + 8.0 * p.e_d() + 10.0 * p.e_l();

    let mut table = tables.open(
        "cluster_ion",
        &[
            "site",
            "level",
            "first state",
            "states",
            "energy",
            "library",
            "difference",
            "transfer",
        ],
    )?;
    for (k, level) in ion.groups().iter().enumerate() {
        let (mine, library) = (
            ion.energies[level.start] - ion.energies[0],
            theirs[level.start] - theirs[0],
        );
        table.row(&[
            s("first"),
            u(k),
            u(level.start),
            u(level.len()),
            f(mine),
            f(library),
            f(mine - library),
            f(ion.transfer(level)),
        ])?;
    }
    for (k, level) in second.groups().iter().enumerate() {
        table.row(&[
            s("second"),
            u(k),
            u(level.start),
            u(level.len()),
            f(second.energies[level.start] - second.energies[0]),
            f(f64::NAN),
            f(f64::NAN),
            f(second.transfer(level)),
        ])?;
    }
    drop(table);

    // the absorption of the ground level of the ion: the turned light on the slices against the library
    let gamma = HALF_WIDTHS[0];
    let lanczos = ResolventOpts {
        tolerance: 1e-10,
        ..ResolventOpts::default()
    };
    let raw = stepped(-8.0, 24.0, 0.02);
    let hamiltonian = Operator::new(&first_only.h_hole, space, &hole_sector, &hole_sector)?;
    let state = library.thermal(BETA_GROUND)?;
    let polarizations = channels(&library.ion)?;
    let (incoming, _) = geometry(&library.ion, incidence())?;
    let ground = ion.groups().remove(0);
    let states: Vec<State> = ground
        .clone()
        .map(|m| ion.state(m, 1.0 / ground.len() as f64))
        .collect();
    let mut compared: Vec<(&str, Expr, Expr)> = polarizations
        .iter()
        .enumerate()
        .map(|(k, d)| {
            (
                ["x", "y", "z"][k],
                first_only.polarizations[k].clone(),
                d.clone(),
            )
        })
        .collect();
    compared.push((
        "the pi light of the experiment",
        first_only.incoming.clone(),
        incoming,
    ));
    for (name, mine, theirs) in &compared {
        let operator = Operator::new(mine, space, &ion_sector, &hole_sector)?;
        let shifted: Vec<f64> = raw.iter().map(|&e| e + between).collect();
        let found = resolved(&hamiltonian, &operator, &states, &shifted, gamma, &lanczos)?;
        let reference = library_absorption(&library, &state, theirs, &raw, gamma)?;
        checks.push(Check::at_most(
            &format!("on the single ion inside the decoupled cluster the resolved absorption of the ground level is the library one, {name}, at the peak"),
            departure(&curve(&raw, found), &reference)
                / peak(&reference, -8.0, 24.0).map_or(1.0, |(_, i)| i),
            1e-8,
        ));
    }

    // the product states of the two sites as the eigenstates of the cluster
    let positions = cluster_levels::positions(&loose.neutral, space, &ion_sector, &second_sector)?;
    let operator = Operator::new(&loose.h_initial, space, &loose.neutral, &loose.neutral)?;
    let exciton = ion
        .groups()
        .iter()
        .find(|level| level.contains(&55))
        .cloned()
        .ok_or("no level of the ion holds the 56th eigenstate")?;
    let (mut worst, mut tested): (f64, usize) = (0.0, 0);
    for a in ground.clone().chain(exciton) {
        for b in second.groups()[0].clone() {
            let (v, e) =
                cluster_levels::product(&ion, a, &second, b, &positions, loose.neutral.len());
            let hv = operator.apply(&v)?;
            let residual = hv
                .iter()
                .zip(&v)
                .map(|(h, x)| (*h - x.scale(e - shift)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            worst = worst.max(residual);
            tested += 1;
        }
    }
    checks.push(Check::at_most(
        &format!("with the second site decoupled the product states of the two sites are eigenstates of the cluster, {tested} of them, at the residual"),
        worst,
        1e-8,
    ));
    Ok(Inside {
        ion,
        second,
        positions,
        shift,
    })
}

/// The decoupled levels the coupled ones come from: the ground level of
/// the ion, the level of its 56th eigenstate, the exciton of the paper,
/// and its lowest level with a hole on the ligand orbitals, each beside
/// the ground level of the second site. Their weight in the states of
/// the coupled cluster is taken and written with the levels. The names
/// and the ranges of the ion, the range of the second site and the
/// weights are returned.
fn origins(
    tables: &Tables,
    inside: &Inside,
    loose: &Cluster,
    couple: &Levels,
    checks: &mut Vec<Check>,
) -> Result<Origins, Box<dyn std::error::Error>> {
    let (ion_levels, second_levels) = (inside.ion.groups(), inside.second.groups());
    // the 56th eigenstate of the ion, the exciton of the paper, and the
    // lowest state with a hole on the ligand orbitals
    let exciton = ion_levels
        .iter()
        .find(|level| level.contains(&55))
        .cloned()
        .ok_or("no level of the ion holds the 56th eigenstate")?;
    let lowest = ion_levels
        .iter()
        .find(|level| inside.ion.transfer(level) >= 0.5)
        .cloned()
        .ok_or("the ion has no level with a hole on the ligand orbitals")?;
    let above = |level: &Range<usize>| inside.ion.energies[level.start] - inside.ion.energies[0];
    checks.push(Check::at_most(
        "the level of the 56th eigenstate of the ion lies at 6.84 eV",
        (above(&exciton) - 6.84).abs(),
        0.05,
    ));
    checks.push(Check::at_most(
        "the lowest level of the ion with a hole on the ligand orbitals lies at 6.30 eV",
        (above(&lowest) - 6.297).abs(),
        0.02,
    ));
    // a term of the ion: the states within a term's width of a state
    // whose weight on the ligand-hole configurations lies on the same
    // side of one half
    let multiplet = |centre: &Range<usize>| -> Vec<usize> {
        let side = inside.ion.transfer(centre) >= 0.5;
        (0..inside.ion.energies.len())
            .filter(|&m| {
                (inside.ion.energies[m] - inside.ion.energies[centre.start]).abs() <= 2.0 * TERM
            })
            .filter(|&m| (inside.ion.character[m].transfer() >= 0.5) == side)
            .collect()
    };
    let chosen: Vec<Origin> = vec![
        ("ground", ion_levels[0].clone().collect()),
        ("exciton", multiplet(&exciton)),
        ("lowest transfer", multiplet(&lowest)),
    ];
    let beside = second_levels[0].clone();
    // without an exchange field the ground term of the second site is
    // the triplet of d8, its next level a dd excitation
    let triplet = inside.second.groups()[0].len();
    let gap = inside.second.energies[triplet] - inside.second.energies[0];
    checks.push(Check::at_most(
        "the ground term of the second site is the triplet of d8: three states, a gap of at least 0.6 eV",
        (triplet as f64 - 3.0).abs() + (0.6 - gap).max(0.0),
        1e-8,
    ));
    // the ground of the decoupled cluster in the frame of the slices, the
    // one the product states are read in
    let ground = inside.ion.energies[0] + inside.second.energies[0];
    let tracked = cluster_levels::tracked(
        couple,
        &inside.ion,
        &inside.second,
        &beside,
        &chosen,
        &inside.positions,
        ground,
    )?;
    for ((name, _, weight), (_, level)) in tracked.found.iter().zip(&chosen) {
        // the states of the decoupled set beside the second site
        let states = level.len() * beside.len();
        checks.push(Check::at_most(
            &format!("the weight of the decoupled states {name} over the states of the coupled cluster adds up to its {states} states"),
            (weight.iter().sum::<f64>() - states as f64).abs(),
            1e-6,
        ));
    }
    checks.push(Check::at_least(
        "the ground level of the coupled cluster holds the ground level of the decoupled one",
        couple.groups[0]
            .clone()
            .map(|m| tracked.found[0].2[m])
            .sum(),
        0.5,
    ));

    // the levels of the coupled cluster
    let mut header: Vec<String> = [
        "system",
        "level",
        "first state",
        "states",
        "energy",
        "class 0",
        "class 1",
        "class 2",
        "class 3",
        "P_8_10_8",
        "P_9_9_8",
        "P_8_9_9",
        "P_9_10_7",
        "P_7_10_9",
        "n_first",
        "n_ligand",
        "n_second",
        "transfer",
    ]
    .iter()
    .map(|name| (*name).to_owned())
    .collect();
    for (name, _, _) in &tracked.found {
        header.push(format!("from {name}"));
    }
    let mut table = tables.open(
        "cluster_levels",
        &header.iter().map(String::as_str).collect::<Vec<_>>(),
    )?;
    couple.write(&mut table, &tracked)?;
    drop(table);

    // where the decoupled levels go
    let mut table = tables.open(
        "cluster_tracking",
        &[
            "from",
            "energy decoupled",
            "product states",
            "level",
            "energy",
            "states",
            "weight",
            "transfer",
        ],
    )?;
    for ((name, energy, weight), (_, level)) in tracked.found.iter().zip(&chosen) {
        // the states of the decoupled level
        let states = level.len() * beside.len();
        let mut holders: Vec<(usize, f64)> = couple
            .groups
            .iter()
            .enumerate()
            .map(|(j, g)| (j, g.clone().map(|m| weight[m]).sum::<f64>()))
            .filter(|&(_, w)| w >= 0.01 * states as f64)
            .collect();
        holders.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (j, w) in holders {
            let g = &couple.groups[j];
            table.row(&[
                s(name),
                f(*energy),
                u(states),
                u(j),
                f(couple.split.energies[g.start] - couple.split.energies[0]),
                u(g.len()),
                f(w),
                f(couple.transfer(g)),
            ])?;
        }
    }
    drop(table);

    // the levels of the decoupled cluster: the products of the two sites
    let products = Products::new(
        &inside.ion,
        &inside.second,
        &inside.positions,
        loose.neutral.len(),
        inside.shift,
    );
    let mut table = tables.open(
        "cluster_decoupled",
        &[
            "level",
            "first state",
            "states",
            "energy",
            "P_8_10_8",
            "P_9_9_8",
            "P_8_9_9",
            "transfer",
        ],
    )?;
    for (k, level) in products.groups().iter().enumerate() {
        table.row(&[
            u(k),
            u(level.start),
            u(level.len()),
            f(products.energies[level.start] - products.energies[0]),
            f(mean_of(&products, level, |c| c.weight([8, 10, 8]))),
            f(mean_of(&products, level, |c| c.weight([9, 9, 8]))),
            f(mean_of(&products, level, |c| c.weight([8, 9, 9]))),
            f(products.transfer(level)),
        ])?;
    }
    Ok(Origins {
        chosen,
        beside,
        tracked,
    })
}

/// The mean of a weight over the states of a `level` of the `products`.
fn mean_of(products: &Products<'_>, level: &Range<usize>, of: impl Fn(&Character) -> f64) -> f64 {
    level
        .clone()
        .map(|m| of(&products.character[m]))
        .sum::<f64>()
        / level.len() as f64
}

/// The operators of the spectra of one cluster: the light of the
/// experiment on its sectors.
struct Light {
    /// The Hamiltonian with one `2p` hole.
    hamiltonian: Operator,

    /// The absorption of the incident `pi` light.
    absorb: Operator,

    /// The emission of the outgoing light, both linear channels.
    emit: Vec<Operator>,

    /// The absorption of the linear polarizations `x`, `y` and `z`.
    isotropic: Vec<Operator>,
}

impl Light {
    /// The light of the experiment on the sectors of the `cluster`.
    ///
    /// # Errors
    /// Returns the errors of `Operator::new`.
    fn new(cluster: &Cluster) -> Result<Light, rusted::error::Error> {
        let space = &cluster.space;
        let (from, to) = (&cluster.neutral, &cluster.holed);
        Ok(Light {
            hamiltonian: Operator::new(&cluster.h_hole, space, to, to)?,
            absorb: Operator::new(&cluster.incoming, space, from, to)?,
            emit: cluster
                .outgoing
                .iter()
                .map(|d| Operator::new(d, space, to, from))
                .collect::<Result<_, _>>()?,
            isotropic: cluster
                .polarizations
                .iter()
                .map(|d| Operator::new(d, space, from, to))
                .collect::<Result<_, _>>()?,
        })
    }

    /// Each worker owns a single initial state. Incident energies and
    /// both outgoing channels reuse its Krylov basis, never another loss.
    fn scattering<F: Final + Sync>(
        &self,
        states: &[State],
        energies: &[f64],
        finals: &F,
    ) -> Result<Vec<Vec<Line>>, Error> {
        let results = together(states.len(), |k| {
            let state = &states[k];
            let rhs = self.absorb.apply(&state.vector)?;
            let basis = Measure::short(&self.hamiltonian, &rhs, STEPS)?;
            self.lines(state, energies, finals, &basis, &rhs)
        })?;
        let mut cuts = vec![Vec::new(); energies.len()];
        for state in results {
            for (cut, lines) in cuts.iter_mut().zip(state) {
                cut.extend(lines);
            }
        }
        Ok(cuts)
    }

    /// Check the residual in the original core-hole space at every shift.
    fn lines<F: Final>(
        &self,
        state: &State,
        energies: &[f64],
        finals: &F,
        basis: &Measure,
        rhs: &[Complex],
    ) -> Result<Vec<Vec<Line>>, Error> {
        let mut cuts = Vec::new();
        for &at in energies {
            let z = Complex::new(at + state.energy, HALF_WIDTHS[0]);
            let solution = basis.solve(z)?;
            let hx = self.hamiltonian.apply(&solution)?;
            let error: f64 = solution
                .iter()
                .zip(hx)
                .zip(rhs)
                .map(|((&x, h), &b)| (z * x - h - b).abs_sqr())
                .sum();
            let norm: f64 = rhs.iter().map(|x| x.abs_sqr()).sum();
            let residual = (error / norm.max(f64::MIN_POSITIVE)).sqrt();
            if !residual.is_finite() || residual > CERTIFIED {
                if basis.steps() == STEPS {
                    let extended = Measure::kept(&self.hamiltonian, rhs, 2 * STEPS)?;
                    return self.lines(state, energies, finals, &extended, rhs);
                }
                return Err(Error::InvalidInput(format!(
                    "core-hole residual {residual:e} at initial {} and energy {at}",
                    state.index
                )));
            }
            cuts.push(scattered(state, finals, &self.emit, &solution)?);
        }
        Ok(cuts)
    }

    fn certified<F: Final>(
        &self,
        states: &[State],
        at: f64,
        finals: &F,
        lanczos: &ResolventOpts,
    ) -> Result<Vec<Line>, Error> {
        resolved_lines(
            &self.hamiltonian,
            &self.absorb,
            &self.emit,
            states,
            Complex::new(at, HALF_WIDTHS[0]),
            finals,
            lanczos,
        )
    }
}

/// The measures of the absorption of the `states` under the light of
/// the `light`, one Lanczos measure per state and operator, built
/// together and settled on the `points`: the measures with the change of
/// their last doubling, and for each the operator and the state.
///
/// # Errors
/// Returns the errors of `Operator::apply` and `settled_measure`.
fn measures(
    light: &Light,
    isotropic: bool,
    states: &[State],
    points: &[f64],
    gamma: f64,
) -> Result<Settled, rusted::error::Error> {
    let lights = if isotropic {
        &light.isotropic
    } else {
        std::slice::from_ref(&light.absorb)
    };
    let jobs: Vec<(usize, usize)> = (0..lights.len())
        .flat_map(|d| (0..states.len()).map(move |m| (d, m)))
        .collect();
    let found = together(jobs.len(), |k| {
        let (d, m) = jobs[k];
        let rhs = lights[d].apply(&states[m].vector)?;
        let shifted: Vec<f64> = points.iter().map(|&x| x + states[m].energy).collect();
        // the measure with the change of its last doubling
        settled_measure(&light.hamiltonian, &rhs, &shifted, gamma, START, SETTLED)
            .map(|(found, _, change)| (found, change))
    })?;
    Ok((found, jobs))
}

/// The absorption read from the `found` measures of the `jobs` on the
/// `points`, the populations weighed in.
fn read(
    found: &[(Measure, f64)],
    jobs: &[(usize, usize)],
    states: &[State],
    points: &[f64],
    gamma: f64,
) -> Vec<f64> {
    let mut intensity = vec![0.0; points.len()];
    for ((measure, _), &(_, m)) in found.iter().zip(jobs) {
        let shifted: Vec<f64> = points.iter().map(|&x| x + states[m].energy).collect();
        let curve = measure.absorbed(&shifted, gamma, measure.steps());
        for (x, y) in intensity.iter_mut().zip(curve) {
            *x += states[m].population * y;
        }
    }
    intensity
}

/// The strongest maximum of the `absorbed` below the main resonance, in
/// the frame of the experiment: the pre-edge of a level.
fn pre_edge(absorbed: &[f64], raw: &[f64], offset: f64) -> Result<f64, Box<dyn std::error::Error>> {
    let found = curve(raw, absorbed.to_vec());
    let (every, top) =
        peak(&found, raw[0], raw[raw.len() - 1]).ok_or("the level absorbs nothing")?;
    maxima(
        &found,
        PRE_EDGE_WINDOW.0 - offset,
        PRE_EDGE_WINDOW.1 - offset,
    )
    .into_iter()
    .max_by(|a, b| a.1.total_cmp(&b.1))
    .map(|(x, _)| x + offset)
    .ok_or_else(|| {
        format!(
            "no maximum below the main resonance: the absorption peaks at {:.3} eV with {:.3e}",
            every + offset,
            top
        )
        .into()
    })
}

fn probabilities(c: &Character) -> [f64; 3] {
    [
        c.weight([9, 9, 8]),
        c.weight([8, 9, 9]),
        c.weight([8, 10, 8]),
    ]
}

/// The row of the measures in the table `cluster_peaks`.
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

/// A cut of the scattering: the states, the incident energy and the
/// names of the set and of the cut in the tables.
struct Cut {
    /// The name of the set of states.
    ensemble: String,

    /// The name of the cut.
    cut: &'static str,

    /// The incident energy, in the frame of the experiment.
    at: f64,

    /// The states.
    states: Vec<State>,
}

/// The cuts of one system: its name, the cuts and the shift of its
/// energies to the frame of the experiment.
struct Cuts<'a> {
    /// The name of the system in the tables.
    system: &'static str,

    /// The cuts.
    plans: &'a [Cut],

    /// The raw photon energy of a cut is the one of the experiment less
    /// the offset.
    offset: f64,
}

/// The tables of the scattering, open together while the cuts are taken.
struct Ledger {
    /// The curves `cluster_rixs`.
    curves: Table,

    /// The lines `cluster_rixs_lines`.
    lines: Table,

    /// The measures `cluster_peaks`.
    peaks: Table,
}

/// The `cuts` through the `light`, the states without a core hole of the
/// `finals` ending the scattering: the lines of every cut, its curve and
/// its measures, with the rows of the tables of the `ledger`. The
/// measures are returned with the names of the set and of the cut.
///
/// # Errors
/// Returns the errors of `Light::scattering` and of the tables.
fn take<'c, F: Final + Sync, C: Fn(usize) -> &'c Character>(
    light: &Light,
    finals: &F,
    character: &C,
    cuts: Cuts<'_>,
    ledger: &mut Ledger,
) -> Result<Taken, Box<dyn std::error::Error>> {
    let Cuts {
        system,
        plans,
        offset,
    } = cuts;
    let Ledger {
        curves,
        lines,
        peaks,
    } = ledger;
    // the losses of the curves
    let loss = stepped(-2.0, 4.0, 0.005);
    let mut found = Vec::new();
    for group in plans.chunk_by(|a, b| a.ensemble == b.ensemble) {
        let incident: Vec<_> = group.iter().map(|plan| plan.at - offset).collect();
        eprintln!(
            "cluster: {system} {}, {} initial states",
            group[0].ensemble,
            group[0].states.len()
        );
        let results = light.scattering(&group[0].states, &incident, finals)?;
        for (plan, lines_of) in group.iter().zip(results) {
            let broadened = broaden(&loss, &lines_of);
            for (k, &x) in loss.iter().enumerate() {
                curves.row(&[
                    s(system),
                    s(plan.cut),
                    s(&plan.ensemble),
                    f(plan.at),
                    f(x),
                    f(broadened.intensity[k]),
                ])?;
            }
            // Publish the sticks in the window of Fig. 17, without a weight
            // threshold. Broadening and both window sums use all transitions.
            for line in lines_of
                .iter()
                .filter(|line| (-2.5..=2.0).contains(&line.loss))
            {
                let c = character(line.end);
                lines.row(&[
                    s(system),
                    s(plan.cut),
                    s(&plan.ensemble),
                    f(line.loss),
                    f(line.weight),
                    u(line.initial),
                    u(line.end),
                    f(c.weight([8, 10, 8])),
                    f(c.weight([9, 9, 8])),
                    f(c.weight([8, 9, 9])),
                ])?;
            }
            let measures = measured(&broadened, &lines_of, |end| probabilities(character(end)));
            row_of(peaks, system, plan.cut, &plan.ensemble, plan.at, &measures)?;
            found.push((system, plan.ensemble.clone(), plan.cut.to_owned(), measures));
        }
    }
    Ok(found)
}

/// The absorption and the scattering of the coupled cluster and of the
/// decoupled one: of the ground level, of the lowest levels with a hole
/// on the ligand orbitals and of the levels the exciton of the paper
/// goes over into. The tables `cluster_xas`, `cluster_rixs`,
/// `cluster_rixs_lines`, `cluster_peaks` and `cluster_measure` are
/// written.
fn spectra(
    tables: &Tables,
    coupled: &Cluster,
    loose: &Cluster,
    inside: &Inside,
    couple: &Levels,
    origins: &Origins,
    checks: &mut Vec<Check>,
) -> Step {
    let Origins {
        chosen,
        beside,
        tracked,
    } = origins;
    let gamma = HALF_WIDTHS[0];
    let certified = ResolventOpts {
        tolerance: CERTIFIED,
        ..ResolventOpts::default()
    };
    let pair = Light::new(coupled)?;
    let bare = Light::new(loose)?;
    let mut record: Record = Vec::new();

    // the energy axis: the maximum of the isotropic absorption of the
    // ground level of the single ion inside the decoupled cluster is put
    // at L3, the axis the spectra of the single ion were taken on
    let aligned = stepped(845.0, 875.0, 0.01);
    // the wide grid of the search for the main resonances of the clusters:
    // on the raw axis their levels lie about a hundred and twenty-five
    // volts below the ion's, the `3d` level of the second site being the
    // one of an ion beside ten ligand electrons
    let wide = stepped(-200.0, 60.0, 0.25);

    // the ground level of the coupled cluster: its isotropic absorption
    // on three grids from one measure per polarization and state, its own
    // main resonance
    let ground: Vec<usize> = (0..couple.groups[0].len()).collect();
    let ground_states = couple.states(&ground);
    let (found, jobs) = measures(&pair, true, &ground_states, &wide, gamma)?;
    let (mut steps, mut change): (usize, f64) = (0, 0.0);
    for (measure, c) in &found {
        steps = steps.max(measure.steps());
        change = change.max(*c);
    }
    record.push((
        "ground level of the coupled cluster, isotropic".to_owned(),
        steps,
        change,
    ));
    let isotropic = |omega: &[f64]| read(&found, &jobs, &ground_states, omega, gamma);
    let (l3_wide, _) = peak(&curve(&wide, isotropic(&wide)), wide[0], 60.0).ok_or(
        "the absorption of the ground level of the coupled cluster has no maximum on the wide grid",
    )?;
    let coarse = stepped(l3_wide - 1.0, l3_wide + 1.0, 0.02);
    let (l3_coupled, _) = peak(
        &curve(&coarse, isotropic(&coarse)),
        coarse[0],
        coarse[coarse.len() - 1],
    )
    .ok_or(
        "the absorption of the ground level of the coupled cluster has no maximum on the fine grid",
    )?;
    // each cluster on the axis of its own main resonance, put at L3: on
    // their common raw axis the resonance of the coupled cluster lies
    // above the one of the decoupled cluster, and a common axis would
    // take the pre-edge of the experiment to the main resonance of the
    // decoupled cluster
    let offset = L3 - l3_coupled;
    let raw: Vec<f64> = aligned.iter().map(|&e| e - offset).collect();
    let xas = isotropic(&raw);

    // the decoupled cluster: the ground level of the ion beside the
    // ground level of the second site, its main resonance and its axis
    let products = Products::new(
        &inside.ion,
        &inside.second,
        &inside.positions,
        loose.neutral.len(),
        inside.shift,
    );
    let ion_ground: Vec<usize> = inside.ion.groups().remove(0).collect();
    let decoupled_ground = products.states(&ion_ground, beside);
    let (found, jobs) = measures(&bare, true, &decoupled_ground, &wide, gamma)?;
    record.push((
        "ground level of the decoupled cluster, isotropic".to_owned(),
        found.iter().map(|m| m.0.steps()).max().unwrap_or(0),
        found.iter().map(|m| m.1).fold(0.0, f64::max),
    ));
    let (l3_decoupled, _) = peak(
        &curve(&wide, read(&found, &jobs, &decoupled_ground, &wide, gamma)),
        wide[0],
        60.0,
    )
    .ok_or(
        "the absorption of the ground level of the decoupled cluster has no maximum on the wide grid",
    )?;
    let coarse = stepped(l3_decoupled - 1.0, l3_decoupled + 1.0, 0.02);
    let (l3_decoupled, _) = peak(
        &curve(&coarse, read(&found, &jobs, &decoupled_ground, &coarse, gamma)),
        coarse[0],
        coarse[coarse.len() - 1],
    )
    .ok_or("the absorption of the ground level of the decoupled cluster has no maximum on the fine grid")?;
    let bare_offset = L3 - l3_decoupled;
    let bare_raw: Vec<f64> = aligned.iter().map(|&e| e - bare_offset).collect();
    let xas_decoupled = read(&found, &jobs, &decoupled_ground, &bare_raw, gamma);
    checks.push(Check::at_most(
        "the main resonance of the coupled cluster lies five volts from the one of the decoupled cluster",
        (l3_coupled - l3_decoupled).abs(),
        5.0,
    ));

    // the pi absorption of the ground level of the coupled cluster on the
    // whole grid
    let (found, jobs) = measures(&pair, false, &ground_states, &raw, gamma)?;
    record.push((
        "ground level of the coupled cluster, pi".to_owned(),
        found.iter().map(|m| m.0.steps()).max().unwrap_or(0),
        found.iter().map(|m| m.1).fold(0.0, f64::max),
    ));
    let pi_ground = read(&found, &jobs, &ground_states, &raw, gamma);
    // the sets of states: of the coupled cluster its lowest level with a
    // hole on the ligand orbitals and the levels the exciton and the
    // lowest transfer term of the decoupled cluster go over into, each
    // with its pi absorption and its pre-edge; of the decoupled cluster
    // the ground level, the exciton and the lowest transfer term of the
    // ion beside the ground level of the second site
    let descending = |k: usize| -> Vec<usize> {
        // the coupled states holding half of the tracked weight of the
        // decoupled set, the heaviest first, then ascending
        let (_, _, weight) = &tracked.found[k];
        let total: f64 = weight.iter().sum();
        let mut holders: Vec<(usize, f64)> = (0..weight.len()).map(|m| (m, weight[m])).collect();
        holders.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (mut sum, mut chosen): (f64, Vec<usize>) = (0.0, Vec::new());
        for (m, w) in holders {
            if sum >= 0.5 * total {
                break;
            }
            sum += w;
            chosen.push(m);
        }
        chosen.sort_unstable();
        chosen
    };
    let mut sets: Vec<(&'static str, String, Vec<State>)> = Vec::new();
    // the lowest level of the coupled cluster with a hole on the ligand
    // orbitals: above it the levels lie too close for a level to stand
    // for a term
    let lowest = couple
        .lowest_transfer()
        .ok_or("the coupled cluster has no level with a hole on the ligand orbitals")?;
    let states: Vec<usize> = lowest.clone().collect();
    sets.push((
        "coupled",
        "lowest transfer level".to_owned(),
        couple.states(&states),
    ));
    for k in [1, 2] {
        sets.push((
            "coupled",
            format!("from {}", chosen[k].0),
            couple.states(&descending(k)),
        ));
    }
    for (name, level) in chosen {
        sets.push((
            "decoupled",
            format!("from {name}"),
            products.states(level, beside),
        ));
    }

    let mut absorptions: Vec<(&'static str, String, Vec<f64>, Option<f64>)> = Vec::new();
    for (system, name, states) in &sets {
        // the cluster and its axis
        let (light, grid, shift) = if *system == "coupled" {
            (&pair, &raw, offset)
        } else {
            (&bare, &bare_raw, bare_offset)
        };
        let (found, jobs) = measures(light, false, states, grid, gamma)?;
        record.push((
            format!("{system} {name}, pi"),
            found.iter().map(|m| m.0.steps()).max().unwrap_or(0),
            found.iter().map(|m| m.1).fold(0.0, f64::max),
        ));
        let absorption = read(&found, &jobs, states, grid, gamma);
        let edge = pre_edge(&absorption, grid, shift).ok();
        if edge.is_none() && name == "from exciton" {
            // the exciton of the paper without a pre-edge is a failure,
            // named; the other sets absorb where they absorb
            checks.push(Check::at_least(
                &format!(
                    "the {name} of the {system} cluster has a pre-edge below the main resonance"
                ),
                0.0,
                1.0,
            ));
        }
        absorptions.push((*system, name.clone(), absorption, edge));
    }
    // with the second site decoupled the exciton of the paper is the one
    // of the single ion, its pre-edge likewise
    let exciton_edge = absorptions
        .iter()
        .find(|(system, name, _, _)| *system == "decoupled" && name == "from exciton")
        .and_then(|(_, _, absorption, _)| pre_edge(absorption, &bare_raw, bare_offset).ok());
    checks.push(Check::at_most(
        "with the second site decoupled the exciton of the paper absorbs at the pre-edge of the single ion, 851.47 eV",
        exciton_edge.map_or(1.0, |at| (at - 851.47).abs()),
        0.03,
    ));

    // the absorption table
    let mut header: Vec<String> = [
        "energy",
        "isotropic_ground",
        "pi_ground",
        "isotropic_decoupled_ground",
    ]
    .iter()
    .map(|name| (*name).to_owned())
    .collect();
    for (system, name, _) in &sets {
        header.push(format!("pi_{system}_{}", name.replace(' ', "_")));
    }
    let strands = header.iter().map(String::as_str).collect::<Vec<_>>();
    let mut table = tables.open("cluster_xas", &strands)?;
    for k in 0..aligned.len() {
        let mut cells = vec![
            f(aligned[k]),
            f(xas[k]),
            f(pi_ground[k]),
            f(xas_decoupled[k]),
        ];
        for (_, _, absorption, _) in &absorptions {
            cells.push(f(absorption[k]));
        }
        table.row(&cells)?;
    }
    drop(table);

    // the cuts: every set at its own pre-edge and at the pre-edge of the
    // experiment, the ground level of the coupled cluster at the main
    // resonance too
    let ground_edge = pre_edge(&pi_ground, &raw, offset).ok();
    let mut plans: Vec<(&'static str, Vec<Cut>)> = Vec::new();
    let mut coupled = vec![
        Cut {
            ensemble: "ground".to_owned(),
            cut: "main resonance",
            at: L3,
            states: ground_states.clone(),
        },
        Cut {
            ensemble: "ground".to_owned(),
            cut: "pre-edge of the experiment",
            at: PRE_EDGE,
            states: ground_states.clone(),
        },
    ];
    if let Some(at) = ground_edge {
        coupled.push(Cut {
            ensemble: "ground".to_owned(),
            cut: "pre-edge of the ground level",
            at,
            states: ground_states.clone(),
        });
    }
    let mut decoupled: Vec<Cut> = Vec::new();
    for ((system, name, states), (_, _, _, edge)) in sets.iter().zip(&absorptions) {
        // the cuts of the set, by its system
        let plans_of = if *system == "coupled" {
            &mut coupled
        } else {
            &mut decoupled
        };
        if *system == "coupled" || name == "from ground" || name == "from exciton" {
            plans_of.push(Cut {
                ensemble: name.clone(),
                cut: "main resonance",
                at: L3,
                states: states.clone(),
            });
        }
        if let Some(at) = edge {
            plans_of.push(Cut {
                ensemble: name.clone(),
                cut: "own pre-edge",
                at: *at,
                states: states.clone(),
            });
        }
        plans_of.push(Cut {
            ensemble: name.clone(),
            cut: "pre-edge of the experiment",
            at: PRE_EDGE,
            states: states.clone(),
        });
    }
    plans.push(("coupled", coupled));
    plans.push(("decoupled", decoupled));

    let mut ledger = Ledger {
        curves: tables.open(
            "cluster_rixs",
            &["system", "cut", "ensemble", "incident", "loss", "intensity"],
        )?,
        lines: tables.open(
            "cluster_rixs_lines",
            &[
                "system",
                "cut",
                "ensemble",
                "loss",
                "intensity",
                "initial",
                "final",
                "P_8_10_8",
                "P_9_9_8",
                "P_8_9_9",
            ],
        )?,
        peaks: tables.open(
            "cluster_peaks",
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
        )?,
    };
    let mut results: Taken = Vec::new();
    {
        // the states of the coupled cluster end the scattering
        let character = |f: usize| -> &Character { &couple.character[f] };
        results.extend(take(
            &pair,
            &couple.split,
            &character,
            Cuts {
                system: "coupled",
                plans: &plans[0].1,
                offset,
            },
            &mut ledger,
        )?);
    }
    {
        // the product states of the decoupled cluster end it
        let character = |f: usize| -> &Character { &products.character[f] };
        results.extend(take(
            &bare,
            &products,
            &character,
            Cuts {
                system: "decoupled",
                plans: &plans[1].1,
                offset: bare_offset,
            },
            &mut ledger,
        )?);
    }

    // The library resolvent is independent of the short recurrence. Compare
    // both the ground state and one nondegenerate excited state.
    let loss = stepped(-2.0, 4.0, 0.005);
    let broadened = |lines: &[Line]| broaden(&loss, lines);
    let run = broadened(&pair.scattering(&ground_states, &[L3 - offset], &couple.split)?[0]);
    let reference =
        broadened(&pair.certified(&ground_states, L3 - offset, &couple.split, &certified)?);
    checks.push(Check::at_most(
        "the Lanczos lines of the ground level of the coupled cluster at L3 are the certified ones, at the peak",
        departure(&run, &reference) / peak(&reference, -2.0, 4.0).map_or(1.0, |(_, i)| i),
        1e-3,
    ));

    let excited = couple.states(&[lowest.start]);
    let incident = PRE_EDGE - offset;
    let excited_ref = broadened(&pair.certified(&excited, incident, &couple.split, &certified)?);
    let excited_cut = broadened(&pair.scattering(&excited, &[incident], &couple.split)?[0]);
    checks.push(Check::at_most(
        "the lowest transfer cut at the experimental pre-edge agrees with the certified resolvent",
        departure(&excited_cut, &excited_ref)
            / peak(&excited_ref, -2.0, 4.0)
                .ok_or("missing excited cut")?
                .1,
        1e-3,
    ));

    // Exercise the production path with two distinct energies in both
    // orders, against separately resolved, separately broadened pure cuts.
    let mut mixture = couple.states(&[0, lowest.start]);
    mixture[0].population = 0.7;
    mixture[1].population = 0.3;
    let forward = pair.scattering(&mixture, &[incident], &couple.split)?;
    let both = broadened(&forward[0]);
    let top = peak(&both, -2.0, 4.0).ok_or("missing mixed cut")?.1;
    let ground_cut = broadened(&pair.scattering(&ground_states, &[incident], &couple.split)?[0]);
    let linear = spectra::combine(&[&ground_cut, &excited_cut], &[0.7, 0.3]);
    checks.push(Check::at_most(
        "the nondegenerate cluster mixture equals independently broadened pure cuts",
        departure(&both, &linear) / top,
        1e-10,
    ));
    mixture.reverse();
    let reverse = broadened(&pair.scattering(&mixture, &[incident], &couple.split)?[0]);
    checks.push(Check::at_most(
        "reversing the nondegenerate cluster mixture leaves the entire cut unchanged",
        departure(&both, &reverse) / top,
        1e-10,
    ));

    // with the second site decoupled the exciton of the paper keeps its
    // energy-gain peak, the one of the single ion at -0.535 eV
    let gain = results
        .iter()
        .find(|(system, ensemble, cut, _)| {
            *system == "decoupled"
                && ensemble == "from exciton"
                && cut == "pre-edge of the experiment"
        })
        .and_then(|(_, _, _, found)| found.gain);
    checks.push(Check::at_most(
        "with the second site decoupled the exciton of the paper keeps the energy-gain peak of the single ion, at 851.8 eV",
        gain.map_or(1.0, |(x, _)| (x + 0.535).abs()),
        0.02,
    ));

    drop(ledger);
    eprintln!("cluster: baseline checks complete, starting mechanism tests");
    comparison::probe(
        tables,
        couple,
        (&pair, offset),
        &products,
        (&bare, bare_offset),
        checks,
    )?;
    // the steps of the Lanczos measures
    let mut table = tables.open("cluster_measure", &["quantity", "steps", "change"])?;
    for (name, steps, change) in &record {
        table.row(&[s(name), u(*steps), f(*change)])?;
    }
    Ok(())
}
