//! Independent charge-sector reference, projected axial current and
//! state-resolved tests of the energy-gain mechanisms, without fitting.

use super::{Light, Step};
use crate::checks::Check;
use crate::cluster::Cluster;
use crate::cluster_levels::{Character, Levels, Products, Solved};
use crate::model::Parameters;
use crate::pair_spectra::{Final, Measure, Operator, State};
use crate::tables::{Table, Tables};
use rusted::error::Error;

use super::STEPS;
use crate::checks::{HALF_WIDTHS, L3, PRE_EDGE};
use crate::cluster::SHELLS;

use super::{broaden, incidence, probabilities, together};
use crate::adapted::classes;
use crate::cluster::{self, second_modes, valence_modes};
use crate::cluster_levels::{counts, positions, product, slice, spectator};
use crate::spectra::stepped;
use crate::tables::{f, s, u};

const PUMP: f64 = 4.66;
const THERMAL_LIMIT: f64 = 0.30;
const HALF_BAND: f64 = 0.05;

/// The zero-bridge Hamiltonian conserves n_2. Diagonalize both factors
/// in each sector, subtracting the constant of each frozen spectator.
/// The d8 spectator used for local spectra omits all four other sectors.
pub(super) fn charge_sectors(
    tables: &Tables,
    first: &Cluster,
    second: &Cluster,
    loose: &Cluster,
    p: &Parameters,
    checks: &mut Vec<Check>,
) -> Step {
    let space = &loose.space;
    let groups = [0..10, 10..20, 20..30];
    let mut rows = Vec::new();
    let mut dimension = 0;
    let h = Operator::new(&loose.h_initial, space, &loose.neutral, &loose.neutral)?;
    let mut worst = 0.0_f64;
    let occupancy = counts(space, &loose.neutral);
    for n in 6..=10 {
        let fixed = spectator(&loose.neutral, space, &second_modes(), n)?;
        let a = slice(&loose.neutral, space, &second_modes(), fixed)?;
        let b = slice(&loose.neutral, space, &valence_modes()[..20], fixed)?;
        let other = Solved::solve(&second.h_initial, space, &b, &groups)?;
        let part = loose
            .neutral
            .position(fixed)
            .ok_or("missing frozen spectator")?;
        let [nd, nl, _] = occupancy[part];
        let constant = (nd + n) as f64 * p.e_d() + nl as f64 * p.e_l();
        let mut lowest = f64::INFINITY;
        let mut transfer = f64::INFINITY;
        let parts = if a.len() > 1000 {
            Vec::from(classes(space, &a, &SHELLS)?)
        } else {
            vec![a]
        };
        let mut size = 0;
        for sector in parts {
            size += sector.len() * b.len();
            let ion = Solved::solve(&first.h_initial, space, &sector, &groups)?;
            let reference = other.energies[0] - constant;
            let energy = ion.energies[0] + reference;
            lowest = lowest.min(energy);
            if let Some(level) = ion.groups().iter().find(|g| ion.transfer(g) >= 0.5) {
                transfer = transfer.min(ion.energies[level.start] + reference);
            }
            // Check against the original 27,405-state Hamiltonian, not
            // merely against the sum of the two slice eigenvalues.
            let positions = positions(&loose.neutral, space, &sector, &b)?;
            let (v, _) = product(&ion, 0, &other, 0, &positions, loose.neutral.len());
            let residual = h
                .apply(&v)?
                .iter()
                .zip(v)
                .map(|(&y, x)| (y - x.scale(energy)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            worst = worst.max(residual);
        }
        dimension += size;
        rows.push((n, size, lowest, transfer));
    }
    let zero = rows.iter().map(|r| r.2).fold(f64::INFINITY, f64::min);
    let mut table = tables.open(
        "cluster_zero",
        &["n_second", "states", "minimum", "first CT"],
    )?;
    for (n, size, lowest, transfer) in rows {
        table.row(&[
            u(n),
            u(size),
            f(lowest - zero),
            f(if transfer.is_finite() {
                transfer - zero
            } else {
                f64::NAN
            }),
        ])?;
    }
    checks.push(Check::at_most(
        "all five charge sectors at zero bridge span the neutral space",
        dimension.abs_diff(loose.neutral.len()) as f64,
        0.0,
    ));
    checks.push(Check::at_most(
        "the lowest product per charge and block solves the full zero-bridge problem",
        worst,
        1e-8,
    ));
    Ok(())
}

/// Peierls phase on the only intersite link, in units of bond length,
/// electron charge and hbar. J = i [H, N_2] up to a common sign.
/// This is a projected axial current, not the full optical dipole of NiO.
pub(super) fn optical(
    tables: &Tables,
    cluster: &Cluster,
    levels: &Levels,
    checks: &mut Vec<Check>,
) -> Step {
    let finals = &levels.split;
    if levels.groups[0].len() != 1 {
        return Err("the current test requires a nondegenerate ground level".into());
    }
    let h = Operator::new(
        &cluster.h_initial,
        &cluster.space,
        &finals.sector,
        &finals.sector,
    )?;
    let mut table = tables.open(
        "cluster_optical",
        &["level", "energy", "transfer", "current squared", "fraction"],
    )?;
    let mut pump = tables.open(
        "cluster_pump",
        &[
            "initial",
            "start energy",
            "level",
            "energy",
            "gap",
            "transfer",
            "current squared",
            "norm squared",
        ],
    )?;
    let occupancy = counts(&cluster.space, &finals.sector);
    let mut error = 0.0_f64;
    let mut forbidden = 0.0_f64;
    let mut closure = 0.0_f64;
    let ground = finals.energies[0];
    for (i, &initial) in finals
        .energies
        .iter()
        .enumerate()
        .take_while(|&(_, e)| *e - ground < THERMAL_LIMIT)
    {
        let n_g: Vec<_> = occupancy
            .iter()
            .zip(finals.state(i, 1.0).vector)
            .map(|(n, x)| x.scale(n[2] as f64 - 8.0))
            .collect();
        let current: Vec<_> = h
            .apply(&n_g)?
            .into_iter()
            .zip(&n_g)
            .map(|(y, &x)| y - x.scale(initial))
            .collect();
        let norm: f64 = current.iter().map(|v| v.abs_sqr()).sum();
        if !norm.is_finite() || norm <= 0.0 {
            return Err("invalid norm of the axial current".into());
        }
        let weights = finals.amplitudes(&current);
        let number = finals.amplitudes(&n_g);
        let mut total = 0.0;
        let mut outside = 0.0;
        for (j, group) in levels.groups.iter().enumerate() {
            let mut sum = 0.0;
            for m in group.clone() {
                let w = weights[m].abs_sqr();
                sum += w;
                if finals.origin[m].0 != finals.origin[i].0 {
                    outside += w;
                }
                error =
                    error.max((weights[m] - number[m].scale(finals.energies[m] - initial)).abs());
            }
            total += sum;
            let energy = finals.energies[group.start];
            if i == 0 {
                table.row(&[
                    u(j),
                    f(energy - ground),
                    f(levels.transfer(group)),
                    f(sum),
                    f(sum / norm),
                ])?;
            }
            if (energy - initial - PUMP).abs() <= 0.25 {
                pump.row(&[
                    u(i),
                    f(initial - ground),
                    u(j),
                    f(energy - ground),
                    f(energy - initial),
                    f(levels.transfer(group)),
                    f(sum),
                    f(norm),
                ])?;
            }
        }
        closure = closure.max((total / norm - 1.0).abs());
        forbidden = forbidden.max(outside / norm);
    }
    checks.push(Check::at_most(
        "the axial current exhausts its squared norm for every thermal initial state",
        closure,
        1e-9,
    ));
    checks.push(Check::at_most(
        "the axial current preserves each thermal initial state's rotation class",
        forbidden,
        1e-10,
    ));
    checks.push(Check::at_most(
        "the current matrix elements equal the gaps times the charge matrix elements",
        error,
        1e-8,
    ));
    Ok(())
}

/// One pure-state response, with both incoming energies evaluated on
/// the same basis. The absolute cross sections are not peak-normalized.
struct Response {
    xas: Vec<f64>,
    cuts: Vec<Vec<super::Line>>,
    change: f64,
}

fn response<F: Final>(
    light: &Light,
    state: &State,
    finals: &F,
    offset: f64,
) -> Result<Response, Error> {
    let rhs = light.absorb.apply(&state.vector)?;
    let grid: Vec<_> = stepped(845.0, 860.0, 0.01)
        .iter()
        .map(|&x| x - offset + state.energy)
        .collect();
    let mut steps = STEPS;
    loop {
        let basis = if steps == STEPS {
            Measure::short(&light.hamiltonian, &rhs, steps)?
        } else {
            Measure::kept(&light.hamiltonian, &rhs, steps)?
        };
        let xas = basis.absorbed(&grid, HALF_WIDTHS[0], basis.steps());
        let half = basis.absorbed(&grid, HALF_WIDTHS[0], (basis.steps() / 2).max(1));
        let change = if basis.invariant() {
            0.0
        } else {
            let delta: f64 = xas.iter().zip(half).map(|(x, y)| (x - y).powi(2)).sum();
            (delta / xas.iter().map(|x| x * x).sum::<f64>()).sqrt()
        };
        if change > super::SETTLED && steps == STEPS {
            steps *= 2;
            continue;
        }
        let cuts = light.lines(
            state,
            &[PRE_EDGE - offset, L3 - offset],
            finals,
            &basis,
            &rhs,
        )?;
        return Ok(Response { xas, cuts, change });
    }
}

struct Output {
    xas: Table,
    rixs: Table,
    lines: Table,
    initial: Table,
}

impl Output {
    /// Each tagged state is a separate conditional spectrum. Keep the
    /// degenerate partners together in the subsequent analysis.
    fn record<F: Final + Sync>(
        &mut self,
        site: &str,
        beam: (&Light, f64),
        finals: &F,
        character: &[Character],
        states: &[(usize, State)],
        checks: &mut Vec<Check>,
    ) -> Step {
        eprintln!("cluster: {site}, {} conditional spectra", states.len());
        let energy = stepped(845.0, 860.0, 0.01);
        let loss = stepped(-2.0, 4.0, 0.005);
        let mut worst = 0.0_f64;
        // Bound the memory taken by complete sets of transition amplitudes.
        for batch in states.chunks(6) {
            let results = together(batch.len(), |k| {
                response(beam.0, &batch[k].1, finals, beam.1)
            })?;
            for ((level, state), result) in batch.iter().zip(results) {
                let m = state.index;
                let c = &character[m];
                let [a, b, ionic] = probabilities(c);
                if !result.change.is_finite() || result.xas.iter().any(|x| !x.is_finite()) {
                    return Err("non-finite absorption of a candidate".into());
                }
                worst = worst.max(result.change);
                self.initial.row(&[
                    s(site),
                    u(m),
                    u(*level),
                    f(state.energy - finals.energies()[0]),
                    f(ionic),
                    f(a),
                    f(b),
                    f(result.change),
                ])?;
                for (&x, y) in energy.iter().zip(result.xas) {
                    self.xas.row(&[s(site), u(m), f(x), f(y)])?;
                }
                for (incident, lines) in [PRE_EDGE, L3].into_iter().zip(result.cuts) {
                    let cut = broaden(&loss, &lines);
                    for (&x, y) in loss.iter().zip(cut.intensity) {
                        self.rixs.row(&[s(site), u(m), f(incident), f(x), f(y)])?;
                    }
                    for line in lines.iter().filter(|l| (-2.5..=2.0).contains(&l.loss)) {
                        let [a, b, ionic] = probabilities(&character[line.end]);
                        self.lines.row(&[
                            s(site),
                            u(line.initial),
                            u(line.end),
                            f(incident),
                            f(line.loss),
                            f(line.weight),
                            f(ionic),
                            f(a),
                            f(b),
                        ])?;
                    }
                }
            }
        }
        checks.push(Check::at_most(
            &format!("{site}: all conditional absorption curves are settled"),
            worst,
            super::SETTLED,
        ));
        Ok(())
    }
}

/// Probe both sites at the same incident energies, with the common
/// energy zero fixed by Ni1. Do not add the two intensities as if the
/// sites were equivalent or assign an unknown scattering phase.
pub(super) fn probe(
    tables: &Tables,
    levels: &Levels,
    first: (&Light, f64),
    products: &Products<'_>,
    bare: (&Light, f64),
    checks: &mut Vec<Check>,
) -> Step {
    let neighbour = cluster::neighbour(&Parameters::merzoni(), incidence())?;
    if neighbour.neutral.states() != levels.split.sector.states() {
        return Err("inconsistent neutral basis at the two probes".into());
    }
    let second = Light::new(&neighbour)?;
    let mut output = Output {
        initial: tables.open(
            "cluster_probe_initial",
            &[
                "site", "initial", "level", "energy", "ionic", "CT1", "CT2", "change",
            ],
        )?,
        xas: tables.open(
            "cluster_probe_xas",
            &["site", "initial", "energy", "intensity"],
        )?,
        rixs: tables.open(
            "cluster_probe_rixs",
            &["site", "initial", "incident", "loss", "intensity"],
        )?,
        lines: tables.open(
            "cluster_probe_lines",
            &[
                "site",
                "initial",
                "final",
                "incident",
                "loss",
                "intensity",
                "ionic",
                "CT1",
                "CT2",
            ],
        )?,
    };
    let finals = &levels.split;
    let mut selected = Vec::new();
    for (j, group) in levels.groups.iter().enumerate() {
        let e = finals.energies[group.start] - finals.energies[0];
        // Include the complete low-energy manifold for a thermal reference.
        // Retain all pump-accessible rotation classes from that manifold,
        // including whole degenerate final levels and the dark CT controls.
        let accessible = finals
            .energies
            .iter()
            .enumerate()
            .take_while(|&(_, ei)| *ei - finals.energies[0] < THERMAL_LIMIT)
            .any(|(i, &ei)| {
                (finals.energies[group.start] - ei - PUMP).abs() <= HALF_BAND
                    && group
                        .clone()
                        .any(|m| finals.origin[m].0 == finals.origin[i].0)
            });
        if e <= 1.15 || (levels.transfer(group) >= 0.5 && e <= PUMP + HALF_BAND) || accessible {
            selected.extend(group.clone().map(|m| (j, finals.state(m, 1.0))));
        }
    }
    let ground = &selected[0].1;
    for (name, light, slot) in [("Ni1", first.0, 0), ("Ni2", &second, 2)] {
        let total = light
            .isotropic
            .iter()
            .map(|op| op.weight(ground))
            .sum::<Result<f64, _>>()?;
        let holes = 10.0 - levels.character[0].electrons[slot];
        checks.push(Check::at_most(
            &format!("{name} isotropic absorption obeys the local dipole sum rule"),
            (total - 0.4 * holes).abs(),
            1e-9,
        ));
        output.record(
            name,
            (light, first.1),
            finals,
            &levels.character,
            &selected,
            checks,
        )?;
    }
    // A single fixed spectator is sufficient for Ni1 in the product limit.
    let mut single = Vec::new();
    for (j, group) in products.groups().iter().enumerate() {
        let e = products.energies[group.start] - products.energies[0];
        if j == 0 || (1.0..=1.12).contains(&e) || (6.82..=6.84).contains(&e) {
            single.extend(
                group
                    .clone()
                    .filter(|&m| products.origin[m].1 == 0)
                    .map(|m| (j, products.state(m, 1.0))),
            );
        }
    }
    output.record("ion", bare, products, &products.character, &single, checks)?;
    Ok(())
}
