//
// Project : RustED (风荷)
// File    : examples/screening/cluster.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the static and the transient absorption and scattering of the
//           clusters, with and without a bosonic mode
//

//! The clusters of `model::presets` without a boson (`bare`), with the
//! screening mode of the metal site (`screen`) and with the core-hole
//! phonon (`corehole`), and the screening mode at the couplings `0.25`
//! and `0.75` for the absorption alone. Every variant gets the same
//! laser pulse, resonant with the strongest valence excitation of the
//! bare cluster: the absorption and the scattering of the ground state
//! and of the states at the delays after the pulse. The measures of a
//! state are the peak and the centroid of the absorption in the window
//! around the main line of the bare cluster, the weight left in the
//! ground manifold, the valence density of the metal site, its double
//! occupation, the phonon number, the dipole, and the weight of the
//! phonon sidebands of the scattering at the main line, with the excess
//! over the bare cluster, missing (`NaN`) when it is skipped. In the
//! tables a delay below zero is the ground state. `--verify` runs the
//! convergence study `verify` alone, and `--skip cluster/variant` leaves a
//! variant out.

use std::error::Error;

use rusted::correlation::StateTrajectory;
use rusted::spectroscopy::{SpectralCurve, TransientState};

use crate::model::{Cluster, Mode};
use crate::spectra::{Pulse, Solved};
use crate::tables::{Table, Tables};

use crate::model::{core_phonon, presets, screening};
use crate::spectra::{centroid, compare, cut, excite, grid, integral, peak, strongest, weight};
use crate::tables::{f, s, u};

use crate::Check;

/// The settings of the study of a cluster.
struct Setup {
    /// The grid of the absorption.
    omega: Vec<f64>,

    /// The grid of the losses of the scattering.
    loss: Vec<f64>,

    /// The line of the local doublon of the bare cluster, near `eps + U`
    /// of the probed site, where the scattering of a pumped state is
    /// taken and around which the absorption is measured.
    at: f64,

    /// The inverse temperature of the state before the pulse, the ground
    /// manifold.
    beta: f64,

    /// The half width of the core hole in the absorption.
    gamma: f64,

    /// The half width of the core hole in the scattering.
    gamma_h: f64,

    /// The Gaussian width of the final states of the scattering.
    sigma: f64,

    /// The laser pulse.
    pulse: Pulse,

    /// The time step of the evolution and its number, a state recorded
    /// every `stride` steps.
    dt: f64,
    nt: usize,
    stride: usize,

    /// The delays after the centre of the pulse.
    delays: [f64; 3],
}

/// What was measured on one state of a cluster: the ground state, of a
/// delay below zero, or the state at the `delay` after the pulse.
struct Snapshot {
    /// The delay after the centre of the pulse, below zero for the
    /// ground state.
    delay: f64,

    /// The absorption.
    xas: SpectralCurve,

    /// The scattering at the main line of the bare cluster.
    cut: SpectralCurve,

    /// The weight left in the ground manifold.
    ground: f64,

    /// The valence density of the metal site.
    density: f64,

    /// The double occupation of the metal site.
    double: f64,

    /// The phonon number.
    phonon: f64,

    /// The dipole of the pump.
    dipole: f64,
}

/// The clusters, their tables and their checks; the variants `skip`
/// names, `cluster/variant`, are left out and said so.
pub fn run(tables: &Tables, skip: &[String]) -> Result<Vec<Check>, Box<dyn Error>> {
    let mut checks = Vec::new();
    let mut xas = tables.open("xas", &["case", "variant", "delay", "omega", "intensity"])?;
    let mut rixs = tables.open(
        "rixs",
        &["case", "variant", "delay", "omega_in", "loss", "intensity"],
    )?;
    let mut peaks = tables.open(
        "peaks",
        &[
            "case", "variant", "delay", "peak", "height", "centroid", "ground", "density",
            "double", "phonon", "dipole",
        ],
    )?;
    let mut sidebands = tables.open(
        "sidebands",
        &[
            "case", "variant", "delay", "omega_in", "order", "area", "excess",
        ],
    )?;
    for cluster in presets() {
        study(
            &cluster,
            &mut xas,
            &mut rixs,
            &mut peaks,
            &mut sidebands,
            &mut checks,
            skip,
        )?;
    }
    Ok(checks)
}

/// The settings of the study of the `cluster`: the inverse temperature
/// `200`, the ground manifold, the half widths `0.2` of the core hole, the
/// Gaussian width `0.1` of the final states, the delays `6`, `8` and `10`,
/// a state recorded every unit of time up to `19`, and the pulse, resonant
/// with the strongest valence excitation of the `bare` cluster and of the
/// amplitude that gives it the probability `0.25` to the lowest order;
/// the time step is `dt`.
///
/// # Errors
/// Returns the errors of `Solved::absorption`.
fn setup(cluster: &Cluster, bare: &Solved, dt: f64) -> Result<Setup, Box<dyn Error>> {
    // the state before the pulse is the ground manifold, the state the
    // pump starts from: the inverse temperature 200 leaves it alone to
    // `1e-15` (`examine`), while 10 gave a few percent of weight to the
    // low-lying excitations of `d2p` and `ring4`
    let (beta, gamma, gamma_h, sigma) = (200.0, 0.2, 0.2, 0.1);
    let ground = bare.ground(1e-9);
    let (frequency, strength) = strongest(bare, ground[0]);
    let (t0, width) = (9.0, 1.5);
    let mut setup = Setup {
        omega: grid(-3.0, 9.0, 0.02),
        loss: grid(-1.0, 6.0, 0.05),
        at: f64::NAN,
        beta,
        gamma,
        gamma_h,
        sigma,
        pulse: Pulse::resonant(0.25, strength, frequency, width, t0),
        dt,
        nt: (19.0 / dt).round() as usize,
        stride: (1.0 / dt).round() as usize,
        delays: [6.0, 8.0, 10.0],
    };
    let thermal = bare.thermal(beta)?;
    let curve = bare.absorption(&thermal, &setup.omega, gamma)?;
    // the line of the local doublon, near `eps + U` of the probed site:
    // the strongest absorption above the lines of the core excitons
    let doublon = cluster.eps[0] + cluster.u[0];
    setup.at = peak(&curve, doublon - 1.5, doublon + 3.0)
        .ok_or("the bare cluster does not absorb at its local doublon")?
        .0;
    println!(
        "{}: the ground manifold {}-fold, the pumped transition at {frequency:.3} of the strength {strength:.3}, the field {:.3}, the local-doublon line at {:.3}",
        cluster.name,
        ground.len(),
        setup.pulse.e0,
        setup.at
    );
    Ok(setup)
}

/// Every component of the ground manifold evolved on its own under the
/// `pulse`.
///
/// # Errors
/// Returns the errors of `excite`.
fn evolve(
    solved: &Solved,
    setup: &Setup,
    pulse: &Pulse,
    ground: &[(usize, usize)],
) -> Result<Vec<StateTrajectory>, Box<dyn Error>> {
    let mut trajectories = Vec::new();
    for &(b, m) in ground {
        let psi = solved.eigenvector(b, m);
        trajectories.push(excite(
            solved,
            &solved.model.initial[b],
            &psi,
            pulse,
            setup.dt,
            setup.nt,
            setup.stride,
        )?);
    }
    Ok(trajectories)
}

/// The study of one cluster.
fn study(
    cluster: &Cluster,
    xas: &mut Table,
    rixs: &mut Table,
    peaks: &mut Table,
    sidebands: &mut Table,
    checks: &mut Vec<Check>,
    skip: &[String],
) -> Result<(), Box<dyn Error>> {
    // the phonon number: 12, the transient absorption of the dimer with
    // the screening mode within `6e-6` of the phonon number 20 (`verify`)
    let n_max = 12;
    let bare = Solved::new(cluster.bare().build()?)?;
    // the step of the evolution: of the second order, the transient
    // absorption within `2e-6` of the peak at the step halved (`verify`)
    let setup = setup(cluster, &bare, 0.003125)?;

    let variants: [(&str, Vec<Mode>); 3] = [
        ("bare", Vec::new()),
        ("screen", vec![screening(0.5, n_max)]),
        ("corehole", vec![core_phonon(0.5, n_max)]),
    ];
    let mut bare_areas: Vec<[f64; 3]> = Vec::new();
    for (variant, modes) in variants {
        let case = format!("{}/{}", cluster.name, variant);
        if skip.iter().any(|name| name == &case) {
            println!("{case}: SKIPPED on the command line");
            continue;
        }
        let solved = Solved::new(cluster.with_modes(String::from(variant), modes).build()?)?;
        let ground = solved.ground(1e-9);
        let trajectories = evolve(&solved, &setup, &setup.pulse, &ground)?;
        let states = snapshots(&solved, &setup, &trajectories, &ground)?;
        examine(
            &solved,
            &setup,
            &trajectories,
            &ground,
            checks,
            &format!("{}/{variant}", cluster.name),
        )?;

        // the scattering of the ground state around the main line
        let thermal = solved.thermal(setup.beta)?;
        let omega_in = grid(setup.at - 2.0, setup.at + 2.0, 0.1);
        let map = solved.scattering(
            &thermal,
            &omega_in,
            &setup.loss,
            setup.gamma_h,
            setup.sigma,
            false,
        )?;
        for (i, &w) in omega_in.iter().enumerate() {
            for (j, &ell) in setup.loss.iter().enumerate() {
                rixs.row(&[
                    s(&cluster.name),
                    s(variant),
                    f(-1.0),
                    f(w),
                    f(ell),
                    f(map.intensity[i][j]),
                ])?;
            }
        }

        let (lo, hi) = (setup.at - 1.0, setup.at + 1.5);
        for (k, state) in states.iter().enumerate() {
            let (position, height) = peak(&state.xas, lo, hi).unwrap_or((f64::NAN, f64::NAN));
            let centre = centroid(&state.xas, lo, hi).unwrap_or(f64::NAN);
            peaks.row(&[
                s(&cluster.name),
                s(variant),
                f(state.delay),
                f(position),
                f(height),
                f(centre),
                f(state.ground),
                f(state.density),
                f(state.double),
                f(state.phonon),
                f(state.dipole),
            ])?;
            for (j, &w) in setup.omega.iter().enumerate() {
                xas.row(&[
                    s(&cluster.name),
                    s(variant),
                    f(state.delay),
                    f(w),
                    f(state.xas.intensity[j]),
                ])?;
            }
            // the phonon sidebands of the mode of frequency 1
            let areas = [1.0, 2.0, 3.0].map(|m| integral(&state.cut, m - 0.2, m + 0.2));
            for (m, &area) in areas.iter().enumerate() {
                let excess = bare_areas.get(k).map_or(f64::NAN, |bare| area - bare[m]);
                sidebands.row(&[
                    s(&cluster.name),
                    s(variant),
                    f(state.delay),
                    f(setup.at),
                    u(m + 1),
                    f(area),
                    f(excess),
                ])?;
            }
            if variant == "bare" {
                bare_areas.push(areas);
            }
        }
    }

    // the screening mode at two other couplings, the absorption alone
    for g in [0.25, 0.75] {
        let variant = format!("screen{g}");
        let solved = Solved::new(
            cluster
                .with_modes(variant.clone(), vec![screening(g, n_max)])
                .build()?,
        )?;
        let thermal = solved.thermal(setup.beta)?;
        let curve = solved.absorption(&thermal, &setup.omega, setup.gamma)?;
        let (lo, hi) = (setup.at - 1.0, setup.at + 1.5);
        let (position, height) = peak(&curve, lo, hi).unwrap_or((f64::NAN, f64::NAN));
        let centre = centroid(&curve, lo, hi).unwrap_or(f64::NAN);
        peaks.row(&[
            s(&cluster.name),
            s(&variant),
            f(-1.0),
            f(position),
            f(height),
            f(centre),
            f(f64::NAN),
            f(f64::NAN),
            f(f64::NAN),
            f(f64::NAN),
            f(f64::NAN),
        ])?;
        for (j, &w) in setup.omega.iter().enumerate() {
            xas.row(&[
                s(&cluster.name),
                s(&variant),
                f(-1.0),
                f(w),
                f(curve.intensity[j]),
            ])?;
        }
    }
    Ok(())
}

/// The recorded step of the `delay` after the centre of the pulse.
///
/// # Panics
/// Panics if the delay does not fall on a recorded step, as happens for
/// a time step that does not divide the recording interval: the label of
/// a delay must be the time of its state.
fn step(setup: &Setup, delay: f64) -> usize {
    let exact = (setup.pulse.t0 + delay) / (setup.dt * setup.stride as f64);
    let k = exact.round() as usize;
    assert!(
        (exact - k as f64).abs() < 1e-9,
        "the delay {delay} is not a recorded step ({exact})"
    );
    k
}

/// The state of the pumped ground manifold at the recorded step `k`:
/// every component evolved on its own and mixed with equal weights.
fn pumped(
    solved: &Solved,
    trajectories: &[StateTrajectory],
    ground: &[(usize, usize)],
    k: usize,
) -> Result<TransientState, Box<dyn Error>> {
    let states = trajectories
        .iter()
        .zip(ground)
        .map(|(trajectory, &(b, _))| (1.0 / ground.len() as f64, b, trajectory.states[k].clone()))
        .collect();
    Ok(solved.transient(states)?)
}

/// The states of a cluster: the ground state, then the states at the
/// delays after the pulse.
fn snapshots(
    solved: &Solved,
    setup: &Setup,
    trajectories: &[StateTrajectory],
    ground: &[(usize, usize)],
) -> Result<Vec<Snapshot>, Box<dyn Error>> {
    let (gamma, gamma_h, sigma) = (setup.gamma, setup.gamma_h, setup.sigma);
    let at = std::slice::from_ref(&setup.at);
    let thermal = solved.thermal(setup.beta)?;
    let map = solved.scattering(&thermal, at, &setup.loss, gamma_h, sigma, false)?;
    let mut states = vec![Snapshot {
        delay: -1.0,
        xas: solved.absorption(&thermal, &setup.omega, gamma)?,
        cut: cut(&map, 0),
        ground: f64::NAN,
        density: f64::NAN,
        double: f64::NAN,
        phonon: f64::NAN,
        dipole: f64::NAN,
    }];
    for &delay in &setup.delays {
        let k = step(setup, delay);
        let rho = pumped(solved, trajectories, ground, k)?;
        let map = solved.scattering_transient(&rho, at, &setup.loss, gamma_h, sigma, false)?;
        let mean = |o: usize| {
            trajectories
                .iter()
                .map(|t| t.expectations[o][k].re)
                .sum::<f64>()
                / trajectories.len() as f64
        };
        states.push(Snapshot {
            delay,
            xas: solved.absorption_transient(&rho, &setup.omega, gamma)?,
            cut: cut(&map, 0),
            ground: weight(&rho, ground),
            density: mean(1),
            double: mean(2),
            phonon: mean(3),
            dipole: mean(0),
        });
    }
    Ok(states)
}

/// The checks of one variant: the transient spectra of the recorded
/// start against the thermal spectra of the ground manifold, the norm of
/// the evolution, the pulse leaving the ground manifold, and the
/// evolution without a field staying in it.
fn examine(
    solved: &Solved,
    setup: &Setup,
    trajectories: &[StateTrajectory],
    ground: &[(usize, usize)],
    checks: &mut Vec<Check>,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let (gamma, gamma_h, sigma) = (setup.gamma, setup.gamma_h, setup.sigma);
    let at = std::slice::from_ref(&setup.at);
    // the recorded start is the ground manifold: its spectra equal those
    // of the thermal state at a vanishing temperature
    let start = pumped(solved, trajectories, ground, 0)?;
    let thermal = solved.thermal(200.0)?;
    let reference = solved.absorption(&thermal, &setup.omega, gamma)?;
    let found = solved.absorption_transient(&start, &setup.omega, gamma)?;
    let (gap, top) = compare(&found.intensity, &reference.intensity);
    checks.push(Check::new(
        format!("{label}: the absorption of the ground manifold, transient against thermal"),
        gap / top,
        1e-9,
    ));
    let reference = solved.scattering(&thermal, at, &setup.loss, gamma_h, sigma, false)?;
    let found = solved.scattering_transient(&start, at, &setup.loss, gamma_h, sigma, false)?;
    let (gap, top) = compare(&cut(&found, 0).intensity, &cut(&reference, 0).intensity);
    checks.push(Check::new(
        format!("{label}: the scattering of the ground manifold, transient against thermal"),
        gap / top,
        1e-9,
    ));
    let norm = trajectories
        .iter()
        .map(|t| t.norm_error)
        .fold(0.0, f64::max);
    checks.push(Check::new(
        format!("{label}: the norm of the pumped states"),
        norm,
        1e-9,
    ));
    let last = setup.delays[setup.delays.len() - 1];
    let rho = pumped(solved, trajectories, ground, step(setup, last))?;
    checks.push(Check::new(
        format!("{label}: the weight left in the ground manifold at the delay {last}"),
        weight(&rho, ground),
        0.9,
    ));
    let silent = Pulse {
        e0: 0.0,
        ..setup.pulse
    };
    let mut pumped_out: f64 = 0.0;
    for &(b, m) in ground {
        let psi = solved.eigenvector(b, m);
        let trajectory = excite(
            solved,
            &solved.model.initial[b],
            &psi,
            &silent,
            setup.dt,
            setup.nt,
            setup.stride,
        )?;
        let rho = pumped(
            solved,
            std::slice::from_ref(&trajectory),
            &[(b, m)],
            step(setup, last),
        )?;
        pumped_out = pumped_out.max(1.0 - weight(&rho, ground));
    }
    checks.push(Check::new(
        format!("{label}: the weight pumped out of the ground manifold by no field"),
        pumped_out,
        1e-10,
    ));
    Ok(())
}

/// The convergence run of `--verify`: the Hubbard-Holstein dimer with the
/// screening mode, pumped by the default step `0.003125` with the
/// phonon number `12`, then with the phonon number `16`, then by the
/// step `0.0015625`; the transient absorption at the delays of the
/// default against the two refined runs, in `verify.tsv`. The limits
/// bound what a ladder of steps `0.1` to `0.003125` and of phonon
/// numbers `8` to `20` measured on the dimer: the error of the step is
/// of the second order, `8.4e-4` of the peak at the step `0.05` and a
/// quarter of it at every halving, and the phonon number `12` leaves
/// `6e-6`, the number `8` `1.5e-4`.
pub fn verify(tables: &Tables) -> Result<Vec<Check>, Box<dyn Error>> {
    // the dimer: the smallest cluster with a pumped transition of a
    // metal site
    let cluster = &presets()[1];
    let runs: [(f64, usize); 3] = [(0.003125, 12), (0.003125, 16), (0.0015625, 12)];
    let bare = Solved::new(cluster.bare().build()?)?;
    let mut table = tables.open(
        "verify",
        &["dt", "n_max", "delay", "peak", "centroid", "ground", "gap"],
    )?;
    let mut spectra: Vec<Vec<SpectralCurve>> = Vec::new();
    let mut measures: Vec<Vec<(f64, f64, f64)>> = Vec::new();
    let mut delays = [0.0; 3];
    for &(dt, n_max) in &runs {
        let setup = setup(cluster, &bare, dt)?;
        delays = setup.delays;
        let solved = Solved::new(
            cluster
                .with_modes(String::from("screen"), vec![screening(0.5, n_max)])
                .build()?,
        )?;
        let ground = solved.ground(1e-9);
        let trajectories = evolve(&solved, &setup, &setup.pulse, &ground)?;
        let states = snapshots(&solved, &setup, &trajectories, &ground)?;
        let (lo, hi) = (setup.at - 1.0, setup.at + 1.5);
        measures.push(
            states
                .iter()
                .skip(1)
                .map(|state| {
                    (
                        peak(&state.xas, lo, hi).map_or(f64::NAN, |p| p.0),
                        centroid(&state.xas, lo, hi).unwrap_or(f64::NAN),
                        state.ground,
                    )
                })
                .collect(),
        );
        spectra.push(states.into_iter().skip(1).map(|state| state.xas).collect());
    }
    let mut checks = Vec::new();
    for (k, &delay) in delays.iter().enumerate() {
        let (position, centre, ground) = measures[0][k];
        table.row(&[
            f(runs[0].0),
            u(runs[0].1),
            f(delay),
            f(position),
            f(centre),
            f(ground),
            f(0.0),
        ])?;
    }
    for (run, &(dt, n_max)) in runs.iter().enumerate().skip(1) {
        for (k, &delay) in delays.iter().enumerate() {
            let (gap, top) = compare(&spectra[run][k].intensity, &spectra[0][k].intensity);
            let gap = gap / top;
            let (position, centre, ground) = measures[run][k];
            table.row(&[
                f(dt),
                u(n_max),
                f(delay),
                f(position),
                f(centre),
                f(ground),
                f(gap),
            ])?;
            // the limit of the gap: the bound of the error of the default,
            // `2e-6` of the step and `6e-6` of the phonon number, widened
            // for the measure against a refined run
            let limit = if n_max == runs[0].1 { 1e-5 } else { 1e-4 };
            checks.push(Check::new(
                format!(
                    "verify: the dimer with the screening mode, the transient absorption at the delay {delay} of the step {dt} and the phonon number {n_max} against the default"
                ),
                gap,
                limit,
            ));
        }
    }
    Ok(checks)
}
