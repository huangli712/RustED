//
// Project : RustED (风荷)
// File    : tests/scale_phase2.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the acceptance of the second phase at a million states
//           against the references of ref_phase2.py
//

//! Every case is ignored: the six of the gates take seconds to minutes
//! and some GiB in a release build; the two at `1e7` states are written
//! but were not run. Run the cases one by one, each in a process of its
//! own and by its full name. Through `cargo test`:
//!
//! ```text
//! cargo test --release --test scale_phase2 -- \
//!     --ignored --exact --nocapture --test-threads 1 <case>
//! ```
//!
//! or on the binary of `cargo test --release --test scale_phase2
//! --no-run`, under `/usr/bin/time -v` for the peak memory:
//!
//! ```text
//! /usr/bin/time -v timeout 2h target/release/deps/scale_phase2-<hash> \
//!     --ignored --nocapture --exact <case>
//! ```
//!
//! Without `--ignored` the cases are listed and none runs; the two at
//! `1e7` states are not among the cases that must pass.
//!
//! The references come from `ref_phase2.py`, independent of RustED
//! (numpy and scipy), removed from the repository; its output is kept
//! in `benches/log.md`. Every case prints the quantities of its gates, its
//! seconds and its peak resident memory, which must stay under 8 GiB,
//! and asserts them. No gate is set on the seconds. The cases that take
//! minutes, `ltlm_heisenberg_l22`, `momentum2d_hubbard_square4x4`,
//! `conductivity_hubbard_l12`, `conductivity_hubbard_l12_pi` and the
//! two at `1e7` states, print a line on their progress every 30 s.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use std::f64::consts::PI;

use rusted::basis::Charge;
use rusted::basis::FactorId;
use rusted::basis::Sector;
use rusted::blocks::BlockBasis;
use rusted::iterative::EigensolverOpts;
use rusted::krylov::DynamicsZeroOpts;
use rusted::krylov::StartKind;
use rusted::models::Heisenberg;
use rusted::models::Hopping;
use rusted::models::Lattice;
use rusted::models::Model;
use rusted::ops::SpinComponent;
use rusted::spectra::TransportOpts;
use rusted::stochastic::LtlmOpts;
use rusted::stochastic::TpqOpts;
use rusted::symmetry::TimeReversal;
use rusted::symmetry::Translation;
use rusted::symmetry::Translation2D;

use rusted::diagonalization::diagonalize_lowest;
use rusted::models::bond_kinetic;
use rusted::models::heisenberg_model;
use rusted::models::hubbard_lattice;
use rusted::models::lattice_current;
use rusted::ops::spin_scattering;
use rusted::spectra::conductivity;
use rusted::spectra::dynamics_zero;
use rusted::stochastic::canonical_tpq;
use rusted::stochastic::ltlm;

/// The ground state of the `Sz = 0` sector of the ring of 22 spins
/// `1/2`, 705,432 states, and the three states the enumeration keeps
/// after it: `ref_phase2.py --case ltlm`.
const REF_L22_LOW: [f64; 4] = [
    -9.786880651766,
    -9.588107240606,
    -9.471090152201,
    -9.334834758319,
];

/// The energy of the low-temperature Lanczos correction on the same
/// sector at `beta = 10` and `20`, four low states kept and eight start
/// vectors of a Krylov space of 100, and its standard error over the
/// start vectors of the reference.
const REF_LTLM_ENERGY: [f64; 2] = [-9.740649523005, -9.782557755371];
const REF_LTLM_ENERGY_ERROR: [f64; 2] = [1.365e-3, 1.515e-5];

/// The entropy of the same correction, and its standard error.
const REF_LTLM_ENTROPY: [f64; 2] = [0.652010938993, 0.107062734003];
const REF_LTLM_ENTROPY_ERROR: [f64; 2] = [1.660e-2, 3.368e-4];

/// What the gates on the energy and on the entropy add to their three
/// standard errors of the reference and two of the estimate.
const ENERGY_FLOOR: f64 = 1e-4;
const ENTROPY_FLOOR: f64 = 1e-3;

/// The relative window of the energy of the canonical thermal pure
/// quantum states, of the size of their typicality error.
const TYPICALITY: f64 = 5e-3;

/// The lowest eigenvalue of the block of the momentum `(0, 0)` of the
/// `(4, 4)` sector of the Hubbard model on the `4 x 4` torus, and the
/// dimension of the block: `ref_phase2.py --case momentum2d`.
const REF_TORUS: f64 = -17.534897796641;
const DIM_TORUS: usize = 207_184;

/// The ground state of the `(6, 6)` sector of the Hubbard ring of 12
/// sites, `tests/scale.rs`: it lies in the block of the momentum `pi`,
/// not in the block of the momentum `0` the case of the conductivity
/// takes.
const REF_HUBBARD12: f64 = -6.920353562419;

/// The dimension of the block of the momentum `0` of the same sector,
/// `ref_orbits.txt`; the block of the momentum `pi` has the same one.
const DIM_RING12: usize = 71_188;

/// The kinetic energy of the bonds `<tau>` and the Drude weight `D_opt`
/// of the ground state of the ring, the lowest state of the block of the
/// momentum `pi`: `ref_phase2.py --case conductivity_pi`, the same from
/// 40 Krylov vectors on.
const REF_RING12_TAU: f64 = 11.672063630562;
const REF_RING12_DRUDE: f64 = -0.114030713;

/// The gates on `<tau>` and on `D_opt`, absolute.
const REFERENCE: f64 = 1e-8;

/// The window of an eigenvalue, the residual of every pair and the
/// convergence criterion `tolerance` of every search.
const WINDOW: f64 = 1e-8;
const TOL: f64 = 1e-10;

/// The largest number of recursion products of a search: a guard
/// against a run away, not a measure.
const STEPS: usize = 800;

/// The tolerance of `TimeReversal::check`.
const DEVIATION: f64 = 1e-10;

/// The residual of the sum rule of the conductivity, relative to it.
const SUM_RULE: f64 = 1e-6;

/// The inverse temperatures of the thermal cases.
const BETAS: [f64; 2] = [10.0, 20.0];

/// The seconds between two lines on the progress of a case.
const PROGRESS: u64 = 30;

/// The `VmHWM` or `VmRSS` of `/proc/self/status`, in bytes; `None` off
/// Linux.
fn memory(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kib = status.lines().find_map(|line| line.strip_prefix(field))?;
    kib.trim()
        .trim_end_matches(" kB")
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// The peak resident set of the process so far, in bytes.
fn peak() -> Option<u64> {
    memory("VmHWM:")
}

/// The resident set of the process, in bytes.
fn resident() -> Option<u64> {
    memory("VmRSS:")
}

/// The processor time of the process, user and system, in seconds:
/// `utime` and `stime` of `/proc/self/stat`, in clock ticks of a hundredth
/// of a second; `None` off Linux.
fn processor() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let user: u64 = fields.next()?.parse().ok()?;
    let system: u64 = fields.next()?.parse().ok()?;
    Some((user + system) as f64 / 100.0)
}

/// The end of a case: the seconds since `start` and the peak resident
/// memory printed, the peak under 8 GiB and known, the cases running on
/// Linux.
fn finished(case: &str, start: Instant) {
    let peak = peak().expect("VmHWM: the cases run on Linux");
    println!(
        "{case}: {:.3} s, peak {:.3} GiB",
        start.elapsed().as_secs_f64(),
        peak as f64 / (1u64 << 30) as f64
    );
    assert!(
        peak <= 8 << 30,
        "{case}: the peak resident memory is {peak} bytes"
    );
}

/// A line on the progress of a case every `PROGRESS` seconds until
/// `done` is set: the seconds since the case began, the processor time
/// of the process and its resident memory. The calls report nothing
/// themselves.
fn watch(case: &'static str, done: Arc<AtomicBool>) {
    let start = Instant::now();
    while !done.load(Ordering::Acquire) {
        thread::sleep(Duration::from_secs(PROGRESS));
        if done.load(Ordering::Acquire) {
            return;
        }
        println!(
            "{case}: {:.0} s in, processor {:.0} s, resident {:.2} GiB",
            start.elapsed().as_secs_f64(),
            processor().unwrap_or(0.0),
            resident().unwrap_or(0) as f64 / (1u64 << 30) as f64
        );
    }
}

/// A case under `watch`: prints that it begins and returns what stops
/// the lines.
fn watching(case: &'static str) -> Arc<AtomicBool> {
    println!("{case}: the work begins");
    let done = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&done);
    thread::spawn(move || watch(case, signal));
    done
}

/// The ring of `sites` spins `1/2`, `J = 1`, `delta = 1`, no field.
fn ring(sites: usize) -> Model {
    heisenberg_model(&Heisenberg {
        sites: vec![1; sites],
        bonds: (0..sites).map(|i| (i, (i + 1) % sites, 1.0, 1.0)).collect(),
        field: 0.0,
    })
    .expect("model")
}

/// The Hubbard model on the periodic `lattice`: the hopping `1`, `U = 4`
/// and `mu = 0` on every site, under the flux `flux`.
fn hubbard(lattice: &Lattice, flux: f64) -> Model {
    let hopping = Hopping { t: vec![1.0], flux };
    hubbard_lattice(lattice, &hopping, &vec![4.0; lattice.sites()], 0.0).expect("model")
}

/// The modes of a Hubbard lattice carried along by their sites: the
/// spin `s` of the site `k` goes to the spin `s` of the site `image[k]`.
fn moved(image: &[usize]) -> Vec<FactorId> {
    (0..image.len())
        .flat_map(|site| [2 * image[site], 2 * image[site] + 1])
        .map(FactorId::new)
        .collect()
}

/// The pairs `(up, down)` of the modes on the `sites` sites of a
/// Hubbard lattice.
fn pairs(sites: usize) -> Vec<(FactorId, FactorId)> {
    (0..sites)
        .map(|i| (FactorId::new(2 * i), FactorId::new(2 * i + 1)))
        .collect()
}

/// The `Sz = 0` sector of the ring of 22 spins `1/2`, 705,432 states, by
/// the low-temperature Lanczos correction at `beta = 10` and `20`, four
/// low states kept and eight Gaussian start vectors of a Krylov space of
/// 100, in a budget of 4 GiB: the four low states are the reference
/// within `1e-8`, their residuals at most `1e-10`; the energy lies
/// within three standard errors of the reference, two of the estimate
/// and `1e-4` of the reference, the entropy within as much and `1e-3`;
/// the peak resident memory stays under 8 GiB.
#[test]
#[ignore = "a minute in release: 705,432 states"]
fn ltlm_heisenberg_l22() {
    let case = "ltlm_heisenberg_l22";
    let start = Instant::now();
    let model = ring(22);
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 705_432);
    let block = BlockBasis::Fock(sector);
    let opts = LtlmOpts {
        max_states: 4,
        samples: 8,
        krylov: 100,
        budget: 4 << 30,
        ..LtlmOpts::default()
    };
    let done = watching(case);
    let found = ltlm(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &BETAS,
        &[],
        &opts,
    )
    .expect("ltlm");
    done.store(true, Ordering::Release);
    let low = found.low.as_ref().expect("the low states are enumerated");
    let one = &low.blocks[0];
    println!(
        "{case}: {} low states kept, capped {}, emin {:.12}, the omitted weight at most {:.3e}",
        one.evals.len(),
        low.capped,
        low.emin,
        low.bound
    );
    assert_eq!(one.evals.len(), REF_L22_LOW.len(), "{case}: the low states");
    for (k, &energy) in one.evals.iter().enumerate() {
        println!(
            "{case}: the low state {k}: E = {energy:.12}, residual {:.3e}",
            one.residuals[k]
        );
        assert!(
            (energy - REF_L22_LOW[k]).abs() <= WINDOW,
            "{case}: the low state {k} is {energy}, the reference {}",
            REF_L22_LOW[k]
        );
        assert!(
            one.residuals[k] <= TOL,
            "{case}: the residual of the low state {k} is {}",
            one.residuals[k]
        );
    }
    assert_eq!(found.results.len(), BETAS.len(), "{case}: the rows");
    for (n, beta) in BETAS.iter().enumerate() {
        let (energy, entropy) = (&found.results[n].energy, &found.results[n].entropy);
        let (window_e, window_s) = (
            3.0 * REF_LTLM_ENERGY_ERROR[n] + 2.0 * energy.error + ENERGY_FLOOR,
            3.0 * REF_LTLM_ENTROPY_ERROR[n] + 2.0 * entropy.error + ENTROPY_FLOOR,
        );
        println!(
            "{case}: beta = {beta}: energy {:.9} +- {:.3e}, the reference {:.9} +- {:.3e}, \
             the window {window_e:.3e}; entropy {:.9} +- {:.3e}, the reference {:.9} +- {:.3e}, \
             the window {window_s:.3e}; the share of the low states {:.6}",
            energy.mean,
            energy.error,
            REF_LTLM_ENERGY[n],
            REF_LTLM_ENERGY_ERROR[n],
            entropy.mean,
            entropy.error,
            REF_LTLM_ENTROPY[n],
            REF_LTLM_ENTROPY_ERROR[n],
            found.kept[n].mean
        );
        assert!(
            (energy.mean - REF_LTLM_ENERGY[n]).abs() <= window_e,
            "{case}: beta = {beta}: the energy is {}, the reference {}",
            energy.mean,
            REF_LTLM_ENERGY[n]
        );
        assert!(
            (entropy.mean - REF_LTLM_ENTROPY[n]).abs() <= window_s,
            "{case}: beta = {beta}: the entropy is {}, the reference {}",
            entropy.mean,
            REF_LTLM_ENTROPY[n]
        );
    }
    finished(case, start);
}

/// The same sector by the canonical thermal pure quantum states at
/// `beta = 10` and `20`, two Gaussian start vectors of a Krylov space of
/// 100, in a budget of 4 GiB: the energy lies within `5e-3 max(1, |E|)`
/// of the reference of `ltlm`, the size of the typicality error; the
/// peak resident memory stays under 8 GiB.
#[test]
#[ignore = "seconds in release: 705,432 states"]
fn tpq_heisenberg_l22() {
    let case = "tpq_heisenberg_l22";
    let start = Instant::now();
    let model = ring(22);
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 705_432);
    let block = BlockBasis::Fock(sector);
    let opts = TpqOpts {
        start: StartKind::Random,
        samples: 2,
        krylov: 100,
        budget: 4 << 30,
        ..TpqOpts::default()
    };
    let found = canonical_tpq(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &BETAS,
        &[],
        &opts,
    )
    .expect("canonical_tpq");
    assert_eq!(found.energy.len(), BETAS.len(), "{case}: the rows");
    for (n, beta) in BETAS.iter().enumerate() {
        let energy = &found.energy[n];
        let window = TYPICALITY * REF_LTLM_ENERGY[n].abs().max(1.0);
        println!(
            "{case}: beta = {beta}: energy {:.9} +- {:.3e}, the reference {:.9}, \
             the window {window:.3e}, the difference {:+.3e}; entropy {:.9} +- {:.3e}",
            energy.mean,
            energy.error,
            REF_LTLM_ENERGY[n],
            energy.mean - REF_LTLM_ENERGY[n],
            found.entropy[n].mean,
            found.entropy[n].error
        );
        assert!(
            (energy.mean - REF_LTLM_ENERGY[n]).abs() <= window,
            "{case}: beta = {beta}: the energy is {}, the reference {}",
            energy.mean,
            REF_LTLM_ENERGY[n]
        );
    }
    finished(case, start);
}

/// The `(4, 4)` sector of the Hubbard model on the `4 x 4` torus,
/// 3,312,400 states: the block of the momentum `(0, 0)` has the
/// dimension of the reference, 207,184 states, and its lowest eigenpair,
/// in a budget of 4 GiB, is the reference within `1e-8`, its residual at
/// most `1e-10`, in at most 800 recursion products; the peak resident
/// memory stays under 8 GiB.
#[test]
#[ignore = "minutes in release: 3,312,400 states"]
fn momentum2d_hubbard_square4x4() {
    let case = "momentum2d_hubbard_square4x4";
    let start = Instant::now();
    let lattice = Lattice::square(4, 4, [true; 2]).expect("lattice");
    let model = hubbard(&lattice, 0.0);
    let sector = Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
    assert_eq!(sector.len(), 3_312_400);
    let along = |axis: usize| moved(&lattice.shift(axis).expect("shift"));
    let translation =
        Translation2D::new(&model.space, &sector, &along(0), &along(1)).expect("translations");
    let projection = translation.projection(0, 0).expect("projection");
    println!(
        "{case}: the sector and the block of the momentum (0, 0), {} states, in {:.3} s",
        projection.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(
        projection.len(),
        DIM_TORUS,
        "{case}: the dimension of the block"
    );
    let block = BlockBasis::Projected(projection);
    let done = watching(case);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            tolerance: TOL,
            budget: 4 << 30,
            max_iter: 300,
            max_restarts: 100,
            ..EigensolverOpts::default()
        },
    )
    .expect("lowest");
    done.store(true, Ordering::Release);
    let one = &found.blocks[0];
    println!(
        "{case}: E0 = {:.12}, E0 - reference = {:+.3e}, residual {:.3e}, iterations {}",
        one.evals[0],
        one.evals[0] - REF_TORUS,
        one.residuals[0],
        one.iterations
    );
    assert!(
        (one.evals[0] - REF_TORUS).abs() <= WINDOW,
        "{case}: E0 is {}, the reference {REF_TORUS}",
        one.evals[0]
    );
    assert!(
        one.residuals[0] <= TOL,
        "{case}: the residual is {}",
        one.residuals[0]
    );
    assert!(
        one.iterations <= STEPS,
        "{case}: {} recursion products",
        one.iterations
    );
    finished(case, start);
}

/// The `(2, 2)` sector of the Hubbard model on the `4 x 3` torus under
/// the flux `0.5`, six flux quanta on the twelve plaquettes: 4,356
/// states, `T^2 = +1`, and the Hamiltonian invariant under the time
/// reversal, the deviation `T H T^-1 - H` at most `1e-10`; under the
/// flux `0.25` the symmetry is broken and the check refuses.
#[test]
#[ignore = "seconds in release: a dense check on 4,356 states"]
fn time_reversal_hubbard_square4x3() {
    let case = "time_reversal_hubbard_square4x3";
    let start = Instant::now();
    let lattice = Lattice::square(4, 3, [true; 2]).expect("lattice");
    let model = hubbard(&lattice, 0.5);
    let sector = Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
    assert_eq!(sector.len(), 4356);
    let reversal =
        TimeReversal::new(&model.space, &sector, &pairs(lattice.sites()), &[]).expect("reversal");
    assert!((reversal.squares_to() - 1.0).abs() <= 1e-12, "{case}: T^2");
    let deviation = reversal
        .check(&model.space, &model.hamiltonian, DEVIATION)
        .expect("the Hamiltonian is invariant under the time reversal");
    println!(
        "{case}: 4356 states, T^2 = +1, the deviation of T H T^-1 - H {deviation:.3e}, \
         at most {DEVIATION:.0e}"
    );
    assert!(
        deviation <= DEVIATION,
        "{case}: the deviation is {deviation}"
    );
    let broken = hubbard(&lattice, 0.25);
    let refusal = reversal
        .check(&model.space, &broken.hamiltonian, DEVIATION)
        .expect_err("the flux 0.25 breaks the time reversal");
    println!("{case}: under the flux 0.25 refused: {refusal}");
    finished(case, start);
}

/// The `(6, 6)` sector of the Hubbard ring of 12 sites, 853,776 states:
/// in the block of the momentum `0`, 71,188 states, the conductivity at
/// zero temperature on the grid `-6 .. 6` of the step `0.05`, its lines
/// from at most 100 Krylov vectors in a budget of 4 GiB: the residual of
/// the sum rule lies within `1e-6` of the sum rule, relatively. The
/// lowest state of the block is not the ground state of the ring, which
/// lies in the block of the momentum `pi`; the sum rule closes on the
/// lowest state of any block. The peak resident memory stays under
/// 8 GiB.
#[test]
#[ignore = "minutes in release: 853,776 states"]
fn conductivity_hubbard_l12() {
    let case = "conductivity_hubbard_l12";
    let start = Instant::now();
    let lattice = Lattice::chain(12, true).expect("lattice");
    let hopping = Hopping {
        t: vec![1.0],
        flux: 0.0,
    };
    let model = hubbard_lattice(&lattice, &hopping, &[4.0; 12], 0.0).expect("model");
    let sector = Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
    assert_eq!(sector.len(), 853_776);
    let shift = moved(&lattice.shift(0).expect("shift"));
    let translation = Translation::new(&model.space, &sector, &shift).expect("translation");
    let projection = translation.projection(0).expect("projection");
    assert_eq!(
        projection.len(),
        DIM_RING12,
        "{case}: the dimension of the block"
    );
    let block = BlockBasis::Projected(projection);
    let j = lattice_current(&lattice, &hopping, 0).expect("current");
    let tau = bond_kinetic(&lattice, &hopping, 0).expect("bond_kinetic");
    let omega: Vec<f64> = (-120..=120).map(|n| 0.05 * f64::from(n)).collect();
    let opts = TransportOpts {
        beta: None,
        krylov: 100,
        budget: 4 << 30,
        ..TransportOpts::default()
    };
    println!(
        "{case}: the sector and the block of the momentum 0 built in {:.3} s",
        start.elapsed().as_secs_f64()
    );
    let done = watching(case);
    let found = conductivity(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &j,
        &tau,
        lattice.volume(),
        &omega,
        &opts,
    )
    .expect("conductivity");
    done.store(true, Ordering::Release);
    let d_opt = found.drude.regular + found.drude.degenerate;
    println!(
        "{case}: <tau> = {:.9}, D_opt = {d_opt:.9}, of it degenerate {:.3e}; the sum rule \
         {:.9}, the residual {:.3e}; {} lines, {} of a weight above 1e-6; the integral of \
         sigma_reg on the grid by the trapezoidal rule {:.6}; sigma_reg(0) = {:.6}, \
         its largest {:.6} at omega = {}",
        found.kinetic,
        found.drude.degenerate,
        found.sum_rule,
        found.residual,
        found.lines.len(),
        found.lines.iter().filter(|line| line.1 > 1e-6).count(),
        (1..omega.len())
            .map(|n| {
                0.5 * (found.sigma_reg[n - 1] + found.sigma_reg[n]) * (omega[n] - omega[n - 1])
            })
            .sum::<f64>(),
        found.sigma_reg[120],
        found.sigma_reg.iter().cloned().fold(f64::MIN, f64::max),
        omega
            .iter()
            .zip(&found.sigma_reg)
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(f64::NAN, |(x, _)| *x)
    );
    println!(
        "{case}: the ground state of the whole ring is {REF_HUBBARD12}, in the block of the \
         momentum pi: the case closes the sum rule on the lowest state of the momentum 0"
    );
    assert!(
        found.residual.abs() <= SUM_RULE * found.sum_rule.abs(),
        "{case}: the residual of the sum rule is {}, the sum rule {}",
        found.residual,
        found.sum_rule
    );
    finished(case, start);
}

/// The same sector in the block of the momentum `pi`, 71,188 states: the
/// ground state of the ring lies there, found by a search of its own
/// within `1e-8` of `REF_HUBBARD12`. The conductivity at zero temperature
/// on the same grid, with `<tau>` and `D_opt` of the reference within
/// `1e-8` and the residual of the sum rule within `1e-6` of the sum rule,
/// relatively. The peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes in release: 853,776 states"]
fn conductivity_hubbard_l12_pi() {
    let case = "conductivity_hubbard_l12_pi";
    let start = Instant::now();
    let lattice = Lattice::chain(12, true).expect("lattice");
    let hopping = Hopping {
        t: vec![1.0],
        flux: 0.0,
    };
    let model = hubbard_lattice(&lattice, &hopping, &[4.0; 12], 0.0).expect("model");
    let sector = Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
    assert_eq!(sector.len(), 853_776);
    let shift = moved(&lattice.shift(0).expect("shift"));
    let translation = Translation::new(&model.space, &sector, &shift).expect("translation");
    // the sixth of the twelve momenta
    let projection = translation.projection(6).expect("projection");
    assert_eq!(
        projection.len(),
        DIM_RING12,
        "{case}: the dimension of the block"
    );
    let block = BlockBasis::Projected(projection);
    let done = watching(case);
    let lowest = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            tolerance: TOL,
            budget: 4 << 30,
            max_iter: 300,
            max_restarts: 100,
            ..EigensolverOpts::default()
        },
    )
    .expect("lowest");
    let one = &lowest.blocks[0];
    println!(
        "{case}: the lowest state of the block {:.12}, against the ground state of the ring \
         {REF_HUBBARD12}: {:+.3e}; residual {:.3e}, {} recursion products",
        one.evals[0],
        one.evals[0] - REF_HUBBARD12,
        one.residuals[0],
        one.iterations
    );
    assert!(
        (one.evals[0] - REF_HUBBARD12).abs() <= WINDOW,
        "{case}: the lowest state is {}, the ground state of the ring {REF_HUBBARD12}",
        one.evals[0]
    );
    assert!(
        one.residuals[0] <= TOL,
        "{case}: the residual is {}",
        one.residuals[0]
    );
    let j = lattice_current(&lattice, &hopping, 0).expect("current");
    let tau = bond_kinetic(&lattice, &hopping, 0).expect("bond_kinetic");
    let omega: Vec<f64> = (-120..=120).map(|n| 0.05 * f64::from(n)).collect();
    let opts = TransportOpts {
        beta: None,
        krylov: 100,
        budget: 4 << 30,
        ..TransportOpts::default()
    };
    let found = conductivity(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &j,
        &tau,
        lattice.volume(),
        &omega,
        &opts,
    )
    .expect("conductivity");
    done.store(true, Ordering::Release);
    let d_opt = found.drude.regular + found.drude.degenerate;
    println!(
        "{case}: <tau> = {:.9} against {REF_RING12_TAU}, D_opt = {d_opt:.9} against \
         {REF_RING12_DRUDE}, of it degenerate {:.3e}; the sum rule {:.9}, the residual {:.3e}; \
         {} lines, {} of a weight above 1e-6",
        found.kinetic,
        found.drude.degenerate,
        found.sum_rule,
        found.residual,
        found.lines.len(),
        found.lines.iter().filter(|line| line.1 > 1e-6).count()
    );
    assert!(
        (found.kinetic - REF_RING12_TAU).abs() <= REFERENCE,
        "{case}: <tau> is {}, the reference {REF_RING12_TAU}",
        found.kinetic
    );
    assert!(
        (d_opt - REF_RING12_DRUDE).abs() <= REFERENCE,
        "{case}: D_opt is {d_opt}, the reference {REF_RING12_DRUDE}"
    );
    assert!(
        found.residual.abs() <= SUM_RULE * found.sum_rule.abs(),
        "{case}: the residual of the sum rule is {}, the sum rule {}",
        found.residual,
        found.sum_rule
    );
    finished(case, start);
}

/// Written only, not run: the `Sz = 0` sector of the ring of 26 spins
/// `1/2`, 10,400,600 states, by the low-temperature Lanczos correction
/// at `beta = 20`, two low states kept and four Gaussian start vectors
/// of a Krylov space of 40, in a budget of 6 GiB. No reference: the
/// states kept and the estimates are printed, and must be finite. Run it
/// by hand when needed and record its seconds in `benches/log.md`.
#[test]
#[ignore = "tens of minutes in release: 10,400,600 states; written only, not run"]
fn ltlm_heisenberg_l26() {
    let case = "ltlm_heisenberg_l26";
    let start = Instant::now();
    let model = ring(26);
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 10_400_600);
    let block = BlockBasis::Fock(sector);
    let opts = LtlmOpts {
        max_states: 2,
        samples: 4,
        krylov: 40,
        budget: 6 << 30,
        ..LtlmOpts::default()
    };
    let betas = [20.0];
    let done = watching(case);
    let found = ltlm(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &betas,
        &[],
        &opts,
    )
    .expect("ltlm");
    done.store(true, Ordering::Release);
    let low = found.low.as_ref().expect("the low states are enumerated");
    let one = &low.blocks[0];
    println!(
        "{case}: {} low states kept, capped {}, the bound on the omitted weight {:.3e}",
        one.evals.len(),
        low.capped,
        low.bound
    );
    for (k, &energy) in one.evals.iter().enumerate() {
        println!(
            "{case}: the low state {k}: E = {energy:.12}, residual {:.3e}",
            one.residuals[k]
        );
    }
    let (energy, entropy) = (&found.results[0].energy, &found.results[0].entropy);
    println!(
        "{case}: beta = 20: energy {:.9} +- {:.3e}, entropy {:.9} +- {:.3e}, the share of \
         the low states {:.6}",
        energy.mean, energy.error, entropy.mean, entropy.error, found.kept[0].mean
    );
    for estimate in [energy, entropy] {
        assert!(
            estimate.mean.is_finite() && estimate.error.is_finite(),
            "{case}: an estimate is not finite"
        );
    }
    finished(case, start);
}

/// Written only, not run: the dynamical structure factor `S(pi, omega)`
/// of the ground state of the `Sz = 0` sector of the ring of 26 spins
/// `1/2`, 10,400,600 states, by the continued fraction in a Krylov space
/// of 40, in a budget of 6 GiB, the ground state searched in a budget of
/// 5 GiB as in `tests/scale.rs`. No reference on the spectrum: its
/// integral and its largest value are printed, and must be finite. Run
/// it by hand when needed and record its seconds in `benches/log.md`.
#[test]
#[ignore = "tens of minutes in release: 10,400,600 states; written only, not run"]
fn dynamics_heisenberg_l26() {
    let case = "dynamics_heisenberg_l26";
    let start = Instant::now();
    let model = ring(26);
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 10_400_600);
    let block = BlockBasis::Fock(sector);
    let sites: Vec<FactorId> = (0..26).map(FactorId::new).collect();
    let positions: Vec<f64> = (0..26).map(|site| site as f64).collect();
    let operator =
        spin_scattering(&model.space, &sites, &positions, PI, SpinComponent::Z).expect("operator");
    let omega: Vec<f64> = (-80..=80).map(|n| 0.05 * f64::from(n)).collect();
    let opts = DynamicsZeroOpts {
        krylov: 40,
        budget: 6 << 30,
        lanczos: EigensolverOpts {
            budget: 5 << 30,
            ..EigensolverOpts::default()
        },
        ..DynamicsZeroOpts::default()
    };
    let done = watching(case);
    let found = dynamics_zero(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &operator,
        None,
        &omega,
        &opts,
    )
    .expect("dynamics_zero");
    done.store(true, Ordering::Release);
    let spectrum: Vec<f64> = found.value[0].iter().map(|x| x.re).collect();
    println!(
        "{case}: the integral of S(pi, omega) {:.9} +- {:.3e}, its largest {:.6} at omega = {}",
        found.norm[0].mean,
        found.norm[0].error,
        spectrum.iter().cloned().fold(f64::MIN, f64::max),
        omega
            .iter()
            .zip(&spectrum)
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map_or(f64::NAN, |(x, _)| *x)
    );
    assert!(
        found.norm[0].mean.is_finite() && spectrum.iter().all(|x| x.is_finite()),
        "{case}: the spectrum is not finite"
    );
    finished(case, start);
}
