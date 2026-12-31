//
// Project : RustED (风荷)
// File    : tests/scale.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the acceptance at 1e7 states against the references kept
//           in tests/fixtures/scale
//

//! Every case is ignored: it takes minutes and some GiB in a release
//! build. Build the binary, then run the cases one by one, each in a
//! process of its own, under `/usr/bin/time -v` for the peak memory:
//!
//! ```text
//! cargo test --release --test scale --no-run
//! /usr/bin/time -v timeout 2h target/release/deps/scale-<hash> --ignored --nocapture --exact <case>
//! ```
//!
//! `cargo test` prints the path of the binary, and `--exact` makes the
//! command run the one case it names. Without `--ignored` the cases are
//! listed and none runs.
//!
//! The references come from the scripts `ref_scale_*.py`, independent
//! of RustED (numpy and scipy), removed from the repository; their
//! outputs are kept in `tests/fixtures/scale/`, described in
//! `tests/fixtures/README.md`.
//! Every case prints the quantities of its gates, its `iterations`, its
//! seconds and its peak resident memory, which must stay under 8 GiB,
//! and asserts them. `iterations` counts the recursion products of the
//! search; the residual checks and the recombinations of a thick restart
//! take products of their own, not counted. Five cases, `hubbard_l14_momentum`,
//! `heisenberg_l26_parity`, `hubbard_l14_parity`, `heisenberg_l26_thermal` and
//! `hubbard_l14_lowest`, print a line on their progress every 30 s while
//! they search.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use fir::complex::Complex;
use fir::parallel::Shard;
use rusted::blocks::BlockBasis;
use rusted::blocks::Parity;
use rusted::diagonalization::PartialBlock;
use rusted::hilbert::Charge;
use rusted::hilbert::FactorId;
use rusted::hilbert::Sector;
use rusted::hilbert::Space;
use rusted::krylov::EigensolverOpts;
use rusted::models::Heisenberg;
use rusted::models::Model;
use rusted::operators::Elem;
use rusted::operators::Expr;
use rusted::operators::Term;
use rusted::sampling::StartKind;
use rusted::symmetry::SymmetryMethod;
use rusted::symmetry::SymmetrySpec;
use rusted::symmetry::Translation;
use rusted::symmetry::Z2;
use rusted::thermal::FtlmOpts;
use rusted::thermal::ThermodynamicEstimate;

use rusted::budget::DENSE_BUDGET;

use rusted::diagonalization::diagonalize_lowest;
use rusted::diagonalization::diagonalize_thermal;
use rusted::models::heisenberg_cluster;
use rusted::models::hubbard_cluster;
use rusted::symmetry::build_blocks;
use rusted::symmetry::spin_inversion;
use rusted::thermal::ftlm;
use rusted::thermal::ftlm_merge;
use rusted::thermal::ftlm_part;

/// The ground state of the `Sz = 0` sector of the ring of 26 spins
/// `1/2`, `ref_e0.txt`: through the orbits at the momentum `pi`.
const REF_HEISENBERG: f64 = -11.553638852185;

/// The ground state of the `(7, 7)` sector of the Hubbard ring of 14
/// sites, `ref_hubbard14.txt`: in the momentum block `0`.
const REF_HUBBARD14: f64 = -8.088349103862;

/// The ground state of the `(6, 6)` sector of the Hubbard ring of 12
/// sites, `ref_e0.txt`.
const REF_HUBBARD12: f64 = -6.920353562419;

/// The window of every reference.
const WINDOW: f64 = 1e-8;

/// The residual of every pair, and the convergence criterion `tolerance` of
/// every search.
const TOL: f64 = 1e-10;

/// The largest number of recursion products of a search that runs on
/// its own: seven times what the independent scripts met, a guard
/// against a run away, not a measure.
const STEPS: usize = 800;

/// The largest number of recursion products of the two states of the
/// thermal enumeration, the verification searches counted: the
/// independent scripts met 110 and 110 for the searches alone.
const THERMAL_STEPS: usize = 1200;

/// The seconds between two lines on the progress of a search.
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

/// A line on the progress of a search every `PROGRESS` seconds until
/// `done` is set: the seconds since `start`, the processor time of the
/// process, which tells the building of the operator from its products,
/// and its resident memory. The searches report nothing themselves.
fn watch(case: &'static str, start: Instant, done: Arc<AtomicBool>) {
    while !done.load(Ordering::Acquire) {
        thread::sleep(Duration::from_secs(PROGRESS));
        if done.load(Ordering::Acquire) {
            return;
        }
        println!(
            "{case}: {:.0} s in the search, processor {:.0} s, resident {:.2} GiB",
            start.elapsed().as_secs_f64(),
            processor().unwrap_or(0.0),
            resident().unwrap_or(0) as f64 / (1u64 << 30) as f64
        );
    }
}

/// The search of a case under `watch`: prints that the search begins
/// and returns what stops the lines.
fn watching(case: &'static str) -> Arc<AtomicBool> {
    println!("{case}: the search begins");
    let done = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&done);
    thread::spawn(move || watch(case, Instant::now(), signal));
    done
}

/// The gates of a lowest state: the eigenvalue within `1e-8` of the
/// reference, the residual at most `1e-10`, at most 800 recursion
/// products, the peak resident memory under 8 GiB; all printed.
fn lowest_gate(case: &str, block: &PartialBlock, reference: f64, start: Instant) {
    let (e0, residual) = (block.evals[0], block.residuals[0]);
    let gap = e0 - reference;
    println!(
        "{case}: E0 = {e0:.12}, E0 - reference = {gap:+.3e}, residual {residual:.3e}, \
         iterations {} (at most {STEPS})",
        block.iterations
    );
    assert!(
        (e0 - reference).abs() <= WINDOW,
        "{case}: E0 is {e0}, the reference {reference}"
    );
    assert!(residual <= TOL, "{case}: the residual is {residual}");
    assert!(
        block.iterations <= STEPS,
        "{case}: {} recursion products",
        block.iterations
    );
    finished(case, start);
}

/// The options of every search: the residual at most `1e-10` and the
/// dense budget of 2 GiB, under which the largest cases keep a basis of
/// fifteen to eighteen vectors and thick-restart; the sampled estimates
/// take it too, where the vector budget of the crate would hold their
/// bases.
fn options() -> EigensolverOpts {
    EigensolverOpts {
        tolerance: TOL,
        budget: DENSE_BUDGET,
        ..EigensolverOpts::default()
    }
}

/// The ring of 26 spins `1/2`, `J = 1`, `delta = 1`, no field.
fn heisenberg_ring() -> Model {
    heisenberg_cluster(&Heisenberg {
        s2: vec![1; 26],
        bonds: (0..26).map(|i| (i, (i + 1) % 26, 1.0, 1.0)).collect(),
        field: 0.0,
    })
    .expect("model")
}

/// The Hubbard ring of `sites` sites, `t = 1`, `U = 4`, `mu = 0`.
fn hubbard_ring(sites: usize) -> Model {
    let eps = vec![0.0; sites];
    let hopping: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, 1.0)).collect();
    let u = vec![4.0; sites];
    hubbard_cluster(sites, &eps, &hopping, &u, 0.0).expect("model")
}

/// The translation by one site of the modes of a Hubbard ring: the mode
/// `2 i + sigma` maps to `2 (i + 1 mod sites) + sigma`.
fn by_one_site(sites: usize) -> Vec<FactorId> {
    (0..2 * sites)
        .map(|k| FactorId::new(2 * ((k / 2 + 1) % sites) + k % 2))
        .collect()
}

/// The pairs `(up, down)` of the sites of a Hubbard ring.
fn pairs(sites: usize) -> Vec<(FactorId, FactorId)> {
    (0..sites)
        .map(|i| (FactorId::new(2 * i), FactorId::new(2 * i + 1)))
        .collect()
}

/// The factors of the rotation by `pi` about the `x` axis on a ring of
/// spins `1/2`: per site `-i (S^+ + S^-)`, that is `e^{-i pi S_x}`, so
/// that the product is `e^{-i pi sum_i S_x}` and the singlet lies in its
/// `Even` eigenspace.
fn spin_rotation(sites: usize) -> Vec<Expr> {
    (0..sites)
        .map(|site| {
            let id = FactorId::new(site);
            let flip = Complex::new(0.0, -1.0);
            Expr::from_terms(vec![
                Term::new(flip, vec![Elem::Splus(id)]),
                Term::new(flip, vec![Elem::Sminus(id)]),
            ])
        })
        .collect()
}

/// Every standard error of the `found` estimate is finite and not
/// negative, the means finite.
fn errors_sane(case: &str, found: &ThermodynamicEstimate) {
    let mut estimates = vec![&found.partition, &found.energy, &found.entropy, &found.heat];
    estimates.extend(found.free.iter());
    estimates.extend(&found.observables);
    for estimate in estimates {
        assert!(
            estimate.error.is_finite() && estimate.error >= 0.0,
            "{case}: the standard error {}",
            estimate.error
        );
        assert!(
            estimate.mean.is_finite(),
            "{case}: the mean {}",
            estimate.mean
        );
    }
}

/// The `Sz = 0` sector of the ring of 26 spins `1/2` has 10,400,600
/// states; its lowest eigenpair, in a budget of 5 GiB, is the reference
/// within `1e-8`, its residual at most `1e-10`, in at most 800 recursion
/// products (the independent script met 105 with 4 thick restarts); the
/// peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: 10,400,600 states"]
fn heisenberg_l26_lowest() {
    let case = "heisenberg_l26_lowest";
    let start = Instant::now();
    let model = heisenberg_ring();
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    println!(
        "{case}: the sector, {} states, built in {:.3} s",
        sector.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(sector.len(), 10_400_600);
    let block = BlockBasis::Fock(sector);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            n_eigen: 1,
            max_basis: 300,
            budget: 5 << 30,
            max_restarts: 100,
            ..options()
        },
    )
    .expect("lowest");
    lowest_gate(case, &found.blocks[0], REF_HEISENBERG, start);
}

/// The thermal enumeration of the same sector at `beta = 40`: the
/// lowest eigenvalue within `1e-8` of the reference, two states kept
/// with their residuals at most `1e-10`, the enumeration capped, at most
/// 1200 recursion products over the two states with their verification
/// searches (the independent script met 110 and 110 without them); the
/// peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: 10,400,600 states, two states"]
fn heisenberg_l26_thermal() {
    let case = "heisenberg_l26_thermal";
    let start = Instant::now();
    let model = heisenberg_ring();
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 10_400_600);
    let block = BlockBasis::Fock(sector);
    let done = watching(case);
    let found = diagonalize_thermal(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        40.0,
        1e-8,
        2,
        &EigensolverOpts {
            n_eigen: 1,
            max_basis: 300,
            budget: 4 << 30,
            ..options()
        },
    )
    .expect("thermal");
    done.store(true, Ordering::Release);
    let kept = &found.blocks[0];
    println!(
        "{case}: emin = {:.12}, emin - reference = {:+.3e}, {} states kept, the highest {:.12}, \
         residuals {:?}, iterations {} (at most {THERMAL_STEPS}), capped {}",
        found.emin,
        found.emin - REF_HEISENBERG,
        kept.evals.len(),
        found.last,
        kept.residuals,
        kept.iterations,
        found.capped
    );
    assert!(
        (found.emin - REF_HEISENBERG).abs() <= WINDOW,
        "{case}: emin is {}, the reference {REF_HEISENBERG}",
        found.emin
    );
    assert_eq!(kept.evals.len(), 2, "{case}: the states kept");
    assert!(
        kept.residuals.iter().all(|r| *r <= TOL),
        "{case}: the residuals {:?}",
        kept.residuals
    );
    assert!(found.capped, "{case}: the enumeration is not capped");
    assert!(
        kept.iterations <= THERMAL_STEPS,
        "{case}: {} recursion products",
        kept.iterations
    );
    finished(case, start);
}

/// The finite-temperature Lanczos method on the same sector: 4 random
/// start vectors of a Krylov space of 50, in two shards merged, at
/// `beta = 0`, `5` and `20`. The lowest Ritz value, that of a Krylov
/// space of 50 on the whole sector and not a converged eigenvalue, is
/// at most `1e-6` above the reference and not below it beyond `1e-8`
/// (the gate the user set on 2026-12-08 in place of the window of the
/// other cases); the entropy at `beta = 0` is `ln 10400600` within
/// `1e-9`; the energy at `beta = 0` is `-0.26` within `0.01`; the mean
/// energy lies between the reference and `0.7` above it at `beta = 5`
/// and `0.25` above it at `beta = 20` (the independent script, with
/// other start vectors, met `0.36` and `0.03` above); every standard
/// error is finite and not negative; the peak resident memory stays
/// under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: 10,400,600 states, four start vectors"]
fn heisenberg_l26_ftlm() {
    let case = "heisenberg_l26_ftlm";
    let start = Instant::now();
    let model = heisenberg_ring();
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 10_400_600);
    let block = BlockBasis::Fock(sector);
    let betas = [0.0, 5.0, 20.0];
    let opts = FtlmOpts {
        samples: 4,
        krylov: 50,
        budget: DENSE_BUDGET,
        ..FtlmOpts::default()
    };
    let mut parts = Vec::new();
    for index in 0..2 {
        let mark = Instant::now();
        parts.push(
            ftlm_part(
                &model.hamiltonian,
                &model.space,
                std::slice::from_ref(&block),
                &betas,
                &[],
                &opts,
                Shard::new(index, 2),
            )
            .expect("part"),
        );
        println!(
            "{case}: the shard {index} in {:.3} s",
            mark.elapsed().as_secs_f64()
        );
    }
    let found = ftlm_merge(&parts).expect("merge");
    assert_eq!(found.len(), betas.len());
    let (zero, five, twenty) = (&found[0], &found[1], &found[2]);
    println!(
        "{case}: emin = {:.12}, emin - reference = {:+.3e}; entropy(0) - ln D = {:+.3e}; \
         energy(0) = {:.6}; energy(5) = {:.6} +- {:.6}; energy(20) = {:.6} +- {:.6}",
        zero.emin,
        zero.emin - REF_HEISENBERG,
        zero.entropy.mean - 10_400_600_f64.ln(),
        zero.energy.mean,
        five.energy.mean,
        five.energy.error,
        twenty.energy.mean,
        twenty.energy.error
    );
    // `emin` is the lowest Ritz value of a Krylov space of 50 on the
    // whole sector, `4e-7` above the ground state here, where 50 steps
    // on the orbits of the momentum `pi` reach `3e-13`: a Ritz value of
    // that space, not a converged eigenvalue, and the same with the
    // bases kept as with the free recurrence.
    for found in &found {
        let excess = found.emin - REF_HEISENBERG;
        assert!(
            (-WINDOW..=1e-6).contains(&excess),
            "{case}: emin is {excess:+.3e} above the reference {REF_HEISENBERG}"
        );
    }
    assert!(
        (zero.entropy.mean - 10_400_600_f64.ln()).abs() <= 1e-9,
        "{case}: the entropy at beta 0 is {}",
        zero.entropy.mean
    );
    assert!(
        (zero.energy.mean + 0.26).abs() <= 0.01,
        "{case}: the energy at beta 0 is {}",
        zero.energy.mean
    );
    assert!(
        (REF_HEISENBERG..=REF_HEISENBERG + 0.7).contains(&five.energy.mean),
        "{case}: the energy at beta 5 is {}",
        five.energy.mean
    );
    assert!(
        (REF_HEISENBERG..=REF_HEISENBERG + 0.25).contains(&twenty.energy.mean),
        "{case}: the energy at beta 20 is {}",
        twenty.energy.mean
    );
    for found in &found {
        errors_sane(case, found);
    }
    finished(case, start);
}

/// The parity block of the rotation by `pi` about the `x` axis on the
/// same sector: the symmetry has no fixed point, so the even block has
/// 5,200,300 states; its lowest eigenpair in the dense budget of 2 GiB
/// (a basis of 18 vectors, thick restarts) is the reference within `1e-8`,
/// its residual at most `1e-10`, in at most 800 recursion products (110
/// with 7 thick restarts); the peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: the 5,200,300 states of the even block"]
fn heisenberg_l26_parity() {
    let case = "heisenberg_l26_parity";
    let start = Instant::now();
    let model = heisenberg_ring();
    let sector = Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector");
    assert_eq!(sector.len(), 10_400_600);
    let mark = Instant::now();
    let symmetry = Z2::new(&model.space, &sector, &spin_rotation(26)).expect("symmetry");
    let fixed = symmetry.fixed_points();
    let projection = symmetry.projection(Parity::Even).expect("projection");
    println!(
        "{case}: the symmetry and its even projection in {:.3} s, {fixed} fixed points, \
         {} states",
        mark.elapsed().as_secs_f64(),
        projection.len()
    );
    assert_eq!(fixed, 0);
    assert_eq!(projection.len(), 5_200_300);
    let block = BlockBasis::Projected(projection);
    let done = watching(case);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &options(),
    )
    .expect("lowest");
    done.store(true, Ordering::Release);
    lowest_gate(case, &found.blocks[0], REF_HEISENBERG, start);
}

/// The `(7, 7)` sector of the Hubbard ring of 14 sites has 11,778,624
/// states; its lowest eigenpair, in a budget of 5 GiB, is the reference
/// within `1e-8`, its residual at most `1e-10`, in at most 800 recursion
/// products (the independent script met 145 with 8 thick restarts); the
/// peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: 11,778,624 states"]
fn hubbard_l14_lowest() {
    let case = "hubbard_l14_lowest";
    let start = Instant::now();
    let model = hubbard_ring(14);
    let sector = Sector::new(&model.space, &[Charge::NUp(7), Charge::NDown(7)]).expect("sector");
    println!(
        "{case}: the sector, {} states, built in {:.3} s",
        sector.len(),
        start.elapsed().as_secs_f64()
    );
    assert_eq!(sector.len(), 11_778_624);
    let block = BlockBasis::Fock(sector);
    let done = watching(case);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            n_eigen: 1,
            max_basis: 300,
            budget: 5 << 30,
            max_restarts: 100,
            ..options()
        },
    )
    .expect("lowest");
    done.store(true, Ordering::Release);
    lowest_gate(case, &found.blocks[0], REF_HUBBARD14, start);
}

/// The momentum block `0` of the same sector, held as the orbits the
/// momentum keeps, 841,332 states: the ground state lies there; its
/// lowest eigenpair is the reference within `1e-8`, its residual at most
/// `1e-10`, in at most 800 recursion products; the peak resident memory
/// stays under 8 GiB.
#[test]
#[ignore = "a minute in release: the 841,332 states of the momentum block 0"]
fn hubbard_l14_momentum() {
    let case = "hubbard_l14_momentum";
    let start = Instant::now();
    let model = hubbard_ring(14);
    let sector = Sector::new(&model.space, &[Charge::NUp(7), Charge::NDown(7)]).expect("sector");
    assert_eq!(sector.len(), 11_778_624);
    let mark = Instant::now();
    let translation =
        Translation::new(&model.space, &sector, &by_one_site(14)).expect("translation");
    let projection = translation.projection(0).expect("projection");
    println!(
        "{case}: the translation and its block in {:.3} s",
        mark.elapsed().as_secs_f64()
    );
    assert_eq!(projection.len(), 841_332);
    let block = BlockBasis::Projected(projection);
    let done = watching(case);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &options(),
    )
    .expect("lowest");
    done.store(true, Ordering::Release);
    lowest_gate(case, &found.blocks[0], REF_HUBBARD14, start);
}

/// The parity blocks of the spin inversion on the same sector: 3432
/// fixed points, the states with every site empty or doubly occupied,
/// so the even block has 5,891,028 states; its lowest eigenpair in the
/// dense budget of 2 GiB (a basis of 15 vectors, thick restarts) is the
/// reference within `1e-8`, its residual at most `1e-10`, in at most 800
/// recursion products (150 with 13 thick restarts); the peak resident
/// memory stays under 8 GiB.
#[test]
#[ignore = "minutes and some GiB in release: the 5,891,028 states of the even block"]
fn hubbard_l14_parity() {
    let case = "hubbard_l14_parity";
    let start = Instant::now();
    let model = hubbard_ring(14);
    let sector = Sector::new(&model.space, &[Charge::NUp(7), Charge::NDown(7)]).expect("sector");
    assert_eq!(sector.len(), 11_778_624);
    let mark = Instant::now();
    let symmetry = Z2::new(&model.space, &sector, &spin_inversion(&pairs(14))).expect("symmetry");
    let fixed = symmetry.fixed_points();
    let projection = symmetry.projection(Parity::Even).expect("projection");
    println!(
        "{case}: the symmetry and its even projection in {:.3} s, {fixed} fixed points, \
         {} states",
        mark.elapsed().as_secs_f64(),
        projection.len()
    );
    assert_eq!(fixed, 3432);
    assert_eq!(projection.len(), 5_891_028);
    let block = BlockBasis::Projected(projection);
    let done = watching(case);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &options(),
    )
    .expect("lowest");
    done.store(true, Ordering::Release);
    lowest_gate(case, &found.blocks[0], REF_HUBBARD14, start);
}

/// The `(6, 6)` sector of the Hubbard ring of 12 sites, 853,776 states:
/// its lowest eigenpair in the dense budget is the reference within
/// `1e-8`, its residual at most `1e-10`; the peak resident memory stays
/// under 8 GiB.
#[test]
#[ignore = "seconds in release: 853,776 states"]
fn hubbard_l12_ring_lowest() {
    let case = "hubbard_l12_ring_lowest";
    let start = Instant::now();
    let model = hubbard_ring(12);
    let sector = Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
    assert_eq!(sector.len(), 853_776);
    let block = BlockBasis::Fock(sector);
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &options(),
    )
    .expect("lowest");
    lowest_gate(case, &found.blocks[0], REF_HUBBARD12, start);
}

/// The momentum block dimensions of the `(6, 6)` sector of the ring of
/// 12 sites, `ref_orbits.txt`, from the momentum `0` to `11`.
const MOMENTA_12: [usize; 12] = [
    71188, 71112, 71178, 71120, 71178, 71112, 71188, 71112, 71178, 71120, 71178, 71112,
];

/// The twelve momentum blocks of the same sector, where the signs of the
/// translation of the fermions are tried: the dimension of every block
/// is the one of `ref_orbits.txt`, every lowest pair has its residual at
/// most `1e-10` and at most 800 recursion products, and the smallest of
/// the twelve eigenvalues is the reference within `1e-8`; the peak
/// resident memory stays under 8 GiB.
#[test]
#[ignore = "a minute in release: the twelve momentum blocks of 853,776 states"]
fn hubbard_l12_ring_momentum() {
    let case = "hubbard_l12_ring_momentum";
    let start = Instant::now();
    let model = hubbard_ring(12);
    let sector = Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
    assert_eq!(sector.len(), 853_776);
    let translation =
        Translation::new(&model.space, &sector, &by_one_site(12)).expect("translation");
    let mut lowest = f64::INFINITY;
    for (m, &dimension) in MOMENTA_12.iter().enumerate() {
        let projection = translation.projection(m).expect("projection");
        assert_eq!(projection.len(), dimension, "the momentum {m}");
        let block = BlockBasis::Projected(projection);
        let found = diagonalize_lowest(
            &model.hamiltonian,
            &model.space,
            std::slice::from_ref(&block),
            &options(),
        )
        .expect("lowest");
        let one = &found.blocks[0];
        println!(
            "{case}: the momentum {m}, {dimension} states: E0 = {:.12}, residual {:.3e}, \
             iterations {}",
            one.evals[0], one.residuals[0], one.iterations
        );
        assert!(one.residuals[0] <= TOL, "{case}, the momentum {m}");
        assert!(one.iterations <= STEPS, "{case}, the momentum {m}");
        lowest = lowest.min(one.evals[0]);
    }
    println!("{case}: the smallest of the twelve eigenvalues {lowest:.12}");
    assert!(
        (lowest - REF_HUBBARD12).abs() <= WINDOW,
        "{case}: {lowest} against the reference {REF_HUBBARD12}"
    );
    finished(case, start);
}

/// The same sector by the thermal enumeration at `beta = 30`, two states
/// allowed: the lowest eigenvalue within `1e-8` of the reference; and by
/// the finite-temperature Lanczos method at `beta = 0`, 2 random start
/// vectors of a Krylov space of 40: the entropy `ln 853776` within
/// `1e-9`; the peak resident memory stays under 8 GiB.
#[test]
#[ignore = "seconds in release: 853,776 states"]
fn hubbard_l12_ring_thermal_ftlm() {
    let case = "hubbard_l12_ring_thermal_ftlm";
    let start = Instant::now();
    let model = hubbard_ring(12);
    let sector = Sector::new(&model.space, &[Charge::NUp(6), Charge::NDown(6)]).expect("sector");
    assert_eq!(sector.len(), 853_776);
    let block = BlockBasis::Fock(sector);
    let thermal = diagonalize_thermal(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        30.0,
        1e-8,
        2,
        &options(),
    )
    .expect("thermal");
    let found = ftlm(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &[0.0],
        &[],
        &FtlmOpts {
            samples: 2,
            krylov: 40,
            budget: DENSE_BUDGET,
            ..FtlmOpts::default()
        },
    )
    .expect("ftlm");
    println!(
        "{case}: emin = {:.12}, emin - reference = {:+.3e}; entropy(0) - ln D = {:+.3e}",
        thermal.emin,
        thermal.emin - REF_HUBBARD12,
        found[0].entropy.mean - 853_776_f64.ln()
    );
    assert!(
        (thermal.emin - REF_HUBBARD12).abs() <= WINDOW,
        "{case}: emin is {}, the reference {REF_HUBBARD12}",
        thermal.emin
    );
    assert!(
        (found[0].entropy.mean - 853_776_f64.ln()).abs() <= 1e-9,
        "{case}: the entropy at beta 0 is {}",
        found[0].entropy.mean
    );
    finished(case, start);
}

/// The difference of `x` and `y` relative to `y`, within `1e-9`; beyond
/// that `x` and `y` within `1e-11` of `scale`, for an error bar. The
/// samples of the two paths agree as their products do, within `1e-13`
/// of a Krylov component, at most `1e-11` of a sample of `100`
/// components; an error bar, a difference of the samples about their
/// mean, moves by the rounding of the samples. So the scale of an error
/// bar is that of the moments its samples are made of, not of the
/// quantity itself. Measured on the first block of the ring of 8 sites,
/// where the energies agree to `3e-16`: the error bar of the energy,
/// `5e-4` about `-6.67`, differs by `2e-12` and that of the heat, a
/// difference of the first two moments, by `2e-9`; both are samples
/// rounding at `5e-13`. A mean takes the scale `0.0`.
fn relative(case: &str, what: &str, x: f64, y: f64, scale: f64) -> f64 {
    let difference = (x - y).abs() / y.abs().max(f64::MIN_POSITIVE);
    assert!(
        (x - y).abs() <= 1e-9 * y.abs() + 1e-11 * scale,
        "{case}: {what} is {x}, on the dense projection {y}"
    );
    difference
}

/// One block of the 8-site Hubbard ring through the two paths: held as
/// the data of its projection (`held`) and held as its dense transform
/// (`dense`), the same start vectors in both. `diagonalize_lowest` with
/// two pairs, `diagonalize_thermal` at `beta = 5` with three states
/// allowed and `ftlm` with four random start vectors of a Krylov space
/// of 100 agree within `1e-9`, relatively, the error bars beyond that
/// within the rounding of their samples (`relative`); every residual is
/// at most `1e-10`. The largest relative difference met is returned in
/// `worst`.
fn projected(
    case: &str,
    h: &Expr,
    space: &Space,
    held: BlockBasis,
    dense: BlockBasis,
    worst: &mut f64,
) {
    assert_eq!(held.len(), dense.len());
    let opts = options();
    let a = diagonalize_lowest(
        h,
        space,
        std::slice::from_ref(&held),
        &EigensolverOpts {
            n_eigen: 2,
            ..opts.clone()
        },
    )
    .expect("lowest");
    let b = diagonalize_lowest(
        h,
        space,
        std::slice::from_ref(&dense),
        &EigensolverOpts {
            n_eigen: 2,
            ..opts.clone()
        },
    )
    .expect("lowest");
    for (x, y) in a.blocks[0].evals.iter().zip(&b.blocks[0].evals) {
        *worst = worst.max(relative(case, "an eigenvalue", *x, *y, 0.0));
    }
    for r in a.blocks[0].residuals.iter().chain(&b.blocks[0].residuals) {
        assert!(*r <= TOL, "{case}: the residual {r}");
    }
    let a = diagonalize_thermal(h, space, std::slice::from_ref(&held), 5.0, 1e-8, 3, &opts)
        .expect("thermal");
    let b = diagonalize_thermal(h, space, std::slice::from_ref(&dense), 5.0, 1e-8, 3, &opts)
        .expect("thermal");
    for (what, x, y) in [
        ("emin", a.emin, b.emin),
        ("z_kept", a.z_kept, b.z_kept),
        ("last", a.last, b.last),
    ] {
        *worst = worst.max(relative(case, what, x, y, 0.0));
    }
    for (x, y) in a.blocks[0].evals.iter().zip(&b.blocks[0].evals) {
        *worst = worst.max(relative(case, "a kept eigenvalue", *x, *y, 0.0));
    }
    let opts = FtlmOpts {
        start: StartKind::Random,
        samples: 4,
        krylov: 100,
        budget: DENSE_BUDGET,
        ..FtlmOpts::default()
    };
    let a = ftlm(h, space, std::slice::from_ref(&held), &[5.0], &[], &opts).expect("ftlm");
    let b = ftlm(h, space, std::slice::from_ref(&dense), &[5.0], &[], &opts).expect("ftlm");
    let (beta, energy, heat) = (a[0].beta, a[0].energy.mean, a[0].heat.mean);
    // the scales of the error bars: the moments of the Hamiltonian the
    // samples are made of, `E`, `C` and `beta` giving `<H^2>`; the heat a
    // difference of the first two moments
    let spread = (heat / beta).max(0.0).sqrt();
    let first = energy.abs() + spread;
    let second = beta * beta * energy * energy + heat.max(0.0);
    let estimates = [
        ("the partition function", &a[0].partition, &b[0].partition),
        ("the energy", &a[0].energy, &b[0].energy),
        ("the entropy", &a[0].entropy, &b[0].entropy),
        ("the heat", &a[0].heat, &b[0].heat),
    ];
    for ((what, x, y), scale) in estimates.into_iter().zip([
        a[0].partition.mean.abs(),
        first,
        1.0 + beta * first,
        3.0 * second,
    ]) {
        *worst = worst.max(relative(case, what, x.mean, y.mean, 0.0));
        let bar = format!("the error of {what}");
        *worst = worst.max(relative(case, &bar, x.error, y.error, scale));
    }
}

/// Every momentum block of four sectors of the 8-site Hubbard ring near
/// half filling and, where the spin inversion is an involution, every
/// parity block, each built, compared and dropped on its own: the three
/// sparse entries on the block held as the data of its projection give
/// what they give on the dense projection of the same block, within
/// `1e-9` relatively, from the same start vectors; every residual is at
/// most `1e-10`; the peak resident memory stays under 8 GiB.
#[test]
#[ignore = "minutes in release: the blocks of four sectors of the 8-site Hubbard ring"]
fn hubbard_l8_projected() {
    let case = "hubbard_l8_projected";
    let start = Instant::now();
    let sites = 8;
    let model = hubbard_ring(sites);
    let (h, space) = (&model.hamiltonian, &model.space);
    let image = by_one_site(sites);
    let mut worst = 0.0f64;
    let mut blocks = 0usize;
    for numbers in [[3usize, 3], [3, 4], [4, 3], [4, 4]] {
        let sector = Sector::new(space, &[Charge::NUp(numbers[0]), Charge::NDown(numbers[1])])
            .expect("sector");
        println!(
            "{case}: the sector ({}, {}), {} states",
            numbers[0],
            numbers[1],
            sector.len()
        );
        let translation = Translation::new(space, &sector, &image).expect("translation");
        for m in 0..sites {
            let held = BlockBasis::Projected(translation.projection(m).expect("projection"));
            if held.is_empty() {
                continue;
            }
            let dense = BlockBasis::Projected(translation.dense_projection(m).expect("projection"));
            let mark = Instant::now();
            let what = format!("{case}, the momentum {m}");
            let states = held.len();
            projected(&what, h, space, held, dense, &mut worst);
            println!(
                "{what}: {states} states in {:.3} s",
                mark.elapsed().as_secs_f64()
            );
            blocks += 1;
        }
        // the spin inversion is an involution on the sectors of an even
        // number of electrons alone
        if numbers[0] == numbers[1] {
            let symmetry =
                Z2::new(space, &sector, &spin_inversion(&pairs(sites))).expect("symmetry");
            for parity in [Parity::Even, Parity::Odd] {
                let held = BlockBasis::Projected(symmetry.projection(parity).expect("projection"));
                if held.is_empty() {
                    continue;
                }
                let dense =
                    BlockBasis::Projected(symmetry.dense_projection(parity).expect("projection"));
                let mark = Instant::now();
                let what = format!("{case}, the parity {parity:?}");
                let states = held.len();
                projected(&what, h, space, held, dense, &mut worst);
                println!(
                    "{what}: {states} states in {:.3} s",
                    mark.elapsed().as_secs_f64()
                );
                blocks += 1;
            }
        }
    }
    println!("{case}: {blocks} blocks, the largest relative difference {worst:.3e}");
    assert!(blocks >= 34, "{case}: {blocks} blocks");
    finished(case, start);
}

/// The `S = 0` block of the `(4, 4)` sector of the 8-site Hubbard ring,
/// 4,900 states: a dense transform of 1,764 columns; its lowest
/// eigenpair, in a budget of 5 GiB, is that of the sector without the
/// projection within `1e-10`, its residual at most `1e-10`, in at most
/// 800 recursion products; the peak resident memory stays under 8 GiB.
#[test]
#[ignore = "a minute in release: the 1,764 states of the S = 0 block"]
fn su2_l8_block() {
    let case = "su2_l8_block";
    let start = Instant::now();
    let sites = 8;
    let model = hubbard_ring(sites);
    let (h, space) = (&model.hamiltonian, &model.space);
    let rotation = by_one_site(sites);
    let reflection: Vec<FactorId> = (0..2 * sites)
        .map(|k| FactorId::new(2 * ((sites - k / 2) % sites) + k % 2))
        .collect();
    let symmetries = SymmetrySpec {
        pairs: pairs(sites),
        involution: spin_inversion(&pairs(sites)),
        rotation,
        reflection,
        ..SymmetrySpec::default()
    };
    let sector = Sector::new(space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
    assert_eq!(sector.len(), 4900);
    let whole = BlockBasis::Fock(sector);
    let found =
        diagonalize_lowest(h, space, std::slice::from_ref(&whole), &options()).expect("lowest");
    let reference = found.blocks[0].evals[0];
    println!("{case}: the sector, E0 = {reference:.12}");
    let mark = Instant::now();
    let blocks = build_blocks(
        space,
        h,
        &symmetries,
        &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
    )
    .expect("blocks");
    let block = blocks
        .iter()
        .find(|block| {
            matches!(block, BlockBasis::Projected(projection) if projection.sector().len() == 4900 && projection.len() == 1764)
        })
        .expect("the S = 0 block");
    println!(
        "{case}: the blocks of S^2 built in {:.3} s",
        mark.elapsed().as_secs_f64()
    );
    let found = diagonalize_lowest(
        h,
        space,
        std::slice::from_ref(block),
        &EigensolverOpts {
            n_eigen: 1,
            max_basis: 300,
            budget: 5 << 30,
            ..options()
        },
    )
    .expect("lowest");
    let one = &found.blocks[0];
    println!(
        "{case}: E0 = {:.12}, E0 - the sector = {:+.3e}, residual {:.3e}, iterations {}",
        one.evals[0],
        one.evals[0] - reference,
        one.residuals[0],
        one.iterations
    );
    assert!(
        (one.evals[0] - reference).abs() <= 1e-10,
        "{case}: E0 is {}, the sector {reference}",
        one.evals[0]
    );
    assert!(one.residuals[0] <= TOL, "{case}: the residual");
    assert!(
        one.iterations <= STEPS,
        "{case}: {} recursion products",
        one.iterations
    );
    finished(case, start);
}
