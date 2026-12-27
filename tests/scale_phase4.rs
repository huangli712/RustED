//
// Project : RustED (风荷)
// File    : tests/scale_phase4.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the acceptance of the fourth phase: the state-vector
//           channel on the Heisenberg ring at 1e5 and 1e7 states
//

//! The anisotropy quench `(j, delta) = (0.4, 2.5) -> (1, 1)` of the
//! Heisenberg ring in the sector `Sz = 0`, from the ground state found
//! by the Lanczos search, by `evolve_quench`: `200` steps of `0.05`
//! with `24` Krylov vectors, `<S^z_0 S^z_r>` for `r = 1, 5, 10`
//! recorded every `20` steps.
//!
//! Every case is ignored. `state_heisenberg_l20`, the ring of 20 spins
//! and 184,756 states, is the case that must pass, in a release build;
//! `state_heisenberg_l26`, the ring of 26 spins and 10,400,600 states,
//! is written but was not run. Run the cases one by one, each in a
//! process of its own and by its full name. Through `cargo test`:
//!
//! ```text
//! cargo test --release --test scale_phase4 -- \
//!     --ignored --exact --nocapture --test-threads 1 <case>
//! ```
//!
//! or on the binary of `cargo test --release --test scale_phase4
//! --no-run`, under `/usr/bin/time -v` for the peak memory:
//!
//! ```text
//! /usr/bin/time -v timeout 2h target/release/deps/scale_phase4-<hash> \
//!     --ignored --nocapture --exact <case>
//! ```
//!
//! Without `--ignored` the cases are listed and none runs.
//!
//! The gates are on what the quench conserves, the norm of the state
//! and its energy: `1e-9` each. No gate is set on the seconds. Every
//! case prints the values it records, its seconds and its peak resident
//! memory, which must stay under 8 GiB, and a line on its progress
//! every 30 s.
//!
//! The case at `1e7` states was not run. Its search for the ground
//! state takes a budget of 6 GiB. It records the correlation functions
//! alone: the reduced density matrix of 13 spins and the workspace of
//! its eigendecomposition exceed the dense budget of the crate. And the
//! budget of the propagator of a step, 2 GiB and not a field of
//! `StateEvolutionOpts`, holds `12` vectors of 166 MB at that dimension: the
//! `24` asked for are cut to `12`. Run it by hand when needed.

use std::slice::from_ref;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use std::f64::consts::LN_2;

use fir::complex::Complex;
use rusted::blocks::BlockBasis;
use rusted::hilbert::Charge;
use rusted::hilbert::FactorId;
use rusted::hilbert::Sector;
use rusted::krylov::EigensolverOpts;
use rusted::models::Lattice;
use rusted::models::Model;
use rusted::models::ShellExchange;
use rusted::operators::Elem;
use rusted::operators::Expr;
use rusted::realtime::StateEvolutionOpts;

use rusted::diagonalization::diagonalize_lowest;
use rusted::models::heisenberg_lattice;
use rusted::realtime::evolve_quench;

/// The exchange and the anisotropy before the quench, `1` and `1` after
/// it: the `S^z S^z` exchange `1` and the planar one `0.4` before.
const BEFORE: (f64, f64) = (0.4, 2.5);

/// The steps of the evolution, the width of a step and the Krylov
/// vectors of a step.
const NT: usize = 200;
const DT: f64 = 0.05;
const KRYLOV: usize = 24;

/// The steps between two records.
const STRIDE: usize = 20;

/// The distances `r` of the correlation functions `S^z_0 S^z_r`.
const DISTANCES: [usize; 3] = [1, 5, 10];

/// The gate on the norm of the state and on its energy, which the quench
/// conserves.
const CONSERVED: f64 = 1e-9;

/// The tolerance of the residual of the ground state.
const RESIDUAL: f64 = 1e-13;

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

/// The XXZ ring of `sites` spins `1/2` of the exchange `j` at the
/// anisotropy `delta`.
fn ring(sites: usize, j: f64, delta: f64) -> Model {
    let lattice = Lattice::chain(sites, true).expect("the lattice");
    let exchange = ShellExchange {
        j: vec![j],
        delta: vec![delta],
        dm: vec![0.0],
        field: 0.0,
    };
    heisenberg_lattice(&lattice, &exchange).expect("the model")
}

/// `S^z_i S^z_j`.
fn zz(i: usize, j: usize) -> Expr {
    Expr::new(
        Complex::ONE,
        vec![Elem::Sz(FactorId::new(i)), Elem::Sz(FactorId::new(j))],
    )
}

/// The anisotropy quench of the ring of `sites` spins in the sector
/// `Sz = 0` of `states` states: the ground state by the Lanczos search
/// within `budget`, `NT` steps of `DT` with `KRYLOV` vectors by
/// `evolve_quench`, the correlation functions of `DISTANCES` and, with
/// `entropy`, the entropy of the left half chain recorded every `STRIDE`
/// steps; the gates on what the quench conserves.
fn quench(case: &'static str, sites: usize, states: usize, budget: usize, entropy: bool) {
    let done = watching(case);
    let start = Instant::now();
    let before = ring(sites, BEFORE.0, BEFORE.1);
    let after = ring(sites, 1.0, 1.0);
    let space = before.space;
    let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("the sector"));
    assert_eq!(basis.len(), states, "{case}: the sector Sz = 0");
    // the ground state of the ring before the quench
    let search = EigensolverOpts {
        tolerance: RESIDUAL,
        budget,
        ..EigensolverOpts::default()
    };
    let ground = diagonalize_lowest(&before.hamiltonian, &space, from_ref(&basis), &search)
        .expect("the lowest state");
    let block = &ground.blocks[0];
    assert_eq!(block.evals.len(), 1, "{case}: the eigenpairs found");
    assert!(
        block.residuals[0] <= RESIDUAL,
        "{case}: the residual of the ground state is {:.1e}",
        block.residuals[0]
    );
    println!(
        "{case}: {} states, the ground state {:.12}, its residual {:.1e}, {} products, {:.1} s",
        basis.len(),
        block.evals[0],
        block.residuals[0],
        block.iterations,
        start.elapsed().as_secs_f64()
    );
    let psi = &block.evecs[0];
    let observables: Vec<Expr> = DISTANCES.iter().map(|&r| zz(0, r)).collect();
    let opts = StateEvolutionOpts {
        observables,
        system: if entropy {
            Some((0..sites / 2).map(FactorId::new).collect())
        } else {
            None
        },
        krylov: KRYLOV,
        tolerance: 1e-12,
        keep_state: false,
    };
    let out = evolve_quench(
        &space,
        &after.hamiltonian,
        &basis,
        psi,
        DT,
        NT,
        STRIDE,
        &opts,
    )
    .expect("the evolution");
    done.store(true, Ordering::Release);
    let records = NT / STRIDE + 1;
    let times: Vec<f64> = (0..records).map(|k| (k * STRIDE) as f64 * DT).collect();
    assert_eq!(out.times, times, "{case}: the instants of the record");
    // the correlation functions: real, within their bounds, and those of
    // the ground state at the instant 0
    let level = ground
        .ground_level(&before.hamiltonian, 1e-8)
        .expect("the ground level");
    assert_eq!(
        level.states.len(),
        1,
        "{case}: the ground state is not alone"
    );
    let mut worst = 0.0f64;
    for (r, values) in out.expectations.iter().enumerate() {
        assert_eq!(
            values.len(),
            records,
            "{case}: the records of <S^z_0 S^z_r>"
        );
        let expected = ground
            .expectation(&level, &zz(0, DISTANCES[r]))
            .expect("the expectation value");
        worst = worst.max((values[0].re - expected.re).abs());
        for (k, &value) in values.iter().enumerate() {
            assert!(value.im.abs() <= 1e-12, "{case}: t = {}: {value}", times[k]);
            assert!(value.re.abs() <= 0.25, "{case}: t = {}: {value}", times[k]);
            println!(
                "{case}: t = {:5.2}, <S^z_0 S^z_{}> = {:+.9}",
                times[k], DISTANCES[r], value.re
            );
        }
    }
    println!("{case}: the record at the instant 0 against the ground level, {worst:e}");
    assert!(
        worst <= 1e-10,
        "{case}: the instant 0 is off the ground level by {worst:e}"
    );
    // the entropy of the left half chain
    let entropies = if entropy { records } else { 0 };
    assert_eq!(
        out.entropies.len(),
        entropies,
        "{case}: the entropy recorded"
    );
    if entropy {
        let bound = (sites / 2) as f64 * LN_2;
        println!("{case}: the entropy of the left half chain, at most {bound:.6}");
        for (k, &value) in out.entropies.iter().enumerate() {
            assert!(
                (0.0..=bound).contains(&value) || (value - bound).abs() <= 1e-12,
                "{case}: t = {}: the entropy {value}",
                times[k]
            );
            println!(
                "{case}: t = {:5.2}, the entropy of the left half chain {value:.9}",
                times[k]
            );
        }
    }
    // what the quench conserves
    println!(
        "{case}: the norm kept to {:.1e}, the energy kept to {:.1e}",
        out.norm_error, out.energy_error
    );
    assert!(
        out.norm_error <= CONSERVED,
        "{case}: the norm moved by {:.1e}",
        out.norm_error
    );
    assert!(
        out.energy_error <= CONSERVED,
        "{case}: the energy moved by {:.1e}",
        out.energy_error
    );
    finished(case, start);
}

/// The case that must pass, in a release build: the ring of 20 spins,
/// 184,756 states, the ground state searched in the default budget, the
/// entropy of the 10 spins of the left half recorded.
#[test]
#[ignore]
fn state_heisenberg_l20() {
    quench(
        "state_heisenberg_l20",
        20,
        184_756,
        EigensolverOpts::default().budget,
        true,
    );
}

/// The case at `1e7` states, written but NOT run: the ring of 26 spins,
/// 10,400,600 states, the ground state searched in a budget of 6 GiB,
/// the correlation functions alone recorded. Run it by hand when needed
/// and record its seconds and its peak memory; it is not among the
/// cases that must pass.
#[test]
#[ignore]
fn state_heisenberg_l26() {
    quench("state_heisenberg_l26", 26, 10_400_600, 6 << 30, false);
}
