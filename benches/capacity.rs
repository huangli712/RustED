//
// Project : RustED (风荷)
// File    : benches/capacity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : time and peak memory of the entries at the capacities
//           promised by the roadmap
//

//! Run one case per process, for instance
//! `cargo bench --bench capacity -- dense-5000`. The cases are
//! `dense-<D>`, the eigendecomposition of a random Hermitian matrix of
//! order `D`; `lanczos-63504`, the lowest eigenpair of the half-filled
//! spin-zero sector of the 10-site Hubbard chain; `two-time-512-300`,
//! one tracked mode on 512 states over 300 steps; `lehmann-16`, one
//! channel of the 8-site Hubbard chain, 16 spin orbitals in the sectors
//! of `N_up` and `N_down`; and `truncate-16`, the same chain at
//! `beta = 20`, `G(tau)` and the density matrix of one mode before and
//! after `ThermalState::truncate` masks the weights below `1e-8`; and
//! `density-16`, the same chain with the occupation of one mode taken
//! from the kernels of its Lehmann representation and from
//! `ThermalState::n`. Every measurement prints one line: the case, the
//! stage, the seconds and the peak resident set of the process so far in
//! KiB. `CAPACITY_BUDGET_GIB` replaces, in GiB, the default byte budget
//! of the `diagonalize` and `lehmann` stages of `lehmann-16`,
//! `truncate-16` and `density-16`, whose single channel needs more than
//! the default.

use std::env::args;
use std::env::var;
use std::fs::read_to_string;
use std::time::Duration;
use std::time::Instant;

use rusted::BlockBasis;
use rusted::Charge;
use rusted::Complex;
use rusted::DENSE_BUDGET;
use rusted::DiagOpts;
use rusted::Evolution;
use rusted::EvolutionOpts;
use rusted::Factor;
use rusted::FactorId;
use rusted::LanczosOpts;
use rusted::LehmannOpts;
use rusted::Matrix;
use rusted::Sector;
use rusted::Space;
use rusted::Spin;
use rusted::ThermalState;
use rusted::Tracked;

use rusted::diagonalize;
use rusted::eigh;
use rusted::hubbard_chain;
use rusted::lanczos;
use rusted::lehmann_single;

/// A small xorshift generator, so that the bench does not depend on the
/// test-only generator of the crate.
struct Rng(u64);

impl Rng {
    /// The next uniform number in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random Hermitian matrix of order `n`, with zero imaginary parts
/// when `real`.
fn hermitian(n: usize, real: bool, rng: &mut Rng) -> Matrix {
    let mut a = Matrix::zeros(n);
    for i in 0..n {
        a.set(i, i, Complex::from(rng.next() - 0.5));
        for j in i + 1..n {
            let imaginary = if real { 0.0 } else { rng.next() - 0.5 };
            let value = Complex::new(rng.next() - 0.5, imaginary);
            a.set(i, j, value);
            a.set(j, i, value.conj());
        }
    }
    a
}

/// `n` fermionic modes.
fn fermions(n: usize) -> Space {
    Space::new(
        (0..n)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("Space::new")
}

/// The peak resident set size of the process so far, the `VmHWM` of
/// Linux in KiB.
fn peak_kib() -> usize {
    let status = read_to_string("/proc/self/status").expect("/proc/self/status");
    let line = status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))
        .expect("VmHWM");
    line.split_whitespace()
        .nth(1)
        .expect("the size")
        .parse()
        .expect("KiB")
}

/// Print one measurement: the case, the stage, the seconds and the
/// peak resident set of the process so far in KiB.
fn report(case: &str, stage: &str, elapsed: Duration) {
    println!("{case},{stage},{:.3},{}", elapsed.as_secs_f64(), peak_kib());
}

/// `eigh` on a random Hermitian matrix of the `order`, with the
/// residual of the lowest eigenpair as a check.
fn dense(order: usize) {
    let mut rng = Rng(2026_1205);
    let a = hermitian(order, false, &mut rng);
    let start = Instant::now();
    let (evals, evecs) = eigh(&a).expect("eigh");
    report(&format!("dense-{order}"), "eigh", start.elapsed());
    let mut residual = 0.0f64;
    for i in 0..order {
        let mut sum = Complex::ZERO;
        for j in 0..order {
            sum += a.get(i, j) * evecs.get(j, 0);
        }
        residual += (sum - evecs.get(i, 0).scale(evals[0])).abs_sqr();
    }
    eprintln!(
        "D = {order}, E0 = {:.9}, |A v - E0 v| = {:.3e}",
        evals[0],
        residual.sqrt()
    );
}

/// The lowest eigenpair of the half-filled spin-zero sector of the
/// 10-site Hubbard chain, 63,504 states, on the sparse matrix of its
/// transition table.
fn lanczos_case() {
    let model = hubbard_chain(10, 1.0, 4.0, 0.0).expect("model");
    let start = Instant::now();
    let sector = Sector::new(&model.space, &[Charge::NUp(5), Charge::NDown(5)]).expect("sector");
    let dim = sector.len();
    let csr = model
        .hamiltonian
        .transitions(&model.space, &sector, &sector, 0.0)
        .expect("table")
        .to_csr(dim, dim)
        .expect("csr");
    report("lanczos-63504", "assemble", start.elapsed());
    let start = Instant::now();
    let found = lanczos(
        dim,
        |x| csr.matvec(x),
        &LanczosOpts {
            n_eigen: 1,
            ..LanczosOpts::default()
        },
    )
    .expect("lanczos");
    report("lanczos-63504", "lanczos", start.elapsed());
    eprintln!(
        "D = {dim}, nnz = {}, {} iterations, E0 = {:.9}, residual {:.3e}",
        csr.nnz(),
        found.iterations(),
        found.eigenvalues()[0],
        found.residuals()[0]
    );
}

/// One tracked mode on 512 states over 300 steps, the two-time gate of
/// the plan: random step Hamiltonians mix every state.
fn two_time() {
    let space = fermions(9);
    let mut rng = Rng(2026_1205);
    let h0 = hermitian(512, false, &mut rng);
    let h1 = hermitian(512, false, &mut rng);
    let modes = [FactorId::new(0)];
    let tracked = Tracked {
        modes: &modes,
        observables: &[],
    };
    let start = Instant::now();
    let evo = Evolution::quench_matrices(
        &h0,
        &h1,
        300,
        &space,
        tracked,
        &EvolutionOpts::new(0.01, 5.0),
    )
    .expect("evolution");
    report("two-time-512-300", "evolution", start.elapsed());
    eprintln!(
        "history {} B, working matrices {} B",
        evo.history_bytes(),
        evo.workspace_bytes()
    );
}

/// One channel of the 8-site Hubbard chain: the full spectrum of the
/// 81 sectors of `N_up` and `N_down`, the largest of 4900 states, then
/// its Lehmann representation and 1001 points of `G(tau)`.
fn lehmann() {
    let model = hubbard_chain(8, 1.0, 4.0, 2.0).expect("model");
    let mut blocks = Vec::new();
    for up in 0..=8 {
        for down in 0..=8 {
            blocks.push(BlockBasis::Fock(
                Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
            ));
        }
    }
    let budget = match var("CAPACITY_BUDGET_GIB") {
        Ok(gib) => {
            gib.trim()
                .parse::<usize>()
                .expect("CAPACITY_BUDGET_GIB: the budget in GiB")
                * (1 << 30)
        }
        Err(_) => DENSE_BUDGET,
    };
    let start = Instant::now();
    let diag = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts {
            budget,
            ..DiagOpts::default()
        },
    )
    .expect("diagonalize");
    report("lehmann-16", "diagonalize", start.elapsed());
    eprintln!("budget {budget} B");
    let beta = 10.0;
    let state = ThermalState::new(diag, beta).expect("thermal state");
    let start = Instant::now();
    let lehmann = lehmann_single(
        &state,
        LehmannOpts {
            channels: vec![(FactorId::new(0), FactorId::new(0))],
            budget,
            ..LehmannOpts::default()
        },
    )
    .expect("lehmann");
    report("lehmann-16", "lehmann", start.elapsed());
    let grid: Vec<f64> = (0..=1000).map(|k| beta * k as f64 / 1000.0).collect();
    let start = Instant::now();
    let g = lehmann.tau(0, 0, &grid).expect("tau");
    report("lehmann-16", "tau-1001", start.elapsed());
    eprintln!("G(0+) = {:.9}, G(beta) = {:.9}", g[0].re, g[1000].re);
}

/// The thermal state of the 8-site Hubbard chain at the inverse
/// temperature `beta`, on the 81 sectors of `N_up` and `N_down`, the
/// largest of 4900 states, its diagonalization reported under the
/// `case`; with the byte budget of `CAPACITY_BUDGET_GIB` or the default,
/// whose single channel needs more than the default.
fn chain_state(case: &str, beta: f64) -> (ThermalState, usize) {
    let model = hubbard_chain(8, 1.0, 4.0, 2.0).expect("model");
    let mut blocks = Vec::new();
    for up in 0..=8 {
        for down in 0..=8 {
            blocks.push(BlockBasis::Fock(
                Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
            ));
        }
    }
    let budget = match var("CAPACITY_BUDGET_GIB") {
        Ok(gib) => {
            gib.trim()
                .parse::<usize>()
                .expect("CAPACITY_BUDGET_GIB: the budget in GiB")
                * (1 << 30)
        }
        Err(_) => DENSE_BUDGET,
    };
    let start = Instant::now();
    let diag = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts {
            budget,
            ..DiagOpts::default()
        },
    )
    .expect("diagonalize");
    report(case, "diagonalize", start.elapsed());
    (
        ThermalState::new(diag, beta).expect("thermal state"),
        budget,
    )
}

/// The 8-site Hubbard chain at `beta = 20`, one channel: its Lehmann
/// representation, `G(tau)` on 101 points and the density matrix of the
/// mode, before and after the weights below `1e-8` are masked by
/// `ThermalState::truncate`; an evaluation reports the shortest of three
/// runs.
fn truncate() {
    let (beta, cutoff) = (20.0, 1e-8);
    let (state, budget) = chain_state("truncate-16", beta);
    let start = Instant::now();
    let cut = state.clone().truncate(cutoff).expect("truncate");
    report("truncate-16", "truncate", start.elapsed());
    let zero: usize = (0..state.diagonalized().blocks.len())
        .map(|b| cut.state.weights(b).iter().filter(|&&w| w == 0.0).count())
        .sum();
    eprintln!(
        "omitted {:.3e}, {zero} states of the weight zero",
        cut.omitted
    );

    let grid: Vec<f64> = (0..=100).map(|k| beta * k as f64 / 100.0).collect();
    for (name, state) in [("plain", &state), ("truncated", &cut.state)] {
        let start = Instant::now();
        let lehmann = lehmann_single(
            state,
            LehmannOpts {
                channels: vec![(FactorId::new(0), FactorId::new(0))],
                budget,
                ..LehmannOpts::default()
            },
        )
        .expect("lehmann");
        report("truncate-16", &format!("lehmann-{name}"), start.elapsed());

        let mut best = Duration::MAX;
        let (mut first, mut last) = (0.0, 0.0);
        for _ in 0..3 {
            let start = Instant::now();
            let g = lehmann.tau(0, 0, &grid).expect("tau");
            best = best.min(start.elapsed());
            first = g[0].re;
            last = g[100].re;
        }
        report("truncate-16", &format!("tau-101-{name}"), best);
        eprintln!("{name}: G(0+) = {first:.9}, G(beta) = {last:.9}");
        drop(lehmann);

        let mut best = Duration::MAX;
        let mut occupation = 0.0;
        for _ in 0..3 {
            let start = Instant::now();
            let rho = state.density_matrix(&[FactorId::new(0)]).expect("rho");
            best = best.min(start.elapsed());
            occupation = rho[0].re;
        }
        report("truncate-16", &format!("density-matrix-{name}"), best);
        eprintln!("{name}: <n> = {occupation:.9}");
    }
}

/// The 8-site Hubbard chain at `beta = 20`, one channel: the occupation
/// of the mode 0 from the kernels of its Lehmann representation and from
/// `ThermalState::n`, which connects the mode block by block; an
/// evaluation reports the shortest of three runs.
fn density() {
    let (state, budget) = chain_state("density-16", 20.0);
    let start = Instant::now();
    let lehmann = lehmann_single(
        &state,
        LehmannOpts {
            channels: vec![(FactorId::new(0), FactorId::new(0))],
            budget,
            ..LehmannOpts::default()
        },
    )
    .expect("lehmann");
    report("density-16", "lehmann", start.elapsed());

    let mode = FactorId::new(0);
    let mut best = Duration::MAX;
    let mut from_state = 0.0;
    for _ in 0..3 {
        let start = Instant::now();
        from_state = state.n(mode).expect("n");
        best = best.min(start.elapsed());
    }
    report("density-16", "n-state", best);
    let mut best = Duration::MAX;
    let mut from_kernels = 0.0;
    for _ in 0..3 {
        let start = Instant::now();
        from_kernels = lehmann.n(mode).expect("n");
        best = best.min(start.elapsed());
    }
    report("density-16", "n-kernels", best);
    eprintln!("<n_0> = {from_state:.12} from the state, {from_kernels:.12} from the kernels");
}

fn main() {
    let case = args().nth(1).expect(
        "a case: dense-<D>, lanczos-63504, two-time-512-300, lehmann-16, truncate-16 or density-16",
    );
    match case.as_str() {
        "lanczos-63504" => lanczos_case(),
        "two-time-512-300" => two_time(),
        "lehmann-16" => lehmann(),
        "truncate-16" => truncate(),
        "density-16" => density(),
        _ => dense(
            case.strip_prefix("dense-")
                .expect("a known case")
                .parse()
                .expect("the order"),
        ),
    }
}
