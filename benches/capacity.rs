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
//! `ThermalState::n`; `ftlm-12870`, the finite-temperature Lanczos
//! method on the `Sz = 0` sector of the spin-1/2 ring of 16 sites with
//! the default budget, and `ftlm-free-12870`, the same with a budget
//! that holds the start vectors only without their Krylov bases;
//! `davidson-kanamori`, the Lanczos search and the block Davidson one on
//! a block of 100 states of the Kanamori atom; `lanczos-26-heisenberg`,
//! `thermal-26-heisenberg` and `ftlm-26-heisenberg`, the lowest state,
//! the thermal enumeration at `beta = 40` and the finite-temperature
//! Lanczos method of the `Sz = 0` sector of the ring of 26 spins `1/2`,
//! 10,400,600 states, and `lanczos-14-hubbard-ring`, the lowest state of
//! the `(7, 7)` sector of the Hubbard ring of 14 sites, 11,778,624
//! states, each of the four preceded by the stages it shares: the
//! sector, the projection of its block (the even parity block for the
//! Heisenberg sector, the momentum block `0` for the Hubbard one), one
//! million position lookups and the arithmetic of a reorthogonalization
//! step; a second argument `brief` ends these four after a short search
//! that gives the cost of one recursion step.
//! Every measurement prints one line: the case, the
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

use fir::complex::Complex;
use rusted::basis::Charge;
use rusted::basis::Factor;
use rusted::basis::FactorId;
use rusted::basis::Sector;
use rusted::basis::Space;
use rusted::basis::Spin;
use rusted::blocks::BlockBasis;
use rusted::blocks::Parity;
use rusted::budget::DENSE_BUDGET;
use rusted::dense::Matrix;
use rusted::diagonalization::DiagOpts;
use rusted::diagonalization::ThermalState;
use rusted::error::Error;
use rusted::greens::LehmannOpts;
use rusted::iterative::EigensolverOpts;
use rusted::models::Heisenberg;
use rusted::models::KanamoriParams;
use rusted::models::Model;
use rusted::ops::Elem;
use rusted::ops::Expr;
use rusted::ops::Term;
use rusted::realtime::EvolutionOpts;
use rusted::realtime::OperatorEvolution;
use rusted::realtime::TrackSpec;
use rusted::shard::Shard;
use rusted::stochastic::FtlmOpts;
use rusted::symmetry::Translation;
use rusted::symmetry::Z2;

use rusted::dense::eigh;
use rusted::diagonalization::diagonalize;
use rusted::diagonalization::diagonalize_lowest;
use rusted::diagonalization::diagonalize_thermal;
use rusted::greens::lehmann_single;
use rusted::iterative::davidson;
use rusted::iterative::lanczos;
use rusted::models::heisenberg_model;
use rusted::models::hubbard_chain;
use rusted::models::hubbard_cluster;
use rusted::models::kanamori_cluster;
use rusted::stochastic::ftlm;
use rusted::stochastic::ftlm_merge;
use rusted::stochastic::ftlm_part;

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
        &EigensolverOpts {
            n_eigen: 1,
            ..EigensolverOpts::default()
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

/// The finite-temperature Lanczos method on the `Sz = 0` sector of the
/// spin-1/2 ring of 16 sites, 12,870 states: 20 random starts of a
/// Krylov space of 100 vectors at `beta = 5`, the Hamiltonian its own
/// observable, with the `budget` for the vectors: the default one keeps
/// the Krylov bases, the one of seven vectors per start does not.
fn ftlm_case(case: &str, budget: usize) {
    let model = heisenberg_model(&Heisenberg {
        sites: vec![1; 16],
        bonds: (0..16).map(|i| (i, (i + 1) % 16, 1.0, 1.0)).collect(),
        field: 0.3,
    })
    .expect("model");
    let blocks = [BlockBasis::Fock(
        Sector::new(&model.space, &[Charge::Sz2(0)]).expect("sector"),
    )];
    let dim = blocks[0].sector().len();
    let start = Instant::now();
    let found = ftlm(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &[5.0],
        std::slice::from_ref(&model.hamiltonian),
        &FtlmOpts {
            samples: 20,
            krylov: 100,
            budget,
            ..FtlmOpts::default()
        },
    )
    .expect("ftlm");
    report(case, "ftlm", start.elapsed());
    let found = &found[0];
    eprintln!(
        "D = {dim}, Z = {:.6} +- {:.6}, E = {:.6} +- {:.6}, C = {:.4} +- {:.4}",
        found.partition.mean,
        found.partition.error,
        found.energy.mean,
        found.energy.error,
        found.heat.mean,
        found.heat.error
    );
}

/// One tracked mode on 512 states over 300 steps, the two-time gate of
/// the plan: random step Hamiltonians mix every state.
/// The lowest five eigenpairs of a block of the Kanamori atom, five
/// orbitals at five electrons and `Sz = 1/2`, 100 states: the Lanczos
/// search and the block Davidson one, of two correction vectors, on the
/// same block, their products and their times.
fn davidson_kanamori() {
    let model = kanamori_cluster(&KanamoriParams::uniform(5, 4.0, 2.0, 1.0)).expect("model");
    let sector = Sector::new(&model.space, &[Charge::NFermion(5), Charge::Sz2(1)]).expect("sector");
    let dim = sector.len();
    let csr = model
        .hamiltonian
        .transitions(&model.space, &sector, &sector, 0.0)
        .expect("table")
        .to_csr(dim, dim)
        .expect("csr");
    let diagonal: Vec<f64> = (0..dim).map(|r| csr.get(r, r).re).collect();
    let opts = EigensolverOpts {
        n_eigen: 5,
        block: 2,
        tolerance: 1e-10,
        ..EigensolverOpts::default()
    };
    let start = Instant::now();
    let by_lanczos = lanczos(dim, |x: &[Complex]| csr.matvec(x), &opts).expect("lanczos");
    report("davidson-kanamori", "lanczos", start.elapsed());
    let start = Instant::now();
    let by_davidson =
        davidson(dim, |x: &[Complex]| csr.matvec(x), &diagonal, &opts).expect("davidson");
    report("davidson-kanamori", "davidson", start.elapsed());
    eprintln!(
        "D = {dim}: Lanczos {} products, E0 = {:.9}, residual {:.3e}; Davidson, block {}, {} products, E0 = {:.9}, residual {:.3e}",
        by_lanczos.iterations(),
        by_lanczos.eigenvalues()[0],
        by_lanczos.residuals()[0],
        opts.block,
        by_davidson.iterations(),
        by_davidson.eigenvalues()[0],
        by_davidson.residuals()[0]
    );
}

fn two_time() {
    let space = fermions(9);
    let mut rng = Rng(2026_1205);
    let h0 = hermitian(512, false, &mut rng);
    let h1 = hermitian(512, false, &mut rng);
    let modes = [FactorId::new(0)];
    let tracked = TrackSpec {
        modes: &modes,
        observables: &[],
    };
    let start = Instant::now();
    let evo = OperatorEvolution::quench_matrices(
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
    let zero: usize = (0..state.diagonalized().blocks().len())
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

/// The ring of 26 spins `1/2`, `J = 1`, `delta = 1`, no field.
fn heisenberg_26() -> Model {
    heisenberg_model(&Heisenberg {
        sites: vec![1; 26],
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

/// The factors of the rotation by `pi` about the `x` axis on a ring of
/// spins `1/2`: per site `-i (S^+ + S^-)`, the product
/// `e^{-i pi sum_i S_x}`, whose `Even` eigenspace holds the singlet.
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

/// The sector of the case, built and timed.
fn sector(case: &str, model: &Model, charges: &[Charge]) -> Sector {
    let start = Instant::now();
    let sector = Sector::new(&model.space, charges).expect("sector");
    report(case, "sector", start.elapsed());
    sector
}

/// One million position lookups of the `sector`, timed: the stage line
/// holds the seconds of the million.
fn lookups(case: &str, sector: &Sector) {
    let start = Instant::now();
    let mut found = 0usize;
    for k in 0..1_000_000 {
        let i = (k * 7919) % sector.len();
        found += usize::from(sector.position(sector.state(i)).is_some());
    }
    report(case, "lookup", start.elapsed());
    assert_eq!(found, 1_000_000);
}

/// The arithmetic of one reorthogonalization step, a vector against
/// five others of the `dim` states in two passes, timed: a proxy made
/// here, the step of the search itself not being a public call; the
/// stage line holds the seconds.
fn reorthogonalization(case: &str, dim: usize, rng: &mut Rng) {
    let basis: Vec<Vec<Complex>> = (0..5)
        .map(|_| {
            (0..dim)
                .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
                .collect()
        })
        .collect();
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
        .collect();
    let start = Instant::now();
    for _ in 0..2 {
        for u in &basis {
            let dot: Complex = v.iter().zip(u).map(|(a, b)| a.conj() * *b).sum();
            for (a, b) in v.iter_mut().zip(u) {
                *a -= dot * *b;
            }
        }
    }
    report(case, "reorthogonalization", start.elapsed());
}

/// A short search for the cost of one recursion step: the lowest state
/// looked for in a basis of 25 vectors with one thick restart allowed,
/// which ends in the refusal `NotConverged` after about twice that many
/// recursion products (or in the pair, met earlier); the seconds by the
/// recursion products, the operator built within.
fn a_brief_search(case: &str, model: &Model, basis: &BlockBasis, budget: usize) {
    let start = Instant::now();
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(basis),
        &EigensolverOpts {
            n_eigen: 1,
            max_iter: 25,
            max_restarts: 1,
            tolerance: 1e-10,
            budget,
            ..EigensolverOpts::default()
        },
    );
    let seconds = start.elapsed().as_secs_f64();
    let iterations = match &found {
        Ok(found) => found.blocks[0].iterations,
        Err(Error::NotConverged { iterations, .. }) => *iterations,
        other => panic!("{other:?}"),
    };
    report(case, "brief-search", start.elapsed());
    eprintln!(
        "{case}: {iterations} recursion products in {seconds:.3} s, {:.3} s a step",
        seconds / iterations.max(1) as f64
    );
}

/// `lanczos-26-heisenberg`: the sector of 10,400,600 states, the even
/// parity block of the rotation by `pi` about `x` (5,200,300 states,
/// dropped once timed), one million position lookups, the
/// reorthogonalization, then the lowest eigenpair in a budget of 5 GiB,
/// the case `heisenberg_l26_lowest` of the acceptance; `brief` ends
/// after the short search.
fn lanczos_26_heisenberg(short: bool) {
    let case = "lanczos-26-heisenberg";
    let model = heisenberg_26();
    let sector = sector(case, &model, &[Charge::Sz2(0)]);
    let dim = sector.len();
    assert_eq!(dim, 10_400_600);
    let start = Instant::now();
    let symmetry = Z2::new(&model.space, &sector, &spin_rotation(26)).expect("symmetry");
    let parity = symmetry.projection(Parity::Even).expect("projection");
    report(case, "parity", start.elapsed());
    eprintln!("the even parity block holds {} states", parity.len());
    drop(parity);
    lookups(case, &sector);
    reorthogonalization(case, dim, &mut Rng(0x5EED));
    let block = BlockBasis::Fock(sector);
    if short {
        a_brief_search(case, &model, &block, 5 << 30);
        return;
    }
    let start = Instant::now();
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            n_eigen: 1,
            max_iter: 300,
            tolerance: 1e-10,
            budget: 5 << 30,
            max_restarts: 100,
            ..EigensolverOpts::default()
        },
    )
    .expect("lowest");
    report(case, "lanczos", start.elapsed());
    let found = &found.blocks[0];
    eprintln!(
        "D = {dim}, {} iterations, E0 = {:.12}, residual {:.3e}",
        found.iterations, found.evals[0], found.residuals[0]
    );
}

/// `thermal-26-heisenberg`: the same sector, one million position
/// lookups, then the thermal enumeration at `beta = 40` with two states
/// allowed in a budget of 4 GiB, the case `heisenberg_l26_thermal` of
/// the acceptance; `brief` ends after the short search.
fn thermal_26_heisenberg(short: bool) {
    let case = "thermal-26-heisenberg";
    let model = heisenberg_26();
    let sector = sector(case, &model, &[Charge::Sz2(0)]);
    let dim = sector.len();
    assert_eq!(dim, 10_400_600);
    lookups(case, &sector);
    let block = BlockBasis::Fock(sector);
    if short {
        a_brief_search(case, &model, &block, 4 << 30);
        return;
    }
    let start = Instant::now();
    let found = diagonalize_thermal(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        40.0,
        1e-8,
        2,
        &EigensolverOpts {
            n_eigen: 1,
            max_iter: 300,
            tolerance: 1e-10,
            budget: 4 << 30,
            ..EigensolverOpts::default()
        },
    )
    .expect("thermal");
    report(case, "thermal", start.elapsed());
    let kept = &found.blocks[0];
    eprintln!(
        "D = {dim}, emin = {:.12}, {} states kept, {} iterations, capped {}",
        found.emin,
        kept.evals.len(),
        kept.iterations,
        found.capped
    );
}

/// `ftlm-26-heisenberg`: the same sector, one million position lookups,
/// then the finite-temperature Lanczos method with four random start
/// vectors of a Krylov space of 50 in two shards, merged, the case
/// `heisenberg_l26_ftlm` of the acceptance; `brief` ends after the
/// short search.
fn ftlm_26_heisenberg(short: bool) {
    let case = "ftlm-26-heisenberg";
    let model = heisenberg_26();
    let sector = sector(case, &model, &[Charge::Sz2(0)]);
    let dim = sector.len();
    assert_eq!(dim, 10_400_600);
    lookups(case, &sector);
    let block = BlockBasis::Fock(sector);
    if short {
        a_brief_search(case, &model, &block, DENSE_BUDGET);
        return;
    }
    let betas = [0.0, 5.0, 20.0];
    let opts = FtlmOpts {
        samples: 4,
        krylov: 50,
        ..FtlmOpts::default()
    };
    let mut parts = Vec::new();
    for index in 0..2 {
        let start = Instant::now();
        parts.push(
            ftlm_part(
                &model.hamiltonian,
                &model.space,
                std::slice::from_ref(&block),
                &betas,
                &[],
                &opts,
                Shard::new(index, 2).expect("shard"),
            )
            .expect("part"),
        );
        report(case, &format!("ftlm-shard-{index}"), start.elapsed());
    }
    let found = ftlm_merge(&parts).expect("merge");
    eprintln!(
        "D = {dim}, emin = {:.12}, E(0) = {:.6}, E(5) = {:.6}, E(20) = {:.6}, S(0) = {:.6}",
        found[1].emin,
        found[0].energy.mean,
        found[1].energy.mean,
        found[2].energy.mean,
        found[0].entropy.mean
    );
}

/// `lanczos-14-hubbard-ring`: the sector of 11,778,624 states, its
/// momentum block `0` (841,332 states, dropped once timed), one million
/// position lookups, the reorthogonalization, then the lowest eigenpair
/// of the sector in a budget of 5 GiB, the case `hubbard_l14_lowest` of
/// the acceptance; `brief` ends after the short search.
fn lanczos_14_hubbard_ring(short: bool) {
    let case = "lanczos-14-hubbard-ring";
    let model = hubbard_ring(14);
    let sector = sector(case, &model, &[Charge::NUp(7), Charge::NDown(7)]);
    let dim = sector.len();
    assert_eq!(dim, 11_778_624);
    let start = Instant::now();
    let translation =
        Translation::new(&model.space, &sector, &by_one_site(14)).expect("translation");
    let momentum = translation.projection(0).expect("projection");
    report(case, "momentum", start.elapsed());
    eprintln!("the momentum block 0 holds {} states", momentum.len());
    drop(momentum);
    lookups(case, &sector);
    reorthogonalization(case, dim, &mut Rng(0x5EED));
    let block = BlockBasis::Fock(sector);
    if short {
        a_brief_search(case, &model, &block, 5 << 30);
        return;
    }
    let start = Instant::now();
    let found = diagonalize_lowest(
        &model.hamiltonian,
        &model.space,
        std::slice::from_ref(&block),
        &EigensolverOpts {
            n_eigen: 1,
            max_iter: 300,
            tolerance: 1e-10,
            budget: 5 << 30,
            max_restarts: 100,
            ..EigensolverOpts::default()
        },
    )
    .expect("lowest");
    report(case, "lanczos", start.elapsed());
    let found = &found.blocks[0];
    eprintln!(
        "D = {dim}, {} iterations, E0 = {:.12}, residual {:.3e}",
        found.iterations, found.evals[0], found.residuals[0]
    );
}

fn main() {
    let case = args().nth(1).expect(
        "a case: dense-<D>, lanczos-63504, ftlm-12870, ftlm-free-12870, davidson-kanamori, two-time-512-300, lehmann-16, truncate-16, density-16, lanczos-26-heisenberg, thermal-26-heisenberg, ftlm-26-heisenberg or lanczos-14-hubbard-ring",
    );
    // `brief`, a second argument, ends the four cases of 1e7 states
    // after their short search
    let short = args().nth(2).as_deref() == Some("brief");
    match case.as_str() {
        "lanczos-63504" => lanczos_case(),
        "lanczos-26-heisenberg" => lanczos_26_heisenberg(short),
        "thermal-26-heisenberg" => thermal_26_heisenberg(short),
        "ftlm-26-heisenberg" => ftlm_26_heisenberg(short),
        "lanczos-14-hubbard-ring" => lanczos_14_hubbard_ring(short),
        "ftlm-12870" => ftlm_case("ftlm-12870", DENSE_BUDGET),
        "ftlm-free-12870" => ftlm_case("ftlm-free-12870", 7 * 12870 * 16),
        "davidson-kanamori" => davidson_kanamori(),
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
