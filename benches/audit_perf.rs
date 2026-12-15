//
// Project : RustED (风荷)
// File    : benches/audit_perf.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : time and peak memory of the entries the audit of
//           2026-12-05 flagged, before and after their changes
//

//! Run one case per process, for instance
//! `cargo bench --bench audit_perf -- p4-tau-6`. Every measurement
//! prints one line: the case, the stage, the seconds and the peak
//! resident set of the process so far in KiB. The cases:
//! `p1-eigh-<real|complex>-<D>`, the eigendecomposition of a random
//! Hermitian matrix of order `D`; `p2-dmft-<nb>`, the full-spectrum
//! impurity solver on two orbitals with `nb` bath levels per mode;
//! `p3-projected-<L>`, the Hamiltonian of the `L`-site Hubbard chain on
//! the spin-zero projected block of its half-filled sector; `p4-tau-<L>`,
//! one channel of the `L`-site Hubbard chain and 1001 points of
//! `G(tau)`; `p5-kernels-<L>-<c>`, the same Lehmann representation with
//! `c` channels, the second one unconnected; `p6-expectation-<D>`, the
//! expectations of two diagonal operators on one block of `D` states;
//! `p7-steps-<D>-<n>`, an evolution of `n` distinct steps on `D` states
//! with one tracked mode; `p8-observables-<D>-<n>-<k>`, the same with
//! `k` scalar observables.

use std::env::args;
use std::fs::read_to_string;
use std::hint::black_box;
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
use rusted::blocks::Projection;
use rusted::dense::Matrix;
use rusted::diagonalization::DiagOpts;
use rusted::diagonalization::ThermalState;
use rusted::greens::LehmannOpts;
use rusted::ops::Elem;
use rusted::ops::Expr;
use rusted::realtime::EvolutionOpts;
use rusted::realtime::OperatorEvolution;
use rusted::realtime::TrackSpec;
use rusted::solver::BathMethod;
use rusted::solver::FullSpectrumSolver;
use rusted::solver::ImpurityInput;
use rusted::solver::ImpuritySolver;
use rusted::solver::SolverMode;

use rusted::dense::eigh;
use rusted::diagonalization::diagonalize;
use rusted::greens::iomega;
use rusted::greens::lehmann_single;
use rusted::models::hubbard_chain;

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

/// The number of the case name.
fn number(word: &str) -> usize {
    word.parse().expect("a number in the case name")
}

/// `p1`: `eigh` on a random Hermitian matrix of the `order`.
fn p1(kind: &str, order: usize) {
    let mut rng = Rng(2026_1205);
    let a = hermitian(order, kind == "real", &mut rng);
    let case = format!("p1-eigh-{kind}-{order}");
    let start = Instant::now();
    let (_, vectors) = eigh(&a).expect("eigh");
    report(&case, "eigh", start.elapsed());
    black_box(vectors);
}

/// `p2`: the full-spectrum solver on two orbitals with `nb` bath
/// levels per mode, half filled at `U = 4`.
fn p2(nb: usize) {
    let (beta, n, mu, u) = (10.0, 32, 2.0, 4.0);
    let mut factors = Vec::new();
    for orbital in 0..2 {
        for spin in [Spin::Up, Spin::Down] {
            factors.push(Factor::Fermion {
                site: 0,
                orbital,
                spin,
            });
        }
    }
    let space = Space::new(factors).expect("Space::new");
    let modes: Vec<FactorId> = (0..4).map(FactorId::new).collect();
    let h_int = (0..2).fold(Expr::from_terms(Vec::new()), |h, orbital| {
        let (up, down) = (FactorId::new(2 * orbital), FactorId::new(2 * orbital + 1));
        h + Expr::new(Complex::from(u), vec![Elem::Number(up), Elem::Number(down)])
    });
    // `nb` bath levels per mode on the energy grid of the fit
    let grid: Vec<f64> = (0..nb)
        .map(|k| -2.0 + 4.0 * (k as f64 + 0.5) / nb as f64)
        .collect();
    let weight = 0.5 / nb as f64;
    let delta: Vec<Matrix> = (0..n)
        .map(|k| {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            let sum = grid.iter().fold(Complex::ZERO, |sum, &eps| {
                sum + Complex::from(weight) / (z - Complex::from(eps))
            });
            let mut matrix = Matrix::zeros_shape(4, 4);
            for a in 0..4 {
                matrix.set(a, a, sum);
            }
            matrix
        })
        .collect();
    let input = ImpurityInput {
        omega: &[],
        eta: 0.0,
        bath: BathMethod::Grid,
        space: &space,
        modes: &modes,
        delta_iw: &delta,
        delta_tau: &[],
        taus: &[],
        grid: &grid,
        beta,
        mu,
        h_int,
        mode: SolverMode::FullSpectrum,
        ensemble: &[],
    };
    let case = format!("p2-dmft-{nb}");
    let start = Instant::now();
    let output = FullSpectrumSolver.solve(&input);
    report(&case, "solve", start.elapsed());
    match output {
        Ok(output) => {
            let levels: Vec<usize> = output
                .baths
                .iter()
                .map(|bath| bath.as_ref().map_or(0, |chain| chain.energies.len()))
                .collect();
            eprintln!("bath levels per mode: {levels:?}");
            eprintln!("occupations: {:?}", output.occupations);
        }
        Err(error) => eprintln!("{case}: {error}"),
    }
}

/// `p3`: the Hamiltonian on the projected block `N_up = sites / 2` of
/// the half-filled sector of the `sites`-site Hubbard chain.
fn p3(sites: usize) {
    let model = hubbard_chain(sites, 1.0, 4.0, 2.0).expect("model");
    let up = sites / 2;
    let full = Sector::new(&model.space, &[Charge::NFermion(sites)]).expect("sector");
    let part =
        Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(sites - up)]).expect("sector");
    let mut transform = Matrix::zeros_shape(full.len(), part.len());
    for (k, &state) in part.states().iter().enumerate() {
        let row = full.position(state).expect("a state of the sector");
        transform.set(row, k, Complex::ONE);
    }
    let block = BlockBasis::Projected(Projection::new(full, transform).expect("projection"));
    let case = format!("p3-projected-{sites}");
    let start = Instant::now();
    let dense = model
        .hamiltonian
        .assemble_projected(&model.space, &block, &block, 0.0)
        .expect("assemble_projected");
    report(&case, "assemble_projected", start.elapsed());
    eprintln!(
        "block {} x {}, the dense block of the sector {} bytes",
        dense.nrows(),
        dense.ncols(),
        block.sector().len() * block.sector().len() * 16
    );
}

/// The thermal state at `beta = 10` of the `sites`-site Hubbard chain
/// on the sectors of `N_up` and `N_down`, the case `case`.
fn chain_state(sites: usize, case: &str) -> ThermalState {
    let model = hubbard_chain(sites, 1.0, 4.0, 2.0).expect("model");
    let mut blocks = Vec::new();
    for up in 0..=sites {
        for down in 0..=sites {
            blocks.push(BlockBasis::Fock(
                Sector::new(&model.space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
            ));
        }
    }
    let start = Instant::now();
    let diag = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts::default(),
    )
    .expect("diagonalize");
    report(case, "diagonalize", start.elapsed());
    ThermalState::new(diag, 10.0).expect("thermal state")
}

/// `p4`: one channel of the `sites`-site Hubbard chain and 1001 points
/// of `G(tau)`.
fn p4(sites: usize) {
    let case = format!("p4-tau-{sites}");
    let state = chain_state(sites, &case);
    let start = Instant::now();
    let lehmann = lehmann_single(
        &state,
        LehmannOpts {
            channels: vec![(FactorId::new(0), FactorId::new(0))],
            ..LehmannOpts::default()
        },
    )
    .expect("lehmann");
    report(&case, "lehmann", start.elapsed());
    let grid: Vec<f64> = (0..=1000).map(|k| 10.0 * k as f64 / 1000.0).collect();
    let start = Instant::now();
    let g = lehmann.tau(0, 0, &grid).expect("tau");
    report(&case, "tau-1001", start.elapsed());
    eprintln!("G(0+) = {:.9}, G(beta) = {:.9}", g[0].re, g[1000].re);
}

/// `p5`: the Lehmann representation of `count` channels of the
/// `sites`-site Hubbard chain, the second one between the two spins,
/// which the Hamiltonian does not connect.
fn p5(sites: usize, count: usize) {
    let case = format!("p5-kernels-{sites}-{count}");
    let state = chain_state(sites, &case);
    let mut channels = vec![(FactorId::new(0), FactorId::new(0))];
    if count == 2 {
        channels.push((FactorId::new(0), FactorId::new(1)));
    }
    let start = Instant::now();
    let lehmann = lehmann_single(
        &state,
        LehmannOpts {
            channels,
            ..LehmannOpts::default()
        },
    )
    .expect("lehmann");
    report(&case, "lehmann", start.elapsed());
    // every channel is evaluated, as the impurity solver does: the
    // kernels of a channel a pair does not connect are never read
    // otherwise, and pages never read stay out of the resident set
    let grid: Vec<f64> = (0..=100).map(|k| 10.0 * k as f64 / 100.0).collect();
    let start = Instant::now();
    for b in 0..count {
        let g = lehmann.tau(0, b, &grid).expect("tau");
        eprintln!("G_0{b}(0+) = {:?}", g[0]);
    }
    report(&case, "tau-per-channel", start.elapsed());
    black_box(lehmann);
}

/// `p6`: the expectations of two diagonal operators, a number and a
/// pair of numbers, on one block of the `order` states of spinless
/// fermions with a random Hamiltonian.
fn p6(order: usize) {
    let space = fermions(usize::try_from(order.ilog2()).expect("a power of two"));
    let all = Sector::new(&space, &[]).expect("sector");
    let mut rng = Rng(2026_1205);
    let mut a = Matrix::zeros(order);
    for i in 0..order {
        a.set(i, i, Complex::from(rng.next() - 0.5));
        for j in i + 1..order {
            if rng.next() < 0.2 {
                let value = Complex::from(rng.next() - 0.5);
                a.set(i, j, value);
                a.set(j, i, value);
            }
        }
    }
    let h = Expr::from_dense_matrix(&space, &all, &a).expect("import");
    let case = format!("p6-expectation-{order}");
    let start = Instant::now();
    let diag = diagonalize(&h, &space, &[BlockBasis::Fock(all)], &DiagOpts::default())
        .expect("diagonalize");
    report(&case, "diagonalize", start.elapsed());
    let state = ThermalState::new(diag, 10.0).expect("thermal state");
    let (one, two) = (FactorId::new(0), FactorId::new(1));
    for (stage, ops) in [
        ("number", vec![Elem::Number(one)]),
        ("pair", vec![Elem::Number(one), Elem::Number(two)]),
    ] {
        let op = Expr::new(Complex::ONE, ops);
        let start = Instant::now();
        let value = state.expectation(&op).expect("expectation");
        report(&case, stage, start.elapsed());
        eprintln!("<{stage}> = {value}");
    }
}

/// `p7`, `p8`: the evolution of `steps` distinct random step
/// Hamiltonians on the `order` states of spinless fermions, one tracked
/// mode and `count` scalar observables.
fn evolution(case: &str, order: usize, steps: usize, count: usize) {
    let space = fermions(usize::try_from(order.ilog2()).expect("a power of two"));
    let mut rng = Rng(2026_1205);
    let h0 = hermitian(order, false, &mut rng);
    let h_steps: Vec<Matrix> = (0..steps)
        .map(|_| hermitian(order, false, &mut rng))
        .collect();
    let observables: Vec<Matrix> = (0..count)
        .map(|_| hermitian(order, false, &mut rng))
        .collect();
    let modes = [FactorId::new(0)];
    let tracked = TrackSpec {
        modes: &modes,
        observables: &observables,
    };
    let start = Instant::now();
    let evo = OperatorEvolution::piecewise_matrices(
        &h0,
        &h_steps,
        &space,
        tracked,
        &EvolutionOpts::new(0.01, 5.0),
    )
    .expect("evolution");
    report(case, "evolution", start.elapsed());
    eprintln!(
        "history {} B, working matrices {} B, {} observables",
        evo.history_bytes(),
        evo.workspace_bytes(),
        evo.n_observables()
    );
    black_box(evo);
}

fn main() {
    let case = args().nth(1).expect(
        "a case: p1-eigh-<kind>-<D>, p2-dmft-<nb>, p3-projected-<L>, p4-tau-<L>, \
         p5-kernels-<L>-<c>, p6-expectation-<D>, p7-steps-<D>-<n>, p8-observables-<D>-<n>-<k>",
    );
    let parts: Vec<&str> = case.split('-').collect();
    match parts.as_slice() {
        ["p1", "eigh", kind, order] => p1(kind, number(order)),
        ["p2", "dmft", nb] => p2(number(nb)),
        ["p3", "projected", sites] => p3(number(sites)),
        ["p4", "tau", sites] => p4(number(sites)),
        ["p5", "kernels", sites, count] => p5(number(sites), number(count)),
        ["p6", "expectation", order] => p6(number(order)),
        ["p7", "steps", order, steps] => evolution(&case, number(order), number(steps), 0),
        ["p8", "observables", order, steps, count] => {
            evolution(&case, number(order), number(steps), number(count));
        }
        _ => panic!("unknown case {case}"),
    }
}
