//
// Project : RustED (风荷)
// File    : tests/dmft_bethe.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop on the Bethe lattice with a
//           finite bath, against the analytic solution
//

use fir::complex::Complex;
use rusted::{
    BathMethod, DmftOpts, DmftStep, Elem, Expr, Factor, FactorId, FullSpectrum, ImpurityInput,
    Matrices, Matrix, SolverMode, Space, Spin,
};

use rusted::{bethe_delta, bethe_dmft, bethe_g, constant, iomega, uniform_grid};

/// The settings of the loop: the tolerance `1e-10`, the mixing `0.5`.
fn opts() -> DmftOpts {
    DmftOpts {
        max_iter: 200,
        tolerance: 1e-10,
        mixing: 0.5,
        memory: 0,
    }
}

/// The matrices of a record.
fn matrices(record: &Matrices) -> Vec<Matrix> {
    (0..record.real.len())
        .map(|n| {
            let mut matrix = Matrix::zeros_shape(record.real[n].len(), record.real[n].len());
            for (a, row) in record.real[n].iter().enumerate() {
                for (b, &re) in row.iter().enumerate() {
                    matrix.set(a, b, Complex::new(re, record.imag[n][a][b]));
                }
            }
            matrix
        })
        .collect()
}

/// `max |a - b| / (1 + |b|)` over the matrices.
fn distance(a: &[Matrix], b: &[Matrix]) -> f64 {
    let mut largest = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        for i in 0..x.nrows() {
            for j in 0..x.ncols() {
                let change = (x.get(i, j) - y.get(i, j)).abs() / (1.0 + y.get(i, j).abs());
                largest = largest.max(change);
            }
        }
    }
    largest
}

/// The non-interacting Weiss field of the Bethe lattice of `t = 1` on
/// `orbitals` identical diagonal entries.
fn weiss(u: f64, beta: f64, n: usize, orbitals: usize) -> Vec<Matrix> {
    (0..n)
        .map(|k| {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            let mut matrix = Matrix::zeros_shape(orbitals, orbitals);
            for a in 0..orbitals {
                matrix.set(a, a, bethe_delta(z, u / 2.0, 1.0));
            }
            matrix
        })
        .collect()
}

/// The non-interacting Green's function of the Bethe lattice on the
/// Matsubara indices of `beta`.
fn exact(u: f64, beta: f64, n: usize, orbitals: usize) -> Vec<Matrix> {
    (0..n)
        .map(|k| {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            let mut matrix = Matrix::zeros_shape(orbitals, orbitals);
            for a in 0..orbitals {
                matrix.set(a, a, bethe_g(z, u / 2.0, 1.0));
            }
            matrix
        })
        .collect()
}

/// The last iteration of the loop, reported.
fn report<'a>(label: &str, history: &'a [DmftStep]) -> &'a DmftStep {
    let last = history.last().expect("a step");
    eprintln!(
        "{label}: {} iterations, residual {:.3e}, bath {:.3e}, occupations {:.6}",
        history.len(),
        last.residual,
        last.bath,
        last.occupations
            .iter()
            .map(|n| format!("{n:.6}"))
            .collect::<Vec<String>>()
            .join(" ")
    );
    last
}

/// Without interaction the spin resolves away: a spinless mode on a
/// finite bath of three levels ends the loop at the non-interacting
/// solution up to the discretization of the bath.
#[test]
fn the_loop_without_interaction_ends_at_the_non_interacting_solution() {
    let (u, beta, n, levels) = (0.0, 15.0, 32, 3);
    let space = Space::new(vec![Factor::Fermion {
        site: 0,
        orbital: 0,
        spin: Spin::Up,
    }])
    .expect("Space::new");
    let ids = [FactorId::new(0)];
    let delta = weiss(u, beta, n, 1);
    let grid = uniform_grid(-2.0, 2.0, levels).expect("uniform_grid");
    let input = ImpurityInput {
        omega: &[],
        eta: 0.0,
        bath: BathMethod::Grid,
        space: &space,
        modes: &ids,
        delta_iw: &delta,
        delta_tau: &[],
        taus: &[],
        grid: &grid,
        beta,
        mu: 0.0,
        h_int: constant(Complex::ZERO),
        mode: SolverMode::Spectrum,
        ensemble: &[],
    };
    let history = bethe_dmft(&input, 1.0, &FullSpectrum, &opts()).expect("bethe_dmft");
    let last = report("U = 0, spinless", &history.steps);
    let away = distance(&matrices(&last.g), &exact(u, beta, n, 1));
    eprintln!("distance to the analytic Green's function {away:.3e}");
    assert!(history.converged);
    assert!(last.residual <= opts().tolerance, "{}", last.residual);
    // a semicircle on three levels
    assert!(last.bath < 0.25, "{}", last.bath);
    assert!(away < 0.2, "{away}");
}

/// The loop with a finite bath of three levels per spin for the Hubbard
/// model at half filling: the Weiss field stops changing within the
/// tolerance, the bath discretization keeps its residual and the
/// occupations stay at one half.
#[test]
fn the_loop_with_a_finite_bath_converges() {
    let (u, beta, n, levels) = (2.0, 15.0, 32, 3);
    let space = Space::new(vec![
        Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        },
        Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Down,
        },
    ])
    .expect("Space::new");
    let ids = [FactorId::new(0), FactorId::new(1)];
    let delta = weiss(u, beta, n, 2);
    let grid = uniform_grid(-2.0, 2.0, levels).expect("uniform_grid");
    let h_int = Expr::new(
        Complex::from(u),
        vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
    );
    let input = ImpurityInput {
        omega: &[],
        eta: 0.0,
        bath: BathMethod::Grid,
        space: &space,
        modes: &ids,
        delta_iw: &delta,
        delta_tau: &[],
        taus: &[],
        grid: &grid,
        beta,
        mu: u / 2.0,
        h_int,
        mode: SolverMode::Spectrum,
        ensemble: &[],
    };
    let history = bethe_dmft(&input, 1.0, &FullSpectrum, &opts()).expect("bethe_dmft");
    let last = report("U = 2", &history.steps);
    assert!(history.converged);
    assert!(last.residual <= opts().tolerance, "{}", last.residual);
    assert!(last.bath < 0.25, "{}", last.bath);
    for occupation in &last.occupations {
        assert!((occupation - 0.5).abs() < 1e-6, "{occupation}");
    }
}
