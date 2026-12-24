//
// Project : RustED (风荷)
// File    : examples/bethe_dmft.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical mean-field loop for the Hubbard model on the
//           Bethe lattice, with a finite bath and the full-spectrum
//           solver
//

//! The single-band Hubbard model on the Bethe lattice at half filling:
//! the loop starts from the non-interacting Weiss field, solves the
//! impurity on a finite bath at every iteration and updates the Weiss
//! field to `t^2 G`. The iterations and, of the last one, the Green's
//! function, the self-energy and the Weiss field are printed as text.
//!
//! Run it in release: `cargo run --release --example bethe_dmft`.

use fir::complex::Complex;

use rusted::basis::{Factor, FactorId, Space, Spin};
use rusted::dense::Matrix;
use rusted::dmft::DmftOpts;
use rusted::impurity::{BathMethod, FullSpectrumSolver, ImpurityInput, SolverMode};
use rusted::ops::{Elem, Expr};

use rusted::dmft::{bethe_delta, bethe_dmft};
use rusted::greens::iomega;
use rusted::grid::uniform_grid;

fn main() {
    // the model: `U = 3 t`, half filling, three bath levels per spin
    let (u, t, beta, n) = (3.0, 1.0, 20.0, 64);
    let mu = u / 2.0;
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
    // the non-interacting Weiss field of the Bethe lattice
    let delta: Vec<Matrix> = (0..n)
        .map(|k| {
            let mut matrix = Matrix::zeros_shape(2, 2);
            let z = Complex::new(0.0, iomega(beta, k as i64));
            for a in 0..2 {
                matrix.set(a, a, bethe_delta(z, mu, t));
            }
            matrix
        })
        .collect();
    let grid = uniform_grid(-2.0 * t, 2.0 * t, 3).expect("uniform_grid");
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
        mu,
        h_int,
        mode: SolverMode::FullSpectrum,
        ensemble: &[],
    };
    let opts = DmftOpts {
        max_iter: 60,
        tolerance: 1e-8,
        mixing: 0.5,
        memory: 0,
    };
    let history = bethe_dmft(&input, t, &FullSpectrumSolver, &opts).expect("bethe_dmft");
    for (k, step) in history.steps.iter().enumerate() {
        println!(
            "iteration {k}: residual {:.3e}, bath {:.3e}, occupations {:.6} {:.6}",
            step.residual, step.bath, step.occupations[0], step.occupations[1]
        );
    }
    println!(
        "{} after {} iterations",
        if history.converged {
            "converged"
        } else {
            "not converged"
        },
        history.steps.len()
    );
    if let Some(last) = history.steps.last() {
        let g = &last.g;
        let sigma = &last.sigma;
        let weiss = &last.new_weiss;
        println!(
            "# matsubara: index, i omega_n, the up-spin element of G, Sigma and the Weiss field of the next iteration, real and imaginary parts"
        );
        for (k, ((g, sigma), weiss)) in g.iter().zip(sigma.iter()).zip(weiss.iter()).enumerate() {
            let (g, sigma, weiss) = (g.get(0, 0), sigma.get(0, 0), weiss.get(0, 0));
            println!(
                "matsubara {k} {:.15e} {:.15e} {:.15e} {:.15e} {:.15e} {:.15e} {:.15e}",
                iomega(beta, k as i64),
                g.re,
                g.im,
                sigma.re,
                sigma.im,
                weiss.re,
                weiss.im
            );
        }
    }
}
