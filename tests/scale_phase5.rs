//
// Project : RustED (风荷)
// File    : tests/scale_phase5.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the solve of twelve bath levels per spin by the Lanczos
//           impurity solver, written and not run
//

//! The case of about `1e7` states of the fifth segment. It is written
//! and not run: there is no reference at this size, and the time and
//! the memory it takes are not measured. Run it by hand when needed,
//! `cargo test --release --test scale_phase5 -- --ignored --nocapture`,
//! and record the seconds and the peak memory in `benches/log.md`.

use fir::complex::Complex;
use rusted::basis::{Factor, FactorId, Space, Spin};
use rusted::dense::Matrix;
use rusted::iterative::EigensolverOpts;
use rusted::ops::{Elem, Expr};
use rusted::solver::{BathMethod, ImpurityInput, LanczosSolver, SolverMode};

/// Twelve bath levels per spin: twenty-four bath modes and the
/// impurity, 26 modes and `2^26` states, the largest block of 2,944,656
/// states, `C(13, 6) C(13, 7)`. The levels carry the same hybridization
/// on `[-2, 2]`, the impurity is at half filling. There is no reference
/// at this size: what is checked is what the solver certifies, every
/// resolvent within the tolerance and the two routes to the Green's
/// function one function. A basis of 512 vectors on the largest block
/// holds 24.1 GB, more than the machine of the repository has free, and
/// whether 512 vectors certify at this size is not known: the case has
/// not been run.
#[test]
#[ignore = "written and not run: no reference at this size"]
fn twelve_bath_levels_are_solved() {
    let (beta, u, count) = (20.0, 4.0, 64);
    let levels: Vec<(f64, f64)> = (0..12)
        .map(|k| (-2.0 + 4.0 * (k as f64 + 0.5) / 12.0, 0.5))
        .collect();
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
    let modes = [FactorId::new(0), FactorId::new(1)];
    let star = vec![levels.clone(), levels];
    // a star bath given directly does not read the hybridization data
    let delta = vec![Matrix::zeros_shape(2, 2); count];
    let h_int = Expr::new(
        Complex::from(u),
        vec![Elem::Number(modes[0]), Elem::Number(modes[1])],
    );
    let input = ImpurityInput {
        omega: &[],
        eta: 0.0,
        bath: BathMethod::Star(&star),
        space: &space,
        modes: &modes,
        delta_iw: &delta,
        delta_tau: &[],
        taus: &[],
        grid: &[],
        beta,
        mu: u / 2.0,
        h_int,
        mode: SolverMode::Lanczos,
        ensemble: &[],
    };
    // the budgets of the dense allocations, 32 GiB for the basis
    let budget = 32 << 30;
    let solver = LanczosSolver {
        max_states: 1 << 18,
        krylov: 512,
        budget,
        lanczos: EigensolverOpts {
            budget,
            ..Default::default()
        },
        ..Default::default()
    };
    let clock = std::time::Instant::now();
    let (found, report) = solver.solve_with_report(&input).expect("the solution");
    let elapsed = clock.elapsed().as_secs_f64();
    eprintln!(
        "twelve bath levels: {elapsed:.2} s, {} states kept, {:.3e} left out, capped {}, max \
         residual {:.3e}, asymmetry {:.3e}, {} products, the occupations {:?}",
        report.kept,
        report.omitted,
        report.capped,
        report.max_residual,
        report.asymmetry,
        report.products,
        found.occupations
    );
    assert!(!report.capped);
    assert!(
        report.max_residual <= solver.tolerance,
        "{}",
        report.max_residual
    );
    assert!(report.asymmetry <= 1e-12, "{}", report.asymmetry);
    assert!(
        found.occupations.iter().all(|&n| (0.0..=1.0).contains(&n)),
        "{:?}",
        found.occupations
    );
}
