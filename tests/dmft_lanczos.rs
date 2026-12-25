//
// Project : RustED (风荷)
// File    : tests/dmft_lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the finite-temperature Lanczos impurity solver against the full
//           spectrum, the mean-field loop and a dense diagonalization
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::math::{max_abs_diff, max_abs_diff_real};
use fir::toml::{Table, Value};

use rusted::basis::{Factor, FactorId, Space, Spin};
use rusted::dmft::DmftOpts;
use rusted::error::Error;
use rusted::impurity::{
    BathMethod, FullSpectrumSolver, ImpurityInput, ImpuritySolver, LanczosSolver, SolverMode,
};
use rusted::krylov::EigensolverOpts;
use rusted::ops::{Elem, Expr};

use rusted::dmft::{bethe_delta, bethe_dmft};
use rusted::greens::iomega;
use rusted::grid::uniform_grid;

/// `max |a - b|` over the matrices of the two lists.
fn away(a: &[DenseMat], b: &[DenseMat]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| max_abs_diff(x.as_slice(), y.as_slice()))
        .fold(0.0f64, f64::max)
}

/// The space of one orbital, `up` then `down`.
fn orbital() -> (Space, Vec<FactorId>) {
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
    let modes = vec![FactorId::new(0), FactorId::new(1)];
    (space, modes)
}

/// The single impurity Anderson model on the star bath of the `levels`,
/// each spin its own: `U n_up n_down - mu N`, the hybridization data hold
/// `count` empty matrices, a star bath given directly does not read them.
/// The bath adds two fermions per level: eight modes and 256 states for
/// three levels.
struct Model {
    space: Space,
    modes: Vec<FactorId>,
    delta: Vec<DenseMat>,
    star: Vec<Vec<(f64, f64)>>,
}

impl Model {
    /// The model at `beta` with `count` Matsubara points.
    fn new(levels: &[(f64, f64)], count: usize) -> Self {
        let (space, modes) = orbital();
        Model {
            space,
            modes,
            delta: vec![DenseMat::zeros_shape(2, 2); count],
            star: vec![levels.to_vec(), levels.to_vec()],
        }
    }

    /// The problem on the real frequencies `omega` with the `eta`, at
    /// `beta = 20`, `U = 4` and `mu = 2`.
    fn input<'a>(&'a self, omega: &'a [f64], eta: f64, beta: f64) -> ImpurityInput<'a> {
        ImpurityInput {
            omega,
            eta,
            bath: BathMethod::Star(&self.star),
            space: &self.space,
            modes: &self.modes,
            delta_iw: &self.delta,
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta,
            mu: 2.0,
            h_int: Expr::new(
                Complex::from(4.0),
                vec![Elem::Number(self.modes[0]), Elem::Number(self.modes[1])],
            ),
            mode: SolverMode::Lanczos,
            ensemble: &[],
        }
    }
}

/// With nothing left out, no cutoff and every state allowed, the solve is
/// the full spectrum, and every resolvent is certified. The eigenvectors
/// of the kept states are as accurate as the Lanczos search asks, `1e-10`
/// of a Ritz residual by default: with the search at `1e-12` every figure
/// is within `1e-12`, the plan's criterion; with the default search the
/// figures come out between `1e-13` and `1e-11` (the self-energy on the
/// real axis divides by `G`), within `1e-10`.
#[test]
fn the_full_spectrum_is_reproduced_when_nothing_is_left_out() {
    let (beta, count) = (20.0, 12);
    let levels = [(-1.0, 0.5), (0.3, 0.8), (1.2, 0.4)];
    let model = Model::new(&levels, count);
    let omega = uniform_grid(-4.0, 4.0, 21).expect("the grid");
    let eta = 0.1;
    let input = model.input(&omega, eta, beta);
    let full = FullSpectrumSolver.solve(&input).expect("the full spectrum");
    let exact = LanczosSolver {
        cutoff: 0.0,
        max_states: 256,
        lanczos: EigensolverOpts {
            tolerance: 1e-12,
            ..Default::default()
        },
        ..Default::default()
    };
    let default_search = LanczosSolver {
        cutoff: 0.0,
        max_states: 256,
        ..Default::default()
    };
    let (found, report) = exact.solve_with_report(&input).expect("the solution");
    let figures = |found: &rusted::impurity::ImpurityOutput| {
        [
            ("g_iw", away(&found.g_iw, &full.g_iw)),
            ("sigma_iw", away(&found.sigma_iw, &full.sigma_iw)),
            ("g_omega", away(&found.g_omega, &full.g_omega)),
            ("a_omega", away(&found.a_omega, &full.a_omega)),
            ("sigma_omega", away(&found.sigma_omega, &full.sigma_omega)),
            (
                "occupations",
                max_abs_diff_real(&found.occupations, &full.occupations),
            ),
        ]
    };
    for (label, gap) in figures(&found) {
        eprintln!("search at 1e-12, {label} {gap:.3e}");
        assert!(gap <= 1e-12, "{label} {gap:.3e}");
    }
    // the default search of the kept states, `1e-10` of a Ritz residual
    let found = default_search.solve(&input).expect("the solution");
    for (label, gap) in figures(&found) {
        eprintln!("default search, {label} {gap:.3e}");
        assert!(gap <= 1e-10, "{label} {gap:.3e}");
    }
    assert_eq!(report.kept, 256);
    assert_eq!(report.omitted, 0.0);
    assert!(!report.capped);
    assert!(
        report.max_residual <= exact.tolerance,
        "{}",
        report.max_residual
    );
    assert!(report.asymmetry <= 1e-12, "{}", report.asymmetry);
    assert!(report.products > 0);
    eprintln!(
        "kept {}, max residual {:.3e}, asymmetry {:.3e}, products {}",
        report.kept, report.max_residual, report.asymmetry, report.products
    );
}

/// The settings of the mean-field loop: the tolerance `1e-10`, the mixing
/// `0.5`.
fn opts() -> DmftOpts {
    DmftOpts {
        max_iter: 200,
        tolerance: 1e-10,
        mixing: 0.5,
        memory: 0,
    }
}

/// The non-interacting Weiss field of the Bethe lattice of `t = 1` on
/// `orbitals` identical diagonal entries.
fn weiss(u: f64, beta: f64, n: usize, orbitals: usize) -> Vec<DenseMat> {
    (0..n)
        .map(|k| {
            let z = Complex::new(0.0, iomega(beta, k as i64));
            let mut matrix = DenseMat::zeros_shape(orbitals, orbitals);
            for a in 0..orbitals {
                matrix.set(a, a, bethe_delta(z, u / 2.0, 1.0));
            }
            matrix
        })
        .collect()
}

/// The mean-field loop with the Lanczos solver ends where the loop with
/// the full spectrum ends, at the settings of `tests/dmft_bethe.rs`: the
/// Hubbard impurity at `U = 2` on a finite bath of three levels per spin,
/// `beta = 15`, the default options of the solver. It keeps 12 states at
/// the first Weiss field, the occupation of the impurity `0.4705222296`
/// against `0.4705222297` by the full spectrum. The loop takes the same
/// 33 iterations, the occupations are one half and the Green's functions
/// of the last steps agree within `1e-6`.
#[test]
fn the_mean_field_loop_ends_where_the_full_spectrum_ends() {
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
    let modes = [FactorId::new(0), FactorId::new(1)];
    let delta = weiss(u, beta, n, 2);
    let grid = uniform_grid(-2.0, 2.0, levels).expect("uniform_grid");
    let h_int = Expr::new(
        Complex::from(u),
        vec![Elem::Number(modes[0]), Elem::Number(modes[1])],
    );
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
        mu: u / 2.0,
        h_int,
        mode: SolverMode::Lanczos,
        ensemble: &[],
    };
    let full = bethe_dmft(&input, 1.0, &FullSpectrumSolver, &opts()).expect("bethe_dmft");
    let solver = LanczosSolver::default();
    let by_lanczos = bethe_dmft(&input, 1.0, &solver, &opts()).expect("bethe_dmft");
    let iterations = full.steps.len();
    let found = by_lanczos.steps.last().expect("a step");
    let full = full.steps.last().expect("a step");
    eprintln!(
        "{} iterations by Lanczos, {iterations} by the full spectrum; residual {:.3e}",
        by_lanczos.steps.len(),
        found.residual
    );
    assert!(by_lanczos.converged);
    assert!(found.residual <= opts().tolerance, "{}", found.residual);
    assert!(max_abs_diff_real(&found.occupations, &full.occupations) <= 1e-6);
    for occupation in &found.occupations {
        assert!((occupation - 0.5).abs() <= 1e-6, "{occupation}");
    }
    let gap = away(&found.g, &full.g);
    eprintln!("the Green's functions of the last steps {gap:.3e}");
    assert!(gap <= 1e-6, "{gap:.3e}");
}

/// Through the public interface: a basis of two vectors certifies no
/// resolvent of the eight-mode model, and no state is refused.
#[test]
fn what_cannot_be_solved_is_refused() {
    let levels = [(-1.0, 0.5), (0.3, 0.8), (1.2, 0.4)];
    let model = Model::new(&levels, 4);
    let input = model.input(&[], 0.0, 20.0);
    let refused = LanczosSolver {
        krylov: 2,
        ..Default::default()
    }
    .solve(&input)
    .expect_err("not converged");
    assert!(matches!(refused, Error::NotConverged { .. }), "{refused}");
    let refused = LanczosSolver {
        max_states: 0,
        ..Default::default()
    }
    .solve(&input)
    .expect_err("refused");
    assert!(matches!(refused, Error::InvalidInput(_)), "{refused}");
}

/// The value of the key `name` of the table of a fixture.
fn entry<'a>(table: &'a Table, name: &str) -> &'a Value {
    table.get(name).expect("the key of the fixture")
}

/// The value at the `path` of the table of a fixture, its keys one after
/// the other.
fn along<'a>(table: &'a Table, path: &[&str]) -> &'a Value {
    table.lookup(path).expect("the keys of the fixture")
}

/// The items of the list `value`.
fn list(value: &Value) -> &[Value] {
    match value {
        Value::Array(items) => items,
        other => panic!("a list, not {}", other.type_name()),
    }
}

/// The number `value`, a float or an integer.
fn number(value: &Value) -> f64 {
    match value {
        Value::Float(found) => *found,
        Value::Integer(found) => *found as f64,
        other => panic!("a number, not {}", other.type_name()),
    }
}

/// The non-negative integer `value`.
fn whole(value: &Value) -> usize {
    match value {
        Value::Integer(found) if *found >= 0 => *found as usize,
        other => panic!("a non-negative integer, not {}", other.type_name()),
    }
}

/// The scale case of the fixture `name`: the single impurity Anderson
/// model it describes, the model and its reference read from the file,
/// solved on a basis of `krylov` vectors, against the Green's function
/// and the occupations of the fixture, within `1e-8`. The states the
/// solver keeps are those above the cutoff of the fixture, a subset of
/// the origins of the reference: the weights are taken relative to the
/// sum `Z_0` of the lowest states of the blocks, a little above the
/// ground state.
fn scale_case(name: &str, krylov: usize) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let text = std::fs::read_to_string(format!("{path}{name}")).expect("the fixture");
    let fixture = fir::toml::parse(&text).expect("the TOML");
    let levels: Vec<(f64, f64)> = list(along(&fixture, &["model", "levels"]))
        .iter()
        .map(|level| (number(&list(level)[0]), number(&list(level)[1])))
        .collect();
    let (beta, u, mu) = (
        number(along(&fixture, &["model", "beta"])),
        number(along(&fixture, &["model", "u"])),
        number(along(&fixture, &["model", "mu"])),
    );
    let count = whole(entry(&fixture, "points"));
    let model = Model::new(&levels, count);
    let mut input = model.input(&[], 0.0, beta);
    input.mu = mu;
    input.h_int = Expr::new(
        Complex::from(u),
        vec![Elem::Number(model.modes[0]), Elem::Number(model.modes[1])],
    );
    let solver = LanczosSolver {
        cutoff: number(entry(&fixture, "threshold")),
        max_states: 1 << 18,
        krylov,
        ..Default::default()
    };
    let clock = std::time::Instant::now();
    let (found, report) = solver.solve_with_report(&input).expect("the solution");
    let elapsed = clock.elapsed().as_secs_f64();

    // the diagonal in the spin: the reference and the off-diagonal entries
    let reference: Vec<[Complex; 2]> = (0..count)
        .map(|k| {
            std::array::from_fn(|a| {
                let g_iw = list(entry(&fixture, "g_iw"));
                let cell = list(&list(&g_iw[2 * k + a])[a]);
                Complex::new(number(&cell[0]), number(&cell[1]))
            })
        })
        .collect();
    let green = found
        .g_iw
        .iter()
        .zip(&reference)
        .map(|(matrix, point)| {
            (0..2)
                .map(|a| (matrix.get(a, a) - point[a]).abs())
                .fold(0.0f64, f64::max)
        })
        .fold(0.0f64, f64::max);
    let off = found
        .g_iw
        .iter()
        .map(|matrix| (matrix.get(0, 1) + matrix.get(1, 0)).abs())
        .fold(0.0f64, f64::max);
    let number = (0..2)
        .map(|a| (found.occupations[a] - number(&list(entry(&fixture, "occupations"))[a])).abs())
        .fold(0.0f64, f64::max);
    let origins = whole(entry(&fixture, "origins"));
    eprintln!(
        "{name}: {elapsed:.2} s, {} states kept for {origins} origins in the reference, \
{:.3e} left out, capped {}, max residual {:.3e}, asymmetry {:.3e}, {} products; \
the Green's function {green:.3e}, the off-diagonal {off:.3e}, the occupations {number:.3e}",
        report.kept,
        report.omitted,
        report.capped,
        report.max_residual,
        report.asymmetry,
        report.products,
    );
    assert!(green <= 1e-8, "{green:.3e}");
    assert!(off <= 1e-10, "{off:.3e}");
    assert!(number <= 1e-8, "{number:.3e}");
    assert!(!report.capped);
    assert!(
        report.max_residual <= solver.tolerance,
        "{}",
        report.max_residual
    );
}

/// Six bath levels per spin: twelve bath modes and the impurity, 16,384
/// states in the sectors of the particle numbers, the largest of 1,225
/// states. `tests/fixtures/dmft_lanczos_six.toml` is the Green's
/// function of the model by dense linear algebra over the states of
/// weight at least `1e-10`. The resolvents need a basis of 400 vectors
/// to be certified at `1e-10`: with the 200 of the default the worst
/// residual stays at `8.6e-7`. About ten minutes: run in release.
#[test]
#[ignore = "about ten minutes, run in release"]
fn six_bath_levels_agree_with_the_dense_diagonalization() {
    scale_case("dmft_lanczos_six.toml", 400);
}

/// Eight bath levels per spin: sixteen bath modes and the impurity,
/// 262,144 states in the sectors of the particle numbers, the largest of
/// 15,876 states, the cluster of nine levels of Liebsch and Ishida.
/// `tests/fixtures/dmft_lanczos.toml` is the Green's function of the
/// model by dense linear algebra over the states of weight at least
/// `1e-10`, in two hours; the solver needs a basis of 512 vectors there.
/// About three quarters of an hour: run in release.
#[test]
#[ignore = "about an hour, run in release"]
fn eight_bath_levels_agree_with_the_dense_diagonalization() {
    scale_case("dmft_lanczos.toml", 512);
}
