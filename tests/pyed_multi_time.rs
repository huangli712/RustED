//
// Project : RustED (风荷)
// File    : tests/pyed_multi_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Green's functions of two, three and four imaginary
//           times of a Hubbard atom with two bath sites against the
//           PyED exact diagonalization package
//

//! The reference `tests/fixtures/external/pyed_hubbard_atom_two_bathsites.json`
//! comes from `tools/external/pyed/build.sh`. The test is skipped when
//! the file is missing.

use std::fs;
use std::path::Path;

use std::slice::from_ref;

use serde::Deserialize;

use rusted::{
    BlockBasis, Charge, Complex, DiagOpts, Elem, Expr, Factor, FactorId, MultiTime, MultiTimeOpts,
    Sector, Space, Spin, ThermalState,
};

use rusted::diagonalize;

/// The tolerance of the comparison: the reference keeps 17 significant
/// digits and agrees with a direct evaluation of its definition.
const TOL: f64 = 1e-12;

/// The reference file: its metadata and its cases.
#[derive(Deserialize)]
struct Fixture {
    /// The metadata of the reference.
    meta: Meta,

    /// The cases.
    cases: Vec<Case>,
}

/// The metadata of the reference.
#[derive(Deserialize)]
struct Meta {
    /// The package the reference comes from.
    tool: String,

    /// The pinned commit of the package.
    commit: String,
}

/// One case: the parameters, the spectrum and the functions.
#[derive(Deserialize)]
struct Case {
    /// The name of the run.
    name: String,

    /// The repulsion of the atom.
    #[serde(rename = "U")]
    u: f64,

    /// The inverse temperature.
    beta: f64,

    /// The hybridization with the first bath site.
    v1: f64,

    /// The hybridization with the second bath site.
    v2: f64,

    /// The level of the first bath site.
    epsilon1: f64,

    /// The level of the second bath site.
    epsilon2: f64,

    /// The chemical potential of the atom.
    mu: f64,

    /// The sorted eigenvalues.
    spectrum: Vec<f64>,

    /// The partition function.
    partition_function: f64,

    /// The times of the single-particle function.
    tau_g: Vec<f64>,

    /// `g(tau) = -<T c(tau) c^dag(0)>` of the atom, `(Re, Im)`.
    g_tau: Vec<[f64; 2]>,

    /// The times of the multi-time functions.
    tau: Vec<f64>,

    /// The four-time function.
    g4: Function4,

    /// The three-time function.
    g3: Function3,
}

/// `<T c(t1) c^dag(t2) c(t3) c^dag(0)>` of the atom.
#[derive(Deserialize)]
struct Function4 {
    /// `(i, j, k, Re, Im)`: the indices of the times and the value.
    points: Vec<(usize, usize, usize, f64, f64)>,

    /// The largest distance to a direct evaluation of the definition.
    direct: f64,

    /// Without interaction, the largest distance to the product of
    /// Wick's theorem.
    wick: Option<f64>,
}

/// `<T c(t1) c^dag(t2) (c c^dag)(0)>` of the atom.
#[derive(Deserialize)]
struct Function3 {
    /// `(i, j, Re, Im)`: the indices of the times and the value.
    points: Vec<(usize, usize, f64, f64)>,

    /// The largest distance to a direct evaluation of the definition.
    direct: f64,
}

/// The Hubbard atom hybridizing with the two bath sites of the
/// benchmark of PyED, the mode `2 site + spin` with the spin 0 up and
/// the spin 1 down:
/// `-mu n_A + epsilon1 n_B + epsilon2 n_C + U n_up n_down +
/// V1 (c^dag_A c_B + h.c.) + V2 (c^dag_A c_C + h.c.)` for each spin.
fn model(case: &Case) -> (Space, Expr) {
    let mut factors = Vec::new();
    for site in 0..3 {
        for spin in [Spin::Up, Spin::Down] {
            factors.push(Factor::Fermion {
                site,
                orbital: 0,
                spin,
            });
        }
    }
    let space = Space::new(factors).expect("Space::new");
    let mode = |site: usize, spin: usize| FactorId::new(2 * site + spin);
    let occupation = |site: usize| {
        Expr::new(Complex::ONE, vec![Elem::Number(mode(site, 0))])
            + Expr::new(Complex::ONE, vec![Elem::Number(mode(site, 1))])
    };
    let real = |value: f64| Complex::new(value, 0.0);
    let mut h = occupation(0).scale(real(-case.mu));
    h = h + occupation(1).scale(real(case.epsilon1));
    h = h + occupation(2).scale(real(case.epsilon2));
    h = h + Expr::new(
        real(case.u),
        vec![Elem::Number(mode(0, 0)), Elem::Number(mode(0, 1))],
    );
    for (amplitude, bath) in [(case.v1, 1), (case.v2, 2)] {
        for spin in 0..2 {
            let (atom, site) = (mode(0, spin), mode(bath, spin));
            h =
                h + Expr::new(
                    real(amplitude),
                    vec![Elem::Create(atom), Elem::Annihilate(site)],
                ) + Expr::new(
                    real(amplitude),
                    vec![Elem::Create(site), Elem::Annihilate(atom)],
                );
        }
    }
    (space, h)
}

/// The largest distance of the values `found` to the values `expected`.
fn distance(found: &[Complex], expected: &[Complex]) -> f64 {
    found
        .iter()
        .zip(expected)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0, f64::max)
}

/// The annihilator of the atom with the spin up, the mode 0.
fn c() -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))])
}

/// The creation operator of the atom with the spin up, the mode 0.
fn cd() -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(0))])
}

/// Every function of every case is reproduced, and the spectrum and
/// the partition function with them.
#[test]
fn multi_time_functions_against_pyed() {
    let path = Path::new("tests/fixtures/external/pyed_hubbard_atom_two_bathsites.json");
    let Ok(text) = fs::read_to_string(path) else {
        eprintln!("skipped: {} is missing", path.display());
        return;
    };
    let fixture: Fixture = serde_json::from_str(&text).expect("the reference parses");
    assert_eq!(fixture.meta.tool, "pyed");
    assert_eq!(
        fixture.meta.commit,
        "248bd34aa1ba974dc77dad4d8004631fc83d5515"
    );

    for case in &fixture.cases {
        // the reference itself is consistent with the definition of its functions
        assert!(
            case.g4.direct < 1e-14,
            "{}: g4, {}",
            case.name,
            case.g4.direct
        );
        assert!(
            case.g3.direct < 1e-14,
            "{}: g3, {}",
            case.name,
            case.g3.direct
        );
        if let Some(wick) = case.g4.wick {
            assert!(wick < 1e-14, "{}: Wick, {}", case.name, wick);
        }

        let (space, h) = model(case);
        // the Hamiltonian conserves the spin projections
        let mut blocks = Vec::new();
        for up in 0..=3 {
            for down in 0..=3 {
                let sector =
                    Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector");
                blocks.push(BlockBasis::Fock(sector));
            }
        }
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");

        let mut spectrum: Vec<f64> = diag
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        spectrum.sort_by(f64::total_cmp);
        assert_eq!(spectrum.len(), case.spectrum.len());
        let found = spectrum
            .iter()
            .zip(&case.spectrum)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("{}: the spectrum {found:.3e}", case.name);
        assert!(found < 1e-10, "{}: the spectrum, {found}", case.name);

        let state = ThermalState::new(diag, case.beta).expect("thermal state");
        // the reference shifts the weights by the ground energy, as `ThermalState` does
        let found = (state.shifted_partition_function() - case.partition_function).abs()
            / case.partition_function;
        eprintln!("{}: the partition function {found:.3e}", case.name);
        assert!(
            found < 1e-12,
            "{}: the partition function, {found}",
            case.name
        );

        let opts = MultiTimeOpts::default();

        // `g(tau) = -<T c(tau) c^dag(0)>`
        let two = MultiTime::new(&state, &[c(), cd()], &opts).expect("multi");
        let points: Vec<&[f64]> = case.tau_g.iter().map(from_ref).collect();
        let found = two.tau(&points).expect("tau");
        let expected: Vec<Complex> = case
            .g_tau
            .iter()
            .map(|g| -Complex::new(g[0], g[1]))
            .collect();
        let found = distance(&found, &expected);
        eprintln!("{}: g(tau) {found:.3e}", case.name);
        assert!(found < TOL, "{}: g(tau), {found}", case.name);

        // `<T c(t1) c^dag(t2) (c c^dag)(0)>`
        let product = Expr::new(
            Complex::ONE,
            vec![
                Elem::Annihilate(FactorId::new(0)),
                Elem::Create(FactorId::new(0)),
            ],
        );
        let three = MultiTime::new(&state, &[c(), cd(), product], &opts).expect("multi");
        let points: Vec<Vec<f64>> = case
            .g3
            .points
            .iter()
            .map(|&(i, j, _, _)| vec![case.tau[i], case.tau[j]])
            .collect();
        let borrowed: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
        let found = three.tau(&borrowed).expect("tau");
        let expected: Vec<Complex> = case
            .g3
            .points
            .iter()
            .map(|p| Complex::new(p.2, p.3))
            .collect();
        let found = distance(&found, &expected);
        eprintln!("{}: G3 {found:.3e}", case.name);
        assert!(found < TOL, "{}: G3, {found}", case.name);

        // `<T c(t1) c^dag(t2) c(t3) c^dag(0)>`
        let four = MultiTime::new(&state, &[c(), cd(), c(), cd()], &opts).expect("multi");
        let points: Vec<Vec<f64>> = case
            .g4
            .points
            .iter()
            .map(|&(i, j, k, _, _)| vec![case.tau[i], case.tau[j], case.tau[k]])
            .collect();
        let borrowed: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
        let found = four.tau(&borrowed).expect("tau");
        let expected: Vec<Complex> = case
            .g4
            .points
            .iter()
            .map(|p| Complex::new(p.3, p.4))
            .collect();
        let found = distance(&found, &expected);
        eprintln!("{}: G4 {found:.3e}", case.name);
        assert!(found < TOL, "{}: G4, {found}", case.name);
    }
}
