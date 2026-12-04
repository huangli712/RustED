//
// Project : RustED (风荷)
// File    : tests/pomerol_pairing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the normal and the anomalous single-particle Green's
//           functions of a Hubbard atom with a pairing term against the
//           Pomerol exact diagonalization package
//

//! The reference `tests/fixtures/external/pomerol_pairing.json` comes
//! from `tools/external/pomerol/build.sh pairing`. The test is skipped
//! when the file is missing.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use rusted::{
    AnomalousOpts, BlockBasis, Complex, DiagOpts, Elem, Expr, Factor, FactorId, LehmannOpts,
    Sector, Space, Spin, ThermalState,
};

use rusted::{anomalous_single, diagonalize, lehmann_single};

/// The tolerance of the comparison: the reference keeps 17 significant
/// digits and does not depend on its pole resolution.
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

/// One case: the parameters and the functions.
#[derive(Deserialize)]
struct Case {
    /// The name of the run.
    name: String,

    /// The repulsion.
    #[serde(rename = "U")]
    u: f64,

    /// The chemical potential.
    mu: f64,

    /// The pairing amplitude.
    #[serde(rename = "Delta")]
    delta: f64,

    /// The inverse temperature.
    beta: f64,

    /// The smallest Matsubara index of the tables.
    n_min: i64,

    /// The largest Matsubara index of the tables.
    n_max: i64,

    /// The steps of the imaginary time axis.
    ntau: usize,

    /// The sorted eigenvalues.
    spectrum: Vec<f64>,

    /// The functions.
    functions: Functions,
}

/// The seven functions of the reference.
#[derive(Deserialize)]
struct Functions {
    /// The normal function `-<T c_dn(t) c^dag_dn>`.
    g_dn_dn: Function,

    /// The anomalous function `-<T c_up(t) c_dn>`.
    f_up_dn: Function,

    /// The anomalous function `-<T c_dn(t) c_up>`.
    f_dn_up: Function,

    /// The anomalous function `-<T c_up(t) c_up>`, zero.
    f_up_up: Function,

    /// The anomalous function `-<T c_dn(t) c_dn>`, zero.
    f_dn_dn: Function,

    /// The anomalous function `-<T c^dag_up(t) c^dag_dn>`.
    fd_up_dn: Function,

    /// The anomalous function `-<T c^dag_dn(t) c^dag_up>`.
    fd_dn_up: Function,
}

/// One function on its two axes.
#[derive(Deserialize)]
struct Function {
    /// `(n, Re, Im)` on the Matsubara axis.
    matsubara: Vec<[f64; 3]>,

    /// `(k, t, Re, Im)` on the imaginary time axis.
    tau: Vec<[f64; 4]>,

    /// The largest distance to the computation with the coarser pole
    /// resolution.
    consistency: f64,
}

/// The atom with a pairing term, the mode 0 being up and the mode 1
/// down: its space, the modes and the Hamiltonian
/// `U n_up n_down - mu (n_up + n_down) + Delta (c^dag_up c^dag_down + h.c.)`.
fn atom(u: f64, mu: f64, delta: f64) -> (Space, FactorId, FactorId, Expr) {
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
    let (up, down) = (FactorId::new(0), FactorId::new(1));
    let repulsion = Expr::new(
        Complex::new(u, 0.0),
        vec![Elem::Number(up), Elem::Number(down)],
    );
    let chemical = Expr::new(Complex::new(-mu, 0.0), vec![Elem::Number(up)])
        + Expr::new(Complex::new(-mu, 0.0), vec![Elem::Number(down)]);
    let pair = Expr::new(
        Complex::new(delta, 0.0),
        vec![Elem::Create(up), Elem::Create(down)],
    );
    let h = repulsion + chemical + pair.clone() + pair.dagger();
    (space, up, down, h)
}

/// The largest distance of the values `found` to the `(n, Re, Im)`
/// rows of the reference.
fn on_the_matsubara_axis(found: &[Complex], rows: &[[f64; 3]]) -> f64 {
    found
        .iter()
        .zip(rows)
        .map(|(z, row)| (*z - Complex::new(row[1], row[2])).abs())
        .fold(0.0, f64::max)
}

/// The largest distance of the values `found` to the `(k, t, Re, Im)`
/// rows of the reference.
fn in_imaginary_time(found: &[Complex], rows: &[[f64; 4]]) -> f64 {
    found
        .iter()
        .zip(rows)
        .map(|(z, row)| (*z - Complex::new(row[2], row[3])).abs())
        .fold(0.0, f64::max)
}

/// Every function of every case is reproduced on both axes, and the
/// spectrum with it.
#[test]
fn pairing_atom_against_pomerol() {
    let path = Path::new("tests/fixtures/external/pomerol_pairing.json");
    let Ok(text) = fs::read_to_string(path) else {
        eprintln!("skipped: {} is missing", path.display());
        return;
    };
    let fixture: Fixture = serde_json::from_str(&text).expect("the reference parses");
    assert_eq!(fixture.meta.tool, "pomerol");
    assert_eq!(
        fixture.meta.commit,
        "20aaa129e8e4e0f0bbfe982f0350a917fea9a1f5"
    );

    for case in &fixture.cases {
        let (space, up, down, h) = atom(case.u, case.mu, case.delta);
        let blocks = vec![
            BlockBasis::Fock(Sector::fermion_parity(&space, true).expect("even")),
            BlockBasis::Fock(Sector::fermion_parity(&space, false).expect("odd")),
        ];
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
        assert!(found < TOL, "{}: the spectrum, {found}", case.name);

        let state = ThermalState::new(diag, case.beta).expect("thermal state");
        // the modes in order of first appearance: up is 0 and down is 1
        let anomalous = anomalous_single(
            &state,
            AnomalousOpts {
                channels: vec![(up, down), (down, up), (up, up), (down, down)],
            },
        )
        .expect("anomalous");
        let normal = lehmann_single(
            &state,
            LehmannOpts {
                channels: vec![(down, down)],
                ..LehmannOpts::default()
            },
        )
        .expect("normal");
        let ns: Vec<i64> = (case.n_min..=case.n_max).collect();
        let taus: Vec<f64> = (0..=case.ntau)
            .map(|k| case.beta * k as f64 / case.ntau as f64)
            .collect();
        let functions = &case.functions;

        // the normal function
        let list = normal
            .term_list(0, 0, &LehmannOpts::default())
            .expect("the terms");
        let found = on_the_matsubara_axis(&list.iomega(&ns), &functions.g_dn_dn.matsubara);
        assert!(
            found < TOL,
            "{}: g on the Matsubara axis, {found}",
            case.name
        );
        let found = in_imaginary_time(
            &normal.tau(0, 0, &taus).expect("tau"),
            &functions.g_dn_dn.tau,
        );
        assert!(found < TOL, "{}: g in imaginary time, {found}", case.name);

        // the anomalous functions of the annihilation operators
        let channels = [
            ((0, 1), &functions.f_up_dn),
            ((1, 0), &functions.f_dn_up),
            ((0, 0), &functions.f_up_up),
            ((1, 1), &functions.f_dn_dn),
        ];
        for ((a, b), function) in channels {
            let found = on_the_matsubara_axis(
                &anomalous.imfreq(a, b, &ns).expect("imfreq"),
                &function.matsubara,
            );
            assert!(
                found < TOL,
                "{}: F({a}, {b}) on the Matsubara axis, {found}",
                case.name
            );
            let found = in_imaginary_time(&anomalous.tau(a, b, &taus).expect("tau"), &function.tau);
            assert!(
                found < TOL,
                "{}: F({a}, {b}) in imaginary time, {found}",
                case.name
            );
        }

        // the anomalous functions of the creation operators
        let channels = [((0, 1), &functions.fd_up_dn), ((1, 0), &functions.fd_dn_up)];
        for ((a, b), function) in channels {
            let found = in_imaginary_time(
                &anomalous.tau_dagger(a, b, &taus).expect("tau"),
                &function.tau,
            );
            assert!(
                found < TOL,
                "{}: F^dag({a}, {b}) in imaginary time, {found}",
                case.name
            );
        }

        // the reference does not depend on its pole resolution
        for function in [
            &functions.g_dn_dn,
            &functions.f_up_dn,
            &functions.f_dn_up,
            &functions.f_up_up,
            &functions.f_dn_dn,
            &functions.fd_up_dn,
            &functions.fd_dn_up,
        ] {
            assert!(
                function.consistency < 1e-12,
                "{}: the reference itself",
                case.name
            );
        }
    }
}
