//
// Project : RustED (风荷)
// File    : tests/pomerol_three_point.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the three-point susceptibilities of a Hubbard atom and of
//           a two-site Hubbard cluster against the Pomerol exact
//           diagonalization package
//

//! The reference `tests/fixtures/external/pomerol_three_point.json`
//! comes from `tools/external/pomerol/build.sh three_point`. The test
//! is skipped when the file is missing.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use rusted::{
    BlockBasis, Charge, Complex, DiagOpts, Elem, Expr, Factor, FactorId, Sector, Space, Spin,
    ThermalState, ThreePointChannel, ThreePointOpts,
};

use rusted::{diagonalize, three_point};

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

/// One case: the parameters, the spectrum and the channels.
#[derive(Deserialize)]
struct Case {
    /// The name of the run.
    name: String,

    /// The number of sites, one or two.
    sites: usize,

    /// The repulsion.
    #[serde(rename = "U")]
    u: f64,

    /// The hopping between the sites.
    t: f64,

    /// The chemical potential.
    mu: f64,

    /// The inverse temperature.
    beta: f64,

    /// The smallest Matsubara index of the tables.
    n_min: i64,

    /// The largest Matsubara index of the tables.
    n_max: i64,

    /// The sorted eigenvalues.
    spectrum: Vec<f64>,

    /// The three channels.
    channels: Channels,
}

/// The three channels of the reference.
#[derive(Deserialize)]
struct Channels {
    /// The particle-particle channel.
    #[serde(rename = "PP")]
    pp: Table,

    /// The particle-hole channel.
    #[serde(rename = "PH")]
    ph: Table,

    /// The crossed particle-hole channel.
    #[serde(rename = "xPH")]
    crossed: Table,
}

/// One channel: its points and its consistency.
#[derive(Deserialize)]
struct Table {
    /// `(n_1, n_2, Re, Im)`: the indices of the frequencies and the
    /// value.
    points: Vec<(i64, i64, f64, f64)>,

    /// The largest distance to the computation with the coarser pole
    /// resolution.
    consistency: f64,
}

/// The Hubbard atom, with two sites the atom hybridizing with a second
/// one of the same kind by `-t`: the modes `2 site + spin`, the spin 0
/// up and the spin 1 down.
fn model(case: &Case) -> (Space, Expr) {
    let mut factors = Vec::new();
    for site in 0..case.sites {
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
    let real = |value: f64| Complex::new(value, 0.0);
    let site_terms = |site: usize| {
        Expr::new(
            real(case.u),
            vec![Elem::Number(mode(site, 0)), Elem::Number(mode(site, 1))],
        ) - Expr::new(real(case.mu), vec![Elem::Number(mode(site, 0))])
            - Expr::new(real(case.mu), vec![Elem::Number(mode(site, 1))])
    };
    let mut h = site_terms(0);
    if case.sites > 1 {
        h = h + site_terms(1);
        for spin in 0..2 {
            let (first, second) = (mode(0, spin), mode(1, spin));
            h =
                h + Expr::new(
                    real(-case.t),
                    vec![Elem::Create(first), Elem::Annihilate(second)],
                ) + Expr::new(
                    real(-case.t),
                    vec![Elem::Create(second), Elem::Annihilate(first)],
                );
        }
    }
    (space, h)
}

/// Every channel of every case is reproduced, and the spectrum with it.
#[test]
fn three_point_against_pomerol() {
    let path = Path::new("tests/fixtures/external/pomerol_three_point.json");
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
        let (space, h) = model(case);
        let mut blocks = Vec::new();
        if case.sites == 1 {
            let whole = Sector::new(&space, &[]).expect("the whole space");
            blocks.push(BlockBasis::Fock(whole));
        } else {
            // the Hamiltonian conserves the spin projections
            for up in 0..=2 {
                for down in 0..=2 {
                    let sector = Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)])
                        .expect("sector");
                    blocks.push(BlockBasis::Fock(sector));
                }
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
        // the operators of the site A: `c^dag_1 = c^dag_up`, `c_2 = c_up`,
        // `c^dag_3 = c^dag_down` and `c_4 = c_down`
        let modes = (
            FactorId::new(0),
            FactorId::new(0),
            FactorId::new(1),
            FactorId::new(1),
        );
        let side = (case.n_max - case.n_min + 1) as usize;
        let channels = [
            (ThreePointChannel::Pp, &case.channels.pp),
            (ThreePointChannel::Ph, &case.channels.ph),
            (ThreePointChannel::CrossedPh, &case.channels.crossed),
        ];
        for (channel, table) in channels {
            assert_eq!(table.points.len(), side * side);
            assert!(
                table.consistency < 1e-12,
                "{}: the reference itself, {}",
                case.name,
                table.consistency
            );
            let found =
                three_point(&state, channel, &ThreePointOpts::new(modes)).expect("three point");
            let pairs: Vec<(i64, i64)> = table
                .points
                .iter()
                .map(|&(n1, n2, _, _)| (n1, n2))
                .collect();
            let values = found.imfreq(&pairs);
            let worst = values
                .iter()
                .zip(&table.points)
                .map(|(x, point)| (*x - Complex::new(point.2, point.3)).abs())
                .fold(0.0, f64::max);
            eprintln!(
                "{}: {channel:?} {worst:.3e}, {} chains",
                case.name,
                found.len()
            );
            assert!(worst < TOL, "{}: {channel:?}, {worst}", case.name);
        }
    }
}
