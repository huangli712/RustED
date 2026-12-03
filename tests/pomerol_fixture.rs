//
// Project : RustED (风荷)
// File    : tests/pomerol_fixture.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Matsubara and retarded Green's functions and the spectrum
//           against the Pomerol exact diagonalization package
//

//! The reference `tests/fixtures/external/pomerol_gw_imfreq.json` comes
//! from `tools/external/pomerol/build.sh`. The test is skipped when the
//! file is missing.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use rusted::BlockBasis;
use rusted::Charge;
use rusted::DiagOpts;
use rusted::FactorId;
use rusted::LehmannOpts;
use rusted::Model;
use rusted::Spin;
use rusted::ThermalState;

use rusted::diagonalize;
use rusted::hubbard_cluster;
use rusted::lehmann_single;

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

/// One case: a Hubbard cluster and its tables.
#[derive(Deserialize)]
struct Case {
    /// The name of the run.
    name: String,

    /// The cluster is `size_x` by `size_y` sites, periodic.
    size_x: usize,

    /// See `size_x`.
    size_y: usize,

    /// The hopping.
    t: f64,

    /// The interaction.
    #[serde(rename = "U")]
    u: f64,

    /// The chemical potential.
    mu: f64,

    /// The inverse temperature.
    beta: f64,

    /// The offset from the real axis of the retarded functions.
    eta: f64,

    /// The channels, as pairs of Pomerol indices.
    channels: Vec<(usize, usize)>,

    /// The Matsubara indices of the Green's functions.
    n: Vec<i64>,

    /// `G(i omega_n)` per channel: the real and imaginary parts.
    imfreq: Vec<Vec<(f64, f64)>>,

    /// The frequencies of the retarded functions.
    omega: Vec<f64>,

    /// `G^R(omega + i eta)` per channel: the real and imaginary parts.
    refreq: Vec<Vec<(f64, f64)>>,

    /// The sorted eigenvalues of the Hamiltonian.
    spectrum: Vec<f64>,
}

/// The Hubbard cluster of the case: Pomerol adds `-t (c^dag_i c_j +
/// h.c.)` on every oriented pair of nearest neighbours, so that each
/// bond of the 2x2 cluster appears twice.
fn cluster(case: &Case) -> Model {
    let sites = case.size_x * case.size_y;
    let mut bonds: Vec<(usize, usize, f64)> = Vec::new();
    for y in 0..case.size_y {
        for x in 0..case.size_x {
            let site = y * case.size_x + x;
            if case.size_x > 1 {
                let right = y * case.size_x + (x + 1) % case.size_x;
                bonds.push((site.min(right), site.max(right), -case.t));
            }
            if case.size_y > 1 {
                let up = ((y + 1) % case.size_y) * case.size_x + x;
                bonds.push((site.min(up), site.max(up), -case.t));
            }
        }
    }
    hubbard_cluster(
        sites,
        &vec![0.0; sites],
        &bonds,
        &vec![case.u; sites],
        case.mu,
    )
    .expect("cluster")
}

/// The Pomerol index of a mode: `2 * site + spin`, the spin 0 being
/// down.
fn mode(model: &Model, index: usize) -> FactorId {
    model.mode(
        index / 2,
        if index.is_multiple_of(2) {
            Spin::Down
        } else {
            Spin::Up
        },
    )
}

/// The sorted spectrum of the Hamiltonian on the particle-number
/// sectors.
fn spectrum(model: &Model) -> Vec<f64> {
    let blocks: Vec<BlockBasis> = (0..=model.space.n_factors())
        .map(|n| {
            BlockBasis::Fock(
                rusted::Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector"),
            )
        })
        .collect();
    let mut all: Vec<f64> = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts::default(),
    )
    .expect("diagonalize")
    .blocks
    .iter()
    .flat_map(|block| block.evals.iter().copied())
    .collect();
    all.sort_by(f64::total_cmp);
    all
}

#[test]
fn pomerol_gw_imfreq() {
    let path = Path::new("tests/fixtures/external/pomerol_gw_imfreq.json");
    let Ok(text) = fs::read_to_string(path) else {
        eprintln!(
            "skipped: {} is missing, tools/external/pomerol/build.sh writes it",
            path.display()
        );
        return;
    };
    let fixture: Fixture = serde_json::from_str(&text).expect("fixture");
    assert_eq!(fixture.meta.tool, "pomerol");
    assert_eq!(fixture.meta.commit.len(), 40);
    for case in &fixture.cases {
        let model = cluster(case);
        // the spectrum
        let mine = spectrum(&model);
        assert_eq!(mine.len(), case.spectrum.len(), "{}", case.name);
        for (a, b) in mine.iter().zip(&case.spectrum) {
            assert!((a - b).abs() < 1e-10, "{}: {a} vs {b}", case.name);
        }
        // the Green's functions of the spin-down channels
        let blocks: Vec<BlockBasis> = (0..=model.space.n_factors())
            .map(|n| {
                BlockBasis::Fock(
                    rusted::Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector"),
                )
            })
            .collect();
        let diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let state = ThermalState::new(diagonalized, case.beta).expect("thermal state");
        let channels = case
            .channels
            .iter()
            .map(|&(a, b)| (mode(&model, a), mode(&model, b)))
            .collect();
        let lehmann = lehmann_single(
            &state,
            LehmannOpts {
                channels,
                ..Default::default()
            },
        )
        .expect("lehmann");
        let position = |id: FactorId| {
            lehmann
                .modes()
                .iter()
                .position(|&mode| mode == id)
                .expect("a channel mode")
        };
        for (k, &(a, b)) in case.channels.iter().enumerate() {
            let terms = lehmann
                .term_list(
                    position(mode(&model, a)),
                    position(mode(&model, b)),
                    &LehmannOpts::default(),
                )
                .expect("terms");
            let matsubara = terms.iomega(&case.n);
            for ((&n, &a), &(re, im)) in case.n.iter().zip(&matsubara).zip(&case.imfreq[k]) {
                assert!(
                    (a.re - re).abs() < 1e-10 && (a.im - im).abs() < 1e-10,
                    "{}: channel {k}, n = {n}: {a} vs {re} + {im} i",
                    case.name
                );
            }
            let retarded = terms.retarded(&case.omega, case.eta).expect("retarded");
            for (a, &(re, im)) in retarded.iter().zip(&case.refreq[k]) {
                assert!(
                    (a.re - re).abs() < 1e-10 && (a.im - im).abs() < 1e-10,
                    "{}: channel {k}: {a} vs {re} + {im} i",
                    case.name
                );
            }
        }
    }
}
