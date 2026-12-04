//
// Project : RustED (风荷)
// File    : tests/pomerol_two_particle.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two-particle Green's function of the two-site Hubbard
//           cluster against the Pomerol exact diagonalization package
//

//! The reference `tests/fixtures/external/pomerol_example2site.json`
//! comes from `tools/external/pomerol/build.sh`. The test is skipped when
//! the file is missing.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use rusted::{
    BlockBasis, Channel, Charge, Complex, DiagOpts, FactorId, Model, Sector, Spin, ThermalState,
    TwoParticleOpts,
};

use rusted::{diagonalize, hubbard_cluster, two_particle};

/// The reference file: its metadata and its case.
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

/// The case: the two-site Hubbard cluster and its channels.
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

    /// The hopping along the diagonals, `0` in the reference.
    tp: f64,

    /// The interaction.
    #[serde(rename = "U")]
    u: f64,

    /// The chemical potential.
    mu: f64,

    /// The inverse temperature.
    beta: f64,

    /// The smallest Matsubara index of the three frequencies.
    n_min: i64,

    /// The largest Matsubara index of the three frequencies.
    n_max: i64,

    /// The channels.
    channels: Vec<Reference>,
}

/// One channel of the case, as the reference file stores it.
#[derive(Deserialize)]
struct Reference {
    /// The Pomerol indices `(i, j, k, l)`.
    indices: Vec<usize>,

    /// The largest distance to the channel computed by Pomerol with the
    /// coarser resolution of the energy resonances.
    consistency: f64,

    /// The points `(n1, n2, n3, Re chi, Im chi)`.
    points: Vec<[f64; 5]>,
}

/// The Hubbard cluster of the case: Pomerol adds `-t (c^dag_i c_j +
/// h.c.)` on every oriented pair of nearest neighbours, so that the bond
/// of the two-site cluster appears twice.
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

/// The mode of a Pomerol index: `2 * site + spin`, the spin 0 being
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

/// The two-particle Green's functions of the two-site Hubbard cluster
/// agree with the reference of Pomerol.
#[test]
fn pomerol_two_particle() {
    let path = Path::new("tests/fixtures/external/pomerol_example2site.json");
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) => {
            eprintln!(
                "skipped: {} is missing ({error}), tools/external/pomerol/build.sh two_particle writes it",
                path.display()
            );
            return;
        }
    };
    let fixture: Fixture = serde_json::from_str(&text).expect("the reference parses");
    assert_eq!(fixture.meta.tool, "pomerol");
    assert_eq!(
        fixture.meta.commit,
        "20aaa129e8e4e0f0bbfe982f0350a917fea9a1f5"
    );
    for case in &fixture.cases {
        // the builder of the cluster knows no hopping along the diagonals
        assert_eq!(case.tp, 0.0);

        let model = cluster(case);
        let blocks: Vec<BlockBasis> = (0..=model.space.n_factors())
            .map(|n| {
                BlockBasis::Fock(Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector"))
            })
            .collect();
        let diag = diagonalize(
            &model.hamiltonian,
            &model.space,
            &blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let state = ThermalState::new(diag, case.beta).expect("thermal state");
        let channels: Vec<Channel> = case
            .channels
            .iter()
            .map(|channel| {
                (
                    mode(&model, channel.indices[0]),
                    mode(&model, channel.indices[1]),
                    mode(&model, channel.indices[2]),
                    mode(&model, channel.indices[3]),
                )
            })
            .collect();
        let functions = two_particle(
            &state,
            &TwoParticleOpts {
                channels,
                ..TwoParticleOpts::default()
            },
        )
        .expect("two-particle");

        let mut worst = 0.0f64;
        for (channel, reference) in case.channels.iter().enumerate() {
            // the reference does not depend on the resolution of the
            // energy resonances of Pomerol
            assert!(reference.consistency < 1e-12, "{}", reference.consistency);
            let triples: Vec<(i64, i64, i64)> = reference
                .points
                .iter()
                .map(|point| (point[0] as i64, point[1] as i64, point[2] as i64))
                .collect();
            assert!(triples.iter().all(|&(n1, n2, n3)| {
                (case.n_min..=case.n_max).contains(&n1)
                    && (case.n_min..=case.n_max).contains(&n2)
                    && (case.n_min..=case.n_max).contains(&n3)
            }));
            let found = functions.imfreq(channel, &triples).expect("imfreq");
            for (found, point) in found.iter().zip(&reference.points) {
                let exact = Complex::new(point[3], point[4]);
                worst = worst.max((*found - exact).abs());
                assert!(
                    (*found - exact).abs() < 1e-10,
                    "{} {:?} at ({}, {}, {}): {found} vs {exact}",
                    case.name,
                    reference.indices,
                    point[0],
                    point[1],
                    point[2]
                );
            }
        }
        eprintln!(
            "{}: {} channels, {} candidates in the first one, max deviation {worst:.3e}",
            case.name,
            case.channels.len(),
            functions.candidates(0).expect("count")
        );
    }
}
