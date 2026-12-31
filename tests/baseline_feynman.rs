//
// Project : RustED (风荷)
// File    : tests/baseline_feynman.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reference values of the ED module of Feynman, the
//           baseline RustED replaces
//

//! The cluster exact diagonalization built into Feynman (`../Feynman`,
//! `src/ed`) is a baseline RustED is to replace. Its recorded reference
//! values are reproduced here: the closed forms of the unit tests of
//! `src/ed`, and the reference columns of the tables its tests write
//! under `docs/acceptance/approximation-error/`, kept in
//! `tests/fixtures/feynman_ed_reference.toml`.
//!
//! The conventions of Feynman: the spin orbital `(i, sigma)` is the mode
//! `2 i + sigma`; a bond `(i, j, t)` carries `t` in both directions; the
//! Zeeman field is `h (n_down - n_up)`; the evolution after a quench is
//! exact; `G(tau) = -<T c(tau) c^dag>`, real. Its Holstein Hamiltonian
//! holds the zero-point energy `Omega / 2` per site, a constant that
//! moves no density, no phonon number and no `G(tau)`; the two-site ring
//! of its lattice tests carries the double bond `2 t`.

use fir::complex::Complex;
use fir::toml::{Table, Value};

use rusted::blocks::BlockBasis;
use rusted::diagonalization::DiagonalizationOpts;
use rusted::greens::LehmannOpts;
use rusted::hilbert::{Charge, FactorId, Sector};
use rusted::models::{Kanamori, Model};
use rusted::operators::{Elem, Expr};
use rusted::realtime::{OperatorEvolution, OperatorEvolutionOpts, TrackSpec};
use rusted::thermal::ThermalState;

use rusted::diagonalization::diagonalize;
use rusted::greens::lehmann_single;
use rusted::models::{holstein_cluster, hubbard_cluster, kanamori_cluster};
use rusted::operators::constant;

/// The reference columns of the acceptance tables of Feynman.
const FIXTURE: &str = include_str!("fixtures/feynman_ed_reference.toml");

/// `x` against `y` within `tolerance`.
fn close(x: f64, y: f64, what: &str, tolerance: f64) {
    assert!((x - y).abs() <= tolerance, "{what}: {x} against {y}");
}

/// `x` against `(re, im)` within the `tolerance`.
fn close_complex(x: Complex, y: (f64, f64), what: &str, tolerance: f64) {
    close(x.re, y.0, &format!("{what}, the real part"), tolerance);
    close(x.im, y.1, &format!("{what}, the imaginary part"), tolerance);
}

/// The value of the key `name` of the table of the fixture.
fn entry<'a>(table: &'a Table, name: &str) -> &'a Value {
    table.get(name).expect("the key of the fixture")
}

/// The number `value` of the fixture.
fn as_number(value: &Value) -> f64 {
    match value {
        Value::Float(found) => *found,
        Value::Integer(found) => *found as f64,
        other => panic!("a number, not {}", other.type_name()),
    }
}

/// The table `name` of the fixture.
fn section<'a>(fixture: &'a Table, name: &str) -> &'a Table {
    match entry(fixture, name) {
        Value::Table(found) => found,
        other => panic!("the table {name}, not {}", other.type_name()),
    }
}

/// The numbers of the array `name` of the `table` of the fixture.
fn numbers(table: &Table, name: &str) -> Vec<f64> {
    match entry(table, name) {
        Value::Array(items) => items.iter().map(as_number).collect(),
        other => panic!("the array {name}, not {}", other.type_name()),
    }
}

/// The eigenvalues of the Hamiltonian of the `model` on the sector of
/// the `charges`.
fn levels(model: &Model, charges: &[Charge]) -> Vec<f64> {
    let sector = Sector::new(&model.space, charges).expect("the sector");
    diagonalize(
        &model.hamiltonian,
        &model.space,
        &[BlockBasis::Fock(sector)],
        &DiagonalizationOpts::default(),
    )
    .expect("the spectrum")
    .blocks()[0]
        .evals
        .clone()
}

/// The thermal state of the `model` on its whole space.
fn thermal(model: &Model, beta: f64) -> ThermalState {
    let all = Sector::new(&model.space, &[]).expect("the sector");
    let dense = diagonalize(
        &model.hamiltonian,
        &model.space,
        &[BlockBasis::Fock(all)],
        &DiagonalizationOpts::default(),
    )
    .expect("the spectrum");
    ThermalState::new(dense, beta).expect("the thermal state")
}

/// The quench from the thermal state of `before` to `after` for `nt`
/// steps of `dt`: the `modes` tracked for the Green's functions and the
/// `observables` for their expectations, on the whole space.
fn evolution(
    before: &Model,
    after: &Model,
    nt: usize,
    dt: f64,
    beta: f64,
    modes: &[FactorId],
    observables: &[Expr],
) -> OperatorEvolution {
    let all = Sector::new(&before.space, &[]).expect("the sector");
    let tracked = TrackSpec { modes, observables };
    OperatorEvolution::quench(
        &before.hamiltonian,
        &after.hamiltonian,
        nt,
        &before.space,
        &[BlockBasis::Fock(all)],
        tracked,
        &OperatorEvolutionOpts::new(dt, beta),
    )
    .expect("the evolution")
}

/// The mode `(site, spin)` of a cluster: `2 site + spin`.
fn mode(site: usize, spin: usize) -> FactorId {
    FactorId::new(2 * site + spin)
}

/// The sum of the `terms`.
fn sum_of(terms: Vec<Expr>) -> Expr {
    terms
        .into_iter()
        .reduce(|first, next| first + next)
        .expect("at least one term")
}

/// The number operator of the `id`.
fn number_operator(id: FactorId) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Number(id)])
}

/// The density `n_up + n_down` of the `site`.
fn density(site: usize) -> Expr {
    sum_of(
        (0..2)
            .map(|spin| number_operator(mode(site, spin)))
            .collect(),
    )
}

/// The doublon `n_up n_down` of the `site`.
fn doublon(site: usize) -> Expr {
    Expr::new(
        Complex::ONE,
        vec![Elem::Number(mode(site, 0)), Elem::Number(mode(site, 1))],
    )
}

/// The sum of the densities of the sites `0..sites`.
fn densities(sites: usize) -> Expr {
    sum_of((0..sites).map(density).collect())
}

/// The sum of the doublons of the sites `0..sites`.
fn doublons(sites: usize) -> Expr {
    sum_of((0..sites).map(doublon).collect())
}

/// `<O>` of the operator string `ops` in the thermal `state`.
fn average(state: &ThermalState, ops: &[Elem]) -> f64 {
    state
        .expectation(&Expr::new(Complex::ONE, ops.to_vec()))
        .expect("the expectation")
        .re
}

/// The number of electrons of the `sites` sites in the thermal `state`.
fn electrons(state: &ThermalState, sites: usize) -> f64 {
    (0..sites)
        .flat_map(|site| {
            [
                state.occupation(mode(site, 0)),
                state.occupation(mode(site, 1)),
            ]
        })
        .map(|found| found.expect("n"))
        .sum()
}

/// The double occupancy summed over the `sites` sites in the thermal
/// `state`.
fn double(state: &ThermalState, sites: usize) -> f64 {
    (0..sites)
        .map(|site| {
            state
                .double_occupancy(mode(site, 0), mode(site, 1))
                .expect("d")
        })
        .sum()
}

/// The Hubbard cluster of `n` sites of the crystal field `eps`, the
/// `bonds`, the interaction `u` on every site, at `mu`.
fn cluster(eps: &[f64], bonds: &[(usize, usize, f64)], u: f64, mu: f64) -> Model {
    hubbard_cluster(eps.len(), eps, bonds, &vec![u; eps.len()], mu).expect("the cluster")
}

/// The Holstein cluster of the fermionic `cluster`: a phonon of `omega`
/// on every site, truncated to `m` levels, coupled to the density of
/// the site by `g`.
fn holstein(cluster: &Model, g: f64, omega: f64, m: usize) -> Model {
    let sites = cluster.space.n_factors() / 2;
    holstein_cluster(cluster, &vec![g; sites], &vec![omega; sites], m)
        .expect("the Holstein cluster")
}

/// The phonon of the `site` of a Holstein cluster built on a cluster of
/// one orbital per site.
fn boson(model: &Model, site: usize) -> FactorId {
    FactorId::new(model.space.n_factors() / 3 * 2 + site)
}

/// The displacement `X = b + b^dag` of the phonon.
fn displacement(boson: FactorId) -> Expr {
    sum_of(vec![
        Expr::new(Complex::ONE, vec![Elem::Annihilate(boson)]),
        Expr::new(Complex::ONE, vec![Elem::Create(boson)]),
    ])
}

/// The second moment `X^2 = b b + b^dag b^dag + 2 b^dag b + 1`.
fn displacement_squared(boson: FactorId) -> Expr {
    sum_of(vec![
        Expr::new(
            Complex::ONE,
            vec![Elem::Annihilate(boson), Elem::Annihilate(boson)],
        ),
        Expr::new(Complex::ONE, vec![Elem::Create(boson), Elem::Create(boson)]),
        Expr::new(Complex::from(2.0), vec![Elem::Number(boson)]),
        constant(Complex::ONE),
    ])
}

/// The second moment `P^2 = - b b - b^dag b^dag + 2 b^dag b + 1` of the
/// momentum `P = -i (b - b^dag)`.
fn momentum_squared(boson: FactorId) -> Expr {
    sum_of(vec![
        Expr::new(
            Complex::from(-1.0),
            vec![Elem::Annihilate(boson), Elem::Annihilate(boson)],
        ),
        Expr::new(
            Complex::from(-1.0),
            vec![Elem::Create(boson), Elem::Create(boson)],
        ),
        Expr::new(Complex::from(2.0), vec![Elem::Number(boson)]),
        constant(Complex::ONE),
    ])
}

/// The electron-phonon energy `sum_i g n_i X_i` of a Holstein cluster
/// of `sites` sites.
fn electron_phonon(sites: usize, fermions: usize, g: f64) -> Expr {
    let mut terms = Vec::new();
    for site in 0..sites {
        let phonon = FactorId::new(fermions + site);
        for spin in 0..2 {
            let id = mode(site, spin);
            for head in [Elem::Annihilate(phonon), Elem::Create(phonon)] {
                terms.push(Expr::new(Complex::from(g), vec![Elem::Number(id), head]));
            }
        }
    }
    sum_of(terms)
}

/// The Hubbard dimer of `t = 1` at `mu = 1`, `beta = 5`: the number of
/// electrons and the summed double occupancy against `U`, the
/// `n_exact` and `d_exact` columns of `p3/dimer-equilibrium-vs-U.txt`
/// (`born2.rs`, `approximation_error_tables`).
#[test]
fn the_hubbard_dimer_in_equilibrium_is_the_reference() {
    for (u, found_n, found_d) in [
        (0.5, 2.3692773421991165, 0.6515640532269233),
        (1.0, 2.107454366251048, 0.44539305942446833),
        (2.0, 2.0, 0.276526602078354),
        (3.0, 1.9870511185084219, 0.1935523261554059),
        (4.0, 1.9705597609122072, 0.13566938800032577),
    ] {
        let model = cluster(&[0.0, 0.0], &[(0, 1, 1.0)], u, 1.0);
        let state = thermal(&model, 5.0);
        close(electrons(&state, 2), found_n, "N", 1e-12);
        close(double(&state, 2), found_d, "the double occupancy", 1e-12);
    }
}

/// The Hubbard dimer quenched from `U = 0` to `U = 2` at `mu = 1`,
/// `beta = 5`: `n_0`, `n_1` constant and the summed double occupancy at
/// `t = 0.05 k`, the reference columns of `p3/dimer-quench.txt`
/// (`born2.rs`, `approximation_error_tables`).
#[test]
fn the_hubbard_dimer_quench_is_the_reference() {
    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let found = section(&fixture, "dimer_quench");
    let (before, after) = (
        cluster(&[0.0, 0.0], &[(0, 1, 1.0)], 0.0, 1.0),
        cluster(&[0.0, 0.0], &[(0, 1, 1.0)], 2.0, 1.0),
    );
    let observables = [density(0), density(1), doublons(2)];
    let evolution = evolution(&before, &after, 20, 0.05, 5.0, &[], &observables);
    for (k, &double) in numbers(found, "d_total").iter().enumerate() {
        close(
            evolution.expectation(0, k).expect("n_0").re,
            as_number(entry(found, "n_0")),
            "n_0",
            1e-12,
        );
        close(
            evolution.expectation(1, k).expect("n_1").re,
            as_number(entry(found, "n_1")),
            "n_1",
            1e-12,
        );
        close(
            evolution.expectation(2, k).expect("d").re,
            double,
            "the double occupancy",
            1e-12,
        );
    }
}

/// The Hubbard atom quenched from `U = 0` to `U = 1.5` at `mu = 0.5`,
/// `beta = 5`: `n_0 = 1.8482836399575129` and the double occupancy
/// `0.85403810343364828` at every time, the reference columns of
/// `p3/atom-quench.txt`, the free level before the quench.
#[test]
fn the_hubbard_atom_quench_is_the_reference() {
    let atom = |u| cluster(&[0.0], &[], u, 0.5);
    let observables = [density(0), doublon(0)];
    let evolution = evolution(&atom(0.0), &atom(1.5), 20, 0.05, 5.0, &[], &observables);
    close(
        2.0 / (1.0 + (-2.5f64).exp()),
        1.8482836399575129,
        "the free level",
        1e-13,
    );
    for k in [0, 7, 20] {
        close(
            evolution.expectation(0, k).expect("n_0").re,
            1.8482836399575129,
            "n_0",
            1e-12,
        );
        close(
            evolution.expectation(1, k).expect("d").re,
            0.8540381034336483,
            "the double occupancy",
            1e-12,
        );
    }
}

/// The Hubbard atom of `U = 1.7` at `mu = 0.6`, `beta = 4`
/// (`hubbard_atom_analytic`): `Z = 1 + 2 e^{beta mu} + e^{beta (2 mu - U)}`
/// and the closed forms of `n_up`, `d`, `G(0)` and `G(beta)`.
#[test]
fn the_hubbard_atom_is_analytic() {
    let model = cluster(&[0.0], &[], 1.7, 0.6);
    let state = thermal(&model, 4.0);
    close(
        state.ln_partition_function().exp(),
        23.181688044519817,
        "Z",
        1e-13,
    );
    close(
        state.occupation(mode(0, 0)).expect("n"),
        0.48135026415887355,
        "n_up",
        1e-14,
    );
    close(
        state.occupation(mode(0, 1)).expect("n"),
        0.48135026415887355,
        "n_down",
        1e-14,
    );
    close(
        state.double_occupancy(mode(0, 0), mode(0, 1)).expect("d"),
        0.005838025383514129,
        "d",
        1e-14,
    );
    let opts = LehmannOpts {
        channels: vec![(mode(0, 0), mode(0, 0))],
        ..LehmannOpts::default()
    };
    let green = lehmann_single(&state, opts)
        .expect("the representation")
        .tau(0, 0, &[0.0, 4.0])
        .expect("G(tau)");
    close(green[0].re, -0.5186497358411265, "G(0)", 1e-13);
    close(green[1].re, -0.48135026415887355, "G(beta)", 1e-13);
}

/// The atom of `eps = -0.3` at `mu = 0.2` quenched from `U = 1.4` to
/// `U = 0.7`, `beta = 5` (`retarded_green_of_the_atom_after_a_quench`):
/// `G^R(t, 0) = -i [(w_0 + w_1) e^{-i (eps - mu) t} + (w_1 + w_2)
/// e^{-i (eps - mu + U_1) t}]` with the weights of `K_0`, and
/// `G^R(t, t) = -i`.
#[test]
fn the_retarded_green_of_the_atom_after_a_quench_is_the_closed_form() {
    let atom = |u| cluster(&[-0.3], &[], u, 0.2);
    let evolution = evolution(&atom(1.4), &atom(0.7), 330, 0.01, 5.0, &[mode(0, 0)], &[]);
    for (n, want) in [
        (21, (0.03389851658284386, -0.9967269243582405)),
        (80, (0.12435334468891959, -0.9530223557337885)),
        (190, (0.24132674416442884, -0.7492911390369713)),
        (330, (0.21916971338707214, -0.34070073163548786)),
    ] {
        close_complex(
            evolution.greens_ret(mode(0, 0), n, 0).expect("G^R"),
            want,
            "G^R(t, 0)",
            1e-12,
        );
    }
    close_complex(
        evolution.greens_ret(mode(0, 0), 110, 110).expect("G^R"),
        (0.0, -1.0),
        "G^R(1.1, 1.1)",
        1e-12,
    );
}

/// The isolated atom of `eps = -0.3`, `U = 1.4` at `mu = 0.2`, `beta = 5`
/// (`poles_of_the_isolated_atom`): two poles, at `eps - mu = -0.5` of
/// the weight `1 - n` and at `eps - mu + U = 0.9` of the weight `n`.
#[test]
fn the_isolated_atom_has_two_poles() {
    let model = cluster(&[-0.3], &[], 1.4, 0.2);
    let state = thermal(&model, 5.0);
    let (up, down) = (0.5169539952459492, 0.48304600475405085);
    close(
        state.occupation(mode(0, 0)).expect("n"),
        down,
        "the weight of the pole at 0.9",
        1e-13,
    );
    close(
        1.0 - state.occupation(mode(0, 0)).expect("n"),
        up,
        "the weight of the pole at -0.5",
        1e-13,
    );
    let opts = LehmannOpts {
        channels: vec![(mode(0, 0), mode(0, 0))],
        ..LehmannOpts::default()
    };
    let lehmann = lehmann_single(&state, opts).expect("the representation");
    let eta = 0.05;
    let lorentzian = |x: f64| eta / (std::f64::consts::PI * (x * x + eta * eta));
    let grid: Vec<f64> = (-40..=40).map(|k| k as f64 * 0.1).collect();
    let spectral = lehmann
        .terms(0, 0, &Default::default())
        .expect("the terms")
        .spectral_function(&grid, eta)
        .expect("the spectral function");
    for (found, &omega) in spectral.iter().zip(&grid) {
        close(
            *found,
            up * lorentzian(omega + 0.5) + down * lorentzian(omega - 0.9),
            "A(omega)",
            1e-12,
        );
    }
}

/// The Kanamori atom of two orbitals, `U = 2`, `U' = 1.2`, `J = 0.3`
/// (`two_electron_spectrum`): the two-electron levels `0.9 x3`,
/// `1.5`, `1.7`, `2.3`.
#[test]
fn the_kanamori_atom_has_the_two_electron_spectrum() {
    let model = kanamori_cluster(&Kanamori::uniform(2, 2.0, 1.2, 0.3)).expect("the atom");
    for (found, want) in levels(&model, &[Charge::NFermion(2)])
        .iter()
        .zip([0.9, 0.9, 0.9, 1.5, 1.7, 2.3])
    {
        close(*found, want, "the level", 1e-12);
    }
}

/// The Kanamori atom and dimer of two orbitals at half filling, `J = U / 8`,
/// `U' = U - 2 J`, `mu = (U + 2 U' - J) / 2`, `beta = 5`, the dimer of
/// the hopping `1` between equal orbitals: the interaction energy per
/// site and `G_00(beta / 2)`, the ED columns of
/// `p8/atom-equilibrium-vs-U.txt` and `p8/dimer-equilibrium-vs-U.txt`
/// (`kanamori.rs`, `e_error_curves_against_the_exact_diagonalization`),
/// recorded to six decimals.
#[test]
fn the_kanamori_atom_and_dimer_at_half_filling_are_the_reference() {
    let beta = 5.0;
    for (sites, found) in [
        (
            1,
            [
                (0.5, 0.435296, -0.407637),
                (1.0, 0.735037, -0.259658),
                (2.0, 1.287904, -0.068607),
                (3.0, 1.8878, -0.016073),
            ],
        ),
        (
            2,
            [
                (0.5, 0.545568, -0.076863),
                (1.0, 1.025451, -0.06693),
                (2.0, 1.858085, -0.042958),
                (3.0, 2.547537, -0.021869),
            ],
        ),
    ] {
        for (u, interaction, green) in found {
            let (j, up) = (u / 8.0, u - 2.0 * (u / 8.0));
            let mu = (u + 2.0 * up - j) / 2.0;
            let hopping = if sites == 2 {
                vec![(0, 2, 1.0), (1, 3, 1.0)]
            } else {
                Vec::new()
            };
            let params = Kanamori {
                n_sites: sites,
                n_orbitals: 2,
                eps: vec![0.0; 2 * sites],
                hopping,
                u: vec![u; 2 * sites],
                u_prime: vec![up; 2 * sites],
                j: vec![j; 2 * sites],
                mu,
            };
            let model = kanamori_cluster(&params).expect("the cluster");
            // the interaction alone: no hopping, no chemical potential
            let bare_interaction = kanamori_cluster(&Kanamori {
                hopping: Vec::new(),
                mu: 0.0,
                ..params.clone()
            })
            .expect("the interaction")
            .hamiltonian;
            let state = thermal(&model, beta);
            let count = electrons(&state, 2 * sites);
            close(count, 2.0 * sites as f64, "the number of electrons", 1e-12);
            close(
                state.occupation(mode(0, 0)).expect("n"),
                0.5,
                "n_(0 up)",
                1e-06,
            );
            // `H = h + H_int`
            close(
                state.expectation(&bare_interaction).expect("H_int").re / sites as f64,
                interaction,
                "the interaction energy per site",
                1e-06,
            );
            let opts = LehmannOpts {
                channels: vec![(mode(0, 0), mode(0, 0))],
                ..LehmannOpts::default()
            };
            let found = lehmann_single(&state, opts)
                .expect("the representation")
                .tau(0, 0, &[beta / 2.0])
                .expect("G(tau)")[0]
                .re;
            close(found, green, "G_00(beta / 2)", 1e-06);
        }
    }
}

/// The four-site ring of `t = -1` at `mu = 1`, `beta = 5`: the density
/// per site and the double occupancy per site against `U`, the `n_ed`
/// and `d_ed` columns of `p9/ring-4-equilibrium.txt` (`lattice.rs`);
/// quenched from `U = 0` to `U = 2`, the double occupancy of the site 0
/// at `t = 0.05 k`, the reference column of `p11/ring-4-quench.txt`.
#[test]
fn the_four_site_ring_in_equilibrium_and_after_a_quench_is_the_reference() {
    let bonds = [(0, 1, -1.0), (1, 2, -1.0), (2, 3, -1.0), (0, 3, -1.0)];
    let ring = |u| cluster(&[0.0; 4], &bonds, u, 1.0);
    for (u, found_n, found_d) in [
        (0.5, 1.4588492814331184, 0.5219897413536657),
        (1.0, 1.3068911084626846, 0.39553340847961915),
        (2.0, 0.9999999999999987, 0.13768211910549344),
        (3.0, 0.9580153121615604, 0.09216528742115887),
    ] {
        let state = thermal(&ring(u), 5.0);
        close(electrons(&state, 4) / 4.0, found_n, "n per site", 1e-12);
        close(double(&state, 4) / 4.0, found_d, "d per site", 1e-12);
    }

    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let found = section(&fixture, "ring_quench");
    let observables = [densities(4), doublon(0)];
    let evolution = evolution(&ring(0.0), &ring(2.0), 20, 0.05, 5.0, &[], &observables);
    for (k, &site) in numbers(found, "d_0").iter().enumerate() {
        close(
            evolution.expectation(0, k).expect("n").re / 4.0,
            as_number(entry(found, "n")),
            "n per site",
            1e-12,
        );
        close(
            evolution.expectation(1, k).expect("d_0").re,
            site,
            "d_0",
            1e-12,
        );
    }
}

/// The Hubbard dimer of `t = 1` with the bond `V = U / 2` at `mu = 1`,
/// `beta = 5`: `N` and the interaction energy per site, the ED columns
/// of `p7/dimer-u+v-equilibrium.txt` (`vertex.rs`), the interaction
/// holding the Hubbard and the bond terms.
#[test]
fn the_dimer_with_a_bond_is_the_reference() {
    for (u, v, found_n, interaction) in [
        (0.5, 0.25, 2.0792585462275897, 0.20878660759133566),
        (1.0, 0.5, 1.9999999999999998, 0.3604458430238633),
        (2.0, 1.0, 1.892429530258736, 0.6150102645070632),
        (3.0, 1.5, 1.2209079520799007, 0.21929457618972534),
    ] {
        let mut model = cluster(&[0.0, 0.0], &[(0, 1, 1.0)], u, 1.0);
        let bond = sum_of(
            (0..2)
                .flat_map(|a| (0..2).map(move |b| (a, b)))
                .map(|(a, b)| {
                    Expr::new(
                        Complex::from(v),
                        vec![Elem::Number(mode(0, a)), Elem::Number(mode(1, b))],
                    )
                })
                .collect(),
        );
        model.hamiltonian = model.hamiltonian.clone() + bond.clone();
        let state = thermal(&model, 5.0);
        close(electrons(&state, 2), found_n, "N", 1e-12);
        let hubbard = double(&state, 2) * u;
        let neighbour = state.expectation(&bond).expect("the bond energy").re;
        close(
            (hubbard + neighbour) / 2.0,
            interaction,
            "the interaction energy per site",
            1e-12,
        );
    }
}

/// The Holstein atom and the Holstein dimer of `t = -2`, `U = 0`, `mu = 0`,
/// `g = 0.4`, `Omega = 1`, `beta = 5`: the density, the displacement, the
/// phonon number and the electron-phonon energy per site against the
/// truncation `M`, `p12/truncation-atom.txt` and `p12/truncation-dimer.txt`
/// (`holstein.rs`, `h5_approximation_error_curves`).
#[test]
fn the_holstein_truncation_table_is_the_reference() {
    for (m, values) in [
        (
            2,
            [
                1.7336852427597935,
                -1.1483154701857758,
                0.38065773912106365,
                -0.8618049915267522,
            ],
        ),
        (
            4,
            [
                1.7829016644948918,
                -1.4083992935639336,
                0.5397879288324509,
                -1.0787948772786227,
            ],
        ),
        (
            12,
            [
                1.7848464072423569,
                -1.4278771255347846,
                0.5541824268067097,
                -1.0947975440996052,
            ],
        ),
    ] {
        let bare = cluster(&[0.0], &[], 0.0, 0.0);
        let model = holstein(&bare, 0.4, 1.0, m);
        let state = thermal(&model, 5.0);
        let found = holstein_values(&state, &model, 0.4);
        for (found, want) in found.iter().zip(values) {
            close(*found, want, "the Holstein atom", 1e-12);
        }
    }
    for (m, values) in [
        (
            2,
            [
                1.0002569273407258,
                -0.7640001127672751,
                0.15722123185261172,
                -0.3369447890679024,
            ],
        ),
        (
            4,
            [
                1.000294072079576,
                -0.7997003117263399,
                0.1724441798329006,
                -0.3553535218536322,
            ],
        ),
        (
            6,
            [
                1.000294952228534,
                -0.8002320650374868,
                0.17274027505929657,
                -0.3556588179283235,
            ],
        ),
    ] {
        let bare = cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 0.0, 0.0);
        let model = holstein(&bare, 0.4, 1.0, m);
        let state = thermal(&model, 5.0);
        let found = holstein_values(&state, &model, 0.4);
        for (found, want) in found.iter().zip(values) {
            close(*found, want, "the Holstein dimer", 1e-12);
        }
    }
}

/// The Holstein observables of a cluster of one orbital per site in the
/// thermal `state`, per site: the density, the displacement, the phonon
/// number and the electron-phonon energy for the coupling `g`.
fn holstein_values(state: &ThermalState, model: &Model, g: f64) -> [f64; 4] {
    let sites = model.space.n_factors() / 3;
    let mut found = [0.0; 4];
    for site in 0..sites {
        let phonon = boson(model, site);
        found[0] += state.occupation(mode(site, 0)).expect("n")
            + state.occupation(mode(site, 1)).expect("n");
        found[1] +=
            average(state, &[Elem::Annihilate(phonon)]) + average(state, &[Elem::Create(phonon)]);
        found[2] += average(state, &[Elem::Number(phonon)]);
        for spin in 0..2 {
            let id = mode(site, spin);
            found[3] += g
                * (average(state, &[Elem::Number(id), Elem::Annihilate(phonon)])
                    + average(state, &[Elem::Number(id), Elem::Create(phonon)]));
        }
    }
    found.map(|x| x / sites as f64)
}

/// The Holstein atom of `M = 12` levels quenched from `g = 0.2` to
/// `g = 0.4` at `U = 0`, `mu = 0`, `Omega = 1`, `beta = 5`: the `n_ed`,
/// `x_ed`, `n_ph_ed` and `e_ep_ed` columns of `p12/atom-quench-g.txt`
/// (`holstein.rs`, `h5_approximation_error_curves`), the energy with the
/// quenched coupling.
#[test]
fn the_holstein_atom_quenched_in_the_coupling_is_the_reference() {
    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let bare = cluster(&[0.0], &[], 0.0, 0.0);
    let (before, after) = (holstein(&bare, 0.2, 1.0, 12), holstein(&bare, 0.4, 1.0, 12));
    check_holstein_quench(
        &before,
        &after,
        section(&fixture, "holstein_atom_quench_g"),
        ("e_ep", electron_phonon(1, 2, 0.4)),
    );
}

/// The Holstein atom of `M = 12` levels quenched from `U = 1` to `U = 1.5`
/// at `g = 0.4`, `mu = 0.5`, `Omega = 1`, `beta = 5`: the `n_ed`, `x_ed`,
/// `n_ph_ed` and `e_u_ed` columns of `p12/atom-hubbard-holstein-quench-u.txt`
/// (`holstein.rs`, `h10_hubbard_holstein_error_curves`), the energy with
/// the quenched interaction.
#[test]
fn the_holstein_atom_quenched_in_the_interaction_is_the_reference() {
    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let (before, after) = (
        holstein(&cluster(&[0.0], &[], 1.0, 0.5), 0.4, 1.0, 12),
        holstein(&cluster(&[0.0], &[], 1.5, 0.5), 0.4, 1.0, 12),
    );
    let interaction = sum_of(
        (0..1)
            .map(|site| {
                Expr::new(
                    Complex::from(1.5),
                    vec![Elem::Number(mode(site, 0)), Elem::Number(mode(site, 1))],
                )
            })
            .collect(),
    );
    check_holstein_quench(
        &before,
        &after,
        section(&fixture, "holstein_atom_quench_u"),
        ("e_u", interaction),
    );
}

/// The Holstein dimer of `t = -2`, `M = 6` levels, quenched as the atom
/// above: the `n_ed`, `x_ed`, `n_ph_ed` and `e_ep_ed` columns of
/// `p12/dimer-quench-g.txt` and `p12/dimer-hubbard-holstein-quench-u.txt`.
#[test]
#[ignore = "784 states in real time, minutes in a debug build, run in release"]
fn the_holstein_dimer_quenches_in_real_time_are_the_reference() {
    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let (before, after) = (
        holstein(
            &cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 0.0, 0.0),
            0.2,
            1.0,
            6,
        ),
        holstein(
            &cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 0.0, 0.0),
            0.4,
            1.0,
            6,
        ),
    );
    check_holstein_quench(
        &before,
        &after,
        section(&fixture, "holstein_dimer_quench_g"),
        ("e_ep", electron_phonon(2, 4, 0.4)),
    );

    let (before, after) = (
        holstein(
            &cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 1.0, 0.5),
            0.4,
            1.0,
            6,
        ),
        holstein(
            &cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 1.5, 0.5),
            0.4,
            1.0,
            6,
        ),
    );
    let interaction = sum_of(
        (0..2)
            .map(|site| {
                Expr::new(
                    Complex::from(1.5),
                    vec![Elem::Number(mode(site, 0)), Elem::Number(mode(site, 1))],
                )
            })
            .collect(),
    );
    check_holstein_quench(
        &before,
        &after,
        section(&fixture, "holstein_dimer_quench_u"),
        ("e_u", interaction),
    );
}

/// The Holstein cluster `before` quenched to `after` for `20` steps of
/// `0.05` at `beta = 5`: the density, the displacement, the phonon
/// number and the energy of the observable against the `table` of the
/// fixture, per site and at `t = 0.05 k`.
fn check_holstein_quench(before: &Model, after: &Model, table: &Table, energy: (&str, Expr)) {
    let sites = before.space.n_factors() / 3;
    let phonons: Vec<FactorId> = (0..sites).map(|site| boson(before, site)).collect();
    let x = sum_of(phonons.iter().map(|&phonon| displacement(phonon)).collect());
    let phonon_number = sum_of(
        phonons
            .iter()
            .map(|&phonon| number_operator(phonon))
            .collect(),
    );
    let observables = [densities(sites), x, phonon_number, energy.1.clone()];
    let evolution = evolution(before, after, 20, 0.05, 5.0, &[], &observables);
    let n = as_number(entry(table, "n"));
    let columns = [
        (1, "x", numbers(table, "x")),
        (2, "n_ph", numbers(table, "n_ph")),
        (3, energy.0, numbers(table, energy.0)),
    ];
    for k in 0..=20 {
        close(
            evolution.expectation(0, k).expect("n").re / sites as f64,
            n,
            "n per site",
            1e-12,
        );
        for (index, name, want) in &columns {
            close(
                evolution.expectation(*index, k).expect(name).re / sites as f64,
                want[k],
                name,
                1e-12,
            );
        }
    }
}

/// The Matsubara Green's function at the k point 0 of the Holstein atom
/// of `M = 12` levels and of the Holstein dimer of `t = -2`, `M = 6`
/// levels, before the quench of the coupling (`g = 0.2`, `U = 0`, `mu = 0`,
/// `Omega = 1`, `beta = 5`): `(1 / n) sum_ij G_{2i, 2j}(tau_m)` over
/// the spin-up modes at `tau_m = beta m / 32`, the `g_ed` column of
/// `p12/atom-gmat-k0.txt` and `p12/dimer-gmat-k0.txt`.
#[test]
fn the_holstein_matsubara_function_at_k_zero_is_the_reference() {
    let fixture = fir::toml::parse(FIXTURE).expect("the TOML");
    let taus: Vec<f64> = (0..=32).map(|m| 5.0 * m as f64 / 32.0).collect();
    let atom = cluster(&[0.0], &[], 0.0, 0.0);
    let model = holstein(&atom, 0.2, 1.0, 12);
    let found = at_k_zero(&model, &taus);
    let want = numbers(section(&fixture, "holstein_atom_gmat_k0"), "g");
    assert_eq!(found.len(), want.len());
    for (found, want) in found.iter().zip(want) {
        close(*found, want, "G^M(k = 0) of the atom", 1e-12);
    }

    let dimer = cluster(&[0.0, 0.0], &[(0, 1, -2.0)], 0.0, 0.0);
    let model = holstein(&dimer, 0.2, 1.0, 6);
    let found = at_k_zero(&model, &taus);
    let want = numbers(section(&fixture, "holstein_dimer_gmat_k0"), "g");
    assert_eq!(found.len(), want.len());
    for (found, want) in found.iter().zip(want) {
        close(*found, want, "G^M(k = 0) of the dimer", 1e-12);
    }
}

/// `(1 / n) sum_ij G_{2i, 2j}(tau)` of a Holstein cluster of `n` sites at
/// `beta = 5`, over the spin-up modes.
fn at_k_zero(model: &Model, taus: &[f64]) -> Vec<f64> {
    let sites = model.space.n_factors() / 3;
    let state = thermal(model, 5.0);
    let opts = LehmannOpts {
        channels: (0..sites)
            .flat_map(|i| (0..sites).map(move |j| (mode(i, 0), mode(j, 0))))
            .collect(),
        ..LehmannOpts::default()
    };
    let green = lehmann_single(&state, opts).expect("the representation");
    let order: Vec<FactorId> = green.modes().to_vec();
    taus.iter()
        .map(|&tau| {
            (0..sites)
                .flat_map(|i| (0..sites).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let a = order
                        .iter()
                        .position(|&m| m == mode(i, 0))
                        .expect("the mode");
                    let b = order
                        .iter()
                        .position(|&m| m == mode(j, 0))
                        .expect("the mode");
                    green.tau(a, b, &[tau]).expect("G(tau)")[0].re
                })
                .sum::<f64>()
                / sites as f64
        })
        .collect()
}

/// The Zeeman field `h (n_down - n_up)` of the `site`.
fn zeeman(site: usize, h: f64) -> Expr {
    sum_of(vec![
        Expr::new(Complex::from(h), vec![Elem::Number(mode(site, 1))]),
        Expr::new(Complex::from(-h), vec![Elem::Number(mode(site, 0))]),
    ])
}

/// The Hubbard atom in the Zeeman field `h (n_down - n_up)`: of `U = 1.2`
/// at `mu = 0.4`, `h = 0.5`, `beta = 5`, `n_up = 0.9824918459445464` and
/// `n_down = 0.0080849395180376408` (`zeeman.rs`, Z10); free at `mu = 0`
/// with `h = 0.3`, `n_up - n_down = tanh(beta h / 2)`
/// (`zeeman_field_splits_the_atom_levels`).
#[test]
fn the_zeeman_atom_is_the_closed_form() {
    let atom = |u, mu, h| {
        let mut model = cluster(&[0.0], &[], u, mu);
        model.hamiltonian = model.hamiltonian.clone() + zeeman(0, h);
        model
    };
    let state = thermal(&atom(1.2, 0.4, 0.5), 5.0);
    close(
        state.occupation(mode(0, 0)).expect("n"),
        0.9824918459445464,
        "n_up",
        1e-12,
    );
    close(
        state.occupation(mode(0, 1)).expect("n"),
        0.008084939518037642,
        "n_down",
        1e-12,
    );
    let state = thermal(&atom(0.0, 0.0, 0.3), 5.0);
    let magnetization =
        state.occupation(mode(0, 0)).expect("n") - state.occupation(mode(0, 1)).expect("n");
    close(magnetization, (0.75f64).tanh(), "n_up - n_down", 1e-12);
}

/// The single electron of the Holstein atom of `eps = 0`, `U = 2`, `mu = 0.7`,
/// `g = 0.5`, `Omega = 1`, `beta = 60`, the displaced oscillator
/// (`one_electron_atom_is_the_displaced_oscillator`): in the limit of the
/// truncation the energy without the chemical potential, with the
/// zero-point energy, is `-g^2 / Omega + Omega / 2 = 0.25`, `<X> = -2 g / Omega`,
/// `<X^2> = 4 g^2 / Omega^2 + 1`, `<P^2> = 1` and `<b^dag b> = g^2 / Omega^2`,
/// within `1e-2`, `1e-6` and `1e-9` at `M = 4`, `8` and `12`.
#[test]
fn the_single_electron_holstein_atom_is_the_displaced_oscillator() {
    let bare = cluster(&[0.0], &[], 2.0, 0.7);
    for (m, tolerance) in [(4usize, 0.01), (8, 1e-06), (12, 1e-09)] {
        let model = holstein(&bare, 0.5, 1.0, m);
        let state = thermal(&model, 60.0);
        let phonon = boson(&model, 0);
        let n = electrons(&state, 1);
        close(n, 1.0, "n", 1e-10);
        close(state.energy() + 0.7 * n + 0.5, 0.25, "E", tolerance);
        let x =
            average(&state, &[Elem::Annihilate(phonon)]) + average(&state, &[Elem::Create(phonon)]);
        close(x, -1.0, "<X>", tolerance);
        close(
            state
                .expectation(&displacement_squared(phonon))
                .expect("<X^2>")
                .re,
            2.0,
            "<X^2>",
            tolerance,
        );
        close(
            state
                .expectation(&momentum_squared(phonon))
                .expect("<P^2>")
                .re,
            1.0,
            "<P^2>",
            tolerance,
        );
        close(
            average(&state, &[Elem::Number(phonon)]),
            0.25,
            "<b^dag b>",
            tolerance,
        );
    }
}

/// The Holstein dimer of `eps = (0.2, -0.1)`, `t = 1.1`, `U = 1`, `mu = 0.4`
/// without the electron-phonon coupling, `Omega = 1.3`, `M = 6`, `beta = 5`
/// (`zero_coupling_is_the_hubbard_model_and_free_phonons`): the densities
/// are those of the Hubbard dimer and the free phonons hold
/// `<b^dag b> = n_B = 1 / (e^{beta Omega} - 1) = 0.0015057029257691548`,
/// `<X> = 0` and `<X^2> = <P^2> = 2 n_B + 1`.
#[test]
fn the_holstein_dimer_without_coupling_is_hubbard_and_free_phonons() {
    let bare = cluster(&[0.2, -0.1], &[(0, 1, 1.1)], 1.0, 0.4);
    let hubbard = thermal(&bare, 5.0);
    let model = holstein(&bare, 0.0, 1.3, 6);
    let state = thermal(&model, 5.0);
    let bose = 1.0 / ((6.5f64).exp() - 1.0);
    close(bose, 0.0015057029257691547, "n_B", 1e-12);
    for site in 0..2 {
        for spin in 0..2 {
            close(
                state.occupation(mode(site, spin)).expect("n"),
                hubbard.occupation(mode(site, spin)).expect("n"),
                "the density",
                1e-12,
            );
        }
        let phonon = boson(&model, site);
        let x =
            average(&state, &[Elem::Annihilate(phonon)]) + average(&state, &[Elem::Create(phonon)]);
        close(x, 0.0, "<X>", 1e-12);
        close(
            average(&state, &[Elem::Number(phonon)]),
            bose,
            "<b^dag b>",
            1e-12,
        );
        close(
            state
                .expectation(&displacement_squared(phonon))
                .expect("<X^2>")
                .re,
            2.0 * bose + 1.0,
            "<X^2>",
            1e-12,
        );
        close(
            state
                .expectation(&momentum_squared(phonon))
                .expect("<P^2>")
                .re,
            2.0 * bose + 1.0,
            "<P^2>",
            1e-12,
        );
    }
}

/// The Hubbard atom at half filling, `mu = U / 2`, `beta = 10`: the double
/// occupancy `d = 1 / (2 (1 + e^{beta U / 2}))` for `U` small
/// (`observables.rs`, N3-3).
#[test]
fn the_half_filled_atom_has_the_closed_form_double_occupancy() {
    for (u, d) in [
        (0.1, 0.18877033439907273),
        (0.05, 0.21891174955710094),
        (0.025, 0.23439531331312188),
    ] {
        let state = thermal(&cluster(&[0.0], &[], u, u / 2.0), 10.0);
        close(
            state.double_occupancy(mode(0, 0), mode(0, 1)).expect("d"),
            d,
            "d",
            1e-13,
        );
    }
}
