//
// Project : RustED (风荷)
// File    : tests/baseline_nqist.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reference values of the ED module of nQIST, the baseline
//           RustED replaces
//

//! The exact diagonalization built into nQIST (`../nQIST`, `src/ed`) is
//! the baseline RustED is to replace. Two sets of its reference values
//! are reproduced here.
//!
//! The closed forms its own tests assert, in `tests/units/ed/tests.rs`,
//! `tests/units/hamilton/tests.rs` and `tests/holstein_dimer/main.rs`.
//!
//! The eight models of its cross-check against PyED and Pomerol
//! (`examples/ed_crosscheck.rs`): the deviations, at most 3.2e-13, are
//! recorded in `scripts/ed_crosscheck/README.md`, the values themselves
//! are not stored. `tests/fixtures/nqist_ed_crosscheck.toml` holds what
//! the example wrote on 2026-12-22: `Z`, `E_min`, `<H>`, the
//! occupations, the double occupancies, `G(tau)` on the grid, the
//! real-time components at `t = k dt` in equilibrium and the two-time
//! functions after the quench.
//!
//! The conventions of nQIST: the mode of the orbital `orb` with the spin
//! `spin` is `spin * norb + orb`, the bath modes follow in the order of
//! the list and the phonon above them; `G(tau) = -<T c(tau) c^dag>`,
//! real; the Boltzmann weights are shifted by `E_min` and `Z` is their
//! sum; `G^>(t, t') = -i <c(t) c^dag(t')>`, `G^< = i <c^dag(t') c(t)>`
//! and `G^R = G^> - G^<`; the phonon has no zero-point energy.

use fir::complex::Complex;
use fir::toml::{Table, Value};

use rusted::blocks::BlockBasis;
use rusted::diagonalization::DiagonalizationOpts;
use rusted::greens::LehmannOpts;
use rusted::hilbert::{Charge, FactorId, Sector};
use rusted::models::{BathCoupling, LocalHamiltonian, Model, PhononCoupling, PhononSpec};
use rusted::operators::{Elem, Expr};
use rusted::realtime::{OperatorEvolution, OperatorEvolutionOpts, TrackSpec};
use rusted::thermal::ThermalState;

use rusted::diagonalization::diagonalize;
use rusted::greens::lehmann_single;
use rusted::models::impurity_model;

/// `x` against `y` within `tolerance` times the larger of `1` and `|y|`.
fn close(x: f64, y: f64, what: &str, tolerance: f64) {
    let gap = (x - y).abs() / y.abs().max(1.0);
    assert!(
        gap <= tolerance,
        "{what}: {x} against {y}, {gap:.3e} too far"
    );
}

/// `x` against `(re, im)` within the `tolerance`.
fn close_complex(x: Complex, y: (f64, f64), what: &str, tolerance: f64) {
    close(x.re, y.0, &format!("{what}, the real part"), tolerance);
    close(x.im, y.1, &format!("{what}, the imaginary part"), tolerance);
}

/// The eigenvalues of the Hamiltonian of the `model` on its whole space.
fn levels(model: &Model) -> Vec<f64> {
    let all = Sector::new(&model.space, &[]).expect("the sector");
    diagonalize(
        &model.hamiltonian,
        &model.space,
        &[BlockBasis::Fock(all)],
        &DiagonalizationOpts::default(),
    )
    .expect("the spectrum")
    .blocks()[0]
        .evals
        .clone()
}

/// The eigenvalues of the Hamiltonian of the `model` on the sector of
/// the `charges`.
fn sector_levels(model: &Model, charges: &[Charge]) -> Vec<f64> {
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

/// The thermal state of the `model` at the inverse temperature `beta`,
/// on its whole space.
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
fn quench(
    before: &Model,
    after: &Model,
    nt: usize,
    dt: f64,
    beta: f64,
    modes: &[usize],
    observables: &[Expr],
) -> OperatorEvolution {
    let all = Sector::new(&before.space, &[]).expect("the sector");
    let ids: Vec<FactorId> = modes.iter().map(|&m| FactorId::new(m)).collect();
    let tracked = TrackSpec {
        modes: &ids,
        observables,
    };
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

/// A free single-band impurity of the crystal fields `eps`, `mu = 0`.
fn level(eps: f64) -> LocalHamiltonian {
    LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: 0.0,
        eps_up: eps,
        eps_down: eps,
    }
}

/// The Holstein vertex `n_up n_dn` of the first orbital: the string
/// `c^dag_0 c_0 c^dag_1 c_1`.
fn doublon() -> Vec<(usize, bool)> {
    vec![(0, true), (0, false), (1, true), (1, false)]
}

/// The `<O>` of the operator string `ops` in the thermal `state`.
fn average(state: &ThermalState, ops: &[Elem]) -> f64 {
    state
        .expectation(&Expr::new(Complex::ONE, ops.to_vec()))
        .expect("the expectation")
        .re
}

/// The Holstein atom of the truncated phonon `phonon`, without a bath.
fn atom(u: f64, phonon: &PhononSpec) -> Model {
    let hamiltonian = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u,
        eps_up: 0.0,
        eps_down: 0.0,
    };
    impurity_model(&hamiltonian, &[], Some(phonon)).expect("the atom")
}

/// A hopping between the two spin modes of a free level, `0.7`: the
/// levels `-0.7, 0, 0, 0.7` (`op_term_two_level_block`).
#[test]
fn the_two_level_term_block_has_the_levels_of_the_block() {
    let mut model = impurity_model(&level(0.0), &[], None).expect("the model");
    let (up, down) = (FactorId::new(0), FactorId::new(1));
    model.hamiltonian = model.hamiltonian.clone()
        + Expr::new(
            Complex::from(0.7),
            vec![Elem::Create(up), Elem::Annihilate(down)],
        )
        + Expr::new(
            Complex::from(0.7),
            vec![Elem::Create(down), Elem::Annihilate(up)],
        );
    for (found, want) in levels(&model).iter().zip([-0.7, 0.0, 0.0, 0.7]) {
        close(*found, want, "the level", 1e-12);
    }
}

/// A free level whose crystal field jumps from `0` to `0.3` at `t = 0`,
/// the initial state `rho0 = 1 / 4`, `dt = 0.07`, `beta = 5`:
/// `G^>(t, t') = -i e^{-0.3 i (t - t')} / 2`, `G^< = -G^>` and
/// `G^R = -i e^{-0.3 i (t - t')}` (`single_level_quench_closed_form`).
#[test]
fn the_single_level_quench_is_the_closed_form() {
    let before = impurity_model(&level(0.0), &[], None).expect("the model");
    let after = impurity_model(&level(0.3), &[], None).expect("the model");
    let evolution = quench(&before, &after, 30, 0.07, 5.0, &[0], &[]);
    let mode = FactorId::new(0);
    for (n, np) in [(7, 0), (30, 12), (5, 4)] {
        let phase = Complex::from_polar(1.0, -0.3 * (n - np) as f64 * 0.07);
        let greater = phase * Complex::new(0.0, -0.5);
        close_complex(
            evolution.greens_gtr(mode, n, np).expect("G^>"),
            (greater.re, greater.im),
            "G^>",
            1e-12,
        );
        close_complex(
            evolution.greens_les(mode, n, np).expect("G^<"),
            (-greater.re, -greater.im),
            "G^<",
            1e-12,
        );
        let ret = phase * Complex::new(0.0, -1.0);
        close_complex(
            evolution.greens_ret(mode, n, np).expect("G^R"),
            (ret.re, ret.im),
            "G^R",
            1e-12,
        );
    }
}

/// A level of `0.3` with its spin-down partner pushed to `50`, coupled
/// to a phonon of `0.8` by `0.5 n_up`: the levels are the union of
/// `m * 0.8` and `0.3 - 0.5^2 / 0.8 + m * 0.8` up to the truncation
/// (`displaced_oscillator_spectrum`), and a Hubbard atom of `3` coupled
/// to the phonon of `0.8` by `0.5 n_up n_dn` holds
/// `<n_ph> = n_B + P_d (0.5 / 0.8)^2` with `P_d` the thermal weight of
/// the doublon (`displaced_oscillator_thermal_phonon_number`).
#[test]
fn the_displaced_oscillator_has_the_closed_forms() {
    let phonon = PhononSpec {
        nph: 24,
        omega: 0.8,
        couplings: vec![PhononCoupling {
            ops: vec![(0, true), (0, false)],
            lambda: 0.5,
        }],
    };
    let hamiltonian = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: 0.0,
        eps_up: 0.3,
        eps_down: 50.0,
    };
    let model = impurity_model(&hamiltonian, &[], Some(&phonon)).expect("the model");
    let want = [
        -0.0125, 0.0, 0.7875, 0.8, 1.5875, 1.6, 2.3875, 2.4, 3.1875, 3.2, 3.9875, 4.0,
    ];
    for (found, want) in levels(&model).iter().zip(want) {
        close(*found, want, "the level", 1e-09);
    }

    let phonon = PhononSpec {
        nph: 24,
        omega: 0.8,
        couplings: vec![PhononCoupling {
            ops: doublon(),
            lambda: 0.5,
        }],
    };
    let model = atom(3.0, &phonon);
    let state = thermal(&model, 5.0);
    let boson = FactorId::new(model.space.n_factors() - 1);
    close(
        average(&state, &[Elem::Number(boson)]),
        0.01917189431391551,
        "the phonon number",
        1e-08,
    );
}

/// The Hubbard atom of `2` at `beta = 5`: the spectral function of the
/// broadening `0.05` is `0.5 (L(w - 1) + L(w + 1))`, a Lorentzian of
/// each pole (`spectral_function_atomic_two_peaks`).
#[test]
fn the_atomic_spectral_function_is_two_lorentzians() {
    let model = impurity_model(
        &LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: 2.0,
            eps_up: 0.0,
            eps_down: 0.0,
        },
        &[],
        None,
    )
    .expect("the atom");
    let state = thermal(&model, 5.0);
    let opts = LehmannOpts {
        channels: vec![(FactorId::new(0), FactorId::new(0))],
        ..LehmannOpts::default()
    };
    let lehmann = lehmann_single(&state, opts).expect("the representation");
    let eta = 0.05;
    let lorentzian = |x: f64| eta / (std::f64::consts::PI * (x * x + eta * eta));
    for (omega, want) in [
        (-1.0, lorentzian(0.0) * 0.5 + lorentzian(2.0) * 0.5),
        (0.0, lorentzian(-1.0)),
        (0.02, lorentzian(-0.98) * 0.5 + lorentzian(1.02) * 0.5),
        (2.0, lorentzian(1.0) * 0.5 + lorentzian(3.0) * 0.5),
        (3.0, lorentzian(2.0) * 0.5 + lorentzian(4.0) * 0.5),
    ] {
        let found = lehmann
            .terms(0, 0, &Default::default())
            .expect("the terms")
            .spectral_function(&[omega], eta)
            .expect("the spectral function")[0];
        close(found, want, "the spectral function", 1e-12);
    }
}

/// The two-band atom of the density-density interaction, `U = 2`,
/// `J = 0.4`, `delta = 0.8`: the sixteen levels `-3.2 x2, -2.8 x3,
/// -2.4 x4, -1.6 x4, -1.2, 0 x2` and `Z = 2.4806558807764967` at
/// `beta = 5`; the Kanamori atom of `U = 3`, `J = 0.4`: the levels of
/// two electrons `-5.2 x3, -4.4 x2, -3.6`, of one and of three electrons
/// `-3.5 x8`; the three-band
/// Kanamori atom: the sector of one up and one down electron
/// `-9.2 x3, -8.4 x5, -7.2`, the sector of two up electrons `-9.2 x3`
/// (`atomic_partition_matches_sector_eigh`, `two_band_kanamori_spectrum`,
/// `kanamori_tier0b_multiplet_closed_forms`,
/// `three_band_kanamori_multiplet_closed_forms`).
#[test]
fn the_two_band_and_three_band_atoms_have_the_multiplets() {
    let model = impurity_model(
        &LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: 2.0,
            j: 0.4,
            delta: 0.8,
            bz: 0.0,
        },
        &[],
        None,
    )
    .expect("the atom");
    let mut want = Vec::new();
    for (level, times) in [
        (-3.2, 2),
        (-2.8, 3),
        (-2.4, 4),
        (-1.6, 4),
        (-1.2, 1),
        (0.0, 2),
    ] {
        want.extend(vec![level; times]);
    }
    for (found, want) in levels(&model).iter().zip(want) {
        close(*found, want, "the level", 1e-12);
    }
    close(
        thermal(&model, 5.0).shifted_partition_function(),
        2.4806558807764967,
        "Z",
        1e-12,
    );

    let model = impurity_model(
        &LocalHamiltonian::TwoBandKanamori {
            mu: 0.0,
            u: 3.0,
            j: 0.4,
            delta: 0.0,
            bz: 0.0,
        },
        &[],
        None,
    )
    .expect("the atom");
    let mut want = Vec::new();
    for (level, times) in [(-5.2, 3), (-4.4, 2), (-3.6, 1), (-3.5, 8), (0.0, 2)] {
        want.extend(vec![level; times]);
    }
    for (found, want) in levels(&model).iter().zip(want) {
        close(*found, want, "the level", 1e-10);
    }

    let model = impurity_model(
        &LocalHamiltonian::ThreeBandKanamori {
            mu: 0.0,
            u: 3.0,
            j: 0.4,
            delta: 0.0,
            bz: 0.0,
        },
        &[],
        None,
    )
    .expect("the atom");
    let mut want = Vec::new();
    for (level, times) in [(-9.2, 3), (-8.4, 5), (-7.2, 1)] {
        want.extend(vec![level; times]);
    }
    let found = sector_levels(&model, &[Charge::NUp(1), Charge::NDown(1)]);
    for (found, want) in found.iter().zip(want) {
        close(*found, want, "the level of the (1, 1) sector", 1e-10);
    }
    for found in sector_levels(&model, &[Charge::NUp(2), Charge::NDown(0)]) {
        close(found, -9.2, "the level of the (2, 0) sector", 1e-10);
    }
}

/// The three-band atom of the density-density interaction, `mu = 0.2`,
/// `U = 3`, `J = 0.4`, `delta = 0.8`, `Bz = 0.1`: the occupation
/// patterns are eigenstates of the energies by hand
/// (`three_band_hand_energies`); the single-band atom of `3` has the
/// levels `-1.5, -1.5, 0, 0` and `Z = 2 + 2 e^{-7.5}` at `beta = 5`.
#[test]
fn the_three_band_atom_has_the_hand_energies() {
    let model = impurity_model(
        &LocalHamiltonian::ThreeBand {
            mu: 0.2,
            u: 3.0,
            j: 0.4,
            delta: 0.8,
            bz: 0.1,
        },
        &[],
        None,
    )
    .expect("the atom");
    let found = levels(&model);
    for want in [0.0, -5.2, -6.0, -7.6, -9.4, -9.2, -11.8, -2.0] {
        assert!(
            found.iter().any(|&x| (x - want).abs() < 1e-12),
            "{want} is not among the levels {found:?}"
        );
    }

    let model = impurity_model(
        &LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: 3.0,
            eps_up: 0.0,
            eps_down: 0.0,
        },
        &[],
        None,
    )
    .expect("the atom");
    for (found, want) in levels(&model).iter().zip([-1.5, -1.5, 0.0, 0.0]) {
        close(*found, want, "the level", 1e-12);
    }
    close(
        thermal(&model, 5.0).shifted_partition_function(),
        2.0 + 2.0 * (-7.5f64).exp(),
        "Z",
        1e-12,
    );
}

/// The Hubbard atom of `2` with a phonon of `0.7` coupled to the doublon
/// by `0.4`, truncated to `12` levels, at `beta = 5`: the doublon holds
/// `P_d = e^{-beta E_d} / Z` with `E_d = -0.4^2 / 0.7`, `Z = 1 +
/// 2 e^{beta U / 2} + e^{-beta E_d}`, and the phonon
/// `<n_ph> = n_B + P_d (0.4 / 0.7)^2` (`holstein_dimer_ed_selfchecks`).
#[test]
fn the_holstein_atom_has_the_closed_form_phonon_number() {
    let phonon = PhononSpec {
        nph: 12,
        omega: 0.7,
        couplings: vec![PhononCoupling {
            ops: doublon(),
            lambda: 0.4,
        }],
    };
    let model = atom(2.0, &phonon);
    let state = thermal(&model, 5.0);
    let boson = FactorId::new(model.space.n_factors() - 1);
    close(
        average(&state, &[Elem::Number(boson)]),
        0.03453977231330346,
        "the phonon number",
        1e-07,
    );
    close(
        state
            .d(FactorId::new(0), FactorId::new(1))
            .expect("the doublon"),
        0.010418971232480003,
        "the doublon",
        1e-08,
    );
}

/// The value of the key `name` of the table of a fixture.
fn entry<'a>(table: &'a Table, name: &str) -> &'a Value {
    table.get(name).expect("the key of the fixture")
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

/// The dump of the cross-check, `tests/fixtures/nqist_ed_crosscheck.toml`.
const DUMP: &str = include_str!("fixtures/nqist_ed_crosscheck.toml");

/// The table of the model `name` of the dump `fixture`.
fn dumped<'a>(fixture: &'a Table, name: &str) -> &'a Table {
    match entry(fixture, name) {
        Value::Table(found) => found,
        other => panic!("the table of {name}, not {}", other.type_name()),
    }
}

/// The numbers of the array `name` of the model `case` of the dump.
fn numbers(fixture: &Table, case: &str, name: &str) -> Vec<f64> {
    list(entry(dumped(fixture, case), name))
        .iter()
        .map(number)
        .collect()
}

/// One model of the cross-check of nQIST against PyED and Pomerol.
struct Case {
    /// The name in the dump.
    name: &'static str,

    /// The impurity before the quench.
    before: LocalHamiltonian,

    /// The impurity after the quench, at `t = 0`.
    after: LocalHamiltonian,

    /// The bath levels.
    bath: &'static [BathCoupling],

    /// The phonon `(nph, omega, lambda)`, the coupling before and after
    /// the quench, coupled to the doublon of the first orbital; `None`
    /// without a phonon.
    phonon: Option<(usize, f64, f64, f64)>,
}

const BATH_SINGLEBAND: &[BathCoupling] = &[
    BathCoupling {
        imp_mode: 0,
        eps: 0.5,
        v: 0.4,
    },
    BathCoupling {
        imp_mode: 1,
        eps: -0.3,
        v: 0.35,
    },
];

const BATH_TWOBAND: &[BathCoupling] = &[
    BathCoupling {
        imp_mode: 0,
        eps: 0.5,
        v: 0.3,
    },
    BathCoupling {
        imp_mode: 1,
        eps: -0.8,
        v: 0.35,
    },
];

const BATH_THREEBAND: &[BathCoupling] = &[
    BathCoupling {
        imp_mode: 0,
        eps: 0.5,
        v: 0.3,
    },
    BathCoupling {
        imp_mode: 1,
        eps: -0.8,
        v: 0.35,
    },
    BathCoupling {
        imp_mode: 2,
        eps: 0.9,
        v: 0.3,
    },
];

const BATH_HOLSTEIN: &[BathCoupling] = &[
    BathCoupling {
        imp_mode: 0,
        eps: 0.5,
        v: 0.4,
    },
    BathCoupling {
        imp_mode: 1,
        eps: 0.5,
        v: 0.4,
    },
];

/// The eight models of `examples/ed_crosscheck.rs`, `beta = 5`, `dt =
/// 0.05`, `nt = 12`: `singleband` quenches `U` from `2` to `2.4`,
/// `twoband_density` the same, `twoband_kanamori` `J` from `0.4` to
/// `0.6`, `twoband_kanamori_bz` `Bz` from `0.3` to `0.5`,
/// `threeband_density` `delta` from `0.8` to `1`, `threeband_kanamori`
/// `J` from `0.4` to `0.6`, `threeband_kanamori_bz` `Bz` from `0.2` to
/// `0.5`, and `holstein` the phonon coupling from `0.4` to `0.5`.
fn cases() -> Vec<Case> {
    let single = |u| LocalHamiltonian::SingleBand {
        mu: 0.0,
        u,
        eps_up: 0.15,
        eps_down: -0.1,
    };
    let two =
        |ham: fn(f64, f64, f64, f64, f64) -> LocalHamiltonian, u, j, bz| ham(0.0, u, j, 0.8, bz);
    let three = |ham: fn(f64, f64, f64, f64, f64) -> LocalHamiltonian, u, j, delta, bz| {
        ham(0.0, u, j, delta, bz)
    };
    let density = |mu, u, j, delta, bz| LocalHamiltonian::TwoBand {
        mu,
        u,
        j,
        delta,
        bz,
    };
    let kanamori = |mu, u, j, delta, bz| LocalHamiltonian::TwoBandKanamori {
        mu,
        u,
        j,
        delta,
        bz,
    };
    let three_density = |mu, u, j, delta, bz| LocalHamiltonian::ThreeBand {
        mu,
        u,
        j,
        delta,
        bz,
    };
    let three_kanamori = |mu, u, j, delta, bz| LocalHamiltonian::ThreeBandKanamori {
        mu,
        u,
        j,
        delta,
        bz,
    };
    let holstein = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: 2.0,
        eps_up: 0.0,
        eps_down: 0.0,
    };
    vec![
        Case {
            name: "singleband",
            before: single(2.0),
            after: single(2.4),
            bath: BATH_SINGLEBAND,
            phonon: None,
        },
        Case {
            name: "twoband_density",
            before: two(density, 2.0, 0.4, 0.0),
            after: two(density, 2.4, 0.4, 0.0),
            bath: BATH_TWOBAND,
            phonon: None,
        },
        Case {
            name: "twoband_kanamori",
            before: two(kanamori, 2.0, 0.4, 0.0),
            after: two(kanamori, 2.0, 0.6, 0.0),
            bath: BATH_TWOBAND,
            phonon: None,
        },
        Case {
            name: "twoband_kanamori_bz",
            before: two(kanamori, 2.0, 0.4, 0.3),
            after: two(kanamori, 2.0, 0.4, 0.5),
            bath: BATH_TWOBAND,
            phonon: None,
        },
        Case {
            name: "threeband_density",
            before: three(three_density, 2.0, 0.4, 0.8, 0.0),
            after: three(three_density, 2.0, 0.4, 1.0, 0.0),
            bath: BATH_THREEBAND,
            phonon: None,
        },
        Case {
            name: "threeband_kanamori",
            before: three(three_kanamori, 2.0, 0.4, 0.8, 0.0),
            after: three(three_kanamori, 2.0, 0.6, 0.8, 0.0),
            bath: BATH_THREEBAND,
            phonon: None,
        },
        Case {
            name: "threeband_kanamori_bz",
            before: three(three_kanamori, 2.0, 0.4, 0.8, 0.2),
            after: three(three_kanamori, 2.0, 0.4, 0.8, 0.5),
            bath: BATH_THREEBAND,
            phonon: None,
        },
        Case {
            name: "holstein",
            before: holstein,
            after: holstein,
            bath: BATH_HOLSTEIN,
            phonon: Some((16, 0.7, 0.4, 0.5)),
        },
    ]
}

/// The joint model of the `case`, before the quench or after it, and
/// the factor of its phonon.
fn model(case: &Case, after: bool) -> (Model, Option<usize>) {
    let phonon = case
        .phonon
        .map(|(nph, omega, before, quenched)| PhononSpec {
            nph,
            omega,
            couplings: vec![PhononCoupling {
                ops: doublon(),
                lambda: if after { quenched } else { before },
            }],
        });
    let hamiltonian = if after { case.after } else { case.before };
    let model = impurity_model(&hamiltonian, case.bath, phonon.as_ref()).expect("the model");
    let boson = phonon
        .is_some()
        .then_some(2 * model.n_orbitals + case.bath.len());
    (model, boson)
}

/// The model of the `case` in equilibrium against the dump: `Z`, `E_min`,
/// `<H>`, the occupations, the double occupancies, the phonon number
/// and `G(tau)`.
fn check_equilibrium(case: &Case, fixture: &Table) {
    let (beta, tolerance) = (5.0, 1e-11);
    let (model, boson) = model(case, false);
    let norb = model.n_orbitals;
    let state = thermal(&model, beta);
    let found = numbers(fixture, case.name, "equilibrium");
    close(state.shifted_partition_function(), found[0], "Z", tolerance);
    close(state.energy_min(), found[1], "E_min", tolerance);
    close(state.energy(), found[2], "<H>", tolerance);
    for m in 0..2 * norb {
        close(
            state.n(FactorId::new(m)).expect("the occupation"),
            found[3 + m],
            "the occupation",
            tolerance,
        );
    }
    let first = 3 + 2 * norb;
    for a in 0..norb {
        for b in 0..norb {
            close(
                state
                    .d(FactorId::new(a), FactorId::new(norb + b))
                    .expect("the double occupancy"),
                found[first + a * norb + b],
                "the double occupancy",
                tolerance,
            );
        }
    }
    if let Some(boson) = boson {
        close(
            average(&state, &[Elem::Number(FactorId::new(boson))]),
            found[found.len() - 1],
            "the phonon number",
            tolerance,
        );
    }
    // `G(tau)` on three points of the grid
    let ntau = whole(entry(dumped(fixture, case.name), "ntau"));
    let g_tau = numbers(fixture, case.name, "g_tau");
    let ids: Vec<FactorId> = (0..2 * norb).map(FactorId::new).collect();
    let opts = LehmannOpts {
        channels: ids.iter().map(|&mode| (mode, mode)).collect(),
        ..LehmannOpts::default()
    };
    let green = lehmann_single(&state, opts).expect("the representation");
    let taus: Vec<f64> = [ntau / 4, ntau / 2, 3 * ntau / 4]
        .iter()
        .map(|&i| beta * i as f64 / ntau as f64)
        .collect();
    for (m, &mode) in ids.iter().enumerate() {
        let values = green.tau(m, m, &taus).expect("G(tau)");
        for (k, value) in values.iter().enumerate() {
            close(
                value.re,
                g_tau[3 * m + k],
                &format!("G(tau) of the mode {}", mode.index()),
                tolerance,
            );
            close(value.im, 0.0, "the imaginary part of G(tau)", tolerance);
        }
    }
}

/// The real time of the `case` against the dump: in equilibrium at
/// `k = 6` and `12`, after the quench at `(12, 0)`, `(6, 3)` and
/// `(12, 9)`.
fn check_real_time(case: &Case, fixture: &Table) {
    let (beta, dt, nt, tolerance) = (5.0, 0.05, 12, 1e-11);
    let (before, _) = model(case, false);
    let (after, _) = model(case, true);
    let modes: Vec<usize> = (0..2 * before.n_orbitals).collect();
    let equilibrium = quench(&before, &before, nt, dt, beta, &modes, &[]);
    let quenched = quench(&before, &after, nt, dt, beta, &modes, &[]);
    let (mut at, real_time) = (0, numbers(fixture, case.name, "real_time"));
    for &m in &modes {
        for k in [6, 12] {
            for (what, value) in [
                ("G^R", equilibrium.greens_ret(FactorId::new(m), k, 0)),
                ("G^<", equilibrium.greens_les(FactorId::new(m), k, 0)),
                ("G^>", equilibrium.greens_gtr(FactorId::new(m), k, 0)),
            ] {
                let pair = (real_time[at], real_time[at + 1]);
                at += 2;
                close_complex(
                    value.expect(what),
                    pair,
                    &format!("{what} of the mode {m} in equilibrium at k = {k}"),
                    tolerance,
                );
            }
        }
    }
    let (mut at, quench) = (0, numbers(fixture, case.name, "quench"));
    for &m in &modes {
        for (n, np) in [(12, 0), (6, 3), (12, 9)] {
            for (what, value) in [
                ("G^R", quenched.greens_ret(FactorId::new(m), n, np)),
                ("G^<", quenched.greens_les(FactorId::new(m), n, np)),
                ("G^>", quenched.greens_gtr(FactorId::new(m), n, np)),
            ] {
                let pair = (quench[at], quench[at + 1]);
                at += 2;
                close_complex(
                    value.expect(what),
                    pair,
                    &format!("{what} of the mode {m} after the quench at ({n}, {np})"),
                    tolerance,
                );
            }
        }
    }
}

/// The eight models of the cross-check in equilibrium.
#[test]
fn the_cross_check_models_in_equilibrium() {
    let fixture = fir::toml::parse(DUMP).expect("the TOML");
    for case in &cases() {
        check_equilibrium(case, &fixture);
    }
}

/// The models of the cross-check up to 256 states in real time.
#[test]
fn the_cross_check_models_in_real_time() {
    let fixture = fir::toml::parse(DUMP).expect("the TOML");
    for case in cases() {
        if case.name.starts_with("threeband") {
            continue;
        }
        check_real_time(&case, &fixture);
    }
}

/// The three-band models of the cross-check, 512 states each, in real
/// time.
#[test]
#[ignore = "about ten minutes in a debug build, run in release"]
fn the_three_band_models_in_real_time() {
    let fixture = fir::toml::parse(DUMP).expect("the TOML");
    for case in cases() {
        if case.name.starts_with("threeband") {
            check_real_time(&case, &fixture);
        }
    }
}
