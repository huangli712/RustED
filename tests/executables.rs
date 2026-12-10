//
// Project : RustED (风荷)
// File    : tests/executables.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the executables on fixed parameters against the library
//

//! Every executable runs on fixed parameters and its output is compared
//! with what the library gives for the same parameters, value by value.

#[allow(dead_code)]
mod common;

use std::cell::RefCell;
use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;

use common::fixture::Fixture;

use rusted::{
    Analysis, BathMethod, BlockBasis, Broadening, Charge, Complex, CoulombTensor, CrystalField,
    DiagOpts, Diagonalized, DmftHistory, DmftOpts, Elem, Error, Expr, Factor, FactorId,
    FullSpectrum, Geometry, Heisenberg, ImpurityInput, ImpurityOutput, ImpuritySolver, InterShell,
    KanamoriParams, LanczosReport, LanczosSolver, LehmannOpts, Light, Matrix, Model, RealTime,
    RixsOpts, Sector, Shell, Shells, SolverMode, Space, Spin, Term, ThermalState, Transition,
    TransitionKind, Width, XasOpts,
};

use rusted::{
    bethe_delta, bethe_dmft, coulomb_expr, crystal_field, diagonalize, heisenberg_model,
    hubbard_atom, hubbard_chain, hubbard_dimer, iomega, kanamori_cluster, lehmann_single,
    outgoing_operators, rixs, spectroscopy_sectors, spin_orbit, transition_operators, uniform_grid,
    wigner_3j, xas,
};

/// The command line of the reference file of `rusted-dmft`.
const DMFT: &[&str] = &[
    "--beta",
    "10",
    "--n",
    "32",
    "--levels",
    "3",
    "--max-iter",
    "40",
    "--tolerance",
    "1e-6",
];

/// The command line of the reference file of `rusted-impurity`.
const IMPURITY: &[&str] = &[
    "--model",
    "atom",
    "--u",
    "4",
    "--mu",
    "1.7",
    "--beta",
    "10",
    "--n-tau",
    "11",
    "--n-iw",
    "8",
    "--omega-min",
    "-6",
    "--omega-max",
    "6",
    "--n-omega",
    "13",
    "--eta",
    "0.2",
];

/// The command line of the reference file of `rusted-spin`.
const SPIN: &[&str] = &[
    "--lattice",
    "ring",
    "--sites",
    "6",
    "--j",
    "1",
    "--delta",
    "0.8",
    "--field",
    "0.1",
    "--levels",
    "5",
    "--states",
    "12",
];

/// The command line of the reference file of `rusted-quench`.
const QUENCH: &[&str] = &[
    "--model",
    "dimer",
    "--t",
    "0.5",
    "--u0",
    "0",
    "--u1",
    "1",
    "--mu",
    "0.3",
    "--beta",
    "5",
    "--observable",
    "double",
    "--t-max",
    "8",
    "--n-t",
    "9",
];

/// The command line of the reference file of `rusted-xas`: the `siam`
/// preset on the parameters of the EDRIXS fixture `spectra_siam`, on a
/// grid of 41 incident energies and 21 energy losses; every second
/// absorption point and every point of the scattering lies on the grid
/// of the fixture.
const XAS: &[&str] = &[
    "--model",
    "siam",
    "--polarization",
    "pi",
    "--beta",
    "38.68174036839847",
    "--eta",
    "0.2",
    "--gamma-h",
    "0.2",
    "--gamma-f",
    "0.1",
    "--omega-min",
    "4.516666666666623",
    "--omega-max",
    "7.26666666666663",
    "--n-omega",
    "41",
    "--omega-in",
    "5.517666666666626,6.260166666666628",
    "--loss-min",
    "0",
    "--loss-max",
    "5",
    "--n-loss",
    "21",
    "--angle",
    "150",
];

/// The output of an executable: the tokens of every line, the comments
/// left out.
#[derive(Clone, Debug)]
struct Output {
    /// The tokens of a line, its name first.
    rows: Vec<Vec<String>>,
}

impl Output {
    /// The executable on the `args`: its output, the executable must
    /// succeed.
    fn run(executable: &str, args: &[&str]) -> Output {
        let out = Command::new(executable)
            .args(args)
            .output()
            .expect("the executable");
        assert!(
            out.status.success(),
            "the executable failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).expect("the output");
        Output {
            rows: text
                .lines()
                .filter(|line| !line.starts_with('#'))
                .map(|line| line.split_whitespace().map(str::to_owned).collect())
                .collect(),
        }
    }

    /// The rows of the name, the name left out.
    fn rows(&self, name: &str) -> Vec<&[String]> {
        self.rows
            .iter()
            .filter(|row| row[0] == name)
            .map(|row| &row[1..])
            .collect()
    }

    /// The numbers of the row of the name, which must be the only one.
    fn numbers(&self, name: &str) -> Vec<f64> {
        let rows = self.rows(name);
        assert_eq!(rows.len(), 1, "the rows of {name}");
        numbers(rows[0])
    }
}

/// The tokens as numbers.
fn numbers(tokens: &[String]) -> Vec<f64> {
    tokens
        .iter()
        .map(|token| token.parse().expect("a number"))
        .collect()
}

/// `x` against `y` within `1e-10`.
fn close(x: f64, y: f64, what: &str) {
    assert!(
        (x - y).abs() <= 1e-10 * (1.0 + y.abs()),
        "{what}: {x} against {y}"
    );
}

/// The vectors entry by entry.
fn close_vectors(x: &[f64], y: &[f64], what: &str) {
    assert_eq!(x.len(), y.len(), "{what}");
    for (a, b) in x.iter().zip(y) {
        close(*a, *b, what);
    }
}

/// The sectors of the particle number of the `modes` modes of the
/// `space`, as Fock blocks.
fn number_blocks(space: &Space, modes: usize) -> Vec<BlockBasis> {
    (0..=modes)
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("the sector")))
        .collect()
}

/// The value of the `key` on the command line `args`, `None` without it.
fn value<'a>(args: &[&'a str], key: &str) -> Option<&'a str> {
    args.iter().position(|arg| *arg == key).map(|k| args[k + 1])
}

/// The number of the `key` on the command line `args`, `default` without
/// it.
fn real_of(args: &[&str], key: &str, default: &str) -> f64 {
    value(args, key)
        .unwrap_or(default)
        .parse()
        .expect("a number")
}

/// The count of the `key` on the command line `args`, `default` without
/// it.
fn count_of(args: &[&str], key: &str, default: &str) -> usize {
    value(args, key)
        .unwrap_or(default)
        .parse()
        .expect("a count")
}

/// The model of `rusted-impurity` on the command line `args`, with the
/// defaults of the program.
fn impurity_model(args: &[&str]) -> Model {
    let (u, mu, t) = (
        real_of(args, "--u", "4.0"),
        real_of(args, "--mu", "2.0"),
        real_of(args, "--t", "0.5"),
    );
    match value(args, "--model").unwrap_or("atom") {
        "atom" => hubbard_atom(u, mu),
        "dimer" => hubbard_dimer(t, u, mu),
        "chain" => hubbard_chain(count_of(args, "--sites", "3"), t, u, mu),
        "kanamori" => kanamori_cluster(&KanamoriParams {
            mu,
            ..KanamoriParams::uniform(
                count_of(args, "--orbitals", "3"),
                u,
                real_of(args, "--up", "3.0"),
                real_of(args, "--j", "0.6"),
            )
        }),
        other => panic!("no model {other}"),
    }
    .expect("the model")
}

/// `rusted-impurity` on the command line `args` is the library: the
/// thermodynamic quantities, the occupations, `G(tau)`, `G(i omega)` and
/// the spectral function of every mode.
fn impurity_is_the_library(args: &[&str]) {
    let out = Output::run(env!("CARGO_BIN_EXE_rusted-impurity"), args);
    let model = impurity_model(args);
    let (beta, eta) = (
        real_of(args, "--beta", "10.0"),
        real_of(args, "--eta", "0.1"),
    );
    let (n_tau, n_iw, n_omega) = (
        count_of(args, "--n-tau", "21"),
        count_of(args, "--n-iw", "32"),
        count_of(args, "--n-omega", "121"),
    );
    let (omega_min, omega_max) = (
        real_of(args, "--omega-min", "-6.0"),
        real_of(args, "--omega-max", "6.0"),
    );
    let modes: Vec<FactorId> = (0..model.space.n_factors()).map(FactorId::new).collect();
    let blocks = number_blocks(&model.space, modes.len());
    let dense = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts::default(),
    )
    .expect("the spectrum");
    let state = ThermalState::new(dense, beta).expect("the thermal state");
    let found = out.numbers("energy");
    close(found[0], state.energy(), "the energy");
    let found = out.numbers("free");
    close(
        found[0],
        state.free_energy().expect("the free energy"),
        "the free energy",
    );
    let found = out.numbers("entropy");
    close(found[0], state.entropy(), "the entropy");
    let found = out.numbers("heat");
    close(found[0], state.heat_capacity(), "the heat capacity");
    let found = out.numbers("ln-partition");
    close(
        found[0],
        state.ln_partition_function(),
        "the logarithm of the partition function",
    );
    let expected: Vec<f64> = modes
        .iter()
        .map(|&mode| state.n(mode).expect("an occupation"))
        .collect();
    close_vectors(&out.numbers("occupation"), &expected, "the occupations");
    // the Green's functions and the spectral function, a column per mode
    let opts = LehmannOpts {
        channels: modes.iter().map(|&mode| (mode, mode)).collect(),
        ..LehmannOpts::default()
    };
    let lehmann = lehmann_single(&state, opts.clone()).expect("the representation");
    let taus = uniform_grid(0.0, beta, n_tau).expect("the grid");
    let omega = uniform_grid(omega_min, omega_max, n_omega).expect("the grid");
    let ns: Vec<i64> = (0..n_iw).map(|n| n as i64).collect();
    let mut in_time: Vec<Vec<f64>> = Vec::new();
    let mut on_matsubara: Vec<Vec<Complex>> = Vec::new();
    let mut spectral: Vec<Vec<f64>> = Vec::new();
    for a in 0..modes.len() {
        in_time.push(
            lehmann
                .tau(a, a, &taus)
                .expect("G(tau)")
                .iter()
                .map(|z| z.re)
                .collect(),
        );
        let list = lehmann.term_list(a, a, &opts).expect("the terms");
        on_matsubara.push(list.iomega(&ns));
        spectral.push(
            list.spectral_function(&omega, eta)
                .expect("the spectral function"),
        );
    }
    let rows = out.rows("g_tau");
    assert_eq!(rows.len(), taus.len());
    for (k, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], taus[k], "tau");
        for a in 0..modes.len() {
            close(found[1 + a], in_time[a][k], "G(tau)");
        }
    }
    let rows = out.rows("g_iw");
    assert_eq!(rows.len(), ns.len());
    for (n, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], n as f64, "the Matsubara index");
        close(found[1], iomega(beta, ns[n]), "the Matsubara frequency");
        for a in 0..modes.len() {
            let z = on_matsubara[a][n];
            close(found[2 + 2 * a], z.re, "the real part of G(i omega)");
            close(found[3 + 2 * a], z.im, "the imaginary part of G(i omega)");
        }
    }
    let rows = out.rows("a_omega");
    assert_eq!(rows.len(), omega.len());
    for (k, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], omega[k], "the frequency");
        for a in 0..modes.len() {
            close(found[1 + a], spectral[a][k], "the spectral function");
        }
    }
}

/// `rusted-impurity` on its reference command line and on its other
/// models is the library.
#[test]
fn the_impurity_executable_is_the_library() {
    impurity_is_the_library(IMPURITY);
    // the grid and the thermodynamics of the other models
    let grid = [
        "--beta",
        "10",
        "--n-tau",
        "11",
        "--n-iw",
        "8",
        "--omega-min",
        "-6",
        "--omega-max",
        "6",
        "--n-omega",
        "13",
        "--eta",
        "0.2",
    ];
    for model in [
        &["--model", "dimer", "--u", "3", "--t", "0.7", "--mu", "1.2"][..],
        &[
            "--model", "chain", "--sites", "3", "--u", "2", "--t", "0.5", "--mu", "1",
        ][..],
        &[
            "--model",
            "kanamori",
            "--orbitals",
            "3",
            "--u",
            "4",
            "--up",
            "3",
            "--j",
            "0.6",
            "--mu",
            "2.4",
        ][..],
    ] {
        let args: Vec<&str> = model.iter().chain(&grid).copied().collect();
        impurity_is_the_library(&args);
    }
}

/// `rusted-spin` on the command line `args` is the library: the lowest
/// levels with their degeneracy and the gap, and the correlations of the
/// ground state, all from the full spectrum.
fn spin_is_the_library(args: &[&str]) {
    let (sites, wanted) = (
        count_of(args, "--sites", "8"),
        count_of(args, "--levels", "4"),
    );
    let (j, delta, field, degeneracy) = (
        real_of(args, "--j", "1.0"),
        real_of(args, "--delta", "1.0"),
        real_of(args, "--field", "0.0"),
        real_of(args, "--degeneracy", "1e-9"),
    );
    let out = Output::run(env!("CARGO_BIN_EXE_rusted-spin"), args);
    let mut bonds: Vec<(usize, usize, f64, f64)> =
        (0..sites - 1).map(|i| (i, i + 1, j, delta)).collect();
    match value(args, "--lattice").unwrap_or("chain") {
        "chain" => {}
        "ring" => bonds.push((sites - 1, 0, j, delta)),
        other => panic!("no lattice {other}"),
    }
    let model = heisenberg_model(&Heisenberg {
        sites: vec![1; sites],
        bonds,
        field,
    })
    .expect("the model");
    let blocks: Vec<BlockBasis> = (0..=sites)
        .map(|k| {
            BlockBasis::Fock(
                Sector::new(&model.space, &[Charge::Sz(2 * k as isize - sites as isize)])
                    .expect("the sector"),
            )
        })
        .collect();
    let dense = diagonalize(
        &model.hamiltonian,
        &model.space,
        &blocks,
        &DiagOpts::default(),
    )
    .expect("the spectrum");
    // the levels of the spectrum: the energies within `degeneracy` of one
    // level merged
    let mut energies: Vec<f64> = dense
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    energies.sort_by(f64::total_cmp);
    let mut levels: Vec<(f64, usize)> = Vec::new();
    for energy in energies {
        match levels.last_mut() {
            Some((found, count)) if energy - *found <= degeneracy * (1.0 + energy.abs()) => {
                *count += 1;
            }
            _ => levels.push((energy, 1)),
        }
    }
    let rows = out.rows("level");
    assert_eq!(rows.len(), wanted);
    for (k, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], k as f64, "the index of the level");
        close(found[1], levels[k].0, "the energy of the level");
        close(found[2], levels[k].1 as f64, "the degeneracy of the level");
        close(found[3], levels[k].0 - levels[0].0, "the gap");
    }
    // the ground level is one state: its correlations are those of the
    // thermal state at a large inverse temperature
    assert_eq!(levels[0].1, 1);
    let state = ThermalState::new(dense, 200.0).expect("the thermal state");
    let rows = out.rows("correlation");
    assert_eq!(rows.len(), sites);
    close(numbers(rows[0])[1], 0.75, "S . S on the site");
    for (r, row) in rows.iter().enumerate().skip(1) {
        let (i, j) = (FactorId::new(0), FactorId::new(r));
        let dot = Expr::from_terms(vec![
            Term::new(Complex::ONE, vec![Elem::Sz(i), Elem::Sz(j)]),
            Term::new(Complex::from(0.5), vec![Elem::Splus(i), Elem::Sminus(j)]),
            Term::new(Complex::from(0.5), vec![Elem::Sminus(i), Elem::Splus(j)]),
        ]);
        let expected = state.expectation(&dot).expect("the correlation").re;
        close(numbers(row)[1], expected, "the correlation");
    }
}

/// `rusted-spin` on its reference command line, a ring, and on a chain
/// is the library.
#[test]
fn the_spin_executable_is_the_library() {
    spin_is_the_library(SPIN);
    spin_is_the_library(&[
        "--lattice",
        "chain",
        "--sites",
        "6",
        "--j",
        "1.5",
        "--levels",
        "4",
        "--states",
        "10",
    ]);
}

/// A space of `count` spin orbitals `2 a + s`.
fn shell_space(count: usize) -> Space {
    Space::new(
        (0..count)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("the space")
}

/// `level` times the number operator of every mode of `modes`.
fn levels(level: f64, modes: &[FactorId]) -> Expr {
    Expr::from_terms(
        modes
            .iter()
            .map(|id| Term::new(Complex::from(level), vec![Elem::Number(*id)]))
            .collect(),
    )
}

/// The orbital matrix `h` over the spin orbitals `2 a + s`.
fn with_spin(h: &Matrix) -> Matrix {
    let order = h.nrows();
    let mut full = Matrix::zeros(2 * order);
    for a in 0..order {
        for b in 0..order {
            for s in 0..2 {
                full.set(2 * a + s, 2 * b + s, h.get(a, b));
            }
        }
    }
    full
}

/// The Zeeman term `bz 2 S_z` over the spin orbitals `2 a + s` of
/// `modes`.
fn zeeman(bz: f64, modes: &[FactorId]) -> Expr {
    Expr::from_terms(
        modes
            .chunks(2)
            .flat_map(|pair| {
                [
                    Term::new(Complex::from(bz), vec![Elem::Number(pair[0])]),
                    Term::new(Complex::from(-bz), vec![Elem::Number(pair[1])]),
                ]
            })
            .collect(),
    )
}

/// The radial matrix element that gives the dipole transition operator of
/// EDRIXS itself from the one of RustED, the inverse of
/// `sqrt((2 lc + 1) / (2 lv + 1)) C(lc 0 1 0 | lv 0)` with
/// `C(j1 0 j2 0 | J 0) = (-1)^(j1 - j2) sqrt(2 J + 1) (j1 j2 J; 0 0 0)`.
fn radial(lc: usize, lv: usize) -> f64 {
    let sign = if (lc + 1).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    let clebsch =
        sign * ((2 * lv + 1) as f64).sqrt() * wigner_3j(2 * lc as i64, 0, 2, 0, 2 * lv as i64, 0);
    1.0 / ((2.0 * lc as f64 + 1.0) / (2.0 * lv as f64 + 1.0)).sqrt() / clebsch
}

/// The `1v1c` preset of `rusted-xas`: a `d^8` ion over a full `p` core
/// shell, the space, the Hamiltonian, the transition, the valence shells
/// of the initial state and their electrons.
fn ion() -> (Space, Expr, Transition, Vec<Vec<FactorId>>, Vec<usize>) {
    let space = shell_space(16);
    let ids: Vec<FactorId> = (0..16).map(FactorId::new).collect();
    let (valence, core) = (ids[..10].to_vec(), ids[10..].to_vec());
    let shells = Shells {
        shells: vec![
            Shell {
                l: 2,
                f: vec![6.0, 5.0, 3.5],
            },
            Shell {
                l: 1,
                f: vec![6.0, 3.0],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![4.0, 2.0],
            g: vec![2.0, 1.0],
        }],
    };
    let field = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("the field"));
    let h = coulomb_expr(
        &space,
        &CoulombTensor::from_shells(&shells).expect("the tensor"),
        &ids,
    )
    .expect("the Coulomb")
        + levels(-7.0, &core)
        + Expr::from_one_body(&space, &valence, &spin_orbit(2, 0.08)).expect("one body")
        + Expr::from_one_body(&space, &core, &spin_orbit(1, 0.6)).expect("one body")
        + Expr::from_one_body(&space, &valence, &field).expect("one body")
        + zeeman(0.02, &valence);
    let transition = Transition {
        core,
        valence: valence.clone(),
        kind: TransitionKind::Dipole {
            radial: radial(1, 2),
        },
    };
    (space, h, transition, vec![valence], vec![8])
}

/// The absorption of the `light`, its polarization channels averaged.
fn absorption(
    space: &Space,
    transition: &Transition,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &Light,
    opts: &XasOpts,
) -> Vec<f64> {
    let direction = if matches!(light, Light::Isotropic) {
        None
    } else {
        Some([0.0, 0.0, -1.0])
    };
    let operators =
        transition_operators(space, transition, light, direction).expect("the operators");
    let mut intensity = vec![0.0f64; opts.omega.len()];
    for d in &operators {
        let found = xas(initial, hole, d, opts).expect("the absorption");
        for (sum, value) in intensity.iter_mut().zip(&found.intensity) {
            *sum += value / operators.len() as f64;
        }
    }
    intensity
}

/// The scattering of the `light` counted in the polarization of the
/// `geometry`: the incoming channels averaged, the outgoing ones summed.
fn scattering(
    space: &Space,
    transition: &Transition,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &Light,
    geometry: Geometry,
    opts: &RixsOpts,
) -> Vec<Vec<f64>> {
    let incoming =
        transition_operators(space, transition, light, Some([0.0, 0.0, -1.0])).expect("operators");
    let outgoing = outgoing_operators(space, transition, light, geometry).expect("the emission");
    let mut intensity = vec![vec![0.0f64; opts.loss.len()]; opts.omega_in.len()];
    for d_in in &incoming {
        for d_out in &outgoing {
            let found = rixs(initial, hole, d_in, d_out, opts).expect("the scattering");
            for (sum, row) in intensity.iter_mut().zip(&found.intensity) {
                for (total, value) in sum.iter_mut().zip(row) {
                    *total += value / incoming.len() as f64;
                }
            }
        }
    }
    intensity
}

/// The largest amount by which `found` misses `expected`, in units of
/// `relative` times the peak `peak` floored at `floor`.
fn miss(found: &[f64], expected: &[f64], peak: f64, floor: f64, relative: f64) -> f64 {
    let scale = relative * peak.max(floor);
    found
        .iter()
        .zip(expected)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
        / scale
}

/// `rusted-quench` on the command line `args` is the library: `<O(t)>`
/// after the quench.
fn quench_is_the_library(args: &[&str]) {
    let out = Output::run(env!("CARGO_BIN_EXE_rusted-quench"), args);
    let (t, u0, u1, mu, beta, t_max) = (
        real_of(args, "--t", "0.5"),
        real_of(args, "--u0", "0.0"),
        real_of(args, "--u1", "1.0"),
        real_of(args, "--mu", "0.0"),
        real_of(args, "--beta", "5.0"),
        real_of(args, "--t-max", "10.0"),
    );
    let n_t = count_of(args, "--n-t", "101");
    let make = |u: f64| match value(args, "--model").unwrap_or("dimer") {
        "atom" => hubbard_atom(u, mu),
        "dimer" => hubbard_dimer(t, u, mu),
        other => panic!("no model {other}"),
    };
    let (before, after) = (
        make(u0).expect("the model before"),
        make(u1).expect("the model after"),
    );
    let blocks = number_blocks(&after.space, after.space.n_factors());
    let evolution = RealTime::quench_constant(
        &before.hamiltonian,
        &after.hamiltonian,
        &after.space,
        &blocks,
        beta,
        &DiagOpts::default(),
    )
    .expect("the evolution");
    // the observable: the modes `2 i + s` of the site `i`
    let sites = after.space.n_factors() / 2;
    let observable = match value(args, "--observable").unwrap_or("double") {
        "double" => Expr::from_terms(
            (0..sites)
                .map(|i| {
                    Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Number(FactorId::new(2 * i)),
                            Elem::Number(FactorId::new(2 * i + 1)),
                        ],
                    )
                })
                .collect(),
        ),
        "number" => Expr::from_terms(
            (0..2 * sites)
                .map(|m| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(m))]))
                .collect(),
        ),
        "energy" => after.hamiltonian.clone(),
        other => panic!("no observable {other}"),
    };
    let grid = uniform_grid(0.0, t_max, n_t).expect("the grid");
    let expected = evolution
        .expectation(&observable, &grid)
        .expect("the expectation");
    let rows = out.rows("expectation");
    assert_eq!(rows.len(), grid.len());
    for (k, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], grid[k], "the time");
        close(found[1], expected[k].re, "the real part of <O(t)>");
        close(found[2], expected[k].im, "the imaginary part of <O(t)>");
    }
}

/// `rusted-quench` on its reference command line and on its other models
/// and observables is the library.
#[test]
fn the_quench_executable_is_the_library() {
    quench_is_the_library(QUENCH);
    for case in [
        &[
            "--model",
            "atom",
            "--u0",
            "4",
            "--u1",
            "2",
            "--mu",
            "1",
            "--observable",
            "number",
        ][..],
        &[
            "--model",
            "dimer",
            "--t",
            "0.8",
            "--u0",
            "1",
            "--u1",
            "3",
            "--mu",
            "0.5",
            "--observable",
            "energy",
        ][..],
        &[
            "--model",
            "dimer",
            "--u0",
            "2",
            "--u1",
            "0",
            "--observable",
            "double",
        ][..],
    ] {
        let args: Vec<&str> = case
            .iter()
            .chain(&["--beta", "5", "--t-max", "8", "--n-t", "9"])
            .copied()
            .collect();
        quench_is_the_library(&args);
    }
}

/// `rusted-xas` on the `1v1c` preset is the library: the absorption and
/// the scattering of the left circular polarization.
#[test]
fn the_xas_executable_is_the_library() {
    let out = Output::run(
        env!("CARGO_BIN_EXE_rusted-xas"),
        &[
            "--model",
            "1v1c",
            "--beta",
            "10",
            "--polarization",
            "left",
            "--eta",
            "0.3",
            "--gamma-h",
            "0.2",
            "--gamma-f",
            "0.1",
            "--omega-min",
            "4",
            "--omega-max",
            "8",
            "--n-omega",
            "17",
            "--omega-in",
            "5.4,5.8",
            "--loss-min",
            "0",
            "--loss-max",
            "2",
            "--n-loss",
            "11",
            "--angle",
            "90",
            "--f-pp",
            "6,3",
        ],
    );
    let (beta, eta, gamma_h, gamma_f) = (10.0, 0.3, 0.2, 0.1);
    let (space, h, transition, groups, counts) = ion();
    let occupations: Vec<(&[FactorId], usize)> = groups
        .iter()
        .map(|group| group.as_slice())
        .zip(counts.iter().copied())
        .collect();
    let (first, holes) =
        spectroscopy_sectors(&space, &h, &h, &transition, &occupations).expect("the sectors");
    let blocks = |sectors: &[Sector]| -> Vec<BlockBasis> {
        sectors.iter().cloned().map(BlockBasis::Fock).collect()
    };
    let first =
        diagonalize(&h, &space, &blocks(&first), &DiagOpts::default()).expect("the initial states");
    let hole = diagonalize(&h, &space, &blocks(&holes), &DiagOpts::default())
        .expect("the intermediate states");
    let initial = ThermalState::new(first, beta).expect("the thermal state");
    let krylov: usize = hole.blocks.iter().map(|block| block.evals.len()).sum();
    let light = Light::Circular {
        handedness: 1,
        axis: [0.0, 0.0, -1.0],
    };
    // the absorption
    let omega = uniform_grid(4.0, 8.0, 17).expect("the grid");
    let xas_opts = XasOpts {
        omega: omega.clone(),
        edge: 0.0,
        cutoff: 1e-12,
        broadening: Broadening::Lorentzian(eta),
        width: Width::Constant,
        tolerance: 1e-8,
        krylov,
    };
    let expected = absorption(&space, &transition, &initial, &hole, &light, &xas_opts);
    let rows = out.rows("xas");
    assert_eq!(rows.len(), omega.len());
    for (k, row) in rows.iter().enumerate() {
        let found = numbers(row);
        close(found[0], omega[k], "the incident energy");
        close(found[1], expected[k], "the absorption");
    }
    // the scattering, in the pi and in the sigma polarization
    let loss = uniform_grid(0.0, 2.0, 11).expect("the grid");
    let omega_in = vec![5.4, 5.8];
    let rixs_opts = RixsOpts {
        omega_in: omega_in.clone(),
        loss: loss.clone(),
        edge: 0.0,
        gamma_h,
        cutoff: 1e-12,
        broadening: Broadening::Lorentzian(gamma_f),
        width: Width::Constant,
        elastic: true,
        elastic_tolerance: 0.0,
        tolerance: 1e-8,
        krylov,
    };
    for (name, analysis) in [("rixs_pi", Analysis::Pi), ("rixs_sigma", Analysis::Sigma)] {
        let geometry = Geometry {
            incoming: [0.0, 0.0, -1.0],
            angle: 90.0 * PI / 180.0,
            azimuth: 0.0,
            analysis,
        };
        let expected = scattering(
            &space,
            &transition,
            &initial,
            &hole,
            &light,
            geometry,
            &rixs_opts,
        );
        let rows = out.rows(name);
        assert_eq!(rows.len(), omega_in.len() * loss.len());
        for (a, &w) in omega_in.iter().enumerate() {
            for (b, &l) in loss.iter().enumerate() {
                let found = numbers(rows[a * loss.len() + b]);
                close(found[0], w, "the incident energy");
                close(found[1], l, "the energy loss");
                close(found[2], expected[a][b], "the intensity of the scattering");
            }
        }
    }
}

/// `rusted-xas` on every preset with the parameters of its EDRIXS
/// fixture is the fixture: the absorption within `1e-8` of the peak of
/// its channel and the scattering within `1e-8` of the peak of its
/// incident energy, the Slater integrals given on the command line, key
/// by key.
#[test]
fn the_xas_executable_agrees_with_edrixs() {
    for (model, case, slater) in [
        (
            "siam",
            "spectra_siam",
            &[
                "--f-ss", "3", "--f-pp", "4,2", "--f-ps", "1.5", "--g-ps", "0.8",
            ][..],
        ),
        (
            "1v1c",
            "spectra_1v1c",
            &[
                "--f-dd", "6,5,3.5", "--f-pp", "6,3", "--f-pd", "4,2", "--g-pd", "2,1",
            ][..],
        ),
        (
            "2v1c",
            "spectra_2v1c",
            &[
                "--f-dd", "6,5,3.5", "--f-pp", "4,2", "--f-ss", "3", "--f-pd", "4,2", "--g-pd",
                "2,1", "--f-ds", "1", "--g-ds", "1", "--f-ps", "1", "--g-ps", "0.5",
            ][..],
        ),
    ] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/edrixs")
            .join(case);
        let fixture = Fixture::load(&dir).expect("the fixture");
        let number = |name: &str| fixture.data[name].as_f64().expect("a number");
        let vector = |name: &str| -> Vec<f64> {
            fixture.data[name]
                .as_array()
                .expect("an array")
                .iter()
                .map(|value| value.as_f64().expect("a number"))
                .collect()
        };
        let channel_values = |group: &str, channel: &str| -> Vec<f64> {
            fixture.data[group][channel]
                .as_array()
                .expect("an array")
                .iter()
                .map(|value| value.as_f64().expect("a number"))
                .collect()
        };
        let channel_number =
            |group: &str, channel: &str| fixture.data[group][channel].as_f64().expect("a number");
        let text = |values: &[f64]| -> String {
            values
                .iter()
                .map(|value| format!("{value:?}"))
                .collect::<Vec<String>>()
                .join(",")
        };
        let (beta, gamma_c, gamma_f) = (number("beta"), number("gamma_c"), number("gamma_f"));
        let omega = vector("ominc");
        let inc = vector("inc");
        let loss = vector("eloss");
        let angle = (number("thin") + number("thout")) * 180.0 / PI;
        for channel in ["pi", "sigma", "left", "right", "isotropic"] {
            let (beta_text, gamma_c_text, gamma_f_text) =
                (text(&[beta]), text(&[gamma_c]), text(&[gamma_f]));
            let (omega_in_text, angle_text) = (text(&inc), text(&[angle]));
            let strings: Vec<String> = [
                "--model",
                model,
                "--polarization",
                channel,
                "--beta",
                &beta_text,
                "--eta",
                &gamma_c_text,
                "--gamma-h",
                &gamma_c_text,
                "--gamma-f",
                &gamma_f_text,
                "--omega-min",
                &text(&omega[..1]),
                "--omega-max",
                &text(&omega[omega.len() - 1..]),
                "--n-omega",
                &omega.len().to_string(),
                "--omega-in",
                &omega_in_text,
                "--loss-min",
                &text(&loss[..1]),
                "--loss-max",
                &text(&loss[loss.len() - 1..]),
                "--n-loss",
                &loss.len().to_string(),
                "--angle",
                &angle_text,
            ]
            .iter()
            .chain(slater.iter())
            .map(|text| (*text).to_owned())
            .collect();
            let args: Vec<&str> = strings.iter().map(String::as_str).collect();
            let out = Output::run(env!("CARGO_BIN_EXE_rusted-xas"), &args);
            // the absorption
            let expected = channel_values("xas", channel);
            let peak = channel_number("xas_peak", channel);
            let found: Vec<f64> = out.rows("xas").iter().map(|row| numbers(row)[1]).collect();
            assert_eq!(found.len(), expected.len());
            let missed = miss(&found, &expected, peak, peak, 1e-8);
            assert!(
                missed <= 1.0,
                "{case}, the {channel} absorption misses the fixture by {missed} tolerances"
            );
            // the scattering of the polarized channels, in the pi and in the
            // sigma polarization
            for (name, analysis) in [("rixs_pi", "pi"), ("rixs_sigma", "sigma")] {
                let key = format!("{channel}_{analysis}");
                if fixture.data["rixs"].get(&key).is_none() {
                    continue;
                }
                let expected: Vec<Vec<f64>> = fixture.data["rixs"][&key]
                    .as_array()
                    .expect("an array")
                    .iter()
                    .map(|row| {
                        row.as_array()
                            .expect("an array")
                            .iter()
                            .map(|value| value.as_f64().expect("a number"))
                            .collect()
                    })
                    .collect();
                let peaks = channel_values("rixs_peak", &key);
                let floor = 1e-6 * peaks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let rows = out.rows(name);
                assert_eq!(rows.len(), inc.len() * loss.len());
                for (a, peak) in peaks.iter().enumerate() {
                    let found: Vec<f64> = (0..loss.len())
                        .map(|b| numbers(rows[a * loss.len() + b])[2])
                        .collect();
                    let missed = miss(&found, &expected[a], *peak, floor, 1e-8);
                    assert!(
                        missed <= 1.0,
                        "{case}, the {key} scattering at the incident energy {a} misses the fixture by {missed} tolerances"
                    );
                }
            }
        }
    }
}

/// The output of the executable on the command line `args`, the
/// comments included.
fn stdout(executable: &str, args: &[&str]) -> String {
    let out = Command::new(executable)
        .args(args)
        .output()
        .expect("the executable");
    assert!(
        out.status.success(),
        "the executable failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("the output")
}

/// The reference file of the program `name`, in
/// `tests/executables/expected`: the output of its reference command
/// line, checked by hand the first time it was made.
fn reference(name: &str) -> String {
    std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/executables/expected")
            .join(format!("{name}.txt")),
    )
    .expect("the reference file")
}

/// The output `found` against the reference `expected`: a comment as
/// text, another line token by token, a number against a number within
/// `1e-10`.
fn against_reference(found: &str, expected: &str, what: &str) {
    let (found, expected): (Vec<&str>, Vec<&str>) =
        (found.lines().collect(), expected.lines().collect());
    assert_eq!(found.len(), expected.len(), "{what}: the number of lines");
    for (a, b) in found.iter().zip(&expected) {
        if a.starts_with('#') || b.starts_with('#') {
            assert_eq!(a, b, "{what}: a comment");
            continue;
        }
        let (x, y): (Vec<&str>, Vec<&str>) = (
            a.split_whitespace().collect(),
            b.split_whitespace().collect(),
        );
        assert_eq!(x.len(), y.len(), "{what}: {a}");
        for (p, q) in x.iter().zip(&y) {
            match (p.parse::<f64>(), q.parse::<f64>()) {
                (Ok(p), Ok(q)) => close(p, q, what),
                _ => assert_eq!(p, q, "{what}: {a}"),
            }
        }
    }
}

/// The program gives its reference file on its reference command line.
fn reproduced(program: &str, executable: &str, args: &[&str]) {
    against_reference(&stdout(executable, args), &reference(program), program);
}

/// `rusted-dmft` gives its reference file.
#[test]
fn the_dmft_reference_file_is_reproduced() {
    reproduced("rusted-dmft", env!("CARGO_BIN_EXE_rusted-dmft"), DMFT);
}

/// The command line of the loop by the Lanczos solver: the parameters
/// of `tests/dmft_bethe.rs`, sixteen Matsubara points, and the keys of
/// the solver away from their defaults.
const LANCZOS: &[&str] = &[
    "--u",
    "2",
    "--beta",
    "15",
    "--n",
    "16",
    "--levels",
    "3",
    "--max-iter",
    "60",
    "--tolerance",
    "1e-10",
    "--solver",
    "lanczos",
    "--cutoff",
    "1e-12",
    "--max-states",
    "100",
    "--krylov",
    "256",
];

/// The Lanczos solver behind the trait the loop calls, keeping the
/// report of its last solve, as the program does.
struct Reported {
    solver: LanczosSolver,
    last: RefCell<Option<LanczosReport>>,
}

impl ImpuritySolver for Reported {
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error> {
        let (output, report) = self.solver.solve_with_report(input)?;
        *self.last.borrow_mut() = Some(report);
        Ok(output)
    }
}

/// The loop of `rusted-dmft` on the command line `args` by the library:
/// the history and, by the Lanczos solver, the report of the last solve.
fn dmft_library(args: &[&str]) -> (DmftHistory, Option<LanczosReport>) {
    let (u, t, beta) = (
        real_of(args, "--u", "3.0"),
        real_of(args, "--t", "1.0"),
        real_of(args, "--beta", "20.0"),
    );
    let (n, levels, max_iter, memory) = (
        count_of(args, "--n", "64"),
        count_of(args, "--levels", "3"),
        count_of(args, "--max-iter", "60"),
        count_of(args, "--memory", "0"),
    );
    let (tolerance, mixing) = (
        real_of(args, "--tolerance", "1e-8"),
        real_of(args, "--mixing", "0.5"),
    );
    // the impurity: one orbital of two spins, at half filling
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
    .expect("the space");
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
    let grid = uniform_grid(-2.0 * t, 2.0 * t, levels).expect("the grid");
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
        mode: SolverMode::Lanczos,
        ensemble: &[],
    };
    let opts = DmftOpts {
        max_iter,
        tolerance,
        mixing,
        memory,
    };
    match value(args, "--solver").unwrap_or("spectrum") {
        "spectrum" => (
            bethe_dmft(&input, t, &FullSpectrum, &opts).expect("the loop"),
            None,
        ),
        "lanczos" => {
            let reported = Reported {
                solver: LanczosSolver {
                    cutoff: real_of(args, "--cutoff", "1e-9"),
                    max_states: count_of(args, "--max-states", "20"),
                    krylov: count_of(args, "--krylov", "200"),
                    ..Default::default()
                },
                last: RefCell::new(None),
            };
            let history = bethe_dmft(&input, t, &reported, &opts).expect("the loop");
            (history, reported.last.into_inner())
        }
        other => panic!("no solver {other}"),
    }
}

/// The rows `name ...` of the output of a program, their numbers.
fn rows_of(output: &str, name: &str) -> Vec<Vec<f64>> {
    output
        .lines()
        .filter(|line| line.starts_with(name))
        .map(|line| {
            let tokens: Vec<String> = line.split_whitespace().skip(1).map(str::to_owned).collect();
            numbers(&tokens)
        })
        .collect()
}

/// The report in the four comments `# lanczos` of the output: the
/// states kept, the weight left out, the cap and the largest residual.
fn report_of(output: &str) -> (usize, f64, bool, f64) {
    let line = |key: &str| {
        output
            .lines()
            .find(|line| line.starts_with(&format!("# lanczos {key} ")))
            .unwrap_or_else(|| panic!("no comment of {key}"))
            .to_owned()
    };
    let number = |key: &str| {
        let line = line(key);
        let last = line.split_whitespace().last().expect("a value");
        last.parse().expect("a number")
    };
    (
        number("kept") as usize,
        number("omitted"),
        line("capped").ends_with("true"),
        number("max_residual"),
    )
}

/// The output of the program against the report of the last solve.
fn report_is_the_library(output: &str, report: &LanczosReport, what: &str) {
    let found = report_of(output);
    assert_eq!(found.0, report.kept, "{what}: kept");
    close(found.1, report.omitted, &format!("{what}: omitted"));
    assert_eq!(found.2, report.capped, "{what}: capped");
    close(
        found.3,
        report.max_residual,
        &format!("{what}: max_residual"),
    );
    // the four comments end the output
    let tail: Vec<&str> = output.lines().rev().take(4).collect();
    assert!(
        tail.iter().all(|line| line.starts_with("# lanczos ")),
        "{what}: {tail:?}"
    );
}

/// `rusted-dmft --solver lanczos` is the library: every iteration, the
/// end of the loop, the occupations, the report of the last solve, and
/// the keys of the solver are read: a cap below the states the cutoff
/// keeps shows, a basis of eight vectors is not certified.
#[test]
fn the_dmft_loop_by_lanczos_is_the_library() {
    let out = stdout(env!("CARGO_BIN_EXE_rusted-dmft"), LANCZOS);
    let (history, report) = dmft_library(LANCZOS);
    let report = report.expect("the report of the last solve");
    let iterations = rows_of(&out, "iteration ");
    assert_eq!(iterations.len(), history.steps.len(), "the iterations");
    for (k, (row, step)) in iterations.iter().zip(&history.steps).enumerate() {
        assert_eq!(row[0] as usize, k, "the index");
        close(row[1], step.residual, "the residual of the Weiss field");
        close(row[2], step.bath, "the residual of the bath");
        close_vectors(&row[3..], &step.occupations, "the occupations");
    }
    let line = |name: &str| {
        out.lines()
            .find(|line| line.starts_with(name))
            .unwrap_or_else(|| panic!("no line of {name}"))
            .to_owned()
    };
    assert_eq!(
        line("converged "),
        format!("converged {}", history.converged)
    );
    assert_eq!(
        rows_of(&out, "iterations "),
        vec![vec![history.steps.len() as f64]]
    );
    let last = history.steps.last().expect("a step");
    close_vectors(
        &rows_of(&out, "occupation ")[0],
        &last.occupations,
        "the occupations after the loop",
    );
    report_is_the_library(&out, &report, "the command line");
    // `--max-states` below the states the cutoff keeps: the cap shows
    let mut capped = LANCZOS.to_vec();
    let at = capped
        .iter()
        .position(|arg| *arg == "100")
        .expect("the cap");
    capped[at] = "14";
    let (_, report) = dmft_library(&capped);
    let report = report.expect("the report of the last solve");
    assert!(report.capped, "the cap is not reached");
    report_is_the_library(
        &stdout(env!("CARGO_BIN_EXE_rusted-dmft"), &capped),
        &report,
        "the cap",
    );
    // `--krylov` is read: a basis of eight vectors is not certified
    let mut small = LANCZOS.to_vec();
    let at = small
        .iter()
        .position(|arg| *arg == "256")
        .expect("the basis");
    small[at] = "8";
    let out = Command::new(env!("CARGO_BIN_EXE_rusted-dmft"))
        .args(&small)
        .output()
        .expect("the executable");
    assert!(
        !out.status.success(),
        "a basis of eight vectors was certified"
    );
    assert!(out.stdout.is_empty());
}

/// By the two solvers on the same command line the loop ends at the
/// same occupations.
#[test]
fn the_two_solvers_end_at_the_same_occupations() {
    let mut spectrum = LANCZOS.to_vec();
    let at = spectrum
        .iter()
        .position(|arg| *arg == "lanczos")
        .expect("the solver");
    spectrum[at] = "spectrum";
    let by_lanczos = rows_of(
        &stdout(env!("CARGO_BIN_EXE_rusted-dmft"), LANCZOS),
        "occupation ",
    )[0]
    .clone();
    let by_spectrum = rows_of(
        &stdout(env!("CARGO_BIN_EXE_rusted-dmft"), &spectrum),
        "occupation ",
    )[0]
    .clone();
    assert_eq!(by_lanczos.len(), by_spectrum.len());
    for (a, b) in by_lanczos.iter().zip(&by_spectrum) {
        assert!((a - b).abs() <= 1e-6, "{a} against {b}");
    }
}
/// `rusted-impurity` gives its reference file.
#[test]
fn the_impurity_reference_file_is_reproduced() {
    reproduced(
        "rusted-impurity",
        env!("CARGO_BIN_EXE_rusted-impurity"),
        IMPURITY,
    );
}

/// `rusted-spin` gives its reference file.
#[test]
fn the_spin_reference_file_is_reproduced() {
    reproduced("rusted-spin", env!("CARGO_BIN_EXE_rusted-spin"), SPIN);
}

/// `rusted-quench` gives its reference file.
#[test]
fn the_quench_reference_file_is_reproduced() {
    reproduced("rusted-quench", env!("CARGO_BIN_EXE_rusted-quench"), QUENCH);
}

/// `rusted-xas` gives its reference file.
#[test]
fn the_xas_reference_file_is_reproduced() {
    reproduced("rusted-xas", env!("CARGO_BIN_EXE_rusted-xas"), XAS);
}

/// A refused command line leaves the standard output empty, the reason
/// on the standard error and the exit code `1`: a program takes its
/// parameters before it writes anything.
#[test]
fn a_refused_command_line_prints_nothing() {
    for (program, executable, args) in [
        (
            "rusted-dmft",
            env!("CARGO_BIN_EXE_rusted-dmft"),
            &["--t", "0"][..],
        ),
        (
            "rusted-dmft",
            env!("CARGO_BIN_EXE_rusted-dmft"),
            &["--solver", "nope"][..],
        ),
        (
            "rusted-dmft",
            env!("CARGO_BIN_EXE_rusted-dmft"),
            &["--cutoff", "1.5"][..],
        ),
        (
            "rusted-impurity",
            env!("CARGO_BIN_EXE_rusted-impurity"),
            &["--model", "nope"][..],
        ),
        (
            "rusted-spin",
            env!("CARGO_BIN_EXE_rusted-spin"),
            &["--sites", "1"][..],
        ),
        (
            "rusted-quench",
            env!("CARGO_BIN_EXE_rusted-quench"),
            &["--observable", "nope"][..],
        ),
        (
            "rusted-xas",
            env!("CARGO_BIN_EXE_rusted-xas"),
            &["--polarization", "nope"][..],
        ),
    ] {
        let out = Command::new(executable)
            .args(args)
            .output()
            .expect("the executable");
        assert_eq!(out.status.code(), Some(1), "{program}: the exit code");
        assert!(
            out.stdout.is_empty(),
            "{program}: {:?}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(!out.stderr.is_empty(), "{program}: the reason");
    }
}
