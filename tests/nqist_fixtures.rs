//
// Project : RustED (风荷)
// File    : tests/nqist_fixtures.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the impurity models against the exact-diagonalization
//           reference of nQIST
//

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Value, json};

use common::fixture::Fixture;

use rusted::BathCoupling;
use rusted::BlockBasis;
use rusted::Charge;
use rusted::Coef;
use rusted::Complex;
use rusted::DiagOpts;
use rusted::Elem;
use rusted::Error;
use rusted::Evolution;
use rusted::EvolutionOpts;
use rusted::Expr;
use rusted::Factor;
use rusted::FactorId;
use rusted::LehmannOpts;
use rusted::LocalHamiltonian;
use rusted::Matrix;
use rusted::Model;
use rusted::PhononCoupling;
use rusted::PhononSpec;
use rusted::Sector;
use rusted::Space;
use rusted::Spin;
use rusted::Term;
use rusted::ThermalState;
use rusted::Tracked;

use rusted::diagonalize;
use rusted::eigh;
use rusted::impurity_model;
use rusted::lehmann_single;

/// The data of a fixture.
type Data = BTreeMap<String, Value>;

/// The eight cross-check models.
const CASES: [&str; 8] = [
    "singleband",
    "twoband_density",
    "twoband_kanamori",
    "twoband_kanamori_bz",
    "threeband_density",
    "threeband_kanamori",
    "threeband_kanamori_bz",
    "holstein",
];

/// The fixture directory, `None` when the fixtures are missing.
fn root() -> Option<&'static Path> {
    let root: &'static Path =
        Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/nqist"));
    if root.join("singleband").is_dir() {
        Some(root)
    } else {
        eprintln!("skipping: {} is missing, run tools/edref", root.display());
        None
    }
}

/// The real numbers of a JSON array.
fn numbers(entry: &Value) -> Vec<f64> {
    entry
        .as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// The count named `name` of the data of a fixture.
fn total(data: &Data, name: &str) -> usize {
    data[name].as_u64().expect("count") as usize
}

/// The local Hamiltonian with the parameters
/// `[mu, U, J, delta, Bz, eps_up, eps_do]`.
fn local(data: &Data, p: &[f64]) -> LocalHamiltonian {
    let [mu, u, j, delta, bz, eps_up, eps_do] = p else {
        panic!("seven parameters");
    };
    match data["variant"].as_str().expect("variant") {
        "SingleBand" => LocalHamiltonian::SingleBand {
            mu: *mu,
            u: *u,
            eps_up: *eps_up,
            eps_do: *eps_do,
        },
        "TwoBand" => LocalHamiltonian::TwoBand {
            mu: *mu,
            u: *u,
            j: *j,
            delta: *delta,
            bz: *bz,
        },
        "TwoBandKanamori" => LocalHamiltonian::TwoBandKanamori {
            mu: *mu,
            u: *u,
            j: *j,
            delta: *delta,
            bz: *bz,
        },
        "ThreeBand" => LocalHamiltonian::ThreeBand {
            mu: *mu,
            u: *u,
            j: *j,
            delta: *delta,
            bz: *bz,
        },
        "ThreeBandKanamori" => LocalHamiltonian::ThreeBandKanamori {
            mu: *mu,
            u: *u,
            j: *j,
            delta: *delta,
            bz: *bz,
        },
        other => panic!("unknown variant {other}"),
    }
}

/// The bath levels of a fixture.
fn bath(data: &Data) -> Vec<BathCoupling> {
    data["bath"]
        .as_array()
        .expect("bath")
        .iter()
        .map(|b| {
            let b = b.as_array().expect("level");
            BathCoupling {
                imp_mode: b[0].as_u64().expect("imp_mode") as usize,
                eps: b[1].as_f64().expect("eps"),
                v: b[2].as_f64().expect("v"),
            }
        })
        .collect()
}

/// The phonon of a fixture, with the coupling `lambda`.
fn phonon(data: &Data, lambda: Option<f64>) -> Option<PhononSpec> {
    let ph = data.get("phonon")?;
    let ops = ph["ops"]
        .as_array()
        .expect("ops")
        .iter()
        .map(|op| {
            let op = op.as_array().expect("operator");
            (
                op[0].as_u64().expect("mode") as usize,
                op[1].as_bool().expect("cre"),
            )
        })
        .collect();
    Some(PhononSpec {
        nph: ph["nph"].as_u64().expect("nph") as usize,
        omega: ph["omega"].as_f64().expect("omega"),
        couplings: vec![PhononCoupling {
            ops,
            lambda: lambda.unwrap_or_else(|| ph["lambda"].as_f64().expect("lambda")),
        }],
    })
}

/// The RustED joint model of a fixture with the parameters `p`.
fn model(data: &Data, p: &[f64], lambda: Option<f64>) -> Model {
    impurity_model(&local(data, p), &bath(data), phonon(data, lambda).as_ref()).expect("model")
}

/// The parameters and the phonon coupling after the quench.
fn quenched(data: &Data) -> (Vec<f64>, Option<f64>) {
    let mut p = numbers(&data["p"]);
    let value = data["quench"]["value"].as_f64().expect("value");
    match data["quench"]["param"].as_str().expect("param") {
        "u" => p[1] = value,
        "j" => p[2] = value,
        "delta" => p[3] = value,
        "bz" => p[4] = value,
        "lambda" => return (p, Some(value)),
        other => panic!("unknown quench parameter {other}"),
    }
    (p, None)
}

/// The Hamiltonian of `model` on the whole space.
fn full(model: &Model) -> Matrix {
    let all = Sector::new(&model.space, &[]).expect("sector");
    model
        .hamiltonian
        .assemble(&model.space, &all, &all, 0.0)
        .expect("assemble")
}

/// The largest squared distance between two matrices.
fn squared_distance(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    let mut worst = 0.0f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            worst = worst.max((a.get(i, j) - b.get(i, j)).abs().powi(2));
        }
    }
    worst
}

/// The matrix of the sparse `[i, j, re, im]` array `name`.
fn theirs(fixture: &Fixture, name: &str, dim: usize) -> Matrix {
    let rows = fixture
        .sparse_complex_matrix(name, dim)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let flat: Vec<Complex> = rows.into_iter().flatten().collect();
    Matrix::from_vec(dim, dim, flat)
}

/// The `(N, Sz)` blocks of `space`.
fn blocks(space: &Space) -> Vec<BlockBasis> {
    let fermions = |id: FactorId| matches!(space.factor(id), Factor::Fermion { .. });
    let n_fermion = space
        .original_order()
        .iter()
        .filter(|id| fermions(**id))
        .count();
    let mut out = Vec::new();
    for n in 0..=n_fermion {
        for sz2 in -(n as isize)..=(n as isize) {
            let charges = [Charge::NFermion(n), Charge::Sz(sz2)];
            match Sector::new(space, &charges) {
                Ok(sector) if !sector.states().is_empty() => out.push(BlockBasis::Fock(sector)),
                _ => {}
            }
        }
    }
    out
}

/// The thermal state at the inverse temperature `beta` of `h`, taken
/// at `t = 0`, on the blocks of `space`.
fn thermal(h: &Expr, space: &Space, beta: f64) -> ThermalState {
    let diag = diagonalize(h, space, &blocks(space), &DiagOpts::default()).expect("diagonalize");
    ThermalState::new(diag, beta).expect("thermal state")
}

/// A space of `n` fermionic modes.
fn fermions(n: usize) -> Space {
    Space::new(
        (0..n)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("Space::new")
}

/// The coefficient `f(t)`.
fn time(f: impl Fn(f64) -> f64 + Send + Sync + 'static) -> Coef {
    Coef::Time(Arc::new(move |t| Complex::from(f(t))))
}

/// The boson of the space of `model`, if any.
fn boson(model: &Model) -> Option<FactorId> {
    model
        .space
        .original_order()
        .iter()
        .copied()
        .find(|id| matches!(model.space.factor(*id), Factor::Boson { .. }))
}

/// The complex numbers of a JSON array of `[re, im]` pairs.
fn pairs(entry: &Value) -> Vec<Complex> {
    entry
        .as_array()
        .expect("array")
        .iter()
        .map(|x| {
            let x = x.as_array().expect("pair");
            Complex::new(x[0].as_f64().expect("re"), x[1].as_f64().expect("im"))
        })
        .collect()
}

/// Assert that `a` agrees with the reference `b` within the tolerance.
fn check(label: &str, a: f64, b: f64, atol: f64) {
    assert!(
        (a - b).abs() <= atol + atol * b.abs(),
        "{label}: {a} vs {b}"
    );
}

/// Assert that `a` agrees with the reference `b` within the tolerance.
fn check_complex(label: &str, a: Complex, b: Complex, atol: f64) {
    check(label, a.re, b.re, atol);
    check(&format!("{label} (imaginary part)"), a.im, b.im, atol);
}

/// The equilibrium reference of the eight models: the shifted
/// partition function, the ground-state energy, the eigenvalues, the
/// occupations, the double occupancies, the phonon number, the
/// imaginary-time, real-time and spectral Green's functions.
#[test]
fn nqist_equilibrium() {
    let Some(root) = root() else {
        return;
    };
    for case in CASES {
        let fixture = Fixture::load(&root.join(case)).expect("fixture");
        let (data, meta) = (&fixture.data, &fixture.meta);
        let (beta, atol) = (meta.beta, meta.atol);
        let norb = total(data, "norb");
        let nmodes = 2 * norb;
        let mine = model(data, &numbers(&data["p"]), None);
        let state = thermal(&mine.hamiltonian, &mine.space, beta);
        let modes: Vec<FactorId> = (0..nmodes).map(FactorId::new).collect();

        check(
            &format!("{case} Z_shift"),
            state.shifted_partition_function(),
            data["z_shift"].as_f64().expect("z_shift"),
            atol,
        );
        check(
            &format!("{case} emin"),
            state.energy_min(),
            data["emin"].as_f64().expect("emin"),
            atol,
        );
        let mut eigenvalues: Vec<f64> = state
            .diagonalized()
            .blocks
            .iter()
            .flat_map(|b| b.evals.iter().copied())
            .collect();
        let theirs = numbers(&data["eigenvalues"]);
        assert_eq!(eigenvalues.len(), theirs.len(), "{case} eigenvalue count");
        eigenvalues.sort_by(|a, b| a.total_cmp(b));
        for (a, b) in eigenvalues.iter().zip(&theirs) {
            check(&format!("{case} eigenvalue"), *a, *b, 1e-13);
        }

        let occupations = numbers(&data["n"]);
        for (m, mode) in modes.iter().enumerate() {
            check(
                &format!("{case} n[{m}]"),
                state.n(*mode).expect("n"),
                occupations[m],
                atol,
            );
        }
        let docc = data["docc"].as_array().expect("docc");
        assert_eq!(docc.len(), norb, "{case} docc rows");
        for (a, entry) in docc.iter().enumerate() {
            for (b, &value) in numbers(entry).iter().enumerate() {
                let op = Expr::new(
                    Complex::ONE,
                    vec![
                        Elem::Number(FactorId::new(a)),
                        Elem::Number(FactorId::new(norb + b)),
                    ],
                );
                check(
                    &format!("{case} docc[{a}][{b}]"),
                    state.expectation(&op).expect("docc").re,
                    value,
                    atol,
                );
            }
        }
        if let Some(boson) = boson(&mine) {
            let op = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
            check(
                &format!("{case} nphonon"),
                state.expectation(&op).expect("nphonon").re,
                data["nphonon"].as_f64().expect("nphonon"),
                atol,
            );
        }

        let opts = LehmannOpts {
            channels: modes.iter().map(|mode| (*mode, *mode)).collect(),
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts).expect("lehmann");
        let taus = numbers(&data["taus"]);
        let times = numbers(&data["times"]);
        let omega = numbers(&data["omega"]);
        let eta = data["eta"].as_f64().expect("eta");
        for (m, _) in modes.iter().enumerate() {
            let tau = lehmann.tau(m, m, &taus).expect("tau");
            let theirs = numbers(&data["greens_tau"][m]);
            for (i, (a, b)) in tau.iter().zip(&theirs).enumerate() {
                check_complex(
                    &format!("{case} G(tau) mode {m} point {i}"),
                    *a,
                    Complex::from(*b),
                    atol,
                );
            }
            let gtr = lehmann.greens_gtr(m, m, &times).expect("gtr");
            let theirs = pairs(&data["gtr"][m]);
            for (i, (a, b)) in gtr.iter().zip(&theirs).enumerate() {
                check_complex(&format!("{case} G^>(t) mode {m} point {i}"), *a, *b, atol);
            }
            let les = lehmann.greens_les(m, m, &times).expect("les");
            let theirs = pairs(&data["les"][m]);
            for (i, (a, b)) in les.iter().zip(&theirs).enumerate() {
                check_complex(&format!("{case} G^<(t) mode {m} point {i}"), *a, *b, atol);
            }
            let ret = lehmann.greens_ret(m, m, &times).expect("ret");
            let theirs = pairs(&data["ret"][m]);
            for (i, (a, b)) in ret.iter().zip(&theirs).enumerate() {
                check_complex(&format!("{case} G^R(t) mode {m} point {i}"), *a, *b, atol);
            }
            let spectral = lehmann
                .spectral_function(m, m, &omega, eta)
                .expect("spectral function");
            let theirs = numbers(&data["spectral"][m]);
            for (i, (a, b)) in spectral.iter().zip(&theirs).enumerate() {
                check(&format!("{case} A(omega) mode {m} point {i}"), *a, *b, atol);
            }
        }
    }
}

/// The `[n, np, re, im]` rows of a two-time array of the reference.
fn rows(entry: &Value) -> Vec<(usize, usize, Complex)> {
    entry
        .as_array()
        .expect("array")
        .iter()
        .map(|x| {
            let x = x.as_array().expect("row");
            (
                x[0].as_u64().expect("n") as usize,
                x[1].as_u64().expect("np") as usize,
                Complex::new(x[2].as_f64().expect("re"), x[3].as_f64().expect("im")),
            )
        })
        .collect()
}

/// The dense matrix of a JSON list of rows of `[re, im]` pairs.
fn dense(entry: &Value, dim: usize) -> Matrix {
    let mut flat = Vec::with_capacity(dim * dim);
    for row in entry.as_array().expect("rows") {
        flat.extend(pairs(row));
    }
    Matrix::from_vec(dim, dim, flat)
}

/// The dense matrix of the sparse `[i, j, re, im]` rows `entry`.
fn sparse(entry: &Value, dim: usize) -> Matrix {
    let mut a = Matrix::zeros(dim);
    for item in entry.as_array().expect("rows") {
        let item = item.as_array().expect("row");
        let z = Complex::new(item[2].as_f64().expect("re"), item[3].as_f64().expect("im"));
        a.set(
            item[0].as_u64().expect("i") as usize,
            item[1].as_u64().expect("j") as usize,
            z,
        );
    }
    a
}

/// `exp(-i h dt)` and the eigendecomposition of the Hermitian `h`.
fn propagate(h: &Matrix, dt: f64) -> (Matrix, Vec<f64>, Matrix) {
    let (evals, evecs) = eigh(h).expect("eigh");
    let mut phase = Matrix::zeros(h.nrows());
    for (k, &e) in evals.iter().enumerate() {
        phase.set(k, k, Complex::from_polar(1.0, -e * dt));
    }
    (evecs.matmul(&phase).matmul(&evecs.adjoint()), evals, evecs)
}

/// The thermal density matrix of the Hermitian `h0`.
fn density(h0: &Matrix, beta: f64) -> Matrix {
    let (_, evals, evecs) = propagate(h0, 0.0);
    let emin = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
    let z: f64 = weights.iter().sum();
    let mut rho = Matrix::zeros(h0.nrows());
    for (k, &w) in weights.iter().enumerate() {
        rho.set(k, k, Complex::from(w / z));
    }
    evecs.matmul(&rho).matmul(&evecs.adjoint())
}

/// The two-time Green's functions `(G^>, G^<, G^R)` of the `modes`
/// from the direct products `W_n = U_{n-1} ... U_0` of the spectral
/// propagators, as `out[mode][n (nt + 1) + np]`.
fn direct(
    space: &Space,
    h0: &Matrix,
    steps: &[Matrix],
    dt: f64,
    beta: f64,
    modes: &[FactorId],
) -> Vec<Vec<[Complex; 3]>> {
    let nt = steps.len();
    let mut w = Matrix::identity(h0.nrows());
    let mut cumulative = vec![w.clone()];
    for h in steps {
        w = propagate(h, dt).0.matmul(&w);
        cumulative.push(w.clone());
    }
    let rho = density(h0, beta);
    let all = Sector::new(space, &[]).expect("sector");
    modes
        .iter()
        .map(|&mode| {
            let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)])
                .assemble(space, &all, &all, 0.0)
                .expect("c");
            let a: Vec<Matrix> = cumulative
                .iter()
                .map(|w| w.adjoint().matmul(&c).matmul(w))
                .collect();
            // `rho0 A_n` and `A_n rho0`: every pair of times is then a
            // sum over the elements.
            let left: Vec<Matrix> = a.iter().map(|a| rho.matmul(a)).collect();
            let right: Vec<Matrix> = a.iter().map(|a| a.matmul(&rho)).collect();
            let mut out = Vec::with_capacity((nt + 1) * (nt + 1));
            for n in 0..=nt {
                for (np, anp) in a.iter().enumerate() {
                    let contract = |x: &Matrix| -> Complex {
                        x.raw()
                            .iter()
                            .zip(anp.raw())
                            .map(|(u, v)| *u * v.conj())
                            .sum()
                    };
                    let g = contract(&left[n]) * Complex::new(0.0, -1.0);
                    let l = contract(&right[n]) * Complex::new(0.0, 1.0);
                    let r = if np <= n { g - l } else { Complex::ZERO };
                    out.push([g, l, r]);
                }
            }
            out
        })
        .collect()
}

/// Assert that the two-time Green's functions of `evo` agree with the
/// reference arrays.
fn check_two_time(label: &str, evo: &Evolution, gtr: &Value, les: &Value, ret: &Value, atol: f64) {
    type Greens = fn(&Evolution, FactorId, usize, usize) -> Result<Complex, Error>;
    for mode in evo.modes() {
        let m = mode.index();
        let references: [(&str, &Value, Greens); 3] = [
            ("G^>", &gtr[m], Evolution::greens_gtr),
            ("G^<", &les[m], Evolution::greens_les),
            ("G^R", &ret[m], Evolution::greens_ret),
        ];
        for (name, reference, greens) in references {
            for (n, np, expected) in rows(reference) {
                let mine = greens(evo, *mode, n, np).expect("greens");
                check_complex(
                    &format!("{label} mode {m} {name}({n}, {np})"),
                    mine,
                    expected,
                    atol,
                );
            }
        }
    }
}

/// Assert that `evo` agrees with the direct propagator products on
/// every pair of times.
fn check_direct(label: &str, evo: &Evolution, direct: &[Vec<[Complex; 3]>], atol: f64) {
    let nt = evo.nsteps();
    for (k, mode) in evo.modes().iter().enumerate() {
        for n in 0..=nt {
            for np in 0..=nt {
                let [g, l, r] = direct[k][n * (nt + 1) + np];
                for (name, mine, expected) in [
                    ("G^>", evo.greens_gtr(*mode, n, np), g),
                    ("G^<", evo.greens_les(*mode, n, np), l),
                    ("G^R", evo.greens_ret(*mode, n, np), r),
                ] {
                    check_complex(
                        &format!("{label} direct mode {k} {name}({n}, {np})"),
                        mine.expect("greens"),
                        expected,
                        atol,
                    );
                }
            }
        }
    }
}

/// The two-time Green's functions of the quenched models agree with
/// the reference for every `t_n >= t_np`, and with the direct
/// propagator products on the spaces of at most 64 states.
#[test]
fn nqist_quench_two_time() {
    let Some(root) = root() else {
        return;
    };
    for case in CASES {
        let fixture = Fixture::load(&root.join(case)).expect("fixture");
        let (data, meta) = (&fixture.data, &fixture.meta);
        let (beta, atol) = (meta.beta, meta.atol);
        let dim = total(data, "dim");
        let (dt, nt) = (data["dt"].as_f64().expect("dt"), total(data, "nt"));
        let initial = model(data, &numbers(&data["p"]), None);
        let (p, lambda) = quenched(data);
        let after = model(data, &p, lambda);
        assert_eq!(initial.space, after.space, "{case}");
        let modes: Vec<FactorId> = (0..2 * total(data, "norb")).map(FactorId::new).collect();
        let tracked: Tracked<Expr> = Tracked {
            modes: &modes,
            observables: &[],
        };
        let evo = Evolution::quench(
            &initial.hamiltonian,
            &after.hamiltonian,
            nt,
            &initial.space,
            &blocks(&initial.space),
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        check_two_time(
            case,
            &evo,
            &data["quench_gtr"],
            &data["quench_les"],
            &data["quench_ret"],
            atol,
        );
        // The direct products cost `dim^3` per matrix: they are taken
        // on the small spaces, the reference alone on the larger ones.
        if dim <= 64 {
            let h0 = theirs(&fixture, "hamiltonian_t0", dim);
            let h1 = theirs(&fixture, "hamiltonian_quench", dim);
            let reference = direct(&initial.space, &h0, &vec![h1; nt], dt, beta, &modes);
            check_direct(case, &evo, &reference, atol);
        }
    }
}

/// The driven Holstein case: the non-commuting time-dependent steps
/// of the reference, built as an expression with time-dependent
/// coefficients and as the exported matrices, both agree with the
/// reference and with the direct propagator products.
#[test]
fn nqist_driven_holstein() {
    let Some(root) = root() else {
        return;
    };
    let fixture = Fixture::load(&root.join("holstein_drive")).expect("fixture");
    let (data, meta) = (&fixture.data, &fixture.meta);
    let (beta, atol) = (meta.beta, meta.atol);
    let dim = total(data, "dim");
    let (dt, nt) = (data["dt"].as_f64().expect("dt"), total(data, "nt"));
    assert!(data["commutator"].as_f64().expect("commutator") > 1e-3);

    let ph = &data["phonon"];
    let docc: Vec<(usize, bool)> = ph["ops"]
        .as_array()
        .expect("ops")
        .iter()
        .map(|op| {
            let op = op.as_array().expect("operator");
            (
                op[0].as_u64().expect("mode") as usize,
                op[1].as_bool().expect("cre"),
            )
        })
        .collect();
    let spec = PhononSpec {
        nph: ph["nph"].as_u64().expect("nph") as usize,
        omega: ph["omega"].as_f64().expect("omega"),
        couplings: vec![PhononCoupling {
            ops: docc.clone(),
            lambda: 0.0,
        }],
    };
    let ham = LocalHamiltonian::SingleBand {
        mu: data["mu"].as_f64().expect("mu"),
        u: data["u"].as_f64().expect("u"),
        eps_up: 0.0,
        eps_do: 0.0,
    };
    let base = impurity_model(&ham, &bath(data), Some(&spec)).expect("model");
    assert_eq!(base.space.dim(), dim);

    let field = |t: f64| 0.2 * (1.3 * t).cos();
    let coupling = |t: f64| 0.4 + 0.3 * (0.9 * t).sin();
    let boson = FactorId::new(4);
    let mut terms = vec![
        Term {
            coef: time(field),
            ops: vec![Elem::Number(FactorId::new(0))],
        },
        Term {
            coef: time(move |t| -field(t)),
            ops: vec![Elem::Number(FactorId::new(1))],
        },
    ];
    for head in [Elem::Annihilate(boson), Elem::Create(boson)] {
        let mut ops = vec![head];
        ops.extend(docc.iter().map(|&(m, cre)| {
            let id = FactorId::new(m);
            if cre {
                Elem::Create(id)
            } else {
                Elem::Annihilate(id)
            }
        }));
        terms.push(Term {
            coef: time(coupling),
            ops,
        });
    }
    let h = base.hamiltonian.clone() + Expr::from_terms(terms);

    let all = Sector::new(&base.space, &[]).expect("sector");
    let h0 = sparse(&data["h0"], dim);
    let exported: Vec<Matrix> = data["h_steps"]
        .as_array()
        .expect("h_steps")
        .iter()
        .map(|m| sparse(m, dim))
        .collect();
    assert_eq!(exported.len(), nt);
    let gap = squared_distance(&h.assemble(&base.space, &all, &all, 0.0).expect("h0"), &h0);
    assert!(gap <= 1e-24, "holstein_drive h0: {gap:.3e}");
    for (k, m) in exported.iter().enumerate() {
        let mine = h
            .assemble(&base.space, &all, &all, k as f64 * dt)
            .expect("step");
        let gap = squared_distance(&mine, m);
        assert!(gap <= 1e-24, "holstein_drive step {k}: {gap:.3e}");
    }

    let state = thermal(&h, &base.space, beta);
    check(
        "holstein_drive Z_shift",
        state.shifted_partition_function(),
        data["z_shift"].as_f64().expect("z_shift"),
        atol,
    );
    check(
        "holstein_drive emin",
        state.energy_min(),
        data["emin"].as_f64().expect("emin"),
        atol,
    );
    let mut eigenvalues: Vec<f64> = state
        .diagonalized()
        .blocks
        .iter()
        .flat_map(|b| b.evals.iter().copied())
        .collect();
    eigenvalues.sort_by(|a, b| a.total_cmp(b));
    for (a, b) in eigenvalues.iter().zip(numbers(&data["eigenvalues"])) {
        check("holstein_drive eigenvalue", *a, b, 1e-13);
    }
    let occupations = numbers(&data["n"]);
    for (m, &value) in occupations.iter().enumerate() {
        check(
            &format!("holstein_drive n[{m}]"),
            state.n(FactorId::new(m)).expect("n"),
            value,
            atol,
        );
    }
    let op = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
    check(
        "holstein_drive nphonon",
        state.expectation(&op).expect("nphonon").re,
        data["nphonon"].as_f64().expect("nphonon"),
        atol,
    );
    let modes: Vec<FactorId> = (0..2).map(FactorId::new).collect();
    let opts = LehmannOpts {
        channels: modes.iter().map(|mode| (*mode, *mode)).collect(),
        ..Default::default()
    };
    let lehmann = lehmann_single(&state, opts).expect("lehmann");
    let taus = numbers(&data["taus"]);
    for (m, _) in modes.iter().enumerate() {
        let tau = lehmann.tau(m, m, &taus).expect("tau");
        let reference = numbers(&data["greens_tau"][m]);
        for (i, (a, b)) in tau.iter().zip(&reference).enumerate() {
            check_complex(
                &format!("holstein_drive G(tau) mode {m} point {i}"),
                *a,
                Complex::from(*b),
                atol,
            );
        }
    }

    let opts = EvolutionOpts::new(dt, beta);
    let tracked: Tracked<Expr> = Tracked {
        modes: &modes,
        observables: &[],
    };
    let expression = Evolution::piecewise(
        &h,
        &vec![h.clone(); nt],
        &base.space,
        &blocks(&base.space),
        tracked,
        &opts,
    )
    .expect("evolution");
    let tracked: Tracked<Matrix> = Tracked {
        modes: &modes,
        observables: &[],
    };
    let matrices = Evolution::piecewise_matrices(&h0, &exported, &base.space, tracked, &opts)
        .expect("evolution");
    for (m, _) in modes.iter().enumerate() {
        assert_eq!(rows(&data["gtr"][m]).len(), (nt + 1) * (nt + 1));
        assert_eq!(rows(&data["les"][m]).len(), (nt + 1) * (nt + 1));
    }
    let reference = direct(&base.space, &h0, &exported, dt, beta, &modes);
    for (label, evo) in [("expression", &expression), ("matrices", &matrices)] {
        check_two_time(
            &format!("holstein_drive {label}"),
            evo,
            &data["gtr"],
            &data["les"],
            &data["ret"],
            atol,
        );
        check_direct(&format!("holstein_drive {label}"), evo, &reference, atol);
    }
}

/// The caller-defined complex matrices without conserved quantum
/// numbers: every `G^{>,<,R}(mode, n, n')` agrees with the reference
/// and with the direct propagator products.
#[test]
fn nqist_custom_complex_matrices() {
    let Some(root) = root() else {
        return;
    };
    let fixture = Fixture::load(&root.join("custom_complex")).expect("fixture");
    let (data, meta) = (&fixture.data, &fixture.meta);
    let atol = meta.atol;
    let dim = total(data, "dim");
    let (beta, dt, nt) = (
        data["beta"].as_f64().expect("beta"),
        data["dt"].as_f64().expect("dt"),
        total(data, "nt"),
    );
    assert!(numbers(&data["commutators"]).iter().all(|c| *c > 1e-3));
    let h0 = dense(&data["h0"], dim);
    let steps: Vec<Matrix> = data["h_steps"]
        .as_array()
        .expect("h_steps")
        .iter()
        .map(|m| dense(m, dim))
        .collect();
    assert_eq!(steps.len(), nt);
    let mut mixed = 0usize;
    for i in 0..dim {
        for j in 0..dim {
            if i.count_ones() != j.count_ones() && h0.get(i, j) != Complex::ZERO {
                mixed += 1;
            }
        }
    }
    assert!(mixed > 0, "the matrices must mix particle numbers");

    let space = fermions(4);
    let modes: Vec<FactorId> = (0..4).map(FactorId::new).collect();
    let tracked: Tracked<Matrix> = Tracked {
        modes: &modes,
        observables: &[],
    };
    let opts = EvolutionOpts::new(dt, beta);
    let evo =
        Evolution::piecewise_matrices(&h0, &steps, &space, tracked, &opts).expect("evolution");
    for (m, _) in modes.iter().enumerate() {
        assert_eq!(rows(&data["gtr"][m]).len(), (nt + 1) * (nt + 1));
        assert_eq!(rows(&data["les"][m]).len(), (nt + 1) * (nt + 1));
    }
    check_two_time(
        "custom_complex",
        &evo,
        &data["gtr"],
        &data["les"],
        &data["ret"],
        atol,
    );
    let reference = direct(&space, &h0, &steps, dt, beta, &modes);
    check_direct("custom_complex", &evo, &reference, atol);

    let quench =
        Evolution::quench_matrices(&h0, &steps[0], 3, &space, tracked, &opts).expect("quench");
    let reference = direct(&space, &h0, &vec![steps[0].clone(); 3], dt, beta, &modes);
    check_direct("custom_complex quench", &quench, &reference, atol);
}

/// The independent-boson closed form (nQIST `ed.rs:1037`):
/// `H = eps n_up + omega b^dag b + lambda n_up (b + b^dag)` has the
/// empty ladder `m omega` and the displaced ladder
/// `eps - lambda^2 / omega + m omega`; the low half of the spectrum is
/// converged in the phonon truncation.
#[test]
fn displaced_oscillator_spectrum() {
    let (eps, omega, lam, nph) = (0.3f64, 0.8, 0.5, 24usize);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: 0.0,
        eps_up: eps,
        eps_do: 50.0,
    };
    let phonon = PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: vec![(0, true), (0, false)],
            lambda: lam,
        }],
    };
    let model = impurity_model(&ham, &[], Some(&phonon)).expect("model");
    assert_eq!(model.space.dim(), 4 * nph);
    let state = thermal(&model.hamiltonian, &model.space, 5.0);
    let mut got: Vec<f64> = state
        .diagonalized()
        .blocks
        .iter()
        .flat_map(|b| b.evals.iter().copied())
        .collect();
    got.sort_by(|a, b| a.total_cmp(b));
    let mut want: Vec<f64> = (0..nph)
        .flat_map(|m| [m as f64 * omega, eps - lam * lam / omega + m as f64 * omega])
        .collect();
    want.sort_by(|a, b| a.total_cmp(b));
    for (a, b) in got.iter().zip(&want).take(nph / 2) {
        assert!((a - b).abs() < 1e-9, "{got:?} vs {want:?}");
    }
}

/// The displaced thermal oscillator on the doublon (nQIST
/// `ed.rs:1072`): `<n_ph> = n_B(omega) + P_d (lambda / omega)^2`,
/// with `P_d` the thermal doublon probability of the atomic impurity
/// whose doublon energy is polaron shifted to
/// `E_d = -lambda^2 / omega` (particle-hole form: `E_0 = 0`,
/// `E_s = -U / 2`).
#[test]
fn displaced_oscillator_thermal_phonon_number() {
    let (u, omega, lam, nph, beta) = (3.0f64, 0.8, 0.5, 24usize, 5.0);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u,
        eps_up: 0.0,
        eps_do: 0.0,
    };
    let phonon = PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: vec![(0, true), (0, false), (1, true), (1, false)],
            lambda: lam,
        }],
    };
    let model = impurity_model(&ham, &[], Some(&phonon)).expect("model");
    let state = thermal(&model.hamiltonian, &model.space, beta);
    let boson = boson(&model).expect("a phonon");
    let op = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
    let got = state.expectation(&op).expect("nphonon").re;
    let e_d = -lam * lam / omega;
    let z = 1.0 + 2.0 * (beta * u * 0.5).exp() + (-beta * e_d).exp();
    let p_d = (-beta * e_d).exp() / z;
    let n_b = 1.0 / ((beta * omega).exp() - 1.0);
    let want = n_b + p_d * (lam / omega).powi(2);
    assert!((got - want).abs() < 1e-8, "{got} vs {want}");
}

/// The joint Hamiltonians of the eight models agree element-wise with
/// the reference before and after the quench.
#[test]
fn nqist_hamiltonians() {
    let Some(root) = root() else {
        return;
    };
    for case in CASES {
        let fixture = Fixture::load(&root.join(case)).expect("fixture");
        let data = &fixture.data;
        let dim = total(data, "dim");
        let mine = model(data, &numbers(&data["p"]), None);
        assert_eq!(mine.space.dim(), dim, "{case}");
        let h = full(&mine);
        for name in ["hamiltonian", "hamiltonian_t0"] {
            let gap = squared_distance(&h, &theirs(&fixture, name, dim));
            assert!(gap <= 1e-24, "{case} {name}: {gap:.3e}");
        }
        let (p, lambda) = quenched(data);
        let gap = squared_distance(
            &full(&model(data, &p, lambda)),
            &theirs(&fixture, "hamiltonian_quench", dim),
        );
        assert!(gap <= 1e-24, "{case} quench: {gap:.3e}");
    }
}

/// A phonon with a single level is the pure fermionic layout: the
/// dimension, the state order and the Hamiltonian agree with the
/// reference and with the model without a phonon.
#[test]
fn nqist_single_level_phonon_is_fermionic() {
    let Some(root) = root() else {
        return;
    };
    let fixture = Fixture::load(&root.join("holstein")).expect("fixture");
    let data = &fixture.data;
    let p = numbers(&data["p"]);
    let dim = total(data, "fermion_dim");
    let mut spec = phonon(data, None).expect("phonon");
    spec.nph = 1;
    let flat = impurity_model(&local(data, &p), &bath(data), Some(&spec)).expect("flat");
    let reference = theirs(&fixture, "hamiltonian_nph1", dim);
    assert_eq!(flat.space.dim(), dim);
    assert_eq!(flat.space.bits(), 4);
    let gap = squared_distance(&full(&flat), &reference);
    assert!(gap <= 1e-24, "nph = 1: {gap:.3e}");

    let fermions = impurity_model(&local(data, &p), &bath(data), None).expect("fermions");
    assert_eq!(flat.space, fermions.space);
    assert_eq!(squared_distance(&full(&flat), &full(&fermions)), 0.0);
}

/// The Green's functions of one kind and mode on the time grid:
/// `(t, G)`.
type TimeSeries = Vec<(f64, Complex)>;

/// The two-time Green's functions of one kind and mode on the pairs of
/// times: `(n, np, G)`.
type TwoTime = Vec<(usize, usize, Complex)>;

/// One model of the text dump of the `ed_crosscheck` example of nQIST,
/// read as its `scripts/ed_crosscheck/dumpformat.py` does.
#[derive(Default)]
struct Dump {
    /// The name of the model.
    name: String,

    /// The number of impurity orbitals.
    norb: usize,

    /// The inverse temperature, the number of imaginary-time steps,
    /// the time step and the number of time steps.
    grid: (f64, usize, f64, usize),

    /// The dimension of the joint space.
    dim: usize,

    /// The model in the layout of the fixtures: the variant, the
    /// parameters `p`, the bath, the phonon and the quench.
    data: Data,

    /// The shifted partition function and the smallest eigenvalue.
    z: (f64, f64),

    /// The eigenvalues in ascending order.
    eigenvalues: Vec<f64>,

    /// The observables by key.
    observables: BTreeMap<String, f64>,

    /// `G(tau)` of a mode: `(i, tau, G)` in printed order.
    tau: BTreeMap<usize, Vec<(usize, f64, f64)>>,

    /// The equilibrium real-time Green's functions by kind and mode.
    equilibrium: BTreeMap<(&'static str, usize), TimeSeries>,

    /// The two-time Green's functions after the quench by kind and
    /// mode.
    two_time: BTreeMap<(&'static str, usize), TwoTime>,
}

/// A number of a record of the dump.
fn number(word: &str) -> f64 {
    word.parse().expect("a number of the dump")
}

/// A count of a record of the dump.
fn count(word: &str) -> usize {
    word.parse().expect("a count of the dump")
}

/// The `key=value` fields of a record of the dump.
fn fields<'a>(words: &[&'a str]) -> BTreeMap<&'a str, &'a str> {
    words
        .iter()
        .map(|word| word.split_once('=').expect("key=value"))
        .collect()
}

/// The Green's function kind of a record of the dump.
fn kind(word: &str) -> &'static str {
    match word {
        "gtr" => "gtr",
        "les" => "les",
        "ret" => "ret",
        other => panic!("unknown Green's function kind {other}"),
    }
}

/// Read the dump: one whitespace-separated record per line.
fn read_dump(text: &str) -> Vec<Dump> {
    let mut models: Vec<Dump> = Vec::new();
    for line in text.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w.is_empty() {
            continue;
        }
        if w[0] == "MODEL" {
            let kv = fields(&w[2..]);
            let beta = number(kv["beta"]);
            let ntau = count(kv["ntau"]);
            let dt = number(kv["dt"]);
            let nt = count(kv["nt"]);
            let dim = count(kv["dim"]);
            let norb = count(kv["norb"]);
            let data = BTreeMap::from([("variant".to_owned(), json!(kv["variant"]))]);
            models.push(Dump {
                name: w[1].to_owned(),
                norb,
                grid: (beta, ntau, dt, nt),
                dim,
                data,
                ..Default::default()
            });
            continue;
        }
        let current = models.last_mut().expect("a model before its records");
        match w[0] {
            "PARAM" => {
                let kv = fields(&w[2..]);
                let p: Vec<f64> = ["mu", "u", "j", "delta", "bz", "eps_up", "eps_do"]
                    .iter()
                    .map(|key| number(kv[key]))
                    .collect();
                current.data.insert("p".to_owned(), json!(p));
            }
            "QUENCH" => {
                let kv = fields(&w[2..]);
                current.data.insert(
                    "quench".to_owned(),
                    json!({"param": kv["param"], "value": number(kv["to"])}),
                );
            }
            "BATH" => {
                let kv = fields(&w[2..]);
                let level = json!([count(kv["imp_mode"]), number(kv["eps"]), number(kv["v"])]);
                current
                    .data
                    .entry("bath".to_owned())
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .expect("the bath levels")
                    .push(level);
            }
            "PHONON" => {
                let kv = fields(&w[2..]);
                let ops: Vec<Value> = kv["ops"]
                    .split(',')
                    .map(|op| {
                        let (mode, cre) = op.split_once(':').expect("mode:cre");
                        json!([count(mode), cre == "1"])
                    })
                    .collect();
                current.data.insert(
                    "phonon".to_owned(),
                    json!({
                        "nph": count(kv["nph"]),
                        "omega": number(kv["omega"]),
                        "lambda": number(kv["lambda"]),
                        "ops": ops,
                    }),
                );
            }
            "Z" => current.z = (number(w[2]), number(w[3])),
            "EV" => {
                current.eigenvalues = w[2..].iter().map(|word| number(word)).collect();
            }
            "OBS" => {
                current.observables.insert(w[2].to_owned(), number(w[3]));
            }
            "M" => {
                current.tau.entry(count(w[2])).or_default().push((
                    count(w[3]),
                    number(w[4]),
                    number(w[5]),
                ));
            }
            "RTEQ" => {
                current
                    .equilibrium
                    .entry((kind(w[2]), count(w[3])))
                    .or_default()
                    .push((number(w[4]), Complex::new(number(w[5]), number(w[6]))));
            }
            "RT" => {
                current
                    .two_time
                    .entry((kind(w[2]), count(w[3])))
                    .or_default()
                    .push((
                        count(w[4]),
                        count(w[5]),
                        Complex::new(number(w[6]), number(w[7])),
                    ));
            }
            other => panic!("unknown record tag {other}"),
        }
    }
    models
}

/// The second source of the cross-check: the text dump of the
/// `ed_crosscheck` example of nQIST, the data its author validated
/// against PyED and Pomerol. The models are rebuilt from the printed
/// parameters, so the check does not rely on the exporter of
/// `tools/edref`; every record is compared within `1e-10`, the
/// partition function within `1e-12` relative.
#[test]
fn nqist_crosscheck_dump() {
    let path = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/nqist/crosscheck.txt"
    ));
    let Ok(text) = std::fs::read_to_string(path) else {
        eprintln!(
            "skipping: {} is missing, run the ed_crosscheck example of nQIST",
            path.display()
        );
        return;
    };
    let models = read_dump(&text);
    let names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, CASES, "the models of the dump");
    for record in &models {
        let case = record.name.as_str();
        let (beta, ntau, dt, nt) = record.grid;
        let joint = model(&record.data, &numbers(&record.data["p"]), None);
        assert_eq!(joint.space.dim(), record.dim, "{case} dim");
        let nmodes = 2 * record.norb;
        let state = thermal(&joint.hamiltonian, &joint.space, beta);
        check(
            &format!("{case} Z"),
            state.shifted_partition_function(),
            record.z.0,
            1e-12,
        );
        check(
            &format!("{case} emin"),
            state.energy_min(),
            record.z.1,
            1e-10,
        );
        let mut eigenvalues: Vec<f64> = state
            .diagonalized()
            .blocks
            .iter()
            .flat_map(|b| b.evals.iter().copied())
            .collect();
        assert_eq!(
            eigenvalues.len(),
            record.eigenvalues.len(),
            "{case} eigenvalue count"
        );
        eigenvalues.sort_by(|a, b| a.total_cmp(b));
        for (a, b) in eigenvalues.iter().zip(&record.eigenvalues) {
            check(&format!("{case} eigenvalue"), *a, *b, 1e-10);
        }
        check(
            &format!("{case} energy"),
            state.expectation(&joint.hamiltonian).expect("energy").re,
            record.observables["energy"],
            1e-10,
        );
        for mode in 0..nmodes {
            check(
                &format!("{case} n{mode}"),
                state.n(FactorId::new(mode)).expect("n"),
                record.observables[&format!("n{mode}")],
                1e-10,
            );
        }
        for a in 0..record.norb {
            for b in 0..record.norb {
                let op = Expr::new(
                    Complex::ONE,
                    vec![
                        Elem::Number(FactorId::new(a)),
                        Elem::Number(FactorId::new(record.norb + b)),
                    ],
                );
                check(
                    &format!("{case} docc_{a}_{b}"),
                    state.expectation(&op).expect("docc").re,
                    record.observables[&format!("docc_{a}_{b}")],
                    1e-10,
                );
            }
        }
        if let Some(boson) = boson(&joint) {
            let op = Expr::new(Complex::ONE, vec![Elem::Number(boson)]);
            check(
                &format!("{case} nphonon"),
                state.expectation(&op).expect("nphonon").re,
                record.observables["nphonon"],
                1e-10,
            );
        }

        let modes: Vec<FactorId> = (0..nmodes).map(FactorId::new).collect();
        assert_eq!(record.tau.len(), nmodes, "{case} G(tau) modes");
        assert_eq!(record.equilibrium.len(), 3 * nmodes, "{case} kinds");
        assert_eq!(record.two_time.len(), 3 * nmodes, "{case} kinds");
        let opts = LehmannOpts {
            channels: modes.iter().map(|mode| (*mode, *mode)).collect(),
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts).expect("lehmann");
        for (m, _) in modes.iter().enumerate() {
            let points = &record.tau[&m];
            assert_eq!(points.len(), ntau + 1, "{case} G(tau) points");
            let taus: Vec<f64> = points.iter().map(|&(_, tau, _)| tau).collect();
            let mine = lehmann.tau(m, m, &taus).expect("tau");
            for ((i, _, g), value) in points.iter().zip(&mine) {
                check_complex(
                    &format!("{case} G(tau) mode {m} point {i}"),
                    *value,
                    Complex::from(*g),
                    1e-10,
                );
            }
            for kind in ["gtr", "les", "ret"] {
                let points = &record.equilibrium[&(kind, m)];
                assert_eq!(points.len(), nt + 1, "{case} {kind} points");
                let times: Vec<f64> = points.iter().map(|&(t, _)| t).collect();
                let mine = match kind {
                    "gtr" => lehmann.greens_gtr(m, m, &times),
                    "les" => lehmann.greens_les(m, m, &times),
                    _ => lehmann.greens_ret(m, m, &times),
                }
                .expect("real time");
                for ((t, g), value) in points.iter().zip(&mine) {
                    check_complex(
                        &format!("{case} {kind}(t = {t}) mode {m}"),
                        *value,
                        *g,
                        1e-10,
                    );
                }
            }
        }

        let (p, lambda) = quenched(&record.data);
        let after = model(&record.data, &p, lambda);
        let tracked: Tracked<Expr> = Tracked {
            modes: &modes,
            observables: &[],
        };
        let evolution = Evolution::quench(
            &joint.hamiltonian,
            &after.hamiltonian,
            nt,
            &joint.space,
            &blocks(&joint.space),
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution");
        for (m, &mode) in modes.iter().enumerate() {
            for kind in ["gtr", "les", "ret"] {
                let points = &record.two_time[&(kind, m)];
                assert_eq!(points.len(), (nt + 1) * (nt + 2) / 2, "{case} {kind} pairs");
                for &(n, np, g) in points {
                    let mine = match kind {
                        "gtr" => evolution.greens_gtr(mode, n, np),
                        "les" => evolution.greens_les(mode, n, np),
                        _ => evolution.greens_ret(mode, n, np),
                    }
                    .expect("two-time");
                    check_complex(
                        &format!("{case} {kind}({n}, {np}) mode {m}"),
                        mine,
                        g,
                        1e-10,
                    );
                }
            }
        }
    }
}
