//
// Project : RustED (风荷)
// File    : tests/feynman_fixtures.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the cluster presets against the exact-diagonalization
//           reference of Feynman
//

#[allow(dead_code)]
mod common;

use std::collections::BTreeMap;
use std::fs;

use serde_json::Value;

use common::fixture::Fixture;

use rusted::BlockBasis;
use rusted::Charge;
use rusted::Complex;
use rusted::DiagOpts;
use rusted::Elem;
use rusted::Expr;
use rusted::FactorId;
use rusted::KanamoriParams;
use rusted::LehmannOpts;
use rusted::Matrix;
use rusted::Model;
use rusted::RealTime;
use rusted::Sector;
use rusted::Term;
use rusted::ThermalState;

use rusted::diagonalize;
use rusted::eigh;
use rusted::hubbard_chain;
use rusted::hubbard_cluster;
use rusted::kanamori_cluster;
use rusted::lehmann_single;

/// The data of a fixture.
type Data = BTreeMap<String, Value>;

/// The real numbers of a JSON array.
fn numbers(entry: &Value) -> Vec<f64> {
    entry
        .as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// The real vector `name` of the data of a fixture.
fn list(data: &Data, name: &str) -> Vec<f64> {
    numbers(data.get(name).expect("array"))
}

/// The count named `name` of a JSON object.
fn count(entry: &Value, name: &str) -> usize {
    entry[name].as_u64().expect("count") as usize
}

/// The count named `name` of the data of a fixture.
fn total(data: &Data, name: &str) -> usize {
    data[name].as_u64().expect("count") as usize
}

/// The real row-major matrix `name` of a fixture sector entry.
fn real_matrix(entry: &Value, name: &str, n: usize) -> Matrix {
    let mut flat = Vec::with_capacity(n * n);
    for row in entry[name].as_array().expect("rows") {
        flat.extend(numbers(row).into_iter().map(Complex::from));
    }
    Matrix::from_vec(n, n, flat)
}

/// The largest distance between two matrices.
fn distance(a: &Matrix, b: &Matrix) -> f64 {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    let mut worst = 0.0f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            worst = worst.max((a.get(i, j) - b.get(i, j)).abs());
        }
    }
    worst
}

/// The bonds `[i, j, t]` of a fixture.
fn bonds(data: &Data) -> Vec<(usize, usize, f64)> {
    data["hopping"]
        .as_array()
        .expect("hopping")
        .iter()
        .map(|b| {
            let b = b.as_array().expect("bond");
            (
                b[0].as_u64().expect("i") as usize,
                b[1].as_u64().expect("j") as usize,
                b[2].as_f64().expect("t"),
            )
        })
        .collect()
}

/// The parameters of a fixture as a Kanamori cluster.
fn kanamori(
    data: &Data,
    eps: Vec<f64>,
    hopping: Vec<(usize, usize, f64)>,
    mu: f64,
) -> KanamoriParams {
    KanamoriParams {
        n_sites: total(data, "n_sites"),
        n_orbital: total(data, "n_orbital"),
        eps,
        hopping,
        u: list(data, "u"),
        up: list(data, "up"),
        j: list(data, "j"),
        mu,
    }
}

/// The RustED model of a fixture.
fn model(data: &Data) -> Model {
    let mu = data["mu"].as_f64().expect("mu");
    if data.contains_key("n_orbital") {
        let params = kanamori(data, list(data, "eps"), bonds(data), mu);
        kanamori_cluster(&params).expect("cluster")
    } else {
        hubbard_cluster(
            total(data, "n_sites"),
            &list(data, "eps"),
            &bonds(data),
            &list(data, "u"),
            mu,
        )
        .expect("cluster")
    }
}

/// The Kanamori interaction and the projector agree with the fixture.
fn check_kanamori(name: &str, data: &Data, model: &Model, sectors: &[Value], atol: f64) {
    let n = total(data, "n_sites") * total(data, "n_orbital");
    let interaction =
        kanamori_cluster(&kanamori(data, vec![0.0; n], Vec::new(), 0.0)).expect("interaction");
    let modes: Vec<FactorId> = data["projector_modes"]
        .as_array()
        .expect("projector_modes")
        .iter()
        .map(|a| FactorId::new(a.as_u64().expect("mode") as usize))
        .collect();
    let projector = Expr::from_terms(vec![Term::new(
        Complex::ONE,
        modes.iter().map(|id| Elem::Number(*id)).collect(),
    )]);
    for entry in sectors {
        let (p, dim) = (count(entry, "particles"), count(entry, "dim"));
        let sector = Sector::new(&model.space, &[Charge::NFermion(p)]).expect("sector");
        let theirs = real_matrix(entry, "interaction", dim);
        let mine = interaction
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("interaction");
        let gap = distance(&mine, &theirs);
        assert!(gap <= atol, "{name} interaction N = {p}: {gap:.3e}");
        let theirs = real_matrix(entry, "projector", dim);
        let mine = projector
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("projector");
        assert_eq!(distance(&mine, &theirs), 0.0, "{name} projector N = {p}");
    }
}

/// Every sector state list, sector matrix, eigenvalue, Kanamori
/// interaction and projector agrees with the Feynman fixture.
#[test]
fn feynman_sector_matrices() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/feynman");
    let Ok(cases) = fs::read_dir(root) else {
        eprintln!("skipping: {root} is missing, run tools/edref");
        return;
    };
    let mut checked = 0;
    for case in cases {
        let path = case.expect("case").path();
        let name = path
            .file_name()
            .expect("name")
            .to_string_lossy()
            .to_string();
        if !name.starts_with("hubbard_") && !name.starts_with("kanamori_") {
            continue;
        }
        let fixture = Fixture::load(&path).expect("fixture");
        let model = model(&fixture.data);
        let atol = fixture.meta.atol;
        let sectors = fixture.data["sectors"].as_array().expect("sectors").clone();
        for entry in &sectors {
            let (p, dim) = (count(entry, "particles"), count(entry, "dim"));
            let sector = Sector::new(&model.space, &[Charge::NFermion(p)]).expect("sector");
            assert_eq!(sector.len(), dim, "{name} N = {p}");
            let states: Vec<u128> = numbers(&entry["states"])
                .iter()
                .map(|s| *s as u128)
                .collect();
            assert_eq!(sector.states(), states, "{name} N = {p}");
            let mine = model
                .hamiltonian
                .assemble(&model.space, &sector, &sector, 0.0)
                .expect("block");
            let gap = distance(&mine, &real_matrix(entry, "matrix", dim));
            assert!(gap <= atol, "{name} N = {p}: {gap:.3e}");
            let evals = eigh(&mine).expect("eigh").0;
            let want = numbers(&entry["evals"]);
            for (a, b) in evals.iter().zip(&want) {
                assert!(
                    (a - b).abs() <= 1e-13,
                    "{name} N = {p}: {evals:?} vs {want:?}"
                );
            }
        }
        if name.starts_with("kanamori_") {
            check_kanamori(&name, &fixture.data, &model, &sectors, atol);
        }
        checked += 1;
    }
    assert_eq!(checked, 8, "expected the 8 cluster fixtures");
}

/// The particle-number blocks of a model.
fn fock_blocks(model: &Model) -> Vec<BlockBasis> {
    (0..=model.space.n_factors())
        .map(|p| {
            BlockBasis::Fock(Sector::new(&model.space, &[Charge::NFermion(p)]).expect("sector"))
        })
        .collect()
}

/// The real matrix `rows` of a JSON array of rows.
fn matrix_of(rows: &Value, n: usize) -> Matrix {
    let mut flat = Vec::with_capacity(n * n);
    for row in rows.as_array().expect("rows") {
        flat.extend(numbers(row).into_iter().map(Complex::from));
    }
    Matrix::from_vec(n, n, flat)
}

/// Assert `got` and `want` agree within `atol`.
fn near(got: f64, want: f64, atol: f64, what: &str) {
    assert!(
        (got - want).abs() <= atol,
        "{what}: {got:.15} vs {want:.15}"
    );
}

/// The model of the data with the fields of `quench_to` replaced.
fn quenched(data: &Data, quench_to: &Value) -> Model {
    let mut data = data.clone();
    for (key, value) in quench_to.as_object().expect("quench_to") {
        data.insert(key.clone(), value.clone());
    }
    model(&data)
}

/// Densities, double occupancies, density matrix, Green's functions
/// and the expectation values of arbitrary sector matrices, at
/// equilibrium and after the quench, agree with the Feynman fixtures.
#[test]
fn feynman_thermal_and_quench() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/feynman");
    let Ok(cases) = fs::read_dir(root) else {
        eprintln!("skipping: {root} is missing, run tools/edref");
        return;
    };
    let mut checked = 0;
    for case in cases {
        let path = case.expect("case").path();
        let name = path
            .file_name()
            .expect("name")
            .to_string_lossy()
            .to_string();
        if !name.starts_with("thermal_") {
            continue;
        }
        let fixture = Fixture::load(&path).expect("fixture");
        let data = &fixture.data;
        let atol = fixture.meta.atol;
        let beta = data["beta"].as_f64().expect("beta");
        let m0 = model(data);
        let m1 = quenched(data, &data["quench_to"]);
        let blocks = fock_blocks(&m0);
        let n = m0.space.n_factors();
        let modes: Vec<FactorId> = (0..n).map(FactorId::new).collect();

        let diag = diagonalize(&m0.hamiltonian, &m0.space, &blocks, &DiagOpts::default())
            .expect("diagonalize");
        let state = ThermalState::new(diag, beta).expect("thermal state");
        for (a, id) in modes.iter().enumerate() {
            near(
                state.n(*id).expect("n"),
                numbers(&data["n"])[a],
                atol,
                &format!("{name} n_{a}"),
            );
            if a % 2 == 0 {
                near(
                    state.d(modes[a], modes[a + 1]).expect("d"),
                    numbers(&data["d"])[a / 2],
                    atol,
                    &format!("{name} d_{}", a / 2),
                );
            }
        }
        // rho is stored row-major: entry (a, b) = <c^dag_b c_a>
        let rho = state.density_matrix(&modes).expect("rho");
        let rows = data["rho"].as_array().expect("rho");
        for a in 0..n {
            for b in 0..n {
                let got = rho[a * n + b];
                let want = rows[a].as_array().expect("row")[b]
                    .as_f64()
                    .expect("number");
                near(got.re, want, atol, &format!("{name} rho_{a}{b}"));
                assert!(got.im.abs() <= atol, "{name} rho_{a}{b} is real");
            }
        }

        let taus = numbers(&data["taus"]);
        let opts = LehmannOpts {
            channels: modes
                .iter()
                .flat_map(|a| modes.iter().map(move |b| (*a, *b)))
                .collect(),
            ..Default::default()
        };
        let lehmann = lehmann_single(&state, opts).expect("lehmann");
        for a in 0..n {
            for b in 0..n {
                let got = lehmann.tau(a, b, &taus).expect("tau");
                let want = numbers(&data["green"][format!("{a}_{b}")]);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    near(g.re, *w, atol, &format!("{name} G_{a}{b}"));
                    assert!(g.im.abs() <= atol);
                }
            }
        }

        let times = numbers(&data["times"]);
        let rt = RealTime::quench_constant(
            &m0.hamiltonian,
            &m1.hamiltonian,
            &m0.space,
            &blocks,
            beta,
            &DiagOpts::default(),
        )
        .expect("quench");
        for (obs, per_sector) in data["observables"].as_object().expect("observables") {
            let matrices = per_sector.as_array().expect("sectors");
            let thermal = numbers(&data["thermal"][obs]);
            let quench = data["quench"][obs].as_array().expect("sectors");
            for (p, rows) in matrices.iter().enumerate() {
                let dim = blocks[p].len();
                let a = matrix_of(rows, dim);
                near(
                    state
                        .expectation_matrix(&blocks[p], &a)
                        .expect("thermal")
                        .re,
                    thermal[p],
                    atol,
                    &format!("{name} {obs} thermal N = {p}"),
                );
                let got = rt
                    .expectation_matrix(&blocks[p], &a, &times)
                    .expect("quench");
                let want = numbers(&quench[p]);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    near(g.re, *w, atol, &format!("{name} {obs} quench N = {p}"));
                }
            }
        }
        for (a, id) in modes.iter().enumerate() {
            let op = Expr::new(Complex::ONE, vec![Elem::Number(*id)]);
            let got = rt.expectation(&op, &times).expect("n(t)");
            let want = numbers(&data["n_t"][a]);
            for (g, w) in got.iter().zip(&want) {
                near(g.re, *w, atol, &format!("{name} n_{a}(t)"));
            }
        }
        checked += 1;
    }
    assert_eq!(checked, 8, "expected the 8 thermal fixtures");
}

/// The caller-defined matrices: thermal values and the real part of
/// the quenched values agree with Feynman, and the full complex values
/// agree with a direct contraction of the spectral propagator.
#[test]
fn feynman_custom_matrices() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/feynman/custom");
    let Ok(fixture) = Fixture::load(std::path::Path::new(root)) else {
        eprintln!("skipping: {root} is missing, run tools/edref");
        return;
    };
    let data = &fixture.data;
    let atol = fixture.meta.atol;
    let n = data["n_spin_orbitals"].as_u64().expect("n_spin_orbitals") as usize;
    let beta = data["beta"].as_f64().expect("beta");
    let times = numbers(&data["times"]);
    let base = hubbard_chain(2, 0.0, 0.0, 0.0).expect("chain");
    let space = base.space;
    let entries = data["sectors"].as_array().expect("sectors");
    let sectors: Vec<Sector> = entries
        .iter()
        .map(|e| {
            let sector =
                Sector::new(&space, &[Charge::NFermion(count(e, "particles"))]).expect("sector");
            assert_eq!(
                sector.len(),
                count(e, "dim"),
                "N = {}",
                count(e, "particles")
            );
            sector
        })
        .collect();
    let blocks: Vec<BlockBasis> = sectors.iter().cloned().map(BlockBasis::Fock).collect();
    let sum_of = |key: &str| -> Expr {
        let mut total = Expr::from_terms(Vec::new());
        for (e, sector) in entries.iter().zip(&sectors) {
            let a = matrix_of(&e[key], sector.len());
            let part = Expr::from_dense_matrix(&space, sector, &a).expect("import");
            total = total + part;
        }
        total
    };
    let h0 = sum_of("h0");
    let h1 = sum_of("h1");
    let opts = DiagOpts::default();
    let diag = diagonalize(&h0, &space, &blocks, &opts).expect("diagonalize");
    let state = ThermalState::new(diag, beta).expect("thermal state");
    let rt = RealTime::quench_constant(&h0, &h1, &space, &blocks, beta, &opts).expect("quench");

    for p in 0..entries.len() {
        let dim = blocks[p].len();
        let pre = &state.diagonalized().blocks[p];
        let post = &rt.post().blocks[p];
        let mut rho0 = Matrix::zeros(dim);
        for q in 0..dim {
            for r in 0..dim {
                let mut x = Complex::ZERO;
                for (s, w) in state.weights(p).iter().enumerate() {
                    x += (pre.evecs.get(q, s) * pre.evecs.get(r, s).conj()).scale(*w);
                }
                rho0.set(q, r, x);
            }
        }
        let rho0 = rho0.scale(Complex::from(1.0 / state.shifted_partition_function()));
        for obs in ["symmetric", "asymmetric"] {
            let a = matrix_of(&data["observables"][obs][p], dim);
            near(
                state
                    .expectation_matrix(&blocks[p], &a)
                    .expect("thermal")
                    .re,
                numbers(&data["thermal"][obs])[p],
                atol,
                &format!("custom {obs} thermal N = {p}"),
            );
            let got = rt
                .expectation_matrix(&blocks[p], &a, &times)
                .expect("quench");
            let want = numbers(&data["quench"][obs][p]);
            for ((g, w), &t) in got.iter().zip(&want).zip(&times) {
                near(g.re, *w, atol, &format!("custom {obs} quench N = {p}"));
                let mut phase = Matrix::zeros(dim);
                for (k, energy) in post.evals.iter().enumerate() {
                    phase.set(k, k, Complex::from_polar(1.0, -energy * t));
                }
                let u = post.evecs.matmul(&phase).matmul(&post.evecs.adjoint());
                let rho_t = u.matmul(&rho0).matmul(&u.adjoint());
                let mut full = Complex::ZERO;
                for i in 0..dim {
                    for j in 0..dim {
                        full += rho_t.get(i, j) * a.get(j, i);
                    }
                }
                assert!(
                    (*g - full).abs() <= 1e-13,
                    "custom {obs} full N = {p} t = {t}: {g:?} vs {full:?}"
                );
                if obs == "symmetric" {
                    assert!(g.im.abs() <= atol);
                }
            }
        }
    }
    assert_eq!(n, space.n_factors());
}

/// The eigenvalues of `eigh_symmetric` agree with `eigh` on the random
/// symmetric matrices.
#[test]
fn feynman_eigh_symmetric() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/feynman");
    let Ok(cases) = fs::read_dir(root) else {
        eprintln!("skipping: {root} is missing, run tools/edref");
        return;
    };
    let mut checked = 0;
    for case in cases {
        let path = case.expect("case").path();
        let name = path
            .file_name()
            .expect("name")
            .to_string_lossy()
            .to_string();
        if !name.starts_with("eigh_symmetric_") {
            continue;
        }
        let fixture = Fixture::load(&path).expect("fixture");
        let n = fixture.data["matrix"].as_array().expect("rows").len();
        let a = matrix_of(&fixture.data["matrix"], n);
        let got = eigh(&a).expect("eigh").0;
        let want = numbers(&fixture.data["evals"]);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            near(*g, *w, 1e-13, &name);
        }
        checked += 1;
    }
    assert_eq!(checked, 4, "expected the 4 eigh_symmetric fixtures");
}
