//
// Project : RustED (风荷)
// File    : tools/edref/src/feynman_ref.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : cluster fixtures from the exact-diagonalization reference of
//           Feynman: sector matrices, eigenvalues, projectors, the
//           Kanamori interaction, thermal values, Green's functions,
//           quenches and caller-defined matrices
//

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use feynman::ed::HubbardModel;
use feynman::ed::KanamoriModel;
use feynman::ed::RealTimeEvolution;
use feynman::ed::Sector;
use feynman::ed::SectorModel;
use feynman::ed::ThermalState;
use serde_json::Value;
use serde_json::json;

use feynman::ed::eigh_symmetric;

use crate::common::Rng;
use crate::common::meta;
use crate::common::real_rows;
use crate::common::source_version;
use crate::common::write;

/// The inverse temperature of the thermal fixtures.
const BETA: f64 = 4.0;

/// The generators write into `dir`; see `generate`.
pub fn generate(dir: &Path) -> Vec<PathBuf> {
    fs::create_dir_all(dir).expect("create the fixture directory");
    let version = source_version("Feynman");
    let mut written = Vec::new();

    for n_sites in 1..=4 {
        let eps: Vec<f64> = (0..n_sites).map(|i| 0.1 * i as f64).collect();
        let hopping = chain_bonds(n_sites, 0.5, -0.2);
        let u: Vec<f64> = (0..n_sites).map(|i| 1.0 + 0.2 * i as f64).collect();
        let mu = 0.3;
        let model = HubbardModel::new(n_sites, eps.clone(), hopping.clone(), u.clone(), mu);
        let data = json!({
            "n_sites": n_sites,
            "eps": eps,
            "hopping": bonds(&hopping),
            "u": u,
            "mu": mu,
            "sectors": sectors(&model),
        });
        let m = meta(
            "feynman",
            &version,
            &format!("Hubbard cluster, {n_sites} sites, mu = {mu}"),
            (0..2 * n_sites).collect(),
        );
        written.push(write(dir, &format!("hubbard_{n_sites}"), &m, &data));
    }

    for (n_sites, n_orb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let n = n_sites * n_orb;
        let eps: Vec<f64> = (0..n).map(|m| 0.15 * m as f64 - 0.1).collect();
        let hopping = chain_bonds(n, 0.3, 0.0);
        let u: Vec<f64> = (0..n).map(|m| 2.0 - 0.1 * m as f64).collect();
        let up: Vec<f64> = (0..n).map(|m| 1.2 + 0.05 * m as f64).collect();
        let j: Vec<f64> = (0..n).map(|m| 0.3 + 0.02 * m as f64).collect();
        let mu = 0.4;
        let model = KanamoriModel::new(
            n_sites,
            n_orb,
            eps.clone(),
            hopping.clone(),
            u.clone(),
            up.clone(),
            j.clone(),
            mu,
        );
        let projector_modes: Vec<usize> = (0..n_orb.min(2)).map(|o| 2 * o).collect();
        let data = json!({
            "n_sites": n_sites,
            "n_orbital": n_orb,
            "eps": eps,
            "hopping": bonds(&hopping),
            "u": u,
            "up": up,
            "j": j,
            "mu": mu,
            "projector_modes": projector_modes,
            "sectors": kanamori_sectors(&model, &projector_modes),
        });
        let m = meta(
            "feynman",
            &version,
            &format!("Kanamori cluster, {n_sites} sites, {n_orb} orbitals, mu = {mu}"),
            (0..2 * n).collect(),
        );
        written.push(write(
            dir,
            &format!("kanamori_{n_sites}_{n_orb}"),
            &m,
            &data,
        ));
    }

    let mut rng = Rng(99);
    for n in [1usize, 3, 8, 20] {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let x = rng.next() - 0.5;
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        let (evals, _) = eigh_symmetric(&a, n);
        let data = json!({
            "matrix": real_rows(&a, n),
            "evals": evals,
        });
        let m = meta(
            "feynman",
            &version,
            &format!("random real symmetric matrix, n = {n}"),
            Vec::new(),
        );
        written.push(write(dir, &format!("eigh_symmetric_{n}"), &m, &data));
    }

    written.extend(thermal(dir, &version));
    written
}

/// The bonds `(i, i + 1, t)` of a chain of `n` sites and, for `n` of
/// at least three sites, the wrap-around bond `(0, n - 1, wrap)`.
fn chain_bonds(n: usize, t: f64, wrap: f64) -> Vec<(usize, usize, f64)> {
    let mut bonds: Vec<(usize, usize, f64)> =
        (0..n.saturating_sub(1)).map(|i| (i, i + 1, t)).collect();
    if n >= 3 && wrap != 0.0 {
        bonds.push((0, n - 1, wrap));
    }
    bonds
}

/// The bonds as `[i, j, t]` triples.
fn bonds(hopping: &[(usize, usize, f64)]) -> Vec<Value> {
    hopping.iter().map(|(i, j, t)| json!([i, j, t])).collect()
}

/// The particle-number sectors of `model`: the states, the sector
/// matrix and the eigenvalues of `eigh_symmetric`.
fn sectors(model: &impl SectorModel) -> Vec<Value> {
    let sectors = model.sectors();
    (0..sectors.len())
        .map(|p| {
            let sector = &sectors[p];
            let matrix = model.sector_matrix(sector);
            let dim = sector.len();
            let (evals, _) = eigh_symmetric(&matrix, dim);
            json!({
                "particles": p,
                "states": sector.states,
                "dim": dim,
                "matrix": real_rows(&matrix, dim),
                "evals": evals,
            })
        })
        .collect()
}

/// The sectors of a Kanamori cluster with the interaction matrix and
/// the projector onto `modes` of every sector.
fn kanamori_sectors(model: &KanamoriModel, modes: &[usize]) -> Vec<Value> {
    let mut out = sectors(model);
    let sectors = model.sectors();
    for (p, entry) in out.iter_mut().enumerate() {
        let dim = sectors[p].len();
        entry["interaction"] = json!(real_rows(&model.interaction_matrix(&sectors[p]), dim));
        entry["projector"] = json!(real_rows(&model.projector(&sectors[p], modes), dim));
    }
    out
}

/// The projector `prod_{a in modes} n_a` in the sector (a diagonal
/// matrix), for any model.
fn projector(model: &impl SectorModel, p: usize, modes: &[usize]) -> Vec<f64> {
    let sectors = model.sectors();
    let dim = sectors[p].len();
    let mut out = vec![0.0; dim * dim];
    for (q, &s) in sectors[p].states.iter().enumerate() {
        out[q * dim + q] = modes.iter().all(|&a| (s >> a) & 1 == 1) as i32 as f64;
    }
    out
}

fn evolve(
    m0: &impl SectorModel,
    m1: &impl SectorModel,
    beta: f64,
    taus: &[f64],
    times: &[f64],
    observables: &[(String, Vec<Vec<f64>>)],
) -> Value {
    let state = ThermalState::new(m0, beta);
    let evolution = RealTimeEvolution::new(m0, m1, beta);
    let n = m0.n_spin_orbitals();
    let n_sectors = n + 1;
    let rho = state.density_matrix(m0);
    let mut green = serde_json::Map::new();
    for a in 0..n {
        for b in 0..n {
            green.insert(
                format!("{a}_{b}"),
                json!(state.green_values(m0, a, b, taus)),
            );
        }
    }
    let mut thermal = serde_json::Map::new();
    let mut quench = serde_json::Map::new();
    let mut matrices = serde_json::Map::new();
    for (name, per_sector) in observables {
        thermal.insert(
            name.clone(),
            json!(
                (0..n_sectors)
                    .map(|p| state.expectation(p, &per_sector[p]))
                    .collect::<Vec<_>>()
            ),
        );
        quench.insert(
            name.clone(),
            json!(
                (0..n_sectors)
                    .map(|p| times
                        .iter()
                        .map(|&t| evolution.expectation(p, &per_sector[p], t))
                        .collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            ),
        );
        let sectors = m0.sectors();
        matrices.insert(
            name.clone(),
            json!(
                per_sector
                    .iter()
                    .enumerate()
                    .map(|(p, m)| real_rows(m, sectors[p].len()))
                    .collect::<Vec<_>>()
            ),
        );
    }
    let evolving = Some((&evolution, times));
    let mut densities = Vec::new();
    let mut densities_t = Vec::new();
    let mut doubles = Vec::new();
    let mut doubles_t = Vec::new();
    for a in 0..n {
        let matrices: Vec<Vec<f64>> = (0..n_sectors).map(|p| projector(m0, p, &[a])).collect();
        densities.push(sum_over_sectors(&state, n_sectors, &matrices, None)[0]);
        densities_t.push(sum_over_sectors(&state, n_sectors, &matrices, evolving));
    }
    for a in (0..n).step_by(2) {
        let matrices: Vec<Vec<f64>> = (0..n_sectors)
            .map(|p| projector(m0, p, &[a, a + 1]))
            .collect();
        doubles.push(sum_over_sectors(&state, n_sectors, &matrices, None)[0]);
        doubles_t.push(sum_over_sectors(&state, n_sectors, &matrices, evolving));
    }
    json!({
        "beta": beta,
        "taus": taus,
        "times": times,
        "n": densities,
        "n_t": densities_t,
        "d": doubles,
        "d_t": doubles_t,
        "rho": real_rows(&rho, n),
        "green": green,
        "observables": matrices,
        "thermal": thermal,
        "quench": quench,
    })
}

fn sum_over_sectors(
    state: &ThermalState,
    n_sectors: usize,
    matrices: &[Vec<f64>],
    evolution: Option<(&RealTimeEvolution, &[f64])>,
) -> Vec<f64> {
    match evolution {
        None => vec![
            (0..n_sectors)
                .map(|p| state.expectation(p, &matrices[p]))
                .sum(),
        ],
        Some((evolution, times)) => times
            .iter()
            .map(|&t| {
                (0..n_sectors)
                    .map(|p| evolution.expectation(p, &matrices[p], t))
                    .sum()
            })
            .collect(),
    }
}

/// The thermal and quench fixtures: every cluster of the sector
/// fixtures quenched to a rescaled Hamiltonian, and a caller-defined
/// case with random matrices.
fn thermal(dir: &Path, version: &str) -> Vec<PathBuf> {
    let mut written = Vec::new();
    let taus: Vec<f64> = (0..21).map(|k| BETA * k as f64 / 20.0).collect();
    let times: Vec<f64> = (0..21).map(|k| 0.25 * k as f64).collect();

    for n_sites in 1..=4 {
        let eps: Vec<f64> = (0..n_sites).map(|i| 0.1 * i as f64).collect();
        let hopping = chain_bonds(n_sites, 0.5, -0.2);
        let u: Vec<f64> = (0..n_sites).map(|i| 1.0 + 0.2 * i as f64).collect();
        let mu = 0.3;
        let hopping1: Vec<(usize, usize, f64)> =
            hopping.iter().map(|&(i, j, t)| (i, j, 1.5 * t)).collect();
        let u1: Vec<f64> = u.iter().map(|x| 0.5 * x).collect();
        let mu1 = mu + 0.2;
        let m0 = HubbardModel::new(n_sites, eps.clone(), hopping.clone(), u.clone(), mu);
        let m1 = HubbardModel::new(n_sites, eps.clone(), hopping1.clone(), u1.clone(), mu1);
        let observables = vec![
            ("hamiltonian0".to_owned(), per_sector(&m0)),
            ("hamiltonian1".to_owned(), per_sector(&m1)),
        ];
        let mut data = evolve(&m0, &m1, BETA, &taus, &times, &observables);
        data["n_sites"] = json!(n_sites);
        data["eps"] = json!(eps);
        data["hopping"] = json!(bonds(&hopping));
        data["u"] = json!(u);
        data["mu"] = json!(mu);
        data["quench_to"] = json!({
            "hopping": bonds(&hopping1),
            "u": u1,
            "mu": mu1,
        });
        let mut m = meta(
            "feynman",
            version,
            &format!("Hubbard cluster, {n_sites} sites, mu = {mu}, thermal state and quench"),
            (0..2 * n_sites).collect(),
        );
        m["beta"] = json!(BETA);
        written.push(write(dir, &format!("thermal_hubbard_{n_sites}"), &m, &data));
    }

    for (n_sites, n_orb) in [(1usize, 1usize), (1, 2), (2, 1), (2, 2)] {
        let n = n_sites * n_orb;
        let eps: Vec<f64> = (0..n).map(|m| 0.15 * m as f64 - 0.1).collect();
        let hopping = chain_bonds(n, 0.3, 0.0);
        let u: Vec<f64> = (0..n).map(|m| 2.0 - 0.1 * m as f64).collect();
        let up: Vec<f64> = (0..n).map(|m| 1.2 + 0.05 * m as f64).collect();
        let j: Vec<f64> = (0..n).map(|m| 0.3 + 0.02 * m as f64).collect();
        let mu = 0.4;
        let m0 = KanamoriModel::new(
            n_sites,
            n_orb,
            eps.clone(),
            hopping.clone(),
            u.clone(),
            up.clone(),
            j.clone(),
            mu,
        );
        let (u1, up1, j1, mu1) = (
            u.iter().map(|x| 0.5 * x).collect::<Vec<_>>(),
            up.iter().map(|x| 0.6 * x).collect::<Vec<_>>(),
            j.iter().map(|x| 0.8 * x).collect::<Vec<_>>(),
            mu + 0.2,
        );
        let m1 = KanamoriModel::new(
            n_sites,
            n_orb,
            eps.clone(),
            hopping.clone(),
            u1.clone(),
            up1.clone(),
            j1.clone(),
            mu1,
        );
        let projector_modes: Vec<usize> = (0..n_orb.min(2)).map(|o| 2 * o).collect();
        let sectors = m0.sectors();
        let interaction: Vec<Vec<f64>> = (0..=2 * n)
            .map(|p| m0.interaction_matrix(&sectors[p]))
            .collect();
        let projector: Vec<Vec<f64>> = (0..=2 * n)
            .map(|p| m0.projector(&sectors[p], &projector_modes))
            .collect();
        let observables = vec![
            ("hamiltonian0".to_owned(), per_sector(&m0)),
            ("hamiltonian1".to_owned(), per_sector(&m1)),
            ("interaction".to_owned(), interaction),
            ("projector".to_owned(), projector),
        ];
        let mut data = evolve(&m0, &m1, BETA, &taus, &times, &observables);
        data["n_sites"] = json!(n_sites);
        data["n_orbital"] = json!(n_orb);
        data["eps"] = json!(eps);
        data["hopping"] = json!(bonds(&hopping));
        data["u"] = json!(u);
        data["up"] = json!(up);
        data["j"] = json!(j);
        data["mu"] = json!(mu);
        data["projector_modes"] = json!(projector_modes);
        data["quench_to"] = json!({
            "u": u1,
            "up": up1,
            "j": j1,
            "mu": mu1,
        });
        let mut m = meta(
            "feynman",
            version,
            &format!(
                "Kanamori cluster, {n_sites} sites, {n_orb} orbitals, mu = {mu}, thermal state and quench"
            ),
            (0..2 * n).collect(),
        );
        m["beta"] = json!(BETA);
        written.push(write(
            dir,
            &format!("thermal_kanamori_{n_sites}_{n_orb}"),
            &m,
            &data,
        ));
    }
    written.push(custom(dir, version, &times));
    written
}

/// The sector matrices of `model`, one per sector.
fn per_sector(model: &impl SectorModel) -> Vec<Vec<f64>> {
    model
        .sectors()
        .iter()
        .map(|s| model.sector_matrix(s))
        .collect()
}

/// A model with caller-defined sector matrices.
struct Custom {
    n: usize,
    sectors: Vec<Sector>,
    matrices: Vec<Vec<f64>>,
}

impl SectorModel for Custom {
    fn n_spin_orbitals(&self) -> usize {
        self.n
    }

    fn sectors(&self) -> Vec<Sector> {
        self.sectors.clone()
    }

    fn sector_matrix(&self, sector: &Sector) -> Vec<f64> {
        let p = self
            .sectors
            .iter()
            .position(|s| s.states == sector.states)
            .expect("a sector of the model");
        self.matrices[p].clone()
    }
}

/// The caller-defined case: four spin-orbitals, random symmetric sector
/// Hamiltonians before and after the quench, a random symmetric and a
/// random non-symmetric real observable per sector.
fn custom(dir: &Path, version: &str, times: &[f64]) -> PathBuf {
    let n = 4usize;
    let beta = 5.0;
    let mut rng = Rng(2024);
    let sectors: Vec<Sector> = (0..=n).map(|p| Sector::new(n, p)).collect();
    let mut random = |symmetric: bool| -> Vec<Vec<f64>> {
        sectors
            .iter()
            .map(|sector| {
                let dim = sector.len();
                let mut a = vec![0.0; dim * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        let x = rng.next() - 0.5;
                        if symmetric && j < i {
                            a[i * dim + j] = a[j * dim + i];
                        } else {
                            a[i * dim + j] = x;
                        }
                    }
                }
                a
            })
            .collect()
    };
    let h0 = Custom {
        n,
        sectors: sectors.clone(),
        matrices: random(true),
    };
    let h1 = Custom {
        n,
        sectors: sectors.clone(),
        matrices: random(true),
    };
    let symmetric = random(true);
    let asymmetric = random(false);
    let observables = vec![
        ("symmetric".to_owned(), symmetric.clone()),
        ("asymmetric".to_owned(), asymmetric.clone()),
    ];
    let mut data = evolve(&h0, &h1, beta, &[], times, &observables);
    data["n_spin_orbitals"] = json!(n);
    data["beta"] = json!(beta);
    data["sectors"] = json!(
        sectors
            .iter()
            .enumerate()
            .map(|(p, sector)| {
                let dim = sector.len();
                json!({
                    "particles": p,
                    "states": sector.states,
                    "dim": dim,
                    "h0": real_rows(&h0.matrices[p], dim),
                    "h1": real_rows(&h1.matrices[p], dim),
                })
            })
            .collect::<Vec<_>>()
    );
    let mut m = meta(
        "feynman",
        version,
        "caller-defined random symmetric sector Hamiltonians and observables",
        (0..n).collect(),
    );
    m["beta"] = json!(beta);
    write(dir, "custom", &m, &data)
}
