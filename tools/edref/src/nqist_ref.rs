//
// Project : RustED (风荷)
// File    : tools/edref/src/nqist_ref.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : impurity fixtures from the exact-diagonalization reference of
//           nQIST: the eight cross-check models, a driven Holstein
//           case with non-commuting steps and caller-defined complex
//           matrices
//

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use nqist::ed::BathCoupling;
use nqist::ed::EdEvolution;
use nqist::ed::EdReference;
use nqist::ed::PhononCoupling;
use nqist::ed::PhononSpec;
use nqist::hamilton::LocalHamiltonian;
use nqist::hilbert::SectorClass;
use nqist::hilbert::build;
use serde_json::Value;
use serde_json::json;

use crate::common::Rng;
use crate::common::source_version;
use crate::common::write;

/// The inverse temperature of the fixtures.
const BETA: f64 = 5.0;

/// The time step of the real-time fixtures.
const DT: f64 = 0.05;

/// The number of steps of a quench.
const NT: usize = 12;

/// The phonon levels of the Holstein model (a power of two).
const NPH: usize = 16;

/// The Lorentzian broadening of the spectral functions.
const ETA: f64 = 0.1;

/// The doublon operator of the Holstein coupling.
const DOCC: [(usize, bool); 4] = [(0, true), (0, false), (1, true), (1, false)];

/// The impurity variants of the cross-check models.
#[derive(Clone, Copy)]
enum Variant {
    SingleBand,
    TwoBand,
    TwoBandKanamori,
    ThreeBand,
    ThreeBandKanamori,
}

impl Variant {
    /// The name of the variant.
    fn name(self) -> &'static str {
        match self {
            Variant::SingleBand => "SingleBand",
            Variant::TwoBand => "TwoBand",
            Variant::TwoBandKanamori => "TwoBandKanamori",
            Variant::ThreeBand => "ThreeBand",
            Variant::ThreeBandKanamori => "ThreeBandKanamori",
        }
    }

    /// The orbitals of the impurity.
    fn norb(self) -> usize {
        match self {
            Variant::SingleBand => 1,
            Variant::TwoBand | Variant::TwoBandKanamori => 2,
            Variant::ThreeBand | Variant::ThreeBandKanamori => 3,
        }
    }
}

/// One cross-check model.
struct Spec {
    name: &'static str,
    ntau: usize,
    variant: Variant,
    /// `[mu, U, J, delta, Bz, eps_up, eps_do]`.
    p: [f64; 7],
    bath: Vec<BathCoupling>,
    /// `(omega, lambda)` of the Holstein phonon.
    phonon: Option<(f64, f64)>,
    /// The quenched parameter name and its value after `t = 0`.
    quench: (&'static str, f64),
}

/// A parameter constant in time.
fn series(x: f64) -> Vec<f64> {
    vec![x; 3]
}

/// A parameter `f(t)` on the time slices `tstp + 1` (index 0 is the
/// equilibrium value).
fn series_of(nt: usize, f: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..nt + 2)
        .map(|i| f(i.saturating_sub(1) as f64 * DT))
        .collect()
}

/// The impurity Hamiltonian of a variant.
fn ham(variant: Variant, p: &[f64; 7]) -> LocalHamiltonian {
    let [mu, u, j, delta, bz, eps_up, eps_do] = *p;
    match variant {
        Variant::SingleBand => LocalHamiltonian::SingleBand {
            mu,
            u: series(u),
            eps_up: series(eps_up),
            eps_do: series(eps_do),
        },
        Variant::TwoBand => LocalHamiltonian::TwoBand {
            mu,
            u: series(u),
            j: series(j),
            delta: series(delta),
            bz: series(bz),
        },
        Variant::TwoBandKanamori => LocalHamiltonian::TwoBandKanamori {
            mu,
            u: series(u),
            j: series(j),
            delta: series(delta),
            bz: series(bz),
        },
        Variant::ThreeBand => LocalHamiltonian::ThreeBand {
            mu,
            u: series(u),
            j: series(j),
            delta: series(delta),
            bz: series(bz),
        },
        Variant::ThreeBandKanamori => LocalHamiltonian::ThreeBandKanamori {
            mu,
            u: series(u),
            j: series(j),
            delta: series(delta),
            bz: series(bz),
        },
    }
}

/// The bath levels `(imp_mode, eps, v)`.
fn bath(entries: &[(usize, f64, f64)]) -> Vec<BathCoupling> {
    entries
        .iter()
        .map(|&(imp_mode, eps, v)| BathCoupling { imp_mode, eps, v })
        .collect()
}

/// The Holstein phonon with the doublon coupling.
fn phonon(nph: usize, omega: f64, lambda: Vec<f64>) -> PhononSpec {
    PhononSpec {
        nph,
        omega,
        couplings: vec![PhononCoupling {
            ops: DOCC.to_vec(),
            lambda,
        }],
    }
}

/// The eight cross-check models.
fn specs() -> Vec<Spec> {
    let single = |eps_up, eps_do| [0.0, 2.0, 0.0, 0.0, 0.0, eps_up, eps_do];
    let two = |bz| [0.0, 2.0, 0.4, 0.8, bz, 0.0, 0.0];
    let three = |bz| [0.0, 2.0, 0.4, 0.8, bz, 0.0, 0.0];
    let two_bath = [(0, 0.5, 0.3), (1, -0.8, 0.35)];
    let three_bath = [(0, 0.5, 0.3), (1, -0.8, 0.35), (2, 0.9, 0.3)];
    vec![
        Spec {
            name: "singleband",
            ntau: 96,
            variant: Variant::SingleBand,
            p: single(0.15, -0.10),
            bath: bath(&[(0, 0.5, 0.40), (1, -0.3, 0.35)]),
            phonon: None,
            quench: ("u", 2.4),
        },
        Spec {
            name: "twoband_density",
            ntau: 96,
            variant: Variant::TwoBand,
            p: two(0.0),
            bath: bath(&two_bath),
            phonon: None,
            quench: ("u", 2.4),
        },
        Spec {
            name: "twoband_kanamori",
            ntau: 96,
            variant: Variant::TwoBandKanamori,
            p: two(0.0),
            bath: bath(&two_bath),
            phonon: None,
            quench: ("j", 0.6),
        },
        Spec {
            name: "twoband_kanamori_bz",
            ntau: 96,
            variant: Variant::TwoBandKanamori,
            p: two(0.3),
            bath: bath(&two_bath),
            phonon: None,
            quench: ("bz", 0.5),
        },
        Spec {
            name: "threeband_density",
            ntau: 64,
            variant: Variant::ThreeBand,
            p: three(0.0),
            bath: bath(&three_bath),
            phonon: None,
            quench: ("delta", 1.0),
        },
        Spec {
            name: "threeband_kanamori",
            ntau: 64,
            variant: Variant::ThreeBandKanamori,
            p: three(0.0),
            bath: bath(&three_bath),
            phonon: None,
            quench: ("j", 0.6),
        },
        Spec {
            name: "threeband_kanamori_bz",
            ntau: 64,
            variant: Variant::ThreeBandKanamori,
            p: three(0.2),
            bath: bath(&three_bath),
            phonon: None,
            quench: ("bz", 0.5),
        },
        Spec {
            name: "holstein",
            ntau: 64,
            variant: Variant::SingleBand,
            p: single(0.0, 0.0),
            bath: bath(&[(0, 0.5, 0.4), (1, 0.5, 0.4)]),
            phonon: Some((0.7, 0.4)),
            quench: ("lambda", 0.5),
        },
    ]
}

/// The quenched parameter array and phonon of a model.
fn quenched(spec: &Spec) -> ([f64; 7], Option<(f64, f64)>) {
    let mut q = spec.p;
    match spec.quench.0 {
        "u" => q[1] = spec.quench.1,
        "j" => q[2] = spec.quench.1,
        "delta" => q[3] = spec.quench.1,
        "bz" => q[4] = spec.quench.1,
        "lambda" => {
            return (q, spec.phonon.map(|(omega, _)| (omega, spec.quench.1)));
        }
        other => panic!("unknown quench parameter {other}"),
    }
    (q, spec.phonon)
}

/// A complex number as a `[re, im]` pair.
fn pair(z: Complex) -> Value {
    json!([z.re, z.im])
}

/// The non-zero entries of `a` as `[i, j, re, im]` rows.
fn sparse(a: &DenseMat) -> Vec<Value> {
    let mut out = Vec::new();
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let z = a.get(i, j);
            if z.re != 0.0 || z.im != 0.0 {
                out.push(json!([i, j, z.re, z.im]));
            }
        }
    }
    out
}

/// The matrix `a - b`.
fn difference(a: &DenseMat, b: &DenseMat) -> DenseMat {
    let mut out = DenseMat::zeros(a.size());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(i, j, a.get(i, j) - b.get(i, j));
        }
    }
    out
}

/// The Frobenius norm of the commutator `[a, b]`.
fn commutator(a: &DenseMat, b: &DenseMat) -> f64 {
    difference(&a.mat_mul(b), &b.mat_mul(a)).fro_norm()
}

/// The equilibrium and quench data of a cross-check model.
fn data(spec: &Spec) -> Value {
    let norb = spec.variant.norb();
    let nmodes = 2 * norb;
    let hs = build(norb, SectorClass::SpinResolved);
    let ham_eq = ham(spec.variant, &spec.p);
    let (pq, phonon_q) = quenched(spec);
    let ham_q = ham(spec.variant, &pq);
    let ph_eq = spec
        .phonon
        .map(|(omega, lambda)| phonon(NPH, omega, series(lambda)));
    let ph_q = phonon_q.map(|(omega, lambda)| phonon(NPH, omega, series(lambda)));
    let nfbits = nmodes + spec.bath.len();
    let dim = (1usize << nfbits) * ph_eq.as_ref().map_or(1, |p| p.nph);
    let joint = |ham: &LocalHamiltonian, tstp: i64, ph: &Option<PhononSpec>| match ph {
        Some(p) => nqist::ed::hamiltonian_at_phonon(ham, &hs, &spec.bath, &[], tstp, p),
        None => nqist::ed::hamiltonian_at(ham, &hs, &spec.bath, &[], tstp),
    };
    let h_eq = joint(&ham_eq, -1, &ph_eq);
    let h0 = joint(&ham_eq, 0, &ph_eq);
    let h1 = joint(&ham_q, 0, &ph_q);

    let ed = EdReference::build_with_phonon(&ham_eq, &hs, &spec.bath, &[], BETA, ph_eq.as_ref());
    let mut eigenvalues = ed.eigenvalues().to_vec();
    eigenvalues.sort_by(|a, b| a.total_cmp(b));
    let emin = eigenvalues[0];
    let weights: Vec<f64> = ed
        .eigenvalues()
        .iter()
        .map(|&e| (-BETA * (e - emin)).exp())
        .collect();
    let energy: f64 = ed
        .eigenvalues()
        .iter()
        .zip(&weights)
        .map(|(&e, &w)| e * w)
        .sum::<f64>()
        / ed.partition();

    let numbers: Vec<Value> = (0..nmodes)
        .map(|mode| json!(ed.expectation(&[(mode, true), (mode, false)]).re))
        .collect();
    let docc: Vec<Vec<f64>> = (0..norb)
        .map(|a| {
            (0..norb)
                .map(|b| {
                    ed.expectation(&[(a, true), (a, false), (norb + b, true), (norb + b, false)])
                        .re
                })
                .collect()
        })
        .collect();

    let taus: Vec<f64> = (0..=spec.ntau)
        .map(|i| BETA * i as f64 / spec.ntau as f64)
        .collect();
    let greens_tau: Vec<Value> = (0..nmodes)
        .map(|mode| {
            json!(
                taus.iter()
                    .map(|&tau| ed.greens_tau(mode, tau))
                    .collect::<Vec<_>>()
            )
        })
        .collect();

    let times: Vec<f64> = (0..=NT).map(|k| DT * k as f64).collect();
    let (mut gtr, mut les, mut ret) = (Vec::new(), Vec::new(), Vec::new());
    for mode in 0..nmodes {
        gtr.push(json!(
            times
                .iter()
                .map(|&t| pair(ed.greens_gtr(mode, t)))
                .collect::<Vec<_>>()
        ));
        les.push(json!(
            times
                .iter()
                .map(|&t| pair(ed.greens_les(mode, t)))
                .collect::<Vec<_>>()
        ));
        ret.push(json!(
            times
                .iter()
                .map(|&t| pair(ed.greens_ret(mode, t)))
                .collect::<Vec<_>>()
        ));
    }

    let omega: Vec<f64> = (0..161).map(|k| -4.0 + 8.0 * k as f64 / 160.0).collect();
    let spectral: Vec<Value> = (0..nmodes)
        .map(|mode| json!(ed.spectral_function(mode, &omega, ETA)))
        .collect();

    let modes: Vec<usize> = (0..nmodes).collect();
    let evo = EdEvolution::build_quench_with_layout(&h0, &h1, NT, DT, BETA, &modes, nfbits);
    let two_time = |kind: &str| -> Vec<Value> {
        (0..nmodes)
            .map(|mode| {
                let mut rows = Vec::new();
                for n in 0..=NT {
                    for np in 0..=n {
                        let g = match kind {
                            "ret" => evo.greens_ret(mode, n, np),
                            "les" => evo.greens_les(mode, n, np),
                            _ => evo.greens_gtr(mode, n, np),
                        };
                        rows.push(json!([n, np, g.re, g.im]));
                    }
                }
                json!(rows)
            })
            .collect()
    };

    let mut out = json!({
        "variant": spec.variant.name(),
        "norb": norb,
        "ntau": spec.ntau,
        "beta": BETA,
        "p": spec.p,
        "bath": spec.bath.iter().map(|b| json!([b.imp_mode, b.eps, b.v])).collect::<Vec<_>>(),
        "quench": { "param": spec.quench.0, "value": spec.quench.1 },
        "nfbits": nfbits,
        "nph": ph_eq.as_ref().map_or(1, |p| p.nph),
        "dim": dim,
        "hamiltonian": sparse(&h_eq),
        "hamiltonian_t0": sparse(&h0),
        "hamiltonian_quench": sparse(&h1),
        "z_shift": ed.partition(),
        "emin": emin,
        "eigenvalues": eigenvalues,
        "energy": energy,
        "n": numbers,
        "docc": docc,
        "taus": taus,
        "greens_tau": greens_tau,
        "times": times,
        "gtr": gtr,
        "les": les,
        "ret": ret,
        "omega": omega,
        "eta": ETA,
        "spectral": spectral,
        "dt": DT,
        "nt": NT,
        "quench_gtr": two_time("gtr"),
        "quench_les": two_time("les"),
        "quench_ret": two_time("ret"),
    });
    if let Some((omega_p, lambda)) = spec.phonon {
        out["phonon"] = json!({
            "nph": NPH,
            "omega": omega_p,
            "lambda": lambda,
            "ops": DOCC.iter().map(|&(m, cre)| json!([m, cre])).collect::<Vec<_>>(),
        });
        out["nphonon"] = json!(ed.phonon_number());
        let flat = phonon(1, omega_p, series(lambda));
        let single = nqist::ed::hamiltonian_at_phonon(&ham_eq, &hs, &spec.bath, &[], -1, &flat);
        out["fermion_dim"] = json!(1usize << nfbits);
        out["hamiltonian_nph1"] = json!(sparse(&single));
        out["quench"]["from"] = json!(lambda);
    } else {
        let from = match spec.quench.0 {
            "u" => spec.p[1],
            "j" => spec.p[2],
            "delta" => spec.p[3],
            "bz" => spec.p[4],
            _ => unreachable!(),
        };
        out["quench"]["from"] = json!(from);
    }
    out
}

/// The metadata of a fixture.
fn metadata(name: &str, version: &str, description: &str, nmodes: usize) -> Value {
    let m = serde_json::json!({
        "source": "nqist",
        "version": version,
        "case": name,
        "hamiltonian": description,
        "mode_order": (0..nmodes).collect::<Vec<_>>(),
        "beta": BETA,
        "frequencies": [],
        "conventions": {
            "layout": "row-major, complex entries as [re, im]",
            "modes": "impurity bit spin * norb + orb, bath bits above, phonon number above the fermion bits",
            "greens_tau": "-<c(tau) c^dag(0)>",
            "gtr": "-i <c(t) c^dag(0)>",
            "les": "+i <c^dag(0) c(t)>",
            "ret": "-i <{c(t), c^dag(0)}> for t >= 0, no theta function",
            "spectral": "-(1/pi) Im G^R(omega + i eta)",
            "two_time": "[n, np, re, im] with t_n = n dt"
        },
        "atol": 1e-12,
        "rtol": 1e-12
    });
    m
}

/// The driven Holstein case: a time-dependent crystal field and a
/// time-dependent electron-phonon coupling, so that adjacent steps
/// differ and do not commute.
fn drive() -> Value {
    let hs = build(1, SectorClass::SpinResolved);
    let bath = bath(&[(0, 0.5, 0.4), (1, 0.5, 0.4)]);
    let field = |t: f64| 0.2 * (1.3 * t).cos();
    let coupling = |t: f64| 0.4 + 0.3 * (0.9 * t).sin();
    let eps_up = series_of(NT, field);
    let eps_do = series_of(NT, |t| -field(t));
    let lambda = series_of(NT, coupling);
    let ham = LocalHamiltonian::SingleBand {
        mu: 0.0,
        u: series_of(NT, |_| 2.0),
        eps_up: eps_up.clone(),
        eps_do: eps_do.clone(),
    };
    let ph = phonon(4, 0.7, lambda.clone());
    let nfbits = 2 + bath.len();
    let h0 = nqist::ed::hamiltonian_at_phonon(&ham, &hs, &bath, &[], -1, &ph);
    let steps: Vec<DenseMat> = (0..NT as i64)
        .map(|k| nqist::ed::hamiltonian_at_phonon(&ham, &hs, &bath, &[], k, &ph))
        .collect();
    assert!(
        difference(&steps[0], &steps[1]).fro_norm() > 1e-3,
        "the drive must change the Hamiltonian"
    );
    assert!(
        commutator(&steps[0], &steps[1]) > 1e-3,
        "the steps must not commute"
    );
    let modes: Vec<usize> = (0..2).collect();
    let evo = EdEvolution::build_with_layout(&h0, &steps, DT, BETA, &modes, nfbits);
    let two_time = |kind: &str, all: bool| -> Vec<Value> {
        modes
            .iter()
            .map(|&mode| {
                let mut rows = Vec::new();
                for n in 0..=NT {
                    for np in 0..=NT {
                        if !all && np > n {
                            continue;
                        }
                        let g = match kind {
                            "ret" => evo.greens_ret(mode, n, np),
                            "les" => evo.greens_les(mode, n, np),
                            _ => evo.greens_gtr(mode, n, np),
                        };
                        rows.push(json!([n, np, g.re, g.im]));
                    }
                }
                json!(rows)
            })
            .collect()
    };
    let ed = EdReference::build_with_phonon(&ham, &hs, &bath, &[], BETA, Some(&ph));
    let mut eigenvalues = ed.eigenvalues().to_vec();
    eigenvalues.sort_by(|a, b| a.total_cmp(b));
    let taus: Vec<f64> = (0..=64).map(|i| BETA * i as f64 / 64.0).collect();
    json!({
        "variant": "SingleBand",
        "norb": 1,
        "beta": BETA,
        "mu": 0.0,
        "u": 2.0,
        "eps_up": eps_up,
        "eps_do": eps_do,
        "bath": bath.iter().map(|b| json!([b.imp_mode, b.eps, b.v])).collect::<Vec<_>>(),
        "phonon": {
            "nph": 4,
            "omega": 0.7,
            "lambda": lambda,
            "ops": DOCC.iter().map(|&(m, cre)| json!([m, cre])).collect::<Vec<_>>(),
        },
        "nfbits": nfbits,
        "nph": 4,
        "dim": h0.size(),
        "dt": DT,
        "nt": NT,
        "commutator": commutator(&steps[0], &steps[1]),
        "h0": sparse(&h0),
        "h_steps": steps.iter().map(|h| json!(sparse(h))).collect::<Vec<_>>(),
        "z_shift": ed.partition(),
        "emin": eigenvalues[0],
        "eigenvalues": eigenvalues,
        "n": (0..2).map(|mode| ed.expectation(&[(mode, true), (mode, false)]).re).collect::<Vec<_>>(),
        "nphonon": ed.phonon_number(),
        "taus": taus,
        "greens_tau": (0..2)
            .map(|mode| {
                taus.iter()
                    .map(|&tau| ed.greens_tau(mode, tau))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>(),
        "gtr": two_time("gtr", true),
        "les": two_time("les", true),
        "ret": two_time("ret", false),
    })
}

/// The caller-defined case: random complex Hermitian matrices before
/// and after every step, without any conserved quantum number.
fn custom() -> Value {
    let (nfbits, nt, dt) = (4usize, 6usize, 0.1);
    let dim = 1 << nfbits;
    let mut rng = Rng(20261203);
    let mut hermitian = || -> DenseMat {
        let mut a = DenseMat::zeros(dim);
        for i in 0..dim {
            for j in i..dim {
                let z = if i == j {
                    Complex::new(rng.next() - 0.5, 0.0)
                } else {
                    rng.complex()
                };
                a.set(i, j, z);
                a.set(j, i, z.conj());
            }
        }
        a
    };
    let h0 = hermitian();
    let steps: Vec<DenseMat> = (0..nt).map(|_| hermitian()).collect();
    let commutators: Vec<f64> = std::iter::once(&h0)
        .chain(steps.iter())
        .zip(steps.iter())
        .map(|(a, b)| commutator(a, b))
        .collect();
    assert!(commutators.iter().all(|c| *c > 1e-3));
    let modes: Vec<usize> = (0..nfbits).collect();
    let evo = EdEvolution::build_with_layout(&h0, &steps, dt, BETA, &modes, nfbits);
    let dense = |a: &DenseMat| -> Value {
        json!(
            (0..dim)
                .map(|i| (0..dim).map(|j| pair(a.get(i, j))).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        )
    };
    let two_time = |kind: &str| -> Vec<Value> {
        modes
            .iter()
            .map(|&mode| {
                let mut rows = Vec::new();
                for n in 0..=nt {
                    for np in 0..=nt {
                        if kind == "ret" && np > n {
                            continue;
                        }
                        let g = match kind {
                            "ret" => evo.greens_ret(mode, n, np),
                            "les" => evo.greens_les(mode, n, np),
                            _ => evo.greens_gtr(mode, n, np),
                        };
                        rows.push(json!([n, np, g.re, g.im]));
                    }
                }
                json!(rows)
            })
            .collect()
    };
    json!({
        "nfbits": nfbits,
        "nph": 1,
        "dim": dim,
        "beta": BETA,
        "dt": dt,
        "nt": nt,
        "commutators": commutators,
        "h0": dense(&h0),
        "h_steps": steps.iter().map(dense).collect::<Vec<_>>(),
        "gtr": two_time("gtr"),
        "les": two_time("les"),
        "ret": two_time("ret"),
    })
}

/// The generators write into `dir`; see `generate`.
pub fn generate(dir: &Path) -> Vec<PathBuf> {
    fs::create_dir_all(dir).expect("create the fixture directory");
    let version = source_version("nQIST");
    let mut written = Vec::new();
    for spec in specs() {
        let description = format!(
            "{} impurity with {} bath levels{}",
            spec.variant.name(),
            spec.bath.len(),
            if spec.phonon.is_some() {
                " and a Holstein phonon"
            } else {
                ""
            }
        );
        let m = metadata(spec.name, &version, &description, 2 * spec.variant.norb());
        written.push(write(dir, spec.name, &m, &data(&spec)));
    }
    let m = metadata(
        "holstein_drive",
        &version,
        "Holstein impurity with a time-dependent crystal field and electron-phonon coupling",
        2,
    );
    written.push(write(dir, "holstein_drive", &m, &drive()));
    let m = metadata(
        "custom_complex",
        &version,
        "caller-defined random complex Hermitian matrices without conserved quantum numbers",
        4,
    );
    written.push(write(dir, "custom_complex", &m, &custom()));
    written
}
