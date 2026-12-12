//
// Project : RustED (风荷)
// File    : src/bin/rusted-xas.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the X-ray absorption and scattering of three presets, by the
//           full spectrum
//

//! Three presets over a full core shell, in thermal equilibrium at the
//! inverse temperature `beta`: `siam`, one valence orbital holding one
//! electron over a `p` core shell; `1v1c`, a `d^8` ion over a `p` core
//! shell; `2v1c`, a `d` shell holding one electron and an empty `p` one
//! over an `s` core shell. The absorption `XAS` and the scattering `RIXS`
//! by the full spectrum, with the Slater integrals, the broadenings, the
//! polarization and the grids on the command line; the rest of the models
//! is that of the EDRIXS fixtures of the tests. The energies are relative
//! to the absorption edge.
//!
//! `rusted-xas --help` lists the keys.

mod common;

use std::f64::consts::PI;
use std::process::ExitCode;

use fir::complex::Complex;
use rusted::{
    Analysis, BlockBasis, Broadening, CoulombTensor, CrystalField, DiagOpts, Diagonalized, Elem,
    Expr, Factor, FactorId, Geometry, InterShell, Light, Matrix, RixsOpts, Sector, Shell, Shells,
    Space, Spin, Term, ThermalState, Transition, TransitionKind, Width, XasOpts,
};

use rusted::{
    coulomb_expr, crystal_field, diagonalize, outgoing_operators, rixs, spectroscopy_sectors,
    spin_orbit, transition_operators, uniform_grid, wigner_3j, xas,
};

use common::{Key, Kind, key, parse, usage};

/// The direction of the incident photon.
const K_IN: [f64; 3] = [0.0, 0.0, -1.0];

/// The keys of the program.
const KEYS: &[Key] = &[
    key("model", Kind::Text, Some("siam"), "siam, 1v1c or 2v1c"),
    key("beta", Kind::Float, Some("40.0"), "the inverse temperature"),
    key(
        "polarization",
        Kind::Text,
        Some("isotropic"),
        "isotropic, pi, sigma, left or right",
    ),
    key("f-ss", Kind::List, Some("3.0"), "F0 of every s shell"),
    key(
        "f-pp",
        Kind::List,
        Some("4.0,2.0"),
        "F0, F2 of every p shell",
    ),
    key(
        "f-dd",
        Kind::List,
        Some("6.0,5.0,3.5"),
        "F0, F2, F4 of every d shell",
    ),
    key(
        "f-ps",
        Kind::List,
        Some("1.5"),
        "F0 between a p and an s shell",
    ),
    key(
        "g-ps",
        Kind::List,
        Some("0.8"),
        "G1 between a p and an s shell",
    ),
    key(
        "f-pd",
        Kind::List,
        Some("4.0,2.0"),
        "F0, F2 between a p and a d shell",
    ),
    key(
        "g-pd",
        Kind::List,
        Some("2.0,1.0"),
        "G1, G2 between a p and a d shell",
    ),
    key(
        "f-ds",
        Kind::List,
        Some("1.0"),
        "F0 between a d and an s shell",
    ),
    key(
        "g-ds",
        Kind::List,
        Some("1.0"),
        "G2 between a d and an s shell",
    ),
    key(
        "eta",
        Kind::Float,
        Some("0.2"),
        "the Lorentzian half width of the absorption",
    ),
    key(
        "gamma-h",
        Kind::Float,
        Some("0.2"),
        "the half width of the core hole, the incident axis of the scattering",
    ),
    key(
        "gamma-f",
        Kind::Float,
        Some("0.1"),
        "the half width of the final state, the energy-loss axis of the scattering",
    ),
    key(
        "omega-min",
        Kind::Float,
        Some("-1.0"),
        "the first incident energy of the absorption",
    ),
    key(
        "omega-max",
        Kind::Float,
        Some("8.0"),
        "the last incident energy of the absorption",
    ),
    key(
        "n-omega",
        Kind::Int,
        Some("101"),
        "the points of the absorption",
    ),
    key(
        "omega-in",
        Kind::List,
        Some("5.4,5.6,5.8"),
        "the incident energies of the scattering",
    ),
    key(
        "loss-min",
        Kind::Float,
        Some("-1.0"),
        "the first energy loss of the scattering",
    ),
    key(
        "loss-max",
        Kind::Float,
        Some("5.0"),
        "the last energy loss of the scattering",
    ),
    key(
        "n-loss",
        Kind::Int,
        Some("121"),
        "the points of the energy loss",
    ),
    key(
        "angle",
        Kind::Float,
        Some("150.0"),
        "the scattering angle in degrees",
    ),
    key(
        "azimuth",
        Kind::Float,
        Some("0.0"),
        "the azimuth of the scattering plane in degrees",
    ),
    key(
        "elastic",
        Kind::Bool,
        Some("true"),
        "whether the elastic line of the scattering is kept",
    ),
    key(
        "cutoff",
        Kind::Float,
        Some("1e-12"),
        "the Boltzmann weight below which an initial state is left out",
    ),
];

/// The line about the program.
const ABOUT: &str = "The X-ray absorption and scattering of three presets over a full core shell (siam, 1v1c, 2v1c), by the full spectrum: the Slater integrals, the broadenings, the polarization and the grids are on the command line, the rest of each model is that of the EDRIXS fixtures of the tests.";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rusted-xas: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The Slater integrals of the shells.
struct Slater {
    /// `F0` of every `s` shell.
    f_ss: Vec<f64>,

    /// `F0`, `F2` of every `p` shell.
    f_pp: Vec<f64>,

    /// `F0`, `F2`, `F4` of every `d` shell.
    f_dd: Vec<f64>,

    /// `F0` between a `p` and an `s` shell.
    f_ps: Vec<f64>,

    /// `G1` between a `p` and an `s` shell.
    g_ps: Vec<f64>,

    /// `F0`, `F2` between a `p` and a `d` shell.
    f_pd: Vec<f64>,

    /// `G1`, `G2` between a `p` and a `d` shell.
    g_pd: Vec<f64>,

    /// `F0` between a `d` and an `s` shell.
    f_ds: Vec<f64>,

    /// `G2` between a `d` and an `s` shell.
    g_ds: Vec<f64>,
}

/// A preset: the space, the Hamiltonian, the transition and the valence
/// shells of the initial state with their electrons.
struct Preset {
    /// The space.
    space: Space,

    /// The Hamiltonian.
    h: Expr,

    /// The transition from the core shell to the valence one.
    transition: Transition,

    /// The valence shells of the initial state.
    groups: Vec<Vec<FactorId>>,

    /// The electrons of every valence shell of the initial state.
    counts: Vec<usize>,
}

/// A space of `count` spin orbitals `2 a + s`.
fn shell_space(count: usize) -> Result<Space, String> {
    Space::new(
        (0..count)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect(),
    )
    .map_err(|error| error.to_string())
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

/// The one-body Hamiltonian of the matrix `h` on the `modes`.
fn one_body(space: &Space, modes: &[FactorId], h: &Matrix) -> Result<Expr, String> {
    Expr::from_one_body(space, modes, h).map_err(|error| error.to_string())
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

/// The radial matrix element that gives the dipole transition operator of
/// EDRIXS itself from the one of RustED, for a core shell of the angular
/// momentum `lc` and a valence one of `lv`: the inverse of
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

/// The preset of the `name` with the Slater integrals `slater`.
fn preset(name: &str, slater: &Slater) -> Result<Preset, String> {
    // the message of an error of the library
    let message = |error: rusted::Error| error.to_string();
    match name {
        "siam" => {
            let space = shell_space(8)?;
            let ids: Vec<FactorId> = (0..8).map(FactorId::new).collect();
            let (valence, core) = (ids[..2].to_vec(), ids[2..].to_vec());
            let shells = Shells {
                shells: vec![
                    Shell {
                        l: 0,
                        f: slater.f_ss.clone(),
                    },
                    Shell {
                        l: 1,
                        f: slater.f_pp.clone(),
                    },
                ],
                inter: vec![InterShell {
                    a: 0,
                    b: 1,
                    f: slater.f_ps.clone(),
                    g: slater.g_ps.clone(),
                }],
            };
            let h = coulomb_expr(
                &space,
                &CoulombTensor::from_shells(&shells).map_err(message)?,
                &ids,
            )
            .map_err(message)?
                + levels(0.5, &valence)
                + levels(-16.0, &core)
                + one_body(&space, &core, &spin_orbit(1, 0.5))?;
            let transition = Transition {
                core: core.clone(),
                valence: valence.clone(),
                kind: TransitionKind::Dipole {
                    radial: radial(1, 0),
                },
            };
            Ok(Preset {
                space,
                h,
                transition,
                groups: vec![valence],
                counts: vec![1],
            })
        }
        "1v1c" => {
            let space = shell_space(16)?;
            let ids: Vec<FactorId> = (0..16).map(FactorId::new).collect();
            let (valence, core) = (ids[..10].to_vec(), ids[10..].to_vec());
            let shells = Shells {
                shells: vec![
                    Shell {
                        l: 2,
                        f: slater.f_dd.clone(),
                    },
                    Shell {
                        l: 1,
                        f: slater.f_pp.clone(),
                    },
                ],
                inter: vec![InterShell {
                    a: 0,
                    b: 1,
                    f: slater.f_pd.clone(),
                    g: slater.g_pd.clone(),
                }],
            };
            let field =
                with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).map_err(message)?);
            let h = coulomb_expr(
                &space,
                &CoulombTensor::from_shells(&shells).map_err(message)?,
                &ids,
            )
            .map_err(message)?
                + levels(-7.0, &core)
                + one_body(&space, &valence, &spin_orbit(2, 0.08))?
                + one_body(&space, &core, &spin_orbit(1, 0.6))?
                + one_body(&space, &valence, &field)?
                + zeeman(0.02, &valence);
            let transition = Transition {
                core: core.clone(),
                valence: valence.clone(),
                kind: TransitionKind::Dipole {
                    radial: radial(1, 2),
                },
            };
            Ok(Preset {
                space,
                h,
                transition,
                groups: vec![valence],
                counts: vec![8],
            })
        }
        "2v1c" => {
            let space = shell_space(18)?;
            let ids: Vec<FactorId> = (0..18).map(FactorId::new).collect();
            let (d, p, core) = (ids[..10].to_vec(), ids[10..16].to_vec(), ids[16..].to_vec());
            let shells = Shells {
                shells: vec![
                    Shell {
                        l: 2,
                        f: slater.f_dd.clone(),
                    },
                    Shell {
                        l: 1,
                        f: slater.f_pp.clone(),
                    },
                    Shell {
                        l: 0,
                        f: slater.f_ss.clone(),
                    },
                ],
                inter: vec![
                    InterShell {
                        a: 0,
                        b: 1,
                        f: slater.f_pd.clone(),
                        g: slater.g_pd.clone(),
                    },
                    InterShell {
                        a: 0,
                        b: 2,
                        f: slater.f_ds.clone(),
                        g: slater.g_ds.clone(),
                    },
                    InterShell {
                        a: 1,
                        b: 2,
                        f: slater.f_ps.clone(),
                        g: slater.g_ps.clone(),
                    },
                ],
            };
            let field =
                with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).map_err(message)?);
            let h = coulomb_expr(
                &space,
                &CoulombTensor::from_shells(&shells).map_err(message)?,
                &ids,
            )
            .map_err(message)?
                + levels(2.5, &p)
                + levels(-7.0, &core)
                + one_body(&space, &d, &spin_orbit(2, 0.08))?
                + one_body(&space, &p, &spin_orbit(1, 0.1))?
                + one_body(&space, &d, &field)?;
            let transition = Transition {
                core: core.clone(),
                valence: p.clone(),
                kind: TransitionKind::Dipole {
                    radial: radial(0, 1),
                },
            };
            Ok(Preset {
                space,
                h,
                transition,
                groups: vec![d, p],
                counts: vec![1, 0],
            })
        }
        other => Err(format!("--model is siam, 1v1c or 2v1c, got {other:?}")),
    }
}

/// The light of the polarization `name`.
fn light(name: &str) -> Result<Light, String> {
    match name {
        "isotropic" => Ok(Light::Isotropic),
        "pi" => Ok(Light::Linear {
            epsilon: [-1.0, 0.0, 0.0],
        }),
        "sigma" => Ok(Light::Linear {
            epsilon: [0.0, 1.0, 0.0],
        }),
        "left" => Ok(Light::Circular {
            handedness: 1,
            axis: K_IN,
        }),
        "right" => Ok(Light::Circular {
            handedness: -1,
            axis: K_IN,
        }),
        other => Err(format!(
            "--polarization is isotropic, pi, sigma, left or right, got {other:?}"
        )),
    }
}

/// The absorption of the `light`: the polarization channels averaged, the
/// energies of `opts`.
fn absorption(
    preset: &Preset,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &Light,
    opts: &XasOpts,
) -> Result<Vec<f64>, String> {
    let direction = if matches!(light, Light::Isotropic) {
        None
    } else {
        Some(K_IN)
    };
    let operators = transition_operators(&preset.space, &preset.transition, light, direction)
        .map_err(|error| error.to_string())?;
    let mut intensity = vec![0.0f64; opts.omega.len()];
    for d in &operators {
        let found = xas(initial, hole, d, opts).map_err(|error| error.to_string())?;
        for (sum, value) in intensity.iter_mut().zip(&found.intensity) {
            *sum += value / operators.len() as f64;
        }
    }
    Ok(intensity)
}

/// The scattering of the `light` counted in the polarization of the
/// `geometry`: the incoming channels averaged, the outgoing ones summed,
/// the rows the incident energies of `opts`.
fn scattering(
    preset: &Preset,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &Light,
    geometry: Geometry,
    opts: &RixsOpts,
) -> Result<Vec<Vec<f64>>, String> {
    // the isotropic light has no direction: its linear channels are the
    // ones averaged below
    let direction = if matches!(light, Light::Isotropic) {
        None
    } else {
        Some(K_IN)
    };
    let incoming = transition_operators(&preset.space, &preset.transition, light, direction)
        .map_err(|error| error.to_string())?;
    let outgoing = outgoing_operators(&preset.space, &preset.transition, light, geometry)
        .map_err(|error| error.to_string())?;
    let mut intensity = vec![vec![0.0f64; opts.loss.len()]; opts.omega_in.len()];
    for d_in in &incoming {
        for d_out in &outgoing {
            let found =
                rixs(initial, hole, d_in, d_out, opts).map_err(|error| error.to_string())?;
            for (sum, row) in intensity.iter_mut().zip(&found.intensity) {
                for (total, value) in sum.iter_mut().zip(row) {
                    *total += value / incoming.len() as f64;
                }
            }
        }
    }
    Ok(intensity)
}

/// The program on the command line.
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(settings) = parse(KEYS, &args)? else {
        print!("{}", usage("rusted-xas", KEYS, ABOUT));
        return Ok(());
    };
    // the message of an error of the library
    let message = |error: rusted::Error| error.to_string();
    let reals = |name: &str| -> Result<Vec<f64>, String> {
        settings
            .list(name)?
            .iter()
            .map(|text| {
                text.parse::<f64>()
                    .map_err(|_| format!("the value {text:?} of the key --{name} is not a number"))
            })
            .collect()
    };
    let slater = Slater {
        f_ss: reals("f-ss")?,
        f_pp: reals("f-pp")?,
        f_dd: reals("f-dd")?,
        f_ps: reals("f-ps")?,
        g_ps: reals("g-ps")?,
        f_pd: reals("f-pd")?,
        g_pd: reals("g-pd")?,
        f_ds: reals("f-ds")?,
        g_ds: reals("g-ds")?,
    };
    let (beta, eta, gamma_h, gamma_f, cutoff) = (
        settings.real("beta")?,
        settings.real("eta")?,
        settings.real("gamma-h")?,
        settings.real("gamma-f")?,
        settings.real("cutoff")?,
    );
    let (omega_min, omega_max, loss_min, loss_max) = (
        settings.real("omega-min")?,
        settings.real("omega-max")?,
        settings.real("loss-min")?,
        settings.real("loss-max")?,
    );
    let (n_omega, n_loss) = (settings.integer("n-omega")?, settings.integer("n-loss")?);
    let (angle, azimuth) = (settings.real("angle")?, settings.real("azimuth")?);
    let elastic = settings.flag("elastic")?;
    if beta <= 0.0 {
        return Err(format!("--beta is positive, got {beta}"));
    }
    if eta <= 0.0 || gamma_h <= 0.0 || gamma_f <= 0.0 {
        return Err(format!(
            "--eta, --gamma-h and --gamma-f are positive, got {eta}, {gamma_h} and {gamma_f}"
        ));
    }
    if cutoff < 0.0 {
        return Err(format!("--cutoff is not negative, got {cutoff}"));
    }
    if n_omega < 2 || n_loss < 2 {
        return Err(format!(
            "--n-omega and --n-loss are at least 2, got {n_omega} and {n_loss}"
        ));
    }
    let (n_omega, n_loss) = (n_omega as usize, n_loss as usize);
    if omega_max <= omega_min || loss_max <= loss_min {
        return Err(format!(
            "--omega-max is above --omega-min and --loss-max above --loss-min, got {omega_max}, {omega_min}, {loss_max} and {loss_min}"
        ));
    }
    let omega_in = reals("omega-in")?;
    if omega_in.is_empty() {
        return Err("--omega-in is not empty".to_owned());
    }
    let preset = preset(settings.text("model")?, &slater)?;
    let light = light(settings.text("polarization")?)?;
    println!(
        "# rusted-xas: model {} beta {beta} polarization {} eta {eta} gamma-h {gamma_h} gamma-f {gamma_f} angle {angle} azimuth {azimuth} elastic {elastic} cutoff {cutoff}",
        settings.text("model")?,
        settings.text("polarization")?
    );
    println!("# xas: incident energy, the absorption of the polarization, its channels averaged");
    println!(
        "# rixs_pi, rixs_sigma: incident energy, energy loss, the intensity counted in the pi or the sigma polarization"
    );
    // the initial states and the ones with a core hole
    let occupations: Vec<(&[FactorId], usize)> = preset
        .groups
        .iter()
        .map(|group| group.as_slice())
        .zip(preset.counts.iter().copied())
        .collect();
    let (first, holes) = spectroscopy_sectors(
        &preset.space,
        &preset.h,
        &preset.h,
        &preset.transition,
        &occupations,
    )
    .map_err(message)?;
    let opts = DiagOpts::default();
    let first = diagonalize(&preset.h, &preset.space, &blocks(&first), &opts).map_err(message)?;
    let hole = diagonalize(&preset.h, &preset.space, &blocks(&holes), &opts).map_err(message)?;
    let initial = ThermalState::new(first, beta).map_err(message)?;
    let krylov: usize = hole.blocks.iter().map(|block| block.evals.len()).sum();
    // the absorption
    let omega = uniform_grid(omega_min, omega_max, n_omega).map_err(message)?;
    let xas_opts = XasOpts {
        omega: omega.clone(),
        edge: 0.0,
        cutoff,
        broadening: Broadening::Lorentzian(eta),
        width: Width::Constant,
        tolerance: 1e-8,
        krylov,
    };
    let intensity = absorption(&preset, &initial, &hole, &light, &xas_opts)?;
    for (&w, value) in omega.iter().zip(&intensity) {
        println!("xas {w:.15e} {value:.15e}");
    }
    // the scattering, counted in the pi and in the sigma polarization
    let loss = uniform_grid(loss_min, loss_max, n_loss).map_err(message)?;
    let rixs_opts = RixsOpts {
        omega_in: omega_in.clone(),
        loss: loss.clone(),
        edge: 0.0,
        gamma_h,
        cutoff,
        broadening: Broadening::Lorentzian(gamma_f),
        width: Width::Constant,
        elastic,
        elastic_tolerance: 0.0,
        tolerance: 1e-8,
        krylov,
    };
    for (name, analysis) in [("rixs_pi", Analysis::Pi), ("rixs_sigma", Analysis::Sigma)] {
        let geometry = Geometry {
            incoming: K_IN,
            angle: angle * PI / 180.0,
            azimuth: azimuth * PI / 180.0,
            analysis,
        };
        let intensity = scattering(&preset, &initial, &hole, &light, geometry, &rixs_opts)?;
        for (&w, row) in omega_in.iter().zip(&intensity) {
            for (&l, value) in loss.iter().zip(row) {
                println!("{name} {w:.15e} {l:.15e} {value:.15e}");
            }
        }
    }
    Ok(())
}

/// The Fock blocks of the `sectors`.
fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
    sectors.iter().cloned().map(BlockBasis::Fock).collect()
}
