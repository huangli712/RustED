//
// Project : RustED (风荷)
// File    : src/cli/xas_presets.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the three X-ray presets of the command line: their Slater
//           integrals, crystal fields, spaces, light and spectra
//

use fir::complex::Complex;
use rusted::atomic::{CoulombTensor, CrystalField, InterShell, SlaterShell, SlaterShells};
use rusted::basis::{Factor, FactorId, Space, Spin};
use rusted::dense::Matrix;
use rusted::diagonalization::{Diagonalized, ThermalState};
use rusted::ops::{Elem, Expr, Term};
use rusted::spectroscopy::{
    IncidentLight, RixsOpts, ScatteringGeometry, Transition, TransitionKind, XasOpts,
};

use rusted::atomic::{clebsch_gordan, coulomb_expr, crystal_field, spin_orbit};
use rusted::spectroscopy::{incoming_operators, outgoing_operators, rixs, xas};

/// The direction of the incident photon.
pub(super) const K_IN: [f64; 3] = [0.0, 0.0, -1.0];

/// The Slater integrals of the shells.
pub(super) struct Slater {
    /// `F0` of every `s` shell.
    pub(super) f_ss: Vec<f64>,

    /// `F0`, `F2` of every `p` shell.
    pub(super) f_pp: Vec<f64>,

    /// `F0`, `F2`, `F4` of every `d` shell.
    pub(super) f_dd: Vec<f64>,

    /// `F0` between a `p` and an `s` shell.
    pub(super) f_ps: Vec<f64>,

    /// `G1` between a `p` and an `s` shell.
    pub(super) g_ps: Vec<f64>,

    /// `F0`, `F2` between a `p` and a `d` shell.
    pub(super) f_pd: Vec<f64>,

    /// `G1`, `G3` between a `p` and a `d` shell.
    pub(super) g_pd: Vec<f64>,

    /// `F0` between a `d` and an `s` shell.
    pub(super) f_ds: Vec<f64>,

    /// `G2` between a `d` and an `s` shell.
    pub(super) g_ds: Vec<f64>,
}

/// A preset: the space, the Hamiltonian, the transition and the valence
/// shells of the initial state with their electrons.
pub(super) struct Preset {
    /// The space.
    pub(super) space: Space,

    /// The Hamiltonian.
    pub(super) h: Expr,

    /// The transition from the core shell to the valence one.
    pub(super) transition: Transition,

    /// The valence shells of the initial state.
    pub(super) groups: Vec<Vec<FactorId>>,

    /// The electrons of every valence shell of the initial state.
    pub(super) counts: Vec<usize>,
}

/// A space of `count` spin orbitals on one site, the orbital `a` at
/// the identifier `a`: the spin of a mode is read from its position,
/// `2 a + s`, by the operators built here, not from the factor, the
/// sectors of the presets being those of the particle number alone.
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
/// `sqrt((2 lc + 1) / (2 lv + 1)) C(lc 0 1 0 | lv 0)`.
///
/// # Errors
/// Never: the coefficient is one no selection rule forbids.
fn radial(lc: usize, lv: usize) -> Result<f64, String> {
    let clebsch = clebsch_gordan(2 * lc as i64, 0, 2, 0, 2 * lv as i64, 0)
        .map_err(|error| error.to_string())?;
    Ok(1.0 / ((2.0 * lc as f64 + 1.0) / (2.0 * lv as f64 + 1.0)).sqrt() / clebsch)
}

/// The preset of the `name` with the Slater integrals `slater`.
pub(super) fn preset(name: &str, slater: &Slater) -> Result<Preset, String> {
    // the message of an error of the library
    let message = |error: rusted::error::Error| error.to_string();
    match name {
        "siam" => {
            let space = shell_space(8)?;
            let ids: Vec<FactorId> = (0..8).map(FactorId::new).collect();
            let (valence, core) = (ids[..2].to_vec(), ids[2..].to_vec());
            let shells = SlaterShells {
                shells: vec![
                    SlaterShell {
                        l: 0,
                        f: slater.f_ss.clone(),
                    },
                    SlaterShell {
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
                    radial: radial(1, 0)?,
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
            let shells = SlaterShells {
                shells: vec![
                    SlaterShell {
                        l: 2,
                        f: slater.f_dd.clone(),
                    },
                    SlaterShell {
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
                    radial: radial(1, 2)?,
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
            let shells = SlaterShells {
                shells: vec![
                    SlaterShell {
                        l: 2,
                        f: slater.f_dd.clone(),
                    },
                    SlaterShell {
                        l: 1,
                        f: slater.f_pp.clone(),
                    },
                    SlaterShell {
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
                    radial: radial(0, 1)?,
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
pub(super) fn light(name: &str) -> Result<IncidentLight, String> {
    match name {
        "isotropic" => Ok(IncidentLight::Isotropic),
        "pi" => Ok(IncidentLight::Linear {
            epsilon: [-1.0, 0.0, 0.0],
        }),
        "sigma" => Ok(IncidentLight::Linear {
            epsilon: [0.0, 1.0, 0.0],
        }),
        "left" => Ok(IncidentLight::Circular {
            handedness: 1,
            axis: K_IN,
        }),
        "right" => Ok(IncidentLight::Circular {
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
pub(super) fn absorption(
    preset: &Preset,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &IncidentLight,
    opts: &XasOpts,
) -> Result<Vec<f64>, String> {
    let direction = if matches!(light, IncidentLight::Isotropic) {
        None
    } else {
        Some(K_IN)
    };
    let operators = incoming_operators(&preset.space, &preset.transition, light, direction)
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
pub(super) fn scattering(
    preset: &Preset,
    initial: &ThermalState,
    hole: &Diagonalized,
    light: &IncidentLight,
    geometry: ScatteringGeometry,
    opts: &RixsOpts,
) -> Result<Vec<Vec<f64>>, String> {
    // the isotropic light has no direction: its linear channels are the
    // ones averaged below
    let direction = if matches!(light, IncidentLight::Isotropic) {
        None
    } else {
        Some(K_IN)
    };
    let incoming = incoming_operators(&preset.space, &preset.transition, light, direction)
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
