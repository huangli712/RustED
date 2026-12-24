//
// Project : RustED (风荷)
// File    : src/spectroscopy/transition.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the X-ray transitions and their operators
//

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space};
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};

use crate::atomic::angular_momentum;
use crate::atomic::gaunt;
use crate::atomic::real_order;

use crate::spectroscopy::light::{IncidentLight, PolarizationAnalyzer, ScatteringGeometry};

use crate::spectroscopy::light::TOLERANCE;

use crate::spectroscopy::light::{cross, dot, transverse, unit};

/// The magnetic numbers of the real `p` harmonics `(x, y, z)`.
const CARTESIAN: [isize; 3] = [-1, 1, 0];

/// An X-ray transition between a core shell and valence orbitals: the
/// absorbed photon takes an electron from a core orbital to a valence
/// one. The core shell is a complete shell of `4 l + 2` spin orbitals
/// `2 a + s`, the orbital `a` in the order of `EDRIXS` and the spin `s`
/// (0 up, 1 down), its angular momentum `l` following from the number of
/// the modes; the valence shell is a complete one in the same order or a
/// part of one, `valence_shell` telling which real harmonic every
/// valence orbital carries.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// The core orbitals, among them the hole is left.
    pub core: Vec<FactorId>,

    /// The valence orbitals the electron reaches.
    pub valence: Vec<FactorId>,

    /// The multipole of the transition.
    pub kind: TransitionKind,

    /// The shell the valence orbitals belong to.
    pub valence_shell: ValenceShell,
}

/// The shell the valence orbitals of a transition belong to.
#[derive(Clone, Debug, PartialEq)]
pub enum ValenceShell {
    /// A complete shell of `4 l + 2` spin orbitals `2 a + s`, the
    /// orbital `a` in the order of `EDRIXS`.
    Complete,

    /// A part of the shell of the angular momentum `l`: the valence
    /// orbital `i` is `valence[2 i + s]` of the spin `s` and carries the
    /// real harmonic of the index `harmonics[i]` among the `2 l + 1` the
    /// shell has in the order of `EDRIXS`, the `t_2g` orbitals
    /// `[1, 2, 3]` and the `e_g` ones `[0, 4]` of a `d` shell for
    /// instance.
    Part {
        /// The angular momentum of the shell, at most `4`.
        l: usize,

        /// The index of the real harmonic of every valence orbital.
        harmonics: Vec<usize>,
    },
}

/// The multipole of a transition and its radial matrix element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TransitionKind {
    /// An electric dipole transition.
    Dipole {
        /// The radial matrix element.
        radial: f64,
    },

    /// An electric quadrupole transition.
    Quadrupole {
        /// The radial matrix element.
        radial: f64,
    },

    /// A magnetic dipole transition, `(L + 2 S) . (k x epsilon)` with
    /// `k` the direction of the photon and `epsilon` its polarization:
    /// the core and the valence shell are of one angular momentum.
    MagneticDipole {
        /// The radial matrix element of the orbital part `L`.
        radial_l: f64,

        /// The radial matrix element of the spin part `2 S`.
        radial_s: f64,
    },

    /// An electric octupole transition, the rank three part of the third
    /// order of the long-wavelength expansion.
    Octupole {
        /// The radial matrix element.
        radial: f64,
    },
}

/// The angular momenta of the core shell and of the valence shell of the
/// `transition`, and the real harmonic of every valence orbital: its
/// index among those of the valence shell in the order of `EDRIXS`.
fn shells(space: &Space, transition: &Transition) -> Result<(usize, usize, Vec<usize>), Error> {
    let n = space.n_factors();
    for (name, modes) in [
        ("core", transition.core.as_slice()),
        ("valence", transition.valence.as_slice()),
    ] {
        for id in modes {
            if id.index() >= n || !matches!(space.factor(*id), Factor::Fermion { .. }) {
                return Err(Error::InvalidInput(format!(
                    "transition: the {name} mode {} is not a fermion of the space",
                    id.index()
                )));
            }
        }
    }
    let complete = |name: &str, modes: &[FactorId]| -> Result<usize, Error> {
        let count = modes.len();
        if !(2..=18).contains(&count) || count % 4 != 2 {
            return Err(Error::InvalidInput(format!(
                "transition: the {name} shell is `4 l + 2` spin orbitals of `l` at most 4, got {count} modes"
            )));
        }
        Ok((count - 2) / 4)
    };
    let lc = complete("core", &transition.core)?;
    let (lv, harmonics) = match &transition.valence_shell {
        ValenceShell::Complete => {
            let lv = complete("valence", &transition.valence)?;
            (lv, (0..2 * lv + 1).collect())
        }
        ValenceShell::Part { l, harmonics } => {
            let refuse = |what: String| Error::InvalidInput(format!("transition: {what}"));
            if *l > 4 {
                return Err(refuse(format!(
                    "a part of a shell is of an angular momentum at most 4, got {l}"
                )));
            }
            if transition.valence.len() != 2 * harmonics.len() {
                return Err(refuse(format!(
                    "a part of a shell has two spin orbitals, up and down, per real harmonic: {} valence orbitals for {} harmonics",
                    transition.valence.len(),
                    harmonics.len()
                )));
            }
            let mut seen = vec![false; 2 * l + 1];
            for &h in harmonics {
                if h > 2 * l {
                    return Err(refuse(format!(
                        "the real harmonic {h} of a part of a shell lies outside its {} ones",
                        2 * l + 1
                    )));
                }
                if seen[h] {
                    return Err(refuse(format!(
                        "the real harmonic {h} of a part of a shell is given twice"
                    )));
                }
                seen[h] = true;
            }
            (*l, harmonics.clone())
        }
    };
    if transition
        .valence
        .iter()
        .any(|id| transition.core.contains(id))
    {
        return Err(Error::InvalidInput(
            "transition: a core orbital is among the valence orbitals".to_owned(),
        ));
    }
    if matches!(transition.kind, TransitionKind::MagneticDipole { .. }) && lc != lv {
        return Err(Error::InvalidInput(format!(
            "transition: a magnetic dipole transition is within shells of one angular momentum, \
             core {lc} and valence {lv}"
        )));
    }
    Ok((lc, lv, harmonics))
}

/// The cross product `k x epsilon` of a real and a complex vector.
fn crossed(k: [f64; 3], epsilon: [Complex; 3]) -> [Complex; 3] {
    std::array::from_fn(|i| {
        epsilon[(i + 2) % 3].scale(k[(i + 1) % 3]) - epsilon[(i + 1) % 3].scale(k[(i + 2) % 3])
    })
}

/// The real vector as a complex one.
fn complex(v: [f64; 3]) -> [Complex; 3] {
    v.map(Complex::from)
}

/// The matrix `<v| T |c>` over the spin orbitals of the valence shell
/// (the rows) and of the core shell (the columns), without the radial
/// matrix element: `T` is `epsilon . r^` for a dipole transition,
/// `(epsilon . r^)(k . r^)` for a quadrupole one and the rank three part
/// of `(epsilon . r^)(k . r^)^2` for an octupole one, the photon
/// traveling along `k`.
fn angular(
    transition: &Transition,
    lc: usize,
    lv: usize,
    harmonics: &[usize],
    epsilon: [Complex; 3],
    k: [f64; 3],
) -> Vec<Vec<Complex>> {
    let orbital = |mv: isize, mc: isize| -> Complex {
        match transition.kind {
            TransitionKind::Dipole { .. } => CARTESIAN
                .iter()
                .zip(epsilon)
                .map(|(&mi, e)| e.scale((4.0 * PI / 3.0).sqrt() * gaunt(lv, mv, 1, mi, lc, mc)))
                .sum(),
            TransitionKind::Quadrupole { .. } => {
                // the real quadrupole harmonics: the component
                // `sum_ij epsilon_i k_j G(2 M, 1 i, 1 j)` of the
                // symmetrized `epsilon (x) k` tensor times `<v| Y_2M |c>`
                real_order(2)
                    .iter()
                    .map(|&m2| {
                        let tensor: Complex = (0..3)
                            .flat_map(|i| (0..3).map(move |j| (i, j)))
                            .map(|(i, j)| {
                                epsilon[i]
                                    .scale(k[j] * gaunt(2, m2, 1, CARTESIAN[i], 1, CARTESIAN[j]))
                            })
                            .sum();
                        // `r_i = sqrt(4 pi / 3) Y_{1 i}` on the unit sphere
                        tensor
                            .scale(4.0 * PI / 3.0)
                            .scale(gaunt(lv, mv, 2, m2, lc, mc))
                    })
                    .sum()
            }
            TransitionKind::Octupole { .. } => octupole(epsilon, k, lv, mv, lc, mc),
            // the magnetic dipole acts within a shell, by `magnetic`
            TransitionKind::MagneticDipole { .. } => {
                unreachable!("the magnetic dipole is built by `magnetic`")
            }
        }
    };
    let (core, shell) = (real_order(lc), real_order(lv));
    // the real harmonic of every valence orbital by its index in the shell
    let valence: Vec<isize> = harmonics.iter().map(|&h| shell[h]).collect();
    // the spin orbital `2 i + s` of the valence list carries the spin `s`
    (0..2 * valence.len())
        .map(|v| {
            (0..2 * core.len())
                .map(|c| {
                    if v % 2 == c % 2 {
                        orbital(valence[v / 2], core[c / 2])
                    } else {
                        Complex::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// `<v| (epsilon . r^)(k . r^)^2 |c>` in its rank three part, without
/// `radial`: the two factors `k . r^` go to the rank two, the component
/// `sum_jk k_j k_k gaunt(2, m, 1, j, 1, k)` of the symmetrized `k (x) k`
/// tensor, then with `epsilon . r^` to the rank three; the sums over the
/// Cartesian components follow `CARTESIAN`, and `r^ = sqrt(4 pi / 3) Y_1`
/// three times gives the factor. The selection rules are those of the
/// last Gaunt coefficient, `|l_v - l_c| <= 3 <= l_v + l_c` and `l_v + l_c
/// + 3` even.
fn octupole(
    epsilon: [Complex; 3],
    k: [f64; 3],
    lv: usize,
    mv: isize,
    lc: usize,
    mc: isize,
) -> Complex {
    let mut total = Complex::ZERO;
    for &m3 in real_order(3).iter() {
        let mut rank = Complex::ZERO;
        for &m in real_order(2).iter() {
            // the component `m` of the rank two of `k (x) k`
            let tensor: f64 = (0..3)
                .flat_map(|j| (0..3).map(move |n| (j, n)))
                .map(|(j, n)| k[j] * k[n] * gaunt(2, m, 1, CARTESIAN[j], 1, CARTESIAN[n]))
                .sum();
            let vector: Complex = (0..3)
                .map(|i| epsilon[i].scale(tensor * gaunt(3, m3, 2, m, 1, CARTESIAN[i])))
                .sum();
            rank += vector;
        }
        total += rank.scale(gaunt(lv, mv, 3, m3, lc, mc));
    }
    total.scale((4.0 * PI / 3.0).powf(1.5))
}

/// The matrix `<v| (L + 2 S) . n |c>` over the spin orbitals of the
/// valence shell (the rows) and of the core shell (the columns), the two
/// shells of the angular momentum `l` and `n = k x epsilon`: `L` acts on
/// the orbital, `L_x = (L_+ + L_-) / 2` and `L_y = (L_+ - L_-) / 2 i` in
/// the basis of the real harmonics, `2 S` on the spin by the Pauli
/// matrices, the radial elements `radial_l` of `L` and `radial_s` of
/// `2 S`.
fn magnetic(l: usize, n: [Complex; 3], radial_l: f64, radial_s: f64) -> Vec<Vec<Complex>> {
    let (lz, ladd, lminus) = angular_momentum(l);
    let two_i = Complex::new(0.0, 2.0);
    let mut rows = Vec::new();
    for a in 0..lz.nrows() {
        for s in 0..2 {
            let mut row = Vec::new();
            for b in 0..lz.nrows() {
                for t in 0..2 {
                    let orbital = n[0].scale(0.5) * (ladd.get(a, b) + lminus.get(a, b))
                        + (n[1] / two_i) * (ladd.get(a, b) - lminus.get(a, b))
                        + n[2] * lz.get(a, b);
                    // `2 S . n` between the spins `s` and `t`, up and down:
                    // `n_z (1 - 2 s)` on the diagonal, off it
                    // `n_x + i (2 s - 1) n_y`, the Pauli matrices
                    let spin = if s == t {
                        n[2].scale(1.0 - 2.0 * f64::from(s))
                    } else {
                        n[0] + Complex::I.scale(f64::from(2 * s - 1)) * n[1]
                    };
                    // `L` keeps the spin, `S` the orbital
                    let value = if s == t {
                        orbital.scale(radial_l)
                    } else {
                        Complex::ZERO
                    };
                    let value = value
                        + if a == b {
                            spin.scale(radial_s)
                        } else {
                            Complex::ZERO
                        };
                    row.push(value);
                }
            }
            rows.push(row);
        }
    }
    rows
}

/// The absorption operator of the polarization `epsilon`, the photon
/// traveling along `k`:
/// `sum_{vc} radial <v| T |c> c_v^dag c_c`.
fn absorption(
    transition: &Transition,
    lc: usize,
    lv: usize,
    harmonics: &[usize],
    epsilon: [Complex; 3],
    k: [f64; 3],
) -> Expr {
    let (radial, matrix) = match transition.kind {
        TransitionKind::Dipole { radial }
        | TransitionKind::Quadrupole { radial }
        | TransitionKind::Octupole { radial } => {
            (radial, angular(transition, lc, lv, harmonics, epsilon, k))
        }
        // the radial elements of the magnetic dipole are within its matrix
        TransitionKind::MagneticDipole { radial_l, radial_s } => {
            (1.0, magnetic(lc, crossed(k, epsilon), radial_l, radial_s))
        }
    };
    let mut terms = Vec::new();
    for (v, valence) in transition.valence.iter().enumerate() {
        // the magnetic dipole is built over the whole shell: the row of a
        // valence orbital is the one of its real harmonic
        let row = if matches!(transition.kind, TransitionKind::MagneticDipole { .. }) {
            2 * harmonics[v / 2] + v % 2
        } else {
            v
        };
        for (c, core) in transition.core.iter().enumerate() {
            let value = matrix[row][c].scale(radial);
            if value != Complex::ZERO {
                terms.push(Term::new(
                    value,
                    vec![Elem::Create(*valence), Elem::Annihilate(*core)],
                ));
            }
        }
    }
    Expr::from_terms(terms)
}

/// The polarizations of the `light` and the direction it travels along;
/// `direction` is the one given to `incoming_operators`. A dipole
/// transition traveling nowhere takes `[0, 0, 1]`; a transition beyond
/// the dipole, named by `higher`, needs its direction and takes no
/// isotropic light.
fn channels(
    light: &IncidentLight,
    direction: Option<[f64; 3]>,
    higher: Option<&str>,
) -> Result<(Vec<[Complex; 3]>, [f64; 3]), Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("incoming_operators: {what}"));
    if direction.is_some_and(|k| !unit(k)) {
        return Err(refuse("the direction is not a unit vector"));
    }
    Ok(match light {
        IncidentLight::Linear { epsilon } => {
            if !unit(*epsilon) {
                return Err(refuse("the polarization is not a unit vector"));
            }
            if direction.is_some_and(|k| dot(*epsilon, k).abs() > TOLERANCE) {
                return Err(refuse(
                    "the polarization is not transverse to the direction",
                ));
            }
            if let (Some(what), None) = (higher, direction) {
                return Err(refuse(&format!("{what} needs the direction")));
            }
            (
                vec![complex(*epsilon)],
                direction.unwrap_or([0.0, 0.0, 1.0]),
            )
        }
        IncidentLight::Circular { handedness, axis } => {
            if handedness.abs() != 1 {
                return Err(refuse("the handedness is `+1` or `-1`"));
            }
            if !unit(*axis) {
                return Err(refuse("the axis is not a unit vector"));
            }
            if direction.is_some_and(|k| dot(*axis, k) < 1.0 - TOLERANCE) {
                return Err(refuse("the direction is not the axis"));
            }
            let (first, second) = transverse(*axis);
            let h = f64::from(*handedness);
            (
                vec![std::array::from_fn(|i| {
                    Complex::new(first[i], h * second[i]).scale(FRAC_1_SQRT_2)
                })],
                *axis,
            )
        }
        IncidentLight::Isotropic => {
            if higher.is_some() {
                return Err(refuse(
                    "isotropic light is defined for a dipole transition alone",
                ));
            }
            if direction.is_some() {
                return Err(refuse("isotropic light has no direction"));
            }
            (
                vec![
                    complex([1.0, 0.0, 0.0]),
                    complex([0.0, 1.0, 0.0]),
                    complex([0.0, 0.0, 1.0]),
                ],
                [0.0, 0.0, 1.0],
            )
        }
        IncidentLight::Unpolarized => {
            let Some(k) = direction else {
                return Err(refuse("unpolarized light needs the direction"));
            };
            let (first, second) = transverse(k);
            (vec![complex(first), complex(second)], k)
        }
    })
}

/// The absorption operators of the `transition` under the `light`, one
/// per orthogonal polarization channel: the spectra are averaged over
/// the channels, the operators are not. A dipole transition needs the
/// polarization alone; a quadrupole, an octupole or a magnetic dipole
/// one also the `direction` of the photon; isotropic light is `x`, `y`,
/// `z` and unpolarized light the two polarizations transverse to
/// `direction`.
///
/// The matrix elements are those of the normalized spherical tensors:
/// `<l_v m_v| C^k_q |l_c m_c>` with `C^k_q = sqrt(4 pi / (2 k + 1))
/// Y_{kq}`, a linear polarization `epsilon` giving `epsilon . r^` and a
/// quadrupole one `(epsilon . r^)(k . r^)`, the contraction of the five
/// spherical components of the symmetrized `epsilon (x) k` tensor with
/// the `C^2_q`, evaluated through the Gaunt coefficients of the real
/// harmonics. An octupole transition takes the rank three part of
/// `(epsilon . r^)(k . r^)^2`, and a magnetic dipole one, within a
/// shell, the operator `(L + 2 S) . (k x epsilon)`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a core shell that is not a
/// complete shell of fermions of `space`, a valence shell that is
/// neither a complete shell nor a part of one as `ValenceShell::Part`
/// tells it, a polarization, an axis
/// or a direction that is not a unit vector, a polarization that is not
/// transverse to the direction, a transition beyond the dipole without
/// its direction or under isotropic light, a magnetic dipole transition
/// between shells of different angular momenta, unpolarized light
/// without its direction, and a handedness that is not `+1` or `-1`.
pub fn incoming_operators(
    space: &Space,
    transition: &Transition,
    light: &IncidentLight,
    direction: Option<[f64; 3]>,
) -> Result<Vec<Expr>, Error> {
    let (lc, lv, harmonics) = shells(space, transition)?;
    let higher = match transition.kind {
        TransitionKind::Dipole { .. } => None,
        TransitionKind::Quadrupole { .. } => Some("a quadrupole transition"),
        TransitionKind::MagneticDipole { .. } => Some("a magnetic dipole transition"),
        TransitionKind::Octupole { .. } => Some("an octupole transition"),
    };
    let (polarizations, k) = channels(light, direction, higher)?;
    Ok(polarizations
        .iter()
        .map(|epsilon| absorption(transition, lc, lv, &harmonics, *epsilon, k))
        .collect())
}

/// The direction of the outgoing photon and its polarization channels,
/// transverse to it: `sigma` perpendicular to the scattering plane and
/// `pi` in it, or the circular one `(sigma + i h pi) / sqrt(2)` of the
/// right-handed frame `(sigma, pi, direction)`, the rule of the
/// circular incident light with the outgoing direction as the axis.
pub(super) fn outgoing(
    light: &IncidentLight,
    geometry: &ScatteringGeometry,
) -> Result<([f64; 3], Vec<[Complex; 3]>), Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("outgoing_operators: {what}"));
    let incoming = geometry.incoming;
    if !unit(incoming) {
        return Err(refuse("the incident direction is not a unit vector"));
    }
    if !geometry.angle.is_finite() || !(0.0..=PI).contains(&geometry.angle) {
        return Err(refuse("the scattering angle lies between 0 and pi"));
    }
    if !geometry.azimuth.is_finite() {
        return Err(refuse("the azimuth is not finite"));
    }
    // the reference vector of the scattering plane
    let first = match light {
        IncidentLight::Linear { epsilon } => {
            if !unit(*epsilon) {
                return Err(refuse("the incident polarization is not a unit vector"));
            }
            if dot(*epsilon, incoming).abs() > TOLERANCE {
                return Err(refuse(
                    "the incident polarization is not transverse to the incident direction",
                ));
            }
            *epsilon
        }
        IncidentLight::Circular { axis, .. } => {
            if !unit(*axis) || dot(*axis, incoming).abs() < 1.0 - TOLERANCE {
                return Err(refuse(
                    "the circular light does not travel along the incident direction",
                ));
            }
            transverse(*axis).0
        }
        _ => transverse(incoming).0,
    };
    let mut reference = first;
    let second = cross(incoming, reference);
    // the azimuth turns the plane around the incident direction
    let (sin, cos) = geometry.azimuth.sin_cos();
    for i in 0..3 {
        reference[i] = cos * first[i] + sin * second[i];
    }
    let sigma = cross(incoming, reference);
    let (sin, cos) = geometry.angle.sin_cos();
    let direction = std::array::from_fn(|i| cos * incoming[i] + sin * reference[i]);
    let pi = cross(direction, sigma);
    let polarizations = match geometry.analysis {
        PolarizationAnalyzer::Sigma => vec![complex(sigma)],
        PolarizationAnalyzer::Pi => vec![complex(pi)],
        PolarizationAnalyzer::Unanalyzed => vec![complex(sigma), complex(pi)],
        PolarizationAnalyzer::Circular { handedness } => {
            if !matches!(handedness, 1 | -1) {
                return Err(refuse("the handedness is `+1` or `-1`"));
            }
            // `(sigma + i h pi) / sqrt(2)`, the frame being right-handed
            vec![std::array::from_fn(|i| {
                Complex::new(sigma[i], f64::from(handedness) * pi[i]).scale(FRAC_1_SQRT_2)
            })]
        }
    };
    Ok((direction, polarizations))
}

/// The emission operators `D_out^dag` of the `transition` for the
/// outgoing photon of the `geometry`, one per polarization channel
/// counted: the outgoing direction and the `sigma` and `pi` polarizations
/// follow from the incident direction, the scattering angle and, for
/// linearly polarized incident light, its polarization, and a circular
/// analysis counts `(sigma + i h pi) / sqrt(2)` in the frame
/// `(sigma, pi, outgoing direction)`, the rule of `IncidentLight::Circular`.
/// An emission
/// operator is the Hermitian conjugate of the absorption operator of
/// the outgoing polarization, `D_out^dag = sum_{vc} radial <v| T |c>^*
/// c_c^dag c_v`: the amplitude of the outgoing photon enters conjugated,
/// for a transition beyond the dipole with the outgoing direction in
/// place of the incident one.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of
/// `incoming_operators` about the shells, among them a magnetic dipole
/// transition between shells of different angular momenta, for an
/// incident direction, a polarization or a scattering angle out of place,
/// and for a handedness of a circular analysis that is not `+1` or `-1`.
pub fn outgoing_operators(
    space: &Space,
    transition: &Transition,
    incoming: &IncidentLight,
    geometry: ScatteringGeometry,
) -> Result<Vec<Expr>, Error> {
    let (lc, lv, harmonics) = shells(space, transition)?;
    let (direction, polarizations) = outgoing(incoming, &geometry)?;
    Ok(polarizations
        .iter()
        .map(|epsilon| absorption(transition, lc, lv, &harmonics, *epsilon, direction).dagger())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_PI_4;

    use crate::atomic::CrystalField;
    use crate::basis::{Sector, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::lineshape::{Broadening, LineWidth};
    use crate::spectroscopy::{RixsOpts, SpectralCurve, XasOpts};
    use crate::thermal::ThermalState;

    use crate::atomic::{crystal_field, spin_orbit};
    use crate::dense::with_spin;
    use crate::diagonalization::diagonalize;
    use crate::spectroscopy::common::collect;
    use crate::spectroscopy::{rixs, spectroscopy_sectors, xas};
    use crate::testing::{adjoint, ion, product};

    /// The nodes and the weights of the Gauss-Legendre rule of eight
    /// points on `[-1, 1]`.
    const GAUSS: [(f64, f64); 4] = [
        (0.1834346424956498, 0.362683783378362),
        (0.525532409916329, 0.31370664587788727),
        (0.7966664774136267, 0.22238103445337448),
        (0.9602898564975363, 0.10122853629037626),
    ];

    /// A space holding a valence shell of the angular momentum `lv`
    /// and a core shell of `lc`, and the transition between them.
    fn model(lv: usize, lc: usize, kind: TransitionKind) -> (Space, Transition) {
        let valence: Vec<FactorId> = (0..4 * lv + 2).map(FactorId::new).collect();
        let core: Vec<FactorId> = (4 * lv + 2..4 * lv + 4 * lc + 4)
            .map(FactorId::new)
            .collect();
        let factors = (0..4 * lv + 4 * lc + 4)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let transition = Transition {
            core,
            valence,
            kind,
            valence_shell: ValenceShell::Complete,
        };
        (space, transition)
    }

    /// The matrix `<valence| D |core>` of the operator `d` between the
    /// one-electron states of the shells, the rows and the columns in
    /// the order of the modes of the transition.
    fn matrix(space: &Space, transition: &Transition, d: &Expr) -> Vec<Vec<Complex>> {
        let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
        let rows = Sector::from_occupations(space, &[(valence, 1), (core, 0)]).expect("rows");
        let columns = Sector::from_occupations(space, &[(valence, 0), (core, 1)]).expect("cols");
        let m = d.assemble(space, &columns, &rows, 0.0).expect("assemble");
        (0..m.nrows())
            .map(|i| (0..m.ncols()).map(|j| m.get(i, j)).collect())
            .collect()
    }

    /// The largest distance between the two matrices.
    fn distance(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> f64 {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| x.iter().zip(y))
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// A polynomial on the unit sphere.
    type Polynomial = Box<dyn Fn(f64, f64, f64) -> f64>;

    /// The integral of `f` over the unit sphere: eight Gauss-Legendre
    /// points in the cosine of the polar angle and sixteen trapezoidal
    /// ones in the azimuth, exact for the polynomials of the tests.
    fn integral(f: &dyn Fn(f64, f64, f64) -> f64) -> f64 {
        let mut total = 0.0;
        for &(node, weight) in &GAUSS {
            for sign in [1.0, -1.0] {
                let c = sign * node;
                let s = (1.0 - c * c).sqrt();
                for k in 0..16 {
                    let phi = 2.0 * PI * k as f64 / 16.0;
                    total += weight * (2.0 * PI / 16.0) * f(s * phi.cos(), s * phi.sin(), c);
                }
            }
        }
        total
    }

    /// The Cartesian form of the real harmonic of the orbital `a` of
    /// the shell `l` on the unit sphere, for `l` at most 2, and its
    /// norm.
    fn harmonic(l: usize, a: usize) -> (Polynomial, f64) {
        let poly: Polynomial = match (l, real_order(l)[a]) {
            (0, 0) => Box::new(|_, _, _| 1.0),
            (1, -1) => Box::new(|x, _, _| x),
            (1, 1) => Box::new(|_, y, _| y),
            (1, 0) => Box::new(|_, _, z| z),
            (2, 0) => Box::new(|_, _, z| 3.0 * z * z - 1.0),
            (2, -1) => Box::new(|x, _, z| x * z),
            (2, 1) => Box::new(|_, y, z| y * z),
            (2, -2) => Box::new(|x, y, _| x * x - y * y),
            (2, 2) => Box::new(|x, y, _| x * y),
            _ => unreachable!("a harmonic of the tests"),
        };
        let norm = integral(&|x, y, z| poly(x, y, z).powi(2)).sqrt();
        (poly, norm)
    }

    /// `<v| T |c>` by the Cartesian forms and the integral over the
    /// sphere, for shells of `l` at most 2: `T` is the dipole
    /// `epsilon . r` or the quadrupole `(epsilon . r)(k . r)`, without
    /// the radial element.
    fn reference(
        transition: &Transition,
        lc: usize,
        lv: usize,
        epsilon: [Complex; 3],
        k: [f64; 3],
    ) -> Vec<Vec<Complex>> {
        let value = |a: usize, b: usize| -> Complex {
            let (pv, nv) = harmonic(lv, a);
            let (pc, nc) = harmonic(lc, b);
            let dipole = |x: f64, y: f64, z: f64| -> Complex {
                epsilon[0] * x + epsilon[1] * y + epsilon[2] * z
            };
            let integrand = |x: f64, y: f64, z: f64| -> f64 { pv(x, y, z) * pc(x, y, z) };
            match transition.kind {
                TransitionKind::Dipole { .. } => Complex::new(
                    integral(&|x, y, z| dipole(x, y, z).re * integrand(x, y, z)),
                    integral(&|x, y, z| dipole(x, y, z).im * integrand(x, y, z)),
                ),
                TransitionKind::Quadrupole { .. } => {
                    let quadrupole = |x: f64, y: f64, z: f64| -> Complex {
                        dipole(x, y, z) * (k[0] * x + k[1] * y + k[2] * z)
                    };
                    Complex::new(
                        integral(&|x, y, z| quadrupole(x, y, z).re * integrand(x, y, z)),
                        integral(&|x, y, z| quadrupole(x, y, z).im * integrand(x, y, z)),
                    )
                }
                TransitionKind::Octupole { .. } | TransitionKind::MagneticDipole { .. } => {
                    unreachable!("the multipoles beyond the Cartesian forms of the tests")
                }
            }
            .scale(1.0 / (nv * nc))
        };
        (0..2 * (2 * lv + 1))
            .map(|v| {
                (0..2 * (2 * lc + 1))
                    .map(|c| {
                        if v % 2 == c % 2 {
                            value(v / 2, c / 2)
                        } else {
                            Complex::ZERO
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// The operators of the `light` as matrices.
    fn operators(
        space: &Space,
        transition: &Transition,
        light: &IncidentLight,
        direction: Option<[f64; 3]>,
    ) -> Vec<Vec<Vec<Complex>>> {
        incoming_operators(space, transition, light, direction)
            .expect("operators")
            .iter()
            .map(|d| matrix(space, transition, d))
            .collect()
    }

    /// The dipole elements are those of the Cartesian forms for `s` to
    /// `p` and `p` to `d`, the quadrupole ones for `s` to `d` and
    /// `p` to `f` being covered by the selection rules below: real,
    /// linear and circular polarizations alike.
    #[test]
    fn the_elements_are_those_of_the_cartesian_forms() {
        for (lv, lc, kind) in [
            (1, 0, TransitionKind::Dipole { radial: 1.0 }),
            (2, 1, TransitionKind::Dipole { radial: 1.0 }),
            (2, 0, TransitionKind::Quadrupole { radial: 1.0 }),
        ] {
            let (space, transition) = model(lv, lc, kind);
            let quadrupole = matches!(kind, TransitionKind::Quadrupole { .. });
            let lights = [
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                IncidentLight::Linear {
                    epsilon: [FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0],
                },
                IncidentLight::Circular {
                    handedness: 1,
                    axis: [0.0, 0.0, 1.0],
                },
                IncidentLight::Circular {
                    handedness: -1,
                    axis: [0.0, 0.0, 1.0],
                },
            ];
            for light in &lights {
                let found = operators(&space, &transition, light, Some([0.0, 0.0, 1.0]));
                assert_eq!(found.len(), 1);
                // the polarization vector the channel carries
                let epsilon = match light {
                    IncidentLight::Linear { epsilon } => complex(*epsilon),
                    IncidentLight::Circular { handedness, .. } => [
                        Complex::from(FRAC_1_SQRT_2),
                        Complex::new(0.0, f64::from(*handedness) * FRAC_1_SQRT_2),
                        Complex::ZERO,
                    ],
                    _ => unreachable!("the lights of the test"),
                };
                let expected = reference(&transition, lc, lv, epsilon, [0.0, 0.0, 1.0]);
                let worst = distance(&found[0], &expected);
                assert!(worst <= 1e-13, "lv {lv} lc {lc} {light:?}: {worst}");
            }
            // the dipole alone goes without a direction
            let bare = incoming_operators(&space, &transition, &lights[0], None);
            assert_eq!(bare.is_err(), quadrupole);
        }
    }

    /// Outside the selection rules everything vanishes: a dipole
    /// changes `l` by one and keeps the spin, a quadrupole by zero or
    /// two, and a known element is right, `<d z^2| z |p z>` is
    /// `2 / sqrt(15)`.
    #[test]
    fn the_selection_rules_hold() {
        for (lv, lc, kind, allowed) in [
            (1, 0, TransitionKind::Dipole { radial: 1.0 }, true),
            (2, 0, TransitionKind::Dipole { radial: 1.0 }, false),
            (2, 0, TransitionKind::Quadrupole { radial: 1.0 }, true),
            (2, 1, TransitionKind::Quadrupole { radial: 1.0 }, false),
            (3, 1, TransitionKind::Quadrupole { radial: 1.0 }, true),
            (4, 2, TransitionKind::Quadrupole { radial: 1.0 }, true),
        ] {
            let (space, transition) = model(lv, lc, kind);
            let found = operators(
                &space,
                &transition,
                &IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([0.0, 0.0, 1.0]),
            );
            assert_eq!(found.len(), 1);
            let mut non_zero = 0;
            for (v, row) in found[0].iter().enumerate() {
                for (c, z) in row.iter().enumerate() {
                    if *z != Complex::ZERO {
                        assert!(allowed, "lv {lv} lc {lc}");
                        assert_eq!(v % 2, c % 2, "the spin is kept");
                        non_zero += 1;
                    }
                }
            }
            assert_eq!(non_zero != 0, allowed, "lv {lv} lc {lc}");
        }
        let (space, transition) = model(2, 1, TransitionKind::Dipole { radial: 1.0 });
        let z = operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [0.0, 0.0, 1.0],
            },
            None,
        )
        .remove(0);
        // `z` keeps the magnetic number: `<d z^2| z |p z>` is
        // `2 / sqrt(15)`, `<d zx| z |p x>` and `<d zy| z |p y>` are
        // `1 / sqrt(5)`, the orbitals in the order `(z^2, zx, zy,
        // x^2 - y^2, xy)` and `(x, y, z)`
        for (v, row) in z.iter().enumerate() {
            for (c, &value) in row.iter().enumerate() {
                let expected = match (v / 2, c / 2) {
                    (0, 2) => 2.0 / 15.0_f64.sqrt(),
                    (1, 0) | (2, 1) => 1.0 / 5.0_f64.sqrt(),
                    _ => 0.0,
                };
                let expected = if v % 2 == c % 2 { expected } else { 0.0 };
                assert!((value.re - expected).abs() <= 1e-14, "{v} {c}: {value}");
            }
        }
    }

    /// Summed over the three linear polarizations and over the complete
    /// valence shell, the dipole strength does not depend on the core
    /// orbital; summed over the real harmonics of degree 2, neither
    /// does the quadrupole one.
    #[test]
    fn the_summed_strength_does_not_depend_on_the_core_orbital() {
        for (lv, lc, degree) in [
            (1, 0, 1),
            (2, 1, 1),
            (3, 2, 1),
            (2, 0, 2),
            (3, 1, 2),
            (4, 2, 2),
        ] {
            let mut strength = vec![0.0; 2 * lc + 1];
            for mk in real_order(degree) {
                for (c, mc) in real_order(lc).iter().enumerate() {
                    strength[c] += real_order(lv)
                        .iter()
                        .map(|mv| {
                            (4.0 * PI / (2 * degree + 1) as f64)
                                * gaunt(lv, *mv, degree, mk, lc, *mc).powi(2)
                        })
                        .sum::<f64>();
                }
            }
            for s in &strength[1..] {
                assert!(
                    (s - strength[0]).abs() <= 1e-12 * strength[0],
                    "lv {lv} lc {lc} k {degree}"
                );
            }
        }
    }

    /// Isotropic light is the three linear polarizations, unpolarized
    /// light the two transverse ones, which are orthogonal, and
    /// circular light the coherent sum `(e_1 + i e_2) / sqrt(2)` that
    /// changes the magnetic number by the handedness.
    #[test]
    fn the_light_gives_its_channels() {
        let (space, transition) = model(2, 1, TransitionKind::Dipole { radial: 1.0 });
        let linear = |e: [f64; 3]| {
            operators(
                &space,
                &transition,
                &IncidentLight::Linear { epsilon: e },
                None,
            )
            .remove(0)
        };
        let isotropic = operators(&space, &transition, &IncidentLight::Isotropic, None);
        assert_eq!(isotropic.len(), 3);
        for (found, e) in isotropic
            .iter()
            .zip([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        {
            assert!(distance(found, &linear(e)) <= 1e-14);
        }
        let unpolarized = operators(
            &space,
            &transition,
            &IncidentLight::Unpolarized,
            Some([0.0, 0.0, 1.0]),
        );
        assert_eq!(unpolarized.len(), 2);
        let overlap: f64 = unpolarized[0]
            .iter()
            .zip(&unpolarized[1])
            .flat_map(|(a, b)| a.iter().zip(b))
            .map(|(a, b)| (*a * *b).re)
            .sum();
        assert!(overlap.abs() <= 1e-14);
        let (x, y) = (linear([1.0, 0.0, 0.0]), linear([0.0, 1.0, 0.0]));
        assert!(distance(&unpolarized[0], &x) <= 1e-14);
        assert!(distance(&unpolarized[1], &y) <= 1e-14);

        // circular light along `z`: `(x + i y) / sqrt(2)`, which raises
        // the magnetic number by one
        let plus = operators(
            &space,
            &transition,
            &IncidentLight::Circular {
                handedness: 1,
                axis: [0.0, 0.0, 1.0],
            },
            None,
        )
        .remove(0);
        for ((v, row), xr) in plus.iter().enumerate().zip(&x) {
            for ((c, &value), &xv) in row.iter().enumerate().zip(xr) {
                let expected = (xv + Complex::I * y[v][c]).scale(FRAC_1_SQRT_2);
                assert!((value - expected).abs() <= 1e-14);
            }
        }
    }

    /// The unitary change from the complex harmonics to the real ones
    /// of the order of `EDRIXS`, by their definition:
    /// `Y_{l,m} = sum_mu t[mu][a] Y_l^mu`.
    fn change(l: usize) -> Vec<Vec<Complex>> {
        let mus: Vec<isize> = (-(l as isize)..=(l as isize)).collect();
        mus.iter()
            .map(|&mu| {
                real_order(l)
                    .iter()
                    .map(|&m| {
                        // `(-1)^m`, the same for `m` and `-m`
                        let sign = if m.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        if m == 0 {
                            Complex::from(f64::from(u8::from(mu == 0)))
                        } else if m < 0 {
                            // `(Y^m + (-1)^m Y^{-m}) / sqrt(2)`
                            match mu {
                                mu if mu == m => Complex::from(FRAC_1_SQRT_2),
                                mu if mu == -m => Complex::from(sign * FRAC_1_SQRT_2),
                                _ => Complex::ZERO,
                            }
                        } else {
                            // `i (Y^{-m} - (-1)^m Y^m) / sqrt(2)`
                            match mu {
                                mu if mu == -m => Complex::new(0.0, FRAC_1_SQRT_2),
                                mu if mu == m => Complex::new(0.0, -sign * FRAC_1_SQRT_2),
                                _ => Complex::ZERO,
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Circular light of handedness `h` along the quantization axis is
    /// `- h C^1_h`: in the complex harmonics it changes the magnetic
    /// number by `h` and its elements are `- h sqrt(2 / 5)` times the
    /// Clebsch-Gordan coefficients `<1 m_c, 1 h | 2 m_v>` of a `p` to
    /// `d` transition, `sqrt(2 / 5)` being
    /// `sqrt((2 l_c + 1) / (2 l_v + 1)) <1 0, 1 0 | 2 0>`.
    #[test]
    fn circular_light_is_the_spherical_component_in_the_complex_basis() {
        let (space, transition) = model(2, 1, TransitionKind::Dipole { radial: 1.0 });
        for handedness in [1, -1] {
            let found = operators(
                &space,
                &transition,
                &IncidentLight::Circular {
                    handedness,
                    axis: [0.0, 0.0, 1.0],
                },
                None,
            )
            .remove(0);
            // the spin-up block of the operator, then the complex basis
            let block: Vec<Vec<Complex>> = (0..5)
                .map(|a| (0..3).map(|b| found[2 * a][2 * b]).collect())
                .collect();
            let complex = product(&product(&change(2), &block), &adjoint(&change(1)));
            // `<1 m_c, 1 h | 2 m_c + h>`
            let cg = |mc: isize| -> f64 {
                match mc * handedness as isize {
                    1 => 1.0,
                    0 => FRAC_1_SQRT_2,
                    -1 => 1.0 / 6.0_f64.sqrt(),
                    _ => unreachable!("a magnetic number of the `p` shell"),
                }
            };
            for (i, mv) in (-(2isize)..=2).enumerate() {
                for (j, mc) in (-(1isize)..=1).enumerate() {
                    let expected = if mv == mc + handedness as isize {
                        Complex::from(-f64::from(handedness) * (2.0_f64 / 5.0).sqrt() * cg(mc))
                    } else {
                        Complex::ZERO
                    };
                    assert!(
                        (complex[i][j] - expected).abs() <= 1e-13,
                        "handedness {handedness}: m_v {mv} m_c {mc}: {} vs {expected}",
                        complex[i][j]
                    );
                }
            }
        }
    }

    /// The scattering geometry gives the outgoing direction and the
    /// `sigma` and `pi` polarizations by hand: `z` in, `x` polarized,
    /// scattered by 90 degrees in the `x z` plane leaves along `x` with
    /// the `pi` polarization along `z` and the `sigma` one along `y`;
    /// the head-on geometry leaves along `z` with both transverse
    /// polarizations; the azimuth turns the plane.
    #[test]
    fn the_geometry_gives_the_outgoing_polarizations() {
        let horizontal = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let vertical = IncidentLight::Linear {
            epsilon: [0.0, 0.0, 1.0],
        };
        let (direction, polarizations) = outgoing(
            &horizontal,
            &ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("pi");
        assert!((direction[0] - 1.0).abs() <= 1e-14 && direction[1].abs() <= 1e-14);
        assert_eq!(polarizations.len(), 1);
        assert!((polarizations[0][2] - Complex::ONE).abs() <= 1e-14);
        let (direction, polarizations) = outgoing(
            &horizontal,
            &ScatteringGeometry::sigma([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("sigma");
        assert!((direction[0] - 1.0).abs() <= 1e-14);
        assert_eq!(polarizations.len(), 1);
        assert!((polarizations[0][1] - Complex::ONE).abs() <= 1e-14);
        let (direction, polarizations) =
            outgoing(&horizontal, &ScatteringGeometry::headon([0.0, 0.0, 1.0])).expect("headon");
        assert!((direction[2] - 1.0).abs() <= 1e-14);
        assert_eq!(polarizations.len(), 2);
        for e in &polarizations {
            assert!(e[2].abs() <= 1e-14 && unit(real(*e)));
        }
        // the plane is turned by the azimuth: the outgoing photon
        // leaves along `y`
        let turned = ScatteringGeometry {
            azimuth: PI / 2.0,
            ..ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0)
        };
        let (direction, _) = outgoing(&horizontal, &turned).expect("azimuth");
        assert!(direction[0].abs() <= 1e-14 && (direction[1] - 1.0).abs() <= 1e-14);
        // `x` in, `z` polarized: the `x z` plane is seen from the side
        let (direction, polarizations) = outgoing(
            &vertical,
            &ScatteringGeometry::pi([1.0, 0.0, 0.0], PI / 2.0),
        )
        .expect("pi");
        assert!((direction[2] - 1.0).abs() <= 1e-14);
        assert!((polarizations[0][0] - Complex::ONE).abs() <= 1e-14);
        // unpolarized light takes the first transverse vector of `z`,
        // which is `x`
        let (direction, _) = outgoing(
            &IncidentLight::Unpolarized,
            &ScatteringGeometry::sigma([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("unpolarized");
        assert!((direction[0] - 1.0).abs() <= 1e-14);
        // refused: an incident polarization along the line of flight, a
        // direction that is not a unit vector, an angle beyond `pi`
        assert!(
            outgoing(
                &vertical,
                &ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0)
            )
            .is_err()
        );
        assert!(
            outgoing(
                &vertical,
                &ScatteringGeometry::sigma([2.0, 0.0, 0.0], PI / 2.0)
            )
            .is_err()
        );
        assert!(outgoing(&vertical, &ScatteringGeometry::sigma([1.0, 0.0, 0.0], -0.1)).is_err());
    }

    /// The emission operator is the Hermitian conjugate of the
    /// absorption operator of the outgoing polarization: `z` in, `x`
    /// polarized, scattered by 90 degrees leaves `pi` polarized along
    /// `z`.
    #[test]
    fn the_emission_operator_is_the_adjunct_of_the_absorption() {
        let (space, transition) = model(1, 0, TransitionKind::Dipole { radial: 2.0 });
        let emission = outgoing_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("emission");
        assert_eq!(emission.len(), 1);
        // `<core| D^dag |valence>`: the columns are the valence states
        let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
        let rows = Sector::from_occupations(&space, &[(valence, 0), (core, 1)]).expect("rows");
        let columns = Sector::from_occupations(&space, &[(valence, 1), (core, 0)]).expect("cols");
        let found = emission[0]
            .assemble(&space, &columns, &rows, 0.0)
            .expect("assemble");
        let absorption = operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [0.0, 0.0, 1.0],
            },
            None,
        )
        .remove(0);
        for (v, row) in absorption.iter().enumerate() {
            for (c, &value) in row.iter().enumerate() {
                assert!((found.get(c, v) - value.conj()).abs() <= 1e-14);
            }
        }
    }

    /// What cannot serve is refused: a polarization, an axis or a
    /// direction that is not a unit vector, a polarization that is not
    /// transverse to the direction, a quadrupole transition without its
    /// direction or under isotropic light, unpolarized light without its
    /// direction, a handedness of another value, a shell of another
    /// size and a shell outside the space.
    #[test]
    fn bad_light_and_bad_transitions_are_refused() {
        let (space, transition) = model(2, 1, TransitionKind::Dipole { radial: 1.0 });
        let quadrupole = Transition {
            kind: TransitionKind::Quadrupole { radial: 1.0 },
            ..transition.clone()
        };
        let refused =
            |found: Result<Vec<Expr>, Error>| matches!(found, Err(Error::InvalidInput(_)));
        let z = [0.0, 0.0, 1.0];
        let lights = [
            (
                IncidentLight::Linear {
                    epsilon: [2.0, 0.0, 0.0],
                },
                None,
                &transition,
            ),
            (
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([1.0, 0.0, 0.0]),
                &transition,
            ),
            (
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([2.0, 0.0, 0.0]),
                &transition,
            ),
            (
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                None,
                &quadrupole,
            ),
            (IncidentLight::Isotropic, None, &quadrupole),
            (IncidentLight::Isotropic, Some(z), &transition),
            (IncidentLight::Unpolarized, None, &transition),
            (
                IncidentLight::Circular {
                    handedness: 0,
                    axis: z,
                },
                None,
                &transition,
            ),
            (
                IncidentLight::Circular {
                    handedness: 1,
                    axis: [2.0, 0.0, 0.0],
                },
                None,
                &transition,
            ),
            (
                IncidentLight::Circular {
                    handedness: 1,
                    axis: z,
                },
                Some([1.0, 0.0, 0.0]),
                &transition,
            ),
        ];
        for (light, direction, of) in &lights {
            assert!(
                refused(incoming_operators(&space, of, light, *direction)),
                "{light:?}"
            );
        }
        // shells of another size, and outside a smaller space
        let short = Transition {
            core: transition.core[..3].to_vec(),
            ..transition.clone()
        };
        assert!(refused(incoming_operators(
            &space,
            &short,
            &IncidentLight::Isotropic,
            None
        )));
        let (small, _) = model(0, 0, TransitionKind::Dipole { radial: 1.0 });
        assert!(refused(incoming_operators(
            &small,
            &transition,
            &IncidentLight::Isotropic,
            None
        )));
    }

    /// Outside its selection rules an octupole transition vanishes, `l`
    /// changing by three or by one, the sum of the three angular momenta
    /// even: the matrices of `s` to `p`, `s` to `d` and `p` to `f` are
    /// zero, while those of `s` to `f`, `p` to `d`, `d` to `p` and `d` to
    /// `f` are not.
    #[test]
    fn the_octupole_keeps_the_selection_rules() {
        let half = FRAC_1_SQRT_2;
        for (epsilon, k) in [
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([half, -half, 0.0], [half, half, 0.0]),
        ] {
            let light = IncidentLight::Linear { epsilon };
            for (lv, lc, allowed) in [
                (1, 0, false),
                (2, 0, false),
                (3, 1, false),
                (3, 0, true),
                (2, 1, true),
                (1, 2, true),
                (3, 2, true),
            ] {
                let (space, transition) = model(lv, lc, TransitionKind::Octupole { radial: 1.0 });
                let found = operators(&space, &transition, &light, Some(k)).remove(0);
                let worst = found.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
                if allowed {
                    assert!(worst > 1e-2, "lv {lv} lc {lc}: {worst}");
                } else {
                    assert!(worst <= 1e-14, "lv {lv} lc {lc}: {worst}");
                }
            }
        }
    }

    /// The magnetic dipole operator `(L + 2 S) . (k x epsilon)` is `L`
    /// along the cross product in its orbital part and `2 S` along it in
    /// its spin one. In the real `p` shell `(x, y, z)` the closed forms
    /// `<a| L_q |b> = i epsilon_{q b a}` and the Pauli matrices hold for
    /// the three pairs of axes, the orbital part keeping the spin and the
    /// spin one the orbital; in the `d` shell the orbital block along `z`
    /// is the `L_z` of `angular_momentum`. A transition between shells of
    /// different angular momenta, one without its direction or under
    /// isotropic light is refused, an octupole one without its direction
    /// or under isotropic light as well.
    #[test]
    fn the_magnetic_dipole_is_the_angular_momentum_along_the_cross_product() {
        // `<a| L_q |b> = i epsilon_{q b a}`: `L_q |b> = i sum_a epsilon_{q b a} |a>`,
        // the axes `x`, `y`, `z` in their order
        let l = [
            [
                [Complex::ZERO, Complex::ZERO, Complex::ZERO],
                [Complex::ZERO, Complex::ZERO, -Complex::I],
                [Complex::ZERO, Complex::I, Complex::ZERO],
            ],
            [
                [Complex::ZERO, Complex::ZERO, Complex::I],
                [Complex::ZERO, Complex::ZERO, Complex::ZERO],
                [-Complex::I, Complex::ZERO, Complex::ZERO],
            ],
            [
                [Complex::ZERO, -Complex::I, Complex::ZERO],
                [Complex::I, Complex::ZERO, Complex::ZERO],
                [Complex::ZERO, Complex::ZERO, Complex::ZERO],
            ],
        ];

        // `2 S_q`: the Pauli matrices, the spin up then down
        let s = [
            [[Complex::ZERO, Complex::ONE], [Complex::ONE, Complex::ZERO]],
            [[Complex::ZERO, -Complex::I], [Complex::I, Complex::ZERO]],
            [
                [Complex::ONE, Complex::ZERO],
                [Complex::ZERO, -Complex::ONE],
            ],
        ];
        let (x, y, z) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        for (k, epsilon, q) in [(x, y, 2), (y, z, 0), (z, x, 1)] {
            let light = IncidentLight::Linear { epsilon };
            for (radial_l, radial_s) in [(1.0, 0.0), (0.0, 1.0), (0.3, 0.7)] {
                let kind = TransitionKind::MagneticDipole { radial_l, radial_s };
                // the `p` shell
                let (space, transition) = model(1, 1, kind);
                let found = operators(&space, &transition, &light, Some(k)).remove(0);
                for a in 0..3 {
                    for b in 0..3 {
                        for up in 0..2 {
                            for down in 0..2 {
                                // `L` keeps the spin, `S` the orbital
                                let orbital = if up == down {
                                    l[q][a][b].scale(radial_l)
                                } else {
                                    Complex::ZERO
                                };
                                let spin = if a == b {
                                    s[q][up][down].scale(radial_s)
                                } else {
                                    Complex::ZERO
                                };
                                let value = found[2 * a + up][2 * b + down];
                                assert!(
                                    (value - orbital - spin).abs() <= 1e-14,
                                    "the `p` shell, the axis {q}, ({a}, {up}) ({b}, {down}): \
                                     {value} against {}",
                                    orbital + spin
                                );
                            }
                        }
                    }
                }
            }
        }
        // the `d` shell: the orbital block along `z` is the `L_z` of `angular_momentum`
        let kind = TransitionKind::MagneticDipole {
            radial_l: 1.0,
            radial_s: 0.0,
        };
        let (space, transition) = model(2, 2, kind);
        let found = operators(
            &space,
            &transition,
            &IncidentLight::Linear { epsilon: y },
            Some(x),
        )
        .remove(0);
        let (lz, _, _) = angular_momentum(2);
        for a in 0..5 {
            for b in 0..5 {
                for spin in 0..2 {
                    assert!((found[2 * a + spin][2 * b + spin] - lz.get(a, b)).abs() <= 1e-14);
                }
                assert_eq!(found[2 * a][2 * b + 1], Complex::ZERO);
                assert_eq!(found[2 * a + 1][2 * b], Complex::ZERO);
            }
        }
        let refused =
            |found: Result<Vec<Expr>, Error>| matches!(found, Err(Error::InvalidInput(_)));
        // shells of different angular momenta, by the emission as well
        let (space, wrong) = model(1, 0, kind);
        let light = IncidentLight::Linear { epsilon: y };
        assert!(refused(incoming_operators(&space, &wrong, &light, Some(x))));
        assert!(refused(outgoing_operators(
            &space,
            &wrong,
            &light,
            ScatteringGeometry::pi(x, 0.5)
        )));
        // without the direction, and under isotropic light
        let (small, magnetic) = model(1, 1, kind);
        let (wide, octupole) = model(3, 0, TransitionKind::Octupole { radial: 1.0 });
        for (space, transition, epsilon) in [(&small, &magnetic, y), (&wide, &octupole, x)] {
            let linear = IncidentLight::Linear { epsilon };
            assert!(refused(incoming_operators(
                space, transition, &linear, None
            )));
            assert!(refused(incoming_operators(
                space,
                transition,
                &IncidentLight::Isotropic,
                None
            )));
        }
    }

    /// The emission operators of the octupole and the magnetic dipole
    /// transitions are the Hermitian conjugates of the absorption
    /// operators of the outgoing polarization and direction, as for the
    /// dipole: `z` in, `x` polarized, scattered by 90 degrees leaves
    /// `pi` polarized along `z`, traveling along `x`.
    #[test]
    fn the_emission_of_the_higher_multipoles_is_the_adjunct_of_the_absorption() {
        let linear = |epsilon| IncidentLight::Linear { epsilon };
        for (lv, lc, kind) in [
            (2, 0, TransitionKind::Octupole { radial: 1.5 }),
            (3, 1, TransitionKind::Octupole { radial: 1.5 }),
            (
                1,
                1,
                TransitionKind::MagneticDipole {
                    radial_l: 0.3,
                    radial_s: 0.7,
                },
            ),
            (
                2,
                2,
                TransitionKind::MagneticDipole {
                    radial_l: 1.1,
                    radial_s: -0.4,
                },
            ),
        ] {
            let (space, transition) = model(lv, lc, kind);
            let emission = outgoing_operators(
                &space,
                &transition,
                &linear([1.0, 0.0, 0.0]),
                ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0),
            )
            .expect("emission");
            assert_eq!(emission.len(), 1);
            // `<core| D^dag |valence>`: the columns are the valence states
            let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
            let rows = Sector::from_occupations(&space, &[(valence, 0), (core, 1)]).expect("rows");
            let columns =
                Sector::from_occupations(&space, &[(valence, 1), (core, 0)]).expect("cols");
            let found = emission[0]
                .assemble(&space, &columns, &rows, 0.0)
                .expect("assemble");
            let absorption = operators(
                &space,
                &transition,
                &linear([0.0, 0.0, 1.0]),
                Some([1.0, 0.0, 0.0]),
            )
            .remove(0);
            for (v, row) in absorption.iter().enumerate() {
                for (c, &value) in row.iter().enumerate() {
                    assert!(
                        (found.get(c, v) - value.conj()).abs() <= 1e-14,
                        "lv {lv} lc {lc} {kind:?}: the element ({v}, {c})"
                    );
                }
            }
        }
    }

    /// A space holding a part of the valence shell of the angular
    /// momentum `lv`, the real harmonics `harmonics` in the order of
    /// `EDRIXS`, and a complete core shell of `lc`, and the transition
    /// between them.
    fn part(
        lv: usize,
        lc: usize,
        kind: TransitionKind,
        harmonics: Vec<usize>,
    ) -> (Space, Transition) {
        let valence: Vec<FactorId> = (0..2 * harmonics.len()).map(FactorId::new).collect();
        let core: Vec<FactorId> = (valence.len()..valence.len() + 4 * lc + 2)
            .map(FactorId::new)
            .collect();
        let factors = (0..4 * lc + 2 + valence.len())
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let transition = Transition {
            core,
            valence,
            kind,
            valence_shell: ValenceShell::Part { l: lv, harmonics },
        };
        (space, transition)
    }

    /// The thermal state of `h` on the `blocks` at the inverse
    /// temperature `beta`.
    fn thermal(h: &Expr, space: &Space, blocks: &[BlockBasis], beta: f64) -> ThermalState {
        ThermalState::new(
            diagonalize(h, space, blocks, &DiagOpts::default()).expect("diagonalized"),
            beta,
        )
        .expect("thermal")
    }

    /// The ion of the absorption of `d^9`: the `d` shell split by a cubic
    /// field with a density-density repulsion within it, over a `p` core
    /// shell at `-5` with its spin-orbit coupling and a repulsion with
    /// the valence electrons; `eg_alone` keeps the `e_g` orbitals of the
    /// shell, the `t_2g` ones being full and taking no part. The space
    /// holds the valence spin orbitals in the order of `EDRIXS`, then the
    /// core ones.
    fn d9(eg_alone: bool) -> (Space, Expr, Transition) {
        let harmonics: Vec<usize> = if eg_alone {
            vec![0, 4]
        } else {
            (0..5).collect()
        };
        let valence: Vec<FactorId> = (0..2 * harmonics.len()).map(FactorId::new).collect();
        let core: Vec<FactorId> = (valence.len()..valence.len() + 6)
            .map(FactorId::new)
            .collect();
        let space = Space::new(
            (0..valence.len() + 6)
                .map(|a| Factor::Fermion {
                    site: 0,
                    orbital: a,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        let field = crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("the field");
        let mut h = if eg_alone {
            // the `e_g` orbitals at the level the field gives them
            Expr::from_terms(
                (0..4)
                    .map(|a| Term::new(field.get(0, 0), vec![Elem::Number(FactorId::new(a))]))
                    .collect(),
            )
        } else {
            Expr::from_one_body(&space, &valence, &with_spin(&field)).expect("the field")
        };
        let mut terms = Vec::new();
        // `U` within an orbital, `U'` between two of the shell, `V` with the core
        for (i, a) in valence.iter().enumerate() {
            for (j, b) in valence.iter().enumerate().skip(i + 1) {
                let u = if i / 2 == j / 2 { 1.0 } else { 0.7 };
                terms.push(Term::new(
                    Complex::from(u),
                    vec![Elem::Number(*a), Elem::Number(*b)],
                ));
            }
        }
        for c in &core {
            terms.push(Term::new(Complex::from(-5.0), vec![Elem::Number(*c)]));
            for v in &valence {
                terms.push(Term::new(
                    Complex::from(0.5),
                    vec![Elem::Number(*c), Elem::Number(*v)],
                ));
            }
        }
        h = h
            + Expr::from_terms(terms)
            + Expr::from_one_body(&space, &core, &spin_orbit(1, 0.6)).expect("the spin orbit");
        let transition = Transition {
            core,
            valence,
            kind: TransitionKind::Dipole { radial: 1.0 },
            valence_shell: if eg_alone {
                ValenceShell::Part { l: 2, harmonics }
            } else {
                ValenceShell::Complete
            },
        };
        (space, h, transition)
    }

    /// The absorption spectrum of the `transition` out of the `initial`
    /// state to the `hole` states under the three linear polarizations,
    /// averaged, on the grid `2 ..= 8` by `0.005` under a Gaussian, the
    /// `edge` added to the lines.
    fn spectrum(
        space: &Space,
        transition: &Transition,
        initial: &ThermalState,
        hole: &Diagonalized,
        edge: f64,
    ) -> SpectralCurve {
        let opts = XasOpts {
            omega: (0..1201).map(|k| 2.0 + 0.005 * k as f64).collect(),
            edge,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.05),
            width: LineWidth::Constant,
        };
        let mut intensity = vec![0.0; opts.omega.len()];
        for epsilon in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let operators =
                incoming_operators(space, transition, &IncidentLight::Linear { epsilon }, None)
                    .expect("operators");
            assert_eq!(operators.len(), 1);
            let found = xas(initial, hole, &operators[0], &opts).expect("xas");
            for (total, value) in intensity.iter_mut().zip(&found.intensity) {
                *total += value / 3.0;
            }
        }
        SpectralCurve {
            omega: opts.omega,
            intensity,
        }
    }

    /// For every multipole the operator of a part of a shell is the part
    /// of the operator of the shell: the rows of the `e_g` and of the
    /// `t_2g` orbitals of a `d` shell over a `p` core shell for the
    /// electric multipoles and over a `d` one for the magnetic dipole,
    /// under linear, circular and unpolarized light and, for the dipole,
    /// isotropic light, within `1e-12`.
    #[test]
    fn a_part_of_a_shell_is_a_part_of_the_operator() {
        let multipoles = [
            (TransitionKind::Dipole { radial: 1.0 }, 1),
            (TransitionKind::Quadrupole { radial: 1.0 }, 1),
            (TransitionKind::Octupole { radial: 1.0 }, 1),
            (
                TransitionKind::MagneticDipole {
                    radial_l: 1.0,
                    radial_s: 0.5,
                },
                2,
            ),
        ];
        let lights: Vec<(IncidentLight, Option<[f64; 3]>)> = vec![
            (
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([0.0, 0.0, 1.0]),
            ),
            (
                IncidentLight::Circular {
                    handedness: 1,
                    axis: [0.0, 0.0, 1.0],
                },
                None,
            ),
            (IncidentLight::Unpolarized, Some([0.6, 0.0, 0.8])),
        ];
        for (kind, lc) in multipoles {
            let dipole = matches!(kind, TransitionKind::Dipole { .. });
            for (name, harmonics) in [("e_g", vec![0, 4]), ("t_2g", vec![1, 2, 3])] {
                let (wide, full) = model(2, lc, kind);
                let (narrow, portion) = part(2, lc, kind, harmonics.clone());
                let mut cases = lights.clone();
                if dipole {
                    cases.push((IncidentLight::Isotropic, None));
                }
                for (light, direction) in &cases {
                    let whole = operators(&wide, &full, light, *direction);
                    let selected = operators(&narrow, &portion, light, *direction);
                    assert_eq!(whole.len(), selected.len());
                    for (w, p) in whole.iter().zip(&selected) {
                        for (v, row) in p.iter().enumerate() {
                            let of_the_shell = &w[2 * harmonics[v / 2] + v % 2];
                            let gap = distance(
                                std::slice::from_ref(row),
                                std::slice::from_ref(of_the_shell),
                            );
                            assert!(
                                gap <= 1e-12,
                                "{kind:?}, {name}, {light:?}: the row {v} by {gap:e}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Under isotropic light the strengths of the `e_g` and of the
    /// `t_2g` part of a `d` shell over a `p` core shell, each summed over
    /// the polarizations and the valence orbitals of the part, add up to
    /// the strength of the shell for every core orbital, and share it as
    /// `2` to `3`: the strength of a `d` orbital does not depend on the
    /// orbital. Within `1e-12`.
    #[test]
    fn the_parts_share_the_strength_of_the_shell() {
        let dipole = TransitionKind::Dipole { radial: 1.0 };
        let (wide, full) = model(2, 1, dipole);
        let (narrow_eg, eg) = part(2, 1, dipole, vec![0, 4]);
        let (narrow_t2g, t2g) = part(2, 1, dipole, vec![1, 2, 3]);
        let light = IncidentLight::Isotropic;
        let strength = |space: &Space, transition: &Transition| -> Vec<f64> {
            let matrices = operators(space, transition, &light, None);
            (0..transition.core.len())
                .map(|c| {
                    matrices
                        .iter()
                        .map(|m| m.iter().map(|row| row[c].abs_sqr()).sum::<f64>())
                        .sum::<f64>()
                        / 3.0
                })
                .collect()
        };
        let (whole, of_eg, of_t2g) = (
            strength(&wide, &full),
            strength(&narrow_eg, &eg),
            strength(&narrow_t2g, &t2g),
        );
        for c in 0..whole.len() {
            let gap = of_eg[c] + of_t2g[c] - whole[c];
            assert!(gap.abs() <= 1e-12, "the core orbital {c}: {gap:e}");
        }
        let total = |s: &[f64]| s.iter().sum::<f64>();
        let (s_eg, s_t2g, s_whole) = (total(&of_eg), total(&of_t2g), total(&whole));
        assert!((s_eg + s_t2g - s_whole).abs() <= 1e-12 * s_whole);
        assert!((s_eg / s_whole - 0.4).abs() <= 1e-12, "{}", s_eg / s_whole);
        assert!(
            (s_t2g / s_whole - 0.6).abs() <= 1e-12,
            "{}",
            s_t2g / s_whole
        );
    }

    /// A part of a shell is refused with an angular momentum above `4`,
    /// with a number of valence orbitals other than two per real
    /// harmonic, with a real harmonic outside the shell or given twice; a
    /// magnetic dipole transition keeps needing one angular momentum on
    /// both sides, and a valence shell declared complete must be one.
    #[test]
    fn bad_parts_are_refused() {
        let dipole = TransitionKind::Dipole { radial: 1.0 };
        let refused =
            |valence: usize, lc: usize, kind: TransitionKind, shell: ValenceShell, what: &str| {
                let modes: Vec<FactorId> = (0..valence + 4 * lc + 2).map(FactorId::new).collect();
                let space = Space::new(
                    modes
                        .iter()
                        .map(|id| Factor::Fermion {
                            site: 0,
                            orbital: id.index(),
                            spin: Spin::Up,
                        })
                        .collect(),
                )
                .expect("Space::new");
                let transition = Transition {
                    core: modes[valence..].to_vec(),
                    valence: modes[..valence].to_vec(),
                    kind,
                    valence_shell: shell,
                };
                match incoming_operators(
                    &space,
                    &transition,
                    &IncidentLight::Linear {
                        epsilon: [1.0, 0.0, 0.0],
                    },
                    None,
                ) {
                    Err(Error::InvalidInput(message)) => {
                        assert!(message.contains(what), "{message}")
                    }
                    Ok(_) => panic!("{what} was expected"),
                    Err(other) => panic!("{what} was expected, got {other:?}"),
                }
            };
        let piece_of = |l: usize, harmonics: Vec<usize>| ValenceShell::Part { l, harmonics };
        // the angular momentum at most `4`
        refused(2, 0, dipole, piece_of(5, vec![0]), "at most 4");
        // two spin orbitals per real harmonic
        refused(4, 1, dipole, piece_of(2, vec![0]), "two spin orbitals");
        refused(3, 1, dipole, piece_of(2, vec![0, 1]), "two spin orbitals");
        // the real harmonics within the shell, each once
        refused(4, 1, dipole, piece_of(2, vec![0, 5]), "lies outside");
        refused(4, 1, dipole, piece_of(2, vec![0, 0]), "given twice");
        // the magnetic dipole within shells of one angular momentum
        refused(
            4,
            1,
            TransitionKind::MagneticDipole {
                radial_l: 1.0,
                radial_s: 0.5,
            },
            piece_of(2, vec![0, 4]),
            "magnetic dipole",
        );
        // a valence shell declared complete
        refused(4, 1, dipole, ValenceShell::Complete, "`4 l + 2`");
    }

    /// The absorption of the `d^9` ion out of its `e_g` part is the
    /// absorption of the whole shell with the `t_2g` orbitals full: two
    /// lines, the spin-orbit partners of the core hole, at the same
    /// distances and of the same intensities, the whole shell placing
    /// them by the interaction of the extra electron with the six `t_2g`
    /// ones apart, within `1e-9`.
    #[test]
    fn the_absorption_of_the_d9_ion_is_that_of_its_eg_part() {
        let (wide, h_wide, full) = d9(false);
        let (narrow, h_narrow, portion) = d9(true);
        // `t_2g` is `xz`, `yz`, `xy` and `e_g` is `z^2`, `x^2 - y^2` in the
        // order of EDRIXS
        let t2g: Vec<FactorId> = (2..8).map(FactorId::new).collect();
        let eg: Vec<FactorId> = [0, 1, 8, 9].iter().map(|&a| FactorId::new(a)).collect();
        let blocks = |sectors: &[Sector]| -> Vec<BlockBasis> {
            sectors.iter().cloned().map(BlockBasis::Fock).collect()
        };
        let (first, holes) = spectroscopy_sectors(
            &wide,
            &h_wide,
            &h_wide,
            &full,
            &[(t2g.as_slice(), 6), (eg.as_slice(), 3)],
        )
        .expect("sectors");
        let (small, small_holes) = spectroscopy_sectors(
            &narrow,
            &h_narrow,
            &h_narrow,
            &portion,
            &[(portion.valence.as_slice(), 3)],
        )
        .expect("sectors");
        // four states without a core hole and six with one, on either side
        for (sectors, n) in [(&first, 4), (&holes, 6), (&small, 4), (&small_holes, 6)] {
            assert_eq!(sectors.len(), 1);
            assert_eq!(sectors[0].len(), n);
        }
        let (initial, hole) = (
            thermal(&h_wide, &wide, &blocks(&first), 80.0),
            diagonalize(&h_wide, &wide, &blocks(&holes), &DiagOpts::default())
                .expect("diagonalized"),
        );
        let (small_initial, small_hole) = (
            thermal(&h_narrow, &narrow, &blocks(&small), 80.0),
            diagonalize(
                &h_narrow,
                &narrow,
                &blocks(&small_holes),
                &DiagOpts::default(),
            )
            .expect("diagonalized"),
        );
        // two lines out of the part: the partners of the core hole
        let d = &incoming_operators(
            &narrow,
            &portion,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")[0];
        let lines = collect(&small_initial, &small_hole, d, 0.0, 0.0).expect("the lines");
        let mut positions: Vec<f64> = lines.iter().map(|&(position, _)| position).collect();
        positions.sort_by(f64::total_cmp);
        positions.dedup_by(|a, b| (*a - *b).abs() <= 1e-9);
        assert_eq!(positions.len(), 2, "{positions:?}");
        // the distance of the two spectra is that of their first moments
        let (whole, piece) = (
            spectrum(&wide, &full, &initial, &hole, 0.0),
            spectrum(&narrow, &portion, &small_initial, &small_hole, 0.0),
        );
        let moment = |curve: &SpectralCurve| -> f64 {
            curve
                .omega
                .iter()
                .zip(&curve.intensity)
                .map(|(&w, &i)| w * i)
                .sum::<f64>()
                / curve.intensity.iter().sum::<f64>()
        };
        let shift = moment(&whole) - moment(&piece);
        let moved = spectrum(&narrow, &portion, &small_initial, &small_hole, shift);
        let gap = whole
            .intensity
            .iter()
            .zip(&moved.intensity)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(gap <= 1e-9, "the shift {shift}: {gap:e}");
    }

    /// The real vector of a linear polarization.
    fn real(v: [Complex; 3]) -> [f64; 3] {
        assert!(v.iter().all(|x| x.im == 0.0), "{v:?}");
        std::array::from_fn(|i| v[i].re)
    }

    /// The ion of `testing::ion` ready for its RIXS spectrum: the
    /// thermal state of one `d` electron over the full `p` core shell at
    /// the inverse temperature `80`, and the states of one core hole.
    struct Scattering {
        space: Space,
        transition: Transition,
        initial: ThermalState,
        hole: Diagonalized,
    }

    /// The `Scattering` of the ion.
    fn scattering_model() -> Scattering {
        let (space, h, transition) = ion();
        let blocks = |sectors: &[Sector]| -> Vec<BlockBasis> {
            sectors.iter().cloned().map(BlockBasis::Fock).collect()
        };
        let (first, holes) = spectroscopy_sectors(
            &space,
            &h,
            &h,
            &transition,
            &[(transition.valence.as_slice(), 1)],
        )
        .expect("sectors");
        Scattering {
            initial: thermal(&h, &space, &blocks(&first), 80.0),
            hole: diagonalize(&h, &space, &blocks(&holes), &DiagOpts::default())
                .expect("diagonalized"),
            space,
            transition,
        }
    }

    /// The RIXS intensity of the `model` under the `light`: the average
    /// over the incident channels and the sum over the outgoing ones of
    /// the `geometry`, over the incident energies `4.4 ..= 5.6` and the
    /// losses `-0.5 ..= 0.6`.
    fn scattering(
        model: &Scattering,
        light: &IncidentLight,
        direction: Option<[f64; 3]>,
        geometry: ScatteringGeometry,
    ) -> Vec<Vec<f64>> {
        let opts = RixsOpts {
            omega_in: (0..7).map(|k| 4.4 + 0.2 * k as f64).collect(),
            loss: (0..12).map(|k| -0.5 + 0.1 * k as f64).collect(),
            edge: 0.0,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let incoming = incoming_operators(&model.space, &model.transition, light, direction)
            .expect("operators");
        let outgoing = outgoing_operators(&model.space, &model.transition, light, geometry)
            .expect("operators");
        let mut total = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
        for d_in in &incoming {
            for d_out in &outgoing {
                let found = rixs(&model.initial, &model.hole, d_in, d_out, &opts).expect("rixs");
                for (sum, curve) in total.iter_mut().zip(&found.intensity) {
                    for (sum, value) in sum.iter_mut().zip(curve) {
                        *sum += value / incoming.len() as f64;
                    }
                }
            }
        }
        total
    }

    /// The circular emission operator is the Hermitian conjugate of the
    /// absorption operator of `(sigma + i h pi) / sqrt(2)` along the
    /// outgoing direction: `z` in, `x` polarized, scattered by 90 degrees
    /// leaves along `x` with `sigma` along `y` and `pi` along `z`, for
    /// either handedness.
    #[test]
    fn the_circular_emission_is_the_adjunct_of_the_absorption() {
        let (space, transition) = model(2, 1, TransitionKind::Dipole { radial: 2.0 });
        let light = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        for handedness in [1, -1] {
            let emission = outgoing_operators(
                &space,
                &transition,
                &light,
                ScatteringGeometry::circular([0.0, 0.0, 1.0], PI / 2.0, handedness),
            )
            .expect("emission");
            assert_eq!(emission.len(), 1);
            // the `sigma` and the `pi` channels of the same scattering
            let sigma = outgoing(
                &light,
                &ScatteringGeometry::sigma([0.0, 0.0, 1.0], PI / 2.0),
            )
            .expect("sigma")
            .1
            .remove(0);
            let (direction, pi) =
                outgoing(&light, &ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0)).expect("pi");
            let (a, b) = (real(sigma), real(pi[0]));
            let h = f64::from(handedness);
            let epsilon =
                std::array::from_fn(|i| Complex::new(a[i], h * b[i]).scale(FRAC_1_SQRT_2));
            let (lc, lv, harmonics) = shells(&space, &transition).expect("shells");
            let expected_operator = absorption(&transition, lc, lv, &harmonics, epsilon, direction);
            let expected = matrix(&space, &transition, &expected_operator);
            // `<core| D^dag |valence>`: the columns are the valence states
            let (valence, core) = (transition.valence.as_slice(), transition.core.as_slice());
            let rows = Sector::from_occupations(&space, &[(valence, 0), (core, 1)]).expect("rows");
            let columns =
                Sector::from_occupations(&space, &[(valence, 1), (core, 0)]).expect("cols");
            let found = emission[0]
                .assemble(&space, &columns, &rows, 0.0)
                .expect("assemble");
            for (v, row) in expected.iter().enumerate() {
                for (c, value) in row.iter().enumerate() {
                    assert!(
                        (found.get(c, v) - value.conj()).abs() <= 1e-14,
                        "the handedness {handedness}"
                    );
                }
            }
        }
    }

    /// The two circular channels share the intensity of the two linear
    /// ones: under any light and for any scattering geometry their sums
    /// equal the `sigma` and the `pi` channel added and the unanalyzed
    /// spectrum, within `1e-11` of the peak.
    #[test]
    fn the_circular_channels_sum_to_the_unanalyzed_one() {
        let model = scattering_model();
        let incoming = [0.0, 0.0, 1.0];
        let lights: Vec<(IncidentLight, Option<[f64; 3]>)> = vec![
            (
                IncidentLight::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                None,
            ),
            (
                IncidentLight::Circular {
                    handedness: 1,
                    axis: incoming,
                },
                None,
            ),
            (
                IncidentLight::Circular {
                    handedness: -1,
                    axis: incoming,
                },
                None,
            ),
            (IncidentLight::Unpolarized, Some(incoming)),
        ];
        for (light, direction) in &lights {
            for (angle, azimuth) in [(0.3, 0.0), (FRAC_PI_4, 0.7), (2.0, 2.9)] {
                let channel = |analysis| {
                    scattering(
                        &model,
                        light,
                        *direction,
                        ScatteringGeometry {
                            incoming,
                            angle,
                            azimuth,
                            analysis,
                        },
                    )
                };
                let sigma = channel(PolarizationAnalyzer::Sigma);
                let pi = channel(PolarizationAnalyzer::Pi);
                let plus = channel(PolarizationAnalyzer::Circular { handedness: 1 });
                let minus = channel(PolarizationAnalyzer::Circular { handedness: -1 });
                let both = channel(PolarizationAnalyzer::Unanalyzed);
                let peak = both.iter().flatten().fold(0.0_f64, |p, &x| p.max(x));
                for i in 0..both.len() {
                    for j in 0..both[0].len() {
                        let gap = ((sigma[i][j] + pi[i][j]) - both[i][j])
                            .abs()
                            .max(((plus[i][j] + minus[i][j]) - both[i][j]).abs());
                        assert!(
                            gap <= 1e-11 * peak.max(1e-300),
                            "{light:?}, the angle {angle}, the azimuth {azimuth}: {gap:e}"
                        );
                    }
                }
            }
        }
    }

    /// Under circular light the two circular channels carry different
    /// intensities, the mirror in the scattering plane turning the
    /// handedness of the light and of the analysis exchanges them, and
    /// head-on the photon keeps its helicity.
    #[test]
    fn the_circular_channels_show_the_dichroism_of_the_scattering() {
        let model = scattering_model();
        let incoming = [0.0, 0.0, 1.0];
        let (right, left) = (
            PolarizationAnalyzer::Circular { handedness: 1 },
            PolarizationAnalyzer::Circular { handedness: -1 },
        );
        let intensity = |handedness: i8, analysis, angle: f64| -> f64 {
            scattering(
                &model,
                &IncidentLight::Circular {
                    handedness,
                    axis: incoming,
                },
                None,
                ScatteringGeometry {
                    incoming,
                    angle,
                    azimuth: 0.0,
                    analysis,
                },
            )
            .iter()
            .flatten()
            .sum()
        };
        let at = |handedness: i8, analysis| intensity(handedness, analysis, FRAC_PI_4);
        // the mirror in the scattering plane exchanges the channels
        let (r, l) = (at(1, right), at(1, left));
        assert!(
            (r - at(-1, left)).abs() <= 1e-10 * r,
            "{r} against {}",
            at(-1, left)
        );
        assert!(
            (l - at(-1, right)).abs() <= 1e-10 * l,
            "{l} against {}",
            at(-1, right)
        );
        // the dichroism of the scattering
        assert!(
            (r - l).abs() > 1e-2 * (r + l),
            "the right channel {r} against the left one {l}"
        );
        // head-on the helicity is kept
        let (kept, turned) = (intensity(1, right, 0.0), intensity(1, left, 0.0));
        assert!(
            kept > turned,
            "the helicity kept {kept} against turned {turned}"
        );
    }

    /// A circular analysis needs the handedness `+1` or `-1`.
    #[test]
    fn a_circular_analysis_needs_its_handedness() {
        let (space, transition) = model(1, 0, TransitionKind::Dipole { radial: 1.0 });
        let light = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        for handedness in [0, 2, -2, i8::MIN] {
            match outgoing_operators(
                &space,
                &transition,
                &light,
                ScatteringGeometry::circular([0.0, 0.0, 1.0], 1.0, handedness),
            ) {
                Err(Error::InvalidInput(message)) => {
                    assert!(message.contains("the handedness"), "{message}")
                }
                Ok(_) => panic!("the handedness {handedness} was expected to be refused"),
                Err(other) => panic!("the handedness {handedness}: {other:?}"),
            }
        }
    }
}
