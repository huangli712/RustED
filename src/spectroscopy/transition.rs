//
// Project : RustED (风荷)
// File    : src/spectroscopy/transition.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the X-ray transitions, the light and their operators
//

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::basis::{Factor, FactorId, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};

use crate::models::angular_momentum;
use crate::models::gaunt;
use crate::models::real_order;

/// A deviation of at most this amount is rounding.
const TOLERANCE: f64 = 1e-12;

/// The magnetic numbers of the real `p` harmonics `(x, y, z)`.
const CARTESIAN: [isize; 3] = [-1, 1, 0];

/// An X-ray transition between a core shell and valence orbitals: the
/// absorbed photon takes an electron from a core orbital to a valence
/// one. The core shell and the valence shell are complete shells of
/// `4 l + 2` spin orbitals `2 a + s`, the orbital `a` in the order of
/// `EDRIXS` and the spin `s` (0 up, 1 down), the angular momentum `l`
/// following from the number of the modes.
#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    /// The core orbitals, among them the hole is left.
    pub core: Vec<FactorId>,

    /// The valence orbitals the electron reaches.
    pub valence: Vec<FactorId>,

    /// The multipole of the transition.
    pub kind: TransitionKind,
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

/// The light incident on the sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Light {
    /// Linearly polarized along the unit vector `epsilon`.
    Linear {
        /// The polarization vector.
        epsilon: [f64; 3],
    },

    /// Circularly polarized, traveling along the unit vector `axis`: the
    /// polarization `(e_1 + i handedness e_2) / sqrt(2)` in the
    /// transverse frame `(e_1, e_2)` of the axis, a right-handed one
    /// with the axis. With the axis as the quantization axis the
    /// handedness `+1` raises the magnetic number of the electron by
    /// one and `-1` lowers it.
    Circular {
        /// `+1` or `-1`.
        handedness: i8,

        /// The direction of propagation.
        axis: [f64; 3],
    },

    /// Isotropic: the average over the three linear polarizations `x`,
    /// `y` and `z`, defined for a dipole transition alone.
    Isotropic,

    /// Unpolarized light traveling along the `direction` of
    /// `transition_operators`: the average over the two linear
    /// polarizations transverse to it.
    Unpolarized,
}

/// The polarization of the outgoing photon that is counted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Analysis {
    /// Linear, perpendicular to the scattering plane.
    Sigma,

    /// Linear, in the scattering plane.
    Pi,

    /// Both linear channels; the intensities are summed.
    Unanalyzed,
}

/// The scattering geometry of RIXS: the outgoing photon leaves under
/// the `angle` from the direction `incoming` of the incident one. The
/// scattering plane holds `incoming` and, for linearly polarized
/// incident light, its polarization; otherwise the first transverse
/// vector of `incoming`. The `azimuth` turns the plane around the
/// incident direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// The direction of the incident photon, a unit vector.
    pub incoming: [f64; 3],

    /// The scattering angle, between `0` and `pi`.
    pub angle: f64,

    /// The azimuth of the scattering plane, in radians.
    pub azimuth: f64,

    /// The polarization of the outgoing photon that is counted.
    pub analysis: Analysis,
}

impl Geometry {
    /// The outgoing photon leaves along the incident direction, both
    /// transverse polarizations counted.
    pub fn headon(incoming: [f64; 3]) -> Geometry {
        Geometry {
            incoming,
            angle: 0.0,
            azimuth: 0.0,
            analysis: Analysis::Unanalyzed,
        }
    }

    /// The outgoing photon is scattered by `angle`, its `pi`
    /// polarization counted.
    pub fn pi(incoming: [f64; 3], angle: f64) -> Geometry {
        Geometry {
            incoming,
            angle,
            azimuth: 0.0,
            analysis: Analysis::Pi,
        }
    }

    /// The outgoing photon is scattered by `angle`, its `sigma`
    /// polarization counted.
    pub fn sigma(incoming: [f64; 3], angle: f64) -> Geometry {
        Geometry {
            incoming,
            angle,
            azimuth: 0.0,
            analysis: Analysis::Sigma,
        }
    }
}

/// A rotation of the local coordinate axes of the ion: `r[i][j]` is the
/// `i`-th component in the laboratory of its `j`-th axis, the columns
/// being the local axes in the laboratory frame, so that a vector `v`
/// of the laboratory reads `r^T v` in the local frame.
pub type Rotation = [[f64; 3]; 3];

/// The rotation of the local axes which make the `x_axis` and the
/// `y_axis` their first two: the first is normalized, the second is
/// made orthogonal to the first and normalized, the third is their
/// cross product.
///
/// # Errors
/// Returns `Error::InvalidInput` for a vector that is zero or not
/// finite, and for a `y_axis` parallel to the `x_axis`.
pub fn rotation(x_axis: [f64; 3], y_axis: [f64; 3]) -> Result<Rotation, Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("rotation: {what}"));
    let norm = dot(x_axis, x_axis).sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(refuse("the x axis is the zero vector or is not finite"));
    }
    let first = x_axis.map(|x| x / norm);
    let offset = dot(first, y_axis);
    let second = std::array::from_fn(|i| y_axis[i] - offset * first[i]);
    let norm = dot(second, second).sqrt();
    if !norm.is_finite() || norm <= 1e-12 * dot(y_axis, y_axis).sqrt() {
        return Err(refuse(
            "the y axis is zero, not finite or parallel to the x axis",
        ));
    }
    let second = second.map(|x| x / norm);
    let third = cross(first, second);
    Ok(std::array::from_fn(|i| [first[i], second[i], third[i]]))
}

/// The rotation of the Euler angles `alpha`, `beta` and `gamma` in the
/// convention `z - y - z` of the moving frame: the local axes start
/// along the laboratory ones and turn by `alpha` about the local `z`
/// axis, by `beta` about the new local `y` axis and by `gamma` about the
/// new local `z` axis. The columns of the matrix are the axes thus
/// turned: with `euler(0, pi / 2, 0)` the laboratory `x` axis reads as
/// the local `z` axis.
pub fn euler(alpha: f64, beta: f64, gamma: f64) -> Rotation {
    let about_z = |angle: f64| {
        let (sin, cos) = angle.sin_cos();
        [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
    };
    let (sin, cos) = beta.sin_cos();
    let about_y = [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]];
    times(&times(&about_z(alpha), &about_y), &about_z(gamma))
}

/// The light and its `direction` of propagation read in the frame of
/// the local axes turned by the `r`: the polarization of linear light,
/// the axis of circular light and the `direction` become `r^T v`. The
/// handedness of circular light stands, a rotation keeping the
/// orientation; isotropic light has no direction.
///
/// # Errors
/// Returns `Error::InvalidInput` if `r` is not a rotation: columns of
/// unit length, orthogonal, of determinant `1`, within `1e-12`.
pub fn rotated_light(
    light: &Light,
    direction: Option<[f64; 3]>,
    r: &Rotation,
) -> Result<(Light, Option<[f64; 3]>), Error> {
    check(r, "rotated_light")?;
    let light = match *light {
        Light::Linear { epsilon } => Light::Linear {
            epsilon: local(r, epsilon),
        },
        Light::Circular { handedness, axis } => Light::Circular {
            handedness,
            axis: local(r, axis),
        },
        Light::Isotropic => Light::Isotropic,
        Light::Unpolarized => Light::Unpolarized,
    };
    Ok((light, direction.map(|v| local(r, v))))
}

/// The light and the geometry of a scattering read in the frame of the
/// local axes turned by the `r`: the light as `rotated_light` gives it,
/// the incident direction as `r^T incoming`, the scattering angle and
/// the analysis unchanged. The scattering plane of linearly polarized
/// light is held by the polarization and turns with the light, so its
/// `azimuth` stands. Otherwise the plane is set by the first transverse
/// vector of the incident direction, a rule of the laboratory frame,
/// and the `azimuth` is taken again in the turned frame.
///
/// # Errors
/// Returns `Error::InvalidInput` if `r` is not a rotation, and for the
/// light that is not linearly polarized and does not travel along the
/// incident direction, by `transverse`.
pub fn rotated_scattering(
    light: &Light,
    geometry: &Geometry,
    r: &Rotation,
) -> Result<(Light, Geometry), Error> {
    check(r, "rotated_scattering")?;
    let incoming = geometry.incoming;
    // the reference vector of the scattering plane before the turn, as
    // `outgoing` takes it
    let first = match light {
        Light::Linear { epsilon } => *epsilon,
        Light::Circular { axis, .. } => transverse(*axis).0,
        _ => transverse(incoming).0,
    };
    let second = cross(incoming, first);
    let (sin, cos) = geometry.azimuth.sin_cos();
    let reference = std::array::from_fn(|i| cos * first[i] + sin * second[i]);
    let (light, _) = rotated_light(light, None, r)?;
    let (incoming, reference) = (local(r, incoming), local(r, reference));
    let azimuth = match light {
        Light::Linear { .. } => geometry.azimuth,
        _ => {
            let first = transverse(incoming).0;
            let second = cross(incoming, first);
            dot(reference, second).atan2(dot(reference, first))
        }
    };
    Ok((
        light,
        Geometry {
            incoming,
            angle: geometry.angle,
            azimuth,
            analysis: geometry.analysis,
        },
    ))
}

/// The vector `v` of the laboratory in the frame of the local axes,
/// `r^T v`.
fn local(r: &Rotation, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| r[i][j] * v[i]).sum())
}

/// The product of two matrices.
fn times(a: &Rotation, b: &Rotation) -> Rotation {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The matrix is a rotation: its columns are of unit length and
/// orthogonal, of determinant `1`, within the tolerance.
fn check(r: &Rotation, caller: &str) -> Result<(), Error> {
    let (a, b, c) = (
        std::array::from_fn(|i| r[i][0]),
        std::array::from_fn(|i| r[i][1]),
        std::array::from_fn(|i| r[i][2]),
    );
    let unit = |v: [f64; 3]| (dot(v, v) - 1.0).abs() <= TOLERANCE;
    let orthogonal = [(a, b), (a, c), (b, c)]
        .iter()
        .all(|(one, other)| dot(*one, *other).abs() <= TOLERANCE);
    let determinant = dot(a, cross(b, c));
    if !unit(a) || !unit(b) || !unit(c) || !orthogonal || (determinant - 1.0).abs() > TOLERANCE {
        return Err(Error::InvalidInput(format!(
            "{caller}: the matrix is not a rotation: orthonormal columns, determinant 1"
        )));
    }
    Ok(())
}

/// The angular momenta of the core shell and of the valence shell of
/// the `transition`.
fn shells(space: &Space, transition: &Transition) -> Result<(usize, usize), Error> {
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
        let count = modes.len();
        if !(2..=18).contains(&count) || count % 4 != 2 {
            return Err(Error::InvalidInput(format!(
                "transition: the {name} shell is `4 l + 2` spin orbitals of `l` at most 4, got {count} modes"
            )));
        }
    }
    if transition
        .valence
        .iter()
        .any(|id| transition.core.contains(id))
    {
        return Err(Error::InvalidInput(
            "transition: a core orbital is among the valence orbitals".to_owned(),
        ));
    }
    let (lc, lv) = (
        (transition.core.len() - 2) / 4,
        (transition.valence.len() - 2) / 4,
    );
    if matches!(transition.kind, TransitionKind::MagneticDipole { .. }) && lc != lv {
        return Err(Error::InvalidInput(format!(
            "transition: a magnetic dipole transition is within shells of one angular momentum, \
             core {lc} and valence {lv}"
        )));
    }
    Ok((lc, lv))
}

/// The dot product.
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The cross product.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The cross product `k x epsilon` of a real and a complex vector.
fn crossed(k: [f64; 3], epsilon: [Complex; 3]) -> [Complex; 3] {
    std::array::from_fn(|i| {
        epsilon[(i + 2) % 3].scale(k[(i + 1) % 3]) - epsilon[(i + 1) % 3].scale(k[(i + 2) % 3])
    })
}

/// Whether `v` is a unit vector.
fn unit(v: [f64; 3]) -> bool {
    (dot(v, v) - 1.0).abs() <= TOLERANCE
}

/// The transverse frame `(e_1, e_2)` of the unit vector `axis`, right
/// handed with it: `e_1` lies in the plane of the axis and `z`, or is
/// `x` when the axis is along `z`.
fn transverse(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut first = cross(axis, [0.0, 0.0, 1.0]);
    if dot(first, first) <= TOLERANCE {
        first = [1.0, 0.0, 0.0];
    }
    let norm = dot(first, first).sqrt();
    let first = first.map(|x| x / norm);
    (first, cross(axis, first))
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
    let (core, valence) = (real_order(lc), real_order(lv));
    // the spin orbital `2 a + s` carries the spin `s` on both sides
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
    epsilon: [Complex; 3],
    k: [f64; 3],
) -> Expr {
    let (radial, matrix) = match transition.kind {
        TransitionKind::Dipole { radial }
        | TransitionKind::Quadrupole { radial }
        | TransitionKind::Octupole { radial } => (radial, angular(transition, lc, lv, epsilon, k)),
        // the radial elements of the magnetic dipole are within its matrix
        TransitionKind::MagneticDipole { radial_l, radial_s } => {
            (1.0, magnetic(lc, crossed(k, epsilon), radial_l, radial_s))
        }
    };
    let mut terms = Vec::new();
    for (v, valence) in transition.valence.iter().enumerate() {
        for (c, core) in transition.core.iter().enumerate() {
            let value = matrix[v][c].scale(radial);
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
/// `direction` is the one given to `transition_operators`. A dipole
/// transition traveling nowhere takes `[0, 0, 1]`; a transition beyond
/// the dipole, named by `higher`, needs its direction and takes no
/// isotropic light.
fn channels(
    light: &Light,
    direction: Option<[f64; 3]>,
    higher: Option<&str>,
) -> Result<(Vec<[Complex; 3]>, [f64; 3]), Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("transition_operators: {what}"));
    if direction.is_some_and(|k| !unit(k)) {
        return Err(refuse("the direction is not a unit vector"));
    }
    Ok(match light {
        Light::Linear { epsilon } => {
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
        Light::Circular { handedness, axis } => {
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
        Light::Isotropic => {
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
        Light::Unpolarized => {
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
/// Returns `Error::InvalidInput` for a core or a valence shell that is
/// not a complete shell of fermions of `space`, a polarization, an axis
/// or a direction that is not a unit vector, a polarization that is not
/// transverse to the direction, a transition beyond the dipole without
/// its direction or under isotropic light, a magnetic dipole transition
/// between shells of different angular momenta, unpolarized light
/// without its direction, and a handedness that is not `+1` or `-1`.
pub fn transition_operators(
    space: &Space,
    transition: &Transition,
    light: &Light,
    direction: Option<[f64; 3]>,
) -> Result<Vec<Expr>, Error> {
    let (lc, lv) = shells(space, transition)?;
    let higher = match transition.kind {
        TransitionKind::Dipole { .. } => None,
        TransitionKind::Quadrupole { .. } => Some("a quadrupole transition"),
        TransitionKind::MagneticDipole { .. } => Some("a magnetic dipole transition"),
        TransitionKind::Octupole { .. } => Some("an octupole transition"),
    };
    let (polarizations, k) = channels(light, direction, higher)?;
    Ok(polarizations
        .iter()
        .map(|epsilon| absorption(transition, lc, lv, *epsilon, k))
        .collect())
}

/// The direction of the outgoing photon and its polarization channels,
/// unit vectors transverse to it: `sigma` perpendicular to the
/// scattering plane and `pi` in it.
fn outgoing(light: &Light, geometry: &Geometry) -> Result<([f64; 3], Vec<[f64; 3]>), Error> {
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
        Light::Linear { epsilon } => {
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
        Light::Circular { axis, .. } => {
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
        Analysis::Sigma => vec![sigma],
        Analysis::Pi => vec![pi],
        Analysis::Unanalyzed => vec![sigma, pi],
    };
    Ok((direction, polarizations))
}

/// The emission operators `D_out^dag` of the `transition` for the
/// outgoing photon of the `geometry`, one per polarization channel
/// counted: the outgoing direction and the `sigma` and `pi` polarizations
/// follow from the incident direction, the scattering angle and, for
/// linearly polarized incident light, its polarization. An emission
/// operator is the Hermitian conjugate of the absorption operator of
/// the outgoing polarization, `D_out^dag = sum_{vc} radial <v| T |c>^*
/// c_c^dag c_v`: the amplitude of the outgoing photon enters conjugated,
/// for a transition beyond the dipole with the outgoing direction in
/// place of the incident one.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of
/// `transition_operators` about the shells, among them a magnetic dipole
/// transition between shells of different angular momenta, for an
/// incident direction, a polarization or a scattering angle out of place.
pub fn outgoing_operators(
    space: &Space,
    transition: &Transition,
    incoming: &Light,
    geometry: Geometry,
) -> Result<Vec<Expr>, Error> {
    let (lc, lv) = shells(space, transition)?;
    let (direction, polarizations) = outgoing(incoming, &geometry)?;
    Ok(polarizations
        .iter()
        .map(|epsilon| absorption(transition, lc, lv, complex(*epsilon), direction).dagger())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Sector, Spin};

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
        light: &Light,
        direction: Option<[f64; 3]>,
    ) -> Vec<Vec<Vec<Complex>>> {
        transition_operators(space, transition, light, direction)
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
                Light::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Light::Linear {
                    epsilon: [FRAC_1_SQRT_2, FRAC_1_SQRT_2, 0.0],
                },
                Light::Circular {
                    handedness: 1,
                    axis: [0.0, 0.0, 1.0],
                },
                Light::Circular {
                    handedness: -1,
                    axis: [0.0, 0.0, 1.0],
                },
            ];
            for light in &lights {
                let found = operators(&space, &transition, light, Some([0.0, 0.0, 1.0]));
                assert_eq!(found.len(), 1);
                // the polarization vector the channel carries
                let epsilon = match light {
                    Light::Linear { epsilon } => complex(*epsilon),
                    Light::Circular { handedness, .. } => [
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
            let bare = transition_operators(&space, &transition, &lights[0], None);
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
                &Light::Linear {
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
            &Light::Linear {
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
            operators(&space, &transition, &Light::Linear { epsilon: e }, None).remove(0)
        };
        let isotropic = operators(&space, &transition, &Light::Isotropic, None);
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
            &Light::Unpolarized,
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
            &Light::Circular {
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

    /// The product of two matrices.
    fn product(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
        (0..a.len())
            .map(|i| {
                (0..b[0].len())
                    .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum::<Complex>())
                    .collect()
            })
            .collect()
    }

    /// The adjoint of the matrix.
    fn adjoint(a: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
        (0..a[0].len())
            .map(|i| (0..a.len()).map(|j| a[j][i].conj()).collect())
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
                &Light::Circular {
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
        let horizontal = Light::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let vertical = Light::Linear {
            epsilon: [0.0, 0.0, 1.0],
        };
        let (direction, polarizations) =
            outgoing(&horizontal, &Geometry::pi([0.0, 0.0, 1.0], PI / 2.0)).expect("pi");
        assert!((direction[0] - 1.0).abs() <= 1e-14 && direction[1].abs() <= 1e-14);
        assert_eq!(polarizations.len(), 1);
        assert!((polarizations[0][2] - 1.0).abs() <= 1e-14);
        let (direction, polarizations) =
            outgoing(&horizontal, &Geometry::sigma([0.0, 0.0, 1.0], PI / 2.0)).expect("sigma");
        assert!((direction[0] - 1.0).abs() <= 1e-14);
        assert_eq!(polarizations.len(), 1);
        assert!((polarizations[0][1] - 1.0).abs() <= 1e-14);
        let (direction, polarizations) =
            outgoing(&horizontal, &Geometry::headon([0.0, 0.0, 1.0])).expect("headon");
        assert!((direction[2] - 1.0).abs() <= 1e-14);
        assert_eq!(polarizations.len(), 2);
        for e in &polarizations {
            assert!(e[2].abs() <= 1e-14 && unit(*e));
        }
        // the plane is turned by the azimuth: the outgoing photon
        // leaves along `y`
        let turned = Geometry {
            azimuth: PI / 2.0,
            ..Geometry::pi([0.0, 0.0, 1.0], PI / 2.0)
        };
        let (direction, _) = outgoing(&horizontal, &turned).expect("azimuth");
        assert!(direction[0].abs() <= 1e-14 && (direction[1] - 1.0).abs() <= 1e-14);
        // `x` in, `z` polarized: the `x z` plane is seen from the side
        let (direction, polarizations) =
            outgoing(&vertical, &Geometry::pi([1.0, 0.0, 0.0], PI / 2.0)).expect("pi");
        assert!((direction[2] - 1.0).abs() <= 1e-14);
        assert!((polarizations[0][0] - 1.0).abs() <= 1e-14);
        // unpolarized light takes the first transverse vector of `z`,
        // which is `x`
        let (direction, _) = outgoing(
            &Light::Unpolarized,
            &Geometry::sigma([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("unpolarized");
        assert!((direction[0] - 1.0).abs() <= 1e-14);
        // refused: an incident polarization along the line of flight, a
        // direction that is not a unit vector, an angle beyond `pi`
        assert!(outgoing(&vertical, &Geometry::pi([0.0, 0.0, 1.0], PI / 2.0)).is_err());
        assert!(outgoing(&vertical, &Geometry::sigma([2.0, 0.0, 0.0], PI / 2.0)).is_err());
        assert!(outgoing(&vertical, &Geometry::sigma([1.0, 0.0, 0.0], -0.1)).is_err());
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
            &Light::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            Geometry::pi([0.0, 0.0, 1.0], PI / 2.0),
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
            &Light::Linear {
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
                Light::Linear {
                    epsilon: [2.0, 0.0, 0.0],
                },
                None,
                &transition,
            ),
            (
                Light::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([1.0, 0.0, 0.0]),
                &transition,
            ),
            (
                Light::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                Some([2.0, 0.0, 0.0]),
                &transition,
            ),
            (
                Light::Linear {
                    epsilon: [1.0, 0.0, 0.0],
                },
                None,
                &quadrupole,
            ),
            (Light::Isotropic, None, &quadrupole),
            (Light::Isotropic, Some(z), &transition),
            (Light::Unpolarized, None, &transition),
            (
                Light::Circular {
                    handedness: 0,
                    axis: z,
                },
                None,
                &transition,
            ),
            (
                Light::Circular {
                    handedness: 1,
                    axis: [2.0, 0.0, 0.0],
                },
                None,
                &transition,
            ),
            (
                Light::Circular {
                    handedness: 1,
                    axis: z,
                },
                Some([1.0, 0.0, 0.0]),
                &transition,
            ),
        ];
        for (light, direction, of) in &lights {
            assert!(
                refused(transition_operators(&space, of, light, *direction)),
                "{light:?}"
            );
        }
        // shells of another size, and outside a smaller space
        let short = Transition {
            core: transition.core[..3].to_vec(),
            ..transition.clone()
        };
        assert!(refused(transition_operators(
            &space,
            &short,
            &Light::Isotropic,
            None
        )));
        let (small, _) = model(0, 0, TransitionKind::Dipole { radial: 1.0 });
        assert!(refused(transition_operators(
            &small,
            &transition,
            &Light::Isotropic,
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
            let light = Light::Linear { epsilon };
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
            let light = Light::Linear { epsilon };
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
        let found =
            operators(&space, &transition, &Light::Linear { epsilon: y }, Some(x)).remove(0);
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
        let light = Light::Linear { epsilon: y };
        assert!(refused(transition_operators(
            &space,
            &wrong,
            &light,
            Some(x)
        )));
        assert!(refused(outgoing_operators(
            &space,
            &wrong,
            &light,
            Geometry::pi(x, 0.5)
        )));
        // without the direction, and under isotropic light
        let (small, magnetic) = model(1, 1, kind);
        let (wide, octupole) = model(3, 0, TransitionKind::Octupole { radial: 1.0 });
        for (space, transition, epsilon) in [(&small, &magnetic, y), (&wide, &octupole, x)] {
            let linear = Light::Linear { epsilon };
            assert!(refused(transition_operators(
                space, transition, &linear, None
            )));
            assert!(refused(transition_operators(
                space,
                transition,
                &Light::Isotropic,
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
        let linear = |epsilon| Light::Linear { epsilon };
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
                Geometry::pi([0.0, 0.0, 1.0], PI / 2.0),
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

    /// The columns of the matrix, its local axes in the laboratory.
    fn columns(r: &Rotation) -> ([f64; 3], [f64; 3], [f64; 3]) {
        (
            std::array::from_fn(|i| r[i][0]),
            std::array::from_fn(|i| r[i][1]),
            std::array::from_fn(|i| r[i][2]),
        )
    }

    /// Two vectors agree within rounding.
    fn near(a: [f64; 3], b: [f64; 3]) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() <= 1e-14, "{a:?} against {b:?}");
        }
    }

    /// The matrix is a rotation: orthonormal columns of determinant
    /// one.
    fn orthonormal(r: &Rotation) {
        let (a, b, c) = columns(r);
        for (one, other) in [(a, b), (a, c), (b, c)] {
            assert!(dot(one, other).abs() <= 1e-15, "{one:?} against {other:?}");
        }
        for v in [a, b, c] {
            assert!((dot(v, v) - 1.0).abs() <= 1e-15, "{v:?}");
        }
        assert!((dot(a, cross(b, c)) - 1.0).abs() <= 1e-15);
    }

    /// The rotation of two axes is orthonormal of determinant one and
    /// holds the first axis; zero and parallel axes are refused.
    #[test]
    fn the_rotation_of_two_axes_is_orthonormal() {
        let r = rotation([2.0, 0.0, 0.0], [1.0, 1.0, 0.0]).expect("rotation");
        assert_eq!(columns(&r).0, [1.0, 0.0, 0.0]);
        assert_eq!(columns(&r).1, [0.0, 1.0, 0.0]);
        assert_eq!(columns(&r).2, [0.0, 0.0, 1.0]);

        // the `x` axis is kept, the `y` one is made orthogonal to it
        let r = rotation([1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]).expect("rotation");
        orthonormal(&r);
        let (first, second, _) = columns(&r);
        near(first, [1.0, 2.0, 3.0].map(|x| x / 14.0f64.sqrt()));
        assert!(dot(first, second).abs() <= 1e-15);

        let refused = [
            ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [-3.0, 0.0, 0.0]),
            ([f64::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [f64::INFINITY, 0.0, 0.0]),
        ];
        for (x_axis, y_axis) in refused {
            assert!(
                matches!(rotation(x_axis, y_axis), Err(Error::InvalidInput(_))),
                "{x_axis:?} and {y_axis:?}"
            );
        }
    }

    /// The Euler angles turn the frame by `z`, `y` and `z`: the matrix
    /// is the rotation of its own columns, `euler(0, pi / 2, 0)` makes
    /// the laboratory `x` axis the local `z` axis, and a lone angle
    /// turns the axes about `z` by it.
    #[test]
    fn the_euler_angles_turn_z_y_z() {
        let angles = [
            (0.3, 0.0, 0.0),
            (0.0, 1.1, 0.0),
            (0.0, 0.0, -0.7),
            (0.3, 1.1, -0.7),
        ];
        for (alpha, beta, gamma) in angles {
            let r = euler(alpha, beta, gamma);
            orthonormal(&r);
            let (first, second, _) = columns(&r);
            let by_axes = rotation(first, second).expect("rotation");
            let (a, b, c) = columns(&by_axes);
            let (x, y, z) = columns(&r);
            near(a, x);
            near(b, y);
            near(c, z);
        }

        let r = euler(0.0, std::f64::consts::FRAC_PI_2, 0.0);
        near(local(&r, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
        near(local(&r, [0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        near(local(&r, [0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0]);

        let r = euler(1.0, 0.0, 0.0);
        near(columns(&r).0, [1.0f64.cos(), 1.0f64.sin(), 0.0]);
        near(
            local(&r, [1.0, 0.0, 0.0]),
            [1.0f64.cos(), -1.0f64.sin(), 0.0],
        );
    }

    /// The light read in the local frame: the polarization, the axis
    /// and the direction are `r^T v`, the handedness stands, and the
    /// isotropic light has nothing to turn.
    #[test]
    fn the_light_reads_in_the_local_frame() {
        let r = rotation([1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]).expect("rotation");
        let half = 0.5f64.sqrt();
        let linear = Light::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let (turned, direction) =
            rotated_light(&linear, Some([0.0, 1.0, 0.0]), &r).expect("turned");
        match turned {
            Light::Linear { epsilon } => near(epsilon, [half, -half, 0.0]),
            other => panic!("{other:?}"),
        }
        near(direction.expect("the direction"), [half, half, 0.0]);

        let circular = Light::Circular {
            handedness: 1,
            axis: [0.0, 0.0, 1.0],
        };
        let (turned, direction) = rotated_light(&circular, None, &r).expect("turned");
        match turned {
            Light::Circular { handedness, axis } => {
                assert_eq!(handedness, 1);
                near(axis, [0.0, 0.0, 1.0]);
            }
            other => panic!("{other:?}"),
        }
        assert!(direction.is_none());

        for light in [Light::Isotropic, Light::Unpolarized] {
            let (turned, direction) =
                rotated_light(&light, Some([1.0, 0.0, 0.0]), &r).expect("turned");
            assert_eq!(turned, light);
            near(direction.expect("the direction"), [half, -half, 0.0]);
        }
    }

    /// A scattering read in the local frame gives the outgoing photon
    /// and its polarizations turned by `r^T`, for linear, circular and
    /// unpolarized light, any azimuth and any analysis; the azimuth of
    /// linearly polarized light stands.
    #[test]
    fn the_scattering_reads_in_the_local_frame() {
        let r = rotation([1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]).expect("rotation");
        let incoming = [0.6, 0.0, -0.8];
        let lights = [
            Light::Linear {
                epsilon: [0.0, 1.0, 0.0],
            },
            Light::Circular {
                handedness: -1,
                axis: incoming,
            },
            Light::Unpolarized,
        ];
        for light in &lights {
            for azimuth in [0.0, 0.4, 2.9] {
                for analysis in [Analysis::Sigma, Analysis::Pi, Analysis::Unanalyzed] {
                    let geometry = Geometry {
                        incoming,
                        angle: 1.1,
                        azimuth,
                        analysis,
                    };
                    let (direction, polarizations) = outgoing(light, &geometry).expect("outgoing");
                    let (turned, geometry) =
                        rotated_scattering(light, &geometry, &r).expect("turned");
                    if matches!(light, Light::Linear { .. }) {
                        assert_eq!(geometry.azimuth, azimuth);
                    }
                    let (found, found_polarizations) =
                        outgoing(&turned, &geometry).expect("outgoing");
                    near(found, local(&r, direction));
                    assert_eq!(found_polarizations.len(), polarizations.len());
                    for (a, b) in found_polarizations.iter().zip(&polarizations) {
                        near(*a, local(&r, *b));
                    }
                }
            }
        }
    }

    /// A matrix that is no rotation is refused: scaled, reflected,
    /// sheared.
    #[test]
    fn a_matrix_that_is_no_rotation_is_refused() {
        let good = rotation([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).expect("rotation");
        let scaled = std::array::from_fn(|i| std::array::from_fn(|j| 1.000001 * good[i][j]));
        let reflected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
        let sheared = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for bad in [&scaled, &reflected, &sheared] {
            let light = Light::Linear {
                epsilon: [1.0, 0.0, 0.0],
            };
            assert!(
                matches!(
                    rotated_light(&light, None, bad),
                    Err(Error::InvalidInput(_))
                ),
                "{bad:?}"
            );
            let geometry = Geometry::headon([0.0, 0.0, -1.0]);
            assert!(
                matches!(
                    rotated_scattering(&light, &geometry, bad),
                    Err(Error::InvalidInput(_))
                ),
                "{bad:?}"
            );
        }
    }
}
