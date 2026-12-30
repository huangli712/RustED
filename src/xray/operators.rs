//
// Project : RustED (风荷)
// File    : src/xray/operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the absorption and emission operators of an X-ray
//           transition under light
//

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use std::array::from_fn;

use fir::complex::Complex;

use fir::geometry::{cross, dot, is_unit, transverse};

use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::xray::geometry::{IncidentLight, PolarizationAnalyzer, ScatteringGeometry};
use crate::xray::transition::{Transition, TransitionKind};

use crate::xray::geometry::TOLERANCE;

use crate::xray::geometry::{plane_reference, to_complex};
use crate::xray::multipole::absorption;
use crate::xray::transition::shells;

/// The polarizations of the `light` and the direction it travels along;
/// `direction` is the one given to `incoming_operators`. A dipole
/// transition traveling nowhere takes `[0, 0, 1]`; a transition beyond
/// the dipole, named by `higher`, needs its direction and takes no
/// isotropic light.
fn incoming_channels(
    light: &IncidentLight,
    direction: Option<[f64; 3]>,
    higher: Option<&str>,
) -> Result<(Vec<[Complex; 3]>, [f64; 3]), Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("incoming_operators: {what}"));
    if direction.is_some_and(|k| !is_unit(k, TOLERANCE)) {
        return Err(refuse("the direction is not a unit vector"));
    }
    Ok(match light {
        IncidentLight::Linear { epsilon } => {
            if !is_unit(*epsilon, TOLERANCE) {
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
                vec![to_complex(*epsilon)],
                direction.unwrap_or([0.0, 0.0, 1.0]),
            )
        }
        IncidentLight::Circular { handedness, axis } => {
            if handedness.abs() != 1 {
                return Err(refuse("the handedness is `+1` or `-1`"));
            }
            if !is_unit(*axis, TOLERANCE) {
                return Err(refuse("the axis is not a unit vector"));
            }
            if direction.is_some_and(|k| dot(*axis, k) < 1.0 - TOLERANCE) {
                return Err(refuse("the direction is not the axis"));
            }
            let (first, second) = transverse(*axis);
            let h = f64::from(*handedness);
            (
                vec![from_fn(|i| {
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
                    to_complex([1.0, 0.0, 0.0]),
                    to_complex([0.0, 1.0, 0.0]),
                    to_complex([0.0, 0.0, 1.0]),
                ],
                [0.0, 0.0, 1.0],
            )
        }
        IncidentLight::Unpolarized => {
            let Some(k) = direction else {
                return Err(refuse("unpolarized light needs the direction"));
            };
            let (first, second) = transverse(k);
            (vec![to_complex(first), to_complex(second)], k)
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
    let (polarizations, k) = incoming_channels(light, direction, higher)?;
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
pub(super) fn outgoing_channels(
    light: &IncidentLight,
    geometry: &ScatteringGeometry,
) -> Result<([f64; 3], Vec<[Complex; 3]>), Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("outgoing_operators: {what}"));
    let incoming = geometry.incoming;
    if !is_unit(incoming, TOLERANCE) {
        return Err(refuse("the incident direction is not a unit vector"));
    }
    if !geometry.angle.is_finite() || !(0.0..=PI).contains(&geometry.angle) {
        return Err(refuse("the scattering angle lies between 0 and pi"));
    }
    if !geometry.azimuth.is_finite() {
        return Err(refuse("the azimuth is not finite"));
    }
    // the polarization of the incident light is judged before the
    // reference vector of the scattering plane is taken from it
    match light {
        IncidentLight::Linear { epsilon } => {
            if !is_unit(*epsilon, TOLERANCE) {
                return Err(refuse("the incident polarization is not a unit vector"));
            }
            if dot(*epsilon, incoming).abs() > TOLERANCE {
                return Err(refuse(
                    "the incident polarization is not transverse to the incident direction",
                ));
            }
        }
        IncidentLight::Circular { axis, .. }
            if !is_unit(*axis, TOLERANCE) || dot(*axis, incoming).abs() < 1.0 - TOLERANCE =>
        {
            return Err(refuse(
                "the circular light does not travel along the incident direction",
            ));
        }
        _ => {}
    }
    let first = plane_reference(light, incoming);
    let mut reference = first;
    let second = cross(incoming, reference);
    // the azimuth turns the plane around the incident direction
    let (sin, cos) = geometry.azimuth.sin_cos();
    for i in 0..3 {
        reference[i] = cos * first[i] + sin * second[i];
    }
    let sigma = cross(incoming, reference);
    let (sin, cos) = geometry.angle.sin_cos();
    let direction = from_fn(|i| cos * incoming[i] + sin * reference[i]);
    let pi = cross(direction, sigma);
    let polarizations = match geometry.analysis {
        PolarizationAnalyzer::Sigma => vec![to_complex(sigma)],
        PolarizationAnalyzer::Pi => vec![to_complex(pi)],
        PolarizationAnalyzer::Unanalyzed => vec![to_complex(sigma), to_complex(pi)],
        PolarizationAnalyzer::Circular { handedness } => {
            if !matches!(handedness, 1 | -1) {
                return Err(refuse("the handedness is `+1` or `-1`"));
            }
            // `(sigma + i h pi) / sqrt(2)`, the frame being right-handed
            vec![from_fn(|i| {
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
    let (direction, polarizations) = outgoing_channels(incoming, &geometry)?;
    Ok(polarizations
        .iter()
        .map(|epsilon| absorption(transition, lc, lv, &harmonics, *epsilon, direction).dagger())
        .collect())
}
