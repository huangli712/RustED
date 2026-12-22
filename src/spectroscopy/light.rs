//
// Project : RustED (风荷)
// File    : src/spectroscopy/light.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the light and the geometry of an X-ray transition, and the
//           rotations of the polarization and of the local axes
//

use crate::error::Error;

/// A deviation of at most this amount is rounding.
pub(super) const TOLERANCE: f64 = 1e-12;

/// A rotation of the local coordinate axes of the ion: `r[i][j]` is the
/// `i`-th component in the laboratory of its `j`-th axis, the columns
/// being the local axes in the laboratory frame, so that a vector `v`
/// of the laboratory reads `r^T v` in the local frame.
pub type FrameRotation = [[f64; 3]; 3];

/// The light incident on the sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IncidentLight {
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
    /// `incoming_operators`: the average over the two linear
    /// polarizations transverse to it.
    Unpolarized,
}

/// The polarization of the outgoing photon that is counted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PolarizationAnalyzer {
    /// Linear, perpendicular to the scattering plane.
    Sigma,

    /// Linear, in the scattering plane.
    Pi,

    /// Circular, of the polarization `(sigma + i handedness pi) /
    /// sqrt(2)` in the frame `(sigma, pi)` of the outgoing direction,
    /// a right-handed one with it: the rule of `IncidentLight::Circular`
    /// with the outgoing direction as the axis, the handedness `+1`
    /// raising the magnetic number of the electron by one.
    Circular {
        /// `+1` or `-1`.
        handedness: i8,
    },

    /// Both linear channels; the intensities are summed, the same as
    /// those of the two circular ones.
    Unanalyzed,
}

/// The scattering geometry of RIXS: the outgoing photon leaves under
/// the `angle` from the direction `incoming` of the incident one. The
/// scattering plane holds `incoming` and, for linearly polarized
/// incident light, its polarization; otherwise the first transverse
/// vector of `incoming`. The `azimuth` turns the plane around the
/// incident direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatteringGeometry {
    /// The direction of the incident photon, a unit vector.
    pub incoming: [f64; 3],

    /// The scattering angle, between `0` and `pi`.
    pub angle: f64,

    /// The azimuth of the scattering plane, in radians.
    pub azimuth: f64,

    /// The polarization of the outgoing photon that is counted.
    pub analysis: PolarizationAnalyzer,
}

impl ScatteringGeometry {
    /// The outgoing photon leaves along the incident direction, both
    /// transverse polarizations counted.
    pub fn headon(incoming: [f64; 3]) -> ScatteringGeometry {
        ScatteringGeometry {
            incoming,
            angle: 0.0,
            azimuth: 0.0,
            analysis: PolarizationAnalyzer::Unanalyzed,
        }
    }

    /// The outgoing photon is scattered by `angle`, its `pi`
    /// polarization counted.
    pub fn pi(incoming: [f64; 3], angle: f64) -> ScatteringGeometry {
        ScatteringGeometry {
            incoming,
            angle,
            azimuth: 0.0,
            analysis: PolarizationAnalyzer::Pi,
        }
    }

    /// The outgoing photon is scattered by `angle`, its `sigma`
    /// polarization counted.
    pub fn sigma(incoming: [f64; 3], angle: f64) -> ScatteringGeometry {
        ScatteringGeometry {
            incoming,
            angle,
            azimuth: 0.0,
            analysis: PolarizationAnalyzer::Sigma,
        }
    }

    /// The outgoing photon is scattered by `angle`, its circular
    /// polarization of the `handedness` counted.
    pub fn circular(incoming: [f64; 3], angle: f64, handedness: i8) -> ScatteringGeometry {
        ScatteringGeometry {
            incoming,
            angle,
            azimuth: 0.0,
            analysis: PolarizationAnalyzer::Circular { handedness },
        }
    }
}

/// The rotation of the local axes which make the `x_axis` and the
/// `y_axis` their first two: the first is normalized, the second is
/// made orthogonal to the first and normalized, the third is their
/// cross product.
///
/// # Errors
/// Returns `Error::InvalidInput` for a vector that is zero or not
/// finite, and for a `y_axis` parallel to the `x_axis`.
pub fn rotation_from_axes(x_axis: [f64; 3], y_axis: [f64; 3]) -> Result<FrameRotation, Error> {
    let refuse = |what: &str| Error::InvalidInput(format!("rotation_from_axes: {what}"));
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
/// turned: with `rotation_zyz(0, pi / 2, 0)` the laboratory `x` axis reads as
/// the local `z` axis.
pub fn rotation_zyz(alpha: f64, beta: f64, gamma: f64) -> FrameRotation {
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
    light: &IncidentLight,
    direction: Option<[f64; 3]>,
    r: &FrameRotation,
) -> Result<(IncidentLight, Option<[f64; 3]>), Error> {
    check(r, "rotated_light")?;
    let light = match *light {
        IncidentLight::Linear { epsilon } => IncidentLight::Linear {
            epsilon: local(r, epsilon),
        },
        IncidentLight::Circular { handedness, axis } => IncidentLight::Circular {
            handedness,
            axis: local(r, axis),
        },
        IncidentLight::Isotropic => IncidentLight::Isotropic,
        IncidentLight::Unpolarized => IncidentLight::Unpolarized,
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
/// Returns `Error::InvalidInput` if `r` is not a rotation. The light
/// and the geometry are taken as they are: `outgoing_operators`
/// refuses a light that does not travel along the incident direction.
pub fn rotated_scattering(
    light: &IncidentLight,
    geometry: &ScatteringGeometry,
    r: &FrameRotation,
) -> Result<(IncidentLight, ScatteringGeometry), Error> {
    check(r, "rotated_scattering")?;
    let incoming = geometry.incoming;
    // the reference vector of the scattering plane before the turn, as
    // `outgoing` takes it
    let first = match light {
        IncidentLight::Linear { epsilon } => *epsilon,
        IncidentLight::Circular { axis, .. } => transverse(*axis).0,
        _ => transverse(incoming).0,
    };
    let second = cross(incoming, first);
    let (sin, cos) = geometry.azimuth.sin_cos();
    let reference = std::array::from_fn(|i| cos * first[i] + sin * second[i]);
    let (light, _) = rotated_light(light, None, r)?;
    let (incoming, reference) = (local(r, incoming), local(r, reference));
    let azimuth = match light {
        IncidentLight::Linear { .. } => geometry.azimuth,
        _ => {
            let first = transverse(incoming).0;
            let second = cross(incoming, first);
            dot(reference, second).atan2(dot(reference, first))
        }
    };
    Ok((
        light,
        ScatteringGeometry {
            incoming,
            angle: geometry.angle,
            azimuth,
            analysis: geometry.analysis,
        },
    ))
}

/// The vector `v` of the laboratory in the frame of the local axes,
/// `r^T v`.
fn local(r: &FrameRotation, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|j| (0..3).map(|i| r[i][j] * v[i]).sum())
}

/// The product of two matrices.
fn times(a: &FrameRotation, b: &FrameRotation) -> FrameRotation {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// The matrix is a rotation: its columns are of unit length and
/// orthogonal, of determinant `1`, within the tolerance.
fn check(r: &FrameRotation, caller: &str) -> Result<(), Error> {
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

/// The dot product.
pub(super) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The cross product.
pub(super) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Whether `v` is a unit vector.
pub(super) fn unit(v: [f64; 3]) -> bool {
    (dot(v, v) - 1.0).abs() <= TOLERANCE
}

/// The transverse frame `(e_1, e_2)` of the unit vector `axis`, right
/// handed with it: `e_1` lies in the plane of the axis and `z`, or is
/// `x` when the axis is along `z`.
pub(super) fn transverse(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut first = cross(axis, [0.0, 0.0, 1.0]);
    if dot(first, first) <= TOLERANCE {
        first = [1.0, 0.0, 0.0];
    }
    let norm = dot(first, first).sqrt();
    let first = first.map(|x| x / norm);
    (first, cross(axis, first))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::testing::is_close;

    use super::super::transition::outgoing;

    /// The columns of the matrix, its local axes in the laboratory.
    fn columns(r: &FrameRotation) -> ([f64; 3], [f64; 3], [f64; 3]) {
        (
            std::array::from_fn(|i| r[i][0]),
            std::array::from_fn(|i| r[i][1]),
            std::array::from_fn(|i| r[i][2]),
        )
    }

    /// Two vectors agree within rounding.
    fn near(a: [f64; 3], b: [f64; 3]) {
        for i in 0..3 {
            assert!(is_close(a[i], b[i], 1e-14, 0.0), "{a:?} against {b:?}");
        }
    }

    /// The real part of a polarization.
    fn real(v: [Complex; 3]) -> [f64; 3] {
        std::array::from_fn(|i| v[i].re)
    }

    /// The imaginary part of a polarization.
    fn imaginary(v: [Complex; 3]) -> [f64; 3] {
        std::array::from_fn(|i| v[i].im)
    }

    /// The matrix is a rotation: orthonormal columns of determinant
    /// one.
    fn orthonormal(r: &FrameRotation) {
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
        let r = rotation_from_axes([2.0, 0.0, 0.0], [1.0, 1.0, 0.0]).expect("rotation");
        assert_eq!(columns(&r).0, [1.0, 0.0, 0.0]);
        assert_eq!(columns(&r).1, [0.0, 1.0, 0.0]);
        assert_eq!(columns(&r).2, [0.0, 0.0, 1.0]);

        // the `x` axis is kept, the `y` one is made orthogonal to it
        let r = rotation_from_axes([1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]).expect("rotation");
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
                matches!(
                    rotation_from_axes(x_axis, y_axis),
                    Err(Error::InvalidInput(_))
                ),
                "{x_axis:?} and {y_axis:?}"
            );
        }
    }

    /// The Euler angles turn the frame by `z`, `y` and `z`: the matrix
    /// is the rotation of its own columns, `rotation_zyz(0, pi / 2, 0)` makes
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
            let r = rotation_zyz(alpha, beta, gamma);
            orthonormal(&r);
            let (first, second, _) = columns(&r);
            let by_axes = rotation_from_axes(first, second).expect("rotation");
            let (a, b, c) = columns(&by_axes);
            let (x, y, z) = columns(&r);
            near(a, x);
            near(b, y);
            near(c, z);
        }

        let r = rotation_zyz(0.0, std::f64::consts::FRAC_PI_2, 0.0);
        near(local(&r, [1.0, 0.0, 0.0]), [0.0, 0.0, 1.0]);
        near(local(&r, [0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        near(local(&r, [0.0, 0.0, 1.0]), [-1.0, 0.0, 0.0]);

        let r = rotation_zyz(1.0, 0.0, 0.0);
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
        let r = rotation_from_axes([1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]).expect("rotation");
        let half = 0.5f64.sqrt();
        let linear = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let (turned, direction) =
            rotated_light(&linear, Some([0.0, 1.0, 0.0]), &r).expect("turned");
        match turned {
            IncidentLight::Linear { epsilon } => near(epsilon, [half, -half, 0.0]),
            other => panic!("{other:?}"),
        }
        near(direction.expect("the direction"), [half, half, 0.0]);

        let circular = IncidentLight::Circular {
            handedness: 1,
            axis: [0.0, 0.0, 1.0],
        };
        let (turned, direction) = rotated_light(&circular, None, &r).expect("turned");
        match turned {
            IncidentLight::Circular { handedness, axis } => {
                assert_eq!(handedness, 1);
                near(axis, [0.0, 0.0, 1.0]);
            }
            other => panic!("{other:?}"),
        }
        assert!(direction.is_none());

        for light in [IncidentLight::Isotropic, IncidentLight::Unpolarized] {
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
        let r = rotation_from_axes([1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]).expect("rotation");
        let incoming = [0.6, 0.0, -0.8];
        let lights = [
            IncidentLight::Linear {
                epsilon: [0.0, 1.0, 0.0],
            },
            IncidentLight::Circular {
                handedness: -1,
                axis: incoming,
            },
            IncidentLight::Unpolarized,
        ];
        for light in &lights {
            for azimuth in [0.0, 0.4, 2.9] {
                for analysis in [
                    PolarizationAnalyzer::Sigma,
                    PolarizationAnalyzer::Pi,
                    PolarizationAnalyzer::Unanalyzed,
                    PolarizationAnalyzer::Circular { handedness: 1 },
                    PolarizationAnalyzer::Circular { handedness: -1 },
                ] {
                    let geometry = ScatteringGeometry {
                        incoming,
                        angle: 1.1,
                        azimuth,
                        analysis,
                    };
                    let (direction, polarizations) = outgoing(light, &geometry).expect("outgoing");
                    let (turned, geometry) =
                        rotated_scattering(light, &geometry, &r).expect("turned");
                    if matches!(light, IncidentLight::Linear { .. }) {
                        assert_eq!(geometry.azimuth, azimuth);
                    }
                    let (found, found_polarizations) =
                        outgoing(&turned, &geometry).expect("outgoing");
                    near(found, local(&r, direction));
                    assert_eq!(found_polarizations.len(), polarizations.len());
                    for (a, b) in found_polarizations.iter().zip(&polarizations) {
                        near(real(*a), local(&r, real(*b)));
                        near(imaginary(*a), local(&r, imaginary(*b)));
                    }
                }
            }
        }
    }

    /// A matrix that is no rotation is refused: scaled, reflected,
    /// sheared.
    #[test]
    fn a_matrix_that_is_no_rotation_is_refused() {
        let good = rotation_from_axes([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).expect("rotation");
        let scaled = std::array::from_fn(|i| std::array::from_fn(|j| 1.000001 * good[i][j]));
        let reflected = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
        let sheared = [[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for bad in [&scaled, &reflected, &sheared] {
            let light = IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            };
            assert!(
                matches!(
                    rotated_light(&light, None, bad),
                    Err(Error::InvalidInput(_))
                ),
                "{bad:?}"
            );
            let geometry = ScatteringGeometry::headon([0.0, 0.0, -1.0]);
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
