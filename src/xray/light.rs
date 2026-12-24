//
// Project : RustED (风荷)
// File    : src/xray/light.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the light and the scattering geometry of an X-ray transition
//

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
