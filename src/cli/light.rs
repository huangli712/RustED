//
// Project : RustED (风荷)
// File    : src/cli/light.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the light and the spectra requested on the command line
//           for an X-ray preset: the polarization channels averaged
//

use crate::cli::presets::Preset;
use rusted::diagonalization::Diagonalized;
use rusted::thermal::ThermalState;
use rusted::xray::{IncidentLight, RixsOpts, ScatteringGeometry, XasOpts};

use rusted::xray::{incoming_operators, outgoing_operators, rixs, xas};

/// The direction of the incident photon.
pub(super) const K_IN: [f64; 3] = [0.0, 0.0, -1.0];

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
