//
// Project : RustED (风荷)
// File    : src/spectroscopy/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption and RIXS: the sectors, the transition
//           operators, the spectra and the spectra of a transient state
//

mod common;
mod light;
mod resolvent_absorption;
mod resolvent_emission;
mod rixs;
mod sectors;
mod transient;
mod transition;
mod vibronic;
mod xas;
mod xps;

pub use common::SpectralCurve;
pub use light::{
    FrameRotation, IncidentLight, PolarizationAnalyzer, ScatteringGeometry, rotated_light,
    rotated_scattering, rotation_from_axes, rotation_zyz,
};

pub use rixs::{RixsOpts, SpectralCurve2D};
pub use transient::TransientState;
pub use transition::{Transition, TransitionKind};
pub use vibronic::CoreHolePhonon;
pub use xas::XasOpts;
pub use xps::XpsOpts;

pub use resolvent_absorption::xas_lanczos;
pub use resolvent_emission::rixs_lanczos;
pub use rixs::rixs;
pub use sectors::spectroscopy_sectors;
pub use transient::{rixs_transient, xas_transient};
pub use transition::{incoming_operators, outgoing_operators};
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::xas;
pub use xps::xps;
