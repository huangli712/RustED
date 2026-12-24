//
// Project : RustED (风荷)
// File    : src/xray/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption, RIXS and XPS: the sectors, the transition
//           operators, the spectra and the spectra of a transient state
//

mod common;
mod light;
mod rixs;
mod rixs_lanczos;
mod sectors;
mod transient;
mod transition;
mod vibronic;
mod xas;
mod xas_lanczos;
mod xps;

pub use common::SpectralCurve;
pub use light::{
    FrameRotation, IncidentLight, PolarizationAnalyzer, ScatteringGeometry, rotated_light,
    rotated_scattering, rotation_from_axes, rotation_zyz,
};

pub use rixs::{RixsOpts, SpectralCurve2D};
pub use transient::TransientState;
pub use transition::{Transition, TransitionKind, ValenceShell};
pub use vibronic::CoreHolePhonon;
pub use xas::XasOpts;
pub use xps::XpsOpts;

pub use rixs::rixs;
pub use rixs_lanczos::rixs_lanczos;
pub use sectors::spectroscopy_sectors;
pub use transient::{rixs_transient, xas_transient};
pub use transition::{incoming_operators, outgoing_operators};
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::xas;
pub use xas_lanczos::xas_lanczos;
pub use xps::{xps, xps_transient};
