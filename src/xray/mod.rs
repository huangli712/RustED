//
// Project : RustED (风荷)
// File    : src/xray/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption, RIXS and XPS: the sectors, the transition
//           operators, the spectra and the spectra of a transient state
//

mod angular;
mod common;
mod light;
mod operators;
mod path;
mod rixs;
mod rixs_lanczos;
mod rixs_transient;
mod rotation;
mod sectors;
mod transient;
mod transition;
mod types;
mod vibronic;
mod xas;
mod xas_lanczos;
mod xas_transient;
mod xps;

pub use common::SpectralCurve;
pub use light::{FrameRotation, IncidentLight, PolarizationAnalyzer, ScatteringGeometry};

pub use rixs::SpectralCurve2D;
pub use transient::TransientState;
pub use transition::{Transition, TransitionKind, ValenceShell};
pub use types::RixsOpts;
pub use vibronic::CoreHolePhonon;
pub use xas::XasOpts;
pub use xps::XpsOpts;

pub use operators::{incoming_operators, outgoing_operators};
pub use rixs::rixs;
pub use rixs_lanczos::rixs_lanczos;
pub use rixs_transient::rixs_transient;
pub use rotation::{rotated_light, rotated_scattering, rotation_from_axes, rotation_zyz};
pub use sectors::spectroscopy_sectors;
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::xas;
pub use xas_lanczos::xas_lanczos;
pub use xas_transient::xas_transient;
pub use xps::{xps, xps_transient};
