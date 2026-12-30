//
// Project : RustED (风荷)
// File    : src/xray/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption, RIXS and XPS: the sectors, the transition
//           operators, the spectra and the spectra of a transient state
//

mod angular;
mod core_hole;
mod curves;
mod emission;
mod geometry;
mod lines;
mod operators;
mod rixs;
mod sectors;
mod transient;
mod transition;
mod validation;
mod vibronic;
mod width;
mod xas;
mod xps;

pub use curves::{SpectralCurve, SpectralCurve2D};
pub use geometry::{FrameRotation, IncidentLight, PolarizationAnalyzer, ScatteringGeometry};
pub use rixs::RixsOpts;
pub use transient::TransientState;
pub use transition::{Transition, TransitionKind, ValenceShell};
pub use vibronic::CoreHolePhonon;
pub use width::LineWidth;
pub use xas::XasOpts;
pub use xps::XpsOpts;

pub use geometry::{rotated_light, rotated_scattering, rotation_from_axes, rotation_zyz};
pub use operators::{incoming_operators, outgoing_operators};
pub use rixs::{rixs, rixs_lanczos, rixs_transient};
pub use sectors::spectroscopy_sectors;
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::{xas, xas_lanczos, xas_transient};
pub use xps::{xps, xps_transient};
