//
// Project : RustED (风荷)
// File    : src/spectroscopy/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption and RIXS: the sectors, the transition
//           operators and the spectra
//

mod light;
mod resolvent;
mod rixs;
mod sectors;
mod transition;
mod vibronic;
mod xas;
mod xps;

pub use light::{
    Analyzer, Light, Rotation, ScatteringGeometry, euler, rotated_light, rotated_scattering,
    rotation,
};

pub use rixs::{RixsOpts, SpectralCurve2D};
pub use transition::{Transition, TransitionKind};
pub use vibronic::Phonon;
pub use xas::{SpectralCurve, Transient, XasOpts};
pub use xps::XpsOpts;

pub use resolvent::{rixs_lanczos, xas_lanczos};
pub use rixs::{rixs, rixs_transient};
pub use sectors::spectroscopy_sectors;
pub use transition::{outgoing_operators, transition_operators};
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::{xas, xas_transient};
pub use xps::xps;
