//
// Project : RustED (风荷)
// File    : src/spectroscopy/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : X-ray absorption and RIXS: the sectors, the transition
//           operators and the spectra
//

mod resolvent;
mod rixs;
mod sectors;
mod transition;
mod vibronic;
mod xas;
mod xps;

pub use rixs::{RixsOpts, Spectrum2D};
pub use transition::{Analysis, Geometry, Light, Rotation, Transition, TransitionKind};
pub use vibronic::Phonon;
pub use xas::{Spectrum, Transient, XasOpts};
pub use xps::XpsOpts;

pub use resolvent::{rixs_lanczos, xas_lanczos};
pub use rixs::{rixs, rixs_transient};
pub use sectors::spectroscopy_sectors;
pub use transition::{
    euler, outgoing_operators, rotated_light, rotated_scattering, rotation, transition_operators,
};
pub use vibronic::{franck_condon, xas_vibronic};
pub use xas::{xas, xas_transient};
pub use xps::xps;
