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
mod xas;

pub use rixs::{RixsOpts, Spectrum2D};
pub use transition::{Analysis, Geometry, Light, Transition, TransitionKind};
pub use xas::{Spectrum, Transient, XasOpts};

pub use resolvent::{rixs_lanczos, xas_lanczos};
pub use rixs::{rixs, rixs_transient};
pub use sectors::spectroscopy_sectors;
pub use transition::{outgoing_operators, transition_operators};
pub use xas::{xas, xas_transient};
