//
// Project : RustED (风荷)
// File    : src/blocks/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bases of the blocks a symmetry cuts a Fock sector into: a
//           projection, the orbits of the translations and the images of an
//           involution
//

mod block;
mod image;
mod translation;
mod translation2d;

pub use block::{BlockBasis, Projection};
pub use image::Parity;
pub use translation::Translation;
pub use translation2d::Translation2d;

pub(crate) use block::Kind;
pub(crate) use image::ImageBasis;
pub(crate) use translation::{OrbitBasis, OrbitTables};
pub(crate) use translation2d::Orbit2Basis;

pub(crate) use image::{columns, filled};

#[cfg(test)]
pub(crate) use translation::Orbit;
