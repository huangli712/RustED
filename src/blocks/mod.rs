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
mod orbit;
mod orbit2d;
mod projection;

pub use block::BlockBasis;
pub use image::Parity;
pub use projection::Projection;

pub(crate) use image::ImageBasis;
pub(crate) use orbit::{Orbit, OrbitBasis, OrbitTables};
pub(crate) use orbit2d::{Orbit2, Orbit2Basis};
pub(crate) use projection::Kind;

pub(crate) use block::{check_block, check_blocks, check_sector};
pub(crate) use image::{columns, filled};
