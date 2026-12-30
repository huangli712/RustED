//
// Project : RustED (风荷)
// File    : src/blocks/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bases of the blocks a symmetry cuts a Fock sector into: a
//           projection, the orbits of the translations and the images of an
//           involution
//

mod block;
mod decomposition;
mod entries;
mod layout;
mod orbit;
mod orbit_2d;
mod parity;
mod projection;
mod transform;

pub use block::BlockBasis;
pub use parity::Parity;
pub use projection::Projection;

pub(crate) use decomposition::BlockDecomposition;
pub(crate) use entries::BlockEntries;
pub(crate) use layout::BlockLayout;
pub(crate) use orbit::{Orbit, OrbitBasis, OrbitTables};
pub(crate) use orbit_2d::{Orbit2D, OrbitBasis2D};
pub(crate) use parity::ParityBasis;
pub(crate) use projection::ProjectionRepr;
pub(crate) use transform::Transform;

pub(crate) use transform::PARALLEL_ROWS;

pub(crate) use block::{check_block, check_blocks, check_sector};
pub(crate) use parity::{dense_of_columns, pairing_columns};
pub(crate) use transform::orbit_coefficient;
