//
// Project : RustED (风荷)
// File    : src/symmetry/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : symmetries of the Hamiltonian: involutions with their
//           parity projections, the translations, the automatic
//           partition, the SU(2) coupled basis, the point group, the
//           Kramers partners of the eigenstates and the supported
//           combinations of the methods
//

mod autopartition;
mod combinations;
mod invariance;
mod kramers;
mod point_group;
mod registry;
mod su2;
mod su2_coupling;
mod su2_reduced;
mod sun;
mod time_reversal;
mod translation;
mod translation2d;
mod z2;

pub use autopartition::{FockPartition, PartitionOpts};
pub use kramers::KramersPartners;
pub use point_group::{DihedralGroup, DihedralIrrep};
pub use registry::{CombinationStatus, SupportedCombination, Symmetries, SymmetryMethod};
pub use su2::{Su2, Su2Member, Su2Unit};
pub use sun::{SuN, SuNMember, SuNOrbital};
pub use time_reversal::TimeReversal;
pub use translation::Translation;
pub use translation2d::Translation2D;
pub use z2::Z2;

pub use registry::SYMMETRY_COMBINATIONS;

pub use autopartition::{autopartition, connected_components, zigzag};
pub use combinations::build_blocks;
pub use invariance::check_block_invariance;
pub use kramers::kramers_partners;
pub use registry::lookup_symmetry_combination;
pub use z2::{particle_hole, spin_inversion};
