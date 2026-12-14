//
// Project : RustED (风荷)
// File    : src/bath/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity: the discretization of a
//           hybridization function, its fits, its Nambu form and its symmetries
//

mod bath_discretize;
mod bath_fit;
mod bath_nambu;
mod bath_nambu_fit;
mod bath_nambu_residues;
mod bath_symmetry;
mod star;

pub use star::{Bath, MatrixBath};

pub use bath_fit::{BathFit, BathFitOpts, FitStatus};
pub use bath_symmetry::{BathGroupAction, BathPermutation};

pub use bath_discretize::{fit_imtime, fit_matrix, fit_matsubara};
pub use bath_fit::{fit_star, refine_star};
pub use bath_symmetry::{break_bath_symmetry, symmetrize_bath};

pub(crate) use bath_nambu::MERGE;

pub(crate) use star::chain;

pub(crate) use bath_nambu::{check, couplings, delta};
pub(crate) use bath_nambu_fit::fit;
