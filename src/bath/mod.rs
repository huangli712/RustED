//
// Project : RustED (风荷)
// File    : src/bath/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity: the discretization of a
//           hybridization function, its fits, its Nambu form and its symmetries
//

mod discretize;
mod fit;
mod matrix_bath;
mod nambu;
mod nambu_fit;
mod nambu_residues;
mod star;
mod star_symmetry;

pub use matrix_bath::MatrixBath;
pub use star::Bath;

pub use fit::{BathFit, BathFitOpts, FitStatus};
pub use star_symmetry::{BathGroupAction, BathPermutation};

pub use discretize::{fit_imtime, fit_matrix, fit_matsubara};
pub use fit::{fit_star, refine_star};
pub use star_symmetry::{break_bath_symmetry, symmetrize_bath};

pub(crate) use nambu::MERGE;

pub(crate) use star::chain;

pub(crate) use nambu::{check, couplings, delta};
pub(crate) use nambu_fit::fit;
