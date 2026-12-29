//
// Project : RustED (风荷)
// File    : src/bath/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the discretization of an impurity hybridization function
//           into a chain or a matrix bath
//

mod chain;
mod discretize;
mod matrix;

pub use chain::ChainBath;
pub use matrix::MatrixStarBath;

pub use chain::{fit_imtime, fit_matsubara};
pub use matrix::fit_matrix_matsubara;
