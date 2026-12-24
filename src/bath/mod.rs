//
// Project : RustED (风荷)
// File    : src/bath/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the star bath of an impurity: the discretization of a
//           hybridization function
//

mod chain;
mod discretize;
mod matrix;
mod star;

pub use matrix::MatrixBath;
pub use star::Bath;

pub use discretize::{fit_imtime, fit_matrix, fit_matsubara};
