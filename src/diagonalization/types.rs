//
// Project : RustED (风荷)
// File    : src/diagonalization/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options of the diagonalization
//

use crate::budget::DENSE_BUDGET;

/// Options of a diagonalization.
#[derive(Clone, Copy, Debug)]
pub struct DiagOpts {
    /// Maximal size of the dense matrix of one block, and of the
    /// working memory of one round of blocks (five dense matrices per
    /// block), in bytes.
    pub budget: usize,

    /// Whether the dense blocks are diagonalized in parallel, and the
    /// rows of every eigendecomposition shared among the threads. The
    /// feature `parallel` is needed for it: without the feature the
    /// blocks are diagonalized one after the other, on one thread each,
    /// whatever the flag says.
    pub parallel: bool,
}

impl Default for DiagOpts {
    /// The default budget of 2 GiB, the dense blocks
    /// diagonalized in parallel with the feature `parallel`.
    fn default() -> DiagOpts {
        DiagOpts {
            budget: DENSE_BUDGET,
            parallel: cfg!(feature = "parallel"),
        }
    }
}
