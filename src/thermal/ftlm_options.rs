//
// Project : RustED (风荷)
// File    : src/thermal/ftlm_options.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options of the finite-temperature Lanczos method
//

use crate::sampling::StartKind;

use crate::budget::VECTOR_BUDGET;

/// The options of the finite-temperature Lanczos method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FtlmOpts {
    /// Start vectors per block, ignored for `StartKind::Basis`: at least two
    /// for `StartKind::Random`, whose standard errors need them.
    pub samples: usize,

    /// Largest Krylov dimension per start vector, the dimension of the
    /// block at most: the exponentials of the Hamiltonian are exact for
    /// the dimension on the path that keeps the Krylov bases.
    pub krylov: usize,

    /// The start vectors.
    pub start: StartKind,

    /// Seed of the pseudo-random generator of `StartKind::Random`.
    pub seed: u64,

    /// Largest memory, in bytes, of the working vectors of the start
    /// vectors handled at the same time: the Krylov bases are kept when
    /// they fit, otherwise the three-term recurrence without them is used.
    pub budget: usize,
}

impl Default for FtlmOpts {
    fn default() -> Self {
        Self {
            samples: 100,
            krylov: 200,
            start: StartKind::Random,
            seed: 0x2545_F491_4F6C_DD1D,
            budget: VECTOR_BUDGET,
        }
    }
}
