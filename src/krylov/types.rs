//
// Project : RustED (风荷)
// File    : src/krylov/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options of the Krylov methods
//

use crate::budget::VECTOR_BUDGET;

/// The options of the resolvent.
#[derive(Clone, Copy, Debug)]
pub struct ResolventOpts {
    /// The largest number of Krylov vectors, the dimension of the space
    /// at most. `0` leaves it to the budget: the basis doubles from `8`
    /// vectors up to what the budget holds.
    pub krylov: usize,

    /// The relative error a solution is certified to: the bound of its
    /// error, its residual over `|Im z|`, is at most this times the norm
    /// of the solution.
    pub tolerance: f64,

    /// The bytes the Krylov basis may take, one vector of `dim` complex
    /// numbers, `16 dim` bytes, per Krylov vector.
    pub budget: usize,
}

impl Default for ResolventOpts {
    /// A `krylov` of `0`, a `tolerance` of `1e-10` and the `VECTOR_BUDGET`.
    fn default() -> Self {
        ResolventOpts {
            krylov: 0,
            tolerance: 1e-10,
            budget: VECTOR_BUDGET,
        }
    }
}
