//
// Project : RustED (风荷)
// File    : src/sampling/estimate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a sampled estimate and its standard error
//

/// An estimate and its standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleEstimate {
    /// The estimate.
    pub mean: f64,

    /// The standard error, the sampling error of the start vectors: zero
    /// for `StartKind::Basis`. It does not cover the error of a Krylov
    /// dimension below the dimension of the block, nor the bias of the
    /// free recurrence of a block whose Krylov bases do not fit the budget.
    pub error: f64,
}
