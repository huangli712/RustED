//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/estimate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the kinds of the start vectors of the Krylov sampling and the
//           estimate it returns with its standard error
//
/// The start vectors of the finite-temperature Lanczos method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartKind {
    /// Pseudo-random unit vectors from the generator of the seed, of
    /// zero mean and the same covariance in every direction: the
    /// estimates carry their standard errors. `ftlm` draws them uniform
    /// in the cube and normalizes, `ltlm` and `canonical_tpq` take
    /// isotropic Gaussian ones.
    Random,

    /// The unit basis vectors of every block, in order: no sampling, the
    /// standard errors are zero and `samples` is ignored.
    Basis,
}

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
