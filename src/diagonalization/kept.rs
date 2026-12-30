//
// Project : RustED (风荷)
// File    : src/diagonalization/kept.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the eigenpairs of one block kept by a partial search
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;

/// The eigenpairs kept of one block, a Fock block or a projected one:
/// the lowest ones found by `diagonalize_lowest`, the thermally relevant
/// ones found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct PartialBlock {
    /// The block, a Fock block or a projected one.
    pub basis: BlockBasis,

    /// The eigenvalues found, ascending: fewer than asked for in a
    /// block of smaller dimension.
    pub evals: Vec<f64>,

    /// The eigenvectors in the basis of the block, of unit norm and
    /// orthogonal to each other, one per eigenvalue.
    pub evecs: Vec<Vec<Complex>>,

    /// The residual `|H v - theta v|` of every pair.
    pub residuals: Vec<f64>,

    /// Krylov iterations of the searches of the block, restarts included.
    pub iterations: usize,
}
