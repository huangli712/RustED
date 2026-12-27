//
// Project : RustED (风荷)
// File    : src/diagonalization/partial_types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : low-energy eigenpairs and the ground subspace
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;

/// The lowest eigenpairs of one Fock block.
#[derive(Clone, Debug)]
pub struct PartialBlock {
    /// The Fock block.
    pub basis: BlockBasis,

    /// The eigenvalues found, ascending: fewer than asked for in a
    /// block of smaller dimension.
    pub evals: Vec<f64>,

    /// The eigenvectors in the basis of the block, of unit norm and
    /// orthogonal to each other, one per eigenvalue.
    pub evecs: Vec<Vec<Complex>>,

    /// The residual `|H v - theta v|` of every pair.
    pub residuals: Vec<f64>,

    /// Krylov iterations of the block, restarts included.
    pub iterations: usize,
}

/// The ground level of a partial spectrum.
#[derive(Clone, Debug)]
pub struct GroundSubspace {
    /// The lowest eigenvalue over the blocks.
    pub energy: f64,

    /// The orthonormal states of the level: the block and the vector in
    /// the basis of the block.
    pub states: Vec<(usize, Vec<Complex>)>,
}
