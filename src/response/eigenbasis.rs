//
// Project : RustED (风荷)
// File    : src/response/eigenbasis.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : operators between the eigenstates of diagonalized blocks
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::operators::Expr;

use crate::dense::HERMITICITY_TOLERANCE;

/// An operator between the eigenstates of the blocks of a
/// diagonalization: `blocks[from][to]` holds `<m|O|n>`, `m` an
/// eigenstate of the block `to` and `n` one of the block `from`, the
/// targets the rows and the sources the columns; `None` between two
/// blocks the operator does not join.
pub(super) struct EigenbasisOperator {
    /// Per block of origin, per target, the matrix or `None`.
    pub(super) blocks: Vec<Vec<Option<DenseMat>>>,
}

impl EigenbasisOperator {
    /// The operator `op` between the eigenstates of every pair of
    /// blocks, by `Diagonalized::connect_complete` of every block: the
    /// part of the image landing in each block is kept, so that an
    /// operator spreading one block over several ones is taken whole,
    /// and the blocks joined by a zero matrix are left out.
    ///
    /// # Errors
    ///
    /// Returns the errors of `Diagonalized::connect_complete`.
    pub(super) fn of(diag: &Diagonalized, op: &Expr) -> Result<EigenbasisOperator, Error> {
        let count = diag.blocks().len();
        let mut blocks: Vec<Vec<Option<DenseMat>>> = vec![vec![None; count]; count];
        for (from, targets) in blocks.iter_mut().enumerate() {
            for (to, matrix) in diag.connect_complete(op, from, 0.0)? {
                targets[to] = Some(matrix);
            }
        }
        Ok(EigenbasisOperator { blocks })
    }

    /// Whether the operator is Hermitian: `max |O_nm - O_mn^dag|` over
    /// every pair of blocks against `HERMITICITY_TOLERANCE` times the
    /// Frobenius norm of its matrices, the test of `Csr::check_hermitian`.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for an operator that is not Hermitian
    /// within the tolerance.
    pub(super) fn check_hermitian(&self, caller: &str, what: &str) -> Result<(), Error> {
        let (mut worst, mut norm) = (0.0f64, 0.0f64);
        for (from, targets) in self.blocks.iter().enumerate() {
            for (to, block) in targets.iter().enumerate() {
                let Some(block) = block else {
                    continue;
                };
                norm += block.as_slice().iter().map(|z| z.abs_sqr()).sum::<f64>();
                // `<n|O|m>`: the element mirrored through the diagonal,
                // zero between two blocks the operator does not join
                let mirror = self.blocks[to][from].as_ref();
                for m in 0..block.nrows() {
                    for n in 0..block.ncols() {
                        let back = mirror.map_or(Complex::ZERO, |back| back.get(n, m));
                        worst = worst.max((block.get(m, n) - back.conj()).abs());
                    }
                }
            }
        }
        let tolerance = HERMITICITY_TOLERANCE * norm.sqrt();
        if worst > tolerance {
            return Err(Error::InvalidInput(format!(
                "{caller}: {what} is not Hermitian: {worst:e} against {tolerance:e}"
            )));
        }
        Ok(())
    }
}
