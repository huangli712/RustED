//
// Project : RustED (风荷)
// File    : src/entanglement/mod.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reduced density matrices of a set of modes and their
//           entanglement entropies
//

mod bipartition;
mod entropy;
mod reduced;

pub use entropy::{renyi_entropy, von_neumann_entropy};
pub use reduced::{partial_trace, reduced_ensemble, reduced_pure_state, reduced_thermal};

#[cfg(test)]
mod testing {
    use fir::linalg::DenseMat;

    use fir::testing::is_close_complex_slices;

    /// The column `k` of the `matrix` as a matrix of one column.
    pub(super) fn column(matrix: &DenseMat, k: usize) -> DenseMat {
        DenseMat::from_vec(matrix.nrows(), 1, crate::testing::column(matrix, k))
    }

    /// Whether two matrices agree entry by entry.
    pub(super) fn agree(a: &DenseMat, b: &DenseMat, tolerance: f64) -> bool {
        a.nrows() == b.nrows()
            && a.ncols() == b.ncols()
            && is_close_complex_slices(a.as_slice(), b.as_slice(), tolerance, 0.0)
    }
}
