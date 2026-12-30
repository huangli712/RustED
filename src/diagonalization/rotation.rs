//
// Project : RustED (风荷)
// File    : src/diagonalization/rotation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : projection and rotation of operator blocks between eigenbases
//

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices};

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::full::Diagonalized;
use crate::error::Error;
use crate::hilbert::State;
use crate::operators::{Expr, TransitionTable};

use crate::budget::DENSE_BUDGET;

use crate::budget::{dense_bytes, ensure};

/// The bytes of rows of `V^dag D` one strip holds, the unit the rows of
/// a diagonal are formed by. The tests take small strips, so that the
/// blocks of a few states need several.
const STRIP_BYTES: usize = if cfg!(test) { 1 << 10 } else { 1 << 22 };

/// The diagonals of at least so many complex multiply-adds have their
/// strips shared among the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_DIAGONAL: usize = if cfg!(test) { 1 } else { 1 << 22 };

impl Diagonalized {
    /// The operator `op` at time `t` between the eigenstates of the
    /// blocks `from` and `to`:
    /// `V_to^dag T_to^dag O T_from V_from`, a zero matrix where the
    /// operator has no element.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble_projected` and
    /// `Error::InvalidInput` for an unknown block.
    pub fn op_in_eigenbasis(
        &self,
        op: &Expr,
        from: &BlockBasis,
        to: &BlockBasis,
        t: f64,
    ) -> Result<DenseMat, Error> {
        let target = self.index_of(to)?;
        let source = self.index_of(from)?;
        Ok(self.rotated(op, source, target, t)?.unwrap_or_else(|| {
            DenseMat::zeros_shape(
                self.blocks[target].basis.len(),
                self.blocks[source].basis.len(),
            )
        }))
    }

    /// The operator `op` at time `t` between the eigenstates of the
    /// blocks `from` and `to`, `V_to^dag T_to^dag O T_from V_from`,
    /// `None` when the operator has no element between the blocks.
    /// Two Fock blocks take it from the transition table alone, without
    /// the dense block: the same values as the products with it, bit
    /// for bit. A projected block needs the dense block for its
    /// transform.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble_projected`: among others
    /// `Error::InvalidInput` when the operator maps a part of the
    /// states of `from` outside `to`.
    pub(crate) fn rotated(
        &self,
        op: &Expr,
        from: usize,
        to: usize,
        t: f64,
    ) -> Result<Option<DenseMat>, Error> {
        let source = &self.blocks[from];
        let target = &self.blocks[to];
        match (&source.basis, &target.basis) {
            (BlockBasis::Fock(source_sector), BlockBasis::Fock(target_sector)) => {
                let table = op.transitions(&self.space, source_sector, target_sector, t)?;
                if table.is_empty() {
                    return Ok(None);
                }
                ensure(
                    dense_bytes(target.evecs.nrows(), source.basis.len(), 1),
                    DENSE_BUDGET,
                )?;
                Ok(Some(
                    left_factor(&table, &target.evecs, source.basis.len()).matmul(&source.evecs),
                ))
            }
            _ => {
                let dense = op.assemble_projected(&self.space, &source.basis, &target.basis, t)?;
                let joined = !dense.as_slice().iter().all(|z| *z == Complex::ZERO);
                Ok(joined.then(|| target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)))
            }
        }
    }

    /// The diagonal of the matrix `Self::rotated` gives between the
    /// blocks `from` and `to`, the same values bit for bit, built
    /// without the product: `Some(diagonal)`, `None` as `Self::rotated`
    /// gives `None`. Between two Fock blocks the rows of `V_to^dag D`
    /// are formed one strip at a time, the strips shared among the
    /// threads when the feature `parallel` is on and the work is large;
    /// a projected block keeps its dense block and its first product.
    ///
    /// # Errors
    /// Returns the errors of `Self::rotated`, without its
    /// `Error::CapacityExceeded` between two Fock blocks, and
    /// `Error::InvalidInput` for an unknown block.
    pub(crate) fn diagonal_of_rotated(
        &self,
        op: &Expr,
        from: usize,
        to: usize,
        t: f64,
    ) -> Result<Option<Vec<Complex>>, Error> {
        let source = self.blocks.get(from).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Diagonalized::diagonal_of_rotated: no block {from}"
            ))
        })?;
        let target = self.blocks.get(to).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::diagonal_of_rotated: no block {to}"))
        })?;
        match (&source.basis, &target.basis) {
            (BlockBasis::Fock(source_sector), BlockBasis::Fock(target_sector)) => {
                let table = op.transitions(&self.space, source_sector, target_sector, t)?;
                if table.is_empty() {
                    return Ok(None);
                }
                Ok(Some(diagonal_of_left_factor(
                    &table,
                    &target.evecs,
                    &source.evecs,
                )))
            }
            _ => {
                let dense = op.assemble_projected(&self.space, &source.basis, &target.basis, t)?;
                let joined = !dense.as_slice().iter().all(|z| *z == Complex::ZERO);
                Ok(joined.then(|| {
                    target
                        .evecs
                        .adjoint()
                        .matmul(&dense)
                        .diagonal_of_product(&source.evecs)
                }))
            }
        }
    }
}

/// The position, in the ascending `states`, of the `index`-th state
/// of `of`: `None` outside them.
pub(super) fn position_in<'a>(
    of: &'a [State],
    states: &'a [State],
) -> impl Fn(usize) -> Option<usize> + 'a {
    move |index| states.binary_search(&of[index]).ok()
}

/// `T_to^dag D T_from` for the dense block `D` between the states
/// `start` and `goal` the block bases `from` and `to` are made of, the
/// transforms of projected blocks reduced to those states: the block
/// itself between two Fock blocks.
///
/// # Errors
/// Returns the errors of `Projection::materialize`.
pub(super) fn reduced(
    block: DenseMat,
    from: &BlockBasis,
    start: &[State],
    to: &BlockBasis,
    goal: &[State],
) -> Result<DenseMat, Error> {
    let reduced = |basis: &BlockBasis, states: &[State]| -> Result<Option<DenseMat>, Error> {
        let projection = match basis {
            BlockBasis::Fock(_) => return Ok(None),
            BlockBasis::Projected(projection) => projection,
        };
        let transform = projection.materialize()?;
        let mut out = DenseMat::zeros_shape(states.len(), transform.ncols());
        for (i, &state) in states.iter().enumerate() {
            let row = basis
                .sector()
                .position(state)
                .expect("a state of the sector");
            for k in 0..transform.ncols() {
                out.set(i, k, transform.get(row, k));
            }
        }
        Ok(Some(out))
    };
    let left = match reduced(to, goal)? {
        Some(t) => t.adjoint().matmul(&block),
        None => block,
    };
    match reduced(from, start)? {
        Some(t) => Ok(left.matmul(&t)),
        None => Ok(left),
    }
}

/// The product `V^dag D` of the square `V` by the dense block `D` of
/// the transition table, a block of `cols` columns, built from the
/// entries alone: the column `c` of the product takes
/// `conj(V[r, k]) value` for every entry `(r, c, value)`, the rows in
/// ascending order, the sums of the product with `D` in the same order
/// bit for bit. A sparse table costs its entries times the order of
/// `V` instead of the cube of the order.
pub(super) fn left_factor(table: &TransitionTable, v: &DenseMat, cols: usize) -> DenseMat {
    let rows = v.nrows();
    let mut left = DenseMat::zeros_shape(rows, cols);
    for entry in table.entries() {
        for k in 0..rows {
            left.add_to(k, entry.col, v.get(entry.row, k).conj() * entry.value);
        }
    }
    left
}

/// The diagonal of `left_factor(table, target, source) * source`, the
/// values of `DenseMat::matmul` bit for bit, without the product: the
/// rows of `V^dag D` are formed one strip at a time, a strip of rows of
/// `target` serving every entry, and the strips are shared among the
/// threads when the feature `parallel` is on and the work is large.
pub(super) fn diagonal_of_left_factor(
    table: &TransitionTable,
    target: &DenseMat,
    source: &DenseMat,
) -> Vec<Complex> {
    let rows = target.nrows();
    let cols = source.nrows();
    // the diagonal of the product has the shorter of the two orders
    let order = rows.min(cols);
    let entries = table.entries();
    let strip = (STRIP_BYTES / size_of::<Complex>() / cols).clamp(1, order);
    let compute = |index: usize| {
        let first = index * strip;
        let width = strip.min(order - first);
        // the rows of `V^dag D` of the strip, as `left_factor` builds them
        let mut left = vec![Complex::ZERO; width * cols];
        let v = target.as_slice();
        for entry in entries {
            let elements = &v[entry.row * rows + first..][..width];
            for (slot, &element) in left.iter_mut().skip(entry.col).step_by(cols).zip(elements) {
                *slot += element.conj() * entry.value;
            }
        }
        let mut diagonal = vec![Complex::ZERO; width];
        let u = source.as_slice();
        for c in 0..cols {
            let elements = &u[c * cols + first..][..width];
            let column = left.iter().skip(c).step_by(cols);
            for ((sum, &value), &element) in diagonal.iter_mut().zip(column).zip(elements) {
                if value == Complex::ZERO {
                    continue;
                }
                *sum += value * element;
            }
        }
        diagonal
    };
    let strips = order.div_ceil(strip);
    #[cfg(feature = "parallel")]
    if entries.len().saturating_mul(rows) >= PARALLEL_DIAGONAL {
        let mut diagonal = Vec::with_capacity(order);
        for part in map_indices(available_threads(), strips, compute) {
            diagonal.extend_from_slice(&part);
        }
        return diagonal;
    }
    (0..strips).flat_map(compute).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::Xorshift64;

    use crate::hilbert::Sector;

    use crate::testing::{
        hubbard, mixed_blocks, number_blocks, random_eigenbases, sample_operators,
    };

    /// `diagonal_of_rotated` is the diagonal of `rotated`, bit for bit,
    /// `None` where `rotated` gives `None`: single ladder operators, a
    /// number, their products and a sum, from every block to every
    /// block, of equal sizes and of different ones, on Fock blocks and
    /// on projected ones, several strips to a block.
    #[test]
    fn the_diagonal_of_a_rotated_operator_is_the_one_of_the_matrix() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let projected = mixed_blocks(&space, &mut rng);
        for blocks in [number_blocks(&space, 6), projected] {
            let diag = random_eigenbases(&space, blocks, &mut rng);
            for op in sample_operators() {
                for b in 0..diag.blocks.len() {
                    for c in 0..diag.blocks.len() {
                        let diagonal = diag.diagonal_of_rotated(&op, b, c, 0.0);
                        match (diag.rotated(&op, b, c, 0.0), diagonal) {
                            (Err(expected), Err(found)) => {
                                assert_eq!(
                                    found.to_string(),
                                    expected.to_string(),
                                    "the blocks {b} and {c}"
                                );
                            }
                            (Ok(None), Ok(None)) => {}
                            (Ok(Some(matrix)), Ok(Some(diagonal))) => {
                                // the diagonal of a rectangular matrix
                                // stops at the shorter side
                                let order = matrix.nrows().min(matrix.ncols());
                                assert_eq!(diagonal.len(), order, "the blocks {b} and {c}");
                                for (n, &value) in diagonal.iter().enumerate() {
                                    assert_eq!(
                                        value,
                                        matrix.get(n, n),
                                        "the blocks {b} and {c}, the state {n}"
                                    );
                                }
                            }
                            // between two Fock blocks `rotated` may exceed the
                            // budget where the diagonal does not
                            (Err(Error::CapacityExceeded { .. }), Ok(_)) => {}
                            (rotated, diagonal) => {
                                panic!("the blocks {b} and {c}: {rotated:?} against {diagonal:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// `op_in_eigenbasis` is `V_to^dag D V_from` with the dense block
    /// `D` of the operator, bit for bit, a zero matrix where the
    /// operator has no element and the same error where it maps only a
    /// part of a block: Fock and projected blocks, from every block to
    /// every block.
    #[test]
    fn op_in_eigenbasis_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        let ops = sample_operators();
        for op in &ops {
            for source in 0..diag.blocks.len() {
                for target in 0..diag.blocks.len() {
                    let (from, to) = (&diag.blocks[source], &diag.blocks[target]);
                    let found = diag.op_in_eigenbasis(op, &from.basis, &to.basis, 0.0);
                    let expected = op
                        .assemble_projected(&diag.space, &from.basis, &to.basis, 0.0)
                        .map(|dense| to.evecs.adjoint().matmul(&dense).matmul(&from.evecs));
                    match (found, expected) {
                        (Ok(found), Ok(expected)) => {
                            assert_eq!(
                                found.as_slice(),
                                expected.as_slice(),
                                "the block {source} to {target}"
                            );
                        }
                        (Err(Error::InvalidInput(_)), Err(Error::InvalidInput(_))) => {}
                        (found, expected) => {
                            panic!("op_in_eigenbasis gave {found:?}, the dense block {expected:?}");
                        }
                    }
                }
            }
        }
        // an unknown block
        let whole = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let first = &diag.blocks[0].basis;
        assert!(matches!(
            diag.op_in_eigenbasis(&ops[0], first, &whole, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }
}
