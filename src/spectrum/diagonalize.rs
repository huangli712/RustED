//
// Project : RustED (风荷)
// File    : src/spectrum/diagonalize.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : diagonalization of a Hamiltonian on a list of blocks
//

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

#[cfg(feature = "parallel")]
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use std::collections::BTreeSet;

use std::mem::size_of;
use std::mem::take;

use crate::basis::{BlockBasis, Sector, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Expr, TransitionTable};

use crate::capacity::{DENSE_BUDGET, EIGH_COPIES};

use crate::capacity::{dense, ensure};
use crate::linalg::eigh;

/// The bytes of rows of a product one block holds: the block stays in
/// the cache of its thread while the rows of `right` pass over it.
const BLOCK_BYTES: usize = 1 << 19;

/// The products of at least so many complex multiply-adds are shared
/// among the threads.
#[cfg(feature = "parallel")]
const PARALLEL_PRODUCT: usize = 1 << 22;

/// One diagonalized block.
#[derive(Clone, Debug)]
pub struct BlockSpectrum {
    /// The basis of the block.
    pub basis: BlockBasis,

    /// The eigenvalues, ascending.
    pub evals: Vec<f64>,

    /// The eigenvectors in the columns, in the basis of the block.
    pub evecs: Matrix,
}

/// The blocks of a Hamiltonian in their eigenbases.
#[derive(Clone, Debug)]
pub struct Diagonalized {
    /// The space.
    pub space: Space,

    /// The diagonalized blocks.
    pub blocks: Vec<BlockSpectrum>,

    /// The smallest eigenvalue over all blocks, `0.0` without states.
    pub emin: f64,
}

impl Diagonalized {
    /// Index of the block with the basis `basis`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when no block has that basis.
    pub fn index_of(&self, basis: &BlockBasis) -> Result<usize, Error> {
        self.blocks
            .iter()
            .position(|block| block.basis == *basis)
            .ok_or_else(|| Error::InvalidInput("no diagonalized block has this basis".to_owned()))
    }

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
    ) -> Result<Matrix, Error> {
        let target = self.index_of(to)?;
        let source = self.index_of(from)?;
        Ok(self.rotated(op, source, target, t)?.unwrap_or_else(|| {
            Matrix::zeros_shape(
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
    ) -> Result<Option<Matrix>, Error> {
        let source = &self.blocks[from];
        let target = &self.blocks[to];
        match (&source.basis, &target.basis) {
            (BlockBasis::Fock(source_sector), BlockBasis::Fock(target_sector)) => {
                let table = op.transitions(&self.space, source_sector, target_sector, t)?;
                if table.is_empty() {
                    return Ok(None);
                }
                ensure(
                    dense(target.evecs.nrows(), source.basis.len(), 1),
                    DENSE_BUDGET,
                )?;
                Ok(Some(blocked_product(
                    &left_factor(&table, &target.evecs, source.basis.len()),
                    &source.evecs,
                )))
            }
            _ => {
                let dense = op.assemble_projected(&self.space, &source.basis, &target.basis, t)?;
                let joined = !dense.raw().iter().all(|z| *z == Complex::ZERO);
                Ok(joined.then(|| target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)))
            }
        }
    }

    /// The blocks the operator `op` at time `t` connects the block
    /// `from` to, each with its matrix elements
    /// `V_to^dag T_to^dag O T_from V_from` between the eigenstates.
    /// Blocks joined by a zero matrix are left out. Between two Fock
    /// blocks the matrices are built from the transition tables alone, without
    /// the dense blocks: the same values as the products with them, bit
    /// for bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an
    /// operator that does not act on the space, and the other errors
    /// of `Expr::assemble_projected`.
    pub fn connect(&self, op: &Expr, from: usize, t: f64) -> Result<Vec<(usize, Matrix)>, Error> {
        let source = self.blocks.get(from).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::connect: no block {from}"))
        })?;
        let union = self.union();
        op.transitions(&self.space, source.basis.sector(), &union, t)?;
        let mut out = Vec::new();
        for to in 0..self.blocks.len() {
            let eig = match self.rotated(op, from, to, t) {
                Ok(Some(eig)) => eig,
                Ok(None) | Err(Error::InvalidInput(_)) => continue,
                Err(other) => return Err(other),
            };
            out.push((to, eig));
        }
        Ok(out)
    }

    /// The sector holding the states of all the blocks.
    fn union(&self) -> Sector {
        Sector::from_states(
            self.blocks
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        )
    }

    /// The blocks each operator of `ops` at time `t` connects the block
    /// `from` to, without building their matrices: per operator, the
    /// indices of the blocks `connect` lists, in ascending order. A
    /// block is connected when every state the operator maps a state of
    /// `from` to lies in it: `connect` leaves out the blocks an operator
    /// maps only a part of the states to.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an
    /// operator that does not act on the space, and the other errors
    /// of `Expr::transitions`.
    pub fn connected(&self, from: usize, ops: &[Expr], t: f64) -> Result<Vec<Vec<usize>>, Error> {
        let source = self.blocks.get(from).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::connected: no block {from}"))
        })?;
        let union = self.union();
        // the block holding each state of the union
        let mut owner = vec![usize::MAX; union.len()];
        for (j, block) in self.blocks.iter().enumerate() {
            for &state in block.basis.sector().states() {
                if let Some(k) = union.position(state) {
                    owner[k] = j;
                }
            }
        }
        let mut out = vec![Vec::new(); ops.len()];
        for (op, targets) in ops.iter().zip(&mut out) {
            // the block every state a column is mapped to lies in, and
            // the columns whose states lie in several blocks
            let mut whole: Vec<Option<usize>> = vec![None; source.basis.len()];
            let mut split = vec![false; source.basis.len()];
            for entry in op
                .transitions(&self.space, source.basis.sector(), &union, t)?
                .entries()
            {
                let j = owner[entry.row];
                match whole[entry.col] {
                    None => whole[entry.col] = Some(j),
                    Some(previous) if previous != j => split[entry.col] = true,
                    Some(_) => {}
                }
            }
            let listed: BTreeSet<usize> = whole
                .iter()
                .zip(&split)
                .filter(|(_, split)| !**split)
                .filter_map(|(j, _)| *j)
                .collect();
            targets.extend(listed);
        }
        Ok(out)
    }
}

/// Options of a diagonalization.
#[derive(Clone, Copy, Debug)]
pub struct DiagOpts {
    /// Maximal size of the dense matrix of one block, and of the
    /// working memory of one round of blocks (five dense matrices per
    /// block), in bytes.
    pub budget: usize,

    /// Whether the dense blocks are diagonalized in parallel. The
    /// feature `parallel` is needed for it: without the feature the
    /// blocks are diagonalized one after the other whatever the flag
    /// says.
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

/// Diagonalize `h` at time zero on the `blocks` of `space`.
///
/// The blocks are taken in rounds of consecutive blocks whose
/// eigendecompositions take at most `opts.budget` bytes together, five
/// dense matrices per block; a block needing more is alone in its
/// round. The dense matrices of a round are assembled one after the
/// other, so that the errors come in the order of the blocks; their
/// diagonalizations are independent and run in parallel when `opts`
/// asks for it and the feature `parallel` is on, the order of the
/// blocks being kept.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the dense matrix of a block
/// exceeds the budget of `opts`, and the errors of
/// `Expr::assemble_projected` and `eigh`.
pub fn diagonalize(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &DiagOpts,
) -> Result<Diagonalized, Error> {
    let mut out = Vec::with_capacity(blocks.len());
    // the dense matrices of the round being assembled, and the bytes
    // their eigendecompositions work on
    let mut round: Vec<(BlockBasis, Matrix)> = Vec::new();
    let mut bytes = 0usize;
    for basis in blocks {
        ensure(dense(basis.len(), basis.len(), 1), opts.budget)?;
        let working = dense(basis.len(), basis.len(), EIGH_COPIES);
        if !round.is_empty() && bytes.saturating_add(working) > opts.budget {
            out.extend(spectrums(take(&mut round), opts.parallel)?);
            bytes = 0;
        }
        let block = h.assemble_projected(space, basis, basis, 0.0)?;
        round.push((basis.clone(), block));
        bytes += working;
    }
    out.extend(spectrums(round, opts.parallel)?);
    let mut emin = 0.0f64;
    let mut any = false;
    for block in &out {
        if let Some(first) = block.evals.first() {
            emin = if any { emin.min(*first) } else { *first };
            any = true;
        }
    }
    Ok(Diagonalized {
        space: space.clone(),
        blocks: out,
        emin,
    })
}

/// The eigenbases of the dense `blocks`, in their order: every block
/// on a thread of the pool of rayon when asked for, one after the
/// other otherwise.
#[cfg(feature = "parallel")]
fn spectrums(
    blocks: Vec<(BlockBasis, Matrix)>,
    parallel: bool,
) -> Result<Vec<BlockSpectrum>, Error> {
    if parallel {
        spectrums_parallel(blocks)
    } else {
        spectrums_serial(blocks)
    }
}

/// The eigenbases of the dense `blocks`, one after the other: without
/// the feature `parallel` the flag has no effect.
#[cfg(not(feature = "parallel"))]
fn spectrums(
    blocks: Vec<(BlockBasis, Matrix)>,
    _parallel: bool,
) -> Result<Vec<BlockSpectrum>, Error> {
    spectrums_serial(blocks)
}

/// The eigenbases of the dense `blocks`, one after the other.
fn spectrums_serial(blocks: Vec<(BlockBasis, Matrix)>) -> Result<Vec<BlockSpectrum>, Error> {
    blocks
        .into_iter()
        .map(|(basis, matrix)| spectrum(basis, &matrix))
        .collect()
}

/// The eigenbases of the dense `blocks`, every block on a thread of the
/// pool of rayon, the order kept.
#[cfg(feature = "parallel")]
fn spectrums_parallel(blocks: Vec<(BlockBasis, Matrix)>) -> Result<Vec<BlockSpectrum>, Error> {
    blocks
        .into_par_iter()
        .map(|(basis, matrix)| spectrum(basis, &matrix))
        .collect()
}

/// The eigenbasis of one dense block.
fn spectrum(basis: BlockBasis, matrix: &Matrix) -> Result<BlockSpectrum, Error> {
    let (evals, evecs) = eigh(matrix)?;
    Ok(BlockSpectrum {
        basis,
        evals,
        evecs,
    })
}

/// The product `V^dag D` of the square `V` by the dense block `D` of
/// the transition table, a block of `cols` columns, built from the
/// entries alone: the column `c` of the product takes
/// `conj(V[r, k]) value` for every entry `(r, c, value)`, the rows in
/// ascending order, the sums of the product with `D` in the same order
/// bit for bit. A sparse table costs its entries times the order of
/// `V` instead of the cube of the order.
fn left_factor(table: &TransitionTable, v: &Matrix, cols: usize) -> Matrix {
    let rows = v.nrows();
    let mut left = Matrix::zeros_shape(rows, cols);
    for entry in table.entries() {
        for k in 0..rows {
            left.add_to(k, entry.col, v.get(entry.row, k).conj() * entry.value);
        }
    }
    left
}

/// The product `left * right`, the sums of `Matrix::matmul` in the same
/// order, bit for bit: an element takes the rows of `right` one after
/// the other. The rows of the product are taken in blocks, so that a
/// row of `right` serves a whole block instead of one row, and the
/// blocks are shared among the threads when the feature `parallel` is
/// on and the product is large.
///
/// # Panics
/// Panics if the shapes do not match.
fn blocked_product(left: &Matrix, right: &Matrix) -> Matrix {
    let rows = left.nrows();
    let inner = left.ncols();
    let cols = right.ncols();
    assert_eq!(
        inner,
        right.nrows(),
        "blocked_product: {rows}x{inner} times {}x{cols}",
        right.nrows()
    );
    let mut data = vec![
        Complex::ZERO;
        rows.checked_mul(cols)
            .expect("blocked_product: the shape overflows")
    ];
    if rows > 0 && cols > 0 && inner > 0 {
        let block = (BLOCK_BYTES / size_of::<Complex>() / cols).clamp(1, rows);
        #[cfg(feature = "parallel")]
        if rows.saturating_mul(inner).saturating_mul(cols) >= PARALLEL_PRODUCT {
            data.par_chunks_mut(block * cols)
                .zip(left.raw().par_chunks(block * inner))
                .for_each(|(out, rows_of_left)| {
                    block_product(rows_of_left, out, right.raw(), inner, cols)
                });
            return Matrix::from_vec(rows, cols, data);
        }
        for (out, rows_of_left) in data
            .chunks_mut(block * cols)
            .zip(left.raw().chunks(block * inner))
        {
            block_product(rows_of_left, out, right.raw(), inner, cols);
        }
    }
    Matrix::from_vec(rows, cols, data)
}

/// One block of rows of a product: the rows of `left`, `inner` elements
/// each, times the `inner x cols` matrix `right`, summed into the rows
/// of `out`.
fn block_product(
    left: &[Complex],
    out: &mut [Complex],
    right: &[Complex],
    inner: usize,
    cols: usize,
) {
    for (k, row_of_right) in right.chunks_exact(cols).enumerate() {
        for (row_of_out, row_of_left) in out.chunks_exact_mut(cols).zip(left.chunks_exact(inner)) {
            let value = row_of_left[k];
            if value == Complex::ZERO {
                continue;
            }
            for (element, &factor) in row_of_out.iter_mut().zip(row_of_right) {
                *element += value * factor;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Spin};
    use crate::ops::{Elem, Term};

    use crate::testing::Rng;

    use crate::testing::{hermitian, hubbard, mixed_blocks};

    /// `coef` times the sum of the number operators of `modes`.
    fn numbers(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(
            modes
                .iter()
                .map(|id| Term::new(Complex::from(coef), vec![Elem::Number(*id)]))
                .collect(),
        )
    }

    /// `coef` times the product of the number operators of `modes`.
    fn product(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            modes.iter().map(|id| Elem::Number(*id)).collect(),
        )])
    }

    /// The Hubbard atom: two spin modes on one site.
    fn atom() -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..2).map(FactorId::new).collect();
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        (space, ids)
    }

    /// The particle-number sectors of a space as Fock blocks.
    fn fock_blocks(space: &Space, n: usize) -> Vec<BlockBasis> {
        (0..=n)
            .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
            .collect()
    }

    /// A random matrix of the shape with a tenth of exact zeros.
    fn scattered(rows: usize, cols: usize, rng: &mut Rng) -> Matrix {
        let mut a = Matrix::zeros_shape(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                if rng.next() > 0.1 {
                    a.set(i, j, Complex::new(rng.next() - 0.5, rng.next() - 0.5));
                }
            }
        }
        a
    }

    /// The sample operators: single ladder operators, a number, their
    /// products and a sum reaching two blocks.
    fn sample_ops() -> [Expr; 6] {
        let one = |elem: Elem| Expr::new(Complex::ONE, vec![elem]);
        [
            one(Elem::Annihilate(FactorId::new(1))),
            one(Elem::Create(FactorId::new(4))),
            one(Elem::Number(FactorId::new(3))),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Annihilate(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            one(Elem::Annihilate(FactorId::new(0))) + one(Elem::Create(FactorId::new(1))),
        ]
    }

    /// The blocks `blocks` with zero eigenvalues and random eigenvectors
    /// holding exact zeros.
    fn random_eigenbases(space: &Space, blocks: Vec<BlockBasis>, rng: &mut Rng) -> Diagonalized {
        let blocks = blocks
            .into_iter()
            .map(|basis| {
                let states = basis.len();
                let mut evecs = hermitian(states, false, rng);
                for k in 0..states {
                    evecs.set(k, k, Complex::ZERO);
                }
                BlockSpectrum {
                    basis,
                    evals: vec![0.0; states],
                    evecs,
                }
            })
            .collect();
        Diagonalized {
            space: space.clone(),
            blocks,
            emin: 0.0,
        }
    }

    /// What `connect` owes for the operator `op` from the block
    /// `source`: `V_to^dag D V_from` with the dense blocks `D` of the
    /// operator, the blocks `connect` leaves out left out.
    fn dense_links(diag: &Diagonalized, op: &Expr, source: usize) -> Vec<(usize, Matrix)> {
        let from = &diag.blocks[source];
        diag.blocks
            .iter()
            .enumerate()
            .filter_map(|(j, target)| {
                let dense =
                    match op.assemble_projected(&diag.space, &from.basis, &target.basis, 0.0) {
                        Ok(dense) => dense,
                        Err(Error::InvalidInput(_)) => return None,
                        Err(other) => panic!("assemble_projected: {other:?}"),
                    };
                if dense.raw().iter().all(|z| *z == Complex::ZERO) {
                    return None;
                }
                Some((j, target.evecs.adjoint().matmul(&dense).matmul(&from.evecs)))
            })
            .collect()
    }

    /// `connect` is `dense_links` from every block, bit for bit.
    fn assert_connect_is_dense(diag: &Diagonalized) {
        let ops = sample_ops();
        for op in &ops {
            for source in 0..diag.blocks.len() {
                let expected = dense_links(diag, op, source);
                let found = diag.connect(op, source, 0.0).expect("connect");
                assert_eq!(found.len(), expected.len(), "the block {source}");
                for ((j, found), (k, expected)) in found.iter().zip(&expected) {
                    assert_eq!(j, k);
                    assert_eq!(found.raw(), expected.raw(), "the block {source} to {j}");
                }
            }
        }
    }

    /// `blocked_product` is `Matrix::matmul` bit for bit, the zeros of `left`
    /// skipped by both: large enough for the blocks to be shared among
    /// the threads, too small for it, with a partial last block, and
    /// without a column to sum.
    #[test]
    fn the_product_is_the_matmul() {
        let mut rng = Rng(2026_1205);
        let left = scattered(170, 200, &mut rng);
        let right = scattered(200, 130, &mut rng);
        assert_eq!(
            blocked_product(&left, &right).raw(),
            left.matmul(&right).raw()
        );
        let small = scattered(7, 5, &mut rng);
        let other = scattered(5, 9, &mut rng);
        assert_eq!(
            blocked_product(&small, &other).raw(),
            small.matmul(&other).raw()
        );
        let tall = scattered(3000, 1, &mut rng);
        let wide = scattered(1, 40, &mut rng);
        assert_eq!(
            blocked_product(&tall, &wide).raw(),
            tall.matmul(&wide).raw()
        );
        assert_eq!(
            blocked_product(&Matrix::zeros_shape(3, 0), &Matrix::zeros_shape(0, 4)).raw(),
            Matrix::zeros_shape(3, 4).raw()
        );
    }

    /// `connect` is `V_to^dag D V_from` with the dense block `D` of the
    /// operator, bit for bit: the eigenvectors hold exact zeros, the
    /// operators single ladder operators, a number, their products and
    /// a sum reaching two blocks.
    #[test]
    fn connect_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let diag = random_eigenbases(&space, fock_blocks(&space, 6), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// The same with projected blocks among the Fock blocks: a
    /// projected block on either side of the operator needs its
    /// transform, also one with as many columns as its sector has
    /// states.
    #[test]
    fn connect_with_projected_blocks() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// `op_in_eigenbasis` is `V_to^dag D V_from` with the dense block
    /// `D` of the operator, bit for bit, a zero matrix where the
    /// operator has no element and the same error where it maps only a
    /// part of a block: Fock and projected blocks, from every block to
    /// every block.
    #[test]
    fn op_in_eigenbasis_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        let ops = sample_ops();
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
                                found.raw(),
                                expected.raw(),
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

    /// The blocks `connected` lists are those `connect` returns: for
    /// the ladder operators and their products, from every block.
    #[test]
    fn connected_lists_the_blocks_of_connect() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let ops = [
            Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(1))]),
            Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(4))]),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Annihilate(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(3))]),
        ];
        for source in 0..blocks.len() {
            let listed = diag.connected(source, &ops, 0.0).expect("connected");
            for (op, targets) in ops.iter().zip(&listed) {
                let found: Vec<usize> = diag
                    .connect(op, source, 0.0)
                    .expect("connect")
                    .iter()
                    .map(|(j, _)| *j)
                    .collect();
                assert_eq!(targets, &found, "the block {source}");
            }
        }
        assert!(matches!(
            diag.connected(blocks.len(), &ops, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The Hubbard atom spectrum `{0, -mu, -mu, U - 2 mu}`.
    #[test]
    fn hubbard_atom_spectrum() {
        let (u, mu) = (1.7, 0.6);
        let (space, ids) = atom();
        let h = numbers(-mu, &ids) + product(u, &ids);
        let blocks = fock_blocks(&space, 2);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let mut spectrum: Vec<f64> = diag
            .blocks
            .iter()
            .flat_map(|b| b.evals.iter().copied())
            .collect();
        spectrum.sort_by(f64::total_cmp);
        for (got, want) in spectrum.iter().zip([-0.6, -0.6, 0.0, 0.5]) {
            assert!((got - want).abs() < 1e-12, "{spectrum:?}");
        }
        assert!((diag.emin + 0.6).abs() < 1e-12);
        let one = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(1)]).expect("sector"));
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(0)]).expect("sector"));
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        let block = diag.op_in_eigenbasis(&c, &one, &empty, 0.0).expect("block");
        assert_eq!((block.nrows(), block.ncols()), (1, 2));
        let links = diag.connect(&c, 1, 0.0).expect("connect");
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].0, 0);
        assert_eq!(links[0].1, block);
    }

    /// The two-electron spectrum of the rotationally invariant Kanamori
    /// interaction is `{U' - J (x3), U - J, U' + J, U + J}`.
    #[test]
    fn kanamori_two_electron_spectrum() {
        let (u, up, j) = (2.0, 1.2, 0.3);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|id| Factor::Fermion {
                    site: 0,
                    orbital: id.index() / 2,
                    spin: if id.index() % 2 == 0 {
                        Spin::Up
                    } else {
                        Spin::Down
                    },
                })
                .collect(),
        )
        .expect("Space::new");
        let at = |m: usize, s: usize| ids[2 * m + s];
        let mut terms = Vec::new();
        for m in 0..2 {
            terms.push(Term::new(
                Complex::from(u),
                vec![Elem::Number(at(m, 0)), Elem::Number(at(m, 1))],
            ));
        }
        for spin in 0..2 {
            terms.push(Term::new(
                Complex::from(-j),
                vec![Elem::Number(at(0, spin)), Elem::Number(at(1, spin))],
            ));
        }
        for a in 0..2 {
            for b in 0..2 {
                terms.push(Term::new(
                    Complex::from(up),
                    vec![Elem::Number(at(0, a)), Elem::Number(at(1, b))],
                ));
            }
        }
        for (m, mp) in [(0, 1), (1, 0)] {
            terms.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 1)),
                    Elem::Create(at(mp, 0)),
                    Elem::Annihilate(at(m, 0)),
                    Elem::Annihilate(at(mp, 1)),
                ],
            ));
            terms.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 0)),
                    Elem::Create(at(m, 1)),
                    Elem::Annihilate(at(mp, 1)),
                    Elem::Annihilate(at(mp, 0)),
                ],
            ));
        }
        let h = Expr::from_terms(terms);
        let blocks = fock_blocks(&space, 4);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let two = &diag.blocks[2].evals;
        for (got, want) in two.iter().zip([0.9, 0.9, 0.9, 1.5, 1.7, 2.3]) {
            assert!((got - want).abs() < 1e-12, "{two:?}");
        }
    }

    /// A block beyond the budget is refused.
    #[test]
    fn budget() {
        let (space, ids) = atom();
        let h = numbers(1.0, &ids);
        let blocks = fock_blocks(&space, 2);
        let err = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                budget: 8,
                ..DiagOpts::default()
            },
        )
        .expect_err("budget");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err:?}");
    }

    /// The rounds of the budget give the spectrum of one round, bit by
    /// bit, and a block over the budget is refused before anything is
    /// assembled.
    #[test]
    fn the_rounds_of_the_budget_keep_the_spectrum() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let one = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        // the largest sector holds 20 states, the smaller ones do not
        // all fit the budget of its dense matrix together
        let largest = 20 * 20 * 16;
        let rounds = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                budget: largest,
                ..DiagOpts::default()
            },
        )
        .expect("diagonalize in rounds");
        assert_eq!(one.blocks.len(), rounds.blocks.len());
        for (one, other) in one.blocks.iter().zip(&rounds.blocks) {
            assert_eq!(one.basis, other.basis);
            assert_eq!(one.evals, other.evals);
            assert_eq!(one.evecs, other.evecs);
        }
        assert_eq!(one.emin, rounds.emin);
        let error = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                budget: largest - 1,
                ..DiagOpts::default()
            },
        )
        .expect_err("over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == largest && limit == largest - 1
        ));
    }

    /// With the feature `parallel`, the blocks diagonalized at the same
    /// time are those diagonalized one after the other, bit by bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_diagonalization_is_the_serial_one() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let serial = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                parallel: false,
                ..DiagOpts::default()
            },
        )
        .expect("diagonalize");
        let parallel = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                parallel: true,
                ..DiagOpts::default()
            },
        )
        .expect("diagonalize");
        assert_eq!(serial.emin, parallel.emin);
        assert_eq!(serial.blocks.len(), parallel.blocks.len());
        for (one, other) in serial.blocks.iter().zip(&parallel.blocks) {
            assert_eq!(one.basis, other.basis);
            assert_eq!(one.evals, other.evals);
            assert_eq!(one.evecs, other.evecs);
        }
    }
}
