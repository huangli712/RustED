//
// Project : RustED (风荷)
// File    : src/spectrum/diagonalize.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : diagonalization of a Hamiltonian on a list of blocks
//

#[cfg(feature = "parallel")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use std::borrow::Cow;
use std::collections::BTreeSet;

use std::mem::size_of;
use std::mem::take;

use serde::{Deserialize, Serialize};

use crate::basis::{BlockBasis, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Expr, TransitionTable};

use crate::capacity::{DENSE_BUDGET, EIGH_COPIES};

use crate::capacity::{dense, ensure};
use crate::linalg::eigh_threaded;
use crate::ops::to_dense;

/// The bytes of rows of `V^dag D` one strip holds, the unit the rows of
/// a diagonal are formed by. The tests take small strips, so that the
/// blocks of a few states need several.
const STRIP_BYTES: usize = if cfg!(test) { 1 << 10 } else { 1 << 22 };

/// The diagonals of at least so many complex multiply-adds have their
/// strips shared among the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_DIAGONAL: usize = if cfg!(test) { 1 } else { 1 << 22 };

/// One diagonalized block; one deserialized holds as many eigenvalues
/// as its block has states, finite and ascending, and a square matrix
/// of eigenvectors of that order.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "BlockSpectrumData")]
pub struct BlockSpectrum {
    /// The basis of the block.
    pub basis: BlockBasis,

    /// The eigenvalues, ascending.
    pub evals: Vec<f64>,

    /// The eigenvectors in the columns, in the basis of the block.
    pub evecs: Matrix,
}

/// `BlockSpectrum` as deserialized, before its parts are checked against
/// each other.
#[derive(Deserialize)]
struct BlockSpectrumData {
    /// The basis of the block.
    basis: BlockBasis,

    /// The eigenvalues.
    evals: Vec<f64>,

    /// The eigenvectors.
    evecs: Matrix,
}

impl TryFrom<BlockSpectrumData> for BlockSpectrum {
    type Error = String;

    fn try_from(raw: BlockSpectrumData) -> Result<BlockSpectrum, String> {
        let states = raw.basis.len();
        if raw.evals.len() != states {
            return Err(format!(
                "BlockSpectrum: {} eigenvalues for a block of {states} states",
                raw.evals.len()
            ));
        }
        if raw.evecs.nrows() != states || raw.evecs.ncols() != states {
            return Err(format!(
                "BlockSpectrum: eigenvectors of {}x{} for a block of {states} states",
                raw.evecs.nrows(),
                raw.evecs.ncols()
            ));
        }
        if raw.evals.iter().any(|e| !e.is_finite()) {
            return Err("BlockSpectrum: an eigenvalue is not finite".to_owned());
        }
        if raw.evals.windows(2).any(|pair| pair[0] > pair[1]) {
            return Err("BlockSpectrum: the eigenvalues are out of order".to_owned());
        }
        Ok(BlockSpectrum {
            basis: raw.basis,
            evals: raw.evals,
            evecs: raw.evecs,
        })
    }
}

/// The blocks of a Hamiltonian in their eigenbases; one deserialized
/// holds blocks the states of which belong to its space, a Fock block
/// alone on its sector and no two sectors sharing a state, and `emin`
/// their lowest eigenvalue. The eigenvectors are not checked for
/// orthonormality: that costs the cube of the order of a block.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "DiagonalizedData")]
pub struct Diagonalized {
    /// The space.
    pub space: Space,

    /// The diagonalized blocks.
    pub blocks: Vec<BlockSpectrum>,

    /// The smallest eigenvalue over all blocks, `0.0` without states.
    pub emin: f64,

    /// The states the basis of every block is made of, ascending, taken
    /// once at the construction.
    #[serde(skip)]
    held: Vec<Vec<State>>,
}

/// The states the basis of every block is made of, ascending: those of
/// its sector for a Fock block, those its transform holds for a
/// projected block.
fn held_of(blocks: &[BlockSpectrum]) -> Vec<Vec<State>> {
    blocks
        .iter()
        .map(|block| match &block.basis {
            BlockBasis::Fock(_) => block.basis.sector().states().to_vec(),
            BlockBasis::Projected(projection) => {
                let transform = projection.transform();
                let width = projection.len();
                projection
                    .from()
                    .states()
                    .iter()
                    .enumerate()
                    .filter(|(p, _)| (0..width).any(|k| transform.get(*p, k) != Complex::ZERO))
                    .map(|(_, &state)| state)
                    .collect()
            }
        })
        .collect()
}

/// `Diagonalized` as deserialized, before its blocks are checked
/// against each other.
#[derive(Deserialize)]
struct DiagonalizedData {
    /// The space.
    space: Space,

    /// The diagonalized blocks.
    blocks: Vec<BlockSpectrum>,

    /// The smallest eigenvalue.
    emin: f64,
}

impl TryFrom<DiagonalizedData> for Diagonalized {
    type Error = String;

    fn try_from(raw: DiagonalizedData) -> Result<Diagonalized, String> {
        let lowest = raw
            .blocks
            .iter()
            .filter_map(|block| block.evals.first())
            .copied()
            .fold(f64::INFINITY, f64::min);
        let right = if lowest.is_finite() {
            (raw.emin - lowest).abs() <= 1e-12 * (1.0 + lowest.abs())
        } else {
            raw.emin == 0.0
        };
        if !right {
            return Err(format!(
                "Diagonalized: emin {} is not the lowest eigenvalue {lowest}",
                raw.emin
            ));
        }
        // the sectors met, and those a Fock block holds alone
        let (mut seen, mut alone) = (BTreeSet::new(), BTreeSet::new());
        for block in &raw.blocks {
            let sector = block.basis.sector().states().to_vec();
            if sector.iter().any(|state| !raw.space.holds(*state)) {
                return Err(
                    "Diagonalized: a state of a block is not a state of the space".to_owned(),
                );
            }
            match &block.basis {
                BlockBasis::Fock(_) if !seen.insert(sector.clone()) => {
                    return Err(
                        "Diagonalized: a Fock block on the sector of another block".to_owned()
                    );
                }
                BlockBasis::Projected(_) if alone.contains(&sector) => {
                    return Err(
                        "Diagonalized: a projected block on the sector of a Fock block".to_owned(),
                    );
                }
                _ => {}
            }
            if matches!(block.basis, BlockBasis::Fock(_)) {
                alone.insert(sector);
            }
        }
        let held = held_of(&raw.blocks);
        Ok(Diagonalized {
            space: raw.space,
            blocks: raw.blocks,
            emin: raw.emin,
            held,
        })
    }
}

impl Diagonalized {
    /// The states the basis of the block is made of, ascending.
    fn held(&self, block: usize) -> &[State] {
        &self.held[block]
    }

    /// The sector of the states the basis of the block is made of: its
    /// own for a Fock block, the sector of the states its transform
    /// holds for a projected block.
    fn sector(&self, block: usize) -> Cow<'_, Sector> {
        match &self.blocks[block].basis {
            BlockBasis::Fock(sector) => Cow::Borrowed(sector),
            BlockBasis::Projected(_) => Cow::Owned(Sector::from_sorted(self.held[block].clone())),
        }
    }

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
                Ok(Some(
                    left_factor(&table, &target.evecs, source.basis.len()).matmul(&source.evecs),
                ))
            }
            _ => {
                let dense = op.assemble_projected(&self.space, &source.basis, &target.basis, t)?;
                let joined = !dense.raw().iter().all(|z| *z == Complex::ZERO);
                Ok(joined.then(|| target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)))
            }
        }
    }

    /// The diagonal of the matrix `Self::rotated` gives for an operator
    /// diagonal in the Fock basis of the Fock block `block`, built from
    /// the transition table alone, the same values as the matrix bit for
    /// bit: `Some(diagonal)`. `None` for a projected block or an
    /// operator with an element off the diagonal, the matrix
    /// `Self::rotated` builds.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions` and
    /// `Error::InvalidInput` for an unknown block.
    pub(crate) fn rotated_diagonal(
        &self,
        op: &Expr,
        block: usize,
        t: f64,
    ) -> Result<Option<Vec<Complex>>, Error> {
        let spectrum = self.blocks.get(block).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::rotated_diagonal: no block {block}"))
        })?;
        let BlockBasis::Fock(sector) = &spectrum.basis else {
            return Ok(None);
        };
        let table = op.transitions(&self.space, sector, sector, t)?;
        let entries = table.entries();
        if entries.iter().any(|entry| entry.row != entry.col) {
            return Ok(None);
        }
        // the positions of the entries of every column, in the order of
        // the table
        let mut columns: Vec<Vec<usize>> = vec![Vec::new(); sector.len()];
        for (k, entry) in entries.iter().enumerate() {
            columns[entry.col].push(k);
        }
        let v = &spectrum.evecs;
        let mut diagonal = vec![Complex::ZERO; sector.len()];
        for (n, sum) in diagonal.iter_mut().enumerate() {
            for (c, own) in columns.iter().enumerate() {
                // the element of `V^dag D` of the column `c`, as
                // `left_factor` builds it
                let mut left = Complex::ZERO;
                for &k in own {
                    let entry = &entries[k];
                    left += v.get(entry.row, n).conj() * entry.value;
                }
                if left == Complex::ZERO {
                    continue;
                }
                *sum += left * v.get(c, n);
            }
        }
        Ok(Some(diagonal))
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
    /// `Error::CapacityExceeded` between two Fock blocks.
    pub(crate) fn diagonal_of_rotated(
        &self,
        op: &Expr,
        from: usize,
        to: usize,
        t: f64,
    ) -> Result<Option<Vec<Complex>>, Error> {
        let source = &self.blocks[from];
        let target = &self.blocks[to];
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
                let joined = !dense.raw().iter().all(|z| *z == Complex::ZERO);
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

    /// The blocks the operator `op` at time `t` connects the block
    /// `from` to, each with its matrix elements
    /// `V_to^dag T_to^dag O T_from V_from` between the eigenstates. The
    /// operator acts on the states the block `from` is made of, a
    /// projected block holds fewer than its sector. An operator mapping
    /// a part of them outside a block keeps the part landing inside it,
    /// `Self::op_in_eigenbasis` asks for the whole block instead. Blocks
    /// joined by a zero matrix are left out. Between two Fock blocks the
    /// matrices are built from the transition table alone, without the
    /// dense blocks: the same values as the products with them, bit for
    /// bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an operator
    /// that does not act on the space or maps a state of `from` outside
    /// the blocks, `Error::CapacityExceeded` when a dense block exceeds
    /// the budget of 2 GiB, and the other errors of `Expr::transitions`.
    pub fn connect(&self, op: &Expr, from: usize, t: f64) -> Result<Vec<(usize, Matrix)>, Error> {
        let source = self.blocks.get(from).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::connect: no block {from}"))
        })?;
        let union = self.union();
        // the states the source block is made of, and the transitions
        // of the operator from them onto every state of the blocks
        let start = self.sector(from);
        let onto = op.transitions(&self.space, &start, &union, t)?;
        let mut out = Vec::new();
        for (to, target) in self.blocks.iter().enumerate() {
            // the entries landing in the target block, their rows and
            // columns counted in the states the blocks are made of
            let goal = self.held(to);
            let part = match self.precomputed(op, from, start.states(), to, t) {
                Some(cached) => cached,
                None => onto.restrict(through(union.states(), goal), |col: usize| Some(col)),
            };
            if part.is_empty() {
                continue;
            }
            let eig = match (&source.basis, &target.basis) {
                (BlockBasis::Fock(_), BlockBasis::Fock(_)) => {
                    ensure(
                        dense(target.evecs.nrows(), source.basis.len(), 1),
                        DENSE_BUDGET,
                    )?;
                    left_factor(&part, &target.evecs, source.basis.len()).matmul(&source.evecs)
                }
                _ => {
                    ensure(dense(goal.len(), start.len(), 1), DENSE_BUDGET)?;
                    let dense = projected(
                        to_dense(&part, goal.len(), start.len()),
                        &source.basis,
                        start.states(),
                        &target.basis,
                        goal,
                    );
                    if dense.raw().iter().all(|z| *z == Complex::ZERO) {
                        continue;
                    }
                    target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)
                }
            };
            out.push((to, eig));
        }
        Ok(out)
    }

    /// The blocks of the spectrum `other` the operator `d` at time `t`
    /// connects the block `from` of this spectrum to, each with its
    /// matrix elements `V_q^dag T_q^dag D T_p V_p` between the
    /// eigenstates: the columns are the eigenstates of the block `from`
    /// of this spectrum, the rows those of the block `q` of `other`.
    /// The transition table is built onto the union of the blocks of
    /// `other` and restricted to each block, as `Self::connect` does;
    /// blocks joined by a zero matrix are left out.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the two spectra do not come
    /// from the same space, for an unknown block, or for an operator
    /// that does not act on the space or maps a state of the block
    /// `from` outside the blocks of `other`, and the other errors of
    /// `Self::connect`.
    pub fn cross(
        &self,
        other: &Diagonalized,
        d: &Expr,
        from: usize,
        t: f64,
    ) -> Result<Vec<(usize, Matrix)>, Error> {
        if self.space != other.space {
            return Err(Error::InvalidInput(
                "Diagonalized::cross: the two spectra do not come from the same space".to_owned(),
            ));
        }
        let source = self
            .blocks
            .get(from)
            .ok_or_else(|| Error::InvalidInput(format!("Diagonalized::cross: no block {from}")))?;
        let union = other.union();
        let start = self.sector(from);
        let onto = d.transitions(&self.space, &start, &union, t)?;
        let mut out = Vec::new();
        for (to, target) in other.blocks.iter().enumerate() {
            // the entries landing in the target block, their rows and
            // columns counted in the states the blocks are made of
            let goal = other.held(to);
            let part = match d.cached_transitions(
                &self.space,
                source.basis.sector(),
                target.basis.sector(),
                t,
            ) {
                Some(cached) => cached.restrict(
                    through(target.basis.sector().states(), goal),
                    through(source.basis.sector().states(), start.states()),
                ),
                None => onto.restrict(through(union.states(), goal), |col: usize| Some(col)),
            };
            if part.is_empty() {
                continue;
            }
            let eig = match (&source.basis, &target.basis) {
                (BlockBasis::Fock(_), BlockBasis::Fock(_)) => {
                    ensure(
                        dense(target.evecs.nrows(), source.basis.len(), 1),
                        DENSE_BUDGET,
                    )?;
                    left_factor(&part, &target.evecs, source.basis.len()).matmul(&source.evecs)
                }
                _ => {
                    ensure(dense(goal.len(), start.len(), 1), DENSE_BUDGET)?;
                    let dense = projected(
                        to_dense(&part, goal.len(), start.len()),
                        &source.basis,
                        start.states(),
                        &target.basis,
                        goal,
                    );
                    if dense.raw().iter().all(|z| *z == Complex::ZERO) {
                        continue;
                    }
                    target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)
                }
            };
            out.push((to, eig));
        }
        Ok(out)
    }

    /// The entries of a transition table precomputed for the pair of
    /// sectors of the blocks `source` and `to`, the elements as they
    /// were given, their rows and columns the positions among the
    /// states the blocks are made of; `None` without such a table.
    fn precomputed(
        &self,
        op: &Expr,
        source: usize,
        start: &[State],
        to: usize,
        t: f64,
    ) -> Option<TransitionTable> {
        let (from, target) = (&self.blocks[source], &self.blocks[to]);
        let cached =
            op.cached_transitions(&self.space, from.basis.sector(), target.basis.sector(), t)?;
        Some(cached.restrict(
            through(target.basis.sector().states(), self.held(to)),
            through(from.basis.sector().states(), start),
        ))
    }

    /// The sector holding the states of all the blocks.
    fn union(&self) -> Sector {
        Sector::from_sorted(
            self.blocks
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        )
    }

    /// The blocks each operator of `ops` at time `t` connects the block
    /// `from` to, without building their matrices: per operator, the
    /// indices of the blocks `connect` lists, in ascending order. A
    /// block is listed when the operator maps one of the states the
    /// block `from` is made of onto one of the states it is made of:
    /// for projected blocks this covers `connect`, which leaves out the
    /// blocks joined by a zero matrix.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an
    /// operator that does not act on the space, and the other errors
    /// of `Expr::transitions`.
    pub fn connected(&self, from: usize, ops: &[Expr], t: f64) -> Result<Vec<Vec<usize>>, Error> {
        if from >= self.blocks.len() {
            return Err(Error::InvalidInput(format!(
                "Diagonalized::connected: no block {from}"
            )));
        }
        let union = self.union();
        let start = self.sector(from);
        // the blocks holding each state of the union
        let mut holders: Vec<Vec<usize>> = vec![Vec::new(); union.len()];
        for j in 0..self.blocks.len() {
            for state in self.held(j).iter() {
                let k = union.position(*state).expect("a state of the union");
                holders[k].push(j);
            }
        }
        let mut out = vec![Vec::new(); ops.len()];
        for (op, targets) in ops.iter().zip(&mut out) {
            let onto = op.transitions(&self.space, &start, &union, t)?;
            let mut listed = BTreeSet::new();
            for entry in onto.entries() {
                listed.extend(&holders[entry.row]);
            }
            // a table precomputed for the pair of sectors of two blocks
            // may hold an element the terms do not rebuild
            for to in 0..self.blocks.len() {
                if self
                    .precomputed(op, from, start.states(), to, t)
                    .is_some_and(|part| !part.is_empty())
                {
                    listed.insert(to);
                }
            }
            targets.extend(listed);
        }
        Ok(out)
    }
}

/// The position, in the ascending `states`, of the `index`-th state
/// of `of`: `None` outside them.
fn through<'a>(of: &'a [State], states: &'a [State]) -> impl Fn(usize) -> Option<usize> + 'a {
    move |index| states.binary_search(&of[index]).ok()
}

/// `T_to^dag D T_from` for the dense block `D` between the states
/// `start` and `goal` the block bases `from` and `to` are made of, the
/// transforms of projected blocks reduced to those states: the block
/// itself between two Fock blocks.
fn projected(
    block: Matrix,
    from: &BlockBasis,
    start: &[State],
    to: &BlockBasis,
    goal: &[State],
) -> Matrix {
    let reduced = |basis: &BlockBasis, states: &[State]| -> Option<Matrix> {
        let projection = match basis {
            BlockBasis::Fock(_) => return None,
            BlockBasis::Projected(projection) => projection,
        };
        let transform = projection.transform();
        let mut out = Matrix::zeros_shape(states.len(), transform.ncols());
        for (i, &state) in states.iter().enumerate() {
            let row = basis
                .sector()
                .position(state)
                .expect("a state of the sector");
            for k in 0..transform.ncols() {
                out.set(i, k, transform.get(row, k));
            }
        }
        Some(out)
    };
    let left = match reduced(to, goal) {
        Some(t) => t.adjoint().matmul(&block),
        None => block,
    };
    match reduced(from, start) {
        Some(t) => left.matmul(&t),
        None => left,
    }
}

/// Options of a diagonalization.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DiagOpts {
    /// Maximal size of the dense matrix of one block, and of the
    /// working memory of one round of blocks (five dense matrices per
    /// block), in bytes.
    pub budget: usize,

    /// Whether the dense blocks are diagonalized in parallel, and the
    /// rows of every eigendecomposition shared among the threads. The
    /// feature `parallel` is needed for it: without the feature the
    /// blocks are diagonalized one after the other, on one thread each,
    /// whatever the flag says.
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
    let held = held_of(&out);
    Ok(Diagonalized {
        space: space.clone(),
        blocks: out,
        emin,
        held,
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

/// The eigenbases of the dense `blocks`, one after the other, the rows
/// of every eigendecomposition on one thread too.
fn spectrums_serial(blocks: Vec<(BlockBasis, Matrix)>) -> Result<Vec<BlockSpectrum>, Error> {
    blocks
        .into_iter()
        .map(|(basis, matrix)| spectrum(basis, &matrix, false))
        .collect()
}

/// The eigenbases of the dense `blocks`, every block on a thread of the
/// pool of rayon, the order kept, the rows of every eigendecomposition
/// free to use the threads left idle.
#[cfg(feature = "parallel")]
fn spectrums_parallel(blocks: Vec<(BlockBasis, Matrix)>) -> Result<Vec<BlockSpectrum>, Error> {
    blocks
        .into_par_iter()
        .map(|(basis, matrix)| spectrum(basis, &matrix, true))
        .collect()
}

/// The eigenbasis of one dense block, the rows of its eigendecomposition
/// shared among the threads when `threads` is on.
fn spectrum(basis: BlockBasis, matrix: &Matrix, threads: bool) -> Result<BlockSpectrum, Error> {
    let (evals, evecs) = eigh_threaded(matrix, threads)?;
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

/// The diagonal of `left_factor(table, target, source) * source`, the
/// values of `Matrix::matmul` bit for bit, without the product: the
/// rows of `V^dag D` are formed one strip at a time, a strip of rows of
/// `target` serving every entry, and the strips are shared among the
/// threads when the feature `parallel` is on and the work is large.
fn diagonal_of_left_factor(
    table: &TransitionTable,
    target: &Matrix,
    source: &Matrix,
) -> Vec<Complex> {
    let rows = target.nrows();
    let cols = source.nrows();
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let entries = table.entries();
    let strip = (STRIP_BYTES / size_of::<Complex>() / cols).clamp(1, rows);
    let compute = |index: usize| {
        let first = index * strip;
        let width = strip.min(rows - first);
        // the rows of `V^dag D` of the strip, as `left_factor` builds them
        let mut left = vec![Complex::ZERO; width * cols];
        let v = target.raw();
        for entry in entries {
            let elements = &v[entry.row * rows + first..][..width];
            for (slot, &element) in left.iter_mut().skip(entry.col).step_by(cols).zip(elements) {
                *slot += element.conj() * entry.value;
            }
        }
        let mut diagonal = vec![Complex::ZERO; width];
        let u = source.raw();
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
    let strips = rows.div_ceil(strip);
    #[cfg(feature = "parallel")]
    if entries.len().saturating_mul(rows) >= PARALLEL_DIAGONAL {
        let mut diagonal = Vec::with_capacity(rows);
        for part in (0..strips).into_par_iter().map(compute).collect::<Vec<_>>() {
            diagonal.extend_from_slice(&part);
        }
        return diagonal;
    }
    (0..strips).flat_map(compute).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use crate::basis::{Charge, Factor, FactorId, Projection, Spin};
    use crate::greens::{LehmannOpts, lehmann_single};
    use crate::ops::{Elem, Term};

    use crate::testing::Rng;

    use crate::spectrum::ThermalState;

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
        let blocks: Vec<BlockSpectrum> = blocks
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
        let held = held_of(&blocks);
        Diagonalized {
            space: space.clone(),
            blocks,
            emin: 0.0,
            held,
        }
    }

    /// What `connect` owes for the operator `op` from the block
    /// `source`: `V_to^dag T_to^dag D T_from V_from` with the dense
    /// block `D` of the operator between the states the blocks are
    /// made of, placed in the shapes of the sectors, and the transforms
    /// of the projected blocks as they are.
    fn dense_links(diag: &Diagonalized, op: &Expr, source: usize) -> Vec<(usize, Matrix)> {
        let from = &diag.blocks[source];
        let union = diag.union();
        let start = diag.sector(source);
        let all = op
            .assemble(&diag.space, &start, &union, 0.0)
            .expect("assemble");
        diag.blocks
            .iter()
            .enumerate()
            .filter_map(|(j, target)| {
                let sector = target.basis.sector();
                let mut part = Matrix::zeros_shape(sector.len(), from.basis.sector().len());
                for (q, &col) in start.states().iter().enumerate() {
                    let in_sector = from
                        .basis
                        .sector()
                        .position(col)
                        .expect("a state of the sector");
                    for (row, &state) in sector.states().iter().enumerate() {
                        if let Some(in_union) = union.position(state) {
                            part.set(row, in_sector, all.get(in_union, q));
                        }
                    }
                }
                let mut dense = part;
                if let BlockBasis::Projected(projection) = &target.basis {
                    dense = projection.transform().adjoint().matmul(&dense);
                }
                if let BlockBasis::Projected(projection) = &from.basis {
                    dense = dense.matmul(projection.transform());
                }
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

    /// What `cross` owes from the block `source` of `a` to the blocks
    /// of `b`: `V_q^dag T_q^dag D T_p V_p` with the dense block `D` of
    /// the operator between the states the blocks are made of, built
    /// once onto the union of the blocks of `b`.
    fn dense_cross(
        a: &Diagonalized,
        b: &Diagonalized,
        op: &Expr,
        source: usize,
    ) -> Vec<(usize, Matrix)> {
        let from = &a.blocks[source];
        let start = a.sector(source);
        let union = b.union();
        let all = op
            .assemble(&a.space, &start, &union, 0.0)
            .expect("assemble");
        // the rows of the transform of a projected block for the states
        // it is made of
        let rows = |block: &BlockSpectrum, states: &[State]| -> Option<Matrix> {
            let projection = match &block.basis {
                BlockBasis::Fock(_) => return None,
                BlockBasis::Projected(projection) => projection,
            };
            let transform = projection.transform();
            let mut out = Matrix::zeros_shape(states.len(), transform.ncols());
            for (i, &state) in states.iter().enumerate() {
                let row = block
                    .basis
                    .sector()
                    .position(state)
                    .expect("a state of the sector");
                for k in 0..transform.ncols() {
                    out.set(i, k, transform.get(row, k));
                }
            }
            Some(out)
        };
        b.blocks
            .iter()
            .enumerate()
            .filter_map(|(j, target)| {
                // the block over the states the two blocks are made of
                let goal = b.held(j);
                let mut part = Matrix::zeros_shape(goal.len(), start.len());
                for (row, &state) in goal.iter().enumerate() {
                    let in_union = union.position(state).expect("a state of the union");
                    for col in 0..start.len() {
                        part.set(row, col, all.get(in_union, col));
                    }
                }
                let mut dense = part;
                if let Some(t) = rows(target, goal) {
                    dense = t.adjoint().matmul(&dense);
                }
                if let Some(t) = rows(from, start.states()) {
                    dense = dense.matmul(&t);
                }
                if dense.raw().iter().all(|z| *z == Complex::ZERO) {
                    return None;
                }
                Some((j, target.evecs.adjoint().matmul(&dense).matmul(&from.evecs)))
            })
            .collect()
    }

    /// `cross` is `dense_cross` from every block, within `1e-13`.
    fn assert_cross_is_dense(a: &Diagonalized, b: &Diagonalized) {
        for op in sample_ops() {
            for source in 0..a.blocks.len() {
                let expected = dense_cross(a, b, &op, source);
                let found = a.cross(b, &op, source, 0.0).expect("cross");
                assert_eq!(found.len(), expected.len(), "the block {source}");
                for ((j, found), (k, expected)) in found.iter().zip(&expected) {
                    assert_eq!(j, k);
                    let worst = found
                        .raw()
                        .iter()
                        .zip(expected.raw())
                        .map(|(x, y)| (*x - *y).abs())
                        .fold(0.0, f64::max);
                    assert!(worst <= 1e-13, "the block {source} to {j}: {worst}");
                }
            }
        }
    }

    /// `cross` is the dense block of the operator between two spectra,
    /// rotated by the eigenvectors of both: two different random
    /// eigenbases over the particle-number blocks of a Hubbard cluster,
    /// and over Fock blocks with projected ones.
    #[test]
    fn cross_is_the_rotated_dense_block_between_two_spectra() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1206);
        let blocks = fock_blocks(&space, 6);
        let a = random_eigenbases(&space, blocks.clone(), &mut rng);
        let b = random_eigenbases(&space, blocks, &mut rng);
        assert_cross_is_dense(&a, &b);
        let blocks = mixed_blocks(&space, &mut rng);
        let a = random_eigenbases(&space, blocks.clone(), &mut rng);
        let b = random_eigenbases(&space, blocks, &mut rng);
        assert_cross_is_dense(&a, &b);
    }

    /// `cross` refuses two spectra of different spaces, an unknown
    /// block and an operator mapping a state of the block outside the
    /// blocks of the other spectrum.
    #[test]
    fn cross_refuses_what_it_cannot_do() {
        let (space, _) = hubbard(2, 1.0, 4.0, 0.7);
        let (other, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1206);
        let a = random_eigenbases(&space, fock_blocks(&space, 4), &mut rng);
        let b = random_eigenbases(&space, fock_blocks(&space, 4), &mut rng);
        let c = random_eigenbases(&other, fock_blocks(&other, 6), &mut rng);
        let op = &sample_ops()[4];
        let refused = |found: Result<Vec<(usize, Matrix)>, Error>| {
            matches!(found, Err(Error::InvalidInput(_)))
        };
        assert!(refused(a.cross(&c, op, 0, 0.0)));
        assert!(refused(a.cross(&b, op, 9, 0.0)));
        // the empty and the one-particle blocks alone: `c_0^dag` leaves
        // them from every one-particle state but `|0>`
        let low = random_eigenbases(&space, fock_blocks(&space, 1), &mut rng);
        let create = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(1))]);
        assert!(refused(a.cross(&low, &create, 1, 0.0)));
    }

    /// `connect` is `V_to^dag T_to^dag D T_from V_from` with the dense
    /// block `D` of the operator between the sectors of the blocks, the
    /// rows outside the target block left out, bit for bit: the
    /// eigenvectors hold exact zeros, the operators single ladder
    /// operators, a number, their products and a sum reaching two
    /// blocks.
    #[test]
    fn connect_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let diag = random_eigenbases(&space, fock_blocks(&space, 6), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// `diagonal_of_rotated` is the diagonal of `rotated`, bit for bit,
    /// `None` where `rotated` gives `None`: single ladder operators, a
    /// number, their products and a sum, on Fock blocks and on projected
    /// ones, several strips to a block.
    #[test]
    fn the_diagonal_of_a_rotated_operator_is_the_one_of_the_matrix() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let projected = mixed_blocks(&space, &mut rng);
        for blocks in [fock_blocks(&space, 6), projected] {
            let diag = random_eigenbases(&space, blocks, &mut rng);
            for op in sample_ops() {
                for b in 0..diag.blocks.len() {
                    let diagonal = diag.diagonal_of_rotated(&op, b, b, 0.0);
                    match (diag.rotated(&op, b, b, 0.0), diagonal) {
                        (Err(expected), Err(found)) => {
                            assert_eq!(found.to_string(), expected.to_string(), "the block {b}");
                        }
                        (Ok(None), Ok(None)) => {}
                        (Ok(Some(matrix)), Ok(Some(diagonal))) => {
                            assert_eq!(diagonal.len(), matrix.nrows(), "the block {b}");
                            for (n, &value) in diagonal.iter().enumerate() {
                                assert_eq!(value, matrix.get(n, n), "the block {b}, the state {n}");
                            }
                        }
                        (rotated, diagonal) => {
                            panic!("the block {b}: {rotated:?} against {diagonal:?}");
                        }
                    }
                }
            }
        }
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

    /// Whether two lists agree element by element.
    fn agree(a: &[Complex], b: &[Complex], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (*x - *y).abs() < tolerance)
    }

    /// The annihilator of the first of two up modes over a down mode on
    /// heterogeneous blocks, the singly occupied states split by spin
    /// and the doubly occupied ones together: from the two-particle
    /// block it reaches both singly occupied blocks, one state each,
    /// where dropping a block receiving a part of the images left
    /// none, and the Green's function is the one of the particle-number
    /// sectors.
    #[test]
    fn connect_keeps_the_part_landing_in_the_block() {
        let ids: Vec<FactorId> = (0..3).map(FactorId::new).collect();
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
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
        let h = Expr::new(Complex::from(0.3), vec![Elem::Number(ids[0])])
            + Expr::new(Complex::from(-0.7), vec![Elem::Number(ids[1])])
            + Expr::new(Complex::from(1.1), vec![Elem::Number(ids[2])]);
        let block =
            |charges: &[Charge]| BlockBasis::Fock(Sector::new(&space, charges).expect("sector"));
        let blocks = vec![
            block(&[Charge::NFermion(0)]),
            block(&[Charge::NUp(1), Charge::NDown(0)]),
            block(&[Charge::NUp(0), Charge::NDown(1)]),
            block(&[Charge::NFermion(2)]),
            block(&[Charge::NFermion(3)]),
        ];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        let found = diag.connect(&c, 3, 0.0).expect("connect");
        assert_eq!(found.iter().map(|(j, _)| *j).collect::<Vec<_>>(), [1, 2]);
        assert_eq!((found[0].1.nrows(), found[0].1.ncols()), (2, 3));
        assert_eq!((found[1].1.nrows(), found[1].1.ncols()), (1, 3));
        let opts = LehmannOpts {
            channels: vec![(ids[0], ids[0])],
            ..Default::default()
        };
        let mixed = lehmann_single(
            &ThermalState::new(diag, 1.3).expect("thermal"),
            opts.clone(),
        )
        .expect("lehmann");
        let plain: Vec<BlockBasis> = (0..=3).map(|n| block(&[Charge::NFermion(n)])).collect();
        let diag = diagonalize(&h, &space, &plain, &DiagOpts::default()).expect("diagonalize");
        let sectors =
            lehmann_single(&ThermalState::new(diag, 1.3).expect("thermal"), opts).expect("lehmann");
        let taus = [0.0, 0.3, 0.7, 1.3];
        let mixed = mixed.tau(0, 0, &taus).expect("tau");
        let sectors = sectors.tau(0, 0, &taus).expect("tau");
        assert!(agree(&mixed, &sectors, 1e-14));
    }

    /// Two modes with the singly occupied sector split into its
    /// symmetric and its antisymmetric state: a projected block holds
    /// fewer states than its sector. `connected` covers the blocks
    /// `connect` lists through the states the transforms are made of,
    /// and the Lehmann representation is the one of the particle-number
    /// sectors. The Hamiltonian keeps the symmetry of the split.
    #[test]
    fn projected_blocks_of_reduced_dimension_connect() {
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
        let (eps, t) = (Complex::from(0.5), Complex::from(0.8));
        let h = Expr::new(eps, vec![Elem::Number(ids[0])])
            + Expr::new(eps, vec![Elem::Number(ids[1])])
            + Expr::new(t, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])])
            + Expr::new(t, vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])]);
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let root = Complex::from(FRAC_1_SQRT_2);
        let split = |sign: f64| {
            let transform = Matrix::from_vec(2, 1, vec![root, root.scale(sign)]);
            BlockBasis::Projected(Projection::new(one.clone(), transform).expect("projection"))
        };
        let blocks = vec![
            BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(0)]).expect("sector")),
            split(1.0),
            split(-1.0),
            BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(2)]).expect("sector")),
        ];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let mut ops = Vec::new();
        for &id in &ids {
            ops.push(Expr::new(Complex::ONE, vec![Elem::Annihilate(id)]));
            ops.push(Expr::new(Complex::ONE, vec![Elem::Create(id)]));
        }
        for source in 0..blocks.len() {
            let listed = diag.connected(source, &ops, 0.0).expect("connected");
            for (op, targets) in ops.iter().zip(&listed) {
                let found: Vec<usize> = diag
                    .connect(op, source, 0.0)
                    .expect("connect")
                    .iter()
                    .map(|(j, _)| *j)
                    .collect();
                assert!(
                    found.iter().all(|j| targets.contains(j)),
                    "the block {source}: {targets:?} do not cover {found:?}"
                );
            }
        }
        // a creation operator from the empty state reaches both projected blocks
        assert_eq!(diag.connected(0, &ops, 0.0).expect("connected")[1], [1, 2]);
        let opts = LehmannOpts {
            channels: vec![(ids[0], ids[0]), (ids[1], ids[1]), (ids[0], ids[1])],
            ..Default::default()
        };
        let mixed = lehmann_single(
            &ThermalState::new(diag, 1.0).expect("thermal"),
            opts.clone(),
        )
        .expect("lehmann");
        let plain: Vec<BlockBasis> = (0..=2)
            .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
            .collect();
        let diag = diagonalize(&h, &space, &plain, &DiagOpts::default()).expect("diagonalize");
        let sectors =
            lehmann_single(&ThermalState::new(diag, 1.0).expect("thermal"), opts).expect("lehmann");
        let taus = [0.0, 0.4, 1.0];
        for (a, b) in [(0, 0), (1, 1), (0, 1)] {
            assert!(agree(
                &mixed.tau(a, b, &taus).expect("tau"),
                &sectors.tau(a, b, &taus).expect("tau"),
                1e-14
            ));
        }
    }

    /// An operator imported from a dense block carries its transition
    /// table, the elements as they were given: the terms rebuild them as
    /// `value / amplitude * amplitude` and lose the smallest ones, the
    /// smallest number ` / 2 * 2` of a boson rounding to zero. `connect`
    /// takes the table precomputed for the pair of sectors of two
    /// blocks.
    #[test]
    fn connect_keeps_a_precomputed_table() {
        let space = Space::new(vec![
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 4,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("Space::new");
        let block =
            |charges: &[Charge]| BlockBasis::Fock(Sector::new(&space, charges).expect("sector"));
        let blocks = vec![block(&[Charge::NFermion(0)]), block(&[Charge::NFermion(1)])];
        let h = Expr::from_terms(Vec::new());
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let smallest = Complex::from(f64::from_bits(1));
        let mut a = Matrix::zeros(5);
        a.set(3, 4, smallest);
        a.set(4, 3, smallest);
        let op = Expr::from_dense_matrix(&space, blocks[0].sector(), &a).expect("import");
        let found = diag.connect(&op, 0, 0.0).expect("connect");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0);
        assert_eq!(found[0].1.get(3, 4).re.to_bits(), 1);
        assert_eq!(found[0].1.get(4, 3).re.to_bits(), 1);
    }

    /// A projected block holds one state of its sector: the operator is
    /// applied to the states the block is made of, not to the others.
    /// The annihilator of the empty mode maps nothing and connects
    /// nothing, although the other state of the sector would reach the
    /// vacuum, which lies in no block.
    #[test]
    fn a_projected_block_starts_from_its_states() {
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
        let h = Expr::from_terms(Vec::new());
        // the state with the first mode occupied, the first of the
        // singly occupied sector
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let held = Matrix::from_vec(2, 1, vec![Complex::ONE, Complex::ZERO]);
        let blocks = [BlockBasis::Projected(
            Projection::new(one, held).expect("projection"),
        )];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let empty = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[1])]);
        assert!(diag.connect(&empty, 0, 0.0).expect("connect").is_empty());
        assert_eq!(
            diag.connected(0, &[empty], 0.0).expect("connected"),
            [Vec::<usize>::new()]
        );
        // the occupied mode reaches the vacuum, outside every block
        let filled = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        assert!(matches!(
            diag.connect(&filled, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A boson of three levels, the blocks its states `n = 0` and
    /// `(n = 1 + n = 2) / sqrt 2`. The entries of `1.7e308 (b + b^dag)`
    /// between the states `n = 1` and `n = 2` of the sector exceed the
    /// largest number: none starts from the state the source block is
    /// made of, and the link of the two blocks is finite.
    #[test]
    fn the_states_outside_a_block_do_not_reach_it() {
        let space = Space::new(vec![Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 2,
        }])
        .expect("Space::new");
        let all = Sector::new(&space, &[]).expect("sector");
        let root = Complex::from(FRAC_1_SQRT_2);
        let source = Projection::new(
            all.clone(),
            Matrix::from_vec(3, 1, vec![Complex::ONE, Complex::ZERO, Complex::ZERO]),
        )
        .expect("projection");
        let target = Projection::new(all, Matrix::from_vec(3, 1, vec![Complex::ZERO, root, root]))
            .expect("projection");
        let blocks = [BlockBasis::Projected(source), BlockBasis::Projected(target)];
        let h = Expr::from_terms(Vec::new());
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let huge = Complex::from(1.7e308);
        let op = Expr::new(huge, vec![Elem::Annihilate(FactorId::new(0))])
            + Expr::new(huge, vec![Elem::Create(FactorId::new(0))]);
        let found = diag.connect(&op, 0, 0.0).expect("connect");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 1);
        assert_eq!(found[0].1.get(0, 0), huge.scale(FRAC_1_SQRT_2));
    }

    /// The options are JSON and come back.
    #[test]
    fn the_options_are_json() {
        let opts = DiagOpts {
            budget: 1234,
            parallel: false,
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: DiagOpts = serde_json::from_str(&json).expect("deserialize");
        assert_eq!((back.budget, back.parallel), (1234, false));
    }

    /// A diagonalization is JSON and comes back, its space as the
    /// factors and its blocks with their bases, eigenvalues and
    /// eigenvectors, Fock and projected: the thermal state of the
    /// reloaded spectrum gives the expectations of the original. A block
    /// with fewer eigenvalues than states, a lowest eigenvalue that is
    /// not the lowest and a Fock block twice on its sector are refused.
    #[test]
    fn the_spectrum_is_json_and_comes_back() {
        let (space, h) = hubbard(2, 1.0, 4.0, 0.0);
        let one = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let two = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projected = vec![BlockBasis::Projected(Projection::identity(two))];
        for blocks in [fock_blocks(&space, 2), projected] {
            let fock = matches!(blocks[0], BlockBasis::Fock(_));
            let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
            let json = serde_json::to_string(&diag).expect("serialize");
            let tag = if fock {
                r#""basis":{"Fock":["#
            } else {
                r#""basis":{"Projected":{"from":["#
            };
            assert!(json.starts_with(r#"{"space":[{"Fermion""#), "{json}");
            assert!(json.contains(tag), "{json}");
            let back: Diagonalized = serde_json::from_str(&json).expect("deserialize");
            let mine = ThermalState::new(diag, 5.0)
                .expect("state")
                .expectation(&one)
                .expect("n");
            let theirs = ThermalState::new(back, 5.0)
                .expect("state")
                .expectation(&one)
                .expect("n");
            assert!((mine - theirs).abs() < 1e-12, "{mine} vs {theirs}");
        }
        let blocks = fock_blocks(&space, 2);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let value = serde_json::to_value(&diag).expect("value");
        let mut broken = value.clone();
        broken["blocks"][2]["evals"] = serde_json::json!([0.0]);
        let err = serde_json::from_value::<Diagonalized>(broken).expect_err("few eigenvalues");
        assert!(err.to_string().contains("BlockSpectrum"), "{err}");
        let mut broken = value.clone();
        broken["emin"] = serde_json::json!(7.0);
        let err = serde_json::from_value::<Diagonalized>(broken).expect_err("a wrong emin");
        assert!(err.to_string().contains("Diagonalized"), "{err}");
        let mut broken = value;
        let extra = broken["blocks"][0].clone();
        broken["blocks"].as_array_mut().expect("array").push(extra);
        let err = serde_json::from_value::<Diagonalized>(broken).expect_err("a Fock block twice");
        assert!(err.to_string().contains("Diagonalized"), "{err}");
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
