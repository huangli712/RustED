//
// Project : RustED (风荷)
// File    : src/diagonalization/operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the operator blocks between the eigenbases of a diagonalization:
//           the rotated dense blocks and the blocks an operator connects
//

use std::collections::BTreeSet;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::assembly::TransitionTable;
use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::full::Diagonalized;
use crate::error::Error;
use crate::hilbert::{Sector, State};
use crate::operators::Expr;

use crate::budget::DENSE_BUDGET;

use crate::assembly::to_dense;
use crate::budget::{dense, ensure};
use crate::diagonalization::full::{diagonal_of_left_factor, left_factor, projected, through};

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
                    dense(target.evecs.nrows(), source.basis.len(), 1),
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
    /// the blocks, `Error::CapacityExceeded` when a dense block or the
    /// dense form of a projection exceeds the budget of 2 GiB, and the
    /// other errors of `Expr::transitions`.
    pub fn connect(&self, op: &Expr, from: usize, t: f64) -> Result<Vec<(usize, DenseMat)>, Error> {
        self.linked(self, op, from, t, "Diagonalized::connect")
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
    ) -> Result<Vec<(usize, DenseMat)>, Error> {
        if self.space != other.space {
            return Err(Error::InvalidInput(
                "Diagonalized::cross: the two spectra do not come from the same space".to_owned(),
            ));
        }
        self.linked(other, d, from, t, "Diagonalized::cross")
    }

    /// The blocks of the spectrum `other` the operator `op` at time `t`
    /// connects the block `from` of this spectrum to, each with its
    /// matrix elements `V_q^dag T_q^dag O T_p V_p` between the
    /// eigenstates: what `Self::connect` asks of the spectrum itself and
    /// `Self::cross` of another one of the same space. The errors name
    /// the `caller`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block, the errors of
    /// the transition tables, and `Error::CapacityExceeded` when a dense
    /// block or the dense form of a projection exceeds the budget.
    fn linked(
        &self,
        other: &Diagonalized,
        op: &Expr,
        from: usize,
        t: f64,
        caller: &str,
    ) -> Result<Vec<(usize, DenseMat)>, Error> {
        let source = self
            .blocks
            .get(from)
            .ok_or_else(|| Error::InvalidInput(format!("{caller}: no block {from}")))?;
        let union = other.union();
        // the states the source block is made of, and the transitions
        // of the operator from them onto every state of the blocks
        let start = self.sector(from);
        let onto = op.transitions(&self.space, &start, &union, t)?;
        let mut out = Vec::new();
        for (to, target) in other.blocks.iter().enumerate() {
            // the entries landing in the target block, their rows and
            // columns counted in the states the blocks are made of
            let goal = other.held(to);
            // a table precomputed for the pair of sectors of the two
            // blocks comes as it was given, in place of the entries of
            // the operator from the states of the source block
            let part = match op.cached_transitions(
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
                    )?;
                    if dense.as_slice().iter().all(|z| *z == Complex::ZERO) {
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
    pub(super) fn union(&self) -> Sector {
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
