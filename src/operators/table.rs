//
// Project : RustED (风荷)
// File    : src/operators/table.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : transition tables of an operator block and the table an
//           expression keeps for its block
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::hilbert::{Sector, Space, State};

/// One non-zero entry `value` of an operator block at `(row, col)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    /// Row: the position in the target sector.
    pub row: usize,

    /// Column: the position in the source sector.
    pub col: usize,

    /// Matrix element.
    pub value: Complex,
}

/// The non-zero entries of an operator block between two sectors,
/// sorted by `(col, row)` with equal positions merged.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionTable {
    /// The merged entries.
    pub(crate) entries: Vec<Entry>,
}

impl TransitionTable {
    /// The table of the `entries`, sorted by `(col, row)` with equal
    /// positions merged.
    pub(crate) fn from_entries(entries: Vec<Entry>) -> TransitionTable {
        TransitionTable { entries }
    }

    /// The merged entries, sorted by `(col, row)`.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the table has no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries whose row and column `rows` and `columns` keep, as
    /// the positions they give.
    ///
    /// # Panics
    /// Panics when the table has more rows or columns than the mappings
    /// index.
    pub(crate) fn restrict<R, C>(&self, rows: R, columns: C) -> TransitionTable
    where
        R: Fn(usize) -> Option<usize>,
        C: Fn(usize) -> Option<usize>,
    {
        TransitionTable::from_entries(
            self.entries
                .iter()
                .filter_map(|entry| {
                    Some(Entry {
                        row: rows(entry.row)?,
                        col: columns(entry.col)?,
                        value: entry.value,
                    })
                })
                .collect(),
        )
    }

    /// The sparse matrix of the table, a block with `rows` rows and
    /// `cols` columns, built from the entries alone: no dense block is
    /// formed on the way.
    ///
    /// # Panics
    /// Panics when an entry lies outside the block, as
    /// `Csr::from_entries` does.
    pub fn to_csr(&self, rows: usize, cols: usize) -> Csr {
        let entries = self
            .entries
            .iter()
            .map(|entry| (entry.row, entry.col, entry.value))
            .collect();
        Csr::from_entries(rows, cols, entries)
    }

    /// The dense matrix of the table, with `rows` rows and `cols`
    /// columns: every entry at its position, the other elements zero.
    ///
    /// # Panics
    /// Panics when `rows` or `cols` is zero, and when an entry lies
    /// outside the matrix.
    pub fn to_dense(&self, rows: usize, cols: usize) -> DenseMat {
        let mut out = DenseMat::zeros_shape(rows, cols);
        for entry in &self.entries {
            out.set(entry.row, entry.col, entry.value);
        }
        out
    }
}

/// A transition table precomputed for the block of one sector of an
/// expression, at every time.
#[derive(Clone)]
pub(super) struct CachedTransitions {
    /// The space the table was built for.
    pub(super) space: Space,

    /// The states of the sector, the source and the target of the block.
    pub(super) states: Vec<State>,

    /// The table.
    pub(super) table: TransitionTable,
}

impl CachedTransitions {
    /// Whether the table is the one of the block `from -> to` of `space`.
    pub(super) fn matches(&self, space: &Space, from: &Sector, to: &Sector) -> bool {
        self.space == *space && from.states() == to.states() && self.states == from.states()
    }

    /// The table.
    pub(super) fn table(&self) -> &TransitionTable {
        &self.table
    }
}
