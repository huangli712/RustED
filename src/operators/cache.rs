//
// Project : RustED (风荷)
// File    : src/operators/cache.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : transition tables and cached transitions of an operator block
//

use fir::complex::Complex;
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
        TransitionTable {
            entries: self
                .entries
                .iter()
                .filter_map(|entry| {
                    Some(Entry {
                        row: rows(entry.row)?,
                        col: columns(entry.col)?,
                        value: entry.value,
                    })
                })
                .collect(),
        }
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
}

/// A transition table precomputed for one block of an expression.
#[derive(Clone)]
pub(crate) struct CachedTransitions {
    /// The space the table was built for.
    space: Space,

    /// States of the source sector.
    from: Vec<State>,

    /// States of the target sector.
    to: Vec<State>,

    /// Time the table is valid at, `None` for every time.
    t: Option<f64>,

    /// The table.
    table: TransitionTable,
}

impl CachedTransitions {
    /// The table of the block `from -> to` of `space`, valid at time
    /// `t` or at every time when `t` is `None`.
    pub(crate) fn new(
        space: Space,
        from: Vec<State>,
        to: Vec<State>,
        t: Option<f64>,
        table: TransitionTable,
    ) -> CachedTransitions {
        CachedTransitions {
            space,
            from,
            to,
            t,
            table,
        }
    }

    /// Whether the table is the one of the block `from -> to` of
    /// `space` at time `t`.
    pub(crate) fn matches(&self, space: &Space, from: &Sector, to: &Sector, t: f64) -> bool {
        self.space == *space
            && self.from == from.states()
            && self.to == to.states()
            && self.t.is_none_or(|t0| t0 == t)
    }

    /// The table.
    pub(crate) fn table(&self) -> &TransitionTable {
        &self.table
    }
}
