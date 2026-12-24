//
// Project : RustED (风荷)
// File    : src/ops/table.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the transition table between two Fock sectors: its entries and the
//           table merged from them
//

use fir::complex::Complex;

use crate::error::Error;
use crate::sparse::Csr;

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
    entries: Vec<Entry>,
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

    /// The table of `entries`, sorted and merged.
    pub(crate) fn from_entries(entries: Vec<Entry>) -> TransitionTable {
        merge(entries)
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
    /// # Errors
    /// Returns the errors of `Csr::from_entries`.
    pub fn to_csr(&self, rows: usize, cols: usize) -> Result<Csr, Error> {
        self.to_csr_within(rows, cols, None)
    }

    /// `to_csr` with the buffers of the conversion reserved: the buffer
    /// that sorts a row for `longest` entries at most when it is given,
    /// the other buffers for the entries of the table.
    ///
    /// # Errors
    /// Returns the errors of `Csr::from_entries`.
    pub(crate) fn to_csr_within(
        &self,
        rows: usize,
        cols: usize,
        longest: Option<usize>,
    ) -> Result<Csr, Error> {
        let entries = self
            .entries
            .iter()
            .map(|entry| (entry.row, entry.col, entry.value))
            .collect();
        Csr::from_entries_within(rows, cols, entries, longest)
    }
}

/// Sort the entries by `(col, row)` and merge equal positions.
pub(super) fn merge(mut entries: Vec<Entry>) -> TransitionTable {
    entries.sort_by_key(|entry| (entry.col, entry.row));
    let mut merged: Vec<Entry> = Vec::with_capacity(entries.len());
    for entry in entries {
        match merged.last_mut() {
            Some(last) if last.col == entry.col && last.row == entry.row => {
                last.value += entry.value;
            }
            _ => merged.push(entry),
        }
    }
    merged.retain(|entry| entry.value != Complex::ZERO);
    TransitionTable { entries: merged }
}
