//
// Project : RustED (风荷)
// File    : src/assembly/table.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the transition table between two Fock sectors: its entries and the
//           table merged from them
//

use fir::complex::Complex;
use fir::sparse::Csr;

use crate::assembly::storage_plan::Outside;
use crate::operators::cache::{Entry, TransitionTable};

use crate::assembly::carried;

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

/// Sort the entries by `(col, row)` and merge equal positions.
pub(super) fn merge(mut entries: Vec<Entry>) -> TransitionTable {
    let mut merged = Vec::new();
    merge_entries(&mut entries, &mut merged);
    TransitionTable { entries: merged }
}

pub(super) fn merge_entries(entries: &mut [Entry], merged: &mut Vec<Entry>) {
    merge_by(
        entries,
        merged,
        |e| ((e.col, e.row), e.value),
        |(col, row), value| Entry { col, row, value },
    );
}

pub(super) fn merge_outside(entries: &mut [Outside], merged: &mut Vec<Outside>) {
    merge_by(
        entries,
        merged,
        |&(col, state, value)| ((col, state), value),
        |(col, state), value| (col, state, value),
    );
}

/// Preserve term order for each destination. Changing the sector must
/// never change whether the very same entry survives cancellation.
fn merge_by<T, K: Ord>(
    entries: &mut [T],
    merged: &mut Vec<T>,
    unpack: impl Fn(&T) -> (K, Complex),
    pack: impl Fn(K, Complex) -> T,
) {
    entries.sort_by_key(|e| unpack(e).0);
    merged.clear();
    // Reserve only after the stable sort releases its temporary buffer.
    merged.reserve_exact(entries.len());
    for group in entries.chunk_by(|a, b| unpack(a).0 == unpack(b).0) {
        let (key, first) = unpack(&group[0]);
        let value = if group.len() == 1 {
            first
        } else {
            carried(group.iter().map(|e| unpack(e).1))
        };
        if value != Complex::ZERO {
            merged.push(pack(key, value));
        }
    }
}
