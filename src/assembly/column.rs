//
// Project : RustED (风荷)
// File    : src/assembly/column.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : streaming column scans and counts of merged entries and sector leaks
//

use fir::complex::Complex;

use crate::assembly::Entry;
use crate::assembly::compile::Compiled;
use crate::assembly::storage_plan::{Outside, Stage};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::assembly::compile::chain;
use crate::assembly::storage_plan::note;
use crate::assembly::{carried, compile};

/// What the scan of the columns with the compiled terms counts: the
/// applications landing inside and outside of the sector, and the
/// entries left in the sector once they are merged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ColumnCounts {
    /// Applications landing inside the sector.
    pub(super) inside: usize,

    /// Applications landing outside of the sector.
    pub(super) outside: usize,

    /// Merged entries of the sector, the zeros dropped.
    pub(super) entries: usize,
}

/// The buffers of the scan of one column: the applications landing
/// inside and outside of the sector, and their merged forms.
pub(super) struct ColumnScan {
    /// The applications landing inside, in the order of the terms.
    entries: Vec<Entry>,

    /// The applications landing outside, in the order of the terms.
    outside: Vec<Outside>,

    /// The applications inside merged by row, the zeros dropped.
    merged: Vec<Entry>,

    /// The applications outside merged by target state.
    leaks: Vec<Outside>,
}

impl ColumnScan {
    /// The buffers of the scan of a column by `terms` terms: one
    /// application of each kind per term at most, and their merged
    /// forms.
    pub(super) fn new(terms: usize) -> ColumnScan {
        note(Stage::Workspace);
        ColumnScan {
            entries: Vec::with_capacity(terms),
            outside: Vec::with_capacity(terms),
            merged: Vec::with_capacity(terms),
            leaks: Vec::with_capacity(terms),
        }
    }

    /// Scan the column `col` with the compiled `terms`: the applications
    /// landing inside and outside, as `Expr::scan` applies them.
    /// Return the merged entries within the sector.
    pub(super) fn scan(&mut self, sector: &Sector, terms: &[Compiled], col: usize) -> &[Entry] {
        self.scan_at(terms, col, sector.state(col), |target| {
            sector.position(target)
        });
        &self.merged
    }

    /// Apply a column on a sector or a union of sectors, with `position`
    /// the inverse of the column numbering.
    fn scan_at(
        &mut self,
        terms: &[Compiled],
        col: usize,
        state: State,
        position: impl Fn(State) -> Option<usize>,
    ) {
        self.entries.clear();
        self.outside.clear();
        for term in terms {
            let Some((target, amplitude)) = chain(&term.steps, state) else {
                continue;
            };
            let value = term.coef * Complex::from(amplitude);
            // a term that leaves the state unchanged lands on the column
            // itself, without a lookup
            let row = if target == state {
                Some(col)
            } else {
                position(target)
            };
            match row {
                Some(row) => self.entries.push(Entry { row, col, value }),
                None => self.outside.push((col, target, value)),
            }
        }
        self.merge();
    }

    /// Whether any target outside survives the carried sum.
    fn leaks(&self) -> bool {
        self.leaks.iter().any(|(_, _, sum)| *sum != Complex::ZERO)
    }

    /// Merge the applications of the scanned column: the entries of
    /// equal rows summed in the order of the scan and the zeros dropped,
    /// as the transition table merges them; the applications outside
    /// summed per target state, as `Expr::transitions` sums them before
    /// it refuses a leak.
    fn merge(&mut self) {
        self.entries.sort_by_key(|entry| entry.row);
        self.merged.clear();
        for entry in self.entries.iter().copied() {
            match self.merged.last_mut() {
                Some(last) if last.row == entry.row => last.value += entry.value,
                _ => self.merged.push(entry),
            }
        }
        self.merged.retain(|entry| entry.value != Complex::ZERO);
        self.outside.sort_by_key(|&(_, target, _)| target);
        self.leaks.clear();
        let mut first = 0;
        while first < self.outside.len() {
            let (col, target) = (self.outside[first].0, self.outside[first].1);
            let last = first + self.outside[first..].partition_point(|e| e.1 == target);
            let sum = carried(self.outside[first..last].iter().map(|e| e.2));
            self.leaks.push((col, target, sum));
            first = last;
        }
    }
}

impl Expr {
    /// Visit the non-zero entries at time zero on the union of `sectors`,
    /// numbered by `position` in sector order. Only one column is buffered.
    /// A surviving leak is reported with its source state.
    pub(crate) fn visit_transitions(
        &self,
        space: &Space,
        sectors: &[Sector],
        position: impl Fn(State) -> Option<usize>,
        mut visit: impl FnMut(&Entry),
        outside: impl Fn(State) -> Error,
    ) -> Result<(), Error> {
        if let [sector] = sectors
            && let Some(table) = self.cached_transitions(space, sector, sector, 0.0)
        {
            table.entries().iter().for_each(visit);
            return Ok(());
        }
        let terms = compile(space, self, 0.0)?;
        let mut workspace = ColumnScan::new(terms.len());
        for (col, &state) in sectors.iter().flat_map(Sector::states).enumerate() {
            workspace.scan_at(&terms, col, state, &position);
            if workspace.leaks() {
                return Err(outside(state));
            }
            workspace.merged.iter().for_each(&mut visit);
        }
        Ok(())
    }
}

/// Scan the columns of the `sector` with the compiled `terms`, column by
/// column in `workspace`, and count the applications and the merged
/// entries.
///
/// # Errors
/// Returns the error of `Expr::transitions` for a column the terms map
/// outside the sector once they are summed.
pub(super) fn count(
    sector: &Sector,
    terms: &[Compiled],
    workspace: &mut ColumnScan,
) -> Result<ColumnCounts, Error> {
    let mut counts = ColumnCounts::default();
    for col in 0..sector.len() {
        workspace.scan(sector, terms, col);
        counts.inside += workspace.entries.len();
        counts.outside += workspace.outside.len();
        counts.entries += workspace.merged.len();
        if workspace.leaks() {
            return Err(Error::InvalidInput(format!(
                "Expr::transitions: a term maps column {col} outside the target sector"
            )));
        }
    }
    Ok(counts)
}
