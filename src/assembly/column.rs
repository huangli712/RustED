//
// Project : RustED (风荷)
// File    : src/assembly/column.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : streaming column scans and counts of merged entries and sector leaks
//

use fir::complex::Complex;

use crate::assembly::compile::CompiledTerm;
use crate::assembly::memory::PreparationBytes;
use crate::assembly::merge::Outside;
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::{Entry, Expr};

use crate::assembly::compile::{chain, compile};
use crate::assembly::memory::{capacity_exceeded, preparation_bytes};
use crate::assembly::merge::{merge_entries, merge_outside};
use crate::budget::ensure;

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
        ColumnScan {
            entries: Vec::with_capacity(terms),
            outside: Vec::with_capacity(terms),
            merged: Vec::with_capacity(terms),
            leaks: Vec::with_capacity(terms),
        }
    }

    /// Scan the column `col` with the compiled `terms`: the applications
    /// landing inside and outside, as the scan of `Expr::transitions`
    /// applies them.
    /// Return the merged entries within the sector.
    pub(super) fn scan(&mut self, sector: &Sector, terms: &[CompiledTerm], col: usize) -> &[Entry] {
        self.scan_at(terms, col, sector.state(col), |target| {
            sector.position(target)
        });
        &self.merged
    }

    /// Apply a column on a sector or a union of sectors, with `position`
    /// the inverse of the column numbering.
    fn scan_at(
        &mut self,
        terms: &[CompiledTerm],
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

    /// Entries outside the sector from the last scan, merged by target state.
    pub(super) fn leaks(&self) -> &[Outside] {
        &self.leaks
    }

    /// Whether any target outside survives the compensated sum.
    fn leaking(&self) -> bool {
        !self.leaks.is_empty()
    }

    /// Merge the applications of the scanned column: the entries of
    /// equal rows summed in the order of the scan and the zeros dropped,
    /// as the transition table merges them; the applications outside
    /// summed per target state, as `Expr::transitions` sums them before
    /// it refuses a leak.
    fn merge(&mut self) {
        merge_entries(&mut self.entries, &mut self.merged);
        merge_outside(&mut self.outside, &mut self.leaks);
    }

    /// Scan the columns of the `sector` with the compiled `terms` and
    /// count the applications and the merged entries.
    ///
    /// # Errors
    /// Returns the error of `Expr::transitions` for a column the terms map
    /// outside the sector once they are summed.
    pub(super) fn count(
        &mut self,
        sector: &Sector,
        terms: &[CompiledTerm],
    ) -> Result<ColumnCounts, Error> {
        let mut counts = ColumnCounts::default();
        for col in 0..sector.len() {
            self.scan(sector, terms, col);
            counts.inside += self.entries.len();
            counts.outside += self.outside.len();
            counts.entries += self.merged.len();
            if self.leaking() {
                return Err(Error::InvalidInput(format!(
                    "Expr::transitions: a term maps column {col} outside the target sector"
                )));
            }
        }
        Ok(counts)
    }
}

/// The compiled terms of an expression on a sector with the counts of a
/// scan of their columns: what the candidates after the precomputed table
/// and the bounds before any scan are decided on, and the rows path built
/// from.
pub(super) struct CountedTerms {
    /// The compiled terms.
    pub(super) terms: Vec<CompiledTerm>,

    /// The bytes held before the count, the terms and one workspace.
    pub(super) preparation: PreparationBytes,

    /// The counts of the scan of the columns.
    pub(super) counts: ColumnCounts,
}

/// The terms of `expr` compiled and their columns on the Fock states of
/// the `sector` counted, which runs the rule of `Expr::transitions` that
/// the terms map no column outside the sector once they are summed. The
/// `beside` bytes are held by the caller during the construction.
///
/// # Errors
/// Returns the errors of `compile`, the refusals of `Expr::transitions`
/// for a leak, and `Error::CapacityExceeded` when the compiled terms and
/// a workspace do not fit beside the `beside` bytes within the `peak`
/// bytes.
pub(super) fn count_columns(
    space: &Space,
    expr: &Expr,
    sector: &Sector,
    peak: usize,
    beside: usize,
) -> Result<CountedTerms, Error> {
    let preparation = preparation_bytes(expr, peak)?;
    ensure(
        preparation
            .total
            .checked_add(beside)
            .ok_or_else(|| capacity_exceeded(usize::MAX, peak))?,
        peak,
    )?;
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(terms.len());
    let counts = column.count(sector, &terms)?;
    drop(column);
    Ok(CountedTerms {
        terms,
        preparation,
        counts,
    })
}

/// Visit the non-zero entries at time zero on the union of `sectors`,
/// numbered by `position` in sector order. Only one column is buffered.
/// A surviving leak is reported with its source state.
pub(crate) fn visit_transitions(
    expr: &Expr,
    space: &Space,
    sectors: &[Sector],
    position: impl Fn(State) -> Option<usize>,
    mut visit: impl FnMut(&Entry),
    outside: impl Fn(State) -> Error,
) -> Result<(), Error> {
    if let [sector] = sectors
        && let Some(table) = expr.cached_transitions(space, sector, sector)
    {
        table.entries().iter().for_each(visit);
        return Ok(());
    }
    let terms = compile(space, expr, 0.0)?;
    let mut workspace = ColumnScan::new(terms.len());
    for (col, &state) in sectors.iter().flat_map(Sector::states).enumerate() {
        workspace.scan_at(&terms, col, state, &position);
        if workspace.leaking() {
            return Err(outside(state));
        }
        workspace.merged.iter().for_each(&mut visit);
    }
    Ok(())
}
