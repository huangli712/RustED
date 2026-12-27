//
// Project : RustED (风荷)
// File    : src/assembly/plan.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of the paths of an operator: the bounds and the bytes of
//           their candidates, the slices and the threads they share the
//           work by and the count of the allocations the tests observe
//

#[cfg(test)]
use std::cell::Cell;

use std::mem::size_of;

use fir::complex::Complex;

use crate::assembly::Entry;
use crate::assembly::compile::{Compiled, Step};
use crate::error::Error;
use crate::hilbert::State;
use crate::operators::Expr;

/// An application of a term landing outside the sector: its column, the
/// target state and its value.
pub(super) type Outside = (usize, State, Complex);

/// Rows of one task of the product: the rows are handed to the threads
/// in slices of this many, the sum of a row is never split.
pub(super) const ROWS: usize = 4096;

/// The threads a parallel check of the columns may use.
#[cfg(feature = "parallel")]
pub(super) fn threads() -> usize {
    fir::parallel::available_threads()
}

/// The threads a parallel check of the columns may use.
#[cfg(not(feature = "parallel"))]
pub(super) fn threads() -> usize {
    1
}

/// An allocation the tests of the admission tell apart.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    /// The conversion of a transition table into a sparse matrix.
    Conversion,

    /// The compilation of the expression.
    Compilation,

    /// The buffers of the scan of a column.
    Workspace,

    /// The adjoint of the compiled terms.
    Adjoint,
}

/// The allocations started on this thread, one counter per stage.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Allocations {
    /// Conversions started.
    pub(crate) conversions: usize,

    /// Compilations started.
    pub(crate) compilations: usize,

    /// Column workspaces started.
    pub(crate) workspaces: usize,

    /// Adjoints started.
    pub(crate) adjoints: usize,
}

#[cfg(test)]
thread_local! {
    /// The allocations started on this thread.
    static ALLOCATED: Cell<Allocations> = const {
        Cell::new(Allocations {
            conversions: 0,
            compilations: 0,
            workspaces: 0,
            adjoints: 0,
        })
    };
}

/// Count the start of a `stage` on this thread; nothing outside the
/// tests.
#[cfg(test)]
pub(super) fn note(stage: Stage) {
    ALLOCATED.with(|allocated| {
        let mut count = allocated.get();
        match stage {
            Stage::Conversion => count.conversions += 1,
            Stage::Compilation => count.compilations += 1,
            Stage::Workspace => count.workspaces += 1,
            Stage::Adjoint => count.adjoints += 1,
        }
        allocated.set(count);
    });
}

/// Count the start of a `stage` on this thread; nothing outside the
/// tests.
#[cfg(not(test))]
pub(super) fn note(_: Stage) {}

/// The allocations started on this thread, for the tests of the other
/// modules.
#[cfg(test)]
pub(crate) fn allocations() -> Allocations {
    ALLOCATED.with(Cell::get)
}

/// Forget the allocations started so far, for the tests of the other
/// modules.
#[cfg(test)]
pub(crate) fn forget_allocations() {
    ALLOCATED.with(|allocated| allocated.set(Allocations::default()));
}

/// The bytes a candidate allocates at its peak and holds once built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Bounds {
    /// Largest number of bytes alive at the same time while the
    /// candidate is built, the representation itself included.
    pub(super) peak: usize,

    /// Number of bytes the built representation holds.
    pub(super) resident: usize,
}

impl Bounds {
    /// Whether both stay within the allowances.
    pub(super) fn within(self, peak: usize, resident: usize) -> bool {
        self.peak <= peak && self.resident <= resident
    }

    /// Whether the `bounds` stay within the allowances: bounds no
    /// `usize` can hold never do.
    pub(super) fn fits(bounds: Option<Bounds>, peak: usize, resident: usize) -> bool {
        bounds.is_some_and(|bounds| bounds.within(peak, resident))
    }
}

/// What the scan of the columns with the compiled terms counts: the
/// applications landing inside and outside of the sector, and the
/// entries left in the sector once they are merged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Counts {
    /// Applications landing inside the sector.
    pub(super) inside: usize,

    /// Applications landing outside of the sector.
    pub(super) outside: usize,

    /// Merged entries of the sector, the zeros dropped.
    pub(super) entries: usize,
}

/// The bounds of the conversion of a table of `n` entries on `dim` rows
/// whose longest row holds at most `longest` entries, by `size_of`: the
/// tuples, the sorted columns and values, three arrays of `dim + 1`
/// slots and the sorting buffer of one row at the peak, under three
/// times `longest` entries while it grows in `Csr::from_entries`; the
/// columns, the values and the row pointers resident, their capacity
/// kept.
///
/// Returns `None` when a bound does not fit a `usize`.
pub(super) fn csr_bounds(n: usize, dim: usize, longest: usize) -> Option<Bounds> {
    let entry = size_of::<(usize, usize, Complex)>() + size_of::<usize>() + size_of::<Complex>();
    let pair = size_of::<usize>() + size_of::<Complex>();
    let slots = size_of::<usize>() * 3;
    let rows = dim.checked_add(1)?;
    Some(Bounds {
        peak: entry
            .checked_mul(n)?
            .checked_add(slots.checked_mul(rows)?)?
            .checked_add(pair.checked_mul(longest)?.checked_mul(3)?)?,
        resident: pair
            .checked_mul(n)?
            .checked_add(size_of::<usize>() * rows)?,
    })
}

/// The bounds of the transition-table candidate from the counts of a
/// scan, the peak the largest of its three moments. In the scan the
/// `inside` applications, of the size of `Entry`, and the `outside`
/// ones, of the size of `Outside`, are alive together, and the merged
/// applications outside beside them. Then the merged entries are built
/// beside the entries. Then the table, whose capacity stays that of the
/// entries, stands beside the conversion of its `n` entries. The sort of
/// a buffer takes half of its bytes, freed before the buffer of the
/// merge is reserved.
///
/// Returns `None` when a bound does not fit a `usize`.
pub(super) fn table_bounds(inside: usize, outside: usize, n: usize, dim: usize) -> Option<Bounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let scan = entry
        .checked_mul(inside)?
        .checked_add(leak.checked_mul(outside)?)?;
    let csr = csr_bounds(n, dim, n.min(dim))?;
    Some(Bounds {
        peak: scan
            .checked_add(leak.checked_mul(outside)?)?
            .max(entry.checked_mul(inside)?.checked_mul(2)?)
            .max(entry.checked_mul(inside)?.checked_add(csr.peak)?),
        resident: csr.resident,
    })
}

/// The bounds of the transition-table candidate before any scan: at
/// most one application per state and term, each landing inside or
/// outside, so at most `dim` times `terms` of them outside in the scan
/// and as many inside in the merge and in the conversion, as many
/// merged entries.
///
/// Returns `None` when a bound does not fit a `usize`.
pub(super) fn scan_bounds(dim: usize, terms: usize) -> Option<Bounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let applications = dim.checked_mul(terms)?;
    let csr = csr_bounds(applications, dim, applications.min(dim))?;
    Some(Bounds {
        peak: leak
            .checked_mul(2)?
            .checked_mul(applications)?
            .max(entry.checked_mul(2)?.checked_mul(applications)?)
            .max(entry.checked_mul(applications)?.checked_add(csr.peak)?),
        resident: csr.resident,
    })
}

/// The bytes of one compiled representation of the expression: its
/// terms and their steps, reserved as they are compiled.
///
/// Returns `None` when the bound does not fit a `usize`.
pub(super) fn compiled_bytes(expr: &Expr) -> Option<usize> {
    let steps = expr
        .terms()
        .iter()
        .try_fold(0usize, |sum, term| sum.checked_add(term.ops.len()))?;
    size_of::<Compiled>()
        .checked_mul(expr.terms().len())?
        .checked_add(size_of::<Step>().checked_mul(steps)?)
}

/// The bytes of one workspace of a column scan: the applications inside
/// and outside, at most one per term, their merged forms and the buffer
/// that sorts them, within three times the bytes of both kinds of
/// applications.
///
/// Returns `None` when the bound does not fit a `usize`.
pub(super) fn workspace_bytes(terms: usize) -> Option<usize> {
    (size_of::<Entry>() + size_of::<Outside>())
        .checked_mul(3)?
        .checked_mul(terms)
}

/// The bytes of the compiled terms of `expr` and of one workspace of
/// their columns, and their sum: what is held before the columns are
/// counted.
///
/// # Errors
/// Returns `Error::CapacityExceeded` for a count of bytes no `usize` can
/// hold.
pub(super) fn compilation_bytes(expr: &Expr, limit: usize) -> Result<(usize, usize, usize), Error> {
    let terms = compiled_bytes(expr).ok_or_else(|| exceeded(usize::MAX, limit))?;
    let workspace =
        workspace_bytes(expr.terms().len()).ok_or_else(|| exceeded(usize::MAX, limit))?;
    let total = terms
        .checked_add(workspace)
        .ok_or_else(|| exceeded(usize::MAX, limit))?;
    Ok((terms, workspace, total))
}

/// `Error::CapacityExceeded` for `requested` bytes against `limit`.
pub(super) fn exceeded(requested: usize, limit: usize) -> Error {
    Error::CapacityExceeded { requested, limit }
}
