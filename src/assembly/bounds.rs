//
// Project : RustED (风荷)
// File    : src/assembly/bounds.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the bounds and the bytes of an operator's candidate paths and their
//           workspaces
//

use fir::complex::Complex;

use crate::assembly::compile::{CompiledTerm, Step};
use crate::assembly::merge::Outside;
use crate::error::Error;
use crate::operators::{Entry, Expr};

/// The bytes of one entry of a transition table while it is converted:
/// its row, its column and its value.
pub(super) const ENTRY_BYTES: usize = size_of::<(usize, usize, Complex)>();

/// The bytes of one entry of a converted table, its column and its value.
pub(super) const PAIR_BYTES: usize = size_of::<usize>() + size_of::<Complex>();

/// The bytes a candidate allocates at its peak and holds once built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StorageBounds {
    /// Largest number of bytes alive at the same time while the
    /// candidate is built, the representation itself included.
    pub(super) peak: usize,

    /// Number of bytes the built representation holds.
    pub(super) resident: usize,
}

impl StorageBounds {
    /// Whether both stay within the allowances.
    pub(super) fn within(self, peak: usize, resident: usize) -> bool {
        self.peak <= peak && self.resident <= resident
    }

    /// Whether the `bounds` stay within the allowances: bounds no
    /// `usize` can hold never do.
    pub(super) fn fits(bounds: Option<StorageBounds>, peak: usize, resident: usize) -> bool {
        bounds.is_some_and(|bounds| bounds.within(peak, resident))
    }
}

/// The bytes held before the columns are counted: the compiled terms,
/// one workspace of their columns, and their sum.
#[derive(Clone, Copy)]
pub(super) struct PreparationBytes {
    /// The compiled terms.
    pub(super) terms: usize,

    /// One workspace of the columns.
    pub(super) workspace: usize,

    /// Their sum.
    pub(super) total: usize,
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
pub(super) fn csr_bounds(n: usize, dim: usize, longest: usize) -> Option<StorageBounds> {
    let (entry, pair) = (ENTRY_BYTES + PAIR_BYTES, PAIR_BYTES);
    let slots = size_of::<usize>() * 3;
    let rows = dim.checked_add(1)?;
    Some(StorageBounds {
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
/// scan, the peak the largest of its moments. The terms are compiled
/// once more for the scan, the `compiled` bytes, and released before
/// anything is merged. In the scan the `inside` applications, of the
/// size of `Entry`, and the `outside` ones, of the size of `Outside`,
/// are alive together beside the compiled terms, and the merged
/// applications outside beside them. Then the merged entries are built
/// beside the entries. Then the table, whose capacity stays that of the
/// entries, stands beside the conversion of its `n` entries. The sort of
/// a buffer takes half of its bytes, freed before the buffer of the
/// merge is reserved.
///
/// Returns `None` when a bound does not fit a `usize`.
pub(super) fn bounds_from_counts(
    inside: usize,
    outside: usize,
    n: usize,
    dim: usize,
    compiled: usize,
) -> Option<StorageBounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let scan = entry
        .checked_mul(inside)?
        .checked_add(leak.checked_mul(outside)?)?;
    let csr = csr_bounds(n, dim, n.min(dim))?;
    Some(StorageBounds {
        peak: scan
            .checked_add(leak.checked_mul(outside)?)?
            .max(compiled.checked_add(scan)?)
            .max(entry.checked_mul(inside)?.checked_mul(2)?)
            .max(entry.checked_mul(inside)?.checked_add(csr.peak)?),
        resident: csr.resident,
    })
}

/// The bounds of the transition-table candidate before any scan: at
/// most one application per state and term, each landing inside or
/// outside, so at most `dim` times `terms` of them outside in the scan
/// and as many inside in the merge and in the conversion, as many
/// merged entries; the compiled terms of `expr` beside the scan, the
/// same released before the merge.
///
/// Returns `None` when a bound does not fit a `usize`.
pub(super) fn bounds_before_scan(expr: &Expr, dim: usize) -> Option<StorageBounds> {
    let (entry, leak) = (size_of::<Entry>(), size_of::<Outside>());
    let applications = dim.checked_mul(expr.terms().len())?;
    let scan = (entry + leak).checked_mul(applications)?;
    let csr = csr_bounds(applications, dim, applications.min(dim))?;
    Some(StorageBounds {
        peak: leak
            .checked_mul(2)?
            .checked_mul(applications)?
            .max(entry.checked_mul(2)?.checked_mul(applications)?)
            .max(compiled_bytes(expr)?.checked_add(scan)?)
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
    size_of::<CompiledTerm>()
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
pub(super) fn preparation_bytes(expr: &Expr, limit: usize) -> Result<PreparationBytes, Error> {
    let terms = compiled_bytes(expr).ok_or_else(|| capacity_exceeded(usize::MAX, limit))?;
    let workspace =
        workspace_bytes(expr.terms().len()).ok_or_else(|| capacity_exceeded(usize::MAX, limit))?;
    let total = terms
        .checked_add(workspace)
        .ok_or_else(|| capacity_exceeded(usize::MAX, limit))?;
    Ok(PreparationBytes {
        terms,
        workspace,
        total,
    })
}

/// `Error::CapacityExceeded` for `requested` bytes against `limit`.
pub(super) fn capacity_exceeded(requested: usize, limit: usize) -> Error {
    Error::CapacityExceeded { requested, limit }
}
