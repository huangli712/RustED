//
// Project : RustED (风荷)
// File    : src/assembly/builder.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the construction of the action of an operator on a Fock block: the
//           candidate among the dense table, the rows path and the compressed
//           tables, chosen within the allowances
//

use std::sync::OnceLock;

use crate::assembly::Action;
use crate::assembly::column::ColumnScan;
use crate::assembly::compile::Compiled;
use crate::assembly::memory::StorageBounds;
use crate::assembly::rows::FockRows;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::{Expr, TransitionTable};
use crate::sparse::CsrExt;

#[cfg(test)]
use crate::testing::Stage;

use crate::assembly::compile::{adjoint_of, compile};
use crate::assembly::hermiticity::check_by_streaming;
use crate::assembly::memory::{compilation_bytes, compiled_bytes, csr_bounds};
use crate::assembly::memory::{exceeded, scan_bounds, table_bounds, workspace_bytes};
use crate::budget::ensure;

#[cfg(test)]
use crate::testing::note;

/// A scan is needed only when neither a cache hit nor the conservative
/// bounds decide the representation. Retain its compiled terms for rows.
enum Candidate<'a> {
    Cached(&'a TransitionTable),
    Table {
        inside: usize,
        outside: usize,
    },
    Rows {
        terms: Vec<Compiled>,
        bytes: usize,
        workspace: usize,
    },
}

/// The representation of the operator `expr` on the Fock `sector` of
/// `space` at the time `0.0`, Hermitian or not by `check`, within the
/// `peak_allowance` bytes it may allocate at its peak and the
/// `resident_allowance` bytes it may hold once built; the transition
/// table is a candidate unless `table` is false. The candidates are
/// tried in this order and the first one whose bounds fit both
/// allowances is taken: the precomputed table of the expression, the
/// transition table from the bounds before any scan, the transition
/// table from the counts of a scan of the compiled terms, the rows path.
/// The expression and the sector are borrowed, what the caller holds
/// already is not charged.
///
/// The Hermiticity check of the rows path is the one of
/// `Csr::check_hermitian`: every entry `H_rc` against `conj(H_cr)` and
/// the tolerance over the Frobenius norm of the entries. The norm is
/// summed column by column, so the tolerance differs from that of the
/// sparse matrix by rounding alone.
///
/// # Errors
/// Returns `Error::InvalidInput` for an operator that names a factor
/// outside `space`, does not act on the kind of factor it names, holds a
/// non-finite coefficient or maps a state outside the sector once its
/// terms are summed, `Error::HermiticityViolation` when `check` and the
/// block is not Hermitian, and `Error::CapacityExceeded` when no
/// candidate fits the allowances.
pub(super) fn build<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    let dim = sector.len();
    let limits = StorageBounds {
        peak: peak_allowance,
        resident: resident_allowance,
    };
    let (terms, terms_bytes, workspace) = match choose(space, expr, sector, limits, table)? {
        Candidate::Cached(cached) => return to_matrix(cached, dim, check),
        Candidate::Table { inside, outside } => {
            let table = expr.transitions_within(space, sector, sector, 0.0, inside, outside)?;
            return to_matrix(&table, dim, check);
        }
        Candidate::Rows {
            terms,
            bytes,
            workspace,
        } => (terms, bytes, workspace),
    };
    ensure(terms_bytes, resident_allowance)?;
    ensure(
        terms_bytes
            .checked_mul(2)
            .ok_or_else(|| exceeded(usize::MAX, peak_allowance))?,
        peak_allowance,
    )?;
    if check {
        check_by_streaming(
            sector,
            &terms,
            None,
            terms_bytes,
            workspace,
            peak_allowance,
            0,
        )?;
    }
    #[cfg(test)]
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    drop(terms);
    Ok(Action::Rows(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    }))
}

fn choose<'a>(
    space: &Space,
    expr: &'a Expr,
    sector: &Sector,
    limits: StorageBounds,
    table: bool,
) -> Result<Candidate<'a>, Error> {
    sector.check_space(space, "Action::on_block")?;
    let dim = sector.len();
    let fits = |bounds| table && StorageBounds::fits(bounds, limits.peak, limits.resident);
    let cached = expr.cached_transitions(space, sector, sector, 0.0);
    if let Some(cached) = cached {
        if fits(csr_bounds(cached.len(), dim, cached.len().min(dim))) {
            return Ok(Candidate::Cached(cached));
        }
    } else if fits(scan_bounds(dim, expr.terms().len())) {
        let applications = dim * expr.terms().len();
        return Ok(Candidate::Table {
            inside: applications,
            outside: applications,
        });
    }
    let (bytes, workspace, total) = compilation_bytes(expr, limits.peak)?;
    ensure(total, limits.peak)?;
    #[cfg(test)]
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(expr.terms().len());
    let counts = column.count(sector, &terms)?;
    if cached.is_none()
        && fits(table_bounds(
            counts.inside,
            counts.outside,
            counts.entries,
            dim,
        ))
    {
        Ok(Candidate::Table {
            inside: counts.inside,
            outside: counts.outside,
        })
    } else {
        Ok(Candidate::Rows {
            terms,
            bytes,
            workspace,
        })
    }
}

/// Predict the full call's choice without allocating its table or adjoint.
pub(super) fn table_under(
    space: &Space,
    expr: &Expr,
    sector: &Sector,
    peak: usize,
    resident: usize,
) -> Result<bool, Error> {
    match choose(space, expr, sector, StorageBounds { peak, resident }, true) {
        Ok(Candidate::Rows { .. }) | Err(Error::CapacityExceeded { .. }) => Ok(false),
        Ok(_) => Ok(true),
        Err(error) => Err(error),
    }
}

/// Convert a square table and check its Hermiticity when requested.
fn to_matrix(table: &TransitionTable, dim: usize, check: bool) -> Result<Action<'static>, Error> {
    #[cfg(test)]
    note(Stage::Conversion);
    let matrix = table.to_csr(dim, dim);
    if check {
        matrix.check_hermitian()?;
    }
    Ok(Action::Table {
        matrix,
        diagonal: OnceLock::new(),
    })
}

/// The operator `expr` on the Fock states of the `sector`, for its
/// compression into a structured projection of it: the terms compiled,
/// the leak rule of `Expr::transitions` run over every state of the
/// sector, the Hermiticity of the operator checked by streaming over the
/// states the `held` marks when `check`, the adjoint kept; no transition
/// table, nothing dense. The `beside` bytes are held by the caller
/// during the construction, the lookup tables and the marks.
///
/// # Errors
/// Returns the errors of `compile` and the refusals of
/// `Expr::transitions`, `Error::CapacityExceeded` when the compiled
/// terms, a workspace or the ranges of the check do not fit the
/// allowances, and `Error::HermiticityViolation` when `check` and the
/// operator is not Hermitian on the states held.
pub(super) fn compressed<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    held: Option<&[bool]>,
    check: bool,
    allowances: StorageBounds,
    beside: usize,
) -> Result<FockRows<'a>, Error> {
    let within_peak = |bytes: usize| {
        ensure(
            bytes
                .checked_add(beside)
                .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
            allowances.peak,
        )
    };
    let terms_bytes = compiled_bytes(expr).ok_or_else(|| exceeded(usize::MAX, allowances.peak))?;
    let workspace =
        workspace_bytes(expr.terms().len()).ok_or_else(|| exceeded(usize::MAX, allowances.peak))?;
    within_peak(
        terms_bytes
            .checked_add(workspace)
            .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
    )?;
    #[cfg(test)]
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(expr.terms().len());
    column.count(sector, &terms)?;
    drop(column);
    ensure(terms_bytes, allowances.resident)?;
    within_peak(
        terms_bytes
            .checked_mul(2)
            .ok_or_else(|| exceeded(usize::MAX, allowances.peak))?,
    )?;
    if check {
        check_by_streaming(
            sector,
            &terms,
            held,
            terms_bytes,
            workspace,
            allowances.peak,
            beside,
        )?;
    }
    #[cfg(test)]
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    Ok(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    })
}
