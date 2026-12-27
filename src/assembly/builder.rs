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
use crate::assembly::plan::{Stage, StorageBounds};
use crate::assembly::rows::FockRows;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;

use crate::assembly::column::count;
use crate::assembly::compile;
use crate::assembly::compile::adjoint_of;
use crate::assembly::hermiticity::check_by_streaming;
use crate::assembly::plan::{
    compilation_bytes, compiled_bytes, csr_bounds, exceeded, note, scan_bounds, table_bounds,
    workspace_bytes,
};
use crate::assembly::projection::to_matrix;
use crate::budget::ensure;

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
    // a. the precomputed table: borrowed, converted when the conversion fits
    if let Some(cached) = expr.cached_transitions(space, sector, sector, 0.0) {
        let longest = cached.len().min(dim);
        if table
            && StorageBounds::fits(
                csr_bounds(cached.len(), dim, longest),
                peak_allowance,
                resident_allowance,
            )
        {
            return Ok(Action::Table {
                matrix: to_matrix(cached, dim, check)?,
                diagonal: OnceLock::new(),
            });
        }
        // the cached table is not cloned for the other candidates
        return by_rows(
            space,
            expr,
            sector,
            check,
            peak_allowance,
            resident_allowance,
            false,
        );
    }
    // b. the transition table from the bounds before any scan
    if table
        && StorageBounds::fits(
            scan_bounds(dim, expr.terms().len()),
            peak_allowance,
            resident_allowance,
        )
    {
        let applications = dim * expr.terms().len();
        let table =
            expr.transitions_within(space, sector, sector, 0.0, applications, applications)?;
        return Ok(Action::Table {
            matrix: to_matrix(&table, dim, check)?,
            diagonal: OnceLock::new(),
        });
    }
    by_rows(
        space,
        expr,
        sector,
        check,
        peak_allowance,
        resident_allowance,
        table,
    )
}

/// The rows path: the expression compiled, its columns counted once,
/// then the transition table built from the counts when `table` and the
/// counts fit the allowances, otherwise the adjoint kept, its
/// Hermiticity checked by streaming when `check`.
///
/// # Errors
/// Returns the errors of `build`.
fn by_rows<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    let dim = sector.len();
    // c. the compiled terms and one workspace of the columns
    let (terms_bytes, workspace, total) = compilation_bytes(expr, peak_allowance)?;
    ensure(total, peak_allowance)?;
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(expr.terms().len());
    let counts = count(sector, &terms, &mut column)?;
    if table
        && StorageBounds::fits(
            table_bounds(counts.inside, counts.outside, counts.entries, dim),
            peak_allowance,
            resident_allowance,
        )
    {
        // the compiled terms and the workspace go before the table is built
        drop(column);
        drop(terms);
        let table =
            expr.transitions_within(space, sector, sector, 0.0, counts.inside, counts.outside)?;
        return Ok(Action::Table {
            matrix: to_matrix(&table, dim, check)?,
            diagonal: OnceLock::new(),
        });
    }
    // d. the rows path
    drop(column);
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
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    drop(terms);
    Ok(Action::Rows(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    }))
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
    note(Stage::Compilation);
    let terms = compile(space, expr, 0.0)?;
    let mut column = ColumnScan::new(expr.terms().len());
    count(sector, &terms, &mut column)?;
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
    note(Stage::Adjoint);
    let adjoint = adjoint_of(&terms);
    Ok(FockRows {
        sector,
        adjoint,
        diagonal: OnceLock::new(),
    })
}
