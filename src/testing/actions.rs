//
// Project : RustED (风荷)
// File    : src/testing/actions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the actions of the unit tests: an operator on a Fock sector
//           through `Action::on_sector_within`
//

use crate::assembly::Action;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;

use crate::budget::DENSE_BUDGET;

/// The Hermitian operator `expr` on the Fock `sector` of `space` at
/// the time `0.0`, checked to be Hermitian, through the candidates of
/// `Action::on_sector_within` under the default allowances: for the tests of the Fock
/// paths, the entries of the spectrum go through `Action::on_block`.
///
/// # Errors
/// Returns the errors of `Action::on_sector_within`.
pub(crate) fn hermitian_action<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
) -> Result<Action<'a>, Error> {
    Action::on_sector_within(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, true)
}

/// The operator `expr` on the Fock `sector` of `space` at the time
/// `0.0`, Hermitian or not, taken as `hermitian_action` takes a
/// Hermitian one; for the tests.
///
/// # Errors
/// Returns the errors of `Action::on_sector_within`.
pub(crate) fn general_action<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
) -> Result<Action<'a>, Error> {
    Action::on_sector_within(space, expr, sector, false, DENSE_BUDGET, DENSE_BUDGET, true)
}

/// The operator `expr` on the Fock `sector` of `space`, Hermitian when
/// `check`, through the candidates of `Action::on_sector_within` within the
/// `peak_allowance` bytes the construction may allocate at its peak and
/// the `resident_allowance` bytes the representation may hold once built,
/// the transition-table candidate taken only when `table`: for the tests
/// of the admission of the Fock paths.
///
/// # Errors
/// Returns the errors of `Action::on_sector_within`.
pub(crate) fn action_within<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    Action::on_sector_within(
        space,
        expr,
        sector,
        check,
        peak_allowance,
        resident_allowance,
        table,
    )
}
