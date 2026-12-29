//
// Project : RustED (风荷)
// File    : src/testing/actions.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the actions of the unit tests: an operator on a Fock sector
//           through `build`, a dense matrix through its sparse form
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::assembly::Action;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;

use crate::budget::DENSE_BUDGET;

use crate::assembly::builder::build;

/// The Hermitian operator `expr` on the Fock `sector` of `space` at
/// the time `0.0`, checked to be Hermitian, through the candidates of
/// `build` under the default allowances: for the tests of the Fock
/// paths, the entries of the spectrum go through `Action::on_block`.
///
/// # Errors
/// Returns the errors of `build`.
pub(crate) fn hermitian_action<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
) -> Result<Action<'a>, Error> {
    build(space, expr, sector, true, DENSE_BUDGET, DENSE_BUDGET, true)
}

/// The operator `expr` on the Fock `sector` of `space` at the time
/// `0.0`, Hermitian or not, taken as `hermitian_action` takes a
/// Hermitian one; for the tests.
///
/// # Errors
/// Returns the errors of `build`.
pub(crate) fn general_action<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
) -> Result<Action<'a>, Error> {
    build(space, expr, sector, false, DENSE_BUDGET, DENSE_BUDGET, true)
}

/// The operator `expr` on the Fock `sector` of `space`, Hermitian when
/// `check`, through the candidates of `build` within the
/// `peak_allowance` bytes the construction may allocate at its peak and
/// the `resident_allowance` bytes the representation may hold once built,
/// the transition-table candidate taken only when `table`: for the tests
/// of the admission of the Fock paths.
///
/// # Errors
/// Returns the errors of `build`.
pub(crate) fn action_within<'a>(
    space: &Space,
    expr: &Expr,
    sector: &'a Sector,
    check: bool,
    peak_allowance: usize,
    resident_allowance: usize,
    table: bool,
) -> Result<Action<'a>, Error> {
    build(
        space,
        expr,
        sector,
        check,
        peak_allowance,
        resident_allowance,
        table,
    )
}

/// The action through the sparse matrix of the dense `matrix`: the
/// transition-table representation of a block assembled by
/// `Expr::assemble_projected`, for the tests of the spectrum.
pub(crate) fn action_of_matrix(matrix: &DenseMat) -> Action<'static> {
    let (rows, cols) = (matrix.nrows(), matrix.ncols());
    let entries: Vec<(usize, usize, Complex)> = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (r, c, matrix.get(r, c))))
        .filter(|(_, _, value)| *value != Complex::ZERO)
        .collect();
    Action::from_csr(Csr::from_entries(rows, cols, entries))
}
