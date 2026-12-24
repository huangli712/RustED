//
// Project : RustED (风荷)
// File    : src/models/current.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the current and the bond operators of a lattice: the derivatives
//           of the Peierls phases with respect to the vector potential
//

use crate::error::Error;
use crate::ops::Expr;

use crate::models::hopping::{Hopping, bond_terms};
use crate::models::lattice::Lattice;

/// The current operator `J_axis = dH / dA` at the vector potential
/// zero: under the Peierls substitution `phi -> phi + A d_axis` on
/// every bond, the first derivative of the hopping of the lattice with
/// respect to `A`, a bond `(i, j, d)` of the shell `s` contributing
/// `i t[s] d_axis (e^{i phi} c^dag_i c_j - e^{-i phi} c^dag_j c_i)` per
/// spin. A bond across the axis writes no term, its terms being of the
/// coefficient zero; a hopping that is not a number keeps its terms.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub fn lattice_current(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
    current_at(lattice, hopping, axis, 0.0)
}

/// The kinetic energy of the bonds `tau_axis = d^2H / dA^2` at the
/// vector potential zero: under the Peierls substitution
/// `phi -> phi + A d_axis` on every bond, the second derivative of the
/// hopping of the lattice with respect to `A`, a bond `(i, j, d)` of
/// the shell `s` contributing
/// `- t[s] d_axis^2 (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`
/// per spin. A bond across the axis writes no term, its terms being of
/// the coefficient zero; a hopping that is not a number keeps its terms.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub fn bond_kinetic(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "bond_kinetic", axis, 0.0, 2)
}

/// The current operator at the vector potential `a` along the axis
/// `axis`: the first derivative of the Peierls phases of the bonds with
/// respect to `a`. The vector potential zero gives `lattice_current`. The terms
/// of a bond across the axis are left out as in `lattice_current`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take
/// and for an axis that is not `0`, `1` or `2`, and the errors of
/// `Lattice::neighbours`.
pub(crate) fn current_at(
    lattice: &Lattice,
    hopping: &Hopping,
    axis: usize,
    a: f64,
) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "current_at", axis, a, 1)
}
