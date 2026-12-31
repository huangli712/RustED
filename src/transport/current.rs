//
// Project : RustED (风荷)
// File    : src/transport/current.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the current and the bond operators of a lattice: the derivatives
//           of the Peierls phases with respect to the vector potential
//

use crate::error::Error;
use crate::models::{Hopping, Lattice};
use crate::operators::Expr;

use crate::models::bond_terms;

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
/// `Lattice::bonds`.
pub fn lattice_current(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "lattice_current", axis, 0.0, 1)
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
/// `Lattice::bonds`.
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
/// `Lattice::bonds`.
pub(super) fn current_at(
    lattice: &Lattice,
    hopping: &Hopping,
    axis: usize,
    a: f64,
) -> Result<Expr, Error> {
    bond_terms(lattice, hopping, "current_at", axis, a, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;

    use crate::hilbert::{Charge, Spin};
    use crate::operators::{Elem, Expr, Term};

    use crate::models::hubbard_chain;
    use crate::models::hubbard_peierls;
    use crate::testing::{deviation, hamiltonian_block, hermiticity_violation, operator_block};

    /// The matrix `x a + y b + z c`.
    fn blend(a: &DenseMat, x: f64, b: &DenseMat, y: f64, c: &DenseMat, z: f64) -> DenseMat {
        let mut out = DenseMat::zeros_shape(a.nrows(), a.ncols());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                out.set(i, j, a.get(i, j) * x + b.get(i, j) * y + c.get(i, j) * z);
            }
        }
        out
    }

    /// The current and the kinetic energy of the bonds are the first
    /// and the second derivative of the Peierls Hamiltonian with
    /// respect to the vector potential.
    #[test]
    fn current_and_bond_kinetic_are_the_peierls_derivatives() {
        let charges = [Charge::NUp(1), Charge::NDown(1)];
        let h = 1e-4;
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 1.0 / 3.0,
        };
        let (u, mu) = ([4.0; 9], 0.5);
        let hamiltonian = |axis: usize, a: f64| {
            hamiltonian_block(
                &hubbard_peierls(&lattice, &hopping, &u, mu, axis, a).expect("model"),
                &charges,
            )
        };
        for axis in 0..2 {
            let j = operator_block(
                &lattice_current(&lattice, &hopping, axis).expect("current"),
                9,
                &charges,
            );
            let tau = operator_block(
                &bond_kinetic(&lattice, &hopping, axis).expect("kinetic"),
                9,
                &charges,
            );
            assert!(hermiticity_violation(&j) < 1e-14);
            assert!(hermiticity_violation(&tau) < 1e-14);
            let (plus, zero, minus) = (
                hamiltonian(axis, h),
                hamiltonian(axis, 0.0),
                hamiltonian(axis, -h),
            );
            let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
            assert!(deviation(&first, &j) < 1e-7);
            let second = blend(
                &plus,
                1.0 / (h * h),
                &zero,
                -2.0 / (h * h),
                &minus,
                1.0 / (h * h),
            );
            assert!(deviation(&second, &tau) < 1e-7);
        }

        // an open chain without flux, from a Hamiltonian written by hand
        let chain = Lattice::chain(4, false).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let hand = |a: f64| {
            let model = hubbard_chain(4, 0.0, 0.0, 0.0).expect("chain");
            let mut terms = Vec::new();
            for bond in chain.bonds(0).expect("bonds") {
                for spin in [Spin::Up, Spin::Down] {
                    let (x, y) = (model.mode(bond.from, spin), model.mode(bond.to, spin));
                    let z = Complex::from_polar(1.0, a * bond.vector[0]);
                    terms.push(Term::new(z, vec![Elem::Create(x), Elem::Annihilate(y)]));
                    terms.push(Term::new(
                        z.conj(),
                        vec![Elem::Create(y), Elem::Annihilate(x)],
                    ));
                }
            }
            operator_block(&Expr::from_terms(terms), 4, &charges)
        };
        let j = operator_block(
            &lattice_current(&chain, &hopping, 0).expect("current"),
            4,
            &charges,
        );
        let (plus, zero, minus) = (hand(h), hand(0.0), hand(-h));
        let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
        assert!(deviation(&first, &j) < 1e-7);
    }

    /// A bond across the axis gives terms of the coefficient zero to
    /// the current and to the kinetic energy of the bonds, left out;
    /// a hopping that is not a number keeps its terms.
    #[test]
    fn current_and_kinetic_leave_out_zero_coefficients() {
        let hopping = |t: f64| Hopping {
            t: vec![t],
            flux: 0.0,
        };
        let square = Lattice::square(3, 3, [true; 2]).expect("square");
        let bonds = square.bonds(0).expect("bonds");
        let along = |axis: usize| bonds.iter().filter(|bond| bond.vector[axis] != 0.0).count();
        let number = |operator: &Expr| operator.terms().len();
        for axis in 0..2 {
            let operator = lattice_current(&square, &hopping(1.0), axis).expect("current");
            assert_eq!(number(&operator), 4 * along(axis));
            let kinetic = bond_kinetic(&square, &hopping(1.0), axis).expect("kinetic");
            assert_eq!(number(&kinetic), 4 * along(axis));
            // a coefficient that is not a number is not zero: left in
            let undefined =
                lattice_current(&square, &hopping(f64::NAN), axis).expect("not a number");
            assert_eq!(number(&undefined), 4 * bonds.len());
            // a coefficient that is tiny is not zero either: left in
            let tiny = lattice_current(&square, &hopping(1e-13), axis).expect("tiny");
            assert_eq!(number(&tiny), 4 * along(axis));
        }
        // the axis normal to the plane: no bond along it, no term
        let normal = lattice_current(&square, &hopping(1.0), 2).expect("current");
        assert_eq!(number(&normal), 0);
    }

    /// An axis that is not one of the three is refused, the message
    /// naming the function asked.
    #[test]
    fn wrong_axes_are_refused() {
        let lattice = Lattice::square(3, 3, [true; 2]).expect("the lattice");
        let plain = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let message = |result: Result<Expr, Error>| match result {
            Err(Error::InvalidInput(message)) => message,
            Ok(_) => panic!("not refused"),
            Err(other) => panic!("{other:?}"),
        };
        assert!(message(lattice_current(&lattice, &plain, 3)).starts_with("lattice_current:"));
        assert!(message(bond_kinetic(&lattice, &plain, 3)).starts_with("bond_kinetic:"));
    }
}
