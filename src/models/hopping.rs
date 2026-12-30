//
// Project : RustED (风荷)
// File    : src/models/hopping.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the hopping integrals on a lattice and their flux phases
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::error::Error;
use crate::models::lattice::{Bond, Kind, Lattice};
use crate::operators::{Elem, Expr, Term};

use crate::models::model::at;

/// The hopping of a lattice model by shells of distance, and the flux
/// through the lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct Hopping {
    /// The hopping amplitude `t[s]` of the shell `s` of distance, taken
    /// as it is: a bond `(i, j)` of the shell contributes
    /// `t[s] (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`. The shells
    /// beyond those of the lattice are not used.
    pub t: Vec<f64>,

    /// The flux in units of `2 pi`: on a periodic chain the flux through
    /// the whole ring, carried by the bond across the boundary; on the
    /// square and the cubic lattice the flux through one plaquette in
    /// the Landau gauge, `flux lx ly` flux quanta in all and so a whole
    /// number; zero on the other lattices and on an open chain.
    pub flux: f64,
}

/// A hopping over one bond: from the site `from` to the site `to`, with
/// its amplitude, its phase and the displacement of the bond.
pub(super) struct BondHopping {
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) amplitude: f64,
    pub(super) phase: f64,
    pub(super) vector: [f64; 3],
}

/// The extent of the lattice along the axis `axis`: one more than the
/// largest coordinate of a site.
fn extent(lattice: &Lattice, axis: usize) -> f64 {
    (0..lattice.sites())
        .map(|site| lattice.position(site)[axis])
        .fold(0.0, f64::max)
        + 1.0
}

/// Whether the first shell of the lattice holds a bond across the
/// boundary along the axis `axis`.
///
/// # Errors
///
/// Returns the errors of `Lattice::neighbours`.
fn wraps(lattice: &Lattice, axis: usize) -> Result<bool, Error> {
    Ok(lattice.shells() > 0
        && lattice
            .neighbours(0)?
            .iter()
            .any(|bond| bond.vector[axis] < -0.5))
}

/// Check the flux `flux` for the lattice: free on a periodic chain, a
/// whole number of flux quanta over the plaquettes of the square and
/// the cubic lattice, and refused elsewhere.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a flux on a chain that is not periodic,
/// for a number of flux quanta on the plaquettes that is not whole and for a
/// lattice of neither kind, and the errors of `wraps`.
fn check_flux(name: &str, lattice: &Lattice, flux: f64) -> Result<(), Error> {
    if flux == 0.0 {
        return Ok(());
    }
    let plaquettes = match lattice.kind() {
        Kind::Chain => {
            if !wraps(lattice, 0)? {
                return Err(Error::InvalidInput(format!(
                    "{name}: the flux needs a periodic chain"
                )));
            }
            return Ok(());
        }
        Kind::Square => lattice.cells() as f64,
        Kind::Cubic => extent(lattice, 0).powi(2),
        _ => {
            return Err(Error::InvalidInput(format!(
                "{name}: the flux needs a periodic chain, a square or a cubic lattice"
            )));
        }
    };
    let total = flux * plaquettes;
    if (total - total.round()).abs() > 1e-9 {
        return Err(Error::InvalidInput(format!(
            "{name}: {flux} flux quanta on {plaquettes} plaquettes is not a whole number"
        )));
    }
    Ok(())
}

/// The phase of the hopping over the bond `bond` of the first shell
/// under the flux `flux`: the whole flux of the ring on the bond across
/// the boundary of a chain; on the square and the cubic lattice the
/// Landau gauge, `f x` on a bond along `+y` in the column `x`, `- f lx y`
/// on the bond along `+x` across the boundary in the row `y`, with
/// `f = 2 pi flux`, the bonds being taken from the site of the smaller
/// index; zero on the other bonds.
fn flux_phase(lattice: &Lattice, bond: &Bond, flux: f64) -> f64 {
    let f = 2.0 * PI * flux;
    let step = |axis: usize| bond.vector[axis].round() as i32;
    let (along_x, along_y) = (step(0), step(1));
    match lattice.kind() {
        Kind::Chain if along_x < 0 => f,
        Kind::Square | Kind::Cubic => {
            let from = lattice.position(bond.from);
            if along_y > 0 {
                f * from[0]
            } else if along_y < 0 {
                -f * from[0]
            } else if along_x < 0 {
                f * extent(lattice, 0) * from[1]
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

/// The hoppings over the bonds of the shells `0 .. hopping.t.len()` of
/// the lattice, each with the phase of the flux and the Peierls phase
/// `a d_axis` of the vector potential `a`.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for an axis that is not one of the three, and
/// the errors of `check_flux` and of `Lattice::neighbours`.
pub(super) fn hops(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
) -> Result<Vec<BondHopping>, Error> {
    if axis >= 3 {
        return Err(Error::InvalidInput(format!(
            "{name}: the axis {axis} is not one of the three axes"
        )));
    }
    check_flux(name, lattice, hopping.flux)?;
    let mut out = Vec::new();
    for shell in 0..hopping.t.len().min(lattice.shells()) {
        // a shell of the amplitude zero gives terms of the coefficient
        // zero in every order: left out
        if hopping.t[shell] == 0.0 {
            continue;
        }
        for bond in lattice.neighbours(shell)? {
            let flux = if shell == 0 {
                flux_phase(lattice, &bond, hopping.flux)
            } else {
                0.0
            };
            out.push(BondHopping {
                from: bond.from,
                to: bond.to,
                amplitude: hopping.t[shell],
                phase: flux + a * bond.vector[axis],
                vector: bond.vector,
            });
        }
    }
    Ok(out)
}

/// The hopping terms of the lattice: `order` `0` gives the hopping,
/// `1` its first and `2` its second derivative with respect to the
/// vector potential `a` along the axis `axis`.
///
/// # Errors
///
/// Returns the errors of `hops`.
pub(crate) fn bond_terms(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
    order: usize,
) -> Result<Expr, Error> {
    let mut terms = Vec::new();
    for step in hops(lattice, hopping, name, axis, a)? {
        let forward = Complex::from_polar(step.amplitude, step.phase);
        let backward = forward.conj();
        let (forward, backward) = match order {
            0 => (forward, backward),
            1 => {
                let d = step.vector[axis];
                (forward * Complex::I * d, backward * Complex::I * (-d))
            }
            _ => {
                let d = step.vector[axis] * step.vector[axis];
                (forward * (-d), backward * (-d))
            }
        };
        // a bond across the axis gives terms of the coefficient zero in the
        // two orders of the derivative: left out, a coefficient that is not
        // a number staying
        if forward == Complex::ZERO && backward == Complex::ZERO {
            continue;
        }
        for spin in 0..2 {
            let (i, j) = (at(step.from, spin), at(step.to, spin));
            terms.push(Term::new(
                forward,
                vec![Elem::Create(i), Elem::Annihilate(j)],
            ));
            terms.push(Term::new(
                backward,
                vec![Elem::Create(j), Elem::Annihilate(i)],
            ));
        }
    }
    Ok(Expr::from_terms(terms))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::Charge;

    use crate::testing::operator_block;

    /// The current and the kinetic energy of the bonds along an axis are,
    /// to the bit, those of the terms over every bond of the lattice, the
    /// bonds across the axis included with the coefficient zero.
    #[test]
    fn the_terms_left_out_change_no_operator() {
        let square = Lattice::square(3, 3, [true; 2]).expect("square");
        let (t, flux) = (1.3, 1.0 / 3.0);
        let hopping = Hopping { t: vec![t], flux };
        let charges = [Charge::NUp(2), Charge::NDown(2)];
        for axis in 0..3 {
            for order in 1..=2 {
                let built = bond_terms(&square, &hopping, "bond_terms", axis, 0.0, order)
                    .expect("the terms");
                let mut terms = Vec::new();
                for bond in square.neighbours(0).expect("bonds") {
                    let forward = Complex::from_polar(t, flux_phase(&square, &bond, flux));
                    let backward = forward.conj();
                    let (forward, backward) = match order {
                        1 => {
                            let d = bond.vector[axis];
                            (forward * Complex::I * d, backward * Complex::I * (-d))
                        }
                        _ => {
                            let d = bond.vector[axis] * bond.vector[axis];
                            (forward * (-d), backward * (-d))
                        }
                    };
                    for spin in 0..2 {
                        let (i, j) = (at(bond.from, spin), at(bond.to, spin));
                        terms.push(Term::new(
                            forward,
                            vec![Elem::Create(i), Elem::Annihilate(j)],
                        ));
                        terms.push(Term::new(
                            backward,
                            vec![Elem::Create(j), Elem::Annihilate(i)],
                        ));
                    }
                }
                let every = operator_block(&Expr::from_terms(terms), 9, &charges);
                let left_out = operator_block(&built, 9, &charges);
                assert_eq!(left_out, every, "the axis {axis}, the order {order}");
            }
        }
    }
}
