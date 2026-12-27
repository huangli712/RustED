//
// Project : RustED (风荷)
// File    : src/models/tj.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the t-J model on clusters and lattices
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::models::{Hopping, Lattice, Model};
use crate::operators::{Elem, Expr, Term};

use crate::models::fermions::{at, chemical_potential, fermions};
use crate::models::hopping::steps;

/// The t-J model on the lattice: the hopping of `hopping` kept out of
/// the doubly occupied sites and the exchange
/// `j[s] (S_i . S_j - n_i n_j / 4)` over the bonds of the shells
/// `0 .. j.len()`, and `- mu N`; the spin `s` of the site `i` is the
/// mode `2 i + s`. A hop of the spin `s` from the site `b` to the site
/// `a` is written `(1 - n_{a, -s}) c^dag_{as} c_{bs} (1 - n_{b, -s})`.
///
/// The expression is the t-J Hamiltonian on the states without a
/// doubly occupied site, which it leaves: a hop is kept out of the
/// doubly occupied sites and the exchange never makes one. A state
/// with a doubly occupied site does not belong to the Hilbert space
/// of the t-J model, and the expression is not its Hamiltonian
/// there. Diagonalize it on a block of the states without double
/// occupancy, or compare it with a reference taken in the same states.
/// A shell of `hopping.t` of the amplitude zero and a shell of `j` of the
/// exchange zero write no term.
///
/// # Errors
/// Returns `Error::InvalidInput` when `hopping.t` is shorter than `j`
/// and for a flux the lattice does not take, and the errors of
/// `Lattice::neighbours` and of `Space::new`.
pub fn tj_lattice(
    lattice: &Lattice,
    hopping: &Hopping,
    j: Vec<f64>,
    mu: f64,
) -> Result<Model, Error> {
    if hopping.t.len() < j.len() {
        return Err(Error::InvalidInput(format!(
            "tj_lattice: the hopping covers {} shells, the exchange {}",
            hopping.t.len(),
            j.len()
        )));
    }
    let sites = lattice.sites();
    let space = Space::new(fermions(sites))?;
    let mut terms = Vec::new();
    for (shell, &exchange) in j.iter().enumerate().take(lattice.shells()) {
        if exchange != 0.0 {
            for bond in lattice.neighbours(shell)? {
                terms.extend(superexchange(bond.from, bond.to, exchange));
            }
        }
    }
    for step in steps(lattice, hopping, "tj_lattice", 0, 0.0)? {
        for spin in 0..2 {
            let (other, a, b) = (1 - spin, at(step.from, spin), at(step.to, spin));
            let forward = Complex::from_polar(step.amplitude, step.phase);
            terms.push(Term::new(
                forward,
                vec![
                    Elem::Project(at(step.from, other), 0),
                    Elem::Create(a),
                    Elem::Annihilate(b),
                    Elem::Project(at(step.to, other), 0),
                ],
            ));
            terms.push(Term::new(
                forward.conj(),
                vec![
                    Elem::Project(at(step.to, other), 0),
                    Elem::Create(b),
                    Elem::Annihilate(a),
                    Elem::Project(at(step.from, other), 0),
                ],
            ));
        }
    }
    terms.extend(chemical_potential(sites, mu));
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
}

/// The terms of the exchange `j (S_i . S_j - n_i n_j / 4)` between the
/// fermion sites `i` and `j`, with `S^z = (n_up - n_down) / 2` and
/// `S^+ = c^dag_up c_down`: `- j (n_iu n_jd + n_id n_ju) / 2` and the two
/// spin exchanges `j / 2`, the terms of `S_i . S_j` and of `n_i n_j / 4`
/// on the diagonal cancelling each other.
fn superexchange(i: usize, j: usize, exchange: f64) -> Vec<Term> {
    let (iu, id, ju, jd) = (at(i, 0), at(i, 1), at(j, 0), at(j, 1));
    let half = Complex::from(exchange / 2.0);
    let number = |a: FactorId, b: FactorId, coef: Complex| {
        Term::new(coef, vec![Elem::Number(a), Elem::Number(b)])
    };
    vec![
        number(iu, jd, half.scale(-1.0)),
        number(id, ju, half.scale(-1.0)),
        Term::new(
            half,
            vec![
                Elem::Create(iu),
                Elem::Annihilate(id),
                Elem::Create(jd),
                Elem::Annihilate(ju),
            ],
        ),
        Term::new(
            half,
            vec![
                Elem::Create(id),
                Elem::Annihilate(iu),
                Elem::Create(ju),
                Elem::Annihilate(jd),
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use fir::math::max_abs_diff_real;

    use crate::blocks::{BlockBasis, Projection};
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, Sector};

    use super::super::hubbard::hubbard_lattice;
    use crate::diagonalization::diagonalize;
    use crate::testing::spectrum;

    /// The eigenvalues of the model on the states of the sector of the
    /// charges without a doubly occupied site among the `sites` sites.
    fn singly_occupied_levels(model: &Model, sites: usize, charges: &[Charge]) -> Vec<f64> {
        let sector = Sector::new(&model.space, charges).expect("sector");
        let kept: Vec<usize> = sector
            .states()
            .iter()
            .enumerate()
            .filter(|&(_, &state)| (0..sites).all(|site| ((state >> (2 * site)) & 3) != 3))
            .map(|(position, _)| position)
            .collect();
        let mut transform = DenseMat::zeros_shape(sector.len(), kept.len());
        for (column, &row) in kept.iter().enumerate() {
            transform.set(row, column, Complex::ONE);
        }
        let basis = BlockBasis::Projected(Projection::new(sector, transform).expect("projection"));
        diagonalize(
            &model.hamiltonian,
            &model.space,
            &[basis],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize")
        .blocks()[0]
            .evals
            .clone()
    }

    /// The t-J ring against the numpy reference, at half filling and
    /// with one hole.
    #[test]
    fn tj_ring_against_the_reference() {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let model = tj_lattice(
            &lattice,
            &Hopping {
                t: vec![-1.0],
                flux: 0.0,
            },
            vec![0.3],
            0.0,
        )
        .expect("model");
        let half = [-0.9, -0.6, -0.3, -0.3, -0.3, 0.0];
        let hole = [
            -2.038533865071371,
            -2.038533865071371,
            -2.0,
            -1.45,
            -1.15,
            0.0,
            0.0,
            0.55,
            0.85,
            1.438533865071371,
            1.438533865071371,
            2.0,
        ];
        let found = singly_occupied_levels(&model, 4, &[Charge::NUp(2), Charge::NDown(2)]);
        assert_eq!(found.len(), 6);
        assert!(max_abs_diff_real(&found, &half) < 1e-10);
        let found = singly_occupied_levels(&model, 4, &[Charge::NUp(2), Charge::NDown(1)]);
        assert_eq!(found.len(), 12);
        assert!(max_abs_diff_real(&found, &hole) < 1e-10);
    }

    /// At half filling the levels of the t-J ring are the lowest ones of
    /// the Hubbard ring at strong coupling, to the order `t^3 / U^2`.
    #[test]
    fn tj_ring_is_the_hubbard_ring_at_strong_coupling() {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let hopping = Hopping {
            t: vec![-1.0],
            flux: 0.0,
        };
        let tj = tj_lattice(&lattice, &hopping, vec![4.0 / 1000.0], 0.0).expect("model");
        let hubbard = hubbard_lattice(&lattice, &hopping, &[1000.0; 4], 0.0).expect("model");
        let charges = [Charge::NUp(2), Charge::NDown(2)];
        let low = singly_occupied_levels(&tj, 4, &charges);
        let sector = Sector::new(&hubbard.space, &charges).expect("sector");
        let high = spectrum(&hubbard, &[BlockBasis::Fock(sector)]);
        assert_eq!(low.len(), 6);
        assert!(max_abs_diff_real(&low, &high[..6]) < 1e-6);
    }

    /// A shell of zero hopping or zero exchange writes no term.
    #[test]
    fn hubbard_and_tj_leave_out_zero_coefficients() {
        let ring = Lattice::chain(4, true).expect("ring");
        let sites = ring.sites();
        let bonds = ring.neighbours(0).expect("bonds").len();
        let hopping = |t: f64| Hopping {
            t: vec![t],
            flux: 0.0,
        };
        let terms = |model: &Model| model.hamiltonian.terms().len();

        let exchange = superexchange(0, 1, 1.0).len();
        let hopping_only = tj_lattice(&ring, &hopping(1.0), vec![0.0], 0.0).expect("no exchange");
        let tj = tj_lattice(&ring, &hopping(1.0), vec![1.0], 0.0).expect("t-J");
        assert_eq!(terms(&hopping_only), 4 * bonds);
        assert_eq!(terms(&tj), 4 * bonds + exchange * bonds);

        let atomic = hubbard_lattice(&ring, &hopping(0.0), &vec![1.0; sites], 0.5).expect("atomic");
        assert_eq!(terms(&atomic), 3 * sites);
        let hubbard =
            hubbard_lattice(&ring, &hopping(1.0), &vec![1.0; sites], 0.0).expect("Hubbard");
        assert_eq!(terms(&hubbard), 4 * bonds + sites);
    }
}
