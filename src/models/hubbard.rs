//
// Project : RustED (风荷)
// File    : src/models/hubbard.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hubbard and t-J models on clusters and lattices
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::error::Error;
use crate::models::{Hopping, Lattice, Model};
use crate::ops::{Elem, Expr, Term};

use crate::models::hopping::{at, bond_terms, chemical_potential, fermions, steps};

/// A Hubbard cluster of `n_sites` sites with one orbital per site, in
/// the form of the Feynman reference: the spin-orbital `(i, sigma)`
/// is the mode `2 i + sigma` (`sigma` 0 up, 1 down) and
/// `K = sum_i eps_i n_i + sum_i U_i n_iup n_idn - mu N
/// + sum_(i,j,t) t sum_sigma (c^dag_is c_js + c^dag_js c_is)`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty cluster, lists of the
/// wrong lengths or a bond that is not between two distinct sites, and
/// the errors of `Space::new`.
pub fn hubbard_cluster(
    n_sites: usize,
    eps: &[f64],
    hopping: &[(usize, usize, f64)],
    u: &[f64],
    mu: f64,
) -> Result<Model, Error> {
    if n_sites == 0 {
        return Err(Error::InvalidInput(
            "hubbard_cluster: at least one site".to_owned(),
        ));
    }
    if eps.len() != n_sites || u.len() != n_sites {
        return Err(Error::InvalidInput(format!(
            "hubbard_cluster: one eps and one U per site, got {} and {} for {n_sites} sites",
            eps.len(),
            u.len()
        )));
    }
    for &(i, j, _) in hopping {
        if i >= n_sites || j >= n_sites || i == j {
            return Err(Error::InvalidInput(format!(
                "hubbard_cluster: the bond ({i}, {j}) is not between two distinct sites"
            )));
        }
    }
    let ids: Vec<FactorId> = (0..2 * n_sites).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .map(|id| Factor::Fermion {
                site: id.index() / 2,
                orbital: 0,
                spin: if id.index() % 2 == 0 {
                    Spin::Up
                } else {
                    Spin::Down
                },
            })
            .collect(),
    )?;
    let at = |site: usize, spin: usize| ids[2 * site + spin];
    let mut terms = Vec::new();
    for site in 0..n_sites {
        for spin in 0..2 {
            terms.push(Term::new(
                Complex::from(eps[site] - mu),
                vec![Elem::Number(at(site, spin))],
            ));
        }
        terms.push(Term::new(
            Complex::from(u[site]),
            vec![Elem::Number(at(site, 0)), Elem::Number(at(site, 1))],
        ));
    }
    for &(i, j, t) in hopping {
        for (src, dst) in [(j, i), (i, j)] {
            for spin in 0..2 {
                terms.push(Term::new(
                    Complex::from(t),
                    vec![Elem::Create(at(dst, spin)), Elem::Annihilate(at(src, spin))],
                ));
            }
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
}

/// A chain of `n_sites` Hubbard sites with the nearest-neighbour
/// hopping amplitude `t`, the interaction `u` and the chemical
/// potential `mu` (see `hubbard_cluster`).
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_chain(n_sites: usize, t: f64, u: f64, mu: f64) -> Result<Model, Error> {
    let eps = vec![0.0; n_sites];
    let us = vec![u; n_sites];
    let bonds: Vec<(usize, usize, f64)> = (0..n_sites.saturating_sub(1))
        .map(|i| (i, i + 1, t))
        .collect();
    hubbard_cluster(n_sites, &eps, &bonds, &us, mu)
}

/// The Hubbard atom on one site with the interaction `u` and the
/// chemical potential `mu`.
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_atom(u: f64, mu: f64) -> Result<Model, Error> {
    hubbard_chain(1, 0.0, u, mu)
}

/// The Hubbard dimer with the hopping amplitude `t`, the interaction
/// `u` and the chemical potential `mu`.
///
/// # Errors
/// Returns the errors of `hubbard_cluster`.
pub fn hubbard_dimer(t: f64, u: f64, mu: f64) -> Result<Model, Error> {
    hubbard_chain(2, t, u, mu)
}

/// The Hubbard model on the lattice: over the bonds of the shells
/// `0 .. hopping.t.len()` the hopping
/// `t[s] (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`, then
/// `sum_i u[i] n_iup n_idown - mu N`; the spin `s` of the site `i` is
/// the mode `2 i + s`. The phase `phi` is that of the flux of
/// `hopping.flux` on the bonds of the first shell.
/// A shell of `hopping.t` of the amplitude zero writes no term.
///
/// # Errors
/// Returns `Error::InvalidInput` for a list `u` that is not one
/// interaction per site and for a flux the lattice does not take, and
/// the errors of `Lattice::neighbours` and of `Space::new`.
pub fn hubbard_lattice(
    lattice: &Lattice,
    hopping: &Hopping,
    u: &[f64],
    mu: f64,
) -> Result<Model, Error> {
    if u.len() != lattice.sites() {
        return Err(Error::InvalidInput(format!(
            "hubbard_lattice: one U per site, got {} for {} sites",
            u.len(),
            lattice.sites()
        )));
    }
    hubbard_peierls(lattice, hopping, u, mu, 0, 0.0)
}

/// The Hubbard model under the vector potential `a` along the axis
/// `axis`: every bond carries the Peierls phase `phi + a d_axis`, `phi`
/// being the phase of the flux. The vector potential zero gives the
/// model of `hubbard_lattice`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a list `u` that is not one
/// interaction per site, a flux the lattice does not take and an axis
/// that is not `0`, `1` or `2`, and the errors of `Lattice::neighbours`
/// and of `Space::new`.
pub(crate) fn hubbard_peierls(
    lattice: &Lattice,
    hopping: &Hopping,
    u: &[f64],
    mu: f64,
    axis: usize,
    a: f64,
) -> Result<Model, Error> {
    if u.len() != lattice.sites() {
        return Err(Error::InvalidInput(format!(
            "hubbard_peierls: one U per site, got {} for {} sites",
            u.len(),
            lattice.sites()
        )));
    }
    let sites = lattice.sites();
    let space = Space::new(fermions(sites))?;
    let mut terms = bond_terms(lattice, hopping, "hubbard_peierls", axis, a, 0)?
        .terms()
        .to_vec();
    for (site, &u) in u.iter().enumerate() {
        terms.push(Term::new(
            Complex::from(u),
            vec![Elem::Number(at(site, 0)), Elem::Number(at(site, 1))],
        ));
    }
    terms.extend(chemical_potential(sites, mu));
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
}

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

    use std::f64::consts::PI;

    use crate::basis::{Charge, Sector};
    use crate::blocks::{BlockBasis, Projection};
    use crate::dense::Matrix;
    use crate::diagonalization::DiagOpts;

    use crate::diagonalization::diagonalize;

    /// The dense Hamiltonian of the model on the sector of the charges.
    fn block(model: &Model, charges: &[Charge]) -> Matrix {
        let sector = Sector::new(&model.space, charges).expect("sector");
        model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble")
    }

    /// The eigenvalues of the model on the sector of the charges.
    fn levels(model: &Model, charges: &[Charge]) -> Vec<f64> {
        let sector = Sector::new(&model.space, charges).expect("sector");
        diagonalize(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
            &DiagOpts::default(),
        )
        .expect("diagonalize")
        .blocks()[0]
            .evals
            .clone()
    }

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
        let mut transform = Matrix::zeros_shape(sector.len(), kept.len());
        for (column, &row) in kept.iter().enumerate() {
            transform.set(row, column, Complex::ONE);
        }
        let basis = BlockBasis::Projected(Projection::new(sector, transform).expect("projection"));
        diagonalize(
            &model.hamiltonian,
            &model.space,
            &[basis],
            &DiagOpts::default(),
        )
        .expect("diagonalize")
        .blocks()[0]
            .evals
            .clone()
    }

    /// The largest departure of a matrix from Hermiticity.
    fn hermiticity(m: &Matrix) -> f64 {
        (0..m.nrows())
            .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
            .fold(0.0, f64::max)
    }

    /// The largest difference of two lists of the same length.
    fn gap(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    /// Whether a request is refused as an invalid input.
    fn invalid<T>(result: Result<T, Error>) -> bool {
        matches!(result, Err(Error::InvalidInput(_)))
    }

    /// The cluster equals a hand-written expression, entry by entry.
    #[test]
    fn cluster_matches_a_hand_written_expression() {
        let (t, u, mu) = (0.4, 1.3, -0.2);
        let dimer = hubbard_dimer(t, u, mu).expect("dimer");
        let m = |site: usize, spin: Spin| dimer.mode(site, spin);
        let hand = Expr::from_terms(vec![
            Term::new(
                Complex::from(u),
                vec![Elem::Number(m(0, Spin::Up)), Elem::Number(m(0, Spin::Down))],
            ),
            Term::new(
                Complex::from(u),
                vec![Elem::Number(m(1, Spin::Up)), Elem::Number(m(1, Spin::Down))],
            ),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(0, Spin::Up))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(0, Spin::Down))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(1, Spin::Up))]),
            Term::new(Complex::from(-mu), vec![Elem::Number(m(1, Spin::Down))]),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(1, Spin::Up)),
                    Elem::Annihilate(m(0, Spin::Up)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(0, Spin::Up)),
                    Elem::Annihilate(m(1, Spin::Up)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(1, Spin::Down)),
                    Elem::Annihilate(m(0, Spin::Down)),
                ],
            ),
            Term::new(
                Complex::from(t),
                vec![
                    Elem::Create(m(0, Spin::Down)),
                    Elem::Annihilate(m(1, Spin::Down)),
                ],
            ),
        ]);
        let all = Sector::new(&dimer.space, &[]).expect("sector");
        let a = dimer
            .hamiltonian
            .transitions(&dimer.space, &all, &all, 0.0)
            .expect("table");
        let b = hand
            .transitions(&dimer.space, &all, &all, 0.0)
            .expect("table");
        assert_eq!(a.entries().len(), b.entries().len());
        for (x, y) in a.entries().iter().zip(b.entries()) {
            assert_eq!((x.row, x.col), (y.row, y.col));
            let tol = 1e-15 * (1.0 + x.value.abs());
            assert!((x.value - y.value).abs() <= tol, "{x:?} vs {y:?}");
        }
        assert_eq!(dimer.mode(1, Spin::Down).index(), 3);
    }

    /// Inconsistent parameters are rejected.
    #[test]
    fn rejects_inconsistent_parameters() {
        for bad in [
            hubbard_cluster(0, &[], &[], &[], 0.0),
            hubbard_cluster(2, &[0.0], &[], &[1.0, 1.0], 0.0),
            hubbard_cluster(2, &[0.0, 0.0], &[(0, 0, 1.0)], &[1.0, 1.0], 0.0),
            hubbard_cluster(2, &[0.0, 0.0], &[(0, 5, 1.0)], &[1.0, 1.0], 0.0),
        ] {
            assert!(matches!(bad, Err(Error::InvalidInput(_))));
        }
    }

    /// The Hubbard ring of four sites is the Hubbard cluster with the
    /// same bonds.
    #[test]
    fn hubbard_ring_is_the_cluster() {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let built = hubbard_lattice(
            &lattice,
            &Hopping {
                t: vec![1.0],
                flux: 0.0,
            },
            &[4.0; 4],
            2.0,
        )
        .expect("model");
        let cluster = hubbard_cluster(
            4,
            &[0.0; 4],
            &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)],
            &[4.0; 4],
            2.0,
        )
        .expect("cluster");
        let charges = [Charge::NUp(2), Charge::NDown(2)];
        assert!(gap(&levels(&built, &charges), &levels(&cluster, &charges)) < 1e-14);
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
        assert!(gap(&found, &half) < 1e-10);
        let found = singly_occupied_levels(&model, 4, &[Charge::NUp(2), Charge::NDown(1)]);
        assert_eq!(found.len(), 12);
        assert!(gap(&found, &hole) < 1e-10);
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
        let high = levels(&hubbard, &charges);
        assert_eq!(low.len(), 6);
        assert!(gap(&low, &high[..6]) < 1e-6);
    }

    /// The flux through a ring shifts the momenta; one more flux
    /// quantum changes nothing.
    #[test]
    fn flux_through_the_ring() {
        let lattice = Lattice::chain(4, true).expect("lattice");
        let charges = [Charge::NUp(1), Charge::NDown(0)];
        let model = |flux: f64| {
            hubbard_lattice(&lattice, &Hopping { t: vec![1.0], flux }, &[0.0; 4], 0.0)
                .expect("model")
        };
        let mut expected: Vec<f64> = (0..4)
            .map(|k| 2.0 * (2.0 * PI * (k as f64 + 0.1) / 4.0).cos())
            .collect();
        expected.sort_by(f64::total_cmp);
        assert!(gap(&levels(&model(0.1), &charges), &expected) < 1e-12);
        assert!(gap(&levels(&model(1.1), &charges), &expected) < 1e-12);
    }

    /// The flux through the plaquettes keeps the Hamiltonian Hermitian
    /// and the opposite flux conjugates it; half a flux quantum needs
    /// an even number of plaquettes.
    #[test]
    fn flux_through_the_plaquettes() {
        let charges = [Charge::NUp(1), Charge::NDown(1)];
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let model = |lattice: &Lattice, flux: f64| {
            hubbard_lattice(
                lattice,
                &Hopping { t: vec![1.0], flux },
                &vec![0.0; lattice.sites()],
                0.0,
            )
        };
        let a = block(&model(&lattice, 1.0 / 3.0).expect("model"), &charges);
        let b = block(&model(&lattice, -1.0 / 3.0).expect("model"), &charges);
        assert!(hermiticity(&a) < 1e-14);
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((a.get(i, j).conj() - b.get(i, j)).abs() < 1e-14);
            }
        }
        assert!(invalid(model(&lattice, 0.5)));
        let even = Lattice::square(4, 3, [true; 2]).expect("lattice");
        assert!(model(&even, 0.5).is_ok());
    }

    /// A hopping shorter than the exchange, a flux the lattice does not
    /// take and a list `u` of the wrong length are refused.
    #[test]
    fn lattice_models_reject_invalid_requests() {
        let ring = Lattice::chain(4, true).expect("lattice");
        let open = Lattice::chain(4, false).expect("lattice");
        let square = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let honeycomb = Lattice::honeycomb(3, 3, [true; 2]).expect("lattice");
        let plain = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let flux = Hopping {
            t: vec![1.0],
            flux: 0.25,
        };

        assert!(invalid(tj_lattice(
            &ring,
            &Hopping {
                t: vec![],
                flux: 0.0,
            },
            vec![1.0],
            0.0
        )));
        assert!(invalid(hubbard_lattice(&open, &flux, &[4.0; 4], 0.0)));
        assert!(invalid(hubbard_lattice(
            &honeycomb,
            &flux,
            &vec![4.0; honeycomb.sites()],
            0.0
        )));
        assert!(invalid(tj_lattice(&honeycomb, &flux, vec![0.3], 0.0)));
        assert!(invalid(hubbard_lattice(&square, &plain, &[4.0; 8], 0.0)));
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
