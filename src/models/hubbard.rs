//
// Project : RustED (风荷)
// File    : src/models/hubbard.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hubbard models on clusters and lattices
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::Space;
use crate::models::{Hopping, Lattice, Model};
use crate::operators::{Elem, Expr, Term};

use crate::models::hopping::bond_terms;
use crate::models::model::{at, check_bonds, chemical_potential, fermions};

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
    check_bonds(
        hopping.iter().map(|&(i, j, _)| (i, j)),
        n_sites,
        "sites",
        "hubbard_cluster",
    )?;
    let space = Space::new(fermions(n_sites))?;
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
/// the errors of `Lattice::bonds` and of `Space::new`.
pub fn hubbard_lattice(
    lattice: &Lattice,
    hopping: &Hopping,
    u: &[f64],
    mu: f64,
) -> Result<Model, Error> {
    check_u(lattice, u, "hubbard_lattice")?;
    let terms = bond_terms(lattice, hopping, "hubbard_lattice", 0, 0.0, 0)?;
    hubbard_of(lattice, u, mu, terms.terms().to_vec())
}

/// The Hubbard model under the vector potential `a` along the axis
/// `axis`: every bond carries the Peierls phase `phi + a d_axis`, `phi`
/// being the phase of the flux. The vector potential zero gives the
/// model of `hubbard_lattice`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a list `u` that is not one
/// interaction per site, a flux the lattice does not take and an axis
/// that is not `0`, `1` or `2`, and the errors of `Lattice::bonds`
/// and of `Space::new`.
pub(crate) fn hubbard_peierls(
    lattice: &Lattice,
    hopping: &Hopping,
    u: &[f64],
    mu: f64,
    axis: usize,
    a: f64,
) -> Result<Model, Error> {
    check_u(lattice, u, "hubbard_peierls")?;
    let terms = bond_terms(lattice, hopping, "hubbard_peierls", axis, a, 0)?;
    hubbard_of(lattice, u, mu, terms.terms().to_vec())
}

/// Check the interactions `u` of a Hubbard model on the lattice: one
/// per site, the errors naming `caller`.
fn check_u(lattice: &Lattice, u: &[f64], caller: &str) -> Result<(), Error> {
    if u.len() != lattice.sites() {
        return Err(Error::InvalidInput(format!(
            "{caller}: one U per site, got {} for {} sites",
            u.len(),
            lattice.sites()
        )));
    }
    Ok(())
}

/// The Hubbard model on the lattice with the hopping `terms`, the
/// interaction `sum_i u[i] n_iup n_idown` and `- mu N` added to them.
///
/// # Errors
///
/// Returns the errors of `Space::new`.
fn hubbard_of(lattice: &Lattice, u: &[f64], mu: f64, mut terms: Vec<Term>) -> Result<Model, Error> {
    let sites = lattice.sites();
    let space = Space::new(fermions(sites))?;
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::math::max_abs_diff_real;

    use crate::blocks::BlockBasis;
    use crate::hilbert::{Charge, Sector, Spin};

    use crate::models::tj::tj_lattice;
    use crate::testing::{hamiltonian_block, hermiticity_violation, spectrum};

    /// Whether a request is refused as an invalid input.
    fn is_invalid_input<T>(result: Result<T, Error>) -> bool {
        matches!(result, Err(Error::InvalidInput(_)))
    }

    /// The eigenvalues of the model on the sector of the charges.
    fn levels(model: &Model, charges: &[Charge]) -> Vec<f64> {
        let sector = Sector::new(&model.space, charges).expect("sector");
        spectrum(model, &[BlockBasis::Fock(sector)])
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

    /// Inconsistent parameters are refused.
    #[test]
    fn inconsistent_parameters_are_refused() {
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
        assert!(max_abs_diff_real(&levels(&built, &charges), &levels(&cluster, &charges)) < 1e-14);
    }

    /// The flux through a ring shifts the momenta; one more flux
    /// quantum changes nothing.
    #[test]
    fn the_flux_through_a_ring_shifts_the_momenta_and_one_more_flux_quantum_changes_nothing() {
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
        assert!(max_abs_diff_real(&levels(&model(0.1), &charges), &expected) < 1e-12);
        assert!(max_abs_diff_real(&levels(&model(1.1), &charges), &expected) < 1e-12);
    }

    /// The flux through the plaquettes keeps the Hamiltonian Hermitian
    /// and the opposite flux conjugates it; half a flux quantum needs
    /// an even number of plaquettes.
    #[test]
    fn the_flux_through_the_plaquettes_keeps_the_hamiltonian_hermitian_and_the_opposite_flux_conjugates_it()
     {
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
        let a = hamiltonian_block(&model(&lattice, 1.0 / 3.0).expect("model"), &charges);
        let b = hamiltonian_block(&model(&lattice, -1.0 / 3.0).expect("model"), &charges);
        assert!(hermiticity_violation(&a) < 1e-14);
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((a.get(i, j).conj() - b.get(i, j)).abs() < 1e-14);
            }
        }
        assert!(is_invalid_input(model(&lattice, 0.5)));
        let even = Lattice::square(4, 3, [true; 2]).expect("lattice");
        assert!(model(&even, 0.5).is_ok());
    }

    /// A hopping shorter than the exchange, a flux the lattice does not
    /// take and a list `u` of the wrong length are refused, the lattice
    /// models naming the function asked.
    #[test]
    fn lattice_models_refuse_invalid_requests() {
        let refused = |result: Result<Model, Error>| match result {
            Err(Error::InvalidInput(message)) => message,
            Ok(_) => panic!("not refused"),
            Err(other) => panic!("{other:?}"),
        };
        let ring = Lattice::chain(4, true).expect("lattice");
        let open = Lattice::chain(4, false).expect("lattice");
        let square = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let honeycomb = Lattice::honeycomb(3, 3, [true; 2]).expect("honeycomb");
        let plain = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let flux = Hopping {
            t: vec![1.0],
            flux: 0.25,
        };

        assert!(is_invalid_input(tj_lattice(
            &ring,
            &Hopping {
                t: vec![],
                flux: 0.0,
            },
            &[1.0],
            0.0
        )));
        assert!(
            refused(hubbard_lattice(&open, &flux, &[4.0; 4], 0.0)).starts_with("hubbard_lattice:")
        );
        assert!(
            refused(hubbard_lattice(
                &honeycomb,
                &flux,
                &vec![4.0; honeycomb.sites()],
                0.0
            ))
            .starts_with("hubbard_lattice:")
        );
        assert!(is_invalid_input(tj_lattice(&honeycomb, &flux, &[0.3], 0.0)));
        assert!(
            refused(hubbard_lattice(&square, &plain, &[4.0; 8], 0.0))
                .starts_with("hubbard_lattice:")
        );
    }
}
