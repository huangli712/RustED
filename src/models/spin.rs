//
// Project : RustED (风荷)
// File    : src/models/spin.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Heisenberg models of spin-S sites and spin-1/2 lattices
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space};
use crate::error::Error;
use crate::models::{Lattice, Model};
use crate::ops::{Elem, Expr, Term};

/// The parameters of a Heisenberg model: spin-`S` sites with XXZ
/// bonds, in a field along `S^z`.
#[derive(Clone, Debug, PartialEq)]
pub struct Heisenberg {
    /// Twice the spin of every site, `S_i = sites[i] / 2`.
    pub sites: Vec<usize>,

    /// The bonds `(i, j, j_ex, delta)` between the sites `i` and `j`,
    /// each contributing
    /// `j_ex [ delta S_i^z S_j^z + (S_i^+ S_j^- + S_i^- S_j^+) / 2 ]`:
    /// the isotropic exchange `j_ex S_i . S_j` for `delta = 1`, the
    /// `XX` coupling for `delta = 0` and the Ising one for a large
    /// `delta`.
    pub bonds: Vec<(usize, usize, f64, f64)>,

    /// The field `h` along `S^z`, the term `h sum_i S_i^z`.
    pub field: f64,
}

/// The Heisenberg model of the `parameters`: the site `i` is the spin
/// `Factor::Spin` number `i`. The model has no fermions, its
/// `n_orbitals` being `0`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a model without a site and for a
/// bond that is not between two distinct sites, and the errors of
/// `Space::new`.
pub fn heisenberg_model(parameters: &Heisenberg) -> Result<Model, Error> {
    let sites = &parameters.sites;
    if sites.is_empty() {
        return Err(Error::InvalidInput(
            "heisenberg_model: at least one site".to_owned(),
        ));
    }
    for &(i, j, _, _) in &parameters.bonds {
        if i >= sites.len() || j >= sites.len() || i == j {
            return Err(Error::InvalidInput(format!(
                "heisenberg_model: the bond ({i}, {j}) is not between two distinct sites"
            )));
        }
    }
    let ids: Vec<FactorId> = (0..sites.len()).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .enumerate()
            .map(|(site, _)| Factor::Spin {
                site,
                s2: sites[site],
            })
            .collect(),
    )?;
    let mut terms = Vec::new();
    for &(i, j, j_ex, delta) in &parameters.bonds {
        let flip = Complex::from(j_ex / 2.0);
        terms.push(Term::new(
            Complex::from(j_ex * delta),
            vec![Elem::Sz(ids[i]), Elem::Sz(ids[j])],
        ));
        terms.push(Term::new(
            flip,
            vec![Elem::Splus(ids[i]), Elem::Sminus(ids[j])],
        ));
        terms.push(Term::new(
            flip,
            vec![Elem::Sminus(ids[i]), Elem::Splus(ids[j])],
        ));
    }
    if parameters.field != 0.0 {
        let field = Complex::from(parameters.field);
        for &id in &ids {
            terms.push(Term::new(field, vec![Elem::Sz(id)]));
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 0,
    })
}

/// The exchange of a lattice of spins `1/2` by shells of distance, in the
/// convention of `Heisenberg`.
#[derive(Clone, Debug, PartialEq)]
pub struct Exchange {
    /// The exchange `j[s]` of the shell `s` of distance.
    pub j: Vec<f64>,

    /// The anisotropy `delta[s]` of the shell `s`: a bond of the shell is
    /// `j[s] (delta[s] S_i^z S_j^z + (S_i^x S_j^x + S_i^y S_j^y))`, the
    /// isotropic exchange at `delta = 1`, the `XX` coupling at `0` and
    /// the Ising one at a large `delta`.
    pub delta: Vec<f64>,

    /// The Dzyaloshinskii-Moriya amplitude `dm[s]` of the shell `s`, the
    /// vector `D = dm[s] d_hat` along the bond.
    pub dm: Vec<f64>,

    /// The field `h` along `S^z`, the term `h sum_i S_i^z`.
    pub field: f64,
}

/// The Heisenberg model of spins `1/2` on the lattice, the site `i`
/// being the spin factor `i`: over the bonds of the shells
/// `0 .. exchange.j.len()`,
/// `j[s] (delta[s] S_i^z S_j^z + (S_i^x S_j^x + S_i^y S_j^y))`
/// `+ D . (S_i x S_j)` with `D = dm[s] d_hat` along the bond, and the
/// field `field sum_i S_i^z`, the convention of `heisenberg_model`. The
/// terms of `D` are written for a shell of `dm[s]` nonzero alone,
/// sixteen a bond: a shell of the Dm zero keeps the three terms of the
/// exchange. The model has no fermions, its `n_orbitals` being `0`.
/// A term of the coefficient zero is left out, a coefficient that is not a
/// number staying: the exchange zero, `S^z S^z` at the anisotropy zero,
/// the Dm zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for lists `delta` and `dm` that are
/// not as long as `j`, and the errors of `Lattice::neighbours` and of
/// `Space::new`.
pub fn heisenberg_lattice(lattice: &Lattice, exchange: &Exchange) -> Result<Model, Error> {
    if exchange.delta.len() != exchange.j.len() || exchange.dm.len() != exchange.j.len() {
        return Err(Error::InvalidInput(format!(
            "heisenberg_lattice: one delta and one dm per shell, got {} and {} for {} shells",
            exchange.delta.len(),
            exchange.dm.len(),
            exchange.j.len()
        )));
    }
    let sites = lattice.sites();
    let ids: Vec<FactorId> = (0..sites).map(FactorId::new).collect();
    let space = Space::new(
        ids.iter()
            .enumerate()
            .map(|(site, _)| Factor::Spin { site, s2: 1 })
            .collect(),
    )?;
    let mut terms = Vec::new();
    for shell in 0..exchange.j.len().min(lattice.shells()) {
        let j = exchange.j[shell];
        for bond in lattice.neighbours(shell)? {
            let (a, b) = (ids[bond.from], ids[bond.to]);
            // a term of the coefficient zero is left out: that of `S^z S^z`
            // at the exchange zero or at the anisotropy zero, the two of
            // the plane at the exchange zero, the sixteen of the Dm zero.
            // The expression stays short and its transition table fits
            // the allowance of a large sector
            let diagonal = j * exchange.delta[shell];
            if diagonal != 0.0 {
                terms.push(Term::new(
                    Complex::from(diagonal),
                    vec![Elem::Sz(a), Elem::Sz(b)],
                ));
            }
            let planar = j / 2.0;
            if planar != 0.0 {
                let planar = Complex::from(planar);
                terms.push(Term::new(planar, vec![Elem::Splus(a), Elem::Sminus(b)]));
                terms.push(Term::new(planar, vec![Elem::Sminus(a), Elem::Splus(b)]));
            }
            if bond.from != bond.to && exchange.dm[shell] != 0.0 {
                terms.extend(moriya(a, b, &bond.vector, exchange.dm[shell]));
            }
        }
    }
    if exchange.field != 0.0 {
        let field = Complex::from(exchange.field);
        for &id in &ids {
            terms.push(Term::new(field, vec![Elem::Sz(id)]));
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 0,
    })
}

/// The components `S^x`, `S^y` and `S^z` of the spin `id` as
/// combinations of `S^+`, `S^-` and `S^z`.
fn spin_x(id: FactorId) -> Vec<(Complex, Elem)> {
    vec![
        (Complex::from(0.5), Elem::Splus(id)),
        (Complex::from(0.5), Elem::Sminus(id)),
    ]
}

/// The component `S^y` of the spin `id`.
fn spin_y(id: FactorId) -> Vec<(Complex, Elem)> {
    vec![
        (Complex::I.scale(-0.5), Elem::Splus(id)),
        (Complex::I.scale(0.5), Elem::Sminus(id)),
    ]
}

/// The component `S^z` of the spin `id`.
fn spin_z(id: FactorId) -> Vec<(Complex, Elem)> {
    vec![(Complex::ONE, Elem::Sz(id))]
}

/// The terms of `coef` times the product of the spin components `a`
/// and `b` of two sites, which commute.
fn product(coef: f64, a: &[(Complex, Elem)], b: &[(Complex, Elem)]) -> Vec<Term> {
    a.iter()
        .flat_map(|(x, e)| {
            b.iter()
                .map(move |(y, f)| Term::new(*x * *y * Complex::from(coef), vec![*e, *f]))
        })
        .collect()
}

/// The terms of `D . (S_a x S_b)` for the Dzyaloshinskii-Moriya vector
/// `dm` times the unit vector along the bond `vector`, between the
/// spins `a` and `b`.
fn moriya(a: FactorId, b: FactorId, vector: &[f64; 3], dm: f64) -> Vec<Term> {
    let length = vector[0].hypot(vector[1]).hypot(vector[2]);
    let (dx, dy, dz) = (
        dm * vector[0] / length,
        dm * vector[1] / length,
        dm * vector[2] / length,
    );
    let (xa, ya, za) = (spin_x(a), spin_y(a), spin_z(a));
    let (xb, yb, zb) = (spin_x(b), spin_y(b), spin_z(b));
    let mut terms = Vec::new();
    terms.extend(product(dx, &ya, &zb));
    terms.extend(product(-dx, &za, &yb));
    terms.extend(product(dy, &za, &xb));
    terms.extend(product(-dy, &xa, &zb));
    terms.extend(product(dz, &xa, &yb));
    terms.extend(product(-dz, &ya, &xb));
    terms
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Sector;
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, Diagonalized};

    use crate::diagonalization::diagonalize;

    /// The sorted eigenvalues of the Hamiltonian of the `model` on its
    /// whole space.
    fn spectrum(model: &Model) -> Vec<f64> {
        let sector = Sector::new(&model.space, &[]).expect("sector");
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut values: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        values.sort_by(f64::total_cmp);
        values
    }

    /// Whether two sorted lists of eigenvalues agree value by value.
    fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
    }

    /// The energies
    /// `E_J = (j_ex / 2) [J (J + 1) - S_1 (S_1 + 1) - S_2 (S_2 + 1)]`
    /// of two spins of twice the spins `s1` and `s2` coupled by the
    /// exchange `j_ex`: the one of every total spin `J` between
    /// `|S_1 - S_2|` and `S_1 + S_2` in steps of one, taken `2 J + 1`
    /// times, ascending.
    fn coupled(s1: usize, s2: usize, j_ex: f64) -> Vec<f64> {
        let (a, b) = (s1 as f64 / 2.0, s2 as f64 / 2.0);
        let mut values = Vec::new();
        for j2 in (s1.abs_diff(s2)..=s1 + s2).step_by(2) {
            let big = j2 as f64 / 2.0;
            let energy = j_ex / 2.0 * (big * (big + 1.0) - a * (a + 1.0) - b * (b + 1.0));
            values.extend(std::iter::repeat_n(energy, j2 + 1));
        }
        values.sort_by(f64::total_cmp);
        values
    }

    /// Two spins of equal or different lengths take the energies of
    /// the total spin, each with its degeneracy `2 J + 1`.
    #[test]
    fn two_spins_take_the_energies_of_the_total_spin() {
        for (s1, s2) in [(1, 1), (1, 2), (2, 2), (2, 3), (3, 1), (1, 4)] {
            for j_ex in [1.0, -2.0, 0.7] {
                let model = heisenberg_model(&Heisenberg {
                    sites: vec![s1, s2],
                    bonds: vec![(0, 1, j_ex, 1.0)],
                    field: 0.0,
                })
                .expect("model");
                assert_eq!(model.space.dim(), (s1 + 1) * (s2 + 1));
                let values = spectrum(&model);
                assert!(
                    agree(&values, &coupled(s1, s2, j_ex), 1e-12),
                    "{s1} {s2} {j_ex}: {values:?}"
                );
            }
        }
    }

    /// The spin-1/2 dimer `J S_1 . S_2`: the singlet at `-3 J / 4` and
    /// the triplet at `J / 4`.
    #[test]
    fn spin_half_dimer() {
        let j = 1.3;
        let dimer = heisenberg_model(&Heisenberg {
            sites: vec![1, 1],
            bonds: vec![(0, 1, j, 1.0)],
            field: 0.0,
        })
        .expect("model");
        let (singlet, triplet) = (-3.0 * j / 4.0, j / 4.0);
        assert!(agree(
            &spectrum(&dimer),
            &[singlet, triplet, triplet, triplet],
            1e-12
        ));
    }

    /// The sorted energies of the spin-1/2 dimer with the exchange
    /// `j`, the anisotropy `delta` and the field `h`: `j delta / 4 +- h`
    /// on the parallel spins and `- j delta / 4 +- j / 2` on the
    /// antiparallel ones.
    fn dimer(j: f64, delta: f64, h: f64) -> Vec<f64> {
        let mut values = vec![
            j * delta / 4.0 + h,
            j * delta / 4.0 - h,
            -j * delta / 4.0 + j / 2.0,
            -j * delta / 4.0 - j / 2.0,
        ];
        values.sort_by(f64::total_cmp);
        values
    }

    /// The spin-1/2 dimer takes these energies for any anisotropy:
    /// the isotropic one, the `XX` one (`- j / 2`, twice `0`, `j / 2`)
    /// and a near Ising one. A spin `S` in the field `h` has the
    /// energies `h m`.
    #[test]
    fn xxz_dimer_in_a_field_and_a_spin_in_a_field() {
        for (j, delta, h) in [
            (2.0, 0.5, 0.3),
            (1.0, 1.0, 0.0),
            (1.3, 0.0, 0.0),
            (1.3, 3.0, 0.0),
        ] {
            let model = heisenberg_model(&Heisenberg {
                sites: vec![1, 1],
                bonds: vec![(0, 1, j, delta)],
                field: h,
            })
            .expect("model");
            let expected = dimer(j, delta, h);
            assert!(
                agree(&spectrum(&model), &expected, 1e-12),
                "{j} {delta} {h}: {expected:?}"
            );
        }
        for (s2, h) in [(3, 0.7), (4, -1.5)] {
            let lone = heisenberg_model(&Heisenberg {
                sites: vec![s2],
                bonds: Vec::new(),
                field: h,
            })
            .expect("model");
            let mut expected: Vec<f64> =
                (0..=s2).map(|v| h * (v as f64 - s2 as f64 / 2.0)).collect();
            expected.sort_by(f64::total_cmp);
            assert!(agree(&spectrum(&lone), &expected, 1e-12), "{expected:?}");
        }
    }

    /// A model without a site and a bond that is not between two
    /// distinct sites are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let empty = Heisenberg {
            sites: Vec::new(),
            bonds: Vec::new(),
            field: 0.0,
        };
        assert!(matches!(
            heisenberg_model(&empty),
            Err(Error::InvalidInput(_))
        ));
        for bond in [(0, 0, 1.0, 1.0), (0, 2, 1.0, 1.0), (3, 1, 1.0, 1.0)] {
            let model = Heisenberg {
                sites: vec![1, 1],
                bonds: vec![bond],
                field: 0.0,
            };
            assert!(
                matches!(heisenberg_model(&model), Err(Error::InvalidInput(_))),
                "{bond:?}"
            );
        }
        let ring = Lattice::chain(4, true).expect("lattice");
        assert!(matches!(
            heisenberg_lattice(
                &ring,
                &Exchange {
                    j: vec![1.0],
                    delta: vec![],
                    dm: vec![0.0],
                    field: 0.0,
                }
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The Heisenberg ring is the Heisenberg model with the same bonds,
    /// isotropic and anisotropic, in a field.
    #[test]
    fn heisenberg_ring_is_the_model() {
        let lattice = Lattice::chain(6, true).expect("lattice");
        let bonds = |j: f64, delta: f64| -> Vec<(usize, usize, f64, f64)> {
            (0..6).map(|i| (i, (i + 1) % 6, j, delta)).collect()
        };
        let built = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![1.0],
                delta: vec![1.0],
                dm: vec![0.0],
                field: 0.0,
            },
        )
        .expect("model");
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 6],
            bonds: bonds(1.0, 1.0),
            field: 0.0,
        })
        .expect("model");
        assert!(agree(&spectrum(&built), &spectrum(&model), 1e-14));

        // the same exchange, anisotropy and field on both sides
        let built = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![1.0],
                delta: vec![2.0],
                dm: vec![0.0],
                field: 0.3,
            },
        )
        .expect("model");
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 6],
            bonds: bonds(1.0, 2.0),
            field: 0.3,
        })
        .expect("model");
        assert!(agree(&spectrum(&built), &spectrum(&model), 1e-14));
    }

    /// The dimer with a Dzyaloshinskii-Moriya vector has the levels
    /// `J / 4`, `J / 4` and `- J / 4 +- sqrt(J^2 + D^2) / 2`, whatever
    /// the direction of the vector.
    #[test]
    fn dimer_with_a_dzyaloshinskii_moriya_vector() {
        let (j, d) = (1.0, 0.7);
        let lattice = Lattice::chain(2, false).expect("lattice");
        let model = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![j],
                delta: vec![1.0],
                dm: vec![d],
                field: 0.0,
            },
        )
        .expect("model");
        let root = (j * j + d * d).sqrt() / 2.0;
        let mut expected = vec![j / 4.0, j / 4.0, -j / 4.0 - root, -j / 4.0 + root];
        expected.sort_by(f64::total_cmp);
        assert!(agree(&spectrum(&model), &expected, 1e-12));
    }

    /// The exchange zero leaves out the three terms of the exchange, an
    /// anisotropy of zero the `S^z S^z` one, the Dm zero its sixteen,
    /// while a NaN coefficient stays.
    #[test]
    fn heisenberg_lattice_leaves_out_zero_coefficients() {
        let ring = Lattice::chain(4, true).expect("ring");
        let sites = ring.sites();
        let bonds = ring.neighbours(0).expect("bonds").len();
        let exchange = |j: f64, delta: f64, dm: f64| Exchange {
            j: vec![j],
            delta: vec![delta],
            dm: vec![dm],
            field: 0.0,
        };
        let terms = |model: &Model| model.hamiltonian.terms().len();

        let xx = heisenberg_lattice(&ring, &exchange(1.0, 0.0, 0.0)).expect("XX");
        let heisenberg = heisenberg_lattice(&ring, &exchange(1.0, 1.0, 0.0)).expect("Heisenberg");
        let none = heisenberg_lattice(&ring, &exchange(0.0, 1.0, 0.0)).expect("none");
        let moriya = heisenberg_lattice(&ring, &exchange(0.0, 0.0, 1.0)).expect("Moriya");
        assert_eq!(terms(&xx), 2 * bonds);
        assert_eq!(terms(&heisenberg), 3 * bonds);
        assert_eq!(terms(&none), 0);
        assert_eq!(terms(&moriya), 16 * bonds);
        // a coefficient that is not a number is not zero: left in
        let undefined = heisenberg_lattice(&ring, &exchange(1.0, f64::NAN, 0.0)).expect("nan");
        assert_eq!(terms(&undefined), 3 * bonds);

        let mut hand = Expr::default();
        for bond in ring.neighbours(0).expect("bonds") {
            hand = hand
                + Expr::from_terms(vec![
                    Term::new(
                        Complex::from(0.5),
                        vec![
                            Elem::Splus(FactorId::new(bond.from)),
                            Elem::Sminus(FactorId::new(bond.to)),
                        ],
                    ),
                    Term::new(
                        Complex::from(0.5),
                        vec![
                            Elem::Sminus(FactorId::new(bond.from)),
                            Elem::Splus(FactorId::new(bond.to)),
                        ],
                    ),
                ]);
        }
        let space = Space::new(
            (0..sites)
                .map(|site| Factor::Spin { site, s2: 1 })
                .collect(),
        )
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let xx_block = xx
            .hamiltonian
            .assemble(&xx.space, &sector, &sector, 0.0)
            .expect("assemble");
        let hand_block = hand
            .assemble(&space, &sector, &sector, 0.0)
            .expect("assemble");
        assert_eq!(xx_block, hand_block);
    }

    /// The Moriya terms are `D . (S_a x S_b)`, the cross product of the
    /// two spins: along every axis the terms of `moriya` are those of
    /// `D_x (S_a^y S_b^z - S_a^z S_b^y) + D_y (S_a^z S_b^x - S_a^x S_b^z)`
    /// `+ D_z (S_a^x S_b^y - S_a^y S_b^x)` written with `S^x = (S^+ +
    /// S^-) / 2` and `S^y = (S^+ - S^-) / (2 i)`. The levels of a dimer
    /// depend on `D^2` alone and cannot tell the sign of a component.
    #[test]
    fn moriya_is_the_cross_product_of_the_two_spins() {
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let space = Space::new(
            [(0usize, 1), (1, 1)]
                .into_iter()
                .map(|(site, s2)| Factor::Spin { site, s2 })
                .collect(),
        )
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        // `S^x`, `S^y` and `S^z` of a spin as lists of a coefficient and
        // an element
        let x = |id| {
            vec![
                (Complex::from(0.5), Elem::Splus(id)),
                (Complex::from(0.5), Elem::Sminus(id)),
            ]
        };
        let y = |id| {
            vec![
                (Complex::I.scale(-0.5), Elem::Splus(id)),
                (Complex::I.scale(0.5), Elem::Sminus(id)),
            ]
        };
        let z = |id: FactorId| vec![(Complex::ONE, Elem::Sz(id))];
        // the terms of `c` times a component of `a` and one of `b`
        let times = |c: f64, u: Vec<(Complex, Elem)>, v: Vec<(Complex, Elem)>| -> Vec<Term> {
            u.into_iter()
                .flat_map(|(alpha, e)| {
                    v.iter().map(move |(beta, f)| {
                        Term::new(alpha * *beta * Complex::from(c), vec![e, *f])
                    })
                })
                .collect()
        };
        for (axis, vector) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .into_iter()
            .enumerate()
        {
            let mut terms = Vec::new();
            terms.extend(times(vector[0], y(a), z(b)));
            terms.extend(times(-vector[0], z(a), y(b)));
            terms.extend(times(vector[1], z(a), x(b)));
            terms.extend(times(-vector[1], x(a), z(b)));
            terms.extend(times(vector[2], x(a), y(b)));
            terms.extend(times(-vector[2], y(a), x(b)));
            let hand = Expr::from_terms(terms)
                .assemble(&space, &sector, &sector, 0.0)
                .expect("hand");
            let found = Expr::from_terms(moriya(a, b, &vector, 1.0))
                .assemble(&space, &sector, &sector, 0.0)
                .expect("moriya");
            assert_eq!(
                found, hand,
                "the component along the axis {axis} is not D . (S_a x S_b)"
            );
            // the axis does act: the comparison is not between two voids
            assert!((0..4).any(|r| (0..4).any(|c| found.get(r, c).abs_sqr() > 0.0)));
        }
    }
}
