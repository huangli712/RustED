//
// Project : RustED (风荷)
// File    : src/models/builders.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Hubbard, Heisenberg, t-J and Kondo lattices with
//           their flux and current operators
//

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::complex::Complex;
use crate::error::Error;
use crate::models::{Bond, Lattice, Model};
use crate::ops::{Elem, Expr, Term};

/// The hopping of a lattice model by shells of distance, and the flux
/// through the lattice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

/// The exchange of a lattice of spins `1/2` by shells of distance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exchange {
    /// The isotropic exchange `j[s]` of the shell `s` of distance.
    pub j: Vec<f64>,

    /// The Ising anisotropy `delta[s]` of the shell `s`: the exchange in
    /// the `xy` plane is `j[s] (1 - delta[s])`.
    pub delta: Vec<f64>,

    /// The Dzyaloshinskii-Moriya amplitude `dm[s]` of the shell `s`, the
    /// vector `D = dm[s] d_hat` along the bond.
    pub dm: Vec<f64>,

    /// The field `h` along `S^z`, the term `- h sum_i S_i^z`.
    pub field: f64,
}

/// A hopping over one bond: from the site `from` to the site `to`, with
/// its amplitude, its phase and the displacement of the bond.
struct Step {
    from: usize,
    to: usize,
    amplitude: f64,
    phase: f64,
    vector: [f64; 3],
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
pub fn current(lattice: &Lattice, hopping: &Hopping, axis: usize) -> Result<Expr, Error> {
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

/// The Heisenberg model of spins `1/2` on the lattice, the site `i`
/// being the spin factor `i`: over the bonds of the shells
/// `0 .. exchange.j.len()`,
/// `j[s] (S_i^z S_j^z + (1 - delta[s]) (S_i^x S_j^x + S_i^y S_j^y))`
/// `+ D . (S_i x S_j)` with `D = dm[s] d_hat` along the bond, and the
/// field `- field sum_i S_i^z`. The terms of `D` are written for a
/// shell of `dm[s]` nonzero alone, sixteen a bond: a shell of the Dm
/// zero keeps the three terms of the exchange. The model has no
/// fermions, its `n_orbitals` being `0`.
/// A term of the coefficient zero is left out, a coefficient that is not a
/// number staying: the exchange zero, the exchange in the plane at the
/// anisotropy one, the Dm zero.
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
            // at the exchange zero, the two of the plane at the exchange
            // zero or at the anisotropy one, the sixteen of the Dm zero.
            // The expression stays short and its transition table fits
            // the allowance of a large sector
            if j != 0.0 {
                terms.push(Term::new(Complex::from(j), vec![Elem::Sz(a), Elem::Sz(b)]));
            }
            let planar = j * (1.0 - exchange.delta[shell]) / 2.0;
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
        let field = Complex::from(-exchange.field);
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

/// The t-J model on the lattice: the hopping of `hopping` kept out of
/// the doubly occupied sites and the exchange
/// `j[s] (S_i . S_j - n_i n_j / 4)` over the bonds of the shells
/// `0 .. j.len()`, and `- mu N`; the spin `s` of the site `i` is the
/// mode `2 i + s`. A hop of the spin `s` from the site `b` to the site
/// `a` is written `(1 - n_{a, -s}) c^dag_{as} c_{bs} (1 - n_{b, -s})`.
///
/// The expression is the t-J Hamiltonian on the states without a
/// doubly occupied site only: it annihilates every state with a doubly
/// occupied site, which does not belong to the Hilbert space of the
/// t-J model. Diagonalize it on a block of the states without double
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

/// The Kondo lattice: the itinerant electrons of `hopping` on the
/// sites of the lattice, a localized spin `1/2` on every site and the
/// coupling `j_k sum_i s_i . S_i`, with `- mu N`. The spin `s` of the
/// site `i` is the mode `2 i + s`, the localized spin of the site `i`
/// the factor `2 n + i`, `n` the number of sites.
/// A shell of `hopping.t` of the amplitude zero and a coupling `j_k` of zero
/// write no term.
///
/// # Errors
/// Returns `Error::InvalidInput` for a flux the lattice does not take,
/// and the errors of `Lattice::neighbours` and of `Space::new`.
pub fn kondo_lattice(
    lattice: &Lattice,
    hopping: &Hopping,
    j_k: f64,
    mu: f64,
) -> Result<Model, Error> {
    let sites = lattice.sites();
    let mut factors = fermions(sites);
    factors.extend((0..sites).map(|site| Factor::Spin { site, s2: 1 }));
    let space = Space::new(factors)?;
    let mut terms = bond_terms(lattice, hopping, "kondo_lattice", 0, 0.0, 0)?.terms;
    terms.extend(chemical_potential(sites, mu));
    for site in 0..sites {
        let localized = FactorId::new(2 * sites + site);
        let (up, down) = (at(site, 0), at(site, 1));
        // a coupling zero gives four terms of the coefficient zero a
        // site: left out
        if j_k != 0.0 {
            let half = Complex::from(j_k / 2.0);
            terms.push(Term::new(half, vec![Elem::Sz(localized), Elem::Number(up)]));
            terms.push(Term::new(
                half.scale(-1.0),
                vec![Elem::Sz(localized), Elem::Number(down)],
            ));
            terms.push(Term::new(
                half,
                vec![
                    Elem::Splus(localized),
                    Elem::Create(down),
                    Elem::Annihilate(up),
                ],
            ));
            terms.push(Term::new(
                half,
                vec![
                    Elem::Sminus(localized),
                    Elem::Create(up),
                    Elem::Annihilate(down),
                ],
            ));
        }
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 1,
    })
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
    let mut terms = bond_terms(lattice, hopping, "hubbard_peierls", axis, a, 0)?.terms;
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

/// The current operator at the vector potential `a` along the axis
/// `axis`: the first derivative of the Peierls phases of the bonds with
/// respect to `a`. The vector potential zero gives `current`. The terms
/// of a bond across the axis are left out as in `current`.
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

/// The factors of `sites` sites with one mode of each spin, the mode
/// `2 * site + spin`.
fn fermions(sites: usize) -> Vec<Factor> {
    (0..2 * sites)
        .map(|index| Factor::Fermion {
            site: index / 2,
            orbital: 0,
            spin: if index % 2 == 0 { Spin::Up } else { Spin::Down },
        })
        .collect()
}

/// The mode of the spin `spin` on the site `site`, the spin `0` up and
/// `1` down.
fn at(site: usize, spin: usize) -> FactorId {
    FactorId::new(2 * site + spin)
}

/// The terms of `- mu N` over the `sites` sites.
fn chemical_potential(sites: usize, mu: f64) -> Vec<Term> {
    let mut terms = Vec::new();
    if mu != 0.0 {
        for site in 0..sites {
            for spin in 0..2 {
                terms.push(Term::new(
                    Complex::from(-mu),
                    vec![Elem::Number(at(site, spin))],
                ));
            }
        }
    }
    terms
}

/// The terms of the exchange `j (S_i . S_j - n_i n_j / 4)` between the
/// fermion sites `i` and `j`, with `S^z = (n_up - n_down) / 2` and
/// `S^+ = c^dag_up c_down`.
fn superexchange(i: usize, j: usize, exchange: f64) -> Vec<Term> {
    let (iu, id, ju, jd) = (at(i, 0), at(i, 1), at(j, 0), at(j, 1));
    let quarter = Complex::from(exchange / 4.0);
    let half = Complex::from(exchange / 2.0);
    let number = |a: FactorId, b: FactorId, coef: Complex| {
        Term::new(coef, vec![Elem::Number(a), Elem::Number(b)])
    };
    vec![
        number(iu, ju, quarter),
        number(iu, jd, quarter.scale(-1.0)),
        number(id, ju, quarter.scale(-1.0)),
        number(id, jd, quarter),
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
        number(iu, ju, quarter.scale(-1.0)),
        number(iu, jd, quarter.scale(-1.0)),
        number(id, ju, quarter.scale(-1.0)),
        number(id, jd, quarter.scale(-1.0)),
    ]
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
    terms.extend(product(-dx, &ya, &zb));
    terms.extend(product(dx, &za, &yb));
    terms.extend(product(dy, &za, &xb));
    terms.extend(product(-dy, &xa, &zb));
    terms.extend(product(dz, &xa, &yb));
    terms.extend(product(-dz, &ya, &xb));
    terms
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
    let plaquettes = match lattice.name() {
        "chain" => {
            if !wraps(lattice, 0)? {
                return Err(Error::InvalidInput(format!(
                    "{name}: the flux needs a periodic chain"
                )));
            }
            return Ok(());
        }
        "square" => lattice.cells() as f64,
        "cubic" => extent(lattice, 0).powi(2),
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
    match lattice.name() {
        "chain" if along_x < 0 => f,
        "square" | "cubic" => {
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
fn steps(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
) -> Result<Vec<Step>, Error> {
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
            out.push(Step {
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
/// Returns the errors of `steps`.
fn bond_terms(
    lattice: &Lattice,
    hopping: &Hopping,
    name: &str,
    axis: usize,
    a: f64,
    order: usize,
) -> Result<Expr, Error> {
    let mut terms = Vec::new();
    for step in steps(lattice, hopping, name, axis, a)? {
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

    use crate::basis::{BlockBasis, Charge, Projection, Sector};
    use crate::linalg::Matrix;
    use crate::models::{Heisenberg, Kondo};
    use crate::spectrum::DiagOpts;

    use crate::models::{heisenberg_model, hubbard_cluster, kondo_model};
    use crate::spectrum::diagonalize;

    /// The dense Hamiltonian of the model on the sector of the charges.
    fn block(model: &Model, charges: &[Charge]) -> Matrix {
        let sector = Sector::new(&model.space, charges).expect("sector");
        model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble")
    }

    /// The dense matrix of an operator on the sector of the charges of
    /// `sites` sites with one mode of each spin.
    fn operator_block(operator: &Expr, sites: usize, charges: &[Charge]) -> Matrix {
        let space = Space::new(fermions(sites)).expect("space");
        let sector = Sector::new(&space, charges).expect("sector");
        operator
            .assemble(&space, &sector, &sector, 0.0)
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
        .blocks[0]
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
        .blocks[0]
            .evals
            .clone()
    }

    /// The largest distance between two matrices.
    fn distance(a: &Matrix, b: &Matrix) -> f64 {
        (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| (a.get(i, j) - b.get(i, j)).abs()))
            .fold(0.0, f64::max)
    }

    /// The largest departure of a matrix from Hermiticity.
    fn hermiticity(m: &Matrix) -> f64 {
        (0..m.nrows())
            .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
            .fold(0.0, f64::max)
    }

    /// The matrix `x a + y b + z c`.
    fn blend(a: &Matrix, x: f64, b: &Matrix, y: f64, c: &Matrix, z: f64) -> Matrix {
        let mut out = Matrix::zeros_shape(a.nrows(), a.ncols());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                out.set(i, j, a.get(i, j) * x + b.get(i, j) * y + c.get(i, j) * z);
            }
        }
        out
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
                delta: vec![0.0],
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
        assert!(gap(&levels(&built, &[]), &levels(&model, &[])) < 1e-14);

        // `j (1 - delta)` is the exchange of the model and `1 / (1 - delta)`
        // its anisotropy; the field of the model has the opposite sign
        let built = heisenberg_lattice(
            &lattice,
            &Exchange {
                j: vec![1.0],
                delta: vec![0.5],
                dm: vec![0.0],
                field: 0.3,
            },
        )
        .expect("model");
        let model = heisenberg_model(&Heisenberg {
            sites: vec![1; 6],
            bonds: bonds(0.5, 2.0),
            field: -0.3,
        })
        .expect("model");
        assert!(gap(&levels(&built, &[]), &levels(&model, &[])) < 1e-14);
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
                delta: vec![0.0],
                dm: vec![d],
                field: 0.0,
            },
        )
        .expect("model");
        let root = (j * j + d * d).sqrt() / 2.0;
        let mut expected = vec![j / 4.0, j / 4.0, -j / 4.0 - root, -j / 4.0 + root];
        expected.sort_by(f64::total_cmp);
        assert!(gap(&levels(&model, &[]), &expected) < 1e-12);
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

    /// The Kondo lattice of one site is the Kondo model of one bath
    /// site; with two sites it is the model written by hand.
    #[test]
    fn kondo_lattice_is_the_kondo_model() {
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let one = Lattice::chain(1, false).expect("lattice");
        let built = kondo_lattice(&one, &hopping, 0.4, 0.0).expect("model");
        let model = kondo_model(&Kondo {
            spin: 1,
            impurity: 0,
            j_h: 0.4,
            epsilon: vec![0.0],
            hopping: vec![],
            mu: 0.0,
        })
        .expect("model");
        assert!(distance(&block(&built, &[]), &block(&model, &[])) < 1e-14);

        let two = Lattice::chain(2, false).expect("lattice");
        let built = kondo_lattice(&two, &hopping, 0.4, 0.0).expect("model");
        let mut hand = Vec::new();
        for spin in 0..2 {
            let (a, b) = (at(0, spin), at(1, spin));
            hand.push(Term::new(
                Complex::ONE,
                vec![Elem::Create(a), Elem::Annihilate(b)],
            ));
            hand.push(Term::new(
                Complex::ONE,
                vec![Elem::Create(b), Elem::Annihilate(a)],
            ));
        }
        for site in 0..2 {
            let (localized, up, down) = (FactorId::new(4 + site), at(site, 0), at(site, 1));
            let half = Complex::from(0.2);
            hand.push(Term::new(half, vec![Elem::Sz(localized), Elem::Number(up)]));
            hand.push(Term::new(
                half.scale(-1.0),
                vec![Elem::Sz(localized), Elem::Number(down)],
            ));
            hand.push(Term::new(
                half,
                vec![
                    Elem::Splus(localized),
                    Elem::Create(down),
                    Elem::Annihilate(up),
                ],
            ));
            hand.push(Term::new(
                half,
                vec![
                    Elem::Sminus(localized),
                    Elem::Create(up),
                    Elem::Annihilate(down),
                ],
            ));
        }
        let mut factors = fermions(2);
        factors.extend((0..2).map(|site| Factor::Spin { site, s2: 1 }));
        let model = Model {
            space: Space::new(factors).expect("space"),
            hamiltonian: Expr::from_terms(hand),
            n_orbitals: 1,
        };
        assert!(distance(&block(&built, &[]), &block(&model, &[])) < 1e-14);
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
            block(
                &hubbard_peierls(&lattice, &hopping, &u, mu, axis, a).expect("model"),
                &charges,
            )
        };
        for axis in 0..2 {
            let j = operator_block(
                &current(&lattice, &hopping, axis).expect("current"),
                9,
                &charges,
            );
            let tau = operator_block(
                &bond_kinetic(&lattice, &hopping, axis).expect("kinetic"),
                9,
                &charges,
            );
            assert!(hermiticity(&j) < 1e-14);
            assert!(hermiticity(&tau) < 1e-14);
            let (plus, zero, minus) = (
                hamiltonian(axis, h),
                hamiltonian(axis, 0.0),
                hamiltonian(axis, -h),
            );
            let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
            assert!(distance(&first, &j) < 1e-7);
            let second = blend(
                &plus,
                1.0 / (h * h),
                &zero,
                -2.0 / (h * h),
                &minus,
                1.0 / (h * h),
            );
            assert!(distance(&second, &tau) < 1e-7);
        }

        // an open chain without flux, from a Hamiltonian written by hand
        let chain = Lattice::chain(4, false).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let hand = |a: f64| {
            let mut terms = Vec::new();
            for bond in chain.neighbours(0).expect("bonds") {
                for spin in 0..2 {
                    let (x, y) = (at(bond.from, spin), at(bond.to, spin));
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
        let j = operator_block(&current(&chain, &hopping, 0).expect("current"), 4, &charges);
        let (plus, zero, minus) = (hand(h), hand(0.0), hand(-h));
        let first = blend(&plus, 1.0 / (2.0 * h), &minus, -1.0 / (2.0 * h), &zero, 0.0);
        assert!(distance(&first, &j) < 1e-7);
    }

    /// A hopping shorter than the exchange, a flux the lattice does not
    /// take, an axis that does not exist, a list `u` of the wrong length
    /// and exchange lists of different lengths are refused.
    #[test]
    fn wrong_requests_are_reported() {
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
        assert!(invalid(kondo_lattice(&honeycomb, &flux, 0.4, 0.0)));
        assert!(invalid(tj_lattice(&honeycomb, &flux, vec![0.3], 0.0)));
        assert!(invalid(current(&square, &plain, 3)));
        assert!(invalid(bond_kinetic(&square, &plain, 3)));
        assert!(invalid(hubbard_lattice(&square, &plain, &[4.0; 8], 0.0)));
        assert!(invalid(heisenberg_lattice(
            &ring,
            &Exchange {
                j: vec![1.0],
                delta: vec![],
                dm: vec![0.0],
                field: 0.0,
            }
        )));
    }

    /// A term whose coefficient is zero is not written: the exchange in
    /// the plane at the anisotropy one, a shell of the exchange, of the
    /// hopping or of the coupling zero. The numbers are those of the same
    /// terms left in: the Ising ring is the ring of the terms `S^z S^z`
    /// alone, to the bit.
    #[test]
    fn terms_of_a_zero_coefficient_are_left_out() {
        let ring = Lattice::chain(4, true).expect("ring");
        let sites = ring.sites();
        let bonds = ring.neighbours(0).expect("bonds").len();
        let exchange = |j: f64, delta: f64, dm: f64| Exchange {
            j: vec![j],
            delta: vec![delta],
            dm: vec![dm],
            field: 0.0,
        };
        let hopping = |t: f64| Hopping {
            t: vec![t],
            flux: 0.0,
        };
        let terms = |model: &Model| model.hamiltonian.terms.len();

        let ising = heisenberg_lattice(&ring, &exchange(1.0, 1.0, 0.0)).expect("Ising");
        let heisenberg = heisenberg_lattice(&ring, &exchange(1.0, 0.0, 0.0)).expect("Heisenberg");
        let moriya = heisenberg_lattice(&ring, &exchange(0.0, 0.0, 1.0)).expect("Moriya");
        assert_eq!(terms(&ising), bonds);
        assert_eq!(terms(&heisenberg), 3 * bonds);
        assert_eq!(terms(&moriya), 16 * bonds);
        // a coefficient that is not a number is not zero: left in
        let undefined = heisenberg_lattice(&ring, &exchange(1.0, f64::NAN, 0.0)).expect("nan");
        assert_eq!(terms(&undefined), 3 * bonds);

        let mut hand = Expr::default();
        for bond in ring.neighbours(0).expect("bonds") {
            hand = hand
                + Expr::from_terms(vec![Term::new(
                    Complex::ONE,
                    vec![
                        Elem::Sz(FactorId::new(bond.from)),
                        Elem::Sz(FactorId::new(bond.to)),
                    ],
                )]);
        }
        let space = Space::new(
            (0..sites)
                .map(|site| Factor::Spin { site, s2: 1 })
                .collect(),
        )
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let hand_block = hand
            .assemble(&space, &sector, &sector, 0.0)
            .expect("assemble");
        assert_eq!(block(&ising, &[]), hand_block);

        let free = kondo_lattice(&ring, &hopping(1.0), 0.0, 0.0).expect("no coupling");
        let kondo = kondo_lattice(&ring, &hopping(1.0), 1.0, 0.0).expect("Kondo");
        assert_eq!(terms(&free), 4 * bonds);
        assert_eq!(terms(&kondo), 4 * bonds + 4 * sites);

        let superexchange = superexchange(0, 1, 1.0).len();
        let hopping_only = tj_lattice(&ring, &hopping(1.0), vec![0.0], 0.0).expect("no exchange");
        let tj = tj_lattice(&ring, &hopping(1.0), vec![1.0], 0.0).expect("t-J");
        assert_eq!(terms(&hopping_only), 4 * bonds);
        assert_eq!(terms(&tj), 4 * bonds + superexchange * bonds);

        let atomic = hubbard_lattice(&ring, &hopping(0.0), &vec![1.0; sites], 0.5).expect("atomic");
        assert_eq!(terms(&atomic), 3 * sites);
        let hubbard =
            hubbard_lattice(&ring, &hopping(1.0), &vec![1.0; sites], 0.0).expect("Hubbard");
        assert_eq!(terms(&hubbard), 4 * bonds + sites);

        // the square lattice: a bond across the axis gives terms of the
        // coefficient zero to the current and to the kinetic energy of the
        // bonds, left out; a hopping that is not a number keeps its terms
        let square = Lattice::square(3, 3, [true; 2]).expect("square");
        let bonds = square.neighbours(0).expect("bonds");
        let along = |axis: usize| bonds.iter().filter(|bond| bond.vector[axis] != 0.0).count();
        let number = |operator: &Expr| operator.terms.len();
        for axis in 0..2 {
            let operator = current(&square, &hopping(1.0), axis).expect("current");
            assert_eq!(number(&operator), 4 * along(axis));
            let kinetic = bond_kinetic(&square, &hopping(1.0), axis).expect("kinetic");
            assert_eq!(number(&kinetic), 4 * along(axis));
            // a coefficient that is not a number is not zero: left in
            let undefined = current(&square, &hopping(f64::NAN), axis).expect("not a number");
            assert_eq!(number(&undefined), 4 * bonds.len());
            // a coefficient that is tiny is not zero either: left in
            let tiny = current(&square, &hopping(1e-13), axis).expect("tiny");
            assert_eq!(number(&tiny), 4 * along(axis));
        }
        // the axis normal to the plane: no bond along it, no term
        let normal = current(&square, &hopping(1.0), 2).expect("current");
        assert_eq!(number(&normal), 0);
    }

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
            let built = [
                current(&square, &hopping, axis).expect("current"),
                bond_kinetic(&square, &hopping, axis).expect("kinetic"),
            ];
            for (order, operator) in built.iter().enumerate() {
                let mut terms = Vec::new();
                for bond in square.neighbours(0).expect("bonds") {
                    let forward = Complex::from_polar(t, flux_phase(&square, &bond, flux));
                    let backward = forward.conj();
                    let (forward, backward) = match order {
                        0 => {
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
                let left_out = operator_block(operator, 9, &charges);
                assert_eq!(left_out, every, "the axis {axis}, the order {}", order + 1);
            }
        }
    }
}
