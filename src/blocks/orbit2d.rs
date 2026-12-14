//
// Project : RustED (风荷)
// File    : src/blocks/orbit2d.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbits of the states of a Fock sector under two commuting
//           translations and the basis of a momentum block they form
//

use std::sync::OnceLock;

use std::f64::consts::TAU;

use std::mem::size_of;

use fir::complex::Complex;

use crate::basis::Sector;
use crate::dense::Matrix;
use crate::error::Error;

/// An orbit of the states of the sector under two commuting translations
/// `x` and `y`, its amplitudes being exactly `+1` or `-1`.
#[derive(Clone, PartialEq)]
pub(crate) struct Orbit2 {
    /// The positions `(position, amplitude)` of the states with
    /// `x^a y^b |s> = amplitude |state>` for the `(a, b)` of `labels`,
    /// the representative first.
    pub(crate) path: Vec<(usize, Complex)>,

    /// For every member of `path` the translation `(a, b)` that reaches
    /// it first, in the lexicographic order of the pairs.
    pub(crate) labels: Vec<(u32, u32)>,

    /// The stabilizer of the representative: the `(a, b, sign)` with
    /// `x^a y^b |s> = sign |s>`.
    pub(crate) stabilizer: Vec<(u32, u32, f64)>,
}

/// The orbits of the states of a sector that the momentum
/// `(2 pi kx / lx, 2 pi ky / ly)` holds, in the order of the sector: each
/// one is a column of the projection, `p^(-1/2) sum_(a,b) e^{-i k . (a,b)}
/// A_(a,b) |s_(a,b)>` over the members of the orbit, `p` their number.
/// The lookup tables of the projection over the states of the sector are
/// built the first time an action on the block asks for them and kept
/// from then on; a clone does not copy them.
pub(crate) struct Orbit2Basis {
    /// The order of the translation `x`.
    pub(crate) lx: usize,

    /// The order of the translation `y`.
    pub(crate) ly: usize,

    /// The indices of the momentum, `2 pi kx / lx` and `2 pi ky / ly`.
    pub(crate) kx: usize,

    /// The index of the momentum along `y`.
    pub(crate) ky: usize,

    /// The orbits held, in their order.
    pub(crate) orbits: Vec<Orbit2>,

    /// The lookup tables over the states of the sector, built on the
    /// first call of `tables`.
    tables: OnceLock<Orbit2Tables>,
}

impl Orbit2Basis {
    /// The orbits the momentum `(2 pi kx / lx, 2 pi ky / ly)` holds on
    /// the `sector`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when an order is zero or a momentum
    /// index is not below its order, an orbit is empty or its period does
    /// not divide the order `lx ly` of the group, its labels are not one
    /// per member, distinct and below the orders, a stabilizer sign is
    /// not exactly `+1` or `-1`, the momentum does not hold an orbit, a
    /// position lies outside the sector, in two orbits or from `u32::MAX`
    /// on, or an amplitude is not exactly `+1` or `-1`.
    pub(crate) fn new(
        lx: usize,
        ly: usize,
        kx: usize,
        ky: usize,
        orbits: Vec<Orbit2>,
        sector: &Sector,
    ) -> Result<Orbit2Basis, Error> {
        if lx == 0 || ly == 0 || kx >= lx || ky >= ly {
            return Err(Error::InvalidInput(format!(
                "Orbit2Basis::new: the momentum ({kx}, {ky}) is not below the orders ({lx}, {ly})"
            )));
        }
        let group = lx.checked_mul(ly).ok_or_else(|| {
            Error::InvalidInput(format!(
                "Orbit2Basis::new: the orders {lx} and {ly} do not fit a usize"
            ))
        })?;
        let dim = sector.len();
        // the positions met so far: a position lies in one orbit; the
        // labels and the stabilizer elements of the orbit at hand
        let mut seen = vec![false; dim];
        let mut named = vec![false; group];
        let mut elements = vec![false; group];
        for (a, orbit) in orbits.iter().enumerate() {
            let period = orbit.path.len();
            if period == 0 || !group.is_multiple_of(period) {
                return Err(Error::InvalidInput(format!(
                    "Orbit2Basis::new: the orbit {a} has the period {period}, which does not \
                     divide the order {group} of the group"
                )));
            }
            if orbit.labels.len() != period {
                return Err(Error::InvalidInput(format!(
                    "Orbit2Basis::new: the orbit {a} has {} labels for {period} members",
                    orbit.labels.len()
                )));
            }
            named.fill(false);
            for &(i, j) in &orbit.labels {
                if i as usize >= lx || j as usize >= ly {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the label ({i}, {j}) of the orbit {a} is not below the \
                         orders ({lx}, {ly})"
                    )));
                }
                let element = i as usize * ly + j as usize;
                if named[element] {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the label ({i}, {j}) appears twice in the orbit {a}"
                    )));
                }
                named[element] = true;
            }
            elements.fill(false);
            for &(i, j, sign) in &orbit.stabilizer {
                if i as usize >= lx || j as usize >= ly {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the element ({i}, {j}) of the stabilizer of the orbit \
                         {a} is not below the orders ({lx}, {ly})"
                    )));
                }
                if sign != 1.0 && sign != -1.0 {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the stabilizer sign {sign} of the orbit {a} is not +1 \
                         or -1"
                    )));
                }
                let element = i as usize * ly + j as usize;
                if elements[element] {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the element ({i}, {j}) appears twice in the stabilizer \
                         of the orbit {a}"
                    )));
                }
                elements[element] = true;
            }
            if !Self::holds(orbit, lx, ly, kx, ky)? {
                return Err(Error::InvalidInput(format!(
                    "Orbit2Basis::new: the momentum ({kx}, {ky}) does not hold the orbit {a} of \
                     the period {period}"
                )));
            }
            for &(position, amplitude) in &orbit.path {
                if position >= dim || position >= u32::MAX as usize {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the orbit {a} names the position {position}, outside \
                         the sector or from u32::MAX on"
                    )));
                }
                if seen[position] {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the position {position} lies in two orbits"
                    )));
                }
                seen[position] = true;
                if amplitude.im != 0.0 || (amplitude.re != 1.0 && amplitude.re != -1.0) {
                    return Err(Error::InvalidInput(format!(
                        "Orbit2Basis::new: the amplitude {amplitude} of the position {position} is \
                         not +1 or -1"
                    )));
                }
            }
        }
        Ok(Orbit2Basis {
            lx,
            ly,
            kx,
            ky,
            orbits,
            tables: OnceLock::new(),
        })
    }

    /// Whether the orbit lies in the sector of the momentum
    /// `(2 pi kx / lx, 2 pi ky / ly)`: for every element of its
    /// stabilizer `e^{-i k . (a, b)}` is its sign, `2 (kx a ly + ky b lx)`
    /// being `0` modulo `2 lx ly` for the sign `+1` and `lx ly` for the
    /// sign `-1`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the congruence does not fit a
    /// `u64`.
    pub(crate) fn holds(
        orbit: &Orbit2,
        lx: usize,
        ly: usize,
        kx: usize,
        ky: usize,
    ) -> Result<bool, Error> {
        let narrow = |value: usize| u64::try_from(value).ok();
        let modulus = narrow(lx)
            .and_then(|order| narrow(ly).and_then(|other| order.checked_mul(other)))
            .and_then(|group| group.checked_mul(2))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Orbit2Basis::holds: the orders {lx} and {ly} do not fit the congruence"
                ))
            })?;
        for &(a, b, sign) in &orbit.stabilizer {
            let first = narrow(kx)
                .and_then(|k| k.checked_mul(u64::from(a)))
                .and_then(|n| narrow(ly).and_then(|order| n.checked_mul(order)));
            let second = narrow(ky)
                .and_then(|k| k.checked_mul(u64::from(b)))
                .and_then(|n| narrow(lx).and_then(|order| n.checked_mul(order)));
            let Some(rest) = first
                .zip(second)
                .and_then(|(first, second)| first.checked_add(second))
                .and_then(|n| n.checked_mul(2))
            else {
                return Err(Error::InvalidInput(format!(
                    "Orbit2Basis::holds: the element ({a}, {b}) does not fit the congruence"
                )));
            };
            let wanted = if sign < 0.0 { modulus / 2 } else { 0 };
            if rest % modulus != wanted {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The lookup tables over the `dim` states of the sector, built on
    /// the first call and kept from then on.
    pub(crate) fn tables(&self, dim: usize) -> &Orbit2Tables {
        self.tables.get_or_init(|| {
            let mut members = Vec::with_capacity(self.orbits.len());
            let mut orbit_of = vec![u32::MAX; dim];
            let mut coefficient = vec![Complex::ZERO; dim];
            for (a, orbit) in self.orbits.iter().enumerate() {
                // the constructor checked every position against the
                // sector and against `u32::MAX`, and the orbits are
                // fewer than the states
                let mut path = Vec::with_capacity(orbit.path.len());
                for (r, &(position, _)) in orbit.path.iter().enumerate() {
                    path.push(position as u32);
                    orbit_of[position] = a as u32;
                    coefficient[position] =
                        Self::entry(orbit, r, self.lx, self.ly, self.kx, self.ky);
                }
                members.push(path);
            }
            Orbit2Tables {
                members,
                orbit_of,
                coefficient,
            }
        })
    }

    /// The positions of the sector the orbits cover.
    pub(crate) fn positions(&self) -> Vec<usize> {
        self.orbits
            .iter()
            .flat_map(|orbit| orbit.path.iter().map(|&(position, _)| position))
            .collect()
    }

    /// The dense transform of the projection on a sector of `rows`
    /// states: a row per state of the sector, a column per orbit held.
    pub(crate) fn transform(&self, rows: usize) -> Matrix {
        let mut transform = Matrix::zeros_shape(rows, self.orbits.len());
        for (column, orbit) in self.orbits.iter().enumerate() {
            for (r, &(position, _)) in orbit.path.iter().enumerate() {
                transform.set(
                    position,
                    column,
                    Self::entry(orbit, r, self.lx, self.ly, self.kx, self.ky),
                );
            }
        }
        transform
    }

    /// The entry of the transform for the member `r` of the `orbit`:
    /// `p^(-1/2) A_r e^{-i k . (a_r, b_r)}`.
    fn entry(orbit: &Orbit2, r: usize, lx: usize, ly: usize, kx: usize, ky: usize) -> Complex {
        let (a, b) = orbit.labels[r];
        let angle =
            TAU * (kx as f64 * f64::from(a) / lx as f64 + ky as f64 * f64::from(b) / ly as f64);
        orbit.path[r]
            .1
            .scale(1.0 / (orbit.path.len() as f64).sqrt())
            * Complex::new(angle.cos(), -angle.sin())
    }
}

impl Clone for Orbit2Basis {
    /// The orbits are copied, the lookup tables are not: a clone builds
    /// them again when asked for.
    fn clone(&self) -> Orbit2Basis {
        Orbit2Basis {
            lx: self.lx,
            ly: self.ly,
            kx: self.kx,
            ky: self.ky,
            orbits: self.orbits.clone(),
            tables: OnceLock::new(),
        }
    }
}

impl PartialEq for Orbit2Basis {
    /// Two bases are equal when their orders, their momenta and their
    /// orbits are.
    fn eq(&self, other: &Self) -> bool {
        self.lx == other.lx
            && self.ly == other.ly
            && self.kx == other.kx
            && self.ky == other.ky
            && self.orbits == other.orbits
    }
}

/// The lookup tables of the orbits a momentum holds over the states of
/// the sector, twenty bytes per state.
pub(crate) struct Orbit2Tables {
    /// `members[a]`: the positions of the members of the orbit `a` in the
    /// sector, in the order of `orbits[a].path`.
    pub(crate) members: Vec<Vec<u32>>,

    /// For every state of the sector, the orbit it belongs to,
    /// `u32::MAX` outside the orbits held.
    pub(crate) orbit_of: Vec<u32>,

    /// For every state of the sector, the entry of the transform at the
    /// column of its orbit, the coefficient of the state in the lift:
    /// zero outside the orbits held.
    pub(crate) coefficient: Vec<Complex>,
}

impl Orbit2Tables {
    /// Memory of the tables, in bytes, by the capacity of their
    /// allocations.
    pub(crate) fn bytes(&self) -> usize {
        self.members
            .iter()
            .map(|path| path.capacity() * size_of::<u32>() + size_of::<Vec<u32>>())
            .sum::<usize>()
            + self.orbit_of.capacity() * size_of::<u32>()
            + self.coefficient.capacity() * size_of::<Complex>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId};
    use crate::blocks::{Kind, Projection};
    use crate::models::{Hopping, Lattice, Model};
    use crate::symmetry::Translation2D;

    use crate::models::hubbard_lattice;

    /// The Hubbard model on the periodic `lattice`, the hopping `1` and
    /// `U = 4` on every site, and the `(n, n)` sector of its space.
    fn square(lattice: &Lattice, n: usize, mu: f64) -> (Model, Sector) {
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let u = vec![4.0; lattice.sites()];
        let model = hubbard_lattice(lattice, &hopping, &u, mu).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
        (model, sector)
    }

    /// The translations of the modes by one cell along the two axes of
    /// the `lattice`: the image of every factor, the spin `s` of a site
    /// going to the spin `s` of its image.
    fn translations(lattice: &Lattice) -> (Vec<FactorId>, Vec<FactorId>) {
        let along = |axis: usize| -> Vec<FactorId> {
            let shift = lattice.shift(axis).expect("shift");
            (0..lattice.sites())
                .flat_map(|site| [2 * shift[site], 2 * shift[site] + 1])
                .map(FactorId::new)
                .collect()
        };
        (along(0), along(1))
    }

    /// A projection held as the orbits of two translations generates its
    /// dense form only when it is asked for; a clone does not copy the
    /// lookup tables, and `into_dense` gives the dense projection. An
    /// orbit of the period `2` whose stabilizer carries the sign `-1` is
    /// held by the momentum that holds it and refused by one that does
    /// not. Data that is not canonical is refused by `Orbit2Basis::new`.
    #[test]
    fn the_projection_is_lazy_and_its_bad_data_is_refused() {
        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 1, 0.0);
        let (x, y) = translations(&lattice);
        let translation = Translation2D::new(&model.space, &sector, &x, &y).expect("translations");
        let projection = translation.projection(1, 0).expect("projection");
        assert!(projection.dense.get().is_none());
        assert_ne!(
            projection,
            translation.projection(0, 0).expect("projection")
        );
        assert_eq!(
            projection,
            translation.projection(1, 0).expect("projection")
        );
        // a clone does not copy the lookup tables
        let copied = projection.clone();
        let Kind::Orbits2(copy) = copied.kind() else {
            panic!("the orbits of two translations");
        };
        let Kind::Orbits2(basis) = projection.kind() else {
            panic!("the orbits of two translations");
        };
        assert!(copy.tables.get().is_none());
        assert_eq!(basis.tables(16).orbit_of.len(), 16);
        assert!(copy.tables.get().is_none());
        assert_eq!(copied, projection);
        let canonical = basis.orbits.clone();
        // the dense projection
        let dense = projection.into_dense().expect("dense");
        assert!(matches!(dense.kind, Kind::Dense(_)));
        assert_eq!(dense.len(), 4);

        let refused = |lx: usize, kx: usize, ky: usize, orbits: Vec<Orbit2>, fragment: &str| {
            match Orbit2Basis::new(lx, 2, kx, ky, orbits, &sector) {
                Err(Error::InvalidInput(message)) => {
                    assert!(message.contains(fragment), "{message}")
                }
                Err(other) => panic!("{fragment}: {other:?}"),
                Ok(_) => panic!("{fragment}: the orbits are accepted"),
            }
        };
        let changed = |change: fn(&mut Vec<Orbit2>)| -> Vec<Orbit2> {
            let mut orbits = canonical.clone();
            change(&mut orbits);
            orbits
        };
        // an orbit of the period `2` whose stabilizer carries the sign
        // `-1`: the momentum `(1, 0)` holds it, `(0, 0)` does not
        let mut short = canonical.clone();
        short[0].path.truncate(2);
        short[0].labels = vec![(0, 0), (1, 0)];
        short[0].stabilizer = vec![(0, 0, 1.0), (1, 0, -1.0)];
        let held = Orbit2Basis::new(2, 2, 1, 0, short.clone(), &sector).expect("the short orbit");
        let read = Projection::structured(sector.clone(), Kind::Orbits2(Box::new(held)));
        assert_eq!(read.len(), 4);

        // what is not canonical is refused
        refused(0, 1, 0, canonical.clone(), "not below the orders (0, 2)");
        refused(2, 1, 2, canonical.clone(), "not below the orders (2, 2)");
        // the element `(1, 0)` of the sign `+1` is not held at `(1, 0)`
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].stabilizer = vec![(0, 0, 1.0), (1, 0, 1.0)]),
            "does not hold the orbit 0 of the period 4",
        );
        refused(2, 0, 0, short, "does not hold the orbit 0 of the period 2");
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].path = Vec::new()),
            "has the period 0",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].labels = vec![(0, 0)]),
            "has 1 labels for 4 members",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].labels[0] = (2, 0)),
            "the label (2, 0) of the orbit 0 is not below the orders (2, 2)",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[1].labels[0] = (0, 1)),
            "the label (0, 1) appears twice in the orbit 1",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].stabilizer = vec![(0, 0, 0.0)]),
            "the stabilizer sign 0 of the orbit 0 is not +1 or -1",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].stabilizer = vec![(0, 0, 1.0), (2, 1, 1.0)]),
            "the element (2, 1) of the stabilizer of the orbit 0 is not below the orders (2, 2)",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].stabilizer = vec![(0, 0, 1.0), (0, 0, 1.0)]),
            "the element (0, 0) appears twice in the stabilizer of the orbit 0",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].path[0].1 = Complex::new(0.0, 1.0)),
            "is not +1 or -1",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| orbits[0].path[0].0 = 16),
            "outside the sector",
        );
        refused(
            2,
            1,
            0,
            changed(|orbits| {
                let again = orbits[0].clone();
                orbits.push(again);
            }),
            "lies in two orbits",
        );
    }
}
