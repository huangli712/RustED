//
// Project : RustED (风荷)
// File    : src/symmetry/spatial/translation2d.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : two commuting translations of the fermionic modes of a Fock
//           sector and the projections onto their momenta
//

use std::f64::consts::TAU;
use std::mem::size_of;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::basis::{Factor, FactorId, Kind, Projection, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::symmetry::spatial::translation::{lcm, shift};

/// An orbit of the states of the sector under two commuting translations
/// `x` and `y`, its amplitudes being exactly `+1` or `-1`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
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

/// The translations of the fermionic modes on a Fock sector along two
/// axes: two permutations of the modes that commute and generate the
/// group `Z_lx x Z_ly`, and the projections of the sector onto the
/// momenta of that group.
pub struct Translation2d {
    /// The sector.
    sector: Sector,

    /// The order of the translation `x`: the number of translations that
    /// give back the identity.
    lx: usize,

    /// The order of the translation `y`.
    ly: usize,

    /// The orbits of the states of the sector, each by its lowest state.
    orbits: Vec<Orbit2>,

    /// For every state of the sector, the position and the amplitude of
    /// its image under `x`, `x |s> = amplitude |image>`.
    x: Vec<(usize, Complex)>,

    /// The same under `y`.
    y: Vec<(usize, Complex)>,
}

impl Translation2d {
    /// The translations of the `sector` of the `space` that map the
    /// factor `k` onto the factor `x[k]` and onto the factor `y[k]`:
    /// permutations of the fermionic modes, the other factors staying,
    /// neither the identity, commuting as permutations of the modes and
    /// on every state of the sector, fermionic signs included. The orders
    /// of the translations are the orders of the permutations. The sector
    /// must be closed under both.
    ///
    /// The states of an orbit of the period `p` lie in the sector of the
    /// momentum `(kx, ky)` exactly when `e^{-i k . (a, b)}` is the sign
    /// of every `(a, b)` of its stabilizer.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `x` or `y` is not a permutation
    /// of the factors other than the identity that moves fermions only,
    /// when the two do not commute, and when a translation maps a state
    /// of the sector outside of it.
    pub fn new(
        space: &Space,
        sector: &Sector,
        x: &[FactorId],
        y: &[FactorId],
    ) -> Result<Translation2d, Error> {
        let count = space.n_factors();
        for (name, image) in [("x", x), ("y", y)] {
            if image.len() != count {
                return Err(Error::InvalidInput(format!(
                    "Translation2d::new: {} images for {count} factors in {name}",
                    image.len()
                )));
            }
        }
        // the image of every mode as a slot; only the fermions move
        let permutation = |name: &str, image: &[FactorId]| -> Result<Vec<usize>, Error> {
            let mut target = vec![0; count];
            let mut seen = vec![false; count];
            for (k, &id) in image.iter().enumerate() {
                if id.index() != k
                    && !matches!(space.factor(FactorId::new(k)), Factor::Fermion { .. })
                {
                    return Err(Error::InvalidInput(format!(
                        "Translation2d::new: the factor {k} is not a fermion and does not move in \
                         {name}"
                    )));
                }
                target[k] = id.index();
                seen[id.index()] = true;
            }
            if seen.iter().any(|&s| !s) {
                return Err(Error::InvalidInput(format!(
                    "Translation2d::new: the images of {name} are not a permutation of the factors"
                )));
            }
            Ok(target)
        };
        let target_x = permutation("x", x)?;
        let target_y = permutation("y", y)?;
        // the order of a permutation: the least common multiple of the
        // lengths of its cycles
        let order = |target: &[usize]| -> usize {
            let mut order = 1;
            let mut visited = vec![false; count];
            for k in 0..count {
                if visited[k] || target[k] == k {
                    continue;
                }
                let (mut length, mut at) = (0, k);
                loop {
                    visited[at] = true;
                    length += 1;
                    at = target[at];
                    if at == k {
                        break;
                    }
                }
                order = lcm(order, length);
            }
            order
        };
        for (name, target) in [("x", &target_x), ("y", &target_y)] {
            if order(target) == 1 {
                return Err(Error::InvalidInput(format!(
                    "Translation2d::new: the translation {name} is the identity"
                )));
            }
        }
        if (0..count).any(|k| target_x[target_y[k]] != target_y[target_x[k]]) {
            return Err(Error::InvalidInput(
                "Translation2d::new: the translations x and y do not commute as permutations of \
                 the modes"
                    .to_owned(),
            ));
        }
        // the image of every state
        let states = sector.states();
        let images = |name: &str, target: &[usize]| -> Result<Vec<(usize, Complex)>, Error> {
            let mut shifted = Vec::with_capacity(states.len());
            for &state in states {
                let (next, sign) = shift(space, target, state);
                let position = sector.position(next).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Translation2d::new: the image of the state {state} under {name} lies \
                         outside the sector"
                    ))
                })?;
                shifted.push((position, sign));
            }
            Ok(shifted)
        };
        let (x, y) = (images("x", &target_x)?, images("y", &target_y)?);
        // the two translations commute on every state, signs included:
        // `x y |s>` and `y x |s>` are the same state with the same sign
        for (position, &(vy, ay)) in y.iter().enumerate() {
            let (vx, ax) = x[position];
            let ((xy, sxy), (yx, syx)) = (x[vy], y[vx]);
            if xy != yx || sxy * ay != syx * ax {
                return Err(Error::InvalidInput(format!(
                    "Translation2d::new: the translations x and y do not commute on the state {}",
                    sector.state(position)
                )));
            }
        }
        // the orbits, each from its lowest state; `x^a |s>` with its
        // amplitude, then `y^b` of it, the pairs `(a, b)` in their
        // lexicographic order
        let (lx, ly) = (order(&target_x), order(&target_y));
        let mut orbit = vec![usize::MAX; states.len()];
        let mut orbits = Vec::new();
        for first in 0..states.len() {
            if orbit[first] != usize::MAX {
                continue;
            }
            let mut path = Vec::new();
            let mut labels = Vec::new();
            let mut stabilizer = Vec::new();
            let (mut along, mut amplitude) = (first, Complex::ONE);
            for a in 0..lx {
                let (mut at, mut sign) = (along, amplitude);
                for b in 0..ly {
                    if at == first {
                        stabilizer.push((a as u32, b as u32, sign.re));
                    }
                    if orbit[at] == usize::MAX {
                        orbit[at] = orbits.len();
                        path.push((at, sign));
                        labels.push((a as u32, b as u32));
                    }
                    let (next, amp) = y[at];
                    at = next;
                    sign *= amp;
                }
                let (next, amp) = x[along];
                along = next;
                amplitude *= amp;
            }
            orbits.push(Orbit2 {
                path,
                labels,
                stabilizer,
            });
        }
        Ok(Translation2d {
            sector: sector.clone(),
            lx,
            ly,
            orbits,
            x,
            y,
        })
    }

    /// The sector.
    pub fn sector(&self) -> &Sector {
        &self.sector
    }

    /// The order of the translation `x`.
    pub fn order_x(&self) -> usize {
        self.lx
    }

    /// The order of the translation `y`.
    pub fn order_y(&self) -> usize {
        self.ly
    }

    /// The number of orbits of the states of the sector.
    pub fn orbits(&self) -> usize {
        self.orbits.len()
    }

    /// The lowest state of the orbit `a`.
    pub fn representative(&self, a: usize) -> State {
        self.sector.state(self.orbits[a].path[0].0)
    }

    /// The period of the orbit `a`: the number of its states.
    pub fn period(&self, a: usize) -> usize {
        self.orbits[a].path.len()
    }

    /// The stabilizer of the representative of the orbit `a`: the
    /// `(c, d, sign)` with `x^c y^d |s> = sign |s>`, `s` the
    /// representative.
    pub fn stabilizer(&self, a: usize) -> &[(u32, u32, f64)] {
        &self.orbits[a].stabilizer
    }

    /// Whether the orbit `a` lies in the sector of the momentum
    /// `(2 pi kx / lx, 2 pi ky / ly)`, false for a momentum index not
    /// below its order.
    pub fn holds(&self, a: usize, kx: usize, ky: usize) -> bool {
        kx < self.lx
            && ky < self.ly
            && Orbit2Basis::holds(&self.orbits[a], self.lx, self.ly, kx, ky).unwrap_or(false)
    }

    /// The dimension of the sector of the momentum
    /// `(2 pi kx / lx, 2 pi ky / ly)`, zero for a momentum index not
    /// below its order.
    pub fn dimension(&self, kx: usize, ky: usize) -> usize {
        if kx >= self.lx || ky >= self.ly {
            return 0;
        }
        self.orbits
            .iter()
            .filter(|orbit| Orbit2Basis::holds(orbit, self.lx, self.ly, kx, ky).unwrap_or(false))
            .count()
    }

    /// The image of the state at the `position` of the sector under `x`,
    /// `x |s> = amplitude |image>`: the position of the image and the
    /// amplitude.
    pub fn image_x(&self, position: usize) -> (usize, Complex) {
        self.x[position]
    }

    /// The image of the state at the `position` of the sector under `y`.
    pub fn image_y(&self, position: usize) -> (usize, Complex) {
        self.y[position]
    }

    /// The projection of the sector onto the momentum
    /// `(kx, ky) = (2 pi kx / lx, 2 pi ky / ly)`: the columns are the
    /// orthonormal states `|k, a> = p^(-1/2) sum_(a,b) e^{-i k . (a,b)}
    /// A_(a,b) |s_(a,b)>` of the orbits whose stabilizer the momentum
    /// holds. The projection holds these orbits, its dense matrix being
    /// generated the first time it is asked for.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a momentum index is not below
    /// the order of its translation, and the errors of `Orbit2Basis::new`.
    pub fn projection(&self, kx: usize, ky: usize) -> Result<Projection, Error> {
        if kx >= self.lx || ky >= self.ly {
            return Err(Error::InvalidInput(format!(
                "Translation2d::projection: the momentum ({kx}, {ky}) is not below the orders ({}, \
                 {})",
                self.lx, self.ly
            )));
        }
        let orbits: Vec<Orbit2> = self
            .orbits
            .iter()
            .filter(|orbit| Orbit2Basis::holds(orbit, self.lx, self.ly, kx, ky).unwrap_or(false))
            .cloned()
            .collect();
        let basis = Orbit2Basis::new(self.lx, self.ly, kx, ky, orbits, &self.sector)?;
        Ok(Projection::structured(
            self.sector.clone(),
            Kind::Orbits2(Box::new(basis)),
        ))
    }

    /// The projection of the sector onto the momentum `(kx, ky)` as a
    /// dense projection: `projection` holding its matrix.
    ///
    /// # Errors
    /// Returns the errors of `Translation2d::projection`, and
    /// `Error::CapacityExceeded` when the dense transform exceeds the
    /// budget of 2 GiB.
    pub fn project(&self, kx: usize, ky: usize) -> Result<Projection, Error> {
        self.projection(kx, ky)?.into_dense()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{BlockBasis, Charge, Spin};
    use crate::linalg::Matrix;
    use crate::models::{Hopping, Lattice, Model};
    use crate::ops::Action;
    use crate::testing::Rng;

    use crate::linalg::eigh;
    use crate::models::{hubbard_lattice, hubbard_peierls};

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

    /// The largest distance of two matrices of the same shape.
    fn distance(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        (0..a.nrows())
            .flat_map(|r| (0..a.ncols()).map(move |c| (r, c)))
            .map(|(r, c)| (a.get(r, c) - b.get(r, c)).abs())
            .fold(0.0, f64::max)
    }

    /// The matrix of the `action` on its block, column by column.
    fn matrix_of(action: &Action<'_>) -> Matrix {
        let n = action.dim();
        let mut matrix = Matrix::zeros_shape(n, n);
        for c in 0..n {
            let mut x = vec![Complex::ZERO; n];
            x[c] = Complex::ONE;
            let column = action.apply(&x).expect("apply");
            for (r, &value) in column.iter().enumerate() {
                matrix.set(r, c, value);
            }
        }
        matrix
    }

    /// A copy of the JSON `value` changed by the `change`.
    fn changed(
        value: &serde_json::Value,
        change: impl FnOnce(&mut serde_json::Value),
    ) -> serde_json::Value {
        let mut copy = value.clone();
        change(&mut copy);
        copy
    }

    /// The nine momentum blocks of the `(2, 2)` sector of the `3 x 3`
    /// torus carry the whole sector: each holds `144` orbits, the nine
    /// add up to the `1296` states, every block is orthonormal, the union
    /// of their spectra is the spectrum of the sector, and the spectra
    /// at `(kx, ky)` and `(-kx, -ky)` are the same.
    #[test]
    fn the_momentum_blocks_of_the_torus_carry_the_whole_sector() {
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 2, 0.0);
        assert_eq!(sector.len(), 1296);
        let (x, y) = translations(&lattice);
        let translation = Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
        assert_eq!(
            (
                translation.order_x(),
                translation.order_y(),
                translation.orbits()
            ),
            (3, 3, 144)
        );
        let h = model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("assemble");
        let whole = eigh(&h).expect("eigh").0;
        let mut spectra: Vec<Vec<f64>> = Vec::new();
        let mut held = 0;
        for kx in 0..3 {
            for ky in 0..3 {
                let projection = translation.projection(kx, ky).expect("projection");
                assert_eq!(projection.len(), 144);
                assert_eq!(translation.dimension(kx, ky), projection.len());
                held += projection.len();
                let transform = projection.transform();
                let gram = transform.adjoint().matmul(transform);
                assert!(
                    distance(&gram, &Matrix::identity(144)) < 1e-13,
                    "({kx}, {ky})"
                );
                let basis = BlockBasis::Projected(projection);
                let action =
                    Action::on_block_as(&model.space, &model.hamiltonian, &basis, true, false)
                        .expect("action");
                assert_eq!((action.dim(), action.states()), (144, 1296));
                spectra.push(eigh(&matrix_of(&action)).expect("eigh").0);
            }
        }
        assert_eq!(held, 1296);
        let mut union: Vec<f64> = spectra.iter().flatten().copied().collect();
        union.sort_by(f64::total_cmp);
        assert_eq!(union.len(), whole.len());
        let largest = union
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(largest < 1e-12, "{largest:e}");
        for (kx, ky) in [(1, 0), (2, 0), (1, 1), (1, 2), (2, 1)] {
            let opposite = 3 * ((3 - kx) % 3) + (3 - ky) % 3;
            let gap = spectra[3 * kx + ky]
                .iter()
                .zip(&spectra[opposite])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(gap < 1e-12, "({kx}, {ky}): {gap:e}");
        }
    }

    /// The dimensions of the sixteen momenta of the `(4, 4)` sector of
    /// the `4 x 4` torus, `3,312,400` states, are the numbers the
    /// reference script `ref_orbits2d.py` counts from the traces of the
    /// elements of the group, and the sector has the number of orbits it
    /// counts by Burnside's lemma; the numbers add up to the sector.
    #[test]
    fn the_dimensions_are_those_of_the_reference_count() {
        let lattice = Lattice::square(4, 4, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 4, 0.0);
        assert_eq!(sector.len(), 3_312_400);
        let (x, y) = translations(&lattice);
        let translation = Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
        assert_eq!((translation.order_x(), translation.order_y()), (4, 4));
        let reference = [
            [207_184, 206_976, 207_168, 206_976],
            [206_976, 206_976, 206_976, 206_976],
            [207_168, 206_976, 207_168, 206_976],
            [206_976, 206_976, 206_976, 206_976],
        ];
        for (kx, row) in reference.iter().enumerate() {
            for (ky, &expected) in row.iter().enumerate() {
                assert_eq!(translation.dimension(kx, ky), expected, "({kx}, {ky})");
            }
        }
        assert_eq!(translation.orbits(), 207_184);
        assert_eq!(reference.iter().flatten().sum::<usize>(), sector.len());
        // the orbits a momentum holds are as many
        for (kx, ky) in [(0, 0), (1, 0), (2, 2), (3, 1)] {
            let held = (0..translation.orbits())
                .filter(|&a| translation.holds(a, kx, ky))
                .count();
            assert_eq!(held, reference[kx][ky], "({kx}, {ky})");
        }
        assert_eq!(
            translation.projection(1, 1).expect("projection").len(),
            206_976
        );
    }

    /// On blocks of complex phases the operator acts as its compression
    /// `T^dag O T` by the structured path: the Hubbard Hamiltonian, and
    /// a hopping with the phase `e^{i theta}` on every `+x` bond and
    /// `e^{-i theta}` on every `-x` bond, `theta = 0.4`, whose imaginary
    /// matrix elements tell the conjugate of the diagonal from its
    /// transpose. The matrix is that of the explicit assembly, the
    /// diagonal is its diagonal, and a vector is lifted, acted on and
    /// restricted as the transform does it.
    #[test]
    fn the_structured_block_acts_as_the_compression() {
        let lattice = Lattice::square(3, 3, [true; 2]).expect("lattice");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let u = vec![4.0; lattice.sites()];
        let model = hubbard_lattice(&lattice, &hopping, &u, 0.5).expect("model");
        let phased = hubbard_peierls(&lattice, &hopping, &u, 0.5, 0, 0.4).expect("phased");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        let (x, y) = translations(&lattice);
        let translation = Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
        let mut rng = Rng(2026_1209);
        for (index, expr) in [&model.hamiltonian, &phased.hamiltonian].iter().enumerate() {
            for (kx, ky) in [(1, 2), (2, 2), (0, 0)] {
                let projection = translation.projection(kx, ky).expect("projection");
                let basis = BlockBasis::Projected(projection.clone());
                let n = basis.len();
                let expected = expr
                    .assemble_projected(&model.space, &basis, &basis, 0.0)
                    .expect("compression");
                // the block is of complex phases, or the operator of
                // imaginary matrix elements: the compression is not its
                // own transpose, so that the conjugates are told apart
                let imaginary = (0..n)
                    .map(|a| {
                        (0..n)
                            .map(|b| expected.get(a, b).im.abs())
                            .fold(0.0, f64::max)
                    })
                    .fold(0.0, f64::max);
                if index == 1 || (kx, ky) != (0, 0) {
                    assert!(imaginary > 1e-2, "({kx}, {ky}): {imaginary:e}");
                }
                let action =
                    Action::on_block_as(&model.space, expr, &basis, true, false).expect("action");
                assert!(matches!(action, Action::Orbits2 { .. }), "{action:?}");
                assert_eq!((action.dim(), action.states()), (n, 1296));
                assert_eq!(action.lifted_bytes(), Some(1296 * 2 * size_of::<Complex>()));
                let found = matrix_of(&action);
                let error = distance(&found, &expected);
                assert!(error < 1e-13, "({kx}, {ky}): {error:e}");
                let diagonal = action.diagonal();
                assert_eq!(diagonal.len(), n);
                for (a, &value) in diagonal.iter().enumerate() {
                    assert!(
                        (value - expected.get(a, a).re).abs() < 1e-13,
                        "the diagonal {a}"
                    );
                }
                // one vector: lifted by the transform, acted on through
                // the dense matrix of the sector, restricted by its
                // adjoint
                let vector: Vec<Complex> = (0..n)
                    .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
                    .collect();
                let transform = projection.transform().clone();
                let dense = expr
                    .assemble(&model.space, &sector, &sector, 0.0)
                    .expect("assemble");
                let lifted = action.lift(&vector).expect("lift");
                for (r, &value) in lifted.iter().enumerate() {
                    let sum: Complex = (0..n).map(|a| transform.get(r, a) * vector[a]).sum();
                    assert!((value - sum).abs() < 1e-13, "the row {r}");
                }
                let image: Vec<Complex> = (0..1296)
                    .map(|r| (0..1296).map(|c| dense.get(r, c) * lifted[c]).sum())
                    .collect();
                let back = action.restrict(&image).expect("restrict");
                let product = action.apply(&vector).expect("apply");
                for a in 0..n {
                    let sum: Complex = (0..1296)
                        .map(|r| transform.get(r, a).conj() * image[r])
                        .sum();
                    assert!((back[a] - sum).abs() < 1e-13, "the column {a}");
                    assert!((product[a] - sum).abs() < 1e-13, "the column {a}");
                }
            }
        }
    }

    /// A projection held as the orbits of two translations is written
    /// with its canonical data alone, `from` then `orbits2`, and reads
    /// back equal as a JSON value, as a JSON string and inside a block,
    /// its dense form not generated on the way; a clone does not copy the
    /// lookup tables; the dense projection reads back dense. An orbit of
    /// the period `2` whose stabilizer carries the sign `-1` is read by
    /// the momentum that holds it and refused by one that does not. Data
    /// that is not canonical is refused on reading.
    #[test]
    fn the_projection_round_trips_and_its_bad_data_is_refused() {
        use serde_json::json;

        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 1, 0.0);
        let (x, y) = translations(&lattice);
        let translation = Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
        let projection = translation.projection(1, 0).expect("projection");
        let value = serde_json::to_value(&projection).expect("json");
        let keys: Vec<&str> = value
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["from", "orbits2"]);
        for (key, expected) in [("lx", 2), ("ly", 2), ("kx", 1), ("ky", 0)] {
            assert_eq!(value["orbits2"][key], json!(expected), "{key}");
        }
        assert_eq!(
            value["orbits2"]["orbits"][0]["labels"],
            json!([[0, 0], [0, 1], [1, 0], [1, 1]])
        );
        assert_eq!(
            value["orbits2"]["orbits"][0]["stabilizer"],
            json!([[0, 0, 1.0]])
        );
        let back: Projection = serde_json::from_value(value).expect("read");
        assert_eq!(back, projection);
        let text = serde_json::to_string(&projection).expect("json");
        assert!(!text.contains("transform"));
        let back: Projection = serde_json::from_str(&text).expect("read");
        assert_eq!(back, projection);
        let block = BlockBasis::Projected(projection.clone());
        let back: BlockBasis =
            serde_json::from_str(&serde_json::to_string(&block).expect("json")).expect("read");
        assert_eq!(back, block);
        let BlockBasis::Projected(back) = back else {
            panic!("a projected block");
        };
        assert!(back.dense.get().is_none());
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
        // the dense projection
        let dense = projection.into_dense().expect("dense");
        let back: Projection =
            serde_json::from_str(&serde_json::to_string(&dense).expect("json")).expect("read");
        assert_eq!(back, dense);
        assert!(matches!(back.kind, Kind::Dense(_)));
        assert_eq!(dense.len(), 4);

        // an orbit of the period `2` whose stabilizer carries the sign
        // `-1`: the momentum `(1, 0)` holds it, `(0, 0)` does not
        let projection = translation.projection(1, 0).expect("projection");
        let value = serde_json::to_value(&projection).expect("json");
        let short = changed(&value, |v| {
            let orbit = &mut v["orbits2"]["orbits"][0];
            let (first, second) = (orbit["path"][0].clone(), orbit["path"][1].clone());
            orbit["path"] = json!([first, second]);
            orbit["labels"] = json!([[0, 0], [1, 0]]);
            orbit["stabilizer"] = json!([[0, 0, 1.0], [1, 0, -1.0]]);
        });
        let read: Projection = serde_json::from_value(short.clone()).expect("the short orbit");
        assert_eq!(read.len(), 4);
        assert!(matches!(read.kind, Kind::Orbits2(_)));

        // what is not canonical is refused
        let plus = json!({"re": 1.0, "im": 0.0});
        let transform = json!({"rows": 16, "cols": 4, "data": vec![plus; 64]});
        let cases = vec![
            (
                changed(&value, |v| v["orbits2"]["lx"] = json!(0)),
                "not below the orders (0, 2)",
            ),
            (
                changed(&value, |v| v["orbits2"]["ky"] = json!(2)),
                "not below the orders (2, 2)",
            ),
            // the element `(1, 0)` of the sign `+1` is not held at `(1, 0)`
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["stabilizer"] = json!([[0, 0, 1.0], [1, 0, 1.0]]);
                }),
                "does not hold the orbit 0 of the period 4",
            ),
            (
                changed(&short, |v| v["orbits2"]["kx"] = json!(0)),
                "does not hold the orbit 0 of the period 2",
            ),
            (
                changed(&value, |v| v["orbits2"]["orbits"][0]["path"] = json!([])),
                "has the period 0",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["labels"] = json!([[0, 0]])
                }),
                "has 1 labels for 4 members",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["labels"][0] = json!([2, 0])
                }),
                "the label (2, 0) of the orbit 0 is not below the orders (2, 2)",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][1]["labels"][0] = json!([0, 1])
                }),
                "the label (0, 1) appears twice in the orbit 1",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["stabilizer"] = json!([[0, 0, 0.0]]);
                }),
                "the stabilizer sign 0 of the orbit 0 is not +1 or -1",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["stabilizer"] = json!([[0, 0, 1.0], [2, 1, 1.0]]);
                }),
                "the element (2, 1) of the stabilizer of the orbit 0 is not below the orders (2, \
                 2)",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["stabilizer"] = json!([[0, 0, 1.0], [0, 0, 1.0]]);
                }),
                "the element (0, 0) appears twice in the stabilizer of the orbit 0",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["path"][0][1] = json!({"re": 0.0, "im": 1.0});
                }),
                "is not +1 or -1",
            ),
            (
                changed(&value, |v| {
                    v["orbits2"]["orbits"][0]["path"][0][0] = json!(16)
                }),
                "outside the sector",
            ),
            (
                changed(&value, |v| {
                    let again = v["orbits2"]["orbits"][0].clone();
                    v["orbits2"]["orbits"]
                        .as_array_mut()
                        .expect("the orbits")
                        .push(again);
                }),
                "lies in two orbits",
            ),
            (
                changed(&value, |v| v["transform"] = transform.clone()),
                "exactly one of a transform",
            ),
            (
                changed(&value, |v| {
                    v["orbits"] = json!({"order": 2, "momentum": 0, "orbits": []});
                }),
                "exactly one of a transform",
            ),
            (
                changed(&value, |v| {
                    v.as_object_mut().expect("object").remove("orbits2");
                }),
                "exactly one of a transform",
            ),
        ];
        for (value, fragment) in cases {
            let err =
                serde_json::from_value::<Projection>(value.clone()).expect_err("the JSON is read");
            assert!(err.to_string().contains(fragment), "{value}: {err}");
        }
    }

    /// The sectors of the `2 x 2` torus have the orbits the reference
    /// script `ref_orbits2d.py` counts: `(1, 1)`, sixteen states, four
    /// orbits of the period `4` whose stabilizer is trivial, every
    /// momentum holding all four; `(2, 2)`, thirty-six states, twelve
    /// orbits, six of the period `2`, the momenta holding `12`, `8`, `8`
    /// and `8` of them. The period times the stabilizer is the order of
    /// the group, the labels rise from `(0, 0)`, a representative is the
    /// lowest state of its orbit, and the two translations commute on
    /// every state.
    #[test]
    fn the_orbits_of_the_small_torus_are_as_expected() {
        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (x, y) = translations(&lattice);
        for (n, states, orbits, dimensions, short) in [
            (1, 16, 4, [[4, 4], [4, 4]], 0),
            (2, 36, 12, [[12, 8], [8, 8]], 6),
        ] {
            let (model, sector) = square(&lattice, n, 0.0);
            let translation =
                Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
            assert_eq!(sector.len(), states, "n = {n}");
            assert_eq!(translation.sector(), &sector);
            assert_eq!(
                (
                    translation.order_x(),
                    translation.order_y(),
                    translation.orbits()
                ),
                (2, 2, orbits),
                "n = {n}"
            );
            let mut found = 0;
            for a in 0..orbits {
                let orbit = &translation.orbits[a];
                let period = translation.period(a);
                assert_eq!(period * translation.stabilizer(a).len(), 4, "the orbit {a}");
                assert_eq!(orbit.stabilizer[0], (0, 0, 1.0));
                assert_eq!(orbit.labels[0], (0, 0));
                assert!(
                    orbit.labels.windows(2).all(|pair| pair[0] < pair[1]),
                    "the orbit {a}"
                );
                let representative = translation.representative(a);
                assert_eq!(sector.position(representative), Some(orbit.path[0].0));
                assert_eq!(orbit.path[0].1, Complex::ONE);
                for &(position, amplitude) in &orbit.path {
                    assert!(sector.state(position) >= representative);
                    assert!(amplitude == Complex::ONE || amplitude == -Complex::ONE);
                }
                match period {
                    2 => {
                        found += 1;
                        assert_eq!(orbit.labels.len(), 2);
                        assert_ne!(orbit.labels[1], (0, 0));
                        // the element of the stabilizer is neither the
                        // identity nor of another sign than `+-1`
                        assert_ne!(orbit.stabilizer[1], (0, 0, 1.0));
                        assert!(orbit.stabilizer[1].2 == 1.0 || orbit.stabilizer[1].2 == -1.0);
                    }
                    4 => {
                        assert_eq!(orbit.stabilizer, vec![(0, 0, 1.0)]);
                        assert_eq!(orbit.labels, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
                    }
                    _ => panic!("the period {period}"),
                }
            }
            assert_eq!(found, short, "n = {n}");
            for (kx, ky) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                assert_eq!(translation.dimension(kx, ky), dimensions[kx][ky], "n = {n}");
                let held = (0..orbits)
                    .filter(|&a| translation.holds(a, kx, ky))
                    .count();
                assert_eq!(held, dimensions[kx][ky], "n = {n}, ({kx}, {ky})");
            }
            // two translations give back the state, the signs multiplied,
            // and the two translations commute in that sense
            for position in 0..sector.len() {
                let (first, ax) = translation.image_x(position);
                let (back, bx) = translation.image_x(first);
                assert_eq!((back, ax * bx), (position, Complex::ONE));
                let (second, ay) = translation.image_y(position);
                let (back, by) = translation.image_y(second);
                assert_eq!((back, ay * by), (position, Complex::ONE));
                let ((xy, sxy), (yx, syx)) =
                    (translation.image_x(second), translation.image_y(first));
                assert_eq!((xy, sxy * ay), (yx, syx * ax), "the state {position}");
            }
            if n == 1 {
                let projection = translation.projection(0, 0).expect("projection");
                assert!(
                    format!("{projection:?}")
                        .contains("orbits: 4 held at the momentum (0, 0) of the orders (2, 2)")
                );
            }
        }
    }

    /// What cannot serve is refused: a translation that moves a spin or
    /// is not a permutation of the factors or is the identity, two
    /// translations that do not commute, and a momentum beyond the
    /// orders.
    #[test]
    fn what_cannot_serve_is_refused() {
        let refused = |found: Result<Translation2d, Error>, fragment: &str| match found {
            Err(Error::InvalidInput(message)) => {
                message.starts_with("Translation2d::new:") && message.contains(fragment)
            }
            _ => false,
        };
        // four fermionic modes and a spin
        let fermion = |site: usize, spin: Spin| Factor::Fermion {
            site,
            orbital: 0,
            spin,
        };
        let factors = vec![
            fermion(0, Spin::Up),
            fermion(0, Spin::Down),
            fermion(1, Spin::Up),
            fermion(1, Spin::Down),
            Factor::Spin { site: 0, s2: 1 },
        ];
        let space = Space::new(factors).expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        let identity: Vec<FactorId> = (0..5).map(FactorId::new).collect();
        let moving: Vec<FactorId> = [4, 1, 2, 3, 0].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2d::new(&space, &sector, &identity, &moving),
            "the factor 4 is not a fermion and does not move in y"
        ));
        assert!(refused(
            Translation2d::new(&space, &sector, &moving, &identity),
            "the factor 4 is not a fermion and does not move in x"
        ));
        let twice: Vec<FactorId> = [0, 0, 2, 3, 4].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2d::new(&space, &sector, &twice, &moving),
            "the images of x are not a permutation of the factors"
        ));
        assert!(refused(
            Translation2d::new(&space, &sector, &identity[..4], &moving),
            "4 images for 5 factors in x"
        ));

        let lattice = Lattice::square(2, 2, [true; 2]).expect("lattice");
        let (model, sector) = square(&lattice, 1, 0.0);
        let (x, y) = translations(&lattice);
        let identity: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        assert!(refused(
            Translation2d::new(&model.space, &sector, &identity, &y),
            "the translation x is the identity"
        ));
        assert!(refused(
            Translation2d::new(&model.space, &sector, &x, &identity),
            "the translation y is the identity"
        ));
        // the translation along `x` and the transposition of the up spins
        // of the first two sites, the modes `0` and `2`
        let transposition: Vec<FactorId> = [2, 1, 0, 3, 4, 5, 6, 7].map(FactorId::new).to_vec();
        assert!(refused(
            Translation2d::new(&model.space, &sector, &x, &transposition),
            "do not commute as permutations of the modes"
        ));

        let translation = Translation2d::new(&model.space, &sector, &x, &y).expect("translations");
        for (kx, ky) in [(2, 0), (0, 2), (3, 1)] {
            assert!(
                matches!(
                    translation.projection(kx, ky),
                    Err(Error::InvalidInput(ref message))
                        if message.starts_with("Translation2d::projection:")
                ),
                "({kx}, {ky})"
            );
            assert_eq!(translation.dimension(kx, ky), 0);
            assert!(!translation.holds(0, kx, ky));
        }
    }
}
