//
// Project : RustED (风荷)
// File    : src/blocks/orbit.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the orbits of the states of a Fock sector under a translation
//           and the basis of a momentum block they form
//

use std::sync::OnceLock;

use std::f64::consts::TAU;

use std::mem::size_of;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::hilbert::Sector;

/// An orbit of the states of the sector under the translation, its
/// amplitudes being exactly `+1` or `-1`.
#[derive(Clone, PartialEq)]
pub(crate) struct Orbit {
    /// The positions `(position, amplitude)` of the states with
    /// `T^r |s> = amplitude |state>`, `r = 0, ..., p - 1`, the lowest
    /// state first.
    pub(crate) path: Vec<(usize, Complex)>,

    /// The sign of the stabilizer, `T^p |s> = sign |s>`.
    pub(crate) stabilizer: f64,
}

/// The positions of the sector the orbits of the `paths` cover, in their
/// order.
pub(super) fn positions<'a>(paths: impl Iterator<Item = &'a [(usize, Complex)]>) -> Vec<usize> {
    paths
        .flat_map(|path| path.iter().map(|&(position, _)| position))
        .collect()
}

/// The orbits of the states of a sector that the momentum
/// `2 pi momentum / order` holds, in the order of the sector: each one
/// is a column of the projection, `p^(-1/2) sum_r e^{-i k r} T^r |s>`.
/// The lookup tables of the projection over the states of the sector
/// are built the first time an action on the block asks for them and
/// kept from then on; a clone does not copy them.
pub(crate) struct OrbitBasis {
    /// The order of the translation.
    pub(crate) order: usize,

    /// The index of the momentum, `2 pi momentum / order`.
    pub(crate) momentum: usize,

    /// The orbits held, in their order.
    pub(crate) orbits: Vec<Orbit>,

    /// The lookup tables over the states of the sector, built on the
    /// first call of `tables`.
    tables: OnceLock<OrbitTables>,
}

impl OrbitBasis {
    /// The orbits the momentum `2 pi momentum / order` holds on the
    /// `sector`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the order is zero or the
    /// momentum index is not below it, an orbit is empty or its period
    /// does not divide the order, the momentum does not hold an orbit,
    /// a position lies outside the sector, in two orbits or from
    /// `u32::MAX` on, or an amplitude or a stabilizer sign is not
    /// exactly `+1` or `-1`.
    pub(crate) fn new(
        order: usize,
        momentum: usize,
        orbits: Vec<Orbit>,
        sector: &Sector,
    ) -> Result<OrbitBasis, Error> {
        if order == 0 || momentum >= order {
            return Err(Error::InvalidInput(format!(
                "OrbitBasis::new: the momentum {momentum} is not below the order {order}"
            )));
        }
        let dim = sector.len();
        // the positions met so far: a position lies in one orbit
        let mut seen = vec![false; dim];
        for (a, orbit) in orbits.iter().enumerate() {
            let period = orbit.path.len();
            if period == 0 || !order.is_multiple_of(period) {
                return Err(Error::InvalidInput(format!(
                    "OrbitBasis::new: the orbit {a} has the period {period}, which does not divide the order {order}"
                )));
            }
            if orbit.stabilizer != 1.0 && orbit.stabilizer != -1.0 {
                return Err(Error::InvalidInput(format!(
                    "OrbitBasis::new: the stabilizer sign {} of the orbit {a} is not +1 or -1",
                    orbit.stabilizer
                )));
            }
            if !Self::holds(orbit, order, momentum) {
                return Err(Error::InvalidInput(format!(
                    "OrbitBasis::new: the momentum {momentum} does not hold the orbit {a} of the period {period} and the stabilizer sign {}",
                    orbit.stabilizer
                )));
            }
            for &(position, amplitude) in &orbit.path {
                if position >= dim || position >= u32::MAX as usize {
                    return Err(Error::InvalidInput(format!(
                        "OrbitBasis::new: the orbit {a} names the position {position}, outside the sector or from u32::MAX on"
                    )));
                }
                if seen[position] {
                    return Err(Error::InvalidInput(format!(
                        "OrbitBasis::new: the position {position} lies in two orbits"
                    )));
                }
                seen[position] = true;
                if amplitude.im != 0.0 || (amplitude.re != 1.0 && amplitude.re != -1.0) {
                    return Err(Error::InvalidInput(format!(
                        "OrbitBasis::new: the amplitude {amplitude} of the position {position} is not +1 or -1"
                    )));
                }
            }
        }
        Ok(OrbitBasis {
            order,
            momentum,
            orbits,
            tables: OnceLock::new(),
        })
    }

    /// The lookup tables over the `dim` states of the sector, built on
    /// the first call and kept from then on.
    pub(crate) fn tables(&self, dim: usize) -> &OrbitTables {
        self.tables.get_or_init(|| {
            let mut members = Vec::with_capacity(self.orbits.len());
            let mut orbit_of = vec![u32::MAX; dim];
            let mut rotation = vec![u32::MAX; dim];
            let mut sign = vec![0i8; dim];
            for (a, orbit) in self.orbits.iter().enumerate() {
                // the constructor checked every position against the
                // sector and against `u32::MAX`, and the orbits are
                // fewer than the states
                let mut path = Vec::with_capacity(orbit.path.len());
                for (r, &(position, amplitude)) in orbit.path.iter().enumerate() {
                    path.push(position as u32);
                    orbit_of[position] = a as u32;
                    rotation[position] = r as u32;
                    sign[position] = if amplitude.re < 0.0 { -1 } else { 1 };
                }
                members.push(path);
            }
            OrbitTables {
                members,
                orbit_of,
                rotation,
                sign,
            }
        })
    }

    /// `e^{-i k r}`, the phase of the `r`-th step of an orbit at the
    /// momentum `k = 2 pi momentum / order` of the block.
    pub(crate) fn phase(&self, r: usize) -> Complex {
        let k = TAU * self.momentum as f64 / self.order as f64;
        let angle = k * r as f64;
        Complex::new(angle.cos(), -angle.sin())
    }

    /// The positions of the sector the orbits cover.
    pub(crate) fn positions(&self) -> Vec<usize> {
        positions(self.orbits.iter().map(|orbit| orbit.path.as_slice()))
    }

    /// The dense transform of the projection on a sector of `rows`
    /// states.
    pub(crate) fn transform(&self, rows: usize) -> DenseMat {
        let mut transform = DenseMat::zeros_shape(rows, self.orbits.len());
        for (column, orbit) in self.orbits.iter().enumerate() {
            let norm = 1.0 / (orbit.path.len() as f64).sqrt();
            for (r, &(position, amplitude)) in orbit.path.iter().enumerate() {
                transform.set(position, column, amplitude.scale(norm) * self.phase(r));
            }
        }
        transform
    }

    /// Whether the orbit lies in the sector of the momentum
    /// `2 pi momentum / order`: `e^{-i k p}` is its stabilizer sign,
    /// `2 momentum p` being `0` modulo `2 order` for the sign `+1` and
    /// `order` for the sign `-1`.
    pub(crate) fn holds(orbit: &Orbit, order: usize, momentum: usize) -> bool {
        let rest = (2 * momentum as u128 * orbit.path.len() as u128) % (2 * order as u128);
        if orbit.stabilizer < 0.0 {
            rest == order as u128
        } else {
            rest == 0
        }
    }
}

impl Clone for OrbitBasis {
    /// The orbits are copied, the lookup tables are not: a clone builds
    /// them again when asked for.
    fn clone(&self) -> OrbitBasis {
        OrbitBasis {
            order: self.order,
            momentum: self.momentum,
            orbits: self.orbits.clone(),
            tables: OnceLock::new(),
        }
    }
}

impl PartialEq for OrbitBasis {
    /// Two bases are equal when their orders, their momenta and their
    /// orbits are.
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order && self.momentum == other.momentum && self.orbits == other.orbits
    }
}

/// The lookup tables of the orbits a momentum holds over the states of
/// the sector, nine to thirteen bytes per state.
pub(crate) struct OrbitTables {
    /// `members[a]`: the positions of the members of the orbit `a` in
    /// the sector, by rotation number `r = 0, ..., p_a - 1`, the order
    /// of `orbits[a].path`.
    pub(crate) members: Vec<Vec<u32>>,

    /// For every state of the sector, the orbit it belongs to,
    /// `u32::MAX` outside the orbits held.
    pub(crate) orbit_of: Vec<u32>,

    /// The rotation number of every state in its orbit, `u32::MAX`
    /// outside the orbits held.
    pub(crate) rotation: Vec<u32>,

    /// The sign of the amplitude of every state in the path of its
    /// orbit, `+1` or `-1`, zero outside the orbits held.
    pub(crate) sign: Vec<i8>,
}

impl OrbitTables {
    /// Memory of the tables, in bytes, by the capacity of their
    /// allocations.
    pub(crate) fn bytes(&self) -> usize {
        self.members
            .iter()
            .map(|path| path.capacity() * size_of::<u32>() + size_of::<Vec<u32>>())
            .sum::<usize>()
            + (self.orbit_of.capacity() + self.rotation.capacity()) * size_of::<u32>()
            + self.sign.capacity() * size_of::<i8>()
    }
}
