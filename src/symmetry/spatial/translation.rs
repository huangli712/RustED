//
// Project : RustED (风荷)
// File    : src/symmetry/spatial/translation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the translation of the fermionic modes of a Fock sector
//           and the projections onto its momenta
//

use std::sync::OnceLock;

use std::f64::consts::TAU;

use std::mem::size_of;

use serde::{Deserialize, Serialize};

use crate::basis::{Factor, FactorId, Kind, Projection, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

/// An orbit of the states of the sector under the translation, its
/// amplitudes being exactly `+1` or `-1`.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Orbit {
    /// The positions `(position, amplitude)` of the states with
    /// `T^r |s> = amplitude |state>`, `r = 0, ..., p - 1`, the lowest
    /// state first.
    pub(crate) path: Vec<(usize, Complex)>,

    /// The sign of the stabilizer, `T^p |s> = sign |s>`.
    pub(crate) stabilizer: f64,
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

    /// The positions of the sector the orbits cover.
    pub(crate) fn positions(&self) -> Vec<usize> {
        self.orbits
            .iter()
            .flat_map(|orbit| orbit.path.iter().map(|&(position, _)| position))
            .collect()
    }

    /// The dense transform of the projection on a sector of `rows`
    /// states.
    pub(crate) fn transform(&self, rows: usize) -> Matrix {
        let k = TAU * self.momentum as f64 / self.order as f64;
        let mut transform = Matrix::zeros_shape(rows, self.orbits.len());
        for (column, orbit) in self.orbits.iter().enumerate() {
            let norm = 1.0 / (orbit.path.len() as f64).sqrt();
            for (r, &(position, amplitude)) in orbit.path.iter().enumerate() {
                let angle = k * r as f64;
                transform.set(
                    position,
                    column,
                    amplitude.scale(norm) * Complex::new(angle.cos(), -angle.sin()),
                );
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

/// The translation of the fermionic modes on a Fock sector, a
/// permutation of the modes that generates a cyclic group, and the
/// projections of the sector onto its momenta.
pub struct Translation {
    /// The sector.
    sector: Sector,

    /// The order of the translation: the number of translations that
    /// give back the identity.
    order: usize,

    /// The orbits of the states of the sector, each by its lowest state.
    orbits: Vec<Orbit>,

    /// For every state of the sector, the position and the amplitude
    /// of its image, `T |s> = amplitude |image>`.
    shifted: Vec<(usize, Complex)>,

    /// The image of every mode as a slot.
    target: Vec<usize>,
}

impl Translation {
    /// The translation of the `sector` of the `space` that maps the
    /// factor `k` onto the factor `image[k]`: a permutation of the
    /// fermionic modes, the other factors staying. The order of the
    /// translation is the order of the permutation. The sector must be
    /// closed under it.
    ///
    /// The states of an orbit of the period `p` with the stabilizer
    /// sign `T^p |s> = sign |s>` lie in the sector of the momentum `k`
    /// exactly when `e^{-i k p} = sign`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `image` is not a permutation
    /// of the factors that moves fermions only, and when the
    /// translation maps a state of the sector outside of it.
    pub fn new(space: &Space, sector: &Sector, image: &[FactorId]) -> Result<Translation, Error> {
        let count = space.n_factors();
        if image.len() != count {
            return Err(Error::InvalidInput(format!(
                "Translation::new: {} images for {count} factors",
                image.len()
            )));
        }
        // the image of every mode as a slot; only the fermions move
        let mut target = vec![0; count];
        let mut seen = vec![false; count];
        for (k, &id) in image.iter().enumerate() {
            if id.index() != k && !matches!(space.factor(FactorId::new(k)), Factor::Fermion { .. })
            {
                return Err(Error::InvalidInput(format!(
                    "Translation::new: the factor {k} is not a fermion and does not move"
                )));
            }
            target[k] = id.index();
            seen[id.index()] = true;
        }
        if seen.iter().any(|&s| !s) {
            return Err(Error::InvalidInput(
                "Translation::new: the images are not a permutation of the factors".to_owned(),
            ));
        }
        // the order of the permutation: the least common multiple of
        // the lengths of its cycles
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
        // the image of every state
        let states = sector.states();
        let mut shifted = Vec::with_capacity(states.len());
        for &state in states {
            let (next, sign) = shift(space, &target, state);
            let position = sector.position(next).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Translation::new: the image of the state {state} lies outside the sector"
                ))
            })?;
            shifted.push((position, sign));
        }
        // the orbits, each from its lowest state
        let mut orbit = vec![usize::MAX; states.len()];
        let mut orbits = Vec::new();
        for first in 0..states.len() {
            if orbit[first] != usize::MAX {
                continue;
            }
            let mut path = Vec::new();
            let mut amplitude = Complex::ONE;
            let mut at = first;
            loop {
                path.push((at, amplitude));
                orbit[at] = orbits.len();
                let (next, sign) = shifted[at];
                amplitude *= sign;
                at = next;
                if at == first {
                    break;
                }
            }
            orbits.push(Orbit {
                path,
                stabilizer: amplitude.re,
            });
        }
        Ok(Translation {
            sector: sector.clone(),
            order,
            orbits,
            shifted,
            target,
        })
    }

    /// The sector.
    pub fn sector(&self) -> &Sector {
        &self.sector
    }

    /// The image of the state at the `position` of the sector,
    /// `T |s> = amplitude |image>`: the position of the image and the
    /// amplitude.
    pub fn image(&self, position: usize) -> (usize, Complex) {
        self.shifted[position]
    }

    /// The image of every mode as a slot.
    pub(super) fn target(&self) -> &[usize] {
        &self.target
    }

    /// The order of the translation.
    pub fn order(&self) -> usize {
        self.order
    }

    /// The number of orbits of the states of the sector.
    pub fn orbits(&self) -> usize {
        self.orbits.len()
    }

    /// The lowest state of the orbit `a`.
    pub fn representative(&self, a: usize) -> State {
        self.sector.state(self.orbits[a].path[0].0)
    }

    /// The period of the orbit `a`.
    pub fn period(&self, a: usize) -> usize {
        self.orbits[a].path.len()
    }

    /// The sign of the stabilizer of the orbit `a`, `T^p |s> = sign |s>`.
    pub fn stabilizer(&self, a: usize) -> f64 {
        self.orbits[a].stabilizer
    }

    /// The dimension of the sector of the momentum `2 pi m / order`.
    pub fn dimension(&self, momentum: usize) -> usize {
        if momentum >= self.order {
            return 0;
        }
        self.orbits
            .iter()
            .filter(|orbit| OrbitBasis::holds(orbit, self.order, momentum))
            .count()
    }

    /// The projection of the sector onto the momentum
    /// `k = 2 pi momentum / order`: the columns are the orthonormal
    /// states `|k, a> = p^(-1/2) sum_r e^{-i k r} T^r |s_a>` of the
    /// orbits `s_a` of the period `p` whose stabilizer sign is
    /// `e^{-i k p}`. The projection holds these orbits, its dense
    /// matrix being generated the first time it is asked for.
    ///
    /// At ten million states build the one block needed,
    /// `projection(momentum)`, not every block through `build_blocks`: a
    /// block holds a copy of its sector, and the 14 momentum blocks of
    /// `L = 14` take about 8 GiB together. `project` generates the dense
    /// matrix, for a block whose transform fits `DENSE_BUDGET`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the momentum index is not
    /// below the order of the translation, and the errors of
    /// `OrbitBasis::new`.
    pub fn projection(&self, momentum: usize) -> Result<Projection, Error> {
        if momentum >= self.order {
            return Err(Error::InvalidInput(format!(
                "Translation::projection: the momentum index {momentum} is not below the order {}",
                self.order
            )));
        }
        let orbits: Vec<Orbit> = self
            .orbits
            .iter()
            .filter(|orbit| OrbitBasis::holds(orbit, self.order, momentum))
            .cloned()
            .collect();
        let basis = OrbitBasis::new(self.order, momentum, orbits, &self.sector)?;
        Ok(Projection::structured(
            self.sector.clone(),
            Kind::Orbits(Box::new(basis)),
        ))
    }

    /// The projection of the sector onto the momentum
    /// `k = 2 pi momentum / order` as a dense projection: `projection`
    /// holding its matrix.
    ///
    /// # Errors
    /// Returns the errors of `Translation::projection`, and
    /// `Error::CapacityExceeded` when the dense transform exceeds the
    /// budget of 2 GiB.
    pub fn project(&self, momentum: usize) -> Result<Projection, Error> {
        self.projection(momentum)?.into_dense()
    }
}

/// The least common multiple of `a` and `b`.
pub(super) fn lcm(a: usize, b: usize) -> usize {
    a / gcd(a, b) * b
}

/// The greatest common divisor of `a` and `b`.
pub(super) fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The image of the `state` under the permutation `target` of the
/// fermionic modes, given as the slot of the image of every slot: the
/// image state and the sign of the permutation of the occupied modes,
/// which is the sign of the reordering of their images.
pub(super) fn shift(space: &Space, target: &[usize], state: State) -> (State, Complex) {
    let mut image: State = 0;
    let mut occupied: Vec<usize> = Vec::new();
    for (k, &slot) in target.iter().enumerate() {
        let id = FactorId::new(k);
        let offset = space.bit_offset(id);
        let value = (state >> offset) & ((1 << space.bit_width(id)) - 1);
        if matches!(space.factor(id), Factor::Fermion { .. }) {
            if value == 1 {
                occupied.push(slot);
            }
        } else {
            image |= value << offset;
        }
    }
    // the sign of the permutation that sorts the images of the
    // occupied modes, in the order of the modes
    let mut sign = 1.0;
    for (index, &mode) in occupied.iter().enumerate() {
        let inversions = occupied[..index]
            .iter()
            .filter(|&&seen| seen > mode)
            .count();
        if !inversions.is_multiple_of(2) {
            sign = -sign;
        }
        image |= 1 << space.bit_offset(FactorId::new(mode));
    }
    (image, Complex::from(sign))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use crate::basis::{BlockBasis, Charge, Spin};
    use crate::models::Model;
    use crate::spectrum::{DiagOpts, Diagonalized};

    use crate::linalg::eigh;
    use crate::models::hubbard_cluster;
    use crate::spectrum::diagonalize;

    /// A ring of `sites` Hubbard sites with the nearest-neighbour
    /// hopping `t`, the interaction `u` and the chemical potential `mu`.
    fn ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
        let eps = vec![0.0; sites];
        let interactions = vec![u; sites];
        let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
        hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
    }

    /// The translation by one site of the modes of a Hubbard `model`
    /// of `sites` sites: `(i, sigma)` goes to `(i + 1, sigma)`.
    fn by_one_site(model: &Model, sites: usize) -> Vec<FactorId> {
        (0..model.space.n_factors())
            .map(|k| {
                model.mode_of(
                    (k / 2 + 1) % sites,
                    0,
                    if k % 2 == 0 { Spin::Up } else { Spin::Down },
                )
            })
            .collect()
    }

    /// The sorted eigenvalues of the Hamiltonian of the `model` on the `blocks`.
    fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut values: Vec<f64> = diagonalized
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        values.sort_by(f64::total_cmp);
        values
    }

    /// Whether the columns of the projection are orthonormal.
    fn unitary(projection: &Projection, tolerance: f64) {
        let product = projection
            .transform()
            .adjoint()
            .matmul(projection.transform());
        for row in 0..product.nrows() {
            for col in 0..product.ncols() {
                let expected = f64::from(row == col);
                assert!((product.get(row, col) - Complex::from(expected)).abs() < tolerance);
            }
        }
    }

    /// Whether two sorted lists of eigenvalues agree value by value.
    fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < tolerance)
    }

    /// A single particle of the 4-site ring: the two orbits (spin up
    /// and spin down) give the Bloch states
    /// `|k> = (1/2) sum_j e^{-i k j} |j>` in every momentum sector.
    #[test]
    fn single_particles_are_bloch_states() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let sector = Sector::new(&model.space, &[Charge::NFermion(1)]).expect("sector");
        let translation =
            Translation::new(&model.space, &sector, &by_one_site(&model, 4)).expect("translation");
        assert_eq!(translation.order(), 4);
        assert_eq!(translation.orbits(), 2);
        for momentum in 0..4 {
            assert_eq!(translation.dimension(momentum), 2);
        }
        // `k = pi/2`: the spin-up particles at the sites 0, 1, 2, 3
        let projection = translation.project(1).expect("projection");
        let at = |state: State| projection.from().position(state).expect("row");
        for (state, expected) in [
            (0b0001, Complex::new(0.5, 0.0)),
            (0b0100, Complex::new(0.0, -0.5)),
            (0b01_0000, Complex::new(-0.5, 0.0)),
            (0b0100_0000, Complex::new(0.0, 0.5)),
        ] {
            let value = projection.transform().get(at(state), 0);
            assert!(
                (value - expected).abs() < 1e-15,
                "{value:?} vs {expected:?}"
            );
        }
        unitary(&projection, 1e-14);
    }

    /// The orbits by their period and stabilizer sign: the two
    /// spin-up particles `|up_0 up_2>` come back with a minus after two
    /// translations and lie at `k = pi/2` and `3 pi/2` only, the
    /// alternating state `|up down up down>` comes back with a plus
    /// and lies at `k = 0` and `pi` only.
    #[test]
    fn orbits_by_period_and_stabilizer_sign() {
        let model = ring(4, 1.0, 4.0, 2.0);
        // two spin-up particles: six states in two orbits
        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(0)]).expect("sector");
        assert_eq!(sector.len(), 6);
        let translation =
            Translation::new(&model.space, &sector, &by_one_site(&model, 4)).expect("translation");
        assert_eq!(translation.orbits(), 2);
        let orbit = (0..translation.orbits())
            .position(|a| translation.representative(a) == 0b01_0001)
            .expect("the orbit of |up_0 up_2>");
        assert_eq!(translation.period(orbit), 2);
        assert_eq!(translation.stabilizer(orbit), -1.0);
        // the orbit of period four lies in every momentum sector, the
        // one of period two with the sign -1 in the odd ones
        assert_eq!(
            (0..4)
                .map(|momentum| translation.dimension(momentum))
                .collect::<Vec<_>>(),
            vec![1, 2, 1, 2]
        );
        for momentum in 0..4 {
            let projection = translation.project(momentum).expect("projection");
            let row = projection.from().position(0b01_0001).expect("row");
            let weight: f64 = (0..projection.len())
                .map(|col| projection.transform().get(row, col).abs_sqr())
                .sum();
            let expected = if momentum.is_multiple_of(2) { 0.0 } else { 0.5 };
            assert!((weight - expected).abs() < 1e-15, "momentum {momentum}");
        }
        // `k = pi/2`: `|up_0 up_2>` with `1/sqrt 2`, its image
        // `|up_1 up_3>` with `-i/sqrt 2`
        let projection = translation.project(1).expect("projection");
        let at = |state: State| projection.from().position(state).expect("row");
        let value = projection.transform().get(at(0b01_0001), 1);
        assert!((value - Complex::from(FRAC_1_SQRT_2)).abs() < 1e-15);
        let value = projection.transform().get(at(0b0100_0100), 1);
        assert!((value - Complex::new(0.0, -FRAC_1_SQRT_2)).abs() < 1e-15);
        unitary(&projection, 1e-14);
        // the alternating state `|down_0 up_1 down_2 up_3>`
        let sector =
            Sector::new(&model.space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        let translation =
            Translation::new(&model.space, &sector, &by_one_site(&model, 4)).expect("translation");
        let orbit = (0..translation.orbits())
            .position(|a| translation.representative(a) == 0b0110_0110)
            .expect("the orbit of the alternating state");
        assert_eq!(translation.period(orbit), 2);
        assert_eq!(translation.stabilizer(orbit), 1.0);
        for momentum in 0..4 {
            let projection = translation.project(momentum).expect("projection");
            let row = projection.from().position(0b0110_0110).expect("row");
            let weight: f64 = (0..projection.len())
                .map(|col| projection.transform().get(row, col).abs_sqr())
                .sum();
            let expected = if momentum.is_multiple_of(2) { 0.5 } else { 0.0 };
            assert!((weight - expected).abs() < 1e-15, "momentum {momentum}");
        }
    }

    /// The half-filled 6-site ring: the union of the spectra of the
    /// momentum blocks is the spectrum of the unreduced block of 400
    /// states, and the spectra at `k` and `-k` coincide.
    #[test]
    fn momentum_blocks_of_the_half_filled_six_site_ring() {
        let model = ring(6, 1.0, 4.0, 2.0);
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        assert_eq!(sector.len(), 400);
        let translation =
            Translation::new(&model.space, &sector, &by_one_site(&model, 6)).expect("translation");
        assert_eq!(translation.order(), 6);
        let blocks: Vec<BlockBasis> = (0..6)
            .map(|momentum| {
                BlockBasis::Projected(translation.project(momentum).expect("projection"))
            })
            .collect();
        let dimensions: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
        assert_eq!(dimensions.iter().sum::<usize>(), 400);
        for block in &blocks {
            let BlockBasis::Projected(projection) = block else {
                unreachable!("the blocks are projected");
            };
            unitary(projection, 1e-13);
        }
        let whole = spectrum(&model, &[BlockBasis::Fock(sector.clone())]);
        let union = spectrum(&model, &blocks);
        assert!(agree(&whole, &union, 1e-12));
        // `k` and `-k` are degenerate
        for momentum in 1..3 {
            let plus = spectrum(&model, &[blocks[momentum].clone()]);
            let minus = spectrum(&model, &[blocks[6 - momentum].clone()]);
            assert!(agree(&plus, &minus, 1e-12), "momentum {momentum}");
        }
    }

    /// The benchmark of the plan: the half-filled 8-site ring, a block
    /// of 4900 states. The momentum blocks are orthonormal, the union
    /// of their spectra has the trace and the Frobenius norm of `H` of
    /// the block, and the spectra at `k` and `-k` coincide. Heavy: the
    /// eight dense blocks of up to 700 states.
    #[test]
    #[ignore = "heavy: a block of 4900 states and eight dense momentum blocks"]
    fn momentum_blocks_of_the_half_filled_eight_site_ring() {
        let model = ring(8, 1.0, 4.0, 2.0);
        let sector =
            Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
        assert_eq!(sector.len(), 4900);
        let translation =
            Translation::new(&model.space, &sector, &by_one_site(&model, 8)).expect("translation");
        assert_eq!(translation.order(), 8);
        let blocks: Vec<BlockBasis> = (0..8)
            .map(|momentum| {
                BlockBasis::Projected(translation.project(momentum).expect("projection"))
            })
            .collect();
        let dimensions: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
        assert_eq!(dimensions.iter().sum::<usize>(), 4900);
        // the trace and the squared Frobenius norm of `H` on the block,
        // the latter being the trace of `H^2`
        let table = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("transition table");
        let trace: f64 = table
            .entries()
            .iter()
            .filter(|entry| entry.row == entry.col)
            .map(|entry| entry.value.re)
            .sum();
        let frobenius: f64 = table
            .entries()
            .iter()
            .map(|entry| entry.value.abs_sqr())
            .sum();
        let (mut block_trace, mut block_frobenius) = (0.0, 0.0);
        let mut spectra: Vec<Vec<f64>> = Vec::new();
        for block in &blocks {
            let BlockBasis::Projected(projection) = block else {
                unreachable!("the blocks are projected");
            };
            unitary(projection, 1e-12);
            let hamiltonian = model
                .hamiltonian
                .assemble_projected(&model.space, block, block, 0.0)
                .expect("block");
            for row in 0..hamiltonian.nrows() {
                for col in 0..hamiltonian.ncols() {
                    let value = hamiltonian.get(row, col);
                    block_frobenius += value.abs_sqr();
                    if row == col {
                        block_trace += value.re;
                    }
                }
            }
            spectra.push(eigh(&hamiltonian).expect("eigenvalues").0);
        }
        assert!((block_trace - trace).abs() < 1e-9 * trace.abs().max(1.0));
        assert!((block_frobenius - frobenius).abs() < 1e-9 * frobenius);
        // `k` and `-k` are degenerate
        for momentum in 1..4 {
            assert!(
                agree(&spectra[momentum], &spectra[8 - momentum], 1e-12),
                "momentum {momentum}"
            );
        }
    }

    /// A list of images of the wrong length, images that are not a
    /// permutation, a factor that is not a fermion and moves, a sector
    /// that is not closed under the translation, and a momentum index
    /// beyond the order are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let sector = Sector::new(&model.space, &[Charge::NUp(1)]).expect("sector");
        let image = by_one_site(&model, 4);
        let rejected = |image: &[FactorId]| {
            assert!(matches!(
                Translation::new(&model.space, &sector, image),
                Err(Error::InvalidInput(_))
            ));
        };
        rejected(&image[..7]);
        let mut twins = image.clone();
        twins[1] = FactorId::new(0);
        rejected(&twins);
        // a boson does not move
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 1,
            },
        ])
        .expect("space");
        let sector = Sector::new(&space, &[]).expect("sector");
        assert!(matches!(
            Translation::new(&space, &sector, &[FactorId::new(0), FactorId::new(0)]),
            Err(Error::InvalidInput(_))
        ));
        // the sector of the particles on the sites 0 and 1 is not closed
        let sector = Sector::from_sorted(vec![0b0001, 0b0100]);
        assert!(matches!(
            Translation::new(&model.space, &sector, &image),
            Err(Error::InvalidInput(_))
        ));
        // the momentum index equals the order
        let sector = Sector::new(&model.space, &[Charge::NUp(1)]).expect("sector");
        let translation = Translation::new(&model.space, &sector, &image).expect("translation");
        assert_eq!(translation.dimension(4), 0);
        assert!(matches!(
            translation.project(4),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The dense matrix of the momentum block built from the images of
    /// the states alone: the orbits walked from their lowest position,
    /// the amplitude the product of the images, the phase `e^{-i k r}`
    /// over the square root of the period.
    fn expected(translation: &Translation, momentum: usize) -> Matrix {
        let sector = translation.sector();
        let dim = sector.len();
        let order = translation.order();
        let k = TAU * momentum as f64 / order as f64;
        let mut seen = vec![false; dim];
        let mut columns: Vec<Vec<(usize, Complex)>> = Vec::new();
        for first in 0..dim {
            if seen[first] {
                continue;
            }
            let mut path = Vec::new();
            let mut amplitude = Complex::ONE;
            let mut at = first;
            while !seen[at] {
                seen[at] = true;
                path.push((at, amplitude));
                let (next, sign) = translation.image(at);
                amplitude *= sign;
                at = next;
            }
            assert_eq!(at, first, "the orbit closes");
            let period = path.len();
            let rest = (2 * momentum * period) % (2 * order);
            let held = if amplitude.re < 0.0 {
                rest == order
            } else {
                rest == 0
            };
            if !held {
                continue;
            }
            let norm = 1.0 / (period as f64).sqrt();
            columns.push(
                path.iter()
                    .enumerate()
                    .map(|(r, &(position, amplitude))| {
                        let angle = k * r as f64;
                        (
                            position,
                            amplitude.scale(norm) * Complex::new(angle.cos(), -angle.sin()),
                        )
                    })
                    .collect(),
            );
        }
        let mut matrix = Matrix::zeros_shape(dim, columns.len());
        for (c, column) in columns.iter().enumerate() {
            for &(position, value) in column {
                matrix.set(position, c, value);
            }
        }
        matrix
    }

    /// Every momentum block of the `sector` under the translation
    /// `image` of the `space`.
    fn check_momenta(space: &Space, sector: &Sector, image: &[FactorId]) {
        let translation = Translation::new(space, sector, image).expect("translation");
        for momentum in 0..translation.order() {
            let projection = translation.projection(momentum).expect("projection");
            assert!(matches!(projection.kind, Kind::Orbits(_)));
            assert!(projection.dense.get().is_none());
            assert_eq!(projection.len(), translation.dimension(momentum));
            let transform = projection.transform();
            assert!(std::ptr::eq(transform, projection.transform()));
            assert!(std::ptr::eq(
                transform,
                projection.materialize().expect("materialize")
            ));
            let cloned = projection.clone();
            assert!(!std::ptr::eq(transform, cloned.transform()));
            assert_eq!(*transform, *cloned.transform());
            let dense_form = expected(&translation, momentum);
            assert_eq!(*transform, dense_form);
            unitary(&projection, 1e-13);
            // the states held are those of the orbits of the momentum
            let mut states: Vec<State> = sector
                .states()
                .iter()
                .enumerate()
                .filter(|(p, _)| {
                    (0..dense_form.ncols()).any(|c| dense_form.get(*p, c) != Complex::ZERO)
                })
                .map(|(_, &state)| state)
                .collect();
            states.sort_unstable();
            assert_eq!(projection.held_states(), states);
            let dense = translation.project(momentum).expect("project");
            assert!(matches!(dense.kind, Kind::Dense(_)));
            assert_eq!(*dense.transform(), *transform);
            assert_eq!(dense.held_states(), states);
            assert_eq!(
                dense,
                Projection::new(sector.clone(), dense_form.clone()).expect("dense")
            );
        }
        assert!(matches!(
            translation.projection(translation.order()),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Every momentum of the Hubbard rings of 4 and 6 sites and of the
    /// spinless fermion rings of 4 and 5 sites, the odd particle numbers
    /// giving the antiperiodic momenta: the structured projection has
    /// the dimension of the momentum block and no dense form yet; the
    /// transform it generates once and keeps is the matrix built from
    /// the images of the states, bit for bit, and orthonormal; the
    /// states it holds are those of its orbits; `project` gives the
    /// dense projection of the same transform.
    #[test]
    fn the_structured_projections_are_the_dense_ones() {
        let hubbard = [
            (4usize, ring(4, 1.0, 4.0, 2.0)),
            (6, ring(6, 1.0, 4.0, 2.0)),
        ];
        for (sites, model) in &hubbard {
            let image = by_one_site(model, *sites);
            for n in 0..=2 * sites {
                let sector = Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector");
                check_momenta(&model.space, &sector, &image);
            }
        }
        for sites in [4usize, 5] {
            let space = Space::new(
                (0..sites)
                    .map(|site| Factor::Fermion {
                        site,
                        orbital: 0,
                        spin: Spin::Up,
                    })
                    .collect(),
            )
            .expect("Space::new");
            let image: Vec<FactorId> = (0..sites).map(|k| FactorId::new((k + 1) % sites)).collect();
            for n in 0..=sites {
                let sector = Sector::new(&space, &[Charge::NFermion(n)]).expect("sector");
                check_momenta(&space, &sector, &image);
            }
        }
    }
}
