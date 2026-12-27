//
// Project : RustED (风荷)
// File    : src/hilbert/occupation.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the enumeration of sectors with fixed fermion occupations
//           per mode group
//

use std::mem::size_of;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Ranking, Space, State};

use crate::budget::DENSE_BUDGET;

/// Enumerate the states of `space` in which every group of `groups`
/// holds its number of fermions, together with their ranking table,
/// `None` when a factor is free: the factors that are no fermions, the
/// bosons and the spins, lie in no group, and every level of theirs
/// belongs to the sector.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode outside the space, a mode
/// that is not a fermion, a fermion in two groups or in none, or a
/// number of fermions beyond the size of its group,
/// `Error::DimensionOverflow` when the number of states does not fit the
/// machine word, and `Error::CapacityExceeded` when the state list would
/// exceed the budget of 2 GiB.
pub(super) fn states_by_occupations(
    space: &Space,
    groups: &[(&[FactorId], usize)],
) -> Result<(Vec<State>, Option<Ranking>), Error> {
    let n = space.n_factors();
    let is_fermion = |id: FactorId| matches!(space.factor(id), Factor::Fermion { .. });
    let overflow = || {
        Error::DimensionOverflow(
            "Sector::from_occupations: the number of states exceeds the machine word".to_owned(),
        )
    };
    let mut covered = vec![false; n];
    // the bit of every mode of a group, and its occupation
    let mut parts: Vec<(Vec<u128>, usize)> = Vec::with_capacity(groups.len());
    // the free factors: the slot of each and the number of its levels
    let mut free: Vec<(usize, usize)> = Vec::new();
    let mut size: u128 = 1;
    for &(modes, k) in groups {
        if k > modes.len() {
            return Err(Error::InvalidInput(format!(
                "Sector::from_occupations: {k} fermions over {} modes",
                modes.len()
            )));
        }
        let mut bits = Vec::with_capacity(modes.len());
        for &id in modes {
            if id.index() >= n {
                return Err(Error::InvalidInput(format!(
                    "Sector::from_occupations: the mode {} is outside the space, which has {n}",
                    id.index()
                )));
            }
            if !is_fermion(id) {
                return Err(Error::InvalidInput(format!(
                    "Sector::from_occupations: the mode {} is not a fermion",
                    id.index()
                )));
            }
            if covered[id.index()] {
                return Err(Error::InvalidInput(format!(
                    "Sector::from_occupations: the mode {} lies in two groups",
                    id.index()
                )));
            }
            covered[id.index()] = true;
            bits.push(1u128 << space.bit_offset(id));
        }
        size = size
            .checked_mul(choose(modes.len(), k))
            .ok_or_else(overflow)?;
        parts.push((bits, k));
    }
    for (id, &is_covered) in covered.iter().enumerate() {
        if is_covered {
            continue;
        }
        if is_fermion(FactorId::new(id)) {
            return Err(Error::InvalidInput(
                "Sector::from_occupations: a fermion of the space lies in no group".to_owned(),
            ));
        }
        // every factor that is no fermion is free
        let slot = space.slot(FactorId::new(id));
        let levels = space.levels(slot);
        free.push((slot, levels));
        size = size.checked_mul(levels as u128).ok_or_else(overflow)?;
    }
    if size > usize::MAX as u128 {
        return Err(overflow());
    }
    let requested = size.saturating_mul(size_of::<State>() as u128);
    if requested > DENSE_BUDGET as u128 {
        return Err(Error::CapacityExceeded {
            requested: usize::try_from(requested).unwrap_or(usize::MAX),
            limit: DENSE_BUDGET,
        });
    }
    // the choices of every group, combined over the groups
    let mut states: Vec<State> = vec![0];
    for (bits, k) in &parts {
        let mut next = Vec::with_capacity(states.len() * choose(bits.len(), *k) as usize);
        for &state in &states {
            for choice in combinations(bits, *k) {
                next.push(state | choice);
            }
        }
        states = next;
    }
    // every level of the free factors
    for &(slot, levels) in &free {
        let offset = space.offset(slot);
        let mut next = Vec::with_capacity(states.len() * levels);
        for &state in &states {
            for level in 0..levels {
                next.push(state | ((level as u128) << offset));
            }
        }
        states = next;
    }
    let ranking = if free.is_empty() {
        Some(Ranking::from_groups(&parts))
    } else {
        None
    };
    Ok((states, ranking))
}

/// The binomial coefficient `n` over `k`, exact for `n` at most 128.
fn choose(n: usize, k: usize) -> u128 {
    (1..=k).fold(1, |acc: u128, i| acc * (n - k + i) as u128 / i as u128)
}

/// The masks of the `k` among the `bits`, one per combination: the
/// positions of the `k` fermions among the `n` modes advance by the
/// rule of the next combination.
fn combinations(bits: &[u128], k: usize) -> Vec<u128> {
    let n = bits.len();
    if k == 0 {
        return vec![0];
    }
    if k == n {
        return vec![bits.iter().sum()];
    }
    let count = choose(n, k);
    let mut out = Vec::with_capacity(count as usize);
    // a number of `n` bits with `k` set, the lowest combination first
    let mut index = (1u128 << k) - 1;
    for position in 0..count {
        let mut mask = 0;
        for (slot, &bit) in bits.iter().enumerate() {
            if (index >> slot) & 1 == 1 {
                mask |= bit;
            }
        }
        out.push(mask);
        // the last combination is not advanced
        if position + 1 < count {
            let lowest = index.isolate_lowest_one();
            let carried = index + lowest;
            index = (((carried ^ index) >> 2) / lowest) | carried;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::combinatorics::binomial;

    use crate::hilbert::{Sector, Spin};

    use crate::testing::spin_up_fermions;

    /// The sector of given occupations is the set of the states carrying
    /// them, ascending, and its size the product of the binomials.
    #[test]
    fn occupations_select_the_states_with_those_occupations() {
        let space = spin_up_fermions(7);
        let ids: Vec<FactorId> = (0..7).map(FactorId::new).collect();
        let groups = [(&ids[..3], 2), (&ids[3..6], 1), (&ids[6..], 1)];
        let sector = Sector::from_occupations(&space, &groups).expect("sector");
        assert_eq!(sector.len(), binomial(3, 2) * binomial(3, 1));
        // the states of the whole space carrying the occupations
        let all = Sector::new(&space, &[]).expect("all");
        let expected: Vec<State> = all
            .states()
            .iter()
            .copied()
            .filter(|&state| {
                groups.iter().all(|(modes, k)| {
                    modes
                        .iter()
                        .filter(|id| (state >> space.bit_offset(**id)) & 1 == 1)
                        .count()
                        == *k
                })
            })
            .collect();
        assert_eq!(sector.states(), expected.as_slice());
    }

    /// A single group at zero and at its full occupation is the vacuum
    /// and the full band.
    #[test]
    fn a_single_group_gives_the_vacuum_and_the_full_band() {
        let space = spin_up_fermions(4);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let vacuum = Sector::from_occupations(&space, &[(&ids[..], 0)]).expect("vacuum");
        assert_eq!(vacuum.states(), &[0]);
        let full = Sector::from_occupations(&space, &[(&ids[..], 4)]).expect("full");
        assert_eq!(full.states(), &[0b1111]);
    }

    /// A fermion in no group or in two, a number beyond its group, a
    /// mode outside the space and a boson in a group are refused.
    #[test]
    fn occupations_must_cover_the_space_once() {
        let space = spin_up_fermions(4);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let refused = |groups: &[(&[FactorId], usize)]| {
            matches!(
                Sector::from_occupations(&space, groups),
                Err(Error::InvalidInput(_))
            )
        };
        assert!(refused(&[(&ids[..2], 1)]));
        assert!(refused(&[(&ids[..2], 1), (&ids[1..], 1)]));
        assert!(refused(&[(&ids[..2], 3), (&ids[2..], 0)]));
        assert!(refused(&[(&[FactorId::new(9)], 1), (&ids[..], 0)]));
        let mixed = Space::new(vec![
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
        .expect("Space::new");
        assert!(matches!(
            Sector::from_occupations(
                &mixed,
                &[(&[FactorId::new(0)], 0), (&[FactorId::new(1)], 0)]
            ),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The size is counted before anything is allocated: a state list
    /// beyond the budget is `CapacityExceeded`. The number of states is a
    /// product of at most `2^63` and always fits the machine word.
    #[test]
    fn occupations_beyond_the_budget_are_refused() {
        let ids: Vec<FactorId> = (0..60).map(FactorId::new).collect();
        let space = spin_up_fermions(60);
        let err =
            Sector::from_occupations(&space, &[(&ids[..], 30)]).expect_err("beyond the budget");
        assert!(
            matches!(err, Error::CapacityExceeded { requested, limit } if requested > limit),
            "{err:?}"
        );
    }

    /// The factors that are no fermions lie in no group and are free:
    /// next to two fermions, a boson of three levels and a spin `1/2`
    /// give every level of theirs to the sector of any occupations of the
    /// fermions, the positions read from the list of the states; a
    /// fermion in no group and a boson in a group are refused.
    #[test]
    fn the_factors_that_are_no_fermions_are_free() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 2,
            },
            Factor::Fermion {
                site: 0,
                orbital: 1,
                spin: Spin::Up,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("Space::new");
        let (a, b) = (FactorId::new(0), FactorId::new(2));
        let free = Sector::from_occupations(&space, &[(&[a], 1), (&[b], 0)]).expect("sector");
        // one state of the fermions, three of the boson and two of the spin
        assert_eq!(free.len(), 6);
        let (boson, spin) = (FactorId::new(1), FactorId::new(3));
        let (fermion, unit_boson, unit_spin) = (
            1u128 << space.bit_offset(a),
            1u128 << space.bit_offset(boson),
            1u128 << space.bit_offset(spin),
        );
        let mut expected: Vec<State> = Vec::new();
        for n in 0..3u128 {
            for projection in 0..2u128 {
                expected.push(fermion | (n * unit_boson) | (projection * unit_spin));
            }
        }
        expected.sort_unstable();
        assert_eq!(free.states(), expected.as_slice());
        for (i, &state) in expected.iter().enumerate() {
            assert_eq!(free.position(state), Some(i));
        }
        // a level beyond those of the spin is no state of the sector
        assert_eq!(free.position(fermion | (2 * unit_spin)), None);
        let refused = |groups: &[(&[FactorId], usize)]| {
            matches!(
                Sector::from_occupations(&space, groups),
                Err(Error::InvalidInput(_))
            )
        };
        // a fermion in no group
        assert!(refused(&[(&[b], 0)]));
        // a boson in a group
        assert!(refused(&[(&[a], 1), (&[b], 0), (&[boson], 0)]));
    }
}
