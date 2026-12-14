//
// Project : RustED (风荷)
// File    : src/basis/occupations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the enumeration of sectors with fixed fermion occupations
//           per mode group
//

use std::mem::size_of;

use crate::basis::{Factor, FactorId, Ranking, Space, State};
use crate::error::Error;

use crate::budget::DENSE_BUDGET;

/// Enumerate the states of `space` in which every group of `groups`
/// holds its number of fermions, together with their ranking table.
///
/// # Errors
/// Returns `Error::InvalidInput` for a space holding a boson or a
/// spin, a mode outside the space, a mode in two groups or in none,
/// or a number of fermions beyond the size of its group,
/// `Error::DimensionOverflow` when the number of states does not fit
/// the machine word, and `Error::CapacityExceeded` when the state
/// list would exceed the budget of 2 GiB.
pub(super) fn states_by_occupations(
    space: &Space,
    groups: &[(&[FactorId], usize)],
) -> Result<(Vec<State>, Ranking), Error> {
    let n = space.n_factors();
    if (0..n).any(|slot| !matches!(space.factor(FactorId::new(slot)), Factor::Fermion { .. })) {
        return Err(Error::InvalidInput(
            "Sector::from_occupations: every factor of the space must be a fermion".to_owned(),
        ));
    }
    let mut covered = vec![false; n];
    // the bit of every mode of a group, and its occupation
    let mut parts: Vec<(Vec<u128>, usize)> = Vec::with_capacity(groups.len());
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
            if covered[id.index()] {
                return Err(Error::InvalidInput(format!(
                    "Sector::from_occupations: the mode {} lies in two groups",
                    id.index()
                )));
            }
            covered[id.index()] = true;
            bits.push(1u128 << space.bit_offset(id));
        }
        size = size.checked_mul(choose(modes.len(), k)).ok_or_else(|| {
            Error::DimensionOverflow(
                "Sector::from_occupations: the number of states exceeds the machine word"
                    .to_owned(),
            )
        })?;
        parts.push((bits, k));
    }
    if covered.iter().any(|&c| !c) {
        return Err(Error::InvalidInput(
            "Sector::from_occupations: a mode of the space lies in no group".to_owned(),
        ));
    }
    if size > usize::MAX as u128 {
        return Err(Error::DimensionOverflow(
            "Sector::from_occupations: the number of states exceeds the machine word".to_owned(),
        ));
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
    Ok((states, Ranking::from_groups(&parts)))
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

    use crate::basis::{Sector, Spin};

    /// The binomial coefficient.
    fn binomial(n: usize, k: usize) -> usize {
        (1..=k).fold(1, |acc, i| acc * (n - k + i) / i)
    }

    /// Space of `modes` spin-up fermions.
    fn fermions(modes: usize) -> Space {
        let factors: Vec<Factor> = (0..modes)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect();
        Space::new(factors).expect("Space::new")
    }

    /// The sector of given occupations is the set of the states carrying
    /// them, ascending, and its size the product of the binomials.
    #[test]
    fn occupations_select_the_states_with_those_occupations() {
        let space = fermions(7);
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
        let space = fermions(4);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let vacuum = Sector::from_occupations(&space, &[(&ids[..], 0)]).expect("vacuum");
        assert_eq!(vacuum.states(), &[0]);
        let full = Sector::from_occupations(&space, &[(&ids[..], 4)]).expect("full");
        assert_eq!(full.states(), &[0b1111]);
    }

    /// A mode in no group or in two, a number beyond its group, a mode
    /// outside the space and a space holding a boson are refused.
    #[test]
    fn occupations_must_cover_the_space_once() {
        let space = fermions(4);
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
        let space = fermions(60);
        let err =
            Sector::from_occupations(&space, &[(&ids[..], 30)]).expect_err("beyond the budget");
        assert!(
            matches!(err, Error::CapacityExceeded { requested, limit } if requested > limit),
            "{err:?}"
        );
    }
}
