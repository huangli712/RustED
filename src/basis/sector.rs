//
// Project : RustED (风荷)
// File    : src/basis/sector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the occupation-number sectors of fixed charges
//

use std::collections::BTreeMap;

use std::mem::size_of;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::basis::{Factor, FactorId, Space, Spin, State};
use crate::error::Error;

use crate::capacity::DENSE_BUDGET;

/// Charges accumulated over the slots visited so far: `(n_up, n_down,
/// 2 S^z)`.
type Acc = (usize, usize, isize);

/// A conserved charge fixing a sector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Charge {
    /// Number of spin-up fermions.
    NUp(usize),

    /// Number of spin-down fermions.
    NDown(usize),

    /// Total number of fermions.
    NFermion(usize),

    /// Twice the total spin projection: `n_up - n_down` over the
    /// fermions plus `2m - s2` over the spin factors.
    Sz(isize),

    /// Occupation of the bosonic factor `FactorId`.
    NBoson(FactorId, usize),
}

/// The occupation-number sector of a space with fixed charges,
/// serialized as its states; a sector deserialized holds them strictly
/// ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct Sector {
    /// The states of the sector, ascending.
    states: Vec<State>,
}

impl Serialize for Sector {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.states.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Sector {
    fn deserialize<D>(deserializer: D) -> Result<Sector, D::Error>
    where
        D: Deserializer<'de>,
    {
        let states = Vec::<State>::deserialize(deserializer)?;
        if states.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(serde::de::Error::custom(
                "Sector: the states are not strictly ascending",
            ));
        }
        Ok(Sector { states })
    }
}

impl Sector {
    /// The sector of `space` with the charges `charges`.
    ///
    /// The size of the sector is counted before anything is allocated.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when a charge is given twice or
    /// `Charge::NBoson` names a non-bosonic factor, and
    /// `Error::CapacityExceeded` when the state list would exceed the
    /// budget of 2 GiB.
    pub fn new(space: &Space, charges: &[Charge]) -> Result<Sector, Error> {
        let n = space.n_factors();
        let mut ranges: Vec<(usize, usize)> =
            (0..n).map(|slot| (0, space.levels(slot) - 1)).collect();
        let targets = Targets::new(space, charges, &mut ranges)?;

        let size = count_states(space, &ranges, &targets);
        let requested = size.saturating_mul(size_of::<State>() as u128);
        if requested > DENSE_BUDGET as u128 {
            return Err(Error::CapacityExceeded {
                requested: usize::try_from(requested).unwrap_or(usize::MAX),
                limit: DENSE_BUDGET,
            });
        }

        let mut rest: Vec<(Acc, Acc)> = Vec::with_capacity(n + 1);
        rest.push(((0, 0, 0), (0, 0, 0)));
        for slot in 0..n {
            let (low, high) = span(space, slot, ranges[slot].0, ranges[slot].1);
            let (pmin, pmax) = rest[slot];
            rest.push((
                (pmin.0 + low.0, pmin.1 + low.1, pmin.2.saturating_add(low.2)),
                (
                    pmax.0 + high.0,
                    pmax.1 + high.1,
                    pmax.2.saturating_add(high.2),
                ),
            ));
        }

        let mut states = Vec::with_capacity(
            usize::try_from(requested).unwrap_or(usize::MAX) / size_of::<State>(),
        );
        let plan = Plan {
            space,
            ranges: &ranges,
            rest: &rest,
            targets: &targets,
        };
        enumerate(&plan, n, (0, 0, 0), 0, &mut states);
        Ok(Sector { states })
    }

    /// The sector of `space` with an even or an odd number of
    /// fermions: the union of the sectors of `Charge::NFermion(n)`
    /// with `n` of that parity. It is a block of every Hamiltonian
    /// that changes the particle number in pairs, by a pairing term
    /// for instance, where the sectors of a fixed particle number are
    /// not.
    ///
    /// The size of the sector is counted before anything is allocated.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the state list would
    /// exceed the budget of 2 GiB, and the errors of `Sector::new`.
    pub fn fermion_parity(space: &Space, even: bool) -> Result<Sector, Error> {
        let modes = (0..space.n_factors())
            .filter(|slot| matches!(space.factor(FactorId::new(*slot)), Factor::Fermion { .. }))
            .count();
        // the remainder modulo 2 of the particle numbers of the sector
        let parity = usize::from(!even);
        let mut sectors = Vec::new();
        let mut size = 0usize;
        for n in (0..=modes).filter(|n| n % 2 == parity) {
            let sector = Sector::new(space, &[Charge::NFermion(n)])?;
            size = size.saturating_add(sector.len());
            sectors.push(sector);
        }
        let requested = size as u128 * size_of::<State>() as u128;
        if requested > DENSE_BUDGET as u128 {
            return Err(Error::CapacityExceeded {
                requested: usize::try_from(requested).unwrap_or(usize::MAX),
                limit: DENSE_BUDGET,
            });
        }
        let mut states = Vec::with_capacity(
            usize::try_from(requested).unwrap_or(usize::MAX) / size_of::<State>(),
        );
        for sector in &sectors {
            states.extend_from_slice(&sector.states);
        }
        Ok(Sector::from_states(states))
    }

    /// Number of states of the sector.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// Whether the sector has no state.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// The `i`-th state, in ascending order.
    pub fn state(&self, i: usize) -> State {
        self.states[i]
    }

    /// The states of the sector, ascending.
    pub fn states(&self) -> &[State] {
        &self.states
    }

    /// The sector of exactly the `states`, sorted and without
    /// duplicates.
    pub(crate) fn from_states(mut states: Vec<State>) -> Sector {
        states.sort_unstable();
        states.dedup();
        Sector { states }
    }

    /// The position of the state `s`, `None` when it is not in the
    /// sector.
    pub fn position(&self, s: State) -> Option<usize> {
        self.states.binary_search(&s).ok()
    }
}

/// The charges of a sector, resolved against a space.
struct Targets {
    /// Target number of spin-up fermions.
    nup: Option<usize>,

    /// Target number of spin-down fermions.
    ndown: Option<usize>,

    /// Target total number of fermions.
    nfermion: Option<usize>,

    /// Target twice the total spin projection.
    sz2: Option<isize>,
}

impl Targets {
    /// Resolve `charges` against `space` and narrow `ranges`.
    fn new(
        space: &Space,
        charges: &[Charge],
        ranges: &mut [(usize, usize)],
    ) -> Result<Targets, Error> {
        let mut targets = Targets {
            nup: None,
            ndown: None,
            nfermion: None,
            sz2: None,
        };
        for charge in charges {
            match charge {
                Charge::NUp(k) => targets.nup = set_once(targets.nup, *k, "NUp")?,
                Charge::NDown(k) => targets.ndown = set_once(targets.ndown, *k, "NDown")?,
                Charge::NFermion(k) => {
                    targets.nfermion = set_once(targets.nfermion, *k, "NFermion")?
                }
                Charge::Sz(z) => targets.sz2 = set_once(targets.sz2, *z, "Sz")?,
                Charge::NBoson(id, n) => {
                    let slot = space.slot(*id);
                    let Factor::Boson { n_max, .. } = space.stored(slot) else {
                        return Err(Error::InvalidInput(format!(
                            "Sector::new: NBoson names the factor {}, which is not a boson",
                            id.index()
                        )));
                    };
                    if ranges[slot].0 >= ranges[slot].1 {
                        return Err(Error::InvalidInput(format!(
                            "Sector::new: NBoson names the factor {} twice",
                            id.index()
                        )));
                    }
                    ranges[slot] = if *n <= *n_max { (*n, *n) } else { (1, 0) };
                }
            }
        }
        Ok(targets)
    }

    /// Whether the accumulated charges `acc` are those of the sector.
    fn holds(&self, acc: Acc) -> bool {
        let (nup, ndown, sz2) = acc;
        let total = sz2 + nup as isize - ndown as isize;
        self.nup.is_none_or(|k| nup == k)
            && self.ndown.is_none_or(|k| ndown == k)
            && self.nfermion.is_none_or(|k| nup + ndown == k)
            && self.sz2.is_none_or(|z| total == z)
    }
}

/// Everything the enumeration of a sector walks over.
struct Plan<'a> {
    /// The space.
    space: &'a Space,

    /// Allowed occupations of each slot.
    ranges: &'a [(usize, usize)],

    /// Charge bounds of the slots below each slot.
    rest: &'a [(Acc, Acc)],

    /// The charges of the sector.
    targets: &'a Targets,
}

/// Set `slot` to `value`, rejecting a second setting of a charge.
fn set_once<T>(slot: Option<T>, value: T, name: &str) -> Result<Option<T>, Error> {
    if slot.is_some() {
        return Err(Error::InvalidInput(format!(
            "Sector::new: the charge {name} is given twice"
        )));
    }
    Ok(Some(value))
}

/// The charges of a state with the occupation `v` at `slot`.
fn accumulate(space: &Space, slot: usize, v: usize, acc: Acc) -> Acc {
    let (nup, ndown, sz2) = acc;
    match space.stored(slot) {
        Factor::Fermion { spin: Spin::Up, .. } => (nup + v, ndown, sz2),
        Factor::Fermion {
            spin: Spin::Down, ..
        } => (nup, ndown + v, sz2),
        Factor::Spin { s2, .. } => {
            let twice = 2 * v;
            let dz = if twice >= *s2 {
                (twice - *s2) as isize
            } else {
                -((*s2 - twice) as isize)
            };
            (nup, ndown, sz2 + dz)
        }
        Factor::Boson { .. } => acc,
    }
}

/// The smallest and largest charges the occupations `lo..=hi` of `slot`
/// can contribute.
fn span(space: &Space, slot: usize, lo: usize, hi: usize) -> (Acc, Acc) {
    match space.stored(slot) {
        Factor::Fermion { spin: Spin::Up, .. } => ((lo, 0, 0), (hi, 0, 0)),
        Factor::Fermion {
            spin: Spin::Down, ..
        } => ((0, lo, 0), (0, hi, 0)),
        Factor::Spin { s2, .. } => {
            let dz = |v: usize| {
                if 2 * v >= *s2 {
                    (2 * v - *s2) as isize
                } else {
                    -((*s2 - 2 * v) as isize)
                }
            };
            ((0, 0, dz(lo)), (0, 0, dz(hi)))
        }
        Factor::Boson { .. } => ((0, 0, 0), (0, 0, 0)),
    }
}

/// Whether `acc` can still reach the targets with the charges `rest`
/// available from the slots not visited yet.
fn reachable(acc: Acc, rest: (Acc, Acc), targets: &Targets) -> bool {
    let (nup, ndown, sz2) = acc;
    let (low, high) = rest;
    let within = |value: usize, low: usize, high: usize, target: Option<usize>| {
        target.is_none_or(|k| value + low <= k && k <= value + high)
    };
    within(nup, low.0, high.0, targets.nup)
        && within(ndown, low.1, high.1, targets.ndown)
        && within(
            nup + ndown,
            low.0 + low.1,
            high.0 + high.1,
            targets.nfermion,
        )
        && targets.sz2.is_none_or(|z| {
            let zmin = sz2 + low.2 + (nup + low.0) as isize - (ndown + high.1) as isize;
            let zmax = sz2 + high.2 + (nup + high.0) as isize - (ndown + low.1) as isize;
            zmin <= z && z <= zmax
        })
}

/// Number of states of the sector, counted without enumerating them.
fn count_states(space: &Space, ranges: &[(usize, usize)], targets: &Targets) -> u128 {
    let mut counts = BTreeMap::from([((0, 0, 0), 1u128)]);
    for (slot, &(lo, hi)) in ranges.iter().enumerate() {
        let mut next: BTreeMap<Acc, u128> = BTreeMap::new();
        for (&acc, &count) in &counts {
            for v in lo..=hi {
                let key = accumulate(space, slot, v, acc);
                let total = next.entry(key).or_insert(0);
                *total = total.saturating_add(count);
            }
        }
        counts = next;
    }
    counts
        .iter()
        .filter(|(acc, _)| targets.holds(**acc))
        .fold(0u128, |sum, (_, count)| sum.saturating_add(*count))
}

/// Append the states of the sector to `out`, most significant slot
/// first so that they come out ascending.
fn enumerate(plan: &Plan, remaining: usize, acc: Acc, state: State, out: &mut Vec<State>) {
    if remaining == 0 {
        out.push(state);
        return;
    }
    let slot = remaining - 1;
    let (lo, hi) = plan.ranges[slot];
    for v in lo..=hi {
        let next = accumulate(plan.space, slot, v, acc);
        if !reachable(next, plan.rest[slot], plan.targets) {
            continue;
        }
        let bits = (v as State) << plan.space.offset(slot);
        enumerate(plan, slot, next, state | bits, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The binomial coefficient.
    fn binomial(n: usize, k: usize) -> usize {
        (1..=k).fold(1, |acc, i| acc * (n - k + i) / i)
    }

    /// Two up and two down fermions, a boson with three levels and a
    /// spin 1.
    fn space() -> Space {
        Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 2,
            },
            Factor::Spin { site: 0, s2: 2 },
        ])
        .expect("Space::new")
    }

    /// Fermion-only sectors have the binomial sizes and every state is
    /// found back at its position.
    #[test]
    fn sizes_and_positions() {
        let space = space();
        let mut total = 0;
        for k in 0..=4 {
            let sector = Sector::new(&space, &[Charge::NFermion(k)]).expect("sector");
            assert_eq!(sector.len(), 9 * binomial(4, k));
            for (i, &s) in sector.states().iter().enumerate() {
                assert_eq!(sector.position(s), Some(i));
                assert_eq!(sector.state(i), s);
            }
            assert!(sector.states().windows(2).all(|w| w[0] < w[1]));
            total += sector.len();
        }
        assert_eq!(total, 16 * 3 * 3);
    }

    /// Charge combinations select the expected numbers of states.
    #[test]
    fn charge_combinations() {
        let space = space();
        let sector = Sector::new(&space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        assert_eq!(sector.len(), 2 * 2 * 3 * 3);
        let sector = Sector::new(
            &space,
            &[
                Charge::NUp(2),
                Charge::NDown(0),
                Charge::NBoson(FactorId::new(4), 1),
                Charge::Sz(2),
            ],
        )
        .expect("sector");
        assert_eq!(sector.len(), 1);
        assert_eq!(sector.state(0), 0b11 | (1 << 4) | (1 << 6));
        let empty = Sector::new(&space, &[Charge::NFermion(5)]).expect("sector");
        assert!(empty.is_empty());
        assert_eq!(empty.position(0), None);
    }

    /// A sector beyond the budget is rejected before allocation.
    #[test]
    fn rejects_sectors_beyond_the_budget() {
        let factors: Vec<Factor> = (0..30)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let err = Sector::new(&space, &[Charge::NFermion(15)]).expect_err("too large");
        assert!(
            matches!(err, Error::CapacityExceeded { requested, limit } if requested > limit),
            "{err:?}"
        );
    }

    /// Conflicting and misdirected charges are rejected.
    #[test]
    fn rejects_invalid_charges() {
        let space = space();
        let err = Sector::new(&space, &[Charge::NUp(1), Charge::NUp(2)]).expect_err("twice");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let err =
            Sector::new(&space, &[Charge::NBoson(FactorId::new(0), 1)]).expect_err("not a boson");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The parity sectors split the space and collect the sectors of a
    /// fixed particle number of their parity.
    #[test]
    fn the_parity_sectors_split_the_space() {
        for modes in [1, 2, 3, 5] {
            let factors: Vec<Factor> = (0..modes)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect();
            let space = Space::new(factors).expect("Space::new");
            let even = Sector::fermion_parity(&space, true).expect("even");
            let odd = Sector::fermion_parity(&space, false).expect("odd");
            assert_eq!(even.len() + odd.len(), space.dim());
            assert_eq!(even.len(), 1 << (modes - 1));
            assert_eq!(odd.len(), 1 << (modes - 1));
            for n in 0..=modes {
                let fixed = Sector::new(&space, &[Charge::NFermion(n)]).expect("sector");
                let parity = if n % 2 == 0 { &even } else { &odd };
                for s in fixed.states() {
                    assert!(parity.position(*s).is_some());
                }
            }
        }
    }

    /// The bosons and the spins do not count for the parity.
    #[test]
    fn the_parity_sectors_keep_the_other_factors() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 2,
            },
            Factor::Spin { site: 0, s2: 1 },
        ])
        .expect("Space::new");
        // two fermions, three boson levels and two spin states
        let expected = 2 * 3 * 2;
        assert_eq!(
            Sector::fermion_parity(&space, true).expect("even").len(),
            expected
        );
        assert_eq!(
            Sector::fermion_parity(&space, false).expect("odd").len(),
            expected
        );
    }
}
