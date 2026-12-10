//
// Project : RustED (风荷)
// File    : src/basis/sector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the occupation-number sectors of fixed charges
//

use std::collections::BTreeMap;

use std::mem::size_of;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::basis::{Factor, FactorId, Ranking, Space, Spin, State};
use crate::error::Error;
use crate::ops::Expr;

use crate::capacity::DENSE_BUDGET;

use crate::ops::leaking;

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
    /// fermions plus `2m` over the spin factors, from `-s2` to `s2` for
    /// a spin of `s2`.
    Sz(isize),

    /// Occupation of the bosonic factor `FactorId`.
    NBoson(FactorId, usize),
}

/// The occupation-number sector of a space with fixed charges,
/// serialized as its states; a sector deserialized holds them strictly
/// ascending.
#[derive(Clone, Debug)]
pub struct Sector {
    /// The states of the sector, ascending.
    states: Vec<State>,

    /// The positions of the states from their bits, when the sector is
    /// one of fixed numbers of set bits in groups of one-bit slots and
    /// the charges fix these numbers; `None` when the positions come
    /// from the list of the states by the binary search.
    ranking: Option<Ranking>,
}

impl PartialEq for Sector {
    fn eq(&self, other: &Self) -> bool {
        self.states == other.states
    }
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
        Ok(Sector {
            states,
            ranking: None,
        })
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
        let ranking = ranking(space, &ranges, &targets);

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
        Ok(Sector { states, ranking })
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
        Ok(Sector::from_sorted(states))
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

    /// The sector of exactly the `states` of `space`: a constrained
    /// space, ascending.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `states` is empty, lists a
    /// state twice or holds a state that is not a state of `space`:
    /// bits outside its occupation fields, or an occupation beyond the
    /// levels of its factor (more than `n_max` bosons, a spin projection
    /// beyond `s2`).
    pub fn from_states(space: &Space, states: Vec<State>) -> Result<Sector, Error> {
        if states.is_empty() {
            return Err(Error::InvalidInput(
                "Sector::from_states: no state is given".to_owned(),
            ));
        }
        for &state in &states {
            if !space.holds(state) {
                return Err(Error::InvalidInput(format!(
                    "Sector::from_states: the state {state:#x} is not a state of the space"
                )));
            }
        }
        let mut states = states;
        states.sort_unstable();
        if states.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(Error::InvalidInput(
                "Sector::from_states: a state is given twice".to_owned(),
            ));
        }
        Ok(Sector {
            states,
            ranking: None,
        })
    }

    /// Number of pairs of a state of the sector and a target state
    /// outside of it that the sum of the `ops` maps onto each other at
    /// time zero. The terms of all the `ops` are applied to every state
    /// of the sector and their amplitudes are summed per state and
    /// target state, the rounding carried along as for a transition
    /// table; the pairs whose sum does not vanish are counted. Zero
    /// means that the operators map the sector into itself:
    /// applications cancelling between the terms do not count.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when an operator names a factor
    /// outside `space`, does not act on the kind of factor it names or
    /// holds a term with a non-finite coefficient.
    pub fn leaking(&self, space: &Space, ops: &[Expr]) -> Result<usize, Error> {
        leaking(space, self, ops)
    }

    /// The sector of `space` in which every group of `groups` holds its
    /// number of fermions: the states with `k_g` fermions among the
    /// modes of the group `g`. The groups must cover the modes of a
    /// purely fermionic `space` exactly once. The size is the product
    /// of the binomial coefficients, counted with overflow checks and
    /// charged to the budget before anything is allocated; the states
    /// are enumerated group by group, not filtered out of the whole
    /// space.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a space holding a boson or a
    /// spin, a mode outside the space, a mode in two groups or in none,
    /// or a number of fermions beyond the size of its group,
    /// `Error::DimensionOverflow` when the number of states does not fit
    /// the machine word, and `Error::CapacityExceeded` when the state
    /// list would exceed the budget of 2 GiB.
    pub fn from_occupations(
        space: &Space,
        groups: &[(&[FactorId], usize)],
    ) -> Result<Sector, Error> {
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
                "Sector::from_occupations: the number of states exceeds the machine word"
                    .to_owned(),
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
        let mut sector = Sector::from_sorted(states);
        sector.ranking = Some(Ranking::from_groups(&parts));
        Ok(sector)
    }

    /// The sector of exactly the `states`, sorted and without
    /// duplicates.
    pub(crate) fn from_sorted(mut states: Vec<State>) -> Sector {
        states.sort_unstable();
        states.dedup();
        Sector {
            states,
            ranking: None,
        }
    }

    /// The position of the state `s`, `None` when it is not in the
    /// sector.
    pub fn position(&self, s: State) -> Option<usize> {
        match &self.ranking {
            Some(ranking) => ranking.rank(s),
            None => self.states.binary_search(&s).ok(),
        }
    }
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

/// The ranking table of the sector of `targets` in `space`: `None`
/// unless every slot is a one-bit slot (a fermion or a spin `1/2`) and
/// the charges fix one number of set bits for each of the three groups,
/// the up fermions, the down fermions and the spins. The numbers `(a,
/// b, c)` of the groups follow the charges as `accumulate` and
/// `Targets::holds` count them: `NUp` fixes `a`, `NDown` `b`,
/// `NFermion` `a + b` and `Sz` `a - b + 2c - |S|`, over the `|S|` spins.
fn ranking(space: &Space, ranges: &[(usize, usize)], targets: &Targets) -> Option<Ranking> {
    let (mut ups, mut downs, mut spins) = (0usize, 0usize, 0usize);
    for slot in 0..space.n_factors() {
        match space.stored(slot) {
            Factor::Fermion { spin: Spin::Up, .. } => ups += 1,
            Factor::Fermion {
                spin: Spin::Down, ..
            } => downs += 1,
            Factor::Spin { s2: 1, .. } => spins += 1,
            _ => return None,
        }
    }
    // without `Sz` the spins hold any number of set bits
    if spins > 0 && targets.sz2.is_none() {
        return None;
    }
    let mut found: Option<(usize, usize, usize)> = None;
    for a in 0..=ups {
        for b in 0..=downs {
            let fermions = targets.nup.is_none_or(|k| a == k)
                && targets.ndown.is_none_or(|k| b == k)
                && targets.nfermion.is_none_or(|k| a + b == k);
            if !fermions {
                continue;
            }
            let c = match targets.sz2 {
                None => 0,
                Some(z) => {
                    let twice = z + spins as isize - a as isize + b as isize;
                    if !(0..=2 * spins as isize).contains(&twice) || twice & 1 != 0 {
                        continue;
                    }
                    (twice / 2) as usize
                }
            };
            // a second solution leaves the numbers undetermined
            if found.replace((a, b, c)).is_some() {
                return None;
            }
        }
    }
    Ranking::new(space, ranges, &[found?])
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
    use std::time::Instant;

    use super::*;

    use crate::basis::BlockBasis;
    use crate::complex::Complex;
    use crate::linalg::Matrix;
    use crate::ops::{Elem, Term};
    use crate::spectrum::DiagOpts;

    use crate::models::hubbard_chain;
    use crate::ops::apply_term;
    use crate::spectrum::diagonalize;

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

    /// The constrained one-particle space `{01, 10}` of two modes: the
    /// hopping maps it onto itself and its terms summed by column are
    /// the transition table, the spectrum on it is that of the dense
    /// 2x2 matrix, and `c_0 + c_0^dag` leaves it twice.
    #[test]
    fn the_constrained_space_of_two_modes() {
        let space = fermions(2);
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let sector = Sector::from_states(&space, vec![0b01, 0b10]).expect("sector");
        assert_eq!(sector.states(), [0b01, 0b10]);
        let t = 0.7;
        let hop = Expr::new(
            Complex::from(-t),
            vec![Elem::Create(a), Elem::Annihilate(b)],
        ) + Expr::new(
            Complex::from(-t),
            vec![Elem::Create(b), Elem::Annihilate(a)],
        );
        assert_eq!(
            sector
                .leaking(&space, std::slice::from_ref(&hop))
                .expect("leaking"),
            0
        );

        // the terms applied by column and merged, against the table
        let table = hop
            .transitions(&space, &sector, &sector, 0.0)
            .expect("transitions");
        let mut hand = Matrix::zeros(2);
        for (col, &state) in sector.states().iter().enumerate() {
            for term in &hop.terms {
                let Some((target, amplitude)) = apply_term(&space, state, &term.ops) else {
                    continue;
                };
                let row = sector.position(target).expect("inside the sector");
                let value = hand.get(row, col) + term.coef.at(0.0) * amplitude;
                hand.set(row, col, value);
            }
        }
        let dense = hop.assemble(&space, &sector, &sector, 0.0).expect("block");
        assert_eq!(dense.raw(), hand.raw());
        assert_eq!(table.len(), 2);

        // the spectrum is that of the dense matrix: `-t` and `+t`
        let blocks = [BlockBasis::Fock(sector.clone())];
        let diag = diagonalize(&hop, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        assert_eq!(diag.blocks[0].evals.len(), 2);
        assert!((diag.blocks[0].evals[0] + t).abs() <= 1e-14);
        assert!((diag.blocks[0].evals[1] - t).abs() <= 1e-14);

        // an imported block maps nothing outside its sector
        let imported = Expr::from_dense_matrix(&space, &sector, &dense).expect("import");
        assert_eq!(
            sector
                .leaking(&space, std::slice::from_ref(&imported))
                .expect("leaking"),
            0
        );

        // `c_0 + c_0^dag` leaves the space twice: `c_0 |01> = |00>` and
        // `c_0^dag |10> = |11>`
        let ladder = Expr::new(Complex::ONE, vec![Elem::Annihilate(a)])
            + Expr::new(Complex::ONE, vec![Elem::Create(a)]);
        assert_eq!(sector.leaking(&space, &[ladder]).expect("leaking"), 2);
    }

    /// A sector is built from any list of states, ascending; the empty
    /// list, a state twice, bits outside the layout and a boson
    /// occupation beyond `n_max` are rejected.
    #[test]
    fn from_states_sorts_and_validates() {
        let three = fermions(3);
        let sector = Sector::from_states(&three, vec![0b100, 0b001, 0b010]).expect("sector");
        let listed = Sector::new(&three, &[Charge::NFermion(1)]).expect("sector");
        assert_eq!(sector.states(), listed.states());
        let single = Sector::from_states(&three, vec![0b110]).expect("sector");
        assert_eq!((single.len(), single.state(0)), (1, 0b110));
        for states in [
            vec![],
            vec![0b01, 0b10, 0b01],
            vec![0b1000],
            vec![1u128 << 127],
        ] {
            let err = Sector::from_states(&three, states).expect_err("invalid list");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        }

        // the boson with `n_max = 2` sits in the two bits above the fermions
        let mixed = space();
        let sector = Sector::from_states(&mixed, vec![0, 1 << 4]).expect("sector");
        assert_eq!(sector.states(), [0, 1 << 4]);
        let err = Sector::from_states(&mixed, vec![3 << 4]).expect_err("three bosons");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// Applications cancelling between the terms do not leak: the two
    /// terms of `c_0^dag - c_0^dag n_1` both map `10` onto `11`, and
    /// the terms of all the operators are summed together, the rounding
    /// carried along. An operator that does not fit the space is
    /// rejected.
    #[test]
    fn leaking_counts_what_survives_the_sum() {
        let space = fermions(2);
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        let sector = Sector::from_states(&space, vec![0b01, 0b10]).expect("sector");
        assert_eq!(sector.leaking(&space, &[]).expect("leaking"), 0);
        let create = Expr::new(Complex::ONE, vec![Elem::Create(a)]);
        let pinned = Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Number(b)]);
        assert_eq!(
            sector
                .leaking(&space, std::slice::from_ref(&create))
                .expect("leaking"),
            1
        );
        assert_eq!(
            sector
                .leaking(&space, std::slice::from_ref(&pinned))
                .expect("leaking"),
            1
        );
        let cancel = create.clone() - pinned.clone();
        assert_eq!(cancel.n_terms(), 2);
        assert_eq!(
            sector
                .leaking(&space, std::slice::from_ref(&cancel))
                .expect("leaking"),
            0
        );
        let negated = pinned.scale(Complex::from(-1.0));
        assert_eq!(
            sector.leaking(&space, &[create, negated]).expect("leaking"),
            0
        );

        // `2^54`, `1` and `-2^54` times `c_0^dag` on `10` cancel by
        // plain rounding
        let big = Complex::from(2f64.powi(54));
        let leak = Expr::from_terms(vec![
            Term::new(big, vec![Elem::Create(a)]),
            Term::new(Complex::ONE, vec![Elem::Create(a)]),
            Term::new(big.scale(-1.0), vec![Elem::Create(a)]),
        ]);
        assert_eq!(sector.leaking(&space, &[leak]).expect("leaking"), 1);

        let wrong = Expr::new(Complex::ONE, vec![Elem::Splus(a)]);
        let err = sector
            .leaking(&space, &[wrong])
            .expect_err("a spin operator on a fermion");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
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

    /// A chain of `sites` spins `1/2`.
    fn spin_chain(sites: usize) -> Space {
        let factors: Vec<Factor> = (0..sites)
            .map(|site| Factor::Spin { site, s2: 1 })
            .collect();
        Space::new(factors).expect("Space::new")
    }

    /// `ups` spin-up fermions, `downs` spin-down fermions and `spins`
    /// spins `1/2`, in this order.
    fn mixed(ups: usize, downs: usize, spins: usize) -> Space {
        let ups = (0..ups).map(|site| Factor::Fermion {
            site,
            orbital: 0,
            spin: Spin::Up,
        });
        let downs = (0..downs).map(|site| Factor::Fermion {
            site,
            orbital: 0,
            spin: Spin::Down,
        });
        let spins = (0..spins).map(|site| Factor::Spin { site, s2: 1 });
        Space::new(ups.chain(downs).chain(spins).collect()).expect("Space::new")
    }

    /// Sectors whose states are ranked from their bits: a spin chain, a
    /// Hubbard chain with the bits of the two spins interleaved, a
    /// spinless chain, and two mixed spaces.
    fn ranked() -> Vec<(Space, Vec<Charge>)> {
        vec![
            (spin_chain(8), vec![Charge::Sz(0)]),
            (
                hubbard_chain(6, 1.0, 4.0, 2.0).expect("chain").space,
                vec![Charge::NUp(3), Charge::NDown(3)],
            ),
            (fermions(8), vec![Charge::NFermion(4)]),
            (mixed(4, 4, 0), vec![Charge::NFermion(3), Charge::NUp(2)]),
            (mixed(3, 2, 1), vec![Charge::NUp(2), Charge::Sz(0)]),
        ]
    }

    /// Every state of a ranked sector is found at its position from its
    /// bits; a state with a bit flipped, with one of its ones moved to
    /// a slot of another kind, or with a bit outside the occupation
    /// fields is not in the sector.
    #[test]
    fn the_states_of_a_ranked_sector_are_found_from_their_bits() {
        for (space, charges) in ranked() {
            let sector = Sector::new(&space, &charges).expect("sector");
            assert!(sector.ranking.is_some(), "{charges:?}");
            // the kind of the slot whose bit is `bit`: up, down or spin
            let kind = |bit: u32| match space.stored(slot_of(&space, bit)) {
                Factor::Fermion { spin: Spin::Up, .. } => 0,
                Factor::Fermion {
                    spin: Spin::Down, ..
                } => 1,
                _ => 2,
            };
            for (i, &s) in sector.states().iter().enumerate() {
                assert_eq!(sector.position(s), Some(i), "{s:#x}");
                assert_eq!(sector.position(s | (1 << 127)), None);
                for bit in 0..space.bits() {
                    assert_eq!(sector.position(s ^ (1 << bit)), None, "{s:#x}, bit {bit}");
                    // a one moved from a slot of another kind
                    if let Some(from) =
                        (0..space.bits()).find(|&b| (s >> b) & 1 == 1 && kind(b) != kind(bit))
                    {
                        let moved = (s | (1 << bit)) & !(1 << from);
                        assert_eq!(sector.position(moved), None, "{moved:#x}");
                    }
                }
            }
        }
    }

    /// The storage slot whose occupation field starts at `bit`.
    fn slot_of(space: &Space, bit: u32) -> usize {
        (0..space.n_factors())
            .find(|slot| space.offset(*slot) == bit)
            .expect("a bit of the space")
    }

    /// Sectors with a boson of any number of levels, with a spin above
    /// `1/2`, or whose charges leave the numbers of the groups
    /// undetermined have no table: the positions come from the binary
    /// search and stay right.
    #[test]
    fn the_other_sectors_keep_the_binary_search() {
        let fermion = |spin| Factor::Fermion {
            site: 0,
            orbital: 0,
            spin,
        };
        let with =
            |factor: Factor| Space::new(vec![fermion(Spin::Up), factor]).expect("Space::new");
        let boson = |n_max| Factor::Boson {
            site: 0,
            orbital: 0,
            n_max,
        };
        let cases: Vec<(Space, Vec<Charge>)> = vec![
            (with(boson(2)), vec![Charge::NFermion(1)]),
            (with(boson(1)), vec![Charge::NFermion(1)]),
            (
                with(boson(1)),
                vec![Charge::NFermion(1), Charge::NBoson(FactorId::new(1), 0)],
            ),
            (
                with(boson(1)),
                vec![Charge::NFermion(1), Charge::NBoson(FactorId::new(1), 1)],
            ),
            (
                with(Factor::Spin { site: 0, s2: 2 }),
                vec![Charge::NFermion(1), Charge::Sz(1)],
            ),
            (mixed(4, 4, 0), vec![Charge::NFermion(4)]),
            (mixed(2, 2, 1), vec![Charge::NUp(1)]),
            (fermions(4), vec![]),
        ];
        for (space, charges) in cases {
            let sector = Sector::new(&space, &charges).expect("sector");
            assert!(sector.ranking.is_none(), "{charges:?}");
            for (i, &s) in sector.states().iter().enumerate() {
                assert_eq!(sector.position(s), Some(i));
            }
        }
    }

    /// The sectors of a list of states and of a parity have no table
    /// and find their states by the binary search.
    #[test]
    fn the_sectors_of_a_list_of_states_have_no_table() {
        let space = fermions(4);
        let listed = Sector::from_states(&space, vec![0b0101, 0b1010]).expect("sector");
        assert!(listed.ranking.is_none());
        for (i, &s) in listed.states().iter().enumerate() {
            assert_eq!(listed.position(s), Some(i));
        }
        assert_eq!(listed.position(0b1001), None);
        let sorted = Sector::from_sorted(vec![0b0011, 0b0101, 0b0110, 0b0110]);
        assert!(sorted.ranking.is_none());
        for (i, &s) in sorted.states().iter().enumerate() {
            assert_eq!(sorted.position(s), Some(i));
        }
        for even in [true, false] {
            let parity = Sector::fermion_parity(&space, even).expect("parity");
            assert!(parity.ranking.is_none());
            for (i, &s) in parity.states().iter().enumerate() {
                assert_eq!(parity.position(s), Some(i));
            }
        }
    }

    /// A sector read back from JSON equals the one it was written from
    /// and finds its states without the table.
    #[test]
    fn a_sector_read_back_has_no_table_and_is_equal() {
        let space = mixed(3, 3, 0);
        let sector = Sector::new(&space, &[Charge::NUp(2), Charge::NDown(1)]).expect("sector");
        assert!(sector.ranking.is_some());
        let json = serde_json::to_string(&sector).expect("serialize");
        let back: Sector = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, sector);
        assert!(back.ranking.is_none());
        for (i, &s) in back.states().iter().enumerate() {
            assert_eq!(back.position(s), Some(i));
            assert_eq!(sector.position(s), Some(i));
        }
    }

    /// The ranked positions are those of the binary search: 500
    /// pseudo-random states per sector, states of the sector with a bit
    /// flipped and states over the whole range of the occupation fields.
    #[test]
    fn the_ranked_positions_are_those_of_the_binary_search() {
        for (seed, (space, charges)) in ranked().into_iter().enumerate() {
            let sector = Sector::new(&space, &charges).expect("sector");
            let fields = (1u128 << space.bits()) - 1;
            let mut noise = 0x9E37_79B9_7F4A_7C15u128 ^ seed as u128;
            for _ in 0..500 {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                let i = (noise % sector.len() as u128) as usize;
                let inside = sector.state(i);
                assert_eq!(sector.position(inside), Some(i));
                let bit = (noise % u128::from(space.bits())) as u32;
                let flipped = inside ^ (1 << bit);
                let anywhere = noise & fields | (noise & (1 << 127));
                for s in [flipped, anywhere] {
                    assert_eq!(
                        sector.position(s),
                        sector.states().binary_search(&s).ok(),
                        "{s:#x}"
                    );
                }
            }
        }
    }

    /// The largest ranked sector of the plan, the `Sz = 0` sector of 26
    /// spins `1/2` with 10,400,600 states: a thousand positions are
    /// looked up, and ten million states of the sector are ranked and
    /// searched, the times printed.
    #[test]
    #[ignore = "minutes: the Sz = 0 sector of 26 spins 1/2"]
    fn the_sz_zero_sector_of_26_spins_is_ranked() {
        let space = spin_chain(26);
        let start = Instant::now();
        let sector = Sector::new(&space, &[Charge::Sz(0)]).expect("sector");
        eprintln!(
            "Sector::new, {} states: {:.3} s",
            sector.len(),
            start.elapsed().as_secs_f64()
        );
        assert_eq!(sector.len(), 10_400_600);
        assert!(sector.ranking.is_some());
        for k in 0..1000 {
            let i = (k * 10_401) % sector.len();
            assert_eq!(sector.position(sector.state(i)), Some(i));
        }

        // ten million states of the sector, thirteen sites drawn one by one
        let mut sites: Vec<u32> = (0..26).collect();
        let mut noise = 0x9E37_79B9_7F4A_7C15u128;
        let mut states = Vec::with_capacity(10_000_000);
        for _ in 0..10_000_000 {
            for i in 0..13 {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                sites.swap(i, i + (noise % (26 - i) as u128) as usize);
            }
            states.push(sites[..13].iter().fold(0, |s, &p| s | (1u128 << p)));
        }
        let start = Instant::now();
        let mut ranked = 0usize;
        for &s in &states {
            ranked += sector.position(s).expect("in the sector");
        }
        let by_rank = start.elapsed();
        let start = Instant::now();
        let mut searched = 0usize;
        for &s in &states {
            searched += sector.states().binary_search(&s).expect("in the sector");
        }
        let by_search = start.elapsed();
        assert_eq!(ranked, searched);
        eprintln!(
            "ten million lookups: ranked in {:.3} s, binary search in {:.3} s",
            by_rank.as_secs_f64(),
            by_search.as_secs_f64()
        );
    }
}
