//
// Project : RustED (风荷)
// File    : src/basis/charge.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : conserved charges and the counting and enumeration of
//           charge- and parity-fixed sectors
//

use std::collections::BTreeMap;

use std::mem::size_of;

use crate::basis::{Factor, FactorId, Ranking, Space, Spin, State};
use crate::error::Error;

use crate::budget::DENSE_BUDGET;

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
    Sz2(isize),

    /// Occupation of the bosonic factor `FactorId`.
    NBoson(FactorId, usize),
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
                Charge::Sz2(z) => targets.sz2 = set_once(targets.sz2, *z, "Sz2")?,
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

/// Enumerate the states of `space` with the charges `charges`, ascending,
/// together with the ranking table when the charges determine one.
///
/// # Errors
/// Returns `Error::InvalidInput` when a charge is given twice or
/// `Charge::NBoson` names a non-bosonic factor, and
/// `Error::CapacityExceeded` when the state list would exceed the
/// budget of 2 GiB.
pub(super) fn states_by_charges(
    space: &Space,
    charges: &[Charge],
) -> Result<(Vec<State>, Option<Ranking>), Error> {
    let (ranges, targets) = resolve(space, charges)?;
    let ranking = ranking(space, &ranges, &targets);

    let capacity = request(count_states(space, &ranges, &targets))?;
    let rest = rests(space, &ranges);
    let mut states = Vec::with_capacity(capacity);
    let plan = Plan {
        space,
        ranges: &ranges,
        rest: &rest,
        targets: &targets,
    };
    enumerate(&plan, space.n_factors(), (0, 0, 0), 0, &mut states);
    Ok((states, ranking))
}

/// Enumerate the states of `space` with an even or an odd number of
/// fermions as the union of the fixed-particle-number sectors of that
/// parity.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the state list would exceed
/// the budget of 2 GiB.
pub(super) fn states_by_fermion_parity(space: &Space, even: bool) -> Result<Vec<State>, Error> {
    let modes = (0..space.n_factors())
        .filter(|slot| matches!(space.factor(FactorId::new(*slot)), Factor::Fermion { .. }))
        .count();
    // the remainder modulo 2 of the particle numbers of the sector
    let parity = usize::from(!even);
    let numbers: Vec<usize> = (0..=modes).filter(|n| n % 2 == parity).collect();

    let mut size = 0u128;
    for &n in &numbers {
        let (ranges, targets) = resolve(space, &[Charge::NFermion(n)])?;
        size = size.saturating_add(count_states(space, &ranges, &targets));
    }
    let capacity = request(size)?;

    // the states of the sectors of a fixed particle number, one
    // enumerated after the other into the one list
    let mut states = Vec::with_capacity(capacity);
    for &n in &numbers {
        let (ranges, targets) = resolve(space, &[Charge::NFermion(n)])?;
        let rest = rests(space, &ranges);
        let plan = Plan {
            space,
            ranges: &ranges,
            rest: &rest,
            targets: &targets,
        };
        enumerate(&plan, space.n_factors(), (0, 0, 0), 0, &mut states);
    }
    Ok(states)
}

/// The ranking table of the sector of `targets` in `space`: `None`
/// unless every slot is a one-bit slot (a fermion or a spin `1/2`) and
/// the charges fix one number of set bits for each of the three groups,
/// the up fermions, the down fermions and the spins. The numbers `(a,
/// b, c)` of the groups follow the charges as `accumulate` and
/// `Targets::holds` count them: `NUp` fixes `a`, `NDown` `b`,
/// `NFermion` `a + b` and `Sz2` `a - b + 2c - |S|`, over the `|S|` spins.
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
    // without `Sz2` the spins hold any number of set bits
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

/// The allowed occupations of each slot, narrowed by `NBoson`, and the
/// charges of the sector, resolved against the space.
fn resolve(space: &Space, charges: &[Charge]) -> Result<(Vec<(usize, usize)>, Targets), Error> {
    let mut ranges: Vec<(usize, usize)> = (0..space.n_factors())
        .map(|slot| (0, space.levels(slot) - 1))
        .collect();
    let targets = Targets::new(space, charges, &mut ranges)?;
    Ok((ranges, targets))
}

/// The charge bounds of the slots below each slot.
fn rests(space: &Space, ranges: &[(usize, usize)]) -> Vec<(Acc, Acc)> {
    let mut rest: Vec<(Acc, Acc)> = Vec::with_capacity(space.n_factors() + 1);
    rest.push(((0, 0, 0), (0, 0, 0)));
    for slot in 0..space.n_factors() {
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
    rest
}

/// The number of states a list of `size` states may hold: the bytes
/// are billed against the budget first.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the list would exceed the
/// budget.
fn request(size: u128) -> Result<usize, Error> {
    let requested = size.saturating_mul(size_of::<State>() as u128);
    if requested > DENSE_BUDGET as u128 {
        return Err(Error::CapacityExceeded {
            requested: usize::try_from(requested).unwrap_or(usize::MAX),
            limit: DENSE_BUDGET,
        });
    }
    Ok(usize::try_from(requested).unwrap_or(usize::MAX) / size_of::<State>())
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

    use crate::basis::Sector;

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
                Charge::Sz2(2),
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

    /// A parity sector beyond the budget is rejected by its count
    /// alone: the even sector of 31 modes holds `2^30` states, 16 GiB,
    /// and none of them is enumerated.
    #[test]
    fn rejects_a_parity_sector_beyond_the_budget_by_its_count() {
        let factors: Vec<Factor> = (0..31)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let err = Sector::fermion_parity(&space, true).expect_err("too large");
        assert!(
            matches!(
                err,
                Error::CapacityExceeded { requested, limit }
                    if requested == (1usize << 30) * size_of::<State>()
                        && limit == DENSE_BUDGET
            ),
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
