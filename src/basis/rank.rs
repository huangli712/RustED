//
// Project : RustED (风荷)
// File    : src/basis/rank.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the position of a state in a sector from its bits, without
//           a search in the list of the states
//

use crate::basis::{Factor, Space, Spin, State};

/// Largest second index of the binomial table: `C(n, k)` of a larger `k`
/// is read as `C(n, n - k)`. `C(128, 64)` is the largest coefficient of
/// the table and fits a `u128`.
const SPAN: usize = 64;

/// The positions of the states of a sector whose states carry a fixed
/// number of set bits in each of their groups of one-bit slots, from the
/// bits of a state: the states ascend as the numbers they are, so the
/// position of a state is the number of the states below it, counted as
/// the completions of every set bit of the state taken at zero.
#[derive(Clone, Debug)]
pub(crate) struct Ranking {
    /// The mask of every bit of the groups.
    union: State,

    /// The mask of the bits of each group.
    masks: Vec<State>,

    /// Number of set bits of each group in a state of the sector.
    weights: Vec<usize>,

    /// The bits from the highest to the lowest: the offset and the
    /// group of each.
    bits: Vec<(u32, usize)>,

    /// `below[p][g]`: number of bits of the group `g` strictly below
    /// the bit `bits[p]`.
    below: Vec<Vec<usize>>,

    /// `table[n][k]`: `C(n, k)` for `k` at most `SPAN`, by the rule of
    /// Pascal up to the number of bits.
    table: Vec<Vec<u128>>,
}

impl Ranking {
    /// The ranking of the states with the numbers `(a, b, c)` of set
    /// bits of `weights` among the up fermions, the down fermions and
    /// the spins `1/2` of `space`: `None` unless `weights` holds exactly
    /// one triple, every slot is one of these three kinds with the range
    /// `(0, 1)` in `ranges`, and each number fits its group.
    pub(crate) fn new(
        space: &Space,
        ranges: &[(usize, usize)],
        weights: &[(usize, usize, usize)],
    ) -> Option<Ranking> {
        let [(a, b, c)] = weights else {
            return None;
        };
        let mut groups: [Vec<State>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        if ranges.len() != space.n_factors() {
            return None;
        }
        for (slot, &range) in ranges.iter().enumerate() {
            let group = match space.stored(slot) {
                Factor::Fermion { spin: Spin::Up, .. } => &mut groups[0],
                Factor::Fermion {
                    spin: Spin::Down, ..
                } => &mut groups[1],
                Factor::Spin { s2: 1, .. } => &mut groups[2],
                _ => return None,
            };
            if range != (0, 1) {
                return None;
            }
            group.push(1 << space.offset(slot));
        }
        if *a > groups[0].len() || *b > groups[1].len() || *c > groups[2].len() {
            return None;
        }
        let masks: Vec<State> = groups.iter().map(|bits| bits.iter().sum()).collect();
        Some(Ranking::build(&masks, &[*a, *b, *c]))
    }

    /// The ranking of the states with `k` set bits among the `bits` of
    /// every group `(bits, k)`: the groups do not overlap.
    pub(crate) fn from_groups(groups: &[(Vec<State>, usize)]) -> Ranking {
        let masks: Vec<State> = groups.iter().map(|(bits, _)| bits.iter().sum()).collect();
        let weights: Vec<usize> = groups.iter().map(|(_, k)| *k).collect();
        Ranking::build(&masks, &weights)
    }

    /// The ranking of the states with `weights[g]` set bits among the
    /// bits of the mask `masks[g]` of every group.
    fn build(masks: &[State], weights: &[usize]) -> Ranking {
        let union = masks.iter().fold(0, |all, &mask| all | mask);
        let mut bits = Vec::new();
        for offset in (0..State::BITS).rev() {
            if (union >> offset) & 1 == 1 {
                let group = masks
                    .iter()
                    .position(|&mask| (mask >> offset) & 1 == 1)
                    .expect("Ranking::build: a bit lies in no group");
                bits.push((offset, group));
            }
        }
        let mut below = vec![vec![0usize; masks.len()]; bits.len()];
        let mut lower = vec![0usize; masks.len()];
        for p in (0..bits.len()).rev() {
            below[p].copy_from_slice(&lower);
            lower[bits[p].1] += 1;
        }
        let mut table = vec![vec![1u128]];
        for n in 1..=bits.len() {
            let row: Vec<u128> = (0..=n.min(SPAN))
                .map(|k| {
                    let left = if k == 0 { 0 } else { table[n - 1][k - 1] };
                    left + table[n - 1].get(k).copied().unwrap_or(0)
                })
                .collect();
            table.push(row);
        }
        Ranking {
            union,
            masks: masks.to_vec(),
            weights: weights.to_vec(),
            bits,
            below,
            table,
        }
    }

    /// The position of `state`: `None` when a bit of `state` lies
    /// outside the groups, a group does not hold its number of set bits,
    /// or the position does not fit the machine word.
    pub(crate) fn rank(&self, state: State) -> Option<usize> {
        if state & !self.union != 0 {
            return None;
        }
        let holds = self
            .masks
            .iter()
            .zip(&self.weights)
            .all(|(&mask, &weight)| (state & mask).count_ones() as usize == weight);
        if !holds {
            return None;
        }
        let mut position = 0usize;
        for (p, &(offset, _)) in self.bits.iter().enumerate() {
            if (state >> offset) & 1 != 1 {
                continue;
            }
            // this bit at zero, the bits above those of the state: every
            // group completes its number below
            let here = 1u128 << offset;
            let above = state & !(here | (here - 1));
            let mut ways = 1u128;
            for (g, &mask) in self.masks.iter().enumerate() {
                let left = self.weights[g] - (above & mask).count_ones() as usize;
                ways *= self.choose(self.below[p][g], left);
            }
            position += usize::try_from(ways).ok()?;
        }
        Some(position)
    }

    /// `C(n, k)` for `k` at most `SPAN`, zero when `k` does not fit.
    fn choose(&self, n: usize, k: usize) -> u128 {
        if k > n {
            return 0;
        }
        self.table[n][k.min(n - k)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::FactorId;

    /// `ups` spin-up fermions, `downs` spin-down fermions and `spins`
    /// spins `1/2`, in this order: the bit of a slot is its position.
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

    /// A boson of at most `n_max` bosons.
    fn boson(n_max: usize) -> Factor {
        Factor::Boson {
            site: 0,
            orbital: 0,
            n_max,
        }
    }

    /// A spin `s2 / 2`.
    fn spin(s2: usize) -> Factor {
        Factor::Spin { site: 0, s2 }
    }

    /// The binomial coefficient `n` over `k`, by its product.
    fn binomial(n: usize, k: usize) -> u128 {
        if k > n {
            return 0;
        }
        let k = k.min(n - k);
        (1..=k).fold(1u128, |acc, i| acc * (n - k + i) as u128 / i as u128)
    }

    /// Every state of the `bits` lowest bits with the weights of the
    /// groups, ascending.
    fn states(masks: &[State], weights: &[usize], bits: u32) -> Vec<State> {
        (0..1u128 << bits)
            .filter(|&s| {
                masks
                    .iter()
                    .zip(weights)
                    .all(|(&mask, &k)| (s & mask).count_ones() as usize == k)
            })
            .collect()
    }

    /// Every state is at the position of its bits, a state of other
    /// weights or with a bit outside the groups is refused.
    fn check(ranking: &Ranking, bits: u32) {
        let expected = states(&ranking.masks, &ranking.weights, bits);
        assert_eq!(ranking.union + 1, 1 << bits);
        for (i, &s) in expected.iter().enumerate() {
            assert_eq!(ranking.rank(s), Some(i), "{s:#x}");
            assert_eq!(ranking.rank(s | (1 << 127)), None, "{s:#x}");
        }
        for s in 0..1u128 << bits {
            let inside = expected.contains(&s);
            assert_eq!(ranking.rank(s).is_some(), inside, "{s:#x}");
        }
    }

    /// Two groups of fermions and a group of spins rank as the sorted
    /// list of the states of their weights.
    #[test]
    fn the_groups_are_ranked_as_the_sorted_states() {
        let space = mixed(3, 3, 2);
        let ranges = vec![(0, 1); 8];
        let ranking = Ranking::new(&space, &ranges, &[(2, 1, 1)]).expect("ranking");
        check(&ranking, 8);
        let ranking = Ranking::new(&space, &ranges, &[(0, 0, 2)]).expect("ranking");
        check(&ranking, 8);
        let ranking = Ranking::new(&space, &ranges, &[(3, 3, 0)]).expect("ranking");
        check(&ranking, 8);
    }

    /// A boson of any number of levels, a spin above `1/2`, a slot that
    /// is not free, a number beyond its group and a list of no or of
    /// several triples give no ranking.
    #[test]
    fn what_cannot_be_ranked_gives_no_ranking() {
        let fermion = Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        };
        let space = |factor| Space::new(vec![fermion, factor]).expect("Space::new");
        let free = [(0usize, 1usize), (0, 2)];
        assert!(Ranking::new(&space(boson(2)), &free, &[(1, 0, 0)]).is_none());
        assert!(Ranking::new(&space(boson(1)), &[(0, 1), (0, 1)], &[(1, 0, 0)]).is_none());
        assert!(Ranking::new(&space(boson(1)), &[(0, 1), (1, 1)], &[(1, 0, 0)]).is_none());
        assert!(Ranking::new(&space(boson(1)), &[(0, 1), (0, 0)], &[(1, 0, 0)]).is_none());
        assert!(Ranking::new(&space(spin(2)), &free, &[(1, 0, 0)]).is_none());
        let space = mixed(2, 0, 0);
        assert!(Ranking::new(&space, &[(1, 1), (0, 1)], &[(1, 0, 0)]).is_none());
        assert!(Ranking::new(&space, &[(0, 1); 2], &[(3, 0, 0)]).is_none());
        assert!(Ranking::new(&space, &[(0, 1); 2], &[]).is_none());
        assert!(Ranking::new(&space, &[(0, 1); 2], &[(1, 0, 0), (2, 0, 0)]).is_none());
    }

    /// The groups of `from_groups` rank as the sorted list of the
    /// states, whatever their number.
    #[test]
    fn the_groups_of_occupations_are_ranked() {
        let space = mixed(6, 0, 0);
        let bit = |id: usize| 1u128 << space.bit_offset(FactorId::new(id));
        let groups = vec![
            ([0, 1, 2].map(bit).to_vec(), 2),
            ([3, 4, 5].map(bit).to_vec(), 1),
        ];
        let ranking = Ranking::from_groups(&groups);
        check(&ranking, 6);
        let groups = vec![
            (vec![bit(0), bit(4)], 1),
            (vec![bit(1)], 1),
            (vec![bit(2), bit(3), bit(5)], 2),
        ];
        let ranking = Ranking::from_groups(&groups);
        check(&ranking, 6);
    }

    /// The binomial table holds the coefficients up to `C(128, 64)`
    /// exactly and reads the symmetric ones; over all the 128 bits the
    /// position of a state is the combinatorial number system of its
    /// bits, and the top state of a group too wide for the machine word
    /// has no position.
    #[test]
    fn the_binomial_table_is_exact() {
        let all = (0..128u32).map(|b| 1u128 << b).collect();
        let ranking = Ranking::from_groups(&[(all, 64)]);
        assert_eq!(ranking.table.len(), 129);
        assert_eq!(ranking.table[128].len(), SPAN + 1);
        assert_eq!(
            ranking.choose(128, 64),
            23_951_146_041_928_082_866_135_587_776_380_551_750
        );
        assert_eq!(ranking.choose(64, 32), 1_832_624_140_942_590_534);
        assert_eq!(ranking.choose(128, 65), ranking.choose(128, 63));
        assert_eq!(ranking.choose(10, 11), 0);
        assert_eq!(ranking.choose(0, 0), 1);
        assert_eq!(ranking.rank((1u128 << 64) - 1), Some(0));
        assert_eq!(ranking.rank(1 << 64), None);
        assert_eq!(ranking.rank(!0), None);

        // fourteen of the 128 bits: the positions still fit the word
        let all = (0..128u32).map(|b| 1u128 << b).collect();
        let ranking = Ranking::from_groups(&[(all, 14)]);
        let mut noise = 0x9E37_79B9_7F4A_7C15u128;
        // fourteen distinct sites among the 128, drawn one by one
        let mut sites: Vec<u32> = (0..128).collect();
        for _ in 0..200 {
            for i in 0..14 {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                sites.swap(i, i + (noise % (128 - i) as u128) as usize);
            }
            let state = sites[..14].iter().fold(0, |s, &p| s | (1u128 << p));
            // `sum_j C(p_j, k - j)` over the set bits `p_j` from the top
            let mut expected = 0usize;
            let mut j = 0;
            for p in (0..128).rev() {
                if (state >> p) & 1 == 1 {
                    let ways = binomial(p, 14 - j);
                    expected += usize::try_from(ways).expect("fits");
                    j += 1;
                }
            }
            assert_eq!(ranking.rank(state), Some(expected), "{state:#x}");
        }
        let top = ((1u128 << 14) - 1) << 114;
        let last = binomial(128, 14) - 1;
        assert_eq!(
            ranking.rank(top),
            Some(usize::try_from(last).expect("fits"))
        );
    }
}
