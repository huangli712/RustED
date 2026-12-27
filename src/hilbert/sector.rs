//
// Project : RustED (风荷)
// File    : src/hilbert/sector.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the occupation-number sectors of fixed charges
//

use std::sync::Arc;

use crate::error::Error;
use crate::hilbert::{Charge, Factor, FactorId, Ranking, Space, State};

use crate::hilbert::charge::{states_by_charges, states_by_fermion_parity};
use crate::hilbert::occupation::states_by_occupations;

/// The occupation-number sector of a space with fixed charges, its
/// states strictly ascending.
#[derive(Clone, Debug)]
pub struct Sector {
    /// The factors in identifier order, shared with the originating space.
    factors: Arc<[Factor]>,

    /// The states of the sector, ascending.
    states: Vec<State>,

    /// The positions of the states from their bits, when the sector is
    /// one of fixed numbers of set bits in groups of one-bit slots and
    /// the charges fix these numbers; `None` when the positions come
    /// from the list of the states by the binary search.
    ranking: Option<Ranking>,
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
        let (states, ranking) = states_by_charges(space, charges)?;
        Ok(Sector {
            factors: Arc::clone(&space.factors),
            states,
            ranking,
        })
    }

    /// State bits are meaningful only with the same factors in the same order.
    pub(crate) fn check_space(&self, space: &Space, caller: &str) -> Result<(), Error> {
        if self.factors != space.factors {
            return Err(Error::InvalidInput(format!(
                "{caller}: the sector belongs to a different space"
            )));
        }
        Ok(())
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
    /// exceed the budget of 2 GiB.
    pub fn fermion_parity(space: &Space, even: bool) -> Result<Sector, Error> {
        Ok(Sector::from_sorted(
            space,
            states_by_fermion_parity(space, even)?,
        ))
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
            factors: Arc::clone(&space.factors),
            states,
            ranking: None,
        })
    }

    /// The sector of `space` in which every group of `groups` holds its
    /// number of fermions: the states with `k_g` fermions among the
    /// modes of the group `g`. The factors that are no fermions, the
    /// bosons and the spins, lie in no group and are free: every level of
    /// theirs belongs to the sector. The position of a state comes from
    /// a table unless a factor is free, then from the list of the states.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode outside the space, a
    /// mode that is not a fermion, a fermion in two groups or in none, or
    /// a number of fermions beyond the size of its group,
    /// `Error::DimensionOverflow` when the number of states does not fit
    /// the machine word, and `Error::CapacityExceeded` when the state
    /// list would exceed the budget of 2 GiB.
    pub fn from_occupations(
        space: &Space,
        groups: &[(&[FactorId], usize)],
    ) -> Result<Sector, Error> {
        let (states, ranking) = states_by_occupations(space, groups)?;
        let mut sector = Sector::from_sorted(space, states);
        sector.ranking = ranking;
        Ok(sector)
    }

    /// Sort and deduplicate states already known to belong to `space`.
    pub(crate) fn from_sorted(space: &Space, mut states: Vec<State>) -> Sector {
        states.sort_unstable();
        states.dedup();
        Sector {
            factors: Arc::clone(&space.factors),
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

impl PartialEq for Sector {
    fn eq(&self, other: &Self) -> bool {
        self.factors == other.factors && self.states == other.states
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;

    use crate::blocks::BlockBasis;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::Spin;
    use crate::operators::{Elem, Expr, Term};

    use crate::assembly::apply_term;
    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_chain;
    use crate::testing::{mixed, space, spin_up_fermions};

    /// Identical bits can stand for a fermion or a local spin. A new
    /// space with the same factors, on the other hand, is compatible.
    #[test]
    fn sector_identity_includes_the_factor_layout() {
        let fermion = spin_up_fermions(1);
        let spin = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("spin");
        let original = Sector::new(&fermion, &[]).expect("sector");
        let other = Sector::new(&spin, &[]).expect("spin sector");
        let rebuilt = Sector::from_states(&spin_up_fermions(1), vec![1, 0]).expect("states");
        assert_eq!(original.states(), other.states());
        assert_eq!(original, rebuilt);
        assert_ne!(original, other);
        let identity = Expr::new(Complex::ONE, Vec::new());
        for (from, to) in [(&other, &original), (&original, &other)] {
            assert!(matches!(
                identity.transitions(&fermion, from, to, 0.0),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The constrained one-particle space `{01, 10}` of two modes: the
    /// hopping maps it onto itself and its terms summed by column are
    /// the transition table, the spectrum on it is that of the dense
    /// 2x2 matrix, and `c_0 + c_0^dag` leaves it twice.
    #[test]
    fn the_constrained_space_of_two_modes() {
        let space = spin_up_fermions(2);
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
        let mut hand = DenseMat::zeros(2);
        for (col, &state) in sector.states().iter().enumerate() {
            for term in hop.terms().iter() {
                let Some((target, amplitude)) = apply_term(&space, state, &term.ops) else {
                    continue;
                };
                let row = sector.position(target).expect("inside the sector");
                let value = hand.get(row, col) + term.coef.at(0.0) * amplitude;
                hand.set(row, col, value);
            }
        }
        let dense = hop.assemble(&space, &sector, &sector, 0.0).expect("block");
        assert_eq!(dense.as_slice(), hand.as_slice());
        assert_eq!(table.len(), 2);

        // the spectrum is that of the dense matrix: `-t` and `+t`
        let blocks = [BlockBasis::Fock(sector.clone())];
        let diag = diagonalize(&hop, &space, &blocks, &DiagonalizationOpts::default())
            .expect("diagonalize");
        assert_eq!(diag.blocks()[0].evals.len(), 2);
        assert!((diag.blocks()[0].evals[0] + t).abs() <= 1e-14);
        assert!((diag.blocks()[0].evals[1] - t).abs() <= 1e-14);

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
        let three = spin_up_fermions(3);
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
        let space = spin_up_fermions(2);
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

    /// A chain of `sites` spins `1/2`.
    fn spin_chain(sites: usize) -> Space {
        let factors: Vec<Factor> = (0..sites)
            .map(|site| Factor::Spin { site, s2: 1 })
            .collect();
        Space::new(factors).expect("Space::new")
    }

    /// Sectors whose states are ranked from their bits: a spin chain, a
    /// Hubbard chain with the bits of the two spins interleaved, a
    /// spinless chain, and two mixed spaces.
    fn ranked() -> Vec<(Space, Vec<Charge>)> {
        vec![
            (spin_chain(8), vec![Charge::Sz2(0)]),
            (
                hubbard_chain(6, 1.0, 4.0, 2.0).expect("chain").space,
                vec![Charge::NUp(3), Charge::NDown(3)],
            ),
            (spin_up_fermions(8), vec![Charge::NFermion(4)]),
            (mixed(4, 4, 0), vec![Charge::NFermion(3), Charge::NUp(2)]),
            (mixed(3, 2, 1), vec![Charge::NUp(2), Charge::Sz2(0)]),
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
                vec![Charge::NFermion(1), Charge::Sz2(1)],
            ),
            (mixed(4, 4, 0), vec![Charge::NFermion(4)]),
            (mixed(2, 2, 1), vec![Charge::NUp(1)]),
            (spin_up_fermions(4), vec![]),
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
        let space = spin_up_fermions(4);
        let listed = Sector::from_states(&space, vec![0b0101, 0b1010]).expect("sector");
        assert!(listed.ranking.is_none());
        for (i, &s) in listed.states().iter().enumerate() {
            assert_eq!(listed.position(s), Some(i));
        }
        assert_eq!(listed.position(0b1001), None);
        let sorted = Sector::from_sorted(&space, vec![0b0011, 0b0101, 0b0110, 0b0110]);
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
        let sector = Sector::new(&space, &[Charge::Sz2(0)]).expect("sector");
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
