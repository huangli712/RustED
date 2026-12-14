//
// Project : RustED (风荷)
// File    : src/symmetry/autopartition.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : automatic partition of Fock sectors into the invariant
//           subspaces of a Hamiltonian
//

use std::collections::HashMap;
use std::mem;

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Sector, Space, State};
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::{Elem, Expr};

use crate::ops::apply_term;

/// The options of the automatic partition.
#[derive(Clone, Default)]
pub struct PartitionOpts {
    /// The probe operators that must not break the subspaces: the
    /// states their non-zero elements connect are joined into one
    /// subspace, and a probe that moves a state out of the sectors is
    /// rejected. Their coefficients are evaluated at time 0.
    pub symmetry_breakers: Vec<Expr>,
}

/// A partition of the states of Fock sectors into subspaces.
#[derive(Clone, Debug)]
pub struct FockPartition {
    /// The space of the states.
    space: Space,

    /// The sectors whose states are partitioned, in the given order.
    sectors: Vec<Sector>,

    /// The states of the sectors, in that order.
    states: Vec<State>,

    /// The position of every state.
    place: HashMap<State, usize>,

    /// For every state, the subspace holding it.
    label: Vec<usize>,

    /// The states of every subspace, ascending; the subspaces in the
    /// order of their lowest state.
    subspaces: Vec<Vec<State>>,
}

impl FockPartition {
    /// The partition of the `states` (the states of the `sectors`, in
    /// that order) by the sets the `label` assigns them to: the sets
    /// are numbered in the order of their lowest state and must hold
    /// the states of one and the same sector each.
    fn assemble(
        space: &Space,
        sectors: &[Sector],
        states: Vec<State>,
        place: HashMap<State, usize>,
        label: Vec<usize>,
    ) -> FockPartition {
        let mut order: Vec<usize> = Vec::new();
        let mut label = label;
        for set in &mut label {
            match order.iter().position(|seen| seen == set) {
                Some(found) => *set = found,
                None => {
                    order.push(*set);
                    *set = order.len() - 1;
                }
            }
        }
        let mut subspaces = vec![Vec::new(); order.len()];
        for (&state, &set) in states.iter().zip(&label) {
            subspaces[set].push(state);
        }
        FockPartition {
            space: space.clone(),
            sectors: sectors.to_vec(),
            states,
            place,
            label,
            subspaces,
        }
    }

    /// The space of the states.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// The sectors whose states are partitioned.
    pub fn sectors(&self) -> &[Sector] {
        &self.sectors
    }

    /// Number of subspaces.
    pub fn len(&self) -> usize {
        self.subspaces.len()
    }

    /// Whether there is no subspace.
    pub fn is_empty(&self) -> bool {
        self.subspaces.is_empty()
    }

    /// The states of the subspace `k`, ascending.
    pub fn subspace(&self, k: usize) -> &[State] {
        &self.subspaces[k]
    }

    /// The number of states of every subspace.
    pub fn sizes(&self) -> Vec<usize> {
        self.subspaces.iter().map(Vec::len).collect()
    }

    /// The subspace holding the state `s`, `None` for a state outside
    /// the sectors.
    pub fn position(&self, s: State) -> Option<usize> {
        self.place.get(&s).map(|&i| self.label[i])
    }

    /// The subspaces as Fock blocks, in the order of `Self::subspace`.
    pub fn blocks(&self) -> Vec<BlockBasis> {
        self.subspaces
            .iter()
            .map(|states| BlockBasis::Fock(Sector::from_sorted(states.clone())))
            .collect()
    }
}

/// A disjoint-set forest: path halving and union by rank.
struct DisjointSets {
    /// The parent of every element, itself for a root.
    parent: Vec<usize>,

    /// The rank of every root.
    rank: Vec<usize>,
}

impl DisjointSets {
    fn new(n: usize) -> DisjointSets {
        DisjointSets {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    /// The representative of the set of `i`.
    fn find(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            let grand = self.parent[self.parent[i]];
            self.parent[i] = grand;
            i = grand;
        }
        i
    }

    /// Join the sets of `i` and `j`; whether they were apart.
    fn union(&mut self, i: usize, j: usize) -> bool {
        let (mut a, mut b) = (self.find(i), self.find(j));
        if a == b {
            return false;
        }
        if self.rank[a] < self.rank[b] {
            mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        if self.rank[a] == self.rank[b] {
            self.rank[a] += 1;
        }
        true
    }

    /// The sets of the subspaces of the `partition`.
    fn of(partition: &FockPartition) -> DisjointSets {
        let mut sets = DisjointSets::new(partition.states.len());
        for subspace in &partition.subspaces {
            let first = partition.place[&subspace[0]];
            for &state in &subspace[1..] {
                sets.union(first, partition.place[&state]);
            }
        }
        sets
    }
}

/// The states of the `sectors` in one numbering, `None` when they share
/// a state.
fn numbered(sectors: &[Sector]) -> Option<(Vec<State>, HashMap<State, usize>)> {
    let mut states = Vec::new();
    let mut place = HashMap::new();
    for sector in sectors {
        for &state in sector.states() {
            if place.insert(state, states.len()).is_some() {
                return None;
            }
            states.push(state);
        }
    }
    Some((states, place))
}

/// Phase I of the automatic partition: the connected components of the
/// states of the `sectors` of `space` under the non-zero elements at
/// time 0 of the Hamiltonian `h` and of the symmetry breakers of
/// `opts`.
///
/// # Errors
/// Returns `Error::InvalidInput` when two sectors share a state, and
/// when the Hamiltonian or a symmetry breaker moves a state out of the
/// sectors.
pub fn connected_components(
    space: &Space,
    sectors: &[Sector],
    h: &Expr,
    opts: &PartitionOpts,
) -> Result<FockPartition, Error> {
    let Some((states, place)) = numbered(sectors) else {
        return Err(Error::InvalidInput(
            "connected_components: the sectors share a state".to_owned(),
        ));
    };
    let mut sets = DisjointSets::new(states.len());
    let mut join = |op: &Expr, what: &str| -> Result<(), Error> {
        for (k, &state) in states.iter().enumerate() {
            for term in op.terms().iter() {
                let Some((next, amplitude)) = apply_term(space, state, &term.ops) else {
                    continue;
                };
                if amplitude * term.coef.at(0.0) == Complex::ZERO {
                    continue;
                }
                let to = place.get(&next).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "connected_components: {what} moves the state {state} out of the sectors"
                    ))
                })?;
                sets.union(k, *to);
            }
        }
        Ok(())
    };
    join(h, "the Hamiltonian")?;
    for breaker in &opts.symmetry_breakers {
        join(breaker, "a symmetry breaker")?;
    }
    let label: Vec<usize> = (0..states.len()).map(|k| sets.find(k)).collect();
    Ok(FockPartition::assemble(
        space, sectors, states, place, label,
    ))
}

/// The creating and the annihilating elementary operator of every
/// factor, in the order of the factors.
fn ladder_pairs(space: &Space) -> Vec<(Vec<Elem>, Vec<Elem>)> {
    (0..space.n_factors())
        .map(|k| {
            let id = FactorId::new(k);
            match space.factor(id) {
                Factor::Fermion { .. } | Factor::Boson { .. } => {
                    (vec![Elem::Create(id)], vec![Elem::Annihilate(id)])
                }
                Factor::Spin { .. } => (vec![Elem::Splus(id)], vec![Elem::Sminus(id)]),
            }
        })
        .collect()
}

/// The position of the image of every state of the `partition` under
/// the elementary operators `ops`, `usize::MAX` when the image is zero
/// or outside the sectors.
fn image(space: &Space, partition: &FockPartition, ops: &[Elem]) -> Vec<usize> {
    partition
        .states
        .iter()
        .map(|&state| match apply_term(space, state, ops) {
            Some((next, amplitude)) if amplitude != Complex::ZERO => {
                partition.place.get(&next).copied().unwrap_or(usize::MAX)
            }
            _ => usize::MAX,
        })
        .collect()
}

/// Phase II of the automatic partition, the zigzag of Seth et al.,
/// executed in turn for every elementary ladder operator (`c` and
/// `c^dag` of a fermionic or bosonic factor, `S^+` and `S^-` of a spin
/// factor): the two lists of the connections between the subspaces, one
/// for the creating and one for the annihilating operator. While a
/// creating connection is left, the first one roots a tree: the tree is
/// traversed depth-first, the connections of a subspace being taken
/// from the creating list at the even levels and from the annihilating
/// list at the odd levels, and every visited connection is removed. The
/// subspace a connection reaches at an odd level is merged with the
/// second level subspace, and at an even level with the root subspace.
/// The passes are repeated until one of them merges nothing: a pass
/// leaves the connections of the subspaces it merged, labelled as they
/// were on entry. Every ladder operator is then a block matrix with at
/// most one non-zero block in each row and in each column, and the
/// merged subspaces stay invariant under the Hamiltonian. The symmetry
/// breakers need no treatment here: phase I has already merged the
/// subspaces their elements connect.
pub fn zigzag(space: &Space, partition: FockPartition) -> FockPartition {
    // the connections of both operators of every pair
    let lists: Vec<(Vec<usize>, Vec<usize>)> = ladder_pairs(space)
        .iter()
        .map(|(creating, annihilating)| {
            (
                image(space, &partition, creating),
                image(space, &partition, annihilating),
            )
        })
        .collect();
    let mut sets = DisjointSets::of(&partition);
    // a pass leaves the connections of the subspaces it merges, labelled
    // as they were on entry: the zigzag runs again until a pass merges
    // nothing
    let mut merged = true;
    while merged {
        merged = false;
        for (creating, annihilating) in &lists {
            merged |= zigzag_pair(&mut sets, creating, annihilating);
        }
    }
    let label: Vec<usize> = (0..partition.states.len()).map(|k| sets.find(k)).collect();
    FockPartition::assemble(
        space,
        &partition.sectors,
        partition.states,
        partition.place,
        label,
    )
}

/// The zigzag for one pair of a creating and an annihilating operator:
/// `creating[i]` and `annihilating[i]` are the positions of the images
/// of the state `i`, `usize::MAX` when the image is zero or outside the
/// sectors. The connections are labelled by the subspaces as they are
/// on entry, and the subspaces merged on the way are found through any
/// state of them. Returns whether subspaces were merged.
fn zigzag_pair(sets: &mut DisjointSets, creating: &[usize], annihilating: &[usize]) -> bool {
    // the connections between the subspaces, by source subspace
    let mut up: Vec<(usize, usize)> = Vec::new();
    let mut down: Vec<(usize, usize)> = Vec::new();
    for (i, (&a, &b)) in creating.iter().zip(annihilating).enumerate() {
        if a != usize::MAX {
            up.push((sets.find(i), sets.find(a)));
        }
        if b != usize::MAX {
            down.push((sets.find(i), sets.find(b)));
        }
    }
    let mut merged = false;
    // while a creating connection is left, the first one roots a tree
    while let Some(&(root, second)) = up.first() {
        // the subspaces to visit, and whether they sit at an even level
        let mut stack = vec![(root, true)];
        while let Some((from, even)) = stack.pop() {
            // the connections of the visited subspace leave its list
            let list = if even { &mut up } else { &mut down };
            let mut reached = Vec::new();
            for &(source, target) in list.iter() {
                if source == from {
                    reached.push(target);
                }
            }
            list.retain(|&(source, _)| source != from);
            for target in reached {
                // the odd levels are merged with the second level
                // subspace, the even levels with the root subspace
                merged |= sets.union(target, if even { second } else { root });
                stack.push((target, !even));
            }
        }
    }
    merged
}

/// The automatic partition of the states of the `sectors`: the
/// connected components of phase I, merged by the zigzag of phase II.
/// The subspaces are invariant under the Hamiltonian, and every
/// elementary ladder operator has at most one non-zero block in each
/// row and in each column between them.
///
/// # Errors
/// Returns the errors of `connected_components`.
pub fn autopartition(
    space: &Space,
    sectors: &[Sector],
    h: &Expr,
    opts: &PartitionOpts,
) -> Result<FockPartition, Error> {
    Ok(zigzag(
        space,
        connected_components(space, sectors, h, opts)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeSet;

    use crate::basis::{Charge, Spin};
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::models::{KanamoriParams, Model};
    use crate::ops::Term;

    use crate::diagonalization::diagonalize;
    use crate::models::{hubbard_atom, hubbard_chain, hubbard_dimer, kanamori_cluster};
    use crate::ops::{apply_elem, occupation};

    /// The particle-number sectors of the modes of the model.
    fn particle_sectors(model: &Model) -> Vec<Sector> {
        (0..=model.space.n_factors())
            .map(|n| Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector"))
            .collect()
    }

    /// A space of `n` spinless fermionic modes.
    fn spinless(n: usize) -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..n).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|&id| Factor::Fermion {
                    site: id.index(),
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new");
        (space, ids)
    }

    /// Whether every elementary ladder operator has at most one
    /// non-zero block in each row and in each column between the
    /// subspaces of the `partition`.
    fn zigzag_holds(space: &Space, partition: &FockPartition) -> bool {
        for (creating, annihilating) in ladder_pairs(space) {
            for ops in [&creating, &annihilating] {
                let mut blocks = BTreeSet::new();
                for &state in &partition.states {
                    if let Some((next, amplitude)) = apply_term(space, state, ops) {
                        if amplitude == Complex::ZERO {
                            continue;
                        }
                        if let Some(target) = partition.position(next) {
                            let source = partition.position(state).expect("a state of the sectors");
                            blocks.insert((source, target));
                        }
                    }
                }
                let columns: BTreeSet<usize> = blocks.iter().map(|&(source, _)| source).collect();
                let rows: BTreeSet<usize> = blocks.iter().map(|&(_, target)| target).collect();
                if blocks.len() != columns.len() || blocks.len() != rows.len() {
                    return false;
                }
            }
        }
        true
    }

    /// A hopping assisted by the occupation of a fourth mode joins the
    /// two doubly occupied states it connects. The pair of that mode is
    /// treated last and merges the two singly occupied states its states
    /// reduce to, so the creation operators of the other modes end with
    /// two blocks out of the merged subspace unless the zigzag runs
    /// again.
    #[test]
    fn zigzag_runs_until_nothing_merges() {
        let (space, ids) = spinless(4);
        let assisted = Term::new(
            Complex::ONE,
            vec![
                Elem::Create(ids[2]),
                Elem::Annihilate(ids[1]),
                Elem::Project(ids[3], 1),
            ],
        );
        let h = Expr::from_terms(vec![assisted.clone(), assisted.dagger()]);
        let sectors: Vec<Sector> = [1, 2]
            .map(|n| Sector::new(&space, &[Charge::NFermion(n)]).expect("sector"))
            .to_vec();
        let opts = PartitionOpts::default();
        let first = connected_components(&space, &sectors, &h, &opts).expect("components");
        assert_eq!(first.sizes().iter().sum::<usize>(), 10);
        let partition = zigzag(&space, first);
        assert!(zigzag_holds(&space, &partition), "{:?}", partition.sizes());
        assert_eq!(partition.sizes(), [1, 2, 1, 2, 1, 1, 2]);
        // the subspaces are invariant: their spectra join into the whole one
        let model = Model {
            space,
            hamiltonian: h,
            n_orbitals: 0,
        };
        let joined = spectrum(&model, &partition.blocks());
        let whole = BlockBasis::Fock(Sector::from_sorted(
            sectors
                .iter()
                .flat_map(|sector| sector.states().iter().copied())
                .collect(),
        ));
        let reference = spectrum(&model, &[whole]);
        assert_eq!(joined.len(), reference.len());
        for (a, b) in joined.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
    }

    /// Random number-conserving Hamiltonians of five spinless modes,
    /// plain, assisted, blocked and pair hoppings: the zigzag leaves
    /// every elementary ladder operator at most one block per row and
    /// per column.
    #[test]
    fn zigzag_of_random_hoppings() {
        let (space, ids) = spinless(5);
        let opts = PartitionOpts::default();
        let mut rng = crate::testing::Rng(11);
        let pick =
            |n: usize, rng: &mut crate::testing::Rng| ((rng.next() * n as f64) as usize).min(n - 1);
        for _ in 0..500 {
            let mut h = Expr::from_terms(Vec::new());
            for _ in 0..6 {
                let kind = pick(5, &mut rng);
                let card = [2, 3, 3, 4, 5][kind];
                let mut modes = Vec::new();
                while modes.len() < card {
                    let m = pick(5, &mut rng);
                    if !modes.contains(&m) {
                        modes.push(m);
                    }
                }
                let m = &modes[..];
                let term = match kind {
                    0 => Term::new(
                        Complex::ONE,
                        vec![Elem::Create(ids[m[1]]), Elem::Annihilate(ids[m[0]])],
                    ),
                    1 => Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(ids[m[1]]),
                            Elem::Annihilate(ids[m[0]]),
                            Elem::Project(ids[m[2]], 0),
                        ],
                    ),
                    2 => Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(ids[m[1]]),
                            Elem::Annihilate(ids[m[0]]),
                            Elem::Project(ids[m[2]], 1),
                        ],
                    ),
                    3 => Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(ids[m[2]]),
                            Elem::Create(ids[m[3]]),
                            Elem::Annihilate(ids[m[1]]),
                            Elem::Annihilate(ids[m[0]]),
                        ],
                    ),
                    _ => Term::new(
                        Complex::ONE,
                        vec![
                            Elem::Create(ids[m[2]]),
                            Elem::Create(ids[m[3]]),
                            Elem::Annihilate(ids[m[1]]),
                            Elem::Annihilate(ids[m[0]]),
                            Elem::Project(ids[m[4]], 0),
                        ],
                    ),
                };
                h = h + Expr::from_terms(vec![term.clone(), term.dagger()]);
            }
            let low = pick(4, &mut rng);
            let span = 2 + pick(4, &mut rng);
            let sectors: Vec<Sector> = (low..=low + span)
                .map(|n| Sector::new(&space, &[Charge::NFermion(n)]).expect("sector"))
                .collect();
            let partition = autopartition(&space, &sectors, &h, &opts).expect("partition");
            assert!(
                zigzag_holds(&space, &partition),
                "sectors {low:?}..{}, sizes {:?}",
                low + span,
                partition.sizes()
            );
        }
    }

    /// The sorted eigenvalues of the Hamiltonian on the `blocks`.
    fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// The spin-up and spin-down occupations of the state.
    fn occupations(model: &Model, state: State) -> (usize, usize) {
        let mut up = 0;
        let mut down = 0;
        for k in 0..model.space.n_factors() {
            if let Factor::Fermion { spin, .. } = model.space.factor(FactorId::new(k)) {
                let n = occupation(&model.space, k, state);
                match spin {
                    Spin::Up => up += n,
                    Spin::Down => down += n,
                }
            }
        }
        (up, down)
    }

    /// The hard gates on the automatic partition of a model: the union
    /// of the block spectra is the full spectrum, every block lies in
    /// one spin sector, the number of blocks is between the number of
    /// spin sectors and the number of states, and every ladder operator
    /// connects a block to at most one block in either direction.
    fn gates(model: &Model, sectors: &[Sector]) -> FockPartition {
        let opts = PartitionOpts::default();
        let partition =
            autopartition(&model.space, sectors, &model.hamiltonian, &opts).expect("partition");
        let blocks = partition.blocks();
        let dim: usize = sectors.iter().map(Sector::len).sum();
        assert_eq!(blocks.iter().map(|b| b.len()).sum::<usize>(), dim);
        assert!(partition.len() >= sectors.len() && partition.len() <= dim);
        // one spin sector per block
        let mut spin_sectors = BTreeSet::new();
        for k in 0..partition.len() {
            let first = occupations(model, partition.subspace(k)[0]);
            for &state in partition.subspace(k) {
                assert_eq!(occupations(model, state), first);
                spin_sectors.insert(first);
            }
        }
        assert!(partition.len() >= spin_sectors.len());
        // the spectra
        let full = spectrum(
            model,
            &particle_sectors(model)
                .iter()
                .cloned()
                .map(BlockBasis::Fock)
                .collect::<Vec<_>>(),
        );
        let joined = spectrum(model, &blocks);
        assert_eq!(joined.len(), dim);
        for (a, b) in joined.iter().zip(&full) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        // the ladder operators connect a block to at most one block,
        // and a block is reached from at most one block
        for k in 0..model.space.n_factors() {
            let id = FactorId::new(k);
            for elem in [Elem::Annihilate(id), Elem::Create(id)] {
                let mut reached = vec![BTreeSet::new(); partition.len()];
                for source in 0..partition.len() {
                    let targets: BTreeSet<usize> = partition
                        .subspace(source)
                        .iter()
                        .filter_map(|&state| {
                            apply_elem(&model.space, state, elem)
                                .and_then(|(next, _)| partition.position(next))
                        })
                        .collect();
                    assert!(targets.len() <= 1, "block {source} under {elem:?}");
                    for target in targets {
                        reached[target].insert(source);
                    }
                }
                for (target, sources) in reached.iter().enumerate() {
                    assert!(sources.len() <= 1, "block {target} under {elem:?}");
                }
            }
        }
        partition
    }

    /// Phase I on the singly occupied Hubbard atom: two blocks, one
    /// per spin.
    #[test]
    fn hubbard_atom_singly_occupied_has_two_blocks() {
        let model = hubbard_atom(4.0, 2.0).expect("model");
        let sector = Sector::new(&model.space, &[Charge::NFermion(1)]).expect("sector");
        let partition = connected_components(
            &model.space,
            &[sector],
            &model.hamiltonian,
            &PartitionOpts::default(),
        )
        .expect("partition");
        assert_eq!(partition.sizes(), vec![1, 1]);
    }

    /// Phase I on the particle-number sectors of the 4-site chain finds
    /// the spin sectors: 25 blocks, the `(N_up, N_down)` sectors.
    #[test]
    fn phase_one_finds_the_spin_sectors() {
        let model = hubbard_chain(4, 1.0, 4.0, 2.0).expect("model");
        let sectors = particle_sectors(&model);
        let partition = connected_components(
            &model.space,
            &sectors,
            &model.hamiltonian,
            &PartitionOpts::default(),
        )
        .expect("partition");
        assert_eq!(partition.len(), 25);
        let mut found: BTreeSet<Vec<State>> = BTreeSet::new();
        for k in 0..partition.len() {
            found.insert(partition.subspace(k).to_vec());
        }
        for n_up in 0..=4 {
            for n_down in 0..=4 {
                let sector = Sector::new(&model.space, &[Charge::NUp(n_up), Charge::NDown(n_down)])
                    .expect("sector");
                assert!(found.contains(sector.states()), "({n_up}, {n_down})");
            }
        }
    }

    /// The hidden conserved quantity of the Kanamori atom: the spin-zero
    /// two-particle sector splits into two blocks although `H` connects
    /// no more states than the spin sectors do.
    #[test]
    fn kanamori_atom_has_hidden_conserved_quantities() {
        let model = kanamori_cluster(&KanamoriParams::uniform(2, 4.0, 2.0, 1.0)).expect("model");
        let sectors = particle_sectors(&model);
        let partition = gates(&model, &sectors);
        // (0,0), (1,0), (0,1), (2,0), (0,2), (2,2): one block each; (1,1): two
        let mut spin_sectors = BTreeSet::new();
        for k in 0..partition.len() {
            spin_sectors.insert(occupations(&model, partition.subspace(k)[0]));
        }
        assert_eq!(spin_sectors.len(), 9);
        assert!(partition.len() > 9);
    }

    /// The hard gates hold on the Hubbard models and on the Kanamori
    /// clusters.
    #[test]
    fn gates_hold_on_small_models() {
        let models = [
            hubbard_atom(4.0, 2.0).expect("model"),
            hubbard_dimer(1.0, 4.0, 2.0).expect("model"),
            hubbard_chain(4, 1.0, 4.0, 2.0).expect("model"),
            hubbard_chain(5, 1.0, 4.0, 2.0).expect("model"),
            kanamori_cluster(&KanamoriParams::uniform(2, 4.0, 2.0, 1.0)).expect("model"),
            kanamori_cluster(&KanamoriParams::uniform(3, 4.0, 2.0, 1.0)).expect("model"),
        ];
        for model in &models {
            gates(model, &particle_sectors(model));
        }
    }

    /// A symmetry breaker joins the states it connects, and one that
    /// changes the fixed quantum numbers is rejected.
    #[test]
    fn symmetry_breakers() {
        let model = hubbard_atom(4.0, 2.0).expect("model");
        let (up, down) = (model.mode(0, Spin::Up), model.mode(0, Spin::Down));
        let flip = Expr::from_terms(vec![
            Term::new(Complex::ONE, vec![Elem::Create(down), Elem::Annihilate(up)]),
            Term::new(Complex::ONE, vec![Elem::Create(up), Elem::Annihilate(down)]),
        ]);
        let sectors = particle_sectors(&model);
        let plain = autopartition(
            &model.space,
            &sectors,
            &model.hamiltonian,
            &PartitionOpts::default(),
        )
        .expect("partition");
        assert_eq!(plain.sizes(), vec![1, 1, 1, 1]);
        let opts = PartitionOpts {
            symmetry_breakers: vec![flip.clone()],
        };
        let joined =
            autopartition(&model.space, &sectors, &model.hamiltonian, &opts).expect("partition");
        assert_eq!(joined.sizes(), vec![1, 2, 1]);
        // the singly occupied spin-zero... the spin-flip leaves the (1, 0) sector
        let sector =
            Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(0)]).expect("sector");
        let err = connected_components(&model.space, &[sector], &model.hamiltonian, &opts)
            .expect_err("a breaker that breaks the fixed quantum numbers");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The zigzag merges the blocks a ladder operator would split. On
    /// three modes with the conditional hopping `n_2 c^dag_1 c_0`:
    /// phase I joins 0101 and 0110 only. The tree of the pair
    /// `(c^dag_2, c_2)` rooted at 0001 goes through that block down to
    /// 0001 and 0010, which are merged at the even level; the state
    /// 0100 stays apart, as no ladder operator connects two blocks in
    /// either direction afterwards.
    #[test]
    fn zigzag_merges_conflicting_blocks() {
        let space = space_of_three_modes();
        let conditional = Expr::from_terms(vec![
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(1)),
                    Elem::Annihilate(FactorId::new(0)),
                    Elem::Number(FactorId::new(2)),
                ],
            ),
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(0)),
                    Elem::Annihilate(FactorId::new(1)),
                    Elem::Number(FactorId::new(2)),
                ],
            ),
        ]);
        let sectors: Vec<Sector> = (1..=2)
            .map(|n| Sector::new(&space, &[Charge::NFermion(n)]).expect("sector"))
            .collect();
        let first = connected_components(&space, &sectors, &conditional, &PartitionOpts::default())
            .expect("phase one");
        assert_eq!(first.sizes(), vec![1, 1, 1, 1, 2]);
        let closed = zigzag(&space, first);
        assert_eq!(closed.sizes(), vec![2, 1, 1, 2]);
        // the merged blocks stay invariant under the Hamiltonian
        let spectrum = |blocks: &[BlockBasis]| {
            let diagonalized = diagonalize(&conditional, &space, blocks, &DiagOpts::default())
                .expect("diagonalize");
            let mut all: Vec<f64> = diagonalized
                .blocks()
                .iter()
                .flat_map(|block| block.evals.iter().copied())
                .collect();
            all.sort_by(f64::total_cmp);
            all
        };
        let fock: Vec<BlockBasis> = sectors.iter().cloned().map(BlockBasis::Fock).collect();
        assert_eq!(spectrum(&closed.blocks()), spectrum(&fock));
    }

    /// A space of three fermionic modes.
    fn space_of_three_modes() -> Space {
        Space::new(
            (0..3)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }
}
