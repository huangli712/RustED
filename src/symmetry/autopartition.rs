//
// Project : RustED (风荷)
// File    : src/symmetry/autopartition.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : automatic partition of Fock sectors into the invariant
//           subspaces of a Hamiltonian
//

use std::collections::{BTreeSet, HashMap};
use std::mem;

use crate::basis::{BlockBasis, Factor, FactorId, Sector, Space, State};
use crate::complex::Complex;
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
pub struct Partition {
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

impl Partition {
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
    ) -> Partition {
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
        Partition {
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
            .map(|states| BlockBasis::Fock(Sector::from_states(states.clone())))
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

    /// Join the sets of `i` and `j`.
    fn union(&mut self, i: usize, j: usize) {
        let (mut a, mut b) = (self.find(i), self.find(j));
        if a == b {
            return;
        }
        if self.rank[a] < self.rank[b] {
            mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        if self.rank[a] == self.rank[b] {
            self.rank[a] += 1;
        }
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
) -> Result<Partition, Error> {
    let Some((states, place)) = numbered(sectors) else {
        return Err(Error::InvalidInput(
            "connected_components: the sectors share a state".to_owned(),
        ));
    };
    let mut sets = DisjointSets::new(states.len());
    let mut join = |op: &Expr, what: &str| -> Result<(), Error> {
        for (k, &state) in states.iter().enumerate() {
            for term in &op.terms {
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
    Ok(Partition::assemble(space, sectors, states, place, label))
}

/// Phase II of the automatic partition, the zigzag: every elementary
/// ladder operator (`c` and `c^dag` of a fermionic or bosonic factor,
/// `S^+` and `S^-` of a spin factor) and every term of the symmetry
/// breakers must map each subspace into at most one subspace. The
/// subspaces reached from one and the same subspace are merged, and
/// the sweep is repeated until nothing changes. The merged subspaces
/// stay invariant under the Hamiltonian.
pub fn zigzag(space: &Space, partition: Partition, opts: &PartitionOpts) -> Partition {
    // the operators whose terms must map a subspace into one subspace
    let mut operators: Vec<(Vec<Elem>, Complex)> = Vec::new();
    for k in 0..space.n_factors() {
        let id = FactorId::new(k);
        match space.factor(id) {
            Factor::Fermion { .. } | Factor::Boson { .. } => {
                operators.push((vec![Elem::Annihilate(id)], Complex::ONE));
                operators.push((vec![Elem::Create(id)], Complex::ONE));
            }
            Factor::Spin { .. } => {
                operators.push((vec![Elem::Splus(id)], Complex::ONE));
                operators.push((vec![Elem::Sminus(id)], Complex::ONE));
            }
        }
    }
    operators.extend(
        opts.symmetry_breakers
            .iter()
            .flat_map(|op| op.terms.iter())
            .map(|term| (term.ops.clone(), term.coef.at(0.0))),
    );
    // the position of the image of every state under every operator,
    // `usize::MAX` when the image is zero or outside the sectors
    let images: Vec<Vec<usize>> = operators
        .iter()
        .map(|(ops, coef)| {
            partition
                .states
                .iter()
                .map(|&state| match apply_term(space, state, ops) {
                    Some((next, amplitude)) if amplitude * *coef != Complex::ZERO => {
                        partition.place.get(&next).copied().unwrap_or(usize::MAX)
                    }
                    _ => usize::MAX,
                })
                .collect()
        })
        .collect();
    let mut label = partition.label;
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); partition.subspaces.len()];
    for (k, &set) in label.iter().enumerate() {
        members[set].push(k);
    }
    loop {
        let mut merged = false;
        for image in &images {
            for source in 0..members.len() {
                let targets: BTreeSet<usize> = members[source]
                    .iter()
                    .filter(|&&k| image[k] != usize::MAX)
                    .map(|&k| label[image[k]])
                    .collect();
                let Some(&kept) = targets.first() else {
                    continue;
                };
                for other in targets {
                    if other == kept {
                        continue;
                    }
                    for &k in &members[other] {
                        label[k] = kept;
                    }
                    let moved = mem::take(&mut members[other]);
                    members[kept].extend(moved);
                    merged = true;
                }
            }
        }
        if !merged {
            break;
        }
    }
    Partition::assemble(
        space,
        &partition.sectors,
        partition.states,
        partition.place,
        label,
    )
}

/// The automatic partition of the states of the `sectors`: the
/// connected components of phase I, closed by the zigzag of phase II.
/// The subspaces are invariant under the Hamiltonian, and the
/// elementary ladder operators map each of them into at most one of
/// them.
///
/// # Errors
/// Returns the errors of `connected_components`.
pub fn autopartition(
    space: &Space,
    sectors: &[Sector],
    h: &Expr,
    opts: &PartitionOpts,
) -> Result<Partition, Error> {
    Ok(zigzag(
        space,
        connected_components(space, sectors, h, opts)?,
        opts,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Spin};
    use crate::models::{KanamoriParams, Model};
    use crate::ops::{Elem, Term};
    use crate::spectrum::{DiagOpts, Diagonalized};

    use crate::models::{hubbard_atom, hubbard_chain, hubbard_dimer, kanamori_cluster};
    use crate::ops::{apply_elem, occupation};
    use crate::spectrum::diagonalize;

    /// The particle-number sectors of the modes of the model.
    fn particle_sectors(model: &Model) -> Vec<Sector> {
        (0..=model.space.n_factors())
            .map(|n| Sector::new(&model.space, &[Charge::NFermion(n)]).expect("sector"))
            .collect()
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
            .blocks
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
    /// maps a block into at most one block.
    fn gates(model: &Model, sectors: &[Sector]) -> Partition {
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
        // the ladder operators map a block into at most one block
        for k in 0..model.space.n_factors() {
            let id = FactorId::new(k);
            for elem in [Elem::Annihilate(id), Elem::Create(id)] {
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
    /// phase I joins 0101 and 0110 only, and the annihilation `c_2`
    /// maps that block onto 0001 and 0010, which phase I left apart.
    /// They are merged; the state 0100 stays apart, as no ladder
    /// operator reaches two blocks from the merged block or the block
    /// {0011}.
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
        let closed = zigzag(&space, first, &PartitionOpts::default());
        assert_eq!(closed.sizes(), vec![2, 1, 1, 2]);
        // the merged blocks stay invariant under the Hamiltonian
        let spectrum = |blocks: &[BlockBasis]| {
            let diagonalized = diagonalize(&conditional, &space, blocks, &DiagOpts::default())
                .expect("diagonalize");
            let mut all: Vec<f64> = diagonalized
                .blocks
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
