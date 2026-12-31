//
// Project : RustED (风荷)
// File    : src/symmetry/su2.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the SU(2) coupled basis of the Fock sectors of a fixed
//           coupling tree
//

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, Projection};
use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Sector, Space, State};
use crate::symmetry::coupling::{Multiplet, Object, Su2Member, Su2Unit};

use crate::operators::{Elem, Expr, Term};

use crate::symmetry::coupling::{
    class_by, class_of, couple, fuse, occupations, ordering_sign, prefixes, ranks, twice_sz_of,
};

use crate::operators::spin_total_squared;

/// The coupled basis of one sector.
#[derive(Clone, Debug)]
struct SpinBlock {
    /// The sector.
    from: Sector,

    /// The member of every column.
    members: Vec<Su2Member>,

    /// The `sector.len() x members.len()` transform: the columns are
    /// the members in the Fock basis of the sector.
    transform: DenseMat,
}

/// The SU(2) coupled basis of Fock sectors.
#[derive(Clone, Debug)]
pub struct Su2 {
    /// The space of the sectors.
    space: Space,

    /// The fermion pairs, the spin-1/2 objects of the tree.
    pairs: Vec<(FactorId, FactorId)>,

    /// The coupled basis of every sector, in the given order.
    blocks: Vec<SpinBlock>,

    /// Whether the labels of the members are those of `Su2::new`, the
    /// objects coupled one by one from the left: `Su2::block` reads them
    /// so, and a basis of a free tree by `Su2::with_tree` is refused.
    pub(super) sequential: bool,
}

impl Su2 {
    /// The coupled basis of the `sectors` of `space`: the fermion
    /// `pairs` of a spin-up and a spin-down mode are the spin-1/2
    /// objects and every spin-`S` factor a spin-`S` object. The tree
    /// couples the pairs in the order they are given, then the spin
    /// factors in the order of the factors; the modes of a pair need
    /// not be adjacent. The other factors are untouched: a member is
    /// the same linear combination of the states for every occupation
    /// of them.
    ///
    /// The objects are coupled one by one. The highest weight of the
    /// total spin `S` of a multiplet `S_k` and a multiplet `j` is
    /// `|S_k, S - j> |j, j>`, made orthogonal to the members of the
    /// multiplets of larger total spin (Gram-Schmidt), and the `2S + 1`
    /// members are generated from it by the normalized `S^-`. A sector
    /// must hold every or no state of each block of states of equal
    /// pair occupations, of equal occupation of the other factors and
    /// of equal `S^z`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty or foreign sector, when a
    /// pair names a mode that is not a fermion or that lies in two pairs,
    /// when there is no spin to couple, and when a sector holds only part
    /// of a block.
    pub fn new(
        space: &Space,
        sectors: &[Sector],
        pairs: &[(FactorId, FactorId)],
    ) -> Result<Su2, Error> {
        check_sectors(space, sectors, "Su2::new")?;
        let CoupledSpins { sites, taken } = coupled_spins(space, pairs, "Su2::new")?;
        let mut objects = Vec::with_capacity(pairs.len() + sites.len());
        for &(up, down) in pairs {
            objects.push(Object::Pair {
                up: space.bit_offset(up),
                down: space.bit_offset(down),
            });
        }
        for id in sites {
            objects.push(Object::Spin {
                bit: space.bit_offset(id),
                s2: space.check_spin(id, "Su2::new")?,
                mask: (1 << space.bit_width(id)) - 1,
            });
        }
        let count = pairs.len();
        let states = sectors
            .iter()
            .flat_map(|sector| sector.states().iter().copied());
        let multiplets = couple(&objects, count, &prefixes(&objects, count, states))?;
        // the blocks of the sectors on the multiplets
        let blocks = blocks_of(
            space,
            sectors,
            &multiplets,
            &objects,
            pairs,
            &taken,
            |reference| class_of(&objects, count, reference),
            "Su2::new",
        )?;
        Ok(Su2 {
            space: space.clone(),
            pairs: pairs.to_vec(),
            blocks,
            sequential: true,
        })
    }

    /// The coupled basis of the `sectors` of `space` by the free
    /// coupling `tree` over the spin `objects`: the node `k < n` is the
    /// object `k`, `n` their number, and the node `n + k` is the fusion
    /// `tree[k] = (a, b)` of two nodes defined before it, a node being a
    /// child at most once, every object a child once; the last node is
    /// the root. The other factors are untouched, as by `Su2::new`,
    /// whose tree is `[(0, 1), (n, 2), (n + 1, 3), ...]` over its
    /// objects.
    ///
    /// Two multiplets of total spin `S_a` and `S_b` are fused as a
    /// multiplet and an object are coupled by `Su2::new`: the highest
    /// weight of the total spin `S` is `|S_a, S - S_b> |S_b, S_b>`, made
    /// orthogonal to the members of the multiplets of larger total spin,
    /// and the `2S + 1` members are generated from it by the normalized
    /// `S^-` of the objects under the two nodes. The label `tree` of a
    /// member holds the intermediate spins of the tree in its order, the
    /// root last.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an empty or foreign sector, when a
    /// pair names a mode that is not a fermion or that lies in two pairs,
    /// when a spin names a factor that is not a spin or lies in two
    /// objects, when there is no object, when a fusion names a node before
    /// it is defined or twice, couples a node with itself, or leaves an
    /// object out, and when a sector holds only part of a block.
    pub fn with_tree(
        space: &Space,
        sectors: &[Sector],
        objects: &[Su2Unit],
        tree: &[(usize, usize)],
    ) -> Result<Su2, Error> {
        check_sectors(space, sectors, "Su2::with_tree")?;
        let refuse = |what: String| Error::InvalidInput(format!("Su2::with_tree: {what}"));
        let n = objects.len();
        if n == 0 {
            return Err(refuse("there is no spin to couple".to_owned()));
        }
        if tree.len() != n - 1 {
            return Err(refuse(format!(
                "{} objects are coupled by {} fusions, {} being needed",
                n,
                tree.len(),
                n - 1
            )));
        }
        // the objects, the modes taken by the pairs and the spins, and
        // the pairs
        let mut taken = vec![false; space.n_factors()];
        let mut built = Vec::with_capacity(n);
        let mut pairs = Vec::new();
        for (k, object) in objects.iter().enumerate() {
            match *object {
                Su2Unit::Pair(up, down) => {
                    take_spin_pair(space, &mut taken, (up, down), "Su2::with_tree")?;
                    pairs.push((up, down));
                    built.push(Object::Pair {
                        up: space.bit_offset(up),
                        down: space.bit_offset(down),
                    });
                }
                Su2Unit::Spin(id) => {
                    let s2 = space
                        .check_spin(id, "Su2::with_tree")
                        .map_err(|_| refuse(format!("the object {k} is not a spin factor")))?;
                    if taken[id.index()] {
                        return Err(refuse(format!(
                            "the spin {} lies in two objects",
                            id.index()
                        )));
                    }
                    taken[id.index()] = true;
                    built.push(Object::Spin {
                        bit: space.bit_offset(id),
                        s2,
                        mask: (1 << space.bit_width(id)) - 1,
                    });
                }
            }
        }
        // the tree: a child at most once, every object a child once, so
        // that the fusions join the objects into one tree whose root is
        // the last node
        let total = 2 * n - 1;
        let mut used = vec![false; total];
        for (k, &(a, b)) in tree.iter().enumerate() {
            if a >= n + k || b >= n + k {
                return Err(refuse(format!(
                    "the fusion {k} couples a node that is not defined yet"
                )));
            }
            if a == b {
                return Err(refuse(format!(
                    "the fusion {k} couples the node {a} with itself"
                )));
            }
            for node in [a, b] {
                if used[node] {
                    return Err(refuse(format!("the node {node} is coupled twice")));
                }
                used[node] = true;
            }
        }
        // one object alone is the root, uncoupled
        for (k, &reached) in used.iter().enumerate().take(n) {
            if n > 1 && !reached {
                return Err(refuse(format!("the object {k} is not coupled")));
            }
        }
        // the objects under every node and the digit of every pair in
        // the occupation class: the digits follow the pairs alone, a
        // spin object taking none
        let mut digit = vec![0; n];
        let mut pairs_so_far = 0;
        for (k, object) in built.iter().enumerate() {
            if matches!(object, Object::Pair { .. }) {
                digit[k] = pairs_so_far;
                pairs_so_far += 1;
            }
        }
        let mut under: Vec<Vec<usize>> = (0..n).map(|k| vec![k]).collect();
        under.resize(total, Vec::new());
        for (k, &(a, b)) in tree.iter().enumerate() {
            under[n + k] = [under[a].as_slice(), under[b].as_slice()].concat();
        }
        // the bits of the spin objects, and the occupation classes of
        // the states of the sectors over every node
        let mut spin: State = 0;
        for object in &built {
            spin |= match *object {
                Object::Pair { up, down } => (1 << up) | (1 << down),
                Object::Spin { bit, mask, .. } => mask << bit,
            };
        }
        let mut allowed: Vec<HashSet<State>> = vec![HashSet::new(); total];
        for &state in sectors.iter().flat_map(|sector| sector.states().iter()) {
            let reference = state & spin;
            let mut class = vec![0 as State; total];
            for (k, object) in built.iter().enumerate() {
                if let Object::Pair { .. } = *object {
                    class[k] = State::from(object.particles(reference)) << (2 * digit[k]);
                }
            }
            for (k, &(a, b)) in tree.iter().enumerate() {
                class[n + k] = class[a] + class[b];
            }
            for node in 0..total {
                allowed[node].insert(class[node]);
            }
        }
        // the multiplets of every node, the root last
        let mut nodes: Vec<Vec<Multiplet>> = (0..total).map(|_| Vec::new()).collect();
        for (k, object) in built.iter().enumerate() {
            nodes[k] = object
                .multiplets()
                .into_iter()
                .map(|local| Multiplet {
                    class: if matches!(object, Object::Pair { .. }) {
                        State::from(local.n) << (2 * digit[k])
                    } else {
                        0
                    },
                    tree: Vec::new(),
                    s2: local.j2,
                    members: local
                        .codes
                        .iter()
                        .map(|&code| vec![(object.with_local_state(0, code), Complex::ONE)])
                        .collect(),
                })
                .collect();
        }
        for (k, &(a, b)) in tree.iter().enumerate() {
            let mut fused = Vec::new();
            for left in &nodes[a] {
                for right in &nodes[b] {
                    let class = left.class + right.class;
                    if !allowed[n + k].contains(&class) {
                        continue;
                    }
                    fused.extend(fuse(
                        &under[n + k].iter().map(|&k| built[k]).collect::<Vec<_>>(),
                        left,
                        right,
                        class,
                        "Su2::with_tree",
                    )?);
                }
            }
            nodes[n + k] = fused;
        }
        // the blocks of the sectors on the multiplets of the root
        let multiplets = &nodes[total - 1];
        let blocks = blocks_of(
            space,
            sectors,
            multiplets,
            &built,
            &pairs,
            &taken,
            |reference| class_by(&built, &digit, reference),
            "Su2::with_tree",
        )?;
        Ok(Su2 {
            space: space.clone(),
            pairs,
            blocks,
            sequential: false,
        })
    }

    /// The space of the sectors.
    pub fn space(&self) -> &Space {
        &self.space
    }

    /// The fermion pairs of a spin-up and a spin-down mode, the
    /// spin-1/2 objects of the tree in its order.
    pub fn pairs(&self) -> &[(FactorId, FactorId)] {
        &self.pairs
    }

    /// The number of sectors.
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Whether there is no sector.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// The sector `k`, in the given order.
    pub fn sector(&self, k: usize) -> &Sector {
        &self.blocks[k].from
    }

    /// The member of every column of the sector `k`.
    pub fn members(&self, k: usize) -> &[Su2Member] {
        &self.blocks[k].members
    }

    /// The projection of the sector `k` onto the coupled basis.
    pub fn projection(&self, k: usize) -> Projection {
        Projection::new(
            self.blocks[k].from.clone(),
            self.blocks[k].transform.clone(),
        )
        .expect("Su2::projection: the coupled basis has a row per state of its sector")
    }

    /// The coupled bases as projected blocks, in the given order.
    pub fn blocks(&self) -> Vec<BlockBasis> {
        (0..self.len())
            .map(|k| BlockBasis::Projected(self.projection(k)))
            .collect()
    }

    /// The number of multiplets of the total spin `s2 / 2` whose
    /// highest weight lies in a sector.
    pub fn multiplicity(&self, s2: usize) -> usize {
        let m2 = s2 as isize;
        self.blocks
            .iter()
            .flat_map(|block| &block.members)
            .filter(|member| member.s2 == s2 && member.m2 == m2)
            .count()
    }
}

/// The spin sites in factor order and the fermion modes taken by the
/// pairs. Both the coupled basis and its Casimir use these objects.
struct CoupledSpins {
    sites: Vec<FactorId>,

    taken: Vec<bool>,
}

/// Reserve both fermion modes for one spin, in either coupling tree.
fn take_spin_pair(
    space: &Space,
    taken: &mut [bool],
    (up, down): (FactorId, FactorId),
    caller: &str,
) -> Result<(), Error> {
    for id in [up, down] {
        space.check_fermion(id, caller)?;
        if taken[id.index()] {
            return Err(Error::InvalidInput(format!(
                "{caller}: the mode {} lies in two pairs",
                id.index()
            )));
        }
        taken[id.index()] = true;
    }
    Ok(())
}

fn coupled_spins(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
    caller: &str,
) -> Result<CoupledSpins, Error> {
    let mut taken = vec![false; space.n_factors()];
    for &pair in pairs {
        take_spin_pair(space, &mut taken, pair, caller)?;
    }
    let sites: Vec<_> = (0..space.n_factors())
        .map(FactorId::new)
        .filter(|&id| matches!(space.factor(id), Factor::Spin { .. }))
        .collect();
    if pairs.is_empty() && sites.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: there is no spin to couple"
        )));
    }
    Ok(CoupledSpins { sites, taken })
}

/// Total spin squared of all spin sites and the specified fermion pairs.
/// An empty or doubly occupied pair is a singlet. For distinct objects
/// the cross term is `2 Sz_i Sz_j + S_i^+ S_j^- + S_i^- S_j^+`.
pub(super) fn coupled_total_squared(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
    caller: &str,
) -> Result<Expr, Error> {
    let CoupledSpins { sites, .. } = coupled_spins(space, pairs, caller)?;
    let mut terms = Vec::new();
    for &(up, down) in pairs {
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(up)]));
        terms.push(Term::new(Complex::from(0.75), vec![Elem::Number(down)]));
        terms.push(Term::new(
            Complex::from(-1.5),
            vec![Elem::Number(up), Elem::Number(down)],
        ));
    }
    let half = Complex::from(0.5);
    for (i, &(up, down)) in pairs.iter().enumerate() {
        for &(up_j, down_j) in &pairs[i + 1..] {
            for (mode, z) in [(up, half), (down, -half)] {
                terms.push(Term::new(z, vec![Elem::Number(mode), Elem::Number(up_j)]));
                terms.push(Term::new(
                    -z,
                    vec![Elem::Number(mode), Elem::Number(down_j)],
                ));
            }
            for (a, b, c, d) in [(up, down, down_j, up_j), (down, up, up_j, down_j)] {
                terms.push(Term::new(
                    Complex::ONE,
                    vec![
                        Elem::Create(a),
                        Elem::Annihilate(b),
                        Elem::Create(c),
                        Elem::Annihilate(d),
                    ],
                ));
            }
        }
        for &site in &sites {
            terms.push(Term::new(
                Complex::ONE,
                vec![Elem::Number(up), Elem::Sz(site)],
            ));
            terms.push(Term::new(
                -Complex::ONE,
                vec![Elem::Number(down), Elem::Sz(site)],
            ));
            for (a, b, flip) in [
                (up, down, Elem::Sminus(site)),
                (down, up, Elem::Splus(site)),
            ] {
                terms.push(Term::new(
                    Complex::ONE,
                    vec![Elem::Create(a), Elem::Annihilate(b), flip],
                ));
            }
        }
    }
    let mut total = Expr::from_terms(terms);
    if !sites.is_empty() {
        total = total + spin_total_squared(space, &sites)?;
    }
    Ok(total)
}

/// Check the sectors before using any packed states for the coupling.
fn check_sectors(space: &Space, sectors: &[Sector], caller: &str) -> Result<(), Error> {
    for (k, sector) in sectors.iter().enumerate() {
        sector.check_space(space, caller)?;
        if sector.is_empty() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the sector {k} holds no state"
            )));
        }
    }
    Ok(())
}

/// The blocks of the `sectors` on the `multiplets`, as by `Su2::new`
/// and `Su2::with_tree`: the members of every class and projection
/// indexed once, then for every sector its groups of states of one
/// occupation class, of one part outside the spin `objects` and of one
/// projection, each a column of the transform; `class` gives the
/// occupation class of the reference state of a group. The messages of
/// the errors start with `caller`.
#[allow(clippy::too_many_arguments)]
fn blocks_of(
    space: &Space,
    sectors: &[Sector],
    multiplets: &[Multiplet],
    objects: &[Object],
    pairs: &[(FactorId, FactorId)],
    taken: &[bool],
    class: impl Fn(State) -> State,
    caller: &str,
) -> Result<Vec<SpinBlock>, Error> {
    let count = pairs.len();
    // the members of every class and projection
    let mut index: HashMap<(State, isize), Vec<(usize, usize)>> = HashMap::new();
    for (a, multiplet) in multiplets.iter().enumerate() {
        for (i, _) in multiplet.members.iter().enumerate() {
            let key = (multiplet.class, multiplet.s2 as isize - 2 * i as isize);
            index.entry(key).or_default().push((a, i));
        }
    }
    // the bits of the spin objects, the other bits being untouched
    let mut spin: State = 0;
    for object in objects {
        spin |= match *object {
            Object::Pair { up, down } => (1 << up) | (1 << down),
            Object::Spin { bit, mask, .. } => mask << bit,
        };
    }
    let rank = ranks(space, pairs, taken);
    let mut blocks = Vec::with_capacity(sectors.len());
    for (n, sector) in sectors.iter().enumerate() {
        // the blocks of the sector and their numbers of states
        let mut groups: BTreeMap<(State, State, isize), usize> = BTreeMap::new();
        for &state in sector.states() {
            let reference = state & spin;
            let key = (
                class(reference),
                state & !spin,
                twice_sz_of(objects, reference),
            );
            *groups.entry(key).or_default() += 1;
        }
        let mut members = Vec::new();
        let mut columns: Vec<Vec<(usize, Complex)>> = Vec::new();
        for (&(class, rest, m2), &size) in &groups {
            let list = index.get(&(class, m2)).ok_or_else(|| {
                Error::InvalidInput(format!("{caller}: no multiplet reaches the sector {n}"))
            })?;
            let mut reached: BTreeSet<State> = BTreeSet::new();
            for &(a, i) in list {
                let multiplet = &multiplets[a];
                let mut column = Vec::new();
                for &(reference, amplitude) in &multiplet.members[i] {
                    reached.insert(reference);
                    let state = reference | rest;
                    let row = sector.position(state).ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "{caller}: the sector {n} holds only part of a block"
                        ))
                    })?;
                    column.push((row, amplitude.scale(ordering_sign(space, &rank, state))));
                }
                members.push(Su2Member {
                    s2: multiplet.s2,
                    m2,
                    tree: multiplet.tree.clone(),
                    occupation: occupations(class, count),
                    rest,
                });
                columns.push(column);
            }
            if reached.len() != size {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the sector {n} holds only part of a block"
                )));
            }
        }
        let mut transform = DenseMat::zeros_shape(sector.len(), columns.len());
        for (column, entries) in columns.iter().enumerate() {
            for &(row, amplitude) in entries {
                transform.set(row, column, amplitude);
            }
        }
        blocks.push(SpinBlock {
            from: sector.clone(),
            members,
            transform,
        });
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;

    use std::f64::consts::FRAC_1_SQRT_2;

    use std::slice::from_ref;

    use fir::testing::is_close_complex;

    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Factor, Spin};
    use crate::models::Model;
    use crate::operators::{Elem, Expr, Term};

    use crate::assembly::apply_term;
    use crate::dense::eigh;
    use crate::models::hubbard_chain;

    /// The space of `n` fermion pairs and the pairs: the modes of a
    /// pair are adjacent, or all the spin-up modes come before all the
    /// spin-down modes when `apart`.
    fn space_of_pairs(n: usize, apart: bool) -> (Space, Vec<(FactorId, FactorId)>) {
        let mode = |site: usize, spin: Spin| {
            FactorId::new(if apart {
                site + n * usize::from(spin == Spin::Down)
            } else {
                2 * site + usize::from(spin == Spin::Down)
            })
        };
        let mut factors = Vec::new();
        if apart {
            for spin in [Spin::Up, Spin::Down] {
                for site in 0..n {
                    factors.push(Factor::Fermion {
                        site,
                        orbital: 0,
                        spin,
                    });
                }
            }
        } else {
            for site in 0..n {
                factors.push(Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                });
                factors.push(Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Down,
                });
            }
        }
        let pairs = (0..n)
            .map(|site| (mode(site, Spin::Up), mode(site, Spin::Down)))
            .collect();
        (Space::new(factors).expect("space"), pairs)
    }

    /// The spin-up and spin-down modes of every site of a Hubbard
    /// `chain`.
    fn pairs_of_chain(chain: &Model, sites: usize) -> Vec<(FactorId, FactorId)> {
        (0..sites)
            .map(|site| (chain.mode(site, Spin::Up), chain.mode(site, Spin::Down)))
            .collect()
    }

    /// The non-empty sectors of a fixed twice the `S^z`, ascending.
    fn sectors_of_sz(space: &Space) -> Vec<Sector> {
        (-64..=64)
            .map(Charge::Sz2)
            .filter_map(|charge| Sector::new(space, &[charge]).ok())
            .filter(|sector| !sector.is_empty())
            .collect()
    }

    /// `S^+`, `S^-` and `2 S^z` of the spin objects: elementary
    /// operators with their coefficients.
    fn ladders(space: &Space, pairs: &[(FactorId, FactorId)]) -> [Vec<(Complex, Vec<Elem>)>; 3] {
        let mut plus = Vec::new();
        let mut minus = Vec::new();
        let mut twice = Vec::new();
        for &(up, down) in pairs {
            plus.push((Complex::ONE, vec![Elem::Create(up), Elem::Annihilate(down)]));
            minus.push((Complex::ONE, vec![Elem::Create(down), Elem::Annihilate(up)]));
            twice.push((Complex::ONE, vec![Elem::Number(up)]));
            twice.push((-Complex::ONE, vec![Elem::Number(down)]));
        }
        for k in 0..space.n_factors() {
            let id = FactorId::new(k);
            if matches!(space.factor(id), Factor::Spin { .. }) {
                plus.push((Complex::ONE, vec![Elem::Splus(id)]));
                minus.push((Complex::ONE, vec![Elem::Sminus(id)]));
                twice.push((Complex::from(2.0), vec![Elem::Sz(id)]));
            }
        }
        [plus, minus, twice]
    }

    /// Twice the `S^z` of the `state`.
    fn twice_of(space: &Space, twice: &[(Complex, Vec<Elem>)], state: State) -> f64 {
        twice
            .iter()
            .filter_map(|(coefficient, ops)| {
                apply_term(space, state, ops).map(|(_, factor)| (factor * *coefficient).re)
            })
            .sum()
    }

    /// The elementary operators applied to the sparse `vector`.
    fn act<I>(
        space: &Space,
        operators: &[(Complex, Vec<Elem>)],
        vector: I,
    ) -> BTreeMap<State, Complex>
    where
        I: IntoIterator<Item = (State, Complex)>,
    {
        let mut out: BTreeMap<State, Complex> = BTreeMap::new();
        for (state, amplitude) in vector {
            for (coefficient, ops) in operators {
                if let Some((next, factor)) = apply_term(space, state, ops) {
                    *out.entry(next).or_insert(Complex::ZERO) += amplitude * factor * *coefficient;
                }
            }
        }
        out
    }

    /// `S^2 = S^- S^+ + S^z (S^z + 1)` applied to the sparse `vector`.
    fn s_squared(
        space: &Space,
        ladders: &[Vec<(Complex, Vec<Elem>)>; 3],
        vector: &[(State, Complex)],
    ) -> BTreeMap<State, Complex> {
        let mut out = act(
            space,
            &ladders[1],
            act(space, &ladders[0], vector.iter().copied()),
        );
        for &(state, amplitude) in vector {
            let twice = twice_of(space, &ladders[2], state);
            let value = twice * (twice + 2.0) / 4.0;
            *out.entry(state).or_insert(Complex::ZERO) += amplitude.scale(value);
        }
        out
    }

    /// The column `c` of the projection as a sparse vector over the
    /// states of its sector.
    fn column(projection: &Projection, c: usize) -> Vec<(State, Complex)> {
        (0..projection.len())
            .map(|row| {
                (
                    projection.sector().state(row),
                    projection.transform().get(row, c),
                )
            })
            .filter(|(_, amplitude)| amplitude.abs_sqr() > 1e-28)
            .collect()
    }

    /// Whether the value is the `expected` one.
    fn values_close(actual: Complex, expected: f64) -> bool {
        is_close_complex(actual, Complex::from(expected), 1e-13, 0.0)
    }

    /// Every transform is square and unitary.
    fn assert_unitary(coupled: &Su2) {
        for k in 0..coupled.len() {
            let projection = coupled.projection(k);
            assert_eq!(projection.len(), coupled.members(k).len());
            let product = projection
                .transform()
                .adjoint()
                .matmul(projection.transform());
            for row in 0..product.nrows() {
                for col in 0..product.ncols() {
                    assert!(values_close(product.get(row, col), f64::from(row == col)));
                }
            }
        }
    }

    /// `S^z` and `S^2` take the labelled values on every member, and
    /// `S^+` annihilates every highest weight.
    fn spin_gates(space: &Space, pairs: &[(FactorId, FactorId)], coupled: &Su2) {
        let ladders = ladders(space, pairs);
        for k in 0..coupled.len() {
            let projection = coupled.projection(k);
            for (c, member) in coupled.members(k).iter().enumerate() {
                let vector = column(&projection, c);
                // `S^z |S, M> = M |S, M>`
                for &(state, _) in &vector {
                    let twice = twice_of(space, &ladders[2], state);
                    assert!((twice - member.m2 as f64).abs() < 1e-13);
                }
                // `S^2 |S, M> = S (S + 1) |S, M>`
                let spin = member.s2 as f64 / 2.0;
                let value = spin * (spin + 1.0);
                for (state, amplitude) in s_squared(space, &ladders, &vector) {
                    let expected = vector
                        .iter()
                        .find(|&&(seen, _)| seen == state)
                        .map_or(Complex::ZERO, |&(_, a)| a.scale(value));
                    assert!((amplitude - expected).abs() < 1e-13, "member {member:?}");
                }
                // `S^+ |S, S> = 0`
                if member.m2 == member.s2 as isize {
                    for amplitude in act(space, &ladders[0], vector.iter().copied()).into_values() {
                        assert!(amplitude.abs() < 1e-13, "member {member:?}");
                    }
                }
            }
        }
    }

    /// Two spin-1/2 form a triplet and a singlet: the three members
    /// of the triplet lie in the three sectors of `S^z`, and at `M = 0`
    /// the triplet is the symmetric combination of the Fock states,
    /// the singlet the antisymmetric one.
    #[test]
    fn two_spins_half_form_a_triplet_and_a_singlet() {
        let (space, pairs) = space_of_pairs(2, false);
        let sectors = sectors_of_sz(&space);
        assert_eq!(
            sectors.iter().map(Sector::len).collect::<Vec<_>>(),
            vec![1, 4, 6, 4, 1]
        );
        let coupled = Su2::new(&space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=2)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![5, 4, 1]
        );
        // the triplet: one member in each of the sectors M = -1, 0, 1
        let triplet: Vec<Su2Member> = (0..coupled.len())
            .flat_map(|k| coupled.members(k).iter().cloned())
            .filter(|member| member.s2 == 2)
            .collect();
        assert_eq!(
            triplet.iter().map(|member| member.m2).collect::<Vec<_>>(),
            vec![-2, 0, 2]
        );
        // the sector M = 0: the singlets of an empty or a doubly
        // occupied pair, the triplet, the singlet, two more singlets
        assert_eq!(
            coupled.members(2).to_vec(),
            vec![
                Su2Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![0, 0],
                    rest: 0,
                },
                Su2Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![2, 0],
                    rest: 0,
                },
                Su2Member {
                    s2: 2,
                    m2: 0,
                    tree: vec![1],
                    occupation: vec![1, 1],
                    rest: 0,
                },
                Su2Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![1],
                    occupation: vec![1, 1],
                    rest: 0,
                },
                Su2Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![0, 2],
                    rest: 0,
                },
                Su2Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![2, 2],
                    rest: 0,
                },
            ]
        );
        // `|up_0 down_1> = 0b1001` and `|down_0 up_1> = 0b0110`
        let projection = coupled.projection(2);
        let row = |state: State| projection.sector().position(state).expect("row");
        let (up_down, down_up) = (row(0b1001), row(0b0110));
        assert!(values_close(
            projection.transform().get(up_down, 2),
            FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(down_up, 2),
            FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(up_down, 3),
            -FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(down_up, 3),
            FRAC_1_SQRT_2
        ));
        assert_unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// Three spin-1/2 form a quartet and two doublets, told apart by
    /// the spin of the first two objects, with the Clebsch-Gordan
    /// coefficients of the tree.
    #[test]
    fn three_spins_half_are_labelled_by_the_intermediate_spin() {
        let (space, pairs) = space_of_pairs(3, false);
        let sectors = sectors_of_sz(&space);
        let coupled = Su2::new(&space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=3)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![14, 14, 6, 1]
        );
        // the sector M = 1/2: the multiplets of the three singly
        // occupied pairs
        let members = coupled.members(4);
        let column_of = |s2: usize, tree: [usize; 2]| {
            members
                .iter()
                .position(|member| member.s2 == s2 && member.tree == tree)
                .expect("a multiplet of the three singly occupied pairs")
        };
        let (quartet, to_one, to_zero) = (
            column_of(3, [1, 2]),
            column_of(1, [1, 2]),
            column_of(1, [1, 0]),
        );
        // `|up up down> = 0b100101`, `|up down up> = 0b011001` and
        // `|down up up> = 0b010110`
        let projection = coupled.projection(4);
        let row = |state: State| projection.sector().position(state).expect("row");
        let (up_up_down, up_down_up, down_up_up) = (row(0b100101), row(0b011001), row(0b010110));
        let one_root_three = 1.0 / 3.0f64.sqrt();
        let one_root_six = 1.0 / 6.0f64.sqrt();
        for row in [up_up_down, up_down_up, down_up_up] {
            assert!(values_close(
                projection.transform().get(row, quartet),
                one_root_three
            ));
        }
        // `|1/2, 1/2>_{S_12 = 1} = (|up down up> + |down up up>
        // - 2 |up up down>) / sqrt 6`
        assert!(values_close(
            projection.transform().get(up_up_down, to_one),
            -2.0 * one_root_six
        ));
        assert!(values_close(
            projection.transform().get(up_down_up, to_one),
            one_root_six
        ));
        assert!(values_close(
            projection.transform().get(down_up_up, to_one),
            one_root_six
        ));
        // `|1/2, 1/2>_{S_12 = 0} = singlet_12 |up>`: the singlet is
        // antisymmetric
        assert!(values_close(
            projection.transform().get(up_up_down, to_zero),
            0.0
        ));
        assert!(values_close(
            projection.transform().get(up_down_up, to_zero),
            -FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(down_up_up, to_zero),
            FRAC_1_SQRT_2
        ));
        assert_unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// A fermion pair and a spin-1 site: a quartet of spin 3/2, two
    /// triplets and a doublet.
    #[test]
    fn a_pair_and_a_spin_one_form_four_multiplets() {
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
            Factor::Spin { site: 1, s2: 2 },
        ])
        .expect("space");
        let pairs = vec![(FactorId::new(0), FactorId::new(1))];
        let sectors = sectors_of_sz(&space);
        assert_eq!(
            sectors.iter().map(Sector::len).collect::<Vec<_>>(),
            vec![1, 2, 2, 2, 2, 2, 1]
        );
        let coupled = Su2::new(&space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=3)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 1]
        );
        // the sector M = 1/2: the quartet and the doublet of the
        // singly occupied pair
        assert_eq!(
            coupled
                .members(4)
                .iter()
                .map(|member| (member.s2, member.tree.clone()))
                .collect::<Vec<_>>(),
            vec![(3, vec![1]), (1, vec![1])]
        );
        assert_unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// Identical state bits from a different space cannot be coupled.
    #[test]
    fn both_trees_refuse_a_foreign_sector() {
        let (space, pairs) = space_of_pairs(1, false);
        let spin = Space::new(vec![Factor::Spin { site: 0, s2: 3 }]).expect("space");
        let sectors = [Sector::new(&spin, &[]).expect("sector")];
        let unit = Su2Unit::Pair(pairs[0].0, pairs[0].1);
        assert!(matches!(
            Su2::new(&space, &sectors, &pairs),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            Su2::with_tree(&space, &sectors, &[unit], &[]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A spin object of `with_tree` is checked as a mode of a pair is: a
    /// spin outside the space and a spin coupled twice are refused, not a
    /// panic on the one hand nor a basis built on the other.
    #[test]
    fn a_bad_spin_object_is_refused() {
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
            Factor::Spin { site: 1, s2: 2 },
        ])
        .expect("space");
        let sectors = sectors_of_sz(&space);
        let pair = Su2Unit::Pair(FactorId::new(0), FactorId::new(1));
        let spin = Su2Unit::Spin(FactorId::new(2));
        // the reference: the pair and the spin are coupled
        Su2::with_tree(&space, &sectors, &[pair, spin], &[(0, 1)]).expect("coupled");

        // a spin outside the space
        let outside = Su2Unit::Spin(FactorId::new(3));
        let Err(err) = Su2::with_tree(&space, &sectors, &[pair, outside], &[(0, 1)]) else {
            panic!("a spin outside the space was coupled")
        };
        let Error::InvalidInput(text) = err else {
            panic!("refused by {err:?}")
        };
        assert_eq!(text, "Su2::with_tree: the object 1 is not a spin factor");

        // the spin of the object 0 coupled again as the object 2
        let objects = [spin, pair, spin];
        let Err(err) = Su2::with_tree(&space, &sectors, &objects, &[(0, 1), (2, 3)]) else {
            panic!("a spin coupled twice was accepted")
        };
        let Error::InvalidInput(text) = err else {
            panic!("refused by {err:?}")
        };
        assert_eq!(text, "Su2::with_tree: the spin 2 lies in two objects");
    }

    /// The 4-site Hubbard chain by total spin over all the 256 states:
    /// 42 singlets, 48 doublets, 27 triplets, 8 quartets and one
    /// quintet, and the gates on every state.
    #[test]
    fn the_hubbard_chain_multiplets_are_counted() {
        let chain = hubbard_chain(4, 1.0, 4.0, 2.0).expect("chain");
        let pairs = pairs_of_chain(&chain, 4);
        let sectors = sectors_of_sz(&chain.space);
        assert_eq!(
            sectors.iter().map(Sector::len).collect::<Vec<_>>(),
            vec![1, 8, 28, 56, 70, 56, 28, 8, 1]
        );
        let coupled = Su2::new(&chain.space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=4)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![42, 48, 27, 8, 1]
        );
        assert_unitary(&coupled);
        spin_gates(&chain.space, &pairs, &coupled);
    }

    /// The half-filled 6-site chain: 175 singlets, 189 triplets, 35
    /// quintets and one septet among the 924 states.
    #[test]
    fn the_half_filled_chain_multiplets_are_counted() {
        let chain = hubbard_chain(6, 1.0, 4.0, 2.0).expect("chain");
        let pairs = pairs_of_chain(&chain, 6);
        let sectors: Vec<Sector> = (0..=6)
            .map(|n| {
                Sector::new(&chain.space, &[Charge::NUp(n), Charge::NDown(6 - n)]).expect("sector")
            })
            .collect();
        let coupled = Su2::new(&chain.space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=6)
                .step_by(2)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![175, 189, 35, 1]
        );
        assert_eq!(
            (0..coupled.len())
                .map(|k| coupled.members(k).len())
                .sum::<usize>(),
            924
        );
        assert_unitary(&coupled);
    }

    /// With all the spin-up modes before all the spin-down modes the
    /// symmetric combination of the Fock states is no longer the
    /// triplet: `S^-` of a pair then carries a sign, which the order
    /// of the modes fixes.
    #[test]
    fn modes_apart_need_the_sign_of_the_ordering() {
        let (space, pairs) = space_of_pairs(2, true);
        let sectors = sectors_of_sz(&space);
        let coupled = Su2::new(&space, &sectors, &pairs).expect("coupled basis");
        // bits `up_0, up_1, down_0, down_1`: `|up_0 down_1> = 0b1001`
        // and `|down_0 up_1> = 0b0110`
        let projection = coupled.projection(2);
        let row = |state: State| projection.sector().position(state).expect("row");
        let (up_down, down_up) = (row(0b1001), row(0b0110));
        // the triplet is antisymmetric, the singlet symmetric
        assert!(values_close(
            projection.transform().get(up_down, 2),
            FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(down_up, 2),
            -FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(up_down, 3),
            -FRAC_1_SQRT_2
        ));
        assert!(values_close(
            projection.transform().get(down_up, 3),
            -FRAC_1_SQRT_2
        ));
        assert_unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// The Heisenberg dimer `J S_0.S_1` is diagonal in the coupled
    /// basis: the triplet at `J/4`, the singlet at `-3J/4`, and the
    /// states with an empty or a doubly occupied pair at 0.
    #[test]
    fn heisenberg_dimer_is_diagonal_in_the_coupled_basis() {
        let (space, pairs) = space_of_pairs(2, false);
        let (up_0, down_0, up_1, down_1) = (
            FactorId::new(0),
            FactorId::new(1),
            FactorId::new(2),
            FactorId::new(3),
        );
        let quarter = Complex::from(0.5);
        let half = Complex::ONE;
        let h = Expr::from_terms(vec![
            Term::new(quarter, vec![Elem::Number(up_0), Elem::Number(up_1)]),
            Term::new(-quarter, vec![Elem::Number(up_0), Elem::Number(down_1)]),
            Term::new(-quarter, vec![Elem::Number(down_0), Elem::Number(up_1)]),
            Term::new(quarter, vec![Elem::Number(down_0), Elem::Number(down_1)]),
            // `S^+_0 S^-_1 / 2` and `S^-_0 S^+_1 / 2`
            Term::new(
                half,
                vec![
                    Elem::Create(down_0),
                    Elem::Create(up_1),
                    Elem::Annihilate(down_1),
                    Elem::Annihilate(up_0),
                ],
            ),
            Term::new(
                half,
                vec![
                    Elem::Create(up_0),
                    Elem::Create(down_1),
                    Elem::Annihilate(up_1),
                    Elem::Annihilate(down_0),
                ],
            ),
        ]);
        let sector = Sector::new(&space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let coupled = Su2::new(&space, from_ref(&sector), &pairs).expect("coupled basis");
        let block = BlockBasis::Projected(coupled.projection(0));
        let matrix = h
            .assemble_projected(&space, &block, &block, 0.0)
            .expect("block");
        // the doubly occupied pair, the triplet, the singlet, the
        // empty pair
        assert_eq!((matrix.nrows(), matrix.ncols()), (4, 4));
        for row in 0..4 {
            for col in 0..4 {
                let expected = match (row, col) {
                    (1, 1) => 0.5,
                    (2, 2) => -1.5,
                    _ => 0.0,
                };
                assert!(values_close(matrix.get(row, col), expected));
            }
        }
    }

    /// A pair naming a mode that is not a fermion, a mode in two
    /// pairs, a sector holding only part of a block, and a space
    /// without a spin are refused.
    #[test]
    fn a_non_fermionic_mode_a_mode_in_two_pairs_and_a_space_without_a_spin_are_refused() {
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
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Spin { site: 2, s2: 2 },
        ])
        .expect("space");
        let (up_0, down_0, up_1, down_1, site) = (
            FactorId::new(0),
            FactorId::new(1),
            FactorId::new(2),
            FactorId::new(3),
            FactorId::new(4),
        );
        let whole = Sector::new(&space, &[]).expect("sector");
        let refused = |sectors: &[Sector], pairs: &[(FactorId, FactorId)]| {
            assert!(matches!(
                Su2::new(&space, sectors, pairs),
                Err(Error::InvalidInput(_))
            ));
        };
        // a sector without a state, by its position
        let void = Sector::new(&space, &[Charge::NUp(9)]).expect("sector");
        assert!(void.is_empty());
        refused(&[whole.clone(), void], &[(up_0, down_0)]);
        refused(from_ref(&whole), &[(up_0, site)]);
        refused(from_ref(&whole), &[(up_0, down_0), (down_0, up_1)]);
        // a mode outside the space
        refused(from_ref(&whole), &[(up_0, FactorId::new(9))]);
        // the whole space is accepted
        let pairs = [(up_0, down_0), (up_1, down_1)];
        assert!(Su2::new(&space, from_ref(&whole), &pairs).is_ok());
        // with the spin-1 site the sector of one spin-up and one
        // spin-down fermion is not a union of blocks
        let cut = Sector::new(&space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        refused(from_ref(&cut), &pairs);
        // two fermion pairs: a whole block is accepted, one of the two
        // states of a block is refused
        let (two, pairs) = space_of_pairs(2, false);
        let block = Sector::new(&two, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        assert!(Su2::new(&two, from_ref(&block), &pairs).is_ok());
        let partial = Sector::from_sorted(&two, vec![0b00_01_10]);
        assert!(matches!(
            Su2::new(&two, from_ref(&partial), &pairs),
            Err(Error::InvalidInput(_))
        ));
        // no spin to couple
        let boson = Space::new(vec![Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 1,
        }])
        .expect("space");
        let vacuum = Sector::new(&boson, &[]).expect("sector");
        assert!(matches!(
            Su2::new(&boson, from_ref(&vacuum), &[]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A scrambled order of the modes: the sign of the ordering keeps
    /// every member a multiplet of the spin of the Fock space.
    #[test]
    fn a_scrambled_order_of_the_modes_keeps_every_member_a_multiplet_of_the_spin() {
        // the modes in the order up_0, up_1, down_2, down_0, up_2, down_1
        let sites = [0, 1, 2, 0, 2, 1];
        let spins = [
            Spin::Up,
            Spin::Up,
            Spin::Down,
            Spin::Down,
            Spin::Up,
            Spin::Down,
        ];
        let factors: Vec<Factor> = sites
            .iter()
            .zip(spins)
            .map(|(&site, spin)| Factor::Fermion {
                site,
                orbital: 0,
                spin,
            })
            .collect();
        let space = Space::new(factors).expect("space");
        let mode = |site: usize, spin: Spin| {
            FactorId::new(
                sites
                    .iter()
                    .zip(spins)
                    .position(|(&seen, asked)| seen == site && asked == spin)
                    .expect("the mode exists"),
            )
        };
        let pairs: Vec<(FactorId, FactorId)> = (0..3)
            .map(|site| (mode(site, Spin::Up), mode(site, Spin::Down)))
            .collect();
        let sectors = sectors_of_sz(&space);
        let coupled = Su2::new(&space, &sectors, &pairs).expect("coupled basis");
        assert_eq!(
            (0..=3)
                .map(|s2| coupled.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![14, 14, 6, 1]
        );
        assert_unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// The objects of `Su2::new` in its order: the pairs, then the spin
    /// factors of the space.
    fn objects_of_new(space: &Space, pairs: &[(FactorId, FactorId)]) -> Vec<Su2Unit> {
        let mut objects: Vec<Su2Unit> = pairs
            .iter()
            .map(|&(up, down)| Su2Unit::Pair(up, down))
            .collect();
        for k in 0..space.n_factors() {
            let id = FactorId::new(k);
            if matches!(space.factor(id), Factor::Spin { .. }) {
                objects.push(Su2Unit::Spin(id));
            }
        }
        objects
    }

    /// The tree that couples the `n` objects one by one from the left,
    /// `[(0, 1), (n, 2), (n + 1, 3), ...]`: the tree of `Su2::new`.
    fn sequential(n: usize) -> Vec<(usize, usize)> {
        (0..n - 1)
            .map(|k| if k == 0 { (0, 1) } else { (n + k - 1, k + 1) })
            .collect()
    }

    /// The Heisenberg ring `J sum_j S_j . S_{j + 1}` over the `pairs` of
    /// its sites, the modes of a pair adjacent.
    fn heisenberg_ring(pairs: &[(FactorId, FactorId)], j: f64) -> Expr {
        let sites = pairs.len();
        let quarter = Complex::from(0.25 * j);
        let half = Complex::from(0.5 * j);
        let mut terms = Vec::new();
        for (site, &(up, down)) in pairs.iter().enumerate() {
            let (next_up, next_down) = pairs[(site + 1) % sites];
            for (a, b, sign) in [
                (up, next_up, 1.0),
                (down, next_down, 1.0),
                (up, next_down, -1.0),
                (down, next_up, -1.0),
            ] {
                terms.push(Term::new(
                    quarter.scale(sign),
                    vec![Elem::Number(a), Elem::Number(b)],
                ));
            }
            // `J S^-_j S^+_{j + 1} / 2` and `J S^+_j S^-_{j + 1} / 2`
            terms.push(Term::new(
                half,
                vec![
                    Elem::Create(down),
                    Elem::Create(next_up),
                    Elem::Annihilate(next_down),
                    Elem::Annihilate(up),
                ],
            ));
            terms.push(Term::new(
                half,
                vec![
                    Elem::Create(up),
                    Elem::Create(next_down),
                    Elem::Annihilate(next_up),
                    Elem::Annihilate(down),
                ],
            ));
        }
        Expr::from_terms(terms)
    }

    /// The spectrum of `h` over the `sectors`, the operator carried into
    /// every sector by the `basis` of its blocks.
    fn spectrum(
        h: &Expr,
        space: &Space,
        sectors: &[Sector],
        basis: impl Fn(usize) -> BlockBasis,
    ) -> Vec<f64> {
        let mut levels = Vec::new();
        for (k, _) in sectors.iter().enumerate() {
            let block = basis(k);
            let matrix = h
                .assemble_projected(space, &block, &block, 0.0)
                .expect("the block");
            levels.extend(eigh(&matrix).expect("eigh").0);
        }
        levels.sort_by(f64::total_cmp);
        levels
    }

    /// The sequential tree is the tree of `Su2::new`: the same pairs,
    /// sectors and members, the transforms equal within `1e-13`. The
    /// labels differ by a mapping only: `Su2::new` keeps
    /// `S_1, ..., S_{n-1}`, the tree `S_2, ..., S_n`, the root last; the
    /// label of the tree with `S_1`, the spin of the first pair, put in
    /// front and the root taken off is the label of `Su2::new`.
    #[test]
    fn the_sequential_tree_is_the_tree_of_new() {
        let mut cases = vec![
            space_of_pairs(4, false),
            space_of_pairs(3, true),
            space_of_pairs(5, false),
        ];
        cases.push((
            Space::new(vec![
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
                Factor::Spin { site: 1, s2: 2 },
                Factor::Spin { site: 2, s2: 4 },
            ])
            .expect("space"),
            vec![(FactorId::new(0), FactorId::new(1))],
        ));
        for (space, pairs) in cases {
            let sectors = sectors_of_sz(&space);
            let by_new = Su2::new(&space, &sectors, &pairs).expect("Su2::new");
            let objects = objects_of_new(&space, &pairs);
            let n = objects.len();
            let by_tree =
                Su2::with_tree(&space, &sectors, &objects, &sequential(n)).expect("with_tree");
            assert_eq!(by_tree.pairs(), by_new.pairs());
            assert_eq!(by_tree.space(), by_new.space());
            assert_eq!(by_tree.len(), by_new.len());
            for k in 0..by_new.len() {
                let (old, new) = (by_new.members(k), by_tree.members(k));
                assert_eq!(old.len(), new.len(), "the sector {k}");
                for (a, b) in old.iter().zip(new) {
                    assert_eq!((a.s2, a.m2), (b.s2, b.m2), "{a:?} against {b:?}");
                    assert_eq!(a.occupation, b.occupation);
                    assert_eq!(a.rest, b.rest);
                    assert_eq!(a.tree.len(), n - 1);
                    assert_eq!(b.tree.len(), n - 1);
                    // the first label is the spin of the first pair: one
                    // electron a spin 1/2, none or two none
                    let first = usize::from(a.occupation[0] == 1);
                    assert_eq!(a.tree[0], first);
                    assert_eq!(b.tree[n - 2], a.s2);
                    assert_eq!(b.tree[..n - 2], a.tree[1..], "{a:?} against {b:?}");
                }
                let (old, new) = (
                    by_new.projection(k).transform().clone(),
                    by_tree.projection(k).transform().clone(),
                );
                assert_eq!(old.nrows(), new.nrows());
                for row in 0..old.nrows() {
                    for col in 0..old.ncols() {
                        let difference = (old.get(row, col) - new.get(row, col)).abs();
                        assert!(difference <= 1e-13, "the sector {k}: {difference}");
                    }
                }
            }
            assert_unitary(&by_tree);
            spin_gates(&space, &pairs, &by_tree);
        }
    }

    /// Two fermion pairs with a spin between them in the list of the
    /// objects: the digit of the occupation class is that of the pair
    /// among the pairs, not among the objects, so that the two pairs keep
    /// their own digit. The sequential tree over `[pair, spin, pair]`
    /// gives the multiplets of `Su2::new` over the same three objects: the
    /// same counts by spin, unitary, with the gates on every member.
    #[test]
    fn a_spin_between_two_pairs_keeps_the_digits_of_the_pairs() {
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
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Down,
            },
            Factor::Spin { site: 2, s2: 2 },
        ])
        .expect("space");
        let pairs = vec![
            (FactorId::new(0), FactorId::new(1)),
            (FactorId::new(2), FactorId::new(3)),
        ];
        let sectors = sectors_of_sz(&space);
        let by_new = Su2::new(&space, &sectors, &pairs).expect("Su2::new");
        // the spin between the two pairs, coupled one by one from the
        // left
        let interleaved = [
            Su2Unit::Pair(pairs[0].0, pairs[0].1),
            Su2Unit::Spin(FactorId::new(4)),
            Su2Unit::Pair(pairs[1].0, pairs[1].1),
        ];
        let by_tree =
            Su2::with_tree(&space, &sectors, &interleaved, &[(0, 1), (2, 3)]).expect("with_tree");
        assert_eq!(by_tree.len(), by_new.len());
        for s2 in 0..=5 {
            assert_eq!(
                by_tree.multiplicity(s2),
                by_new.multiplicity(s2),
                "s2 = {s2}"
            );
        }
        for k in 0..by_new.len() {
            assert_eq!(
                by_tree.members(k).len(),
                by_new.members(k).len(),
                "the sector {k}"
            );
            // the occupation of every member is that of its pairs, two
            // digits of at most two electrons each
            for member in by_tree.members(k) {
                assert_eq!(member.occupation.len(), 2, "{member:?}");
                assert!(member.occupation.iter().all(|&n| n <= 2), "{member:?}");
            }
        }
        // the multiset of the occupations of a sector is that of `Su2::new`
        for k in 0..by_new.len() {
            let mut expected: Vec<Vec<u8>> = by_new
                .members(k)
                .iter()
                .map(|member| member.occupation.clone())
                .collect();
            let mut found: Vec<Vec<u8>> = by_tree
                .members(k)
                .iter()
                .map(|member| member.occupation.clone())
                .collect();
            expected.sort();
            found.sort();
            assert_eq!(found, expected, "the sector {k}");
        }
        assert_unitary(&by_tree);
        spin_gates(&space, &pairs, &by_tree);
    }

    /// A balanced tree gives the same multiplets: four fermion pairs
    /// coupled as two pairs and then the two of them give the 42
    /// singlets, the 48 doublets, the 27 triplets, the 8 quartets and
    /// the quintet of the sequential tree, the labels the spins of the
    /// two pairs and the total spin; unitary, with the gates on every
    /// member.
    #[test]
    fn a_balanced_tree_gives_the_same_multiplets() {
        let (space, pairs) = space_of_pairs(4, false);
        let sectors = sectors_of_sz(&space);
        let objects = objects_of_new(&space, &pairs);
        let by_new = Su2::new(&space, &sectors, &pairs).expect("Su2::new");
        let balanced = Su2::with_tree(&space, &sectors, &objects, &[(0, 1), (2, 3), (4, 5)])
            .expect("with_tree");
        assert_eq!(
            (0..=4)
                .map(|s2| balanced.multiplicity(s2))
                .collect::<Vec<_>>(),
            vec![42, 48, 27, 8, 1]
        );
        for s2 in 0..=4 {
            assert_eq!(balanced.multiplicity(s2), by_new.multiplicity(s2));
        }
        for k in 0..balanced.len() {
            for member in balanced.members(k) {
                assert_eq!(member.tree.len(), 3);
                // the spins of two pairs each, from none to two
                assert!(member.tree[0] <= 2 && member.tree[1] <= 2);
                assert!(member.tree[0].abs_diff(member.tree[1]) <= member.s2);
                assert!(member.s2 <= member.tree[0] + member.tree[1]);
                assert_eq!(member.tree[2], member.s2);
            }
        }
        assert_unitary(&balanced);
        spin_gates(&space, &pairs, &balanced);
    }

    /// The Heisenberg ring of four sites has the same spectrum in the
    /// bases of two trees, and in the Fock basis: 256 levels within
    /// `1e-12` of one another.
    #[test]
    fn the_heisenberg_ring_has_one_spectrum_under_two_trees() {
        let (space, pairs) = space_of_pairs(4, false);
        let sectors = sectors_of_sz(&space);
        let objects = objects_of_new(&space, &pairs);
        let h = heisenberg_ring(&pairs, 1.0);
        let sequential = Su2::with_tree(&space, &sectors, &objects, &sequential(4))
            .expect("the sequential tree");
        let balanced = Su2::with_tree(&space, &sectors, &objects, &[(0, 1), (2, 3), (4, 5)])
            .expect("the balanced tree");
        let fock = spectrum(&h, &space, &sectors, |k| {
            BlockBasis::Fock(sectors[k].clone())
        });
        assert_eq!(fock.len(), 256);
        for coupled in [&sequential, &balanced] {
            let levels = spectrum(&h, &space, &sectors, |k| {
                BlockBasis::Projected(coupled.projection(k))
            });
            assert_eq!(levels.len(), 256);
            assert!(
                levels
                    .iter()
                    .zip(&fock)
                    .all(|(x, y)| (x - y).abs() <= 1e-12)
            );
        }
        // the singlet ground state at `- 2 J`, a triplet at `- J`
        assert!((fock[0] + 2.0).abs() <= 1e-12);
        for level in &fock[1..4] {
            assert!((level + 1.0).abs() <= 1e-12);
        }
    }

    /// A tree out of place is refused: a wrong number of fusions, a node
    /// coupled twice, an object left out, a node coupled with itself, a
    /// node before it is defined; a pair of one mode twice, a spin that
    /// is not a factor of spin, no object.
    #[test]
    fn bad_trees_are_refused() {
        let (space, pairs) = space_of_pairs(4, false);
        let sectors = sectors_of_sz(&space);
        let objects = objects_of_new(&space, &pairs);
        let refused = |objects: &[Su2Unit], tree: Vec<(usize, usize)>| {
            matches!(
                Su2::with_tree(&space, &sectors, objects, &tree),
                Err(Error::InvalidInput(_))
            )
        };
        for tree in [
            vec![],
            vec![(0, 1), (4, 4), (5, 3)],
            vec![(0, 1), (1, 2), (4, 3)],
            vec![(0, 1), (2, 3), (4, 0)],
            vec![(0, 1), (2, 2), (4, 5)],
            vec![(0, 1), (4, 5), (6, 3)],
            vec![(0, 1), (0, 2), (4, 3)],
            vec![(0, 1), (2, 3), (4, 5), (6, 6)],
        ] {
            assert!(refused(&objects, tree.clone()), "{tree:?}");
        }
        assert!(Su2::with_tree(&space, &sectors, &objects, &sequential(4)).is_ok());
        // one object alone: no fusion, a sector of every state
        let all = Sector::new(&space, &[]).expect("every state");
        let lone =
            Su2::with_tree(&space, from_ref(&all), &objects[..1], &[]).expect("one object alone");
        assert_eq!(lone.members(0).len(), 256);
        assert_unitary(&lone);
        assert!(refused(&[], vec![]));
        // the children of a fusion in the other order: legal
        assert!(Su2::with_tree(&space, &sectors, &objects, &[(0, 1), (2, 3), (5, 4)]).is_ok());
        // the objects out of place
        let (up, down) = (pairs[0].0, pairs[0].1);
        assert!(refused(
            &[Su2Unit::Pair(up, up), objects[1], objects[2], objects[3]],
            sequential(4)
        ));
        assert!(refused(
            &[Su2Unit::Spin(up), objects[1], objects[2], objects[3]],
            sequential(4)
        ));
        assert!(refused(
            &[
                Su2Unit::Pair(up, down),
                Su2Unit::Pair(down, pairs[1].0),
                objects[2],
                objects[3]
            ],
            sequential(4)
        ));
        // a mode outside the space
        assert!(refused(
            &[
                Su2Unit::Pair(up, FactorId::new(99)),
                objects[1],
                objects[2],
                objects[3]
            ],
            sequential(4)
        ));
    }
}
