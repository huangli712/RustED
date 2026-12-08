//
// Project : RustED (风荷)
// File    : src/symmetry/su2/basis.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the SU(2) coupled basis of the Fock sectors of a fixed
//           coupling tree
//

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::basis::{BlockBasis, Factor, FactorId, Projection, Sector, Space, State};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

/// The amplitudes whose squared norm falls below this value are
/// dropped.
const PRUNED: f64 = 1e-30;

/// A spin object of the coupling tree.
#[derive(Clone, Copy)]
enum Object {
    /// The spin-1/2 made of the spin-up and the spin-down mode, at
    /// their bit offsets: the local states are `0: |0>`, `1: |up>`,
    /// `2: |down>` and `3: |up down>`.
    Pair { up: u32, down: u32 },

    /// The factor of spin `s2 / 2` at its bit offset: the local state
    /// is its value `0..=s2`, the projection being `value - s2 / 2`.
    Spin { bit: u32, s2: usize, mask: State },
}

impl Object {
    /// The multiplets of the object.
    fn multiplets(&self) -> Vec<Local> {
        match *self {
            Object::Pair { .. } => vec![
                Local {
                    j2: 0,
                    n: 0,
                    codes: vec![0],
                },
                Local {
                    j2: 1,
                    n: 1,
                    codes: vec![1, 2],
                },
                Local {
                    j2: 0,
                    n: 2,
                    codes: vec![3],
                },
            ],
            Object::Spin { s2, .. } => vec![Local {
                j2: s2,
                n: 0,
                codes: (0..=s2 as u8).rev().collect(),
            }],
        }
    }

    /// The local state of the object in the `state`.
    fn get(&self, state: State) -> u8 {
        match *self {
            Object::Pair { up, down } => (((state >> up) & 1) | (((state >> down) & 1) << 1)) as u8,
            Object::Spin { bit, mask, .. } => ((state >> bit) & mask) as u8,
        }
    }

    /// The `state` with the local state of the object set to `code`.
    fn with(&self, state: State, code: u8) -> State {
        match *self {
            Object::Pair { up, down } => {
                state | (State::from(code & 1) << up) | (State::from(code >> 1) << down)
            }
            Object::Spin { bit, .. } => state | (State::from(code) << bit),
        }
    }

    /// `S^-` of the object on the `state`: the lowered state and the
    /// amplitude, `None` when the local state is the lowest.
    fn lower(&self, state: State) -> Option<(State, f64)> {
        match *self {
            Object::Pair { up, down } if self.get(state) == 1 => {
                Some((state ^ (1 << up) ^ (1 << down), 1.0))
            }
            Object::Spin { bit, s2, .. } => {
                let value = usize::from(self.get(state));
                (value > 0).then(|| {
                    (
                        state - (1 << bit),
                        ((value * (s2 - value + 1)) as f64).sqrt(),
                    )
                })
            }
            _ => None,
        }
    }

    /// The number of fermions of the object in the `state`.
    fn particles(&self, state: State) -> u8 {
        match *self {
            Object::Pair { up, down } => (((state >> up) & 1) + ((state >> down) & 1)) as u8,
            Object::Spin { .. } => 0,
        }
    }

    /// Twice the `S^z` of the object in the `state`.
    fn twice_sz(&self, state: State) -> isize {
        match *self {
            Object::Pair { up, down } => {
                ((state >> up) & 1) as isize - ((state >> down) & 1) as isize
            }
            Object::Spin { s2, .. } => 2 * usize::from(self.get(state)) as isize - s2 as isize,
        }
    }
}

/// A member `|S, M, alpha>` of the coupled basis of the fixed coupling
/// tree, which couples the spin objects one by one: the fermion pairs
/// in the order they are given, then the spin-`S` factors. The label
/// `alpha` is the list of the intermediate total spins of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    /// Twice the total spin `S`.
    pub s2: usize,

    /// Twice the projection `M`.
    pub m2: isize,

    /// Twice the intermediate total spins `S_1, ..., S_{n-1}`, the
    /// spin of the first `k` objects for `k < n`.
    pub tree: Vec<usize>,

    /// The number of fermions of every pair.
    pub occupation: Vec<u8>,

    /// The bits of the factors that are not spin objects, the same for
    /// every state the member is made of.
    pub rest: State,
}

/// The coupled basis of one sector.
#[derive(Clone, Debug)]
struct Block {
    /// The sector.
    from: Sector,

    /// The member of every column.
    members: Vec<Member>,

    /// The `sector.len() x members.len()` transform: the columns are
    /// the members in the Fock basis of the sector.
    transform: Matrix,
}

/// A multiplet of one object.
struct Local {
    /// Twice its spin.
    j2: usize,

    /// The number of fermions it holds.
    n: u8,

    /// Its local states by descending projection.
    codes: Vec<u8>,
}

/// A multiplet of the first `k` objects, coupled by the tree.
struct Multiplet {
    /// The occupations `n_i` of the fermion pairs among them, `n_i 4^i`.
    class: State,

    /// Twice the intermediate total spins `S_1, ..., S_{k-1}`.
    tree: Vec<usize>,

    /// Twice the total spin `S_k`.
    s2: usize,

    /// The members by descending projection, the index `i` holding
    /// `2M = S_k - 2i`, as sparse vectors of the reference states.
    members: Vec<Vec<(State, Complex)>>,
}

/// The SU(2) coupled basis of Fock sectors.
#[derive(Clone, Debug)]
pub struct Su2 {
    /// The space of the sectors.
    space: Space,

    /// The fermion pairs, the spin-1/2 objects of the tree.
    pairs: Vec<(FactorId, FactorId)>,

    /// The coupled basis of every sector, in the given order.
    blocks: Vec<Block>,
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
    /// Returns `Error::InvalidInput` when a pair names a mode that is
    /// not a fermion or that lies in two pairs, when there is no spin
    /// to couple, and when a sector holds only part of a block.
    pub fn new(
        space: &Space,
        sectors: &[Sector],
        pairs: &[(FactorId, FactorId)],
    ) -> Result<Su2, Error> {
        let (objects, taken) = objects_of(space, pairs)?;
        let count = pairs.len();
        let states = sectors
            .iter()
            .flat_map(|sector| sector.states().iter().copied());
        let multiplets = couple(&objects, count, &prefixes(&objects, count, states))?;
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
        for object in &objects {
            spin |= match *object {
                Object::Pair { up, down } => (1 << up) | (1 << down),
                Object::Spin { bit, mask, .. } => mask << bit,
            };
        }
        let rank = ranks(space, pairs, &taken);
        let mut blocks = Vec::with_capacity(sectors.len());
        for (n, sector) in sectors.iter().enumerate() {
            // the blocks of the sector and their numbers of states
            let mut groups: BTreeMap<(State, State, isize), usize> = BTreeMap::new();
            for &state in sector.states() {
                let reference = state & spin;
                let class = class_of(&objects, count, reference);
                let key = (class, state & !spin, twice_sz_of(&objects, reference));
                *groups.entry(key).or_default() += 1;
            }
            let mut members = Vec::new();
            let mut columns: Vec<Vec<(usize, Complex)>> = Vec::new();
            for (&(class, rest, m2), &size) in &groups {
                let list = index.get(&(class, m2)).ok_or_else(|| {
                    Error::InvalidInput(format!("Su2::new: no multiplet reaches the sector {n}"))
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
                                "Su2::new: the sector {n} holds only part of a block"
                            ))
                        })?;
                        column.push((row, amplitude.scale(ordering_sign(space, &rank, state))));
                    }
                    members.push(Member {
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
                        "Su2::new: the sector {n} holds only part of a block"
                    )));
                }
            }
            let mut transform = Matrix::zeros_shape(sector.len(), columns.len());
            for (column, entries) in columns.iter().enumerate() {
                for &(row, amplitude) in entries {
                    transform.set(row, column, amplitude);
                }
            }
            blocks.push(Block {
                from: sector.clone(),
                members,
                transform,
            });
        }
        Ok(Su2 {
            space: space.clone(),
            pairs: pairs.to_vec(),
            blocks,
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
    pub fn members(&self, k: usize) -> &[Member] {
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

/// The spin objects of the `pairs` and of the spin factors of the
/// `space`, the pairs first; whether every mode lies in a pair.
fn objects_of(
    space: &Space,
    pairs: &[(FactorId, FactorId)],
) -> Result<(Vec<Object>, Vec<bool>), Error> {
    let mut taken = vec![false; space.n_factors()];
    let mut objects = Vec::new();
    for &(up, down) in pairs {
        for id in [up, down] {
            if !matches!(space.factor(id), Factor::Fermion { .. }) {
                return Err(Error::InvalidInput(format!(
                    "Su2::new: the mode {} of a pair is not a fermion",
                    id.index()
                )));
            }
            if taken[id.index()] {
                return Err(Error::InvalidInput(format!(
                    "Su2::new: the mode {} lies in two pairs",
                    id.index()
                )));
            }
            taken[id.index()] = true;
        }
        objects.push(Object::Pair {
            up: space.bit_offset(up),
            down: space.bit_offset(down),
        });
    }
    for k in 0..space.n_factors() {
        let id = FactorId::new(k);
        if let Factor::Spin { s2, .. } = space.factor(id) {
            objects.push(Object::Spin {
                bit: space.bit_offset(id),
                s2: *s2,
                mask: (1 << space.bit_width(id)) - 1,
            });
        }
    }
    if objects.is_empty() {
        return Err(Error::InvalidInput(
            "Su2::new: there is no spin to couple".to_owned(),
        ));
    }
    Ok((objects, taken))
}

/// The position of every mode in the order with the modes of the pairs
/// adjacent, the other fermions behind.
fn ranks(space: &Space, pairs: &[(FactorId, FactorId)], taken: &[bool]) -> Vec<usize> {
    let mut rank = vec![0; space.n_factors()];
    let mut next = 0;
    for &(up, down) in pairs {
        rank[up.index()] = next;
        rank[down.index()] = next + 1;
        next += 2;
    }
    for k in 0..space.n_factors() {
        let id = FactorId::new(k);
        if !taken[k] && matches!(space.factor(id), Factor::Fermion { .. }) {
            rank[k] = next;
            next += 1;
        }
    }
    rank
}

/// The sign that turns a Fock state of the order of the factors into
/// the same state with the modes of every pair adjacent, the order in
/// which `S^-` of a pair maps `|up>` onto `|down>` without a sign: the
/// parity of the inversions between the two orders among the occupied
/// fermion modes, `rank` holding the position of every mode in the
/// latter order.
fn ordering_sign(space: &Space, rank: &[usize], state: State) -> f64 {
    let mut seen: Vec<usize> = Vec::new();
    let mut inversions = 0;
    for (k, &position) in rank.iter().enumerate() {
        let id = FactorId::new(k);
        let occupied = ((state >> space.bit_offset(id)) & 1) == 1;
        if occupied && matches!(space.factor(id), Factor::Fermion { .. }) {
            inversions += seen.iter().filter(|&&previous| previous > position).count();
            seen.push(position);
        }
    }
    if inversions % 2 == 0 { 1.0 } else { -1.0 }
}

/// The occupations `n_i` of the fermion pairs of the `state` over the
/// first `pairs` objects, packed as `n_i 4^i`.
fn class_of(objects: &[Object], pairs: usize, state: State) -> State {
    let mut class = 0;
    for (k, object) in objects.iter().enumerate() {
        if k < pairs {
            class += State::from(object.particles(state)) << (2 * k);
        }
    }
    class
}

/// The numbers of fermions of the `pairs` of the occupation `class`.
fn occupations(class: State, pairs: usize) -> Vec<u8> {
    (0..pairs).map(|k| ((class >> (2 * k)) & 3) as u8).collect()
}

/// Twice the `S^z` of the `state` over the objects.
fn twice_sz_of(objects: &[Object], state: State) -> isize {
    objects.iter().map(|object| object.twice_sz(state)).sum()
}

/// The classes of the `states` over the first `k` objects for every
/// `k`, the `pairs` first.
fn prefixes(
    objects: &[Object],
    pairs: usize,
    states: impl Iterator<Item = State>,
) -> Vec<HashSet<State>> {
    let mut prefixes: Vec<HashSet<State>> = vec![HashSet::new(); objects.len() + 1];
    prefixes[0].insert(0);
    for state in states {
        let mut class = 0;
        for (k, object) in objects.iter().enumerate() {
            if k < pairs {
                class += State::from(object.particles(state)) << (2 * k);
            }
            prefixes[k + 1].insert(class);
        }
    }
    prefixes
}

/// The multiplets of all the objects coupled by the tree, restricted
/// to the occupation classes the `prefixes` allow.
fn couple(
    objects: &[Object],
    pairs: usize,
    prefixes: &[HashSet<State>],
) -> Result<Vec<Multiplet>, Error> {
    // the empty system: one singlet on the reference state
    let mut multiplets = vec![Multiplet {
        class: 0,
        tree: Vec::new(),
        s2: 0,
        members: vec![vec![(0, Complex::ONE)]],
    }];
    for (k, object) in objects.iter().enumerate() {
        let mut next = Vec::new();
        for a in &multiplets {
            // the products carry the spin of the first `k` objects as
            // their last intermediate spin
            let mut tree = a.tree.clone();
            if k > 0 {
                tree.push(a.s2);
            }
            for b in object.multiplets() {
                let class = if k < pairs {
                    a.class + (State::from(b.n) << (2 * k))
                } else {
                    a.class
                };
                if !prefixes[k + 1].contains(&class) {
                    continue;
                }
                next.extend(couple_pair(&objects[..=k], a, &b, object, class, &tree)?);
            }
        }
        multiplets = next;
    }
    Ok(multiplets)
}

/// The multiplets of the product of the multiplet `a` of the first
/// objects with the multiplet `b` of the next `object`, of the class
/// `class` and of the intermediate spins `tree`: the highest weight of
/// the total spin `S` is `|S_k, S - j> |j, j>`, made orthogonal to the
/// members of the multiplets of larger total spin; the `2S + 1` members
/// are generated from it by the normalized `S^-` of all the objects.
fn couple_pair(
    objects: &[Object],
    a: &Multiplet,
    b: &Local,
    object: &Object,
    class: State,
    tree: &[usize],
) -> Result<Vec<Multiplet>, Error> {
    let mut built: Vec<Multiplet> = Vec::new();
    let lowest = a.s2.abs_diff(b.j2);
    let mut s2 = a.s2 + b.j2;
    loop {
        // `|S_k, S - j> |j, j>`
        let mut current: Vec<(State, Complex)> = a.members[(a.s2 + b.j2 - s2) / 2]
            .iter()
            .map(|&(state, amplitude)| (object.with(state, b.codes[0]), amplitude))
            .collect();
        for higher in &built {
            orthogonalize(&higher.members[(higher.s2 - s2) / 2], &mut current);
        }
        normalize(&mut current)?;
        // the members are generated downwards by `S^-`
        let mut members = Vec::new();
        let mut m2 = s2 as isize;
        while m2 > -(s2 as isize) {
            let mut next = lower(objects, &current);
            let norm = lowering(s2, m2);
            for (_, amplitude) in &mut next {
                *amplitude = amplitude.scale(1.0 / norm);
            }
            members.push(current);
            current = next;
            m2 -= 2;
        }
        members.push(current);
        built.push(Multiplet {
            class,
            tree: tree.to_vec(),
            s2,
            members,
        });
        if s2 == lowest {
            return Ok(built);
        }
        s2 -= 2;
    }
}

/// `S^-` of the `objects` applied to the sparse `vector`.
fn lower(objects: &[Object], vector: &[(State, Complex)]) -> Vec<(State, Complex)> {
    let mut out: BTreeMap<State, Complex> = BTreeMap::new();
    for &(state, amplitude) in vector {
        for object in objects {
            if let Some((next, factor)) = object.lower(state) {
                *out.entry(next).or_insert(Complex::ZERO) += amplitude.scale(factor);
            }
        }
    }
    out.into_iter()
        .filter(|(_, amplitude)| amplitude.abs_sqr() > PRUNED)
        .collect()
}

/// The norm of `S^- |S, M>` for the total spin `s2 / 2` and the
/// projection `m2 / 2`.
pub(super) fn lowering(s2: usize, m2: isize) -> f64 {
    let numerator = (s2 * (s2 + 2)) as f64 - (m2 * (m2 - 2)) as f64;
    (numerator / 4.0).sqrt()
}

/// The position of the `state` in the sparse `vector` sorted by state.
fn position(vector: &[(State, Complex)], state: State) -> Option<usize> {
    vector.binary_search_by_key(&state, |&(seen, _)| seen).ok()
}

/// The sparse vector `v` made orthogonal to the unit sparse vector `u`.
fn orthogonalize(u: &[(State, Complex)], v: &mut Vec<(State, Complex)>) {
    let overlap: Complex = u
        .iter()
        .filter_map(|&(state, amplitude)| position(v, state).map(|i| amplitude.conj() * v[i].1))
        .sum();
    if overlap == Complex::ZERO {
        return;
    }
    // the states of `u` that `v` does not hold yet enter it
    let mut merged: BTreeMap<State, Complex> = v.iter().copied().collect();
    for &(state, amplitude) in u {
        *merged.entry(state).or_insert(Complex::ZERO) -= overlap * amplitude;
    }
    *v = merged
        .into_iter()
        .filter(|(_, amplitude)| amplitude.abs_sqr() > PRUNED)
        .collect();
}

/// The sparse vector scaled to the unit norm.
///
/// # Errors
/// Returns `Error::InvalidInput` when the vector vanishes.
fn normalize(vector: &mut [(State, Complex)]) -> Result<(), Error> {
    let norm: f64 = vector
        .iter()
        .map(|(_, amplitude)| amplitude.abs_sqr())
        .sum::<f64>()
        .sqrt();
    if norm < 1e-8 {
        return Err(Error::InvalidInput(
            "Su2::new: the highest weight of a multiplet vanishes".to_owned(),
        ));
    }
    for (_, amplitude) in vector.iter_mut() {
        *amplitude = amplitude.scale(1.0 / norm);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;

    use std::f64::consts::FRAC_1_SQRT_2;

    use crate::basis::{Charge, Spin};
    use crate::models::Model;
    use crate::ops::{Elem, Expr, Term};

    use crate::models::hubbard_chain;
    use crate::ops::apply_term;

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
            .map(Charge::Sz)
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
                    projection.from().state(row),
                    projection.transform().get(row, c),
                )
            })
            .filter(|(_, amplitude)| amplitude.abs_sqr() > 1e-28)
            .collect()
    }

    /// Whether the value is the `expected` one.
    fn close(actual: Complex, expected: f64) -> bool {
        (actual - Complex::from(expected)).abs() < 1e-13
    }

    /// Every transform is square and unitary.
    fn unitary(coupled: &Su2) {
        for k in 0..coupled.len() {
            let projection = coupled.projection(k);
            assert_eq!(projection.len(), coupled.members(k).len());
            let product = projection
                .transform()
                .adjoint()
                .matmul(projection.transform());
            for row in 0..product.nrows() {
                for col in 0..product.ncols() {
                    assert!(close(product.get(row, col), f64::from(row == col)));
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
        let triplet: Vec<Member> = (0..coupled.len())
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
                Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![0, 0],
                    rest: 0,
                },
                Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![2, 0],
                    rest: 0,
                },
                Member {
                    s2: 2,
                    m2: 0,
                    tree: vec![1],
                    occupation: vec![1, 1],
                    rest: 0,
                },
                Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![1],
                    occupation: vec![1, 1],
                    rest: 0,
                },
                Member {
                    s2: 0,
                    m2: 0,
                    tree: vec![0],
                    occupation: vec![0, 2],
                    rest: 0,
                },
                Member {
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
        let row = |state: State| projection.from().position(state).expect("row");
        let (up_down, down_up) = (row(0b1001), row(0b0110));
        assert!(close(projection.transform().get(up_down, 2), FRAC_1_SQRT_2));
        assert!(close(projection.transform().get(down_up, 2), FRAC_1_SQRT_2));
        assert!(close(
            projection.transform().get(up_down, 3),
            -FRAC_1_SQRT_2
        ));
        assert!(close(projection.transform().get(down_up, 3), FRAC_1_SQRT_2));
        unitary(&coupled);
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
        let row = |state: State| projection.from().position(state).expect("row");
        let (up_up_down, up_down_up, down_up_up) = (row(0b100101), row(0b011001), row(0b010110));
        let one_root_three = 1.0 / 3.0f64.sqrt();
        let one_root_six = 1.0 / 6.0f64.sqrt();
        for row in [up_up_down, up_down_up, down_up_up] {
            assert!(close(
                projection.transform().get(row, quartet),
                one_root_three
            ));
        }
        // `|1/2, 1/2>_{S_12 = 1} = (|up down up> + |down up up>
        // - 2 |up up down>) / sqrt 6`
        assert!(close(
            projection.transform().get(up_up_down, to_one),
            -2.0 * one_root_six
        ));
        assert!(close(
            projection.transform().get(up_down_up, to_one),
            one_root_six
        ));
        assert!(close(
            projection.transform().get(down_up_up, to_one),
            one_root_six
        ));
        // `|1/2, 1/2>_{S_12 = 0} = singlet_12 |up>`: the singlet is
        // antisymmetric
        assert!(close(projection.transform().get(up_up_down, to_zero), 0.0));
        assert!(close(
            projection.transform().get(up_down_up, to_zero),
            -FRAC_1_SQRT_2
        ));
        assert!(close(
            projection.transform().get(down_up_up, to_zero),
            FRAC_1_SQRT_2
        ));
        unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// A fermion pair and a spin-1 site: a quartet of spin 3/2, two
    /// triplets and a doublet.
    #[test]
    fn a_fermion_pair_and_a_spin_one_site() {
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
        unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }

    /// The 4-site Hubbard chain by total spin over all the 256 states:
    /// 42 singlets, 48 doublets, 27 triplets, 8 quartets and one
    /// quintet, and the gates on every state.
    #[test]
    fn hubbard_chain_by_total_spin() {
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
        unitary(&coupled);
        spin_gates(&chain.space, &pairs, &coupled);
    }

    /// The half-filled 6-site chain: 175 singlets, 189 triplets, 35
    /// quintets and one septet among the 924 states.
    #[test]
    fn half_filled_six_site_chain_by_total_spin() {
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
        unitary(&coupled);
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
        let row = |state: State| projection.from().position(state).expect("row");
        let (up_down, down_up) = (row(0b1001), row(0b0110));
        // the triplet is antisymmetric, the singlet symmetric
        assert!(close(projection.transform().get(up_down, 2), FRAC_1_SQRT_2));
        assert!(close(
            projection.transform().get(down_up, 2),
            -FRAC_1_SQRT_2
        ));
        assert!(close(
            projection.transform().get(up_down, 3),
            -FRAC_1_SQRT_2
        ));
        assert!(close(
            projection.transform().get(down_up, 3),
            -FRAC_1_SQRT_2
        ));
        unitary(&coupled);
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
        let coupled =
            Su2::new(&space, std::slice::from_ref(&sector), &pairs).expect("coupled basis");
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
                assert!(close(matrix.get(row, col), expected));
            }
        }
    }

    /// A pair naming a mode that is not a fermion, a mode in two
    /// pairs, a sector holding only part of a block, and a space
    /// without a spin are rejected.
    #[test]
    fn rejects_invalid_inputs() {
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
        let rejected = |sectors: &[Sector], pairs: &[(FactorId, FactorId)]| {
            assert!(matches!(
                Su2::new(&space, sectors, pairs),
                Err(Error::InvalidInput(_))
            ));
        };
        rejected(std::slice::from_ref(&whole), &[(up_0, site)]);
        rejected(
            std::slice::from_ref(&whole),
            &[(up_0, down_0), (down_0, up_1)],
        );
        // the whole space is accepted
        let pairs = [(up_0, down_0), (up_1, down_1)];
        assert!(Su2::new(&space, std::slice::from_ref(&whole), &pairs).is_ok());
        // with the spin-1 site the sector of one spin-up and one
        // spin-down fermion is not a union of blocks
        let cut = Sector::new(&space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        rejected(std::slice::from_ref(&cut), &pairs);
        // two fermion pairs: a whole block is accepted, one of the two
        // states of a block is rejected
        let (two, pairs) = space_of_pairs(2, false);
        let block = Sector::new(&two, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        assert!(Su2::new(&two, std::slice::from_ref(&block), &pairs).is_ok());
        let partial = Sector::from_sorted(vec![0b00_01_10]);
        assert!(matches!(
            Su2::new(&two, std::slice::from_ref(&partial), &pairs),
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
            Su2::new(&boson, std::slice::from_ref(&vacuum), &[]),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A scrambled order of the modes: the sign of the ordering keeps
    /// every member a multiplet of the spin of the Fock space.
    #[test]
    fn scrambled_modes() {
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
        unitary(&coupled);
        spin_gates(&space, &pairs, &coupled);
    }
}
