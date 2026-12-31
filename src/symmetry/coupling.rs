//
// Project : RustED (风荷)
// File    : src/symmetry/coupling.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spin units and members of SU(2) multiplets and their
//           coupling along a tree: the classes, fusion and lowering
//

use std::collections::{BTreeMap, HashSet};

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, State};

/// The amplitudes whose squared norm falls below this value are
/// dropped.
const PRUNED_NORM_SQ: f64 = 1e-30;

/// A spin object of a free coupling tree, `Su2::with_tree`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Su2Unit {
    /// The spin-1/2 made of the spin-up and the spin-down mode of a
    /// fermion pair.
    Pair(FactorId, FactorId),

    /// The spin `S` of a spin-`S` factor.
    Spin(FactorId),
}

/// A member `|S, M, alpha>` of the coupled basis of the fixed coupling
/// tree, which couples the spin objects one by one: the fermion pairs
/// in the order they are given, then the spin-`S` factors. The label
/// `alpha` is the list of the intermediate total spins of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Su2Member {
    /// Twice the total spin `S`.
    pub s2: usize,

    /// Twice the projection `M`.
    pub m2: isize,

    /// Twice the intermediate total spins of the tree. By `Su2::new`
    /// they are `S_1, ..., S_{n-1}`, the spin of the first `k` objects
    /// for `k < n`, the root alone left out; by `Su2::with_tree` every
    /// intermediate spin of the tree in its order, the root last.
    pub tree: Vec<usize>,

    /// The number of fermions of every pair.
    pub occupation: Vec<u8>,

    /// The bits of the factors that are not spin objects, the same for
    /// every state the member is made of.
    pub rest: State,
}

/// A spin object of the coupling tree.
#[derive(Clone, Copy)]
pub(super) enum Object {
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
    pub(super) fn multiplets(&self) -> Vec<LocalMultiplet> {
        match *self {
            Object::Pair { .. } => vec![
                LocalMultiplet {
                    j2: 0,
                    n: 0,
                    codes: vec![0],
                },
                LocalMultiplet {
                    j2: 1,
                    n: 1,
                    codes: vec![1, 2],
                },
                LocalMultiplet {
                    j2: 0,
                    n: 2,
                    codes: vec![3],
                },
            ],
            Object::Spin { s2, .. } => vec![LocalMultiplet {
                j2: s2,
                n: 0,
                codes: (0..=s2 as u8).rev().collect(),
            }],
        }
    }

    /// The local state of the object in the `state`.
    fn local_state(&self, state: State) -> u8 {
        match *self {
            Object::Pair { up, down } => (((state >> up) & 1) | (((state >> down) & 1) << 1)) as u8,
            Object::Spin { bit, mask, .. } => ((state >> bit) & mask) as u8,
        }
    }

    /// The `state` with the local state of the object set to `code`.
    pub(super) fn with_local_state(&self, state: State, code: u8) -> State {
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
            Object::Pair { up, down } if self.local_state(state) == 1 => {
                Some((state ^ (1 << up) ^ (1 << down), 1.0))
            }
            Object::Spin { bit, s2, .. } => {
                let value = usize::from(self.local_state(state));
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
    pub(super) fn particles(&self, state: State) -> u8 {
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
            Object::Spin { s2, .. } => {
                2 * usize::from(self.local_state(state)) as isize - s2 as isize
            }
        }
    }
}

/// A multiplet of one object.
pub(super) struct LocalMultiplet {
    /// Twice its spin.
    pub(super) j2: usize,

    /// The number of fermions it holds.
    pub(super) n: u8,

    /// Its local states by descending projection.
    pub(super) codes: Vec<u8>,
}

/// A multiplet of the first `k` objects, coupled by the tree.
pub(super) struct Multiplet {
    /// The occupations `n_i` of the fermion pairs among them, `n_i 4^i`.
    pub(super) class: State,

    /// Twice the intermediate total spins `S_1, ..., S_{k-1}`.
    pub(super) tree: Vec<usize>,

    /// Twice the total spin `S_k`.
    pub(super) s2: usize,

    /// The members by descending projection, the index `i` holding
    /// `2M = S_k - 2i`, as sparse vectors of the reference states.
    pub(super) members: Vec<Vec<(State, Complex)>>,
}

/// The multiplet of the spin `s2` built on its highest weight `current`,
/// made orthogonal to the members of the same projection of the
/// multiplets of `built`, of larger spins, and normalized; its members
/// are generated downwards by `S^-` over the `objects`. The messages of
/// the errors start with `caller`.
fn lowered(
    objects: &[Object],
    built: &[Multiplet],
    mut current: Vec<(State, Complex)>,
    class: State,
    tree: Vec<usize>,
    s2: usize,
    caller: &str,
) -> Result<Multiplet, Error> {
    for higher in built {
        orthogonalize(&higher.members[(higher.s2 - s2) / 2], &mut current);
    }
    normalize(&mut current, caller)?;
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
    Ok(Multiplet {
        class,
        tree,
        s2,
        members,
    })
}

/// The position of every mode in the order with the modes of the pairs
/// adjacent, the other fermions behind.
pub(super) fn ranks(space: &Space, pairs: &[(FactorId, FactorId)], taken: &[bool]) -> Vec<usize> {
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
pub(super) fn ordering_sign(space: &Space, rank: &[usize], state: State) -> f64 {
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
pub(super) fn class_of(objects: &[Object], pairs: usize, state: State) -> State {
    let mut class = 0;
    for (k, object) in objects.iter().enumerate() {
        if k < pairs {
            class += State::from(object.particles(state)) << (2 * k);
        }
    }
    class
}

/// The numbers of fermions of the `pairs` of the occupation `class`.
pub(super) fn occupations(class: State, pairs: usize) -> Vec<u8> {
    (0..pairs).map(|k| ((class >> (2 * k)) & 3) as u8).collect()
}

/// Twice the `S^z` of the `state` over the objects.
pub(super) fn twice_sz_of(objects: &[Object], state: State) -> isize {
    objects.iter().map(|object| object.twice_sz(state)).sum()
}

/// The occupations `n_i` of the fermion pairs of the `state` over the
/// `objects` in any order, packed as `n_i 4^i` with `digit` the digit
/// `i` of every pair.
pub(super) fn class_by(objects: &[Object], digit: &[usize], state: State) -> State {
    objects
        .iter()
        .zip(digit)
        .filter(|(object, _)| matches!(object, Object::Pair { .. }))
        .map(|(object, &d)| State::from(object.particles(state)) << (2 * d))
        .sum()
}

/// The multiplets of the fusion of the multiplet `a` of one node with
/// the multiplet `b` of another, both over disjoint objects among the
/// `objects` under the two nodes, of the class `class`: the highest
/// weight of the total spin `S` is `|S_a, S - S_b> |S_b, S_b>`, made
/// orthogonal to the members of the multiplets of larger total spin;
/// the `2S + 1` members are generated from it by the normalized `S^-`
/// of the `objects`. The tree of the fused multiplet is that of `a`,
/// then that of `b`, then the spin of the fused node.
pub(super) fn fuse(
    objects: &[Object],
    a: &Multiplet,
    b: &Multiplet,
    class: State,
    caller: &str,
) -> Result<Vec<Multiplet>, Error> {
    let mut built: Vec<Multiplet> = Vec::new();
    let lowest = a.s2.abs_diff(b.s2);
    let mut s2 = a.s2 + b.s2;
    loop {
        // `|S_a, S - S_b> |S_b, S_b>`: the product of the two members
        let mut product: BTreeMap<State, Complex> = BTreeMap::new();
        for &(state_a, amplitude_a) in &a.members[(a.s2 + b.s2 - s2) / 2] {
            for &(state_b, amplitude_b) in &b.members[0] {
                *product.entry(state_a | state_b).or_insert(Complex::ZERO) +=
                    amplitude_a * amplitude_b;
            }
        }
        let current: Vec<(State, Complex)> = product
            .into_iter()
            .filter(|(_, amplitude)| amplitude.abs_sqr() > PRUNED_NORM_SQ)
            .collect();
        built.push(lowered(
            objects,
            &built,
            current,
            class,
            [a.tree.as_slice(), b.tree.as_slice(), &[s2]].concat(),
            s2,
            caller,
        )?);
        if s2 == lowest {
            return Ok(built);
        }
        s2 -= 2;
    }
}

/// The classes of the `states` over the first `k` objects for every
/// `k`, the `pairs` first.
pub(super) fn prefixes(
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
pub(super) fn couple(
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
    b: &LocalMultiplet,
    object: &Object,
    class: State,
    tree: &[usize],
) -> Result<Vec<Multiplet>, Error> {
    let mut built: Vec<Multiplet> = Vec::new();
    let lowest = a.s2.abs_diff(b.j2);
    let mut s2 = a.s2 + b.j2;
    loop {
        // `|S_k, S - j> |j, j>`
        let current: Vec<(State, Complex)> = a.members[(a.s2 + b.j2 - s2) / 2]
            .iter()
            .map(|&(state, amplitude)| (object.with_local_state(state, b.codes[0]), amplitude))
            .collect();
        built.push(lowered(
            objects,
            &built,
            current,
            class,
            tree.to_vec(),
            s2,
            "Su2::new",
        )?);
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
        .filter(|(_, amplitude)| amplitude.abs_sqr() > PRUNED_NORM_SQ)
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
        .filter(|(_, amplitude)| amplitude.abs_sqr() > PRUNED_NORM_SQ)
        .collect();
}

/// The sparse vector scaled to the unit norm.
///
/// # Errors
/// Returns `Error::InvalidInput`, naming the `caller`, when the vector
/// vanishes.
fn normalize(vector: &mut [(State, Complex)], caller: &str) -> Result<(), Error> {
    let norm: f64 = vector
        .iter()
        .map(|(_, amplitude)| amplitude.abs_sqr())
        .sum::<f64>()
        .sqrt();
    if norm < 1e-8 {
        return Err(Error::InvalidInput(format!(
            "{caller}: the highest weight of a multiplet vanishes"
        )));
    }
    for (_, amplitude) in vector.iter_mut() {
        *amplitude = amplitude.scale(1.0 / norm);
    }
    Ok(())
}
