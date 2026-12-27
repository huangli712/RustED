//
// Project : RustED (风荷)
// File    : examples/nio/cluster_levels.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the levels of the cluster, the single ion inside it and the
//           levels of the decoupled cluster the coupled ones come from
//

//! The states without a core hole of the cluster of `cluster`:
//! diagonalized apart in its four classes, with the character of every
//! state. The single ion inside the cluster is read on the states of a
//! spectator at the second site, the ion of the second site on those of
//! a spectator on the first one, when the two sites are decoupled; their
//! product states are the eigenstates of that cluster. The weight of
//! chosen decoupled levels in the states of the coupled cluster is the
//! squared overlap of the coupled states with the projection of the
//! product states on their class.

use std::collections::BTreeMap;
use std::ops::Range;

use rusted::dense::MatrixExt;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::blocks::BlockBasis;
use rusted::error::Error;
use rusted::hilbert::{FactorId, Sector, Space};
use rusted::operators::Expr;

use crate::cluster::Cluster;
use crate::pair_spectra::{Final, Split, State};

use rusted::dense::eigh;
use rusted::diagonalization::{DiagonalizationOpts, diagonalize};

use crate::assignment::levels;
use crate::tables::{Table, f, s, u};

/// The working memory the four classes are diagonalized in together: the
/// dense matrices of a round, five per block of about seven thousand
/// states.
pub const BUDGET: usize = 16 << 30;

/// The groups of the valence spin orbitals whose electron counts tell a
/// valence configuration apart: the `3d` shell of the first site, the
/// ligand orbitals and the `3d` shell of the second site.
fn groups() -> [Range<usize>; 3] {
    [0..10, 10..20, 20..30]
}

/// The `j`-th column of the `m`.
fn column(m: &DenseMat, j: usize) -> Vec<Complex> {
    (0..m.nrows()).map(|s| m.get(s, j)).collect()
}

/// The counts of the Fock states of the `sector` in the `groups`.
pub fn counts_in(space: &Space, sector: &Sector, groups: &[Range<usize>; 3]) -> Vec<[usize; 3]> {
    let occupied = |state: u128, range: &Range<usize>| {
        range
            .clone()
            .filter(|&k| (state >> space.bit_offset(FactorId::new(k))) & 1 == 1)
            .count()
    };
    sector
        .states()
        .iter()
        .map(|&state| std::array::from_fn(|g| occupied(state, &groups[g])))
        .collect()
}

/// The counts of the Fock states of the `sector`.
pub fn counts(space: &Space, sector: &Sector) -> Vec<[usize; 3]> {
    counts_in(space, sector, &groups())
}

/// The character of a state without a core hole.
#[derive(Clone, Debug)]
pub struct Character {
    /// The mean numbers of electrons of the `3d` shell of the first
    /// site, of the ligand orbitals and of the `3d` shell of the second
    /// site.
    pub electrons: [f64; 3],

    /// The weight on a valence configuration, by the counts of its
    /// states.
    configurations: BTreeMap<[usize; 3], f64>,
}

impl Character {
    /// The weight on the configuration of the `of` electrons.
    pub fn weight(&self, of: [usize; 3]) -> f64 {
        self.configurations.get(&of).copied().unwrap_or(0.0)
    }

    /// The weight on the configurations with one hole on the ligand
    /// orbitals and nine `3d` electrons on a site, `d^9 L^9 d^8` and
    /// `d^8 L^9 d^9`; on the first site alone, where the counts of the
    /// second one vanish, `d^9 L^9` is taken.
    pub fn transfer(&self) -> f64 {
        self.configurations
            .iter()
            .filter(|(counts, _)| {
                // the counts of the three valence groups of the configuration
                let [first, ligand, second] = **counts;
                ligand == 9 && (first == 9 || second == 9)
            })
            .map(|(_, &weight)| weight)
            .sum()
    }

    /// The character of the product of two states, `a` on the first site
    /// with its ligands and `b` on the second site, their counts told
    /// apart by the groups they were read with.
    pub fn product(a: &Character, b: &Character) -> Character {
        let mut configurations = BTreeMap::new();
        for (&ka, &wa) in &a.configurations {
            for (&kb, &wb) in &b.configurations {
                *configurations
                    .entry(std::array::from_fn(|g| ka[g] + kb[g]))
                    .or_insert(0.0) += wa * wb;
            }
        }
        Character {
            electrons: std::array::from_fn(|g| a.electrons[g] + b.electrons[g]),
            configurations,
        }
    }
}

/// The character of the `vector` over the states `held` of the sector
/// whose states have the `counts`: the weight of every component on its
/// configuration.
pub fn character(vector: &[Complex], held: &[usize], counts: &[[usize; 3]]) -> Character {
    let mut found = Character {
        electrons: [0.0; 3],
        configurations: BTreeMap::new(),
    };
    for (s, &v) in held.iter().zip(vector) {
        let w = v.abs_sqr();
        if w == 0.0 {
            continue;
        }
        let k = counts[*s];
        for (e, &n) in found.electrons.iter_mut().zip(&k) {
            *e += w * n as f64;
        }
        *found.configurations.entry(k).or_insert(0.0) += w;
    }
    found
}

/// The eigenstates of a sector without a core hole: their energies
/// ascending, their vectors over the Fock states of the sector, one per
/// column, and their character.
pub struct Solved {
    /// The sector.
    pub sector: Sector,

    /// The energies, ascending.
    pub energies: Vec<f64>,

    /// The eigenvectors over the Fock states of the sector.
    pub vectors: DenseMat,

    /// The character of every state.
    pub character: Vec<Character>,
}

impl Solved {
    /// The states of the `sector` under the Hamiltonian `h`, their
    /// counts told apart by the `groups`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble` and `eigh`.
    pub fn solve(
        h: &Expr,
        space: &Space,
        sector: &Sector,
        groups: &[Range<usize>; 3],
    ) -> Result<Solved, Error> {
        let block = h.assemble(space, sector, sector, 0.0)?;
        let (energies, vectors) = eigh(&block)?;
        let counts = counts_in(space, sector, groups);
        let held: Vec<usize> = (0..sector.len()).collect();
        let character = (0..vectors.ncols())
            .map(|m| character(&column(&vectors, m), &held, &counts))
            .collect();
        Ok(Solved {
            sector: sector.clone(),
            energies,
            vectors,
            character,
        })
    }

    /// The levels: the ranges of the states of one energy.
    pub fn groups(&self) -> Vec<Range<usize>> {
        levels(&self.energies, 1e-6)
    }

    /// The weight of the states of the `level` on the configurations
    /// with one hole on the ligand orbitals, averaged.
    pub fn transfer(&self, level: &Range<usize>) -> f64 {
        level
            .clone()
            .map(|m| self.character[m].transfer())
            .sum::<f64>()
            / level.len() as f64
    }

    /// The `m`-th state with the `population`.
    ///
    /// # Panics
    /// Panics for a state the sector does not hold.
    pub fn state(&self, m: usize, population: f64) -> State {
        State {
            index: m,
            energy: self.energies[m],
            vector: column(&self.vectors, m),
            population,
        }
    }
}

/// The states of the `sector` whose occupations of the `modes` are those
/// of the `pattern`: the cluster with the rest of the valence spin
/// orbitals frozen in one Fock state.
///
/// # Errors
/// Returns the errors of `Sector::from_states`.
pub fn slice(
    sector: &Sector,
    space: &Space,
    modes: &[FactorId],
    pattern: u128,
) -> Result<Sector, Error> {
    let bits: Vec<(u32, u128)> = modes
        .iter()
        .map(|&m| {
            let shift = space.bit_offset(m);
            (shift, 1u128 << shift)
        })
        .collect();
    let states = sector
        .states()
        .iter()
        .copied()
        .filter(|&state| {
            bits.iter()
                .all(|&(_, bit)| (state & bit) == (pattern & bit))
        })
        .collect();
    Sector::from_states(space, states)
}

/// The first state of the `sector` with `n` electrons on the `modes`: a
/// spectator.
///
/// # Errors
/// Returns `Error::InvalidInput` without such a state.
pub fn spectator(
    sector: &Sector,
    space: &Space,
    modes: &[FactorId],
    n: usize,
) -> Result<u128, Error> {
    sector
        .states()
        .iter()
        .copied()
        .find(|&state| {
            modes
                .iter()
                .filter(|&&m| (state >> space.bit_offset(m)) & 1 == 1)
                .count()
                == n
        })
        .ok_or_else(|| Error::InvalidInput("no state holds that many electrons".to_owned()))
}

/// The position in the `neutral` sector of the product of a Fock state
/// of the `ion` slice and one of the `second` slice: `positions[a][b]`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a product state outside the sector.
pub fn positions(
    neutral: &Sector,
    space: &Space,
    ion: &Sector,
    second: &Sector,
) -> Result<Vec<Vec<usize>>, Error> {
    let mask = |range: Range<usize>| -> u128 {
        range
            .map(|k| 1u128 << space.bit_offset(FactorId::new(k)))
            .sum()
    };
    // the first site with its ligands from the one slice, the second site
    // from the other, beside the full `2p` shell
    let (first, rest, core) = (mask(0..20), mask(20..30), mask(30..36));
    ion.states()
        .iter()
        .map(|&a| {
            second
                .states()
                .iter()
                .map(|&b| {
                    neutral
                        .position((a & first) | (b & rest) | core)
                        .ok_or_else(|| {
                            Error::InvalidInput("a product state is outside the sector".to_owned())
                        })
                })
                .collect()
        })
        .collect()
}

/// The product of the `a`-th state of the `ion` and the `b`-th state of
/// the second site: its vector over the Fock states of the `neutral`
/// sector, of `len` states, and its energy, the sum. The `positions` are
/// those of the Fock states of the two slices.
pub fn product(
    ion: &Solved,
    a: usize,
    second: &Solved,
    b: usize,
    positions: &[Vec<usize>],
    len: usize,
) -> (Vec<Complex>, f64) {
    let mut vector = vec![Complex::ZERO; len];
    for (s, row) in positions.iter().enumerate() {
        let v = ion.vectors.get(s, a);
        if v == Complex::ZERO {
            continue;
        }
        for (t, &at) in row.iter().enumerate() {
            vector[at] = v * second.vectors.get(t, b);
        }
    }
    (vector, ion.energies[a] + second.energies[b])
}

/// Every state without a core hole of one cluster, by ascending energy,
/// with its character.
pub struct Levels {
    /// The name in the tables.
    pub name: &'static str,

    /// The states: the parts are the classes.
    pub split: Split,

    /// The levels: the ranges of the states of one energy.
    pub groups: Vec<Range<usize>>,

    /// The character of every state.
    pub character: Vec<Character>,
}

impl Levels {
    /// The states of the `cluster` diagonalized apart in its classes.
    ///
    /// # Errors
    /// Returns the errors of `diagonalize`, `Split::of` and `Levels::of`.
    pub fn coupled(cluster: &Cluster) -> Result<Levels, Error> {
        let blocks: Vec<BlockBasis> = cluster
            .classes
            .iter()
            .cloned()
            .map(BlockBasis::Fock)
            .collect();
        let spectrum = diagonalize(
            &cluster.h_initial,
            &cluster.space,
            &blocks,
            &DiagonalizationOpts {
                budget: BUDGET,
                parallel: true,
            },
        )?;
        let split = Split::of(&cluster.neutral, &cluster.classes, spectrum.blocks())?;
        Levels::of("coupled", split, &cluster.space)
    }

    /// The states of the `split` with their character: the character of
    /// a state is read from its vector over the states of its class.
    ///
    /// # Errors
    /// Returns no error: every state lies in a part.
    pub fn of(name: &'static str, split: Split, space: &Space) -> Result<Levels, Error> {
        let counts = counts(space, &split.sector);
        let empty = || Character {
            electrons: [0.0; 3],
            configurations: BTreeMap::new(),
        };
        let mut characters: Vec<Character> = (0..split.energies.len()).map(|_| empty()).collect();
        for (b, held) in split.held.iter().enumerate() {
            let mut columns = (0..split.vectors[b].ncols())
                .map(|j| character(&column(&split.vectors[b], j), held, &counts));
            for m in (0..split.energies.len()).filter(|m| split.origin[*m].0 == b) {
                characters[m] = columns.next().expect("a column of the part");
            }
        }
        Ok(Levels {
            name,
            groups: levels(&split.energies, 1e-6),
            split,
            character: characters,
        })
    }

    /// The weight of the states of the `level` on the configurations
    /// with one hole on the ligand orbitals, averaged.
    pub fn transfer(&self, level: &Range<usize>) -> f64 {
        level
            .clone()
            .map(|m| self.character[m].transfer())
            .sum::<f64>()
            / level.len() as f64
    }

    /// The lowest level with a hole on the ligand orbitals for more than
    /// half of its weight, `None` without one.
    pub fn lowest_transfer(&self) -> Option<Range<usize>> {
        self.groups
            .iter()
            .find(|level| self.transfer(level) >= 0.5)
            .cloned()
    }

    /// The states of the `ensemble`, equally populated.
    pub fn states(&self, ensemble: &[usize]) -> Vec<State> {
        ensemble
            .iter()
            .map(|&m| self.split.state(m, 1.0 / ensemble.len() as f64))
            .collect()
    }

    /// The share of the states of the `level` in the class `b`.
    pub fn class(&self, level: &Range<usize>, b: usize) -> f64 {
        level
            .clone()
            .filter(|&m| self.split.origin[m].0 == b)
            .count() as f64
            / level.len() as f64
    }

    /// The levels appended to the `table`: their energy above the ground
    /// level, their states by class, the weight of their configurations
    /// and, for every tracked decoupled level, the weight of its states.
    pub fn write(&self, table: &mut Table, tracked: &Tracked) -> std::io::Result<()> {
        let ground = self.split.energies[0];
        for (k, level) in self.groups.iter().enumerate() {
            let mean = |of: &dyn Fn(&Character) -> f64| -> f64 {
                level.clone().map(|m| of(&self.character[m])).sum::<f64>() / level.len() as f64
            };
            let mut cells = vec![
                s(self.name),
                u(k),
                u(level.start),
                u(level.len()),
                f(self.split.energies[level.start] - ground),
                f(self.class(level, 0)),
                f(self.class(level, 1)),
                f(self.class(level, 2)),
                f(self.class(level, 3)),
                f(mean(&|c| c.weight([8, 10, 8]))),
                f(mean(&|c| c.weight([9, 9, 8]))),
                f(mean(&|c| c.weight([8, 9, 9]))),
                f(mean(&|c| c.weight([9, 10, 7]))),
                f(mean(&|c| c.weight([7, 10, 9]))),
                f(mean(&|c| c.electrons[0])),
                f(mean(&|c| c.electrons[1])),
                f(mean(&|c| c.electrons[2])),
                f(self.transfer(level)),
            ];
            for (_, _, weight) in &tracked.found {
                cells.push(f(level.clone().map(|m| weight[m]).sum::<f64>()));
            }
            table.row(&cells)?;
        }
        Ok(())
    }
}

/// The weight of chosen sets of decoupled states in the states of the
/// coupled cluster: for every set its name, the energy of its lowest
/// state above the ground of the decoupled cluster, and the weight of
/// every coupled state, by ascending index.
pub struct Tracked {
    /// The tracked levels.
    pub found: Vec<(&'static str, f64, Vec<f64>)>,
}

/// The weight of the `chosen` sets of states of the `ion`, each beside
/// every state `beside` of the second site, in the states of the
/// `coupled` cluster: the product states projected on a class, the
/// projections orthonormalized, and their squared overlap with the states
/// of the class, weighed by the squared norm of each projection: the
/// squared overlap of the decoupled states with the coupled ones, which
/// adds up to the number of the decoupled states. The `positions` are
/// those of the Fock states of the two slices, the `ground` the energy of
/// the lowest state of the decoupled cluster.
///
/// # Errors
/// Returns the errors of `eigh`, and `Error::InvalidInput` when the
/// weights of a class do not add up to the squared norm of its
/// projection.
pub fn tracked(
    coupled: &Levels,
    ion: &Solved,
    second: &Solved,
    beside: &Range<usize>,
    chosen: &[(&'static str, Vec<usize>)],
    positions: &[Vec<usize>],
    ground: f64,
) -> Result<Tracked, Error> {
    let len = coupled.split.sector.len();
    let mut found = Vec::new();
    for &(name, ref level) in chosen {
        // the product states of the decoupled set
        let states: Vec<(Vec<Complex>, f64)> = level
            .iter()
            .copied()
            .flat_map(|a| beside.clone().map(move |b| (a, b)))
            .map(|(a, b)| product(ion, a, second, b, positions, len))
            .collect();
        let mut weight = vec![0.0; coupled.split.energies.len()];
        for (b, held) in coupled.split.held.iter().enumerate() {
            // the projections of the product states on the class
            let mut m = DenseMat::zeros_shape(held.len(), states.len());
            for (p, (vector, _)) in states.iter().enumerate() {
                for (s, &at) in held.iter().enumerate() {
                    m.set(s, p, vector[at]);
                }
            }
            let (w, v) = eigh(&m.adjoint().matmul(&m).hermitian_part())?;
            let kept: Vec<usize> = (0..w.len())
                .filter(|&k| w[k] > 1e-8 * w[w.len() - 1])
                .collect();
            if kept.is_empty() {
                // the projection of the set on the class is empty
                continue;
            }
            let mut q = DenseMat::zeros_shape(held.len(), kept.len());
            for (c, &k) in kept.iter().enumerate() {
                for s in 0..held.len() {
                    let mut sum = Complex::ZERO;
                    for p in 0..states.len() {
                        sum += m.get(s, p) * v.get(p, k);
                    }
                    q.set(s, c, sum.scale(1.0 / w[k].sqrt()));
                }
            }
            let overlap = q.adjoint().matmul(&coupled.split.vectors[b]);
            // the squared norm of the projections on the class: the weight
            // the states of the class hold of the decoupled states
            let projected: f64 = kept.iter().map(|&k| w[k]).sum();
            let mut total = 0.0;
            for (c, &k) in kept.iter().enumerate() {
                for j in 0..overlap.ncols() {
                    let share = w[k] * overlap.get(c, j).abs_sqr();
                    total += share;
                    weight[coupled.split.at(b, j)] += share;
                }
            }
            if (total - projected).abs() > 1e-8 * projected.max(1.0) {
                return Err(Error::InvalidInput(format!(
                    "the weights of the class {b} add up to {total}, not to {projected}"
                )));
            }
        }
        let lowest = states
            .iter()
            .map(|state| state.1)
            .fold(f64::INFINITY, f64::min);
        found.push((name, lowest - ground, weight));
    }
    Ok(Tracked { found })
}

/// Every state without a core hole of the decoupled cluster: the
/// products of a state of the ion and one of the second site, by
/// ascending energy, with their character.
pub struct Products<'a> {
    /// The ion beside the full `2p` shell.
    ion: &'a Solved,

    /// The second site beside the full `2p` shell.
    second: &'a Solved,

    /// The positions of the product states of the Fock states of the two
    /// slices.
    positions: &'a [Vec<usize>],

    /// The number of the states of the sector without a core hole.
    len: usize,

    /// For each state the index of the state of the ion and of the
    /// second site.
    pub origin: Vec<(usize, usize)>,

    /// The index of the product of a state of the ion and one of the
    /// second site.
    place: Vec<Vec<usize>>,

    /// The energies, ascending.
    pub energies: Vec<f64>,

    /// The character of every state.
    pub character: Vec<Character>,
}

impl<'a> Products<'a> {
    /// The products of the `ion` and the `second` site whose states lie
    /// at the `positions` in the sector of `len` states; their energies
    /// are those of the two slices summed, less the `shift` the passive
    /// sites added to them.
    pub fn new(
        ion: &'a Solved,
        second: &'a Solved,
        positions: &'a [Vec<usize>],
        len: usize,
        shift: f64,
    ) -> Products<'a> {
        let mut order: Vec<(f64, usize, usize)> = (0..ion.energies.len())
            .flat_map(|a| {
                (0..second.energies.len())
                    .map(move |b| (ion.energies[a] + second.energies[b] - shift, a, b))
            })
            .collect();
        order.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut place = vec![vec![0; second.energies.len()]; ion.energies.len()];
        for (m, &(_, a, b)) in order.iter().enumerate() {
            place[a][b] = m;
        }
        Products {
            character: order
                .iter()
                .map(|&(_, a, b)| Character::product(&ion.character[a], &second.character[b]))
                .collect(),
            energies: order.iter().map(|state| state.0).collect(),
            origin: order.iter().map(|&(_, a, b)| (a, b)).collect(),
            place,
            ion,
            second,
            positions,
            len,
        }
    }

    /// The levels: the ranges of the states of one energy.
    pub fn groups(&self) -> Vec<Range<usize>> {
        levels(&self.energies, 1e-6)
    }

    /// The index of the product of the `a`-th state of the ion and the
    /// `b`-th of the second site.
    pub fn at(&self, a: usize, b: usize) -> usize {
        self.place[a][b]
    }

    /// The `m`-th state with the `population`: its vector over the Fock
    /// states of the sector without a core hole.
    pub fn state(&self, m: usize, population: f64) -> State {
        let (a, b) = self.origin[m];
        State {
            index: m,
            energy: self.energies[m],
            vector: product(self.ion, a, self.second, b, self.positions, self.len).0,
            population,
        }
    }

    /// The states of the products of the `level` states of the ion and
    /// the `beside` states of the second site, equally populated.
    pub fn states(&self, level: &[usize], beside: &Range<usize>) -> Vec<State> {
        let chosen: Vec<usize> = level
            .iter()
            .copied()
            .flat_map(|a| beside.clone().map(move |b| self.at(a, b)))
            .collect();
        chosen
            .iter()
            .map(|&m| self.state(m, 1.0 / chosen.len() as f64))
            .collect()
    }

    /// The weight of the states of the `level` on the configurations
    /// with one hole on the ligand orbitals, averaged.
    pub fn transfer(&self, level: &Range<usize>) -> f64 {
        level
            .clone()
            .map(|m| self.character[m].transfer())
            .sum::<f64>()
            / level.len() as f64
    }
}

impl Final for Products<'_> {
    fn energies(&self) -> &[f64] {
        &self.energies
    }

    fn amplitudes(&self, x: &[Complex]) -> Vec<Complex> {
        let n = self.second.energies.len();
        let mut out = vec![Complex::ZERO; self.energies.len()];
        for a in 0..self.ion.energies.len() {
            // the amplitudes of x on the products of the state a of the
            // ion, gathered over the states of the second site
            let mut gathered = DenseMat::zeros_shape(n, 1);
            for s in 0..self.ion.sector.len() {
                let v = self.ion.vectors.get(s, a).conj();
                if v == Complex::ZERO {
                    continue;
                }
                for (t, &at) in self.positions[s].iter().enumerate() {
                    gathered.add_to(t, 0, v * x[at]);
                }
            }
            let found = self.second.vectors.adjoint().matmul(&gathered);
            for (t, &value) in found.as_slice().iter().enumerate() {
                out[self.at(a, t)] = value;
            }
        }
        out
    }
}
