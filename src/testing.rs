//
// Project : RustED (风荷)
// File    : src/testing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : deterministic random matrices and model Hamiltonians for
//           the unit tests
//

use fir::complex::Complex;

use crate::basis::Charge;
use crate::basis::Factor;
use crate::basis::FactorId;
use crate::basis::Sector;
use crate::basis::Space;
use crate::basis::Spin;
use crate::blocks::BlockBasis;
use crate::blocks::Kind;
use crate::blocks::Projection;
use crate::dense::Matrix;
use crate::diagonalization::DiagOpts;
use crate::diagonalization::Diagonalized;
use crate::diagonalization::ThermalState;
use crate::models::Model;
use crate::ops::Elem;
use crate::ops::Expr;
use crate::ops::Term;
use crate::realtime::SpectralQuench;
use crate::symmetry::Symmetries;

use std::f64::consts::PI;

use crate::models::hubbard_chain;
use crate::models::hubbard_cluster;

use crate::dense::eigh;
use crate::diagonalization::diagonalize;
use crate::ops::hermitian_pair;
use crate::symmetry::{particle_hole, spin_inversion};

/// The xorshift generator of the tests: the one of the library.
pub(crate) use crate::rng::Rng;

/// Two valence levels `v1`, `v2` over a core level `c` after a quench:
/// the states without a core hole hold one electron in `v1` or in `v2`,
/// the state with a core hole has both levels occupied. The quench goes
/// from a Hamiltonian mixing the two levels to the diagonal one, so that
/// the ground state is a coherent superposition of the two.
pub(crate) struct CoherentLevels {
    /// The quench, at a temperature where the initial state is the ground
    /// state of the mixing Hamiltonian.
    pub(crate) quench: SpectralQuench,

    /// The spectrum of the state with a core hole.
    pub(crate) hole: Diagonalized,

    /// The absorption: a core electron moves into `v1` or into `v2`.
    pub(crate) d: Expr,

    /// The coefficients `<k|s>` of the ground state `s` of the mixing
    /// Hamiltonian over the eigenstates `|1>`, `|2>` of the post-quench
    /// one.
    pub(crate) c: [Complex; 2],

    /// `<n| D |k>` over those eigenstates, `n` the state with a core
    /// hole.
    pub(crate) absorption: [Complex; 2],

    /// `<k| D^dag |n>` over those eigenstates.
    pub(crate) emission: [Complex; 2],

    /// The energies of `|1>`, of `|2>` and of `n`.
    pub(crate) energies: [f64; 3],
}

/// A ring of `sites` Hubbard sites with the nearest-neighbour hopping
/// `t`, the interaction `u` and the chemical potential `mu`: the chain
/// closed into a ring, invariant under the translation by one site.
pub(crate) fn hubbard_ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
    let eps = vec![0.0; sites];
    let interactions = vec![u; sites];
    let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
    hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
}

/// The symmetries of the Hubbard `model` of `sites` sites: the spin
/// inversion of its pairs, the pairs of `S^2`, the translation by one
/// site and the reflection.
pub(crate) fn ring_symmetries(model: &Model, sites: usize) -> Symmetries {
    let pairs: Vec<(FactorId, FactorId)> = (0..sites)
        .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
        .collect();
    let rotation: Vec<FactorId> = (0..sites)
        .flat_map(|i| {
            let next = (i + 1) % sites;
            [model.mode(next, Spin::Up), model.mode(next, Spin::Down)]
        })
        .collect();
    let reflection: Vec<FactorId> = (0..sites)
        .flat_map(|i| {
            let back = (sites - i) % sites;
            [model.mode(back, Spin::Up), model.mode(back, Spin::Down)]
        })
        .collect();
    Symmetries {
        involution: spin_inversion(&pairs),
        pairs,
        rotation,
        reflection,
    }
}

/// The particle-hole transformation `c -> (-1)^site c^dag` of the modes
/// of the Hubbard `model` of `sites` sites: an involution on the
/// half-filled sectors that keeps the hopping of a bipartite ring.
pub(crate) fn ring_particle_hole(model: &Model, sites: usize) -> Vec<Expr> {
    let mut modes = Vec::new();
    for site in 0..sites {
        for spin in [Spin::Up, Spin::Down] {
            modes.push((
                model.mode(site, spin),
                if site.is_multiple_of(2) { 1.0 } else { -1.0 },
            ));
        }
    }
    particle_hole(&modes)
}

/// The translation by one site of the modes of the Hubbard `model` of
/// `sites` sites: `(i, sigma)` goes to `(i + 1, sigma)`.
pub(crate) fn ring_translation(model: &Model, sites: usize) -> Vec<FactorId> {
    (0..2 * sites)
        .map(|k| {
            model.mode_of(
                (k / 2 + 1) % sites,
                0,
                if k % 2 == 0 { Spin::Up } else { Spin::Down },
            )
        })
        .collect()
}

/// The blocks a symmetry holds as orbits or images, the ones that are
/// not empty.
pub(crate) fn structured(blocks: Vec<BlockBasis>) -> Vec<BlockBasis> {
    blocks
        .into_iter()
        .filter(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if !matches!(projection.kind(), Kind::Dense(_)) && !projection.is_empty()
            )
        })
        .collect()
}

/// The ring current of the spin `spin` of a Hubbard ring of `sites`
/// sites, `i (c^dag_j c_{j+1} - c^dag_{j+1} c_j)` summed over the ring:
/// Hermitian, invariant under the translation, of imaginary matrix
/// elements.
pub(crate) fn ring_current(model: &Model, sites: usize, spin: Spin) -> Expr {
    let mut terms = Vec::new();
    for site in 0..sites {
        let (a, b) = (model.mode(site, spin), model.mode((site + 1) % sites, spin));
        terms.push(Term::new(
            Complex::I,
            vec![Elem::Create(a), Elem::Annihilate(b)],
        ));
        terms.push(Term::new(
            -Complex::I,
            vec![Elem::Create(b), Elem::Annihilate(a)],
        ));
    }
    Expr::from_terms(terms)
}

/// `S^+_0 S^-_1 + S^-_0 S^+_1` between the first two sites of a Hubbard
/// `model` as fermion bilinears, `S^+_i = c^dag_{i up} c_{i down}`:
/// Hermitian, not invariant under the translation.
pub(crate) fn spin_exchange(model: &Model) -> Expr {
    let up = |site| model.mode(site, Spin::Up);
    let down = |site| model.mode(site, Spin::Down);
    Expr::from_terms(vec![
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(up(0)),
                Elem::Annihilate(down(0)),
                Elem::Create(down(1)),
                Elem::Annihilate(up(1)),
            ],
        ),
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(down(0)),
                Elem::Annihilate(up(0)),
                Elem::Create(up(1)),
                Elem::Annihilate(down(1)),
            ],
        ),
    ])
}

/// A random Hermitian matrix with entries in the unit square, real
/// when `real`.
pub(crate) fn hermitian(n: usize, real: bool, rng: &mut Rng) -> Matrix {
    let mut a = Matrix::zeros(n);
    for i in 0..n {
        for j in i..n {
            let im = if real || i == j {
                0.0
            } else {
                rng.next() - 0.5
            };
            let z = Complex::new(rng.next() - 0.5, im);
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    a
}

/// The inverse of the square matrix by the Gauss-Jordan elimination
/// with partial pivoting: a reference for the tests, apart from
/// `Matrix::invert`.
pub(crate) fn inverse(a: &Matrix) -> Matrix {
    let size = a.nrows();
    let mut work = a.clone();
    let mut out = Matrix::identity(size);
    for col in 0..size {
        let pivot = (col..size)
            .max_by(|&x, &y| work.get(x, col).abs().total_cmp(&work.get(y, col).abs()))
            .expect("a column");
        for k in 0..size {
            if pivot != col {
                let (x, y) = (work.get(pivot, k), work.get(col, k));
                work.set(pivot, k, y);
                work.set(col, k, x);
                let (x, y) = (out.get(pivot, k), out.get(col, k));
                out.set(pivot, k, y);
                out.set(col, k, x);
            }
        }
        let lead = work.get(col, col);
        assert!(lead.abs() > 1e-14, "a singular matrix");
        for k in 0..size {
            out.set(col, k, out.get(col, k) / lead);
            work.set(col, k, work.get(col, k) / lead);
        }
        for r in 0..size {
            if r != col {
                let factor = work.get(r, col);
                for k in 0..size {
                    out.set(r, k, out.get(r, k) - factor * out.get(col, k));
                    work.set(r, k, work.get(r, k) - factor * work.get(col, k));
                }
            }
        }
    }
    out
}

/// A chain of `n_sites` Hubbard sites (see `models::hubbard_chain`).
pub(crate) fn hubbard(n_sites: usize, t: f64, u: f64, mu: f64) -> (Space, Expr) {
    let model = hubbard_chain(n_sites, t, u, mu).expect("chain");
    (model.space, model.hamiltonian)
}

/// The particle-number sectors of `space` as Fock blocks.
pub(crate) fn fock_blocks(space: &Space) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
        .collect()
}

/// The particle-number sectors of `space` as blocks, the odd ones
/// projected onto a subspace with a general transform: the
/// one-particle sector onto all of its states, the others onto half of
/// them.
pub(crate) fn mixed_blocks(space: &Space, rng: &mut Rng) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| {
            let sector = Sector::new(space, &[Charge::NFermion(k)]).expect("sector");
            let states = sector.len();
            if k % 2 == 0 {
                return BlockBasis::Fock(sector);
            }
            let cols = if k == 1 { states } else { states.div_ceil(2) };
            let transform = Matrix::from_vec(
                states,
                cols,
                (0..states * cols)
                    .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
                    .collect(),
            );
            BlockBasis::Projected(Projection::new(sector, transform).expect("projection"))
        })
        .collect()
}

/// Diagonalize `h` on the particle-number blocks and thermalize it.
pub(crate) fn thermal(h: &Expr, space: &Space, beta: f64) -> ThermalState {
    let diag =
        diagonalize(h, space, &fock_blocks(space), &DiagOpts::default()).expect("diagonalize");
    ThermalState::new(diag, beta).expect("thermal state")
}

/// A single fermionic level with `e^{-beta eps} = 1 / 4` at the inverse
/// temperature `beta`: its space, Hamiltonian and mode.
pub(crate) fn quarter_level(beta: f64) -> (Space, Expr, FactorId) {
    level(4f64.ln() / beta)
}

/// A single fermionic level with `beta eps = 40`, all but empty: its
/// space, Hamiltonian and mode.
pub(crate) fn empty_level(beta: f64) -> (Space, Expr, FactorId) {
    level(40.0 / beta)
}

/// A single fermionic level of the energy `eps`: its space, Hamiltonian
/// and mode.
fn level(eps: f64) -> (Space, Expr, FactorId) {
    let mode = FactorId::new(0);
    let space = Space::new(vec![Factor::Fermion {
        site: 0,
        orbital: 0,
        spin: Spin::Up,
    }])
    .expect("Space::new");
    let h = Expr::new(Complex::from(eps), vec![Elem::Number(mode)]);
    (space, h, mode)
}

/// The Hubbard atom `(u, mu)`: its space, Hamiltonian and the spin-up
/// and spin-down modes.
pub(crate) fn atom(u: f64, mu: f64) -> (Space, Expr, FactorId, FactorId) {
    let model = hubbard_chain(1, 0.0, u, mu).expect("atom");
    let (up, down) = (model.mode(0, Spin::Up), model.mode(0, Spin::Down));
    (model.space, model.hamiltonian, up, down)
}

/// The dense eigenvalues of `h` on the whole `space` and, per
/// eigenstate, the diagonal element of the time-ordered product
/// `ops[0](times[0]) ... ops[k-1](times[k-1]) last` in the eigenbasis,
/// `ops[0]` sitting at the latest time:
/// `<m| ops[0](times[0]) ... last |m>`.
pub(crate) fn ordered_diagonal(
    space: &Space,
    h: &Expr,
    ops: &[&Expr],
    times: &[f64],
    last: &Expr,
) -> (Vec<f64>, Vec<Complex>) {
    let whole = Sector::new(space, &[]).expect("sector");
    let dense = |op: &Expr| op.assemble(space, &whole, &whole, 0.0).expect("block");
    let (evals, vectors) = eigh(&dense(h)).expect("eigh");
    let rotate = |op: &Expr| vectors.adjoint().matmul(&dense(op)).matmul(&vectors);
    let mut product = rotate(last);
    for (op, &tau) in ops.iter().zip(times).rev() {
        let mut evolved = rotate(op);
        for i in 0..evals.len() {
            for j in 0..evals.len() {
                let phase = (tau * (evals[i] - evals[j])).exp();
                evolved.set(i, j, evolved.get(i, j).scale(phase));
            }
        }
        product = evolved.matmul(&product);
    }
    let diagonal = (0..evals.len()).map(|m| product.get(m, m)).collect();
    (evals, diagonal)
}

/// The Boltzmann weights of the dense `evals` at the inverse
/// temperature `beta`, normalized to sum to one.
pub(crate) fn dense_weights(evals: &[f64], beta: f64) -> Vec<f64> {
    let emin = evals.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
    let z: f64 = weights.iter().sum();
    weights.iter().map(|w| w / z).collect()
}

/// The nodes and the weights of the Gauss-Legendre rule of `n` points
/// on `[0, 1]`.
pub(crate) fn gauss(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for k in 1..=n {
        // Newton's method on the Legendre polynomial of degree `n`,
        // started near its `k`-th root on `[-1, 1]`
        let mut x = (PI * (k as f64 - 0.25) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (previous, current) = legendre(n, x);
            let step = current * (x * x - 1.0) / (n as f64 * (x * current - previous));
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let (previous, current) = legendre(n, x);
        let derivative = n as f64 * (x * current - previous) / (x * x - 1.0);
        nodes.push(0.5 * (1.0 - x));
        weights.push(1.0 / ((1.0 - x * x) * derivative * derivative));
    }
    (nodes, weights)
}

/// The Legendre polynomials of degrees `n - 1` and `n` at `x`.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    for degree in 2..=n {
        let next = ((2 * degree - 1) as f64 * x * current - (degree - 1) as f64 * previous)
            / degree as f64;
        previous = current;
        current = next;
    }
    (previous, current)
}

/// The two coherent valence levels: `v1` at `-1`, `v2` at `-0.4`, the
/// core level at `-5`, the two levels mixed by `0.6 + 0.35 i` before the
/// quench.
pub(crate) fn coherent_levels() -> CoherentLevels {
    let space = Space::new(
        (0..3)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("Space::new");
    let level =
        |a: usize, eps: f64| Expr::new(Complex::from(eps), vec![Elem::Number(FactorId::new(a))]);
    let lift = |a: usize| {
        Expr::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(a)),
                Elem::Annihilate(FactorId::new(2)),
            ],
        )
    };
    let h1 = level(0, -1.0) + level(1, -0.4) + level(2, -5.0);
    let h0 = h1.clone()
        + hermitian_pair(
            &[
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
            ],
            Complex::new(0.6, 0.35),
        );
    // `|1>` holds `v1` and `c`, `|2>` holds `v2` and `c`, `n` holds `v1`
    // and `v2`
    let initial = Sector::from_states(&space, vec![0b101, 0b110]).expect("sector");
    let opts = DiagOpts::default();
    let quench = SpectralQuench::quench_constant(
        &h0,
        &h1,
        &space,
        &[BlockBasis::Fock(initial.clone())],
        60.0,
        &opts,
    )
    .expect("quench");
    let hole = diagonalize(
        &h1,
        &space,
        &[BlockBasis::Fock(
            Sector::from_states(&space, vec![0b011]).expect("sector"),
        )],
        &opts,
    )
    .expect("hole");
    // the ground state of `h0` over the Fock states `|1>`, `|2>`
    let (_, ground) = eigh(
        &h0.assemble(&space, &initial, &initial, 0.0)
            .expect("assemble"),
    )
    .expect("eigh");
    let vectors = &quench.post().blocks()[0].evecs;
    // a vector over the Fock states `|1>`, `|2>`, in the eigenbasis
    let rotate = |fock: [Complex; 2]| -> [Complex; 2] {
        std::array::from_fn(|k| (0..2).map(|r| vectors.get(r, k).conj() * fock[r]).sum())
    };
    // over the Fock states `<n| D |1>` and `<n| D |2>` are `1` and `-1`,
    // and so are `<1| D^dag |n>` and `<2| D^dag |n>`
    let signs = [Complex::ONE, Complex::from(-1.0)];
    CoherentLevels {
        c: rotate([ground.get(0, 0), ground.get(1, 0)]),
        absorption: rotate(signs),
        emission: rotate(signs),
        energies: [
            quench.post().blocks()[0].evals[0],
            quench.post().blocks()[0].evals[1],
            hole.blocks()[0].evals[0],
        ],
        quench,
        hole,
        d: lift(0) + lift(1),
    }
}

/// The largest distance of the values `found` to `expected`,
/// relative to the largest expected value.
pub(crate) fn gap(found: &[Complex], expected: &[Complex]) -> f64 {
    let scale = expected
        .iter()
        .map(|z| z.abs())
        .fold(0.0, f64::max)
        .max(1e-300);
    found
        .iter()
        .zip(expected)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0, f64::max)
        / scale
}

/// A random vector.
pub(crate) fn random(n: usize, rng: &mut Rng) -> Vec<Complex> {
    (0..n)
        .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
        .collect()
}

/// Whether the `found` are as many as the `expected` and each one
/// within `tolerance` of that of its rank; `what` names the
/// comparison in the failure.
pub(crate) fn agree_within(what: &str, found: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(
        found.len(),
        expected.len(),
        "{what}: {found:?} against {expected:?}"
    );
    for (a, b) in found.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{what}: {a} against {b}, the whole lists {found:?} and {expected:?}"
        );
    }
}

/// The sectors of 1 to 4 particles of the 6-site Hubbard chain: the
/// blocks of 12, 66, 220 and 495 states.
pub(crate) fn sharded_chain() -> (Space, Expr, Vec<BlockBasis>) {
    let (space, h) = hubbard(6, 1.0, 4.0, 2.0);
    let blocks: Vec<BlockBasis> = (1..=4)
        .map(|n| BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(n)]).expect("sector")))
        .collect();
    assert_eq!(
        blocks.iter().map(BlockBasis::len).collect::<Vec<_>>(),
        [12, 66, 220, 495]
    );
    (space, h, blocks)
}

/// The positions of the blocks the shard `index` of `count` holds in
/// a list of `len` blocks.
pub(crate) fn held_of(len: usize, index: usize, count: usize) -> Vec<usize> {
    (0..len).filter(|b| b % count == index).collect()
}
