//
// Project : RustED (风荷)
// File    : src/testing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : deterministic random matrices and model Hamiltonians for
//           the unit tests
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::rng::{Rng as _, Xorshift64};
use fir::toml::{Table, Value};

use fir::linalg::{random_hermitian_matrix, slice_dotc};
use fir::math::{lorentzian, max_abs_diff};
use fir::testing::{is_close, is_close_complex, is_close_complex_slices, is_close_slices};

use crate::atomic::{CoulombTensor, CrystalField, SlaterShell, SlaterShells};
use crate::basis::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::bath::Bath;
use crate::blocks::{BlockBasis, ImageBasis, Kind, Parity, Projection};
use crate::correlation::SpectralQuench;
use crate::dense::Matrix;
use crate::diagonalization::{DiagOpts, Diagonalized, PartialThermalState};
use crate::error::Error;
use crate::greens::{LehmannOpts, SingleParticleGreen};
use crate::lineshape::Broadening;
use crate::models::{Heisenberg, Hopping, Lattice, Model};
use crate::ops::{Action, Elem, Expr, Term};
use crate::spectroscopy::{Transition, TransitionKind, ValenceShell};
use crate::symmetry::{Symmetries, TimeReversal};
use crate::thermal::ThermalState;

use crate::atomic::{crystal_field, spin_orbit};
use crate::dense::{eigh, with_spin};
use crate::diagonalization::{diagonalize, shifted};
use crate::greens::lehmann_single;
use crate::models::{heisenberg_model, hubbard_chain, hubbard_cluster, hubbard_lattice};
use crate::ops::{coulomb_expr, hermitian_pair};
use crate::symmetry::{particle_hole, spin_inversion};
use crate::vector::inner;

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
        ..Symmetries::default()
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
pub(crate) fn hermitian(n: usize, real: bool, rng: &mut Xorshift64) -> Matrix {
    Matrix::from_vec(
        n,
        n,
        random_hermitian_matrix(n, real, rng).as_slice().to_vec(),
    )
}

/// A chain of `n_sites` Hubbard sites (see `models::hubbard_chain`).
pub(crate) fn hubbard(n_sites: usize, t: f64, u: f64, mu: f64) -> (Space, Expr) {
    let model = hubbard_chain(n_sites, t, u, mu).expect("chain");
    (model.space, model.hamiltonian)
}

/// The particle-number sectors of `space` as Fock blocks, the ones
/// that hold a state: a space holding another kind of factor has
/// fewer of them.
pub(crate) fn fock_blocks(space: &Space) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
        .filter(|block| !block.is_empty())
        .collect()
}

/// The particle-number sectors of `space` as blocks, the ones that
/// hold a state, the odd ones projected onto a subspace with a general
/// transform: the one-particle sector onto all of its states, the
/// others onto half of them.
pub(crate) fn mixed_blocks(space: &Space, rng: &mut Xorshift64) -> Vec<BlockBasis> {
    (0..=space.n_factors())
        .filter_map(|k| {
            let sector = Sector::new(space, &[Charge::NFermion(k)]).expect("sector");
            if sector.is_empty() {
                return None;
            }
            let states = sector.len();
            if k % 2 == 0 {
                return Some(BlockBasis::Fock(sector));
            }
            let cols = if k == 1 { states } else { states.div_ceil(2) };
            let transform = Matrix::from_vec(
                states,
                cols,
                (0..states * cols)
                    .map(|_| Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
                    .collect(),
            );
            Some(BlockBasis::Projected(
                Projection::new(sector, transform).expect("projection"),
            ))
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

/// A vector of `n` random numbers of both parts in `[-0.5, 0.5)`.
pub(crate) fn random(n: usize, rng: &mut Xorshift64) -> Vec<Complex> {
    (0..n).map(|_| rng.rand_complex(1.0)).collect()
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
            is_close(*a, *b, tolerance, tolerance),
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

/// The explicit Lehmann sum `sum_n p_n sum_m <n|b|m><m|a|n>
/// L_eta(omega - (E_m - E_n))` over the `states`, each with its
/// source sector, its vector and its weight, at every frequency of
/// the `grid` with its broadening: `a` maps the source to the sector
/// `to_a` and `b` maps `to_b` back to it; by dense matrices.
pub(crate) fn lehmann_sum(
    h: &Expr,
    a: &Expr,
    b: Option<&Expr>,
    space: &Space,
    states: &[(Sector, Vec<Complex>, f64)],
    targets: (&Sector, &Sector),
    grid: (&[f64], f64),
) -> Vec<Complex> {
    let (to_a, to_b) = targets;
    let (omega, eta) = grid;
    let (energies, vectors) = eigen(h, space, to_a);
    let mut found = vec![Complex::ZERO; omega.len()];
    for (source, state, weight) in states {
        // the energy of the state, in its own sector
        let dense = h.assemble(space, source, source, 0.0).expect("assemble");
        let energy = inner(state, &applied(&dense, state)).re;
        // `v = a|n>` on the eigenstates of the target of `a`
        let image = applied(
            &a.assemble(space, source, to_a, 0.0).expect("assemble"),
            state,
        );
        let v: Vec<Complex> = (0..energies.len())
            .map(|m| inner(&column(&vectors, m), &image))
            .collect();
        // `w = b^dag|n>` there: `b` maps `to_b` to the source, its
        // adjoint maps the source to `to_b`
        let raised = match b {
            None => image,
            Some(b) => {
                let back = b
                    .assemble(space, to_b, source, 0.0)
                    .expect("assemble")
                    .adjoint();
                applied(&back, state)
            }
        };
        let w: Vec<Complex> = (0..energies.len())
            .map(|m| inner(&column(&vectors, m), &raised))
            .collect();
        for m in 0..energies.len() {
            let strength = Complex::from(*weight) * (w[m].conj() * v[m]);
            for (x, &omega) in found.iter_mut().zip(omega) {
                *x +=
                    strength * Complex::from(lorentzian(omega - (energies[m] - energy), 0.0, eta));
            }
        }
    }
    found
}

/// The ring of `length` spinless fermions of the hopping `t`: its
/// space, the Hamiltonian, the current and the kinetic energy of the
/// bonds, a bond `(i, j)` as `builders` writes it,
/// `t (e^{i phi} c^dag_i c_j + h.c.)`: the coefficient of the forward
/// term is `t` for the Hamiltonian, `i t` for its first derivative
/// and `- t` for its second one.
pub(crate) fn spinless(length: usize, t: f64) -> (Space, Expr, Expr, Expr) {
    let space = Space::new(
        (0..length)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("Space::new");
    let bonds = |coef: Complex| -> Expr {
        (0..length)
            .map(|site| {
                hermitian_pair(
                    &[
                        Elem::Create(FactorId::new(site)),
                        Elem::Annihilate(FactorId::new((site + 1) % length)),
                    ],
                    coef,
                )
            })
            .reduce(|a, b| a + b)
            .expect("a ring")
    };
    (
        space,
        bonds(Complex::from(t)),
        bonds(Complex::new(0.0, t)),
        bonds(Complex::from(-t)),
    )
}

/// The dense thermodynamics of the Fock `sector` at the inverse
/// temperature `beta`, by `eigh`: the energy, the entropy, the heat
/// capacity and `<O>` of every operator of `observables`.
pub(crate) fn dense(
    h: &Expr,
    observables: &[Expr],
    space: &Space,
    sector: &Sector,
    beta: f64,
) -> (f64, f64, f64, Vec<f64>) {
    let block = h.assemble(space, sector, sector, 0.0).expect("assemble");
    let (e, v) = eigh(&block).expect("eigh");
    let weights: Vec<f64> = e.iter().map(|x| (-beta * (x - e[0])).exp()).collect();
    let z: f64 = weights.iter().sum();
    let mean =
        |f: &dyn Fn(f64) -> f64| weights.iter().zip(&e).map(|(w, x)| w * f(*x)).sum::<f64>() / z;
    let energy = mean(&|x| x);
    let second = mean(&|x| x * x);
    let values = observables
        .iter()
        .map(|op| {
            let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
            let rotated = v.adjoint().matmul(&dense).matmul(&v);
            (0..e.len())
                .map(|n| weights[n] * rotated.get(n, n).re)
                .sum::<f64>()
                / z
        })
        .collect();
    (
        energy,
        z.ln() + beta * (energy - e[0]),
        beta * beta * (second - energy * energy),
        values,
    )
}

/// The symmetries of a Hubbard ring.
pub(crate) fn symmetries_of(model: &Model) -> Symmetries {
    ring_symmetries(model, model.space.n_factors() / 2)
}

/// Whether two lists of matrices agree entry by entry.
pub(crate) fn matrices_agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
    found.len() == exact.len()
        && found.iter().zip(exact).all(|(f, e)| {
            f.nrows() == e.nrows()
                && f.ncols() == e.ncols()
                && (0..f.nrows()).all(|i| {
                    (0..f.ncols())
                        .all(|j| is_close_complex(f.get(i, j), e.get(i, j), tolerance, 0.0))
                })
        })
}

/// The hopping `c^dag_{i up} c_{j up} + h.c.` between the sites `i`
/// and `j`: Hermitian, not commuting with a Hubbard Hamiltonian of a
/// finite `U`.
pub(crate) fn hopping(i: usize, j: usize) -> Expr {
    Expr::from_terms(vec![
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(2 * i)),
                Elem::Annihilate(FactorId::new(2 * j)),
            ],
        ),
        Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(2 * j)),
                Elem::Annihilate(FactorId::new(2 * i)),
            ],
        ),
    ])
}

/// Every state of the Fock `sector` at the inverse temperature
/// `beta`, with the weight `e^{-beta (E - E_min)} / Z`.
pub(crate) fn thermal_states(
    h: &Expr,
    space: &Space,
    sector: &Sector,
    beta: f64,
) -> Vec<(Sector, Vec<Complex>, f64)> {
    let (energies, vectors) = eigen(h, space, sector);
    let weights: Vec<f64> = energies
        .iter()
        .map(|energy| (-beta * (energy - energies[0])).exp())
        .collect();
    let kept: f64 = weights.iter().sum();
    energies
        .iter()
        .zip(&weights)
        .enumerate()
        .map(|(n, (_, weight))| (sector.clone(), column(&vectors, n), weight / kept))
        .collect()
}

/// The states of the ground level of the Fock `sector`, each with
/// the weight `1 / g`.
pub(crate) fn ground_states(
    h: &Expr,
    space: &Space,
    sector: &Sector,
) -> Vec<(Sector, Vec<Complex>, f64)> {
    let (energies, vectors) = eigen(h, space, sector);
    let states: Vec<Vec<Complex>> = energies
        .iter()
        .enumerate()
        .filter(|(_, energy)| (**energy - energies[0]).abs() <= 1e-8)
        .map(|(k, _)| column(&vectors, k))
        .collect();
    let weight = 1.0 / states.len() as f64;
    states
        .into_iter()
        .map(|state| (sector.clone(), state, weight))
        .collect()
}

/// The spin-1/2 Heisenberg chain of `sites` sites of the exchange
/// `1`, open or a `ring`, in the `field` on `S^z`.
pub(crate) fn chain(sites: usize, field: f64, ring: bool) -> Model {
    heisenberg_model(&Heisenberg {
        sites: vec![1; sites],
        bonds: (0..if ring { sites } else { sites - 1 })
            .map(|i| (i, (i + 1) % sites, 1.0, 1.0))
            .collect(),
        field,
    })
    .expect("model")
}

/// The sorted eigenvalues of the Hamiltonian of the `model` on the
/// `blocks`.
pub(crate) fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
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

/// The sorted eigenvalues of the Hamiltonian of the `model` on its
/// whole space, as one Fock block.
pub(crate) fn whole_spectrum(model: &Model) -> Vec<f64> {
    let sector = Sector::new(&model.space, &[]).expect("sector");
    spectrum(model, &[BlockBasis::Fock(sector)])
}

/// The weights `U diag(w) U^dag` of the `levels` `(eps, w)` in the
/// basis of the modes, `U` the rotation of the cosine `cos` and the
/// sine `sin`: not diagonal unless the weights of a level are equal.
pub(crate) fn rotated(levels: &[(f64, [f64; 2])], cos: f64, sin: f64) -> Vec<(f64, Matrix)> {
    levels
        .iter()
        .map(|&(eps, w)| {
            let mut weight = Matrix::zeros_shape(2, 2);
            weight.set(0, 0, Complex::from(w[0] * cos * cos + w[1] * sin * sin));
            weight.set(1, 1, Complex::from(w[0] * sin * sin + w[1] * cos * cos));
            weight.set(0, 1, Complex::from(w[0] * cos * sin - w[1] * sin * cos));
            weight.set(1, 0, weight.get(0, 1));
            (eps, weight)
        })
        .collect()
}

/// The Lehmann representation of all the channels among the first
/// `n` modes of the thermal state.
pub(crate) fn lehmann(state: &ThermalState, n: usize) -> SingleParticleGreen {
    let channels = (0..n)
        .flat_map(|a| (0..n).map(move |b| (FactorId::new(a), FactorId::new(b))))
        .collect();
    lehmann_single(
        state,
        LehmannOpts {
            channels,
            ..Default::default()
        },
    )
    .expect("lehmann")
}

/// `coef` times the product of the number operators of `a` and `b`.
pub(crate) fn pair(coef: f64, a: usize, b: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![
            Elem::Number(FactorId::new(a)),
            Elem::Number(FactorId::new(b)),
        ],
    )])
}

/// The hybridization matrix `sum_k W_k / (z - eps_k)` of the `levels`.
pub(crate) fn matrix_star(levels: &[(f64, Matrix)], z: Complex) -> Matrix {
    let order = levels[0].1.nrows();
    let mut out = Matrix::zeros_shape(order, order);
    for &(eps, ref weight) in levels {
        let factor = Complex::ONE / (z - Complex::from(eps));
        for a in 0..order {
            for b in 0..order {
                out.set(a, b, out.get(a, b) + weight.get(a, b) * factor);
            }
        }
    }
    out
}

/// The sorted eigenvalues of the `expr` on the `blocks` of the
/// `space`.
pub(crate) fn block_spectrum(expr: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<f64> {
    let diagonalized: Diagonalized =
        diagonalize(expr, space, blocks, &DiagOpts::default()).expect("diagonalize");
    let mut values: Vec<f64> = diagonalized
        .blocks()
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// The dense Hamiltonian of the model on the sector of the charges.
pub(crate) fn hamiltonian_block(model: &Model, charges: &[Charge]) -> Matrix {
    let sector = Sector::new(&model.space, charges).expect("sector");
    model
        .hamiltonian
        .assemble(&model.space, &sector, &sector, 0.0)
        .expect("assemble")
}

/// The product of the matrix `a` and the vector `x`.
fn times(a: &Matrix, x: &[Complex]) -> Result<Vec<Complex>, Error> {
    let mut y = vec![Complex::ZERO; a.nrows()];
    for (i, y_i) in y.iter_mut().enumerate() {
        for (j, &x_j) in x.iter().enumerate() {
            *y_i += a.get(i, j) * x_j;
        }
    }
    Ok(y)
}

/// The product by the matrix `a`, which the closure owns: it
/// outlives `a`.
pub(crate) fn product_with(a: Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
    move |x| times(&a, x)
}

/// Whether two sorted lists of eigenvalues agree value by value.
pub(crate) fn agree(a: &[f64], b: &[f64], tolerance: f64) -> bool {
    is_close_slices(a, b, tolerance, 0.0)
}

/// The largest `|a_ij - b_ij|`.
pub(crate) fn deviation(a: &Matrix, b: &Matrix) -> f64 {
    max_abs_diff(a.raw(), b.raw())
}

/// The product of two matrices.
pub(crate) fn product(a: &[Vec<Complex>], b: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
    (0..a.len())
        .map(|i| {
            (0..b[0].len())
                .map(|j| (0..b.len()).map(|k| a[i][k] * b[k][j]).sum::<Complex>())
                .collect()
        })
        .collect()
}

/// The value of the key `name` of the table of a fixture: a fixture
/// without it is mistaken.
pub(crate) fn entry<'a>(table: &'a Table, name: &str) -> &'a Value {
    table
        .get(name)
        .unwrap_or_else(|| panic!("no {name} in the fixture"))
}

/// The value at the `path` of the table of a fixture, its keys one after
/// the other: a fixture without it is mistaken.
pub(crate) fn along<'a>(table: &'a Table, path: &[&str]) -> &'a Value {
    table
        .lookup(path)
        .unwrap_or_else(|| panic!("no {} in the fixture", path.join(".")))
}

/// The table of the `value`.
pub(crate) fn table(value: &Value) -> &Table {
    match value {
        Value::Table(found) => found,
        other => panic!("a table, not {}", other.type_name()),
    }
}

/// The items of the list `value`.
pub(crate) fn list(value: &Value) -> &[Value] {
    match value {
        Value::Array(items) => items,
        other => panic!("a list, not {}", other.type_name()),
    }
}

/// The tables of the array of tables `value`.
pub(crate) fn tables(value: &Value) -> &[Table] {
    match value {
        Value::TableArray(found) => found,
        other => panic!("an array of tables, not {}", other.type_name()),
    }
}

/// The number `value`, a float or an integer.
pub(crate) fn number(value: &Value) -> f64 {
    match value {
        Value::Float(found) => *found,
        Value::Integer(found) => *found as f64,
        other => panic!("a number, not {}", other.type_name()),
    }
}

/// The text `value`.
pub(crate) fn text(value: &Value) -> &str {
    match value {
        Value::String(found) => found,
        other => panic!("a text, not {}", other.type_name()),
    }
}

/// The numbers of a list of the fixture.
pub(crate) fn numbers(value: &Value) -> Vec<f64> {
    list(value).iter().map(number).collect()
}

/// The given `value` is within `1e-12` relative of `expected`.
pub(crate) fn close(value: f64, expected: f64, what: &str) {
    let missed = (value - expected).abs();
    assert!(
        is_close(value, expected, 1e-12, 1e-12),
        "{what}: {value} against {expected}, missed {missed:e}"
    );
}

/// The diagonal matrix of the `entries`.
pub(crate) fn diagonal(entries: &[f64]) -> Matrix {
    let mut m = Matrix::zeros(entries.len());
    for (k, &e) in entries.iter().enumerate() {
        m.set(k, k, Complex::from(e));
    }
    m
}

/// Every `a` is `b` within `1e-12`, absolute and relative.
pub(crate) fn values_close(a: &[f64], b: &[f64]) -> bool {
    is_close_slices(a, b, 1e-12, 1e-12)
}

/// The Hubbard ring of `sites` sites: the hopping `1` through the
/// `flux` in units of `2 pi`, and `U = 4` on every site.
pub(crate) fn flux_ring(sites: usize, flux: f64) -> Model {
    let chain = Lattice::chain(sites, true).expect("chain");
    let hopping = Hopping { t: vec![1.0], flux };
    hubbard_lattice(&chain, &hopping, &vec![4.0; sites], 0.0).expect("model")
}

/// The adjoint of the matrix.
pub(crate) fn adjoint(a: &[Vec<Complex>]) -> Vec<Vec<Complex>> {
    (0..a[0].len())
        .map(|i| (0..a.len()).map(|j| a[j][i].conj()).collect())
        .collect()
}

/// `a x` for the dense `a`.
pub(crate) fn applied(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
    (0..a.nrows())
        .map(|m| (0..a.ncols()).map(|n| a.get(m, n) * x[n]).sum())
        .collect()
}

/// The Fock blocks of the `sectors`.
pub(crate) fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
    sectors.iter().cloned().map(BlockBasis::Fock).collect()
}

/// The eigenstates of the Hamiltonian on the Fock `sector`.
pub(crate) fn eigen(h: &Expr, space: &Space, sector: &Sector) -> (Vec<f64>, Matrix) {
    let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
    let (energies, vectors) = eigh(&dense).expect("eigh");
    (energies, vectors)
}

/// The largest departure of a matrix from Hermiticity.
pub(crate) fn hermiticity(m: &Matrix) -> f64 {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| (m.get(i, j) - m.get(j, i).conj()).abs()))
        .fold(0.0, f64::max)
}

/// `S^+` of the site `site`.
pub(crate) fn splus(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
}

/// The star bath `sum_a v_a^2 / (z - eps_a)`.
pub(crate) fn star(poles: &[(f64, f64)], z: Complex) -> Complex {
    poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
        acc + Complex::from(v * v) / (z - Complex::from(eps))
    })
}

/// `S^z` of the site `site`.
pub(crate) fn sz(site: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
}

/// The column `k` of the dense `a`.
pub(crate) fn column(a: &Matrix, k: usize) -> Vec<Complex> {
    (0..a.nrows()).map(|m| a.get(m, k)).collect()
}

/// The eigenvalues of the Hermitian matrix `h`, in ascending order.
pub(crate) fn eigenvalues(h: &Matrix) -> Vec<f64> {
    eigh(h).expect("eigh").0
}

/// `<x|y>`.
pub(crate) fn overlap(x: &[Complex], y: &[Complex]) -> Complex {
    slice_dotc(x, y)
}

/// The space of one Hubbard site, the modes `(up, down)`, and their
/// ids.
pub(crate) fn hubbard_site() -> (Space, Vec<FactorId>) {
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
    ])
    .expect("space");
    (space, vec![FactorId::new(0), FactorId::new(1)])
}

/// Two up and two down fermions, a boson with three levels and a
/// spin 1.
pub(crate) fn space() -> Space {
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

/// The space of `count` spinless fermionic modes and their ids.
pub(crate) fn modes(count: usize) -> (Space, Vec<FactorId>) {
    let space = Space::new(
        (0..count)
            .map(|site| Factor::Fermion {
                site,
                orbital: 0,
                spin: Spin::Up,
            })
            .collect(),
    )
    .expect("space");
    let ids = (0..count).map(FactorId::new).collect();
    (space, ids)
}

/// The product by the matrix `a`, which the closure borrows.
pub(crate) fn product_by(a: &Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
    move |x| times(a, x)
}

/// `coef` times the number operator of the mode `a`.
pub(crate) fn number_operator(coef: f64, a: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![Elem::Number(FactorId::new(a))],
    )])
}

/// A space of `n` fermionic modes on one site.
pub(crate) fn fermions(n: usize) -> Space {
    let factors = (0..n)
        .map(|a| Factor::Fermion {
            site: 0,
            orbital: a,
            spin: Spin::Up,
        })
        .collect();
    Space::new(factors).expect("Space::new")
}

/// The operator of the total number of fermions of the `space`.
pub(crate) fn total_number(space: &Space) -> Expr {
    Expr::from_terms(
        (0..space.n_factors())
            .map(|i| Term::new(Complex::ONE, vec![Elem::Number(FactorId::new(i))]))
            .collect(),
    )
}

/// `c_a^dag c_b`.
pub(crate) fn excitation(a: usize, b: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::ONE,
        vec![
            Elem::Create(FactorId::new(a)),
            Elem::Annihilate(FactorId::new(b)),
        ],
    )])
}

/// Assert two matrices agree entry by entry.
pub(crate) fn assert_close(a: &Matrix, b: &Matrix, tol: f64) {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert!(
                is_close_complex(a.get(i, j), b.get(i, j), tol, 0.0),
                "({i}, {j}): {} vs {}",
                a.get(i, j),
                b.get(i, j)
            );
        }
    }
}

/// A vector of the `dim` coordinates supported on the first
/// `support` of them, pseudo-random from the `seed`.
pub(crate) fn supported(dim: usize, support: usize, seed: u64) -> Vec<Complex> {
    let mut rng = Xorshift64::new(seed);
    (0..dim)
        .map(|k| {
            if k < support {
                Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5)
            } else {
                Complex::ZERO
            }
        })
        .collect()
}

/// The Hubbard model on the periodic `lattice`, the hopping `1` and
/// `U = 4` on every site, and the `(n, n)` sector of its space.
pub(crate) fn square(lattice: &Lattice, n: usize, mu: f64) -> (Model, Sector) {
    let hopping = Hopping {
        t: vec![1.0],
        flux: 0.0,
    };
    let u = vec![4.0; lattice.sites()];
    let model = hubbard_lattice(lattice, &hopping, &u, mu).expect("model");
    let sector = Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
    (model, sector)
}

/// A space of three spinless fermions.
pub(crate) fn three() -> Space {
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

/// The translations of the modes by one cell along the two axes of
/// the `lattice`: the image of every factor, the spin `s` of a site
/// going to the spin `s` of its image.
pub(crate) fn translations(lattice: &Lattice) -> (Vec<FactorId>, Vec<FactorId>) {
    let along = |axis: usize| -> Vec<FactorId> {
        let shift = lattice.shift(axis).expect("shift");
        (0..lattice.sites())
            .flat_map(|site| [2 * shift[site], 2 * shift[site] + 1])
            .map(FactorId::new)
            .collect()
    };
    (along(0), along(1))
}

/// The hybridization function vanishing identically: `count`
/// matrices of `orbitals x orbitals`.
pub(crate) fn none(orbitals: usize, count: usize) -> Vec<Matrix> {
    vec![Matrix::zeros_shape(orbitals, orbitals); count]
}

/// The given `value` is within `1e-11` relative of `expected`.
pub(crate) fn close_loosely(value: f64, expected: f64, what: &str) {
    assert!(
        is_close(value, expected, 1e-11, 1e-11),
        "{what}: {value} against {expected}"
    );
}

/// Space of `modes` spin-up fermions.
pub(crate) fn spin_up_fermions(modes: usize) -> Space {
    let factors: Vec<Factor> = (0..modes)
        .map(|site| Factor::Fermion {
            site,
            orbital: 0,
            spin: Spin::Up,
        })
        .collect();
    Space::new(factors).expect("Space::new")
}

/// The product by the diagonal operator of the `entries`.
pub(crate) fn diagonal_product(
    entries: Vec<f64>,
) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
    move |x| {
        Ok(x.iter()
            .zip(&entries)
            .map(|(&x, &d)| x * Complex::from(d))
            .collect())
    }
}

/// Whether the `bath` reproduces the star `poles` at the `points`,
/// up to `tolerence` times `1 + |Delta|`.
pub(crate) fn reproduces(
    bath: &Bath,
    poles: &[(f64, f64)],
    points: &[Complex],
    tolerance: f64,
) -> bool {
    points.iter().all(|&z| {
        let exact = star(poles, z);
        (bath.delta(z).expect("delta") - exact).abs() <= tolerance * (1.0 + exact.abs())
    })
}

/// The pairs `(up, down)` of the `sites` sites of a lattice model,
/// the spin `s` of the site `i` being the mode `2 i + s`.
pub(crate) fn pairs(sites: usize) -> Vec<(FactorId, FactorId)> {
    (0..sites)
        .map(|site| (FactorId::new(2 * site), FactorId::new(2 * site + 1)))
        .collect()
}

/// The bytes of the sparse matrix of `expr` on the `sector`, built
/// with ample allowances.
pub(crate) fn table_bytes(space: &Space, expr: &Expr, sector: &Sector) -> usize {
    Action::within(space, expr, sector, true, usize::MAX, usize::MAX, true)
        .expect("table")
        .bytes()
}

/// The given `value` is within `1e-9` relative of `expected`.
pub(crate) fn within_relative(value: f64, expected: f64, what: &str) {
    assert!(
        (value - expected).abs() <= 1e-9 * value.abs(),
        "{what}: {value} against {expected}"
    );
}

/// The matrix of the expression on the whole `space`.
pub(crate) fn whole(space: &Space, expr: &Expr) -> Matrix {
    let all = Sector::new(space, &[]).expect("sector");
    expr.assemble(space, &all, &all, 0.0).expect("assemble")
}

/// The annihilator of the mode.
pub(crate) fn c(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(mode))])
}

/// The creation operator of the mode.
pub(crate) fn cd(mode: usize) -> Expr {
    Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(mode))])
}

/// The sector of the `charges` of the space of the `model`.
pub(crate) fn sector(model: &Model, charges: &[Charge]) -> Sector {
    Sector::new(&model.space, charges).expect("sector")
}

/// The images of an involution on the eight states of three fermions
/// for the eigenspace of the `parity`: the states `0` and `1`, `2`
/// and `3` exchanged, the others fixed; the phase `-1` on the second
/// pair and on the fixed states `5` and `7`.
pub(crate) fn images(sector: &Sector, parity: Parity) -> ImageBasis {
    ImageBasis::new(
        parity,
        vec![1, 0, 3, 2, 4, 5, 6, 7],
        vec![
            Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
            -Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
            Complex::ONE,
            -Complex::ONE,
        ],
        sector,
    )
    .expect("images")
}

/// The time reversal of the `sector` of the fermions of a lattice
/// model, every site one pair.
pub(crate) fn reversal(model: &Model, sector: &Sector) -> TimeReversal {
    let pairs = pairs(model.space.n_factors() / 2);
    TimeReversal::new(&model.space, sector, &pairs, &[]).expect("time reversal")
}

/// The ion with one electron in a `d` shell over a full `p` core
/// shell: the Coulomb repulsion, the spin-orbit coupling and a cubic
/// field of the valence shell, the core level at `-5`, the dipole
/// transition from the core shell to the valence one. The space holds
/// the ten valence spin orbitals, then the six core ones.
pub(crate) fn ion() -> (Space, Expr, Transition) {
    let space = fermions(16);
    let ids: Vec<FactorId> = (0..16).map(FactorId::new).collect();
    let (valence, core) = (ids[..10].to_vec(), ids[10..].to_vec());
    let shells = SlaterShells {
        shells: vec![SlaterShell {
            l: 2,
            f: vec![6.0, 5.0, 3.5],
        }],
        inter: vec![],
    };
    let coulomb = coulomb_expr(
        &space,
        &CoulombTensor::from_shells(&shells).expect("tensor"),
        &valence,
    )
    .expect("coulomb");
    let field = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("field"));
    let mut h = coulomb
        + Expr::from_one_body(&space, &valence, &spin_orbit(2, 0.25)).expect("spin orbit")
        + Expr::from_one_body(&space, &valence, &field).expect("field");
    for &c in &core {
        h = h + number_operator(-5.0, c.index());
    }
    let transition = Transition {
        core,
        valence,
        kind: TransitionKind::Dipole { radial: 1.0 },
        valence_shell: ValenceShell::Complete,
    };
    (space, h, transition)
}

/// Whether every element of `a` is within `tolerance` of the one of
/// `b`.
pub(crate) fn near(a: &[Complex], b: &[Complex], tolerance: f64) -> bool {
    is_close_complex_slices(a, b, tolerance, 0.0)
}

/// `(z - a)^-1 b` by the spectral decomposition, `a` Hermitian.
pub(crate) fn spectral(a: &Matrix, b: &[Complex], z: Complex) -> Vec<Complex> {
    let (values, vectors) = eigh(a).expect("eigh");
    let n = a.nrows();
    let mut x = vec![Complex::ZERO; n];
    for (k, &value) in values.iter().enumerate() {
        let overlap: Complex = b
            .iter()
            .enumerate()
            .map(|(i, &b_i)| vectors.get(i, k).conj() * b_i)
            .sum();
        let weight = overlap / (z - Complex::from(value));
        for (i, x_i) in x.iter_mut().enumerate() {
            *x_i += weight * vectors.get(i, k);
        }
    }
    x
}

/// `ups` spin-up fermions, `downs` spin-down fermions and `spins`
/// spins `1/2`, in this order: the bit of a slot is its position.
pub(crate) fn mixed(ups: usize, downs: usize, spins: usize) -> Space {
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

/// The trapped model of the plan: a diagonal operator of order 30
/// whose eight lowest levels, `-1` among them, are the lowest.
pub(crate) fn trap() -> Vec<f64> {
    let mut diagonal = vec![-1.0, 2.0, 2.5, 2.9, 3.0, 3.5, 4.0, 4.5, 4.9];
    diagonal.extend((0..21).map(|k| 10.0 + 1.5 * k as f64));
    diagonal
}

/// The absorption of the atom moves a core electron into the
/// valence orbital, keeping its spin.
pub(crate) fn absorption() -> Expr {
    excitation(0, 2) + excitation(1, 3)
}

/// The half width of the Lorentzian `broadening` of the options of a
/// test.
pub(crate) fn eta(broadening: Broadening) -> f64 {
    let Broadening::Lorentzian(eta) = broadening else {
        panic!("the options of the test broaden Lorentzian")
    };
    eta
}

/// Every number of `value` within `tolerance` of `expected`, number
/// by number.
pub(crate) fn agree_complex(value: &[Complex], expected: &[Complex], tolerance: f64, what: &str) {
    assert_eq!(value.len(), expected.len(), "{what}: the lengths");
    for (n, (x, y)) in value.iter().zip(expected).enumerate() {
        let missed = (*x - *y).abs();
        assert!(
            is_close_complex(*x, *y, tolerance, 0.0),
            "{what} at {n}: {x} against {y}, missed {missed:e}"
        );
    }
}

/// The dense spectrum of the `block` of `h`: the dense path on a
/// clone of the block, so that the dense form of the block itself is
/// never asked for.
pub(crate) fn dense_spectrum(space: &Space, h: &Expr, block: &BlockBasis) -> Diagonalized {
    let reference = block.clone();
    diagonalize(
        h,
        space,
        std::slice::from_ref(&reference),
        &DiagOpts::default(),
    )
    .expect("dense")
}

/// Whether the eigenvalues `found` by a search are the lowest ones
/// of the ascending `evals` of the dense spectrum: a search gives
/// one Ritz vector per distinct eigenvalue at least, a degenerate
/// partner may come with it or from `ground_level`, so the distinct
/// values of `found` are the first of the distinct values of
/// `evals`; `what` names the comparison in the failure.
pub(crate) fn agree_lowest(what: &str, found: &[f64], evals: &[f64], tolerance: f64) {
    let found = distinct(found);
    let expected = distinct(evals);
    agree_within(what, &found, &expected[..found.len()], tolerance);
}

/// The values of the ascending `evals` that differ from the one kept
/// before, two within `1e-8` of each other counted once: what a
/// search from one start vector reports.
pub(crate) fn distinct(evals: &[f64]) -> Vec<f64> {
    let mut kept: Vec<f64> = Vec::new();
    for &e in evals {
        if kept
            .last()
            .is_none_or(|&last| (e - last).abs() > 1e-8 * (1.0 + e.abs()))
        {
            kept.push(e);
        }
    }
    kept
}

/// The number of ways to choose `k` among `n`.
pub(crate) fn choose(n: usize, k: usize) -> usize {
    (1..=k).fold(1, |count, i| count * (n - k + i) / i)
}

/// The block of the multiplets of total spin `spin` of the sector
/// `(n, n)` of a ring of `sites` sites among the `blocks` of
/// `[SymmetryMethod::Numbers, SymmetryMethod::Su2]`: a block that keeps its
/// transform in a dense form, told by its number of states, the
/// number of the states of `S_z = spin` less that of `S_z = spin + 1`
/// (the singlets are `C(s, n)^2 - C(s, n + 1) C(s, n - 1)`).
pub(crate) fn multiplets_of(
    sites: usize,
    n: usize,
    spin: usize,
    blocks: &[BlockBasis],
) -> BlockBasis {
    let count = |dz: usize| choose(sites, n + dz) * choose(sites, n - dz);
    let dimension = count(spin) - count(spin + 1);
    blocks
        .iter()
        .find(|block| {
            matches!(
                block,
                BlockBasis::Projected(projection)
                    if matches!(projection.kind(), Kind::Dense(_))
                        && projection.from().len() == count(0)
                        && projection.len() == dimension
            )
        })
        .cloned()
        .unwrap_or_else(|| panic!("the block of S = {spin}, {dimension} states"))
}

/// Number of the states kept by the thermal enumeration `found`.
pub(crate) fn kept(found: &PartialThermalState) -> usize {
    found.blocks.iter().map(|block| block.evals.len()).sum()
}

/// The dense spectra of the `blocks`, ascending.
pub(crate) fn spectra(h: &Expr, space: &Space, blocks: &[BlockBasis]) -> Vec<Vec<f64>> {
    blocks
        .iter()
        .map(|basis| {
            let sector = basis.sector();
            if sector.is_empty() {
                return Vec::new();
            }
            let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
            eigh(&dense).expect("eigh").0
        })
        .collect()
}

/// What the thermal enumeration keeps, replayed on dense spectra.
pub(crate) struct Replay {
    /// The kept states of every block.
    kept: Vec<usize>,

    /// The blocks without a kept state.
    skipped: Vec<usize>,

    /// Whether the limit ended the enumeration.
    capped: bool,

    /// `Z_K`.
    z_kept: f64,

    /// The bound.
    bound: f64,
}

/// Replay the thermal enumeration on the dense `spectra`: the blocks
/// in order, a block skipped as a whole when its weight is at most
/// `cutoff Z_K`, every state of a block that is entered kept in
/// ascending order, the limit checked before every state but the
/// first, the rule of the tail after every state.
pub(crate) fn replay(
    spectra: &[Vec<f64>],
    beta: f64,
    cutoff: f64,
    max_states: usize,
) -> Result<Replay, Error> {
    let e_ref = spectra
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let mut kept = vec![0usize; spectra.len()];
    // every block owes its whole weight until it is entered
    let mut tails: Vec<f64> = spectra
        .iter()
        .map(|levels| {
            if levels.is_empty() {
                0.0
            } else {
                shifted(levels.len() as f64, -beta * (levels[0] - e_ref))
            }
        })
        .collect();
    let (mut skipped, mut z_kept) = (Vec::new(), 0.0f64);
    let (mut capped, mut done) = (false, false);
    for (b, levels) in spectra.iter().enumerate() {
        if levels.is_empty() {
            continue;
        }
        let whole = shifted(levels.len() as f64, -beta * (levels[0] - e_ref));
        if done || whole <= cutoff * z_kept {
            tails[b] = whole;
            skipped.push(b);
            continue;
        }
        if kept.iter().sum::<usize>() == max_states {
            return Err(Error::InvalidInput("replay: the limit".to_owned()));
        }
        while kept[b] < levels.len() && !done {
            if kept.iter().sum::<usize>() == max_states {
                capped = true;
                done = true;
                break;
            }
            z_kept += (-beta * (levels[kept[b]] - e_ref)).exp();
            kept[b] += 1;
            let last = levels[kept[b] - 1];
            tails[b] = shifted((levels.len() - kept[b]) as f64, -beta * (last - e_ref));
            if tails.iter().sum::<f64>() <= cutoff * z_kept {
                done = true;
            }
        }
        if kept[b] == levels.len() {
            tails[b] = 0.0;
        }
    }
    Ok(Replay {
        kept,
        skipped,
        capped,
        z_kept,
        bound: tails.iter().sum::<f64>() / z_kept,
    })
}

/// The largest distance between the kept eigenvalues of `found` and
/// the lowest dense ones, once the kept states, the skipped blocks,
/// `capped`, `Z_K` and the bound are those of the `replay`.
pub(crate) fn against_replay(
    found: &PartialThermalState,
    spectra: &[Vec<f64>],
    replay: &Replay,
) -> f64 {
    let kept: Vec<usize> = found.blocks.iter().map(|block| block.evals.len()).collect();
    assert_eq!(kept, replay.kept, "the kept states of every block");
    let skipped: Vec<usize> = found.skipped.iter().map(|(b, _)| *b).collect();
    assert_eq!(skipped, replay.skipped, "the skipped blocks");
    assert_eq!(found.capped, replay.capped, "capped");
    assert!(
        (found.z_kept - replay.z_kept).abs() <= 1e-9 * replay.z_kept,
        "{} against {}",
        found.z_kept,
        replay.z_kept
    );
    assert!(
        (found.bound - replay.bound).abs() <= 1e-6 * replay.bound + 1e-15,
        "{} against {}",
        found.bound,
        replay.bound
    );
    let mut worst = 0.0f64;
    for (block, levels) in found.blocks.iter().zip(spectra) {
        for ((kept, level), residual) in block.evals.iter().zip(levels).zip(&block.residuals) {
            worst = worst.max((kept - level).abs());
            assert!(*residual <= found.opts.tolerance, "{}", residual);
        }
    }
    worst
}
