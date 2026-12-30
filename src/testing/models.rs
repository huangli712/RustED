//
// Project : RustED (风荷)
// File    : src/testing/models.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the model Hamiltonians of the unit tests and the symmetries on
//           them
//

use std::array::from_fn;

use fir::complex::Complex;

use crate::atomic::{CoulombTensor, CrystalField, SlaterShell, SlaterShells};
use crate::blocks::{BlockBasis, Parity, ParityBasis, ProjectionRepr};
use crate::diagonalization::{DiagonalizationOpts, Diagonalized};
use crate::hilbert::{Charge, Factor, FactorId, Sector, Space, Spin};
use crate::models::{Heisenberg, Hopping, Lattice, Model};
use crate::operators::{Elem, Expr};
use crate::realtime::SpectralQuench;
use crate::symmetry::{SymmetrySpec, TimeReversal};
use crate::xray::{Transition, TransitionKind, ValenceShell};

use crate::atomic::{crystal_field, spin_orbit};
use crate::dense::{eigh, with_spin};
use crate::diagonalization::diagonalize;
use crate::models::{heisenberg_cluster, hubbard_chain, hubbard_cluster, hubbard_lattice};
use crate::operators::hermitian_pair;
use crate::symmetry::{particle_hole, spin_inversion};
use crate::testing::operators::number_operator;
use crate::testing::space::fermions;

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
pub(crate) fn ring_symmetries(model: &Model, sites: usize) -> SymmetrySpec {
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
    SymmetrySpec {
        involution: spin_inversion(&pairs),
        pairs,
        rotation,
        reflection,
        ..SymmetrySpec::default()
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
                    if !matches!(projection.kind(), ProjectionRepr::Dense(_)) && !projection.is_empty()
            )
        })
        .collect()
}

/// A chain of `n_sites` Hubbard sites (see `models::hubbard_chain`).
pub(crate) fn hubbard(n_sites: usize, t: f64, u: f64, mu: f64) -> (Space, Expr) {
    let model = hubbard_chain(n_sites, t, u, mu).expect("chain");
    (model.space, model.hamiltonian)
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
            Complex::new(0.6, 0.35),
            &[
                Elem::Create(FactorId::new(0)),
                Elem::Annihilate(FactorId::new(1)),
            ],
        );
    // `|1>` holds `v1` and `c`, `|2>` holds `v2` and `c`, `n` holds `v1`
    // and `v2`
    let initial = Sector::from_states(&space, vec![0b101, 0b110]).expect("sector");
    let opts = DiagonalizationOpts::default();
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
        from_fn(|k| (0..2).map(|r| vectors.get(r, k).conj() * fock[r]).sum())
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
                    coef,
                    &[
                        Elem::Create(FactorId::new(site)),
                        Elem::Annihilate(FactorId::new((site + 1) % length)),
                    ],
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

/// The symmetries of a Hubbard ring.
pub(crate) fn symmetries_of(model: &Model) -> SymmetrySpec {
    ring_symmetries(model, model.space.n_factors() / 2)
}

/// The spin-1/2 Heisenberg chain of `sites` sites of the exchange
/// `1`, open or a `ring`, in the `field` on `S^z`.
pub(crate) fn chain(sites: usize, field: f64, ring: bool) -> Model {
    heisenberg_cluster(&Heisenberg {
        s2: vec![1; sites],
        bonds: (0..if ring { sites } else { sites - 1 })
            .map(|i| (i, (i + 1) % sites, 1.0, 1.0))
            .collect(),
        field,
    })
    .expect("model")
}

/// The Hubbard ring of `sites` sites: the hopping `1` through the
/// `flux` in units of `2 pi`, and `U = 4` on every site.
pub(crate) fn flux_ring(sites: usize, flux: f64) -> Model {
    let chain = Lattice::chain(sites, true).expect("chain");
    let hopping = Hopping { t: vec![1.0], flux };
    hubbard_lattice(&chain, &hopping, &vec![4.0; sites], 0.0).expect("model")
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

/// The pairs `(up, down)` of the `sites` sites of a lattice model,
/// the spin `s` of the site `i` being the mode `2 i + s`.
pub(crate) fn pairs(sites: usize) -> Vec<(FactorId, FactorId)> {
    (0..sites)
        .map(|site| (FactorId::new(2 * site), FactorId::new(2 * site + 1)))
        .collect()
}

/// The images of an involution on the eight states of three fermions
/// for the eigenspace of the `parity`: the states `0` and `1`, `2`
/// and `3` exchanged, the others fixed; the phase `-1` on the second
/// pair and on the fixed states `5` and `7`.
pub(crate) fn images(sector: &Sector, parity: Parity) -> ParityBasis {
    ParityBasis::new(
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
        pairs: vec![],
    };
    let coulomb = Expr::from_coulomb(
        &space,
        &CoulombTensor::from_slater(&shells).expect("tensor"),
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
