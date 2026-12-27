//
// Project : RustED (风荷)
// File    : examples/nio/pair.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : two nickel sites on a bond with one bridging ligand orbital,
//           in the conventions of the single ion
//

//! The smallest cluster with two nickel sites: the `3d` shells of two Ni,
//! one bridging ligand orbital of the `e_g` symmetry and the `2p` shell
//! of the first site, built as the single ion of `model`. The bridging
//! orbital is an `e_g` ligand orbital of the single ion: its level
//! carries the cubic field of the ligand shell, and it hops with `V_eg`
//! to the `3z^2 - r^2` orbital of each site. The `3d` levels, the
//! core-hole terms and the exchange field of the tutorial are those of
//! the single ion, the field antiparallel on the two sites; with a core
//! hole the bridging orbital and the `3d` level of the second site keep
//! theirs (`Parameters::core_levels_shift`). The spin orbitals are, in
//! the order of their modes, the
//! `3d` of the first site, the bridging orbital, the `3d` of the second
//! site and the `2p` of the first site, the spin up of an orbital before
//! its spin down.
//!
//! With the spin-orbit coupling on no projection of the spin or of the
//! orbital angular momentum is conserved: the sectors fix the numbers of
//! electrons alone. The exchange of the two sites followed by a rotation
//! by `pi` about the `x` axis is a symmetry of the pair without a core
//! hole, the exchange fields being antiparallel; its two eigenspaces
//! halve the diagonalization of the neutral cluster. The states with a
//! core hole are not diagonalized, the spectra resolve them by a
//! resolvent (`pair_spectra`).

use rusted::dense::MatrixExt;
use std::collections::BTreeMap;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::atomic::{CoulombTensor, CrystalField, InterShell, SlaterShell, SlaterShells};
use rusted::blocks::{BlockBasis, Projection};
use rusted::diagonalization::BlockSpectrum;
use rusted::error::Error;
use rusted::hilbert::{Factor, FactorId, Sector, Space, Spin};
use rusted::operators::Expr;
use rusted::xray::{Transition, TransitionKind, ValenceShell};

use crate::model::{Field, Ion, Parameters};

use rusted::atomic::{crystal_field, spin_orbit};
use rusted::dense::with_spin;
use rusted::operators::coulomb_expr;
use rusted::xray::spectroscopy_sectors;

use crate::model::{field_matrix, level};

/// The valence electrons of the pair, `d^8 d^8 L^2`.
pub const N_VALENCE: usize = 18;

/// The `3d` orbital that faces the bridging orbital, `3z^2 - r^2`.
pub const SIGMA: usize = 0;

/// The spin orbitals `lo..hi`.
fn modes(lo: usize, hi: usize) -> Vec<FactorId> {
    (lo..hi).map(FactorId::new).collect()
}

/// The ten `3d` spin orbitals of the first site.
pub fn first_modes() -> Vec<FactorId> {
    modes(0, 10)
}

/// The two spin orbitals of the bridging orbital.
pub fn bridge_modes() -> Vec<FactorId> {
    modes(10, 12)
}

/// The ten `3d` spin orbitals of the second site.
pub fn second_modes() -> Vec<FactorId> {
    modes(12, 22)
}

/// The six `2p` spin orbitals of the first site.
pub fn core_modes() -> Vec<FactorId> {
    modes(22, 28)
}

/// The twenty-two valence spin orbitals.
pub fn valence_modes() -> Vec<FactorId> {
    modes(0, 22)
}

/// The Fock sector of `valence` electrons on the valence spin orbitals
/// beside `core` electrons in the `2p` shell.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
fn sector(space: &Space, valence: usize, core: usize) -> Result<Sector, Error> {
    Sector::from_occupations(
        space,
        &[
            (valence_modes().as_slice(), valence),
            (core_modes().as_slice(), core),
        ],
    )
}

/// The valence electrons of the pair beside the full `2p` shell.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn neutral_sector(space: &Space) -> Result<Sector, Error> {
    sector(space, N_VALENCE, 6)
}

/// The states with one `2p` hole the absorption reaches from
/// `neutral_sector`: one block, the Hamiltonian moving the hole among
/// the `2p` spin orbitals.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn hole_block(space: &Space) -> Result<BlockBasis, Error> {
    Ok(BlockBasis::Fock(sector(space, N_VALENCE + 1, 5)?))
}

/// The valence electrons of the ligand-hole cluster beside the full `2p`
/// shell.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn ligand_sector(space: &Space) -> Result<Sector, Error> {
    sector(space, N_VALENCE - 1, 6)
}

/// The states with one `2p` hole the absorption reaches from
/// `ligand_sector`.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn ligand_hole_block(space: &Space) -> Result<BlockBasis, Error> {
    Ok(BlockBasis::Fock(sector(space, N_VALENCE, 5)?))
}

/// The configuration `d^8 d^8 L^2` with the full `2p` shell: the block
/// the spectra of the pair with the second site decoupled live in, and
/// the one on which that pair separates into a monomer and the second
/// site.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn ionic_block(space: &Space) -> Result<BlockBasis, Error> {
    Ok(BlockBasis::Fock(Sector::from_occupations(
        space,
        &[
            (modes(0, 12).as_slice(), 10),
            (modes(12, 22).as_slice(), 8),
            (core_modes().as_slice(), 6),
        ],
    )?))
}

/// The states with one `2p` hole the absorption reaches from
/// `monomer_sector`.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn monomer_hole_block(space: &Space) -> Result<BlockBasis, Error> {
    Ok(BlockBasis::Fock(Sector::from_occupations(
        space,
        &[
            (modes(0, 12).as_slice(), 11),
            (modes(12, 22).as_slice(), 8),
            (core_modes().as_slice(), 5),
        ],
    )?))
}

/// The monomer beside the second site with the full `2p` shell: ten
/// electrons on the first site and the bridge, eight on the second
/// site. The pair with the second site decoupled closes on it, the
/// hopping of the first site to the bridge keeping the count of the two.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn monomer_sector(space: &Space) -> Result<Sector, Error> {
    Sector::from_occupations(
        space,
        &[
            (modes(0, 12).as_slice(), 10),
            (modes(12, 22).as_slice(), 8),
            (core_modes().as_slice(), 6),
        ],
    )
}

/// The symmetry of the pair without a core hole on the Fock states of
/// the `sector`: for each state the one it is carried to and its phase.
/// The symmetry is the exchange of the `3d` shells of the two sites
/// followed by a rotation by `pi` about the `x` axis: the rotation turns
/// `S_z` and the `zx` and `xy` orbitals over, the exchange carries the
/// field of the first site to the second one, and the antiparallel
/// exchange fields, the spin-orbit couplings, the cubic fields and the
/// hopping are kept. Each of the two is a one-body unitary `V` lifted to
/// the Fock space, `|s>` being carried to the product of its phases over
/// the electrons, `v_k`, with the sign of the sorting of the mapped
/// modes: the exchange sends the mode `k` of the `3d` shells to its
/// image in the other shell with the phase `1`, the rotation flips the
/// spin within the orbital with the phase `-i` times the sign of the
/// orbital.
///
/// # Errors
/// Returns `Error::InvalidInput` when a state leaves the sector under
/// the symmetry or when its phase is not real, a count of valence
/// electrons the phase of the spinors does not turn into a sign.
pub fn image_map(space: &Space, sector: &Sector) -> Result<Vec<(usize, f64)>, Error> {
    let bit = |k: usize| 1u128 << space.bit_offset(FactorId::new(k));
    let swapped = |k: usize| {
        if k < 10 {
            k + 12
        } else if k >= 12 {
            k - 12
        } else {
            k
        }
    };
    // `k ^ 1`: the spin flipped within the orbital
    let turned = |k: usize| -> (usize, Complex) {
        if (10..12).contains(&k) {
            return (k ^ 1, Complex::new(0.0, -1.0));
        }
        let a = if k < 10 { k / 2 } else { (k - 12) / 2 };
        let sign = if a == 1 || a == 4 { -1.0 } else { 1.0 };
        (k ^ 1, Complex::new(0.0, -sign))
    };
    let inversions = |list: &[usize]| -> usize {
        list.iter()
            .enumerate()
            .map(|(i, &x)| list[i + 1..].iter().filter(|&&y| y < x).count())
            .sum()
    };
    // the sign of the sorting of the `list`, which is sorted on the way
    let sorting = |list: &mut Vec<usize>| -> f64 {
        let sign = if inversions(list) % 2 == 0 { 1.0 } else { -1.0 };
        list.sort_unstable();
        sign
    };
    sector
        .states()
        .iter()
        .map(|&state| {
            let mut moved: Vec<usize> = (0..22).filter(|&k| state & bit(k) != 0).collect();
            moved.iter_mut().for_each(|k| *k = swapped(*k));
            // the exchange, then the rotation: its phases over the electrons
            let mut phase = Complex::from(sorting(&mut moved));
            let mut image = Vec::with_capacity(moved.len());
            for &k in &moved {
                let (to, z) = turned(k);
                phase *= z;
                image.push(to);
            }
            phase *= Complex::from(sorting(&mut image));
            if phase.im != 0.0 {
                return Err(Error::InvalidInput(format!(
                    "the phase of the symmetry on the state {state:#x} is not real: {phase:?}"
                )));
            }
            // the `2p` shell is left alone
            let kept: u128 = (22..28).map(&bit).sum();
            let target: u128 = (state & kept) | image.iter().map(|&k| bit(k)).sum::<u128>();
            let position = sector.position(target).ok_or_else(|| {
                Error::InvalidInput("a state leaves the sector under the symmetry".to_owned())
            })?;
            Ok((position, phase.re))
        })
        .collect()
}

/// The blocks of the two eigenspaces of the symmetry of `image_map`:
/// the projections of the `sector` onto them. A state the symmetry
/// leaves in place up to a sign belongs to one block, a pair of states
/// exchanged gives a column to each.
///
/// # Errors
/// Returns the errors of `image_map` and `Projection::new`, and
/// `Error::InvalidInput` when an eigenspace holds no state.
pub fn parity_blocks(space: &Space, sector: &Sector) -> Result<[BlockBasis; 2], Error> {
    let swap = image_map(space, sector)?;
    let n = sector.len();
    let (mut pairs, mut fixed): (usize, [usize; 2]) = (0, [0; 2]);
    let mut done = vec![false; n];
    for s in 0..n {
        if done[s] {
            continue;
        }
        let (t, sign) = swap[s];
        done[s] = true;
        if t == s {
            fixed[usize::from(sign < 0.0)] += 1;
        } else {
            done[t] = true;
            pairs += 1;
        }
    }
    let mut blocks = [
        DenseMat::zeros_shape(n, pairs + fixed[0]),
        DenseMat::zeros_shape(n, pairs + fixed[1]),
    ];
    if fixed[0] == 0 && pairs == 0 || fixed[1] == 0 && pairs == 0 {
        return Err(Error::InvalidInput(
            "a parity under the exchange holds no state".to_owned(),
        ));
    }
    let (unit, mut columns, mut placed) = (1.0 / 2.0_f64.sqrt(), [0; 2], [0; 2]);
    let mut done = vec![false; n];
    for s in 0..n {
        if done[s] {
            continue;
        }
        let (t, sign) = swap[s];
        done[s] = true;
        if t == s {
            let parity = usize::from(sign < 0.0);
            blocks[parity].set(s, pairs + placed[parity], Complex::ONE);
            placed[parity] += 1;
        } else {
            done[t] = true;
            for (parity, factor) in [(0, sign), (1, -sign)] {
                blocks[parity].set(s, columns[parity], Complex::from(unit));
                blocks[parity].set(t, columns[parity], Complex::from(factor * unit));
                columns[parity] += 1;
            }
        }
    }
    let [even, odd] = blocks;
    Ok([
        BlockBasis::Projected(Projection::new(sector.clone(), even)?),
        BlockBasis::Projected(Projection::new(sector.clone(), odd)?),
    ])
}

/// The eigenvectors of the `block` over the Fock states of its sector,
/// one per column: the transform of a projected block applied.
pub fn vectors(block: &BlockSpectrum) -> DenseMat {
    match &block.basis {
        BlockBasis::Fock(_) => block.evecs.clone(),
        BlockBasis::Projected(projection) => projection.transform().matmul(&block.evecs),
    }
}

/// The binomial coefficient `n` over `k`.
pub fn choose(n: usize, k: usize) -> usize {
    (1..=k).fold(1, |c, i| c * (n - k + i) / i)
}

/// The counts of the three valence groups, the core count and the spin
/// projection of a Fock state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Counts {
    /// The `3d` electrons of the first site.
    pub n_first: usize,

    /// The electrons of the bridging orbital.
    pub n_bridge: usize,

    /// The `3d` electrons of the second site.
    pub n_second: usize,

    /// The `2p` electrons of the first site.
    pub n_core: usize,

    /// `S_z` of the twenty-eight spin orbitals.
    pub sz: f64,
}

/// The counts of the Fock states of the `sector`.
pub fn counts(space: &Space, sector: &Sector) -> Vec<Counts> {
    let offsets: Vec<u32> = (0..28)
        .map(|k| space.bit_offset(FactorId::new(k)))
        .collect();
    sector
        .states()
        .iter()
        .map(|&state| {
            let occupied =
                |range: std::ops::Range<usize>| range.filter(|&k| (state >> offsets[k]) & 1 == 1);
            let mut sz = 0.0;
            for k in occupied(0..22) {
                sz += if k % 2 == 0 { 0.5 } else { -0.5 };
            }
            Counts {
                n_first: occupied(0..10).count(),
                n_bridge: occupied(10..12).count(),
                n_second: occupied(12..22).count(),
                n_core: occupied(22..28).count(),
                sz,
            }
        })
        .collect()
}

/// The character of an eigenstate of the pair.
#[derive(Clone, Debug)]
pub struct Character {
    /// The mean `3d` count of the first site.
    pub n_first: f64,

    /// The mean count of the bridging orbital.
    pub n_bridge: f64,

    /// The mean `3d` count of the second site.
    pub n_second: f64,

    /// The mean `2p` count.
    pub n_core: f64,

    /// `<S_z^2>`.
    pub sz2: f64,

    /// The weight on a valence configuration, by the counts of its
    /// states.
    pub configurations: BTreeMap<(usize, usize, usize), f64>,
}

impl Character {
    /// The weight on the configuration `3d^{n_first} L^{n_bridge} 3d^{n_second}`.
    pub fn weight(&self, n_first: usize, n_bridge: usize, n_second: usize) -> f64 {
        self.configurations
            .get(&(n_first, n_bridge, n_second))
            .copied()
            .unwrap_or(0.0)
    }

    /// The weight on the configurations with one hole on the bridge,
    /// `d^9 d^8 L^1` and `d^8 d^9 L^1`.
    pub fn transfer(&self) -> f64 {
        self.weight(9, 1, 8) + self.weight(8, 1, 9)
    }
}

/// The character of the eigenstates `vectors`, over the Fock states of
/// the `sector`, one per column.
pub fn characters(space: &Space, sector: &Sector, vectors: &DenseMat) -> Vec<Character> {
    let states = counts(space, sector);
    (0..vectors.ncols())
        .map(|m| {
            let mut c = Character {
                n_first: 0.0,
                n_bridge: 0.0,
                n_second: 0.0,
                n_core: 0.0,
                sz2: 0.0,
                configurations: BTreeMap::new(),
            };
            for (s, k) in states.iter().enumerate() {
                let w = vectors.get(s, m).abs_sqr();
                c.n_first += w * k.n_first as f64;
                c.n_bridge += w * k.n_bridge as f64;
                c.n_second += w * k.n_second as f64;
                c.n_core += w * k.n_core as f64;
                c.sz2 += w * k.sz * k.sz;
                *c.configurations
                    .entry((k.n_first, k.n_bridge, k.n_second))
                    .or_insert(0.0) += w;
            }
            c
        })
        .collect()
}

/// The hopping between the bridging orbital and the `SIGMA` orbital of
/// the first and of the second site on the twenty-two valence spin
/// orbitals, scaled by `scales`: each spin of the bridge with the spin
/// of the same name.
pub fn hopping_matrix(scales: [f64; 2], v: f64) -> DenseMat {
    let mut h = DenseMat::zeros(22);
    for s in 0..2 {
        let bridge = 10 + s;
        for (d, scale) in [(2 * SIGMA + s, scales[0]), (12 + 2 * SIGMA + s, scales[1])] {
            h.set(d, bridge, Complex::from(scale * v));
            h.set(bridge, d, Complex::from(scale * v));
        }
    }
    h
}

/// The hopping lifted to the `space`.
///
/// # Errors
/// Returns the errors of `Expr::from_one_body`.
pub fn hopping(space: &Space, p: &Parameters, scales: [f64; 2]) -> Result<Expr, Error> {
    Expr::from_one_body(space, &valence_modes(), &hopping_matrix(scales, p.v_eg))
}

/// `<T^dag T>` of every state of the `vectors` over the Fock states of
/// the `sector`, over the squared hopping `V_eg`: the state carried by
/// the hopping of the `scales`, a state no hopping reaches holding zero.
///
/// # Errors
/// Returns the errors of `hopping` and `Expr::transitions`.
pub fn hopping_norms(
    space: &Space,
    p: &Parameters,
    scales: [f64; 2],
    sector: &Sector,
    vectors: &DenseMat,
) -> Result<Vec<f64>, Error> {
    let n = sector.len();
    let t = hopping(space, p, scales)?
        .transitions(space, sector, sector, 0.0)?
        .to_csr(n, n);
    let norm = p.v_eg * p.v_eg;
    (0..vectors.ncols())
        .map(|m| {
            let state: Vec<Complex> = (0..n).map(|s| vectors.get(s, m)).collect();
            let moved = t.mat_vec(&state);
            Ok(moved.iter().map(|z| z.abs_sqr()).sum::<f64>() / norm)
        })
        .collect()
}

/// The cubic field of the ligand shell on its `e_g` orbitals: an
/// `e_g` orbital lies `0.6 10Dq_L` above the spherical average of
/// the shell, as the ligand orbitals of the single ion.
fn ligand_field(p: &Parameters) -> f64 {
    0.6 * p.ten_dq_l
}

/// The two Hamiltonians of the `parameters` on the `space`: the Slater
/// tensors, the spin-orbit couplings, the cubic fields, the hopping, the
/// field of the first site and its converse on the second one, and the
/// onsite levels of the tutorial.
fn assemble(
    space: &Space,
    p: &Parameters,
    scales: [f64; 2],
    field: Field,
) -> Result<(Expr, Expr), Error> {
    let (first, bridge, second, core) =
        (first_modes(), bridge_modes(), second_modes(), core_modes());
    let dd = SlaterShells {
        shells: vec![SlaterShell {
            l: 2,
            f: vec![p.f0_dd(), p.f2_dd, p.f4_dd],
        }],
        inter: Vec::new(),
    };
    let tensor = CoulombTensor::from_shells(&dd)?;
    let h_first = coulomb_expr(space, &tensor, &first)?;
    let h_second = coulomb_expr(space, &tensor, &second)?;
    let mut dp = first.clone();
    dp.extend(core.iter().copied());
    let pd = SlaterShells {
        shells: vec![
            SlaterShell {
                l: 2,
                f: vec![0.0; 3],
            },
            SlaterShell {
                l: 1,
                f: vec![0.0; 2],
            },
        ],
        inter: vec![InterShell {
            a: 0,
            b: 1,
            f: vec![p.f0_pd(), p.f2_pd],
            g: vec![p.g1_pd, p.g3_pd],
        }],
    };
    let h_pd = coulomb_expr(space, &CoulombTensor::from_shells(&pd)?, &dp)?;
    let soc = spin_orbit(2, p.zeta_d);
    let soc_first = Expr::from_one_body(space, &first, &soc)?;
    let soc_second = Expr::from_one_body(space, &second, &soc)?;
    let cubic = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: p.ten_dq })?);
    let cf_first = Expr::from_one_body(space, &first, &cubic)?;
    let cf_second = Expr::from_one_body(space, &second, &cubic)?;
    let hop = hopping(space, p, scales)?;
    let opposite = Field {
        b_z: field.b_z,
        h_z: -field.h_z,
    };
    let coupling_first = Expr::from_one_body(space, &first, &field_matrix(field))?;
    let coupling_second = Expr::from_one_body(space, &second, &field_matrix(opposite))?;

    // the terms common to the two Hamiltonians, then the levels of each
    let common = h_first
        + h_second
        + soc_first
        + soc_second
        + cf_first
        + cf_second
        + hop
        + coupling_first
        + coupling_second;
    let h_initial = common.clone()
        + level(space, &first, p.e_d())?
        + level(space, &second, p.e_d())?
        + level(space, &bridge, p.e_l() + ligand_field(p))?;
    // with a core hole the bridging orbital keeps its level and the `3d`
    // shell of the first site takes the whole shift of the tutorial
    let h_hole = common
        + level(space, &first, p.e_d_hole() - p.core_levels_shift())?
        + level(space, &second, p.e_d())?
        + level(space, &bridge, p.e_l() + ligand_field(p))?
        + level(space, &core, p.e_p_hole() + 2.0 * p.core_levels_shift())?
        + Expr::from_one_body(space, &core, &spin_orbit(1, p.zeta_p))?
        + h_pd;
    Ok((h_initial, h_hole))
}

/// The pair of the `parameters`: the hopping of the first and of the
/// second site to the bridge scaled by `scales`, the field `field` on
/// the first site and its converse on the second one. The ion holds the
/// absorption `2p -> 3d` of the first site and, as its sectors, the
/// valence electrons beside the full `2p` shell and the block with one
/// `2p` hole.
///
/// # Errors
/// Returns the errors of `Space::new`, `assemble`, `neutral_sector` and
/// `hole_block`.
pub fn build(p: &Parameters, scales: [f64; 2], field: Field) -> Result<Ion, Error> {
    let mut factors = Vec::new();
    for (site, orbitals) in [(0, 5), (1, 1), (2, 5), (3, 3)] {
        for orbital in 0..orbitals {
            for spin in [Spin::Up, Spin::Down] {
                factors.push(Factor::Fermion {
                    site,
                    orbital,
                    spin,
                });
            }
        }
    }
    let space = Space::new(factors)?;
    let transition = Transition {
        core: core_modes(),
        valence: first_modes(),
        kind: TransitionKind::Dipole { radial: 1.0 },
        valence_shell: ValenceShell::Complete,
    };
    let (h_initial, h_hole) = assemble(&space, p, scales, field)?;
    Ok(Ion {
        initial: vec![BlockBasis::Fock(neutral_sector(&space)?)],
        holes: vec![hole_block(&space)?],
        space,
        h_initial,
        h_hole,
        transition,
    })
}

/// The states of the pair without a core hole and with one as the
/// library counts the sectors the absorption reaches from all the
/// valence electrons.
///
/// # Errors
/// Returns the errors of `spectroscopy_sectors`.
pub fn full_sizes(ion: &Ion) -> Result<(usize, usize), Error> {
    let (initial, holes) = spectroscopy_sectors(
        &ion.space,
        &ion.h_initial,
        &ion.h_hole,
        &ion.transition,
        &[(valence_modes().as_slice(), N_VALENCE)],
    )?;
    Ok((
        initial.iter().map(Sector::len).sum(),
        holes.iter().map(Sector::len).sum(),
    ))
}
