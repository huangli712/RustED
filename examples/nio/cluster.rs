//
// Project : RustED (风荷)
// File    : examples/nio/cluster.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single ion beside a second nickel site, in the basis
//           adapted to the quarter turn about the bond
//

//! The single ion of `model` with a second nickel site on the bond along
//! the `z` axis: two `3d` shells, the five ligand orbitals of the first
//! site and one `2p` shell at the nickel being probed. The
//! first site with its ligands is the ion of table S1 without a change.
//! The second site carries the `3d` level, the Slater integrals, the
//! cubic field, the spin-orbit coupling and the converse exchange field
//! of the first one, and its `3z^2 - r^2` orbital hops with `V_eg` to
//! the sigma ligand orbital of the first site, scaled by the coupling
//! the caller gives: the only term that joins the two sites, so that a
//! vanishing coupling leaves the ion and a nickel ion side by side. With
//! a core hole the `3d` level of the probed site takes the whole shift of
//! the levels of the tutorial, tied to ten ligand electrons
//! (`Parameters::core_levels_shift`), and the ligand orbitals and the
//! `3d` level of the spectator keep theirs.
//!
//! The orbitals are in the basis adapted to the quarter turn about the
//! bond (`adapted`), a symmetry of the cluster: the states without a
//! core hole fall into four classes by the phase they take under the
//! turn, and the classes are diagonalized apart. The spin orbitals are,
//! in the order of their modes, the `3d` of the first site, the ligand
//! orbitals, the `3d` of the second site and the `2p` of the probed site,
//! the spin up of an orbital before its spin down. The sectors fix the
//! numbers of electrons alone: with the spin-orbit coupling on no
//! projection of the spin or of the orbital angular momentum is
//! conserved.

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::atomic::{CoulombTensor, CrystalField, InterShell, SlaterShell, SlaterShells};
use rusted::error::Error;
use rusted::hilbert::{Factor, FactorId, Sector, Space, Spin};
use rusted::operators::Expr;
use rusted::xray::{Transition, TransitionKind, ValenceShell};

use crate::model::{Field, Parameters};

use rusted::atomic::{crystal_field, spin_orbit};
use rusted::dense::with_spin;
use rusted::operators::coulomb_expr;

use crate::adapted;
use crate::model::{field_matrix, hopping, level};
use crate::spectra::{channels_of, geometry_of};

/// The valence electrons of the cluster, `d^8 L^10 d^8`.
pub const N_VALENCE: usize = 26;

/// The sigma ligand orbital, `3z^2 - r^2` like, of the first site; the
/// `3d` orbital of the second site it hops to carries the same index.
pub const SIGMA: usize = 0;

/// The complete shells of the space: the first mode and the angular
/// momentum of each.
pub const SHELLS: [(usize, usize); 4] = [(0, 2), (10, 2), (20, 2), (30, 1)];

/// The spin orbitals `lo..hi`.
fn modes(lo: usize, hi: usize) -> Vec<FactorId> {
    (lo..hi).map(FactorId::new).collect()
}

/// The ten `3d` spin orbitals of the first site.
pub fn first_modes() -> Vec<FactorId> {
    modes(0, 10)
}

/// The ten ligand spin orbitals.
pub fn ligand_modes() -> Vec<FactorId> {
    modes(10, 20)
}

/// The ten `3d` spin orbitals of the second site.
pub fn second_modes() -> Vec<FactorId> {
    modes(20, 30)
}

/// The six `2p` spin orbitals of the probed site.
pub fn core_modes() -> Vec<FactorId> {
    modes(30, 36)
}

/// The thirty valence spin orbitals.
pub fn valence_modes() -> Vec<FactorId> {
    modes(0, 30)
}

/// The valence electrons of the cluster beside the full `2p` shell.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn neutral_sector(space: &Space) -> Result<Sector, Error> {
    sector(space, N_VALENCE, 6)
}

/// The states with one `2p` hole the absorption reaches from
/// `neutral_sector`: one sector, the Hamiltonian moving the hole among
/// the `2p` spin orbitals.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations`.
pub fn holed_sector(space: &Space) -> Result<Sector, Error> {
    sector(space, N_VALENCE + 1, 5)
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

/// The four classes of the states without a core hole under the quarter
/// turn about the bond.
///
/// # Errors
/// Returns the errors of `neutral_sector` and `adapted::classes`.
pub fn classes(space: &Space) -> Result<[Sector; 4], Error> {
    adapted::classes(space, &neutral_sector(space)?, &SHELLS)
}

/// The cluster built: the space, the two Hamiltonians, the light and the
/// sectors.
pub struct Cluster {
    /// The space of the thirty-six spin orbitals.
    pub space: Space,

    /// The Hamiltonian with the full `2p` shell.
    pub h_initial: Expr,

    /// The Hamiltonian with one `2p` hole.
    pub h_hole: Expr,

    /// The absorption operators of the linear polarizations `x`, `y` and
    /// `z`.
    pub polarizations: [Expr; 3],

    /// The absorption operator of the incident `pi` light.
    pub incoming: Expr,

    /// The emission operators of the outgoing light, both linear
    /// channels.
    pub outgoing: Vec<Expr>,

    /// The states without a core hole.
    pub neutral: Sector,

    /// Their four classes under the quarter turn about the bond.
    pub classes: [Sector; 4],

    /// The states with one `2p` hole.
    pub holed: Sector,
}

/// The two Hamiltonians of the `parameters` on the `space`: the Slater
/// tensors, the spin-orbit couplings, the cubic fields, the hopping of
/// the ion scaled by `scale` and the bridge of the `coupling` to the
/// second site, the field of the first site and its converse on the
/// second one, and the onsite levels of the tutorial. The terms of the
/// first site with its ligands are kept when `sites[0]` is on and those
/// of the second site when `sites[1]` is: a site without them is left to
/// its level, a constant on the states with that site frozen in a Fock
/// state.
///
/// # Errors
/// Returns the errors of `CoulombTensor::from_shells`, `coulomb_expr`,
/// `adapted::tensor`, `crystal_field` and `Expr::from_one_body`.
fn assemble(
    space: &Space,
    p: &Parameters,
    scale: f64,
    coupling: f64,
    field: Field,
    sites: [bool; 2],
    probe: &[FactorId],
) -> Result<(Expr, Expr), Error> {
    let (d, ligand, second, core) = (first_modes(), ligand_modes(), second_modes(), core_modes());
    let (turn_d, turn_p) = (adapted::lifted(2), adapted::lifted(1));
    let both = adapted::joined(&[&turn_d, &turn_p]);

    let dd = SlaterShells {
        shells: vec![SlaterShell {
            l: 2,
            f: vec![p.f0_dd(), p.f2_dd, p.f4_dd],
        }],
        inter: Vec::new(),
    };
    let tensor = adapted::tensor(&CoulombTensor::from_shells(&dd)?, &turn_d)?;
    let h_first = coulomb_expr(space, &tensor, &d)?;
    let h_second = coulomb_expr(space, &tensor, &second)?;
    let mut dp = probe.to_vec();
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
    let h_pd = coulomb_expr(
        space,
        &adapted::tensor(&CoulombTensor::from_shells(&pd)?, &both)?,
        &dp,
    )?;

    let soc = spin_orbit(2, p.zeta_d);
    let soc_first = Expr::from_one_body(space, &d, &adapted::turned(&soc, &turn_d))?;
    let soc_second = Expr::from_one_body(space, &second, &adapted::turned(&soc, &turn_d))?;
    let soc_core = Expr::from_one_body(
        space,
        &core,
        &adapted::turned(&spin_orbit(1, p.zeta_p), &turn_p),
    )?;
    let cubic = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: p.ten_dq })?);
    let cubic = adapted::turned(&cubic, &turn_d);
    let cf_first = Expr::from_one_body(space, &d, &cubic)?;
    let cf_second = Expr::from_one_body(space, &second, &cubic)?;
    let cf_ligand = Expr::from_one_body(
        space,
        &ligand,
        &adapted::turned(
            &with_spin(&crystal_field(CrystalField::Cubic { ten_dq: p.ten_dq_l })?),
            &turn_d,
        ),
    )?;

    // the hopping of the ion, turned on the `3d` and the ligand shell
    // alike, and the bridge from the sigma ligand orbital to the second
    // site
    let ion_hop = adapted::turned(
        &hopping(p.v_eg * scale, p.v_t2g * scale),
        &adapted::joined(&[&turn_d, &turn_d]),
    );
    let mut hop = DenseMat::zeros(30);
    for i in 0..20 {
        for j in 0..20 {
            hop.set(i, j, ion_hop.get(i, j));
        }
    }
    for s in 0..2 {
        let (l, d2) = (10 + 2 * SIGMA + s, 20 + 2 * SIGMA + s);
        hop.set(l, d2, Complex::from(coupling * p.v_eg));
        hop.set(d2, l, Complex::from(coupling * p.v_eg));
    }
    let hop = Expr::from_one_body(space, &valence_modes(), &hop)?;
    let opposite = Field {
        b_z: field.b_z,
        h_z: -field.h_z,
    };
    let zeeman_first =
        Expr::from_one_body(space, &d, &adapted::turned(&field_matrix(field), &turn_d))?;
    let zeeman_second = Expr::from_one_body(
        space,
        &second,
        &adapted::turned(&field_matrix(opposite), &turn_d),
    )?;

    // the terms common to the two Hamiltonians, by site, then the levels
    // of each
    let first_terms = h_first + soc_first + cf_first + cf_ligand + hop + zeeman_first;
    let second_terms = h_second + soc_second + cf_second + zeeman_second;
    let common = match sites {
        [true, true] => first_terms + second_terms,
        [true, false] => first_terms,
        [false, true] => second_terms,
        [false, false] => Expr::from_terms(Vec::new()),
    };
    let h_initial = common.clone()
        + level(space, &d, p.e_d())?
        + level(space, &ligand, p.e_l())?
        + level(space, &second, p.e_d())?;
    // Move the on-site core potential and the full pd tensor together.
    // The ligand and the unprobed nickel keep their neutral site energies.
    let spectator = if probe == d { &second } else { &d };
    let h_hole = common
        + level(space, probe, p.e_d_hole() - p.core_levels_shift())?
        + level(space, &ligand, p.e_l())?
        + level(space, spectator, p.e_d())?
        + level(space, &core, p.e_p_hole() + 2.0 * p.core_levels_shift())?
        + soc_core
        + h_pd;
    Ok((h_initial, h_hole))
}

/// The two Hamiltonians of the `parameters` on the `space` without any
/// hopping: the ones the trace of a configuration is taken with, every
/// configuration being a sector of theirs.
///
/// # Errors
/// Returns the errors of `assemble`.
pub fn frozen(p: &Parameters, field: Field, space: &Space) -> Result<(Expr, Expr), Error> {
    assemble(space, p, 0.0, 0.0, field, [true, true], &first_modes())
}

/// The `S_x` of the `3d` shell of the first site: a field along `x`,
/// which the quarter turn about the bond does not keep.
///
/// # Errors
/// Returns the errors of `Expr::from_one_body` and `adapted::operator`.
pub fn spin_x(space: &Space) -> Result<Expr, Error> {
    let mut sx = DenseMat::zeros(10);
    for a in 0..5 {
        sx.set(2 * a, 2 * a + 1, Complex::from(0.5));
        sx.set(2 * a + 1, 2 * a, Complex::from(0.5));
    }
    let d = first_modes();
    let turn_d = adapted::lifted(2);
    let real = Expr::from_one_body(space, &d, &sx)?;
    adapted::operator(&real, &d, &[&turn_d])
}

/// The cluster of the `parameters` with the terms of one site alone, the
/// other one left to its level: the states with that site frozen in a
/// Fock state are a sector of the Hamiltonians, the single ion inside the
/// cluster for the first site kept, the ion of the second site for the
/// second one. The field `field` is the one of the first site and its
/// converse on the second one.
///
/// # Errors
/// Returns the errors of `constructed`.
pub fn partial(
    p: &Parameters,
    sites: [bool; 2],
    field: Field,
    incidence: f64,
) -> Result<Cluster, Error> {
    constructed(p, 1.0, 0.0, field, incidence, sites, first_modes())
}

/// The cluster of the `parameters` with the bridge of the `coupling`,
/// the field `field` on the first site and its converse on the second
/// one, under the beam at the `incidence` from the surface normal.
///
/// # Errors
/// Returns the errors of `constructed`.
pub fn build(
    p: &Parameters,
    coupling: f64,
    field: Field,
    incidence: f64,
) -> Result<Cluster, Error> {
    constructed(
        p,
        1.0,
        coupling,
        field,
        incidence,
        [true, true],
        first_modes(),
    )
}

/// The same neutral cluster with the L-edge probe on the second nickel.
pub fn neighbour(p: &Parameters, incidence: f64) -> Result<Cluster, Error> {
    constructed(
        p,
        1.0,
        1.0,
        Field::NONE,
        incidence,
        [true, true],
        second_modes(),
    )
}

/// The cluster on the space of its thirty-six spin orbitals: the two
/// Hamiltonians of `assemble` and, for the absorption `2p -> 3d` of the
/// probed site, the light of the experiment turned into the basis.
///
/// # Errors
/// Returns the errors of `Space::new`, `assemble`, `channels_of`,
/// `geometry_of`, `adapted::operator`, `neutral_sector`, `classes` and
/// `holed_sector`.
fn constructed(
    p: &Parameters,
    scale: f64,
    coupling: f64,
    field: Field,
    incidence: f64,
    sites: [bool; 2],
    probe: Vec<FactorId>,
) -> Result<Cluster, Error> {
    let mut factors = Vec::new();
    for (site, orbitals) in [(0, 5), (1, 5), (2, 5), (3, 3)] {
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
    let (h_initial, h_hole) = assemble(&space, p, scale, coupling, field, sites, &probe)?;
    let transition = Transition {
        core: core_modes(),
        valence: probe,
        kind: TransitionKind::Dipole { radial: 1.0 },
        valence_shell: ValenceShell::Complete,
    };
    let light: Vec<FactorId> = transition
        .valence
        .iter()
        .copied()
        .chain(core_modes())
        .collect();
    let (turn_d, turn_p) = (adapted::lifted(2), adapted::lifted(1));
    let turn = |expr: &Expr| adapted::operator(expr, &light, &[&turn_d, &turn_p]);
    let polarizations = channels_of(&space, &transition)?;
    let polarizations =
        std::array::from_fn::<Result<Expr, Error>, 3, _>(|k| turn(&polarizations[k]));
    let [x, y, z] = polarizations;
    let polarizations = [x?, y?, z?];
    let (incoming, outgoing) = geometry_of(&space, &transition, incidence)?;
    let outgoing = outgoing.iter().map(turn).collect::<Result<Vec<_>, _>>()?;
    let (neutral, parts, holed) = (
        neutral_sector(&space)?,
        classes(&space)?,
        holed_sector(&space)?,
    );
    Ok(Cluster {
        space,
        h_initial,
        h_hole,
        polarizations,
        incoming: turn(&incoming)?,
        outgoing,
        neutral,
        classes: parts,
        holed,
    })
}
