//
// Project : RustED (风荷)
// File    : examples/nio/model.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-ion NiO ligand-field multiplet model with the 2p
//           core shell, in the conventions of the Quanty tutorial
//

//! The model of Merzoni et al. (arXiv:2504.16653), their table S1: the Ni
//! `3d` shell, five ligand orbitals of the symmetry of the `d` ones and
//! the Ni `2p` shell. The Hamiltonians follow the script of the Quanty
//! tutorial "NiO ligand field / XAS L23": the Slater `F^0` from the
//! average energies `U`, the onsite levels from the energies of the
//! configurations, the hopping between a `d` orbital and the ligand
//! orbital of its symmetry. The orbitals are in the order of EDRIXS, the
//! `d` shell `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`: the `e_g` orbitals
//! are `0` and `3`, the `t_2g` ones `1`, `2` and `4`.

use fir::complex::Complex;
use fir::linalg::DenseMat;

use rusted::atomic::{CoulombTensor, CrystalField, InterShell, SlaterShell, SlaterShells};
use rusted::blocks::BlockBasis;
use rusted::error::Error;
use rusted::hilbert::{Factor, FactorId, Sector, Space, Spin};
use rusted::operators::Expr;
use rusted::xray::{Transition, TransitionKind, ValenceShell};

use rusted::atomic::{angular_momentum, crystal_field, spin_orbit};
use rusted::dense::with_spin;
use rusted::operators::coulomb_expr;
use rusted::xray::spectroscopy_sectors;

/// The valence electrons of the ion, `d^8 L^10`.
pub const N_VALENCE: usize = 18;

/// The `d` count the formulas of the onsite levels are written for.
pub const ND: f64 = 8.0;

/// The `e_g` orbitals of the `d` shell, `3z^2 - r^2` and `x^2 - y^2`.
pub const EG: [usize; 2] = [0, 3];

/// The `t_2g` orbitals of the `d` shell, `zx`, `zy` and `xy`.
pub const T2G: [usize; 3] = [1, 2, 4];

/// The parameters of the model, in eV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    /// The average repulsion `U_dd` of two `3d` electrons.
    pub u_dd: f64,

    /// The average repulsion `U_pd` of a `2p` and a `3d` electron.
    pub u_pd: f64,

    /// The charge-transfer energy `Delta`.
    pub delta: f64,

    /// The hopping `V_eg` between an `e_g` `d` orbital and the ligand
    /// orbital of its symmetry.
    pub v_eg: f64,

    /// The hopping `V_t2g` between a `t_2g` `d` orbital and the ligand
    /// orbital of its symmetry.
    pub v_t2g: f64,

    /// The cubic field `10Dq` of the `d` shell.
    pub ten_dq: f64,

    /// The cubic field `10Dq_L` of the ligand shell.
    pub ten_dq_l: f64,

    /// The spin-orbit coupling `zeta_3d` of the `3d` shell.
    pub zeta_d: f64,

    /// The Slater integral `F^2_dd`.
    pub f2_dd: f64,

    /// The Slater integral `F^4_dd`.
    pub f4_dd: f64,

    /// The spin-orbit coupling `zeta_2p` of the `2p` shell.
    pub zeta_p: f64,

    /// The Slater integral `F^2_pd`.
    pub f2_pd: f64,

    /// The Slater integral `G^1_pd`.
    pub g1_pd: f64,

    /// The Slater integral `G^3_pd`.
    pub g3_pd: f64,
}

impl Parameters {
    /// The parameters of table S1 of Merzoni et al.; `G^1_pd` and `G^3_pd`
    /// are not in the table and are those of the Quanty tutorial.
    pub fn merzoni() -> Parameters {
        Parameters {
            u_dd: 7.3,
            u_pd: 8.5,
            delta: 4.7,
            v_eg: 1.8,
            v_t2g: 1.21,
            ten_dq: 0.75,
            ten_dq_l: 1.44,
            zeta_d: 0.081,
            f2_dd: 7.464,
            f4_dd: 6.87,
            zeta_p: 11.51,
            f2_pd: 6.67,
            g1_pd: 4.92,
            g3_pd: 2.80,
        }
    }

    /// `F^0_dd = U_dd + (F^2_dd + F^4_dd) 2 / 63`.
    pub fn f0_dd(&self) -> f64 {
        self.u_dd + (self.f2_dd + self.f4_dd) * 2.0 / 63.0
    }

    /// `F^0_pd = U_pd + G^1_pd / 15 + 3 G^3_pd / 70`.
    pub fn f0_pd(&self) -> f64 {
        self.u_pd + self.g1_pd / 15.0 + 3.0 * self.g3_pd / 70.0
    }

    /// `e_d = (10 Delta - n (19 + n) U_dd / 2) / (10 + n)`, `n` being
    /// `ND`.
    pub fn e_d(&self) -> f64 {
        (10.0 * self.delta - ND * (19.0 + ND) * self.u_dd / 2.0) / (10.0 + ND)
    }

    /// `e_L = n ((1 + n) U_dd / 2 - Delta) / (10 + n)`.
    pub fn e_l(&self) -> f64 {
        ND * ((1.0 + ND) * self.u_dd / 2.0 - self.delta) / (10.0 + ND)
    }

    /// With one `2p` hole, `e_2p = (10 Delta + (1 + n) (n U_dd / 2 -
    /// (10 + n) U_pd)) / (16 + n)`.
    pub fn e_p_hole(&self) -> f64 {
        (10.0 * self.delta + (1.0 + ND) * (ND * self.u_dd / 2.0 - (10.0 + ND) * self.u_pd))
            / (16.0 + ND)
    }

    /// With one `2p` hole, `e_d = (10 Delta - n (31 + n) U_dd / 2 -
    /// 90 U_pd) / (16 + n)`.
    pub fn e_d_hole(&self) -> f64 {
        (10.0 * self.delta - ND * (31.0 + ND) * self.u_dd / 2.0 - 90.0 * self.u_pd) / (16.0 + ND)
    }

    /// With one `2p` hole, `e_L = ((1 + n) (n U_dd / 2 + 6 U_pd) -
    /// (6 + n) Delta) / (16 + n)`.
    pub fn e_l_hole(&self) -> f64 {
        ((1.0 + ND) * (ND * self.u_dd / 2.0 + 6.0 * self.u_pd) - (6.0 + ND) * self.delta)
            / (16.0 + ND)
    }

    /// The amount by which the levels with one `2p` hole of the tutorial
    /// move the `3d` shell and the ligand shell together against the ones
    /// without, in eV: their choice of the zero of energy of the single
    /// ion, its locally screened configuration at the energy of the
    /// ground configuration. Every configuration of the ion moves by the
    /// same constant, so the ion does not show it; a second site would.
    /// A cluster leaves the ligand orbitals at `e_L`, shifts the `3d`
    /// level of the core-hole site by the whole of it and the `2p` level
    /// by twice it the other way.
    pub fn core_levels_shift(&self) -> f64 {
        self.e_l_hole() - self.e_l()
    }

    /// The parameters and the quantities derived from them: `(name, value
    /// in eV, source)`.
    pub fn table(&self) -> Vec<(&'static str, f64, &'static str)> {
        let s1 = "Merzoni et al., table S1";
        let tutorial = "Quanty tutorial, NiO ligand field XAS L23";
        let formula = "formula of the Quanty tutorial at nd = 8";
        vec![
            ("U_dd", self.u_dd, s1),
            ("U_pd", self.u_pd, s1),
            ("Delta", self.delta, s1),
            ("V_eg", self.v_eg, s1),
            ("V_t2g", self.v_t2g, s1),
            ("10Dq", self.ten_dq, s1),
            ("10Dq_L", self.ten_dq_l, s1),
            ("zeta_3d", self.zeta_d, s1),
            ("F2_dd", self.f2_dd, s1),
            ("F4_dd", self.f4_dd, s1),
            ("zeta_2p", self.zeta_p, s1),
            ("F2_pd", self.f2_pd, s1),
            ("G1_pd", self.g1_pd, tutorial),
            ("G3_pd", self.g3_pd, tutorial),
            ("F0_dd", self.f0_dd(), formula),
            ("F0_pd", self.f0_pd(), formula),
            ("e_d", self.e_d(), formula),
            ("e_L", self.e_l(), formula),
            ("e_d with a 2p hole", self.e_d_hole(), formula),
            ("e_L with a 2p hole", self.e_l_hole(), formula),
            ("e_2p with a 2p hole", self.e_p_hole(), formula),
        ]
    }
}

/// The monopoles of the Slater tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Monopoles {
    /// `F^0` by the formulas of the tutorial.
    Slater,

    /// The negative control: the average energies `U` in the place of
    /// `F^0`.
    Averages,
}

impl Monopoles {
    /// The name in the tables.
    pub fn name(self) -> &'static str {
        match self {
            Monopoles::Slater => "Slater F0",
            Monopoles::Averages => "U in the place of F0",
        }
    }
}

/// A field on the `3d` shell: `b_z (L_z + 2 S_z) + h_z S_z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    /// `b_z`, the tie-breaker of the tutorial, in eV.
    pub b_z: f64,

    /// `h_z`, the exchange field of the tutorial, in eV.
    pub h_z: f64,
}

impl Field {
    /// No field.
    pub const NONE: Field = Field { b_z: 0.0, h_z: 0.0 };

    /// The field of the tutorial.
    pub const TUTORIAL: Field = Field {
        b_z: 1.0e-6,
        h_z: 0.120,
    };
}

/// The ion built: the space, the two Hamiltonians, the transition and
/// the sectors.
pub struct Ion {
    /// The space of the twenty-six spin orbitals.
    pub space: Space,

    /// The Hamiltonian with the full `2p` shell.
    pub h_initial: Expr,

    /// The Hamiltonian with one `2p` hole.
    pub h_hole: Expr,

    /// The absorption `2p -> 3d`.
    pub transition: Transition,

    /// The sector of the eighteen valence electrons.
    pub initial: Vec<BlockBasis>,

    /// The sector of nineteen valence electrons and five `2p` electrons.
    pub holes: Vec<BlockBasis>,
}

/// The spin orbitals `2 a + s` of the `n` orbitals of a shell whose first
/// mode is `first`.
fn shell(first: usize, n: usize) -> Vec<FactorId> {
    (first..first + 2 * n).map(FactorId::new).collect()
}

/// The ten spin orbitals of the `3d` shell.
pub fn d_modes() -> Vec<FactorId> {
    shell(0, 5)
}

/// The ten spin orbitals of the ligand shell.
pub fn l_modes() -> Vec<FactorId> {
    shell(10, 5)
}

/// The six spin orbitals of the `2p` shell.
pub fn p_modes() -> Vec<FactorId> {
    shell(20, 3)
}

/// The twenty valence spin orbitals, the `3d` ones then the ligand ones.
pub fn valence_modes() -> Vec<FactorId> {
    shell(0, 10)
}

/// The hopping between the `d` shell and the ligand shell over the twenty
/// valence spin orbitals: `v_eg` for the `eg` orbitals and `v_t2g` for
/// the `t2g` ones, each `d` orbital with the ligand orbital of its index
/// and spin.
pub fn hopping_with(eg: &[usize], t2g: &[usize], v_eg: f64, v_t2g: f64) -> DenseMat {
    let mut h = DenseMat::zeros(20);
    for a in 0..5 {
        let v = if eg.contains(&a) {
            v_eg
        } else if t2g.contains(&a) {
            v_t2g
        } else {
            0.0
        };
        for s in 0..2 {
            let (d, l) = (2 * a + s, 10 + 2 * a + s);
            h.set(d, l, Complex::from(v));
            h.set(l, d, Complex::from(v));
        }
    }
    h
}

/// The hopping of the tutorial: the `e_g` orbitals `EG`, the `t_2g` ones
/// `T2G`.
pub fn hopping(v_eg: f64, v_t2g: f64) -> DenseMat {
    hopping_with(&EG, &T2G, v_eg, v_t2g)
}

/// The number operator of the `modes` times the `energy`.
pub fn level(space: &Space, modes: &[FactorId], energy: f64) -> Result<Expr, Error> {
    Expr::from_one_body(
        space,
        modes,
        &DenseMat::identity(modes.len()).scaled(Complex::from(energy)),
    )
}

/// The absorption `2p -> 3d` of the Ni shell.
fn transition() -> Transition {
    Transition {
        core: p_modes(),
        valence: d_modes(),
        kind: TransitionKind::Dipole { radial: 1.0 },
        valence_shell: ValenceShell::Complete,
    }
}

/// The ion of the `parameters`, its hopping scaled by `hopping`: the
/// space of the `3d`, ligand and `2p` spin orbitals, the Hamiltonian
/// without a core hole and the one with a `2p` hole, and their sectors
/// the absorption reaches.
///
/// # Errors
/// Returns the errors of `Space::new`, `assemble` and
/// `spectroscopy_sectors`.
pub fn build(
    p: &Parameters,
    monopoles: Monopoles,
    eg: &[usize],
    t2g: &[usize],
    hopping: f64,
) -> Result<Ion, Error> {
    let mut factors = Vec::new();
    for (site, orbitals) in [(0, 5), (1, 5), (2, 3)] {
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
    let absorbing = transition();
    let (h_initial, h_hole) = assemble(&space, p, monopoles, eg, t2g, hopping, Field::NONE)?;
    let (initial, holes) = spectroscopy_sectors(
        &space,
        &h_initial,
        &h_hole,
        &absorbing,
        &[(valence_modes().as_slice(), N_VALENCE)],
    )?;
    let blocks = |sectors: Vec<Sector>| -> Vec<BlockBasis> {
        sectors.into_iter().map(BlockBasis::Fock).collect()
    };
    Ok(Ion {
        space,
        h_initial,
        h_hole,
        transition: absorbing,
        initial: blocks(initial),
        holes: blocks(holes),
    })
}

/// The `ion` under the `parameters` and the `field`, with the Slater
/// monopoles and the full hopping, on the space and the sectors of the
/// `ion`: the occupation sectors depend on neither the spin-orbit
/// coupling nor the field.
///
/// # Errors
/// Returns the errors of `assemble`.
pub fn rebuilt(ion: &Ion, p: &Parameters, field: Field) -> Result<Ion, Error> {
    let (h_initial, h_hole) = assemble(&ion.space, p, Monopoles::Slater, &EG, &T2G, 1.0, field)?;
    Ok(Ion {
        space: ion.space.clone(),
        h_initial,
        h_hole,
        transition: transition(),
        initial: ion.initial.clone(),
        holes: ion.holes.clone(),
    })
}

/// The `parameters` with the Slater integral `F^2_dd`, the
/// charge-transfer energy or the cubic field of the `3d` shell replaced
/// by the `value`: a sensitivity set. `None` for another name; the names
/// are `f2dd`, `delta` and `ten-dq`.
pub fn overridden(p: &Parameters, name: &str, value: f64) -> Option<Parameters> {
    match name {
        "f2dd" => Some(Parameters { f2_dd: value, ..*p }),
        "delta" => Some(Parameters { delta: value, ..*p }),
        "ten-dq" => Some(Parameters {
            ten_dq: value,
            ..*p
        }),
        _ => None,
    }
}

/// The two Hamiltonians of the `parameters` on the `space`, without a
/// core hole and with a `2p` hole: the Slater tensors, the spin-orbit
/// couplings, the cubic fields, the hopping scaled by `hopping`, the
/// field and the onsite levels of the tutorial.
fn assemble(
    space: &Space,
    p: &Parameters,
    monopoles: Monopoles,
    eg: &[usize],
    t2g: &[usize],
    hopping: f64,
    field: Field,
) -> Result<(Expr, Expr), Error> {
    let (d, l, core) = (d_modes(), l_modes(), p_modes());
    let valence = valence_modes();

    let (f0_dd, f0_pd) = match monopoles {
        Monopoles::Slater => (p.f0_dd(), p.f0_pd()),
        Monopoles::Averages => (p.u_dd, p.u_pd),
    };
    let dd = SlaterShells {
        shells: vec![SlaterShell {
            l: 2,
            f: vec![f0_dd, p.f2_dd, p.f4_dd],
        }],
        inter: Vec::new(),
    };
    let mut dp = d.clone();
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
            f: vec![f0_pd, p.f2_pd],
            g: vec![p.g1_pd, p.g3_pd],
        }],
    };
    let h_dd = coulomb_expr(space, &CoulombTensor::from_shells(&dd)?, &d)?;
    let h_pd = coulomb_expr(space, &CoulombTensor::from_shells(&pd)?, &dp)?;

    let soc_d = Expr::from_one_body(space, &d, &spin_orbit(2, p.zeta_d))?;
    let soc_p = Expr::from_one_body(space, &core, &spin_orbit(1, p.zeta_p))?;
    let field_d = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: p.ten_dq })?);
    let field_l = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: p.ten_dq_l })?);
    let cf_d = Expr::from_one_body(space, &d, &field_d)?;
    let cf_l = Expr::from_one_body(space, &l, &field_l)?;
    let hop = Expr::from_one_body(
        space,
        &valence,
        &hopping_with(eg, t2g, p.v_eg * hopping, p.v_t2g * hopping),
    )?;
    let coupling = Expr::from_one_body(space, &d, &field_matrix(field))?;

    // the terms common to the two Hamiltonians, then the levels of each
    let common = h_dd + soc_d + cf_d + cf_l + hop + coupling;
    let h_initial = common.clone() + level(space, &d, p.e_d())? + level(space, &l, p.e_l())?;
    let h_hole = common
        + level(space, &d, p.e_d_hole())?
        + level(space, &l, p.e_l_hole())?
        + level(space, &core, p.e_p_hole())?
        + soc_p
        + h_pd;
    Ok((h_initial, h_hole))
}

/// The field `b_z (L_z + 2 S_z) + h_z S_z` on the ten `3d` spin
/// orbitals.
pub fn field_matrix(field: Field) -> DenseMat {
    let lz = with_spin(&angular_momentum(2).0);
    let mut h = DenseMat::zeros(10);
    for a in 0..5 {
        for s in 0..2 {
            let sz = if s == 0 { 0.5 } else { -0.5 };
            h.set(
                2 * a + s,
                2 * a + s,
                Complex::from(sz * (2.0 * field.b_z + field.h_z)),
            );
        }
    }
    for i in 0..10 {
        for j in 0..10 {
            h.add_to(i, j, lz.get(i, j).scale(field.b_z));
        }
    }
    h
}

/// The states and the average energy of the configuration of `groups`
/// under `h`: the trace of its block over its states. The `h` handed in
/// has to leave the configuration sector, so the hopping of the model,
/// which moves an electron between the `3d` and the ligand shells, is
/// switched off for it: the hopping has no diagonal element on a Fock
/// state, and the trace is the one of the full Hamiltonian.
///
/// # Errors
/// Returns the errors of `Sector::from_occupations` and of
/// `Expr::assemble`.
pub fn centroid(
    h: &Expr,
    space: &Space,
    groups: &[(&[FactorId], usize)],
) -> Result<(usize, f64), Error> {
    let sector = Sector::from_occupations(space, groups)?;
    let block = h.assemble(space, &sector, &sector, 0.0)?;
    let n = sector.len();
    Ok((n, block.trace().re / n as f64))
}
