//
// Project : RustED (风荷)
// File    : examples/screening/model.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the clusters with a core level and bosonic modes of the
//           screening study
//

//! The models: a valence cluster of `hubbard_cluster`, one core level on
//! the metal site `0`, and bosonic modes coupled to the valence density
//! of a site (the screening mode), to the number of core holes (the
//! core-hole phonon) or to the total charge of a site (the Holstein
//! coupling of Werner and Eckstein). The absorption `D` moves a core
//! electron into the metal orbital, the pump couples to the dipole
//! `J = sum_i r_i n_i`. The sectors are resolved by spin: the initial
//! states of the valence numbers `(n_up, n_down)`, and one sector with a
//! core hole per absorbed spin, one more valence electron and one core
//! electron fewer of that spin, the states a spin conserving dipole
//! reaches.

use fir::complex::Complex;

use rusted::blocks::BlockBasis;
use rusted::error::Error;
use rusted::hilbert::{Factor, FactorId, Sector, Space, Spin};
use rusted::operators::{Elem, Expr, Term};

use rusted::models::hubbard_cluster;

/// The core level of the metal site.
#[derive(Clone, Copy, Debug)]
pub struct Core {
    /// The energy of a core electron.
    pub eps: f64,

    /// The repulsion of the two core electrons.
    pub u: f64,

    /// The repulsion of a core electron and a valence electron of the
    /// metal site.
    pub u_cd: f64,
}

/// What a bosonic mode couples to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Target {
    /// `g (n_i - offset) (b + b^dag)`: the valence density of the site
    /// `i`.
    Site(usize),

    /// `g (2 - n_c) (b + b^dag)`: the number of core holes.
    CoreHoles,

    /// `g (n_i + n_c) (b + b^dag)`: the total charge of the site `i`.
    Charge(usize),
}

/// A bosonic mode.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// The frequency of the mode.
    pub omega: f64,

    /// The coupling of the mode.
    pub g: f64,

    /// The highest phonon number kept.
    pub n_max: usize,

    /// What the mode couples to.
    pub target: Target,

    /// The offset of the density of a `Target::Site`.
    pub offset: f64,
}

/// A cluster: one orbital per valence site, the core level on the metal
/// site `0` and the bosonic modes.
#[derive(Clone, Debug)]
pub struct Cluster {
    /// The name of the cluster.
    pub name: String,

    /// The valence energies.
    pub eps: Vec<f64>,

    /// The valence Hubbard repulsions.
    pub u: Vec<f64>,

    /// The bonds `(i, j, t)`.
    pub bonds: Vec<(usize, usize, f64)>,

    /// The number of the valence electrons.
    pub n_valence: usize,

    /// The dipole positions of the sites.
    pub positions: Vec<f64>,

    /// The core level.
    pub core: Core,

    /// The bosonic modes.
    pub modes: Vec<Mode>,
}

impl Cluster {
    /// The same cluster without a boson.
    pub fn bare(&self) -> Cluster {
        self.with_modes(String::from("bare"), Vec::new())
    }

    /// The same cluster with the bosonic `modes`, under the `name`.
    pub fn with_modes(&self, name: String, modes: Vec<Mode>) -> Cluster {
        Cluster {
            name,
            eps: self.eps.clone(),
            u: self.u.clone(),
            bonds: self.bonds.clone(),
            n_valence: self.n_valence,
            positions: self.positions.clone(),
            core: self.core,
            modes,
        }
    }

    /// The space, the Hamiltonian, the absorption and the pump dipole,
    /// and the sectors without and with a core hole.
    ///
    /// # Errors
    /// Returns the errors of `hubbard_cluster`, `Space::new` and
    /// `Sector::from_occupations`.
    pub fn build(&self) -> Result<Model, Error> {
        let l = self.eps.len();
        let valence = hubbard_cluster(l, &self.eps, &self.bonds, &self.u, 0.0)?;
        let mut factors: Vec<Factor> = (0..2 * l)
            .map(|k| *valence.space.factor(FactorId::new(k)))
            .collect();
        for spin in [Spin::Up, Spin::Down] {
            factors.push(Factor::Fermion {
                site: 0,
                orbital: 1,
                spin,
            });
        }
        for (a, mode) in self.modes.iter().enumerate() {
            factors.push(Factor::Boson {
                site: 0,
                orbital: a,
                n_max: mode.n_max,
            });
        }
        let space = Space::new(factors)?;
        let at = |site: usize, spin: usize| FactorId::new(2 * site + spin);
        let metal = [at(0, 0), at(0, 1)];
        let core = [FactorId::new(2 * l), FactorId::new(2 * l + 1)];
        let bosons: Vec<FactorId> = (0..self.modes.len())
            .map(|a| FactorId::new(2 * l + 2 + a))
            .collect();

        let mut h = valence.hamiltonian.clone();
        for c in core {
            h = h + Expr::new(Complex::from(self.core.eps), vec![Elem::Number(c)]);
        }
        h = h + Expr::new(
            Complex::from(self.core.u),
            vec![Elem::Number(core[0]), Elem::Number(core[1])],
        );
        for c in core {
            for m in metal {
                h = h + Expr::new(
                    Complex::from(self.core.u_cd),
                    vec![Elem::Number(c), Elem::Number(m)],
                );
            }
        }
        for (a, mode) in self.modes.iter().enumerate() {
            let b = bosons[a];
            h = h + Expr::new(Complex::from(mode.omega), vec![Elem::Number(b)]);
            // the densities the mode couples to, and the constant of
            // the coupling
            let mut density: Vec<(FactorId, f64)> = Vec::new();
            let mut constant = 0.0;
            match mode.target {
                Target::Site(i) => {
                    for spin in 0..2 {
                        density.push((at(i, spin), 1.0));
                    }
                    constant = -mode.offset;
                }
                Target::CoreHoles => {
                    for c in core {
                        density.push((c, -1.0));
                    }
                    constant = 2.0;
                }
                Target::Charge(i) => {
                    for spin in 0..2 {
                        density.push((at(i, spin), 1.0));
                    }
                    for c in core {
                        density.push((c, 1.0));
                    }
                }
            }
            for create in [false, true] {
                let head = if create {
                    Elem::Create(b)
                } else {
                    Elem::Annihilate(b)
                };
                h = h + Expr::new(Complex::from(mode.g * constant), vec![head]);
                for &(id, sign) in &density {
                    h = h + Expr::new(Complex::from(mode.g * sign), vec![Elem::Number(id), head]);
                }
            }
        }

        let d = Expr::from_terms(
            (0..2)
                .map(|s| {
                    Term::new(
                        Complex::ONE,
                        vec![Elem::Create(metal[s]), Elem::Annihilate(core[s])],
                    )
                })
                .collect(),
        );
        let j = Expr::from_terms(
            self.positions
                .iter()
                .enumerate()
                .flat_map(|(i, &r)| {
                    (0..2).map(move |s| Term::new(Complex::from(r), vec![Elem::Number(at(i, s))]))
                })
                .collect(),
        );

        let up: Vec<FactorId> = (0..l).map(|i| at(i, 0)).collect();
        let down: Vec<FactorId> = (0..l).map(|i| at(i, 1)).collect();
        let n = self.n_valence;
        let spins: Vec<(usize, usize)> = if n.is_multiple_of(2) {
            vec![(n / 2, n / 2)]
        } else {
            vec![(n.div_ceil(2), n / 2), (n / 2, n.div_ceil(2))]
        };
        let mut initial = Vec::new();
        let mut holes = Vec::new();
        for &(n_up, n_down) in &spins {
            initial.push(BlockBasis::Fock(Sector::from_occupations(
                &space,
                &[
                    (up.as_slice(), n_up),
                    (down.as_slice(), n_down),
                    (&core[0..1], 1),
                    (&core[1..2], 1),
                ],
            )?));
            for (spin, n_up, n_down) in [(0usize, n_up + 1, n_down), (1usize, n_up, n_down + 1)] {
                if n_up > l || n_down > l {
                    continue;
                }
                holes.push(BlockBasis::Fock(Sector::from_occupations(
                    &space,
                    &[
                        (up.as_slice(), n_up),
                        (down.as_slice(), n_down),
                        (&core[spin..spin + 1], 0),
                        (&core[1 - spin..2 - spin], 1),
                    ],
                )?));
            }
        }
        Ok(Model {
            space,
            h,
            d,
            j,
            metal,
            bosons,
            initial,
            holes,
        })
    }
}

/// The built cluster.
pub struct Model {
    /// The Hilbert space: the valence spin-orbitals, the core spin-orbitals
    /// and the bosons.
    pub space: Space,

    /// The Hamiltonian.
    pub h: Expr,

    /// The absorption `D = sum_sigma d^dag_{0 sigma} c_sigma`.
    pub d: Expr,

    /// The dipole `J = sum_i r_i n_i` the pump couples to.
    pub j: Expr,

    /// The valence modes of the metal site, up and down.
    pub metal: [FactorId; 2],

    /// The bosonic modes.
    pub bosons: Vec<FactorId>,

    /// The blocks without a core hole, one per valence `(n_up, n_down)`.
    pub initial: Vec<BlockBasis>,

    /// The blocks with one core hole.
    pub holes: Vec<BlockBasis>,
}

/// The screening mode of the metal site: the frequency `1`, coupled by
/// `g` to its valence density, truncated to the phonon number `n_max`.
pub fn screening(g: f64, n_max: usize) -> Mode {
    Mode {
        omega: 1.0,
        g,
        n_max,
        target: Target::Site(0),
        offset: 0.0,
    }
}

/// The core-hole phonon: the frequency `1`, coupled by `m` to the number
/// of core holes, truncated to the phonon number `n_max`.
pub fn core_phonon(m: f64, n_max: usize) -> Mode {
    Mode {
        omega: 1.0,
        g: m,
        n_max,
        target: Target::CoreHoles,
        offset: 0.0,
    }
}

/// A single site: the metal orbital of the energy `eps` and the
/// repulsion `u`, `n` valence electrons, the core level `core` and the
/// bosonic `modes`, under the `name`.
pub fn site(name: &str, eps: f64, u: f64, n: usize, core: Core, modes: Vec<Mode>) -> Cluster {
    Cluster {
        name: String::from(name),
        eps: vec![eps],
        u: vec![u],
        bonds: Vec::new(),
        n_valence: n,
        positions: vec![0.0],
        core,
        modes,
    }
}

/// The clusters of the study, in units of the hopping: the metal orbitals
/// at the effective energy `-U / 2` with `U = 4`, the ligand orbital two
/// energies above, the bonds of `-1`, and the core level of the probed
/// site `0` with the core-valence repulsion `u_cd = 1`, its energy being
/// the zero of the photon axis. The full core level of the probed site
/// repels each of its valence electrons by `u_cd`, so the bare orbital of
/// that site lies `2 u_cd` below the others and every metal site has the
/// same effective energy with a full core; the core hole of the
/// absorption then attracts each valence electron of the site by `u_cd`.
pub fn presets() -> Vec<Cluster> {
    let (u, delta, t, core) = (
        4.0,
        2.0,
        -1.0,
        Core {
            eps: 0.0,
            u: 0.0,
            u_cd: 1.0,
        },
    );
    let metal = -u / 2.0;
    // the probed site, below the others by the repulsion of its full core
    let probed = metal - 2.0 * core.u_cd;
    vec![
        // the d-p cluster: one metal ion and one ligand orbital
        Cluster {
            name: String::from("dp"),
            eps: vec![probed, metal + delta],
            u: vec![u, 0.0],
            bonds: vec![(0, 1, t)],
            n_valence: 1,
            positions: vec![-0.5, 0.5],
            core,
            modes: Vec::new(),
        },
        // the Hubbard-Holstein dimer: two metal ions
        Cluster {
            name: String::from("dimer"),
            eps: vec![probed, metal],
            u: vec![u, u],
            bonds: vec![(0, 1, t)],
            n_valence: 2,
            positions: vec![-0.5, 0.5],
            core,
            modes: Vec::new(),
        },
        // two metal ions bridged by a ligand orbital
        Cluster {
            name: String::from("d2p"),
            eps: vec![probed, metal, metal + delta],
            u: vec![u, u, 0.0],
            bonds: vec![(0, 2, t), (1, 2, t)],
            n_valence: 2,
            positions: vec![0.0, 2.0, 1.0],
            core,
            modes: Vec::new(),
        },
        // the ring of four metal ions, projected on an axis
        Cluster {
            name: String::from("ring4"),
            eps: vec![probed, metal, metal, metal],
            u: vec![u; 4],
            bonds: vec![(0, 1, t), (1, 2, t), (2, 3, t), (3, 0, t)],
            n_valence: 4,
            positions: vec![0.5, -0.5, -0.5, 0.5],
            core,
            modes: Vec::new(),
        },
    ]
}
