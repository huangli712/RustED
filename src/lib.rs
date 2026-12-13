//
// Project : RustED (风荷)
// File    : src/lib.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : crate root: the crate documentation and the module tree
//

//!
//! RustED
//!
//! `RustED` is a Rust crate for exact diagonalization of correlated
//! many-body systems built from fermionic modes, truncated bosonic modes
//! and spin-S local spaces. It provides application programming
//! interfaces to
//!
//! * build Fock-sector bases and operator expressions
//! * diagonalize dense and sparse Hamiltonian blocks
//! * evaluate thermal expectation values, Green's functions and
//!   correlation functions through Lehmann sums
//! * propagate quenched and driven systems in real time
//! * use the impurity solver as a DMFT engine
//! * build atomic models: angular momentum, crystal fields, Coulomb
//!   tensors and X-ray transitions, and compute X-ray spectra
//! * enumerate the thermally relevant states and estimate thermodynamic
//!   sums by the finite-temperature Lanczos method
//! * analyse the level statistics and the diagonal ensemble of a quench
//! * average a star bath over a symmetry group
//! * act on sectors of `1e7` states and on their projected blocks
//!   without a dense matrix, cut a call into shards (`Shard`,
//!   `ftlm_part`, `ftlm_merge`) and solve by the block Davidson method
//!   (`Eigensolver`, `davidson`)
//! * build lattice models and their currents (`Lattice`, `hubbard_lattice`,
//!   `current`), correct the Lanczos sums at low temperature and by
//!   canonical thermal pure quantum states (`ltlm`, `canonical_tpq`), and
//!   compute dynamical correlation functions and the optical conductivity
//!   (`dynamics_zero`, `conductivity`)
//! * build the X-ray spectra of an ion from the atomic data of EDRIXS
//!   the crate holds (`atom_data`), with the Voigt line shape and a
//!   width varying with the energy, in local axes turned at will, by the
//!   dipole, quadrupole, magnetic dipole and octupole transitions, the
//!   photoemission and the phonon satellites (`xas`, `rixs`, `xps`,
//!   `xas_vibronic`)
//! * act on a state vector by the exponential of a Hamiltonian with a
//!   certificate (`exp_iht`), evolve a state vector in real time with its
//!   single-time expectation values and its entanglement (`evolve_state`,
//!   `evolve_quench`), take the Green's functions on a contour
//!   (`contour_green`), the response functions of the second and the third
//!   order (`response_functions`) and the harmonics of a current under a
//!   Peierls pulse (`hhg`)
//! * solve an impurity problem at a finite temperature on its lowest
//!   eigenpairs by Lanczos, the resolvents by the Arnoldi factorization
//!   (`LanczosSolver`)
//!
//! The modules are private and their public items are re-exported flat.
//! `basis` builds the Fock sectors, `blocks` the symmetry-adapted block
//! bases, `ops` the operator expressions and spin operators, `dense` and
//! `iterative` the dense and the iterative linear algebra, `lineshape`
//! the Gaussian, Lorentzian and Voigt line shapes, `diagonalization` the
//! exact and the partial diagonalization, the thermal states, the
//! reduced density matrices and the entropies, the Kramers partners and
//! the static spin observables, `stochastic` the finite-temperature
//! Lanczos, canonical TPQ and Krylov dynamics, `greens` and
//! `correlation` the Green's and Lehmann correlation functions,
//! `realtime` the propagation in time with the level statistics and the
//! diagonal ensemble of a quench, `symmetry` the conserved charges and
//! the symmetries cutting a sector into blocks, `atomic` the angular
//! momentum algebra, crystal fields, Coulomb tensors and atomic data,
//! `models` the Hubbard, Kanamori, spin, Kondo, spin-boson and impurity
//! models, `spectroscopy` the X-ray spectra, `bath` the
//! discretizations, the fits and the symmetries of a star bath,
//! `solver` the impurity solvers, `dmft` the mean-field loop. The
//! executable `rusted` takes the commands `dmft`, `impurity`, `spin`,
//! `quench` and `xas` from `src/cli`; `rusted dmft` picks its
//! impurity solver by `--solver`.
//!

#![forbid(unsafe_code)]

mod atomic;
mod basis;
mod bath;
mod blocks;
mod budget;
mod correlation;
mod dense;
mod diagonalization;
mod dmft;
mod error;
mod greens;
mod iterative;
mod lineshape;
mod models;
mod ops;
mod realtime;
mod solver;
mod spectroscopy;
mod stochastic;
mod symmetry;

pub use atomic::{AtomicShells, CoulombTensor, CrystalField, InterShell, Shell, Shells, Wybourne};
pub use basis::{Charge, Factor, FactorId, Sector, Space, Spin, State};
pub use bath::{Bath, BathFit, BathFitOpts, FitStatus, GroupAction, MatrixBath, Permutation};
pub use blocks::{BlockBasis, Parity, Projection, Translation, Translation2d};
pub use correlation::{
    MultiTime, MultiTimeOpts, Nonlinear, Response, Susceptibility, ThreePoint, ThreePointChannel,
    ThreePointOpts, TwoParticle, TwoParticleChannel, TwoParticleOpts, Vertex, VertexOpts,
};
pub use dense::{Matrix, MatrixRef};
pub use diagonalization::{
    BlockSpectrum, DiagOpts, Diagonalized, GroundLevel, Kramers, PartialBlock, PartialSpectrum,
    PartialThermal, SpinCorrelation, ThermalState, Truncated,
};
pub use dmft::{DmftHistory, DmftOpts, DmftStep, Matrices, ScDmftOpts, ScDmftResult, ScDmftStep};
pub use error::Error;
pub use greens::{
    Anomalous, AnomalousOpts, ContourBranch, ContourGreen, Lehmann, LehmannOpts, TermList,
};
pub use iterative::{
    ArnoldiOpts, Csr, Eigensolver, Lanczos, LanczosOpts, Propagated, PropagatorOpts, ResolventOpts,
    Shard, Shifted,
};
pub use lineshape::{Broadening, Width};
pub use models::{
    BathCoupling, Bond, Exchange, Heisenberg, Hopping, KanamoriParams, Kondo, Lattice,
    LocalHamiltonian, Model, PhononCoupling, PhononSpec, SpinBoson, WannierHr,
};
pub use ops::{Coef, Elem, Entry, Expr, Term, TransitionTable};
pub use realtime::{
    DiagonalEnsemble, Evolution, EvolutionOpts, Floquet, Hhg, LevelStatistics, Lindblad,
    LindbladOpts, Pulse, RealTime, StateEvolution, StateOpts, Tracked, Wigner, WignerWindow,
};
pub use solver::{
    BathMethod, FullSpectrum, GroundState, ImpurityInput, ImpurityOutput, ImpuritySolver,
    LanczosReport, LanczosSolver, ScBath, ScImpurityInput, ScImpurityOutput, SolverMode,
};
pub use spectroscopy::{
    Analyzer, Light, Phonon, RixsOpts, Rotation, ScatteringGeometry, SpectralCurve,
    SpectralCurve2D, Transient, Transition, TransitionKind, XasOpts, XpsOpts,
};
pub use stochastic::{
    Drude, Dynamics, DynamicsOpts, DynamicsPart, DynamicsTerminator, Estimate, Ftlm, FtlmOpts,
    FtlmPart, Ltlm, LtlmOpts, SpinComponent, StartKind, Tpq, TpqOpts, TpqState, Transport,
    TransportOpts,
};
pub use symmetry::{
    AngularObject, CombinationStatus, Irrep, Orbital, Partition, PartitionOpts, PointGroup, Su2,
    Su2Member, SuN, SuNMember, SupportedCombination, Symmetries, SymmetryMethod, TimeReversal, Z2,
};

pub use budget::DENSE_BUDGET;
pub use realtime::LIND_BLAD_DIM;
pub use symmetry::TABLE;

pub use atomic::{
    angular_momentum, atom_data, atom_keys, clebsch_gordan, coulomb_expr, crystal_field,
    crystal_field_wybourne, cubic_f, edge_data, edge_data_all, elements, gaunt, jj_basis,
    spin_orbit, wigner_3j,
};
pub use bath::{
    break_symmetry, fit_imtime, fit_matrix, fit_matsubara, fit_star, refine_star, symmetrize,
    uniform_grid,
};
pub use correlation::{
    response, response_functions, susceptibility, three_point, two_particle, vertex,
};
pub use dense::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};
pub use diagonalization::{
    diagonalize, diagonalize_lowest, diagonalize_thermal, entanglement_entropy, kramers_partners,
    partial_trace, reduced_evolution_operator, reduced_pure, reduced_state, reduced_thermal,
    renyi_entropy, spin_correlation, spin_magnetization, spin_structure_factor,
};
pub use dmft::{bethe_delta, bethe_dmft, bethe_g, bethe_sc_dmft};
pub use greens::{anomalous_single, contour_green, iomega, lehmann_single, moments};
pub use iterative::{arnoldi_resolvent, davidson, exp_iht, lanczos, resolvent};
pub use models::{
    bond_kinetic, current, heisenberg_lattice, heisenberg_model, hr_to_expr, hubbard_atom,
    hubbard_chain, hubbard_cluster, hubbard_dimer, hubbard_lattice, impurity_model,
    kanamori_cluster, kanamori_offdiag_terms, kondo_lattice, kondo_model, spin_boson_model,
    tj_lattice,
};
pub use ops::{
    apply_elem, apply_term, constant, hermitian_pair, spin_dot, spin_sminus, spin_splus, spin_sz,
    spin_total_squared, to_dense,
};
pub use realtime::{
    diagonal_ensemble, drive, evolve_quench, evolve_state, floquet, floquet_error, halving_error,
    hhg, kullback_leibler, level_statistics, lindblad, midpoint_steps, otoc,
};
pub use solver::solve_impurity;
pub use spectroscopy::{
    euler, franck_condon, outgoing_operators, rixs, rixs_lanczos, rixs_transient, rotated_light,
    rotated_scattering, rotation, spectroscopy_sectors, transition_operators, xas, xas_lanczos,
    xas_transient, xas_vibronic, xps,
};
pub use stochastic::{
    canonical_tpq, conductivity, density_scattering, dynamics_low, dynamics_merge,
    dynamics_thermal, dynamics_thermal_part, dynamics_zero, ftlm, ftlm_merge, ftlm_part, ftlm_tail,
    ltlm, spin_scattering,
};
pub use symmetry::{
    autopartition, build_blocks, check_block_invariance, combination, connected_components,
    particle_hole, spin_inversion, zigzag,
};

#[cfg(test)]
mod testing;
