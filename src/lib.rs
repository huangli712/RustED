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
//! `basis` builds the Fock sectors, `ops` the operator expressions,
//! `linalg` the dense and the sparse linear algebra with the Lanczos
//! solver, `spectrum` the diagonalization, the thermal state and the
//! Lanczos enumerations, `greens` and `correlation` the Green's and the
//! correlation functions with the level statistics, `realtime` the
//! propagation in time, `symmetry` the conserved charges, `models` the
//! Hubbard, Kanamori, spin and impurity models and the atomic shells,
//! `spectroscopy` the X-ray spectra, `dmft` the impurity solver, the
//! bath discretizations, the bath symmetries and the mean-field loop.
//! The executables in `src/bin` share the command line of
//! `src/bin/common`; `rusted-dmft` picks its impurity solver by
//! `--solver`.
//!

#![forbid(unsafe_code)]

mod basis;
mod capacity;
mod complex;
mod correlation;
mod dmft;
mod error;
mod greens;
mod linalg;
mod models;
mod ops;
mod realtime;
mod spectroscopy;
mod spectrum;
mod symmetry;

pub use basis::{
    BlockBasis, Charge, Factor, FactorId, Projection, Sector, Shard, Space, Spin, State,
};
pub use complex::Complex;
pub use correlation::{
    Broadening, Channel, DiagonalEnsemble, Drude, Dynamics, DynamicsOpts, DynamicsPart,
    LevelStatistics, MultiTime, MultiTimeOpts, Nonlinear, Response, SpinComponent, Susceptibility,
    Terminator, ThreePoint, ThreePointChannel, ThreePointOpts, Transport, TransportOpts,
    TwoParticle, TwoParticleOpts, Vertex, VertexOpts, Width,
};
pub use dmft::{
    Bath, BathFit, BathFitOpts, BathMethod, DmftHistory, DmftOpts, DmftStep, FitStatus,
    FullSpectrum, GroundState, GroupAction, ImpurityInput, ImpurityOutput, ImpuritySolver,
    LanczosReport, LanczosSolver, Matrices, MatrixBath, Permutation, ScBath, ScDmftOpts,
    ScDmftResult, ScDmftStep, ScImpurityInput, ScImpurityOutput, SolverMode,
};
pub use error::Error;
pub use greens::{Anomalous, AnomalousOpts, Branch, ContourGreen, Lehmann, LehmannOpts, TermList};
pub use linalg::{
    ArnoldiOpts, Csr, Eigensolver, Lanczos, LanczosOpts, Matrix, MatrixRef, Propagated,
    PropagatorOpts, ResolventOpts, Shifted,
};
pub use models::{
    AtomicShells, BathCoupling, Bond, CoulombTensor, CrystalField, Exchange, Heisenberg, Hopping,
    InterShell, KanamoriParams, Kondo, Lattice, LocalHamiltonian, Model, Shell, Shells, WannierHr,
    Wybourne,
};
pub use models::{PhononCoupling, PhononSpec, SpinBoson};
pub use ops::{Coef, Elem, Entry, Expr, Term, TransitionTable};
pub use realtime::{
    Evolution, EvolutionOpts, Floquet, Hhg, Lindblad, LindbladOpts, Pulse, RealTime,
    StateEvolution, StateOpts, Tracked, Wigner, Window,
};
pub use spectroscopy::{
    Analysis, Geometry, Light, Phonon, RixsOpts, Rotation, Spectrum, Spectrum2D, Transient,
    Transition, TransitionKind, XasOpts, XpsOpts,
};
pub use spectrum::{
    BlockSpectrum, DiagOpts, Diagonalized, Estimate, Ftlm, FtlmOpts, FtlmPart, GroundLevel, Ltlm,
    LtlmOpts, PartialBlock, PartialSpectrum, PartialThermal, SpinCorrelation, Start, ThermalState,
    Tpq, TpqOpts, TpqState, Truncated,
};
pub use symmetry::{
    AngularObject, Irrep, Kramers, Member, Method, Orbital, Parity, Partition, PartitionOpts,
    PointGroup, Status, Su2, SuN, SuNMember, SupportedCombination, Symmetries, TABLE, TimeReversal,
    Translation, Translation2d, Z2,
};

pub use capacity::{DENSE_BUDGET, LIND_BLAD_DIM};

pub use correlation::{
    conductivity, density_scattering, diagonal_ensemble, dynamics_low, dynamics_merge,
    dynamics_thermal, dynamics_thermal_part, dynamics_zero, kullback_leibler, level_statistics,
    response, response_functions, spin_scattering, susceptibility, three_point, two_particle,
    vertex,
};
pub use dmft::{
    bethe_delta, bethe_dmft, bethe_g, bethe_sc_dmft, break_symmetry, fit_imtime, fit_matrix,
    fit_matsubara, fit_star, refine_star, solve_impurity, symmetrize, uniform_grid,
};
pub use greens::{anomalous_single, contour_green, iomega, lehmann_single, moments};
pub use linalg::{
    arnoldi_resolvent, davidson, eigh, eigh_householder, eigh_jacobi, eigh_with_budget, exp_iht,
    lanczos, resolvent,
};
pub use models::{
    angular_momentum, clebsch_gordan, coulomb_expr, crystal_field, crystal_field_wybourne, cubic_f,
    gaunt, jj_basis, spin_orbit, wigner_3j,
};
pub use models::{atom_data, atom_keys, edge_data, edge_data_all, elements};
pub use models::{
    bond_kinetic, current, heisenberg_lattice, heisenberg_model, hr_to_expr, hubbard_atom,
    hubbard_chain, hubbard_cluster, hubbard_dimer, hubbard_lattice, kanamori_cluster,
    kondo_lattice, kondo_model, spin_boson_model, tj_lattice,
};
pub use models::{impurity_model, kanamori_offdiag_terms};
pub use ops::{apply_elem, apply_term, constant, hermitian_pair, to_dense};
pub use realtime::{
    drive, entanglement_entropy, evolve_quench, evolve_state, floquet, floquet_error,
    halving_error, hhg, lindblad, midpoint_steps, otoc, partial_trace, reduced_evolution_operator,
    reduced_pure, reduced_state, reduced_thermal, renyi_entropy,
};
pub use spectroscopy::{
    euler, franck_condon, outgoing_operators, rixs, rixs_lanczos, rixs_transient, rotated_light,
    rotated_scattering, rotation, spectroscopy_sectors, transition_operators, xas, xas_lanczos,
    xas_transient, xas_vibronic, xps,
};
pub use spectrum::{
    canonical_tpq, diagonalize, diagonalize_lowest, diagonalize_thermal, ftlm, ftlm_merge,
    ftlm_part, ftlm_tail, ltlm, spin_correlation, spin_dot, spin_magnetization, spin_sminus,
    spin_splus, spin_structure_factor, spin_sz, spin_total_squared,
};
pub use symmetry::{
    autopartition, build_blocks, check_block_invariance, combination, connected_components,
    kramers_partners, particle_hole, spin_inversion, zigzag,
};

#[cfg(test)]
mod testing;
