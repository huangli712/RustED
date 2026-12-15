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
//!   (`EigenMethod`, `davidson`)
//! * build lattice models and their currents (`Lattice`, `hubbard_lattice`,
//!   `lattice_current`), correct the Lanczos sums at low temperature and by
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
//!   order (`nonlinear_response`) and the harmonics of a current under a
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
//! exact and the partial diagonalization and the thermal states,
//! `entanglement` the reduced density matrices and the entropies,
//! `statmech` the level statistics and the diagonal ensemble of a quench,
//! `krylov` the plan of a Krylov call that the Krylov spectra and the
//! samplers share, `krylov_spectrum` the Krylov dynamics at zero and at
//! low temperature and the transport coefficients,
//! `stochastic` the finite-temperature Lanczos, the canonical TPQ and the
//! Krylov dynamics by sampling, `greens` and `correlation` the Green's and
//! Lehmann correlation functions, the response functions and the static
//! spin observables, `realtime` the propagation in time, `symmetry` the
//! conserved charges, the Kramers partners and the symmetries cutting a
//! sector into blocks, `atomic` the angular momentum algebra, crystal
//! fields, Coulomb tensors and atomic data, `models` the Hubbard,
//! Kanamori, spin, Kondo, spin-boson and impurity models,
//! `open_system` the Lindblad master equation, `spectroscopy` the X-ray
//! spectra, `bath` the discretizations, the fits and the symmetries of a
//! star bath, `solver` the impurity solvers, `dmft` the mean-field loop.
//! The executable `rusted` takes the commands `dmft`, `impurity`,
//! `spin`, `quench` and `xas` from `src/cli`; `rusted dmft` picks its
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
mod entanglement;
mod error;
mod greens;
mod grid;
mod iterative;
mod krylov;
mod krylov_spectrum;
mod lineshape;
mod models;
mod open_system;
mod ops;
mod realtime;
mod rng;
mod shard;
mod solver;
mod sparse;
mod spectroscopy;
mod statmech;
mod stochastic;
mod symmetry;
mod vector;

pub use atomic::{
    CoulombTensor, CrystalField, ElementShells, InterShell, SlaterShell, SlaterShells, Wybourne,
};
pub use basis::{Charge, Factor, FactorId, Sector, Space, Spin, State};
pub use bath::{
    Bath, BathFit, BathFitOpts, BathGroupAction, BathPermutation, FitStatus, MatrixBath,
};
pub use blocks::{BlockBasis, Parity, Projection};
pub use correlation::{
    ConnectedTwoParticle, MultiTime, MultiTimeOpts, NonlinearResponse, Response, SpinCorrelation,
    Susceptibility, ThreePoint, ThreePointChannel, ThreePointOpts, TwoParticle, TwoParticleModes,
    TwoParticleOpts, VertexOpts,
};
pub use dense::Matrix;
pub use diagonalization::{
    BlockSpectrum, DiagOpts, Diagonalized, GroundSubspace, PartialBlock, PartialSpectrum,
    PartialThermalState, ThermalState, TruncatedThermal,
};
pub use dmft::{DmftHistory, DmftOpts, DmftStep, ScDmftHistory, ScDmftOpts, ScDmftStep};
pub use error::Error;
pub use greens::{
    AnomalousGreen, AnomalousOpts, ContourBranch, ContourGreen, LehmannOpts, LehmannTerms,
    SingleParticleGreen,
};
pub use iterative::{
    ArnoldiOpts, ArnoldiResolvent, EigenMethod, Eigenpairs, EigensolverOpts, Propagated,
    PropagatorOpts, ResolventOpts,
};
pub use krylov::{
    Dynamics, DynamicsLowOpts, DynamicsTerminator, DynamicsZeroOpts, SampleEstimate, StartKind,
};

pub use krylov_spectrum::{Drude, Transport, TransportOpts};
pub use lineshape::{Broadening, LineWidth};
pub use models::{
    BathCoupling, Bond, Exchange, Heisenberg, Hopping, KanamoriParams, Kondo, Lattice,
    LocalHamiltonian, Model, PhononCoupling, PhononSpec, SpinBoson, WannierHr,
};
pub use open_system::{Lindblad, LindbladOpts};
pub use ops::{Coef, Elem, Entry, Expr, SpinComponent, Term, TransitionTable};
pub use realtime::{
    EvolutionOpts, Floquet, Hhg, HhgOpts, OperatorEvolution, Pulse, SpectralQuench, StateOpts,
    StateTrajectory, TrackSpec, Wigner, WignerWindow,
};
pub use shard::Shard;
pub use solver::{
    BathMethod, FullSpectrumSolver, GroundStateSolver, ImpurityInput, ImpurityOutput,
    ImpuritySolver, LanczosReport, LanczosSolver, ScBath, ScImpurityInput, ScImpurityOutput,
    SolverMode,
};
pub use sparse::Csr;
pub use spectroscopy::{
    CoreHolePhonon, FrameRotation, IncidentLight, PolarizationAnalyzer, RixsOpts,
    ScatteringGeometry, SpectralCurve, SpectralCurve2D, TransientState, Transition, TransitionKind,
    XasOpts, XpsOpts,
};
pub use statmech::{DiagonalEnsemble, LevelStatistics};
pub use stochastic::{
    DynamicsPart, DynamicsThermalOpts, Ftlm, FtlmOpts, FtlmPart, Ltlm, LtlmOpts, Tpq, TpqOpts,
    TpqState,
};
pub use symmetry::{
    CombinationStatus, DihedralGroup, DihedralIrrep, FockPartition, KramersPartners, PartitionOpts,
    Su2, Su2Member, Su2Unit, SuN, SuNMember, SuNOrbital, SupportedCombination, Symmetries,
    SymmetryMethod, TimeReversal, Translation, Translation2D, Z2,
};

pub use budget::DENSE_BUDGET;
pub use open_system::LINDBLAD_MAX_DIM;
pub use symmetry::SYMMETRY_COMBINATIONS;

pub use atomic::{
    angular_momentum, atom_data, atom_keys, atomic_elements, clebsch_gordan, coulomb_expr,
    crystal_field, crystal_field_wybourne, cubic_f_wybourne, edge_data, edge_data_all, gaunt,
    jj_basis, spin_orbit, wigner_3j,
};
pub use bath::{
    break_bath_symmetry, fit_imtime, fit_matrix, fit_matsubara, fit_star, refine_star,
    symmetrize_bath,
};
pub use correlation::{
    nonlinear_response, response, spin_correlation, spin_magnetization, spin_structure_factor,
    susceptibility, three_point, two_particle, vertex,
};
pub use dense::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget};
pub use diagonalization::{diagonalize, diagonalize_lowest, diagonalize_thermal};
pub use dmft::{bethe_delta, bethe_dmft, bethe_g, bethe_sc_dmft};
pub use entanglement::{
    partial_trace, reduced_ensemble, reduced_pure_state, reduced_thermal, renyi_entropy,
    von_neumann_entropy,
};
pub use greens::{anomalous_single, contour_green, green_moments, iomega, lehmann_single};
pub use grid::uniform_grid;
pub use iterative::{arnoldi_resolvent, davidson, exp_iht, lanczos, resolvent};
pub use krylov_spectrum::{conductivity, dynamics_low, dynamics_zero};
pub use models::{
    bond_kinetic, heisenberg_lattice, heisenberg_model, hubbard_atom, hubbard_chain,
    hubbard_cluster, hubbard_dimer, hubbard_lattice, impurity_model, kanamori_cluster,
    kanamori_offdiag_terms, kondo_lattice, kondo_model, lattice_current, spin_boson_model,
    tj_lattice, wannier_hr_to_expr,
};
pub use open_system::lindblad;
pub use ops::{
    apply_elem, apply_term, constant, density_scattering, hermitian_pair, spin_dot,
    spin_scattering, spin_sminus, spin_splus, spin_sz, spin_total_squared, to_dense,
};
pub use realtime::{
    drive, evolve_quench, evolve_state, floquet, floquet_error, halving_error, hhg, midpoint_steps,
};
pub use solver::{solve_impurity, solve_sc_impurity};
pub use spectroscopy::{
    franck_condon, incoming_operators, outgoing_operators, rixs, rixs_lanczos, rixs_transient,
    rotated_light, rotated_scattering, rotation_from_axes, rotation_zyz, spectroscopy_sectors, xas,
    xas_lanczos, xas_transient, xas_vibronic, xps,
};
pub use statmech::{diagonal_ensemble, kullback_leibler, level_statistics};
pub use stochastic::{
    canonical_tpq, dynamics_merge, dynamics_thermal, dynamics_thermal_part, ftlm, ftlm_merge,
    ftlm_part, ftlm_tail, ltlm,
};
pub use symmetry::{
    autopartition, build_blocks, check_block_invariance, connected_components, kramers_partners,
    lookup_symmetry_combination, particle_hole, spin_inversion, zigzag,
};

#[cfg(test)]
mod testing;
