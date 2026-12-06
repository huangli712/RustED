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
mod spectrum;
mod symmetry;

pub use basis::{BlockBasis, Charge, Factor, FactorId, Projection, Sector, Space, Spin, State};
pub use complex::Complex;
pub use correlation::{
    Channel, MultiTime, MultiTimeOpts, Susceptibility, ThreePoint, ThreePointChannel,
    ThreePointOpts, TwoParticle, TwoParticleOpts, Vertex, VertexOpts,
};
pub use dmft::{
    Bath, BathFit, BathFitOpts, BathMethod, DmftHistory, DmftOpts, DmftStep, FitStatus,
    FullSpectrum, GroundState, ImpurityInput, ImpurityOutput, ImpuritySolver, Matrices, MatrixBath,
    SolverMode,
};
pub use error::Error;
pub use greens::{Anomalous, AnomalousOpts, Lehmann, LehmannOpts, TermList};
pub use linalg::{Csr, Lanczos, LanczosOpts, Matrix, MatrixRef};
pub use models::{BathCoupling, Heisenberg, KanamoriParams, Kondo, LocalHamiltonian, Model};
pub use models::{PhononCoupling, PhononSpec, SpinBoson};
pub use ops::{Coef, Elem, Entry, Expr, Term, TransitionTable};
pub use realtime::{Evolution, EvolutionOpts, Lindblad, LindbladOpts, RealTime, Tracked};
pub use spectrum::{
    BlockSpectrum, DiagOpts, Diagonalized, GroundLevel, PartialBlock, PartialSpectrum,
    SpinCorrelation, ThermalState,
};
pub use symmetry::{
    Irrep, Member, Method, Parity, Partition, PartitionOpts, PointGroup, Status, Su2,
    SupportedCombination, Symmetries, TABLE, Translation, Z2,
};

pub use capacity::{DENSE_BUDGET, LIND_BLAD_DIM};

pub use correlation::{susceptibility, three_point, two_particle, vertex};
pub use dmft::{
    bethe_delta, bethe_dmft, bethe_g, fit_imtime, fit_matrix, fit_matsubara, fit_star, refine_star,
    solve_impurity, uniform_grid,
};
pub use greens::{anomalous_single, iomega, lehmann_single, moments};
pub use linalg::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget, lanczos};
pub use models::{
    heisenberg_model, hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer,
    kanamori_cluster, kondo_model, spin_boson_model,
};
pub use models::{impurity_model, kanamori_offdiag_terms};
pub use ops::{apply_elem, apply_term, constant, hermitian_pair, to_dense};
pub use realtime::{
    drive, entanglement_entropy, halving_error, lindblad, midpoint_steps, partial_trace,
    reduced_evolution_operator, reduced_pure, reduced_thermal,
};
pub use spectrum::{
    diagonalize, diagonalize_lowest, spin_correlation, spin_dot, spin_magnetization, spin_sminus,
    spin_splus, spin_structure_factor, spin_sz, spin_total_squared,
};
pub use symmetry::{
    autopartition, build_blocks, check_block_invariance, combination, connected_components,
    particle_hole, spin_inversion, zigzag,
};

#[cfg(test)]
mod testing;
