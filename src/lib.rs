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
mod complex;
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
pub use error::Error;
pub use greens::{Lehmann, LehmannOpts, TermList};
pub use linalg::{Csr, Lanczos, LanczosOpts, Matrix, MatrixRef};
pub use models::{BathCoupling, KanamoriParams, LocalHamiltonian, Model};
pub use models::{PhononCoupling, PhononSpec};
pub use ops::{Coef, Elem, Entry, Expr, Term, TransitionTable};
pub use realtime::{Evolution, EvolutionOpts, RealTime, Tracked};
pub use spectrum::{BlockSpectrum, DiagOpts, Diagonalized, ThermalState};
pub use symmetry::{Parity, Partition, PartitionOpts, Z2};

pub use greens::{iomega, lehmann_single, moments};
pub use linalg::{eigh, eigh_householder, eigh_jacobi, eigh_with_budget, lanczos};
pub use models::{hubbard_atom, hubbard_chain, hubbard_cluster, hubbard_dimer, kanamori_cluster};
pub use models::{impurity_model, kanamori_offdiag_terms};
pub use ops::{apply_elem, apply_term, constant, hermitian_pair, to_dense};
pub use spectrum::diagonalize;
pub use symmetry::{autopartition, connected_components, particle_hole, spin_inversion, zigzag};

#[cfg(test)]
mod testing;
