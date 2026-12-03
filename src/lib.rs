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
//! * build Fock-sector bases and operator expressions (`basis`, `ops`)
//! * diagonalize dense and sparse Hamiltonian blocks (`linalg`)
//! * evaluate thermal expectation values, Green's functions and
//!   correlation functions through Lehmann sums (`spectrum`, `greens`,
//!   `correlation`)
//! * propagate quenched and driven systems in real time (`realtime`)
//! * use the impurity solver as a DMFT engine (`dmft`)
//!

#![forbid(unsafe_code)]

mod error;

/// Hilbert-space factors, the bit layout of a state and the
/// occupation-number sectors.
pub mod basis;

pub use error::Error;
