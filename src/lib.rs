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
//! The modules are public and the crate root re-exports nothing: an
//! item is reached through its module, as `rusted::ops::Expr` and
//! `rusted::dense::eigh`.
//! `basis` builds the Fock sectors, `blocks` the symmetry-adapted block
//! bases, `ops` the operator expressions and spin operators, `dense` and
//! `iterative` the dense and the iterative linear algebra, `lineshape`
//! the Gaussian, Lorentzian and Voigt line shapes, `diagonalization` the
//! exact and the partial diagonalization and the thermal states,
//! `entanglement` the reduced density matrices and the entropies,
//! `statmech` the level statistics and the diagonal ensemble of a quench,
//! `krylov` the plan of a Krylov call that the Krylov spectra and the
//! samplers share, `spectra` the Krylov dynamics at zero and at low
//! temperature and the transport coefficients,
//! `stochastic` the finite-temperature Lanczos, the canonical TPQ and the
//! Krylov dynamics by sampling, `greens` and `correlation` the Green's and
//! Lehmann correlation functions, the response functions and the static
//! spin observables, `realtime` the propagation in time, `symmetry` the
//! conserved charges, the Kramers partners and the symmetries cutting a
//! sector into blocks, `atomic` the angular momentum algebra, crystal
//! fields, Coulomb tensors and atomic data, `models` the Hubbard,
//! Kanamori, spin, Kondo, spin-boson and impurity models,
//! `lindblad` the Lindblad master equation, `spectroscopy` the X-ray
//! spectra, `bath` the discretizations, the fits and the symmetries of a
//! star bath, `solver` the impurity solvers, `dmft` the mean-field loop.
//! The executable `rusted` takes the commands `dmft`, `impurity`,
//! `spin`, `quench` and `xas` from `src/cli`; `rusted dmft` picks its
//!   impurity solver by `--solver`.
//!

#![forbid(unsafe_code)]

/// Atomic shells: angular momentum algebra, spin-orbit coupling, crystal
/// fields, Slater Coulomb tensors and atomic data.
pub mod atomic;

/// Hilbert-space factors, the bit layout of a state and the
/// occupation-number sectors.
pub mod basis;

/// The star bath of an impurity: the discretization of a hybridization
/// function, its fits, its Nambu form and its symmetries.
pub mod bath;

/// The bases of the blocks a symmetry cuts a Fock sector into: a
/// projection, the orbits of the translations and the images of an
/// involution.
pub mod blocks;

/// The bytes the requests are billed for and the budgets they are
/// checked against.
pub mod budget;

/// Bosonic correlation functions, retarded responses, multi-time Green's
/// functions, three-point susceptibilities, two-particle functions, full
/// vertices, nonlinear responses and static spin correlations.
pub mod correlation;

/// Dense complex matrices, Hermitian eigensolvers and the non-negative
/// least squares.
pub mod dense;

/// Block diagonalization, partial eigenspectra, thermal states and
/// thermodynamic quantities.
pub mod diagonalization;

/// Dynamical mean-field theory: the self-consistency loop on the Bethe
/// lattice, normal and superconducting.
pub mod dmft;

/// The reduced density matrices of a set of modes and their entanglement
/// entropies.
pub mod entanglement;

/// The error type returned by every fallible entry point.
pub mod error;

/// Single-particle Green's functions in Lehmann representation: imaginary
/// time, equilibrium real time and spectral functions.
pub mod greens;

/// The uniform grids of the axes of the spectra and of the baths.
pub mod grid;

/// Krylov eigensolvers, resolvents and time propagators.
pub mod iterative;

/// The plan of a Krylov call that the Krylov spectra and the samplers
/// share: its blocks, budgets, jumps, parts, estimates and the types of
/// the call.
pub mod krylov;

/// The Lindblad master equation and its adaptive integration.
pub mod lindblad;

/// Line shapes of the spectra and the Faddeeva function behind the Voigt
/// profile.
pub mod lineshape;

/// Preset models: lattices, Hubbard, Kanamori, impurity, Heisenberg,
/// Kondo, spin-boson and Wannier90 models.
pub mod models;

/// Operator expressions: elementary operators, terms, their action on
/// Fock sectors and the operators of the structure factors.
pub mod ops;

/// Real-time evolution after a quench, under piecewise-constant and under
/// driven Hamiltonians.
pub mod realtime;

/// The deterministic pseudo-random generators: the xorshift start vectors
/// of the Krylov methods, the linear congruential generic vectors and the
/// seeds of the stochastic draws.
pub mod rng;

/// One of the slices a large calculation is cut into.
pub mod shard;

/// The impurity solvers: the full spectrum at a finite temperature, the
/// lowest eigenpairs by Lanczos, the zero temperature and the
/// superconducting impurity.
pub mod solver;

/// Sparse matrices in the compressed sparse row format.
pub mod sparse;

/// The Krylov spectra taken without sampling: the dynamical correlation
/// function at zero and at low temperature and the transport coefficients.
pub mod spectra;

/// X-ray absorption and RIXS: the sectors, the transition operators, the
/// spectra and the spectra of a transient state.
pub mod spectroscopy;

/// The eigenstate thermalization hypothesis: the statistics of the levels
/// and the diagonal ensemble.
pub mod statmech;

/// The estimates by sampling of the finite-temperature Lanczos method, of
/// the canonical thermal pure quantum state and of the Krylov dynamics,
/// cut into shards and merged again.
pub mod stochastic;

/// Symmetries of the Hamiltonian: involutions with their parity
/// projections, the translations, the automatic partition, the SU(2)
/// coupled basis, the point group, the Kramers partners of the eigenstates
/// and the supported combinations of the methods.
pub mod symmetry;

/// Complex vectors: inner products, norms, orthogonalization, projection
/// in blocks and the pseudo-random unit vectors.
pub mod vector;

#[cfg(test)]
mod testing;
