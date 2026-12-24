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
//!   absorption, the scattering and the photoemission out of a thermal
//!   or a transient state (`xas`, `xas_transient`, `rixs`,
//!   `rixs_transient`, `xps`, `xps_transient`) and the phonon
//!   satellites (`xas_vibronic`)
//! * act on a state vector by the exponential of a Hamiltonian with a
//!   certificate (`exp_iht`), evolve a state vector in real time with its
//!   single-time expectation values and its entanglement (`evolve_state`,
//!   `evolve_quench`) and with its two-time correlators and the Green's
//!   functions of modes (`evolve_two_time`, `evolve_greens`), take the
//!   Green's functions on a contour (`contour_green`), the response
//!   functions of the second and the third order (`nonlinear_response`)
//!   and the harmonics of a current under a Peierls pulse (`hhg`)
//! * solve an impurity problem at a finite temperature on its lowest
//!   eigenpairs by Lanczos, the resolvents by the Arnoldi factorization
//!   (`LanczosSolver`)
//!
//! The modules are public and the crate root re-exports nothing: an
//! item is reached through its module, as `rusted::ops::Expr` and
//! `rusted::dense::eigh`. They stand in layers: a module uses the
//! modules before it in its own layer and those of the layers below.
//!
//! * The base: `error`, `parallel`, `budget`, `grid`, `vector`,
//!   `matsubara`, `dense` and `sparse`.
//! * The domain: `basis` builds the Fock sectors, `atomic` the angular
//!   momentum algebra, crystal fields, Coulomb tensors and atomic data,
//!   `bath` the discretizations of a star bath, `lineshape` the
//!   Gaussian, Lorentzian and Voigt line shapes, `blocks` the
//!   symmetry-adapted block bases, `ops` the operator expressions and
//!   spin operators, `models` the Hubbard, Kanamori, Holstein, spin,
//!   Kondo, spin-boson and impurity models, `symmetry` the conserved
//!   charges and the symmetries cutting a sector into blocks.
//! * The algorithms: `krylov` the Krylov eigensolvers, resolvents and
//!   time propagators, `diagonalization` the block diagonalization, the
//!   partial eigenspectra and the Kramers partners, `sampling` the plan
//!   of a Krylov call that the Krylov spectra and the samplers share,
//!   `realtime` the evolution of the operators in time.
//! * The properties: `thermal` the thermal state and its estimates by
//!   sampling, `entanglement` the reduced density matrices and the
//!   entropies, `greens` the single-particle Green's functions,
//!   `correlation` the correlation functions, the response functions,
//!   the static spin observables and the dynamics of a quench in real
//!   time, `transport` the optical conductivity and the Drude weight,
//!   `xray` the X-ray spectra.
//! * The self-consistent loop: `impurity` the impurity solvers and
//!   `dmft` the mean-field loop.
//!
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
/// function.
pub mod bath;

/// The bases of the blocks a symmetry cuts a Fock sector into: a
/// projection, the orbits of the translations and the images of an
/// involution.
pub mod blocks;

/// The bytes the requests are billed for and the budgets they are
/// checked against.
pub mod budget;

/// Bosonic and dynamical correlation functions, retarded responses,
/// multi-time Green's functions, three-point susceptibilities,
/// two-particle functions, full vertices, nonlinear responses, static
/// spin correlations, and the dynamics of a quench in real time.
pub mod correlation;

/// Dense complex matrices, Hermitian eigensolvers and the non-negative
/// least squares.
pub mod dense;

/// Block diagonalization, the Kramers partners of the eigenstates and
/// the partial eigenspectra at zero and at finite temperature.
pub mod diagonalization;

/// Dynamical mean-field theory: the self-consistency loop on the Bethe
/// lattice.
pub mod dmft;

/// The reduced density matrices of a set of modes and their entanglement
/// entropies.
pub mod entanglement;

/// The error type returned by every fallible entry point.
pub mod error;

/// Single-particle Green's functions: the Lehmann representation in
/// imaginary time, in equilibrium real time and the spectral functions,
/// and on the real time axis the two-time, the Floquet and the Wigner
/// Green's functions.
pub mod greens;

/// The uniform grids of the axes of the spectra and of the baths.
pub mod grid;

/// The impurity solvers: the full spectrum at a finite temperature, the
/// lowest eigenpairs by Lanczos and the zero temperature, and the
/// construction of the impurity with its bath.
pub mod impurity;

/// Krylov eigensolvers, resolvents and time propagators.
pub mod krylov;

/// Line shapes of the spectra and the Faddeeva function behind the Voigt
/// profile.
pub mod lineshape;

/// The fermionic Matsubara frequencies.
pub mod matsubara;

/// Preset models: lattices, Hubbard, Kanamori, impurity, Heisenberg,
/// Holstein, Kondo and spin-boson models.
pub mod models;

/// Operator expressions: elementary operators, terms, their action on
/// Fock sectors and the operators of the structure factors.
pub mod ops;

/// The parallel loops over the indices, the chunks and the items on the
/// threads of the machine.
pub mod parallel;

/// Real-time evolution under piecewise-constant and under driven
/// Hamiltonians: the propagators of a step, the evolution of the
/// operators and the Floquet spectrum.
pub mod realtime;

/// The Krylov spectra taken from start vectors: the plan of a call that
/// the spectra and the samplers share, its blocks, budgets, jumps, parts,
/// estimates and the types of the call.
pub mod sampling;

/// The impurity solvers: the full spectrum at a finite temperature, the
/// lowest eigenpairs by Lanczos and the zero temperature, and the
/// Sparse matrices in the compressed sparse row format.
pub mod sparse;

/// X-ray absorption, RIXS and XPS: the sectors, the transition operators,
/// the spectra and the spectra of a transient state.
pub mod xray;

/// Symmetries of the Hamiltonian: involutions with their parity
/// projections, the translations, the automatic partition, the SU(2)
/// coupled basis, the point group and the supported combinations of the methods.
pub mod symmetry;

/// The thermal state of a diagonalized Hamiltonian: its weights, its
/// expectation values and its thermodynamic quantities. Their estimates
/// by sampling, through the finite-temperature Lanczos method and the
/// canonical thermal pure quantum state: the errors are the sampling
/// error alone; the Krylov truncation, the free path without a stored
/// basis, the ratio bias `O(1 / R)`, the typicality of a thermal pure
/// quantum state and the omitted weight of an enumeration are biases
/// beside them, told by the documentation of each entry.
pub mod thermal;

/// The optical conductivity, the Drude weight and the operators of the
/// dynamical structure factor.
pub mod transport;

/// Complex vectors: inner products, norms, orthogonalization, projection
/// in blocks and the pseudo-random unit vectors.
pub mod vector;

#[cfg(test)]
mod testing;
