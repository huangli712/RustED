//
// Project : RustED (风荷)
// File    : src/impurity/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the interface of the impurity solvers: the input, the output,
//           the mode, the trait and the Lanczos settings and report
//

use fir::linalg::DenseMat;

use crate::bath::{Bath, MatrixBath};
use crate::error::Error;
use crate::greens::SingleParticleGreen;
use crate::hilbert::{Charge, FactorId, Space};
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;
use crate::thermal::ThermalState;

/// The mode of an impurity solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SolverMode {
    /// The finite-temperature full spectrum of the Hamiltonian of the
    /// impurity and of its bath.
    FullSpectrum,

    /// The zero temperature of the ensemble of the input, by Lanczos
    /// continued fractions from its ground state.
    GroundState,

    /// The finite temperature on the lowest eigenpairs of the blocks,
    /// found by Lanczos, the resolvents by the Arnoldi factorizations of
    /// the shifted Krylov spaces: `LanczosSolver`.
    Lanczos,
}

/// How the bath of the impurity modes is discretized.
#[derive(Clone, Debug)]
pub enum BathMethod<'a> {
    /// The positive measure on the grid of the input closest to the
    /// hybridization data.
    Grid,

    /// The star bath of every impurity mode, given directly: the
    /// `(energy, weight)` of its levels, one list per mode in the order
    /// of `modes`, an empty list for a mode without bath. The values of
    /// the hybridization data of the input are not read, their number
    /// of Matsubara indices sets the points of the output; the Weiss
    /// field in the self-energy is the one of this bath.
    Star(&'a [Vec<(f64, f64)>]),

    /// The star bath of a hybridization with off-diagonal elements,
    /// given directly: the `(energy, weight)` of its levels, the weights
    /// Hermitian positive semidefinite matrices over the modes. The
    /// values of the hybridization data are not read either; the
    /// imaginary-time data must be empty.
    MatrixStar(&'a [(f64, DenseMat)]),
}

/// An impurity solver.
pub trait ImpuritySolver {
    /// The solution of the impurity `input`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an input the solver cannot
    /// use, and the errors of the bath discretization and of the
    /// diagonalization.
    fn solve(&self, input: &ImpurityInput) -> Result<ImpurityOutput, Error>;
}

/// The impurity problem: the hybridization function of the impurity
/// `modes`, the interaction and the thermodynamics.
#[derive(Clone)]
pub struct ImpurityInput<'a> {
    /// The space of the impurity: the factors of the `modes` and of the
    /// interaction.
    pub space: &'a Space,

    /// The impurity modes, the spin orbitals `a` of `Delta_ab` and of
    /// `G_ab`.
    pub modes: &'a [FactorId],

    /// `Delta_ab(i omega_n)`, one matrix per Matsubara index `n`, from
    /// `omega_0 = pi / beta` up. With `BathMethod::Star` only their
    /// number sets the Matsubara points of the output, the values are
    /// not read.
    pub delta_iw: &'a [DenseMat],

    /// `Delta_ab(tau_j)` on the imaginary-time points `taus`: when not
    /// empty, the bath is discretized from the imaginary time instead
    /// of the Matsubara axis. The kernel resolves bath levels within a
    /// few `1 / beta` of the chemical potential only; take the Matsubara
    /// axis for the others.
    pub delta_tau: &'a [DenseMat],

    /// The imaginary-time points of `delta_tau`, strictly inside
    /// `(0, beta)`.
    pub taus: &'a [f64],

    /// The energy grid of the bath discretization of `BathMethod::Grid`.
    pub grid: &'a [f64],

    /// The inverse temperature.
    pub beta: f64,

    /// The chemical potential: `G_0^{-1} = i omega + mu - Delta`.
    pub mu: f64,

    /// The impurity Hamiltonian without the term `- mu N` and without
    /// the bath. Its one-body part ends up in the self-energy.
    pub h_int: Expr,

    /// The mode of the solver.
    pub mode: SolverMode,

    /// The charges of the ensemble whose ground state `SolverMode::GroundState`
    /// takes: empty is the whole space. The other modes ignore it.
    pub ensemble: &'a [Charge],

    /// How the bath of the impurity modes is discretized.
    pub bath: BathMethod<'a>,

    /// The real frequencies `omega` of the retarded Green's function of
    /// the output: empty for none.
    pub omega: &'a [f64],

    /// The broadening `eta` of the retarded Green's function, finite and
    /// positive when `omega` is not empty.
    pub eta: f64,
}

/// The solution of an impurity problem on the Matsubara axis.
#[derive(Clone, Debug)]
pub struct ImpurityOutput {
    /// `G_ab(i omega_n)`, one matrix per Matsubara index of the input.
    pub g_iw: Vec<DenseMat>,

    /// The self-energy `Sigma_ab(i omega_n) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = i omega_n + mu - Delta`.
    pub sigma_iw: Vec<DenseMat>,

    /// The occupations `<n_a>` of the impurity modes.
    pub occupations: Vec<f64>,

    /// The chain bath of every impurity mode, `None` where its
    /// hybridization vanishes; empty for a hybridization with
    /// off-diagonal elements, whose bath is `matrix_bath`.
    pub baths: Vec<Option<Bath>>,

    /// The star bath of a hybridization with off-diagonal elements,
    /// `None` for one diagonal in the modes.
    pub matrix_bath: Option<MatrixBath>,

    /// The retarded Green's function `G^R_ab(omega + i eta)`, one matrix
    /// per frequency of the input, empty without any.
    pub g_omega: Vec<DenseMat>,

    /// The spectral function `A_ab(omega) = -Im G^R_ab(omega + i eta) / pi`.
    pub a_omega: Vec<DenseMat>,

    /// The retarded self-energy
    /// `Sigma^R_ab(omega + i eta) = G_0^{-1} - G^{-1}` with
    /// `G_0^{-1} = omega + i eta + mu - Delta`, the hybridization function
    /// of the bath the impurity saw.
    pub sigma_omega: Vec<DenseMat>,

    /// The Lehmann representation of `G_ab` of every pair of impurity
    /// modes, without pruning: `tau` on any grid, and through
    /// `term_list` with the pairs of `modes` as the channels, `imfreq`,
    /// `retarded` and the spectral function on any points. `None` outside
    /// `SolverMode::FullSpectrum`.
    pub lehmann: Option<SingleParticleGreen>,

    /// The thermal state of the impurity and of its bath: the
    /// thermodynamics, the occupations, `d`, `expectation` of any operator
    /// and the origin of the correlators of `correlation`. `None` outside
    /// `SolverMode::FullSpectrum`.
    pub thermal: Option<ThermalState>,
}

/// The impurity solver on the lowest eigenpairs of the blocks, for an
/// impurity whose full spectrum is out of reach. The thermally relevant
/// eigenpairs of every conserved block come from a Lanczos enumeration by
/// the rule of the weight, `cutoff` and `max_states`: the blocks in the
/// order of their lowest state, in a block the states in ascending order
/// up to the first one the `cutoff` leaves out. The Matsubara and the
/// retarded Green's functions are the sums of the resolvents
/// `q(z) = <u | (z - H)^-1 | u'>` of the Hamiltonian between the starts
/// `c^dag |n>` and `c |n>` of the kept states `|n>`, on the blocks the
/// starts land in. A start gives one Arnoldi factorization, whose
/// shifted Krylov spaces solve every frequency at once, and every
/// resolvent is certified by its true residual (`arnoldi_resolvent`):
/// the solve fails when one is not. The bath of the impurity modes, the
/// Weiss field and the self-energy are those of `FullSpectrumSolver`.
///
/// The kept states are normalized by their own partition function and
/// the weight of the states left out is not corrected:
/// `LanczosReport::omitted` is a conditional estimate of it, not a
/// certificate. A start is dropped when its vector vanishes; the
/// `krylov` at least the dimension of a target block makes its
/// resolvents exact, and brings back none of the states left out.
#[derive(Clone, Debug)]
pub struct LanczosSolver {
    /// The rule of the kept states: a state of shifted weight at most
    /// `cutoff Z_0` is left out, `Z_0` the sum over the blocks of the
    /// shifted weights of their lowest states. A state of normalized
    /// weight above `cutoff / (1 - N cutoff)` is kept, `N` the number
    /// of the blocks: the rule of the normalized weight itself while
    /// `cutoff` is far below `1 / N`. Finite, in `[0, 1)`, `1e-9` by
    /// default.
    pub cutoff: f64,

    /// The largest number of kept states over all the blocks. The blocks
    /// are taken in the order of their lowest state, the one of the
    /// ground state first, so the limit leaves out the blocks of the
    /// least weight: the report tells by `capped` that the limit ended
    /// the enumeration. A positive number, `20` by default. A small
    /// limit keeps the ground state and the states about it only, and
    /// may leave whole sectors out. Raise it until `capped` is false.
    pub max_states: usize,

    /// The largest number of Krylov vectors of the Arnoldi factorization
    /// of a start, its basis at most. A positive number, `200` by
    /// default. The basis a resolvent needs grows with the width of the
    /// spectrum and shrinks with the distance of the lowest Matsubara
    /// point from the real axis, for the `tolerance` of `1e-10` at
    /// `beta = 20`: on the blocks of 1,225 states of six bath levels
    /// per spin the worst residual of a start is `8.6e-7` on 200
    /// vectors and `1.9e-11` on 400; on the blocks of 15,876 states of
    /// eight bath levels per spin it is `4.2e-8` on 200 vectors and
    /// `6.1e-10` on 400, and the start is certified on 512. The default
    /// then ends in `Error::NotConverged`, and `krylov` is to be raised.
    pub krylov: usize,

    /// The true residual a resolvent is certified to, relative to the
    /// norm of its start. Finite and positive, `1e-10` by default.
    pub tolerance: f64,

    /// The bytes the Arnoldi bases, the projected matrices and the
    /// solutions may take. `VECTOR_BUDGET` by default.
    pub budget: usize,

    /// The options of the Lanczos searches for the lowest eigenpairs.
    pub lanczos: EigensolverOpts,
}

/// What the solve of `LanczosSolver` kept, and what certifies it.
#[derive(Clone, Copy, Debug)]
pub struct LanczosReport {
    /// The number of the kept eigenpairs, over all the blocks.
    pub kept: usize,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the shifted partition function `Z_K` of the kept
    /// ones: the whole weight of a block left out, and `(D_p - k_p)`
    /// times the weight of the state that ended an entered block, which
    /// counts every state left in it at that weight. A conditional
    /// estimate, not a certificate: it is about `cutoff` times the
    /// dimension of a block that ends by the rule, and the Green's
    /// functions are normalized by `Z_K` alone.
    pub omitted: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,

    /// The largest true residual of a resolvent over the norm of its
    /// start, over every start and every frequency. At most the
    /// `tolerance`: the solve fails otherwise.
    pub max_residual: f64,

    /// The largest deviation, over the frequencies and the pairs of
    /// modes, of `G_ab(z)` from `conj(G_ba(conj z))` and of `F_ab(z)`
    /// from `-F_ba(-z)`. The two sides come from the resolvents of two
    /// different starts, so the figure is a consistency check of the
    /// solves at the level of their residuals; the solve does not fail
    /// on it.
    pub asymmetry: f64,

    /// The products `H x`: the Arnoldi recursions and the certificates,
    /// every start and every round of the bases.
    pub products: usize,
}
