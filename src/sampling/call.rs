//
// Project : RustED (风荷)
// File    : src/sampling/call.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the plan of a call: the terminator and the options of the
//           entries over enumerated states, the inputs of the call and
//           what the engine reads of the options
//

use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::sampling::types::Limits;

use crate::budget::VECTOR_BUDGET;

/// The terminator of the continued fraction of a diagonal spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicsTerminator {
    /// Open: the fraction ends where the tridiagonalization ended, and
    /// the spectrum is that of the Jacobi matrix of the Krylov space.
    #[default]
    Open,

    /// The square root: beyond its last level the fraction is closed as
    /// a semi-infinite chain of the mean diagonal element and the mean
    /// coupling of the last quarter of the Jacobi matrix, not at all
    /// when every coupling there is zero.
    SquareRoot,
}

/// The options of `dynamics_zero`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsZeroOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The options of the Lanczos search of the ground level.
    pub lanczos: EigensolverOpts,
}

impl Default for DynamicsZeroOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// no terminator, the budget of the vectors and the default options
    /// of the Lanczos search.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            terminator: DynamicsTerminator::Open,
            budget: VECTOR_BUDGET,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// The options of `dynamics_low`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsLowOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// The options of the Lanczos searches of the ground level and of the
    /// low states.
    pub lanczos: EigensolverOpts,
}

impl Default for DynamicsLowOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// no terminator, the budget of the vectors, the cutoff `1e-9`,
    /// twenty low states and the default options of the Lanczos searches.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            terminator: DynamicsTerminator::Open,
            budget: VECTOR_BUDGET,
            cutoff: 1e-9,
            max_states: 20,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// The inputs of a call.
#[derive(Clone, Copy)]
pub(crate) struct Call<'a> {
    /// The public function, first in the messages of refusals.
    pub(crate) caller: &'a str,

    /// The Hamiltonian.
    pub(crate) h: &'a Expr,

    /// The space.
    pub(crate) space: &'a Space,

    /// The inverse temperatures, none for `dynamics_zero`.
    pub(crate) betas: &'a [f64],

    /// The frequencies.
    pub(crate) omega: &'a [f64],

    /// What the engine reads of the options.
    pub(crate) opts: &'a Engine,

    /// The limits of the whole call.
    pub(crate) limits: Limits,
}

/// What the admissions, the spectra and the samples of a call read of
/// the options: an entry puts it together from its own options.
#[derive(Clone, Copy)]
pub(crate) struct Engine {
    /// Largest Krylov dimension per vector, the dimension of the block at
    /// most.
    pub(crate) krylov: usize,

    /// The line shape every line of the engine is broadened with.
    pub(crate) broadening: Broadening,

    /// The terminator of the continued fraction of a diagonal spectrum.
    pub(crate) terminator: DynamicsTerminator,

    /// Start vectors per block, none for a call over enumerated states.
    pub(crate) samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub(crate) seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time.
    pub(crate) budget: usize,
}

impl Engine {
    /// The engine of a call over enumerated states, its lines broadened
    /// with the `broadening` and a diagonal spectrum closed by the
    /// `terminator`: the calls of `dynamics_zero` and `dynamics_low`.
    pub(crate) fn enumerated(
        krylov: usize,
        broadening: Broadening,
        terminator: DynamicsTerminator,
        budget: usize,
    ) -> Self {
        Self {
            krylov,
            broadening,
            terminator,
            samples: 0,
            seed: 0,
            budget,
        }
    }

    /// The same with `samples` random start vectors of the seed `seed` in
    /// a block: the call of `dynamics_thermal`.
    pub(crate) fn sampled(self, samples: usize, seed: u64) -> Self {
        Self {
            samples,
            seed,
            ..self
        }
    }

    /// The engine of a call that broadens no line of the engine and draws
    /// no start vector, the call of `conductivity`: nothing reads the four
    /// options left out.
    pub(crate) fn plain(krylov: usize, budget: usize) -> Self {
        Self::enumerated(
            krylov,
            Broadening::Lorentzian(0.0),
            DynamicsTerminator::Open,
            budget,
        )
    }
}
