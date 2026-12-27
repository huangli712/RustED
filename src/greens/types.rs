//
// Project : RustED (风荷)
// File    : src/greens/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options and the channel types of the Green's functions
//

use fir::linalg::DenseMat;

use crate::hilbert::FactorId;
use crate::krylov::EigensolverOpts;

use crate::budget::{DENSE_BUDGET, VECTOR_BUDGET};

/// The options of the single-particle Lehmann representation over the
/// low states.
#[derive(Clone, Debug)]
pub struct LehmannLowOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// Largest Krylov dimension of the image of a kept state beside the
    /// kept states of the block it lands in, the dimension of that
    /// block at most.
    pub krylov: usize,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`; the
    /// kernels of the channels count against it too.
    pub budget: usize,

    /// The options of the Lanczos searches of the low states.
    pub lanczos: EigensolverOpts,
}

impl Default for LehmannLowOpts {
    /// No channel, the cutoff `1e-9`, twenty low states, three hundred
    /// Krylov vectors, the budget of the vectors and the default options
    /// of the Lanczos searches.
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            cutoff: 1e-9,
            max_states: 20,
            krylov: 300,
            budget: VECTOR_BUDGET,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// A branch of the contour.
///
/// The contour starts at the time `0`, runs along the forward branch,
/// returns along the backward branch to the time `0`, and turns down
/// the imaginary branch from `-i 0` to `-i beta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContourBranch {
    /// The forward branch, `z = t`: of two points on it the one of the
    /// larger `t` lies later.
    Forward,

    /// The backward branch, `z = t`: of two points on it the one of the
    /// smaller `t` lies later.
    Backward,

    /// The imaginary branch, `z = -i tau` with `tau` in `[0, beta]`: of
    /// two points on it the one of the larger `tau` lies later.
    Imaginary,
}

/// The Lehmann terms of one pair of connected blocks with its
/// energies and its kernels, `None` for a channel without one.
#[derive(Clone, Debug)]
pub(super) struct Pair {
    /// Shifted energies `E_m - E_min` of the target eigenstates (rows).
    pub(super) rows: Vec<f64>,

    /// Shifted energies `E_n - E_min` of the source eigenstates (columns).
    pub(super) cols: Vec<f64>,

    /// Per target eigenstate, whether its thermal weight is masked: it
    /// is then no origin of a trace and has the weight zero.
    pub(super) row_masked: Vec<bool>,

    /// Per source eigenstate, whether its thermal weight is masked.
    pub(super) col_masked: Vec<bool>,

    /// Per channel, the kernel `<m|F_a|n><n|F_b|m>` of the Lehmann sum:
    /// `None` for a channel the pair does not both link or whose kernel
    /// vanishes on it, no element being kept for it.
    pub(super) kernels: Vec<Option<DenseMat>>,
}

/// Options of the single-particle Lehmann representation.
#[derive(Clone, Debug)]
pub struct LehmannOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// Maximal memory of the kernels of the channels and of the links
    /// of one block they are built from, in bytes. A kernel holds the
    /// exact poles of a channel, one complex number per pair of
    /// eigenstates of two connected blocks.
    pub budget: usize,

    /// Pole tolerance of the pruned representation.
    pub pole_tol: f64,

    /// Coefficient tolerance of the pruned representation.
    pub coeff_tol: f64,

    /// Thermal cutoff of the pruned representation.
    pub thermal_cutoff: f64,
}

impl Default for LehmannOpts {
    /// No channel, the default budget `DENSE_BUDGET` and no
    /// approximation.
    fn default() -> LehmannOpts {
        LehmannOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
            pole_tol: 0.0,
            coeff_tol: 0.0,
            thermal_cutoff: 0.0,
        }
    }
}
