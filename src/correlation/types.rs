//
// Project : RustED (风荷)
// File    : src/correlation/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options and the result types of the correlation functions
//

use crate::correlation::pair::TwoParticleModes;
use crate::hilbert::FactorId;

use crate::budget::DENSE_BUDGET;

/// The settings of the two-particle Green's functions.
#[derive(Clone, Debug)]
pub struct TwoParticleOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for TwoParticleOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> TwoParticleOpts {
        TwoParticleOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of a three-point susceptibility.
#[derive(Clone, Debug)]
pub struct ThreePointOpts {
    /// The modes of `c^dag_1`, `c_2`, `c^dag_3` and `c_4`, in the order
    /// of the definition of `ThreePoint`.
    pub modes: (FactorId, FactorId, FactorId, FactorId),

    /// Maximal memory of the chains of one region, in bytes.
    pub budget: usize,
}

impl ThreePointOpts {
    /// The settings of the susceptibility of the `modes`, with the
    /// default budget `DENSE_BUDGET`.
    pub fn new(modes: (FactorId, FactorId, FactorId, FactorId)) -> ThreePointOpts {
        ThreePointOpts {
            modes,
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of full vertices.
#[derive(Clone, Debug)]
pub struct VertexOpts {
    /// The channels `(i, j, k, l)`.
    pub channels: Vec<TwoParticleModes>,

    /// Maximal memory of the candidate chains of one channel, in bytes.
    pub budget: usize,
}

impl Default for VertexOpts {
    /// No channel and the default budget `DENSE_BUDGET`.
    fn default() -> VertexOpts {
        VertexOpts {
            channels: Vec::new(),
            budget: DENSE_BUDGET,
        }
    }
}

/// The settings of the Green's functions of several imaginary times.
#[derive(Clone, Debug)]
pub struct MultiTimeOpts {
    /// Maximal memory of the chains of one ordering, in bytes.
    pub budget: usize,
}

impl Default for MultiTimeOpts {
    /// The default budget `DENSE_BUDGET`.
    fn default() -> MultiTimeOpts {
        MultiTimeOpts {
            budget: DENSE_BUDGET,
        }
    }
}
