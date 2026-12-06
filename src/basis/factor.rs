//
// Project : RustED (风荷)
// File    : src/basis/factor.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the elementary factors of a Hilbert space and their
// identifiers
//

use serde::{Deserialize, Serialize};

/// Spin projection of a fermionic mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Spin {
    /// Spin up.
    Up,

    /// Spin down.
    Down,
}

/// One elementary factor of a Hilbert space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Factor {
    /// A fermionic spin orbital with the occupations 0 and 1.
    Fermion {
        /// Site the mode lives on.
        site: usize,

        /// Orbital index of the mode.
        orbital: usize,

        /// Spin projection of the mode.
        spin: Spin,
    },

    /// A truncated bosonic mode with the occupations `0..=n_max`.
    Boson {
        /// Site the mode lives on.
        site: usize,

        /// Orbital index of the mode.
        orbital: usize,

        /// Maximal retained occupation number.
        n_max: usize,
    },

    /// A local spin-S degree of freedom with `s2 = 2S`.
    Spin {
        /// Site the spin lives on.
        site: usize,

        /// Twice the spin, `s2 = 2S`.
        s2: usize,
    },
}

/// The identifier of a factor: its position in the list handed to
/// `Space::new`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FactorId(usize);

impl FactorId {
    /// The identifier of the factor at `index`.
    ///
    /// `index` is the position in the list handed to `Space::new`.
    #[inline]
    pub const fn new(index: usize) -> FactorId {
        FactorId(index)
    }

    /// The position of the factor in the list handed to `Space::new`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0
    }
}
