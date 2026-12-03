//
// Project : RustED (风荷)
// File    : src/models/model.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a preset model: its space, its modes and its Hamiltonian
//

use crate::basis::{FactorId, Space, Spin};
use crate::ops::Expr;

/// A preset cluster: `n_orbitals` orbitals per site, the spin-orbital
/// `(site, orbital, spin)` is the factor
/// `2 (site n_orbitals + orbital) + spin` (`spin` 0 up, 1 down).
#[derive(Clone)]
pub struct Model {
    /// The Hilbert space.
    pub space: Space,

    /// The Hamiltonian.
    pub hamiltonian: Expr,

    /// Orbitals per site.
    pub n_orbitals: usize,
}

impl Model {
    /// The mode of `site`, `orbital` and `spin`.
    pub fn mode_of(&self, site: usize, orbital: usize, spin: Spin) -> FactorId {
        let index = 2 * (site * self.n_orbitals + orbital) + usize::from(spin == Spin::Down);
        FactorId::new(index)
    }

    /// The mode of the first orbital of `site` with the spin `spin`.
    pub fn mode(&self, site: usize, spin: Spin) -> FactorId {
        self.mode_of(site, 0, spin)
    }
}
