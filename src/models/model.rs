//
// Project : RustED (风荷)
// File    : src/models/model.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : a preset model: its space, its modes and its Hamiltonian
//

use crate::hilbert::{Factor, FactorId, Space, Spin};
use crate::operators::Expr;

/// A preset model: `n_orbitals` orbitals per site. In a cluster the
/// spin-orbital `(site, orbital, spin)` is the factor
/// `2 (site n_orbitals + orbital) + spin` (`spin` 0 up, 1 down); an
/// impurity model lists the up orbitals before the down ones.
/// `Model::mode_of` finds the mode in either layout.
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
    /// The mode of `site`, `orbital` and `spin`: the factor carrying
    /// these labels, the numbering of a cluster when the space holds no
    /// such mode.
    pub fn mode_of(&self, site: usize, orbital: usize, spin: Spin) -> FactorId {
        (0..self.space.n_factors())
            .map(FactorId::new)
            .find(|&id| {
                matches!(
                    self.space.factor(id),
                    Factor::Fermion {
                        site: s,
                        orbital: o,
                        spin: sp,
                    } if *s == site && *o == orbital && *sp == spin
                )
            })
            // the numbering of the cluster, formed for a mode the space
            // does not hold
            .unwrap_or_else(|| {
                let cluster =
                    2 * (site * self.n_orbitals + orbital) + usize::from(spin == Spin::Down);
                FactorId::new(cluster)
            })
    }

    /// The mode of the first orbital of `site` with the spin `spin`.
    pub fn mode(&self, site: usize, spin: Spin) -> FactorId {
        self.mode_of(site, 0, spin)
    }
}
