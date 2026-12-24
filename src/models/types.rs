//
// Project : RustED (风荷)
// File    : src/models/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the input types of the impurity models: the bath levels and the
//           truncated phonon
//

/// A bath level coupled to the impurity mode `imp_mode`: the energy
/// `eps n_b` and the hybridization `v (c^dag_imp c_b + h.c.)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BathCoupling {
    /// The impurity mode the level couples to.
    pub imp_mode: usize,

    /// Energy of the level.
    pub eps: f64,

    /// Hybridization strength.
    pub v: f64,
}

/// A coupling of a fermionic operator string to the phonon: the
/// term `lambda F (b + b^dag)`, where `F` is the product of the
/// operators `ops` in their list order.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononCoupling {
    /// The operator string `(mode, cre)` of `F`.
    pub ops: Vec<(usize, bool)>,

    /// Coupling strength.
    pub lambda: f64,
}

/// A truncated phonon of `nph` levels with the energy `omega b^dag b`
/// and the couplings of `couplings`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononSpec {
    /// Number of retained phonon levels (`nph = 1` removes the mode).
    pub nph: usize,

    /// Phonon frequency.
    pub omega: f64,

    /// The electron-phonon couplings.
    pub couplings: Vec<PhononCoupling>,
}
