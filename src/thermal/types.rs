//
// Project : RustED (风荷)
// File    : src/thermal/types.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the record one start vector adds to the estimates of the
//           low-temperature methods, and its size
//

use std::mem::size_of;

/// What one start vector adds to the sums of a thermal estimate, per
/// inverse temperature, on the scale of its `shift`: the rows of
/// `observables + 4` numbers. The partition function
/// `<r| e^{-beta (H - shift)} |r>`, the first two moments of the energy,
/// `<psi|O|psi>` per observable for
/// `|psi> = e^{-beta (H - shift) / 2} |r>`, and a zero in the place of
/// the share of the low states of `ltlm`. The moments are taken in the
/// form of the method: `<psi|H|psi>` and `<psi|H^2|psi>` by `ltlm`, the
/// spectral measure of the Krylov space by `canonical_tpq`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Draw {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(crate) shift: f64,

    /// One row per inverse temperature.
    pub(crate) rows: Vec<Vec<f64>>,
}

/// The bytes one start vector adds to the records kept for the
/// reduction: its record and, per inverse temperature, the slot of a row
/// and the row of `4 + observables` numbers.
pub(crate) fn per_draw(betas: usize, observables: usize) -> Option<usize> {
    observables
        .checked_add(4)?
        .checked_mul(8)?
        .checked_add(size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Draw>())
}
