//
// Project : RustED (风荷)
// File    : src/impurity/starts.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : impurity creation and annihilation operators as Krylov starts
//

use fir::complex::Complex;

use crate::hilbert::{FactorId, Sector, Space};
use crate::operators::Elem;

use crate::assembly::apply_elem;

/// `c^dag_a |0>` or `c_a |0>`: the image of the ground `state` on the
/// sector `from` under the impurity `mode`, on the sector `to`.
pub(super) fn operator_start(
    space: &Space,
    mode: FactorId,
    add: bool,
    from: &Sector,
    to: &Sector,
    state: &[Complex],
) -> Vec<Complex> {
    let elem = if add {
        Elem::Create(mode)
    } else {
        Elem::Annihilate(mode)
    };
    let mut out = vec![Complex::ZERO; to.len()];
    for (col, &source) in from.states().iter().enumerate() {
        if state[col] == Complex::ZERO {
            continue;
        }
        let image = apply_elem(space, source, elem)
            .and_then(|(target, amplitude)| to.position(target).map(|row| (row, amplitude)));
        if let Some((row, amplitude)) = image {
            out[row] += state[col] * amplitude;
        }
    }
    out
}
