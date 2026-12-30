//
// Project : RustED (风荷)
// File    : src/impurity/neighbour.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : neighbouring sectors reached by adding or removing a fermion
//

use crate::error::Error;
use crate::hilbert::{Charge, Factor, FactorId, Space, Spin};

/// The charges of the ensemble next to `ensemble` for a fermion of
/// `spin` added or removed: the particle numbers move, the other
/// charges stay. `None` without a state to remove to. Without a
/// particle number the ensemble is the whole space, and so are its
/// neighbours.
pub(super) fn neighbour(ensemble: &[Charge], spin: Spin, add: bool) -> Option<Vec<Charge>> {
    let counted = ensemble.iter().any(|charge| {
        matches!(
            charge,
            Charge::NFermion(_) | Charge::NUp(_) | Charge::NDown(_)
        )
    });
    if !counted {
        return Some(Vec::new());
    }
    let shift = |n: usize| -> Option<usize> {
        if add {
            n.checked_add(1)
        } else {
            n.checked_sub(1)
        }
    };
    let up = spin == Spin::Up;
    let mut out = Vec::with_capacity(ensemble.len());
    for charge in ensemble {
        out.push(match charge {
            Charge::NFermion(n) => Charge::NFermion(shift(*n)?),
            Charge::NUp(n) if up => Charge::NUp(shift(*n)?),
            Charge::NDown(n) if !up => Charge::NDown(shift(*n)?),
            Charge::Sz2(s) => Charge::Sz2(s + if up == add { 1 } else { -1 }),
            other => other.clone(),
        });
    }
    Some(out)
}

/// The spin projection of the fermionic `mode`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a mode that is not a fermion.
pub(super) fn mode_spin(space: &Space, mode: FactorId) -> Result<Spin, Error> {
    match *space.factor(mode) {
        Factor::Fermion { spin, .. } => Ok(spin),
        _ => Err(Error::InvalidInput(
            "GroundStateSolver: the impurity modes must be fermions".to_owned(),
        )),
    }
}
