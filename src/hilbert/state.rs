//
// Project : RustED
// File    : src/hilbert/state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : packed states and the occupation of a storage slot
//

use crate::hilbert::Space;

/// A state of a `Space`: the occupations of all factors packed in bit
/// fields, fermions in the lowest bits, bosons above them and spins
/// last.
pub type State = u128;

/// Occupation of `slot` in `state`.
pub(crate) fn occupation(space: &Space, slot: usize, state: State) -> usize {
    let mask = (1u128 << space.width(slot)) - 1;
    ((state >> space.offset(slot)) & mask) as usize
}
