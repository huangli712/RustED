//
// Project : RustED (风荷)
// File    : src/assembly/merge.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : stable merging of transition entries and out-of-sector contributions
//

use fir::complex::Complex;

use crate::hilbert::State;
use crate::operators::{Entry, TransitionTable};

use crate::assembly::compensated::compensated_sum;

/// An application of a term landing outside the sector: its column, the
/// target state and its value.
pub(super) type Outside = (usize, State, Complex);

/// Sort the entries by `(col, row)` and merge equal positions.
pub(super) fn merge(mut entries: Vec<Entry>) -> TransitionTable {
    let mut merged = Vec::new();
    merge_entries(&mut entries, &mut merged);
    TransitionTable::from_entries(merged)
}

pub(super) fn merge_entries(entries: &mut [Entry], merged: &mut Vec<Entry>) {
    merge_by(
        entries,
        merged,
        |e| ((e.col, e.row), e.value),
        |(col, row), value| Entry { col, row, value },
    );
}

pub(super) fn merge_outside(entries: &mut [Outside], merged: &mut Vec<Outside>) {
    merge_by(
        entries,
        merged,
        |&(col, state, value)| ((col, state), value),
        |(col, state), value| (col, state, value),
    );
}

/// Preserve term order for each destination. Changing the sector must
/// never change whether the very same entry survives cancellation.
fn merge_by<T, K: Ord>(
    entries: &mut [T],
    merged: &mut Vec<T>,
    unpack: impl Fn(&T) -> (K, Complex),
    pack: impl Fn(K, Complex) -> T,
) {
    entries.sort_by_key(|e| unpack(e).0);
    merged.clear();
    // Reserve only after the stable sort releases its temporary buffer.
    merged.reserve_exact(entries.len());
    for group in entries.chunk_by(|a, b| unpack(a).0 == unpack(b).0) {
        let (key, first) = unpack(&group[0]);
        let value = if group.len() == 1 {
            first
        } else {
            compensated_sum(group.iter().map(|e| unpack(e).1))
        };
        if value != Complex::ZERO {
            merged.push(pack(key, value));
        }
    }
}
