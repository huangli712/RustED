//
// Project : RustED (风荷)
// File    : src/operators/cache.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : transition tables and cached transitions of an operator block
//

use fir::complex::Complex;

use crate::hilbert::{Sector, Space, State};

/// One non-zero entry `value` of an operator block at `(row, col)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    /// Row: the position in the target sector.
    pub row: usize,

    /// Column: the position in the source sector.
    pub col: usize,

    /// Matrix element.
    pub value: Complex,
}

/// The non-zero entries of an operator block between two sectors,
/// sorted by `(col, row)` with equal positions merged.
#[derive(Clone, Debug, PartialEq)]
pub struct TransitionTable {
    /// The merged entries.
    pub(crate) entries: Vec<Entry>,
}

/// A transition table precomputed for one block of an expression.
#[derive(Clone)]
pub(crate) struct CachedTransitions {
    /// The space the table was built for.
    space: Space,

    /// States of the source sector.
    from: Vec<State>,

    /// States of the target sector.
    to: Vec<State>,

    /// Time the table is valid at, `None` for every time.
    t: Option<f64>,

    /// The table.
    table: TransitionTable,
}

impl CachedTransitions {
    /// The table of the block `from -> to` of `space`, valid at time
    /// `t` or at every time when `t` is `None`.
    pub(crate) fn new(
        space: Space,
        from: Vec<State>,
        to: Vec<State>,
        t: Option<f64>,
        table: TransitionTable,
    ) -> CachedTransitions {
        CachedTransitions {
            space,
            from,
            to,
            t,
            table,
        }
    }

    /// Whether the table is the one of the block `from -> to` of
    /// `space` at time `t`.
    pub(crate) fn matches(&self, space: &Space, from: &Sector, to: &Sector, t: f64) -> bool {
        self.space == *space
            && self.from == from.states()
            && self.to == to.states()
            && self.t.is_none_or(|t0| t0 == t)
    }

    /// The table.
    pub(crate) fn table(&self) -> &TransitionTable {
        &self.table
    }
}
