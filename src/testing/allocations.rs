//
// Project : RustED (风荷)
// File    : src/testing/allocations.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thread-local allocation counters used by tests
//

use std::cell::Cell;

/// An allocation stage recorded by the assembly tests.
#[derive(Clone, Copy)]
pub(crate) enum Stage {
    /// The conversion of a transition table into a sparse matrix.
    Conversion,

    /// The compilation of the expression.
    Compilation,

    /// The buffers of the scan of a column.
    Workspace,

    /// The adjoint of the compiled terms.
    Adjoint,
}

/// The allocations started on this thread, one counter per stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Allocations {
    /// Conversions started.
    pub(crate) conversions: usize,

    /// Compilations started.
    pub(crate) compilations: usize,

    /// Column workspaces started.
    pub(crate) workspaces: usize,

    /// Adjoints started.
    pub(crate) adjoints: usize,
}

thread_local! {
    static ALLOCATED: Cell<Allocations> = const {
        Cell::new(Allocations {
            conversions: 0,
            compilations: 0,
            workspaces: 0,
            adjoints: 0,
        })
    };
}

/// Record the start of an allocation stage.
pub(crate) fn note(stage: Stage) {
    ALLOCATED.with(|allocated| {
        let mut count = allocated.get();
        match stage {
            Stage::Conversion => count.conversions += 1,
            Stage::Compilation => count.compilations += 1,
            Stage::Workspace => count.workspaces += 1,
            Stage::Adjoint => count.adjoints += 1,
        }
        allocated.set(count);
    });
}

/// The allocations started on this thread.
pub(crate) fn allocations() -> Allocations {
    ALLOCATED.get()
}

/// Reset the allocation counts on this thread.
pub(crate) fn forget_allocations() {
    ALLOCATED.set(Allocations::default());
}
