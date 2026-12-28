//
// Project : RustED (风荷)
// File    : src/krylov/verification.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : pass statistics and verification of restarted eigensolver searches
//

#[cfg(test)]
use std::cell::{Cell, RefCell};

use std::mem::size_of;

use fir::complex::Complex;

use crate::error::Error;
use crate::krylov::admission::BasisCapacity;
use crate::krylov::eigensolver::{Eigenpairs, EigensolverOpts};

#[cfg(test)]
thread_local! {
    /// The products and the thick restarts of every pass run on this
    /// thread, in order, and the start vectors generated for the
    /// verification searches, for the tests.
    static PASSES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };

    /// Start vectors generated for the verification searches.
    static STARTS: Cell<usize> = const { Cell::new(0) };
}

/// What a pass of a search did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PassStats {
    /// Products `A v` of the pass.
    pub(super) products: usize,

    /// Restarts of the pass.
    pub(super) restarts: usize,
}

/// The result of a pass with its count.
pub(super) struct PassResult {
    /// The eigenpairs of the pass.
    pub(super) found: Eigenpairs,

    /// The products and the restarts of the pass.
    pub(super) tally: PassStats,
}

/// The passes of a search on a space of `dim` states with the `opts`:
/// the main pass, and when it restarted a verification pass from another
/// pseudo-random start, admitted within what `opts.budget` holds beside
/// the result of the main one. The lower eigenvalues of the two are
/// returned, those of the main pass when the sums are equal, with the
/// products of the two passes added. `admitted` gives the capacity of a
/// pass for its budget and for the bytes of the result of the other pass
/// held; `main` and `verification` run the passes on the `state` they
/// share, the pseudo-random generator.
///
/// # Errors
/// Returns the errors of `admitted` and of the passes, and
/// `Error::NotConverged` when the verification pass does not converge,
/// its iterations those of the two passes added.
pub(super) fn verified<S>(
    dim: usize,
    opts: &EigensolverOpts,
    admitted: impl Fn(usize, usize) -> Result<BasisCapacity, Error>,
    state: &mut S,
    main: impl FnOnce(BasisCapacity, &mut S) -> Result<PassResult, Error>,
    verification: impl FnOnce(BasisCapacity, &mut S) -> Result<PassResult, Error>,
) -> Result<Eigenpairs, Error> {
    let capacity = admitted(opts.budget, 0)?;
    let main = main(capacity, state)?;
    if main.tally.restarts == 0 {
        return Ok(main.found);
    }
    // the result of the main search stays: the verification search is
    // admitted within what the budget holds beside it
    let held = opts
        .n_eigen
        .saturating_mul(dim)
        .saturating_mul(size_of::<Complex>());
    let capacity = admitted(opts.budget.saturating_sub(held), held)?;
    note_start();
    let verification = match verification(capacity, state) {
        Err(Error::NotConverged {
            iterations,
            residual,
        }) => {
            return Err(Error::NotConverged {
                iterations: iterations + main.tally.products,
                residual,
            });
        }
        other => other?,
    };
    // the lower eigenvalues of the two, those of the main search when
    // the sums are equal
    let sum = |found: &Eigenpairs| found.eigenvalues().iter().sum::<f64>();
    let found = if sum(&verification.found) < sum(&main.found) {
        verification.found
    } else {
        main.found
    };
    Ok(found.counted(main.tally.products + verification.tally.products))
}

/// Note a start vector generated for a verification search; nothing
/// outside the tests.
#[cfg(test)]
fn note_start() {
    STARTS.with(|starts| starts.set(starts.get() + 1));
}

/// Note a start vector generated for a verification search; nothing
/// outside the tests.
#[cfg(not(test))]
fn note_start() {}

/// Note the products and the thick restarts of a pass of a search;
/// nothing outside the tests.
#[cfg(test)]
pub(super) fn note_pass(products: usize, restarts: usize) {
    PASSES.with(|passes| passes.borrow_mut().push((products, restarts)));
}

/// Note the products and the thick restarts of a pass of a search;
/// nothing outside the tests.
#[cfg(not(test))]
pub(super) fn note_pass(_: usize, _: usize) {}

/// The passes of the searches run on this thread since the last
/// `forget_passes`, their products and their thick restarts.
#[cfg(test)]
pub(super) fn passes_run() -> Vec<(usize, usize)> {
    PASSES.with(|passes| passes.borrow().clone())
}

/// The start vectors generated for the verification searches since the
/// last `forget_passes`.
#[cfg(test)]
pub(super) fn verification_starts() -> usize {
    STARTS.with(Cell::get)
}

/// Forget the passes of the searches recorded so far.
#[cfg(test)]
pub(super) fn forget_passes() {
    PASSES.with(|passes| passes.borrow_mut().clear());
    STARTS.with(|starts| starts.set(0));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lowest pairs of the `values`, each with a placeholder vector
    /// and no residual.
    fn pairs(values: &[f64]) -> Eigenpairs {
        Eigenpairs::new(
            values.to_vec(),
            vec![vec![Complex::ONE]; values.len()],
            vec![0.0; values.len()],
            7,
        )
    }

    /// A search that did not restart is its main pass; one that restarted
    /// is verified beside its result, the lower eigenvalues of the two
    /// returned with the products added, and a verification that fails
    /// ends the search with the products of the two passes.
    #[test]
    fn a_restarted_search_is_verified() {
        forget_passes();
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let never = |_, _: &mut ()| -> Result<PassResult, Error> {
            panic!("no verification without a restart")
        };
        let found = verified(
            16,
            &opts,
            |_, held| {
                assert_eq!(held, 0);
                Ok(BasisCapacity {
                    m: 8,
                    kept: 4,
                    pressed: false,
                })
            },
            &mut (),
            |capacity, _: &mut ()| {
                assert_eq!(capacity.m, 8);
                Ok(PassResult {
                    found: pairs(&[3.0, 4.0]),
                    tally: PassStats {
                        products: 5,
                        restarts: 0,
                    },
                })
            },
            never,
        )
        .expect("found");
        // the result of the main pass as the pass reported it
        assert_eq!(found, pairs(&[3.0, 4.0]));
        assert_eq!(verification_starts(), 0);

        // the result holds two vectors of sixteen states, 512 bytes
        let admissions = Cell::new((0usize, 0usize));
        let found = verified(
            16,
            &opts,
            |pass_budget, held| {
                admissions.set((pass_budget, held));
                Ok(BasisCapacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(PassResult {
                    found: pairs(&[3.0, 4.0]),
                    tally: PassStats {
                        products: 5,
                        restarts: 1,
                    },
                })
            },
            |_, _: &mut ()| {
                Ok(PassResult {
                    found: pairs(&[1.0, 2.0]),
                    tally: PassStats {
                        products: 3,
                        restarts: 0,
                    },
                })
            },
        )
        .expect("found");
        assert_eq!(found.eigenvalues(), [1.0, 2.0]);
        assert_eq!(found.iterations(), 8);
        assert_eq!(admissions.get(), (opts.budget - 512, 512));
        assert_eq!(verification_starts(), 1);

        // equal sums: the pairs of the main pass
        let found = verified(
            16,
            &opts,
            |_, _| {
                Ok(BasisCapacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(PassResult {
                    found: pairs(&[1.0, 4.0]),
                    tally: PassStats {
                        products: 2,
                        restarts: 1,
                    },
                })
            },
            |_, _: &mut ()| {
                Ok(PassResult {
                    found: pairs(&[2.0, 3.0]),
                    tally: PassStats {
                        products: 3,
                        restarts: 0,
                    },
                })
            },
        )
        .expect("found");
        assert_eq!(found.eigenvalues(), [1.0, 4.0]);
        assert_eq!(found.iterations(), 5);

        // a verification that does not converge: the products of the two passes
        let found = verified(
            16,
            &opts,
            |_, _| {
                Ok(BasisCapacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(PassResult {
                    found: pairs(&[3.0, 4.0]),
                    tally: PassStats {
                        products: 5,
                        restarts: 1,
                    },
                })
            },
            |_, _: &mut ()| {
                Err(Error::NotConverged {
                    iterations: 9,
                    residual: 1e-3,
                })
            },
        );
        assert!(matches!(
            found,
            Err(Error::NotConverged {
                iterations: 14,
                residual: 1e-3
            })
        ));
    }
}
