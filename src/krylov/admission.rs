//
// Project : RustED (风荷)
// File    : src/krylov/admission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the admission of the passes of a search for the lowest
//           eigenpairs: the input checks, the deflation, the budget of a pass
//           and the verification of a restarted search
//

use std::mem::size_of;

#[cfg(test)]
use std::cell::{Cell, RefCell};

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::error::Error;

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
pub(super) struct Tally {
    /// Products `A v` of the pass.
    pub(super) products: usize,

    /// Restarts of the pass.
    pub(super) restarts: usize,
}

/// The result of a pass with its count.
pub(super) struct Found {
    /// The eigenpairs of the pass.
    pub(super) found: Eigenpairs,

    /// The products and the restarts of the pass.
    pub(super) tally: Tally,
}

/// The basis one pass of a search builds: at most `m` vectors, `kept`
/// of them kept at a restart; `pressed` when the budget holds the basis
/// below the size asked for, the one case a restart happens in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Capacity {
    /// Largest number of vectors of the basis.
    pub(super) m: usize,

    /// Ritz vectors kept at a restart.
    pub(super) kept: usize,

    /// Whether the budget holds the basis down.
    pub(super) pressed: bool,
}

/// The dimension of the orthogonal complement of the `deflate` of a
/// search on a space of `dim` states: the vectors of `deflate` have one
/// element per state and leave at least `opts.n_eigen` dimensions; the
/// `caller` names the entry of the search in the errors.
///
/// # Errors
/// Returns `Error::InvalidInput` for a vector of `deflate` of the wrong
/// length, for a `deflate` of more vectors than the dimension and for a
/// `deflate` that leaves fewer dimensions than eigenpairs wanted.
pub(super) fn complement(
    dim: usize,
    opts: &EigensolverOpts,
    deflate: &[Vec<Complex>],
    caller: &str,
) -> Result<usize, Error> {
    if let Some(short) = deflate.iter().position(|v| v.len() != dim) {
        return Err(Error::InvalidInput(format!(
            "{caller}: the deflation vector {short} has {} elements on a space of dimension {dim}",
            deflate[short].len()
        )));
    }
    let Some(effective) = dim.checked_sub(deflate.len()) else {
        return Err(Error::InvalidInput(format!(
            "{caller}: {} deflation vectors on a space of dimension {dim}",
            deflate.len()
        )));
    };
    if opts.n_eigen > effective {
        return Err(Error::InvalidInput(format!(
            "{caller}: {} eigenpairs wanted in a complement of dimension {effective}",
            opts.n_eigen
        )));
    }
    Ok(effective)
}

/// Ritz vectors kept at a thick restart of a basis of `m` vectors for
/// `n_eigen` eigenpairs.
pub(super) fn retained(m: usize, n_eigen: usize) -> usize {
    (2 * n_eigen + 2).min(m / 2)
}

/// Reject an empty space and unusable options: the `caller` names the
/// entry of the search in the errors.
pub(super) fn validate(dim: usize, opts: &EigensolverOpts, caller: &str) -> Result<(), Error> {
    let refuse = |what: String| Error::InvalidInput(format!("{caller}: {what}"));
    if dim == 0 {
        return Err(refuse("the space has the dimension 0".to_owned()));
    }
    if opts.n_eigen == 0 || opts.n_eigen > dim {
        return Err(refuse(format!(
            "{} eigenpairs wanted on a space of dimension {dim}",
            opts.n_eigen
        )));
    }
    if opts.max_iter < opts.n_eigen {
        return Err(refuse(format!(
            "a Krylov dimension of {} for {} eigenpairs",
            opts.max_iter, opts.n_eigen
        )));
    }
    if !(opts.tolerance.is_finite() && opts.tolerance > 0.0) {
        return Err(refuse(
            "the tolerance must be positive and finite".to_owned(),
        ));
    }
    if let Some(start) = &opts.start {
        if start.len() != dim {
            return Err(refuse(format!(
                "the start vector has {} elements on a space of dimension {dim}",
                start.len()
            )));
        }
        if start.iter().any(|z| !z.is_finite()) || slice_norm(start) == 0.0 {
            return Err(refuse(
                "the start vector must be finite and non-zero".to_owned(),
            ));
        }
    }
    if opts.budget == 0 {
        return Err(refuse("the budget must be positive".to_owned()));
    }
    if opts.max_restarts == 0 {
        return Err(refuse("the number of restarts must be positive".to_owned()));
    }
    if opts.block == 0 {
        return Err(refuse(
            "a round of the Davidson method needs at least one vector".to_owned(),
        ));
    }
    Ok(())
}

/// The shapes of the basis of a method: the vectors a basis takes
/// without a restart and at most with one, and the least it may hold.
pub(super) struct Shape<'a> {
    /// The vectors of a basis of `m` vectors that does not restart,
    /// `None` when they do not fit a `usize`.
    pub(super) plain: &'a dyn Fn(usize) -> Option<usize>,

    /// The largest restarting basis under a capacity of `cap` vectors.
    pub(super) pressed: &'a dyn Fn(usize) -> usize,

    /// The smallest restarting basis a search of the method needs.
    pub(super) smallest: usize,

    /// The vectors that basis takes with its restart.
    pub(super) need: Option<usize>,
}

/// The capacity of a pass with the `pass_budget` bytes for the vectors
/// of the `dim` states, `held` bytes of the result of another pass
/// alive: the size asked for when it fits without a restart; otherwise
/// the largest basis that fits with its restart, none below the
/// smallest one of the `shape` of the basis of the method.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the bytes of a vector do not
/// fit a `usize`, and when the budget holds no restarting basis of the
/// smallest size: its vectors beside the `held` bytes against
/// `opts.budget`, before anything is built.
pub(super) fn admit(
    pass_budget: usize,
    held: usize,
    dim: usize,
    opts: &EigensolverOpts,
    effective: usize,
    shape: &Shape<'_>,
) -> Result<Capacity, Error> {
    let m_dim = opts.max_iter.min(effective);
    let Some(vec_bytes) = dim.checked_mul(size_of::<Complex>()) else {
        return Err(Error::CapacityExceeded {
            requested: usize::MAX,
            limit: opts.budget,
        });
    };
    let cap = pass_budget / vec_bytes;
    if (shape.plain)(m_dim).is_some_and(|need| need <= cap) {
        return Ok(Capacity {
            m: m_dim,
            kept: retained(m_dim, opts.n_eigen),
            pressed: false,
        });
    }
    let m = (shape.pressed)(cap);
    if m < shape.smallest {
        let requested = shape
            .need
            .and_then(|need| need.checked_mul(vec_bytes))
            .and_then(|need| need.checked_add(held))
            .unwrap_or(usize::MAX);
        return Err(Error::CapacityExceeded {
            requested,
            limit: opts.budget,
        });
    }
    Ok(Capacity {
        m,
        kept: retained(m, opts.n_eigen),
        pressed: true,
    })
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
    admitted: impl Fn(usize, usize) -> Result<Capacity, Error>,
    state: &mut S,
    main: impl FnOnce(Capacity, &mut S) -> Result<Found, Error>,
    verification: impl FnOnce(Capacity, &mut S) -> Result<Found, Error>,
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
pub(super) fn note_start() {
    STARTS.with(|starts| starts.set(starts.get() + 1));
}

/// Note a start vector generated for a verification search; nothing
/// outside the tests.
#[cfg(not(test))]
pub(super) fn note_start() {}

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

    /// The capacity of a pass: the size asked for when it fits without
    /// a restart, otherwise the largest restarting basis the budget
    /// holds; a budget that holds none is refused with the bytes of the
    /// smallest one beside those held.
    #[test]
    fn the_capacity_of_a_pass() {
        let opts = EigensolverOpts {
            n_eigen: 2,
            max_iter: 10,
            ..EigensolverOpts::default()
        };
        // a vector of four states takes 64 bytes
        let plain = |m: usize| Some(m + 1);
        let pressed = |cap: usize| cap.saturating_sub(2);
        let shape = Shape {
            plain: &plain,
            pressed: &pressed,
            smallest: 3,
            need: Some(6),
        };
        let found = admit(20 * 64, 0, 4, &opts, 6, &shape).expect("fits");
        assert_eq!(
            found,
            Capacity {
                m: 6,
                kept: 3,
                pressed: false
            }
        );
        let found = admit(5 * 64, 0, 4, &opts, 10, &shape).expect("pressed");
        assert_eq!(
            found,
            Capacity {
                m: 3,
                kept: 1,
                pressed: true
            }
        );
        // a budget of four vectors holds no restarting basis of three:
        // the six vectors of the smallest one beside the two held
        let found = admit(4 * 64, 2 * 64, 4, &opts, 10, &shape);
        assert!(
            matches!(
                found,
                Err(Error::CapacityExceeded { requested, limit })
                    if requested == 6 * 64 + 2 * 64 && limit == opts.budget
            ),
            "the six vectors of the smallest basis beside the two held"
        );
        // the bytes of a vector do not fit
        let found = admit(64, 0, usize::MAX, &opts, 10, &shape);
        assert!(matches!(
            found,
            Err(Error::CapacityExceeded {
                requested: usize::MAX,
                ..
            })
        ));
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
        let never =
            |_, _: &mut ()| -> Result<Found, Error> { panic!("no verification without a restart") };
        let found = verified(
            16,
            &opts,
            |_, held| {
                assert_eq!(held, 0);
                Ok(Capacity {
                    m: 8,
                    kept: 4,
                    pressed: false,
                })
            },
            &mut (),
            |capacity, _: &mut ()| {
                assert_eq!(capacity.m, 8);
                Ok(Found {
                    found: pairs(&[3.0, 4.0]),
                    tally: Tally {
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
                Ok(Capacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(Found {
                    found: pairs(&[3.0, 4.0]),
                    tally: Tally {
                        products: 5,
                        restarts: 1,
                    },
                })
            },
            |_, _: &mut ()| {
                Ok(Found {
                    found: pairs(&[1.0, 2.0]),
                    tally: Tally {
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
                Ok(Capacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(Found {
                    found: pairs(&[1.0, 4.0]),
                    tally: Tally {
                        products: 2,
                        restarts: 1,
                    },
                })
            },
            |_, _: &mut ()| {
                Ok(Found {
                    found: pairs(&[2.0, 3.0]),
                    tally: Tally {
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
                Ok(Capacity {
                    m: 4,
                    kept: 2,
                    pressed: true,
                })
            },
            &mut (),
            |_, _: &mut ()| {
                Ok(Found {
                    found: pairs(&[3.0, 4.0]),
                    tally: Tally {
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
