//
// Project : RustED (风荷)
// File    : src/krylov/admission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the admission of the passes of a search for the lowest
//           eigenpairs: input checks, deflation and basis capacity
//

use std::mem::size_of;

use fir::complex::Complex;

use fir::linalg::slice_norm;

use crate::error::Error;
use crate::krylov::eigensolver::EigensolverOpts;

/// The basis one pass of a search builds: at most `m` vectors, `kept`
/// of them kept at a restart; `pressed` when the budget holds the basis
/// below the size asked for, the one case a restart happens in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BasisCapacity {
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
    if opts.max_basis < opts.n_eigen {
        return Err(refuse(format!(
            "a Krylov dimension of {} for {} eigenpairs",
            opts.max_basis, opts.n_eigen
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
    if opts.davidson_block_size == 0 {
        return Err(refuse(
            "a round of the Davidson method needs at least one vector".to_owned(),
        ));
    }
    Ok(())
}

/// The shapes of the basis of a method: the vectors a basis takes
/// without a restart and at most with one, and the least it may hold.
pub(super) struct BasisRequirements<'a> {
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
    shape: &BasisRequirements<'_>,
) -> Result<BasisCapacity, Error> {
    let m_dim = opts.max_basis.min(effective);
    let Some(vec_bytes) = dim.checked_mul(size_of::<Complex>()) else {
        return Err(Error::CapacityExceeded {
            requested: usize::MAX,
            limit: opts.budget,
        });
    };
    let cap = pass_budget / vec_bytes;
    if (shape.plain)(m_dim).is_some_and(|need| need <= cap) {
        return Ok(BasisCapacity {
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
    Ok(BasisCapacity {
        m,
        kept: retained(m, opts.n_eigen),
        pressed: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The capacity of a pass: the size asked for when it fits without
    /// a restart, otherwise the largest restarting basis the budget
    /// holds; a budget that holds none is refused with the bytes of the
    /// smallest one beside those held.
    #[test]
    fn the_capacity_of_a_pass() {
        let opts = EigensolverOpts {
            n_eigen: 2,
            max_basis: 10,
            ..EigensolverOpts::default()
        };
        // a vector of four states takes 64 bytes
        let plain = |m: usize| Some(m + 1);
        let pressed = |cap: usize| cap.saturating_sub(2);
        let shape = BasisRequirements {
            plain: &plain,
            pressed: &pressed,
            smallest: 3,
            need: Some(6),
        };
        let found = admit(20 * 64, 0, 4, &opts, 6, &shape).expect("fits");
        assert_eq!(
            found,
            BasisCapacity {
                m: 6,
                kept: 3,
                pressed: false
            }
        );
        let found = admit(5 * 64, 0, 4, &opts, 10, &shape).expect("pressed");
        assert_eq!(
            found,
            BasisCapacity {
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
}
