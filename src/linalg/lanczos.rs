//
// Project : RustED (风荷)
// File    : src/linalg/lanczos.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Lanczos eigensolver for the lowest eigenpairs of a large
//           Hermitian operator given through its product
//

use std::f64::consts::FRAC_1_SQRT_2;
use std::mem::size_of;

#[cfg(test)]
use std::cell::{Cell, RefCell};

#[cfg(feature = "parallel")]
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use serde::{Deserialize, Serialize};

use crate::basis::Shard;
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;

use crate::capacity::DENSE_BUDGET;

use crate::linalg::davidson_deflated;
use crate::linalg::eigh;

/// Default largest Krylov dimension.
const DEFAULT_MAX_ITER: usize = 300;

/// Default tolerance of the Ritz residual `||H v - theta v||`.
const DEFAULT_TOL: f64 = 1e-10;

/// Default largest number of thick restarts of one pass of a search.
pub(crate) const DEFAULT_RESTARTS: usize = 1000;

/// Krylov iterations between two convergence checks.
const CHECK_INTERVAL: usize = 5;

/// Depth the current Krylov block must reach before a converged pair
/// is accepted: the exact eigenvector of a higher eigenvalue may hide
/// in a small Krylov space, also in the one a fresh direction starts
/// once an invariant subspace is exhausted. A complete Krylov space is
/// checked at once.
pub(crate) const MIN_KRYLOV: usize = 4 * CHECK_INTERVAL;

/// A coupling below this many machine epsilons of the scale of the
/// tridiagonal matrix ends a Krylov block.
const BREAKDOWN: f64 = 32.0 * f64::EPSILON;

/// Seed of the pseudo-random vectors.
pub(crate) const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The vectors of a basis whose components are removed from a vector
/// at the same time.
const BLOCK: usize = 16;

/// The coordinates of a vector one chunk holds.
const CHUNK: usize = 4096;

/// Components of at least so many complex multiply-adds are removed
/// with the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_PROJECT: usize = if cfg!(test) { 1 } else { 1 << 16 };

#[cfg(test)]
thread_local! {
    /// The products and the thick restarts of every pass run on this
    /// thread, in order, and the start vectors generated for the
    /// verification searches, for the tests.
    static PASSES: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };

    /// Start vectors generated for the verification searches.
    static STARTS: Cell<usize> = const { Cell::new(0) };
}

/// The product of an operator: `matvec(x)` is `A x`.
type Product<'a> = dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error> + 'a;

/// A small xorshift generator, for the pseudo-random vectors of the
/// solver.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    /// The next uniform number in `[0, 1)`.
    pub(crate) fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The eigensolver of a search for the lowest eigenpairs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Eigensolver {
    /// The Lanczos method, the default: the product of the operator
    /// alone.
    #[default]
    Lanczos,

    /// The block Davidson method: the product of the operator and its
    /// diagonal on the block.
    Davidson,
}

/// Default number of correction vectors of one round of the Davidson
/// method.
pub(crate) const DEFAULT_BLOCK: usize = 1;

/// The options of the Lanczos eigensolver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LanczosOpts {
    /// Number of lowest eigenpairs wanted.
    pub n_eigen: usize,

    /// Largest Krylov dimension of a pass of the search: its basis holds
    /// at most this many vectors, fewer when `budget` is short.
    pub max_iter: usize,

    /// Convergence criterion: the Ritz residual `||H v - theta v||` of
    /// every returned pair is at most `tol`.
    pub tol: f64,

    /// The start vector of the Krylov space, normalized on entry. A
    /// pseudo-random vector when `None`.
    pub start: Option<Vec<Complex>>,

    /// Budget of the vectors the solver holds at one time, in bytes.
    /// A positive number, `DENSE_BUDGET` by default. A basis the budget
    /// holds with the vectors of a convergence check is kept whole; a
    /// shorter budget holds the basis down and the search thick-restarts,
    /// and a search that thick-restarted is run again from another
    /// pseudo-random start beside its result; `Error::CapacityExceeded`
    /// when the budget holds neither.
    #[serde(default = "default_budget")]
    pub budget: usize,

    /// Largest number of thick restarts of one pass of the search. A
    /// positive number, `DEFAULT_RESTARTS` by default.
    #[serde(default = "default_restarts")]
    pub max_restarts: usize,

    /// The shard of the blocks the options are handed with: only the
    /// blocks at the positions `b` of the complete list with
    /// `b % count == index` are processed, all of them when `None`.
    #[serde(default)]
    pub shard: Option<Shard>,

    /// The eigensolver of the search.
    #[serde(default)]
    pub method: Eigensolver,

    /// Number of correction vectors one round of the Davidson method adds
    /// to its subspace at most. A positive number, `DEFAULT_BLOCK` by
    /// default.
    #[serde(default = "default_block")]
    pub block: usize,
}

impl Default for LanczosOpts {
    fn default() -> Self {
        Self {
            n_eigen: 1,
            max_iter: DEFAULT_MAX_ITER,
            tol: DEFAULT_TOL,
            start: None,
            budget: DENSE_BUDGET,
            max_restarts: DEFAULT_RESTARTS,
            shard: None,
            method: Eigensolver::Lanczos,
            block: DEFAULT_BLOCK,
        }
    }
}

/// The default budget of the vectors of the solver.
fn default_budget() -> usize {
    DENSE_BUDGET
}

/// The default largest number of thick restarts.
fn default_restarts() -> usize {
    DEFAULT_RESTARTS
}

/// The default number of correction vectors of the Davidson method.
fn default_block() -> usize {
    DEFAULT_BLOCK
}

/// The lowest eigenpairs found by the Lanczos eigensolver.
#[derive(Clone, Debug, PartialEq)]
pub struct Lanczos {
    /// The Ritz values, ascending.
    eigenvalues: Vec<f64>,

    /// The Ritz vector of each Ritz value.
    eigenvectors: Vec<Vec<Complex>>,

    /// The residual `||H v - theta v||` of each pair.
    residuals: Vec<f64>,

    /// Number of products of the recurrence with the operator: every
    /// vector generated by a pass of the search, the thick restarts and
    /// the verification pass included.
    iterations: usize,
}

impl Lanczos {
    /// The Ritz values, ascending.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// The Ritz vector of the `i`-th Ritz value, of unit norm.
    pub fn eigenvector(&self, i: usize) -> &[Complex] {
        &self.eigenvectors[i]
    }

    /// The residual `||H v - theta v||` of each pair.
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// Number of products of the recurrence, the thick restarts and the
    /// verification pass included.
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// The result of a search from its parts: the eigenvalues ascending
    /// with their vectors of unit norm and their residuals, and the
    /// number of products the search used.
    pub(crate) fn new(
        eigenvalues: Vec<f64>,
        eigenvectors: Vec<Vec<Complex>>,
        residuals: Vec<f64>,
        iterations: usize,
    ) -> Lanczos {
        Lanczos {
            eigenvalues,
            eigenvectors,
            residuals,
            iterations,
        }
    }
}

/// The `opts.n_eigen` lowest eigenpairs `H v = theta v` of the
/// Hermitian operator `matvec` on a space of dimension `dim`, by the
/// Lanczos method with full reorthogonalization: the lowest Ritz pairs
/// of the Krylov space built from the start vector.
///
/// One Ritz vector is found per distinct eigenvalue: a degenerate
/// partner is orthogonal to the Krylov space of the start vector and is
/// not reported. A converged pair is accepted once the current Krylov
/// block holds 20 vectors, earlier only when the space is complete:
/// when the start vector exhausts an invariant subspace, a fresh
/// direction starts a new block, and the converged pairs of the former
/// one wait for it.
///
/// The basis of the search holds at most `opts.max_iter` vectors when
/// `opts.budget` holds them with the vectors of a convergence check;
/// otherwise the budget holds it down and the search thick-restarts
/// once it is full: the lowest Ritz vectors are kept, the recurrence
/// goes on from the residual, at most `opts.max_restarts` times, and a
/// pair is accepted by its true residual alone, the Sturm count replaced
/// by a check of the eigendecomposition of the projection. A start
/// vector inside an invariant subspace of more dimensions than the basis
/// holds would stay trapped there through the restarts, so a search
/// that thick-restarted is repeated once from another pseudo-random
/// start, within what `opts.budget` holds beside the result of the first
/// one, and the lower eigenvalues of the two are returned. Guaranteed:
/// every returned pair is orthonormal to the others and has a true
/// residual within `opts.tol`, and fewer than `opts.n_eigen` such pairs
/// is `Error::NotConverged`, an approximate duplicate never passes. Not
/// guaranteed: that the pairs are the lowest ones for a start vector
/// built against the internal seed, which the verification does not
/// cover (the search without a thick restart has the same weakness for
/// one seed); a start vector that does not depend on the seed gives the
/// lowest pairs, two internal start vectors both missing the lowest
/// eigenvector with probability zero. The iterations of a verified
/// search are those of its two passes added.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, more eigenpairs
/// than the dimension, a Krylov dimension below the number of
/// eigenpairs, a tolerance that is not positive and finite or a start
/// vector of the wrong length, zero or non-finite (and when `matvec`
/// returns a vector of the wrong length), the errors of `matvec`,
/// `Error::CapacityExceeded` when `opts.budget` cannot hold the smallest
/// basis the search needs, and `Error::NotConverged` when a Ritz
/// residual still exceeds `opts.tol` after `opts.max_iter` iterations
/// or `opts.max_restarts` thick restarts of a pass, when the budget ends
/// before the current Krylov block holds 20 vectors without the space
/// being complete, or when the Sturm count disagrees with the spectrum
/// of the tridiagonal matrix, and `Error::InvalidInput` when
/// `opts.method` is `Eigensolver::Davidson`: that method needs the
/// diagonal of the operator, `davidson` is its entry.
pub fn lanczos<F>(dim: usize, matvec: F, opts: &LanczosOpts) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    if opts.method == Eigensolver::Davidson {
        return Err(Error::InvalidInput(
            "lanczos: the Davidson method needs the diagonal of the operator, call `davidson`"
                .to_owned(),
        ));
    }
    deflated(dim, matvec, opts, &[])
}

/// The search by the eigensolver of `opts`: the Lanczos method of
/// `deflated`, or the block Davidson method with the `diagonal` of the
/// operator on the block.
///
/// # Errors
/// Returns the errors of `deflated` and of `davidson_deflated`, and
/// `Error::InvalidInput` for `Eigensolver::Davidson` without a diagonal.
pub(crate) fn solve<F>(
    dim: usize,
    matvec: F,
    diagonal: Option<&[f64]>,
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    match opts.method {
        Eigensolver::Lanczos => lanczos_deflated(dim, matvec, opts, deflate),
        Eigensolver::Davidson => match diagonal {
            Some(diagonal) => davidson_deflated(dim, matvec, diagonal, opts, deflate),
            None => Err(Error::InvalidInput(
                "lanczos: the Davidson method needs the diagonal of the operator".to_owned(),
            )),
        },
    }
}

/// The dimension of the orthogonal complement of the `deflate` of a
/// search on a space of `dim` states: the vectors of `deflate` have one
/// element per state and leave at least `opts.n_eigen` dimensions.
///
/// # Errors
/// Returns `Error::InvalidInput` for a vector of `deflate` of the wrong
/// length and for a `deflate` that leaves fewer dimensions than
/// eigenpairs wanted.
pub(crate) fn complement(
    dim: usize,
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<usize, Error> {
    let effective = dim - deflate.len();
    if let Some(short) = deflate.iter().position(|v| v.len() != dim) {
        return Err(Error::InvalidInput(format!(
            "lanczos: the deflation vector {short} has {} elements on a space of dimension {dim}",
            deflate[short].len()
        )));
    }
    if opts.n_eigen > effective {
        return Err(Error::InvalidInput(format!(
            "lanczos: {} eigenpairs wanted in a complement of dimension {effective}",
            opts.n_eigen
        )));
    }
    Ok(effective)
}

/// `solve` without a diagonal: the Lanczos search of `lanczos_deflated`,
/// whatever `opts.method` says when it is not `Eigensolver::Davidson`.
///
/// # Errors
/// Returns the errors of `lanczos_deflated`, and `Error::InvalidInput`
/// for `Eigensolver::Davidson`.
pub(crate) fn deflated<F>(
    dim: usize,
    matvec: F,
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    solve(dim, matvec, None, opts, deflate)
}

/// `lanczos` in the orthogonal complement of the orthonormal `deflate`,
/// an invariant subspace of the operator: the start vector, every Krylov
/// vector and every fresh direction of a restart are made orthogonal to
/// `deflate` as well, and the limit of the iterations, the completeness
/// of the space and the restarts count the effective dimension
/// `dim - deflate.len()`. The operator stays the original one, so that
/// the residuals are those of `matvec` and no pair is taken from the
/// artificial zero modes the excluded directions would be in a
/// projected operator. The start vector of the verification search of a
/// thick-restarted one is orthogonal to `deflate` as well. Without
/// `deflate` the run is the one of `lanczos`.
///
/// # Errors
/// Returns the errors of `lanczos`, the effective dimension in place of
/// the dimension, and `Error::InvalidInput` for a vector of `deflate`
/// of the wrong length, a `deflate` that spans the whole space and a
/// start vector that lies in the deflated subspace.
fn lanczos_deflated<F>(
    dim: usize,
    matvec: F,
    opts: &LanczosOpts,
    deflate: &[Vec<Complex>],
) -> Result<Lanczos, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    validate(dim, opts)?;
    let effective = complement(dim, opts, deflate)?;
    let search = Pass {
        dim,
        matvec: &matvec,
        opts,
        deflate,
    };
    let mut session = Session {
        rng: Rng(SEED),
        tally: Tally::default(),
    };
    let capacity = admitted(opts.budget, 0, dim, opts, effective)?;
    let start = match &opts.start {
        Some(start) => {
            let mut v = start.clone();
            normalize(&mut v);
            v
        }
        None => random_unit(dim, &mut session.rng),
    };
    let main = pass(&search, start, capacity, &mut session)?;
    if main.tally.restarts == 0 {
        return Ok(main.found);
    }
    // the result of the main search stays: the verification search is
    // admitted within what the budget holds beside it
    let held = opts
        .n_eigen
        .saturating_mul(dim)
        .saturating_mul(size_of::<Complex>());
    let capacity = admitted(opts.budget.saturating_sub(held), held, dim, opts, effective)?;
    note_start();
    let start = random_unit(dim, &mut session.rng);
    let verification = match pass(&search, start, capacity, &mut session) {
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
    let sum = |found: &Lanczos| found.eigenvalues.iter().sum::<f64>();
    let found = if sum(&verification.found) < sum(&main.found) {
        verification.found
    } else {
        main.found
    };
    Ok(counted(
        found,
        main.tally.products + verification.tally.products,
    ))
}

/// The search of one call: the space, the operator, the options and the
/// deflation, shared by its passes.
#[derive(Clone, Copy)]
struct Pass<'a> {
    /// Dimension of the space.
    dim: usize,

    /// The operator.
    matvec: &'a Product<'a>,

    /// The options.
    opts: &'a LanczosOpts,

    /// The deflation, an invariant subspace left out.
    deflate: &'a [Vec<Complex>],
}

/// What a pass of the search did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tally {
    /// Products `A v` of the recurrence.
    products: usize,

    /// Thick restarts.
    restarts: usize,
}

/// The pseudo-random generator shared by the passes of a call, and the
/// count of the pass under way.
struct Session {
    /// The generator of the start vectors and the fresh directions.
    rng: Rng,

    /// The products and the thick restarts of the pass under way.
    tally: Tally,
}

/// The result of a pass with its count.
struct Found {
    /// The eigenpairs of the pass.
    found: Lanczos,

    /// The products and the thick restarts of the pass.
    tally: Tally,
}

/// The basis one pass of the search builds: at most `m` vectors, `kept`
/// of them kept at a thick restart; `pressed` when the budget holds the
/// basis below the Krylov dimension asked for, the one case a thick
/// restart happens in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Capacity {
    /// Largest number of vectors of the basis.
    m: usize,

    /// Ritz vectors kept at a thick restart.
    kept: usize,

    /// Whether the budget holds the basis down.
    pressed: bool,
}

/// Ritz vectors kept at a thick restart of a basis of `m` vectors for
/// `n_eigen` eigenpairs.
pub(crate) fn retained(m: usize, n_eigen: usize) -> usize {
    (2 * n_eigen + 2).min(m / 2)
}

/// Smallest basis a search that thick-restarts may hold for `n_eigen`
/// eigenpairs.
fn min_basis(n_eigen: usize) -> usize {
    2 * n_eigen + 4
}

/// The largest basis the capacity `cap` holds with its thick restart,
/// `m + k(m) + 3 <= cap`, zero when none does.
fn budget_capacity(cap: usize, n_eigen: usize) -> usize {
    let mut m = cap.saturating_sub(3);
    // from `4 * n_eigen + 4` vectors on the restart keeps
    // `2 * n_eigen + 2` of them, below half of the basis
    let flat = 4 * n_eigen + 4;
    if m > flat {
        m = flat.max(cap.saturating_sub(3 + 2 * n_eigen + 2));
    }
    while m > 0 && m.saturating_add(retained(m, n_eigen)).saturating_add(3) > cap {
        m -= 1;
    }
    m
}

/// The capacity of a pass with the `pass_budget` bytes for the vectors
/// of the `dim` states, `held` bytes of the result of another pass
/// alive: the Krylov dimension asked for when it fits with the vectors
/// of a convergence check, `m + n_eigen + 3` vectors; otherwise the
/// largest basis that fits with its thick restart, `m + k(m) + 3`
/// vectors, `k` the Ritz vectors kept.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the budget holds neither, the
/// bytes of the smallest basis a thick-restarting search needs beside
/// the `held` ones against `opts.budget`, before anything is built.
fn admitted(
    pass_budget: usize,
    held: usize,
    dim: usize,
    opts: &LanczosOpts,
    effective: usize,
) -> Result<Capacity, Error> {
    let m_dim = opts.max_iter.min(effective);
    let Some(vec_bytes) = dim.checked_mul(size_of::<Complex>()) else {
        return Err(Error::CapacityExceeded {
            requested: usize::MAX,
            limit: opts.budget,
        });
    };
    let cap = pass_budget / vec_bytes;
    let plain = m_dim
        .checked_add(opts.n_eigen)
        .and_then(|need| need.checked_add(3));
    if plain.is_some_and(|need| need <= cap) {
        return Ok(Capacity {
            m: m_dim,
            kept: retained(m_dim, opts.n_eigen),
            pressed: false,
        });
    }
    let m = budget_capacity(cap, opts.n_eigen);
    if m < min_basis(opts.n_eigen) {
        let smallest = min_basis(opts.n_eigen);
        let requested = retained(smallest, opts.n_eigen)
            .checked_add(smallest)
            .and_then(|need| need.checked_add(3))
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

/// Note a start vector generated for a verification search; nothing
/// outside the tests.
#[cfg(test)]
pub(crate) fn note_start() {
    STARTS.with(|starts| starts.set(starts.get() + 1));
}

/// Note a start vector generated for a verification search; nothing
/// outside the tests.
#[cfg(not(test))]
pub(crate) fn note_start() {}

/// Note the products and the thick restarts of a pass of a search;
/// nothing outside the tests.
#[cfg(test)]
pub(crate) fn note_pass(products: usize, restarts: usize) {
    PASSES.with(|passes| passes.borrow_mut().push((products, restarts)));
}

/// Note the products and the thick restarts of a pass of a search;
/// nothing outside the tests.
#[cfg(not(test))]
pub(crate) fn note_pass(_: usize, _: usize) {}

/// The passes of the searches run on this thread since the last
/// `forget_passes`, their products and their thick restarts.
#[cfg(test)]
pub(crate) fn passes_run() -> Vec<(usize, usize)> {
    PASSES.with(|passes| passes.borrow().clone())
}

/// The start vectors generated for the verification searches since the
/// last `forget_passes`.
#[cfg(test)]
pub(crate) fn verification_starts() -> usize {
    STARTS.with(Cell::get)
}

/// Forget the passes of the searches recorded so far.
#[cfg(test)]
pub(crate) fn forget_passes() {
    PASSES.with(|passes| passes.borrow_mut().clear());
    STARTS.with(|starts| starts.set(0));
}

/// One pass of the search from the `start` vector, within the
/// `capacity`, counted.
///
/// # Errors
/// Returns the errors of `Pass::run`.
fn pass(
    search: &Pass<'_>,
    start: Vec<Complex>,
    capacity: Capacity,
    session: &mut Session,
) -> Result<Found, Error> {
    session.tally = Tally::default();
    let found = search.run(start, capacity, session);
    #[cfg(test)]
    note_pass(session.tally.products, session.tally.restarts);
    found.map(|found| Found {
        found,
        tally: session.tally,
    })
}

/// The count of a `Lanczos` replaced.
fn counted(found: Lanczos, products: usize) -> Lanczos {
    Lanczos {
        eigenvalues: found.eigenvalues,
        eigenvectors: found.eigenvectors,
        residuals: found.residuals,
        iterations: products,
    }
}

impl Pass<'_> {
    /// Run the pass from the `start` vector: the Lanczos recurrence on
    /// a basis of at most `capacity.m` vectors, a thick restart when the
    /// basis is full and the budget holds it down, until the wanted
    /// pairs are accepted, the Krylov dimension asked for is reached, a
    /// thick restart is no longer allowed or no fresh direction is
    /// left.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `matvec` returns a vector of
    /// another length and for a start vector in the deflated subspace,
    /// `Error::NotConverged` when the pairs are not accepted in time or
    /// the eigendecomposition of the projection is not exact, and the
    /// errors of `matvec` and of `eigh`.
    fn run(
        &self,
        start: Vec<Complex>,
        capacity: Capacity,
        session: &mut Session,
    ) -> Result<Lanczos, Error> {
        let Pass {
            dim,
            matvec,
            opts,
            deflate,
        } = *self;
        let Capacity { m, kept, pressed } = capacity;
        let effective = dim - deflate.len();
        let max_iter = opts.max_iter.min(effective);
        let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(m);
        let mut alphas: Vec<f64> = Vec::with_capacity(m);
        let mut betas: Vec<f64> = Vec::with_capacity(m);
        // the arrow of the last thick restart: the coupling of every
        // retained Ritz vector with the first vector after them, empty
        // before the first one
        let mut couplings: Vec<Complex> = Vec::new();
        let mut v = start;
        if !deflate.is_empty() {
            if orthogonalize(&mut v, deflate) <= 1e-8 {
                return Err(Error::InvalidInput(
                    "lanczos: the start vector lies in the deflated subspace".to_owned(),
                ));
            }
            normalize(&mut v);
        }
        let mut previous: Option<Vec<Complex>> = None;
        // vectors of the Krylov block under construction, since the last
        // fresh direction
        let mut depth = 0usize;
        let mut worst = f64::INFINITY;
        let mut restarted = false;
        loop {
            basis.push(v.clone());
            let mut w = matvec(&v)?;
            if w.len() != dim {
                return Err(Error::InvalidInput(format!(
                    "lanczos: the product returns {} elements on a space of dimension {dim}",
                    w.len()
                )));
            }
            session.tally.products += 1;
            let alpha = inner(&v, &w).re;
            for (x, &y) in w.iter_mut().zip(&v) {
                *x -= Complex::from(alpha) * y;
            }
            if let Some(previous) = &previous {
                let beta = Complex::from(betas[betas.len() - 1]);
                for (x, &y) in w.iter_mut().zip(previous) {
                    *x -= beta * y;
                }
            }
            // the arrow of the last thick restart: the retained vectors
            // couple with the first vector after them
            if !couplings.is_empty() && basis.len() == couplings.len() + 1 {
                for (j, &c) in couplings.iter().enumerate() {
                    for (x, &y) in w.iter_mut().zip(&basis[j]) {
                        *x -= c * y;
                    }
                }
            }
            // the rounding that left the complement along the way
            if !deflate.is_empty() {
                project(&mut w, deflate);
            }
            let beta = orthogonalize(&mut w, &basis);
            alphas.push(alpha);
            depth += 1;
            if beta <= BREAKDOWN * scale(alpha, betas.last()) {
                // an invariant subspace: a fresh direction starts a new
                // block of the tridiagonal matrix
                betas.push(0.0);
                previous = None;
                depth = 0;
                if basis.len() >= effective || (pressed && basis.len() == m) {
                    // the basis spans the complement: the check below
                    // ends the run; full under the budget: the thick
                    // restart below takes the fresh direction
                    v = Vec::new();
                } else {
                    let Some(fresh) = fresh_unit(&basis, deflate, dim, &mut session.rng) else {
                        return Err(Error::NotConverged {
                            iterations: session.tally.products,
                            residual: worst,
                        });
                    };
                    v = fresh;
                }
            } else {
                betas.push(beta);
                for x in w.iter_mut() {
                    *x *= Complex::from(beta.recip());
                }
                previous = Some(v);
                v = w;
            }

            let k = basis.len();
            let full = pressed && k == m;
            let due = k >= opts.n_eigen
                && ((k.is_multiple_of(CHECK_INTERVAL) && depth >= MIN_KRYLOV)
                    || k == max_iter
                    || k >= effective
                    || full);
            // the spectrum of the projection at the last check, for the
            // thick restart
            let mut spectrum: Option<(Vec<f64>, Matrix)> = None;
            if due {
                // the boundaries where no pair is screened: the basis is
                // full, the last step broke down, or the run ends here
                let boundary = full || depth == 0 || k == max_iter || k >= effective;
                let found = if restarted {
                    let verdict = self.arrow_ritz(&basis, &alphas, &betas, &couplings, boundary)?;
                    worst = if boundary {
                        verdict.worst
                    } else {
                        worst.max(verdict.worst)
                    };
                    spectrum = Some(verdict.spectrum);
                    verdict.pairs
                } else {
                    let found = ritz(&basis, &alphas, &betas, dim, matvec, opts.n_eigen)?;
                    worst = found.residuals.iter().copied().fold(0.0, f64::max);
                    Some(found)
                };
                // a converged pair is trusted from MIN_KRYLOV vectors of
                // the current block on, before that only from a complete
                // space
                if let Some(found) = found
                    && worst <= opts.tol
                    && (depth >= MIN_KRYLOV || k >= effective)
                {
                    return Ok(counted(found, session.tally.products));
                }
            }
            if k == max_iter {
                break;
            }
            if !full {
                continue;
            }
            // the basis is full and the budget holds it down: the lowest
            // Ritz vectors are kept, the recurrence goes on from the
            // residual
            if session.tally.restarts == opts.max_restarts {
                return Err(Error::NotConverged {
                    iterations: session.tally.products,
                    residual: worst,
                });
            }
            let (thetas, y) = match spectrum.take() {
                Some(spectrum) => spectrum,
                None => {
                    let (thetas, y) = eigh(&projection(&alphas, &betas, &[]))?;
                    (thetas, y)
                }
            };
            let leaving = betas[k - 1];
            // the stage is clear: the vectors of the check and the
            // previous vector are gone; the retained Ritz vectors are
            // formed beside the old basis, then moved into its first
            // positions
            previous = None;
            let mut kept_vectors: Vec<Vec<Complex>> = Vec::with_capacity(kept);
            for i in 0..kept {
                let mut u = vec![Complex::ZERO; dim];
                for (j, b) in basis.iter().enumerate() {
                    let c = y.get(j, i);
                    for (x, &bb) in u.iter_mut().zip(b) {
                        *x += c * bb;
                    }
                }
                kept_vectors.push(u);
            }
            for (slot, u) in basis.iter_mut().zip(kept_vectors) {
                *slot = u;
            }
            basis.truncate(kept);
            alphas.clear();
            alphas.extend(thetas.iter().take(kept).copied());
            betas.clear();
            betas.resize(kept, 0.0);
            // `<v_j| A |w> = beta_m conj(s_j)`, `s_j` the component of the
            // retained Ritz vector on the last vector of the old basis;
            // zero when the last step broke down
            couplings = (0..kept)
                .map(|j| Complex::from(leaving) * y.get(k - 1, j).conj())
                .collect();
            if v.is_empty() {
                // the last step broke down: a fresh direction, its
                // coupling with the retained vectors zero, the depth
                // already reset
                let Some(fresh) = fresh_unit(&basis, deflate, dim, &mut session.rng) else {
                    return Err(Error::NotConverged {
                        iterations: session.tally.products,
                        residual: worst,
                    });
                };
                v = fresh;
            } else {
                // the residual vector, orthogonal to the retained vectors
                // once more
                project(&mut v, &basis);
                normalize(&mut v);
            }
            session.tally.restarts += 1;
            restarted = true;
        }
        Err(Error::NotConverged {
            iterations: session.tally.products,
            residual: worst,
        })
    }

    /// The wanted Ritz pairs of the basis after a thick restart, the
    /// projection of the operator an arrow over a block tridiagonal
    /// matrix: the estimated residual `beta_last |y[last]|` keeps a pair
    /// from being formed outside the `boundary` checks when it exceeds
    /// `4 * tol`; a pair formed gets its true residual by the operator
    /// and its eigendecomposition of the projection checked in place of
    /// the Sturm count.
    ///
    /// # Errors
    /// Returns `Error::NotConverged` when the eigendecomposition of the
    /// projection is not exact to `1e-12 |T|_F`, and the errors of
    /// `eigh` and of `matvec`.
    fn arrow_ritz(
        &self,
        basis: &[Vec<Complex>],
        alphas: &[f64],
        betas: &[f64],
        couplings: &[Complex],
        boundary: bool,
    ) -> Result<Verdict, Error> {
        let (dim, matvec, opts) = (self.dim, self.matvec, self.opts);
        let k = alphas.len();
        let t = projection(alphas, betas, couplings);
        let (thetas, y) = eigh(&t)?;
        let mut eigenvalues = Vec::with_capacity(opts.n_eigen);
        let mut eigenvectors = Vec::with_capacity(opts.n_eigen);
        let mut residuals = Vec::with_capacity(opts.n_eigen);
        let mut worst = 0.0f64;
        for (i, &theta) in thetas.iter().take(opts.n_eigen).enumerate() {
            let estimate = betas[k - 1] * y.get(k - 1, i).abs();
            if !boundary && estimate > 4.0 * opts.tol {
                continue;
            }
            let mut v = vec![Complex::ZERO; dim];
            for (j, b) in basis.iter().enumerate() {
                let c = y.get(j, i);
                for (x, &bb) in v.iter_mut().zip(b) {
                    *x += c * bb;
                }
            }
            let hv = matvec(&v)?;
            let residual = v
                .iter()
                .zip(&hv)
                .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            if !eigen_pair_is_exact(&t, &y, i, theta) {
                return Err(Error::NotConverged {
                    iterations: k,
                    residual,
                });
            }
            worst = worst.max(residual);
            eigenvalues.push(theta);
            eigenvectors.push(v);
            residuals.push(residual);
        }
        let pairs = (eigenvalues.len() == opts.n_eigen && worst <= opts.tol).then_some(Lanczos {
            eigenvalues,
            eigenvectors,
            residuals,
            iterations: k,
        });
        Ok(Verdict {
            pairs,
            worst,
            spectrum: (thetas, y),
        })
    }
}

/// What the check of a restarted basis found.
struct Verdict {
    /// The wanted pairs, when every one was formed with a true residual
    /// within the tolerance.
    pairs: Option<Lanczos>,

    /// The largest true residual among the pairs formed.
    worst: f64,

    /// The spectrum of the projection, for the thick restart.
    spectrum: (Vec<f64>, Matrix),
}

/// The projection of the operator on the basis: the block tridiagonal
/// matrix of the `alphas` and the `betas`, and the arrow of a thick
/// restart, `couplings[j]` between the retained Ritz vector `j` and the
/// first vector after the retained ones.
fn projection(alphas: &[f64], betas: &[f64], couplings: &[Complex]) -> Matrix {
    let k = alphas.len();
    let mut t = Matrix::zeros(k);
    for (j, &alpha) in alphas.iter().enumerate() {
        t.set(j, j, Complex::from(alpha));
        if j > 0 {
            t.set(j - 1, j, Complex::from(betas[j - 1]));
            t.set(j, j - 1, Complex::from(betas[j - 1]));
        }
    }
    let first = couplings.len();
    for (j, &c) in couplings.iter().enumerate() {
        t.set(j, first, c);
        t.set(first, j, c.conj());
    }
    t
}

/// Whether the `i`-th eigenpair of the spectrum `(thetas, y)` of `t` is
/// exact: `|t y - theta y|` at most `1e-12` of the Frobenius norm of
/// `t`.
fn eigen_pair_is_exact(t: &Matrix, y: &Matrix, i: usize, theta: f64) -> bool {
    let k = t.nrows();
    let mut norm = 0.0f64;
    let mut error = 0.0f64;
    for r in 0..k {
        let mut sum = Complex::ZERO;
        for c in 0..k {
            let entry = t.get(r, c);
            norm += entry.abs_sqr();
            sum += entry * y.get(c, i);
        }
        error += (sum - y.get(r, i) * Complex::from(theta)).abs_sqr();
    }
    error.sqrt() <= 1e-12 * norm.sqrt()
}

/// Reject an empty space and unusable options.
pub(crate) fn validate(dim: usize, opts: &LanczosOpts) -> Result<(), Error> {
    if dim == 0 {
        return Err(Error::InvalidInput(
            "lanczos: the space has the dimension 0".to_owned(),
        ));
    }
    if opts.n_eigen == 0 || opts.n_eigen > dim {
        return Err(Error::InvalidInput(format!(
            "lanczos: {} eigenpairs wanted on a space of dimension {dim}",
            opts.n_eigen
        )));
    }
    if opts.max_iter < opts.n_eigen {
        return Err(Error::InvalidInput(format!(
            "lanczos: a Krylov dimension of {} for {} eigenpairs",
            opts.max_iter, opts.n_eigen
        )));
    }
    if !(opts.tol.is_finite() && opts.tol > 0.0) {
        return Err(Error::InvalidInput(
            "lanczos: the tolerance must be positive and finite".to_owned(),
        ));
    }
    if let Some(start) = &opts.start {
        if start.len() != dim {
            return Err(Error::InvalidInput(format!(
                "lanczos: the start vector has {} elements on a space of dimension {dim}",
                start.len()
            )));
        }
        if start.iter().any(|z| !z.is_finite()) || norm(start) == 0.0 {
            return Err(Error::InvalidInput(
                "lanczos: the start vector must be finite and non-zero".to_owned(),
            ));
        }
    }
    if opts.budget == 0 {
        return Err(Error::InvalidInput(
            "lanczos: the budget must be positive".to_owned(),
        ));
    }
    if opts.max_restarts == 0 {
        return Err(Error::InvalidInput(
            "lanczos: the number of restarts must be positive".to_owned(),
        ));
    }
    if opts.block == 0 {
        return Err(Error::InvalidInput(
            "lanczos: a round of the Davidson method needs at least one vector".to_owned(),
        ));
    }
    if let Some(shard) = &opts.shard
        && (shard.count == 0 || shard.index >= shard.count)
    {
        return Err(Error::InvalidInput(format!(
            "lanczos: the shard {} of {} shards",
            shard.index, shard.count
        )));
    }
    Ok(())
}

/// The wanted Ritz pairs of the Krylov basis: the Ritz values of its
/// tridiagonal matrix ascending with their vectors and residuals.
///
/// # Errors
/// Returns the errors of the dense eigensolver and of `matvec`, and
/// `Error::NotConverged` when the Sturm count disagrees with the
/// spectrum of the tridiagonal matrix.
fn ritz(
    basis: &[Vec<Complex>],
    alphas: &[f64],
    betas: &[f64],
    dim: usize,
    matvec: &Product,
    n_eigen: usize,
) -> Result<Lanczos, Error> {
    let k = alphas.len();
    let mut t = Matrix::zeros(k);
    for (j, &alpha) in alphas.iter().enumerate() {
        t.set(j, j, Complex::from(alpha));
        if j > 0 {
            t.set(j - 1, j, Complex::from(betas[j - 1]));
            t.set(j, j - 1, Complex::from(betas[j - 1]));
        }
    }
    let (thetas, y) = eigh(&t)?;
    let mut eigenvalues = Vec::with_capacity(n_eigen);
    let mut eigenvectors = Vec::with_capacity(n_eigen);
    let mut residuals = Vec::with_capacity(n_eigen);
    for (i, &theta) in thetas.iter().take(n_eigen).enumerate() {
        let mut v = vec![Complex::ZERO; dim];
        for (j, b) in basis.iter().enumerate() {
            let c = y.get(j, i);
            for (x, &y) in v.iter_mut().zip(b) {
                *x += c * y;
            }
        }
        let hv = matvec(&v)?;
        let residual = v
            .iter()
            .zip(&hv)
            .map(|(&x, &hx)| (hx - x * Complex::from(theta)).abs_sqr())
            .sum::<f64>()
            .sqrt();
        eigenvalues.push(theta);
        eigenvectors.push(v);
        residuals.push(residual);
    }
    if !sturm_agrees(alphas, betas, &thetas) {
        return Err(Error::NotConverged {
            iterations: k,
            residual: residuals.iter().copied().fold(0.0, f64::max),
        });
    }
    Ok(Lanczos {
        eigenvalues,
        eigenvectors,
        residuals,
        iterations: k,
    })
}

/// Whether the Sturm counts of the tridiagonal matrix `(alphas,
/// betas)` agree with its spectrum `thetas`, ascending: none below the
/// first, `i + 1` below the midpoint of two values separated by more
/// than a margin, all of them below the last.
fn sturm_agrees(alphas: &[f64], betas: &[f64], thetas: &[f64]) -> bool {
    let margin = 1e-8 * thetas.iter().fold(1.0f64, |m, &theta| m.max(theta.abs()));
    sturm_count(alphas, betas, thetas[0] - margin) == 0
        && thetas.windows(2).enumerate().all(|(i, pair)| {
            pair[1] - pair[0] <= margin
                || sturm_count(alphas, betas, 0.5 * (pair[0] + pair[1])) == i + 1
        })
        && sturm_count(alphas, betas, thetas[thetas.len() - 1] + margin) == thetas.len()
}

/// Number of eigenvalues of the tridiagonal matrix `(alphas, betas)`
/// at most `sigma`, by its Sturm sequence: the sign changes of the
/// leading principal minors, counted on the ratios `q_j = (alpha_j -
/// sigma) - beta_(j-1)^2 / q_(j-1)`.
fn sturm_count(alphas: &[f64], betas: &[f64], sigma: f64) -> usize {
    let mut count = 0;
    let mut q_previous = 0.0f64;
    for (j, &alpha) in alphas.iter().enumerate() {
        let mut q = alpha - sigma;
        if j > 0 && betas[j - 1] != 0.0 {
            q -= betas[j - 1] * betas[j - 1] / q_previous;
        }
        if q == 0.0 {
            // `sigma` is an eigenvalue of a leading block: counted below
            q = -f64::MIN_POSITIVE;
        }
        if q < 0.0 {
            count += 1;
        }
        q_previous = q;
    }
    count
}

/// The inner product `a^dag b`.
pub(crate) fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.conj() * y)
        .fold(Complex::ZERO, |sum, term| sum + term)
}

/// The norm of `v`.
pub(crate) fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

/// Scale `v` to the unit norm.
pub(crate) fn normalize(v: &mut [Complex]) {
    let factor = Complex::from(norm(v).recip());
    for x in v.iter_mut() {
        *x *= factor;
    }
}

/// A pseudo-random vector of the unit norm.
pub(crate) fn random_unit(dim: usize, rng: &mut Rng) -> Vec<Complex> {
    let mut v: Vec<Complex> = (0..dim)
        .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
        .collect();
    normalize(&mut v);
    v
}

/// A pseudo-random vector of the unit norm, orthogonal to the
/// orthonormal `basis` and to the orthonormal `deflate`; `None` when no
/// direction is left.
fn fresh_unit(
    basis: &[Vec<Complex>],
    deflate: &[Vec<Complex>],
    dim: usize,
    rng: &mut Rng,
) -> Option<Vec<Complex>> {
    (0..8).find_map(|_| {
        let mut v = random_unit(dim, rng);
        if orthogonalize(&mut v, basis) <= 1e-8 {
            return None;
        }
        if !deflate.is_empty() && orthogonalize(&mut v, deflate) <= 1e-8 {
            return None;
        }
        normalize(&mut v);
        Some(v)
    })
}

/// Remove the components of the orthonormal `basis` from `v`, with the
/// Daniel-Golub-Kahan correction: a second pass when the first one
/// halves the norm. Returns the norm of the result.
pub(crate) fn orthogonalize(v: &mut [Complex], basis: &[Vec<Complex>]) -> f64 {
    let before = norm(v);
    project(v, basis);
    let mut after = norm(v);
    if after < FRAC_1_SQRT_2 * before {
        project(v, basis);
        after = norm(v);
    }
    after
}

/// Remove the components of the orthonormal `basis` from `v`: the basis
/// in blocks of `BLOCK` vectors, the components of a block those of the
/// same `v`, removed together from every coordinate in the order of the
/// block. The coordinates are taken in chunks of `CHUNK`, the partial
/// components of every chunk summed in the order of the chunks, so that
/// the result is the same whatever the threads; the chunks are shared
/// among the threads when the feature `parallel` is on and the work is
/// large.
pub(crate) fn project(v: &mut [Complex], basis: &[Vec<Complex>]) {
    for block in basis.chunks(BLOCK) {
        #[cfg(feature = "parallel")]
        if v.len().saturating_mul(block.len()) >= PARALLEL_PROJECT {
            // the chunks read once by the components and again, from the
            // cache, by the removal
            let partials: Vec<Vec<Complex>> = v
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(index, range)| components_of(block, range, index * CHUNK))
                .collect();
            let components = summed(&partials, block.len());
            v.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(index, range)| remove(range, block, &components, index * CHUNK));
            continue;
        }
        let partials: Vec<Vec<Complex>> = v
            .chunks(CHUNK)
            .enumerate()
            .map(|(index, range)| components_of(block, range, index * CHUNK))
            .collect();
        let components = summed(&partials, block.len());
        remove(v, block, &components, 0);
    }
}

/// The partial components of the vectors `block` along the coordinates
/// `first..` of `v` that `range` holds.
fn components_of(block: &[Vec<Complex>], range: &[Complex], first: usize) -> Vec<Complex> {
    block
        .iter()
        .map(|b| inner(&b[first..first + range.len()], range))
        .collect()
}

/// The components of `count` vectors, the partials of every chunk summed
/// in the order of the chunks.
fn summed(partials: &[Vec<Complex>], count: usize) -> Vec<Complex> {
    (0..count)
        .map(|i| {
            partials
                .iter()
                .map(|part| part[i])
                .fold(Complex::ZERO, |sum, term| sum + term)
        })
        .collect()
}

/// Remove the `components` of the vectors `block` from the coordinates
/// `first..` of `v`.
fn remove(v: &mut [Complex], block: &[Vec<Complex>], components: &[Complex], first: usize) {
    for (k, x) in v.iter_mut().enumerate() {
        for (&c, b) in components.iter().zip(block) {
            *x -= c * b[first + k];
        }
    }
}

/// The scale of the tridiagonal matrix at the current step.
fn scale(alpha: f64, beta: Option<&f64>) -> f64 {
    alpha.abs().max(beta.copied().unwrap_or(0.0)).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    use std::mem::size_of;

    use crate::basis::{Charge, Sector};
    use crate::linalg::Csr;

    use crate::models::{hubbard_chain, hubbard_cluster};

    use crate::testing::Rng;

    use crate::testing::hermitian;

    /// The product by the matrix `a`.
    fn product(a: Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
        move |x| {
            let mut y = vec![Complex::ZERO; a.nrows()];
            for (i, y_i) in y.iter_mut().enumerate() {
                for (j, &x_j) in x.iter().enumerate() {
                    *y_i += a.get(i, j) * x_j;
                }
            }
            Ok(y)
        }
    }

    /// The `n_eigen` lowest eigenpairs of the dense matrix `a`.
    fn dense_lowest(a: &Matrix, n_eigen: usize) -> (Vec<f64>, Vec<Vec<Complex>>) {
        let (w, v) = eigh(a).expect("eigh");
        let eigenvalues: Vec<f64> = w.iter().take(n_eigen).copied().collect();
        let eigenvectors: Vec<Vec<Complex>> = (0..n_eigen)
            .map(|i| (0..a.nrows()).map(|r| v.get(r, i)).collect())
            .collect();
        (eigenvalues, eigenvectors)
    }

    /// Assert the Lanczos eigenpairs are the lowest dense ones within
    /// `tol`, the vectors equal up to a phase, and the reported
    /// residuals are the true ones.
    fn assert_lowest(
        found: &Lanczos,
        expected: &[f64],
        vectors: &[Vec<Complex>],
        matvec: &Product,
        tol: f64,
    ) {
        assert_eq!(found.eigenvalues().len(), expected.len());
        for (i, ((&theta, v), reference)) in expected
            .iter()
            .zip(&found.eigenvectors)
            .zip(vectors)
            .enumerate()
        {
            assert!(
                (found.eigenvalues()[i] - theta).abs() <= tol,
                "eigenvalue {i}"
            );
            assert!((norm(v) - 1.0).abs() < 1e-12);
            let overlap = inner(reference, v).abs();
            assert!((overlap - 1.0).abs() < 1e-8, "vector {i}: {overlap}");
            let hv = matvec(v).expect("matvec");
            let ritz = found.eigenvalues()[i];
            let residual = v
                .iter()
                .zip(&hv)
                .map(|(&x, &hx)| (hx - x * Complex::from(ritz)).abs_sqr())
                .sum::<f64>()
                .sqrt();
            assert!(residual <= tol, "residual {i}: {residual}");
            assert!(
                (residual - found.residuals()[i]).abs() < 1e-14,
                "reported residual {i}: {} vs {residual}",
                found.residuals()[i]
            );
        }
    }

    /// The lowest Ritz pairs are the lowest dense eigenpairs of random
    /// Hermitian matrices, real and complex.
    #[test]
    fn matches_the_dense_spectrum() {
        let mut rng = Rng(17);
        for real in [true, false] {
            let a = hermitian(30, real, &mut rng);
            let matvec = product(a.clone());
            let (expected, vectors) = dense_lowest(&a, 3);
            let opts = LanczosOpts {
                n_eigen: 3,
                tol: 1e-12,
                ..Default::default()
            };
            let found = lanczos(30, &matvec, &opts).expect("lanczos");
            assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
        }
    }

    /// A converged pair is accepted from 20 Krylov vectors on, earlier
    /// only from a complete space: the eigenvector of a higher
    /// eigenvalue as the start vector, with a budget of one iteration,
    /// has a zero residual and must still not pass for the lowest pair.
    /// `deflated` finds the lowest pair of the complement of its vectors,
    /// through the restarts in the complement too: the searches of
    /// `diag(1, 2, 3)`, each one deflated by the vectors found before,
    /// give `1, 2, 3`, the last one in a complement of dimension one; on
    /// `diag(1, 1, 2)` the partner of the twofold level comes first.
    #[test]
    fn the_deflated_searches_enumerate_the_levels() {
        let opts = LanczosOpts {
            n_eigen: 1,
            max_iter: 3,
            tol: 1e-12,
            start: None,
            ..Default::default()
        };
        for (diagonal, expected) in [
            (vec![1.0, 2.0, 3.0], vec![1.0, 2.0, 3.0]),
            (vec![1.0, 1.0, 2.0], vec![1.0, 1.0, 2.0]),
        ] {
            let mut data = Vec::new();
            for (i, &e) in diagonal.iter().enumerate() {
                for j in 0..diagonal.len() {
                    data.push(if i == j {
                        Complex::from(e)
                    } else {
                        Complex::ZERO
                    });
                }
            }
            let product = product(Matrix::from_vec(3, 3, data));
            let mut known: Vec<Vec<Complex>> = Vec::new();
            for &level in &expected {
                let found = deflated(3, &product, &opts, &known).expect("search");
                assert!((found.eigenvalues()[0] - level).abs() < 1e-12);
                assert!(found.residuals()[0] <= opts.tol);
                // orthonormal to the states kept before
                let mut state = found.eigenvector(0).to_vec();
                for v in &known {
                    let overlap: Complex = state.iter().zip(v).map(|(a, b)| a.conj() * *b).sum();
                    assert!(overlap.abs() < 1e-12, "{overlap}");
                }
                orthogonalize(&mut state, &known);
                normalize(&mut state);
                known.push(state);
            }
        }
        // a wrong deflation vector, the whole space deflated and a start
        // inside the deflated subspace are refused
        let product = product(Matrix::identity(3));
        let whole: Vec<Vec<Complex>> = (0..3)
            .map(|i| {
                (0..3)
                    .map(|j| Complex::from(if i == j { 1.0 } else { 0.0 }))
                    .collect()
            })
            .collect();
        let first = vec![Complex::ONE, Complex::ZERO, Complex::ZERO];
        assert!(deflated(3, &product, &opts, &[vec![Complex::ONE; 2]]).is_err());
        assert!(deflated(3, &product, &opts, &whole).is_err());
        assert!(
            deflated(
                3,
                &product,
                &LanczosOpts {
                    start: Some(first),
                    ..opts.clone()
                },
                &[vec![Complex::ONE, Complex::ZERO, Complex::ZERO]]
            )
            .is_err()
        );
    }

    #[test]
    fn a_shallow_krylov_space_accepts_nothing() {
        let diagonal = || {
            let mut a = Matrix::zeros(2);
            a.set(0, 0, Complex::from(3.0));
            product(a)
        };
        let opts = LanczosOpts {
            n_eigen: 1,
            max_iter: 1,
            tol: 1e-10,
            start: Some(vec![Complex::ONE, Complex::ZERO]),
            ..Default::default()
        };
        let err = lanczos(2, diagonal(), &opts).expect_err("one vector is not enough");
        assert!(
            matches!(err, Error::NotConverged { iterations: 1, residual } if residual <= 1e-10),
            "{err:?}"
        );
        // the complete space of the two states is accepted at once
        let opts = LanczosOpts {
            max_iter: 2,
            ..opts
        };
        let found = lanczos(2, diagonal(), &opts).expect("the complete space");
        assert_eq!(found.eigenvalues(), [0.0]);
    }

    /// The lowest five eigenpairs of Hubbard blocks held in a sparse
    /// matrix are the dense ones, within `1e-12`.
    #[test]
    fn hubbard_blocks() {
        for (sites, n) in [(4usize, 2usize), (6, 2)] {
            let model = hubbard_chain(sites, 1.0, 4.0, 0.0).expect("model");
            let sector =
                Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let dim = sector.len();
            let csr: Csr = model
                .hamiltonian
                .transitions(&model.space, &sector, &sector, 0.0)
                .expect("table")
                .to_csr(dim, dim)
                .expect("csr");
            let matvec = |x: &[Complex]| csr.matvec(x);
            let (expected, vectors) = dense_lowest(&csr.to_dense().expect("dense"), 5);
            let opts = LanczosOpts {
                n_eigen: 5,
                tol: 1e-12,
                ..Default::default()
            };
            let found = lanczos(dim, matvec, &opts).expect("lanczos");
            assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
        }
    }

    /// A start vector in a small invariant subspace exhausts it: a
    /// fresh direction is started, and the converged eigenvector of the
    /// subspace (the eigenvalue 3) does not pass for the lowest
    /// eigenpair of the whole space.
    #[test]
    fn restarts_after_an_invariant_subspace() {
        let diagonal = [3.0, 5.0, 1.0, 7.0, 0.5, 2.0, 9.0, 4.0, 4.5, 6.0, 8.0, 3.5];
        let dim = diagonal.len();
        let matvec = |x: &[Complex]| {
            Ok(x.iter()
                .zip(diagonal)
                .map(|(&x, d)| Complex::from(d) * x)
                .collect())
        };
        let mut start = vec![Complex::ZERO; dim];
        start[0] = Complex::ONE;
        start[1] = Complex::from(0.3);
        let opts = LanczosOpts {
            n_eigen: 1,
            tol: 1e-12,
            start: Some(start),
            ..Default::default()
        };
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        assert!((found.eigenvalues()[0] - 0.5).abs() < 1e-14);
        assert!(found.iterations() > 2);
        assert!((found.eigenvector(0)[4].abs() - 1.0).abs() < 1e-10);
    }

    /// The options are JSON and come back, the start vector, the shard,
    /// the eigensolver and the block included; the options written
    /// without the budget, the restarts, the shard, the eigensolver and
    /// the block, the format before they existed, are read with their
    /// defaults.
    #[test]
    fn the_options_are_json() {
        let opts = LanczosOpts {
            n_eigen: 2,
            max_iter: 40,
            tol: 1e-8,
            start: Some(vec![Complex::ONE, Complex::I]),
            budget: 4096,
            max_restarts: 7,
            shard: Some(Shard::new(1, 3).expect("shard")),
            method: Eigensolver::Davidson,
            block: 4,
        };
        let json = serde_json::to_string(&opts).expect("serialize");
        let back: LanczosOpts = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, opts);

        let old: LanczosOpts =
            serde_json::from_str(r#"{"n_eigen":1,"max_iter":100,"tol":1e-10,"start":null}"#)
                .expect("the options without the budget, the restarts and the shard");
        assert_eq!(old.budget, DENSE_BUDGET);
        assert_eq!(old.max_restarts, DEFAULT_RESTARTS);
        assert_eq!(old.shard, None);
        assert_eq!(old.method, Eigensolver::Lanczos);
        assert_eq!(old.block, DEFAULT_BLOCK);
    }

    /// A start vector whose Krylov space closes exactly at the 20th
    /// vector: the end of a chain of 20 sites, next to an isolated
    /// level. The lowest value of the chain is converged when its block
    /// is exhausted and a fresh direction starts: it must not pass for
    /// the lowest one of the whole space before that direction is
    /// explored.
    #[test]
    fn a_closed_block_waits_for_the_fresh_direction() {
        let (chain, level) = (20usize, -10.0);
        let dim = chain + 1;
        let matvec = |x: &[Complex]| {
            let mut y = vec![Complex::ZERO; dim];
            for i in 0..chain {
                if i > 0 {
                    y[i] += x[i - 1];
                }
                if i + 1 < chain {
                    y[i] += x[i + 1];
                }
            }
            y[chain] = Complex::from(level) * x[chain];
            Ok(y)
        };
        let mut start = vec![Complex::ZERO; dim];
        start[0] = Complex::ONE;
        let opts = LanczosOpts {
            n_eigen: 1,
            tol: 1e-10,
            start: Some(start),
            ..Default::default()
        };
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        let lowest = found.eigenvalues()[0];
        assert!((lowest - level).abs() < 1e-10, "{lowest}");
    }

    /// The Sturm count is the number of dense eigenvalues below a
    /// shift, also with a repeated eigenvalue and a zero coupling.
    #[test]
    fn sturm_count_agrees_with_the_dense_eigenvalues() {
        let mut rng = Rng(23);
        for k in [1usize, 2, 3, 10, 30] {
            let alphas: Vec<f64> = (0..k).map(|_| 4.0 * rng.next() - 2.0).collect();
            let betas: Vec<f64> = (0..k.saturating_sub(1)).map(|_| rng.next()).collect();
            let mut t = Matrix::zeros(k);
            for (j, &alpha) in alphas.iter().enumerate() {
                t.set(j, j, Complex::from(alpha));
                if j > 0 {
                    t.set(j - 1, j, Complex::from(betas[j - 1]));
                    t.set(j, j - 1, Complex::from(betas[j - 1]));
                }
            }
            let (thetas, _) = eigh(&t).expect("eigh");
            assert!(sturm_agrees(&alphas, &betas, &thetas), "k = {k}");
        }
        // the repeated eigenvalue 1 of two decoupled blocks, counted at the shift itself
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 0.5), 0);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 1.0), 2);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 2.5), 3);
        // the eigenvalues -2, 2 and 4 of a 2 x 2 block and a 1 x 1 block
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], -3.0), 0);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 1.5), 1);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 3.0), 2);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 5.0), 3);
    }

    /// Unusable options are rejected, and a Krylov dimension too small
    /// to resolve the eigenpairs is reported as not converged.
    #[test]
    fn rejects_invalid_options_and_reports_stagnation() {
        let mut rng = Rng(5);
        let a = hermitian(30, false, &mut rng);
        let matvec = product(a);
        let mut opts = LanczosOpts::default();
        assert!(matches!(
            lanczos(0, &matvec, &opts),
            Err(Error::InvalidInput(_))
        ));
        for (n_eigen, max_iter, tol) in [
            (0usize, 300usize, 1e-10),
            (31, 300, 1e-10),
            (3, 2, 1e-10),
            (3, 300, 0.0),
        ] {
            opts = LanczosOpts {
                n_eigen,
                max_iter,
                tol,
                start: None,
                ..Default::default()
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        for start in [vec![], vec![Complex::ZERO; 30]] {
            opts = LanczosOpts {
                start: Some(start),
                ..Default::default()
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        opts = LanczosOpts {
            n_eigen: 3,
            max_iter: 3,
            ..Default::default()
        };
        match lanczos(30, &matvec, &opts) {
            Err(Error::NotConverged {
                iterations,
                residual,
            }) => {
                assert_eq!(iterations, 3);
                assert!(residual > opts.tol);
            }
            other => panic!("{other:?}"),
        }
        // a zero budget, no restart allowed and a shard built through
        // its fields beyond its list are refused
        for (budget, max_restarts) in [(0usize, DEFAULT_RESTARTS), (DENSE_BUDGET, 0usize)] {
            opts = LanczosOpts {
                budget,
                max_restarts,
                ..Default::default()
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
        for shard in [Shard { index: 0, count: 0 }, Shard { index: 3, count: 2 }] {
            opts = LanczosOpts {
                shard: Some(shard),
                ..Default::default()
            };
            assert!(matches!(
                lanczos(30, &matvec, &opts),
                Err(Error::InvalidInput(_))
            ));
        }
    }

    /// The lowest five eigenpairs of the half-filled spin-zero block
    /// of the 8-site Hubbard chain (16 spin orbitals, 4,900 states) are
    /// those of the explicit dense full spectrum, within the byte
    /// budget, within `1e-12`. Half an hour in the release profile, so
    /// run it with `cargo test --release --lib
    /// lowest_five_of_the_4900_block -- --ignored --nocapture`.
    #[test]
    #[ignore = "minutes: the dense spectrum of a 4900 x 4900 matrix"]
    fn lowest_five_of_the_4900_block() {
        let model = hubbard_chain(8, 1.0, 4.0, 0.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(4), Charge::NDown(4)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 4900);
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        let opts = LanczosOpts {
            n_eigen: 5,
            tol: 1e-12,
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let start = Instant::now();
        let found = lanczos(dim, matvec, &opts).expect("lanczos");
        eprintln!(
            "lanczos: {} iterations in {:.3} s, residuals {:?}",
            found.iterations(),
            start.elapsed().as_secs_f64(),
            found.residuals()
        );
        // the explicit dense full spectrum: the block comes from `assemble`
        // and passes the default budget of `eigh`, five dense matrices
        let dense = model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("dense");
        assert_eq!((dense.nrows(), dense.ncols()), (dim, dim));
        assert!(5 * dim * dim * size_of::<Complex>() <= 2 << 30);
        let start = Instant::now();
        let (expected, vectors) = dense_lowest(&dense, 5);
        eprintln!("dense spectrum in {:.1} s", start.elapsed().as_secs_f64());
        let matvec = |x: &[Complex]| dense_lowest_product(&dense, x);
        assert_lowest(&found, &expected, &vectors, &matvec, 1e-12);
    }

    /// The product by the dense matrix `a`.
    fn dense_lowest_product(a: &Matrix, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        let mut y = vec![Complex::ZERO; a.nrows()];
        for (i, y_i) in y.iter_mut().enumerate() {
            for (j, &x_j) in x.iter().enumerate() {
                *y_i += a.get(i, j) * x_j;
            }
        }
        Ok(y)
    }

    /// `orthogonalize` removes the components of the basis from a
    /// vector, a basis of several blocks long, and keeps the result
    /// orthogonal for a vector almost inside the span, where the second
    /// pass comes: the overlaps below `1e-13`, the norm returned the one
    /// of the result.
    #[test]
    fn a_vector_is_made_orthogonal_to_a_long_basis() {
        let (dim, count) = (100, 3 * BLOCK + 5);
        let mut rng = Rng(2026_1205);
        // an orthonormal basis: the eigenvectors of a random matrix
        let (_, vectors) = eigh(&hermitian(dim, false, &mut rng)).expect("eigh");
        let basis: Vec<Vec<Complex>> = (0..count)
            .map(|c| (0..dim).map(|r| vectors.get(r, c)).collect())
            .collect();
        let overlaps = |v: &[Complex]| {
            basis
                .iter()
                .map(|b| inner(b, v).abs())
                .fold(0.0f64, f64::max)
        };
        // a generic vector
        let mut v: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect();
        normalize(&mut v);
        let after = orthogonalize(&mut v, &basis);
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        assert!((after - norm(&v)).abs() < 1e-14);
        assert!(after > 0.1, "{after}");
        // a vector almost inside the span: the first basis vector and a
        // small part of the last one
        let mut v: Vec<Complex> = basis[0]
            .iter()
            .zip(&basis[count - 1])
            .map(|(&x, &y)| x + y.scale(1e-7))
            .collect();
        normalize(&mut v);
        let before = norm(&v);
        let after = orthogonalize(&mut v, &basis);
        assert!(after < FRAC_1_SQRT_2 * before, "the second pass is due");
        assert!(overlaps(&v) < 1e-13, "{}", overlaps(&v));
        // what is left points along the last basis vector
        assert!((inner(&basis[count - 1], &v).abs() - after).abs() < 1e-13);
    }

    /// The passes run on this thread since the last `forget`: the
    /// products and the thick restarts of each.
    fn passes() -> Vec<(usize, usize)> {
        PASSES.with(|passes| passes.borrow().clone())
    }

    /// The start vectors generated for the verification searches since
    /// the last `forget`.
    fn starts() -> usize {
        STARTS.with(Cell::get)
    }

    /// Forget the passes and the verification starts recorded so far.
    fn forget() {
        PASSES.with(|passes| passes.borrow_mut().clear());
        STARTS.with(|starts| starts.set(0));
    }

    /// A golden case: its dimension, its product, its start vector and
    /// its three lowest dense eigenvalues.
    type Case = (
        usize,
        Box<dyn Fn(&[Complex]) -> Result<Vec<Complex>, Error>>,
        Option<Vec<Complex>>,
        Vec<f64>,
    );

    /// The golden cases: a complex Hermitian matrix of order 60, a real
    /// symmetric one of order 200 and the spin-zero sector of the 4-site
    /// Hubbard chain, 70 states, with a given start vector.
    fn golden_cases() -> Vec<Case> {
        let mut rng = Rng(3);
        let a = hermitian(60, false, &mut rng);
        let (expected, _) = dense_lowest(&a, 3);
        let first: Case = (60, Box::new(product(a)), None, expected);
        let mut rng = Rng(9);
        let a = hermitian(200, true, &mut rng);
        let (expected, _) = dense_lowest(&a, 3);
        let second: Case = (200, Box::new(product(a)), None, expected);
        let model = hubbard_chain(4, 1.0, 4.0, 0.0).expect("model");
        let sector = Sector::new(&model.space, &[Charge::Sz(0)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 70);
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        let (expected, _) = dense_lowest(&csr.to_dense().expect("dense"), 3);
        let start: Vec<Complex> = (0..dim).map(|k| Complex::from((k + 1) as f64)).collect();
        let third: Case = (
            dim,
            Box::new(move |x: &[Complex]| csr.matvec(x)),
            Some(start),
            expected,
        );
        vec![first, second, third]
    }

    /// The golden values of the search without a thick restart, recorded
    /// before the thick restart was built: eigenvalues and residuals to
    /// the bit, and the iterations, for the default budget.
    #[test]
    fn the_unrestarted_search_is_unchanged_to_the_bit() {
        let bits = |values: &[f64]| -> Vec<u64> { values.iter().map(|x| x.to_bits()).collect() };
        const H60: [u64; 6] = [
            0xC016_E3CF_D973_EC24,
            0xC015_FDC5_1CE5_399F,
            0xC014_6531_6F5B_FE4F,
            0x3D03_E03D_99E4_2893,
            0x3D07_6AF2_A7CE_1457,
            0x3D3A_3394_6434_0FF7,
        ];
        const H200: [u64; 2] = [0xC01F_3820_5FAB_CEC1, 0x3DBD_F2CD_64D2_9BE0];
        const HUB4: [u64; 4] = [
            0xC004_FFE1_BBD0_378E,
            0xC001_E377_9B97_F4AD,
            0x3D45_2850_708F_A3CC,
            0x3DAC_1491_C1FF_CEB2,
        ];
        for (index, (dim, matvec, start, _)) in golden_cases().into_iter().enumerate() {
            let (n_eigen, golden, iterations): (usize, &[u64], usize) = match index {
                0 => (3, &H60, 55),
                1 => (1, &H200, 75),
                _ => (2, &HUB4, 50),
            };
            let opts = LanczosOpts {
                n_eigen,
                start,
                ..Default::default()
            };
            forget();
            let found = deflated(dim, &*matvec, &opts, &[]).expect("lanczos");
            assert_eq!(passes().len(), 1, "case {index}");
            assert_eq!(passes()[0], (iterations, 0), "case {index}");
            assert_eq!(bits(found.eigenvalues()), golden[..n_eigen], "case {index}");
            assert_eq!(bits(found.residuals()), golden[n_eigen..], "case {index}");
            assert_eq!(found.iterations(), iterations, "case {index}");
        }
    }

    /// The golden cases with one eigenpair and the budget of thirteen
    /// vectors: the basis of the main search is held at seven vectors and
    /// thick-restarts, the verification search runs with six. The
    /// eigenvalue is the dense one within `1e-9`, the residual within the
    /// tolerance, the value the one of the search without a restart within
    /// `1e-9`; the passes recorded show the restart and the verification,
    /// and the iterations are their sum.
    #[test]
    fn the_restarted_search_agrees_with_the_dense_and_the_unrestarted_one() {
        let u = |m: usize, n_eigen: usize| m + DEFAULT_RESTARTS * (m - retained(m, n_eigen));
        for (dim, matvec, start, expected) in golden_cases() {
            let opts = LanczosOpts {
                n_eigen: 1,
                start,
                budget: 13 * dim * size_of::<Complex>(),
                ..Default::default()
            };
            let plain = deflated(
                dim,
                &*matvec,
                &LanczosOpts {
                    n_eigen: 1,
                    start: opts.start.clone(),
                    ..Default::default()
                },
                &[],
            )
            .expect("plain");
            forget();
            let found = deflated(dim, &*matvec, &opts, &[]).expect("restarted");
            let recorded = passes();
            assert_eq!(recorded.len(), 2, "dimension {dim}");
            assert!(recorded[0].1 > 0, "the main search thick-restarted");
            assert_eq!(found.iterations(), recorded[0].0 + recorded[1].0);
            // `U(7)` for the main search, `U(6)` for the verification one
            assert!(found.iterations() <= u(7, 1) + u(6, 1));
            assert!((found.eigenvalues()[0] - expected[0]).abs() <= 1e-9);
            assert!(found.residuals()[0] <= opts.tol);
            assert!((found.eigenvalues()[0] - plain.eigenvalues()[0]).abs() <= 1e-9);
        }
    }

    /// Three eigenpairs of the 400-state sector of the 6-site Hubbard
    /// ring with the budget of 21 vectors: the main search holds twelve
    /// vectors and keeps six at a restart, the verification search ten
    /// and five; the three lowest eigenvalues are the dense ones.
    #[test]
    fn the_restarted_search_of_three_pairs_on_the_ring() {
        let model = hubbard_chain(6, 1.0, 4.0, 2.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 400);
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        let (expected, _) = dense_lowest(&csr.to_dense().expect("dense"), 3);
        let matvec = |x: &[Complex]| csr.matvec(x);
        let vector = dim * size_of::<Complex>();
        let opts = LanczosOpts {
            n_eigen: 3,
            budget: 21 * vector,
            ..Default::default()
        };
        assert_eq!(
            admitted(opts.budget, 0, dim, &opts, dim),
            Ok(Capacity {
                m: 12,
                kept: 6,
                pressed: true
            })
        );
        assert_eq!(
            admitted(18 * vector, 3 * vector, dim, &opts, dim),
            Ok(Capacity {
                m: 10,
                kept: 5,
                pressed: true
            })
        );
        forget();
        let found = lanczos(dim, matvec, &opts).expect("restarted");
        let recorded = passes();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].1 > 0);
        assert_eq!(found.iterations(), recorded[0].0 + recorded[1].0);
        for (x, y) in found.eigenvalues().iter().zip(&expected) {
            assert!((x - y).abs() <= 1e-9, "{x} against {y}");
        }
        assert!(found.residuals().iter().all(|&r| r <= opts.tol));
    }

    /// A space of one state with one eigenpair works with the five
    /// vectors the first rule needs, and is refused with four: the second
    /// rule leaves a basis of one vector, below the smallest one. A space
    /// smaller than that smallest basis works with the default budget.
    #[test]
    fn the_smallest_spaces_and_the_first_boundary() {
        let one = |x: &[Complex]| Ok(vec![Complex::from(2.0) * x[0]]);
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 5 * size_of::<Complex>(),
            ..Default::default()
        };
        let found = lanczos(1, one, &opts).expect("one state");
        assert!((found.eigenvalues()[0] - 2.0).abs() < 1e-14);
        let opts = LanczosOpts {
            budget: 4 * size_of::<Complex>(),
            ..opts
        };
        assert_eq!(
            lanczos(1, one, &opts),
            Err(Error::CapacityExceeded {
                requested: 192,
                limit: 4 * size_of::<Complex>()
            })
        );
        let a = hermitian(4, true, &mut Rng(1));
        let (expected, _) = dense_lowest(&a, 1);
        let matvec = product(a);
        let found = lanczos(4, &matvec, &LanczosOpts::default()).expect("four states");
        assert!((found.eigenvalues()[0] - expected[0]).abs() < 1e-12);
    }

    /// The trapped model of the plan: a diagonal operator of order 30
    /// whose eight lowest levels, `-1` among them, are the lowest.
    fn trap() -> Vec<f64> {
        let mut diagonal = vec![-1.0, 2.0, 2.5, 2.9, 3.0, 3.5, 4.0, 4.5, 4.9];
        diagonal.extend((0..21).map(|k| 10.0 + 1.5 * k as f64));
        diagonal
    }

    /// The product by the diagonal operator of the `entries`.
    fn diagonal_product(entries: Vec<f64>) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> {
        move |x| {
            Ok(x.iter()
                .zip(&entries)
                .map(|(&x, &d)| x * Complex::from(d))
                .collect())
        }
    }

    /// A vector of the `dim` coordinates supported on the first
    /// `support` of them, pseudo-random from the `seed`.
    fn supported(dim: usize, support: usize, seed: u64) -> Vec<Complex> {
        let mut rng = Rng(seed);
        (0..dim)
            .map(|k| {
                if k < support {
                    Complex::new(rng.next() - 0.5, rng.next() - 0.5)
                } else {
                    Complex::ZERO
                }
            })
            .collect()
    }

    /// The main pass of `deflated` alone, from the start vector
    /// `deflated` takes.
    fn main_pass(
        dim: usize,
        matvec: &Product,
        opts: &LanczosOpts,
        deflate: &[Vec<Complex>],
    ) -> Result<Found, Error> {
        let capacity = admitted(opts.budget, 0, dim, opts, dim - deflate.len())?;
        let search = Pass {
            dim,
            matvec,
            opts,
            deflate,
        };
        let mut session = Session {
            rng: super::Rng(SEED),
            tally: Tally::default(),
        };
        let start = match &opts.start {
            Some(start) => {
                let mut v = start.clone();
                normalize(&mut v);
                v
            }
            None => random_unit(dim, &mut session.rng),
        };
        pass(&search, start, capacity, &mut session)
    }

    /// The budget boundaries of the trapped model, one eigenpair and
    /// three: the admission of the main search, the admission of the
    /// verification search once the main one thick-restarted and passed,
    /// the bytes asked against the budget; no verification start, no
    /// verification product before the refusal.
    #[test]
    fn the_budget_boundaries_of_the_trapped_model() {
        let dim = 30;
        let matvec = diagonal_product(trap());
        let vector = dim * size_of::<Complex>();
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * vector,
            ..Default::default()
        };
        // the main search restarts and converges, the verification runs
        forget();
        let found = lanczos(dim, &matvec, &opts).expect("verified");
        assert!((found.eigenvalues()[0] + 1.0).abs() <= 1e-9);
        let recorded = passes();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].1 > 0);
        assert_eq!(starts(), 1);

        // one vector less, or exactly twelve: the main search holds six
        // vectors, the verification search is refused
        for budget in [13 * vector - 1, 12 * vector] {
            forget();
            let opts = LanczosOpts {
                budget,
                ..opts.clone()
            };
            let err = lanczos(dim, &matvec, &opts).expect_err("refused");
            assert_eq!(
                err,
                Error::CapacityExceeded {
                    requested: 13 * vector,
                    limit: budget
                }
            );
            let recorded = passes();
            assert_eq!(recorded.len(), 1, "the main search alone");
            assert!(recorded[0].1 > 0);
            assert_eq!(starts(), 0);
        }

        // below the smallest basis of the main search
        forget();
        let opts = LanczosOpts {
            budget: 12 * vector - 1,
            ..opts.clone()
        };
        assert_eq!(
            lanczos(dim, &matvec, &opts),
            Err(Error::CapacityExceeded {
                requested: 12 * vector,
                limit: 12 * vector - 1
            })
        );
        assert!(passes().is_empty());
        assert_eq!(starts(), 0);

        // three eigenpairs: eighteen vectors are refused before the
        // verification, twelve before the main search
        let opts = LanczosOpts {
            n_eigen: 3,
            ..opts.clone()
        };
        forget();
        let err = lanczos(
            dim,
            &matvec,
            &LanczosOpts {
                budget: 12 * vector,
                ..opts.clone()
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: 18 * vector,
                limit: 12 * vector
            }
        );
        assert!(passes().is_empty());
        forget();
        let err = lanczos(
            dim,
            &matvec,
            &LanczosOpts {
                budget: 18 * vector,
                ..opts.clone()
            },
        )
        .expect_err("refused");
        assert_eq!(
            err,
            Error::CapacityExceeded {
                requested: 21 * vector,
                limit: 18 * vector
            }
        );
        let recorded = passes();
        assert_eq!(recorded.len(), 1, "the main search alone");
        assert!(recorded[0].1 > 0);
        assert_eq!(starts(), 0);
    }

    /// A block diagonal operator: an invariant subspace on the first
    /// `inside` coordinates whose eigenvalues lie at least `0.1` above
    /// the lowest one of the complement, with that lowest one.
    fn block_diagonal(inside: usize, outside: usize, rng: &mut Rng) -> (Matrix, f64) {
        let complement = hermitian(outside, false, rng);
        let highest = eigh(&complement).expect("eigh").0[outside - 1];
        let block = hermitian(inside, false, rng);
        let lowest = eigh(&block).expect("eigh").0[0];
        let shift = highest + 0.5 - lowest;
        let dim = inside + outside;
        let mut a = Matrix::zeros(dim);
        for r in 0..dim {
            for c in 0..dim {
                let value = if r < inside && c < inside {
                    block.get(r, c)
                        + if r == c {
                            Complex::from(shift)
                        } else {
                            Complex::ZERO
                        }
                } else if r >= inside && c >= inside {
                    complement.get(r - inside, c - inside)
                } else {
                    Complex::ZERO
                };
                a.set(r, c, value);
            }
        }
        let lowest_inside = eigh(&block).expect("eigh").0[0] + shift;
        (a, lowest_inside)
    }

    /// A start vector inside an invariant subspace of more dimensions
    /// than the basis holds: the main search stays in it, the
    /// verification search finds the lowest pair of the complement.
    #[test]
    fn a_start_inside_an_invariant_subspace_is_rescued() {
        let (a, lowest_inside) = block_diagonal(8, 22, &mut Rng(51));
        let dim = a.nrows();
        let (expected, _) = dense_lowest(&a, 1);
        assert!(lowest_inside >= expected[0] + 0.1);
        let matvec = product(a);
        let opts = LanczosOpts {
            n_eigen: 1,
            start: Some(supported(dim, 8, 7)),
            budget: 13 * dim * size_of::<Complex>(),
            ..Default::default()
        };
        // the main search alone converges inside the subspace
        let main = main_pass(dim, &matvec, &opts, &[]).expect("the main search");
        assert!(main.tally.restarts > 0);
        assert!((main.found.eigenvalues()[0] - lowest_inside).abs() <= 1e-9);
        forget();
        let found = lanczos(dim, &matvec, &opts).expect("rescued");
        assert!((found.eigenvalues()[0] - expected[0]).abs() <= 1e-9);
        assert!(found.residuals()[0] <= opts.tol);
        assert!(found.iterations() >= MIN_KRYLOV);
        let recorded = passes();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].1 > 0);
    }

    /// The regression of the trapped start: the lowest level `-1` lies
    /// in an eight-dimensional invariant subspace the main basis of seven
    /// vectors never spans. Three seeds and a random start return it, the
    /// iterations those of both passes; with the default budget no thick
    /// restart happens and the count is that of the single pass.
    #[test]
    fn a_trapped_start_is_rescued_by_the_verification() {
        let dim = 30;
        let matvec = diagonal_product(trap());
        let vector = dim * size_of::<Complex>();
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * vector,
            ..Default::default()
        };
        for seed in [11u64, 22, 33] {
            let opts = LanczosOpts {
                start: Some(supported(dim, 8, seed)),
                ..opts.clone()
            };
            forget();
            let found = lanczos(dim, &matvec, &opts).expect("rescued");
            assert!((found.eigenvalues()[0] + 1.0).abs() <= 1e-9, "seed {seed}");
            assert!(found.residuals()[0] <= opts.tol, "seed {seed}");
            let recorded = passes();
            assert_eq!(recorded.len(), 2, "seed {seed}");
            assert!(recorded[0].1 > 0, "seed {seed}: the main search restarted");
            assert!(
                found.iterations() > recorded[0].0,
                "seed {seed}: the verification added its products"
            );
        }
        forget();
        let found = lanczos(dim, &matvec, &opts).expect("a random start");
        assert!((found.eigenvalues()[0] + 1.0).abs() <= 1e-9);
        assert_eq!(passes().len(), 2);

        let opts = LanczosOpts {
            budget: DENSE_BUDGET,
            ..opts.clone()
        };
        forget();
        let found = lanczos(dim, &matvec, &opts).expect("the default budget");
        assert!((found.eigenvalues()[0] + 1.0).abs() <= 1e-9);
        let recorded = passes();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].1, 0);
        assert_eq!(found.iterations(), recorded[0].0);
    }

    /// Two eigenpairs of a start trapped in a ten-dimensional invariant
    /// subspace that holds the lowest and the third lowest level, not the
    /// second: the main basis of nine vectors never spans it and gives
    /// `[-1, 2]`, the verification search with eight gives the second
    /// lowest level, `[-1, 1]` is returned.
    #[test]
    fn two_pairs_of_a_trapped_start() {
        let mut diagonal = vec![-1.0, 1.0, 2.0, 2.9, 3.0, 3.5, 4.0, 4.5, 10.0, 11.5, 13.0];
        diagonal.extend((0..19).map(|k| 14.5 + 1.5 * k as f64));
        let dim = diagonal.len();
        assert_eq!(dim, 30);
        let matvec = diagonal_product(diagonal);
        let vector = dim * size_of::<Complex>();
        // the support: the levels `-1, 2, 2.9, 3.0, 3.5, 4.0, 4.5` and
        // the three smallest above `10`, the level `1` outside
        let inside = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut rng = Rng(77);
        let mut start = vec![Complex::ZERO; dim];
        for &k in &inside {
            start[k] = Complex::new(rng.next() - 0.5, rng.next() - 0.5);
        }
        let opts = LanczosOpts {
            n_eigen: 2,
            start: Some(start),
            budget: 17 * vector,
            ..Default::default()
        };
        // `(cap, m, k) = (17, 9, 4)` for the main search, `(15, 8, 4)`
        // for the verification one
        assert_eq!(
            admitted(17 * vector, 0, dim, &opts, dim),
            Ok(Capacity {
                m: 9,
                kept: 4,
                pressed: true
            })
        );
        assert_eq!(
            admitted(15 * vector, 2 * vector, dim, &opts, dim),
            Ok(Capacity {
                m: 8,
                kept: 4,
                pressed: true
            })
        );
        let main = main_pass(dim, &matvec, &opts, &[]).expect("the main search");
        assert!(main.tally.restarts > 0);
        for (x, y) in main.found.eigenvalues().iter().zip([-1.0, 2.0]) {
            assert!((x - y).abs() <= 1e-9, "the main search gives {x}");
        }
        forget();
        let found = lanczos(dim, &matvec, &opts).expect("rescued");
        for (x, y) in found.eigenvalues().iter().zip([-1.0, 1.0]) {
            assert!((x - y).abs() <= 1e-9, "{x} is returned");
        }
        assert!(found.residuals().iter().all(|&r| r <= opts.tol));
    }

    /// A Hamiltonian built against the internal start: the first internal
    /// start vector `s` is orthogonal to `u = (conj(s_1), -conj(s_0), 0,
    /// ...)`, the lowest level `1.9` lies on `u` and the main search
    /// converges to `2.0`; the verification search, started elsewhere,
    /// gives `1.9`.
    #[test]
    fn a_hamiltonian_built_against_the_internal_start() {
        let dim = 30;
        let vector = dim * size_of::<Complex>();
        let mut diagonal = vec![2.0, 2.0, 2.5, 2.9, 3.0, 3.5, 4.0, 4.5, 4.9];
        diagonal.extend((0..21).map(|k| 10.0 + 1.5 * k as f64));
        // the first start vector the solver draws
        let mut rng = super::Rng(SEED);
        let s = random_unit(dim, &mut rng);
        let mut u = vec![Complex::ZERO; dim];
        u[0] = s[1].conj();
        u[1] = -s[0].conj();
        normalize(&mut u);
        assert!(inner(&u, &s).abs() < 1e-14);
        let matvec = |x: &[Complex]| {
            let overlap: Complex = u.iter().zip(x).map(|(&a, &b)| a.conj() * b).sum();
            Ok(x.iter()
                .zip(&diagonal)
                .zip(&u)
                .map(|((&x, &d), &uk)| x * Complex::from(d) - Complex::from(0.1) * uk * overlap)
                .collect())
        };
        // the dense spectrum: `1.9` on `u`, `2.0` beside it
        let mut dense = Matrix::zeros(dim);
        for r in 0..dim {
            for c in 0..dim {
                dense.set(r, c, u[r] * u[c].conj() * Complex::from(-0.1));
            }
            let entry = dense.get(r, r) + Complex::from(diagonal[r]);
            dense.set(r, r, entry);
        }
        let (expected, vectors) = dense_lowest(&dense, 2);
        assert!((expected[0] - 1.9).abs() < 1e-12);
        assert!((expected[1] - 2.0).abs() < 1e-9);
        assert!((inner(&vectors[0], &u).abs() - 1.0).abs() < 1e-10);
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * vector,
            ..Default::default()
        };
        let main = main_pass(dim, &matvec, &opts, &[]).expect("the main search");
        assert!(main.tally.restarts > 0);
        assert!((main.found.eigenvalues()[0] - 2.0).abs() <= 1e-9);
        forget();
        let found = lanczos(dim, matvec, &opts).expect("verified");
        assert!((found.eigenvalues()[0] - 1.9).abs() <= 1e-9);
        assert!(found.residuals()[0] <= opts.tol);
    }

    /// A doubly degenerate lowest level and a dense cluster of levels
    /// `1e-6` apart in a spectrum `1e-4` wide, random starts, one
    /// eigenpair: the true lowest value is returned; two eigenpairs of
    /// the degenerate level give two qualified orthogonal pairs or
    /// `NotConverged`, never a duplicate.
    #[test]
    fn degenerate_and_clustered_lowest_levels_are_found() {
        let dim = 30;
        let vector = dim * size_of::<Complex>();
        let doubly = |lowest: f64| {
            let mut diagonal = vec![lowest, lowest];
            diagonal.extend((0..28).map(|k| lowest + 3.0 + k as f64));
            diagonal
        };
        // the cluster of four within `3e-6`, the rest of the spectrum
        // dense above it: the lowest level is resolved from a few hundred
        // products, not from the `1e5` a spectrum of width 26 would need
        let mut cluster = vec![0.0, 1e-6, 2e-6, 3e-6];
        cluster.extend((0..26).map(|k| 5e-6 * (k + 1) as f64));
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * vector,
            ..Default::default()
        };
        for (diagonal, lowest) in [(doubly(-1.0), -1.0), (cluster, 0.0)] {
            let matvec = diagonal_product(diagonal);
            forget();
            let found = lanczos(dim, &matvec, &opts).expect("restarted");
            assert!((found.eigenvalues()[0] - lowest).abs() <= 1e-9);
            assert!(found.residuals()[0] <= opts.tol);
            assert_eq!(passes().len(), 2);
        }
        let matvec = diagonal_product(doubly(-1.0));
        let opts = LanczosOpts {
            n_eigen: 2,
            budget: 17 * vector,
            ..opts
        };
        match lanczos(dim, &matvec, &opts) {
            Ok(found) => {
                assert!(found.residuals().iter().all(|&r| r <= opts.tol));
                assert!(inner(found.eigenvector(0), found.eigenvector(1)).abs() <= 1e-8);
            }
            Err(Error::NotConverged { .. }) => {}
            other => panic!("{other:?}"),
        }
    }

    /// The limit of the depth rule, locked: the identity of order 30
    /// breaks down at every step, the depth never reaches `MIN_KRYLOV`,
    /// and the main search of six vectors ends by `NotConverged` without
    /// a verification search; the default budget holds the complete space
    /// and returns.
    #[test]
    fn the_depth_rule_leaves_the_identity_unconverged() {
        let dim = 30;
        let identity = |x: &[Complex]| Ok(x.to_vec());
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 12 * dim * size_of::<Complex>(),
            max_restarts: 3,
            ..Default::default()
        };
        forget();
        let err = lanczos(dim, identity, &opts).expect_err("every step breaks down");
        assert!(matches!(err, Error::NotConverged { .. }), "{err:?}");
        let recorded = passes();
        assert_eq!(recorded.len(), 1, "no verification search");
        assert_eq!(recorded[0].1, opts.max_restarts);
        assert_eq!(starts(), 0);
        let opts = LanczosOpts {
            budget: DENSE_BUDGET,
            ..opts
        };
        let found = lanczos(dim, identity, &opts).expect("the complete space");
        assert!((found.eigenvalues()[0] - 1.0).abs() < 1e-12);
    }

    /// Two disconnected triangular Hubbard rings with one electron each:
    /// the ground level of the `(1 up, 1 down)` sector is doubly
    /// degenerate, and the partner of the first vector comes from a
    /// search deflated by it, with the budget that thick-restarts; the
    /// verification search borrows the deflation.
    #[test]
    fn degenerate_partners_are_completed() {
        let model = hubbard_cluster(
            6,
            &[0.0; 6],
            &[
                (0, 1, -1.0),
                (1, 2, -1.0),
                (2, 0, -1.0),
                (3, 4, -1.0),
                (4, 5, -1.0),
                (5, 3, -1.0),
            ],
            &[4.0; 6],
            0.0,
        )
        .expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(1), Charge::NDown(1)]).expect("sector");
        let dim = sector.len();
        assert_eq!(dim, 36);
        let dense = model
            .hamiltonian
            .assemble(&model.space, &sector, &sector, 0.0)
            .expect("dense");
        let (levels, _) = eigh(&dense).expect("eigh");
        assert!((levels[0] + 4.0).abs() < 1e-10, "{}", levels[0]);
        assert!((levels[1] + 4.0).abs() < 1e-10, "{}", levels[1]);
        assert!(levels[2] > levels[1] + 1e-6, "exactly doubly degenerate");
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        let matvec = |x: &[Complex]| csr.matvec(x);
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * dim * size_of::<Complex>(),
            ..Default::default()
        };
        let first = lanczos(dim, matvec, &opts).expect("the first partner");
        assert!((first.eigenvalues()[0] + 4.0).abs() < 1e-10);
        let known = first.eigenvector(0).to_vec();
        forget();
        let second =
            deflated(dim, matvec, &opts, std::slice::from_ref(&known)).expect("the second partner");
        assert!((second.eigenvalues()[0] - first.eigenvalues()[0]).abs() <= 1e-10);
        assert!(second.residuals()[0] <= opts.tol);
        assert!(inner(second.eigenvector(0), &known).abs() < 1e-10);
        let recorded = passes();
        assert_eq!(recorded.len(), 2);
        assert!(recorded.iter().all(|&(_, restarts)| restarts > 0));
    }

    /// A single thick restart allowed where more are needed: the search
    /// ends by `NotConverged`, the products counted.
    #[test]
    fn too_few_restarts_report_stagnation() {
        let dim = 30;
        let matvec = diagonal_product(trap());
        let opts = LanczosOpts {
            n_eigen: 1,
            budget: 13 * dim * size_of::<Complex>(),
            max_restarts: 1,
            ..Default::default()
        };
        match lanczos(dim, &matvec, &opts) {
            Err(Error::NotConverged { iterations, .. }) => assert!(iterations > 0),
            other => panic!("{other:?}"),
        }
    }

    /// `budget_capacity` gives the largest basis whose restart fits the
    /// capacity, and the first rule applies up to the capacity that
    /// holds the Krylov dimension asked for with its check.
    #[test]
    fn the_budget_capacity_tables() {
        for (cap, n_eigen, expected) in [
            (0usize, 1usize, 0usize),
            (3, 1, 0),
            (4, 1, 1),
            (11, 1, 5),
            (12, 1, 6),
            (13, 1, 7),
            (100, 1, 93),
            (15, 2, 8),
            (17, 2, 9),
            (100, 2, 91),
            (15, 3, 8),
            (18, 3, 10),
            (21, 3, 12),
            (100, 3, 89),
        ] {
            let m = budget_capacity(cap, n_eigen);
            assert_eq!(m, expected, "cap {cap} for {n_eigen} eigenpairs");
            if m > 0 || cap >= 3 {
                assert!(m + retained(m, n_eigen) + 3 <= cap, "cap {cap}: {m} fits");
            }
            assert!(
                m + 1 + retained(m + 1, n_eigen) + 3 > cap,
                "cap {cap}: {} would fit too",
                m + 1
            );
        }
        // the boundary of the two rules: twenty vectors asked for, one
        // eigenpair, twenty-four vectors held
        let dim = 30;
        let vector = dim * size_of::<Complex>();
        let opts = LanczosOpts {
            n_eigen: 1,
            max_iter: 20,
            ..Default::default()
        };
        assert_eq!(
            admitted(24 * vector, 0, dim, &opts, dim),
            Ok(Capacity {
                m: 20,
                kept: 4,
                pressed: false
            })
        );
        assert_eq!(
            admitted(24 * vector - 1, 0, dim, &opts, dim),
            Ok(Capacity {
                m: 16,
                kept: 4,
                pressed: true
            })
        );
    }
}
