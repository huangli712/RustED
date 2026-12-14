//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/sampling.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the start vectors of the dynamical correlation functions and what
//           each of them adds to the traces
//

use std::mem::size_of;

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::lineshape::Broadening;
use crate::ops::Expr;

use crate::budget::EIGH_COPIES;

use crate::budget::dense;
use crate::iterative::tridiagonalize;
use crate::lineshape::line;
use crate::vector::inner;

use super::Held;
use super::dynamics::{Call, Lines, Sample, Spectrum};
use super::jump::{Jump, Place, Places};

use super::admission::{admitted, counted};
use super::continued::{lines_bytes, spectrum};
use super::jump::{cached, jump_of};
use super::{gaussian_start, over, uncountable};

/// The spectrum of every state of `states`, in their order with its
/// energy: each state is in the block at its position of the `blocks`,
/// `v = a|n>` is taken where `a` maps that block and, when `raised` is
/// given, `w = raised|n>` where it maps the block. A state whose images
/// vanish, or fall in different blocks, adds nothing.
///
/// # Errors
///
/// Returns the errors of the allowances of the call, of `jump_of`, of the
/// places of the blocks, of `Jump::apply` and of `spectrum`.
pub(crate) fn spectra(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    raised: Option<&Expr>,
    states: &[(usize, Vec<Complex>, f64)],
) -> Result<Vec<Spectrum>, Error> {
    let (caller, limits) = (call.caller, call.limits);
    let mut held = Held::default();
    let mut places = Places::new(blocks);
    let mut within: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut across: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut found = Vec::with_capacity(states.len());
    let nothing = || Spectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    for (b, state, energy) in states {
        let (b, energy) = (*b, *energy);
        let (peak, resident) = held.allowances(limits)?;
        let jump = cached(&mut within, b, &mut held, || {
            jump_of(caller, call.space, blocks, b, a, peak, resident)
        })?;
        let Some(to) = jump.target(b) else {
            found.push(nothing());
            continue;
        };
        let lift = match raised {
            None => None,
            Some(raised) => {
                let (peak, resident) = held.allowances(limits)?;
                Some(cached(&mut across, b, &mut held, || {
                    jump_of(caller, call.space, blocks, b, raised, peak, resident)
                })?)
            }
        };
        // the two images must live in the same block: in different
        // blocks the correlation function is zero
        if lift.is_some_and(|lift| lift.target(b) != Some(to)) {
            found.push(nothing());
            continue;
        }
        // the source block needs its Hamiltonian to lift its vectors
        // only when it is no Fock sector
        let lifted = !matches!(blocks[b], BlockBasis::Fock(_));
        if lifted {
            places.ensure(call, b, &mut held)?;
        }
        places.ensure(call, to, &mut held)?;
        let source = if lifted {
            Some(places.at(b, limits.total)?)
        } else {
            None
        };
        let target = places.at(to, limits.total)?;
        let v = jump.apply(caller, state, source, target)?;
        let w = match lift {
            None => None,
            Some(lift) => Some(lift.apply(caller, state, source, target)?),
        };
        found.push(spectrum(call, target, &v, w.as_deref(), energy)?);
    }
    Ok(found)
}

/// What the start vector number `i` of the block `b` adds, for the
/// operator `jump` from the block with its Hamiltonian (`source`) into
/// `target`: two Krylov spaces, that of the start vector and that of its
/// image under the operator, give the numerators and the denominators
/// of the finite-temperature Lanczos method in its spectral form.
///
/// # Errors
///
/// Returns the errors of the two tridiagonalizations, of their
/// eigendecompositions and of `Jump::apply`.
pub(super) fn sample(
    call: &Call<'_>,
    seed: u64,
    b: usize,
    i: usize,
    source: &Place<'_>,
    jump: &Jump<'_>,
    target: Option<&Place<'_>>,
) -> Result<Lines, Error> {
    let opts = call.opts;
    let lifted = !matches!(source.basis, BlockBasis::Fock(_));
    let dim = source.basis.len();
    let krylov = opts.krylov.min(dim);
    let start = gaussian_start(seed, b, i, dim, &[]);
    let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
    let first = tridiagonalize(dim, &matvec, &start, krylov)?;
    let (eps, vectors) = first.eigen()?;
    let shift = eps[0];
    // the Boltzmann factors of the Ritz states of the start vector at
    // every inverse temperature, `e^{-beta (eps_i - shift)}`, and their
    // weights `|<r|i>|^2` in the partition function of the start vector
    let weights: Vec<Vec<f64>> = call
        .betas
        .iter()
        .map(|&beta| {
            (0..eps.len())
                .map(|k| (-beta * (eps[k] - shift)).exp())
                .collect()
        })
        .collect();
    let populations: Vec<f64> = (0..eps.len())
        .map(|k| vectors.get(0, k).abs_sqr())
        .collect();
    // the amplitude of every pair of Ritz states of the two spaces and
    // the transition between them
    let spectral = match target {
        // the operator maps the block to nothing: the denominators alone
        None => None,
        Some(target) => {
            let v = jump.apply(call.caller, &start, lifted.then_some(source), target)?;
            let norm = inner(&v, &v).re.sqrt();
            if norm == 0.0 {
                None
            } else {
                let wide = opts.krylov.min(target.basis.len());
                let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
                let second = tridiagonalize(target.basis.len(), &matvec, &v, wide)?;
                // the image may lie in an invariant subspace: its Krylov
                // space ends before the `wide` vectors asked for
                let wide = second.basis().len();
                let (tilde, rotated) = second.eigen()?;
                // the overlap matrix `Q~^dag a Q`
                let mut overlap = Matrix::zeros_shape(wide, first.basis().len());
                for (k, q) in first.basis().iter().enumerate() {
                    let y = jump.apply(call.caller, q, lifted.then_some(source), target)?;
                    for (j, qt) in second.basis().iter().enumerate() {
                        overlap.set(j, k, inner(qt, &y));
                    }
                }
                // `<j~|a|i>` in the coordinates of the Ritz states
                let link = rotated.adjoint().matmul(&overlap).matmul(vectors);
                let mut amplitudes = vec![0.0; first.basis().len() * wide];
                let mut transitions = vec![0.0; first.basis().len() * wide];
                for k in 0..first.basis().len() {
                    for j in 0..wide {
                        // `Re[ <r|i> <i|a^dag|j~> <j~| a r> ]`
                        amplitudes[k * wide + j] = (vectors.get(0, k)
                            * link.get(j, k).conj()
                            * Complex::from(rotated.get(0, j).re * norm))
                        .re;
                        transitions[k * wide + j] = tilde[j] - eps[k];
                    }
                }
                Some((amplitudes, transitions, wide))
            }
        }
    };
    let lorentz = |x: f64| line(Broadening::Lorentzian(opts.broadening), x);
    let width = call.omega.len();
    let mut rows = Vec::with_capacity(weights.len());
    for weights in &weights {
        let mut row = vec![0.0; width + 2];
        for (k, &boltzmann) in weights.iter().enumerate() {
            // the numerators: a line of the amplitude times the Boltzmann
            // factor at every transition, and their sum
            if let Some((amplitudes, transitions, wide)) = &spectral {
                for j in 0..*wide {
                    let value = boltzmann * amplitudes[k * wide + j];
                    if value == 0.0 {
                        continue;
                    }
                    let transition = transitions[k * wide + j];
                    for (x, &omega) in row[..width].iter_mut().zip(call.omega) {
                        *x += value * lorentz(omega - transition);
                    }
                    row[width] += value;
                }
            }
            // the denominator
            row[width + 1] += boltzmann * populations[k];
        }
        rows.push(row);
    }
    Ok(Lines { shift, rows })
}

/// The start vectors of the block `b` at the numbers `numbers` of the
/// `blocks`, taken one sample at a time or as many at a time as the
/// budget holds: the operators built within what the call holds
/// (`held`), the two bases of a sample admitted before they are built.
///
/// # Errors
///
/// Returns the errors of the places of the blocks, of `jump_of`, of `counted`,
/// of `admitted`, of `held.admit` and of `over`.
fn sample_block(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    b: usize,
    a: &Expr,
    numbers: &[usize],
    held: &mut Held,
) -> Result<Vec<Lines>, Error> {
    let (caller, opts, limits) = (call.caller, call.opts, call.limits);
    let mut places = Places::new(blocks);
    places.ensure(call, b, held)?;
    // where `a` maps the block
    let (peak, resident) = held.allowances(limits)?;
    let jump = jump_of(caller, call.space, blocks, b, a, peak, resident)?;
    held.resident += jump.bytes();
    let target = jump.target(b);
    // the bases of one sample: one on the source block and, unless the
    // operator maps it to nothing, one on the block it maps it into
    let dim = blocks[b].len();
    let krylov = opts.krylov.min(dim);
    let mut bases = vec![(krylov, dim)];
    let mut small = dense(krylov, krylov, EIGH_COPIES + 1);
    let mut lifted = places
        .at(b, limits.total)?
        .hamiltonian
        .lifted_bytes()
        .unwrap_or(0);
    if let Some(to) = target {
        places.ensure(call, to, held)?;
        let wide = opts.krylov.min(blocks[to].len());
        bases.push((wide, blocks[to].len()));
        // the second eigendecomposition, the overlap matrix, its two
        // products and the amplitudes with the transitions
        let squared = counted(limits.total, wide.checked_mul(wide))?;
        let products = counted(limits.total, squared.checked_add(4 * wide * krylov))?
            .checked_mul(size_of::<Complex>())
            .ok_or(uncountable(limits.total))?;
        small = counted(
            limits.total,
            dense(wide, wide, EIGH_COPIES + 1).checked_add(products),
        )?;
        lifted = lifted.saturating_add(
            places
                .at(to, limits.total)?
                .hamiltonian
                .lifted_bytes()
                .unwrap_or(0),
        );
    }
    let peak = admitted(call, &bases, small, lifted)?;
    let records = lines_bytes(call.omega.len(), call.betas.len())
        .and_then(|per| per.checked_mul(numbers.len()))
        .ok_or(uncountable(limits.total))?;
    let at_once = held.admit(records, peak, opts.budget, limits)?;
    let source = places.at(b, limits.total)?;
    let place = target.map(|to| places.at(to, limits.total)).transpose()?;
    let one = |n: usize| sample(call, opts.seed, b, numbers[n], source, &jump, place);
    // the product of the rows of a block takes the threads: one start
    // vector at a time, outside the pools of `over`
    let taken = if source.hamiltonian.rows_parallel()
        || place.is_some_and(|place| place.hamiltonian.rows_parallel())
    {
        (0..numbers.len())
            .map(one)
            .collect::<Result<Vec<_>, Error>>()?
    } else {
        over(numbers.len(), at_once, one)?
    };
    held.kept += records;
    held.resident -= jump.bytes() + places.bytes();
    Ok(taken)
}

/// The start vectors of every non-empty block the `keep` names, in the
/// order of the blocks and of their numbers.
///
/// # Errors
///
/// Returns `Error::CapacityExceeded` through `uncountable` for a count of
/// samples no `usize` can hold, and the errors of `sample_block`.
pub(crate) fn take_blocks(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    keep: impl Fn(usize, usize) -> bool,
) -> Result<Vec<Sample>, Error> {
    let count = blocks.iter().filter(|basis| !basis.is_empty()).count();
    let mut held = Held {
        kept: size_of::<Sample>()
            .checked_mul(count)
            .and_then(|n| n.checked_mul(call.opts.samples))
            .ok_or(uncountable(call.limits.total))?,
        ..Held::default()
    };
    let mut samples = Vec::new();
    for (b, basis) in blocks.iter().enumerate() {
        if basis.is_empty() {
            continue;
        }
        let numbers: Vec<usize> = (0..call.opts.samples).filter(|i| keep(b, *i)).collect();
        if numbers.is_empty() {
            continue;
        }
        let lines = sample_block(call, blocks, b, a, &numbers, &mut held)?;
        samples.extend(
            numbers
                .into_iter()
                .zip(lines)
                .map(|(i, lines)| Sample { b, i, lines }),
        );
    }
    Ok(samples)
}
