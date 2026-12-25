//
// Project : RustED (风荷)
// File    : src/sampling/continued.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the continued fraction of a diagonal Krylov spectrum and its
//           terminator
//

use std::f64::consts::PI;
use std::mem::size_of;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::error::Error;
use crate::lineshape::Broadening;

use crate::budget::EIGH_COPIES;

use crate::budget::dense;
use crate::krylov::tridiagonalize;
use crate::lineshape::line;

use crate::sampling::jump::Place;
use crate::sampling::{Call, DynamicsTerminator, Lines, Spectrum};

use crate::sampling::checks::admitted;

/// The bytes one start vector adds to the records kept for the
/// reduction: its rows, the real ones and the imaginary ones, and their
/// slots.
pub(crate) fn lines_bytes(omega: usize, betas: usize) -> Option<usize> {
    omega
        .checked_add(2)?
        .checked_mul(16)?
        .checked_add(2 * size_of::<Vec<f64>>())?
        .checked_mul(betas)?
        .checked_add(size_of::<Lines>())
}

/// The square root of `z` in the right half-plane, the principal one.
pub(super) fn principal(z: Complex) -> Complex {
    let r = z.abs();
    let re = ((r + z.re) / 2.0).max(0.0).sqrt();
    let im = ((r - z.re) / 2.0).max(0.0).sqrt();
    Complex::new(re, if z.im < 0.0 { -im } else { im })
}

/// The centre and the coupling of the square-root terminator: the means
/// of the diagonal elements and of the non-zero couplings of the last
/// quarter of the Jacobi matrix, of all of them below four levels;
/// `None` when every coupling there is zero, an invariant subspace.
pub(super) fn effective(alphas: &[f64], betas: &[f64]) -> Option<(f64, f64)> {
    let n = alphas.len();
    let from = if n < 4 { 0 } else { n - n.div_ceil(4) };
    let couplings: Vec<f64> = betas[from..]
        .iter()
        .copied()
        .filter(|&beta| beta != 0.0)
        .collect();
    if couplings.is_empty() {
        return None;
    }
    let centre = alphas[from..].iter().sum::<f64>() / (n - from) as f64;
    let coupling = couplings.iter().sum::<f64>() / couplings.len() as f64;
    Some((centre, coupling))
}

/// The continued fraction of the Jacobi matrix of a Krylov space,
/// `G(z) = |v|^2 / (z - a_0 - b_1^2 / (z - a_1 - ... - b_{N-1}^2 /
/// (z - a_{N-1} - b_inf^2 t(z))))`, closed by the `terminator`: with
/// `t(z) = 2 / (E + d)`, `E = z - a_inf` and `d` the product of the
/// principal square roots of `E - 2 b_inf` and `E + 2 b_inf`, the branch
/// continued from the positive infinity; with no terminator at all for
/// `DynamicsTerminator::Open`. The spectrum is `-(1 / pi) Im G(omega + i eta)`.
pub(super) fn continued(
    alphas: &[f64],
    betas: &[f64],
    weight: f64,
    z: Complex,
    terminator: DynamicsTerminator,
) -> Complex {
    let Some((&last, before)) = alphas.split_last() else {
        return Complex::ZERO;
    };
    let tail = match terminator {
        DynamicsTerminator::Open => Complex::ZERO,
        DynamicsTerminator::SquareRoot => match effective(alphas, betas) {
            None => Complex::ZERO,
            Some((centre, coupling)) => {
                let e = z - Complex::from(centre);
                let wide = Complex::from(2.0 * coupling);
                let d = principal(e - wide) * principal(e + wide);
                Complex::from(2.0 * coupling * coupling) / (e + d)
            }
        },
    };
    let mut denominator = z - Complex::from(last) - tail;
    for (&alpha, &beta) in before.iter().zip(betas).rev() {
        denominator = z - Complex::from(alpha) - Complex::from(beta * beta) / denominator;
    }
    Complex::from(weight) / denominator
}

/// The spectrum of the state of energy `energy` whose `v` and `w` are
/// taken in the block of `target`: from the Krylov space of `v` under
/// the Hamiltonian of that block. Without `w` it is the diagonal one,
/// `<v| L(omega - (H - E_n)) |v>`, `L` the line shape of the engine, from
/// the spectral measure of `v` or from its continued fraction closed by
/// the terminator, the Lorentzian alone then; with `w` the cross one,
/// `<w| L(omega - (H - E_n)) |v>`, from the lines of the Ritz states
/// between `w` and `v`. A vector `v` that is zero gives nothing.
///
/// # Errors
///
/// Returns the errors of `admitted`, of `tridiagonalize`, of the spectral
/// measure and of the eigendecomposition of the Krylov space, and
/// `Error::InvalidInput` for a square-root terminator with a line shape
/// that is not Lorentzian.
pub(super) fn spectrum(
    call: &Call<'_>,
    target: &Place<'_>,
    v: &[Complex],
    w: Option<&[Complex]>,
    energy: f64,
) -> Result<Spectrum, Error> {
    let opts = call.opts;
    let dim = target.basis.len();
    let weight = Complex::from(slice_dotc(v, v).re.max(0.0));
    let nothing = || Spectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    if weight.re == 0.0 {
        return Ok(nothing());
    }
    let krylov = opts.krylov.min(dim);
    // the basis, its small dense problem and the working vectors:
    // admitted before anything large is allocated
    admitted(
        call,
        &[(krylov, dim)],
        dense(krylov, krylov, EIGH_COPIES + 1),
        target.hamiltonian.lifted_bytes().unwrap_or(0),
    )?;
    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
    let space = tridiagonalize(dim, &matvec, v, krylov)?;
    // the line shape of the engine on `x`
    let line_at = |x: f64| line(opts.broadening, x);
    let value: Vec<Complex> = match w {
        // the diagonal case
        None => match opts.terminator {
            DynamicsTerminator::Open => {
                let (theta, weights) = space.spectral_measure()?;
                call.omega
                    .iter()
                    .map(|&omega| {
                        Complex::from(
                            theta
                                .iter()
                                .zip(&weights)
                                .map(|(&theta, &mass)| mass * line_at(omega - (theta - energy)))
                                .sum::<f64>(),
                        )
                    })
                    .collect()
            }
            DynamicsTerminator::SquareRoot => {
                // the fraction is taken at the complex energy: its line is
                // the Lorentzian alone
                let Broadening::Lorentzian(eta) = opts.broadening else {
                    return Err(Error::InvalidInput(format!(
                        "{}: the square-root terminator broadens Lorentzian, the fraction being taken at the complex energy",
                        call.caller
                    )));
                };
                call.omega
                    .iter()
                    .map(|&omega| {
                        let z = Complex::new(omega + energy, eta);
                        let g = continued(
                            space.alphas(),
                            space.betas(),
                            weight.re,
                            z,
                            DynamicsTerminator::SquareRoot,
                        );
                        Complex::from(-g.im / PI)
                    })
                    .collect()
            }
        },
        // the cross case: the lines of the Ritz states between `w` and `v`
        Some(w) => {
            let (theta, vectors) = space.eigen()?;
            // `w` on the basis of `v`, then on the Ritz vectors
            let on_basis: Vec<Complex> = space.basis().iter().map(|q| slice_dotc(q, w)).collect();
            let on_ritz: Vec<Complex> = (0..theta.len())
                .map(|j| {
                    on_basis
                        .iter()
                        .enumerate()
                        .map(|(k, &p)| p * vectors.get(k, j))
                        .sum()
                })
                .collect();
            let start = space.norm();
            // `<j|v>` lies in the first basis vector alone
            let strengths: Vec<Complex> = (0..theta.len())
                .map(|j| start * vectors.get(0, j) * on_ritz[j].conj())
                .collect();
            call.omega
                .iter()
                .map(|&omega| {
                    strengths
                        .iter()
                        .zip(theta.iter())
                        .map(|(&strength, &theta)| {
                            strength.scale(line_at(omega - (theta - energy)))
                        })
                        .sum()
                })
                .collect()
        }
    };
    Ok(Spectrum {
        value,
        weight: match w {
            None => weight,
            Some(w) => slice_dotc(w, v),
        },
    })
}
