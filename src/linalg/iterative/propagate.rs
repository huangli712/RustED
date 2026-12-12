//
// Project : RustED (风荷)
// File    : src/linalg/iterative/propagate.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the action of the real-time exponential e^{-iHt} on a vector
//           by the Lanczos recurrence without a basis, with a certificate
//           of the error of the result
//

use std::mem::size_of;

use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Product;

use crate::capacity::DENSE_BUDGET;

use crate::capacity::ensure;
use crate::linalg::norm;
use crate::linalg::tridiagonalize_free;

/// The numbers of Krylov vectors tried in turn when `krylov` is `0`.
const LADDER: [usize; 5] = [16, 32, 64, 128, 256];

/// The vectors of the space alive beside the outputs: the three of the
/// recurrence and the one the product returns.
const WORKING: usize = 4;

/// The number of the pieces of `[0, T]` on which the bound of the error
/// is formed.
const PIECES: usize = 256;

/// The largest number of terms of a series summed on a piece.
const TERMS: usize = 1 << 20;

/// One tridiagonalization of `m` vectors and what it gives, before the
/// acceptance is judged.
struct Attempt {
    /// The approximation of `e^{-iHt} v` at every time, in the order of
    /// the times.
    vectors: Vec<Vec<Complex>>,

    /// The bound of the error at every time over `|v|`, the quantity
    /// judged: the coupling leaving the basis and the margin of the
    /// rounding.
    estimates: Vec<f64>,

    /// The number of vectors the recursion took.
    iterations: usize,

    /// The largest difference of the norm of a vector from `|v|`.
    norm_error: f64,
}

impl Attempt {
    /// The bound of the error at the worst time over `|v|`.
    fn defect(&self) -> f64 {
        self.estimates.iter().copied().fold(0.0, f64::max)
    }
}

/// The options of the propagator.
#[derive(Clone, Copy, Debug)]
pub struct PropagatorOpts {
    /// The largest number of Krylov vectors, the dimension of the space
    /// at most. `0` leaves it to the certificate: the basis is tried
    /// with `16`, `32`, `64`, `128` and `256` vectors and the first one
    /// whose result is certified is kept. A positive number is used as
    /// it is, never enlarged.
    pub krylov: usize,

    /// The relative error the result is certified to: the difference
    /// `|e^{-iHt} v - psi(t)|` is at most this many times `|v|` at
    /// every time. The certificate carries a rounding margin that grows
    /// with the number of vectors, with `|t|` and with the width of the
    /// spectrum: with `krylov` left to the certificate, a call whose
    /// `|t|` times the width of the spectrum is above `2.2` is certified
    /// on the default tolerance with `16` vectors alone, and ends in
    /// `Error::NotConverged` unless the tolerance is larger.
    pub tolerance: f64,

    /// The bytes the outputs and the vectors of the recurrence may
    /// take: one vector of `dim` complex numbers, `16 dim` bytes, per
    /// time and per vector of the recurrence.
    pub budget: usize,
}

impl Default for PropagatorOpts {
    /// A `krylov` of `0`, a `tolerance` of `1e-12` and the
    /// `DENSE_BUDGET`.
    fn default() -> Self {
        PropagatorOpts {
            krylov: 0,
            tolerance: 1e-12,
            budget: DENSE_BUDGET,
        }
    }
}

/// `e^{-iHt} v` for every `t` of `times`, with its certificate.
#[derive(Clone, Debug)]
pub struct Propagated {
    /// `e^{-iHt} v` for every `t` of `times`, in their order.
    pub vectors: Vec<Vec<Complex>>,

    /// The number of Krylov vectors of the attempt kept, the dimension
    /// of the space at most.
    pub iterations: usize,

    /// The bound of the error at the worst time over `|v|`:
    /// `|e^{-iHt} v - vectors[k]|` is at most `defect |v|` for every
    /// `k`.
    pub defect: f64,

    /// The largest difference of the norm of an output from `|v|`, a
    /// diagnostic alone: the approximation keeps the norm at every
    /// dimension of the basis, so the quantity says nothing of the
    /// error. It grows when the recurrence loses the orthogonality of
    /// its vectors.
    pub norm_error: f64,
}

impl From<Attempt> for Propagated {
    /// The attempt as the result of the propagation: its defect, the
    /// bound of the error at the worst time over `|v|`, with its vectors,
    /// its number of vectors and its norm error.
    fn from(found: Attempt) -> Propagated {
        let defect = found.defect();
        Propagated {
            vectors: found.vectors,
            iterations: found.iterations,
            defect,
            norm_error: found.norm_error,
        }
    }
}

/// `e^{-iHt} v` for every `t` of `times`, in their order: `H` a
/// Hermitian operator on the space of the dimension `dim`, given by its
/// product `matvec(x) = H x`. The start vector is tridiagonalized once
/// by the three-term recurrence, without keeping the basis, and a
/// second pass of the same recurrence expands every result; all the
/// times share the two passes. Three vectors of the space and one
/// output per time are alive.
///
/// A result is returned once its error is certified. The approximation
/// `psi_m(t)` of `m` vectors leaves the basis by the coupling `beta_m`,
/// `H Q_m = Q_m T_m + beta_m q_{m+1} e_m^T`, and
/// `|e^{-iHt} v - psi_m(t)|` is at most
/// `|v| [beta_m B(|t|) + 64 m eps |t| s]`: `B(T)` bounds
/// `int_0^T |e_m^T e^{-isT_m} e_1| ds`, the second term covers the
/// rounding of the `m` steps of the recurrence and the coupling a
/// breakdown drops, below `32 eps s`, with `s` the larger of `1` and of
/// the largest eigenvalue of `T_m` in absolute value. The norm of the
/// result is kept at every `m` and says nothing of the error.
///
/// With `opts.krylov` of `0` the basis is tried with `16`, `32`, `64`,
/// `128` and `256` vectors, the dimension of the space at most, and the
/// first certified one is kept; a positive `opts.krylov` is used as it
/// is, never enlarged. The margin grows with `m`, `|t|` and the
/// spectrum: a long time may be refused at the default tolerance for
/// that alone, and the caller then gives `tolerance`.
///
/// # Errors
/// Returns `Error::InvalidInput` for no time or one that is not finite,
/// a `v` that is zero, not finite or of another length than `dim`, and
/// a `tolerance` that is not finite and positive;
/// `Error::CapacityExceeded` when the outputs and the vectors of the
/// recurrence do not fit `opts.budget`, before anything is allocated;
/// `Error::NotConverged`, with the number of vectors of the last
/// attempt and the largest relative bound, when no attempt is
/// certified; the errors of the product pass on.
pub fn exp_iht<F>(
    dim: usize,
    matvec: F,
    v: &[Complex],
    times: &[f64],
    opts: &PropagatorOpts,
) -> Result<Propagated, Error>
where
    F: Fn(&[Complex]) -> Result<Vec<Complex>, Error>,
{
    if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
        return Err(Error::InvalidInput(
            "exp_iht: at least one time is needed, every one finite".to_owned(),
        ));
    }
    if v.len() != dim {
        return Err(Error::InvalidInput(format!(
            "exp_iht: the start vector has {} elements on a space of dimension {dim}",
            v.len()
        )));
    }
    if v.iter().any(|z| !z.is_finite()) || norm(v) == 0.0 {
        return Err(Error::InvalidInput(
            "exp_iht: the start vector must be finite and non-zero".to_owned(),
        ));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "exp_iht: the tolerance must be finite and positive, got {}",
            opts.tolerance
        )));
    }
    // the outputs and the vectors of the recurrence, with the
    // coordinates of the outputs on the eigenvectors of `T_m`: billed
    // before anything is allocated
    let vector = vector_bytes(dim);
    let cap = dim.min(opts.budget / vector);
    let widest = if opts.krylov == 0 {
        LADDER[LADDER.len() - 1]
    } else {
        opts.krylov
    }
    .min(cap);
    let alive = times
        .len()
        .checked_add(WORKING)
        .and_then(|n| n.checked_mul(vector))
        .and_then(|n| {
            times
                .len()
                .checked_mul(widest)
                .and_then(|n| n.checked_mul(size_of::<Complex>()))
                .and_then(|extra| n.checked_add(extra))
        })
        .unwrap_or(usize::MAX);
    ensure(alive, opts.budget)?;
    // a positive `krylov` is used as it is
    if opts.krylov > 0 {
        return certified(
            attempt(dim, &matvec, v, times, opts.krylov.min(cap))?,
            opts.tolerance,
        );
    }
    let mut m = LADDER[0].min(cap);
    loop {
        let found = attempt(dim, &matvec, v, times, m)?;
        if found.defect() <= opts.tolerance {
            return Ok(found.into());
        }
        // the space is exhausted, or the recursion broke down: a longer
        // basis gives the same vectors
        let closed = found.iterations >= cap || found.iterations < m;
        let next = LADDER.iter().find(|&&k| k > m).copied();
        if closed || next.is_none() {
            return Err(Error::NotConverged {
                iterations: found.iterations,
                residual: found.defect(),
            });
        }
        m = next.expect("a longer basis").min(cap);
    }
}

/// The bytes of one vector of the dimension `dim`.
fn vector_bytes(dim: usize) -> usize {
    dim.saturating_mul(size_of::<Complex>())
}

/// The attempt once its bound is judged against `tolerance`.
///
/// # Errors
///
/// Returns `Error::NotConverged` when the defect of the attempt is above
/// `tolerance`.
fn certified(found: Attempt, tolerance: f64) -> Result<Propagated, Error> {
    if found.defect() <= tolerance {
        Ok(found.into())
    } else {
        Err(Error::NotConverged {
            iterations: found.iterations,
            residual: found.defect(),
        })
    }
}

/// The approximation of `e^{-iHt} v` at every time from `m` vectors of
/// the basis, with the bound of its error at every time: one
/// tridiagonalization by the recurrence without a basis, one
/// eigendecomposition of `T_m`, and a second pass of the recurrence
/// that expands every time.
///
/// # Errors
/// Returns the errors of `tridiagonalize_free`, of the eigendecomposition
/// and of `expand`.
fn attempt(
    dim: usize,
    matvec: &Product,
    v: &[Complex],
    times: &[f64],
    m: usize,
) -> Result<Attempt, Error> {
    let start = norm(v);
    let tridiagonal = tridiagonalize_free(dim, matvec, v, m)?;
    let (values, vectors) = tridiagonal.eigen()?;
    let steps = values.len();
    // `|v| e^{-i t T_m} e_1` in the coordinates of the eigenvectors of
    // `T_m`, for every time
    let coordinates: Vec<Vec<Complex>> = times
        .iter()
        .map(|&t| {
            let mut coordinates = vec![Complex::ZERO; steps];
            for (i, &theta) in values.iter().enumerate() {
                let weight = Complex::new(0.0, -theta * t).exp()
                    * vectors.get(0, i).conj()
                    * Complex::from(start);
                for (j, coordinate) in coordinates.iter_mut().enumerate() {
                    *coordinate += weight * vectors.get(j, i);
                }
            }
            coordinates
        })
        .collect();
    let out = tridiagonal.expand(dim, matvec, v, &coordinates)?;
    // the certificate: `f(s) = |e_m^T e^{-i s T_m} e_1|` is the modulus
    // of `sum_i c_i e^{-i theta_i s}` with `c_i = U_{m i} conj(U_{1 i})`
    let largest = values.iter().map(|theta| theta.abs()).fold(0.0, f64::max);
    let c: Vec<Complex> = (0..steps)
        .map(|i| vectors.get(steps - 1, i) * vectors.get(0, i).conj())
        .collect();
    let terminal = tridiagonal.terminal();
    // the part of the bound that comes from the coupling leaving the
    // basis, `beta_m B(|t|)`, and the margin of the rounding of the
    // `steps` steps of the recurrence and of the coupling a breakdown
    // drops, both of the scale `s`, the larger of `1` and of the largest
    // Ritz value in absolute value
    let scale = largest.max(1.0);
    let estimates: Vec<f64> = times
        .iter()
        .map(|&t| {
            terminal * integral(&c, values, t.abs())
                + 64.0 * steps as f64 * f64::EPSILON * t.abs() * scale
        })
        .collect();
    let norm_error = out
        .iter()
        .map(|psi| (norm(psi) - start).abs())
        .fold(0.0, f64::max);
    Ok(Attempt {
        vectors: out,
        estimates,
        iterations: steps,
        norm_error,
    })
}

/// A bound of `int_0^T f(s) ds`, `f(s) = |sum_i c_i e^{-i theta_i s}`:
/// the interval in `PIECES` equal pieces and, on each, the smaller of
/// the bound of the energy and the bound of the series. One
/// Cauchy-Schwarz inequality on the whole interval is one to three
/// times looser.
fn integral(c: &[Complex], theta: &[f64], span: f64) -> f64 {
    if span == 0.0 {
        return 0.0;
    }
    let largest = theta.iter().map(|t| t.abs()).fold(0.0, f64::max);
    let h = span / PIECES as f64;
    let mut total = 0.0;
    for piece in 0..PIECES {
        let a = piece as f64 * h;
        let b = if piece + 1 == PIECES {
            span
        } else {
            (piece + 1) as f64 * h
        };
        total += by_energy(c, theta, a, b, h).min(by_series(theta.len(), largest, a, b, h));
    }
    total
}

/// `int_a^b f ds` by the Cauchy-Schwarz inequality, the root of
/// `h int_a^b f(s)^2 ds`, the square integrated in closed form:
/// `Re sum_{i j} c_i conj(c_j) h e^{-i omega (a + b) / 2}
/// sinc(omega h / 2)`, `omega = theta_i - theta_j`.
///
/// The double sum cancels: `f(0)` is zero from two vectors on and a
/// piece is short, so its terms are far larger than its result and the
/// result could round to anything. The terms are therefore summed with
/// their loss compensated, and the envelope of what is left, `16 eps h
/// (sum_i |c_i|)^2`, is added to the integral before the root. The
/// integral is also at most `h (sum_i |c_i|)^2`, `f` being at most
/// `sum_i |c_i|`.
fn by_energy(c: &[Complex], theta: &[f64], a: f64, b: f64, h: f64) -> f64 {
    let middle = 0.5 * (a + b);
    let half = 0.5 * h;
    let mut total = 0.0;
    let mut lost = 0.0;
    let mut absolute = 0.0;
    for (i, &c_i) in c.iter().enumerate() {
        absolute += c_i.abs();
        for (j, &c_j) in c.iter().enumerate().skip(i) {
            let omega = theta[i] - theta[j];
            let x = omega * half;
            let sinc = if x == 0.0 { 1.0 } else { x.sin() / x };
            let term = c_i
                * c_j.conj()
                * Complex::new((omega * middle).cos(), -(omega * middle).sin())
                * sinc;
            // a diagonal term once, a pair once more for its other order
            let real = if i == j { term.re } else { 2.0 * term.re };
            // Neumaier's sum: what the addition loses is kept apart
            let next = total + real;
            if total.abs() >= real.abs() {
                lost += (total - next) + real;
            } else {
                lost += (real - next) + total;
            }
            total = next;
        }
    }
    let square = (h * (total + lost)).max(0.0) + 16.0 * f64::EPSILON * h * absolute * absolute;
    (h * square.min(h * absolute * absolute)).sqrt()
}

/// `int_a^b f ds` from the series of the exponential, `a` and `b` the
/// ends of a piece of the width `h`: `(T^k)_{m 1}` is zero for
/// `k < m - 1` and at most `theta_max^k` in absolute value, so
/// `f(s)` is at most `sum_{k >= m - 1} (s theta_max)^k / k!` and its
/// integral is at most
///
/// `(1 / theta_max) sum_{j >= m} [(b theta_max)^j - (a theta_max)^j] / j!`.
///
/// The difference of the two ends is not formed, it would cancel and
/// could turn negative: each term is `(b theta_max)^j / j! (1 - (a / b)^j)`,
/// the terms are non-negative and their sum stops once the remainder is
/// bounded. Subnormal numbers defeat that arithmetic, a partial sum
/// that is not zero with a threshold and a next term that round to
/// zero, or a term rounded down that underestimates the bound: whatever
/// cannot be resolved gives `h`, the integral being at most that since
/// `f` is at most one. The bound has no cancellation: on a short time
/// it is far below the envelope of the bound of the energy.
fn by_series(m: usize, theta_max: f64, a: f64, b: f64, h: f64) -> f64 {
    // `f` is identically one from a single vector, whatever `T_1` is
    if m == 1 {
        return h;
    }
    if theta_max == 0.0 {
        return 0.0;
    }
    let x = b * theta_max;
    let ceiling = h * theta_max;
    if weak(x) || weak(ceiling) {
        return h;
    }
    let mut term = (m as f64 * x.ln() - ln_factorial(m)).exp();
    if weak(term) {
        return h;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut j = m;
    loop {
        // `1 - (a / b)^j`, one on the first piece
        let bracket = if a == 0.0 {
            1.0
        } else {
            -(j as f64 * (-h / b).ln_1p()).exp_m1()
        };
        let part = term * bracket;
        if weak(part) {
            return h;
        }
        sum += part;
        count += 1;
        if !sum.is_finite() {
            return h;
        }
        // `f` is at most one: the piece contributes at most `h`
        if sum >= ceiling {
            return h;
        }
        let next = term * (x / (j + 1) as f64);
        // every term to come is below this many times the last one
        let ratio = x / ((j + 1) as f64 * bracket);
        let threshold = f64::EPSILON * sum;
        if ratio < 1.0 && !weak(next) && !weak(threshold) && next <= threshold {
            let rest = next / (1.0 - ratio);
            let rounding = 64.0 * f64::EPSILON * sum * count as f64;
            return (sum + rounding + rest) / theta_max;
        }
        if j >= TERMS {
            return h;
        }
        term = next;
        if weak(term) {
            return h;
        }
        j += 1;
    }
}

/// A number the series cannot work with: zero, subnormal or not finite.
fn weak(x: f64) -> bool {
    x == 0.0 || x.is_subnormal() || !x.is_finite()
}

/// The natural logarithm of the factorial of `m`.
fn ln_factorial(m: usize) -> f64 {
    (2..=m).map(|k| (k as f64).ln()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::linalg::Matrix;
    use crate::testing::Rng;

    use crate::linalg::eigh;
    use crate::testing::hermitian;

    /// The product by the matrix `a`.
    fn product(a: &Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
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

    /// `e^{-i A t} b` by the dense spectral decomposition.
    fn dense(a: &Matrix, b: &[Complex], t: f64) -> Vec<Complex> {
        let (values, vectors) = eigh(a).expect("eigh");
        let n = a.nrows();
        let mut out = vec![Complex::ZERO; n];
        for (i, &theta) in values.iter().enumerate() {
            let overlap: Complex = (0..n)
                .map(|r| vectors.get(r, i).conj() * b[r])
                .fold(Complex::ZERO, |sum, z| sum + z);
            let weight = overlap * Complex::new(0.0, -theta * t).exp();
            for (r, x) in out.iter_mut().enumerate() {
                *x += weight * vectors.get(r, i);
            }
        }
        out
    }

    /// The error of a vector against the dense exponential at `t`: its
    /// norm, over the norm of the start vector.
    fn deviation(a: &Matrix, v: &[Complex], t: f64, psi: &[Complex]) -> f64 {
        psi.iter()
            .zip(dense(a, v, t))
            .map(|(&x, y)| (x - y).abs_sqr())
            .sum::<f64>()
            .sqrt()
            / norm(v)
    }

    /// A random Hermitian matrix whose spectrum spans exactly `width`.
    fn spread(n: usize, width: f64, rng: &mut Rng) -> Matrix {
        let a = hermitian(n, false, rng);
        let (values, _) = eigh(&a).expect("eigh");
        a.scale(Complex::from(width / (values[n - 1] - values[0])))
    }

    /// A pseudo-random vector of the unit norm.
    fn start(n: usize, rng: &mut Rng) -> Vec<Complex> {
        let mut v: Vec<Complex> = (0..n)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect();
        let factor = norm(&v).recip();
        for x in v.iter_mut() {
            *x = x.scale(factor);
        }
        v
    }

    /// The chain of `n` sites with the hopping `t`, a band of the width
    /// `2 t`, and its first site as the start vector.
    fn chain(n: usize, t: f64) -> (Matrix, Vec<Complex>) {
        let mut a = Matrix::zeros(n);
        for i in 1..n {
            a.set(i - 1, i, Complex::from(-t));
            a.set(i, i - 1, Complex::from(-t));
        }
        let mut v = vec![Complex::ZERO; n];
        v[0] = Complex::ONE;
        (a, v)
    }

    /// The eigenvalues of `T_m`, the coefficients of what leaves the
    /// basis, `c_i = U_{m i} conj(U_{1 i})`, and the coupling `beta_m`.
    fn coupling(
        dim: usize,
        matvec: &Product,
        v: &[Complex],
        m: usize,
    ) -> (Vec<f64>, Vec<Complex>, f64) {
        let tridiagonal = tridiagonalize_free(dim, matvec, v, m).expect("the tridiagonalization");
        let (theta, u) = tridiagonal.eigen().expect("the eigendecomposition");
        let steps = theta.len();
        let c: Vec<Complex> = (0..steps)
            .map(|i| u.get(steps - 1, i) * u.get(0, i).conj())
            .collect();
        (theta.to_vec(), c, tridiagonal.terminal())
    }

    /// `f(s) = |sum_i c_i e^{-i theta_i s}|`, what leaves the basis.
    fn leaving(theta: &[f64], c: &[Complex], s: f64) -> f64 {
        theta
            .iter()
            .zip(c)
            .map(|(&t, &c)| c * Complex::new(0.0, -t * s).exp())
            .fold(Complex::ZERO, |sum, z| sum + z)
            .abs()
    }

    /// `int_0^t f ds` on a grid of 2000 points, the reference of the
    /// tightness of the bound.
    fn quadrature(theta: &[f64], c: &[Complex], t: f64) -> f64 {
        (0..2000)
            .map(|i| leaving(theta, c, (i as f64 + 0.5) * t / 2000.0) * t / 2000.0)
            .sum()
    }

    /// The bound of the energy on the whole `[0, t]`, alone.
    fn energy_alone(theta: &[f64], c: &[Complex], t: f64) -> f64 {
        let h = t / PIECES as f64;
        (0..PIECES)
            .map(|k| by_energy(c, theta, k as f64 * h, (k + 1) as f64 * h, h))
            .sum()
    }

    /// The action agrees with the dense exponential on sixty states at
    /// three times, at the default tolerance.
    #[test]
    fn the_action_agrees_with_the_dense_exponential() {
        let mut rng = Rng(19);
        let a = hermitian(60, false, &mut rng);
        let v = start(60, &mut rng);
        let times = [0.05, 0.1, 0.2];
        let out =
            exp_iht(60, product(&a), &v, &times, &PropagatorOpts::default()).expect("certified");
        assert_eq!(out.vectors.len(), 3);
        for (k, &t) in times.iter().enumerate() {
            let miss = deviation(&a, &v, t, &out.vectors[k]);
            assert!(
                miss <= 1e-12,
                "t = {t}: the difference from the dense exponential is {miss:e}, the bound {}",
                out.defect
            );
        }
        assert!(out.norm_error <= 1e-14, "{}", out.norm_error);
    }

    /// A real start vector on a real symmetric matrix: the past is the
    /// conjugate of the future, the vectors being complex.
    #[test]
    fn a_real_start_gives_the_conjugate_at_the_opposite_time() {
        let mut rng = Rng(23);
        let a = hermitian(40, true, &mut rng);
        let v: Vec<Complex> = (0..40).map(|_| Complex::from(rng.next() - 0.5)).collect();
        let forward = exp_iht(
            40,
            product(&a),
            &v,
            &[0.15, 0.3],
            &PropagatorOpts::default(),
        )
        .expect("certified");
        let backward = exp_iht(
            40,
            product(&a),
            &v,
            &[-0.15, -0.3],
            &PropagatorOpts::default(),
        )
        .expect("certified");
        let imaginary = forward
            .vectors
            .iter()
            .flatten()
            .map(|z| z.im.abs())
            .fold(0.0, f64::max);
        assert!(
            imaginary > 1e-3,
            "the vectors are complex, the largest imaginary part is {imaginary:e}"
        );
        for (x, y) in forward.vectors.iter().zip(&backward.vectors) {
            let gap = x
                .iter()
                .zip(y)
                .map(|(&p, &q)| (p - q.conj()).abs())
                .fold(0.0, f64::max);
            assert!(
                gap <= 1e-12,
                "the vector at `-t` differs from the conjugate of the one at `t` by {gap:e}"
            );
        }
    }

    /// A band of the width 20 at `t = 3`: the basis grows from 16
    /// vectors until the bound passes `1e-10` and the true error stays
    /// below `1e-11`; the default tolerance does not pass.
    #[test]
    fn the_basis_grows_until_the_result_is_certified() {
        // the chain of 200 sites with the hopping 5, from its end
        let (a, v) = chain(200, 5.0);
        let opts = PropagatorOpts {
            tolerance: 1e-10,
            ..PropagatorOpts::default()
        };
        let out = exp_iht(200, product(&a), &v, &[3.0], &opts).expect("certified");
        let miss = deviation(&a, &v, 3.0, &out.vectors[0]);
        assert!(
            miss <= 1e-11,
            "the error is {miss:e}, the bound {}",
            out.defect
        );
        assert!(out.iterations >= 32, "{} vectors", out.iterations);
        assert!(matches!(
            exp_iht(200, product(&a), &v, &[3.0], &PropagatorOpts::default()),
            Err(Error::NotConverged { .. })
        ));
    }

    /// A random matrix of the width 20 at `t = 3`: the vectors are exact
    /// to rounding from 64 vectors on, but the bound stays above `4e-9`.
    /// On a dense spectrum the coupling the recurrence measures is of
    /// the order of the spectrum at every dimension, `3.4` even on the
    /// complete space where the exact one is zero, and the bound comes
    /// down by what reaches the last vector alone: the tolerance `1e-8`
    /// passes at 128 vectors and `1e-10` never does.
    #[test]
    fn a_dense_spectrum_meets_the_floor_of_the_recurrence() {
        let mut rng = Rng(29);
        let a = spread(200, 20.0, &mut rng);
        let v = start(200, &mut rng);
        let loose = PropagatorOpts {
            tolerance: 1e-8,
            ..PropagatorOpts::default()
        };
        let out = exp_iht(200, product(&a), &v, &[3.0], &loose).expect("certified");
        assert_eq!(out.iterations, 128);
        let miss = deviation(&a, &v, 3.0, &out.vectors[0]);
        assert!(
            miss <= 1e-11,
            "the error is {miss:e}, the bound {}",
            out.defect
        );
        let strict = PropagatorOpts {
            tolerance: 1e-10,
            ..PropagatorOpts::default()
        };
        assert!(matches!(
            exp_iht(200, product(&a), &v, &[3.0], &strict),
            Err(Error::NotConverged {
                iterations: 200,
                residual
            }) if residual > 1e-9
        ));
    }

    /// The norm kept is no certificate: with one vector the norm is
    /// kept and the error is finite, and the function refuses rather
    /// than return the vector.
    #[test]
    fn the_kept_norm_is_no_certificate() {
        let mut rng = Rng(31);
        let a = spread(40, 20.0, &mut rng);
        let v = start(40, &mut rng);
        let matvec = product(&a);
        let one = attempt(40, &matvec, &v, &[3.0], 1).expect("the attempt");
        assert_eq!(one.iterations, 1);
        assert!(
            one.norm_error <= 1e-14,
            "the norm is kept, the difference is {:e}",
            one.norm_error
        );
        assert!(one.defect() > 0.1, "the bound is {:e}", one.defect());
        assert!(matches!(
            exp_iht(
                40,
                product(&a),
                &v,
                &[3.0],
                &PropagatorOpts {
                    krylov: 1,
                    ..PropagatorOpts::default()
                }
            ),
            Err(Error::NotConverged {
                iterations: 1,
                residual
            }) if residual > 0.1
        ));
        assert!(matches!(
            exp_iht(
                40,
                product(&a),
                &v,
                &[10.0],
                &PropagatorOpts {
                    krylov: 4,
                    ..PropagatorOpts::default()
                }
            ),
            Err(Error::NotConverged { iterations: 4, .. })
        ));
    }

    /// The bound is above the true error and close to the integral it
    /// bounds: 24 vectors at three times.
    #[test]
    fn the_bound_is_above_the_error_and_close_to_the_integral() {
        let mut rng = Rng(37);
        let a = spread(60, 30.0, &mut rng);
        let v = start(60, &mut rng);
        let times = [1.0, 2.0, 3.0];
        let matvec = product(&a);
        let found = attempt(60, &matvec, &v, &times, 24).expect("the attempt");
        assert_eq!(found.iterations, 24);
        let (theta, c, terminal) = coupling(60, &matvec, &v, 24);
        let largest = theta.iter().map(|t| t.abs()).fold(0.0, f64::max);
        for (k, &t) in times.iter().enumerate() {
            let miss = deviation(&a, &v, t, &found.vectors[k]);
            assert!(
                miss <= found.estimates[k] + 1e-15,
                "t = {t}: the error is {miss:e}, the bound {:e}",
                found.estimates[k]
            );
            // the bound without its margin against the integral on the
            // grid, wherever that integral is not tiny
            let margin = 64.0 * 24.0 * f64::EPSILON * t * largest.max(1.0);
            let bound = found.estimates[k] - margin;
            let fine = terminal * quadrature(&theta, &c, t);
            if fine >= 1e-6 * t {
                let ratio = bound / fine;
                assert!(
                    (1.0..=1.2).contains(&ratio),
                    "t = {t}: the bound is {ratio:.6} times the integral"
                );
            }
        }
        // the public entry at the default tolerance refuses the input
        assert!(matches!(
            exp_iht(60, product(&a), &v, &times, &PropagatorOpts::default()),
            Err(Error::NotConverged { .. })
        ));
    }

    /// The bound is above the true error over draws of matrices,
    /// dimensions of the basis and times.
    #[test]
    fn the_bound_is_above_the_error_over_draws() {
        for seed in [3u64, 5, 7, 11, 13] {
            let mut rng = Rng(seed);
            let a = spread(30, 1.0 + seed as f64, &mut rng);
            let v = start(30, &mut rng);
            for m in [1usize, 2, 3, 5, 8, 13, 21] {
                for t in [0.3, 1.0, 2.5] {
                    let found = attempt(30, &product(&a), &v, &[t], m).expect("the attempt");
                    let miss = deviation(&a, &v, t, &found.vectors[0]);
                    assert!(
                        miss <= found.estimates[0] + 1e-14,
                        "seed {seed}, {m} vectors at {t}: the error is {miss:e}, the bound {:e}",
                        found.estimates[0]
                    );
                }
            }
        }
    }

    /// The series alone passes a short step that the envelope of the
    /// bound of the energy would refuse.
    #[test]
    fn the_series_bound_passes_a_short_step() {
        // a spectrum of the width 15, the step 0.05, sixteen vectors,
        // the default tolerance
        let mut rng = Rng(41);
        let a = spread(40, 15.0, &mut rng);
        let v = start(40, &mut rng);
        let opts = PropagatorOpts {
            krylov: 16,
            ..PropagatorOpts::default()
        };
        let out = exp_iht(40, product(&a), &v, &[0.05], &opts).expect("certified");
        let miss = deviation(&a, &v, 0.05, &out.vectors[0]);
        assert!(
            miss <= out.defect,
            "the error is {miss:e}, the bound {:e}",
            out.defect
        );
        // by the bound of the energy alone the coupling that leaves is
        // bounded by more than the tolerance
        let (theta, c, terminal) = coupling(40, &product(&a), &v, 16);
        assert!(
            terminal * energy_alone(&theta, &c, 0.05) > 1e-12,
            "the bound of the energy alone is {:e}",
            terminal * energy_alone(&theta, &c, 0.05)
        );
    }

    /// The chain of three sites from its end: the series bound on the
    /// first sliver of time, and the single vector.
    #[test]
    fn the_chain_from_its_end_bounds_what_leaves() {
        let mut a = Matrix::zeros(3);
        for (i, j) in [(0, 1), (1, 2)] {
            a.set(i, j, Complex::ONE);
            a.set(j, i, Complex::ONE);
        }
        let v = [Complex::ONE, Complex::ZERO, Complex::ZERO];
        let matvec = product(&a);
        // `T_2 = [[0, 1], [1, 0]]`, `beta_2 = 1` and `f(s) = sin s`: the
        // integral is `t^2 / 2`, `5e-19` at `1e-9`
        let two = attempt(3, &matvec, &v, &[1e-9], 2).expect("the attempt");
        assert!(
            (5e-19..=1e-18).contains(&two.estimates[0]),
            "the estimate is {:e}",
            two.estimates[0]
        );
        // the true error `1 - cos t`, below the rounding of a dense
        // reference
        let error = 2.0 * (5e-10f64).sin().powi(2);
        assert!(error <= two.estimates[0], "the error is {error:e}");
        // the bound of the energy alone is the envelope of the rounding
        // on so short a time
        let (theta, c, terminal) = coupling(3, &matvec, &v, 2);
        assert!(terminal * energy_alone(&theta, &c, 1e-9) > 1e-18);
        // one vector: `T_1 = [0]`, `beta_1 = 1`, `f` is one and the
        // estimate is the time
        let one = attempt(3, &matvec, &v, &[0.7], 1).expect("the attempt");
        assert!(
            (one.estimates[0] / 0.7 - 1.0).abs() <= 1e-13,
            "the estimate is {:e}",
            one.estimates[0]
        );
        let miss = deviation(&a, &v, 0.7, &one.vectors[0]);
        assert!(miss <= one.estimates[0], "the error is {miss:e}");
    }

    /// A coupling below the breakdown threshold of the recurrence is
    /// not lost on a long time.
    #[test]
    fn a_coupling_the_recurrence_drops_is_still_bounded() {
        // `H = [[2^-1074, 2^-49], [2^-49, 0]]`: the recurrence takes
        // the coupling for zero, `T_1 = [2^-1074]`, and the one vector
        // is the start vector itself; the true error is
        // `2 |sin(2^-50 t)|`, `5.7e-13` at `T = 320`
        let tiny = f64::from_bits(1);
        let coupling = 2.0f64.powi(-49);
        let matvec = move |x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Ok(vec![x[0] * tiny + x[1] * coupling, x[0] * coupling])
        };
        let v = [Complex::ONE, Complex::ZERO];
        // the true error of the one vector, above the tolerance
        let error = 2.0 * (coupling * 160.0).sin();
        assert!(error > 5e-13, "the true error is {error:e}");
        let opts = PropagatorOpts {
            krylov: 1,
            tolerance: 5e-13,
            ..PropagatorOpts::default()
        };
        assert!(matches!(
            exp_iht(2, matvec, &v, &[320.0], &opts),
            Err(Error::NotConverged { iterations: 1, .. })
        ));
        let found = attempt(2, &matvec, &v, &[320.0], 1).expect("the attempt");
        assert_eq!(found.iterations, 1);
        assert!(found.defect() > 5e-13, "the bound is {:e}", found.defect());
    }

    /// The series gives the whole piece on what it cannot resolve, and
    /// the closed form where the numbers are ordinary.
    #[test]
    fn the_series_bound_on_what_it_cannot_resolve() {
        // one vector: `f` is one, whatever `T_1` is
        assert_eq!(by_series(1, f64::from_bits(1), 0.0, 1.25, 1.25), 1.25);
        assert_eq!(by_series(1, 0.0, 8.75, 10.0, 1.25), 1.25);
        // a zero matrix from two vectors on: nothing leaves
        assert_eq!(by_series(2, 0.0, 0.0, 1.25, 1.25), 0.0);
        // `b theta_max` subnormal
        assert_eq!(by_series(2, f64::from_bits(1), 0.0, 1.25, 1.25), 1.25);
        // `b theta_max = 2^-600`: its square, the first term, is
        // subnormal
        assert_eq!(by_series(2, 2.0f64.powi(-600), 0.0, 1.0, 1.0), 1.0);
        // the first term ordinary, the next one below the smallest
        // number
        assert_eq!(by_series(2, 1e-150, 0.0, 1.0, 1.0), 1.0);
        // the partial sum reaches the ceiling: `f` is at most one
        assert_eq!(by_series(2, 10.0, 0.0, 1.25, 1.25), 1.25);
        // the closed form: the terms summed over the pieces of
        // `[0, 320]` are `T^2 theta_max / 2`
        let theta_max = 2.0f64.powi(-49);
        let h = 320.0 / PIECES as f64;
        let total: f64 = (0..PIECES)
            .map(|k| by_series(2, theta_max, k as f64 * h, (k + 1) as f64 * h, h))
            .sum();
        let closed = 320.0f64.powi(2) * theta_max / 2.0;
        assert!(
            (total / closed - 1.0).abs() <= 1e-12,
            "the sum is {total:e}, the closed form {closed:e}"
        );
    }

    /// What cannot be propagated is refused before anything is
    /// computed, and the budget is billed before anything is allocated.
    #[test]
    fn what_cannot_be_propagated_is_refused() {
        let mut rng = Rng(43);
        let a = hermitian(4, false, &mut rng);
        let v = start(4, &mut rng);
        let matvec = product(&a);
        let opts = PropagatorOpts::default();
        let refused = |out: Result<Propagated, Error>| -> String {
            match out {
                Err(Error::InvalidInput(message)) => message,
                Err(error) => panic!("another refusal: {error}"),
                Ok(out) => panic!("propagated, the bound {}", out.defect),
            }
        };
        // no time, a time that is not finite
        assert!(refused(exp_iht(4, &matvec, &v, &[], &opts)).starts_with("exp_iht:"));
        assert!(refused(exp_iht(4, &matvec, &v, &[0.5, f64::NAN], &opts)).starts_with("exp_iht:"));
        assert!(refused(exp_iht(4, &matvec, &v, &[f64::INFINITY], &opts)).starts_with("exp_iht:"));
        // the zero vector, one of another length
        assert!(
            refused(exp_iht(4, &matvec, &[Complex::ZERO; 4], &[0.5], &opts))
                .starts_with("exp_iht:")
        );
        assert!(refused(exp_iht(4, &matvec, &v[..3], &[0.5], &opts)).starts_with("exp_iht:"));
        // the tolerance: zero, negative, infinite, not a number
        for tolerance in [0.0, -1e-12, f64::INFINITY, f64::NAN] {
            let bad = PropagatorOpts { tolerance, ..opts };
            assert!(refused(exp_iht(4, &matvec, &v, &[0.5], &bad)).starts_with("exp_iht:"));
        }
        // the budget: one output and the four vectors of the work, with
        // the coordinates of the output on four eigenvectors
        let needed = (1 + WORKING) * 4 * size_of::<Complex>() + 4 * size_of::<Complex>();
        let tight = PropagatorOpts {
            budget: needed - 1,
            ..opts
        };
        assert!(matches!(
            exp_iht(4, &matvec, &v, &[0.5], &tight),
            Err(Error::CapacityExceeded {
                requested,
                limit
            }) if requested == needed && limit == needed - 1
        ));
        let exact = PropagatorOpts {
            budget: needed,
            ..opts
        };
        assert!(exp_iht(4, &matvec, &v, &[0.5], &exact).is_ok());
    }
}
