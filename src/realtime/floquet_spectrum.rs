//
// Project : RustED (风荷)
// File    : src/realtime/floquet_spectrum.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the quasi-energy spectrum read from the propagator over one
//           period, and the error estimate of a halved step
//

use std::f64::consts::TAU;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;

use crate::dense::eigh;

/// The Floquet spectrum of a driven Hamiltonian on one period.
#[derive(Clone, Debug)]
pub struct FloquetSpectrum {
    /// The quasi-energies in `(-Omega / 2, Omega / 2]`, ascending,
    /// `Omega = 2 pi / period`.
    pub energies: Vec<f64>,

    /// The Floquet states in the columns:
    /// `U(T, 0) v = e^{-i eps T} v`.
    pub states: DenseMat,

    /// The one-period propagator `U(T, 0)`.
    pub propagator: DenseMat,

    /// The period `T`.
    pub period: f64,

    /// The step `dt` of the midpoint rule.
    pub dt: f64,

    /// The largest residual `||U(T, 0) v - e^{-i eps T} v||`.
    pub residual: f64,

    /// The largest `|U^dag U - I|`.
    pub unitarity: f64,
}

/// The energy `eps` on the circle of the period `omega`, in
/// `(-omega / 2, omega / 2]`.
pub(crate) fn folded(eps: f64, ohm: f64) -> f64 {
    let half = 0.5 * ohm;
    // Adding half a period first can round either neighbor of +half onto the cut.
    let remainder = eps % ohm;
    if remainder <= -half {
        remainder + ohm
    } else if remainder > half {
        remainder - ohm
    } else {
        remainder
    }
}

/// The floor of the tolerance that gathers the eigenvalues of the
/// cosine into degenerate clusters.
const CLUSTER_FLOOR: f64 = 1e-12;

/// The residual of a Floquet state may exceed the tolerance of the
/// clusters by this factor.
const RESIDUAL_FACTOR: f64 = 100.0;

/// The Floquet spectrum of the one-period propagator `u = U(T, 0)`: the
/// cosine `(u + u^dag) / 2` and the sine `(u - u^dag) / (2 i)` are
/// Hermitian and commute; the eigenvectors of the cosine are gathered
/// into clusters of degenerate eigenvalues, of a width of the order of
/// the unitarity error, and the sine resolves the vectors of a cluster.
/// The phase of a state is `v^dag u v`, the quasi-energy its angle over
/// the period, the other way round.
pub(super) fn spectrum(u: DenseMat, period: f64, dt: f64) -> Result<FloquetSpectrum, Error> {
    let dim = u.nrows();
    let ohm = TAU / period;
    let adjoint = u.adjoint();
    // `U^dag U - I`
    let product = adjoint.matmul(&u);
    let mut unitarity = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            let expected = if i == j { Complex::ONE } else { Complex::ZERO };
            unitarity = unitarity.max((product.get(i, j) - expected).abs());
        }
    }
    let tolerance = CLUSTER_FLOOR.max(10.0 * unitarity);
    let hermitian = |a: Complex, b: Complex| -> DenseMat {
        let data = u
            .as_slice()
            .iter()
            .zip(adjoint.as_slice())
            .map(|(x, y)| a * *x + b * *y)
            .collect();
        DenseMat::from_vec(dim, dim, data)
    };
    let cosine = hermitian(Complex::new(0.5, 0.0), Complex::new(0.5, 0.0));
    let sine = hermitian(Complex::new(0.0, -0.5), Complex::new(0.0, 0.5));
    let (levels, vectors) = eigh(&cosine)?;
    // the quasi-energy and the state of every member of the clusters
    let mut found: Vec<(f64, Vec<Complex>)> = Vec::with_capacity(dim);
    let mut residual = 0.0f64;
    let mut start = 0;
    while start < dim {
        // the cluster `[start, end)` of eigenvalues within the tolerance
        let mut end = start + 1;
        while end < dim && levels[end] - levels[end - 1] <= tolerance {
            end += 1;
        }
        let mut data = Vec::with_capacity(dim * (end - start));
        for i in 0..dim {
            for j in start..end {
                data.push(vectors.get(i, j));
            }
        }
        let cluster = DenseMat::from_vec(dim, end - start, data);
        // the sine splits the degenerate members of the cluster
        let resolved = if end - start == 1 {
            cluster
        } else {
            let (_, rotation) = eigh(&cluster.adjoint().matmul(&sine).matmul(&cluster))?;
            cluster.matmul(&rotation)
        };
        for k in 0..resolved.ncols() {
            let state: Vec<Complex> = (0..dim).map(|i| resolved.get(i, k)).collect();
            // `U v` and `v^dag U v`
            let mut propagated = vec![Complex::ZERO; dim];
            for (i, slot) in propagated.iter_mut().enumerate() {
                for (j, &x) in state.iter().enumerate() {
                    *slot += u.get(i, j) * x;
                }
            }
            let phase: Complex = state
                .iter()
                .zip(&propagated)
                .map(|(x, y)| x.conj() * *y)
                .fold(Complex::ZERO, |a, b| a + b);
            let energy = folded(phase.im.atan2(phase.re) / -period, ohm);
            // `||U v - e^{-i eps T} v||`, `e^{-i eps T}` the phase on the unit circle
            let unit = phase.scale(1.0 / phase.abs());
            let distance: f64 = state
                .iter()
                .zip(&propagated)
                .map(|(x, y)| (*y - unit * *x).abs_sqr())
                .sum::<f64>()
                .sqrt();
            residual = residual.max(distance);
            found.push((energy, state));
        }
        start = end;
    }
    let bound = RESIDUAL_FACTOR * tolerance;
    if residual > bound {
        return Err(Error::InvalidInput(format!(
            "floquet: the residual {residual} of a Floquet state exceeds {bound}"
        )));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut states = DenseMat::zeros(dim);
    for (k, (_, state)) in found.iter().enumerate() {
        for (i, &x) in state.iter().enumerate() {
            states.set(i, k, x);
        }
    }
    Ok(FloquetSpectrum {
        energies: found.iter().map(|(energy, _)| *energy).collect(),
        states,
        propagator: u,
        period,
        dt,
        residual,
        unitarity,
    })
}

/// The error estimate of a halved step: the largest, over the
/// quasi-energies of the `coarse` spectrum, of the distance on the circle
/// of the period to the nearest quasi-energy of the `fine` one, which
/// must have run with half the step over the same period. The distance is
/// of second order in the coarse step.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `fine` spectrum of another period,
/// another number of states or a step that does not halve the one of the
/// `coarse` spectrum.
pub fn floquet_error(coarse: &FloquetSpectrum, fine: &FloquetSpectrum) -> Result<f64, Error> {
    let dt = coarse.dt;
    if !coarse.period.is_finite()
        || coarse.period <= 0.0
        || (fine.period - coarse.period).abs() > 1e-9 * coarse.period
        || fine.dt <= 0.0
        || (2.0 * fine.dt - dt).abs() > 1e-9 * dt
        || fine.energies.len() != coarse.energies.len()
    {
        return Err(Error::InvalidInput(
            "floquet_error: the fine spectrum must halve the step of the coarse one over the same period"
                .to_owned(),
        ));
    }
    let ohm = TAU / coarse.period;
    Ok(coarse
        .energies
        .iter()
        .map(|eps| {
            fine.energies
                .iter()
                .map(|e| folded(eps - e, ohm).abs())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_upper_endpoint_belongs_to_the_zone() {
        for eps in [-6.0, -2.0, 2.0, 6.0] {
            assert_eq!(folded(eps, 4.0), 2.0);
        }
        let edge = 2.0_f64;
        assert_eq!(folded(edge.next_down(), 4.0), edge.next_down());
        assert_eq!(folded(edge.next_up(), 4.0), edge.next_up() - 4.0);
    }
}
