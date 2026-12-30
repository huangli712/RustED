//
// Project : RustED (风荷)
// File    : src/testing/reference.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the explicit reference computations of the unit tests: random
//           matrices, quadrature rules, the Lehmann and the Kramers-Heisenberg
//           sums and the time-ordered products, by dense matrices
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::rng::{Rng, Xorshift64};

use fir::linalg::{random_hermitian_matrix, slice_dotc};
use fir::math::lorentzian;

use crate::dense::MatrixExt;
use crate::greens::{LehmannOpts, SingleParticleGreen};
use crate::hilbert::{FactorId, Sector, Space};
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::thermal::ThermalState;
use crate::xray::{RixsOpts, SpectralCurve2D};

use crate::dense::eigh;
use crate::greens::lehmann_single;
use crate::lineshape::profile;
use crate::testing::operators::{applied, column, eigen};

/// A random Hermitian matrix with entries in the unit square, real
/// when `real`.
pub(crate) fn hermitian(n: usize, real: bool, rng: &mut Xorshift64) -> DenseMat {
    DenseMat::from_vec(
        n,
        n,
        random_hermitian_matrix(n, real, rng).as_slice().to_vec(),
    )
}

/// The nodes and the weights of the Gauss-Legendre rule of `n` points
/// on `[0, 1]`.
pub(crate) fn gauss(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    for k in 1..=n {
        // Newton's method on the Legendre polynomial of degree `n`,
        // started near its `k`-th root on `[-1, 1]`
        let mut x = (PI * (k as f64 - 0.25) / (n as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (previous, current) = legendre(n, x);
            let step = current * (x * x - 1.0) / (n as f64 * (x * current - previous));
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let (previous, current) = legendre(n, x);
        let derivative = n as f64 * (x * current - previous) / (x * x - 1.0);
        nodes.push(0.5 * (1.0 - x));
        weights.push(1.0 / ((1.0 - x * x) * derivative * derivative));
    }
    (nodes, weights)
}

/// The Legendre polynomials of degrees `n - 1` and `n` at `x`.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut current) = (1.0, x);
    for degree in 2..=n {
        let next = ((2 * degree - 1) as f64 * x * current - (degree - 1) as f64 * previous)
            / degree as f64;
        previous = current;
        current = next;
    }
    (previous, current)
}

/// A vector of `n` random numbers of both parts in `[-0.5, 0.5)`.
pub(crate) fn random(n: usize, rng: &mut Xorshift64) -> Vec<Complex> {
    (0..n).map(|_| rng.rand_complex(1.0)).collect()
}

/// The explicit Lehmann sum `sum_n p_n sum_m <n|b|m><m|a|n>
/// L_eta(omega - (E_m - E_n))` over the `states`, each with its
/// source sector, its vector and its weight, at every frequency of
/// the `grid` with its broadening: `a` maps the source to the sector
/// `to_a` and `b` maps `to_b` back to it; by dense matrices.
pub(crate) fn lehmann_sum(
    h: &Expr,
    a: &Expr,
    b: Option<&Expr>,
    space: &Space,
    states: &[(Sector, Vec<Complex>, f64)],
    targets: (&Sector, &Sector),
    grid: (&[f64], f64),
) -> Vec<Complex> {
    let (to_a, to_b) = targets;
    let (omega, eta) = grid;
    let (energies, vectors) = eigen(h, space, to_a);
    let mut found = vec![Complex::ZERO; omega.len()];
    for (source, state, weight) in states {
        // the energy of the state, in its own sector
        let dense = h.assemble(space, source, source, 0.0).expect("assemble");
        let energy = slice_dotc(state, &applied(&dense, state)).re;
        // `v = a|n>` on the eigenstates of the target of `a`
        let image = applied(
            &a.assemble(space, source, to_a, 0.0).expect("assemble"),
            state,
        );
        let v: Vec<Complex> = (0..energies.len())
            .map(|m| slice_dotc(&column(&vectors, m), &image))
            .collect();
        // `w = b^dag|n>` there: `b` maps `to_b` to the source, its
        // adjoint maps the source to `to_b`
        let raised = match b {
            None => image,
            Some(b) => {
                let back = b
                    .assemble(space, to_b, source, 0.0)
                    .expect("assemble")
                    .adjoint();
                applied(&back, state)
            }
        };
        let w: Vec<Complex> = (0..energies.len())
            .map(|m| slice_dotc(&column(&vectors, m), &raised))
            .collect();
        for m in 0..energies.len() {
            let strength = Complex::from(*weight) * (w[m].conj() * v[m]);
            for (x, &omega) in found.iter_mut().zip(omega) {
                *x +=
                    strength * Complex::from(lorentzian(omega - (energies[m] - energy), 0.0, eta));
            }
        }
    }
    found
}

/// The Lehmann representation of all the channels among the first
/// `n` modes of the thermal state.
pub(crate) fn lehmann(state: &ThermalState, n: usize) -> SingleParticleGreen {
    let channels = (0..n)
        .flat_map(|a| (0..n).map(move |b| (FactorId::new(a), FactorId::new(b))))
        .collect();
    lehmann_single(
        state,
        LehmannOpts {
            channels,
            ..Default::default()
        },
    )
    .expect("lehmann")
}

/// The dense eigenvalues of `h` on the whole `space` and, per
/// eigenstate, the diagonal element of the time-ordered product
/// `ops[0](times[0]) ... ops[k-1](times[k-1]) last` in the eigenbasis,
/// `ops[0]` sitting at the latest time:
/// `<m| ops[0](times[0]) ... last |m>`.
pub(crate) fn ordered_diagonal(
    space: &Space,
    h: &Expr,
    ops: &[&Expr],
    times: &[f64],
    last: &Expr,
) -> (Vec<f64>, Vec<Complex>) {
    let whole = Sector::new(space, &[]).expect("sector");
    let dense = |op: &Expr| op.assemble(space, &whole, &whole, 0.0).expect("block");
    let (evals, vectors) = eigh(&dense(h)).expect("eigh");
    let rotate = |op: &Expr| vectors.adjoint().matmul(&dense(op)).matmul(&vectors);
    let mut product = rotate(last);
    for (op, &tau) in ops.iter().zip(times).rev() {
        let mut evolved = rotate(op);
        for i in 0..evals.len() {
            for j in 0..evals.len() {
                let phase = (tau * (evals[i] - evals[j])).exp();
                evolved.set(i, j, evolved.get(i, j).scale(phase));
            }
        }
        product = evolved.matmul(&product);
    }
    let diagonal = (0..evals.len()).map(|m| product.get(m, m)).collect();
    (evals, diagonal)
}

/// A vector of the `dim` coordinates supported on the first
/// `support` of them, pseudo-random from the `seed`.
pub(crate) fn supported(dim: usize, support: usize, seed: u64) -> Vec<Complex> {
    let mut rng = Xorshift64::new(seed);
    (0..dim)
        .map(|k| {
            if k < support {
                Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5)
            } else {
                Complex::ZERO
            }
        })
        .collect()
}

/// The hybridization function vanishing identically: `count`
/// matrices of `orbitals x orbitals`.
pub(crate) fn none(orbitals: usize, count: usize) -> Vec<DenseMat> {
    vec![DenseMat::zeros_shape(orbitals, orbitals); count]
}

/// The half width of the Lorentzian `broadening` of the options of a
/// test.
pub(crate) fn eta(broadening: Broadening) -> f64 {
    let Broadening::Lorentzian(eta) = broadening else {
        panic!("the options of the test broaden Lorentzian")
    };
    eta
}

/// The Kramers-Heisenberg sum on dense matrices, independent of the
/// blocks and of the transition tables: the eigenbases of the two
/// sectors from the dense Hamiltonians, the absorption `d` between the
/// Fock states of the sectors without and with one core hole and its
/// adjoint back; the emission is the Hermitian conjugate of `d`. The
/// populations are the Boltzmann ones at the inverse temperature `beta`
/// over the states without a core hole.
pub(crate) fn dense_rixs(
    space: &Space,
    h: &Expr,
    d: &Expr,
    ground: &Sector,
    excited: &Sector,
    beta: f64,
    opts: &RixsOpts,
) -> SpectralCurve2D {
    let (hi, hh) = (
        h.assemble(space, ground, ground, 0.0).expect("assemble"),
        h.assemble(space, excited, excited, 0.0).expect("assemble"),
    );
    // the absorption lifts the states without a core hole into the
    // ones with one, the emission brings them back
    let absorb = d.assemble(space, ground, excited, 0.0).expect("assemble");
    let emit = d
        .dagger()
        .assemble(space, excited, ground, 0.0)
        .expect("assemble");
    let (ei, vi) = eigh(&hi).expect("eigh");
    let (eh, vh) = eigh(&hh).expect("eigh");
    // in the eigenbases: `V_g^dag D_out V_h` and `V_h^dag D_in V_g`
    let emit = vi.adjoint().matmul(&emit).matmul(&vh);
    let absorb = vh.adjoint().matmul(&absorb).matmul(&vi);
    let emin = ei.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = ei.iter().map(|e| (-beta * (e - emin)).exp()).collect();
    let z: f64 = weights.iter().sum();
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    for (i, &omega) in opts.omega_in.iter().enumerate() {
        for (m, &w) in weights.iter().enumerate() {
            for (f, &ef) in ei.iter().enumerate() {
                let mut amplitude = Complex::ZERO;
                for (n, &en) in eh.iter().enumerate() {
                    let denominator = Complex::new(omega - opts.edge - en + ei[m], opts.gamma_h);
                    amplitude += emit.get(f, n)
                        * absorb.get(n, m)
                        * denominator.conj()
                        * (1.0 / denominator.abs_sqr());
                }
                let loss = ef - ei[m];
                if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                    continue;
                }
                for (j, &ell) in opts.loss.iter().enumerate() {
                    intensity[i][j] +=
                        w / z * amplitude.abs_sqr() * profile(opts.broadening, ell - loss);
                }
            }
        }
    }
    SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    }
}
