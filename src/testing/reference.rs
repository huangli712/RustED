//
// Project : RustED (风荷)
// File    : src/testing/reference.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the explicit reference values of the unit tests: random matrices,
//           quadrature rules, Lehmann sums and star baths
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::rng::{Rng, Xorshift64};

use fir::linalg::{random_hermitian_matrix, slice_dotc};
use fir::math::lorentzian;

use crate::bath::ChainBath;
use crate::greens::{LehmannOpts, SingleParticleGreen};
use crate::hilbert::{FactorId, Sector, Space};
use crate::lineshape::Broadening;
use crate::operators::{Elem, Expr, Term};
use crate::thermal::ThermalState;

use crate::greens::lehmann_single;
use crate::testing::operators::{applied, column};
use crate::testing::states::eigen;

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

/// `coef` times the product of the number operators of `a` and `b`.
pub(crate) fn pair(coef: f64, a: usize, b: usize) -> Expr {
    Expr::from_terms(vec![Term::new(
        Complex::from(coef),
        vec![
            Elem::Number(FactorId::new(a)),
            Elem::Number(FactorId::new(b)),
        ],
    )])
}

/// The hybridization matrix `sum_k W_k / (z - eps_k)` of the `levels`.
pub(crate) fn matrix_star(levels: &[(f64, DenseMat)], z: Complex) -> DenseMat {
    let order = levels[0].1.nrows();
    let mut out = DenseMat::zeros_shape(order, order);
    for &(eps, ref weight) in levels {
        let factor = Complex::ONE / (z - Complex::from(eps));
        for a in 0..order {
            for b in 0..order {
                out.set(a, b, out.get(a, b) + weight.get(a, b) * factor);
            }
        }
    }
    out
}

/// The star bath `sum_a v_a^2 / (z - eps_a)`.
pub(crate) fn star(poles: &[(f64, f64)], z: Complex) -> Complex {
    poles.iter().fold(Complex::ZERO, |acc, &(eps, v)| {
        acc + Complex::from(v * v) / (z - Complex::from(eps))
    })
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

/// Whether the `bath` reproduces the star `poles` at the `points`,
/// up to `tolerence` times `1 + |Delta|`.
pub(crate) fn reproduces(
    bath: &ChainBath,
    poles: &[(f64, f64)],
    points: &[Complex],
    tolerance: f64,
) -> bool {
    points.iter().all(|&z| {
        let exact = star(poles, z);
        (bath.delta(z).expect("delta") - exact).abs() <= tolerance * (1.0 + exact.abs())
    })
}

/// The half width of the Lorentzian `broadening` of the options of a
/// test.
pub(crate) fn eta(broadening: Broadening) -> f64 {
    let Broadening::Lorentzian(eta) = broadening else {
        panic!("the options of the test broaden Lorentzian")
    };
    eta
}
