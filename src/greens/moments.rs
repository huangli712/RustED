//
// Project : RustED (风荷)
// File    : src/greens/moments.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the high-frequency moments of a Green's function as the
//           moments of the operator strings of its Hamiltonian
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::basis::{FactorId, Space};
use crate::diagonalization::ThermalState;
use crate::error::Error;
use crate::ops::{Elem, Expr, Term};

/// The sort key of an operator string.
type Key = Vec<(u8, usize, usize)>;

/// The high-frequency moments `mu_k = <{L^k c_a, c^dag_b}>` for
/// `k = 0..=kmax` of the Hamiltonian `h` at time 0, with the
/// generator of the Heisenberg picture `L X = X H - H X`: the Green's
/// function `G^R(omega)` expands as `sum_k mu_k / omega^(k+1)`. The
/// powers of `L` are products of the operator strings, put back in the
/// normal form of `Expr::normalize` after each step.
///
/// # Errors
/// Returns the errors of `ThermalState::expectation`.
pub fn green_moments(
    state: &ThermalState,
    h: &Expr,
    a: FactorId,
    b: FactorId,
    kmax: usize,
) -> Result<Vec<Complex>, Error> {
    let creation = Expr::new(Complex::ONE, vec![Elem::Create(b)]);
    powers(h, a, kmax, &state.diagonalized().space)
        .iter()
        .map(|x| state.expectation(&(product(x, &creation) + product(&creation, x))))
        .collect()
}

/// The powers `L^k c_a` for `k = 0..=kmax`, each in normal form.
fn powers(h: &Expr, a: FactorId, kmax: usize, space: &Space) -> Vec<Expr> {
    let mut x = Expr::new(Complex::ONE, vec![Elem::Annihilate(a)]);
    let mut out = Vec::with_capacity(kmax + 1);
    for _ in 0..=kmax {
        out.push(x.clone());
        x = (product(&x, h) - product(h, &x)).normalize(space);
    }
    out
}

/// The product `x y` of the expressions at time 0: the operator strings
/// are concatenated in the order of the product, and equal strings are
/// summed.
fn product(x: &Expr, y: &Expr) -> Expr {
    let mut merged: BTreeMap<Key, (Vec<Elem>, Complex)> = BTreeMap::new();
    for tx in x.terms().iter() {
        for ty in y.terms().iter() {
            let mut ops = tx.ops.clone();
            ops.extend_from_slice(&ty.ops);
            let coef = tx.coef.at(0.0) * ty.coef.at(0.0);
            merged.entry(key(&ops)).or_insert((ops, Complex::ZERO)).1 += coef;
        }
    }
    Expr::from_terms(
        merged
            .into_values()
            .filter(|(_, coef)| *coef != Complex::ZERO)
            .map(|(ops, coef)| Term::new(coef, ops))
            .collect(),
    )
}

/// The sort key of the operator string `ops`: the kind, the factor and
/// the projected occupation of each elementary operator.
fn key(ops: &[Elem]) -> Key {
    ops.iter()
        .map(|op| match op {
            Elem::Annihilate(id) => (0, id.index(), 0),
            Elem::Create(id) => (1, id.index(), 0),
            Elem::Number(id) => (2, id.index(), 0),
            Elem::Project(id, v) => (3, id.index(), *v),
            Elem::Splus(id) => (4, id.index(), 0),
            Elem::Sminus(id) => (5, id.index(), 0),
            Elem::Sz(id) => (6, id.index(), 0),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::greens::{LehmannOpts, SingleParticleGreen};

    use crate::greens::lehmann_single;

    use crate::testing::{hubbard, thermal};

    /// The Lehmann representation of all the channels among the first
    /// `n` modes of the thermal state.
    fn lehmann(state: &ThermalState, n: usize) -> SingleParticleGreen {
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

    /// On the dimer the moments of the operator strings are those of
    /// the poles and the anticommutator, the retarded and the spectral
    /// functions agree, and `G_ba(i omega_n)^* = G_ab(-i omega_n)`.
    #[test]
    fn dimer_moments_and_axes_are_consistent() {
        let (beta, eta) = (3.0, 0.2);
        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, beta);
        let lehmann = lehmann(&state, 4);
        let omegas: Vec<f64> = (-30..=30).map(|k| k as f64 * 0.2).collect();
        for a in 0..4usize {
            let powers = powers(&h, FactorId::new(a), 4, &space);
            for b in 0..4usize {
                let terms = lehmann
                    .term_list(a, b, &LehmannOpts::default())
                    .expect("terms");
                let creation = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(b))]);
                let mu: Vec<Complex> = powers
                    .iter()
                    .map(|x| {
                        state
                            .expectation(&(product(x, &creation) + product(&creation, x)))
                            .expect("moment")
                    })
                    .collect();
                for (k, &value) in mu.iter().enumerate() {
                    assert!(
                        (value - terms.moment(k)).abs() < 1e-12,
                        "({a}, {b}) moment {k}: {value} vs {}",
                        terms.moment(k)
                    );
                }
                let anticommutator = lehmann.anticommutator(a, b).expect("anticommutator");
                assert!((mu[0] - anticommutator).abs() < 1e-13);
                let retarded = terms.retarded(&omegas, eta).expect("retarded");
                let spectral = terms.spectral_function(&omegas, eta).expect("spectral");
                for (r, &s) in retarded.iter().zip(&spectral) {
                    assert!((-r.im / PI - s).abs() < 1e-13, "({a}, {b})");
                }
                let transposed = lehmann
                    .term_list(b, a, &LehmannOpts::default())
                    .expect("terms");
                for n in 0..=10 {
                    let value = transposed.imfreq(&[n])[0];
                    assert!(
                        (terms.imfreq(&[-n - 1])[0] - value.conj()).abs() < 1e-14,
                        "({a}, {b}) n = {n}"
                    );
                }
            }
        }
    }
}
