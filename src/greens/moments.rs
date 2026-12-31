//
// Project : RustED (风荷)
// File    : src/greens/moments.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the high-frequency moments of a Green's function as the
//           moments of the operator strings of its Hamiltonian
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr, Term};
use crate::thermal::ThermalState;

/// The high-frequency moments `mu_k = <{L^k c_a, c^dag_b}>` for
/// `k = 0..=kmax` of the Hamiltonian `h` at time 0, with the
/// generator of the Heisenberg picture `L X = X H - H X`: the Green's
/// function `G^R(omega)` expands as `sum_k mu_k / omega^(k+1)`. The
/// powers of `L` are products of the operator strings, put back in the
/// normal form of `Expr::normalize` after each step.
///
/// # Errors
/// Returns `Error::InvalidInput` if either mode is not a fermion,
/// and the errors of `ThermalState::expectation`.
pub fn high_frequency_moments(
    state: &ThermalState,
    h: &Expr,
    a: FactorId,
    b: FactorId,
    kmax: usize,
) -> Result<Vec<Complex>, Error> {
    let space = &state.diagonalized().space;
    space.check_fermion(a, "high_frequency_moments")?;
    space.check_fermion(b, "high_frequency_moments")?;
    let creation = Expr::new(Complex::ONE, vec![Elem::Create(b)]);
    powers(h, a, kmax, space)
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
        x = (product(&x, h) - product(h, &x)).canonical_form(space);
    }
    out
}

/// The product `x y` of the expressions at time 0: the operator strings
/// are concatenated in the order of the product, and equal strings are
/// summed.
fn product(x: &Expr, y: &Expr) -> Expr {
    let mut merged: BTreeMap<Vec<Elem>, Complex> = BTreeMap::new();
    for tx in x.terms() {
        for ty in y.terms() {
            let mut ops = tx.ops.clone();
            ops.extend_from_slice(&ty.ops);
            *merged.entry(ops).or_insert(Complex::ZERO) += tx.coef.at(0.0) * ty.coef.at(0.0);
        }
    }
    Expr::from_terms(
        merged
            .into_iter()
            .filter(|(_, coef)| *coef != Complex::ZERO)
            .map(|(ops, coef)| Term::new(coef, ops))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use crate::testing::{hubbard, lehmann, thermal};

    #[test]
    fn both_modes_must_be_fermions_before_forming_products() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let state = thermal(&h, &space, 2.0);
        let (mode, invalid) = (FactorId::new(0), FactorId::new(99));
        for (a, b) in [(invalid, mode), (mode, invalid)] {
            let error = high_frequency_moments(&state, &h, a, b, 0).expect_err("invalid mode");
            assert_eq!(
                error.to_string(),
                "invalid input: high_frequency_moments: the mode 99 is not a fermion"
            );
        }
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
                let terms = lehmann.terms(a, b, &Default::default()).expect("terms");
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
                let transposed = lehmann.terms(b, a, &Default::default()).expect("terms");
                for n in 0..=10 {
                    let value = transposed.imfreq(&[n]).expect("imfreq")[0];
                    assert!(
                        (terms.imfreq(&[-n - 1]).expect("imfreq")[0] - value.conj()).abs() < 1e-14,
                        "({a}, {b}) n = {n}"
                    );
                }
            }
        }
    }
}
