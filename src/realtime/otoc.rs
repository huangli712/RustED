//
// Project : RustED (风荷)
// File    : src/realtime/otoc.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the out-of-time-order correlator of an evolution
//

use crate::complex::Complex;
use crate::error::Error;
use crate::realtime::evolution::Evolution;

/// `F(t_n) = Tr[rho0 W^dag(t_n) V W(t_n) V]` at `t_n = n dt`,
/// `n = 0..=nsteps`, of two operators stored by the `evolution`: the
/// tracked annihilation operators come first, then the observables, the
/// index space of `Evolution::expectation_matrix`. `V` is taken at
/// `t = 0`; `W` need not be Hermitian. No parity is required: the
/// product is of an even parity on its own.
///
/// # Errors
/// Returns `Error::InvalidInput` for an operator out of range.
pub fn otoc(evolution: &Evolution, w: usize, v: usize) -> Result<Vec<Complex>, Error> {
    (0..=evolution.nsteps())
        .map(|n| evolution.chain(&[(w, n, true), (v, 0, false), (w, n, false), (v, 0, false)]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Sector, Space, Spin};
    use crate::linalg::{Matrix, eigh};
    use crate::models::{KanamoriParams, kanamori_cluster};
    use crate::ops::{Elem, Expr, Term, constant};
    use crate::realtime::{Evolution, EvolutionOpts, Tracked};
    use crate::testing::{fock_blocks, hubbard, thermal};

    /// `1 - 2 n` of the `mode`.
    fn flip(mode: FactorId) -> Expr {
        constant(Complex::ONE) - Expr::new(Complex::from(2.0), vec![Elem::Number(mode)])
    }

    /// `n` of the `mode`.
    fn occupation(mode: FactorId) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Number(mode)])
    }

    /// A single fermionic level of the energy `eps`: its space,
    /// Hamiltonian and mode.
    fn level(eps: f64) -> (Space, Expr, FactorId) {
        let mode = FactorId::new(0);
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("Space::new");
        let h = Expr::new(Complex::from(eps), vec![Elem::Number(mode)]);
        (space, h, mode)
    }

    /// The evolution of the thermal state of `h0` under the constant
    /// `h1` for `nt` steps, the `tracked` operators stored.
    fn evolve(
        h0: &Expr,
        h1: &Expr,
        nt: usize,
        dt: f64,
        beta: f64,
        space: &Space,
        tracked: Tracked<Expr>,
    ) -> Evolution {
        Evolution::quench(
            h0,
            h1,
            nt,
            space,
            &fock_blocks(space),
            tracked,
            &EvolutionOpts::new(dt, beta),
        )
        .expect("evolution")
    }

    /// The matrix of the expression on the whole space.
    fn dense(space: &Space, expr: &Expr) -> Matrix {
        let all = Sector::new(space, &[]).expect("sector");
        expr.assemble(space, &all, &all, 0.0).expect("assemble")
    }

    /// The operator product `a b`, term by term.
    fn product(a: &Expr, b: &Expr) -> Expr {
        let mut terms = Vec::with_capacity(a.terms.len() * b.terms.len());
        for x in &a.terms {
            for y in &b.terms {
                let mut ops = x.ops.clone();
                ops.extend_from_slice(&y.ops);
                terms.push(Term::new(x.coef.at(0.0) * y.coef.at(0.0), ops));
            }
        }
        Expr::from_terms(terms)
    }

    /// The diagonal matrix of the `values`.
    fn diagonal(values: &[Complex]) -> Matrix {
        let mut out = Matrix::zeros(values.len());
        for (i, &z) in values.iter().enumerate() {
            out.set(i, i, z);
        }
        out
    }

    /// The trace of the square matrix `a`.
    fn trace(a: &Matrix) -> Complex {
        (0..a.nrows())
            .map(|i| a.get(i, i))
            .fold(Complex::ZERO, |x, y| x + y)
    }

    /// The largest distance between two sequences of equal length.
    fn worst(found: &[Complex], expected: &[Complex]) -> f64 {
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
    }

    /// `F(t_n)` by the dense definition
    /// `Tr[rho0 U^dag(t) W^dag U(t) V U^dag(t) W U(t) V]`: `U` the
    /// evolution of `h1`, `rho0` the thermal state of `h0`.
    fn reference(
        h0: &Matrix,
        h1: &Matrix,
        w: &Matrix,
        v: &Matrix,
        beta: f64,
        nt: usize,
        dt: f64,
    ) -> Vec<Complex> {
        // the thermal density matrix of `h0`
        let (e0, x0) = eigh(h0).expect("eigh");
        let emin = e0.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<Complex> = e0
            .iter()
            .map(|e| Complex::from((-beta * (e - emin)).exp()))
            .collect();
        let z = weights.iter().map(|z| z.re).sum::<f64>();
        let rho = x0
            .matmul(&diagonal(&weights))
            .matmul(&x0.adjoint())
            .scale(Complex::from(1.0 / z));
        // the propagators of `h1`
        let (e1, x1) = eigh(h1).expect("eigh");
        (0..=nt)
            .map(|n| {
                let t = n as f64 * dt;
                let phases: Vec<Complex> = e1
                    .iter()
                    .map(|e| Complex::from_polar(1.0, -e * t))
                    .collect();
                let u = x1.matmul(&diagonal(&phases)).matmul(&x1.adjoint());
                let wt = u.adjoint().matmul(w).matmul(&u);
                // `rho0 W^dag(t) V W(t) V`
                let m = rho.matmul(&wt.adjoint()).matmul(v).matmul(&wt).matmul(v);
                trace(&m)
            })
            .collect()
    }

    /// The Hubbard dimer against the dense definition, with a Hermitian
    /// `W` and with the tracked annihilation operator, which is not
    /// Hermitian: the adjoint is the one of the stored blocks.
    #[test]
    fn the_dimer_matches_the_dense_definition() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (nt, dt, beta) = (24, 0.07, 5.0);
        let mode = FactorId::new(0);
        let (w, v) = (flip(mode), occupation(FactorId::new(2)));
        let evolution = evolve(
            &h,
            &h,
            nt,
            dt,
            beta,
            &space,
            Tracked {
                modes: &[mode],
                observables: &[w.clone(), v.clone()],
            },
        );
        let (dense_h, dense_v) = (dense(&space, &h), dense(&space, &v));
        // `W` the first observable, `V` the second
        let found = otoc(&evolution, 1, 2).expect("otoc");
        let expected = reference(
            &dense_h,
            &dense_h,
            &dense(&space, &w),
            &dense_v,
            beta,
            nt,
            dt,
        );
        let missed = worst(&found, &expected);
        assert!(missed <= 1e-12, "{missed}");
        // `W` the tracked annihilation operator
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]);
        let found = otoc(&evolution, 0, 2).expect("otoc");
        let expected = reference(
            &dense_h,
            &dense_h,
            &dense(&space, &c),
            &dense_v,
            beta,
            nt,
            dt,
        );
        let missed = worst(&found, &expected);
        assert!(missed <= 1e-12, "{missed}");
    }

    /// The Kanamori atom against the dense definition.
    #[test]
    fn the_kanamori_atom_matches_the_dense_definition() {
        let cluster =
            kanamori_cluster(&KanamoriParams::uniform(3, 4.0, 3.0, 0.5)).expect("cluster");
        let (space, h) = (&cluster.space, &cluster.hamiltonian);
        let (nt, dt, beta) = (16, 0.05, 3.0);
        let (w, v) = (flip(FactorId::new(0)), flip(FactorId::new(3)));
        let evolution = evolve(
            h,
            h,
            nt,
            dt,
            beta,
            space,
            Tracked {
                modes: &[],
                observables: &[w.clone(), v.clone()],
            },
        );
        let found = otoc(&evolution, 0, 1).expect("otoc");
        let expected = reference(
            &dense(space, h),
            &dense(space, h),
            &dense(space, &w),
            &dense(space, &v),
            beta,
            nt,
            dt,
        );
        let missed = worst(&found, &expected);
        assert!(missed <= 1e-12, "{missed}");
    }

    /// `F = 1` when `W = V` is Hermitian and unitary and commutes with
    /// the Hamiltonian, and it leaves `1` as soon as the Hamiltonian
    /// does not conserve it.
    #[test]
    fn a_conserved_flip_keeps_f_at_one() {
        let (nt, dt, beta) = (20, 0.1, 5.0);
        let (space, h, mode) = level(0.7);
        let w = flip(mode);
        let evolution = evolve(
            &h,
            &h,
            nt,
            dt,
            beta,
            &space,
            Tracked {
                modes: &[],
                observables: std::slice::from_ref(&w),
            },
        );
        let found = otoc(&evolution, 0, 0).expect("otoc");
        let missed = found
            .iter()
            .map(|f| (*f - Complex::ONE).abs())
            .fold(0.0, f64::max);
        assert!(missed <= 1e-12, "{missed}");
        // on the dimer the hopping does not conserve `n_0`
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let w = flip(FactorId::new(0));
        let evolution = evolve(
            &h,
            &h,
            nt,
            dt,
            beta,
            &space,
            Tracked {
                modes: &[],
                observables: std::slice::from_ref(&w),
            },
        );
        let found = otoc(&evolution, 0, 0).expect("otoc");
        let missed = found
            .iter()
            .map(|f| (*f - Complex::ONE).abs())
            .fold(0.0, f64::max);
        assert!(missed > 1e-3, "{missed}");
    }

    /// The counterexample `H = eps n`, `W = c + c^dag`, `V = 1 - 2 n`:
    /// `W(t)` anticommutes with `V` at every time and `F = -1`, at any
    /// temperature.
    #[test]
    fn a_level_turns_the_flip_to_minus_one() {
        for beta in [0.0, 5.0] {
            let (space, h, mode) = level(0.7);
            let (nt, dt) = (20, 0.1);
            let w = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)])
                + Expr::new(Complex::ONE, vec![Elem::Create(mode)]);
            let v = flip(mode);
            let evolution = evolve(
                &h,
                &h,
                nt,
                dt,
                beta,
                &space,
                Tracked {
                    modes: &[],
                    observables: &[w, v],
                },
            );
            let found = otoc(&evolution, 0, 1).expect("otoc");
            let missed = found
                .iter()
                .map(|f| (*f + Complex::ONE).abs())
                .fold(0.0, f64::max);
            assert!(missed <= 1e-12, "beta {beta}: {missed}");
        }
    }

    /// At `t = 0` the correlator is the thermal expectation value of
    /// `W^dag V W V`.
    #[test]
    fn the_start_is_the_thermal_expectation() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (mode, nt, dt, beta) = (FactorId::new(0), 4, 0.1, 5.0);
        let (w, v) = (flip(mode), occupation(FactorId::new(2)));
        let evolution = evolve(
            &h,
            &h,
            nt,
            dt,
            beta,
            &space,
            Tracked {
                modes: &[mode],
                observables: &[w.clone(), v.clone()],
            },
        );
        let state = thermal(&h, &space, beta);
        let product_of = |w: &Expr| product(&product(&product(&w.dagger(), &v), w), &v);
        let found = otoc(&evolution, 1, 2).expect("otoc");
        let expected = state.expectation(&product_of(&w)).expect("expectation");
        let missed = (found[0] - expected).abs();
        assert!(missed <= 1e-12, "{missed}");
        // and for the tracked annihilation operator
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]);
        let found = otoc(&evolution, 0, 2).expect("otoc");
        let expected = state.expectation(&product_of(&c)).expect("expectation");
        let missed = (found[0] - expected).abs();
        assert!(missed <= 1e-12, "{missed}");
    }

    /// At infinite temperature `1 - Re F` is the symmetric
    /// out-of-time-order correlator
    /// `Tr[rho0 [W(t), V]^dag [W(t), V]] / 2` of Hermitian unitary
    /// operators.
    #[test]
    fn at_infinite_temperature_it_is_the_symmetric_correlator() {
        let (space, h) = hubbard(2, -0.6, 1.4, 0.2);
        let (nt, dt, beta) = (24, 0.07, 0.0);
        let (w, v) = (flip(FactorId::new(0)), flip(FactorId::new(2)));
        let evolution = evolve(
            &h,
            &h,
            nt,
            dt,
            beta,
            &space,
            Tracked {
                modes: &[],
                observables: &[w.clone(), v.clone()],
            },
        );
        let found = otoc(&evolution, 0, 1).expect("otoc");
        // the propagators of `h`
        let dense_h = dense(&space, &h);
        let (e, x) = eigh(&dense_h).expect("eigh");
        let (dense_w, dense_v) = (dense(&space, &w), dense(&space, &v));
        let dim = dense_h.nrows() as f64;
        for (n, f) in found.iter().enumerate() {
            let phases: Vec<Complex> = e
                .iter()
                .map(|e| Complex::from_polar(1.0, -e * n as f64 * dt))
                .collect();
            let u = x.matmul(&diagonal(&phases)).matmul(&x.adjoint());
            let wt = u.adjoint().matmul(&dense_w).matmul(&u);
            // `[W(t), V]`
            let mut commutator = wt.matmul(&dense_v);
            let vw = dense_v.matmul(&wt);
            for i in 0..commutator.nrows() {
                for j in 0..commutator.ncols() {
                    commutator.set(i, j, commutator.get(i, j) - vw.get(i, j));
                }
            }
            let squared = commutator.adjoint().matmul(&commutator);
            let symmetric = trace(&squared).scale(0.5 / dim);
            let missed = (Complex::from(1.0 - f.re) - symmetric).abs();
            assert!(missed <= 1e-12, "t_{n}: {missed}");
        }
    }

    /// An operator out of range is refused.
    #[test]
    fn an_operator_out_of_range_is_refused() {
        let (space, h, mode) = level(0.7);
        let w = flip(mode);
        let evolution = evolve(
            &h,
            &h,
            4,
            0.1,
            5.0,
            &space,
            Tracked {
                modes: &[],
                observables: std::slice::from_ref(&w),
            },
        );
        assert!(otoc(&evolution, 0, 0).is_ok());
        assert!(otoc(&evolution, 1, 0).is_err());
        assert!(otoc(&evolution, 0, 1).is_err());
    }
}
