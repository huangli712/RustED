//
// Project : RustED (风荷)
// File    : src/greens/equilibrium_time.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : tests of the equilibrium real-time Green's functions of the
//           Lehmann representation
//

#[cfg(test)]
mod tests {
    use fir::complex::Complex;
    use fir::linalg::DenseMat;

    use crate::dense::MatrixExt;
    use crate::greens::{LehmannOpts, SingleParticleGreen};
    use crate::hilbert::{FactorId, Sector};
    use crate::operators::{Elem, Expr};
    use crate::thermal::ThermalState;

    use crate::dense::eigh;
    use crate::greens::lehmann_single;
    use crate::testing::{hubbard, thermal};

    /// The times of the tests.
    const GRID: [f64; 6] = [0.0, 0.3, 1.7, 4.0, 12.5, -0.9];

    /// The Lehmann representation of the diagonal channel of `a`.
    fn diagonal(state: &ThermalState, a: FactorId) -> SingleParticleGreen {
        let opts = LehmannOpts {
            channels: vec![(a, a)],
            ..Default::default()
        };
        lehmann_single(state, opts).expect("lehmann")
    }

    /// The greater, lesser and retarded components of the mode `a` of
    /// the Hubbard dimer agree with the dense propagation
    /// `-i Tr[rho c(t) c^dag]`, `+i Tr[rho c^dag c(t)]`, `c(t) = U^dag c U`.
    #[test]
    fn dimer_matches_the_dense_propagation() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let beta = 8.0;
        let state = thermal(&h, &space, beta);
        let a = space.storage_order()[0];
        let lehmann = diagonal(&state, a);
        let gtr = lehmann.greens_gtr(0, 0, &GRID).expect("gtr");
        let les = lehmann.greens_les(0, 0, &GRID).expect("les");
        let ret = lehmann.greens_ret(0, 0, &GRID).expect("ret");

        let all = Sector::new(&space, &[]).expect("sector");
        let dense = h.assemble(&space, &all, &all, 0.0).expect("assemble");
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(a)])
            .assemble(&space, &all, &all, 0.0)
            .expect("c");
        let n = dense.nrows();
        let (evals, evecs) = eigh(&dense).expect("eigh");
        let emin = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = evals.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let mut rho = DenseMat::zeros(n);
        for (i, &w) in weights.iter().enumerate() {
            rho.set(i, i, Complex::from(w / z));
        }
        let rho = evecs.matmul(&rho).matmul(&evecs.adjoint());
        for (i, &t) in GRID.iter().enumerate() {
            let mut u = DenseMat::zeros(n);
            for (k, &e) in evals.iter().enumerate() {
                u.set(k, k, Complex::from_polar(1.0, -e * t));
            }
            let u = evecs.matmul(&u).matmul(&evecs.adjoint());
            let c_fock = u.adjoint().matmul(&c).matmul(&u);
            let g = rho.matmul(&c_fock).matmul(&c.adjoint());
            let l = rho.matmul(&c.adjoint()).matmul(&c_fock);
            let mut sum_g = Complex::ZERO;
            let mut sum_l = Complex::ZERO;
            for k in 0..n {
                sum_g += g.get(k, k);
                sum_l += l.get(k, k);
            }
            let g = sum_g * Complex::new(0.0, -1.0);
            let l = sum_l * Complex::new(0.0, 1.0);
            assert!(
                (gtr[i] - g).abs() < 1e-13,
                "G^> at t = {t}: {} vs {g}",
                gtr[i]
            );
            assert!(
                (les[i] - l).abs() < 1e-13,
                "G^< at t = {t}: {} vs {l}",
                les[i]
            );
            assert!((ret[i] - (g - l)).abs() < 1e-13, "G^R at t = {t}");
        }

        let defect = gtr[0] - les[0] + Complex::new(0.0, 1.0);
        assert!(defect.abs_sqr() <= 1e-20);
        let defect = ret[0] + Complex::new(0.0, 1.0);
        assert!(defect.abs_sqr() <= 1e-20);
        let occupation = state.n(a).expect("n");
        assert!((les[0] - Complex::new(0.0, occupation)).abs() < 1e-14);
        assert!((ret[5] - (gtr[5] - les[5])).abs() < 1e-14);
    }

    /// Channels that were not computed and non-finite times are
    /// rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 4.0);
        let lehmann = diagonal(&state, space.storage_order()[0]);
        assert!(lehmann.greens_gtr(0, 1, &[0.0]).is_err());
        assert!(lehmann.greens_les(1, 0, &[0.0]).is_err());
        assert!(lehmann.greens_ret(0, 0, &[f64::NAN]).is_err());
    }
}
