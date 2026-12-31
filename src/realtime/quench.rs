//
// Project : RustED (风荷)
// File    : src/realtime/quench.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the evolution of a thermal state under a constant
//           Hamiltonian after a quench
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::{DiagonalizationOpts, Diagonalized};
use crate::error::Error;
use crate::hilbert::Space;
use crate::operators::Expr;
use crate::thermal::ThermalState;

use crate::diagonalization::diagonalize;
use crate::symmetry::check_block_invariance;

/// The evolution of the thermal state of `h0` under the constant `h1`
/// after a quench at `t = 0`, block by block:
/// `rho(t) = e^{-i h1 t} rho0 e^{i h1 t}`.
#[derive(Clone, Debug)]
pub struct SpectralQuench {
    /// The post-quench Hamiltonian in its eigenbases.
    post: Diagonalized,

    /// Per block, the initial density matrix in the eigenbasis of the
    /// post-quench Hamiltonian,
    /// `M_kl = sum_s w_s c_sk conj(c_sl)` with `c_sk = <k|s>` the
    /// overlap of the eigenstates.
    initial: Vec<DenseMat>,
}

impl SpectralQuench {
    /// The quench from the thermal state of `h0` at the inverse
    /// temperature `beta` to the constant `h1`, on the `blocks`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` if either Hamiltonian does not keep
    /// a projected block (`check_block_invariance`), and the errors of
    /// `diagonalize` and `ThermalState::new`.
    pub fn quench_constant(
        h0: &Expr,
        h1: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        opts: &DiagonalizationOpts,
    ) -> Result<SpectralQuench, Error> {
        if blocks
            .iter()
            .any(|block| matches!(block, BlockBasis::Projected(_)))
        {
            check_block_invariance(space, h0, blocks, 1e-12)?;
            check_block_invariance(space, h1, blocks, 1e-12)?;
        }
        let pre = diagonalize(h0, space, blocks, opts)?;
        let thermal = ThermalState::new(pre, beta)?;
        let post = diagonalize(h1, space, blocks, opts)?;
        let pre = thermal.diagonalized();
        let mut initial = Vec::with_capacity(post.blocks().len());
        for (b, block) in post.blocks().iter().enumerate() {
            // c_sk = sum_p conj(V1[p, k]) V0[p, s]
            let overlap = block.evecs.adjoint().matmul(&pre.blocks()[b].evecs);
            let mut scaled = overlap.clone();
            let weights = thermal.weights(b);
            for (s, w) in weights.iter().enumerate() {
                for k in 0..overlap.nrows() {
                    scaled.set(k, s, overlap.get(k, s).scale(*w));
                }
            }
            let m = scaled
                .matmul(&overlap.adjoint())
                .scaled(Complex::from(1.0 / thermal.shifted_partition_function()));
            initial.push(m);
        }
        Ok(SpectralQuench { post, initial })
    }

    /// The post-quench Hamiltonian in its eigenbases.
    pub fn post_quench(&self) -> &Diagonalized {
        &self.post
    }

    /// The initial density matrix of the block `index` in the
    /// eigenbasis of the post-quench Hamiltonian.
    pub fn initial_density_matrix(&self, index: usize) -> &DenseMat {
        &self.initial[index]
    }

    /// `<A(t)> = Tr[rho(t) A]` on the `grid` for the block-diagonal
    /// operator `A`:
    /// `sum_kl M_kl (V^dag A V)_lk e^{-i (E_k - E_l) t}`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble_projected` and
    /// `Error::InvalidInput` for a non-finite time.
    pub fn expectation(&self, op: &Expr, grid: &[f64]) -> Result<Vec<Complex>, Error> {
        let mut out = vec![Complex::ZERO; grid.len()];
        for (b, block) in self.post.blocks().iter().enumerate() {
            let rotated = self
                .post
                .rotated(op, b, b, 0.0)?
                .unwrap_or_else(|| DenseMat::zeros(block.basis.len()));
            self.accumulate(b, &rotated, grid, &mut out)?;
        }
        Ok(out)
    }

    /// `<A(t)> = Tr[rho(t) A]` on the `grid` for the arbitrary finite
    /// matrix `A` in the basis of the block `basis` (`A` need not be
    /// Hermitian).
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block, a matrix of
    /// the wrong shape, a non-finite element or a non-finite time.
    pub fn expectation_matrix(
        &self,
        basis: &BlockBasis,
        a: &DenseMat,
        grid: &[f64],
    ) -> Result<Vec<Complex>, Error> {
        let b = self.post.index_of(basis)?;
        let block = &self.post.blocks()[b];
        let n = block.basis.len();
        if a.nrows() != n || a.ncols() != n {
            return Err(Error::InvalidInput(format!(
                "SpectralQuench::expectation_matrix: the matrix is {}x{}, the block has {n} states",
                a.nrows(),
                a.ncols()
            )));
        }
        if a.as_slice().iter().any(|z| !z.is_finite()) {
            return Err(Error::InvalidInput(
                "SpectralQuench::expectation_matrix: non-finite element".to_owned(),
            ));
        }
        let rotated = block.evecs.adjoint().matmul(a).matmul(&block.evecs);
        let mut out = vec![Complex::ZERO; grid.len()];
        self.accumulate(b, &rotated, grid, &mut out)?;
        Ok(out)
    }

    /// `rho(t)` on the block `basis` at the time `t`, in the basis of
    /// the block: `e^{-i h1 t} rho0 e^{i h1 t}` rebuilt from the initial
    /// density matrix in the eigenbasis of the post-quench Hamiltonian.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or a non-finite
    /// time.
    pub fn density_matrix(&self, basis: &BlockBasis, t: f64) -> Result<DenseMat, Error> {
        let b = self.post.index_of(basis)?;
        let block = &self.post.blocks()[b];
        if !t.is_finite() {
            return Err(Error::InvalidInput(format!(
                "SpectralQuench: the time {t} is not finite"
            )));
        }
        let n = block.basis.len();
        let mut f = DenseMat::zeros(n);
        for k in 0..n {
            for l in 0..n {
                let phase = Complex::from_polar(1.0, -(block.evals[k] - block.evals[l]) * t);
                f.set(k, l, self.initial[b].get(k, l) * phase);
            }
        }
        Ok(block.evecs.matmul(&f).matmul(&block.evecs.adjoint()))
    }

    /// Add the contribution of the block `b` to the expectation values
    /// on the `grid`: `A` rotated to the eigenbasis of the block.
    fn accumulate(
        &self,
        b: usize,
        rotated: &DenseMat,
        grid: &[f64],
        out: &mut [Complex],
    ) -> Result<(), Error> {
        let evals = &self.post.blocks()[b].evals;
        let m = &self.initial[b];
        for (i, &t) in grid.iter().enumerate() {
            if !t.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "SpectralQuench: the time {t} is not finite"
                )));
            }
            let mut sum = Complex::ZERO;
            for k in 0..evals.len() {
                for l in 0..evals.len() {
                    let phase = Complex::from_polar(1.0, -(evals[k] - evals[l]) * t);
                    sum += (m.get(k, l) * phase) * rotated.get(l, k);
                }
            }
            out[i] += sum;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    use crate::blocks::Projection;
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Factor, FactorId, Sector, Spin};
    use crate::operators::{Elem, Term};

    use crate::dense::eigh;
    use crate::models::hubbard_chain;
    use crate::testing::{fock_blocks, hermitian, hubbard, mixed_blocks, thermal};

    /// The grid of the tests.
    const GRID: [f64; 5] = [0.0, 0.3, 1.7, 4.0, 12.5];

    /// The number operator of the mode `id`.
    fn number(id: FactorId) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Number(id)])
    }

    /// The Hubbard dimer `(t, u, mu)` and its blocks.
    fn dimer(t: f64, u: f64, mu: f64) -> (Space, Expr, Vec<BlockBasis>) {
        let model = hubbard_chain(2, t, u, mu).expect("chain");
        let blocks = fock_blocks(&model.space);
        (model.space, model.hamiltonian, blocks)
    }

    /// The sum of all occupations.
    fn total(space: &Space) -> Expr {
        Expr::from_terms(
            space
                .storage_order()
                .iter()
                .map(|id| Term::new(Complex::ONE, vec![Elem::Number(*id)]))
                .collect(),
        )
    }

    /// A localized one-particle state is invariant under the total
    /// number, but not under the hopping Hamiltonian.
    #[test]
    fn both_quench_hamiltonians_must_preserve_each_projection() {
        let (space, hopping) = hubbard(3, 1.0, 4.0, 0.7);
        let number = total(&space);
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("one particle");
        let mut localized = DenseMat::zeros_shape(one.len(), 1);
        localized.set(0, 0, Complex::ONE);
        let blocks = [BlockBasis::Projected(
            Projection::new(one, localized).expect("projection"),
        )];
        let quench = |before, after| {
            SpectralQuench::quench_constant(
                before,
                after,
                &space,
                &blocks,
                0.8,
                &DiagonalizationOpts::default(),
            )
        };
        quench(&number, &number).expect("invariant projections");
        assert!(matches!(
            quench(&hopping, &number),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            quench(&number, &hopping),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Without a quench the observables stay at their thermal values.
    #[test]
    fn no_quench_is_the_thermal_state() {
        let (space, h, blocks) = dimer(0.5, 1.0, 0.3);
        let state = thermal(&h, &space, 5.0);
        let rt = SpectralQuench::quench_constant(
            &h,
            &h,
            &space,
            &blocks,
            5.0,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        for id in space.storage_order() {
            let values = rt.expectation(&number(*id), &GRID).expect("n(t)");
            let n = Complex::from(state.occupation(*id).expect("n"));
            for v in &values {
                assert!((*v - n).abs() < 1e-13, "{v:?} vs {n:?}");
            }
        }
    }

    /// The particle number is conserved under any quench.
    #[test]
    fn particle_number_is_conserved() {
        let (space0, h0, blocks) = dimer(0.5, 1.0, 0.3);
        let (space1, h1, _) = dimer(1.2, 0.4, -0.1);
        assert_eq!(space0, space1);
        let rt = SpectralQuench::quench_constant(
            &h0,
            &h1,
            &space0,
            &blocks,
            5.0,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        let values = rt.expectation(&total(&space0), &GRID).expect("N(t)");
        for v in &values {
            assert!((v.re - values[0].re).abs() < 1e-14);
            assert!(v.im.abs() < 1e-13);
        }
        assert!(values.iter().all(|v| v.re > 0.0));
    }

    /// The expectations agree with the spectral propagator
    /// `U(t) = V e^{-i E t} V^dag` applied to the initial density
    /// matrix, for Hermitian and non-Hermitian observables and for a
    /// complex Hamiltonian.
    #[test]
    fn the_quench_matches_the_spectral_propagator() {
        let mut rng = Xorshift64::new(31);
        let (space, h0, blocks) = dimer(0.5, 1.0, 0.3);
        let (_, h1, _) = dimer(1.0, 0.6, 0.1);
        let beta = 5.0;
        let rt = SpectralQuench::quench_constant(
            &h0,
            &h1,
            &space,
            &blocks,
            beta,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        let state = thermal(&h0, &space, beta);
        let pre = state.diagonalized();
        let n2 = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let basis = BlockBasis::Fock(n2.clone());
        let post_block = &rt.post_quench().blocks()[2];
        let pre_block = &pre.blocks()[2];
        let dim = basis.len();
        // rho0 = V0 w V0^dag / Z in the Fock basis
        let mut rho0 = DenseMat::zeros(dim);
        for q in 0..dim {
            for p in 0..dim {
                let mut x = Complex::ZERO;
                for (s, w) in state.weights(2).iter().enumerate() {
                    x += (pre_block.evecs.get(q, s) * pre_block.evecs.get(p, s).conj()).scale(*w);
                }
                rho0.set(q, p, x);
            }
        }
        let rho0 = rho0.scaled(Complex::from(1.0 / state.shifted_partition_function()));
        let hermitian = hermitian(dim, false, &mut rng);
        let mut asym = DenseMat::zeros(dim);
        for i in 0..dim {
            for j in 0..dim {
                asym.set(
                    i,
                    j,
                    Complex::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5),
                );
            }
        }
        let double = Expr::new(
            Complex::ONE,
            vec![
                Elem::Number(space.storage_order()[0]),
                Elem::Number(space.storage_order()[1]),
            ],
        );
        for t in GRID {
            // U(t) = V1 e^{-i E t} V1^dag
            let mut phase = DenseMat::zeros(dim);
            for (k, e) in post_block.evals.iter().enumerate() {
                phase.set(k, k, Complex::from_polar(1.0, -e * t));
            }
            let u = post_block
                .evecs
                .matmul(&phase)
                .matmul(&post_block.evecs.adjoint());
            let rho_t = u.matmul(&rho0).matmul(&u.adjoint());
            let trace = |a: &DenseMat| -> Complex {
                let mut x = Complex::ZERO;
                for i in 0..dim {
                    for j in 0..dim {
                        x += rho_t.get(i, j) * a.get(j, i);
                    }
                }
                x
            };
            let want = trace(&hermitian);
            let got = rt
                .expectation_matrix(&basis, &hermitian, &[t])
                .expect("hermitian")[0];
            assert!((got - want).abs() < 1e-13, "{got:?} vs {want:?}");
            assert!(got.im.abs() < 1e-13);
            let want = trace(&asym);
            let got = rt
                .expectation_matrix(&basis, &asym, &[t])
                .expect("asymmetric")[0];
            assert!((got - want).abs() < 1e-13, "{got:?} vs {want:?}");
            let got = rt.density_matrix(&basis, t).expect("rho");
            for i in 0..dim {
                for j in 0..dim {
                    assert!((got.get(i, j) - rho_t.get(i, j)).abs() < 1e-13);
                }
            }
        }
        // the double occupancy of site 0 through the expression interface
        let values = rt.expectation(&double, &GRID).expect("d(t)");
        assert!(values.iter().all(|v| v.im.abs() < 1e-13 && v.re >= -1e-13));
        assert!(rt.density_matrix(&basis, 0.0).expect("rho").trace().re > 0.0);

        // a complex Hamiltonian
        let ids = [FactorId::new(0), FactorId::new(1)];
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 1,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("Space::new");
        let hop = Complex::new(0.0, 0.4);
        let h0 = Expr::from_terms(vec![
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[0])]),
            Term::new(Complex::from(-0.3), vec![Elem::Number(ids[1])]),
            Term::new(hop, vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])]),
            Term::new(
                hop.conj(),
                vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
            ),
        ]);
        let h1 = Expr::from_terms(vec![Term::new(
            Complex::from(0.7),
            vec![Elem::Number(ids[0])],
        )]);
        let blocks = fock_blocks(&space);
        let rt = SpectralQuench::quench_constant(
            &h0,
            &h1,
            &space,
            &blocks,
            4.0,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        // the hopping operator does not commute with the post-quench
        // Hamiltonian `0.7 n_0`: its thermal value is zero and it
        // oscillates afterwards
        let hop = Expr::from_terms(vec![
            Term::new(
                Complex::ONE,
                vec![Elem::Create(ids[0]), Elem::Annihilate(ids[1])],
            ),
            Term::new(
                Complex::ONE,
                vec![Elem::Create(ids[1]), Elem::Annihilate(ids[0])],
            ),
        ]);
        let values = rt.expectation(&hop, &GRID).expect("hop(t)");
        assert!(values.iter().all(|v| v.im.abs() < 1e-13));
        assert!(values[0].abs() < 1e-13);
        assert!(values.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-3));
    }

    /// `expectation` is the spectral sum with the dense blocks of the
    /// operator, bit for bit: Fock blocks and projected blocks, an
    /// operator without elements on a block.
    #[test]
    fn expectation_is_the_rotated_dense_block() {
        let (space, h0) = hubbard(3, 1.0, 4.0, 0.7);
        let h1 = hubbard(3, 0.9, 3.5, 0.7).1;
        let mut rng = Xorshift64::new(2026_1205);
        // The old arbitrary rectangular transforms are not invariant.
        let invalid = mixed_blocks(&space, &mut rng);
        assert!(matches!(
            SpectralQuench::quench_constant(
                &h0,
                &h1,
                &space,
                &invalid,
                0.8,
                &DiagonalizationOpts::default(),
            ),
            Err(Error::InvalidInput(_))
        ));
        // Keep the complex rotations and rectangular projections, but
        // rotate within spin sectors preserved by both Hamiltonians.
        let mut blocks = fock_blocks(&space);
        for (n, block) in blocks.iter_mut().enumerate().skip(1).step_by(2) {
            let parent = block.sector();
            let subspace = if n == 1 {
                parent.clone()
            } else {
                Sector::new(&space, &[Charge::NUp(n.div_ceil(2)), Charge::NDown(n / 2)])
                    .expect("spin sector")
            };
            let (_, rotation) =
                eigh(&hermitian(subspace.len(), false, &mut rng)).expect("rotation");
            let mut transform = DenseMat::zeros_shape(parent.len(), subspace.len());
            for (i, &state) in subspace.states().iter().enumerate() {
                let row = parent.position(state).expect("state in parent");
                for j in 0..subspace.len() {
                    transform.set(row, j, rotation.get(i, j));
                }
            }
            *block = BlockBasis::Projected(
                Projection::new(parent.clone(), transform).expect("projection"),
            );
        }
        let real = SpectralQuench::quench_constant(
            &h0,
            &h1,
            &space,
            &blocks,
            0.8,
            &DiagonalizationOpts::default(),
        )
        .expect("quench");
        let ids = space.storage_order();
        let number = |id: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(id)]);
        let hop = |a: FactorId, b: FactorId| {
            Expr::new(Complex::ONE, vec![Elem::Create(a), Elem::Annihilate(b)])
        };
        let ops = [
            hop(ids[0], ids[1]),
            number(ids[3]),
            Expr::new(
                Complex::ONE,
                vec![Elem::Number(ids[2]), Elem::Number(ids[5])],
            ),
            hop(ids[4], ids[1]) + number(ids[0]).scale(Complex::new(0.3, 0.2)),
            h1.clone(),
        ];
        for op in &ops {
            let mut expected = vec![Complex::ZERO; GRID.len()];
            for (b, block) in real.post.blocks().iter().enumerate() {
                let basis = &block.basis;
                let dense = op
                    .assemble_projected(&real.post.space, basis, basis, 0.0)
                    .expect("block");
                let rotated = block.evecs.adjoint().matmul(&dense).matmul(&block.evecs);
                real.accumulate(b, &rotated, &GRID, &mut expected)
                    .expect("accumulate");
            }
            assert_eq!(real.expectation(op, &GRID).expect("expectation"), expected);
        }
        // an operator that leaves a block has no expectation value
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        assert!(matches!(
            real.expectation(&leaving, &GRID),
            Err(Error::InvalidInput(_))
        ));
    }
}
