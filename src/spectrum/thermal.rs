//
// Project : RustED (风荷)
// File    : src/spectrum/thermal.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal state of diagonalized blocks and its
//           expectation values
//

use crate::basis::{BlockBasis, FactorId};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::{Elem, Expr};
use crate::spectrum::Diagonalized;

/// The thermal state of a diagonalized Hamiltonian.
#[derive(Clone, Debug)]
pub struct ThermalState {
    /// The diagonalized Hamiltonian.
    pub(super) diag: Diagonalized,

    /// The inverse temperature.
    pub(super) beta: f64,

    /// The Boltzmann weights `e^{-beta (E_n - E_min)}` of every block.
    pub(super) weights: Vec<Vec<f64>>,

    /// `Z_shift`, the sum of the weights.
    pub(super) z_shift: f64,
}

impl ThermalState {
    /// The thermal state of `diag` at the inverse temperature `beta`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `beta` that is not finite or
    /// negative, or for a spectrum without any state.
    pub fn new(diag: Diagonalized, beta: f64) -> Result<ThermalState, Error> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(Error::InvalidInput(format!(
                "ThermalState::new: beta must be finite and non-negative, got {beta}"
            )));
        }
        let weights: Vec<Vec<f64>> = diag
            .blocks
            .iter()
            .map(|block| {
                block
                    .evals
                    .iter()
                    .map(|e| (-beta * (e - diag.emin)).exp())
                    .collect()
            })
            .collect();
        let z_shift: f64 = weights.iter().flatten().sum();
        if z_shift == 0.0 {
            return Err(Error::InvalidInput(
                "ThermalState::new: the spectrum holds no state".to_owned(),
            ));
        }
        Ok(ThermalState {
            diag,
            beta,
            weights,
            z_shift,
        })
    }

    /// The inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// The smallest eigenvalue the weights are shifted by.
    pub fn energy_min(&self) -> f64 {
        self.diag.emin
    }

    /// `Z_shift = sum_n e^{-beta (E_n - E_min)}`.
    pub fn shifted_partition_function(&self) -> f64 {
        self.z_shift
    }

    /// The diagonalized Hamiltonian.
    pub fn diagonalized(&self) -> &Diagonalized {
        &self.diag
    }

    /// The Boltzmann weights of the eigenstates of the block `block`.
    pub fn weights(&self, block: usize) -> &[f64] {
        &self.weights[block]
    }

    /// The expectation value `sum_n w_n <n|O|n> / Z_shift` of the
    /// block-diagonal operator `op`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble_projected`: among others
    /// an operator that leaves a block has no thermal expectation
    /// value here.
    pub fn expectation(&self, op: &Expr) -> Result<Complex, Error> {
        let mut sum = Complex::ZERO;
        for (b, block) in self.diag.blocks.iter().enumerate() {
            // an operator diagonal in the Fock basis needs no matrix
            if let Some(diagonal) = self.diag.rotated_diagonal(op, b, 0.0)? {
                for (n, w) in self.weights[b].iter().enumerate() {
                    sum += diagonal[n].scale(*w);
                }
                continue;
            }
            let diagonal = self
                .diag
                .diagonal_of_rotated(op, b, b, 0.0)?
                .unwrap_or_else(|| vec![Complex::ZERO; block.basis.len()]);
            for (n, w) in self.weights[b].iter().enumerate() {
                sum += diagonal[n].scale(*w);
            }
        }
        Ok(sum.scale(1.0 / self.z_shift))
    }

    /// The expectation value `sum_n w_n (V^dag a V)_nn / Z_shift` of
    /// the arbitrary finite matrix `a`, in the basis of the block
    /// `basis` (`a` need not be Hermitian).
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block, a matrix of
    /// the wrong shape or a non-finite element.
    pub fn expectation_matrix(&self, basis: &BlockBasis, a: &Matrix) -> Result<Complex, Error> {
        let block = &self.diag.blocks[self.diag.index_of(basis)?];
        let n = block.basis.len();
        if a.nrows() != n || a.ncols() != n {
            return Err(Error::InvalidInput(format!(
                "ThermalState::expectation_matrix: the matrix is {}x{}, the block has {n} states",
                a.nrows(),
                a.ncols()
            )));
        }
        if a.raw().iter().any(|z| !z.is_finite()) {
            return Err(Error::InvalidInput(
                "ThermalState::expectation_matrix: non-finite element".to_owned(),
            ));
        }
        let diagonal = block
            .evecs
            .adjoint()
            .matmul(a)
            .diagonal_of_product(&block.evecs);
        let index = self.diag.index_of(basis)?;
        let mut sum = Complex::ZERO;
        for (k, w) in self.weights[index].iter().enumerate() {
            sum += diagonal[k].scale(*w);
        }
        Ok(sum.scale(1.0 / self.z_shift))
    }

    /// The density matrix `rho_ab = <c^dag_b c_a>` of the `modes`,
    /// row-major with `a` the row and `b` the column.
    ///
    /// # Errors
    /// Returns the errors of `Diagonalized::connect`.
    pub fn density_matrix(&self, modes: &[FactorId]) -> Result<Vec<Complex>, Error> {
        let k = modes.len();
        let mut rho = vec![Complex::ZERO; k * k];
        for b in 0..self.diag.blocks.len() {
            let linked: Vec<Vec<(usize, Matrix)>> = modes
                .iter()
                .map(|id| {
                    let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]);
                    self.diag.connect(&c, b, 0.0)
                })
                .collect::<Result<_, Error>>()?;
            for (a, links_a) in linked.iter().enumerate() {
                for (bb, links_b) in linked.iter().enumerate() {
                    for (ta, ca) in links_a {
                        for (tb, cb) in links_b {
                            if ta != tb {
                                continue;
                            }
                            for m in 0..ca.nrows() {
                                for (n, w) in self.weights[b].iter().enumerate() {
                                    let z = cb.get(m, n).conj() * ca.get(m, n);
                                    rho[a * k + bb] += z.scale(*w);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(rho.iter().map(|z| z.scale(1.0 / self.z_shift)).collect())
    }

    /// The occupation `<n_mode>`.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::density_matrix`.
    pub fn n(&self, mode: FactorId) -> Result<f64, Error> {
        Ok(self.density_matrix(&[mode])?[0].re)
    }

    /// The double occupancy `<n_up n_down>`.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::expectation`.
    pub fn d(&self, up: FactorId, down: FactorId) -> Result<f64, Error> {
        let op = Expr::new(Complex::ONE, vec![Elem::Number(up), Elem::Number(down)]);
        Ok(self.expectation(&op)?.re)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, Sector, Space, Spin};
    use crate::spectrum::{DiagOpts, diagonalize};

    use crate::testing::Rng;

    use crate::testing::{hermitian, hubbard, mixed_blocks, thermal};

    /// The Hubbard atom: `Z`, `n_up = n_down` and `d` against the
    /// closed forms.
    #[test]
    fn hubbard_atom_thermodynamics() {
        let (u, mu, beta) = (1.7, 0.6, 4.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let z = 1.0 + 2.0 * (beta * mu).exp() + (beta * (2.0 * mu - u)).exp();
        let n = ((beta * mu).exp() + (beta * (2.0 * mu - u)).exp()) / z;
        let d = (beta * (2.0 * mu - u)).exp() / z;
        let ids = space.original_order();
        assert!((state.n(ids[0]).expect("n") - n).abs() < 1e-14);
        assert!((state.n(ids[1]).expect("n") - n).abs() < 1e-14);
        assert!((state.d(ids[0], ids[1]).expect("d") - d).abs() < 1e-14);
        let z_shift = (-beta * mu).exp() + 2.0 + (-beta * (u - mu)).exp();
        assert!((state.shifted_partition_function() - z_shift).abs() < 1e-13);
        assert!((state.energy_min() + mu).abs() < 1e-12);
    }

    /// A single level: `Z_shift = 1 + e^{-beta (eps - E_min)}`.
    #[test]
    fn single_level_partition_function() {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("Space::new");
        let id = FactorId::new(0);
        let h = Expr::new(Complex::from(-1.0), vec![Elem::Number(id)]);
        let state = thermal(&h, &space, 1.0);
        assert!((state.shifted_partition_function() - (1.0 + (-1.0f64).exp())).abs() < 1e-14);
        assert!((state.energy_min() + 1.0).abs() < 1e-14);
        assert!((state.n(id).expect("n") - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-14);
        let physical =
            state.shifted_partition_function() * (-state.beta() * state.energy_min()).exp();
        assert!((physical - (1.0 + 1.0f64.exp())).abs() < 1e-13);
    }

    /// A spectrum without any state has no thermal state: `Z` would
    /// vanish and every expectation value would be undefined.
    #[test]
    fn an_empty_spectrum_is_rejected() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let diag = diagonalize(&h, &space, &[], &DiagOpts::default()).expect("no blocks");
        let err = ThermalState::new(diag, 1.0).expect_err("no state");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// `expectation_matrix` agrees with the expression of the same
    /// matrix and with a direct contraction, for Hermitian and
    /// non-symmetric matrices.
    #[test]
    fn expectation_matrix_contractions() {
        let mut rng = Rng(21);
        let (space, h) = hubbard(2, 0.5, 1.0, 0.5);
        let all = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let n = all.len();
        let diag = diagonalize(&h, &space, std::slice::from_ref(&all), &DiagOpts::default())
            .expect("diag");
        let state = ThermalState::new(diag, 3.0).expect("thermal");
        let a = hermitian(n, false, &mut rng);
        let via_matrix = state.expectation_matrix(&all, &a).expect("matrix");
        let via_expr = state
            .expectation(&Expr::from_dense_matrix(&space, all.sector(), &a).expect("import"))
            .expect("expr");
        assert!((via_matrix - via_expr).abs() < 1e-13);

        let mut asym = Matrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                asym.set(i, j, Complex::from(rng.next() - 0.5));
            }
        }
        let v = &state.diagonalized().blocks[0].evecs;
        let rotated = v.adjoint().matmul(&asym).matmul(v);
        let mut direct = Complex::ZERO;
        for (k, w) in state.weights(0).iter().enumerate() {
            direct += rotated.get(k, k).scale(*w);
        }
        direct = direct.scale(1.0 / state.shifted_partition_function());
        assert!((state.expectation_matrix(&all, &asym).expect("matrix") - direct).abs() < 1e-13);
    }

    /// The density matrix is Hermitian with the occupations on the
    /// diagonal and the particle number as trace.
    #[test]
    fn density_matrix_of_the_dimer() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.5);
        let state = thermal(&h, &space, 5.0);
        let ids = space.original_order();
        let up = [ids[0], ids[2]];
        let rho = state.density_matrix(&up).expect("rho");
        for a in 0..2 {
            assert!((rho[2 * a + a].re - state.n(up[a]).expect("n")).abs() < 1e-13);
            assert!(rho[2 * a + a].im.abs() < 1e-14);
            for b in 0..2 {
                assert!((rho[2 * a + b] - rho[2 * b + a].conj()).abs() < 1e-14);
            }
        }
        let total: f64 = (0..4).map(|k| state.n(ids[k]).expect("n")).sum();
        assert!((rho[0].re + rho[3].re - total / 2.0).abs() < 1e-13);
    }

    /// `expectation` is `sum_n w_n (V^dag T^dag O T V)_nn / Z_shift`
    /// with the dense blocks of the operator, bit for bit: Fock blocks
    /// and projected blocks, an operator without elements on a block.
    #[test]
    fn expectation_is_the_rotated_dense_block() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Rng(2026_1205);
        let blocks = mixed_blocks(&space, &mut rng);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 0.8).expect("thermal state");
        let ids = space.original_order();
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
            h.clone(),
        ];
        for op in &ops {
            let mut expected = Complex::ZERO;
            for (b, block) in state.diag.blocks.iter().enumerate() {
                let basis = &block.basis;
                let dense = op
                    .assemble_projected(&state.diag.space, basis, basis, 0.0)
                    .expect("block");
                let eig = block.evecs.adjoint().matmul(&dense).matmul(&block.evecs);
                for (n, w) in state.weights[b].iter().enumerate() {
                    expected += eig.get(n, n).scale(*w);
                }
            }
            assert_eq!(
                state.expectation(op).expect("expectation"),
                expected.scale(1.0 / state.z_shift)
            );
        }
        // an operator that leaves a block has no expectation value
        let leaving = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        assert!(matches!(
            state.expectation(&leaving),
            Err(Error::InvalidInput(_))
        ));
    }
}
