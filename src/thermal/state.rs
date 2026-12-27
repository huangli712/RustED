//
// Project : RustED (风荷)
// File    : src/thermal/state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal state of diagonalized blocks, its expectation
//           values and its thermodynamic quantities
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::hilbert::FactorId;
use crate::operators::{Elem, Expr};

/// A thermal state whose weights below a cutoff are masked, with the
/// weight the masking carried away.
#[derive(Clone, Debug)]
pub struct TruncatedThermal {
    /// The state with the masked weights.
    pub state: ThermalState,

    /// The sum of the masked weights over the `Z_shift` before the
    /// masking.
    pub omitted: f64,
}

/// The thermal state of a diagonalized Hamiltonian.
#[derive(Clone, Debug)]
pub struct ThermalState {
    /// The diagonalized Hamiltonian.
    diag: Diagonalized,

    /// The inverse temperature.
    beta: f64,

    /// The Boltzmann weights `e^{-beta (E_n - E_min)}` of every block; a
    /// masked state holds exactly `0`.
    weights: Vec<Vec<f64>>,

    /// `Z_shift`, the sum of the weights before any masking.
    z_shift: f64,

    /// Per block, whether the weight of a state is masked by
    /// `ThermalState::truncate`: the state is then no trace origin and
    /// counts with the weight zero.
    masked: Vec<Vec<bool>>,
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
            .blocks()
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
        let masked: Vec<Vec<bool>> = weights.iter().map(|w| vec![false; w.len()]).collect();
        Ok(ThermalState {
            diag,
            beta,
            weights,
            z_shift,
            masked,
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

    /// Per state of the block `block`, whether its weight is masked.
    pub(crate) fn mask(&self, block: usize) -> &[bool] {
        &self.masked[block]
    }

    /// The state with every weight `w_n / Z_shift < cutoff` masked:
    /// the weight is set to exactly zero, no eigenstate is removed. The
    /// other weights, `emin`, `Z_shift` and the diagonalization are
    /// kept, and so are the intermediate states and the energies of
    /// the propagation.
    ///
    /// A masked state is no origin of a trace and counts with the
    /// weight zero in every evaluator; the omitted weight bounds their
    /// difference from the untruncated state by `omitted` times the
    /// largest value the evaluated kernel takes on a masked state.
    ///
    /// The thermodynamics of the truncated state keep the `Z_shift` of
    /// the whole state: `ln_partition_function` and `free_energy` are
    /// those of the untruncated state, while `energy`, `heat_capacity`
    /// and `entropy` take the masked weights over that `Z_shift`, the
    /// kept ones summing to `(1 - omitted) Z_shift`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `cutoff` that is not finite
    /// or lies outside `[0, 1)`, and when every state would be masked.
    pub fn truncate(self, cutoff: f64) -> Result<TruncatedThermal, Error> {
        if !cutoff.is_finite() || cutoff < 0.0 || cutoff >= 1.0 {
            return Err(Error::InvalidInput(format!(
                "ThermalState::truncate: cutoff must be finite and in [0, 1), got {cutoff}"
            )));
        }
        if cutoff == 0.0 {
            return Ok(TruncatedThermal {
                state: self,
                omitted: 0.0,
            });
        }
        let mut state = self;
        let mut omitted = 0.0;
        let mut kept = 0.0;
        for (weights, masked) in state.weights.iter_mut().zip(&mut state.masked) {
            for (weight, masked) in weights.iter_mut().zip(masked) {
                if *weight / state.z_shift < cutoff {
                    *masked = true;
                    omitted += *weight;
                    *weight = 0.0;
                } else {
                    kept += *weight;
                }
            }
        }
        if kept == 0.0 {
            return Err(Error::InvalidInput(format!(
                "ThermalState::truncate: the cutoff {cutoff} masks every state"
            )));
        }
        Ok(TruncatedThermal {
            omitted: omitted / state.z_shift,
            state,
        })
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
        for (b, block) in self.diag.blocks().iter().enumerate() {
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
    pub fn expectation_matrix(&self, basis: &BlockBasis, a: &DenseMat) -> Result<Complex, Error> {
        let block = &self.diag.blocks()[self.diag.index_of(basis)?];
        let n = block.basis.len();
        if a.nrows() != n || a.ncols() != n {
            return Err(Error::InvalidInput(format!(
                "ThermalState::expectation_matrix: the matrix is {}x{}, the block has {n} states",
                a.nrows(),
                a.ncols()
            )));
        }
        if a.as_slice().iter().any(|z| !z.is_finite()) {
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
        for b in 0..self.diag.blocks().len() {
            let linked: Vec<Vec<(usize, DenseMat)>> = modes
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
                                for (n, &w) in self.weights[b].iter().enumerate() {
                                    // a masked state has the weight zero
                                    if w == 0.0 {
                                        continue;
                                    }
                                    let z = cb.get(m, n).conj() * ca.get(m, n);
                                    rho[a * k + bb] += z.scale(w);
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

    /// The first two moments of the shifted eigenvalues `e_n = E_n -
    /// E_min` under the Boltzmann weights: `<e>` and `<e^2>`.
    fn shifted_moments(&self) -> (f64, f64) {
        let mut first = 0.0;
        let mut second = 0.0;
        for (b, block) in self.diag.blocks().iter().enumerate() {
            for (n, &weight) in self.weights[b].iter().enumerate() {
                let e = block.evals[n] - self.diag.emin;
                first += weight * e;
                second += weight * e * e;
            }
        }
        (first / self.z_shift, second / self.z_shift)
    }

    /// The internal energy `<H>`.
    pub fn energy(&self) -> f64 {
        self.diag.emin + self.shifted_moments().0
    }

    /// The heat capacity `C = beta^2 (<H^2> - <H>^2)`, in units of
    /// `k_B = 1`. The shift by `E_min` cancels in the variance.
    pub fn heat_capacity(&self) -> f64 {
        let (first, second) = self.shifted_moments();
        self.beta * self.beta * (second - first * first).max(0.0)
    }

    /// The logarithm of the physical partition function,
    /// `ln Z = ln Z_shift - beta E_min`.
    pub fn ln_partition_function(&self) -> f64 {
        self.z_shift.ln() - self.beta * self.diag.emin
    }

    /// The entropy `S = ln Z + beta <H>`, in units of `k_B = 1`.
    pub fn entropy(&self) -> f64 {
        // the shift by `E_min` cancels: `S = ln Z_shift + beta <e>`
        self.z_shift.ln() + self.beta * self.shifted_moments().0
    }

    /// The Helmholtz free energy `F = -ln Z / beta`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` at `beta = 0`, where `F` diverges.
    pub fn free_energy(&self) -> Result<f64, Error> {
        if self.beta == 0.0 {
            return Err(Error::InvalidInput(
                "ThermalState::free_energy: undefined at beta = 0".to_owned(),
            ));
        }
        Ok(self.diag.emin - self.z_shift.ln() / self.beta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::rng::{Rng, Xorshift64};

    use crate::blocks::Parity;
    use crate::dense::MatrixExt;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, Factor, Sector, Space, Spin};
    use crate::krylov::{EigenMethod, EigensolverOpts};
    use crate::symmetry::{SymmetryMethod, Translation};

    use crate::symmetry::Z2;

    use crate::diagonalization::{diagonalize, diagonalize_lowest, diagonalize_thermal};
    use crate::entanglement::reduced_thermal;
    use crate::symmetry::build_blocks;
    use crate::testing::{
        against_replay, agree_lowest, agree_within, atom, dense_spectrum, distinct, fock_blocks,
        hermitian, hubbard, hubbard_ring, kept, mixed_blocks, multiplets_of, quarter_level, replay,
        ring_particle_hole, ring_symmetries, ring_translation, spectra, structured, thermal,
        total_number,
    };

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
        let ids = space.storage_order();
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
        let diag =
            diagonalize(&h, &space, &[], &DiagonalizationOpts::default()).expect("no blocks");
        let err = ThermalState::new(diag, 1.0).expect_err("no state");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// `expectation_matrix` agrees with the expression of the same
    /// matrix and with a direct contraction, for Hermitian and
    /// non-symmetric matrices.
    #[test]
    fn expectation_matrix_contractions() {
        let mut rng = Xorshift64::new(21);
        let (space, h) = hubbard(2, 0.5, 1.0, 0.5);
        let all = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let n = all.len();
        let diag = diagonalize(
            &h,
            &space,
            std::slice::from_ref(&all),
            &DiagonalizationOpts::default(),
        )
        .expect("diag");
        let state = ThermalState::new(diag, 3.0).expect("thermal");
        let a = hermitian(n, false, &mut rng);
        let via_matrix = state.expectation_matrix(&all, &a).expect("matrix");
        let via_expr = state
            .expectation(&Expr::from_dense_matrix(&space, all.sector(), &a).expect("import"))
            .expect("expr");
        assert!((via_matrix - via_expr).abs() < 1e-13);

        let mut asym = DenseMat::zeros(n);
        for i in 0..n {
            for j in 0..n {
                asym.set(i, j, Complex::from(rng.next_f64() - 0.5));
            }
        }
        let v = &state.diagonalized().blocks()[0].evecs;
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
        let ids = space.storage_order();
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
        let mut rng = Xorshift64::new(2026_1205);
        let blocks = mixed_blocks(&space, &mut rng);
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let state = ThermalState::new(diag, 0.8).expect("thermal state");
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
            h.clone(),
        ];
        for op in &ops {
            let mut expected = Complex::ZERO;
            for (b, block) in state.diag.blocks().iter().enumerate() {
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

    /// The weights below the cutoff are masked and nothing else changes:
    /// the occupied state of the single level with `e^{-beta eps} = 1/4`
    /// carries `0.2` away, its weight is exactly zero while `Z_shift`,
    /// the other weights and the diagonalization stay. A cutoff of zero
    /// masks nothing; a cutoff outside `[0, 1)` or one that would mask
    /// every state is refused.
    #[test]
    fn truncate_masks_the_low_weights() {
        let (space, h, mode) = quarter_level(1.0);
        let state = thermal(&h, &space, 1.0);
        let (z, emin) = (state.shifted_partition_function(), state.energy_min());
        assert!((state.n(mode).expect("n") - 0.2).abs() < 1e-12);
        let plain = state.clone().truncate(0.0).expect("zero cutoff");
        assert_eq!(plain.omitted, 0.0);
        for b in 0..state.diagonalized().blocks().len() {
            assert_eq!(plain.state.weights(b), state.weights(b));
            assert_eq!(plain.state.mask(b), state.mask(b));
        }

        let cut = state.truncate(0.3).expect("truncate");
        assert!((cut.omitted - 0.2).abs() < 1e-12);
        let state = cut.state;
        // the empty state keeps its weight, the occupied one is masked
        assert_eq!(state.weights(0), [1.0]);
        assert_eq!(state.mask(0), [false]);
        assert_eq!(state.weights(1), [0.0]);
        assert_eq!(state.mask(1), [true]);
        assert_eq!(state.shifted_partition_function(), z);
        assert_eq!(state.energy_min(), emin);
        assert_eq!(state.diagonalized().blocks().len(), 2);
        assert!(state.n(mode).expect("n").abs() < 1e-12);
        // `<H>` is the masked `eps e^{-beta eps} / Z_shift`
        assert!(state.energy().abs() < 1e-12);

        for cutoff in [-0.1, 1.0, f64::NAN, f64::INFINITY] {
            let err = state.clone().truncate(cutoff).expect_err("refused");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        }
        // the weights `0.8` and `0.2` both lie below `0.9`
        let err = state.truncate(0.9).expect_err("everything masked");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
    }

    /// The Hubbard atom at `beta = 20`, half filled with `U = 3`: the
    /// empty and the doubly occupied states carry `e^{-30}` each, the
    /// cutoff `1e-6` masks them and reports their weight to rounding; the
    /// error of a linear expectation value stays below `omitted` times
    /// the largest diagonal element of the operator.
    #[test]
    fn the_atom_at_low_temperature() {
        let (u, mu, beta) = (3.0, 1.5, 20.0);
        let (space, h, up, _) = atom(u, mu);
        let state = thermal(&h, &space, beta);
        let cut = state.clone().truncate(1e-6).expect("truncate");
        let tiny = (-30f64).exp();
        let analytic = 2.0 * tiny / (2.0 + 2.0 * tiny);
        assert!(
            (cut.omitted - analytic).abs() <= 1e-16 * analytic,
            "{} vs {analytic}",
            cut.omitted
        );
        let number = Expr::new(Complex::ONE, vec![Elem::Number(up)]);
        let error = (cut.state.expectation(&number).expect("<n>")
            - state.expectation(&number).expect("<n>"))
        .abs();
        assert!(
            error <= cut.omitted * (1.0 + 1e-15),
            "{error} vs {}",
            cut.omitted
        );
        // the empty and the doubly occupied states alone are masked
        let masked: usize = (0..cut.state.diagonalized().blocks().len())
            .map(|b| cut.state.mask(b).iter().filter(|&&m| m).count())
            .sum();
        assert_eq!(masked, 2);
        // the reduced density matrix carries the trace that is left
        let reduced = reduced_thermal(std::slice::from_ref(&up), &cut.state).expect("reduced");
        let trace: Complex = (0..reduced.nrows())
            .map(|i| reduced.get(i, i))
            .fold(Complex::ZERO, |sum, z| sum + z);
        assert!(
            (trace - Complex::from(1.0 - cut.omitted)).abs() < 1e-12,
            "{trace}"
        );
    }

    /// The closed forms of the Hubbard atom `(u, mu)` at `beta`:
    /// `Z`, `<H>`, `C`, `S` and `F`.
    fn closed_forms(u: f64, mu: f64, beta: f64) -> (f64, f64, f64, f64, f64) {
        // the empty state at 0, two states at -mu, one at U - 2 mu
        let single = (beta * mu).exp();
        let double = (beta * (2.0 * mu - u)).exp();
        let z = 1.0 + 2.0 * single + double;
        let energy = (-2.0 * mu * single + (u - 2.0 * mu) * double) / z;
        let second = (2.0 * mu * mu * single + (u - 2.0 * mu).powi(2) * double) / z;
        (
            z,
            energy,
            beta * beta * (second - energy * energy),
            z.ln() + beta * energy,
            -z.ln() / beta,
        )
    }

    /// The thermodynamic quantities of the Hubbard atom are the closed
    /// forms within `1e-12` over a range of temperatures.
    #[test]
    fn the_thermodynamic_potentials_of_the_hubbard_atom() {
        let (u, mu) = (1.7, 0.6);
        let (space, h) = hubbard(1, 0.0, u, mu);
        for beta in [0.05, 0.3, 1.0, 4.0, 20.0] {
            let state = thermal(&h, &space, beta);
            let (z, energy, heat, entropy, free) = closed_forms(u, mu, beta);
            assert!(
                (state.ln_partition_function() - z.ln()).abs() < 1e-12,
                "ln Z at beta {beta}"
            );
            assert!((state.energy() - energy).abs() < 1e-12, "beta {beta}");
            assert!((state.heat_capacity() - heat).abs() < 1e-12, "beta {beta}");
            assert!((state.entropy() - entropy).abs() < 1e-12, "beta {beta}");
            assert!((state.free_energy().expect("free") - free).abs() < 1e-12);
        }
    }

    /// The entropy is `ln 2` on the twofold ground state of the atom at
    /// `mu = 0.6` and zero on the unique singlet ground state of the
    /// half-filled dimer, `ln dim` at `beta = 0` where the heat
    /// capacity vanishes and the free energy diverges.
    #[test]
    fn entropy_limits() {
        let (space, h) = hubbard(1, 0.0, 1.7, 0.6);
        let state = thermal(&h, &space, 200.0);
        assert!((state.entropy() - 2.0f64.ln()).abs() < 1e-12);
        let state = thermal(&h, &space, 0.0);
        assert!((state.entropy() - 4.0f64.ln()).abs() < 1e-15);
        assert_eq!(state.heat_capacity(), 0.0);
        assert!(matches!(state.free_energy(), Err(Error::InvalidInput(_))));

        let (space, h) = hubbard(2, 1.0, 4.0, 2.0);
        let state = thermal(&h, &space, 400.0);
        assert!(state.entropy().abs() < 1e-12);
    }

    /// Consistency on the dimer: `C = -beta d<H> / d beta` by a central
    /// difference, `F <= <H>`, and `F = -ln Z / beta` of the unshifted
    /// spectrum.
    #[test]
    fn dimer_consistency() {
        let (space, h) = hubbard(2, 1.0, 4.0, 0.3);
        let (beta, step) = (1.3, 1e-4);
        let state = thermal(&h, &space, beta);
        let slope = (thermal(&h, &space, beta + step).energy()
            - thermal(&h, &space, beta - step).energy())
            / (2.0 * step);
        let heat = state.heat_capacity();
        assert!((heat + beta * beta * slope).abs() < 1e-6 * heat.abs().max(1.0));
        let free = state.free_energy().expect("free");
        assert!(free <= state.energy());
        let z: f64 = state
            .diagonalized()
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter())
            .map(|e| (-beta * e).exp())
            .sum();
        assert!((-z.ln() / beta - free).abs() < 1e-12);
    }

    /// `<v|a|v>` for the dense `a` and the vector `v`.
    fn quadratic(a: &DenseMat, v: &[Complex]) -> Complex {
        (0..a.nrows())
            .map(|r| v[r].conj() * (0..a.ncols()).map(|c| a.get(r, c) * v[c]).sum::<Complex>())
            .sum()
    }

    /// The structured `block` of `h` through `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level`: the two lowest
    /// eigenpairs are those of the dense spectrum within `1e-10` (a
    /// search gives one Ritz vector per distinct eigenvalue at least, a
    /// degenerate partner may come with it or from `ground_level`), and
    /// so are the three states the thermal enumeration keeps, degenerate
    /// partners included; the ground level
    /// returns vectors of the dimension of the block and as many
    /// partners as the dense spectrum counts, the expectation of the
    /// `op` over the level is the one of the dense eigenvectors within
    /// `1e-10`, and the dense form of the block was never generated.
    fn check_entries(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let dense = dense_spectrum(space, h, block);
        let expected = &dense.blocks()[0].evals;
        assert_eq!(dense.blocks()[0].evecs.nrows(), dim);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let low = diagonalize_lowest(h, space, std::slice::from_ref(block), &opts).expect("lowest");
        let found = &low.blocks[0];
        assert_eq!(found.evals.len(), 2);
        assert_eq!(found.evecs[0].len(), dim);
        agree_lowest("the lowest", &found.evals, expected, 1e-10);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= 1e-10 * (1.0 + e.abs()), "the residual {r}");
        }
        let thermal =
            diagonalize_thermal(h, space, std::slice::from_ref(block), 5.0, 1e-8, 3, &opts)
                .expect("thermal");
        let kept = &thermal.blocks[0];
        assert!(
            !kept.evals.is_empty() && kept.evals.len() <= 3,
            "{} states kept",
            kept.evals.len()
        );
        assert_eq!(kept.evecs[0].len(), dim);
        agree_within(
            "the thermal states",
            &kept.evals,
            &expected[..kept.evals.len()],
            1e-10,
        );
        // the ground level and its partners
        let level = low.ground_level(h, 1e-8).expect("level");
        let width = 1e-8 * (1.0 + level.energy.abs());
        let of_the_level: Vec<usize> = (0..expected.len())
            .filter(|&k| (expected[k] - level.energy).abs() <= width)
            .collect();
        assert_eq!(
            level.states.len(),
            of_the_level.len(),
            "the partners of the level"
        );
        for (_, state) in &level.states {
            assert_eq!(state.len(), dim);
        }
        // the expectation over the level against the dense eigenvectors
        let reference = block.clone();
        let dense_op = op
            .assemble_projected(space, &reference, &reference, 0.0)
            .expect("dense");
        let mut average = Complex::ZERO;
        for &k in &of_the_level {
            let v: Vec<Complex> = (0..dim)
                .map(|r| dense.blocks()[0].evecs.get(r, k))
                .collect();
            average += quadratic(&dense_op, &v);
        }
        let average = average.scale(1.0 / of_the_level.len() as f64);
        let value = low.expectation(&level, op).expect("expectation");
        assert!(
            (value - average).abs() <= 1e-10 * (1.0 + average.abs()),
            "{value} against {average}"
        );
        let BlockBasis::Projected(projection) = block else {
            panic!("a structured block");
        };
        assert!(
            projection.dense.get().is_none(),
            "the dense form was generated"
        );
    }

    /// The full thermal enumeration of a small structured `block` and
    /// the dense `ThermalState`: the expectations of the Hamiltonian and
    /// of the `op` agree within `1e-12`.
    fn check_thermal(space: &Space, h: &Expr, block: &BlockBasis, op: &Expr) {
        let dim = block.len();
        let full = diagonalize_thermal(
            h,
            space,
            std::slice::from_ref(block),
            5.0,
            0.0,
            dim,
            &EigensolverOpts::default(),
        )
        .expect("thermal");
        assert_eq!(full.blocks[0].evals.len(), dim);
        let state = ThermalState::new(dense_spectrum(space, h, block), 5.0).expect("state");
        for expr in [h, op] {
            let a = full.expectation(expr).expect("expectation");
            let b = state.expectation(expr).expect("expectation");
            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    /// The largest `|<n|O|n>|` over the eigenstates of the dense `spectrum`.
    fn peak(op: &Expr, space: &Space, spectrum: &Diagonalized) -> f64 {
        let mut peak = 0.0f64;
        for block in spectrum.blocks().iter() {
            let sector = block.basis.sector();
            let dense = op.assemble(space, sector, sector, 0.0).expect("assemble");
            let values = block.evecs.adjoint().matmul(&dense).matmul(&block.evecs);
            for n in 0..values.nrows() {
                peak = peak.max(values.get(n, n).abs());
            }
        }
        peak
    }

    /// The dimer has a unique ground state: its level holds one state,
    /// its energy is the lowest dense eigenvalue and its expectation
    /// value is the thermal one at a low temperature.
    #[test]
    fn a_unique_ground_state_matches_the_thermal_state() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let partial =
            diagonalize_lowest(&h, &space, &blocks, &EigensolverOpts::default()).expect("lowest");
        let level = partial
            .ground_level(&h, 1e-8)
            .expect("a unique ground state");
        assert_eq!(level.states.len(), 1);
        let dense =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("dense");
        let lowest = dense
            .blocks()
            .iter()
            .map(|block| block.evals[0])
            .fold(f64::INFINITY, f64::min);
        assert!((level.energy - lowest).abs() < 1e-10);
        let thermal = ThermalState::new(dense, 400.0).expect("thermal state");
        let d = thermal.d(FactorId::new(0), FactorId::new(1)).expect("d");
        let pair = Expr::new(
            Complex::ONE,
            vec![
                Elem::Number(FactorId::new(0)),
                Elem::Number(FactorId::new(1)),
            ],
        );
        let value = partial.expectation(&level, &pair).expect("expectation");
        assert!((value - Complex::from(d)).abs() < 1e-12, "{value} vs {d}");
    }

    /// The structured blocks of the 6-site Hubbard ring near half
    /// filling and the parity blocks of the 5-site ring through the
    /// entries: on every momentum block of the sectors `(3, 3)` and
    /// `(3, 2)`, on the parity blocks of the spin inversion of `(2, 2)`
    /// and `(3, 3)`, of the particle-hole transformation at half filling
    /// and of the spin inversion of the small sectors of the 5-site ring,
    /// `diagonalize_lowest`, `diagonalize_thermal` and `ground_level`
    /// agree with the dense `diagonalize`; the lowest eigenvalue of a
    /// sector is the lowest of its momentum blocks; the expectations of
    /// the full enumeration are those of the dense `ThermalState`;
    /// Davidson and Lanczos agree on the momentum blocks of a complex
    /// phase within `1e-9`; the dense form of no block was generated.
    #[test]
    fn the_structured_blocks_through_the_entries() {
        let sites = 6;
        let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
        let (space, h) = (&model.space, &model.hamiltonian);
        let symmetries = ring_symmetries(&model, sites);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        for numbers in [[3usize, 3], [3, 2]] {
            let sector = Sector::new(space, &[Charge::NUp(numbers[0]), Charge::NDown(numbers[1])])
                .expect("sector");
            let translation = Translation::new(space, &sector, &ring_translation(&model, sites))
                .expect("translation");
            let mut lowest = f64::INFINITY;
            let mut momenta = 0;
            for k in 0..translation.order() {
                let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
                if block.is_empty() {
                    continue;
                }
                momenta += 1;
                let low = diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts)
                    .expect("lowest");
                lowest = lowest.min(low.blocks[0].evals[0]);
                check_entries(space, h, &block, &n0);
                if numbers == [3, 2] && k < 2 {
                    check_thermal(space, h, &block, &n0);
                }
            }
            assert_eq!(momenta, sites, "the momentum blocks of {numbers:?}");
            // the lowest eigenvalue of the sector is the lowest of its
            // momentum blocks
            let whole = BlockBasis::Fock(sector.clone());
            let full = diagonalize_lowest(h, space, &[whole], &opts).expect("lowest");
            assert!(
                (lowest - full.blocks[0].evals[0]).abs() <= 1e-10,
                "{lowest} against {}",
                full.blocks[0].evals[0]
            );
        }
        // Davidson and Lanczos on the momentum blocks of a complex phase
        let half = Sector::new(space, &[Charge::NUp(3), Charge::NDown(3)]).expect("sector");
        let translation =
            Translation::new(space, &half, &ring_translation(&model, sites)).expect("translation");
        for k in [1usize, 2] {
            let block = BlockBasis::Projected(translation.projection(k).expect("projection"));
            let lanczos =
                diagonalize_lowest(h, space, std::slice::from_ref(&block), &opts).expect("lanczos");
            let davidson = EigensolverOpts {
                n_eigen: 2,
                method: EigenMethod::Davidson,
                block: 2,
                ..opts.clone()
            };
            let davidson = diagonalize_lowest(h, space, std::slice::from_ref(&block), &davidson)
                .expect("davidson");
            let (by_davidson, by_lanczos) = (
                distinct(&davidson.blocks[0].evals),
                distinct(&lanczos.blocks[0].evals),
            );
            let common = by_davidson.len().min(by_lanczos.len());
            agree_within(
                "Davidson against Lanczos",
                &by_davidson[..common],
                &by_lanczos[..common],
                1e-9,
            );
        }
        // the parity blocks of the spin inversion and of the particle-hole
        // transformation, of at most 250 states
        let mut parities = Vec::new();
        for n in [2usize, 3] {
            let sector = Sector::new(space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
            let symmetry = Z2::new(space, &sector, &symmetries.involution).expect("symmetry");
            for parity in [Parity::Even, Parity::Odd] {
                parities.push(BlockBasis::Projected(
                    symmetry.projection(parity).expect("projection"),
                ));
            }
        }
        let symmetry = Z2::new(space, &half, &ring_particle_hole(&model, sites)).expect("symmetry");
        for parity in [Parity::Even, Parity::Odd] {
            parities.push(BlockBasis::Projected(
                symmetry.projection(parity).expect("projection"),
            ));
        }
        assert!(parities.iter().all(|b| (4..=250).contains(&b.len())));
        for block in &parities {
            check_entries(space, h, block, &n0);
        }
        // the small parity blocks of the 5-site ring
        let five = hubbard_ring(5, 1.0, 4.0, 2.0);
        let n0 = Expr::new(Complex::ONE, vec![Elem::Number(five.mode(0, Spin::Up))]);
        let small = structured(
            build_blocks(
                &five.space,
                &five.hamiltonian,
                &ring_symmetries(&five, 5),
                &[SymmetryMethod::Numbers, SymmetryMethod::Involution],
            )
            .expect("blocks"),
        );
        assert!(small.len() >= 6, "{} small parity blocks", small.len());
        for block in &small {
            if block.len() >= 4 {
                check_entries(&five.space, &five.hamiltonian, block, &n0);
            }
            if block.len() <= 20 {
                check_thermal(&five.space, &five.hamiltonian, block, &n0);
            }
        }
    }

    /// The blocks of `S^2` that keep their transform in a dense form
    /// through the entries: the singlets of `(2, 2)` on the ring of 5
    /// sites (50 states) and the singlets (175) and the triplets (189)
    /// of `(3, 3)` on the ring of 6 sites. Every eigenvalue of the full
    /// enumeration is that of the dense `diagonalize` within `1e-10`, the
    /// expectations of the full enumeration are those of the dense
    /// `ThermalState` within `1e-12`, and `diagonalize_lowest`,
    /// `diagonalize_thermal` and `ground_level` agree as on the
    /// structured blocks.
    #[test]
    fn the_dense_blocks_through_the_entries() {
        for (sites, n, spins) in [(5usize, 2usize, &[0usize][..]), (6, 3, &[0, 1][..])] {
            let model = hubbard_ring(sites, 1.0, 4.0, 2.0);
            let (space, h) = (&model.space, &model.hamiltonian);
            let blocks = build_blocks(
                space,
                h,
                &ring_symmetries(&model, sites),
                &[SymmetryMethod::Numbers, SymmetryMethod::Su2],
            )
            .expect("blocks");
            let n0 = Expr::new(Complex::ONE, vec![Elem::Number(model.mode(0, Spin::Up))]);
            for spin in spins {
                let block = multiplets_of(sites, n, *spin, &blocks);
                check_entries(space, h, &block, &n0);
                let dim = block.len();
                let full = diagonalize_thermal(
                    h,
                    space,
                    std::slice::from_ref(&block),
                    5.0,
                    0.0,
                    dim,
                    &EigensolverOpts::default(),
                )
                .expect("thermal");
                let mut found = full.blocks[0].evals.clone();
                found.sort_by(f64::total_cmp);
                let dense = dense_spectrum(space, h, &block);
                agree_within("every eigenvalue", &found, &dense.blocks()[0].evals, 1e-10);
                let state = ThermalState::new(dense, 5.0).expect("state");
                for expr in [h, &n0] {
                    let a = full.expectation(expr).expect("expectation");
                    let b = state.expectation(expr).expect("expectation");
                    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
                }
            }
        }
    }

    /// The Hubbard atom, the dimer and the three-site chain keep what the
    /// dense replay of the rules keeps, every state of normalized weight
    /// above the cutoff, with the omitted weight and the error of the
    /// expectation values within their bounds; the kept energies and
    /// weights are those of the thermal state.
    #[test]
    fn the_kept_states_are_the_dense_replay() {
        let (beta, cutoff, limit) = (20.0, 1e-6, 64);
        let opts = EigensolverOpts::default();
        for (sites, t, u, mu) in [(1, 0.0, 4.0, 2.0), (2, 0.5, 1.0, 0.0), (3, 1.0, 4.0, 2.0)] {
            let (space, h) = hubbard(sites, t, u, mu);
            let blocks = fock_blocks(&space);
            let found = diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts)
                .expect("thermal");
            let dense = spectra(&h, &space, &blocks);
            let replay = replay(&dense, beta, cutoff, limit).expect("replay");
            let worst = against_replay(&found, &dense, &replay);
            assert!(worst <= 1e-9, "{sites} sites: {worst}");
            // every state of normalized weight above the cutoff is kept
            let full: f64 = dense
                .iter()
                .flatten()
                .map(|e| (-beta * (e - found.emin)).exp())
                .sum();
            for (b, levels) in dense.iter().enumerate() {
                for (k, e) in levels.iter().enumerate() {
                    let weight = (-beta * (e - found.emin)).exp() / full;
                    if weight > cutoff {
                        assert!(
                            k < found.blocks[b].evals.len(),
                            "{sites} sites, block {b}, state {k} of weight {weight}"
                        );
                    }
                }
            }
            // the weight actually omitted is within the bound
            let omitted: f64 = dense
                .iter()
                .enumerate()
                .map(|(b, levels)| {
                    levels[found.blocks[b].evals.len()..]
                        .iter()
                        .map(|e| (-beta * (e - found.emin)).exp())
                        .sum::<f64>()
                })
                .sum();
            assert!(
                omitted <= found.bound * found.z_kept * (1.0 + 1e-9),
                "{sites} sites: {omitted} omitted, {} bounded",
                found.bound * found.z_kept
            );
            // the kept energies and weights are those of the thermal state
            let spectrum =
                diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("dense");
            let z = spectrum
                .blocks()
                .iter()
                .map(|block| block.evals.len())
                .sum::<usize>();
            assert!(kept(&found) <= z);
            let state = ThermalState::new(spectrum, beta).expect("thermal state");
            for (b, block) in found.blocks.iter().enumerate() {
                for k in 0..block.evals.len() {
                    let energy = state.diagonalized().blocks()[b].evals[k];
                    let missed = (block.evals[k] - energy).abs();
                    assert!(
                        missed <= 1e-12 * (1.0 + energy.abs()),
                        "{sites} sites: {missed}"
                    );
                    let weight = (-beta * (block.evals[k] - found.emin)).exp();
                    let reference = state.weights(b)[k];
                    let missed = (weight - reference).abs();
                    assert!(
                        missed <= 1e-12 * reference,
                        "{sites} sites, block {b}, state {k}: {weight} against {reference}"
                    );
                }
            }
            // the expectation value of the number is within its bound
            let op = total_number(&space);
            let bound =
                2.0 * peak(&op, &space, state.diagonalized()) * found.bound / (1.0 + found.bound);
            let missed = (found.expectation(&op).expect("partial")
                - state.expectation(&op).expect("full"))
            .abs();
            assert!(
                missed <= bound + 1e-12,
                "{sites} sites: {missed} against {bound}"
            );
        }
    }
}
