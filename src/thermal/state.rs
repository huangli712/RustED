//
// Project : RustED (风荷)
// File    : src/thermal/state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal state of diagonalized blocks, its expectation
//           values and its thermodynamic quantities
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::{BlockBasis, BlockLayout};
use crate::dense::MatrixExt;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::hilbert::{Factor, FactorId};
use crate::operators::{Elem, Expr};
use crate::thermal::weights::ThermalWeights;

use crate::budget::DENSE_BUDGET;

use crate::assembly::apply_elem;
use crate::budget::{dense_bytes, ensure};

/// A thermal state whose weights below a cutoff are masked, with the
/// weight the masking carried away.
#[derive(Clone, Debug)]
pub struct MaskedThermalState {
    /// The state with the masked weights.
    pub state: ThermalState,

    /// The sum of all masked weights over the original `Z_shift`,
    /// including those masked by earlier cuts.
    pub omitted: f64,
}

/// The thermal state of a diagonalized Hamiltonian.
#[derive(Clone, Debug)]
pub struct ThermalState {
    /// The diagonalized Hamiltonian.
    diag: Diagonalized,

    /// The inverse temperature.
    beta: f64,

    /// The shifted weights, normalization and cumulative mask.
    weights: ThermalWeights,
}

impl ThermalState {
    /// The thermal state of `diag` at the inverse temperature `beta`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a `beta` that is not finite or
    /// negative, or for a spectrum without any state.
    pub fn new(diag: Diagonalized, beta: f64) -> Result<ThermalState, Error> {
        let weights = ThermalWeights::new(&diag, beta)?;
        Ok(ThermalState {
            diag,
            beta,
            weights,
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
        self.weights.z_shift
    }

    /// The diagonalized Hamiltonian.
    pub fn diagonalized(&self) -> &Diagonalized {
        &self.diag
    }

    /// The Boltzmann weights of the eigenstates of the block `block`.
    pub fn weights(&self, block: usize) -> &[f64] {
        &self.weights.rows[block]
    }

    /// Per state of the block `block`, whether its weight is masked.
    pub(crate) fn mask(&self, block: usize) -> &[bool] {
        &self.weights.masked[block]
    }

    /// The state with every weight `w_n / Z_shift < cutoff` masked:
    /// the weight is set to exactly zero, no eigenstate is removed. The
    /// other weights, `emin`, `Z_shift` and the diagonalization are
    /// kept, and so are the intermediate states and the energies of
    /// the propagation. Further cuts only extend the mask; `omitted`
    /// always refers to the original, untruncated state.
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
    pub fn truncate(mut self, cutoff: f64) -> Result<MaskedThermalState, Error> {
        let omitted = self.weights.truncate(cutoff)?;
        Ok(MaskedThermalState {
            state: self,
            omitted,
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
            let diagonal = self
                .diag
                .diagonal_of_rotated(op, b, b, 0.0)?
                .unwrap_or_else(|| vec![Complex::ZERO; block.basis.len()]);
            for (n, w) in self.weights(b).iter().enumerate() {
                sum += diagonal[n].scale(*w);
            }
        }
        Ok(sum.scale(1.0 / self.weights.z_shift))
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
        for (k, w) in self.weights(index).iter().enumerate() {
            sum += diagonal[k].scale(*w);
        }
        Ok(sum.scale(1.0 / self.weights.z_shift))
    }

    /// The density matrix `rho_ab = <c^dag_b c_a>` of the `modes`,
    /// row-major with `a` the row and `b` the column. Only the final
    /// state of the product is projected back into the traced block.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an invalid mode or a Fock block
    /// whose annihilator leaves the supplied sectors, and
    /// `Error::CapacityExceeded` if a dense matrix exceeds the budget.
    pub fn density_matrix(&self, modes: &[FactorId]) -> Result<Vec<Complex>, Error> {
        let k = modes.len();
        if k == 0 {
            return Ok(Vec::new());
        }
        let space = &self.diag.space;
        for &mode in modes {
            if mode.index() >= space.n_factors()
                || matches!(space.factor(mode), Factor::Spin { .. })
            {
                return Err(Error::InvalidInput(format!(
                    "ThermalState::density_matrix: invalid mode {mode:?}"
                )));
            }
        }
        ensure(dense_bytes(k, k, 1), DENSE_BUDGET)?;
        let mut rho = vec![Complex::ZERO; k * k];
        let blocks = self.diag.blocks();
        let union = BlockLayout::union_of(space, blocks.iter().map(|block| &block.basis));
        for (b, block) in blocks.iter().enumerate() {
            let sector = block.basis.sector();
            sector.check_space(space, "ThermalState::density_matrix")?;
            // Lift once per projected block, never form a dense operator
            // per mode pair. Fock blocks use the eigenvectors in place.
            let lifted;
            let vectors = match &block.basis {
                BlockBasis::Fock(_) => &block.evecs,
                BlockBasis::Projected(projection) => {
                    ensure(
                        dense_bytes(sector.len(), block.basis.len(), 1),
                        DENSE_BUDGET,
                    )?;
                    lifted = projection.materialize()?.matmul(&block.evecs);
                    &lifted
                }
            };
            for (col, &state) in sector.states().iter().enumerate() {
                for (a, &mode) in modes.iter().enumerate() {
                    let Some((middle, ca)) = apply_elem(space, state, Elem::Annihilate(mode))
                    else {
                        continue;
                    };
                    if matches!(block.basis, BlockBasis::Fock(_))
                        && union.position(middle).is_none()
                    {
                        return Err(Error::InvalidInput(format!(
                            "ThermalState::density_matrix: mode {mode:?} maps column {col} outside the supplied sectors"
                        )));
                    }
                    for (j, &other) in modes.iter().enumerate().skip(a) {
                        let Some((target, cb)) = apply_elem(space, middle, Elem::Create(other))
                        else {
                            continue;
                        };
                        let Some(row) = sector.position(target) else {
                            continue;
                        };
                        let mut overlap = Complex::ZERO;
                        for (n, &w) in self.weights(b).iter().enumerate() {
                            if w != 0.0 {
                                overlap +=
                                    (vectors.get(row, n).conj() * vectors.get(col, n)).scale(w);
                            }
                        }
                        rho[a * k + j] += ca * cb * overlap;
                    }
                }
            }
        }
        for a in 0..k {
            for j in a..k {
                rho[a * k + j] = rho[a * k + j].scale(1.0 / self.weights.z_shift);
                rho[j * k + a] = rho[a * k + j].conj();
            }
        }
        Ok(rho)
    }

    /// The occupation `<n_mode>`.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::density_matrix`.
    pub fn occupation(&self, mode: FactorId) -> Result<f64, Error> {
        Ok(self.density_matrix(&[mode])?[0].re)
    }

    /// The double occupancy `<n_up n_down>`.
    ///
    /// # Errors
    /// Returns the errors of `ThermalState::expectation`.
    pub fn double_occupancy(&self, up: FactorId, down: FactorId) -> Result<f64, Error> {
        let op = Expr::new(Complex::ONE, vec![Elem::Number(up), Elem::Number(down)]);
        Ok(self.expectation(&op)?.re)
    }

    /// The first two moments of the shifted eigenvalues `e_n = E_n -
    /// E_min` under the Boltzmann weights: `<e>` and `<e^2>`.
    fn shifted_moments(&self) -> (f64, f64) {
        let mut first = 0.0;
        let mut second = 0.0;
        for (b, block) in self.diag.blocks().iter().enumerate() {
            for (n, &weight) in self.weights(b).iter().enumerate() {
                let e = block.evals[n] - self.diag.emin;
                first += weight * e;
                second += weight * e * e;
            }
        }
        (first / self.weights.z_shift, second / self.weights.z_shift)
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
        self.weights.z_shift.ln() - self.beta * self.diag.emin
    }

    /// The entropy `S = ln Z + beta <H>`, in units of `k_B = 1`.
    pub fn entropy(&self) -> f64 {
        // the shift by `E_min` cancels: `S = ln Z_shift + beta <e>`
        self.weights.z_shift.ln() + self.beta * self.shifted_moments().0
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
        Ok(self.diag.emin - self.weights.z_shift.ln() / self.beta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use std::slice::from_ref;

    use fir::rng::{Rng, Xorshift64};

    use crate::blocks::{Parity, Projection};
    use crate::dense::MatrixExt;
    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, Sector, Space, Spin};
    use crate::krylov::{EigenMethod, EigensolverOpts};
    use crate::symmetry::{SymmetryMethod, Translation};

    use crate::symmetry::Z2;

    use crate::diagonalization::{diagonalize, diagonalize_lowest, diagonalize_thermal};
    use crate::entanglement::reduced_thermal;
    use crate::symmetry::build_blocks;
    use crate::testing::{
        against_replay, assert_close_within, assert_lowest_eigenvalues, atom, dense_spectrum,
        distinct, fock_blocks, hermitian, hubbard, hubbard_ring, kept, mixed_blocks, modes,
        multiplets_of, quarter_level, replay, ring_particle_hole, ring_symmetries,
        ring_translation, spectra, structured, thermal, total_number,
    };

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

    /// `<v|a|v>` for the dense `a` and the vector `v`.
    fn quadratic(a: &DenseMat, v: &[Complex]) -> Complex {
        (0..a.nrows())
            .map(|r| v[r].conj() * (0..a.ncols()).map(|c| a.get(r, c) * v[c]).sum::<Complex>())
            .sum()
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
        let dense = dense_spectrum(h, space, block);
        let expected = &dense.blocks()[0].evals;
        assert_eq!(dense.blocks()[0].evecs.nrows(), dim);
        let opts = EigensolverOpts {
            n_eigen: 2,
            ..EigensolverOpts::default()
        };
        let low = diagonalize_lowest(h, space, from_ref(block), &opts).expect("lowest");
        let found = &low.blocks[0];
        assert_eq!(found.evals.len(), 2);
        assert_eq!(found.evecs[0].len(), dim);
        assert_lowest_eigenvalues("the lowest", &found.evals, expected, 1e-10);
        for (e, r) in found.evals.iter().zip(&found.residuals) {
            assert!(*r <= 1e-10 * (1.0 + e.abs()), "the residual {r}");
        }
        let thermal =
            diagonalize_thermal(h, space, from_ref(block), 5.0, 1e-8, 3, &opts).expect("thermal");
        let kept = &thermal.blocks[0];
        assert!(
            !kept.evals.is_empty() && kept.evals.len() <= 3,
            "{} states kept",
            kept.evals.len()
        );
        assert_eq!(kept.evecs[0].len(), dim);
        assert_close_within(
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
            from_ref(block),
            5.0,
            0.0,
            dim,
            &EigensolverOpts::default(),
        )
        .expect("thermal");
        assert_eq!(full.blocks[0].evals.len(), dim);
        let state = ThermalState::new(dense_spectrum(h, space, block), 5.0).expect("state");
        for expr in [h, op] {
            let a = full.expectation(expr).expect("expectation");
            let b = state.expectation(expr).expect("expectation");
            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{a} against {b}");
        }
    }

    /// The Hubbard atom: `Z`, `n_up = n_down` and `d` against the
    /// closed forms.
    #[test]
    fn the_hubbard_atom_gives_its_partition_function_occupations_and_double_occupancy_against_the_closed_forms()
     {
        let (u, mu, beta) = (1.7, 0.6, 4.0);
        let (space, h) = hubbard(1, 0.0, u, mu);
        let state = thermal(&h, &space, beta);
        let z = 1.0 + 2.0 * (beta * mu).exp() + (beta * (2.0 * mu - u)).exp();
        let n = ((beta * mu).exp() + (beta * (2.0 * mu - u)).exp()) / z;
        let d = (beta * (2.0 * mu - u)).exp() / z;
        let ids = space.storage_order();
        assert!((state.occupation(ids[0]).expect("n") - n).abs() < 1e-14);
        assert!((state.occupation(ids[1]).expect("n") - n).abs() < 1e-14);
        assert!((state.double_occupancy(ids[0], ids[1]).expect("d") - d).abs() < 1e-14);
        let z_shift = (-beta * mu).exp() + 2.0 + (-beta * (u - mu)).exp();
        assert!((state.shifted_partition_function() - z_shift).abs() < 1e-13);
        assert!((state.energy_min() + mu).abs() < 1e-12);
    }

    /// A single level: `Z_shift = 1 + e^{-beta (eps - E_min)}`.
    #[test]
    fn the_partition_function_of_a_single_level_is_one_plus_the_shifted_boltzmann_weight() {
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
        assert!((state.occupation(id).expect("n") - 1.0 / (1.0 + (-1.0f64).exp())).abs() < 1e-14);
        let physical =
            state.shifted_partition_function() * (-state.beta() * state.energy_min()).exp();
        assert!((physical - (1.0 + 1.0f64.exp())).abs() < 1e-13);
    }

    /// The occupied level alone has no intermediate vacuum in the
    /// projection, but the number operator still acts as the identity.
    #[test]
    fn occupation_does_not_require_the_projected_vacuum() {
        let space = modes(1).0;
        let mode = FactorId::new(0);
        let h = Expr::new(Complex::ONE, vec![Elem::Number(mode)]);
        let sector = Sector::new(&space, &[]).expect("sector");
        let occupied =
            Projection::new(sector, DenseMat::from_real(2, 1, &[0.0, 1.0])).expect("projection");
        let diag = dense_spectrum(&h, &space, &BlockBasis::Projected(occupied));
        let state = ThermalState::new(diag, 1.0).expect("thermal");
        let expected = state.expectation(&h).expect("number");
        assert_eq!(expected, Complex::ONE);
        assert_eq!(state.occupation(mode).expect("occupation"), expected.re);
        assert_eq!(state.density_matrix(&[mode]).expect("rho"), [expected]);
    }

    /// The phase of a projected one-particle state fixes the orientation
    /// of the off-diagonal entries even without a vacuum block.
    #[test]
    fn projected_density_keeps_the_complex_coherence() {
        let space = modes(2).0;
        let modes = [FactorId::new(0), FactorId::new(1)];
        let sector = Sector::new(&space, &[]).expect("sector");
        let mut column = DenseMat::zeros_shape(4, 1);
        let scale = FRAC_1_SQRT_2;
        column.set(1, 0, Complex::from(scale));
        column.set(2, 0, Complex::I.scale(scale));
        let basis = BlockBasis::Projected(Projection::new(sector, column).expect("projection"));
        let h = total_number(&space);
        let state = ThermalState::new(dense_spectrum(&h, &space, &basis), 1.0).expect("thermal");
        let rho = state.density_matrix(&modes).expect("rho");
        assert!((rho[1] + Complex::I.scale(0.5)).abs() < 1e-14, "{rho:?}");
        assert_eq!(rho[2], rho[1].conj());
        assert!(matches!(
            state.occupation(FactorId::new(2)),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A Fock block still requires the annihilator's target sector, but
    /// different charges of the final states give zero coherence.
    #[test]
    fn density_preserves_fock_sector_checks() {
        let space = modes(2).0;
        let modes = [FactorId::new(0), FactorId::new(1)];
        let h = total_number(&space);
        let occupied = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(1)]).expect("one"));
        let state = ThermalState::new(dense_spectrum(&h, &space, &occupied), 1.0).expect("thermal");
        assert!(matches!(
            state.occupation(modes[0]),
            Err(Error::InvalidInput(_))
        ));

        let blocks = [0, 1, 2].map(|s| BlockBasis::Fock(Sector::from_sorted(&space, vec![s])));
        let diag = diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diag");
        let state = ThermalState::new(diag, 0.0).expect("thermal");
        let rho = state.density_matrix(&modes).expect("rho");
        assert_eq!(rho[0], Complex::from(1.0 / 3.0));
        assert_eq!(rho[1], Complex::ZERO);
        assert_eq!(rho[2], Complex::ZERO);
        assert_eq!(rho[3], rho[0]);
    }

    /// The density matrix is Hermitian with the occupations on the
    /// diagonal and the particle number as trace.
    #[test]
    fn the_density_matrix_is_hermitian_with_the_occupations_on_the_diagonal_and_the_particle_number_as_trace()
     {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.5);
        let state = thermal(&h, &space, 5.0);
        let ids = space.storage_order();
        let up = [ids[0], ids[2]];
        let rho = state.density_matrix(&up).expect("rho");
        for a in 0..2 {
            assert!((rho[2 * a + a].re - state.occupation(up[a]).expect("n")).abs() < 1e-13);
            assert!(rho[2 * a + a].im.abs() < 1e-14);
            for b in 0..2 {
                assert!((rho[2 * a + b] - rho[2 * b + a].conj()).abs() < 1e-14);
            }
        }
        let total: f64 = (0..4).map(|k| state.occupation(ids[k]).expect("n")).sum();
        assert!((rho[0].re + rho[3].re - total / 2.0).abs() < 1e-13);
    }

    /// `expectation_matrix` agrees with the expression of the same
    /// matrix and with a direct contraction, for Hermitian and
    /// non-symmetric matrices.
    #[test]
    fn expectation_matrix_agrees_with_the_expression_of_the_same_matrix_and_with_a_direct_contraction()
     {
        let mut rng = Xorshift64::new(21);
        let (space, h) = hubbard(2, 0.5, 1.0, 0.5);
        let all = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let n = all.len();
        let diag =
            diagonalize(&h, &space, from_ref(&all), &DiagonalizationOpts::default()).expect("diag");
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
                for (n, w) in state.weights(b).iter().enumerate() {
                    expected += eig.get(n, n).scale(*w);
                }
            }
            assert_eq!(
                state.expectation(op).expect("expectation"),
                expected.scale(1.0 / state.shifted_partition_function())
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
        assert!((state.occupation(mode).expect("n") - 0.2).abs() < 1e-12);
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
        assert!(state.occupation(mode).expect("n").abs() < 1e-12);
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

    /// Reapplying or lowering a cutoff cannot restore an omitted state
    /// or erase its contribution to the cumulative bound.
    #[test]
    fn repeated_truncation_reports_the_original_missing_weight() {
        let space = modes(1).0;
        let h = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let state = thermal(&h, &space, 1.0);
        let z = state.shifted_partition_function();
        let mut cut = state.truncate(0.3).expect("truncate");
        let omitted = (-1.0f64).exp() / z;
        for cutoff in [0.3, 0.0, 0.1] {
            cut = cut.state.truncate(cutoff).expect("truncate again");
            assert!((cut.omitted - omitted).abs() < 1e-14, "{}", cut.omitted);
            assert_eq!(cut.state.weights(1), [0.0]);
            assert_eq!(cut.state.mask(1), [true]);
            assert_eq!(cut.state.shifted_partition_function(), z);
        }
    }

    /// The entropy is `ln 2` on the twofold ground state of the atom at
    /// `mu = 0.6` and zero on the unique singlet ground state of the
    /// half-filled dimer, `ln dim` at `beta = 0` where the heat
    /// capacity vanishes and the free energy diverges.
    #[test]
    fn the_entropy_is_ln_2_on_the_twofold_ground_state_zero_on_the_unique_one_and_ln_dim_at_beta_zero()
     {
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
    fn the_heat_capacity_the_free_energy_and_the_entropy_of_the_dimer_are_consistent() {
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

    /// A spectrum without any state has no thermal state: `Z` would
    /// vanish and every expectation value would be undefined.
    #[test]
    fn an_empty_spectrum_is_refused() {
        let (space, h) = hubbard(1, 0.0, 1.0, 0.0);
        let diag =
            diagonalize(&h, &space, &[], &DiagonalizationOpts::default()).expect("no blocks");
        let err = ThermalState::new(diag, 1.0).expect_err("no state");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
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
        let d = thermal
            .double_occupancy(FactorId::new(0), FactorId::new(1))
            .expect("d");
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

    /// The Hubbard atom at `beta = 20`, half filled with `U = 3`: the
    /// empty and the doubly occupied states carry `e^{-30}` each, the
    /// cutoff `1e-6` masks them and reports their weight to rounding; the
    /// error of a linear expectation value stays below `omitted` times
    /// the largest diagonal element of the operator.
    #[test]
    fn at_beta_20_the_cutoff_masks_the_empty_and_doubly_occupied_states_of_the_atom() {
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
        let reduced = reduced_thermal(from_ref(&up), &cut.state).expect("reduced");
        let trace: Complex = (0..reduced.nrows())
            .map(|i| reduced.get(i, i))
            .fold(Complex::ZERO, |sum, z| sum + z);
        assert!(
            (trace - Complex::from(1.0 - cut.omitted)).abs() < 1e-12,
            "{trace}"
        );
    }

    /// The thermodynamic quantities of the Hubbard atom are the closed
    /// forms within `1e-12` over a range of temperatures.
    #[test]
    fn the_atom_thermodynamics_are_the_closed_forms() {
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
    fn structured_blocks_give_the_dense_expectations() {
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
                let low = diagonalize_lowest(h, space, from_ref(&block), &opts).expect("lowest");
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
            let lanczos = diagonalize_lowest(h, space, from_ref(&block), &opts).expect("lanczos");
            let davidson = EigensolverOpts {
                n_eigen: 2,
                method: EigenMethod::Davidson,
                davidson_block_size: 2,
                ..opts.clone()
            };
            let davidson =
                diagonalize_lowest(h, space, from_ref(&block), &davidson).expect("davidson");
            let (by_davidson, by_lanczos) = (
                distinct(&davidson.blocks[0].evals),
                distinct(&lanczos.blocks[0].evals),
            );
            let common = by_davidson.len().min(by_lanczos.len());
            assert_close_within(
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
    fn dense_blocks_give_the_dense_expectations() {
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
                    from_ref(&block),
                    5.0,
                    0.0,
                    dim,
                    &EigensolverOpts::default(),
                )
                .expect("thermal");
                let mut found = full.blocks[0].evals.clone();
                found.sort_by(f64::total_cmp);
                let dense = dense_spectrum(h, space, &block);
                assert_close_within("every eigenvalue", &found, &dense.blocks()[0].evals, 1e-10);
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
