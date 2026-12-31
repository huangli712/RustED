//
// Project : RustED (风荷)
// File    : src/impurity/input.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : physical impurity input, bath discretization and output grids
//

use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Charge, FactorId, Space};
use crate::operators::Expr;
use crate::spectral::MatsubaraAxis;

use crate::spectral::check_beta;

/// How the bath of the impurity modes is discretized.
#[derive(Clone, Debug)]
pub enum BathMethod<'a> {
    /// The positive measure on the grid of the input closest to the
    /// hybridization data.
    Grid,

    /// The star bath of every impurity mode, given directly: the
    /// `(energy, weight)` of its levels, one list per mode in the order
    /// of `modes`, an empty list for a mode without bath. The values of
    /// the hybridization data of the input are not read, their number
    /// of Matsubara indices sets the points of the output; the Weiss
    /// field in the self-energy is the one of this bath.
    Star(&'a [Vec<(f64, f64)>]),

    /// The star bath of a hybridization with off-diagonal elements,
    /// given directly: the `(energy, weight)` of its levels, the weights
    /// Hermitian positive semidefinite matrices over the modes. The
    /// values of the hybridization data are not read either; the
    /// imaginary-time data must be empty.
    MatrixStar(&'a [(f64, DenseMat)]),
}

/// The impurity problem: the hybridization function of the impurity
/// `modes`, the interaction and the thermodynamics. Select a solver
/// separately when calling `solve_impurity` or `ImpuritySolver::solve`.
#[derive(Clone)]
pub struct ImpurityInput<'a> {
    /// The space of the impurity: the factors of the `modes` and of the
    /// interaction.
    pub space: &'a Space,

    /// The impurity modes, the spin orbitals `a` of `Delta_ab` and of
    /// `G_ab`.
    pub modes: &'a [FactorId],

    /// `Delta_ab(i omega_n)`, one matrix per Matsubara index `n`, from
    /// `omega_0 = pi / beta` up. For either kind of supplied star their
    /// number sets the output points, while the levels define `Delta`.
    /// For a grid fit this is the target, not the discrete bath in Dyson.
    pub delta_iw: &'a [DenseMat],

    /// `Delta_ab(tau_j)` on the imaginary-time points `taus`: when not
    /// empty, the bath is discretized from the imaginary time instead
    /// of the Matsubara axis. The kernel resolves bath levels within a
    /// few `1 / beta` of the chemical potential only; take the Matsubara
    /// axis for the others.
    pub delta_tau: &'a [DenseMat],

    /// The imaginary-time points of `delta_tau`, strictly inside
    /// `(0, beta)`.
    pub taus: &'a [f64],

    /// The energy grid of the bath discretization of `BathMethod::Grid`.
    pub grid: &'a [f64],

    /// The inverse temperature.
    pub beta: f64,

    /// The chemical potential: `G_0^{-1} = i omega + mu - Delta`.
    pub mu: f64,

    /// The impurity Hamiltonian without the term `- mu N` and without
    /// the bath. Its one-body part ends up in the self-energy.
    pub h_int: Expr,

    /// The charges of the ensemble used by `GroundStateSolver`: empty
    /// is the whole space. The other solvers ignore it.
    pub ensemble: &'a [Charge],

    /// How the bath of the impurity modes is discretized.
    pub bath: BathMethod<'a>,

    /// The real frequencies `omega` of the retarded Green's function of
    /// the output: empty for none.
    pub omega: &'a [f64],

    /// The broadening `eta` of the retarded Green's function, finite and
    /// positive when `omega` is not empty.
    pub eta: f64,
}

impl ImpurityInput<'_> {
    /// Validate the physical input before discretization or a custom solve.
    /// Only a grid fit with off-diagonal data needs a matrix star.
    pub(crate) fn check_needs_matrix_star(&self) -> Result<bool, Error> {
        let orbitals = self.modes.len();
        check_beta("impurity solver", self.beta)?;
        if !self.mu.is_finite() {
            return Err(Error::InvalidInput(format!(
                "impurity solver: mu must be finite, got {}",
                self.mu
            )));
        }
        if orbitals == 0
            || self.modes.iter().enumerate().any(|(a, mode)| {
                mode.index() >= self.space.n_factors() || self.modes[..a].contains(mode)
            })
        {
            return Err(Error::InvalidInput(
                "impurity solver: at least one mode, distinct and inside the space".to_owned(),
            ));
        }
        for &mode in self.modes {
            self.space.check_fermion(mode, "impurity solver")?;
        }
        let shape = |matrix: &DenseMat| matrix.nrows() == orbitals && matrix.ncols() == orbitals;
        if self.delta_iw.is_empty() || !self.delta_iw.iter().all(shape) {
            return Err(Error::InvalidInput(format!(
                "impurity solver: one {orbitals} x {orbitals} hybridization matrix per Matsubara index"
            )));
        }
        // The grid is consecutive and positive, so its last point bounds
        // the frequencies used by every solver and the bath fit.
        MatsubaraAxis::new(self.beta)?.fermionic((self.delta_iw.len() - 1) as i64)?;
        if !self
            .delta_iw
            .iter()
            .chain(self.delta_tau)
            .all(DenseMat::is_finite)
        {
            return Err(Error::InvalidInput(
                "impurity solver: the hybridization function must be finite".to_owned(),
            ));
        }
        match &self.bath {
            BathMethod::Star(levels) if levels.len() != orbitals => {
                return Err(Error::InvalidInput(format!(
                    "impurity solver: one list of star levels per impurity mode, {} lists for {orbitals} modes",
                    levels.len()
                )));
            }
            BathMethod::MatrixStar(levels) => {
                if !self.delta_tau.is_empty() {
                    return Err(Error::InvalidInput(
                        "impurity solver: BathMethod::MatrixStar does not read imaginary-time data"
                            .to_owned(),
                    ));
                }
                if levels.iter().any(|(_, weight)| !shape(weight)) {
                    return Err(Error::InvalidInput(format!(
                        "impurity solver: matrix bath weights must be {orbitals} x {orbitals} on the impurity modes"
                    )));
                }
            }
            _ => {}
        }
        if self.delta_tau.len() != self.taus.len()
            || !self.delta_tau.iter().all(shape)
            || self
                .taus
                .iter()
                .any(|&tau| !tau.is_finite() || !(tau > 0.0 && tau < self.beta))
        {
            return Err(Error::InvalidInput(
                "impurity solver: one hybridization matrix per imaginary time, the times strictly inside (0, beta)".to_owned(),
            ));
        }
        self.check_real_axis("impurity solver")?;
        let off_diagonal = matches!(self.bath, BathMethod::Grid) && self.off_diagonal();
        if off_diagonal && !self.delta_tau.is_empty() {
            return Err(Error::InvalidInput(
                "impurity solver: an off-diagonal hybridization is discretized by BathMethod::Grid on the Matsubara axis or given by BathMethod::MatrixStar".to_owned(),
            ));
        }
        Ok(off_diagonal)
    }

    pub(super) fn check_real_axis(&self, caller: &str) -> Result<(), Error> {
        if self.omega.iter().any(|&omega| !omega.is_finite())
            || (!self.omega.is_empty() && (!self.eta.is_finite() || self.eta <= 0.0))
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: finite real frequencies and a finite positive broadening"
            )));
        }
        Ok(())
    }

    fn off_diagonal(&self) -> bool {
        let largest = self
            .delta_iw
            .iter()
            .flat_map(|matrix| matrix.as_slice().iter())
            .fold(0.0f64, |high, z| high.max(z.abs()));
        self.delta_iw.iter().any(|matrix| {
            (0..self.modes.len()).any(|a| {
                (0..self.modes.len())
                    .any(|b| a != b && matrix.get(a, b).abs() > 1e-13 * (1.0 + largest))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::impurity::impurity_problem;
    use crate::testing::{modes, zero_hybridization};

    #[test]
    fn unrepresentable_matsubara_points_are_refused_before_discretizing() {
        let (space, ids) = modes(1);
        let input = ImpurityInput {
            space: &space,
            modes: &ids,
            delta_iw: &zero_hybridization(1, 2),
            delta_tau: &[],
            taus: &[],
            grid: &[],
            beta: f64::MIN_POSITIVE,
            mu: 0.0,
            h_int: Expr::default(),
            ensemble: &[],
            bath: BathMethod::Star(&[Vec::new()]),
            omega: &[],
            eta: 0.0,
        };
        assert!(matches!(
            input.check_needs_matrix_star(),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn matrix_star_weights_must_match_the_impurity_modes() {
        let (space, ids) = modes(2);
        for order in [3, 1] {
            let mut weight = DenseMat::zeros(order);
            weight.set(0, 0, Complex::ONE);
            let input = ImpurityInput {
                space: &space,
                modes: &ids,
                delta_iw: &zero_hybridization(2, 1),
                delta_tau: &[],
                taus: &[],
                grid: &[],
                beta: 1.0,
                mu: 0.0,
                h_int: Expr::default(),
                ensemble: &[],
                bath: BathMethod::MatrixStar(&[(0.0, weight)]),
                omega: &[],
                eta: 0.0,
            };
            assert!(
                matches!(impurity_problem(&input), Err(Error::InvalidInput(_))),
                "order {order}"
            );
        }
    }
}
