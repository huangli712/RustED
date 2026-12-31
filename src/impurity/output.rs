//
// Project : RustED (风荷)
// File    : src/impurity/output.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : construction and validation of impurity solver results, and
//           the spectral matrix of the retarded Green's function
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::greens::SingleParticleGreen;
use crate::impurity::bath::ImpurityBath;
use crate::impurity::input::ImpurityInput;
use crate::thermal::ThermalState;

use crate::impurity::dyson::{dyson, real_axis_self_energy};

/// What the solve of `LowEnergySolver` kept, and what certifies it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowEnergyReport {
    /// The number of the kept eigenpairs, over all the blocks.
    pub kept: usize,

    /// Conditional upper estimate for the omitted shifted weight divided
    /// by `Z_K`, as in `diagonalize_thermal`, not a certificate. The
    /// Green's functions are normalized by `Z_K` alone.
    pub omitted: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,

    /// The largest true residual of a resolvent over the norm of its
    /// start, over every start and every frequency. At most the
    /// `tolerance`: the solve fails otherwise.
    pub max_residual: f64,

    /// The largest deviation, over the frequencies and the pairs of
    /// modes, of `G_ab(z)` from `conj(G_ba(conj z))`. The two sides
    /// come from the resolvents of two different starts, so the figure
    /// checks consistency at the level of their residuals; the solve
    /// does not fail on it.
    pub asymmetry: f64,

    /// The products `H x`: the Arnoldi recursions and the certificates,
    /// every start and every round of the bases.
    pub products: usize,
}

/// The solution of an impurity problem on the requested frequency grids.
#[derive(Clone, Debug)]
pub struct ImpurityOutput {
    /// `G_ab(i omega_n)`, one matrix per Matsubara index of the input.
    pub g_iw: Vec<DenseMat>,

    /// `Sigma_ab(i omega_n) = G_0^{-1} - G^{-1}`, with `G_0^{-1} =
    /// i omega_n + mu - Delta` for the discrete bath, not its fit target.
    pub sigma_iw: Vec<DenseMat>,

    /// The occupations `<n_a>` of the impurity modes.
    pub occupations: Vec<f64>,

    /// The discrete bath of the Hamiltonian used by the solver.
    pub bath: ImpurityBath,

    /// The retarded Green's function `G^R_ab(omega + i eta)`, one matrix
    /// per frequency of the input, empty without any.
    pub g_omega: Vec<DenseMat>,

    /// The Hermitian spectral matrix `A = (G^R† - G^R) / (2 pi i)`.
    pub a_omega: Vec<DenseMat>,

    /// The retarded self-energy `Sigma^R = G_0^{-1} - G^{-1}`, with
    /// `G_0^{-1} = omega + i eta + mu - Delta` for the same discrete bath.
    pub sigma_omega: Vec<DenseMat>,

    /// The unpruned Lehmann representation of all pairs of impurity
    /// modes, available only from `FullSpectrumSolver`.
    pub lehmann: Option<SingleParticleGreen>,

    /// The thermal state of the impurity and its bath, available only
    /// from `FullSpectrumSolver`.
    pub thermal: Option<ThermalState>,

    /// The kept states and resolvent diagnostics of `LowEnergySolver`.
    pub low_energy_report: Option<LowEnergyReport>,
}

impl ImpurityOutput {
    /// Check even an external solver's answer and return its largest fit residual.
    pub(crate) fn check(&self, input: &ImpurityInput) -> Result<f64, Error> {
        check_green(input, &self.g_iw, &self.g_omega)?;
        self.check_results(input)
    }

    fn check_results(&self, input: &ImpurityInput) -> Result<f64, Error> {
        let order = input.modes.len();
        check_matrices(
            "impurity solver: Sigma(iw)",
            &self.sigma_iw,
            input.delta_iw.len(),
            order,
        )?;
        check_matrices(
            "impurity solver: Sigma(omega)",
            &self.sigma_omega,
            input.omega.len(),
            order,
        )?;
        check_matrices(
            "impurity solver: A(omega)",
            &self.a_omega,
            input.omega.len(),
            order,
        )?;
        if self.occupations.len() != order || self.occupations.iter().any(|n| !n.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "impurity solver: expected one finite occupation for each of {order} modes"
            )));
        }
        if let Some(report) = self.low_energy_report
            && [report.max_residual, report.asymmetry, report.omitted]
                .iter()
                .any(|&value| !value.is_finite() || value < 0.0)
        {
            return Err(Error::InvalidInput(
                "impurity solver: invalid low-energy residual, asymmetry or omitted weight"
                    .to_owned(),
            ));
        }
        self.bath.checked_residual(order)
    }
}

/// Check the dimensions and values of a matrix field, including empty axes.
pub(crate) fn check_matrices(
    name: &str,
    matrices: &[DenseMat],
    count: usize,
    order: usize,
) -> Result<(), Error> {
    if matrices.len() != count {
        return Err(Error::InvalidInput(format!(
            "{name}: {} matrices for {count} frequencies",
            matrices.len()
        )));
    }
    for matrix in matrices {
        if matrix.nrows() != order || matrix.ncols() != order {
            return Err(Error::InvalidInput(format!(
                "{name}: a {}x{} matrix, expected {order}x{order}",
                matrix.nrows(),
                matrix.ncols()
            )));
        }
        if !matrix.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{name}: non-finite matrix element"
            )));
        }
    }
    Ok(())
}

/// Check the dimensions and values of both Green's functions of the
/// output, the Matsubara and the retarded one.
fn check_green(input: &ImpurityInput, g: &[DenseMat], ret: &[DenseMat]) -> Result<(), Error> {
    let order = input.modes.len();
    check_matrices("impurity solver: G(iw)", g, input.delta_iw.len(), order)?;
    check_matrices("impurity solver: G(omega)", ret, input.omega.len(), order)
}

/// Complete both Dyson equations before asking for the occupations. The full
/// spectrum solver attaches its Lehmann representation and thermal state.
pub(super) fn complete(
    input: &ImpurityInput,
    bath: ImpurityBath,
    g_iw: Vec<DenseMat>,
    g_omega: Vec<DenseMat>,
    low_energy_report: Option<LowEnergyReport>,
    occupations: impl FnOnce() -> Result<Vec<f64>, Error>,
) -> Result<ImpurityOutput, Error> {
    check_green(input, &g_iw, &g_omega)?;
    let a_omega = spectral_function(&g_omega);
    let sigma_omega = real_axis_self_energy(input, &bath, &g_omega)?;
    let sigma_iw = dyson(input, &bath.matsubara(input)?, &g_iw)?;
    let result = ImpurityOutput {
        g_iw,
        sigma_iw,
        occupations: occupations()?,
        bath,
        g_omega,
        a_omega,
        sigma_omega,
        lehmann: None,
        thermal: None,
        low_energy_report,
    };
    result.check_results(input)?;
    Ok(result)
}

/// `A = (G^R† - G^R) / (2 pi i)`. Only diagonal entries reduce to
/// `-Im G^R_aa / pi` for a general complex retarded Green's function.
fn spectral_function(ret: &[DenseMat]) -> Vec<DenseMat> {
    ret.iter()
        .map(|green| {
            let mut out = DenseMat::zeros(green.nrows());
            for a in 0..green.nrows() {
                for b in 0..green.ncols() {
                    let difference = green.get(b, a).conj() - green.get(a, b);
                    out.set(a, b, difference / Complex::new(0.0, 2.0 * PI));
                }
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A purely imaginary off-diagonal spectral weight is lost by taking
    /// the imaginary part of each entry instead of the matrix difference.
    #[test]
    fn the_spectral_matrix_keeps_complex_off_diagonal_weights() {
        let mut green = DenseMat::zeros(2);
        green.set(0, 0, Complex::new(0.0, -1.0));
        green.set(1, 1, Complex::new(0.0, -2.0));
        green.set(0, 1, Complex::ONE);
        green.set(1, 0, -Complex::ONE);
        let weight = &spectral_function(&[green])[0];
        assert!((weight.get(0, 0) - Complex::from(1.0 / PI)).abs() < 1e-14);
        assert!((weight.get(1, 1) - Complex::from(2.0 / PI)).abs() < 1e-14);
        assert!((weight.get(0, 1) - Complex::new(0.0, 1.0 / PI)).abs() < 1e-14);
        assert_eq!(weight.get(1, 0), weight.get(0, 1).conj());
    }
}
