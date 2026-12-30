//
// Project : RustED (风荷)
// File    : src/impurity/bath.rs
// Purpose : the discrete bath coupled to the impurity modes
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::math::iomega;

use crate::bath::{ChainBath, MatrixStarBath};
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::impurity::input::{BathMethod, ImpurityInput};

use crate::bath::{fit_imtime, fit_matrix_matsubara, fit_matsubara};

/// The bath of the Hamiltonian, whether supplied directly or fitted to data.
#[derive(Clone, Debug)]
pub enum ImpurityBath {
    /// One chain per mode, `None` for a mode without a bath.
    Chains(Vec<Option<ChainBath>>),

    /// A common star with matrix weights over the impurity modes.
    MatrixStar(MatrixStarBath),
}

impl ImpurityBath {
    /// Select the bath from the validated input and its fitting axis.
    pub(super) fn discretize(input: &ImpurityInput) -> Result<Self, Error> {
        let off_diagonal = input.check()?;
        match &input.bath {
            BathMethod::MatrixStar(levels) => {
                Ok(Self::MatrixStar(MatrixStarBath::from_star(levels)?))
            }
            BathMethod::Star(levels) => levels
                .iter()
                .map(|list| {
                    (!list.is_empty())
                        .then(|| ChainBath::from_star(list))
                        .transpose()
                })
                .collect::<Result<_, _>>()
                .map(Self::Chains),
            BathMethod::Grid if off_diagonal => Ok(Self::MatrixStar(fit_matrix_matsubara(
                input.beta,
                input.delta_iw,
                input.grid,
            )?)),
            BathMethod::Grid => (0..input.modes.len())
                .map(|a| fit_chain(input, a))
                .collect::<Result<_, _>>()
                .map(Self::Chains),
        }
    }

    /// The actual hybridization of the discrete Hamiltonian at `z`.
    pub(super) fn delta(&self, z: Complex) -> Result<DenseMat, Error> {
        match self {
            Self::MatrixStar(star) => Ok(star.delta(z)),
            Self::Chains(chains) => {
                let mut delta = DenseMat::zeros(chains.len());
                for (a, chain) in chains.iter().enumerate() {
                    if let Some(chain) = chain {
                        delta.set(a, a, chain.delta(z)?);
                    }
                }
                Ok(delta)
            }
        }
    }

    pub(crate) fn matsubara(&self, input: &ImpurityInput) -> Result<Vec<DenseMat>, Error> {
        (0..input.delta_iw.len())
            .map(|n| self.delta(Complex::new(0.0, iomega(input.beta, n as i64))))
            .collect()
    }

    /// Check every residual before taking the maximum: `f64::max` drops NaNs.
    /// Solver-supplied baths must also be safe to evaluate on the given modes.
    pub(super) fn checked_residual(&self, modes: usize) -> Result<f64, Error> {
        let valid = |x: f64| x.is_finite() && x >= 0.0;
        match self {
            Self::Chains(chains) => {
                if chains.len() != modes {
                    return Err(Error::InvalidInput(format!(
                        "impurity solver: {} chain slots for {modes} modes",
                        chains.len()
                    )));
                }
                let mut largest = 0.0f64;
                for chain in chains.iter().flatten() {
                    if !valid(chain.residual)
                        || chain.energies.len() != chain.hoppings.len() + 1
                        || chain.weights.len() != chain.grid.len()
                        || !chain.total_weight.is_finite()
                        || chain
                            .energies
                            .iter()
                            .chain(&chain.hoppings)
                            .chain(&chain.grid)
                            .chain(&chain.weights)
                            .any(|x| !x.is_finite())
                    {
                        return Err(Error::InvalidInput(
                            "impurity solver: invalid chain dimensions, values or fit residual"
                                .to_owned(),
                        ));
                    }
                    largest = largest.max(chain.residual);
                }
                Ok(largest)
            }
            Self::MatrixStar(star) => {
                if !valid(star.residual)
                    || star.energies.is_empty()
                    || star.energies.len() != star.weights.len()
                    || star.energies.iter().any(|x| !x.is_finite())
                    || star.weights.iter().any(|weight| {
                        weight.nrows() != modes || weight.ncols() != modes || !weight.is_finite()
                    })
                {
                    return Err(Error::InvalidInput(
                        "impurity solver: invalid matrix bath dimensions, values or fit residual"
                            .to_owned(),
                    ));
                }
                Ok(star.residual)
            }
        }
    }
}

/// Test for a vacant mode on the same axis as the fit.
fn fit_chain(input: &ImpurityInput, a: usize) -> Result<Option<ChainBath>, Error> {
    if input.delta_tau.is_empty() {
        let values: Vec<Complex> = input.delta_iw.iter().map(|d| d.get(a, a)).collect();
        if values.iter().all(|&z| z == Complex::ZERO) {
            return Ok(None);
        }
        fit_matsubara(input.beta, &values, input.grid).map(Some)
    } else {
        let values: Vec<f64> = input.delta_tau.iter().map(|d| d.get(a, a).re).collect();
        if values.iter().all(|&x| x == 0.0) {
            return Ok(None);
        }
        fit_imtime(input.beta, input.taus, &values, input.grid).map(Some)
    }
}
