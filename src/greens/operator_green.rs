//
// Project : RustED (风荷)
// File    : src/greens/operator_green.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : Green's functions of the tracked modes of an operator evolution
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::FactorId;
use crate::realtime::OperatorEvolution;

impl OperatorEvolution {
    /// The position of the tracked `mode`.
    fn mode_index(&self, mode: FactorId) -> Result<usize, Error> {
        self.modes().iter().position(|&m| m == mode).ok_or_else(|| {
            Error::InvalidInput(format!(
                "OperatorEvolution: the mode {} is not tracked",
                mode.index()
            ))
        })
    }

    /// `G^>(t_n, t_np) = -i Tr[rho0 A(t_n) A^dag(t_np)]` of the tracked
    /// `mode`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_gtr(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.contract(k, n, np, false)?;
        Ok(value * Complex::new(0.0, -1.0 / self.shifted_partition_function()))
    }

    /// `G^<(t_n, t_np) = +i Tr[rho0 A^dag(t_np) A(t_n)]` of the tracked
    /// `mode`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_les(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.contract(k, n, np, true)?;
        Ok(value * Complex::new(0.0, 1.0 / self.shifted_partition_function()))
    }

    /// `G^R(t_n, t_np) = -i Tr[rho0 {A(t_n), A^dag(t_np)}]` of the
    /// tracked `mode` for `np <= n`, the `t^+` convention at equal
    /// times, and `0` for `np > n`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked or
    /// a time index beyond the steps.
    pub fn greens_ret(&self, mode: FactorId, n: usize, np: usize) -> Result<Complex, Error> {
        if np > n {
            self.mode_index(mode)?;
            self.check_time_index(n)?;
            self.check_time_index(np)?;
            return Ok(Complex::ZERO);
        }
        Ok(self.greens_gtr(mode, n, np)? - self.greens_les(mode, n, np)?)
    }

    /// `G^{t tau}(t_n, tau) = -(1 / Z) Tr[e^{-(beta - tau) H0} c(t_n)
    /// e^{-tau H0} c^dag]` of the tracked `mode`: the real-time branch
    /// `c(t_n)` under the evolution, the imaginary-time one under the
    /// initial Hamiltonian `H0`. Their weights come from the stored
    /// eigenvalues, not from the Boltzmann weights, which may have
    /// underflowed.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a mode that is not tracked, a
    /// time index beyond the steps or `tau` outside `[0, beta]`.
    pub fn greens_mixed(&self, mode: FactorId, n: usize, tau: f64) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.mixed(k, n, tau, false)?;
        Ok(value.scale(-1.0 / self.shifted_partition_function()))
    }

    /// `G^{tau t}(tau, t_n) = +(1 / Z) Tr[e^{-(beta - tau) H0} c^dag
    /// e^{-tau H0} c(t_n)]` of the tracked `mode`.
    ///
    /// # Errors
    /// Returns the errors of `OperatorEvolution::greens_mixed`.
    pub fn greens_mixed_transpose(
        &self,
        mode: FactorId,
        n: usize,
        tau: f64,
    ) -> Result<Complex, Error> {
        let k = self.mode_index(mode)?;
        let value = self.mixed(k, n, tau, true)?;
        Ok(value.scale(1.0 / self.shifted_partition_function()))
    }
}
