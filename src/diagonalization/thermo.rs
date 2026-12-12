//
// Project : RustED (风荷)
// File    : src/diagonalization/thermo.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thermodynamic quantities of the thermal state
//

use crate::diagonalization::ThermalState;
use crate::error::Error;

impl ThermalState {
    /// The first two moments of the shifted eigenvalues `e_n = E_n -
    /// E_min` under the Boltzmann weights: `<e>` and `<e^2>`.
    fn shifted_moments(&self) -> (f64, f64) {
        let mut first = 0.0;
        let mut second = 0.0;
        for (b, block) in self.diag.blocks.iter().enumerate() {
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

    use crate::testing::{hubbard, thermal};

    /// The closed forms of the Hubbard atom `(u, mu)` at `beta`:
    /// `Z`, `<H>`, `C`, `S` and `F`.
    fn atom(u: f64, mu: f64, beta: f64) -> (f64, f64, f64, f64, f64) {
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
    fn hubbard_atom_thermodynamics() {
        let (u, mu) = (1.7, 0.6);
        let (space, h) = hubbard(1, 0.0, u, mu);
        for beta in [0.05, 0.3, 1.0, 4.0, 20.0] {
            let state = thermal(&h, &space, beta);
            let (z, energy, heat, entropy, free) = atom(u, mu, beta);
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
            .blocks
            .iter()
            .flat_map(|block| block.evals.iter())
            .map(|e| (-beta * e).exp())
            .sum();
        assert!((-z.ln() / beta - free).abs() < 1e-12);
    }
}
