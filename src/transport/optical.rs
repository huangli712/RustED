//
// Project : RustED (风荷)
// File    : src/transport/optical.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the options and the results of the transport coefficients
//

use std::f64::consts::PI;

use crate::krylov::EigensolverOpts;

use crate::budget::VECTOR_BUDGET;

/// The Drude weight of a lattice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrudeWeight {
    /// The Drude weight without the part the states degenerate with
    /// those they are reached from carry, `D_opt - D_deg`: the part a
    /// thermodynamic limit may keep.
    pub regular: f64,

    /// The part of `D_opt` the states degenerate with those they are
    /// reached from carry, `D_deg`: a diagnostic of the temperature,
    /// zero at zero temperature. It takes no part in the sum rule.
    pub degenerate: f64,
}

/// Thermal sums accumulated in state and transition order.
#[derive(Default)]
pub(super) struct DrudeSums {
    /// The bond kinetic energy `<tau>`.
    pub(super) kinetic: f64,

    /// `sum_n p_n S_n`, with both kept and omitted final states.
    pub(super) inverse_gap: f64,

    /// `sum_n p_n |P_{E_n} J|n>|^2` within the kept degenerate levels.
    pub(super) level: f64,
}

impl DrudeSums {
    /// Split the Drude weight and check the sum rule on the unbroadened
    /// lines, counting the regular and degenerate parts together.
    pub(super) fn finish(
        &self,
        beta: Option<f64>,
        volume: f64,
        lines: &[(f64, f64)],
    ) -> (DrudeWeight, f64, f64) {
        let degenerate = match beta {
            Some(beta) => beta * self.level / (2.0 * volume),
            None => 0.0,
        };
        let drude = DrudeWeight {
            regular: (self.kinetic / 2.0 - self.inverse_gap) / volume - degenerate,
            degenerate,
        };
        let sum_rule = PI * self.kinetic / volume;
        let residual = 2.0 * PI * (drude.regular + drude.degenerate)
            + lines.iter().map(|&(_, weight)| weight).sum::<f64>()
            - sum_rule;
        (drude, sum_rule, residual)
    }
}

/// The optical conductivity of a lattice.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalConductivity {
    /// The frequencies.
    pub omega: Vec<f64>,

    /// The regular conductivity `sigma_reg(omega)`: the lines below
    /// broadened with the Lorentzian of the half width `broadening`.
    pub sigma_reg: Vec<f64>,

    /// The unbroadened lines of the regular conductivity, `(position,
    /// weight)`, in ascending order of the position: the weight is what
    /// the line adds to the integral of the conductivity, a line at
    /// `-Delta` being counted apart from the one at `Delta`.
    pub lines: Vec<(f64, f64)>,

    /// The Drude weight.
    pub drude: DrudeWeight,

    /// The kinetic energy of the bonds `<tau>`, `tau = d^2H / dA^2`.
    pub kinetic: f64,

    /// The right side of the sum rule, `pi <tau> / V`.
    pub sum_rule: f64,

    /// What the two sides of the sum rule miss each other,
    /// `2 pi D_opt + sum of the lines - pi <tau> / V`.
    pub residual: f64,

    /// Diagnostics of the retained thermal trace, or `None` for the
    /// ground level at zero temperature.
    pub truncation: Option<crate::diagonalization::ThermalTruncation>,
}

/// The options of `conductivity`.
#[derive(Clone, Debug, PartialEq)]
pub struct ConductivityOpts {
    /// The inverse temperature. `None`, the default, takes the ground
    /// level; otherwise the low states `diagonalize_thermal` keeps at
    /// that inverse temperature, over the kept subspace alone.
    pub beta: Option<f64>,

    /// The energy gap below which two states count as degenerate: the
    /// pairs of no gap give no line to the regular conductivity and no
    /// term to the sum of the Drude weight, `1e-8`.
    pub degeneracy: f64,

    /// The half width of the Lorentzian the lines of the regular
    /// conductivity are broadened with, `0.1`.
    pub broadening: f64,

    /// Largest Krylov dimension per vector the current is applied to,
    /// the dimension of the block at most, `300`.
    pub krylov: usize,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`, `1e-9`.
    pub cutoff: f64,

    /// The largest number of low states enumerated, `20`.
    pub max_states: usize,

    /// The options of the eigenpair searches of the ground level and of the
    /// low states.
    pub eigensolver: EigensolverOpts,
}

impl Default for ConductivityOpts {
    /// The ground level, the degeneracy `1e-8`, the half width `0.1`,
    /// three hundred Krylov vectors, the budget of the vectors, the
    /// cutoff `1e-9`, twenty low states and the default options of the
    /// eigenpair searches.
    fn default() -> Self {
        Self {
            beta: None,
            degeneracy: 1e-8,
            broadening: 0.1,
            krylov: 300,
            budget: VECTOR_BUDGET,
            cutoff: 1e-9,
            max_states: 20,
            eigensolver: EigensolverOpts::default(),
        }
    }
}
