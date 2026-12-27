//
// Project : RustED
// File    : src/transport/drude.rs
// Purpose : Kohn's Drude weight and the optical sum rule
//

use std::f64::consts::PI;

use crate::transport::optical::DrudeWeight;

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
