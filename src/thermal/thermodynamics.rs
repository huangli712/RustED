//
// Project : RustED (风荷)
// File    : src/thermal/thermodynamics.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thermodynamic quantities and rescaled rows of the thermal estimators
//

use crate::thermal::draw::Draw;

/// Every quantity of the totals `t` at the inverse temperature `beta`,
/// the sums shifted by `e_ref`: the partition function, the energy, the
/// heat capacity, the entropy, the observables and the share of the low
/// states. The free energy is taken from the partition function apart.
pub(super) fn quantities(beta: f64, e_ref: f64, t: &[f64]) -> Vec<f64> {
    let (z, a, b) = (t[0], t[1], t[2]);
    let u = a / z;
    let mut found = vec![
        z,
        u,
        beta * beta * (b / z - u * u),
        z.ln() + beta * (u - e_ref),
    ];
    found.extend(t[3..t.len() - 1].iter().map(|&value| value / z));
    found.push(t[t.len() - 1] / z);
    found
}

/// The rows of the `draws` at the inverse temperature of index `j`, on
/// the scale of the reference energy `shift`: the row of a draw times
/// `exp(-beta (shift_draw - shift))`.
pub(super) fn rescaled(draws: &[Draw], j: usize, beta: f64, shift: f64) -> Vec<Vec<f64>> {
    draws
        .iter()
        .map(|draw| {
            let scale = (-beta * (draw.shift - shift)).exp();
            draw.rows[j]
                .iter()
                .map(|&value| scale * value)
                .collect::<Vec<f64>>()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::sampling::stratum_totals;

    /// The totals are the exact part plus the rows of the strata, each
    /// with the weight of one of its start vectors; the rescaled rows are
    /// those of the draws times their factor on the new scale.
    #[test]
    fn the_totals_and_the_rescaled_rows() {
        let first = [vec![1.0, 0.0], vec![3.0, 0.0]];
        let second = [vec![10.0, 10.0]];
        let strata = [(0.5, first.as_slice()), (2.0, second.as_slice())];
        // 1 + 0.5 / 2 * (1 + 3) + 2 * 10, 2 + 2 * 10
        assert_eq!(stratum_totals(&[1.0, 2.0], &strata), vec![22.0, 22.0]);

        let draws = [Draw {
            shift: 1.5,
            rows: vec![vec![2.0, -4.0]],
        }];
        let scale = (-0.5f64 * (1.5 - 0.5)).exp();
        assert_eq!(
            rescaled(&draws, 0, 0.5, 0.5),
            vec![vec![scale * 2.0, scale * -4.0]]
        );
    }
}
