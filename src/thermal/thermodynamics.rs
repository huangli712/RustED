//
// Project : RustED (风荷)
// File    : src/thermal/thermodynamics.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : thermodynamic quantities and rescaled rows of the thermal estimators
//

use crate::error::Error;
use crate::thermal::draw::Draw;

use crate::sampling::{stratified_variances, stratum_totals};

/// Every quantity of the totals `t` at the inverse temperature `beta`,
/// the sums shifted by `e_ref`: the partition function, the energy, the
/// heat capacity, the entropy, the observables and the share of the low
/// states. The free energy is taken from the partition function apart.
fn quantities(beta: f64, e_ref: f64, t: &[f64]) -> Vec<f64> {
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

/// The thermodynamic quantities and their sampling variances. A zero
/// partition sum in a leave-one-out replicate makes the ratios undefined.
pub(super) fn estimates(
    caller: &str,
    beta: f64,
    e_ref: f64,
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    sampled: bool,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let of = |t: &[f64]| quantities(beta, e_ref, t);
    let values = of(&stratum_totals(base, strata));
    let variances = if sampled {
        stratified_variances(base, strata, of)
    } else {
        vec![0.0; values.len()]
    };
    if values.iter().chain(&variances).any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "{caller}: undefined thermal or leave-one-out estimate at beta {beta}"
        )));
    }
    Ok((values, variances))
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

    use fir::complex::Complex;

    use crate::blocks::BlockBasis;
    use crate::hilbert::{FactorId, Sector};
    use crate::operators::{Elem, Expr};
    use crate::thermal::{LtlmOpts, TpqOpts};

    use crate::sampling::gaussian_start;
    use crate::testing::modes;
    use crate::thermal::{canonical_tpq, ltlm};

    /// With one Krylov vector the two leave-one-out energies are the
    /// occupations of the two starts, even when one weight is tiny.
    #[test]
    fn the_cold_single_level_keeps_both_jackknife_samples() {
        let space = modes(1).0;
        let blocks = [BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let h = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let identity = [Expr::new(Complex::ONE, vec![])];
        let tpq = TpqOpts {
            samples: 2,
            krylov: 1,
            seed: 1,
            ..TpqOpts::default()
        };
        let low = LtlmOpts {
            max_states: 0,
            samples: 2,
            krylov: 1,
            seed: 1,
            ..LtlmOpts::default()
        };
        let energies = [0, 1].map(|r| gaussian_start(1, 0, r, 2, &[])[1].abs().powi(2));
        let expected = (energies[0] - energies[1]).abs() / 2.0;
        let a = canonical_tpq(&h, &space, &blocks, &[400.0], &identity, &tpq).expect("tpq");
        let b = ltlm(&h, &space, &blocks, &[400.0], &identity, &low).expect("ltlm");
        for (unit, energy) in [
            (&a.observables[0][0], &a.energy[0]),
            (&b.results[0].observables[0], &b.results[0].energy),
        ] {
            assert!((unit.mean - 1.0).abs() < 1e-14, "{unit:?}");
            assert!(unit.error.abs() < 1e-14, "{unit:?}");
            assert!((energy.error - expected).abs() < 1e-14, "{energy:?}");
        }
        // Once the smaller weight has underflowed, the ratio without the
        // dominant sample is undefined, not a zero-error estimate.
        assert!(matches!(
            canonical_tpq(&h, &space, &blocks, &[1e6], &identity, &tpq),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            ltlm(&h, &space, &blocks, &[1e6], &identity, &low),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The totals are the exact part plus the rows of the strata, each
    /// with the weight of one of its start vectors; the rescaled rows are
    /// those of the draws times their factor on the new scale.
    #[test]
    fn the_totals_and_the_rescaled_rows_are_as_defined() {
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
