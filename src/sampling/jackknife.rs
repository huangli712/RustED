//
// Project : RustED (风荷)
// File    : src/sampling/jackknife.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : stratum totals and stratified Jackknife variances
//

/// The totals of the exact part `base` and of the `strata`: every
/// row of a stratum taken with the weight of one of its start vectors.
pub(crate) fn stratum_totals(base: &[f64], strata: &[(f64, &[Vec<f64>])]) -> Vec<f64> {
    totals_excluding(base, strata, None)
}

/// Sum the retained rows directly, rescaling only the affected stratum.
fn totals_excluding(
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    omitted: Option<(usize, usize)>,
) -> Vec<f64> {
    let mut totals = base.to_vec();
    for (b, (weight, rows)) in strata.iter().enumerate() {
        let count = rows.len() - usize::from(omitted.is_some_and(|(block, _)| block == b));
        for (r, row) in rows.iter().enumerate() {
            if omitted == Some((b, r)) {
                continue;
            }
            for (total, &value) in totals.iter_mut().zip(row.iter()) {
                *total += weight / count as f64 * value;
            }
        }
    }
    totals
}

/// The variances of the quantities by the stratified Jackknife over the
/// start vectors. `base` is the exact part of the totals, the low states;
/// `strata` the weight of one start vector of every block, `D_b - M_b`,
/// with the rows of its start vectors on the scale of the reference
/// energy; `quantities` gives the quantities of the totals. For every
/// start vector `r` of a block of `R` start vectors the totals without
/// it, the random part of the block rescaled to `R - 1` start vectors,
/// give `theta_{b,-r}`, and the variance of a quantity is
/// `sum_b (R - 1) / R sum_r (theta_{b,-r} - mean_r theta_{b,-r})^2`. A
/// block of fewer than two start vectors contributes nothing.
pub(crate) fn stratified_variances(
    base: &[f64],
    strata: &[(f64, &[Vec<f64>])],
    quantities: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let totals = stratum_totals(base, strata);
    let mut variances = vec![0.0; quantities(&totals).len()];
    for (b, (weight, rows)) in strata.iter().enumerate() {
        let count = rows.len();
        if count < 2 {
            continue;
        }
        let sums: Vec<f64> = (0..totals.len())
            .map(|w| rows.iter().map(|row| row[w]).sum())
            .collect();
        let deviations: Vec<Vec<f64>> = rows
            .iter()
            .enumerate()
            .map(|(r, row)| {
                let mut without = totals.clone();
                for ((total, &sum), &value) in without.iter_mut().zip(&sums).zip(row.iter()) {
                    let rest = sum - value;
                    let updated =
                        *total + weight * (rest / (count - 1) as f64 - sum / count as f64);
                    // If either subtraction loses more than eight bits,
                    // rebuild the whole row. The dominant draw may have
                    // hidden the exact part and other strata as well.
                    if rest.abs() * 256.0 < value.abs() || updated.abs() * 256.0 < total.abs() {
                        without = totals_excluding(base, strata, Some((b, r)));
                        break;
                    }
                    *total = updated;
                }
                quantities(&without)
            })
            .collect();
        for (q, variance) in variances.iter_mut().enumerate() {
            let mean = deviations.iter().map(|d| d[q]).sum::<f64>() / count as f64;
            *variance += (count - 1) as f64 / count as f64
                * deviations
                    .iter()
                    .map(|d| (d[q] - mean) * (d[q] - mean))
                    .sum::<f64>();
        }
    }
    variances
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Removing the dominant row leaves both the tiny row and the
    /// contributions of the other strata and the exact part.
    #[test]
    fn a_dominant_row_does_not_erase_the_other_weights() {
        let tiny = 1e-100;
        let rows = [vec![1.0, 2.0], vec![tiny, 7.0 * tiny]];
        let other = [vec![tiny, 3.0 * tiny]];
        let strata = [(2.0, rows.as_slice()), (1.0, other.as_slice())];
        let of = |t: &[f64]| vec![t[1] / t[0]];
        let variance = stratified_variances(&[tiny, -tiny], &strata, of)[0];
        // The two leave-one-out ratios are 16 / 4 and 2 to rounding.
        assert!((variance - 1.0).abs() < 1e-14, "{variance}");
    }

    /// The stratified Jackknife on data by hand: two blocks of three
    /// start vectors, of the weights `2` and `1`, over the totals `1`.
    /// For the first total the estimate is `23 / 3`, without a start
    /// vector of the first block `26 / 3`, `20 / 3` and `23 / 3`, without
    /// one of the second `7`, `51 / 6` and `45 / 6`: the variance
    /// `2 / 3 (1 + 1 + 0) + 2 / 3 (4 / 9 + 25 / 36 + 1 / 36)`,
    /// `4 / 3 + 7 / 9 = 19 / 9`. For the ratio of the two totals it is
    /// `0.0563032 + 0.0387765 = 0.0950797`. A block of one start vector
    /// changes the totals and contributes no variance.
    #[test]
    fn the_stratified_jackknife_is_the_hand_formula() {
        let first = [vec![1.0, 2.0], vec![3.0, 5.0], vec![2.0, 1.0]];
        let second = [vec![4.0, 1.0], vec![1.0, 3.0], vec![3.0, 2.0]];
        let base = [1.0, 1.0];
        let of = |t: &[f64]| vec![t[0], t[1] / t[0]];
        let strata = [(2.0, first.as_slice()), (1.0, second.as_slice())];
        let found = stratified_variances(&base, &strata, of);
        let linear = 19.0 / 9.0;
        assert!(
            (found[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            found[0]
        );
        let ratio = 0.056_303_2 + 0.038_776_5;
        assert!(
            (found[1] - ratio).abs() <= 1e-6,
            "{} against {ratio}",
            found[1]
        );
        // a block of one start vector contributes nothing: the first
        // total keeps its variance
        let single = [vec![5.0, 5.0]];
        let strata = [
            (2.0, first.as_slice()),
            (1.0, second.as_slice()),
            (3.0, single.as_slice()),
        ];
        let again = stratified_variances(&base, &strata, of);
        assert!(
            (again[0] - linear).abs() <= 1e-14,
            "{} against {linear}",
            again[0]
        );
    }
}
