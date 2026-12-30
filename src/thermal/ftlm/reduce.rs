//
// Project : RustED (风荷)
// File    : src/thermal/ftlm/reduce.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the reduction of the sampled contributions of the finite-
//           temperature Lanczos method to its thermodynamic result
//
use std::mem::size_of;

use crate::error::Error;
use crate::sampling::SampleEstimate;
use crate::thermal::estimate::ThermodynamicEstimate;
use crate::thermal::ftlm::contribution::Contribution;

use crate::budget::uncountable;

/// The blocks of a run as `assemble` visits them: every block once, its
/// samples in their order.
pub(super) trait Source<'a> {
    /// Hand every block to the `visitor`: its number of states, whether
    /// its samples are sampled ones, and its contributions.
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    );
}

/// The traces over the start vectors at one inverse temperature, and
/// their covariance.
struct TraceSums {
    /// `Tr[e^{-beta (H - E_min)}]`, `Tr[H e^{-beta (H - E_min)}]`,
    /// `Tr[H^2 e^{-beta (H - E_min)}]` and `Tr[O e^{-beta (H - E_min)}]`.
    total: Vec<f64>,

    /// The covariance of the sums.
    covariance: Vec<Vec<f64>>,
}

impl TraceSums {
    /// Zero sums of `width` components.
    fn new(width: usize) -> Self {
        Self {
            total: vec![0.0; width],
            covariance: vec![vec![0.0; width]; width],
        }
    }

    /// Add the block of `dim` states whose `rows` are the traces of its
    /// start vectors: the sums grow by `dim / count` times their total,
    /// their covariance by the spread of the vectors when they are
    /// `sampled`.
    fn add(&mut self, dim: usize, rows: &[Vec<f64>], sampled: bool) {
        let count = rows.len();
        let gain = dim as f64 / count as f64;
        let width = self.total.len();
        if sampled && count > 1 {
            let mean: Vec<f64> = (0..width)
                .map(|j| rows.iter().map(|row| row[j]).sum::<f64>() / count as f64)
                .collect();
            let factor = gain * gain * count as f64 / (count as f64 - 1.0);
            for row in rows {
                for (a, x) in row.iter().enumerate() {
                    for (b, y) in row.iter().enumerate() {
                        self.covariance[a][b] += factor * (x - mean[a]) * (y - mean[b]);
                    }
                }
            }
        }
        for row in rows {
            for (j, x) in row.iter().enumerate() {
                self.total[j] += gain * x;
            }
        }
    }

    /// The standard deviation of `gradient . total`, the covariance
    /// propagated.
    fn spread(&self, gradient: &[f64]) -> f64 {
        let mut variance = 0.0f64;
        for (a, &g) in gradient.iter().enumerate() {
            let mut row = 0.0f64;
            for (&c, &h) in self.covariance[a].iter().zip(gradient) {
                row += c * h;
            }
            variance += g * row;
        }
        variance.max(0.0).sqrt()
    }
}

/// The samples of a run that was not cut, in the order of the blocks.
pub(super) struct UnshardedSamples<'a>(pub(super) &'a [(usize, bool, Vec<Contribution>)]);

impl<'a> Source<'a> for UnshardedSamples<'a> {
    fn visit(
        &mut self,
        visitor: &mut dyn FnMut(usize, bool, &mut dyn Iterator<Item = &'a Contribution>),
    ) {
        let data = self.0;
        for (dim, sampled, contributions) in data {
            visitor(*dim, *sampled, &mut contributions.iter());
        }
    }
}

/// The thermodynamics of the `sums` at the inverse temperature `beta`,
/// the exponentials shifted by `e_ref`, the traces those of `H` itself:
/// every quantity with the standard error the covariance of the sums
/// gives, by the first order.
fn thermodynamics(beta: f64, e_ref: f64, sums: &TraceSums) -> ThermodynamicEstimate {
    let total = &sums.total;
    let (z, a, b) = (total[0], total[1], total[2]);
    let width = total.len();
    // `<H>` and `<H^2>` against the shifted exponential
    let u = a / z;
    let mut gradient = vec![0.0f64; width];
    gradient[0] = 1.0;
    let partition = SampleEstimate {
        mean: z,
        error: sums.spread(&gradient),
    };
    // `E = A / Z`
    gradient[0] = -a / (z * z);
    gradient[1] = 1.0 / z;
    let energy = SampleEstimate {
        mean: u,
        error: sums.spread(&gradient),
    };
    // `C = beta^2 (B / Z - (A / Z)^2)`
    gradient[0] = (2.0 * u * a - b) / (z * z);
    gradient[1] = -2.0 * u / z;
    gradient[2] = 1.0 / z;
    let heat = SampleEstimate {
        mean: beta * beta * (b / z - u * u),
        error: beta * beta * sums.spread(&gradient),
    };
    // `F = e_ref - ln Z / beta`
    let free = if beta == 0.0 {
        None
    } else {
        gradient.fill(0.0);
        gradient[0] = -1.0 / (beta * z);
        Some(SampleEstimate {
            mean: e_ref - z.ln() / beta,
            error: sums.spread(&gradient),
        })
    };
    // `S = ln Z + beta (U - E_min)`, `Z` on the scale of `E_min`: `Z`
    // enters through `U = A / Z` as well
    gradient.fill(0.0);
    gradient[0] = (1.0 - beta * u) / z;
    gradient[1] = beta / z;
    let entropy = SampleEstimate {
        mean: z.ln() + beta * (u - e_ref),
        error: sums.spread(&gradient),
    };
    // `<O> = O_trace / Z`
    let observables = (0..width - 3)
        .map(|j| {
            gradient.fill(0.0);
            gradient[0] = -total[3 + j] / (z * z);
            gradient[3 + j] = 1.0 / z;
            SampleEstimate {
                mean: total[3 + j] / z,
                error: sums.spread(&gradient),
            }
        })
        .collect();
    ThermodynamicEstimate {
        beta,
        emin: e_ref,
        partition,
        energy,
        free,
        entropy,
        heat,
        observables,
    }
}

/// The bytes the reduction of `count` samples of `observables`
/// observables at `betas` inverse temperatures takes beside the `held`
/// bytes: the rows of one inverse temperature, `8` bytes a number, the
/// list that holds them and the `extra` bytes of a sample beside its
/// row, the covariance of `3 + observables` numbers squared and the
/// outputs, one `ThermodynamicEstimate` an inverse temperature.
///
/// # Errors
/// Returns `Error::CapacityExceeded` for a byte count no `usize` can
/// hold.
pub(super) fn ftlm_reduction_bytes(
    observables: usize,
    betas: usize,
    count: usize,
    held: usize,
    extra: usize,
    limit: usize,
) -> Result<usize, Error> {
    let width = observables.checked_add(3);
    let row = width
        .and_then(|n| n.checked_mul(8))
        .and_then(|n| n.checked_add(size_of::<Vec<f64>>()))
        .and_then(|n| n.checked_add(extra));
    row.and_then(|row| count.checked_mul(row))
        .and_then(|rows| held.checked_add(rows))
        .and_then(|n| {
            width
                .and_then(|width| width.checked_mul(width))
                .and_then(|square| square.checked_mul(8))
                .and_then(|square| n.checked_add(square))
        })
        .and_then(|n| {
            betas
                .checked_mul(size_of::<ThermodynamicEstimate>())
                .and_then(|outputs| n.checked_add(outputs))
        })
        .ok_or(uncountable(limit))
}

/// The thermodynamics of the samples of a run at every inverse
/// temperature of `betas`, for `observables` observables: the sums
/// shifted by the lowest Ritz value met, `E_min`, summed as `ftlm` sums
/// them, every quantity with the standard error the covariance of the
/// sums gives. The `held` bytes the run keeps are counted beside the
/// rows of the reduction, the covariance and the outputs, within the
/// `limit`; a sample takes `extra` bytes beside its row.
///
/// # Errors
/// Returns `Error::InvalidInput` when no start vector is met, as `ftlm`
/// does for a list without blocks, and `Error::CapacityExceeded` when
/// the rows of the reduction, the covariance and the outputs do not fit
/// beside what is held.
pub(super) fn assemble(
    betas: &[f64],
    observables: usize,
    held: usize,
    extra: usize,
    limit: usize,
    source: &mut dyn Source,
) -> Result<Vec<ThermodynamicEstimate>, Error> {
    let width = observables + 3;
    // the lowest Ritz value met, and the number of the samples
    let mut e_ref = f64::INFINITY;
    let mut count = Some(0usize);
    source.visit(&mut |_, _, samples| {
        for c in samples {
            e_ref = e_ref.min(c.shift);
            count = count.and_then(|n| n.checked_add(1));
        }
    });
    if !e_ref.is_finite() {
        return Err(Error::InvalidInput(
            "ftlm: the blocks hold no state".to_owned(),
        ));
    }
    // the rows of one inverse temperature, the covariance and the outputs
    // beside the kept contributions
    let count = count.ok_or(uncountable(limit))?;
    let needed = ftlm_reduction_bytes(observables, betas.len(), count, held, extra, limit)?;
    if needed > limit {
        return Err(Error::CapacityExceeded {
            requested: needed,
            limit,
        });
    }
    // the sums at every inverse temperature, the contributions rescaled to the reference
    let mut found = Vec::with_capacity(betas.len());
    for (k, &beta) in betas.iter().enumerate() {
        let mut sums = TraceSums::new(width);
        source.visit(&mut |dim, sampled, samples| {
            let rows: Vec<Vec<f64>> = samples
                .map(|c| {
                    let scale = (-beta * (c.shift - e_ref)).exp();
                    let row = &c.rows[k];
                    let (shift, z, a) = (c.shift, row[0], row[1]);
                    let mut scaled = vec![0.0; width];
                    scaled[0] = scale * z;
                    scaled[1] = scale * (a + shift * z);
                    scaled[2] = scale * (row[2] + 2.0 * shift * a + shift * shift * z);
                    for (o, value) in scaled[3..].iter_mut().zip(&row[3..]) {
                        *o = scale * value;
                    }
                    scaled
                })
                .collect();
            sums.add(dim, &rows, sampled);
        });
        found.push(thermodynamics(beta, e_ref, &sums));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The standard error of the entropy follows the gradient of
    /// `S = ln Z + beta (U - E_min)` with `U = A / Z`: `Z` enters through
    /// `U` as well, `dS / dZ = (1 - beta U) / Z`. The gradient `1 / Z`
    /// alone, the defect of the first version, reports another error.
    #[test]
    fn the_error_of_the_entropy_takes_the_dependence_on_the_partition_sum() {
        let (beta, e_ref) = (3.0, -1.0);
        // `U = 4` and `<H^2> = 17`: the two terms of the gradient apart
        let (z, a, b) = (2.0, 8.0, 34.0);
        let mut sums = TraceSums::new(3);
        sums.total = vec![z, a, b];
        // unit variances, the covariance of `Z` and `A` a quarter
        for k in 0..3 {
            sums.covariance[k][k] = 1.0;
        }
        sums.covariance[0][1] = 0.25;
        sums.covariance[1][0] = 0.25;
        let found = thermodynamics(beta, e_ref, &sums);
        let u = a / z;
        assert_eq!(found.entropy.mean, z.ln() + beta * (u - e_ref));
        let (dz, da) = ((1.0 - beta * u) / z, beta / z);
        let expected = (dz * dz + da * da + 2.0 * dz * da * 0.25).sqrt();
        assert_eq!(found.entropy.error, expected);
        // the gradients of the other quantities are those of before
        assert_eq!(found.partition.error, 1.0);
        let (dz, da) = (-a / (z * z), 1.0 / z);
        let expected = (dz * dz + da * da + 2.0 * dz * da * 0.25).sqrt();
        assert_eq!(found.energy.error, expected);
        let Some(free) = &found.free else {
            panic!("no free energy at beta = {beta}");
        };
        assert!(
            (free.error - 1.0 / (beta * z)).abs() <= 1e-15,
            "{}",
            free.error
        );
    }
}
