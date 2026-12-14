//
// Project : RustED (风荷)
// File    : src/bath/bath_nambu_fit.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fit of a Nambu star bath to the hybridization data on
//           the Matsubara axis by the Levenberg-Marquardt method
//

use crate::bath::BathFitOpts;
use crate::dense::Matrix;
use crate::error::Error;

use crate::bath::bath_fit::step;

use super::bath_nambu::{check, hermitian_eigh, largest};
use super::bath_nambu_residues::{
    deviation, flatten, merge, projected, residuals, residues, unflatten,
};

/// The accepted steps over which the objective of a fit is watched, and
/// the relative change below which the fit stalled: a valley too flat to
/// be worth following, that of a level whose weight vanishes.
const WINDOW: usize = 10;
const STALL: f64 = 0.3;

/// The energies over which a new level is tried, spread logarithmically
/// over the range of the grid.
const CANDIDATES: usize = 24;

/// The candidates at which the last level of a fit starts besides the
/// best one, spread over the candidates.
const LAST_STARTS: [usize; 3] = [3, 11, 19];

/// The residual of a fit as a function of its parameters.
type Model<'a> = &'a dyn Fn(&[f64]) -> Result<Vec<f64>, Error>;

/// The levels of a Nambu star bath, their energies ascending.
type Levels = Vec<(f64, Matrix)>;

/// The objective of the least squares residues of the `energies`, the
/// data alone.
///
/// # Errors
/// Returns the errors of `eigh`.
fn objective(
    energies: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
) -> Result<f64, Error> {
    let residues = residues(energies, normal, anomalous, beta)?;
    let levels: Vec<(f64, Matrix)> = energies.iter().copied().zip(residues).collect();
    Ok(residuals(&levels, normal, anomalous, beta, scale)
        .iter()
        .map(|value| value * value)
        .sum())
}

/// A new level added to the `energies`: it starts where it lowers the
/// objective most among the `CANDIDATES` energies over the `range`, then
/// all the energies are refined together. A level added to positive
/// weights starts with a positive one.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn add(
    energies: &mut Vec<f64>,
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(), Error> {
    let eps = best(energies, range, normal, anomalous, beta, scale)?;
    place(energies, eps, normal, anomalous, beta, scale, opts)
}

/// The `k`-th of the `CANDIDATES` energies over the `range`.
fn candidate(range: (f64, f64), k: usize) -> f64 {
    range.0 * (range.1 / range.0).powf(k as f64 / (CANDIDATES - 1) as f64)
}

/// The energy of the candidate that lowers the objective most when a
/// level is added to the `energies` there.
///
/// # Errors
/// Returns the errors of `eigh`.
fn best(
    energies: &[f64],
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
) -> Result<f64, Error> {
    let mut best: Option<(f64, f64)> = None;
    for k in 0..CANDIDATES {
        let eps = candidate(range, k);
        let mut trial = energies.to_vec();
        trial.push(eps);
        trial.sort_by(f64::total_cmp);
        let value = objective(&trial, normal, anomalous, beta, scale)?;
        if best.as_ref().is_none_or(|(low, _)| value < *low) {
            best = Some((value, eps));
        }
    }
    Ok(best.expect("a candidate").1)
}

/// The `energies` with a new level at the energy `eps`, all the energies
/// refined together.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn place(
    energies: &mut Vec<f64>,
    eps: f64,
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(), Error> {
    energies.push(eps);
    energies.sort_by(f64::total_cmp);
    *energies = refine(energies, normal, anomalous, beta, scale, opts)?.0;
    Ok(())
}

/// The parameter vector the Levenberg-Marquardt method reaches from the
/// `start` along the `model`, whose Jacobian is taken by differences,
/// forward ones or central ones when `central`: the latter let a
/// direction that a projection inside the model cut off open again. The
/// run ends below the tolerance of `opts`, or stalls above it: the
/// objective lowered by a relative `STALL` at most over the last
/// `WINDOW` accepted steps, a valley too flat to be worth following,
/// that of a level whose weight vanishes. Returns the parameters, the
/// objective, whether the run ended, and the iterations.
///
/// # Errors
/// Returns the errors of the model and of `step`.
fn descend(
    model: Model<'_>,
    start: &[f64],
    central: bool,
    opts: &BathFitOpts,
) -> Result<(Vec<f64>, f64, bool, usize), Error> {
    let width = start.len();
    let mut y = start.to_vec();
    let mut r = model(&y)?;
    let mut cost = 0.5 * r.iter().map(|value| value * value).sum::<f64>();
    let (mut lambda, mut solved, mut stalled) = (1e-3, false, false);
    // the objective before the last accepted steps, the oldest first
    let mut before: Vec<f64> = Vec::with_capacity(WINDOW);
    let mut iterations = 0;
    while iterations < opts.max_steps {
        if (2.0 * cost / r.len() as f64).sqrt() < opts.tolerance {
            solved = true;
            break;
        }
        // the Jacobian by differences
        let mut jacobian = vec![0.0; r.len() * width];
        for i in 0..width {
            let move_by = 1e-7 * (1.0 + y[i].abs());
            y[i] += move_by;
            let plus = model(&y)?;
            y[i] -= move_by;
            if central {
                y[i] -= move_by;
                let minus = model(&y)?;
                y[i] += move_by;
                for (k, (a, b)) in plus.iter().zip(&minus).enumerate() {
                    jacobian[k * width + i] = (a - b) / (2.0 * move_by);
                }
            } else {
                for (k, (a, b)) in plus.iter().zip(&r).enumerate() {
                    jacobian[k * width + i] = (a - b) / move_by;
                }
            }
        }
        // the step, damped until it lowers the objective
        loop {
            let by = step(&jacobian, &r, lambda)?;
            let candidate: Vec<f64> = y.iter().zip(&by).map(|(a, b)| a + b).collect();
            let moved = model(&candidate)?;
            let value = 0.5 * moved.iter().map(|x| x * x).sum::<f64>();
            if value < cost {
                before.push(cost);
                if before.len() > WINDOW {
                    before.remove(0);
                }
                // the objective hardly moved over the window: a stall
                stalled = before.len() == WINDOW && before[0] - value <= STALL * before[0];
                y = candidate;
                r = moved;
                cost = value;
                lambda = (lambda / 3.0).max(1e-15);
                break;
            }
            lambda *= 10.0;
            if lambda >= 1e15 {
                stalled = true;
                break;
            }
        }
        iterations += 1;
        if stalled {
            solved = (2.0 * cost / r.len() as f64).sqrt() < opts.tolerance;
            break;
        }
    }
    Ok((y, cost, solved || stalled, iterations))
}

/// The energies the Levenberg-Marquardt method reaches from the `start`:
/// the residues are the least squares ones of the energies, and only the
/// energies move, as their logarithms, kept positive. Returns the
/// energies, whether the run ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn refine(
    start: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Vec<f64>, bool, usize), Error> {
    let model = |y: &[f64]| -> Result<Vec<f64>, Error> {
        let energies: Vec<f64> = y.iter().map(|value| value.exp()).collect();
        let residues = residues(&energies, normal, anomalous, beta)?;
        let levels: Vec<(f64, Matrix)> = energies.into_iter().zip(residues).collect();
        Ok(residuals(&levels, normal, anomalous, beta, scale))
    };
    let y: Vec<f64> = start.iter().map(|eps| eps.ln()).collect();
    let (y, _, ended, iterations) = descend(&model, &y, false, opts)?;
    let energies: Vec<f64> = y.iter().map(|value| value.exp()).collect();
    Ok((energies, ended, iterations))
}

/// The levels the Levenberg-Marquardt method reaches from the `start`
/// with the energies and the residues moving together, the residues
/// projected to be Hermitian positive semidefinite inside the model: the
/// objective is the deviation of a bath that could be used, never that
/// of a fit that needs a negative weight. The energies move as their
/// logarithms, the residues by their free entries, and the Jacobian is
/// taken by central differences. Returns the levels, whether the run
/// ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn constrain(
    start: &[(f64, Matrix)],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, usize), Error> {
    let poles = start.len();
    let order = 2 * normal[0].nrows();
    // the logarithms of the energies, then the free entries of every
    // residue
    let levels = |y: &[f64]| -> Result<Vec<(f64, Matrix)>, Error> {
        (0..poles)
            .map(|k| {
                let entries = &y[poles + k * order * order..poles + (k + 1) * order * order];
                Ok((y[k].exp(), projected(&unflatten(entries, order))?))
            })
            .collect()
    };
    let model = |y: &[f64]| -> Result<Vec<f64>, Error> {
        Ok(residuals(&levels(y)?, normal, anomalous, beta, scale))
    };
    let mut y: Vec<f64> = start.iter().map(|(eps, _)| eps.ln()).collect();
    for (_, residue) in start {
        y.extend(flatten(residue));
    }
    let (y, _, ended, iterations) = descend(&model, &y, true, opts)?;
    Ok((levels(&y)?, ended, iterations))
}

/// The levels the fit reaches from the complete `energies`: they are
/// refined once more, and the fit stands when their least squares
/// residues are positive semidefinite; else the energies and the
/// residues move together under the constraint, from the fit projected
/// onto it. Returns the levels, whether the fit stands, whether the run
/// ended, and the iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn settle(
    energies: &[f64],
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, bool, usize), Error> {
    let refined = refine(energies, normal, anomalous, beta, scale, opts)?;
    let residues = residues(&refined.0, normal, anomalous, beta)?;
    let lowest = residues
        .iter()
        .map(|residue| hermitian_eigh(residue).map(|(values, _)| values[0]))
        .collect::<Result<Vec<f64>, Error>>()?
        .into_iter()
        .fold(0.0f64, f64::min);
    let start: Levels = refined
        .0
        .iter()
        .copied()
        .zip(residues)
        .map(|(eps, residue)| Ok((eps, projected(&residue)?)))
        .collect::<Result<Levels, Error>>()?;
    if lowest >= -1e-9 * scale {
        return Ok((start, true, refined.1, refined.2));
    }
    let constrained = constrain(&start, normal, anomalous, beta, scale, opts)?;
    Ok((
        constrained.0,
        false,
        constrained.1,
        refined.2 + constrained.2,
    ))
}

/// The levels of the fit with its last level added to the `energies`,
/// all the others given: the level starts where it lowers the objective
/// most and again at the candidates of `LAST_STARTS`, every start
/// settled by `settle`; the bath that deviates least from the data is
/// kept, a fit that stands ends the tries at once, and a start that
/// does not end is passed over while a fit ended before it, the run
/// reported when none did. The objective of the
/// candidates is flat near the end of a fit, all of them lower it about
/// as much, and it does not tell which start leads to a fit that stands
/// or needs a negative weight and stays far from the data under the
/// constraint. Returns the levels, whether the run ended, and the
/// iterations.
///
/// # Errors
/// Returns the errors of `eigh` and of `step`.
fn complete(
    energies: &[f64],
    range: (f64, f64),
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    scale: f64,
    opts: &BathFitOpts,
) -> Result<(Levels, bool, usize), Error> {
    let mut starts = vec![best(energies, range, normal, anomalous, beta, scale)?];
    starts.extend(LAST_STARTS.iter().map(|&k| candidate(range, k)));
    let mut kept: Option<(Levels, f64, usize)> = None;
    let mut stalled: Option<(Levels, usize)> = None;
    for (index, &eps) in starts.iter().enumerate() {
        if starts[..index].contains(&eps) {
            continue;
        }
        let mut trial = energies.to_vec();
        place(&mut trial, eps, normal, anomalous, beta, scale, opts)?;
        let (levels, stands, ended, iterations) =
            settle(&trial, normal, anomalous, beta, scale, opts)?;
        if !ended {
            // the first run that does not end is the one reported when no
            // start ended
            stalled = stalled.or(Some((levels, iterations)));
            continue;
        }
        let found = deviation(&levels, normal, anomalous, beta);
        if kept.as_ref().is_none_or(|(_, high, _)| found < *high) {
            kept = Some((levels, found, iterations));
        }
        if stands {
            break;
        }
    }
    match kept {
        Some((levels, _, iterations)) => Ok((levels, true, iterations)),
        None => {
            let (levels, iterations) = stalled.expect("a start");
            Ok((levels, false, iterations))
        }
    }
}

/// The Nambu star bath with `poles` positive levels fitted to the normal
/// hybridization `normal` and the anomalous one `anomalous` on the
/// Matsubara axis: the squared Frobenius distance of the two upper
/// blocks of the model to the data on every Matsubara point, relative to
/// the largest entry of the data, is minimized without a weight and
/// without a constraint on the moments; the blocks of the holes of the
/// model follow from the levels. The model is linear in the residues: at
/// every energy the residues are the least squares ones, and only the
/// energies move, by the Levenberg-Marquardt method. The energies start
/// from the positive ones of the `grid` when it holds exactly `poles` of
/// them, a bath fitted before; else the levels are built one at a time,
/// a new one where it lowers the objective most, the others refined
/// with it after every addition, the last one also started at the
/// candidates of `LAST_STARTS`: of the fits reached the one that
/// deviates least from the data is returned, one that stands at once.
/// The least squares residues of a fit
/// that are not positive semidefinite, a fit that needs a negative
/// weight, give way to a run with the energies and the residues moving
/// together under the constraint. The run ends below the tolerance of
/// `opts`, or stalls at a local minimum above it, the bath then
/// returned with its deviation from the data; the residues are made
/// Hermitian positive semidefinite by their square root. Returns the
/// levels ascending, the levels of one energy merged, and the largest
/// deviation from the data.
///
/// # Errors
/// Returns `Error::InvalidInput` for data that cannot be fitted, for a
/// `grid` without a positive energy and for settings that are not
/// positive and finite, `Error::NotConverged` when the step bound of the
/// last run is reached above the tolerance while it still changes and no
/// start of the last level ended, and the errors of `eigh`.
pub(crate) fn fit(
    normal: &[Matrix],
    anomalous: &[Matrix],
    beta: f64,
    poles: usize,
    grid: &[f64],
    opts: &BathFitOpts,
) -> Result<(Vec<(f64, Matrix)>, f64), Error> {
    let Some(first) = normal.first() else {
        return Err(Error::InvalidInput(
            "Nambu star bath: hybridization data on at least one Matsubara point".to_owned(),
        ));
    };
    let orbitals = first.nrows();
    if orbitals == 0
        || first.ncols() != orbitals
        || anomalous.len() != normal.len()
        || normal.iter().chain(anomalous).any(|matrix| {
            matrix.nrows() != orbitals || matrix.ncols() != orbitals || !matrix.is_finite()
        })
    {
        return Err(Error::InvalidInput(format!(
            "Nambu star bath: one {orbitals} x {orbitals} finite normal and anomalous hybridization matrix per Matsubara index"
        )));
    }
    if !beta.is_finite() || beta <= 0.0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: beta must be finite and positive".to_owned(),
        ));
    }
    if poles == 0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: at least one level".to_owned(),
        ));
    }
    if !opts.tolerance.is_finite() || opts.tolerance <= 0.0 || opts.max_steps == 0 {
        return Err(Error::InvalidInput(
            "Nambu star bath: the tolerance must be finite and positive, the step bound not zero"
                .to_owned(),
        ));
    }
    let mut positive: Vec<f64> = grid
        .iter()
        .copied()
        .filter(|eps| eps.is_finite() && *eps > 0.0)
        .collect();
    if positive.is_empty() {
        return Err(Error::InvalidInput(
            "Nambu star bath: the grid has no positive energy".to_owned(),
        ));
    }
    positive.sort_by(f64::total_cmp);
    let scale = normal
        .iter()
        .chain(anomalous)
        .map(largest)
        .fold(0.0f64, f64::max);
    let scale = if scale > 0.0 { scale } else { 1.0 };
    // the start: the positive energies of the grid when it holds exactly
    // `poles` of them, a bath fitted before; else none, the levels are
    // built one at a time over the range of the grid, one energy alone
    // widened to the range below it
    let range = (positive[0], positive[positive.len() - 1]);
    let range = if range.0 < range.1 {
        range
    } else {
        (0.25 * range.0, range.0)
    };
    let mut energies: Vec<f64> = if positive.len() == poles {
        positive.clone()
    } else {
        Vec::new()
    };
    while energies.len() + 1 < poles {
        add(&mut energies, range, normal, anomalous, beta, scale, opts)?;
    }
    let (levels, ended, iterations) = if energies.len() == poles {
        // the grid holds all the levels of the start
        let found = settle(&energies, normal, anomalous, beta, scale, opts)?;
        (found.0, found.2, found.3)
    } else {
        complete(&energies, range, normal, anomalous, beta, scale, opts)?
    };
    let levels = merge(levels);
    let residual = deviation(&levels, normal, anomalous, beta);
    if !ended {
        return Err(Error::NotConverged {
            iterations,
            residual,
        });
    }
    check(&levels, orbitals)?;
    Ok((levels, residual))
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;

    use crate::dmft::bethe_delta;
    use crate::greens::iomega;
    use crate::grid::uniform_grid;

    use super::super::bath_nambu::{SYMMETRY, delta};

    /// `sum t t^dag` over the coupling vectors.
    fn residue(couplings: &[Vec<Complex>]) -> Matrix {
        let size = couplings[0].len();
        let mut out = Matrix::zeros_shape(size, size);
        for t in couplings {
            for i in 0..size {
                for j in 0..size {
                    out.add_to(i, j, t[i] * t[j].conj());
                }
            }
        }
        out
    }

    /// Four coupling vectors with phases, of the spinor
    /// `(c_up, c_down, c_up^dag, c_down^dag)` of one orbital.
    fn vectors() -> Vec<Vec<Complex>> {
        vec![
            vec![
                Complex::new(0.7, -0.2),
                Complex::new(0.1, 0.5),
                Complex::new(-0.3, 0.4),
                Complex::new(0.6, 0.9),
            ],
            vec![
                Complex::new(-0.4, 0.1),
                Complex::new(0.2, -0.6),
                Complex::new(0.5, 0.3),
                Complex::new(0.1, -0.7),
            ],
            vec![
                Complex::new(0.3, 0.8),
                Complex::new(-0.6, -0.2),
                Complex::new(0.2, 0.1),
                Complex::new(-0.8, 0.4),
            ],
            vec![
                Complex::new(0.9, -0.5),
                Complex::new(0.4, 0.7),
                Complex::new(-0.1, -0.3),
                Complex::new(0.3, 0.6),
            ],
        ]
    }

    /// The `rows`, `columns` block of a matrix in the Nambu spinor, `0`
    /// the particles and `1` the holes.
    fn block(matrix: &Matrix, rows: usize, columns: usize) -> Matrix {
        let half = matrix.nrows() / 2;
        let mut out = Matrix::zeros_shape(half, half);
        for i in 0..half {
            for j in 0..half {
                out.set(i, j, matrix.get(rows * half + i, columns * half + j));
            }
        }
        out
    }

    /// The hybridization data of the `levels` on `count` Matsubara
    /// points: the normal and the anomalous blocks, and the largest
    /// entry of the full function.
    fn data(levels: &[(f64, Matrix)], beta: f64, count: usize) -> (Vec<Matrix>, Vec<Matrix>, f64) {
        let full: Vec<Matrix> = (0..count as i64)
            .map(|n| delta(levels, 4, Complex::new(0.0, iomega(beta, n))))
            .collect();
        let normal: Vec<Matrix> = full.iter().map(|m| block(m, 0, 0)).collect();
        let anomalous: Vec<Matrix> = full.iter().map(|m| block(m, 0, 1)).collect();
        let high = full.iter().map(largest).fold(0.0f64, f64::max);
        (normal, anomalous, high)
    }

    #[test]
    fn a_star_bath_is_fitted_back() {
        let t = vectors();
        let exact = vec![
            (0.7, residue(&[t[0].clone(), t[1].clone()])),
            (1.9, residue(&[t[2].clone(), t[3].clone()])),
        ];
        let (beta, count) = (12.0, 48);
        let (normal, anomalous, high) = data(&exact, beta, count);
        let (found, residual) = fit(
            &normal,
            &anomalous,
            beta,
            2,
            &[-3.0, 3.0],
            &BathFitOpts::default(),
        )
        .expect("the fit");
        assert!(residual < 1e-9 * high, "the residual {residual}");
        assert_eq!(found.len(), 2);
        // the upper blocks of the data fix the bath, its blocks of the
        // holes included, away from the data too
        let mut points: Vec<Complex> = (0..count as i64)
            .map(|n| Complex::new(0.0, iomega(beta, n)))
            .collect();
        points.extend(
            [60, 75, 99]
                .map(|n| Complex::new(0.0, iomega(beta, n)))
                .to_vec(),
        );
        points.extend([Complex::new(0.3, 0.2), Complex::new(-1.1, 0.05)]);
        for z in points {
            let (a, b) = (delta(&found, 4, z), delta(&exact, 4, z));
            for i in 0..4 {
                for j in 0..4 {
                    let missed = (a.get(i, j) - b.get(i, j)).abs();
                    assert!(missed < 1e-8 * high, "at {z:?}: {missed}");
                }
            }
        }
    }

    #[test]
    fn a_fit_that_reaches_its_step_bound_is_refused() {
        let t = vectors();
        let exact = vec![
            (0.7, residue(&[t[0].clone()])),
            (1.3, residue(&[t[1].clone()])),
            (2.4, residue(&[t[2].clone()])),
        ];
        let (beta, count) = (12.0, 48);
        let (normal, anomalous, high) = data(&exact, beta, count);
        // three levels in two steps: the bound is reached above the tolerance
        let opts = BathFitOpts {
            tolerance: 1e-14,
            max_steps: 2,
        };
        match fit(&normal, &anomalous, beta, 3, &[-3.0, 3.0], &opts) {
            Err(Error::NotConverged {
                iterations,
                residual,
            }) => {
                assert!(iterations >= 2, "the iterations {iterations}");
                assert!(residual > 0.0);
            }
            other => panic!("the fit is refused, got {other:?}"),
        }
        // one level for three: the fit stalls above the tolerance and is
        // returned with its deviation
        let (found, residual) = fit(
            &normal,
            &anomalous,
            beta,
            1,
            &[-3.0, 3.0],
            &BathFitOpts::default(),
        )
        .expect("the fit");
        assert_eq!(found.len(), 1);
        assert!(residual > 1e-6 * high, "the residual {residual}");
        // what cannot be fitted
        let opts = BathFitOpts::default();
        assert!(fit(&normal, &anomalous, beta, 0, &[-3.0, 3.0], &opts).is_err());
        assert!(fit(&normal, &anomalous, beta, 2, &[-3.0, -1.0], &opts).is_err());
        assert!(fit(&[], &[], beta, 2, &[-3.0, 3.0], &opts).is_err());
        assert!(fit(&normal, &anomalous[..1], beta, 2, &[-3.0, 3.0], &opts).is_err());
        assert!(
            fit(
                &normal,
                &anomalous,
                beta,
                2,
                &[-3.0, 3.0],
                &BathFitOpts {
                    tolerance: 0.0,
                    max_steps: 2
                }
            )
            .is_err()
        );
    }

    /// A start that does not end does not cost the fits that ended
    /// before it: five levels in a step bound of three, three of the four
    /// starts of the last level end and need a negative weight, the
    /// fourth reaches the bound. The fit that ended and deviates least is
    /// returned, where the tries used to be given up at the fourth start
    /// with the deviation of its unfinished fit.
    #[test]
    fn a_start_that_does_not_end_does_not_cost_the_fits_that_ended() {
        let t = vectors();
        let exact = vec![
            (0.7, residue(&[t[0].clone()])),
            (1.3, residue(&[t[1].clone()])),
            (2.4, residue(&[t[2].clone()])),
        ];
        let (beta, count) = (12.0, 48);
        let (normal, anomalous, _) = data(&exact, beta, count);
        let opts = BathFitOpts {
            max_steps: 3,
            ..BathFitOpts::default()
        };
        // the levels before the last one, as the fit builds them
        let scale = normal
            .iter()
            .chain(&anomalous)
            .map(largest)
            .fold(0.0f64, f64::max);
        let scale = if scale > 0.0 { scale } else { 1.0 };
        let range = (0.25 * 3.0, 3.0);
        let mut energies: Vec<f64> = Vec::new();
        while energies.len() + 1 < 5 {
            add(
                &mut energies,
                range,
                &normal,
                &anomalous,
                beta,
                scale,
                &opts,
            )
            .expect("a level added");
        }
        // the four tries of the last level one by one
        let mut starts = vec![
            best(&energies, range, &normal, &anomalous, beta, scale).expect("the best candidate"),
        ];
        starts.extend(LAST_STARTS.iter().map(|&k| candidate(range, k)));
        let mut deviations: Vec<f64> = Vec::new();
        let mut stalled = 0;
        for (index, &eps) in starts.iter().enumerate() {
            if starts[..index].contains(&eps) {
                continue;
            }
            let mut trial = energies.clone();
            place(&mut trial, eps, &normal, &anomalous, beta, scale, &opts).expect("placed");
            let (levels, _, ended, _) =
                settle(&trial, &normal, &anomalous, beta, scale, &opts).expect("settled");
            if ended {
                deviations.push(deviation(&levels, &normal, &anomalous, beta));
            } else {
                stalled += 1;
            }
        }
        assert_eq!((deviations.len(), stalled), (3, 1));
        let least = deviations.iter().copied().fold(f64::INFINITY, f64::min);
        let (levels, residual) =
            fit(&normal, &anomalous, beta, 5, &[-3.0, 3.0], &opts).expect("the fit");
        assert_eq!(levels.len(), 5);
        assert_eq!(residual, least);
    }

    #[test]
    fn a_lattice_hybridization_is_fitted() {
        // the Weiss field of the Bethe lattice on 32 Matsubara points of
        // a spinless mode: four and six levels come close to it, data
        // that no Nambu star bath holds exactly
        let (beta, mu, hopping, count) = (20.0, 0.3, 1.0, 32);
        let normal: Vec<Matrix> = (0..count)
            .map(|n| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_delta(Complex::new(0.0, iomega(beta, n as i64)), mu, hopping),
                );
                matrix
            })
            .collect();
        let anomalous = vec![Matrix::zeros_shape(1, 1); count];
        let grid = uniform_grid(-2.0, 2.0, 17).expect("the grid");
        let high = normal.iter().map(largest).fold(0.0f64, f64::max);
        for (poles, bound) in [(4, 1e-4), (6, 1e-5)] {
            let (levels, residual) = fit(
                &normal,
                &anomalous,
                beta,
                poles,
                &grid,
                &BathFitOpts::default(),
            )
            .expect("the fit");
            check(&levels, 1).expect("a bath");
            assert_eq!(levels.len(), poles);
            assert!(
                residual < bound * high,
                "{poles} levels: the residual {residual}"
            );
            // the residues are those of a normal bath, without an
            // anomalous coupling beyond the noise of a constrained run
            assert!(levels.iter().all(|(_, residue)| {
                residue.get(0, 1).abs() <= SYMMETRY * (1.0 + largest(residue))
                    && residue.get(1, 0).abs() <= SYMMETRY * (1.0 + largest(residue))
            }));
        }
    }

    /// The hybridization of the Bethe lattice on 32 Matsubara points of
    /// a spinless mode with the hopping `hopping`, every entry scaled by
    /// the `factor`: the normal one, the zero anomalous one and the
    /// largest entry of the data.
    fn lattice(beta: f64, mu: f64, hopping: f64, factor: f64) -> (Vec<Matrix>, Vec<Matrix>, f64) {
        let normal: Vec<Matrix> = (0..32)
            .map(|n| {
                let mut matrix = Matrix::zeros_shape(1, 1);
                matrix.set(
                    0,
                    0,
                    bethe_delta(Complex::new(0.0, iomega(beta, n as i64)), mu, hopping)
                        .scale(factor),
                );
                matrix
            })
            .collect();
        let high = normal.iter().map(largest).fold(0.0f64, f64::max);
        (normal, vec![Matrix::zeros_shape(1, 1); 32], high)
    }

    /// The fit of six levels does not depend on the last bits of the
    /// data: the hopping, the data, `beta` or `mu` changed by one ulp
    /// give a bath as good as the one of the unchanged data. The last
    /// level used to start at one candidate, the one of the smallest
    /// least squares objective, flat enough for those bits to pick
    /// another one, and baths thousands of times further from the data
    /// came out of them.
    #[test]
    fn the_fit_does_not_depend_on_the_last_bits_of_the_data() {
        let (beta, mu, hopping) = (20.0, 0.3, 1.0);
        let grid = uniform_grid(-2.0, 2.0, 17).expect("the grid");
        let (normal, anomalous, _) = lattice(beta, mu, hopping, 1.0);
        let (_, plain) =
            fit(&normal, &anomalous, beta, 6, &grid, &BathFitOpts::default()).expect("the fit");
        let changed = [
            ("the hopping", hopping + f64::EPSILON, 1.0, beta, mu),
            ("the data", hopping, 1.0 + f64::EPSILON, beta, mu),
            ("beta", hopping, 1.0, beta + beta * f64::EPSILON, mu),
            ("mu", hopping, 1.0, beta, mu + mu * f64::EPSILON),
        ];
        for (what, hopping, factor, beta, mu) in changed {
            let (normal, anomalous, high) = lattice(beta, mu, hopping, factor);
            let (_, residual) =
                fit(&normal, &anomalous, beta, 6, &grid, &BathFitOpts::default()).expect("the fit");
            assert!(residual < 1e-5 * high, "{what}: the residual {residual}");
            assert!(
                residual < 4.0 * plain,
                "{what}: the residual {residual} against {plain}"
            );
        }
    }
}
