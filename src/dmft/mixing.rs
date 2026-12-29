//
// Project : RustED (风荷)
// File    : src/dmft/mixing.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the mixing of the input of a self-consistency loop: the
//           Broyden method over the history of the last iterations
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;

use crate::dense::{eigh, spectral_solve};

/// The Broyden mixing of the input of a loop in search of a fixed point:
/// the input and the residual of the iteration before, and the changes
/// of the input and of the residual of the last iterations.
#[derive(Default)]
pub(super) struct Mixer {
    /// The input and the residual of the iteration before.
    before: Option<(Vec<DenseMat>, Vec<DenseMat>)>,

    /// The changes of the input and of the residual of the last
    /// iterations, at most the `memory` the loop allows.
    history: Vec<(Vec<DenseMat>, Vec<DenseMat>)>,
}

impl Mixer {
    /// The input of the next iteration from the `input` of the one
    /// ending and its `output`: without a history the linear mixing,
    /// with one the Broyden method (`mixed`), at most the `memory`
    /// changes of the iterations before kept. A residual that grows
    /// tells that the history misleads: it starts again.
    pub(super) fn next(
        &mut self,
        input: Vec<DenseMat>,
        output: &[DenseMat],
        mixing: f64,
        memory: usize,
    ) -> Vec<DenseMat> {
        let residual = difference(output, &input);
        // a residual that grows: the history misleads, it starts again
        if self
            .before
            .as_ref()
            .is_some_and(|(_, r)| dot(&residual, &residual) > dot(r, r))
        {
            self.history.clear();
        }
        if memory > 0
            && let Some((x, r)) = &self.before
        {
            self.history
                .push((difference(&input, x), difference(&residual, r)));
            if self.history.len() > memory {
                self.history.remove(0);
            }
        }
        let next = mixed(&input, output, &residual, mixing, &self.history);
        self.before = Some((input, residual));
        next
    }
}

/// The difference `a - b` of two fields of the Matsubara axis.
fn difference(a: &[DenseMat], b: &[DenseMat]) -> Vec<DenseMat> {
    a.iter().zip(b).map(|(x, y)| x.sub(y)).collect()
}

/// The real inner product of two fields of the Matsubara axis, over
/// every element of every matrix.
fn dot(a: &[DenseMat], b: &[DenseMat]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            (0..x.nrows())
                .flat_map(|i| (0..x.ncols()).map(move |j| (x.get(i, j).conj() * y.get(i, j)).re))
                .sum::<f64>()
        })
        .sum()
}

/// The coefficients of the least-squares problem `min |b - a c|` with the
/// positive semidefinite real symmetric `a`: the pseudo-inverse of `a`
/// with its eigenvalues below `1e-8` times the largest one left out,
/// so that a history of nearly parallel changes stays harmless. `None`
/// without an eigenvalue to keep.
fn least_squares(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut gram = DenseMat::zeros_shape(n, n);
    for (i, row) in a.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            gram.set(i, j, Complex::from(value));
        }
    }
    let (eigenvalues, vectors) = eigh(&gram).ok()?;
    let largest = eigenvalues[n - 1];
    spectral_solve(&eigenvalues, &vectors, b, |lambda| lambda > 1e-8 * largest)
}

/// The input of the next iteration: the `input` of the one ending, the
/// `output` `t^2 G` it gave, the `residual` `output - input` and the
/// `history` of the changes of the input and of the residual of the
/// last iterations. Without a history the linear mixing
/// `(1 - mixing) input + mixing output`; with one the Broyden method,
/// the linear mixing of `input` and of the residual less the
/// combination of the changes that comes closest to the residual, their
/// Gram matrix giving the metric, the linear mixing again when every
/// change lies along the others.
fn mixed(
    input: &[DenseMat],
    output: &[DenseMat],
    residual: &[DenseMat],
    mixing: f64,
    history: &[(Vec<DenseMat>, Vec<DenseMat>)],
) -> Vec<DenseMat> {
    let mut next: Vec<DenseMat> = input
        .iter()
        .zip(output)
        .map(|(x, y)| {
            let mut out = DenseMat::zeros_shape(x.nrows(), x.ncols());
            for i in 0..x.nrows() {
                for j in 0..x.ncols() {
                    out.set(
                        i,
                        j,
                        x.get(i, j).scale(1.0 - mixing) + y.get(i, j).scale(mixing),
                    );
                }
            }
            out
        })
        .collect();
    if history.is_empty() {
        return next;
    }
    // the Gram matrix of the changes of the residual, scaled by the
    // first one, and its product with the residual
    let scale = dot(&history[0].1, &history[0].1).max(1e-300);
    let gram: Vec<Vec<f64>> = history
        .iter()
        .map(|(_, change)| {
            history
                .iter()
                .map(|(_, other)| dot(change, other) / scale)
                .collect()
        })
        .collect();
    let rhs: Vec<f64> = history
        .iter()
        .map(|(_, change)| dot(change, residual) / scale)
        .collect();
    let Some(coefficients) = least_squares(&gram, &rhs) else {
        return next;
    };
    // the Broyden correction, damped by the weight of the linear mixing
    // like the residual itself
    for (k, (change, difference)) in history.iter().enumerate() {
        for (n, next) in next.iter_mut().enumerate() {
            for i in 0..next.nrows() {
                for j in 0..next.ncols() {
                    let correction = change[n].get(i, j) + difference[n].get(i, j).scale(mixing);
                    next.set(
                        i,
                        j,
                        next.get(i, j) - correction.scale(mixing * coefficients[k]),
                    );
                }
            }
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field of one `1 x 1` matrix holding the `value`.
    fn field(value: f64) -> Vec<DenseMat> {
        vec![DenseMat::from_vec(1, 1, vec![Complex::from(value)])]
    }

    /// The value of a field of one `1 x 1` matrix.
    fn value(field: &[DenseMat]) -> f64 {
        field[0].get(0, 0).re
    }

    /// The input of a loop whose output stays `1`: the first step is the
    /// linear mixing `(1 - m) x + m`; the second the Broyden one, the
    /// changes `(0.5, -0.5)` of the first step taken back with the
    /// coefficient `-1`, `0.75 + 0.25 * 0.5`; without a memory the
    /// history stays empty and the mixing linear.
    #[test]
    fn the_first_step_is_linear_and_the_next_one_broyden() {
        let mut mixer = Mixer::default();
        let first = mixer.next(field(0.0), &field(1.0), 0.5, 4);
        assert_eq!(value(&first), 0.5);
        let second = mixer.next(first, &field(1.0), 0.5, 4);
        assert!((value(&second) - 0.875).abs() < 1e-12, "{}", value(&second));

        let mut mixer = Mixer::default();
        mixer.next(field(0.0), &field(1.0), 0.5, 0);
        let second = mixer.next(field(0.5), &field(1.0), 0.5, 0);
        assert_eq!(value(&second), 0.75);
    }

    /// The pseudo-inverse of the Gram matrix of parallel changes keeps
    /// the one direction and leaves the other out; a matrix without an
    /// eigenvalue to keep has no solution, the mixing stays linear.
    #[test]
    fn a_history_of_parallel_changes_stays_harmless() {
        let parallel = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let coefficients = least_squares(&parallel, &[2.0, 2.0]).expect("a direction");
        assert!(
            coefficients.iter().all(|c| (c - 1.0).abs() < 1e-12),
            "{coefficients:?}"
        );
        assert!(least_squares(&[vec![0.0]], &[1.0]).is_none());
    }
}
