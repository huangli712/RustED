//
// Project : RustED (风荷)
// File    : src/krylov/sturm.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Sturm count of a symmetric tridiagonal matrix and its
//           agreement with the Ritz values
//

use fir::math::max_abs_real;

/// Whether the Sturm counts of the tridiagonal matrix `(alphas,
/// betas)` agree with its spectrum `thetas`, ascending: none below the
/// first, `i + 1` below the midpoint of two values separated by more
/// than a margin, all of them below the last.
pub(super) fn sturm_agrees(alphas: &[f64], betas: &[f64], thetas: &[f64]) -> bool {
    let margin = 1e-8 * max_abs_real(thetas).max(1.0);
    sturm_count(alphas, betas, thetas[0] - margin) == 0
        && thetas.windows(2).enumerate().all(|(i, pair)| {
            pair[1] - pair[0] <= margin
                || sturm_count(alphas, betas, 0.5 * (pair[0] + pair[1])) == i + 1
        })
        && sturm_count(alphas, betas, thetas[thetas.len() - 1] + margin) == thetas.len()
}

/// Number of eigenvalues of the tridiagonal matrix `(alphas, betas)`
/// at most `sigma`, by its Sturm sequence: the sign changes of the
/// leading principal minors, counted on the ratios `q_j = (alpha_j -
/// sigma) - beta_(j-1)^2 / q_(j-1)`.
fn sturm_count(alphas: &[f64], betas: &[f64], sigma: f64) -> usize {
    let mut count = 0;
    let mut q_previous = 0.0f64;
    for (j, &alpha) in alphas.iter().enumerate() {
        let mut q = alpha - sigma;
        if j > 0 && betas[j - 1] != 0.0 {
            q -= betas[j - 1] * betas[j - 1] / q_previous;
        }
        if q == 0.0 {
            // `sigma` is an eigenvalue of a leading block: counted below
            q = -f64::MIN_POSITIVE;
        }
        if q < 0.0 {
            count += 1;
        }
        q_previous = q;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::linalg::DenseMat;
    use fir::rng::{Rng as _, Xorshift64};

    use crate::dense::eigh;

    /// The Sturm count is the number of dense eigenvalues below a
    /// shift, also with a repeated eigenvalue and a zero coupling.
    #[test]
    fn sturm_count_agrees_with_the_dense_eigenvalues() {
        let mut rng = Xorshift64::new(23);
        for k in [1usize, 2, 3, 10, 30] {
            let alphas: Vec<f64> = (0..k).map(|_| 4.0 * rng.next_f64() - 2.0).collect();
            let betas: Vec<f64> = (0..k.saturating_sub(1)).map(|_| rng.next_f64()).collect();
            let mut t = DenseMat::zeros(k);
            for (j, &alpha) in alphas.iter().enumerate() {
                t.set(j, j, Complex::from(alpha));
                if j > 0 {
                    t.set(j - 1, j, Complex::from(betas[j - 1]));
                    t.set(j, j - 1, Complex::from(betas[j - 1]));
                }
            }
            let (thetas, _) = eigh(&t).expect("eigh");
            assert!(sturm_agrees(&alphas, &betas, &thetas), "k = {k}");
        }
        // the repeated eigenvalue 1 of two decoupled blocks, counted at the shift itself
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 0.5), 0);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 1.0), 2);
        assert_eq!(sturm_count(&[1.0, 1.0, 2.0], &[0.0, 0.0], 2.5), 3);
        // the eigenvalues -2, 2 and 4 of a 2 x 2 block and a 1 x 1 block
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], -3.0), 0);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 1.5), 1);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 3.0), 2);
        assert_eq!(sturm_count(&[2.0, 1.0, 1.0], &[0.0, 3.0], 5.0), 3);
    }
}
