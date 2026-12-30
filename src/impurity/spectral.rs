//
// Project : RustED (风荷)
// File    : src/impurity/spectral.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectral matrix of the retarded impurity Green's function
//

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;

/// `A = (G^R† - G^R) / (2 pi i)`. Only diagonal entries reduce to
/// `-Im G^R_aa / pi` for a general complex retarded Green's function.
pub(super) fn spectral(ret: &[DenseMat]) -> Vec<DenseMat> {
    ret.iter()
        .map(|green| {
            let mut out = DenseMat::zeros(green.nrows());
            for a in 0..green.nrows() {
                for b in 0..green.ncols() {
                    let difference = green.get(b, a).conj() - green.get(a, b);
                    out.set(a, b, difference / Complex::new(0.0, 2.0 * PI));
                }
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A purely imaginary off-diagonal spectral weight is lost by taking
    /// the imaginary part of each entry instead of the matrix difference.
    #[test]
    fn the_spectral_matrix_keeps_complex_off_diagonal_weights() {
        let mut green = DenseMat::zeros(2);
        green.set(0, 0, Complex::new(0.0, -1.0));
        green.set(1, 1, Complex::new(0.0, -2.0));
        green.set(0, 1, Complex::ONE);
        green.set(1, 0, -Complex::ONE);
        let weight = &spectral(&[green])[0];
        assert!((weight.get(0, 0) - Complex::from(1.0 / PI)).abs() < 1e-14);
        assert!((weight.get(1, 1) - Complex::from(2.0 / PI)).abs() < 1e-14);
        assert!((weight.get(0, 1) - Complex::new(0.0, 1.0 / PI)).abs() < 1e-14);
        assert_eq!(weight.get(1, 0), weight.get(0, 1).conj());
    }
}
