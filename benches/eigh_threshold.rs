//
// Project : RustED (风荷)
// File    : benches/eigh_threshold.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : timing of the Jacobi and Householder eigensolvers against
//           the matrix order, to set the routing threshold of eigh
//

//! Run it with `cargo bench --bench eigh_threshold`; `EIGH_SIZES`, a
//! comma-separated list of matrix orders, overrides the default sizes.
//! The output is a comma-separated table: the order, the kind of the
//! matrix, the seconds of the two paths and the largest gap between
//! their eigenvalues.

use std::env::var;
use std::time::Instant;

use fir::complex::Complex;
use rusted::dense::Matrix;

use rusted::dense::eigh_householder;
use rusted::dense::eigh_jacobi;

/// A small xorshift generator, so that the bench does not depend on the
/// test-only generator of the crate.
struct Rng(u64);

impl Rng {
    /// The next uniform number in `[0, 1)`.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random Hermitian matrix of order `n`, with zero imaginary parts
/// when `real`.
fn hermitian(n: usize, real: bool, rng: &mut Rng) -> Matrix {
    let mut a = Matrix::zeros(n);
    for i in 0..n {
        a.set(i, i, Complex::from(rng.next() - 0.5));
        for j in i + 1..n {
            let imaginary = if real { 0.0 } else { rng.next() - 0.5 };
            let value = Complex::new(rng.next() - 0.5, imaginary);
            a.set(i, j, value);
            a.set(j, i, value.conj());
        }
    }
    a
}

fn main() {
    let sizes: Vec<usize> = match var("EIGH_SIZES") {
        Ok(list) => list
            .split(',')
            .map(|size| size.trim().parse().expect("EIGH_SIZES: matrix orders"))
            .collect(),
        Err(_) => vec![4, 8, 16, 32, 64, 128, 256, 512],
    };
    println!("n,kind,jacobi_s,householder_s,eigenvalue_gap");
    for n in sizes {
        for real in [true, false] {
            let mut rng = Rng(2026);
            let a = hermitian(n, real, &mut rng);
            // the small orders are repeated to average the timer noise
            let repeats = if n <= 64 {
                200
            } else if n <= 256 {
                5
            } else {
                1
            };
            let start = Instant::now();
            let mut eigenvalues = Vec::new();
            for _ in 0..repeats {
                eigenvalues = eigh_jacobi(&a).expect("eigh_jacobi").0;
            }
            let jacobi = start.elapsed().as_secs_f64() / repeats as f64;
            let start = Instant::now();
            let mut reference = Vec::new();
            for _ in 0..repeats {
                reference = eigh_householder(&a).expect("eigh_householder").0;
            }
            let householder = start.elapsed().as_secs_f64() / repeats as f64;
            let gap = eigenvalues
                .iter()
                .zip(&reference)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            let kind = if real { "real" } else { "complex" };
            println!("{n},{kind},{jacobi:.6},{householder:.6},{gap:.2e}");
        }
    }
}
