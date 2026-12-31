//
// Project : RustED (风荷)
// File    : src/assembly/compensated.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : running sums with the rounding of their additions carried along
//

use fir::complex::Complex;

/// Independent running sums and rounding corrections for a complex entry.
#[derive(Clone, Copy, Default)]
pub(super) struct CompensatedSum([[f64; 2]; 2]);

impl CompensatedSum {
    pub(super) fn add(&mut self, z: Complex) {
        for (pair, value) in self.0.iter_mut().zip([z.re, z.im]) {
            let sum = pair[0];
            let next = sum + value;
            pair[1] += if sum.abs() >= value.abs() {
                (sum - next) + value
            } else {
                (value - next) + sum
            };
            pair[0] = next;
        }
    }

    pub(super) fn value(self) -> Complex {
        let [[re, re_error], [im, im_error]] = self.0;
        Complex::new(re + re_error, im + im_error)
    }
}

/// The sum of the `values` with the rounding of its additions carried
/// along, real and imaginary parts apart: a small value among large
/// ones is not lost.
pub(super) fn compensated_sum(values: impl Iterator<Item = Complex>) -> Complex {
    let mut sum = CompensatedSum::default();
    for z in values {
        sum.add(z);
    }
    sum.value()
}
