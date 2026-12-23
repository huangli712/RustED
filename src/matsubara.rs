//
// Project : RustED (风荷)
// File    : src/matsubara.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the fermionic Matsubara frequencies
//

use std::f64::consts::PI;

/// The fermionic Matsubara frequency `omega_n = (2 n + 1) pi / beta`.
pub fn iomega(beta: f64, n: i64) -> f64 {
    (2.0 * n as f64 + 1.0) * PI / beta
}
