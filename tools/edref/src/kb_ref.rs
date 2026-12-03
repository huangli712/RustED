//
// Project : RustED (风荷)
// File    : tools/edref/src/kb_ref.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : eigensolver fixtures from kadanoffbaym::linalg::eigh
//

use std::fs;
use std::path::Path;
use std::path::PathBuf;

use kadanoffbaym::complex::Complex;
use kadanoffbaym::linalg::DenseMat;
use kadanoffbaym::linalg::eigh;
use serde_json::json;

use crate::common::Rng;
use crate::common::complex_rows;
use crate::common::meta;
use crate::common::source_version;
use crate::common::write;

/// The generators write into `dir`; see `generate`.
pub fn generate(dir: &Path) -> Vec<PathBuf> {
    fs::create_dir_all(dir).expect("create the fixture directory");
    let version = source_version("KadanoffBaym");
    let mut written = Vec::new();
    let mut seed = 20261203u64;
    for n in [1usize, 2, 6, 17, 64] {
        for variant in ["random", "degenerate"] {
            if variant == "degenerate" && n == 1 {
                continue;
            }
            let mut rng = Rng(seed);
            let a = match variant {
                "degenerate" => degenerate(n, &mut rng),
                _ => hermitian(n, &mut rng),
            };
            let (evals, evecs) = eigh(&a);
            let name = format!("eigh_{n}_{variant}");
            let mut m = meta(
                "kadanoffbaym",
                &version,
                &format!("random hermitian matrix, n = {n}, {variant}, seed = {seed}"),
                Vec::new(),
            );
            m["conventions"] = json!({
                "eigenvalues": "ascending",
                "eigenvectors": "columns of evecs",
                "layout": "row-major, complex entries as [re, im]"
            });
            let data = json!({
                "matrix": complex_rows(&a),
                "evals": evals,
                "evecs": complex_rows(&evecs)
            });
            written.push(write(dir, &name, &m, &data));
            seed += 7919;
        }
    }
    written
}

/// A random Hermitian matrix with entries in the unit square.
fn hermitian(n: usize, rng: &mut Rng) -> DenseMat {
    let mut a = DenseMat::zeros(n);
    for i in 0..n {
        for j in i..n {
            let z = if i == j {
                Complex::new(rng.next() - 0.5, 0.0)
            } else {
                rng.complex()
            };
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    a
}

/// A random Hermitian matrix whose eigenvalues are multiples of 1/4,
/// so that several of them coincide.
fn degenerate(n: usize, rng: &mut Rng) -> DenseMat {
    let (evals, evecs) = eigh(&hermitian(n, rng));
    let mut d = DenseMat::zeros(n);
    for (i, e) in evals.iter().enumerate() {
        d.set(i, i, Complex::new((4.0 * e).round() / 4.0, 0.0));
    }
    evecs.mat_mul(&d).mat_mul(&evecs.adjoint())
}
