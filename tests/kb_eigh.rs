//
// Project : RustED (风荷)
// File    : tests/kb_eigh.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the eigensolver against the kadanoffbaym fixtures
//

#[allow(dead_code)]
mod common;

use std::fs;

use common::fixture::Fixture;

use common::fixture::close;

use rusted::Complex;
use rusted::Matrix;
use rusted::eigh;

/// Eigenvalues agree and the projectors onto the degenerate clusters
/// agree, for every fixture under `tests/fixtures/kb`.
#[test]
fn kb_eigh_fixtures() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/kb");
    let Ok(cases) = fs::read_dir(root) else {
        eprintln!("skipping: {root} is missing, run tools/edref");
        return;
    };
    let mut checked = 0;
    for case in cases {
        let fixture = Fixture::load(&case.expect("case").path()).expect("fixture");
        let evals = fixture.real("evals").expect("evals");
        let n = evals.len();
        let matrix = fixture.complex_matrix("matrix").expect("matrix");
        let matrix = Matrix::from_vec(n, n, matrix.into_iter().flatten().collect());
        let reference = fixture.complex_matrix("evecs").expect("evecs");
        let reference = Matrix::from_vec(n, n, reference.into_iter().flatten().collect());
        let (w, v) = eigh(&matrix).expect("eigh");
        for i in 0..n {
            assert!(close(w[i], evals[i], &fixture.meta), "{w:?} vs {evals:?}");
        }

        // A V = V diag(w) and V^dag V = 1
        let mut residual = 0.0f64;
        let mut unitary = 0.0f64;
        for (j, wj) in w.iter().enumerate() {
            for i in 0..n {
                let mut av = Complex::ZERO;
                for k in 0..n {
                    av += matrix.get(i, k) * v.get(k, j);
                }
                residual = residual.max((av - v.get(i, j).scale(*wj)).abs());
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut dot = Complex::ZERO;
                for k in 0..n {
                    dot += v.get(k, i).conj() * v.get(k, j);
                }
                let want = if i == j { Complex::ONE } else { Complex::ZERO };
                unitary = unitary.max((dot - want).abs());
            }
        }
        assert!(residual < 1e-13, "A V = V diag(w): {residual:.3e}");
        assert!(unitary < 1e-13, "V^dag V = 1: {unitary:.3e}");

        // projectors onto the degenerate clusters
        let mut start = 0;
        while start < n {
            let mut stop = start + 1;
            while stop < n && (evals[stop] - evals[start]).abs() < 1e-10 {
                stop += 1;
            }
            if stop - start > 1 {
                let project = |vectors: &Matrix| -> Matrix {
                    let mut p = Matrix::zeros(n);
                    for i in 0..n {
                        for j in 0..n {
                            let mut sum = Complex::ZERO;
                            for k in start..stop {
                                sum += vectors.get(i, k) * vectors.get(j, k).conj();
                            }
                            p.set(i, j, sum);
                        }
                    }
                    p
                };
                let mine = project(&v);
                let theirs = project(&reference);
                for i in 0..n {
                    for j in 0..n {
                        let gap = (mine.get(i, j) - theirs.get(i, j)).abs();
                        assert!(gap < 1e-13, "cluster projector: {gap:.3e}");
                    }
                }
            }
            start = stop;
        }
        checked += 1;
    }
    assert!(checked >= 9, "expected the kb fixtures, found {checked}");
}
