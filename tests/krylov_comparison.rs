//
// Project : RustED (风荷)
// File    : tests/krylov_comparison.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Lanczos eigensolver against the krylov crate
//

//! The scalar trait of `krylov` is sealed over `num_complex`, so the
//! comparison runs on the real symmetric form of the Hubbard blocks.

use std::convert::Infallible;

use krylov::Lanczos;
use krylov::Vector;
use krylov::Which;
use krylov::Workspace;

use krylov::eigsolve;

use rusted::Charge;
use rusted::Complex;
use rusted::Csr;
use rusted::LanczosOpts;
use rusted::Sector;

use rusted::hubbard_chain;
use rusted::lanczos;

/// A vector of the real scalars of `krylov`.
#[derive(Debug)]
struct V(Vec<f64>);

impl Vector for V {
    type Scalar = f64;
    type Error = Infallible;
    type Context = ();

    fn similar(&self, _: &mut ()) -> Result<Self, Self::Error> {
        Ok(V(vec![0.0; self.0.len()]))
    }

    fn copy_from(&mut self, _: &mut (), x: &Self) -> Result<(), Self::Error> {
        self.0.copy_from_slice(&x.0);
        Ok(())
    }

    fn inner(&self, _: &mut (), y: &Self) -> Result<f64, Self::Error> {
        Ok(self.0.iter().zip(&y.0).map(|(a, b)| a * b).sum())
    }

    fn norm(&self, cx: &mut ()) -> Result<f64, Self::Error> {
        Ok(self.inner(cx, self)?.sqrt())
    }

    fn axpby(&mut self, _: &mut (), a: f64, x: &Self, b: f64) -> Result<(), Self::Error> {
        for (s, x) in self.0.iter_mut().zip(&x.0) {
            *s = if b == 0.0 { a * x } else { a * x + b * *s };
        }
        Ok(())
    }
}

/// A small xorshift generator, for a generic start vector.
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

/// The `n_eigen` lowest eigenvalues of the real symmetric form of the
/// sparse matrix, by the thick-restart Lanczos of `krylov`.
fn krylov_lowest(csr: &Csr, dim: usize, n_eigen: usize) -> Vec<f64> {
    let mut op = |_: &mut (), x: &V, y: &mut V| {
        for (row, y_row) in y.0.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in csr.row_ptr()[row]..csr.row_ptr()[row + 1] {
                sum += csr.values()[k].re * x.0[csr.cols()[k]];
            }
            *y_row = sum;
        }
        Ok(())
    };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let x0 = V((0..dim).map(|_| rng.next() - 0.5).collect());
    let alg = Lanczos::new(80.min(dim), 200, 1e-13);
    let mut cx = ();
    let mut ws = Workspace::with_capacity(&mut cx, &x0, alg.get_krylovdim()).expect("workspace");
    let (values, _, info) = eigsolve(
        &mut cx,
        &mut op,
        &x0,
        n_eigen,
        Which::SmallestReal,
        &alg,
        &mut ws,
    )
    .expect("eigsolve");
    assert!(
        info.converged >= n_eigen,
        "{} of {n_eigen} converged",
        info.converged
    );
    assert!(values.len() >= n_eigen);
    values
}

/// The lowest five eigenvalues of Hubbard blocks held in a sparse
/// matrix: `lanczos` agrees with `krylov` within `1e-12`.
#[test]
fn lowest_eigenvalues_agree_with_krylov() {
    for (sites, n) in [(4usize, 2usize), (6, 2), (6, 3)] {
        let model = hubbard_chain(sites, 1.0, 4.0, 0.0).expect("model");
        let sector =
            Sector::new(&model.space, &[Charge::NUp(n), Charge::NDown(n)]).expect("sector");
        let dim = sector.len();
        let csr: Csr = model
            .hamiltonian
            .transitions(&model.space, &sector, &sector, 0.0)
            .expect("table")
            .to_csr(dim, dim)
            .expect("csr");
        csr.check_hermitian().expect("hermitian");
        assert!(csr.values().iter().all(|z| z.im == 0.0));
        let opts = LanczosOpts {
            n_eigen: 5,
            tol: 1e-13,
            ..Default::default()
        };
        let matvec = |x: &[Complex]| csr.matvec(x);
        let mine = lanczos(dim, matvec, &opts).expect("lanczos");
        let theirs = krylov_lowest(&csr, dim, 5);
        for (a, b) in mine.eigenvalues().iter().zip(&theirs) {
            assert!(
                (a - b).abs() < 1e-12,
                "{sites} sites ({n}, {n}): {a} vs {b}"
            );
        }
    }
}
