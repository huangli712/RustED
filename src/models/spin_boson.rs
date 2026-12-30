//
// Project : RustED (风荷)
// File    : src/models/spin_boson.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spin-boson model of a localized spin coupled to bosonic modes
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space};
use crate::models::Model;
use crate::operators::{Elem, Expr, Term};

/// The parameters of a spin-boson model: a localized spin `S` with the
/// coupling `lambda_k` of every bosonic mode to `S^z`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinBoson {
    /// Twice the spin `S` of the localized spin.
    pub s2: usize,

    /// The maximal retained occupation number of every bosonic mode.
    pub n_max: usize,

    /// The frequency `omega_k` of every bosonic mode.
    pub omega: Vec<f64>,

    /// The coupling `lambda_k` of every bosonic mode to `S^z`.
    pub lambda: Vec<f64>,
}

/// The spin-boson model of the `parameters`,
/// `sum_k omega_k b^dag_k b_k + sum_k lambda_k S^z (b_k + b^dag_k)`: the
/// bosonic mode `k` is the factor `k`, the localized spin the factor
/// `omega.len()`.
///
/// # Errors
/// Returns `Error::InvalidInput` without a bosonic mode or without one
/// coupling per frequency, and the errors of `Space::new`.
pub fn spin_boson_model(parameters: &SpinBoson) -> Result<Model, Error> {
    let modes = parameters.omega.len();
    if modes == 0 || modes != parameters.lambda.len() {
        return Err(Error::InvalidInput(
            "spin_boson_model: one frequency and one coupling per bosonic mode, at least one mode"
                .to_owned(),
        ));
    }
    let mut factors: Vec<Factor> = (0..modes)
        .map(|k| Factor::Boson {
            site: k,
            orbital: 0,
            n_max: parameters.n_max,
        })
        .collect();
    factors.push(Factor::Spin {
        site: 0,
        s2: parameters.s2,
    });
    let space = Space::new(factors)?;
    let localized = FactorId::new(modes);
    let mut terms = Vec::new();
    for k in 0..modes {
        let mode = FactorId::new(k);
        let coupling = Complex::from(parameters.lambda[k]);
        terms.push(Term::new(
            Complex::from(parameters.omega[k]),
            vec![Elem::Number(mode)],
        ));
        terms.push(Term::new(
            coupling,
            vec![Elem::Sz(localized), Elem::Annihilate(mode)],
        ));
        terms.push(Term::new(
            coupling,
            vec![Elem::Sz(localized), Elem::Create(mode)],
        ));
    }
    Ok(Model {
        space,
        hamiltonian: Expr::from_terms(terms),
        n_orbitals: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use crate::blocks::BlockBasis;
    use crate::hilbert::Sector;

    use crate::dense::eigh;
    use crate::testing::{agree, block_spectrum};

    /// The eigenvalues of the dense matrix of the spin-boson model built
    /// from the boson matrix elements `b |n> = sqrt(n) |n - 1>`, a block
    /// of the occupations of every value of `S^z`.
    fn reference(spin: usize, n_max: usize, omega: &[f64], lambda: &[f64]) -> Vec<f64> {
        let modes = omega.len();
        let side = n_max + 1;
        let dim = side.pow(modes as u32);
        let index = |occupations: &[usize]| -> usize {
            occupations
                .iter()
                .rev()
                .fold(0, |index, &n| index * side + n)
        };
        let mut values = Vec::new();
        for v in 0..=spin {
            let m = v as f64 - spin as f64 / 2.0;
            let mut a = DenseMat::zeros_shape(dim, dim);
            for column in 0..dim {
                let mut rest = column;
                let mut occupations = Vec::with_capacity(modes);
                for _ in 0..modes {
                    occupations.push(rest % side);
                    rest /= side;
                }
                let diagonal: f64 = omega
                    .iter()
                    .zip(&occupations)
                    .map(|(&w, &n)| w * n as f64)
                    .sum();
                a.set(column, column, Complex::from(diagonal));
                for k in 0..modes {
                    let coupling = Complex::from(lambda[k] * m);
                    if occupations[k] < n_max {
                        let mut target = occupations.clone();
                        target[k] += 1;
                        let entry = coupling.scale(((occupations[k] + 1) as f64).sqrt());
                        a.set(index(&target), column, entry);
                    }
                    if occupations[k] > 0 {
                        let mut target = occupations.clone();
                        target[k] -= 1;
                        let entry = coupling.scale((occupations[k] as f64).sqrt());
                        a.set(index(&target), column, entry);
                    }
                }
            }
            values.extend(eigh(&a).expect("eigh").0);
        }
        values.sort_by(f64::total_cmp);
        values
    }

    /// The spin-boson model has the spectrum of the dense matrix built
    /// from the boson matrix elements, for spins 1/2 and 1 and for one
    /// and two bosonic modes.
    #[test]
    fn spin_boson_matches_the_dense_reference() {
        for (spin, n_max) in [(1usize, 4usize), (2, 3), (1, 2)] {
            for (omega, lambda) in [(vec![1.1], vec![0.7]), (vec![1.1, 0.6], vec![0.7, -0.4])] {
                let model = spin_boson_model(&SpinBoson {
                    s2: spin,
                    n_max,
                    omega: omega.clone(),
                    lambda: lambda.clone(),
                })
                .expect("model");
                let sector = Sector::new(&model.space, &[]).expect("sector");
                let found = block_spectrum(
                    &model.hamiltonian,
                    &model.space,
                    &[BlockBasis::Fock(sector)],
                );
                let expected = reference(spin, n_max, &omega, &lambda);
                assert_eq!(found.len(), expected.len());
                assert!(agree(&found, &expected, 1e-12), "{spin} {n_max}: {found:?}");
            }
        }
    }

    /// Bosonic modes without one coupling per frequency and a truncation
    /// to a single level are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let boson = SpinBoson {
            s2: 1,
            n_max: 2,
            omega: vec![1.0],
            lambda: vec![0.3],
        };
        let mut model = boson.clone();
        model.lambda = Vec::new();
        assert!(matches!(
            spin_boson_model(&model),
            Err(Error::InvalidInput(_))
        ));
        for changes in 0..2 {
            let mut model = boson.clone();
            match changes {
                0 => {
                    model.omega = Vec::new();
                    model.lambda = Vec::new();
                }
                _ => model.n_max = 0,
            }
            assert!(matches!(
                spin_boson_model(&model),
                Err(Error::InvalidInput(_))
            ));
        }
    }
}
