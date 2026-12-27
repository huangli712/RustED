//
// Project : RustED (风荷)
// File    : src/models/holstein.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Holstein cluster: a cluster with a local phonon per site
//

use fir::complex::Complex;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Space, Spin};
use crate::models::Model;
use crate::operators::{Elem, Expr};

/// The Holstein cluster: the `cluster` of the preset builders, its
/// fermionic sites, with one local phonon of the frequency `omega[i]` on
/// every site `i`, truncated to the highest phonon number `n_max` and
/// coupled to the density `n_i` of the site by `g[i] n_i (b_i + b_i^dag)`.
/// The Hamiltonian is the one of the `cluster` plus
/// `sum_i omega[i] b_i^dag b_i + g[i] n_i (b_i + b_i^dag)`, without the
/// zero-point energy. The phonon of the site `i` is the factor
/// `n_fermions + i` after the fermions of the `cluster`, which keep the
/// numbering of their builder.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `cluster` that is not made of
/// fermionic sites, without one coupling and one frequency per site, with
/// a coupling that is not finite, a frequency that is not positive or
/// `n_max` below `1`, and the errors of `Space::new`.
pub fn holstein_cluster(
    cluster: &Model,
    g: &[f64],
    omega: &[f64],
    n_max: usize,
) -> Result<Model, Error> {
    let fermions = cluster.space.n_factors();
    let orbitals = cluster.n_orbitals;
    if orbitals == 0
        || !fermions.is_multiple_of(2 * orbitals)
        || (0..fermions).any(|k| {
            !matches!(
                cluster.space.factor(FactorId::new(k)),
                Factor::Fermion { .. }
            )
        })
    {
        return Err(Error::InvalidInput(
            "holstein_cluster: a cluster of fermionic sites, two spin orbitals per orbital"
                .to_owned(),
        ));
    }
    let sites = fermions / (2 * orbitals);
    if g.len() != sites || omega.len() != sites {
        return Err(Error::InvalidInput(format!(
            "holstein_cluster: one coupling and one frequency per site, got {} and {} for {sites} sites",
            g.len(),
            omega.len()
        )));
    }
    if g.iter().any(|x| !x.is_finite()) {
        return Err(Error::InvalidInput(
            "holstein_cluster: finite couplings".to_owned(),
        ));
    }
    if omega.iter().any(|&w| !w.is_finite() || w <= 0.0) {
        return Err(Error::InvalidInput(
            "holstein_cluster: positive phonon frequencies".to_owned(),
        ));
    }
    if n_max == 0 {
        return Err(Error::InvalidInput(
            "holstein_cluster: the phonon needs at least two levels, n_max at least 1".to_owned(),
        ));
    }
    let mut factors: Vec<Factor> = (0..fermions)
        .map(|k| *cluster.space.factor(FactorId::new(k)))
        .collect();
    for site in 0..sites {
        factors.push(Factor::Boson {
            site,
            orbital: 0,
            n_max,
        });
    }
    let space = Space::new(factors)?;
    let mut expr = cluster.hamiltonian.clone();
    for site in 0..sites {
        let boson = FactorId::new(fermions + site);
        expr = expr + Expr::new(Complex::from(omega[site]), vec![Elem::Number(boson)]);
        for orbital in 0..orbitals {
            for spin in [Spin::Up, Spin::Down] {
                let mode = cluster.mode_of(site, orbital, spin);
                for head in [Elem::Annihilate(boson), Elem::Create(boson)] {
                    expr = expr + Expr::new(Complex::from(g[site]), vec![Elem::Number(mode), head]);
                }
            }
        }
    }
    Ok(Model {
        space,
        hamiltonian: expr,
        n_orbitals: orbitals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use crate::blocks::BlockBasis;
    use crate::hilbert::Sector;
    use crate::models::SpinBoson;

    use crate::dense::eigh;
    use crate::models::{hubbard_cluster, spin_boson_model};
    use crate::testing::{agree, block_spectrum};

    /// The eigenvalues of the dense matrix of the Holstein cluster built
    /// from the phonon matrix elements `b |m> = sqrt(m) |m - 1>` on the
    /// occupation patterns of the `cluster`, the dense Hamiltonian of the
    /// cluster on them being taken as is, with the Zeeman field
    /// `sum_i h_i (n_{i down} - n_{i up})` of `zeeman`.
    fn reference(
        cluster: &Model,
        g: &[f64],
        omega: &[f64],
        zeeman: &[f64],
        n_max: usize,
    ) -> Vec<f64> {
        let sites = g.len();
        let all = Sector::new(&cluster.space, &[]).expect("sector");
        let k = cluster
            .hamiltonian
            .assemble(&cluster.space, &all, &all, 0.0)
            .expect("the cluster");
        let patterns = all.len();
        let side = n_max + 1;
        let phonons = side.pow(sites as u32);
        let dim = patterns * phonons;
        let index = |p: usize, ph: usize| p * phonons + ph;
        // the density `n_i` and the magnetization `n_{i down} - n_{i up}`
        // of every site
        let site_operators: Vec<(DenseMat, DenseMat)> = (0..sites)
            .map(|site| {
                let up = cluster.mode_of(site, 0, Spin::Up);
                let down = cluster.mode_of(site, 0, Spin::Down);
                let number = |mode: FactorId| Expr::new(Complex::ONE, vec![Elem::Number(mode)]);
                let density = (number(up) + number(down))
                    .assemble(&cluster.space, &all, &all, 0.0)
                    .expect("the density");
                let magnetization = (number(down)
                    + Expr::new(Complex::from(-1.0), vec![Elem::Number(up)]))
                .assemble(&cluster.space, &all, &all, 0.0)
                .expect("the magnetization");
                (density, magnetization)
            })
            .collect();
        let mut a = DenseMat::zeros_shape(dim, dim);
        for p in 0..patterns {
            for ph in 0..phonons {
                let column = index(p, ph);
                for q in 0..patterns {
                    a.set(index(q, ph), column, k.get(q, p));
                }
                let mut diagonal = 0.0;
                for (site, (density, magnetization)) in site_operators.iter().enumerate() {
                    let stride = side.pow(site as u32);
                    let m = (ph / stride) % side;
                    diagonal += omega[site] * m as f64 + zeeman[site] * magnetization.get(p, p).re;
                    let coupling = g[site] * density.get(p, p).re;
                    if m < n_max {
                        a.set(
                            index(p, ph + stride),
                            column,
                            Complex::from(coupling * ((m + 1) as f64).sqrt()),
                        );
                    }
                    if m > 0 {
                        a.set(
                            index(p, ph - stride),
                            column,
                            Complex::from(coupling * (m as f64).sqrt()),
                        );
                    }
                }
                a.set(
                    column,
                    column,
                    a.get(column, column) + Complex::from(diagonal),
                );
            }
        }
        eigh(&a).expect("eigh").0
    }

    /// The eigenvalues of the model on the whole space.
    fn spectrum(model: &Model) -> Vec<f64> {
        let sector = Sector::new(&model.space, &[]).expect("sector");
        block_spectrum(
            &model.hamiltonian,
            &model.space,
            &[BlockBasis::Fock(sector)],
        )
    }

    /// The Holstein cluster has the spectrum of the dense matrix built
    /// from the phonon matrix elements, with and without a coupling, and
    /// still once a Zeeman field is added to the Hamiltonian by hand.
    #[test]
    fn holstein_matches_the_dense_reference() {
        let cluster =
            hubbard_cluster(2, &[0.0, 0.3], &[(0, 1, 0.8)], &[1.2, 0.9], 0.4).expect("cluster");
        let omega = [1.1, 0.6];
        for g in [[0.0, 0.0], [0.7, -0.5]] {
            let model = holstein_cluster(&cluster, &g, &omega, 3).expect("model");
            assert_eq!(model.space.n_factors(), 6);
            assert_eq!(model.mode_of(1, 0, Spin::Down), FactorId::new(3));
            let found = spectrum(&model);
            let expected = reference(&cluster, &g, &omega, &[0.0, 0.0], 3);
            assert_eq!(found.len(), expected.len());
            assert!(agree(&found, &expected, 1e-12), "{g:?}: {found:?}");
        }
        // the Zeeman field `sum_i h_i (n_{i down} - n_{i up})`, added to
        // the Hamiltonian term by term
        let (g, zeeman) = ([0.7, -0.5], [0.25, -0.1]);
        let mut model = holstein_cluster(&cluster, &g, &omega, 3).expect("model");
        for (site, &h) in zeeman.iter().enumerate() {
            let term = |spin, sign| {
                let mode = cluster.mode_of(site, 0, spin);
                Expr::new(Complex::from(h * sign), vec![Elem::Number(mode)])
            };
            model.hamiltonian =
                model.hamiltonian.clone() + term(Spin::Down, 1.0) + term(Spin::Up, -1.0);
        }
        let found = spectrum(&model);
        let expected = reference(&cluster, &g, &omega, &zeeman, 3);
        assert_eq!(found.len(), expected.len());
        assert!(agree(&found, &expected, 1e-12), "{found:?}");
    }

    /// A cluster that is not made of fermionic sites, lists that are not
    /// one per site, a coupling that is not finite, a frequency that is
    /// not positive and a phonon of a single level are rejected.
    #[test]
    fn invalid_parameters_are_rejected() {
        let cluster = hubbard_cluster(1, &[0.0], &[], &[1.0], 0.0).expect("cluster");
        let (g, omega) = ([0.7], [1.1]);
        assert!(holstein_cluster(&cluster, &g, &omega, 2).is_ok());
        assert!(matches!(
            holstein_cluster(&cluster, &[], &omega, 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            holstein_cluster(&cluster, &g, &[], 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            holstein_cluster(&cluster, &[f64::NAN], &omega, 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            holstein_cluster(&cluster, &g, &[0.0], 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            holstein_cluster(&cluster, &g, &[-1.0], 2),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            holstein_cluster(&cluster, &g, &omega, 0),
            Err(Error::InvalidInput(_))
        ));
        let spin = spin_boson_model(&SpinBoson {
            spin: 1,
            n_max: 2,
            omega: vec![1.0],
            lambda: vec![0.3],
        })
        .expect("spin-boson model");
        assert!(matches!(
            holstein_cluster(&spin, &g, &omega, 2),
            Err(Error::InvalidInput(_))
        ));
    }
}
