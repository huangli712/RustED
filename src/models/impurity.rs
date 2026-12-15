//
// Project : RustED (风荷)
// File    : src/models/impurity.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : impurity models: the bath levels and the truncated phonon of
//           the joint space
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::error::Error;
use crate::models::Model;
use crate::ops::{Elem, Expr};

use super::local_hamiltonian::LocalHamiltonian;

/// A bath level coupled to the impurity mode `imp_mode`: the energy
/// `eps n_b` and the hybridization `v (c^dag_imp c_b + h.c.)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BathCoupling {
    /// The impurity mode the level couples to.
    pub imp_mode: usize,

    /// Energy of the level.
    pub eps: f64,

    /// Hybridization strength.
    pub v: f64,
}

/// A coupling of a fermionic operator string to the phonon: the
/// term `lambda F (b + b^dag)`, where `F` is the product of the
/// operators `ops` in their list order.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononCoupling {
    /// The operator string `(mode, cre)` of `F`.
    pub ops: Vec<(usize, bool)>,

    /// Coupling strength.
    pub lambda: f64,
}

/// A truncated phonon of `nph` levels with the energy `omega b^dag b`
/// and the couplings of `couplings`.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononSpec {
    /// Number of retained phonon levels (`nph = 1` removes the mode).
    pub nph: usize,

    /// Phonon frequency.
    pub omega: f64,

    /// The electron-phonon couplings.
    pub couplings: Vec<PhononCoupling>,
}

/// The joint model of the impurity `ham`, the bath levels `bath` and
/// the phonon `phonon`: the impurity modes come first in the order of
/// `LocalHamiltonian`, the bath modes above them and the phonon above
/// the fermions, so the mode `m` is `FactorId::new(m)`. A phonon with
/// `nph == 1` is dropped and the layout is the pure fermionic one.
///
/// # Errors
/// Returns `Error::InvalidInput` when a bath level names an impurity
/// mode that does not exist, the phonon has no level or a phonon
/// coupling names a mode that does not exist.
pub fn impurity_model(
    ham: &LocalHamiltonian,
    bath: &[BathCoupling],
    phonon: Option<&PhononSpec>,
) -> Result<Model, Error> {
    let norb = ham.norb();
    let n_imp = 2 * norb;
    let n_fermion = n_imp + bath.len();
    for b in bath {
        if b.imp_mode >= n_imp {
            return Err(Error::InvalidInput(format!(
                "impurity_model: the bath level couples to the impurity mode {}, \
                 the impurity has {n_imp} modes",
                b.imp_mode
            )));
        }
    }
    if let Some(ph) = phonon {
        if ph.nph == 0 {
            return Err(Error::InvalidInput(
                "impurity_model: the phonon needs at least one level".to_owned(),
            ));
        }
        for cpl in &ph.couplings {
            for &(mode, _) in &cpl.ops {
                if mode >= n_fermion {
                    return Err(Error::InvalidInput(format!(
                        "impurity_model: the phonon coupling names the mode {mode}, \
                         the fermions are modes 0..{n_fermion}"
                    )));
                }
            }
        }
    }

    let mut factors: Vec<Factor> = (0..n_imp)
        .map(|mode| Factor::Fermion {
            site: 0,
            orbital: mode % norb,
            spin: if mode < norb { Spin::Up } else { Spin::Down },
        })
        .collect();
    for (b, level) in bath.iter().enumerate() {
        factors.push(Factor::Fermion {
            site: 1 + b,
            orbital: 0,
            spin: if level.imp_mode < norb {
                Spin::Up
            } else {
                Spin::Down
            },
        });
    }
    let kept = phonon.filter(|ph| ph.nph > 1);
    if let Some(ph) = kept {
        factors.push(Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: ph.nph - 1,
        });
    }
    let space = Space::new(factors)?;

    let mut expr = ham.expression();
    for (b, level) in bath.iter().enumerate() {
        let bath_mode = FactorId::new(n_imp + b);
        let imp_mode = FactorId::new(level.imp_mode);
        expr = expr
            + Expr::new(Complex::from(level.eps), vec![Elem::Number(bath_mode)])
            + Expr::new(
                Complex::from(level.v),
                vec![Elem::Create(imp_mode), Elem::Annihilate(bath_mode)],
            )
            + Expr::new(
                Complex::from(level.v),
                vec![Elem::Create(bath_mode), Elem::Annihilate(imp_mode)],
            );
    }
    if let Some(ph) = kept {
        let boson = FactorId::new(n_fermion);
        expr = expr + Expr::new(Complex::from(ph.omega), vec![Elem::Number(boson)]);
        for cpl in &ph.couplings {
            let fermion: Vec<Elem> = cpl
                .ops
                .iter()
                .map(|&(mode, cre)| {
                    let id = FactorId::new(mode);
                    if cre {
                        Elem::Create(id)
                    } else {
                        Elem::Annihilate(id)
                    }
                })
                .collect();
            for head in [Elem::Annihilate(boson), Elem::Create(boson)] {
                let mut ops = vec![head];
                ops.extend(fermion.iter().copied());
                expr = expr + Expr::new(Complex::from(cpl.lambda), ops);
            }
        }
    }

    Ok(Model {
        space,
        hamiltonian: expr,
        n_orbitals: norb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Sector};
    use crate::dense::Matrix;

    use crate::dense::eigh;

    /// The matrix of the Hamiltonian on the whole space.
    fn full(model: &Model) -> Matrix {
        let all = Sector::new(&model.space, &[]).expect("sector");
        model
            .hamiltonian
            .assemble(&model.space, &all, &all, 0.0)
            .expect("assemble")
    }

    /// The largest distance between two matrices.
    fn distance(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
        let mut worst = 0.0f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a.get(i, j) - b.get(i, j)).abs());
            }
        }
        worst
    }

    /// The single-band form is particle-hole symmetric: the empty and
    /// the doubly occupied states are degenerate with the atom at half
    /// filling.
    #[test]
    fn single_band_is_particle_hole_symmetric() {
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: 2.0,
            eps_up: 0.0,
            eps_do: 0.0,
        };
        let model = impurity_model(&ham, &[], None).expect("model");
        let (mut eigenvalues, _) = eigh(&full(&model)).expect("eigh");
        eigenvalues.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(eigenvalues, vec![-1.0, -1.0, 0.0, 0.0]);
    }

    /// `Model::mode_of` finds the impurity modes by their labels: with
    /// two orbitals the down modes follow the up ones instead of being
    /// interleaved with them as in a cluster.
    #[test]
    fn mode_of_finds_the_modes_of_two_orbitals() {
        let ham = LocalHamiltonian::TwoBand {
            mu: 0.0,
            u: 2.0,
            j: 0.0,
            delta: 0.0,
            bz: 0.0,
        };
        let model = impurity_model(&ham, &[], None).expect("model");
        for orbital in 0..2 {
            for spin in [Spin::Up, Spin::Down] {
                let id = model.mode_of(0, orbital, spin);
                assert_eq!(
                    *model.space.factor(id),
                    Factor::Fermion {
                        site: 0,
                        orbital,
                        spin
                    }
                );
            }
        }
        assert_eq!(model.mode_of(0, 0, Spin::Down).index(), 2);
    }

    /// The labels are matched before any numbering is formed: the
    /// largest site index of a stored mode does not overflow on the way.
    #[test]
    fn mode_of_matches_a_large_label() {
        let space = Space::new(vec![
            Factor::Fermion {
                site: usize::MAX,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: usize::MAX,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        let model = Model {
            space,
            hamiltonian: Expr::from_terms(Vec::new()),
            n_orbitals: 1,
        };
        assert_eq!(model.mode_of(usize::MAX, 0, Spin::Up), FactorId::new(0));
        assert_eq!(model.mode_of(usize::MAX, 0, Spin::Down), FactorId::new(1));
    }

    /// The joint layout puts the bath above the impurity and the
    /// phonon above the fermions; a phonon with a single level leaves
    /// the pure fermionic layout and Hamiltonian.
    #[test]
    fn joint_layout_and_single_level_phonon() {
        let ham = LocalHamiltonian::TwoBandKanamori {
            mu: 0.3,
            u: 2.0,
            j: 0.4,
            delta: 0.8,
            bz: 0.0,
        };
        let bath = [
            BathCoupling {
                imp_mode: 0,
                eps: 0.5,
                v: 0.3,
            },
            BathCoupling {
                imp_mode: 3,
                eps: -0.8,
                v: 0.35,
            },
        ];
        let fermions = impurity_model(&ham, &bath, None).expect("fermions");
        assert_eq!(fermions.space.dim(), 64);
        assert_eq!(fermions.space.bits(), 6);
        assert!(matches!(
            fermions.space.factor(FactorId::new(4)),
            Factor::Fermion { site: 1, .. }
        ));

        let phonon = PhononSpec {
            nph: 4,
            omega: 0.7,
            couplings: vec![PhononCoupling {
                ops: vec![(0, true), (0, false), (2, true), (2, false)],
                lambda: 0.5,
            }],
        };
        let joint = impurity_model(&ham, &bath, Some(&phonon)).expect("joint");
        assert_eq!(joint.space.dim(), 256);
        assert_eq!(joint.space.bits(), 8);
        assert!(matches!(
            joint.space.factor(FactorId::new(6)),
            Factor::Boson { n_max: 3, .. }
        ));

        let mut flat = PhononSpec {
            nph: 1,
            omega: 0.7,
            couplings: phonon.couplings.clone(),
        };
        let same = impurity_model(&ham, &bath, Some(&flat)).expect("flat");
        assert_eq!(same.space, fermions.space);
        assert_eq!(distance(&full(&same), &full(&fermions)), 0.0);

        flat.omega = -0.7;
        flat.couplings[0].lambda = -2.0;
        let other = impurity_model(&ham, &bath, Some(&flat)).expect("flat");
        assert_eq!(distance(&full(&other), &full(&fermions)), 0.0);
    }

    /// The joint Hamiltonian conserves the particle number and the
    /// spin projection (not the phonon number): the eigenvalues of the
    /// `(N, Sz)` blocks are those of the whole space.
    #[test]
    fn joint_hamiltonian_is_block_diagonal() {
        let ham = LocalHamiltonian::TwoBandKanamori {
            mu: 0.3,
            u: 2.0,
            j: 0.4,
            delta: 0.8,
            bz: 0.2,
        };
        let bath = [
            BathCoupling {
                imp_mode: 0,
                eps: 0.5,
                v: 0.3,
            },
            BathCoupling {
                imp_mode: 3,
                eps: 0.9,
                v: 0.3,
            },
        ];
        let phonon = PhononSpec {
            nph: 2,
            omega: 0.7,
            couplings: vec![PhononCoupling {
                ops: vec![(1, true), (1, false), (3, true), (3, false)],
                lambda: 0.5,
            }],
        };
        let model = impurity_model(&ham, &bath, Some(&phonon)).expect("model");
        assert_eq!(model.space.dim(), 128);
        let n_fermion = 6;
        let (mut whole, _) = eigh(&full(&model)).expect("eigh");
        let mut parts = Vec::new();
        for n in 0..=n_fermion {
            for sz2 in -(n as isize)..=(n as isize) {
                let charges = [Charge::NFermion(n), Charge::Sz2(sz2)];
                let Ok(sector) = Sector::new(&model.space, &charges) else {
                    continue;
                };
                if sector.states().is_empty() {
                    continue;
                }
                let dense = model
                    .hamiltonian
                    .assemble(&model.space, &sector, &sector, 0.0)
                    .expect("assemble");
                let (evals, _) = eigh(&dense).expect("eigh");
                parts.extend(evals);
            }
        }
        assert_eq!(parts.len(), whole.len());
        parts.sort_by(|a, b| a.total_cmp(b));
        whole.sort_by(|a, b| a.total_cmp(b));
        let gap = parts
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(gap < 1e-12, "block eigenvalues: {gap:.3e}");
    }

    /// Invalid bath levels and phonons are rejected.
    #[test]
    fn rejects_invalid_inputs() {
        let ham = LocalHamiltonian::SingleBand {
            mu: 0.0,
            u: 2.0,
            eps_up: 0.0,
            eps_do: 0.0,
        };
        let bad = [BathCoupling {
            imp_mode: 2,
            eps: 0.5,
            v: 0.3,
        }];
        assert!(impurity_model(&ham, &bad, None).is_err());

        let empty = PhononSpec {
            nph: 0,
            omega: 0.7,
            couplings: Vec::new(),
        };
        assert!(impurity_model(&ham, &[], Some(&empty)).is_err());

        let stray = PhononSpec {
            nph: 4,
            omega: 0.7,
            couplings: vec![PhononCoupling {
                ops: vec![(2, true), (2, false)],
                lambda: 0.5,
            }],
        };
        assert!(impurity_model(&ham, &[], Some(&stray)).is_err());
    }
}
