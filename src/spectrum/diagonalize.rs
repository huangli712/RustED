//
// Project : RustED (风荷)
// File    : src/spectrum/diagonalize.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : diagonalization of a Hamiltonian on a list of blocks
//

use std::mem::size_of;

use crate::basis::{BlockBasis, Sector, Space};
use crate::complex::Complex;
use crate::error::Error;
use crate::linalg::Matrix;
use crate::ops::Expr;

use crate::linalg::eigh;

/// Default budget of one dense block, in bytes.
const BLOCK_BUDGET: usize = 2 << 30;

/// One diagonalized block.
#[derive(Clone, Debug)]
pub struct BlockSpectrum {
    /// The basis of the block.
    pub basis: BlockBasis,

    /// The eigenvalues, ascending.
    pub evals: Vec<f64>,

    /// The eigenvectors in the columns, in the basis of the block.
    pub evecs: Matrix,
}

/// The blocks of a Hamiltonian in their eigenbases.
#[derive(Clone, Debug)]
pub struct Diagonalized {
    /// The space.
    pub space: Space,

    /// The diagonalized blocks.
    pub blocks: Vec<BlockSpectrum>,

    /// The smallest eigenvalue over all blocks, `0.0` without states.
    pub emin: f64,
}

impl Diagonalized {
    /// Index of the block with the basis `basis`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when no block has that basis.
    pub fn index_of(&self, basis: &BlockBasis) -> Result<usize, Error> {
        self.blocks
            .iter()
            .position(|block| block.basis == *basis)
            .ok_or_else(|| Error::InvalidInput("no diagonalized block has this basis".to_owned()))
    }

    /// The operator `op` at time `t` between the eigenstates of the
    /// blocks `from` and `to`:
    /// `V_to^dag T_to^dag O T_from V_from`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::assemble_projected` and
    /// `Error::InvalidInput` for an unknown block.
    pub fn op_in_eigenbasis(
        &self,
        op: &Expr,
        from: &BlockBasis,
        to: &BlockBasis,
        t: f64,
    ) -> Result<Matrix, Error> {
        let left = &self.blocks[self.index_of(to)?];
        let right = &self.blocks[self.index_of(from)?];
        let dense = op.assemble_projected(&self.space, from, to, t)?;
        Ok(left.evecs.adjoint().matmul(&dense).matmul(&right.evecs))
    }

    /// The blocks the operator `op` at time `t` connects the block
    /// `from` to, each with its matrix elements
    /// `V_to^dag T_to^dag O T_from V_from` between the eigenstates.
    /// Blocks joined by a zero matrix are left out.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an
    /// operator that does not act on the space, and the other errors
    /// of `Expr::assemble_projected`.
    pub fn connect(&self, op: &Expr, from: usize, t: f64) -> Result<Vec<(usize, Matrix)>, Error> {
        let source = self.blocks.get(from).ok_or_else(|| {
            Error::InvalidInput(format!("Diagonalized::connect: no block {from}"))
        })?;
        let union = Sector::from_states(
            self.blocks
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        );
        op.transitions(&self.space, source.basis.sector(), &union, t)?;
        let mut out = Vec::new();
        for (j, target) in self.blocks.iter().enumerate() {
            let dense = match op.assemble_projected(&self.space, &source.basis, &target.basis, t) {
                Ok(dense) => dense,
                Err(Error::InvalidInput(_)) => continue,
                Err(other) => return Err(other),
            };
            if dense.raw().iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            let eig = target.evecs.adjoint().matmul(&dense).matmul(&source.evecs);
            out.push((j, eig));
        }
        Ok(out)
    }
}

/// Options of a diagonalization.
#[derive(Clone, Copy, Debug)]
pub struct DiagOpts {
    /// Maximal size of one dense block, in bytes.
    pub budget: usize,
}

impl Default for DiagOpts {
    /// The default budget of 2 GiB per block.
    fn default() -> DiagOpts {
        DiagOpts {
            budget: BLOCK_BUDGET,
        }
    }
}

/// Diagonalize `h` at time zero on the `blocks` of `space`.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when a block exceeds the budget
/// of `opts`, and the errors of `Expr::assemble_projected` and `eigh`.
pub fn diagonalize(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &DiagOpts,
) -> Result<Diagonalized, Error> {
    let mut out = Vec::with_capacity(blocks.len());
    let mut emin = 0.0f64;
    let mut any = false;
    for basis in blocks {
        let size = basis.len();
        let requested = size
            .checked_mul(size)
            .and_then(|n| n.checked_mul(size_of::<Complex>()))
            .unwrap_or(usize::MAX);
        if requested > opts.budget {
            return Err(Error::CapacityExceeded {
                requested,
                limit: opts.budget,
            });
        }
        let dense = h.assemble_projected(space, basis, basis, 0.0)?;
        let (evals, evecs) = eigh(&dense)?;
        if let Some(first) = evals.first() {
            emin = if any { emin.min(*first) } else { *first };
            any = true;
        }
        out.push(BlockSpectrum {
            basis: basis.clone(),
            evals,
            evecs,
        });
    }
    Ok(Diagonalized {
        space: space.clone(),
        blocks: out,
        emin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, Factor, FactorId, Sector, Spin};
    use crate::ops::{Elem, Term};

    /// `coef` times the sum of the number operators of `modes`.
    fn numbers(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(
            modes
                .iter()
                .map(|id| Term::new(Complex::from(coef), vec![Elem::Number(*id)]))
                .collect(),
        )
    }

    /// `coef` times the product of the number operators of `modes`.
    fn product(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            modes.iter().map(|id| Elem::Number(*id)).collect(),
        )])
    }

    /// The Hubbard atom: two spin modes on one site.
    fn atom() -> (Space, Vec<FactorId>) {
        let ids: Vec<FactorId> = (0..2).map(FactorId::new).collect();
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("Space::new");
        (space, ids)
    }

    /// The particle-number sectors of a space as Fock blocks.
    fn fock_blocks(space: &Space, n: usize) -> Vec<BlockBasis> {
        (0..=n)
            .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
            .collect()
    }

    /// The Hubbard atom spectrum `{0, -mu, -mu, U - 2 mu}`.
    #[test]
    fn hubbard_atom_spectrum() {
        let (u, mu) = (1.7, 0.6);
        let (space, ids) = atom();
        let h = numbers(-mu, &ids) + product(u, &ids);
        let blocks = fock_blocks(&space, 2);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let mut spectrum: Vec<f64> = diag
            .blocks
            .iter()
            .flat_map(|b| b.evals.iter().copied())
            .collect();
        spectrum.sort_by(f64::total_cmp);
        for (got, want) in spectrum.iter().zip([-0.6, -0.6, 0.0, 0.5]) {
            assert!((got - want).abs() < 1e-12, "{spectrum:?}");
        }
        assert!((diag.emin + 0.6).abs() < 1e-12);
        let one = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(1)]).expect("sector"));
        let empty = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(0)]).expect("sector"));
        let c = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        let block = diag.op_in_eigenbasis(&c, &one, &empty, 0.0).expect("block");
        assert_eq!((block.nrows(), block.ncols()), (1, 2));
        let links = diag.connect(&c, 1, 0.0).expect("connect");
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].0, 0);
        assert_eq!(links[0].1, block);
    }

    /// The two-electron spectrum of the rotationally invariant Kanamori
    /// interaction is `{U' - J (x3), U - J, U' + J, U + J}`.
    #[test]
    fn kanamori_two_electron_spectrum() {
        let (u, up, j) = (2.0, 1.2, 0.3);
        let ids: Vec<FactorId> = (0..4).map(FactorId::new).collect();
        let space = Space::new(
            ids.iter()
                .map(|id| Factor::Fermion {
                    site: 0,
                    orbital: id.index() / 2,
                    spin: if id.index() % 2 == 0 {
                        Spin::Up
                    } else {
                        Spin::Down
                    },
                })
                .collect(),
        )
        .expect("Space::new");
        let at = |m: usize, s: usize| ids[2 * m + s];
        let mut terms = Vec::new();
        for m in 0..2 {
            terms.push(Term::new(
                Complex::from(u),
                vec![Elem::Number(at(m, 0)), Elem::Number(at(m, 1))],
            ));
        }
        for spin in 0..2 {
            terms.push(Term::new(
                Complex::from(-j),
                vec![Elem::Number(at(0, spin)), Elem::Number(at(1, spin))],
            ));
        }
        for a in 0..2 {
            for b in 0..2 {
                terms.push(Term::new(
                    Complex::from(up),
                    vec![Elem::Number(at(0, a)), Elem::Number(at(1, b))],
                ));
            }
        }
        for (m, mp) in [(0, 1), (1, 0)] {
            terms.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 1)),
                    Elem::Create(at(mp, 0)),
                    Elem::Annihilate(at(m, 0)),
                    Elem::Annihilate(at(mp, 1)),
                ],
            ));
            terms.push(Term::new(
                Complex::from(j),
                vec![
                    Elem::Create(at(m, 0)),
                    Elem::Create(at(m, 1)),
                    Elem::Annihilate(at(mp, 1)),
                    Elem::Annihilate(at(mp, 0)),
                ],
            ));
        }
        let h = Expr::from_terms(terms);
        let blocks = fock_blocks(&space, 4);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let two = &diag.blocks[2].evals;
        for (got, want) in two.iter().zip([0.9, 0.9, 0.9, 1.5, 1.7, 2.3]) {
            assert!((got - want).abs() < 1e-12, "{two:?}");
        }
    }

    /// A block beyond the budget is refused.
    #[test]
    fn budget() {
        let (space, ids) = atom();
        let h = numbers(1.0, &ids);
        let blocks = fock_blocks(&space, 2);
        let err = diagonalize(&h, &space, &blocks, &DiagOpts { budget: 8 }).expect_err("budget");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err:?}");
    }
}
