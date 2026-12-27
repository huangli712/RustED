//
// Project : RustED (风荷)
// File    : src/diagonalization/full.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : diagonalization of a Hamiltonian on a list of blocks
//

use std::borrow::Cow;

use std::mem::take;

use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, try_map_items};

use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::budget::{DENSE_BUDGET, EIGH_COPIES};

use crate::budget::{dense, ensure};
use crate::dense::eigh_threaded;

/// Options of a diagonalization.
#[derive(Clone, Copy, Debug)]
pub struct DiagonalizationOpts {
    /// Maximal size of the dense matrix of one block, and of the
    /// working memory of one round of blocks (five dense matrices per
    /// block), in bytes.
    pub budget: usize,

    /// Whether the dense blocks are diagonalized in parallel, and the
    /// rows of every eigendecomposition shared among the threads. The
    /// feature `parallel` is needed for it: without the feature the
    /// blocks are diagonalized one after the other, on one thread each,
    /// whatever the flag says.
    pub parallel: bool,
}

impl Default for DiagonalizationOpts {
    /// The default budget of 2 GiB, the dense blocks
    /// diagonalized in parallel with the feature `parallel`.
    fn default() -> DiagonalizationOpts {
        DiagonalizationOpts {
            budget: DENSE_BUDGET,
            parallel: cfg!(feature = "parallel"),
        }
    }
}

/// One diagonalized block: as many eigenvalues as its block has
/// states, finite and ascending, and a square matrix of eigenvectors of
/// that order.
#[derive(Clone, Debug)]
pub struct BlockSpectrum {
    /// The basis of the block.
    pub basis: BlockBasis,

    /// The eigenvalues, ascending.
    pub evals: Vec<f64>,

    /// The eigenvectors in the columns, in the basis of the block.
    pub evecs: DenseMat,
}

/// The blocks of a Hamiltonian in their eigenbases, `emin` their
/// lowest eigenvalue.
#[derive(Clone, Debug)]
pub struct Diagonalized {
    /// The space.
    pub space: Space,

    /// The diagonalized blocks.
    pub(super) blocks: Vec<BlockSpectrum>,

    /// The smallest eigenvalue over all blocks, `0.0` without states.
    pub emin: f64,

    /// The states the basis of every block is made of, ascending, taken
    /// once at the construction.
    held: Vec<Vec<State>>,
}

impl Diagonalized {
    /// The diagonalized blocks.
    pub fn blocks(&self) -> &[BlockSpectrum] {
        &self.blocks
    }

    /// The spectrum of the `blocks` of the `space`: `emin` their lowest
    /// eigenvalue, `0.0` without states, and `held` the states of their
    /// bases, taken once.
    pub(crate) fn from_blocks(space: Space, blocks: Vec<BlockSpectrum>) -> Diagonalized {
        let mut emin = 0.0f64;
        let mut any = false;
        for block in &blocks {
            if let Some(first) = block.evals.first() {
                emin = if any { emin.min(*first) } else { *first };
                any = true;
            }
        }
        let held = held_of(&blocks);
        Diagonalized {
            space,
            blocks,
            emin,
            held,
        }
    }

    /// The states the basis of the block is made of, ascending.
    pub(super) fn held(&self, block: usize) -> &[State] {
        &self.held[block]
    }

    /// The sector of the states the basis of the block is made of: its
    /// own for a Fock block, the sector of the states its transform
    /// holds for a projected block.
    pub(super) fn sector(&self, block: usize) -> Cow<'_, Sector> {
        match &self.blocks[block].basis {
            BlockBasis::Fock(sector) => Cow::Borrowed(sector),
            BlockBasis::Projected(_) => {
                Cow::Owned(Sector::from_sorted(&self.space, self.held[block].clone()))
            }
        }
    }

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
}

/// The states the basis of every block is made of, ascending: those of
/// its sector for a Fock block, those its transform holds for a
/// projected block, read from the data of a structured one without its
/// dense form.
fn held_of(blocks: &[BlockSpectrum]) -> Vec<Vec<State>> {
    blocks
        .iter()
        .map(|block| match &block.basis {
            BlockBasis::Fock(_) => block.basis.sector().states().to_vec(),
            BlockBasis::Projected(projection) => projection.held_states(),
        })
        .collect()
}

/// Diagonalize `h` at time zero on independent `blocks` of `space`.
/// A restricted space is allowed. This computes each compression; use
/// `check_block_invariance` when claiming a symmetry of the full model.
///
/// The blocks are taken in rounds of consecutive blocks whose
/// eigendecompositions take at most `opts.budget` bytes together, five
/// dense matrices per block; a block needing more is alone in its
/// round. The dense matrices of a round are assembled one after the
/// other, so that the errors come in the order of the blocks; their
/// diagonalizations are independent and run in parallel when `opts`
/// asks for it and the feature `parallel` is on, the order of the
/// blocks being kept.
///
/// # Errors
/// Returns `Error::InvalidInput` for empty or overlapping blocks,
/// `Error::CapacityExceeded` when the dense matrix of a block exceeds the
/// budget of `opts`, and the errors of `Expr::assemble_projected` and
/// `eigh`.
pub fn diagonalize(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &DiagonalizationOpts,
) -> Result<Diagonalized, Error> {
    BlockDecomposition::check(space, blocks, "diagonalize")?;
    let mut out = Vec::with_capacity(blocks.len());
    // the dense matrices of the round being assembled, and the bytes
    // their eigendecompositions work on
    let mut round: Vec<(BlockBasis, DenseMat)> = Vec::new();
    let mut bytes = 0usize;
    for basis in blocks {
        ensure(dense(basis.len(), basis.len(), 1), opts.budget)?;
        let working = dense(basis.len(), basis.len(), EIGH_COPIES);
        if !round.is_empty() && bytes.saturating_add(working) > opts.budget {
            out.extend(spectrums(take(&mut round), opts.parallel)?);
            bytes = 0;
        }
        let block = h.assemble_projected(space, basis, basis, 0.0)?;
        round.push((basis.clone(), block));
        bytes += working;
    }
    out.extend(spectrums(round, opts.parallel)?);
    Ok(Diagonalized::from_blocks(space.clone(), out))
}

/// The eigenbases of the dense `blocks`, in their order: every block
/// on its own thread when asked for, one after the other otherwise.
#[cfg(feature = "parallel")]
fn spectrums(
    blocks: Vec<(BlockBasis, DenseMat)>,
    parallel: bool,
) -> Result<Vec<BlockSpectrum>, Error> {
    if parallel {
        spectrums_parallel(blocks)
    } else {
        spectrums_serial(blocks)
    }
}

/// The eigenbases of the dense `blocks`, one after the other: without
/// the feature `parallel` the flag has no effect.
#[cfg(not(feature = "parallel"))]
fn spectrums(
    blocks: Vec<(BlockBasis, DenseMat)>,
    _parallel: bool,
) -> Result<Vec<BlockSpectrum>, Error> {
    spectrums_serial(blocks)
}

/// The eigenbases of the dense `blocks`, one after the other, the rows
/// of every eigendecomposition on one thread too.
fn spectrums_serial(blocks: Vec<(BlockBasis, DenseMat)>) -> Result<Vec<BlockSpectrum>, Error> {
    blocks
        .into_iter()
        .map(|(basis, matrix)| spectrum(basis, &matrix, false))
        .collect()
}

/// The eigenbases of the dense `blocks`, every block on a thread of its
/// own, the order kept, the rows of every eigendecomposition shared
/// among threads too.
#[cfg(feature = "parallel")]
fn spectrums_parallel(blocks: Vec<(BlockBasis, DenseMat)>) -> Result<Vec<BlockSpectrum>, Error> {
    try_map_items(available_threads(), blocks, |_, (basis, matrix)| {
        spectrum(basis, &matrix, true)
    })
}

/// The eigenbasis of one dense block, the rows of its eigendecomposition
/// shared among the threads when `threads` is on.
fn spectrum(basis: BlockBasis, matrix: &DenseMat, threads: bool) -> Result<BlockSpectrum, Error> {
    let (evals, evecs) = eigh_threaded(matrix, threads)?;
    Ok(BlockSpectrum {
        basis,
        evals,
        evecs,
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use fir::complex::Complex;
    use fir::rng::Xorshift64;

    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::operators::{Elem, Term};

    use crate::testing::{hermitian, hubbard};

    /// `coef` times the sum of the number operators of `modes`.
    pub(in crate::diagonalization) fn numbers(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(
            modes
                .iter()
                .map(|id| Term::new(Complex::from(coef), vec![Elem::Number(*id)]))
                .collect(),
        )
    }

    /// The Hubbard atom: two spin modes on one site.
    pub(in crate::diagonalization) fn atom() -> (Space, Vec<FactorId>) {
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
    pub(in crate::diagonalization) fn fock_blocks(space: &Space, n: usize) -> Vec<BlockBasis> {
        (0..=n)
            .map(|k| BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(k)]).expect("sector")))
            .collect()
    }

    /// The blocks `blocks` with zero eigenvalues and random eigenvectors
    /// holding exact zeros.
    pub(in crate::diagonalization) fn random_eigenbases(
        space: &Space,
        blocks: Vec<BlockBasis>,
        rng: &mut Xorshift64,
    ) -> Diagonalized {
        let blocks: Vec<BlockSpectrum> = blocks
            .into_iter()
            .map(|basis| {
                let states = basis.len();
                let mut evecs = hermitian(states, false, rng);
                for k in 0..states {
                    evecs.set(k, k, Complex::ZERO);
                }
                BlockSpectrum {
                    basis,
                    evals: vec![0.0; states],
                    evecs,
                }
            })
            .collect();
        let held = held_of(&blocks);
        Diagonalized {
            space: space.clone(),
            blocks,
            emin: 0.0,
            held,
        }
    }

    #[test]
    fn a_restricted_spectrum_must_not_double_count_a_block() {
        let (space, ids) = atom();
        let h = numbers(1.0, &ids);
        let one = BlockBasis::Fock(Sector::new(&space, &[Charge::NFermion(1)]).expect("sector"));
        let opts = DiagonalizationOpts::default();
        let single =
            diagonalize(&h, &space, std::slice::from_ref(&one), &opts).expect("restricted");
        assert_eq!(single.blocks()[0].evals, [1.0, 1.0]);
        let duplicate = [one.clone(), one];
        assert!(matches!(
            diagonalize(&h, &space, &duplicate, &opts),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            crate::diagonalization::diagonalize_thermal(
                &h,
                &space,
                &duplicate,
                1.0,
                0.0,
                4,
                &Default::default()
            ),
            Err(Error::InvalidInput(_))
        ));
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
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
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
        let err = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagonalizationOpts {
                budget: 8,
                ..DiagonalizationOpts::default()
            },
        )
        .expect_err("budget");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err:?}");
    }

    /// The rounds of the budget give the spectrum of one round, bit by
    /// bit, and a block over the budget is refused before anything is
    /// assembled.
    #[test]
    fn the_rounds_of_the_budget_keep_the_spectrum() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let one =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        // the largest sector holds 20 states, the smaller ones do not
        // all fit the budget of its dense matrix together
        let largest = 20 * 20 * 16;
        let rounds = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagonalizationOpts {
                budget: largest,
                ..DiagonalizationOpts::default()
            },
        )
        .expect("diagonalize in rounds");
        assert_eq!(one.blocks.len(), rounds.blocks.len());
        for (one, other) in one.blocks.iter().zip(&rounds.blocks) {
            assert_eq!(one.basis, other.basis);
            assert_eq!(one.evals, other.evals);
            assert_eq!(one.evecs, other.evecs);
        }
        assert_eq!(one.emin, rounds.emin);
        let error = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagonalizationOpts {
                budget: largest - 1,
                ..DiagonalizationOpts::default()
            },
        )
        .expect_err("over the budget");
        assert!(matches!(
            error,
            Error::CapacityExceeded { requested, limit }
                if requested == largest && limit == largest - 1
        ));
    }

    /// With the feature `parallel`, the blocks diagonalized at the same
    /// time are those diagonalized one after the other, bit by bit.
    #[cfg(feature = "parallel")]
    #[test]
    fn the_parallel_diagonalization_is_the_serial_one() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let serial = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagonalizationOpts {
                parallel: false,
                ..DiagonalizationOpts::default()
            },
        )
        .expect("diagonalize");
        let parallel = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagonalizationOpts {
                parallel: true,
                ..DiagonalizationOpts::default()
            },
        )
        .expect("diagonalize");
        assert_eq!(serial.emin, parallel.emin);
        assert_eq!(serial.blocks.len(), parallel.blocks.len());
        for (one, other) in serial.blocks.iter().zip(&parallel.blocks) {
            assert_eq!(one.basis, other.basis);
            assert_eq!(one.evals, other.evals);
            assert_eq!(one.evecs, other.evecs);
        }
    }
}
