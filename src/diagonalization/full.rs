//
// Project : RustED (风荷)
// File    : src/diagonalization/full.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : diagonalization of a Hamiltonian on a list of blocks
//

use std::borrow::Cow;

use std::mem::{size_of, take};

use fir::complex::Complex;
use fir::linalg::DenseMat;

#[cfg(feature = "parallel")]
use fir::parallel::{available_threads, map_indices, try_map_items};

use crate::assembly::TransitionTable;
use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::diagonalization::types::DiagOpts;
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::budget::EIGH_COPIES;

use crate::blocks::check_blocks;
use crate::budget::{dense, ensure};
use crate::dense::eigh_threaded;

/// The bytes of rows of `V^dag D` one strip holds, the unit the rows of
/// a diagonal are formed by. The tests take small strips, so that the
/// blocks of a few states need several.
const STRIP_BYTES: usize = if cfg!(test) { 1 << 10 } else { 1 << 22 };

/// The diagonals of at least so many complex multiply-adds have their
/// strips shared among the threads. The tests always take that path.
#[cfg(feature = "parallel")]
const PARALLEL_DIAGONAL: usize = if cfg!(test) { 1 } else { 1 << 22 };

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
            BlockBasis::Projected(_) => Cow::Owned(Sector::from_sorted(self.held[block].clone())),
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

/// The position, in the ascending `states`, of the `index`-th state
/// of `of`: `None` outside them.
pub(super) fn through<'a>(
    of: &'a [State],
    states: &'a [State],
) -> impl Fn(usize) -> Option<usize> + 'a {
    move |index| states.binary_search(&of[index]).ok()
}

/// `T_to^dag D T_from` for the dense block `D` between the states
/// `start` and `goal` the block bases `from` and `to` are made of, the
/// transforms of projected blocks reduced to those states: the block
/// itself between two Fock blocks.
///
/// # Errors
/// Returns the errors of `Projection::materialize`.
pub(super) fn projected(
    block: DenseMat,
    from: &BlockBasis,
    start: &[State],
    to: &BlockBasis,
    goal: &[State],
) -> Result<DenseMat, Error> {
    let reduced = |basis: &BlockBasis, states: &[State]| -> Result<Option<DenseMat>, Error> {
        let projection = match basis {
            BlockBasis::Fock(_) => return Ok(None),
            BlockBasis::Projected(projection) => projection,
        };
        let transform = projection.materialize()?;
        let mut out = DenseMat::zeros_shape(states.len(), transform.ncols());
        for (i, &state) in states.iter().enumerate() {
            let row = basis
                .sector()
                .position(state)
                .expect("a state of the sector");
            for k in 0..transform.ncols() {
                out.set(i, k, transform.get(row, k));
            }
        }
        Ok(Some(out))
    };
    let left = match reduced(to, goal)? {
        Some(t) => t.adjoint().matmul(&block),
        None => block,
    };
    match reduced(from, start)? {
        Some(t) => Ok(left.matmul(&t)),
        None => Ok(left),
    }
}

/// Diagonalize `h` at time zero on the `blocks` of `space`.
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
/// Returns `Error::InvalidInput` for a block without a state,
/// `Error::CapacityExceeded` when the dense matrix of a block exceeds the
/// budget of `opts`, and the errors of `Expr::assemble_projected` and
/// `eigh`.
pub fn diagonalize(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    opts: &DiagOpts,
) -> Result<Diagonalized, Error> {
    check_blocks(blocks, "diagonalize")?;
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

/// The product `V^dag D` of the square `V` by the dense block `D` of
/// the transition table, a block of `cols` columns, built from the
/// entries alone: the column `c` of the product takes
/// `conj(V[r, k]) value` for every entry `(r, c, value)`, the rows in
/// ascending order, the sums of the product with `D` in the same order
/// bit for bit. A sparse table costs its entries times the order of
/// `V` instead of the cube of the order.
pub(super) fn left_factor(table: &TransitionTable, v: &DenseMat, cols: usize) -> DenseMat {
    let rows = v.nrows();
    let mut left = DenseMat::zeros_shape(rows, cols);
    for entry in table.entries() {
        for k in 0..rows {
            left.add_to(k, entry.col, v.get(entry.row, k).conj() * entry.value);
        }
    }
    left
}

/// The diagonal of `left_factor(table, target, source) * source`, the
/// values of `DenseMat::matmul` bit for bit, without the product: the
/// rows of `V^dag D` are formed one strip at a time, a strip of rows of
/// `target` serving every entry, and the strips are shared among the
/// threads when the feature `parallel` is on and the work is large.
pub(super) fn diagonal_of_left_factor(
    table: &TransitionTable,
    target: &DenseMat,
    source: &DenseMat,
) -> Vec<Complex> {
    let rows = target.nrows();
    let cols = source.nrows();
    // the diagonal of the product has the shorter of the two orders
    let order = rows.min(cols);
    let entries = table.entries();
    let strip = (STRIP_BYTES / size_of::<Complex>() / cols).clamp(1, order);
    let compute = |index: usize| {
        let first = index * strip;
        let width = strip.min(order - first);
        // the rows of `V^dag D` of the strip, as `left_factor` builds them
        let mut left = vec![Complex::ZERO; width * cols];
        let v = target.as_slice();
        for entry in entries {
            let elements = &v[entry.row * rows + first..][..width];
            for (slot, &element) in left.iter_mut().skip(entry.col).step_by(cols).zip(elements) {
                *slot += element.conj() * entry.value;
            }
        }
        let mut diagonal = vec![Complex::ZERO; width];
        let u = source.as_slice();
        for c in 0..cols {
            let elements = &u[c * cols + first..][..width];
            let column = left.iter().skip(c).step_by(cols);
            for ((sum, &value), &element) in diagonal.iter_mut().zip(column).zip(elements) {
                if value == Complex::ZERO {
                    continue;
                }
                *sum += value * element;
            }
        }
        diagonal
    };
    let strips = order.div_ceil(strip);
    #[cfg(feature = "parallel")]
    if entries.len().saturating_mul(rows) >= PARALLEL_DIAGONAL {
        let mut diagonal = Vec::with_capacity(order);
        for part in map_indices(available_threads(), strips, compute) {
            diagonal.extend_from_slice(&part);
        }
        return diagonal;
    }
    (0..strips).flat_map(compute).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use fir::rng::Xorshift64;

    use super::super::types::DiagOpts;
    use crate::blocks::Projection;
    use crate::dense::MatrixExt;
    use crate::hilbert::{Charge, Factor, FactorId, Spin};
    use crate::operators::{Elem, Term};

    use crate::testing::{hermitian, hubbard, mixed_blocks};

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

    /// The sample operators: single ladder operators, a number, their
    /// products and a sum reaching two blocks.
    fn sample_ops() -> [Expr; 6] {
        let one = |elem: Elem| Expr::new(Complex::ONE, vec![elem]);
        [
            one(Elem::Annihilate(FactorId::new(1))),
            one(Elem::Create(FactorId::new(4))),
            one(Elem::Number(FactorId::new(3))),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Annihilate(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            one(Elem::Annihilate(FactorId::new(0))) + one(Elem::Create(FactorId::new(1))),
        ]
    }

    /// The blocks `blocks` with zero eigenvalues and random eigenvectors
    /// holding exact zeros.
    fn random_eigenbases(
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

    /// What `connect` owes for the operator `op` from the block
    /// `source`: `V_to^dag T_to^dag D T_from V_from` with the dense
    /// block `D` of the operator between the states the blocks are
    /// made of, placed in the shapes of the sectors, and the transforms
    /// of the projected blocks as they are.
    fn dense_links(diag: &Diagonalized, op: &Expr, source: usize) -> Vec<(usize, DenseMat)> {
        let from = &diag.blocks[source];
        let union = diag.union();
        let start = diag.sector(source);
        let all = op
            .assemble(&diag.space, &start, &union, 0.0)
            .expect("assemble");
        diag.blocks
            .iter()
            .enumerate()
            .filter_map(|(j, target)| {
                let sector = target.basis.sector();
                let mut part = DenseMat::zeros_shape(sector.len(), from.basis.sector().len());
                for (q, &col) in start.states().iter().enumerate() {
                    let in_sector = from
                        .basis
                        .sector()
                        .position(col)
                        .expect("a state of the sector");
                    for (row, &state) in sector.states().iter().enumerate() {
                        if let Some(in_union) = union.position(state) {
                            part.set(row, in_sector, all.get(in_union, q));
                        }
                    }
                }
                let mut dense = part;
                if let BlockBasis::Projected(projection) = &target.basis {
                    dense = projection.transform().adjoint().matmul(&dense);
                }
                if let BlockBasis::Projected(projection) = &from.basis {
                    dense = dense.matmul(projection.transform());
                }
                if dense.as_slice().iter().all(|z| *z == Complex::ZERO) {
                    return None;
                }
                Some((j, target.evecs.adjoint().matmul(&dense).matmul(&from.evecs)))
            })
            .collect()
    }

    /// `connect` is `dense_links` from every block, bit for bit.
    fn assert_connect_is_dense(diag: &Diagonalized) {
        let ops = sample_ops();
        for op in &ops {
            for source in 0..diag.blocks.len() {
                let expected = dense_links(diag, op, source);
                let found = diag.connect(op, source, 0.0).expect("connect");
                assert_eq!(found.len(), expected.len(), "the block {source}");
                for ((j, found), (k, expected)) in found.iter().zip(&expected) {
                    assert_eq!(j, k);
                    assert_eq!(
                        found.as_slice(),
                        expected.as_slice(),
                        "the block {source} to {j}"
                    );
                }
            }
        }
    }

    /// What `cross` owes from the block `source` of `a` to the blocks
    /// of `b`: `V_q^dag T_q^dag D T_p V_p` with the dense block `D` of
    /// the operator between the states the blocks are made of, built
    /// once onto the union of the blocks of `b`.
    fn dense_cross(
        a: &Diagonalized,
        b: &Diagonalized,
        op: &Expr,
        source: usize,
    ) -> Vec<(usize, DenseMat)> {
        let from = &a.blocks[source];
        let start = a.sector(source);
        let union = b.union();
        let all = op
            .assemble(&a.space, &start, &union, 0.0)
            .expect("assemble");
        // the rows of the transform of a projected block for the states
        // it is made of
        let rows = |block: &BlockSpectrum, states: &[State]| -> Option<DenseMat> {
            let projection = match &block.basis {
                BlockBasis::Fock(_) => return None,
                BlockBasis::Projected(projection) => projection,
            };
            let transform = projection.transform();
            let mut out = DenseMat::zeros_shape(states.len(), transform.ncols());
            for (i, &state) in states.iter().enumerate() {
                let row = block
                    .basis
                    .sector()
                    .position(state)
                    .expect("a state of the sector");
                for k in 0..transform.ncols() {
                    out.set(i, k, transform.get(row, k));
                }
            }
            Some(out)
        };
        b.blocks
            .iter()
            .enumerate()
            .filter_map(|(j, target)| {
                // the block over the states the two blocks are made of
                let goal = b.held(j);
                let mut part = DenseMat::zeros_shape(goal.len(), start.len());
                for (row, &state) in goal.iter().enumerate() {
                    let in_union = union.position(state).expect("a state of the union");
                    for col in 0..start.len() {
                        part.set(row, col, all.get(in_union, col));
                    }
                }
                let mut dense = part;
                if let Some(t) = rows(target, goal) {
                    dense = t.adjoint().matmul(&dense);
                }
                if let Some(t) = rows(from, start.states()) {
                    dense = dense.matmul(&t);
                }
                if dense.as_slice().iter().all(|z| *z == Complex::ZERO) {
                    return None;
                }
                Some((j, target.evecs.adjoint().matmul(&dense).matmul(&from.evecs)))
            })
            .collect()
    }

    /// `cross` is `dense_cross` from every block, within `1e-13`.
    fn assert_cross_is_dense(a: &Diagonalized, b: &Diagonalized) {
        for op in sample_ops() {
            for source in 0..a.blocks.len() {
                let expected = dense_cross(a, b, &op, source);
                let found = a.cross(b, &op, source, 0.0).expect("cross");
                assert_eq!(found.len(), expected.len(), "the block {source}");
                for ((j, found), (k, expected)) in found.iter().zip(&expected) {
                    assert_eq!(j, k);
                    let worst = found
                        .as_slice()
                        .iter()
                        .zip(expected.as_slice())
                        .map(|(x, y)| (*x - *y).abs())
                        .fold(0.0, f64::max);
                    assert!(worst <= 1e-13, "the block {source} to {j}: {worst}");
                }
            }
        }
    }

    /// `cross` is the dense block of the operator between two spectra,
    /// rotated by the eigenvectors of both: two different random
    /// eigenbases over the particle-number blocks of a Hubbard cluster,
    /// and over Fock blocks with projected ones.
    #[test]
    fn cross_is_the_rotated_dense_block_between_two_spectra() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1206);
        let blocks = fock_blocks(&space, 6);
        let a = random_eigenbases(&space, blocks.clone(), &mut rng);
        let b = random_eigenbases(&space, blocks, &mut rng);
        assert_cross_is_dense(&a, &b);
        let blocks = mixed_blocks(&space, &mut rng);
        let a = random_eigenbases(&space, blocks.clone(), &mut rng);
        let b = random_eigenbases(&space, blocks, &mut rng);
        assert_cross_is_dense(&a, &b);
    }

    /// `cross` refuses two spectra of different spaces, an unknown
    /// block and an operator mapping a state of the block outside the
    /// blocks of the other spectrum.
    #[test]
    fn cross_refuses_what_it_cannot_do() {
        let (space, _) = hubbard(2, 1.0, 4.0, 0.7);
        let (other, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1206);
        let a = random_eigenbases(&space, fock_blocks(&space, 4), &mut rng);
        let b = random_eigenbases(&space, fock_blocks(&space, 4), &mut rng);
        let c = random_eigenbases(&other, fock_blocks(&other, 6), &mut rng);
        let op = &sample_ops()[4];
        let refused = |found: Result<Vec<(usize, DenseMat)>, Error>| {
            matches!(found, Err(Error::InvalidInput(_)))
        };
        assert!(refused(a.cross(&c, op, 0, 0.0)));
        assert!(refused(a.cross(&b, op, 9, 0.0)));
        // the empty and the one-particle blocks alone: `c_0^dag` leaves
        // them from every one-particle state but `|0>`
        let low = random_eigenbases(&space, fock_blocks(&space, 1), &mut rng);
        let create = Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(1))]);
        assert!(refused(a.cross(&low, &create, 1, 0.0)));
    }

    /// `connect` is `V_to^dag T_to^dag D T_from V_from` with the dense
    /// block `D` of the operator between the sectors of the blocks, the
    /// rows outside the target block left out, bit for bit: the
    /// eigenvectors hold exact zeros, the operators single ladder
    /// operators, a number, their products and a sum reaching two
    /// blocks.
    #[test]
    fn connect_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let diag = random_eigenbases(&space, fock_blocks(&space, 6), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// `diagonal_of_rotated` is the diagonal of `rotated`, bit for bit,
    /// `None` where `rotated` gives `None`: single ladder operators, a
    /// number, their products and a sum, from every block to every
    /// block, of equal sizes and of different ones, on Fock blocks and
    /// on projected ones, several strips to a block.
    #[test]
    fn the_diagonal_of_a_rotated_operator_is_the_one_of_the_matrix() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let projected = mixed_blocks(&space, &mut rng);
        for blocks in [fock_blocks(&space, 6), projected] {
            let diag = random_eigenbases(&space, blocks, &mut rng);
            for op in sample_ops() {
                for b in 0..diag.blocks.len() {
                    for c in 0..diag.blocks.len() {
                        let diagonal = diag.diagonal_of_rotated(&op, b, c, 0.0);
                        match (diag.rotated(&op, b, c, 0.0), diagonal) {
                            (Err(expected), Err(found)) => {
                                assert_eq!(
                                    found.to_string(),
                                    expected.to_string(),
                                    "the blocks {b} and {c}"
                                );
                            }
                            (Ok(None), Ok(None)) => {}
                            (Ok(Some(matrix)), Ok(Some(diagonal))) => {
                                // the diagonal of a rectangular matrix
                                // stops at the shorter side
                                let order = matrix.nrows().min(matrix.ncols());
                                assert_eq!(diagonal.len(), order, "the blocks {b} and {c}");
                                for (n, &value) in diagonal.iter().enumerate() {
                                    assert_eq!(
                                        value,
                                        matrix.get(n, n),
                                        "the blocks {b} and {c}, the state {n}"
                                    );
                                }
                            }
                            // between two Fock blocks `rotated` may exceed the
                            // budget where the diagonal does not
                            (Err(Error::CapacityExceeded { .. }), Ok(_)) => {}
                            (rotated, diagonal) => {
                                panic!("the blocks {b} and {c}: {rotated:?} against {diagonal:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// The same with projected blocks among the Fock blocks: a
    /// projected block on either side of the operator needs its
    /// transform, also one with as many columns as its sector has
    /// states.
    #[test]
    fn connect_with_projected_blocks() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// `op_in_eigenbasis` is `V_to^dag D V_from` with the dense block
    /// `D` of the operator, bit for bit, a zero matrix where the
    /// operator has no element and the same error where it maps only a
    /// part of a block: Fock and projected blocks, from every block to
    /// every block.
    #[test]
    fn op_in_eigenbasis_is_the_rotated_dense_block() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        let ops = sample_ops();
        for op in &ops {
            for source in 0..diag.blocks.len() {
                for target in 0..diag.blocks.len() {
                    let (from, to) = (&diag.blocks[source], &diag.blocks[target]);
                    let found = diag.op_in_eigenbasis(op, &from.basis, &to.basis, 0.0);
                    let expected = op
                        .assemble_projected(&diag.space, &from.basis, &to.basis, 0.0)
                        .map(|dense| to.evecs.adjoint().matmul(&dense).matmul(&from.evecs));
                    match (found, expected) {
                        (Ok(found), Ok(expected)) => {
                            assert_eq!(
                                found.as_slice(),
                                expected.as_slice(),
                                "the block {source} to {target}"
                            );
                        }
                        (Err(Error::InvalidInput(_)), Err(Error::InvalidInput(_))) => {}
                        (found, expected) => {
                            panic!("op_in_eigenbasis gave {found:?}, the dense block {expected:?}");
                        }
                    }
                }
            }
        }
        // an unknown block
        let whole = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let first = &diag.blocks[0].basis;
        assert!(matches!(
            diag.op_in_eigenbasis(&ops[0], first, &whole, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// The blocks `connected` lists are those `connect` returns: for
    /// the ladder operators and their products, from every block.
    #[test]
    fn connected_lists_the_blocks_of_connect() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = fock_blocks(&space, 6);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let ops = [
            Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(1))]),
            Expr::new(Complex::ONE, vec![Elem::Create(FactorId::new(4))]),
            Expr::new(
                Complex::ONE,
                vec![
                    Elem::Annihilate(FactorId::new(2)),
                    Elem::Annihilate(FactorId::new(1)),
                ],
            ),
            Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(3))]),
        ];
        for source in 0..blocks.len() {
            let listed = diag.connected(source, &ops, 0.0).expect("connected");
            for (op, targets) in ops.iter().zip(&listed) {
                let found: Vec<usize> = diag
                    .connect(op, source, 0.0)
                    .expect("connect")
                    .iter()
                    .map(|(j, _)| *j)
                    .collect();
                assert_eq!(targets, &found, "the block {source}");
            }
        }
        assert!(matches!(
            diag.connected(blocks.len(), &ops, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// An operator imported from a dense block carries its transition
    /// table, the elements as they were given: the terms rebuild them as
    /// `value / amplitude * amplitude` and lose the smallest ones, the
    /// smallest number ` / 2 * 2` of a boson rounding to zero. `connect`
    /// takes the table precomputed for the pair of sectors of two
    /// blocks.
    #[test]
    fn connect_keeps_a_precomputed_table() {
        let space = Space::new(vec![
            Factor::Boson {
                site: 0,
                orbital: 0,
                n_max: 4,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
        ])
        .expect("Space::new");
        let block =
            |charges: &[Charge]| BlockBasis::Fock(Sector::new(&space, charges).expect("sector"));
        let blocks = vec![block(&[Charge::NFermion(0)]), block(&[Charge::NFermion(1)])];
        let h = Expr::from_terms(Vec::new());
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let smallest = Complex::from(f64::from_bits(1));
        let mut a = DenseMat::zeros(5);
        a.set(3, 4, smallest);
        a.set(4, 3, smallest);
        let op = Expr::from_dense_matrix(&space, blocks[0].sector(), &a).expect("import");
        let found = diag.connect(&op, 0, 0.0).expect("connect");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0);
        assert_eq!(found[0].1.get(3, 4).re.to_bits(), 1);
        assert_eq!(found[0].1.get(4, 3).re.to_bits(), 1);
    }

    /// A projected block holds one state of its sector: the operator is
    /// applied to the states the block is made of, not to the others.
    /// The annihilator of the empty mode maps nothing and connects
    /// nothing, although the other state of the sector would reach the
    /// vacuum, which lies in no block.
    #[test]
    fn a_projected_block_starts_from_its_states() {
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
        let h = Expr::from_terms(Vec::new());
        // the state with the first mode occupied, the first of the
        // singly occupied sector
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let held = DenseMat::from_vec(2, 1, vec![Complex::ONE, Complex::ZERO]);
        let blocks = [BlockBasis::Projected(
            Projection::new(one, held).expect("projection"),
        )];
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let empty = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[1])]);
        assert!(diag.connect(&empty, 0, 0.0).expect("connect").is_empty());
        assert_eq!(
            diag.connected(0, &[empty], 0.0).expect("connected"),
            [Vec::<usize>::new()]
        );
        // the occupied mode reaches the vacuum, outside every block
        let filled = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])]);
        assert!(matches!(
            diag.connect(&filled, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A boson of three levels, the blocks its states `n = 0` and
    /// `(n = 1 + n = 2) / sqrt 2`. The entries of `1.7e308 (b + b^dag)`
    /// between the states `n = 1` and `n = 2` of the sector exceed the
    /// largest number: none starts from the state the source block is
    /// made of, and the link of the two blocks is finite.
    #[test]
    fn the_states_outside_a_block_do_not_reach_it() {
        let space = Space::new(vec![Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 2,
        }])
        .expect("Space::new");
        let all = Sector::new(&space, &[]).expect("sector");
        let root = Complex::from(FRAC_1_SQRT_2);
        let source = Projection::new(
            all.clone(),
            DenseMat::from_vec(3, 1, vec![Complex::ONE, Complex::ZERO, Complex::ZERO]),
        )
        .expect("projection");
        let target = Projection::new(
            all,
            DenseMat::from_vec(3, 1, vec![Complex::ZERO, root, root]),
        )
        .expect("projection");
        let blocks = [BlockBasis::Projected(source), BlockBasis::Projected(target)];
        let h = Expr::from_terms(Vec::new());
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        let huge = Complex::from(1.7e308);
        let op = Expr::new(huge, vec![Elem::Annihilate(FactorId::new(0))])
            + Expr::new(huge, vec![Elem::Create(FactorId::new(0))]);
        let found = diag.connect(&op, 0, 0.0).expect("connect");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 1);
        assert_eq!(found[0].1.get(0, 0), huge.scale(FRAC_1_SQRT_2));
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
        let err = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                budget: 8,
                ..DiagOpts::default()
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
        let one = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalize");
        // the largest sector holds 20 states, the smaller ones do not
        // all fit the budget of its dense matrix together
        let largest = 20 * 20 * 16;
        let rounds = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                budget: largest,
                ..DiagOpts::default()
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
            &DiagOpts {
                budget: largest - 1,
                ..DiagOpts::default()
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
            &DiagOpts {
                parallel: false,
                ..DiagOpts::default()
            },
        )
        .expect("diagonalize");
        let parallel = diagonalize(
            &h,
            &space,
            &blocks,
            &DiagOpts {
                parallel: true,
                ..DiagOpts::default()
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
