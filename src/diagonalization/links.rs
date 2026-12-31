//
// Project : RustED (风荷)
// File    : src/diagonalization/links.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the blocks an operator connects between the eigenbases of a
//           diagonalization, and the matrix elements between them
//

use std::collections::BTreeSet;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::assembly::OperatorImage;
use crate::blocks::{BlockBasis, BlockEntries, BlockLayout, ProjectionRepr};
use crate::dense::MatrixExt;
use crate::diagonalization::full::{BlockSpectrum, Diagonalized};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::{Expr, TransitionTable};

use crate::assembly::MAX_IMAGE_RESIDUAL;
use crate::budget::DENSE_BUDGET;

use crate::budget::{dense_bytes, ensure};
use crate::diagonalization::rotation::{left_factor, position_in, reduced};

impl Diagonalized {
    /// The blocks the operator `op` at time `t` connects the block
    /// `from` to, each with its matrix elements
    /// `V_to^dag T_to^dag O T_from V_from` between the eigenstates. The
    /// operator acts on the states the block `from` is made of, a
    /// projected block holds fewer than its sector. An operator mapping
    /// a part of them outside a block keeps the part landing inside it,
    /// `Self::op_in_eigenbasis` asks for the whole block instead. Blocks
    /// joined by a zero matrix are left out. Between two Fock blocks the
    /// matrices are built from the transition table alone, without the
    /// dense blocks: the same values as the products with them, bit for
    /// bit.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block or an operator
    /// that does not act on the space or maps a state of `from` outside
    /// the blocks, `Error::CapacityExceeded` when a dense block or the
    /// dense form of a projection exceeds the budget of 2 GiB, and the
    /// other errors of `Expr::transitions`.
    pub fn connect(&self, op: &Expr, from: usize, t: f64) -> Result<Vec<(usize, DenseMat)>, Error> {
        self.linked(self, op, from, t, "Diagonalized::connect", false)
    }

    /// Require a resolution of the identity on the entire operator image
    /// for an intermediate-state sum. Direct matrix elements in a
    /// truncated model can keep partial overlaps via `connect` instead.
    pub(crate) fn connect_complete(
        &self,
        op: &Expr,
        from: usize,
        t: f64,
    ) -> Result<Vec<(usize, DenseMat)>, Error> {
        self.linked(self, op, from, t, "Diagonalized::connect", true)
    }

    /// The blocks of the spectrum `other` the operator `d` at time `t`
    /// connects the block `from` of this spectrum to, each with its
    /// matrix elements `V_q^dag T_q^dag D T_p V_p` between the
    /// eigenstates: the columns are the eigenstates of the block `from`
    /// of this spectrum, the rows those of the block `q` of `other`.
    /// The transition table is built onto the union of the blocks of
    /// `other` and restricted to each block, as `Self::connect` does;
    /// blocks joined by a zero matrix are left out.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the two spectra do not come
    /// from the same space, for an unknown block, or for an operator
    /// that does not act on the space or maps a state of the block
    /// `from` outside the blocks of `other`, and the other errors of
    /// `Self::connect`.
    pub fn cross(
        &self,
        other: &Diagonalized,
        d: &Expr,
        from: usize,
        t: f64,
    ) -> Result<Vec<(usize, DenseMat)>, Error> {
        if self.space != other.space {
            return Err(Error::InvalidInput(
                "Diagonalized::cross: the two spectra do not come from the same space".to_owned(),
            ));
        }
        self.linked(other, d, from, t, "Diagonalized::cross", false)
    }

    /// The blocks of the spectrum `other` the operator `op` at time `t`
    /// connects the block `from` of this spectrum to, each with its
    /// matrix elements `V_q^dag T_q^dag O T_p V_p` between the
    /// eigenstates: what `Self::connect` asks of the spectrum itself and
    /// `Self::cross` of another one of the same space. The errors name
    /// the `caller`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block, the errors of
    /// the transition tables, and `Error::CapacityExceeded` when a dense
    /// block or the dense form of a projection exceeds the budget.
    fn linked(
        &self,
        other: &Diagonalized,
        op: &Expr,
        from: usize,
        t: f64,
        caller: &str,
        complete: bool,
    ) -> Result<Vec<(usize, DenseMat)>, Error> {
        let source = self
            .blocks
            .get(from)
            .ok_or_else(|| Error::InvalidInput(format!("{caller}: no block {from}")))?;
        let union = other.union();
        // the states the source block is made of, and the transitions
        // of the operator from them onto every state of the blocks
        let start = self.sector(from);
        let onto = op.transitions_on_block(&self.space, &source.basis, &start, &union, t)?;
        other.check_images(&source.basis, &start, &union, &onto, complete, caller)?;
        let mut out = Vec::new();
        for (to, target) in other.blocks.iter().enumerate() {
            // the entries landing in the target block, their rows and
            // columns counted in the states the blocks are made of
            let goal = other.held(to);
            // a table precomputed for the pair of sectors of the two
            // blocks comes as it was given, in place of the entries of
            // the operator from the states of the source block
            let part = match precomputed(op, source, start.states(), target, goal, &self.space) {
                Some(part) => part,
                None => onto.restrict(position_in(union.states(), goal), |col: usize| Some(col)),
            };
            if part.is_empty() {
                continue;
            }
            let eig = match (&source.basis, &target.basis) {
                (BlockBasis::Fock(_), BlockBasis::Fock(_)) => {
                    ensure(
                        dense_bytes(target.evecs.nrows(), source.basis.len(), 1),
                        DENSE_BUDGET,
                    )?;
                    left_factor(&part, &target.evecs, source.basis.len()).matmul(&source.evecs)
                }
                (from, to) if structured(from) || structured(to) => {
                    ensure(dense_bytes(to.len(), from.len(), 1), DENSE_BUDGET)?;
                    let left = BlockEntries::new(to)?;
                    let right = BlockEntries::new(from)?;
                    let mut dense = DenseMat::zeros_shape(to.len(), from.len());
                    for j in 0..from.len() {
                        let image = OperatorImage::from_table(&right, j, &part, &start, goal);
                        for (i, z) in image.restrict(&left) {
                            dense.set(i, j, z);
                        }
                    }
                    if dense.as_slice().iter().all(|z| *z == Complex::ZERO) {
                        continue;
                    }
                    target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)
                }
                _ => {
                    ensure(dense_bytes(goal.len(), start.len(), 1), DENSE_BUDGET)?;
                    let dense = reduced(
                        part.to_dense(goal.len(), start.len()),
                        &source.basis,
                        start.states(),
                        &target.basis,
                        goal,
                    )?;
                    if dense.as_slice().iter().all(|z| *z == Complex::ZERO) {
                        continue;
                    }
                    target.evecs.adjoint().matmul(&dense).matmul(&source.evecs)
                }
            };
            out.push((to, eig));
        }
        Ok(out)
    }

    /// A matrix element can be taken in a truncated space, but a nonzero
    /// image with no target is not a zero operator. An intermediate-state
    /// sum additionally needs every component of the image.
    fn check_images(
        &self,
        source: &BlockBasis,
        start: &Sector,
        union: &Sector,
        onto: &TransitionTable,
        complete: bool,
        caller: &str,
    ) -> Result<(), Error> {
        if onto.is_empty()
            || self
                .blocks
                .iter()
                .all(|target| matches!(target.basis, BlockBasis::Fock(_)))
        {
            return Ok(());
        }
        let columns = BlockEntries::new(source)?;
        let targets = self
            .blocks
            .iter()
            .map(|target| BlockEntries::new(&target.basis))
            .collect::<Result<Vec<_>, _>>()?;
        for col in 0..source.len() {
            let mut image = OperatorImage::from_table(&columns, col, onto, start, union.states());
            for target in &targets {
                image.project(target);
            }
            if (complete || image.missing_support()) && image.residual() > MAX_IMAGE_RESIDUAL {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the image of source column {col} leaves the target blocks"
                )));
            }
        }
        Ok(())
    }

    /// The sector holding the states of all the blocks.
    pub(super) fn union(&self) -> Sector {
        BlockLayout::union_of(&self.space, self.blocks.iter().map(|block| &block.basis))
    }

    /// The blocks each operator of `ops` at time `t` connects the block
    /// `from` to, without building their matrices: per operator, the
    /// indices of the blocks `connect` lists, in ascending order. A
    /// block is listed when the operator maps one of the states the
    /// block `from` is made of onto one of the states it is made of:
    /// for projected blocks this covers `connect`, which leaves out the
    /// blocks joined by a zero matrix. Planning intermediate states requires
    /// the target blocks to cover the image of each source column.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for an unknown block, an incomplete
    /// image or an operator that does not act on the space, and the other errors
    /// of `Expr::transitions`.
    pub fn targets(&self, from: usize, ops: &[Expr], t: f64) -> Result<Vec<Vec<usize>>, Error> {
        if from >= self.blocks.len() {
            return Err(Error::InvalidInput(format!(
                "Diagonalized::targets: no block {from}"
            )));
        }
        let union = self.union();
        let start = self.sector(from);
        // the blocks holding each state of the union
        let mut holders: Vec<Vec<usize>> = vec![Vec::new(); union.len()];
        for j in 0..self.blocks.len() {
            for state in self.held(j).iter() {
                let k = union.position(*state).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "Diagonalized::targets: state of block {j} outside the union"
                    ))
                })?;
                holders[k].push(j);
            }
        }
        let mut out = vec![Vec::new(); ops.len()];
        for (op, targets) in ops.iter().zip(&mut out) {
            let basis = &self.blocks[from].basis;
            let onto = op.transitions_on_block(&self.space, basis, &start, &union, t)?;
            self.check_images(basis, &start, &union, &onto, true, "Diagonalized::targets")?;
            let mut listed = BTreeSet::new();
            for entry in onto.entries() {
                listed.extend(&holders[entry.row]);
            }
            // a table precomputed for the pair of sectors of two blocks
            // may hold an element the terms do not rebuild
            for to in 0..self.blocks.len() {
                let part = precomputed(
                    op,
                    &self.blocks[from],
                    start.states(),
                    &self.blocks[to],
                    self.held(to),
                    &self.space,
                );
                if part.is_some_and(|part| !part.is_empty()) {
                    listed.insert(to);
                }
            }
            targets.extend(listed);
        }
        Ok(out)
    }
}

/// The entries of a transition table precomputed for the pair of
/// sectors of the blocks `source` and `to`, the elements as they were
/// given, their rows and columns the positions among the states `goal`
/// and `start` the blocks are made of; `None` without such a table.
fn precomputed(
    op: &Expr,
    source: &BlockSpectrum,
    start: &[State],
    to: &BlockSpectrum,
    goal: &[State],
    space: &Space,
) -> Option<TransitionTable> {
    let cached = op.cached_transitions(space, source.basis.sector(), to.basis.sector())?;
    Some(cached.restrict(
        position_in(to.basis.sector().states(), goal),
        position_in(source.basis.sector().states(), start),
    ))
}

/// Whether the block is a projection of a kind other than the dense
/// one, whose transform is built entry by entry rather than materialized.
fn structured(block: &BlockBasis) -> bool {
    matches!(block, BlockBasis::Projected(projection) if !matches!(projection.kind(), ProjectionRepr::Dense(_)))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_1_SQRT_2;

    use fir::rng::Xorshift64;

    use crate::blocks::Projection;
    use crate::diagonalization::full::{BlockSpectrum, DiagonalizationOpts};
    use crate::hilbert::{Charge, Factor, FactorId, Space, Spin};
    use crate::operators::{Elem, Term};

    use crate::diagonalization::full::diagonalize;
    use crate::testing::{
        atom, hubbard, mixed_blocks, number_blocks, number_sum, random_eigenbases, sample_operators,
    };

    /// `coef` times the product of the number operators of `modes`.
    fn product(coef: f64, modes: &[FactorId]) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            modes.iter().map(|id| Elem::Number(*id)).collect(),
        )])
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
        let ops = sample_operators();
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
        for op in sample_operators() {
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
        let blocks = number_blocks(&space, 6);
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
        let a = random_eigenbases(&space, number_blocks(&space, 4), &mut rng);
        let b = random_eigenbases(&space, number_blocks(&space, 4), &mut rng);
        let c = random_eigenbases(&other, number_blocks(&other, 6), &mut rng);
        let op = &sample_operators()[4];
        let refused = |found: Result<Vec<(usize, DenseMat)>, Error>| {
            matches!(found, Err(Error::InvalidInput(_)))
        };
        assert!(refused(a.cross(&c, op, 0, 0.0)));
        assert!(refused(a.cross(&b, op, 9, 0.0)));
        // the empty and the one-particle blocks alone: `c_0^dag` leaves
        // them from every one-particle state but `|0>`
        let low = random_eigenbases(&space, number_blocks(&space, 1), &mut rng);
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
        let diag = random_eigenbases(&space, number_blocks(&space, 6), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// The same with projected blocks among the Fock blocks: a
    /// projected block on either side of the operator needs its
    /// transform, also one with as many columns as its sector has
    /// states.
    #[test]
    fn connect_works_with_projected_blocks() {
        let (space, _) = hubbard(3, 1.0, 4.0, 0.7);
        let mut rng = Xorshift64::new(2026_1205);
        let diag = random_eigenbases(&space, mixed_blocks(&space, &mut rng), &mut rng);
        assert_connect_is_dense(&diag);
    }

    /// The blocks `targets` lists are those `connect` returns: for
    /// the ladder operators and their products, from every block.
    #[test]
    fn targets_list_the_blocks_of_connect() {
        let (space, h) = hubbard(3, 1.0, 4.0, 0.7);
        let blocks = number_blocks(&space, 6);
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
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
            let listed = diag.targets(source, &ops, 0.0).expect("targets");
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
            diag.targets(blocks.len(), &ops, 0.0),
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
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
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

    #[test]
    fn connect_refuses_a_missing_projected_image_even_inside_the_parent() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 2 }]).expect("spin one");
        let parent = Sector::new(&space, &[]).expect("sector");
        let middle = DenseMat::from_real(3, 1, &[0.0, 1.0, 0.0]);
        let blocks = [BlockBasis::Projected(
            Projection::new(parent, middle).expect("projection"),
        )];
        let diag = diagonalize(
            &Expr::default(),
            &space,
            &blocks,
            &DiagonalizationOpts::default(),
        )
        .expect("restricted space");
        let up = Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(0))]);
        assert!(matches!(
            diag.connect(&up, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            diag.cross(&diag, &up, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
        let split = up + crate::operators::constant(Complex::ONE);
        assert!(matches!(
            diag.connect(&split, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
    }

    #[test]
    fn connecting_structured_blocks_does_not_materialize_their_transforms() {
        use crate::blocks::Parity;

        use crate::operators::constant;
        use crate::testing::{images, modes};

        let space = modes(3).0;
        let sector = Sector::new(&space, &[]).expect("sector");
        let blocks = [Parity::Even, Parity::Odd].map(|parity| {
            BlockBasis::Projected(Projection::structured(
                sector.clone(),
                ProjectionRepr::Images(Box::new(images(&sector, parity))),
            ))
        });
        let diag = random_eigenbases(&space, blocks.to_vec(), &mut Xorshift64::new(1));
        let identity = constant(Complex::ONE);
        for (i, block) in diag.blocks.iter().enumerate() {
            let links = diag.connect_complete(&identity, i, 0.0).expect("links");
            assert_eq!(links.len(), 1);
            assert_eq!(links[0].0, i);
            let BlockBasis::Projected(projection) = &block.basis else {
                panic!("projection")
            };
            assert!(projection.dense.get().is_none());
        }
    }

    #[test]
    fn an_intermediate_state_cannot_be_partly_projected_out() {
        let (space, _, up, down) = atom(0.0, 0.0);
        let ids = [up, down];
        let parent = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let plus = DenseMat::from_real(2, 1, &[FRAC_1_SQRT_2; 2]);
        let blocks = [BlockBasis::Projected(
            Projection::new(parent, plus).expect("projection"),
        )];
        let diag = diagonalize(
            &Expr::default(),
            &space,
            &blocks,
            &DiagonalizationOpts::default(),
        )
        .expect("restricted space");
        let n = Expr::new(Complex::ONE, vec![Elem::Number(ids[0])]);
        assert!(matches!(
            diag.connect_complete(&n, 0, 0.0),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            diag.targets(0, &[n], 0.0),
            Err(Error::InvalidInput(_))
        ));
        let zero = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[0])])
            + Expr::new(-Complex::ONE, vec![Elem::Annihilate(ids[1])]);
        assert!(
            diag.connect_complete(&zero, 0, 0.0)
                .expect("cancellation")
                .is_empty()
        );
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
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
        let empty = Expr::new(Complex::ONE, vec![Elem::Annihilate(ids[1])]);
        assert!(diag.connect(&empty, 0, 0.0).expect("connect").is_empty());
        assert_eq!(
            diag.targets(0, &[empty], 0.0).expect("targets"),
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
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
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
    fn the_hubbard_atom_spectrum_is_zero_minus_mu_minus_mu_and_u_minus_2_mu() {
        let (u, mu) = (1.7, 0.6);
        let (space, _, up, down) = atom(0.0, 0.0);
        let ids = [up, down];
        let h = number_sum(-mu, &ids) + product(u, &ids);
        let blocks = number_blocks(&space, 2);
        let diag =
            diagonalize(&h, &space, &blocks, &DiagonalizationOpts::default()).expect("diagonalize");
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
}
