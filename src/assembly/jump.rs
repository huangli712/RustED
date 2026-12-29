//
// Project : RustED (风荷)
// File    : src/assembly/jump.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the jumps of an operator between the blocks: where the image of a
//           vector lands and how it is carried there
//

use std::collections::BTreeMap;

use fir::complex::Complex;
use fir::sparse::Csr;

use crate::assembly::column::ColumnScan;
use crate::assembly::compile::CompiledTerm;
use crate::assembly::compile::{chain, compile};
use crate::assembly::memory::{
    ENTRY_BYTES, PAIR_BYTES, compiled_bytes, csr_bounds, preparation_bytes,
};
use crate::assembly::{Action, OperatorImage};
use crate::blocks::check_sector;
use crate::blocks::{BlockBasis, BlockColumns};
use crate::budget::{ensure, uncountable};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::{Expr, TransitionTable};

#[cfg(test)]
use crate::testing::{Stage, note};

/// The largest fraction of its weight the image of an operator may lose
/// when it is restricted to the block it is taken to.
const MAX_LOST_WEIGHT: f64 = 1e-8;

/// Where the scan of the columns of a Fock sector lands: nothing, the
/// sector itself, or a state of another block.
enum Landing {
    Vanishes,
    Inside,
    Outside {
        state: State,
        count: usize,
        terms: Vec<CompiledTerm>,
    },
}

/// How an operator acts from a block.
pub(crate) enum BlockTransition<'a> {
    /// Into the block itself, a Fock sector the operator maps into
    /// itself.
    Within(Action<'a>),

    /// Into the block at the position `to` of the list, through the
    /// transition table between their block bases.
    Leaves {
        /// The transition table.
        table: Action<'static>,

        /// The position of the target block.
        to: usize,
    },

    /// To nothing: every application vanishes.
    Vanishes,
}

impl BlockTransition<'_> {
    /// The block the operator maps into, the block itself for one it
    /// maps into itself, none when every application vanishes.
    pub(crate) fn target(&self, source: usize) -> Option<usize> {
        match self {
            BlockTransition::Within(_) => Some(source),
            BlockTransition::Leaves { to, .. } => Some(*to),
            BlockTransition::Vanishes => None,
        }
    }

    /// What the operator holds.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            BlockTransition::Within(action) => action.bytes(),
            BlockTransition::Leaves { table, .. } => table.bytes(),
            BlockTransition::Vanishes => 0,
        }
    }

    /// Apply the validated transition in block coordinates.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for inconsistent vector dimensions.
    pub(crate) fn apply(
        &self,
        caller: &str,
        x: &[Complex],
        source: &BlockBasis,
        target: &BlockBasis,
    ) -> Result<Vec<Complex>, Error> {
        if x.len() != source.len() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the vector does not match the source block"
            )));
        }
        let result = match self {
            BlockTransition::Within(action) => action.apply(x)?,
            BlockTransition::Leaves { table, .. } => table.apply(x)?,
            BlockTransition::Vanishes => vec![Complex::ZERO; target.len()],
        };
        if result.len() != target.len() {
            return Err(Error::InvalidInput(format!(
                "{caller}: the image does not match the target block"
            )));
        }
        Ok(result)
    }
}

/// The jump of an operator from one block among the `blocks`: what its
/// phases share, the operator, the blocks and the allowances.
struct Jump<'a, 'c> {
    /// The caller, named in the messages.
    caller: &'c str,

    /// The space of the blocks.
    space: &'a Space,

    /// The blocks the operator may jump to.
    blocks: &'a [BlockBasis],

    /// The position of the source block.
    source: usize,

    /// The operator.
    expr: &'a Expr,

    /// Bytes the construction may allocate at its peak.
    peak: usize,

    /// Bytes the representation may hold once built.
    resident: usize,
}

impl<'a, 'c> Jump<'a, 'c> {
    /// The jump from a Fock block, `None` when its image leaves it
    /// towards projected blocks, whose target the coverage of the image
    /// establishes: a closed Fock block keeps its budgeted table or rows
    /// path, a vanishing image nothing, a leaving one the table between
    /// the Fock blocks.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the Fock block the operator
    /// maps the block into is not among the `blocks`, and the errors of
    /// the operator on the block and of the transition table.
    fn fock(&self) -> Result<Option<BlockTransition<'a>>, Error> {
        let basis = &self.blocks[self.source];
        let sector = basis.sector();
        let (state, count, terms) = match landing(self.space, sector, self.expr, self.peak)? {
            Landing::Vanishes => return Ok(Some(BlockTransition::Vanishes)),
            Landing::Inside => {
                return Ok(Some(BlockTransition::Within(Action::on_block_within(
                    self.space,
                    self.expr,
                    basis,
                    false,
                    self.peak,
                    self.resident,
                    true,
                )?)));
            }
            Landing::Outside {
                state,
                count,
                terms,
            } => (state, count, terms),
        };
        if !self.blocks.iter().all(|b| matches!(b, BlockBasis::Fock(_))) {
            return Ok(None);
        }
        self.fock_table(sector, state, count, terms).map(Some)
    }

    /// The table between the Fock block `source` and the Fock block
    /// holding the `state` of its first outgoing application, from the
    /// `count` outgoing applications of the compiled `terms`.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when no block holds the `state` or a
    /// jump to a disjoint sector leaves entries in the source, and
    /// `Error::CapacityExceeded` when the scan or the conversion does not
    /// fit the allowances.
    fn fock_table(
        &self,
        sector: &'a Sector,
        state: State,
        count: usize,
        terms: Vec<CompiledTerm>,
    ) -> Result<BlockTransition<'a>, Error> {
        let missing = || {
            Error::InvalidInput(format!(
                "{}: the block the operator maps the block {} into is not among the blocks",
                self.caller, self.source
            ))
        };
        let (to, target) = self
            .blocks
            .iter()
            .enumerate()
            .find(|(_, block)| block.sector().position(state).is_some())
            .ok_or_else(missing)?;
        // Only the input tuples coexist with the column scan. Release
        // the compiled terms and scratch before the CSR conversion.
        let bounds = csr_bounds(count, target.len(), count.min(sector.len()))
            .ok_or(uncountable(self.peak))?;
        let scan = preparation_bytes(self.expr, self.peak)?.total;
        let fill = scan
            .checked_add(count * ENTRY_BYTES)
            .ok_or(uncountable(self.peak))?;
        ensure(bounds.peak.max(fill), self.peak)?;
        ensure(bounds.resident, self.resident)?;
        #[cfg(test)]
        note(Stage::Conversion);
        let mut entries = Vec::with_capacity(count);
        let mut column = ColumnScan::new(terms.len());
        for col in 0..sector.len() {
            // A jump to a disjoint sector cannot leave entries in the source.
            if !column.scan(sector, &terms, col).is_empty() {
                return Err(missing());
            }
            for &(_, state, value) in column.outgoing() {
                let row = target.sector().position(state).ok_or_else(missing)?;
                entries.push((row, col, value));
            }
        }
        drop((column, terms));
        Ok(BlockTransition::Leaves {
            table: Action::from_csr(Csr::from_entries(target.len(), sector.len(), entries)),
            to,
        })
    }

    /// The jump by the coverage of the image: the block whose columns
    /// cover the image of every source column, and the table of the parts
    /// of the image it reconstructs.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the image is split across blocks
    /// or outside the target blocks, or belongs to more than one block,
    /// and `Error::CapacityExceeded` when the terms, the columns or the
    /// entries do not fit the allowances.
    fn covered(&self) -> Result<BlockTransition<'a>, Error> {
        let basis = &self.blocks[self.source];
        let width = basis.len();
        // Scan only the support of each source column. Terms taking different
        // Fock states outside a parent can cancel in the projected image.
        let mut images = Images::new(self.space, self.expr, self.blocks, basis, self.peak)?;
        let mut chosen: Option<(usize, Option<BlockColumns<'a>>)> = None;
        let mut entries = Vec::new();
        for col in 0..width {
            let mut image = images.image(col);
            let Some(state) = image.dominant() else {
                continue;
            };
            let part = if let Some((_, target)) = &chosen {
                image
                    .covered_by(target.as_ref().unwrap_or(&images.start), MAX_LOST_WEIGHT)
                    .ok_or_else(|| self.uncovered())?
            } else {
                let (to, target, part) = self.target_of(&mut images, &mut image, state)?;
                chosen = Some((to, target));
                part
            };
            let count = entries
                .len()
                .checked_add(part.len())
                .ok_or_else(|| uncountable(self.peak))?;
            ensure(count.saturating_mul(ENTRY_BYTES), self.peak)?;
            ensure(count.saturating_mul(PAIR_BYTES), self.resident)?;
            entries.extend(part.into_iter().map(|(row, z)| (row, col, z)));
        }
        let Some((to, _)) = chosen else {
            return Ok(BlockTransition::Vanishes);
        };
        let height = self.blocks[to].len();
        let bounds = csr_bounds(entries.len(), height, entries.len().min(width))
            .ok_or(uncountable(self.peak))?;
        ensure(bounds.peak.saturating_add(images.scratch), self.peak)?;
        ensure(bounds.resident, self.resident)?;
        Ok(BlockTransition::Leaves {
            table: Action::from_csr(Csr::from_entries(height, width, entries)),
            to,
        })
    }

    /// The block whose columns cover the `image` of a column of the
    /// source block, whose largest component is the `state`: its position
    /// among the blocks, its columns, those of the source block itself
    /// left out, and the part of the image the columns reconstruct.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when the image belongs to more than
    /// one block or to none, and `Error::CapacityExceeded` when the
    /// columns of a block do not fit the peak.
    fn target_of(
        &self,
        images: &mut Images<'a>,
        image: &mut OperatorImage,
        state: State,
    ) -> Result<(usize, Option<BlockColumns<'a>>, BTreeMap<usize, Complex>), Error> {
        let mut found = None;
        for (to, block) in self.blocks.iter().enumerate() {
            if block.sector().position(state).is_none() {
                continue;
            }
            let target = (to != self.source)
                .then(|| images.columns(block))
                .transpose()?;
            if let Some(part) =
                image.covered_by(target.as_ref().unwrap_or(&images.start), MAX_LOST_WEIGHT)
            {
                if found.is_some() {
                    return Err(Error::InvalidInput(format!(
                        "{}: the operator image belongs to more than one block",
                        self.caller
                    )));
                }
                found = Some((to, target, part));
            }
        }
        found.ok_or_else(|| self.uncovered())
    }

    /// The image of the source block is split across the blocks or lies
    /// outside all of them.
    fn uncovered(&self) -> Error {
        Error::InvalidInput(format!(
            "{}: the image of block {} is split across blocks or outside the target blocks",
            self.caller, self.source
        ))
    }
}

/// The images of the columns of a Fock block: its columns, the compiled
/// terms the images come from or the precomputed table they are read
/// from, and the scratch held beside them against the peak.
struct Images<'a> {
    /// The sector of the source block, the rows of its columns.
    sector: &'a Sector,

    /// The columns of the source block.
    start: BlockColumns<'a>,

    /// The compiled terms, none when a precomputed table is read.
    terms: Vec<CompiledTerm>,

    /// The precomputed table of the expression towards a block, and the
    /// sector of that block.
    cached: Option<(&'a TransitionTable, &'a Sector)>,

    /// Bytes of the compiled terms and of the columns built for the
    /// target blocks, held beside the columns of the source.
    scratch: usize,

    /// Bytes the construction may allocate at its peak.
    peak: usize,
}

impl<'a> Images<'a> {
    /// The images of the columns of the Fock `basis` under `expr`: from
    /// the compiled terms when the expression holds no precomputed table
    /// towards any of the `blocks`, from the first such table otherwise.
    ///
    /// # Errors
    /// Returns the errors of `compile` and `Error::CapacityExceeded` when
    /// the terms or the columns do not fit the `peak` bytes.
    fn new(
        space: &Space,
        expr: &'a Expr,
        blocks: &'a [BlockBasis],
        basis: &'a BlockBasis,
        peak: usize,
    ) -> Result<Self, Error> {
        let cached = blocks.iter().find_map(|block| {
            expr.cached_transitions(space, basis.sector(), block.sector(), 0.0)
                .map(|table| (table, block.sector()))
        });
        let (terms, mut scratch) = if cached.is_none() {
            let bytes = compiled_bytes(expr).ok_or_else(|| uncountable(peak))?;
            ensure(bytes, peak)?;
            (compile(space, expr, 0.0)?, bytes)
        } else {
            (Vec::new(), 0)
        };
        scratch = scratch
            .checked_add(BlockColumns::bytes(basis).ok_or_else(|| uncountable(peak))?)
            .ok_or_else(|| uncountable(peak))?;
        ensure(scratch, peak)?;
        Ok(Self {
            sector: basis.sector(),
            start: BlockColumns::new(basis)?,
            terms,
            cached,
            scratch,
            peak,
        })
    }

    /// The image of the column `col` of the source block: from the
    /// precomputed table towards the block it belongs to, or from the
    /// compiled terms applied to the states of the column.
    fn image(&self, col: usize) -> OperatorImage {
        if let Some((table, onto)) = self.cached {
            return OperatorImage::from_table(&self.start, col, table, self.sector, onto.states());
        }
        let mut image = OperatorImage::default();
        self.start.column(col, |state, z| {
            for term in &self.terms {
                if let Some((dest, amplitude)) = chain(&term.steps, state) {
                    image.add(dest, term.coef * Complex::from(amplitude) * z);
                }
            }
        });
        image
    }

    /// The columns of the `block`, held beside those of the source within
    /// the peak.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when they do not fit.
    fn columns(&mut self, block: &'a BlockBasis) -> Result<BlockColumns<'a>, Error> {
        self.scratch = self
            .scratch
            .checked_add(BlockColumns::bytes(block).ok_or_else(|| uncountable(self.peak))?)
            .ok_or_else(|| uncountable(self.peak))?;
        ensure(self.scratch, self.peak)?;
        BlockColumns::new(block)
    }
}

/// Find one block containing the entire image of the source subspace.
/// A closed Fock block keeps its budgeted table or rows path. Otherwise
/// the target must be established before callers can discard a path.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when the block the operator maps the block
/// `source` into is not among the `blocks`, and the errors of the operator on
/// the block and of the transition table.
pub(crate) fn jump_of<'a>(
    caller: &str,
    space: &'a Space,
    blocks: &'a [BlockBasis],
    source: usize,
    expr: &'a Expr,
    peak: usize,
    resident: usize,
) -> Result<BlockTransition<'a>, Error> {
    check_sector(space, blocks[source].sector(), caller)?;
    let jump = Jump {
        caller,
        space,
        blocks,
        source,
        expr,
        peak,
        resident,
    };
    if matches!(blocks[source], BlockBasis::Fock(_))
        && let Some(jump) = jump.fock()?
    {
        return Ok(jump);
    }
    jump.covered()
}

/// Where the image of the Fock `sector` under `expr` lands, from the
/// precomputed table of the block when the expression holds one, from a
/// scan of its columns otherwise: the target state of the first outgoing
/// application, the count of the outgoing applications and the compiled
/// terms when the image leaves.
///
/// # Errors
/// Returns the errors of `compile` and `Error::CapacityExceeded` when the
/// compiled terms and a workspace do not fit the `peak` bytes.
fn landing(space: &Space, sector: &Sector, expr: &Expr, peak: usize) -> Result<Landing, Error> {
    if let Some(table) = expr.cached_transitions(space, sector, sector, 0.0) {
        return Ok(if table.is_empty() {
            Landing::Vanishes
        } else {
            Landing::Inside
        });
    }
    ensure(preparation_bytes(expr, peak)?.total, peak)?;
    let terms = compile(space, expr, 0.0)?;
    let mut workspace = ColumnScan::new(terms.len());
    let mut landing = Landing::Vanishes;
    let mut first = None;
    let mut count = 0usize;
    for col in 0..sector.len() {
        if !workspace.scan(sector, &terms, col).is_empty() {
            landing = Landing::Inside;
        }
        let outgoing = workspace.outgoing();
        if let Some(&(_, state, _)) = outgoing.first() {
            first.get_or_insert(state);
            count = count.saturating_add(outgoing.len());
        }
    }
    Ok(match first {
        Some(state) => Landing::Outside {
            state,
            count,
            terms,
        },
        None => landing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::DenseMat;

    use crate::blocks::Projection;
    use crate::dynamics::DynamicsZeroOpts;
    use crate::hilbert::{Charge, Factor, FactorId, Sector, Spin};
    use crate::operators::Elem;
    use crate::realtime::{TwoTimeOpts, TwoTimePair, TwoTimeStart};

    use crate::budget::DENSE_BUDGET;

    use crate::dynamics::dynamics_zero;
    use crate::operators::constant;
    use crate::realtime::evolve_two_time;

    fn projected(parent: &Sector, cols: usize, values: &[f64]) -> BlockBasis {
        let matrix = DenseMat::from_real(parent.len(), cols, values);
        BlockBasis::Projected(Projection::new(parent.clone(), matrix).expect("projection"))
    }

    #[test]
    fn spin_ladders_return_to_the_initial_projected_block() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 2 }]).expect("spin one");
        let parent = Sector::new(&space, &[]).expect("sector");
        let blocks = [
            projected(&parent, 2, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            projected(&parent, 1, &[0.0, 1.0, 0.0]),
        ];
        let lower = Expr::new(Complex::ONE, vec![Elem::Sminus(FactorId::new(0))]);
        let raise = lower.dagger();
        let start = TwoTimeStart::States(vec![(1.0, vec![Complex::ZERO, Complex::ONE])]);
        let pair = TwoTimePair {
            x: &raise,
            y: &lower,
        };
        let result = evolve_two_time(
            &space,
            &[Expr::default()],
            &blocks,
            &start,
            &[pair],
            0.1,
            1,
            &TwoTimeOpts::default(),
        )
        .expect("two-time evolution");
        let value = result.correlator(0, 0, 0).expect("equal times").mean;
        assert!((value - Complex::from(2.0)).abs() < 1e-14, "{value}");
    }

    #[test]
    fn identity_spectrum_does_not_depend_on_projection_order() {
        let space = Space::new(vec![Factor::Fermion {
            site: 0,
            orbital: 0,
            spin: Spin::Up,
        }])
        .expect("fermion");
        let parent = Sector::new(&space, &[]).expect("sector");
        let mut blocks = [
            projected(&parent, 1, &[1.0, 0.0]),
            projected(&parent, 1, &[0.0, 1.0]),
        ];
        let h = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let spectrum = |blocks: &[BlockBasis]| {
            dynamics_zero(
                &h,
                &space,
                blocks,
                &constant(Complex::ONE),
                None,
                &[0.0, 0.3],
                &DynamicsZeroOpts::default(),
            )
            .expect("identity spectrum")
        };
        let original = spectrum(&blocks);
        blocks.reverse();
        let reversed = spectrum(&blocks);
        assert_eq!(original.value, reversed.value);
        assert!((reversed.value[0][0].re - 10.0 / std::f64::consts::PI).abs() < 1e-14);
    }

    #[test]
    fn destructive_interference_can_annihilate_a_projected_source() {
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
        .expect("two modes");
        let one = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        let blocks = [projected(&one, 1, &[std::f64::consts::FRAC_1_SQRT_2; 2])];
        let op = Expr::new(Complex::ONE, vec![Elem::Annihilate(FactorId::new(0))])
            + Expr::new(-Complex::ONE, vec![Elem::Annihilate(FactorId::new(1))]);
        assert!(matches!(
            jump_of("test", &space, &blocks, 0, &op, DENSE_BUDGET, DENSE_BUDGET),
            Ok(BlockTransition::Vanishes)
        ));
    }

    #[test]
    fn an_oversized_fock_jump_is_refused_before_building_the_table() {
        let (space, modes) = crate::testing::modes(8);
        let blocks = crate::testing::fock_blocks(&space);
        let op = Expr::new(Complex::ONE, vec![Elem::Create(modes[0])]);
        let conversions = crate::testing::allocations().conversions;
        for (peak, resident) in [(1024, DENSE_BUDGET), (DENSE_BUDGET, 1)] {
            assert!(matches!(
                jump_of("test", &space, &blocks, 4, &op, peak, resident),
                Err(Error::CapacityExceeded { .. })
            ));
            assert_eq!(crate::testing::allocations().conversions, conversions);
        }
        let jump =
            jump_of("test", &space, &blocks, 4, &op, DENSE_BUDGET, DENSE_BUDGET).expect("addition");
        assert_eq!(crate::testing::allocations().conversions, conversions + 1);
        assert_eq!(jump.target(4), Some(5));
        let x = vec![Complex::ONE; blocks[4].len()];
        let y = jump
            .apply("test", &x, &blocks[4], &blocks[5])
            .expect("apply");
        assert_eq!(y.iter().filter(|&&z| z == Complex::ONE).count(), 35);
    }

    #[test]
    fn a_projected_jump_uses_only_the_source_subspace() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 2 }]).expect("spin one");
        let parent = Sector::new(&space, &[]).expect("sector");
        let blocks = [
            projected(&parent, 1, &[0.0, 1.0, 0.0]),
            BlockBasis::Fock(Sector::from_states(&space, vec![2]).expect("highest weight")),
        ];
        let raise = Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(0))]);
        let jump = jump_of(
            "test",
            &space,
            &blocks,
            0,
            &raise,
            DENSE_BUDGET,
            DENSE_BUDGET,
        )
        .expect("raising");
        assert_eq!(jump.target(0), Some(1));
        let image = jump
            .apply("test", &[Complex::ONE], &blocks[0], &blocks[1])
            .expect("image");
        assert_eq!(image, [Complex::from(2.0_f64.sqrt())]);
    }

    #[test]
    fn a_tiny_image_needs_the_right_block_and_a_budget() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("spin half");
        let parent = Sector::new(&space, &[]).expect("sector");
        let blocks = [
            projected(&parent, 1, &[1.0, 0.0]),
            projected(&parent, 1, &[0.0, 1.0]),
        ];
        let op = Expr::new(Complex::from(1e-200), vec![Elem::Splus(FactorId::new(0))]);
        let jump = |peak, resident| jump_of("test", &space, &blocks, 0, &op, peak, resident);
        let found = jump(DENSE_BUDGET, DENSE_BUDGET).expect("tiny image");
        assert_eq!(found.target(0), Some(1));
        for (peak, resident) in [(0, DENSE_BUDGET), (DENSE_BUDGET, found.bytes() - 1)] {
            assert!(matches!(
                jump(peak, resident),
                Err(Error::CapacityExceeded { .. })
            ));
        }
    }

    #[test]
    fn a_split_image_is_rejected_before_a_target_is_reported() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 2 }]).expect("spin one");
        let parent = Sector::new(&space, &[]).expect("sector");
        let blocks = [
            projected(&parent, 2, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            projected(&parent, 1, &[0.0, 1.0, 0.0]),
        ];
        let split =
            constant(Complex::ONE) + Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(0))]);
        assert!(matches!(
            jump_of(
                "test",
                &space,
                &blocks,
                0,
                &split,
                DENSE_BUDGET,
                DENSE_BUDGET
            ),
            Err(Error::InvalidInput(_))
        ));
    }
}
