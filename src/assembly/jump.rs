//
// Project : RustED (风荷)
// File    : src/assembly/jump.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the jumps of an operator between the blocks: where the image of a
//           vector lands and how it is carried there
//

use std::sync::OnceLock;

use fir::complex::Complex;
use fir::sparse::Csr;

use crate::assembly::column::ColumnScan;
use crate::assembly::compile::Compiled;
use crate::assembly::memory::Stage;
use crate::assembly::{Action, Image};
use crate::blocks::{BlockBasis, BlockColumns};
use crate::error::Error;
use crate::hilbert::{Sector, Space, State};
use crate::operators::Expr;

use crate::assembly::compile::{chain, compile};
use crate::assembly::memory::{compilation_bytes, compiled_bytes, csr_bounds, note};
use crate::blocks::check_sector;
use crate::budget::{ensure, uncountable};

/// The largest fraction of its weight the image of an operator may lose
/// when it is restricted to the block it is taken to.
const LOST: f64 = 1e-8;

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

/// For an outgoing jump, keep the first destination for target selection
/// and the merged count for admission, without storing the full table.
enum FockImage {
    Zero,
    Inside,
    Outside {
        state: State,
        count: usize,
        terms: Vec<Compiled>,
    },
}

fn fock_image(
    space: &Space,
    sector: &Sector,
    expr: &Expr,
    peak: usize,
) -> Result<FockImage, Error> {
    if let Some(table) = expr.cached_transitions(space, sector, sector, 0.0) {
        return Ok(if table.is_empty() {
            FockImage::Zero
        } else {
            FockImage::Inside
        });
    }
    ensure(compilation_bytes(expr, peak)?.2, peak)?;
    let terms = compile(space, expr, 0.0)?;
    let mut workspace = ColumnScan::new(terms.len());
    let mut image = FockImage::Zero;
    let mut first = None;
    let mut count = 0usize;
    for col in 0..sector.len() {
        if !workspace.scan(sector, &terms, col).is_empty() {
            image = FockImage::Inside;
        }
        let outgoing = workspace.outgoing();
        if let Some(&(_, state, _)) = outgoing.first() {
            first.get_or_insert(state);
            count = count.saturating_add(outgoing.len());
        }
    }
    Ok(match first {
        Some(state) => FockImage::Outside {
            state,
            count,
            terms,
        },
        None => image,
    })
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
    let basis = &blocks[source];
    let sector = basis.sector();
    check_sector(space, sector, caller)?;
    let missing = || {
        Error::InvalidInput(format!(
            "{caller}: the block the operator maps the block {source} into is not among the blocks"
        ))
    };
    if matches!(basis, BlockBasis::Fock(_)) {
        let (state, count, terms) = match fock_image(space, sector, expr, peak)? {
            FockImage::Zero => return Ok(BlockTransition::Vanishes),
            FockImage::Inside => {
                return Ok(BlockTransition::Within(Action::on_block_within(
                    space, expr, basis, false, peak, resident, true,
                )?));
            }
            FockImage::Outside {
                state,
                count,
                terms,
            } => (state, count, terms),
        };
        if blocks.iter().all(|b| matches!(b, BlockBasis::Fock(_))) {
            let (to, target) = blocks
                .iter()
                .enumerate()
                .find(|(_, block)| block.sector().position(state).is_some())
                .ok_or_else(missing)?;
            // Only the input tuples coexist with the column scan. Release
            // the compiled terms and scratch before the CSR conversion.
            let bounds = csr_bounds(count, target.len(), count.min(sector.len()))
                .ok_or(uncountable(peak))?;
            let scan = compilation_bytes(expr, peak)?.2;
            let fill = scan
                .checked_add(count * size_of::<(usize, usize, Complex)>())
                .ok_or(uncountable(peak))?;
            ensure(bounds.peak.max(fill), peak)?;
            ensure(bounds.resident, resident)?;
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
            return Ok(BlockTransition::Leaves {
                table: Action::Table {
                    matrix: Csr::from_entries(target.len(), sector.len(), entries),
                    diagonal: OnceLock::new(),
                },
                to,
            });
        }
    }

    let uncovered = || {
        Error::InvalidInput(format!(
            "{caller}: the image of block {source} is split across blocks or outside the target blocks"
        ))
    };
    // Scan only the support of each source column. Terms taking different
    // Fock states outside a parent can cancel in the projected image.
    let cached = blocks.iter().find_map(|block| {
        expr.cached_transitions(space, sector, block.sector(), 0.0)
            .map(|table| (table, block.sector()))
    });
    let mut scratch = 0usize;
    let terms = if cached.is_none() {
        scratch = compiled_bytes(expr).ok_or(uncountable(peak))?;
        ensure(scratch, peak)?;
        compile(space, expr, 0.0)?
    } else {
        Vec::new()
    };
    let mut columns = |block: &'a BlockBasis| -> Result<BlockColumns<'a>, Error> {
        scratch = scratch
            .checked_add(BlockColumns::bytes(block).ok_or(uncountable(peak))?)
            .ok_or(uncountable(peak))?;
        ensure(scratch, peak)?;
        BlockColumns::new(block)
    };
    let start = columns(basis)?;
    let mut chosen: Option<(usize, Option<BlockColumns<'_>>)> = None;
    let mut entries = Vec::new();
    let width = basis.len();
    for col in 0..width {
        let mut image = if let Some((table, onto)) = cached {
            Image::from_table(&start, col, table, sector, onto.states())
        } else {
            let mut image = Image::default();
            start.column(col, |state, z| {
                for term in &terms {
                    if let Some((dest, amplitude)) = chain(&term.steps, state) {
                        image.add(dest, term.coef * Complex::from(amplitude) * z);
                    }
                }
            });
            image
        };
        let Some(state) = image.dominant() else {
            continue;
        };
        let part = if let Some((_, target)) = &chosen {
            image
                .covered_by(target.as_ref().unwrap_or(&start), LOST)
                .ok_or_else(uncovered)?
        } else {
            let mut found = None;
            for (to, block) in blocks.iter().enumerate() {
                if block.sector().position(state).is_none() {
                    continue;
                }
                let target = (to != source).then(|| columns(block)).transpose()?;
                if let Some(part) = image.covered_by(target.as_ref().unwrap_or(&start), LOST) {
                    if found.is_some() {
                        return Err(Error::InvalidInput(format!(
                            "{caller}: the operator image belongs to more than one block"
                        )));
                    }
                    chosen = Some((to, target));
                    found = Some(part);
                }
            }
            found.ok_or_else(uncovered)?
        };
        let count = entries
            .len()
            .checked_add(part.len())
            .ok_or(uncountable(peak))?;
        ensure(
            count.saturating_mul(size_of::<(usize, usize, Complex)>()),
            peak,
        )?;
        ensure(
            count.saturating_mul(size_of::<usize>() + size_of::<Complex>()),
            resident,
        )?;
        entries.extend(part.into_iter().map(|(row, z)| (row, col, z)));
    }
    let Some((to, _)) = chosen else {
        return Ok(BlockTransition::Vanishes);
    };
    let height = blocks[to].len();
    let bounds =
        csr_bounds(entries.len(), height, entries.len().min(width)).ok_or(uncountable(peak))?;
    ensure(bounds.peak.saturating_add(scratch), peak)?;
    ensure(bounds.resident, resident)?;
    Ok(BlockTransition::Leaves {
        table: Action::Table {
            matrix: Csr::from_entries(height, width, entries),
            diagonal: OnceLock::new(),
        },
        to,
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

    use crate::assembly::transitions::tests::scans;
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
        let before = scans();
        let conversions = crate::assembly::allocations().conversions;
        for (peak, resident) in [(1024, DENSE_BUDGET), (DENSE_BUDGET, 1)] {
            assert!(matches!(
                jump_of("test", &space, &blocks, 4, &op, peak, resident),
                Err(Error::CapacityExceeded { .. })
            ));
            assert_eq!(scans(), before);
            assert_eq!(crate::assembly::allocations().conversions, conversions);
        }
        let jump =
            jump_of("test", &space, &blocks, 4, &op, DENSE_BUDGET, DENSE_BUDGET).expect("addition");
        assert_eq!(crate::assembly::allocations().conversions, conversions + 1);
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
