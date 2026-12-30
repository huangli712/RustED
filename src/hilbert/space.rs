//
// Project : RustED (风荷)
// File    : src/hilbert/space.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the composite Hilbert space: the storage order of the
//           factors, packed states and the occupation of a storage slot
//

use std::sync::Arc;

use std::mem::size_of;

use crate::error::Error;
use crate::hilbert::{Factor, FactorId};

use crate::budget::DENSE_BUDGET;

use crate::budget::ensure;

/// A state of a `Space`: the occupations of all factors packed in bit
/// fields, fermions in the lowest bits, bosons above them and spins
/// last.
pub type State = u128;

/// Number of bits a `State` holds.
const STATE_BITS: u32 = State::BITS;

/// The composite Hilbert space of a list of elementary factors.
#[derive(Clone, Debug, PartialEq)]
pub struct Space {
    /// The factors in identifier order. This list determines the packed
    /// layout and is shared with every sector of the space.
    pub(super) factors: Arc<[Factor]>,

    /// `storage_order[slot]`: the identifier of the factor stored at
    /// `slot`.
    storage_order: Vec<FactorId>,

    /// `slot_of[id]`: the storage slot of the factor `id`.
    slot_of: Vec<usize>,

    /// Bit offset of the occupation field of each storage slot.
    offsets: Vec<u32>,

    /// Bit width of the occupation field of each storage slot.
    widths: Vec<u32>,

    /// Number of local levels of each storage slot.
    levels: Vec<usize>,

    /// Number of bits a state uses.
    bits: u32,

    /// Dimension of the space.
    dim: usize,
}

impl Space {
    /// The composite space of the elementary `factors`.
    ///
    /// The factors are stored fermions first, then bosons, then spins,
    /// each group in the order of `factors`; the storage order records
    /// the mapping from storage slots to identifiers. A state packs the
    /// occupation of the first stored factor into the lowest bits.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `factors` is empty or holds a
    /// factor with a single level, and `Error::DimensionOverflow` when
    /// a state needs more than 128 bits or the dimension does not fit
    /// a `usize`.
    pub fn new(factors: Vec<Factor>) -> Result<Space, Error> {
        if factors.is_empty() {
            return Err(Error::InvalidInput(
                "Space::new: at least one factor is required".to_owned(),
            ));
        }
        for (index, factor) in factors.iter().enumerate() {
            if factor_dim(factor) == Some(1) {
                return Err(Error::InvalidInput(format!(
                    "Space::new: factor {index} has a single level, n_max and s2 must be at least 1"
                )));
            }
        }

        let mut ordered: Vec<(FactorId, Factor)> = (0..)
            .zip(factors.iter().copied())
            .map(|(index, factor)| (FactorId::new(index), factor))
            .collect();
        ordered.sort_by_key(|(_, factor)| kind_rank(factor));

        let n = ordered.len();
        let mut storage_order = Vec::with_capacity(n);
        let mut slot_of = vec![0; n];
        let mut offsets = Vec::with_capacity(n);
        let mut widths = Vec::with_capacity(n);
        let mut levels = Vec::with_capacity(n);
        let mut bits = 0u32;
        let mut dim = 1usize;
        for (slot, (id, factor)) in ordered.into_iter().enumerate() {
            let width = factor_bits(&factor);
            let count = factor_dim(&factor);
            if bits + width > STATE_BITS {
                return Err(Error::DimensionOverflow(format!(
                    "Space::new: a state needs {} bits, at most {STATE_BITS} fit",
                    bits + width
                )));
            }
            let Some(size) = count else {
                return Err(Error::DimensionOverflow(
                    "Space::new: the dimension overflows usize".to_owned(),
                ));
            };
            dim = match dim.checked_mul(size) {
                Some(product) => product,
                None => {
                    return Err(Error::DimensionOverflow(
                        "Space::new: the dimension overflows usize".to_owned(),
                    ));
                }
            };
            slot_of[id.index()] = slot;
            storage_order.push(id);
            offsets.push(bits);
            widths.push(width);
            levels.push(size);
            bits += width;
        }

        Ok(Space {
            factors: factors.into(),
            storage_order,
            slot_of,
            offsets,
            widths,
            levels,
            bits,
            dim,
        })
    }

    /// Dimension of the space, the product of the factor dimensions.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of elementary factors.
    pub fn n_factors(&self) -> usize {
        self.factors.len()
    }

    /// The factor `id`.
    ///
    /// # Panics
    /// Panics if `id` is not a position in the list handed to
    /// `Space::new` (a programming error).
    pub fn factor(&self, id: FactorId) -> &Factor {
        &self.factors[self.checked_index(id)]
    }

    /// Require a valid fermion identifier before constructing a fermionic channel.
    pub(crate) fn check_fermion(&self, id: FactorId, caller: &str) -> Result<(), Error> {
        if !matches!(self.factors.get(id.index()), Some(Factor::Fermion { .. })) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the mode {} is not a fermion",
                id.index()
            )));
        }
        Ok(())
    }

    /// Require a spin site before reading its spin, twice the spin.
    pub(crate) fn check_spin(&self, id: FactorId, caller: &str) -> Result<usize, Error> {
        match self.factors.get(id.index()) {
            Some(Factor::Spin { s2, .. }) => Ok(*s2),
            _ => Err(Error::InvalidInput(format!(
                "{caller}: the factor {id:?} is not a spin site"
            ))),
        }
    }

    /// The identifiers of the factors in storage order:
    /// `storage_order()[slot]` is the factor stored at `slot`.
    pub fn storage_order(&self) -> &[FactorId] {
        &self.storage_order
    }

    /// Number of bits a state of the space uses.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Bit offset of the occupation field of the factor `id` in a
    /// state.
    ///
    /// # Panics
    /// Panics if `id` is not a position in the list handed to
    /// `Space::new` (a programming error).
    pub fn bit_offset(&self, id: FactorId) -> u32 {
        self.offsets[self.slot(id)]
    }

    /// Bit width of the occupation field of the factor `id`.
    ///
    /// # Panics
    /// Panics if `id` is not a position in the list handed to
    /// `Space::new` (a programming error).
    pub fn bit_width(&self, id: FactorId) -> u32 {
        self.widths[self.slot(id)]
    }

    /// The storage slot of the factor `id`; panics on an unknown `id`.
    pub(crate) fn slot(&self, id: FactorId) -> usize {
        self.slot_of[self.checked_index(id)]
    }

    fn checked_index(&self, id: FactorId) -> usize {
        assert!(
            id.index() < self.slot_of.len(),
            "Space: id {} is out of range, the space has {} factors",
            id.index(),
            self.slot_of.len()
        );
        id.index()
    }

    /// The factor stored at `slot`.
    pub(crate) fn stored(&self, slot: usize) -> &Factor {
        &self.factors[self.storage_order[slot].index()]
    }

    /// Bit offset of the occupation field of `slot`.
    pub(crate) fn offset(&self, slot: usize) -> u32 {
        self.offsets[slot]
    }

    /// Number of local levels of `slot`.
    pub(crate) fn levels(&self, slot: usize) -> usize {
        self.levels[slot]
    }

    /// Bit width of the occupation field of `slot`.
    pub(crate) fn width(&self, slot: usize) -> u32 {
        self.widths[slot]
    }

    /// Whether `state` is a state of the space: nothing above the
    /// occupation fields, every field within the levels of its factor.
    pub(super) fn holds(&self, state: State) -> bool {
        state >> self.bits == 0
            && (0..self.factors.len()).all(|slot| {
                let field = (state >> self.offset(slot)) & ((1 << self.width(slot)) - 1);
                usize::try_from(field).is_ok_and(|field| field < self.levels(slot))
            })
    }
}

/// Require that no factor is named twice before an operator is built
/// on a list of factors.
pub(crate) fn check_distinct(ids: &[FactorId], caller: &str) -> Result<(), Error> {
    for (k, &id) in ids.iter().enumerate() {
        if ids[..k].contains(&id) {
            return Err(Error::InvalidInput(format!(
                "{caller}: the factor {id:?} is named twice"
            )));
        }
    }
    Ok(())
}

/// Occupation of `slot` in `state`.
pub(crate) fn occupation(space: &Space, slot: usize, state: State) -> usize {
    let mask = (1u128 << space.width(slot)) - 1;
    ((state >> space.offset(slot)) & mask) as usize
}

/// The number of states a list of `size` states may hold: the bytes
/// are billed against the dense budget first.
///
/// # Errors
/// Returns `Error::CapacityExceeded` when the list would exceed the
/// budget.
pub(super) fn admitted_states(size: u128) -> Result<usize, Error> {
    let bytes = size_of::<State>();
    let requested = usize::try_from(size.saturating_mul(bytes as u128)).unwrap_or(usize::MAX);
    ensure(requested, DENSE_BUDGET)?;
    Ok(requested / bytes)
}

/// Storage rank of a factor: fermions first, bosons next, spins last.
fn kind_rank(factor: &Factor) -> u8 {
    match factor {
        Factor::Fermion { .. } => 0,
        Factor::Boson { .. } => 1,
        Factor::Spin { .. } => 2,
    }
}

/// Number of local levels of a factor, `None` when the count overflows.
fn factor_dim(factor: &Factor) -> Option<usize> {
    match factor {
        Factor::Fermion { .. } => Some(2),
        Factor::Boson { n_max, .. } => n_max.checked_add(1),
        Factor::Spin { s2, .. } => s2.checked_add(1),
    }
}

/// Bit width of the occupation field of a factor: one bit for a
/// fermion, otherwise the bits of `n_max` or `2S`.
fn factor_bits(factor: &Factor) -> u32 {
    match factor {
        Factor::Fermion { .. } => 1,
        Factor::Boson { n_max, .. } => usize::BITS - n_max.leading_zeros(),
        Factor::Spin { s2, .. } => usize::BITS - s2.leading_zeros(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::Spin;

    /// A fermionic mode on `site`.
    fn fermion(site: usize) -> Factor {
        Factor::Fermion {
            site,
            orbital: 0,
            spin: Spin::Up,
        }
    }

    /// A bosonic mode on `site` with the occupations `0..=n_max`.
    fn boson(site: usize, n_max: usize) -> Factor {
        Factor::Boson {
            site,
            orbital: 0,
            n_max,
        }
    }

    /// A spin `s2 / 2` on `site`.
    fn spin(site: usize, s2: usize) -> Factor {
        Factor::Spin { site, s2 }
    }

    /// Build a space or fail the test.
    fn build(factors: Vec<Factor>) -> Space {
        Space::new(factors).expect("Space::new")
    }

    /// The dimension is the product of the factor dimensions.
    #[test]
    fn dimension_is_the_product_of_factor_dimensions() {
        let space = build(vec![
            fermion(0),
            fermion(1),
            fermion(2),
            boson(0, 3),
            spin(0, 2),
        ]);
        assert_eq!(space.dim(), 2 * 2 * 2 * 4 * 3);
        assert_eq!(space.n_factors(), 5);
    }

    /// Factors are stored fermions, then bosons, then spins, each group
    /// in the order of the caller; the mapping round-trips and the bit
    /// fields follow the storage order.
    #[test]
    fn factors_are_stored_fermions_then_bosons_then_spins_and_the_bit_fields_follow_the_storage_order()
     {
        let factors = vec![
            fermion(0),
            boson(0, 3),
            fermion(1),
            spin(0, 3),
            boson(1, 1),
            fermion(2),
        ];
        let space = build(factors.clone());
        let ids: Vec<usize> = space.storage_order().iter().map(|id| id.index()).collect();
        assert_eq!(ids, [0, 2, 5, 1, 4, 3]);
        for (i, factor) in factors.iter().enumerate() {
            assert_eq!(space.factor(FactorId::new(i)), factor);
        }
        for slot in 0..space.n_factors() {
            assert_eq!(space.slot_of[space.storage_order()[slot].index()], slot);
        }
        assert_eq!(space.offsets, [0, 1, 2, 3, 5, 6]);
        assert_eq!(space.widths, [1, 1, 1, 2, 1, 2]);
        assert_eq!(space.bits, 8);
        assert_eq!(space.dim(), 256);
    }

    /// A state of more than 128 bits is refused.
    #[test]
    fn a_state_of_more_than_128_bits_is_refused() {
        let factors: Vec<Factor> = (0..129).map(fermion).collect();
        let err = Space::new(factors).expect_err("129 bits must not fit a state");
        assert!(matches!(err, Error::DimensionOverflow(_)), "{err:?}");
    }

    /// A dimension beyond `usize` is refused.
    #[test]
    fn a_dimension_beyond_usize_is_refused() {
        let factors: Vec<Factor> = (0..100).map(fermion).collect();
        let err = Space::new(factors).expect_err("2^100 must not fit a usize");
        assert!(matches!(err, Error::DimensionOverflow(_)), "{err:?}");
    }

    /// An empty list and factors with a single level are refused.
    #[test]
    fn an_empty_list_and_factors_of_a_single_level_are_refused() {
        let err = Space::new(Vec::new()).expect_err("an empty space is invalid");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        for factor in [boson(0, 0), spin(0, 0)] {
            let err = Space::new(vec![fermion(0), factor]).expect_err("a single level is invalid");
            assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        }
    }

    #[test]
    fn check_spin_and_check_distinct_name_the_caller() {
        let space = build(vec![spin(0, 3), fermion(0)]);
        assert_eq!(
            space.check_spin(FactorId::new(0), "caller").expect("spin"),
            3
        );
        for id in [FactorId::new(1), FactorId::new(2)] {
            assert_eq!(
                space.check_spin(id, "caller").unwrap_err().to_string(),
                format!("invalid input: caller: the factor {id:?} is not a spin site")
            );
        }
        let (a, b) = (FactorId::new(0), FactorId::new(1));
        assert!(check_distinct(&[a, b], "caller").is_ok());
        assert_eq!(
            check_distinct(&[a, b, a], "caller")
                .unwrap_err()
                .to_string(),
            "invalid input: caller: the factor FactorId(0) is named twice"
        );
    }

    /// An identifier beyond the factor list is a programming error.
    #[test]
    #[should_panic(expected = "out of range")]
    fn a_factor_refuses_an_unknown_id() {
        let space = build(vec![fermion(0)]);
        let _ = space.factor(FactorId::new(1));
    }
}
