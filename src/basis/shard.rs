//
// Project : RustED (风荷)
// File    : src/basis/shard.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : one of the slices a large calculation is cut into
//

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// One of the `count` shards a calculation is cut into: the shard
/// `(index, count)` holds the items at the positions `i` of the complete
/// list of items with `i % count == index`, the blocks of a spectrum or
/// the `(block, sample)` pairs of a finite-temperature Lanczos estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shard {
    /// The index of the shard, `0..count`.
    pub index: usize,

    /// The number of the shards the calculation is cut into.
    pub count: usize,
}

impl Shard {
    /// The shard `index` of `count` shards.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` when `count` is zero or `index` is
    /// not below `count`.
    pub fn new(index: usize, count: usize) -> Result<Shard, Error> {
        if count == 0 {
            return Err(Error::InvalidInput(
                "Shard::new: a sharded calculation needs at least one shard".to_owned(),
            ));
        }
        if index >= count {
            return Err(Error::InvalidInput(format!(
                "Shard::new: the shard {index} is not below the number {count} of shards"
            )));
        }
        Ok(Shard { index, count })
    }

    /// Whether the item at the position `i` of the complete list belongs
    /// to this shard.
    ///
    /// # Panics
    /// Panics when `count` is zero, a shard built through its fields:
    /// `Shard::new` refuses such a shard and every public entry point
    /// validates the shard it is given.
    pub fn holds(&self, i: usize) -> bool {
        i % self.count == self.index
    }

    /// The shard that holds every item.
    pub fn whole() -> Shard {
        Shard { index: 0, count: 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shard holds the positions of its residue class, and each
    /// position belongs to exactly one shard of a partition; the shard
    /// of a single one holds every position.
    #[test]
    fn holds_the_positions_of_its_residue_class() {
        let count = 3;
        for index in 0..count {
            let shard = Shard::new(index, count).expect("shard");
            for i in 0..20 {
                assert_eq!(shard.holds(i), i % count == index, "index {index}, i {i}");
            }
        }
        let single = Shard::new(0, 1).expect("shard");
        assert!((0..10).all(|i| single.holds(i)));
    }

    /// A list without shards and an index beyond the list are refused.
    #[test]
    fn new_rejects_an_empty_list_and_an_index_beyond_it() {
        for (index, count) in [(0usize, 0usize), (2, 2), (3, 0)] {
            match Shard::new(index, count) {
                Err(Error::InvalidInput(message)) => {
                    assert!(message.starts_with("Shard::new:"), "{message}");
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(Shard::new(1, 2), Ok(Shard { index: 1, count: 2 }));
    }

    /// The whole shard holds every position.
    #[test]
    fn whole_holds_every_position() {
        let whole = Shard::whole();
        assert_eq!(whole, Shard { index: 0, count: 1 });
        assert!((0..100).all(|i| whole.holds(i)));
    }

    /// The shard is JSON and comes back.
    #[test]
    fn the_shard_is_json() {
        let shard = Shard::new(2, 5).expect("shard");
        let json = serde_json::to_string(&shard).expect("serialize");
        assert_eq!(json, r#"{"index":2,"count":5}"#);
        let back: Shard = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, shard);
    }
}
