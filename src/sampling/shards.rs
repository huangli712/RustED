//
// Project : RustED (风荷)
// File    : src/sampling/shards.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the parts of a call cut into shards, as its merge takes
//           them: every shard once, the start vectors checked and
//           spliced back in the order of the blocks
//

use fir::parallel::Shard;

use crate::error::Error;
use crate::sampling::schedule::SampleRange;

/// The parts of one run as a merge reads them.
#[derive(Clone, Copy)]
pub(crate) struct ShardView<'c, 's, S> {
    /// The shard the part is one of.
    pub(crate) shard: Shard,

    /// The number of start vectors of every block of the input, in
    /// their order.
    pub(crate) counts: &'c [usize],

    /// The start vectors the shard took, in the order of the blocks
    /// and of their numbers.
    pub(crate) samples: &'s [S],
}

/// What a part keeps of a start vector, as the merge reads it.
pub(crate) trait Kept {
    /// The position of the block in the complete list and the number
    /// of the start vector among those of the block.
    fn place(&self) -> (usize, usize);

    /// The lowest Ritz value of the Krylov space of the start vector.
    fn shift(&self) -> f64;

    /// What the start vector adds: one row per inverse temperature.
    fn rows(&self) -> &[Vec<f64>];
}

/// How a merge names a start vector and its rows in its messages.
#[derive(Clone, Copy)]
pub(crate) struct ShardLabels {
    /// A start vector, as the message calls it.
    pub(crate) one: &'static str,

    /// The rows of a start vector.
    pub(crate) rows: &'static str,

    /// One row of a start vector.
    pub(crate) row: &'static str,

    /// What the numbers of a row are counted against.
    pub(crate) per: &'static str,
}

/// Refuse a shard that comes a second time among the `parts`.
///
/// # Errors
/// Returns `Error::InvalidInput` naming the part that repeats the
/// shard of a part before it.
pub(crate) fn distinct<S>(caller: &str, parts: &[ShardView<'_, '_, S>]) -> Result<(), Error> {
    for (k, part) in parts.iter().enumerate() {
        if parts[..k]
            .iter()
            .any(|other| other.shard.index() == part.shard.index())
        {
            return Err(Error::InvalidInput(format!(
                "{caller}: the part {k} is the shard {} of {} a second time",
                part.shard.index(),
                part.shard.count()
            )));
        }
    }
    Ok(())
}

/// The start vectors of the `parts` checked and spliced back: every
/// part's start vectors in the order of the blocks and of the start
/// vectors, each one of its own shard and of a block of the input, its
/// lowest Ritz value finite, its `rows` rows of `length` finite numbers;
/// then every block with start vectors in the order of the blocks, its
/// start vectors in the order of their numbers, each one exactly once,
/// and the blocks whose start vectors are not all here named together.
/// The `counted` numbers of a row are what the messages count them
/// against, the `length` those and what comes beside.
///
/// # Errors
/// Returns `Error::InvalidInput` as told above, with the `caller` first
/// and a start vector named as the `words` name it.
pub(crate) fn splice<'s, S: Kept>(
    caller: &str,
    words: ShardLabels,
    parts: &[ShardView<'_, 's, S>],
    rows: usize,
    length: usize,
    counted: usize,
) -> Result<Vec<Vec<&'s S>>, Error> {
    for (k, part) in parts.iter().enumerate() {
        for (n, sample) in part.samples.iter().enumerate() {
            let (b, i) = sample.place();
            // the samples of a part come in the order of the blocks and
            // of the start vectors
            if n > 0 {
                let before = part.samples[n - 1].place();
                if before.0 > b || (before.0 == b && before.1 >= i) {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: the samples of the part {k} are not in the order of the blocks \
                         and of the start vectors, from the sample {n}"
                    )));
                }
            }
            let Some(&count) = part.counts.get(b) else {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the part {k} holds a sample of the block {b}, the input has {} \
                     blocks",
                    part.counts.len()
                )));
            };
            if i >= count {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the part {k} holds the start vector {i} of the block {b}, which \
                     has {count}"
                )));
            }
            let shards = part.shard.count();
            if i % shards != SampleRange::of(b, count, part.shard).first {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the part {k}, the shard {} of {shards}, holds the start vector {i} \
                     of the block {b}, not one of its own",
                    part.shard.index()
                )));
            }
            if !sample.shift().is_finite() {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the part {k} holds a start vector of the block {b} whose Ritz \
                     value is not finite"
                )));
            }
            let found = sample.rows();
            if found.len() != rows {
                return Err(Error::InvalidInput(format!(
                    "{caller}: the part {k} holds {} of the block {b} with {} {} for {rows} \
                     inverse temperatures",
                    words.one,
                    found.len(),
                    words.rows
                )));
            }
            for row in found {
                if row.len() != length {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: the part {k} holds {} of the block {b} with {} of {} numbers \
                         for {counted} {}",
                        words.one,
                        words.row,
                        row.len(),
                        words.per
                    )));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidInput(format!(
                        "{caller}: the part {k} holds {} of the block {b} with {} that is not \
                         finite",
                        words.one, words.row
                    )));
                }
            }
        }
    }
    let counts = parts.first().map(|part| part.counts).unwrap_or(&[]);
    // every block with start vectors: the samples of the parts put in
    // the order of the numbers of the start vectors, each one exactly
    // once; the blocks whose start vectors are not all here named
    // together
    let mut spliced = Vec::new();
    let mut missing = Vec::new();
    for (b, &count) in counts.iter().enumerate() {
        // a block without a state has no start vector to find
        if count == 0 {
            continue;
        }
        let mut merged: Vec<&S> = parts
            .iter()
            .flat_map(|part| part.samples.iter().filter(|sample| sample.place().0 == b))
            .collect();
        merged.sort_by_key(|sample| sample.place().1);
        // Distinct shards and strictly ordered samples rule out duplicates.
        // Only visit as many gaps as the diagnostic will actually name.
        let absent = count - merged.len();
        if absent > 0 {
            let told = if merged.is_empty() {
                ", none of them is here".to_owned()
            } else {
                let mut present = merged.iter().map(|sample| sample.place().1).peekable();
                let numbers: Vec<usize> = (0..count)
                    .filter(|i| present.next_if_eq(i).is_none())
                    .take(if absent <= 16 { absent } else { 1 })
                    .collect();
                if absent <= 16 {
                    format!(", the numbers {numbers:?}")
                } else {
                    format!(", the first is {}", numbers[0])
                }
            };
            missing.push(format!(
                "the block {b} misses {absent} of its {count} start vectors{told}"
            ));
        }
        spliced.push(merged);
    }
    if !missing.is_empty() {
        return Err(Error::InvalidInput(format!(
            "{caller}: the start vectors are not all here: {}",
            missing.join(", ")
        )));
    }
    Ok(spliced)
}
