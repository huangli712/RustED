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
pub(crate) fn check_distinct<S>(caller: &str, parts: &[ShardView<'_, '_, S>]) -> Result<(), Error> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A start vector as the tests keep it: its place and two rows of
    /// one number, the Ritz shift.
    #[derive(Clone, Debug)]
    struct Sample {
        b: usize,
        i: usize,
        shift: f64,
        rows: Vec<Vec<f64>>,
    }

    impl Sample {
        fn new(b: usize, i: usize) -> Self {
            Sample {
                b,
                i,
                shift: 0.0,
                rows: vec![vec![1.0], vec![2.0]],
            }
        }
    }

    impl Kept for Sample {
        fn place(&self) -> (usize, usize) {
            (self.b, self.i)
        }

        fn shift(&self) -> f64 {
            self.shift
        }

        fn rows(&self) -> &[Vec<f64>] {
            &self.rows
        }
    }

    const WORDS: ShardLabels = ShardLabels {
        one: "a start vector",
        rows: "rows",
        row: "a row",
        per: "frequencies",
    };

    /// Spliced: every block with its start vectors in the order of the
    /// numbers, the blocks with none left out.
    #[test]
    fn the_parts_splice_into_the_blocks() {
        static COUNTS: [usize; 2] = [3, 2];
        let even = vec![Sample::new(0, 0), Sample::new(0, 2), Sample::new(1, 1)];
        let odd = vec![Sample::new(0, 1), Sample::new(1, 0)];
        let parts = [
            ShardView {
                shard: Shard::new(0, 2),
                counts: &COUNTS,
                samples: &even,
            },
            ShardView {
                shard: Shard::new(1, 2),
                counts: &COUNTS,
                samples: &odd,
            },
        ];
        let spliced = splice("merge", WORDS, &parts, 2, 1, 4).expect("splice");
        assert_eq!(spliced.len(), 2);
        let places: Vec<Vec<(usize, usize)>> = spliced
            .iter()
            .map(|block| block.iter().map(|s| s.place()).collect())
            .collect();
        assert_eq!(
            places,
            vec![vec![(0, 0), (0, 1), (0, 2)], vec![(1, 0), (1, 1)]]
        );
    }

    /// A block without start vectors is left out of the splice: the
    /// block `0` has none, the blocks `1` and `2` one each.
    #[test]
    fn a_block_without_start_vectors_is_skipped() {
        static COUNTS: [usize; 3] = [0, 1, 1];
        let samples = vec![Sample::new(1, 0), Sample::new(2, 0)];
        let parts = vec![ShardView {
            shard: Shard::new(0, 1),
            counts: &COUNTS,
            samples: &samples,
        }];
        let spliced = splice("merge", WORDS, &parts, 2, 1, 4).expect("splice");
        assert_eq!(spliced.len(), 2);
        assert_eq!(spliced[0][0].place(), (1, 0));
        assert_eq!(spliced[1][0].place(), (2, 0));
    }

    /// Every refusal names its reason.
    #[test]
    fn the_refusals_name_their_reason() {
        static COUNTS: [usize; 2] = [3, 2];
        // the samples of a single part live as long as its view
        macro_rules! refused {
            ($shard:expr, $samples:expr) => {{
                let samples: Vec<Sample> = $samples;
                let parts = [ShardView {
                    shard: $shard,
                    counts: &COUNTS,
                    samples: &samples,
                }];
                splice("merge", WORDS, &parts, 2, 1, 4)
                    .expect_err("refused")
                    .to_string()
            }};
        }
        // out of the order of the blocks and of the start vectors
        let message = refused!(Shard::new(0, 1), vec![Sample::new(0, 2), Sample::new(0, 0)]);
        assert!(
            message.contains("not in the order of the blocks"),
            "{message}"
        );
        // a block the input does not have
        let message = refused!(Shard::new(0, 1), vec![Sample::new(5, 0)]);
        assert!(message.contains("the input has 2 blocks"), "{message}");
        // a start vector the block does not have
        let message = refused!(Shard::new(0, 1), vec![Sample::new(0, 3)]);
        assert!(message.contains("which has 3"), "{message}");
        // a start vector of another shard
        let message = refused!(Shard::new(0, 2), vec![Sample::new(0, 1)]);
        assert!(message.contains("not one of its own"), "{message}");
        // a Ritz value that is not finite
        let mut s = Sample::new(0, 0);
        s.shift = f64::NAN;
        let message = refused!(Shard::new(0, 1), vec![s]);
        assert!(message.contains("Ritz value is not finite"), "{message}");
        // the wrong number of rows, of numbers, or a number not finite
        let mut s = Sample::new(0, 0);
        s.rows = vec![vec![1.0]];
        let message = refused!(Shard::new(0, 1), vec![s]);
        assert!(message.contains("with 1 rows for 2"), "{message}");
        let mut s = Sample::new(0, 0);
        s.rows = vec![vec![1.0, 2.0], vec![1.0]];
        let message = refused!(Shard::new(0, 1), vec![s]);
        assert!(message.contains("with a row of 2 numbers"), "{message}");
        let mut s = Sample::new(0, 0);
        s.rows = vec![vec![f64::INFINITY], vec![2.0]];
        let message = refused!(Shard::new(0, 1), vec![s]);
        assert!(message.contains("a row that is not finite"), "{message}");
        // start vectors missing: named together
        let message = refused!(Shard::new(0, 1), vec![Sample::new(0, 0)]);
        assert!(
            message.contains("the start vectors are not all here")
                && message
                    .contains("the block 0 misses 2 of its 3 start vectors, the numbers [1, 2]")
                && message
                    .contains("the block 1 misses 2 of its 2 start vectors, none of them is here"),
            "{message}"
        );
    }

    /// A shard that comes twice is refused, the second one named.
    #[test]
    fn a_shard_twice_is_refused() {
        let counts = [1usize];
        let samples = vec![Sample::new(0, 0)];
        let parts = vec![
            ShardView {
                shard: Shard::new(0, 2),
                counts: &counts,
                samples: &samples,
            },
            ShardView {
                shard: Shard::new(0, 2),
                counts: &counts,
                samples: &samples,
            },
        ];
        let message = check_distinct("merge", &parts)
            .expect_err("refused")
            .to_string();
        assert!(
            message.contains("the part 1 is the shard 0 of 2 a second time"),
            "{message}"
        );
    }
}
