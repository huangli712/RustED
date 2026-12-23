//
// Project : RustED (风荷)
// File    : src/parallel.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the parallel loops over the indices, the chunks and the items
//           on the threads of the machine
//

#[cfg(feature = "parallel")]
use std::sync::Mutex;

#[cfg(feature = "parallel")]
use fir::parallel::for_chunks;

#[cfg(feature = "parallel")]
use crate::error::Error;

/// The threads a parallel loop may use.
#[cfg(feature = "parallel")]
pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// `each(i)` over `0..count`, in their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_map<T: Send>(count: usize, each: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    let threads = threads();
    if threads == 1 {
        return (0..count).map(each).collect();
    }
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for_chunks(threads, &mut out, |first, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            *slot = Some(each(first + k));
        }
    });
    out.into_iter()
        .map(|slot| slot.expect("every index is mapped"))
        .collect()
}

/// `each(index, chunk)` over the chunks of `width` elements of `t`, in
/// their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_chunks<T: Send>(
    t: &mut [T],
    width: usize,
    each: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let threads = threads();
    if threads == 1 {
        for (index, chunk) in t.chunks_mut(width).enumerate() {
            each(index, chunk);
        }
        return;
    }
    let mut chunks: Vec<&mut [T]> = t.chunks_mut(width).collect();
    for_chunks(threads, &mut chunks, |first, part| {
        for (k, chunk) in part.iter_mut().enumerate() {
            each(first + k, chunk);
        }
    });
}

/// `each(i, items[i])` over the `items`, the items handed over to their
/// closures on `threads` threads: the results in the order of the items.
#[cfg(feature = "parallel")]
fn drain<I: Send, T: Send>(
    threads: usize,
    items: Vec<I>,
    each: impl Fn(usize, I) -> T + Sync + Send,
) -> Vec<T> {
    if threads == 1 {
        return items
            .into_iter()
            .enumerate()
            .map(|(i, item)| each(i, item))
            .collect();
    }
    let count = items.len();
    let items = Mutex::new(items.into_iter().map(Some).collect::<Vec<_>>());
    let mut out: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for_chunks(threads, &mut out, |first, chunk| {
        for (k, slot) in chunk.iter_mut().enumerate() {
            let i = first + k;
            let item = items.lock().expect("the items are at hand")[i]
                .take()
                .expect("every item is handed over once");
            *slot = Some(each(i, item));
        }
    });
    out.into_iter()
        .map(|slot| slot.expect("every item gives its result"))
        .collect()
}

/// `each(i, items[i])` over the `items`, the results in their order.
#[cfg(feature = "parallel")]
pub(crate) fn par_drain<I: Send, T: Send>(
    items: Vec<I>,
    each: impl Fn(usize, I) -> T + Sync + Send,
) -> Vec<T> {
    drain(threads(), items, each)
}

/// `each(i, items[i])` over the `items`, `threads` of them at a time:
/// the results in their order, or the failure of the first failing item.
#[cfg(feature = "parallel")]
pub(crate) fn try_par_drain<I: Send, T: Send>(
    threads: usize,
    items: Vec<I>,
    each: impl Fn(usize, I) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    drain(threads, items, each).into_iter().collect()
}
