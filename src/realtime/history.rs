//
// Project : RustED (风荷)
// File    : src/realtime/history.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the two-time history of the stored Heisenberg operators
//           and the bytes it takes
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::blocks::BlockLayout;
use crate::dense::MatrixExt;
use crate::error::Error;

use crate::budget::{dense_bytes, ensure};

/// The stored Heisenberg operators: `stored[op][n][pair]`.
pub(super) type Stored = Vec<Vec<Vec<Option<DenseMat>>>>;

/// The Heisenberg operators under construction: the blocks found to
/// connect the pairs of blocks, per tracked operator and time.
pub(super) struct History {
    /// The connected pairs of blocks `(rows block, cols block)`, in
    /// order of discovery.
    pairs: Vec<(usize, usize)>,

    /// `found[op][n][pair]`: the block of the pair at `t_n`, rotated
    /// to the eigenbasis of the initial Hamiltonian.
    found: Stored,

    /// Bytes of the stored blocks.
    bytes: usize,

    /// Budget of the stored blocks.
    limit: usize,
}

impl History {
    /// The empty history of `n_ops` tracked operators on `nsteps + 1`
    /// times with the budget `limit`.
    pub(super) fn new(n_ops: usize, nsteps: usize, limit: usize) -> History {
        History {
            pairs: Vec::new(),
            found: vec![vec![Vec::new(); nsteps + 1]; n_ops],
            bytes: 0,
            limit,
        }
    }

    /// Store the block `(p, q)` of the tracked operator `op` at `t_n`.
    pub(super) fn store(
        &mut self,
        op: usize,
        n: usize,
        p: usize,
        q: usize,
        part: DenseMat,
    ) -> Result<(), Error> {
        let k = match self.pairs.iter().position(|&x| x == (p, q)) {
            Some(k) => k,
            None => {
                self.pairs.push((p, q));
                for blocks in &mut self.found {
                    for row in blocks.iter_mut().filter(|row| !row.is_empty()) {
                        row.push(None);
                    }
                }
                self.pairs.len() - 1
            }
        };
        self.bytes += dense_bytes(part.nrows(), part.ncols(), 1);
        ensure(self.bytes, self.limit)?;
        let row = &mut self.found[op][n];
        row.resize(self.pairs.len(), None);
        row[k] = Some(part);
        Ok(())
    }

    /// Store the non-vanishing blocks of `a`, the tracked operator
    /// `op` at `t_n` on the union of the blocks, already in the
    /// eigenbasis of the initial Hamiltonian.
    pub(super) fn push_dense(
        &mut self,
        op: usize,
        n: usize,
        a: &DenseMat,
        layout: &BlockLayout,
    ) -> Result<(), Error> {
        for (p, rows) in layout.parents.iter().enumerate() {
            for (q, cols) in layout.parents.iter().enumerate() {
                let mut part = DenseMat::zeros_shape(rows.len(), cols.len());
                for (i, &row) in rows.iter().enumerate() {
                    for (j, &col) in cols.iter().enumerate() {
                        part.set(i, j, a.get(row, col));
                    }
                }
                if part.as_slice().iter().all(|z| *z == Complex::ZERO) {
                    continue;
                }
                self.store(op, n, p, q, part)?;
            }
        }
        Ok(())
    }

    /// Store the blocks of the tracked operator `op` at `t_n` between
    /// the pairs of its `pattern`, `X_p^dag c_pq X_q`, `blocks` the block
    /// `c_pq` of every pair at time zero: `X` is the cumulative
    /// propagator taken to the eigenbasis of the initial Hamiltonian,
    /// so the blocks need no rotation.
    pub(super) fn push_blocks(
        &mut self,
        op: usize,
        n: usize,
        pattern: &[(usize, usize)],
        blocks: &[DenseMat],
        x: &[DenseMat],
    ) -> Result<(), Error> {
        for (&(p, q), block) in pattern.iter().zip(blocks) {
            let part = x[p].adjoint().matmul(block).matmul(&x[q]);
            self.store(op, n, p, q, part)?;
        }
        Ok(())
    }

    /// The connected pairs, the stored blocks and their bytes.
    pub(super) fn finish(self) -> (Vec<(usize, usize)>, Stored, usize) {
        let pairs = self.pairs;
        let mut found = self.found;
        for blocks in &mut found {
            for row in blocks.iter_mut() {
                row.resize(pairs.len(), None);
            }
        }
        (pairs, found, self.bytes)
    }
}

/// The bytes of the history of a two-time evolution of `nsteps` steps
/// on the pairs of connected blocks `(D_to, D_from)`: the rectangular
/// block of every pair is stored at each of the `nsteps + 1` times,
/// `(nsteps + 1) sum D_to D_from 16`.
pub(super) fn history_bytes(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    pairs
        .iter()
        .map(|&(to, from)| dense_bytes(to, from, 1))
        .fold(0, usize::saturating_add)
        .saturating_mul(nsteps.saturating_add(1))
}

/// The bytes of a two-time evolution of `nsteps` steps on the pairs
/// of connected blocks `(D_to, D_from)` bridged by the tracked
/// operators, one pair per bridged block and operator: its history and
/// the four working matrices of the order `D_max` of the largest
/// block, `(nsteps + 1) sum D_to D_from 16 + 4 D_max^2 16`. One block
/// of `D = 512` on `N_t = 300` steps takes `1,279,262,720` bytes,
/// below the accepted peak of 1.24 GiB.
pub(super) fn two_time_bytes(pairs: &[(usize, usize)], nsteps: usize) -> usize {
    let largest = pairs
        .iter()
        .flat_map(|&(to, from)| [to, from])
        .max()
        .unwrap_or(0);
    history_bytes(pairs, nsteps).saturating_add(dense_bytes(largest, largest, 4))
}
