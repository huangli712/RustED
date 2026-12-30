//
// Project : RustED (风荷)
// File    : src/greens/kernel.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the kept and Ritz parts of a low-energy Lehmann kernel
//

use std::collections::BTreeMap;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::slice_dotc;

use crate::budget::MemoryUsage;
use crate::diagonalization::PartialBlock;
use crate::error::Error;
use crate::greens::lehmann::BlockPairTerms;
use crate::krylov::LanczosBasis;

use crate::budget::{dense_bytes, ensure};

/// Which image of a kept state supplies the intermediate states.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Branch {
    /// The addition `c^dag |s>`: the kept states of the target block
    /// reached exactly, the remainder by Ritz columns, masked.
    Addition,

    /// The removal `c |s>`: the remainder by Ritz rows, masked, the kept
    /// state an unmasked column.
    Removal,
}

/// One origin shares the exact states and owns a contiguous Ritz range.
struct KernelRow {
    /// The kept state of the row, its index among those of its block.
    origin: usize,

    /// The first Ritz state of the row among the reached.
    start: usize,

    /// The values on the exact states, then those on the Ritz states.
    values: Vec<Complex>,
}

/// Channels sharing the first operator, its target and its Krylov spaces.
pub(super) struct LowKernelBuilder<'a> {
    /// The image resolved.
    branch: Branch,

    /// The exact eigenvectors of the target block, its kept states.
    exact: &'a [Vec<Complex>],

    /// The Ritz energies reached so far, every range those of one origin.
    reached: Vec<f64>,

    /// Per channel, the rows pushed.
    rows: BTreeMap<usize, Vec<KernelRow>>,

    /// Bytes of the compact rows held, replaced by the kernels at `finish`.
    staged: usize,
}

impl<'a> LowKernelBuilder<'a> {
    /// A kept-kept transition occurs only on the addition branch, where
    /// the kernel already receives both thermal weights.
    pub(super) fn new(branch: Branch, target: &'a PartialBlock) -> Self {
        let (exact, reached) = match branch {
            Branch::Addition => (target.evecs.as_slice(), target.evals.clone()),
            Branch::Removal => (&[][..], Vec::new()),
        };
        Self {
            branch,
            exact,
            reached,
            rows: BTreeMap::new(),
            staged: 0,
        }
    }

    /// Form `<v|r><r|w>` on the exact states and the Ritz states of `v`.
    /// The deflated basis is already orthogonal to every kept state.
    ///
    /// # Errors
    /// Returns the errors of `LanczosBasis::eigen` and
    /// `Error::CapacityExceeded` when a compact row beside its basis does
    /// not fit the `budget`.
    pub(super) fn push_row<'b>(
        &mut self,
        origin: usize,
        v: &[Complex],
        partners: impl Iterator<Item = (usize, &'b [Complex])>,
        basis: Option<&LanczosBasis>,
        held: &mut MemoryUsage,
        budget: usize,
    ) -> Result<(), Error> {
        let basis_bytes = basis.map_or(0, |b| dense_bytes(b.basis().len(), v.len(), 1));
        let start = self.reached.len();
        let ritz = if let Some(basis) = basis {
            let (energies, vectors) = basis.eigen()?;
            self.reached.extend_from_slice(energies);
            Some((basis, vectors))
        } else {
            None
        };
        for (channel, w) in partners {
            let mut values = Vec::with_capacity(self.exact.len() + (self.reached.len() - start));
            values.extend(
                self.exact
                    .iter()
                    .map(|r| slice_dotc(r, v).conj() * slice_dotc(r, w)),
            );
            if let Some((basis, vectors)) = ritz {
                let on_basis: Vec<_> = basis.basis().iter().map(|q| slice_dotc(q, w)).collect();
                for j in 0..vectors.ncols() {
                    // For |r_j> = Q V_j, only Q_0 overlaps the start.
                    let left = vectors.get(0, j).scale(basis.norm());
                    let right: Complex = on_basis
                        .iter()
                        .enumerate()
                        .map(|(p, &c)| vectors.get(p, j).conj() * c)
                        .sum();
                    values.push(left * right);
                }
            }
            if values.iter().any(|&z| z != Complex::ZERO) {
                // A compact row survives this basis and the next ones.
                let bytes = dense_bytes(1, values.capacity(), 1);
                held.kept = held.kept.saturating_add(bytes);
                ensure(held.kept.saturating_add(basis_bytes), budget)?;
                self.staged += bytes;
                self.rows.entry(channel).or_default().push(KernelRow {
                    origin,
                    start,
                    values,
                });
            }
        }
        Ok(())
    }

    /// Bill only the nonzero channels, including the padding between
    /// origins, before allocating the dense kernels in their final shape.
    ///
    /// # Errors
    /// Returns `Error::CapacityExceeded` when the dense kernels do not fit
    /// the `budget`.
    pub(super) fn finish(
        self,
        origins: &[f64],
        emin: f64,
        channels: usize,
        held: &mut MemoryUsage,
        budget: usize,
    ) -> Result<Option<BlockPairTerms>, Error> {
        if self.rows.is_empty() {
            return Ok(None);
        }
        let bytes = dense_bytes(origins.len(), self.reached.len(), self.rows.len());
        // Replace this builder's compact charge, keeping the other builders' rows.
        held.kept = (held.kept - self.staged).saturating_add(bytes);
        ensure(held.kept, budget)?;
        let origins: Vec<_> = origins.iter().map(|e| e - emin).collect();
        let reached: Vec<_> = self.reached.iter().map(|e| e - emin).collect();
        let unmasked = vec![false; origins.len()];
        let masked = (0..reached.len()).map(|i| i >= self.exact.len()).collect();
        let (rows, cols, row_masked, col_masked) = match self.branch {
            Branch::Addition => (origins, reached, unmasked, masked),
            Branch::Removal => (reached, origins, masked, unmasked),
        };
        let mut kernels = vec![None; channels];
        for (channel, entries) in self.rows {
            let mut kernel = DenseMat::zeros_shape(rows.len(), cols.len());
            for row in entries {
                for (i, z) in row.values.into_iter().enumerate() {
                    let r = if i < self.exact.len() {
                        i
                    } else {
                        row.start + (i - self.exact.len())
                    };
                    // Removal needs <r|c_a|s><s|c_b^dag|r>, the adjoint
                    // of the image product, with the kept state in a column.
                    match self.branch {
                        Branch::Addition => kernel.set(row.origin, r, z),
                        Branch::Removal => kernel.set(r, row.origin, z.conj()),
                    }
                }
            }
            kernels[channel] = Some(kernel);
        }
        Ok(Some(BlockPairTerms {
            rows,
            cols,
            row_masked,
            col_masked,
            kernels,
        }))
    }
}
