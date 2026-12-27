//
// Project : RustED (风荷)
// File    : src/greens/lehmann_full.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the construction of the single-particle Lehmann representation
//           from the thermal state
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::error::Error;
use crate::greens::lehmann::{BlockPair, LehmannOpts, SingleParticleGreen};
use crate::operators::{Elem, Expr};
use crate::thermal::ThermalState;

use crate::budget::{dense, ensure};
use crate::greens::lehmann::{index_channels, kept};
use crate::spectral::{forward, leading, shifted_energies};

/// The elementwise product `a_ij conj(b_ij)`.
fn hadamard_conj(a: &DenseMat, b: &DenseMat) -> DenseMat {
    let mut out = DenseMat::zeros_shape(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(i, j, a.get(i, j) * b.get(i, j).conj());
        }
    }
    out
}

/// The single-particle Lehmann representation of the thermal state
/// `ts` on the channels of `opts`:
/// `G_ab(tau) = -(1/Z_shift) sum_{mn} e^{-(beta - tau)(E_m - E_min)}
/// e^{-tau (E_n - E_min)} <m|c_a|n><n|c^dag_b|m>`.
///
/// The kernels are billed before they are built, by the pairs of
/// blocks both operators of a channel connect; a channel keeps no
/// kernel on a pair of blocks without both of its links there or with
/// a kernel that vanishes on it.
///
/// # Errors
/// Returns `Error::InvalidInput` for a channel naming a mode that is
/// not a fermion or a missing addition or removal image,
/// `Error::CapacityExceeded` when the kernels need more
/// than the budget of `opts`, and the errors of `Diagonalized::connect`.
pub fn lehmann_single(ts: &ThermalState, opts: LehmannOpts) -> Result<SingleParticleGreen, Error> {
    let diag = ts.diagonalized();
    let (modes, channels) = index_channels("lehmann_single", &diag.space, &opts.channels)?;
    let ops: Vec<Expr> = modes
        .iter()
        .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
        .collect();

    // Annihilation links determine the matrix elements in both directions,
    // but cannot reveal missing creation targets in a restricted space.
    let dimension: usize = diag.blocks().iter().map(|block| block.basis.len()).sum();
    let additions =
        (dimension != diag.space.dim()).then(|| ops.iter().map(Expr::dagger).collect::<Vec<_>>());

    // The kernels of the channels, and the links of the block that
    // takes most of them.
    let mut kernels = 0usize;
    let mut transient = 0usize;
    for (source, block) in diag.blocks().iter().enumerate() {
        if let Some(additions) = &additions {
            diag.connected(source, additions, 0.0)?;
        }
        let connected = diag.connected(source, &ops, 0.0)?;
        let bytes: Vec<Vec<usize>> = connected
            .iter()
            .map(|targets| {
                targets
                    .iter()
                    .map(|&target| dense(diag.blocks()[target].basis.len(), block.basis.len(), 1))
                    .collect()
            })
            .collect();
        for (a, b) in &channels {
            for (target, bytes) in connected[*a].iter().zip(&bytes[*a]) {
                if connected[*b].contains(target) {
                    kernels = kernels.saturating_add(*bytes);
                }
            }
        }
        let of_block: usize = bytes.iter().flatten().sum();
        transient = transient.max(of_block);
    }
    ensure(kernels.saturating_add(transient), opts.budget)?;

    let mut pairs = Vec::new();
    for source in 0..diag.blocks().len() {
        let (targets, links) = forward(diag, &ops, source)?;
        for target in targets {
            let link = |mode: usize| leading(&links[mode], target);
            // the kernel of a channel, kept with a non-zero element only
            let kernel = |a: usize, b: usize| match (link(a), link(b)) {
                (Some(left), Some(right)) => kept(hadamard_conj(left, right)),
                _ => None,
            };
            let kernels: Vec<Option<DenseMat>> =
                channels.iter().map(|&(a, b)| kernel(a, b)).collect();
            // a pair no channel connects is left out
            if kernels.iter().all(Option::is_none) {
                continue;
            }
            pairs.push(BlockPair {
                rows: shifted_energies(diag, target),
                cols: shifted_energies(diag, source),
                row_masked: ts.mask(target).to_vec(),
                col_masked: ts.mask(source).to_vec(),
                kernels,
            });
        }
    }
    Ok(SingleParticleGreen {
        beta: ts.beta(),
        z_shift: ts.shifted_partition_function(),
        modes,
        channels,
        pairs,
    })
}
