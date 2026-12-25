//
// Project : RustED (风荷)
// File    : src/greens/single.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the construction of the single-particle Lehmann representation
//           from the thermal state
//

use std::collections::BTreeSet;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::basis::{Factor, FactorId};
use crate::error::Error;
use crate::greens::lehmann::SingleParticleGreen;
use crate::greens::types::{LehmannOpts, Pair};
use crate::ops::{Elem, Expr};
use crate::thermal::ThermalState;

use crate::budget::{dense, ensure};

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

/// The `matrix` when it holds a non-zero element, `None` otherwise: a
/// kernel of zeros is not kept.
pub(super) fn kept(matrix: DenseMat) -> Option<DenseMat> {
    (!matrix.as_slice().iter().all(|z| *z == Complex::ZERO)).then_some(matrix)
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
/// not a fermion, `Error::CapacityExceeded` when the kernels need more
/// than the budget of `opts`, and the errors of `Diagonalized::connect`.
pub fn lehmann_single(ts: &ThermalState, opts: LehmannOpts) -> Result<SingleParticleGreen, Error> {
    let diag = ts.diagonalized();
    let mut modes: Vec<FactorId> = Vec::new();
    for (a, b) in &opts.channels {
        for id in [*a, *b] {
            // the representation is fermionic: its Matsubara transform and
            // its time ordering are those of the fermions
            if id.index() >= diag.space.n_factors()
                || !matches!(diag.space.factor(id), Factor::Fermion { .. })
            {
                return Err(Error::InvalidInput(format!(
                    "lehmann_single: the mode {} is not a fermion",
                    id.index()
                )));
            }
            if !modes.contains(&id) {
                modes.push(id);
            }
        }
    }
    let index = |id: FactorId| modes.iter().position(|m| *m == id).expect("a listed mode");
    let channels: Vec<(usize, usize)> = opts
        .channels
        .iter()
        .map(|(a, b)| (index(*a), index(*b)))
        .collect();
    let ops: Vec<Expr> = modes
        .iter()
        .map(|id| Expr::new(Complex::ONE, vec![Elem::Annihilate(*id)]))
        .collect();

    // The kernels of the channels, and the links of the block that
    // takes most of them.
    let mut kernels = 0usize;
    let mut transient = 0usize;
    for (source, block) in diag.blocks().iter().enumerate() {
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
    for (source, block) in diag.blocks().iter().enumerate() {
        let mut links: Vec<Vec<(usize, DenseMat)>> = Vec::new();
        for op in &ops {
            links.push(diag.connect(op, source, 0.0)?);
        }
        let targets: BTreeSet<usize> = links.iter().flatten().map(|(j, _)| *j).collect();
        for target in targets {
            // the link of an operator to the target block, `None` without
            // one: the links are used where they are
            let link = |mode: usize| {
                links[mode]
                    .iter()
                    .find(|(j, _)| *j == target)
                    .map(|(_, m)| m)
            };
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
            pairs.push(Pair {
                rows: diag.blocks()[target]
                    .evals
                    .iter()
                    .map(|e| e - diag.emin)
                    .collect(),
                cols: block.evals.iter().map(|e| e - diag.emin).collect(),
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
