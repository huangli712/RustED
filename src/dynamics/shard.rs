//
// Project : RustED
// File    : src/dynamics/shard.rs
// Purpose : the manifest and sampled spectra of a thermal shard
//

use fir::parallel::Shard;

use crate::blocks::BlockBasis;
use crate::dynamics::DynamicsTerminator;
use crate::dynamics::sample::IndexedSpectrum;
use crate::lineshape::Broadening;

/// One shard of `dynamics_thermal_part`, with the sampling and spectral
/// settings of the full trace. `dynamics_merge` checks these settings and
/// the coverage of the block manifest. The caller must use the same
/// Hamiltonian and operator pair for every shard.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsPart {
    pub(super) shard: Shard,
    pub(super) betas: Vec<f64>,
    pub(super) omega: Vec<f64>,
    pub(super) seed: u64,
    pub(super) krylov: usize,
    pub(super) budget: usize,
    pub(super) broadening: Broadening,
    pub(super) terminator: DynamicsTerminator,
    pub(super) blocks: Vec<BlockManifest>,
    pub(super) samples: Vec<IndexedSpectrum>,
}

/// The dimension and sample count of a block of the complete trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockManifest {
    pub(super) dim: usize,
    pub(super) count: usize,
}

/// Every block of the input as a part names it.
pub(super) fn manifest_of(blocks: &[BlockBasis], samples: usize) -> Vec<BlockManifest> {
    blocks
        .iter()
        .map(|basis| BlockManifest {
            dim: basis.len(),
            count: samples,
        })
        .collect()
}
