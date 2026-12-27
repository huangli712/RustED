//
// Project : RustED (风荷)
// File    : src/xray/emission.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : emission from the one-core-hole blocks into the final eigenstates
//           on the Lanczos path of resonant inelastic X-ray scattering
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::Sector;
use crate::operators::Expr;
use crate::xray::core_hole::CoreHolePath;

use crate::xray::core_hole::positions;

/// A final block on the way back: the positions of the states of its
/// sector in the union of the final blocks, and its eigenvectors over
/// those states.
struct FinalBlock {
    /// The positions of the states of the sector in the union of the
    /// final blocks.
    places: Vec<usize>,

    /// The number of eigenstates.
    count: usize,

    /// `vectors[a][f]`: the component on the state `a` of the sector of
    /// the eigenstate `f`, the transform of a projected block applied.
    vectors: Vec<Vec<Complex>>,
}

/// The emission from the hole blocks into the final blocks.
pub(super) struct Emission {
    /// The emission operator from the union of the hole blocks to the
    /// union of the final blocks, sparse.
    operator: Csr,

    /// The final blocks.
    finals: Vec<FinalBlock>,
}

impl Emission {
    /// The emission `d_out` from the union of the hole blocks of the
    /// `path` into the final blocks.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for final blocks sharing a state,
    /// the errors of `Expr::transitions` for an operator that maps a
    /// state of the hole blocks outside the final blocks, and of
    /// `Projection::materialize`.
    pub(super) fn new(path: &CoreHolePath, d_out: &Expr) -> Result<Emission, Error> {
        let (space, holes, blocks) = path.emission_basis();
        let union = Sector::from_sorted(
            space,
            blocks
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        );
        let count: usize = blocks.iter().map(|block| block.basis.sector().len()).sum();
        if union.len() != count {
            return Err(Error::InvalidInput(
                "the final blocks share a state".to_owned(),
            ));
        }
        let operator = d_out
            .transitions(space, holes, &union, 0.0)?
            .to_csr(union.len(), holes.len());
        let mut finals = Vec::with_capacity(blocks.len());
        // the transforms of the final blocks, materialized once
        let transforms: Vec<Option<&DenseMat>> = blocks
            .iter()
            .map(|block| match &block.basis {
                BlockBasis::Fock(_) => Ok(None),
                BlockBasis::Projected(projection) => Ok(Some(projection.materialize()?)),
            })
            .collect::<Result<_, Error>>()?;
        for (block, transform) in blocks.iter().zip(&transforms) {
            let sector = block.basis.sector();
            // the eigenvectors over the states of the sector, the
            // transform of a projected block applied
            let vectors: Vec<Vec<Complex>> = (0..sector.len())
                .map(|a| {
                    (0..block.evals.len())
                        .map(|f| match transform {
                            None => block.evecs.get(a, f),
                            Some(transform) => (0..transform.ncols())
                                .map(|r| transform.get(a, r) * block.evecs.get(r, f))
                                .sum(),
                        })
                        .collect()
                })
                .collect();
            finals.push(FinalBlock {
                places: positions(sector, &union)?,
                count: block.evals.len(),
                vectors,
            });
        }
        Ok(Emission { operator, finals })
    }

    /// `D_out |x>` over the union of the final blocks.
    pub(super) fn back(&self, x: &[Complex]) -> Vec<Complex> {
        self.operator.mat_vec(x)
    }

    /// `<f| D_out |x>` for every final eigenstate `f` of the final block
    /// `r`, `back` being `D_out |x>`.
    pub(super) fn amplitudes(&self, r: usize, back: &[Complex]) -> Vec<Complex> {
        let block = &self.finals[r];
        (0..block.count)
            .map(|f| {
                block
                    .places
                    .iter()
                    .zip(&block.vectors)
                    .map(|(&u, row)| row[f].conj() * back[u])
                    .sum()
            })
            .collect()
    }
}
