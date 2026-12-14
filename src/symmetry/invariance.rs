//
// Project : RustED (风荷)
// File    : src/symmetry/invariance.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the check that a Hamiltonian leaves every block of
//           a symmetry alone
//

use crate::basis::{Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::ops::Expr;

/// Check that the `hamiltonian` leaves every block of the `blocks`
/// alone: a Fock block is mapped onto its own sector, a projected one
/// onto itself, nothing of it outside the block, `(1 - T T^dag) H T`
/// vanishing within `tolerance` times one plus the largest magnitude
/// of the elements of `H`. Blocks of a symmetry the Hamiltonian does not
/// have give a wrong spectrum without a word otherwise.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `tolerance` that is not finite
/// and non-negative and for a block the Hamiltonian leaves, and the
/// errors of `Expr::transitions`, `Expr::assemble`,
/// `Expr::assemble_projected` and `Projection::materialize`.
pub fn check_block_invariance(
    space: &Space,
    hamiltonian: &Expr,
    blocks: &[BlockBasis],
    tolerance: f64,
) -> Result<(), Error> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(Error::InvalidInput(
            "check_block_invariance: tolerance must be finite and non-negative".to_owned(),
        ));
    }
    // the Hamiltonian of a sector, assembled once for its blocks
    let mut assembled: Vec<(Sector, Matrix)> = Vec::new();
    for block in blocks {
        let sector = block.sector();
        // the terms map the states of a Fock block onto its sector
        hamiltonian.transitions(space, sector, sector, 0.0)?;
        let projection = match block {
            BlockBasis::Projected(projection) => projection,
            BlockBasis::Fock(_) => continue,
        };
        let position = match assembled.iter().position(|(done, _)| done == sector) {
            Some(position) => position,
            None => {
                let dense = hamiltonian.assemble(space, sector, sector, 0.0)?;
                assembled.push((sector.clone(), dense));
                assembled.len() - 1
            }
        };
        let dense = &assembled[position].1;
        let transform = projection.materialize()?;
        let image = dense.matmul(transform);
        let inside = transform.matmul(&transform.adjoint().matmul(&image));
        let largest = dense.raw().iter().map(|z| z.abs()).fold(0.0, f64::max);
        if image
            .raw()
            .iter()
            .zip(inside.raw())
            .any(|(a, b)| (*a - *b).abs() > tolerance * (1.0 + largest))
        {
            return Err(Error::InvalidInput(format!(
                "check_block_invariance: the Hamiltonian leaves the block of {} states of a sector of {}",
                transform.ncols(),
                sector.len()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{FactorId, Sector, Spin};
    use crate::blocks::BlockBasis;
    use crate::diagonalization::{DiagOpts, Diagonalized};
    use crate::models::Model;

    use crate::diagonalization::diagonalize;
    use crate::models::hubbard_cluster;
    use crate::symmetry::spin_inversion;
    use crate::symmetry::{Symmetries, SymmetryMethod};

    use crate::symmetry::build_blocks;

    /// A ring of `sites` Hubbard sites with the nearest-neighbour
    /// hopping `t`, the interaction `u` and the chemical potential
    /// `mu`; the spin-orbital `(i, sigma)` is the mode `2 i + sigma`.
    fn ring(sites: usize, t: f64, u: f64, mu: f64) -> Model {
        let eps = vec![0.0; sites];
        let interactions = vec![u; sites];
        let bonds: Vec<(usize, usize, f64)> = (0..sites).map(|i| (i, (i + 1) % sites, t)).collect();
        hubbard_cluster(sites, &eps, &bonds, &interactions, mu).expect("ring")
    }

    /// The symmetries of a Hubbard ring.
    fn symmetries_of(model: &Model) -> Symmetries {
        let sites = model.space.n_factors() / 2;
        let pairs: Vec<(FactorId, FactorId)> = (0..sites)
            .map(|site| (model.mode(site, Spin::Up), model.mode(site, Spin::Down)))
            .collect();
        let rotation: Vec<FactorId> = (0..sites)
            .flat_map(|i| {
                let next = (i + 1) % sites;
                [2 * next, 2 * next + 1]
            })
            .map(FactorId::new)
            .collect();
        let reflection: Vec<FactorId> = (0..sites)
            .flat_map(|i| {
                let back = (sites - i) % sites;
                [2 * back, 2 * back + 1]
            })
            .map(FactorId::new)
            .collect();
        Symmetries {
            involution: spin_inversion(&pairs),
            pairs,
            rotation,
            reflection,
        }
    }

    /// The sorted eigenvalues of the Hamiltonian of the `model` on the
    /// `blocks`.
    fn spectrum(model: &Model, blocks: &[BlockBasis]) -> Vec<f64> {
        let diagonalized: Diagonalized = diagonalize(
            &model.hamiltonian,
            &model.space,
            blocks,
            &DiagOpts::default(),
        )
        .expect("diagonalize");
        let mut all: Vec<f64> = diagonalized
            .blocks()
            .iter()
            .flat_map(|block| block.evals.iter().copied())
            .collect();
        all.sort_by(f64::total_cmp);
        all
    }
    /// `build_blocks` refuses a combination that is not in the table,
    /// and the invariance check tells a Hamiltonian without the symmetry
    /// from one with it: the ring with one weaker bond has neither the
    /// rotation nor the reflection, and the blocks of the point group no
    /// longer carry its spectrum.
    #[test]
    fn the_executor_and_the_invariance_check() {
        let model = ring(4, 1.0, 4.0, 2.0);
        let symmetries = symmetries_of(&model);
        let err = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[SymmetryMethod::Su2, SymmetryMethod::Involution],
        )
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Involution]"),
            "{err}"
        );
        let methods = [SymmetryMethod::Numbers, SymmetryMethod::PointGroup];
        let blocks =
            build_blocks(&model.space, &model.hamiltonian, &symmetries, &methods).expect("blocks");
        check_block_invariance(&model.space, &model.hamiltonian, &blocks, 1e-12)
            .expect("the ring has the point group");
        let eps = vec![0.0; 4];
        let interactions = vec![4.0; 4];
        let bonds = vec![(0, 1, 0.6), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];
        let broken = hubbard_cluster(4, &eps, &bonds, &interactions, 2.0).expect("cluster");
        let blocks = build_blocks(&broken.space, &broken.hamiltonian, &symmetries, &methods)
            .expect("blocks");
        let err = check_block_invariance(&broken.space, &broken.hamiltonian, &blocks, 1e-12)
            .expect_err("a broken symmetry");
        assert!(matches!(err, Error::InvalidInput(_)), "{err:?}");
        let joined = spectrum(&broken, &blocks);
        let whole = spectrum(
            &broken,
            &[BlockBasis::Fock(
                Sector::new(&broken.space, &[]).expect("sector"),
            )],
        );
        assert_eq!(joined.len(), 256);
        let gap = joined
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(gap > 1e-6, "the blocks carry the spectrum: {gap}");
    }
}
