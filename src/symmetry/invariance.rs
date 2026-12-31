//
// Project : RustED (风荷)
// File    : src/symmetry/invariance.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the check that a Hamiltonian leaves every block of
//           a symmetry alone
//

use fir::linalg::DenseMat;

use fir::math::max_abs;

use crate::blocks::BlockBasis;
use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::operators::Expr;

use crate::blocks::check_blocks;

/// Check that the `hamiltonian` leaves every block of the `blocks`
/// alone: a Fock block is mapped onto its own sector, a projected one
/// onto itself, nothing of it outside the block, `(1 - T T^dag) H T`
/// vanishing within `tolerance` times one plus the largest magnitude
/// of the elements of `H`. Blocks of a symmetry the Hamiltonian does not
/// have give a wrong spectrum without a word otherwise.
///
/// # Errors
/// Returns `Error::InvalidInput` for a `tolerance` that is not finite
/// and non-negative, for a block without a state and for a block the
/// Hamiltonian leaves, and the errors of `Expr::transitions`,
/// `Expr::assemble`,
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
    check_blocks(space, blocks, "check_block_invariance")?;
    // the Hamiltonian of a sector, assembled once for its blocks
    let mut assembled: Vec<(Sector, DenseMat)> = Vec::new();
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
        let largest = max_abs(dense.as_slice());
        if image
            .as_slice()
            .iter()
            .zip(inside.as_slice())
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

    use fir::math::max_abs_diff_real;

    use crate::blocks::BlockBasis;
    use crate::hilbert::{Charge, Sector};
    use crate::symmetry::SymmetryMethod;

    use crate::models::hubbard_cluster;
    use crate::symmetry::build_blocks;
    use crate::testing::{hubbard_ring, ring_symmetries, spectrum};

    /// `build_blocks` refuses a combination that is not in the table,
    /// and the invariance check tells a Hamiltonian without the symmetry
    /// from one with it: the ring with one weaker bond has neither the
    /// rotation nor the reflection, and the blocks of the point group no
    /// longer carry its spectrum.
    #[test]
    fn the_invariance_check_tells_a_symmetry_breaker() {
        let model = hubbard_ring(4, 1.0, 4.0, 2.0);
        let symmetries = ring_symmetries(&model, 4);
        let err = build_blocks(
            &model.space,
            &model.hamiltonian,
            &symmetries,
            &[
                SymmetryMethod::Su2,
                SymmetryMethod::Translation,
                SymmetryMethod::DihedralGroup,
            ],
        )
        .expect_err("not in the table");
        assert!(
            err.to_string().ends_with("fall back to [Su2, Translation]"),
            "{err}"
        );
        let methods = [SymmetryMethod::Numbers, SymmetryMethod::DihedralGroup];
        let blocks =
            build_blocks(&model.space, &model.hamiltonian, &symmetries, &methods).expect("blocks");
        check_block_invariance(&model.space, &model.hamiltonian, &blocks, 1e-12)
            .expect("the ring has the point group");
        // a block without a state, by its position
        let void = BlockBasis::Fock(
            Sector::new(
                &model.space,
                &[Charge::NFermion(model.space.n_factors() + 1)],
            )
            .expect("sector"),
        );
        assert!(void.is_empty());
        let err = check_block_invariance(
            &model.space,
            &model.hamiltonian,
            &[blocks[0].clone(), void],
            1e-12,
        )
        .expect_err("an empty block");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "check_block_invariance: the block 1 holds no state"),
            "{err:?}"
        );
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
        let gap = max_abs_diff_real(&joined, &whole);
        assert!(gap > 1e-6, "the blocks carry the spectrum: {gap}");
    }
}
