//
// Project : RustED (风荷)
// File    : src/realtime/projected_operators.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : projected operator blocks and residuals on the union of their parents
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::blocks::{BlockColumns, BlockLayout};
use crate::error::Error;

use crate::assembly::relative_residual;

/// The blocks of the operator whose sparse matrices from the parents to
/// the union are in `on`, read from the block `q` one basis vector at a
/// time through `on[home of q]`, a column of the union for the states of
/// the parent of `q`: `(p, the block (p, q))` for every block `p` it
/// bridges, the diagonal one alone for `diagonal`, and the largest
/// relative residual of the images of the basis vectors of `q` outside
/// the blocks, `(1 - sum_p T_p T_p^dag) O T_q`, against one and the
/// largest element of an image. An operator leaving the blocks gives a
/// residual above `MAX_IMAGE_RESIDUAL`.
///
/// # Errors
/// Returns the errors of the block transforms.
pub(super) fn read(
    layout: &BlockLayout,
    on: &[Csr],
    q: usize,
    diagonal: bool,
) -> Result<(Vec<(usize, DenseMat)>, f64), Error> {
    let width = layout.block_dim(q);
    let source = BlockColumns::new(&layout.blocks[q])?;
    let mut found = Vec::new();
    for p in (0..layout.len()).filter(|p| !diagonal || *p == q) {
        found.push((p, DenseMat::zeros_shape(layout.block_dim(p), width)));
    }
    let parent = &layout.sectors[layout.homes[q]];
    let mut worst = 0.0_f64;
    for j in 0..width {
        let mut lifted = vec![Complex::ZERO; parent.len()];
        source.column(j, |state, z| {
            if let Some(row) = parent.position(state) {
                lifted[row] = z;
            }
        });
        let image = on[layout.homes[q]].mat_vec(&lifted);
        let mut back = vec![Complex::ZERO; image.len()];
        for (p, block) in &mut found {
            let parent = &layout.parents[*p];
            let states: Vec<_> = parent.iter().map(|&i| image[i]).collect();
            let part = layout.blocks[*p].restrict(&states)?;
            for (i, &z) in part.iter().enumerate() {
                block.set(i, j, z);
            }
            let again = layout.blocks[*p].lift(&part)?;
            for (&i, z) in parent.iter().zip(again) {
                back[i] += z;
            }
        }
        worst = worst.max(relative_residual(image.into_iter().zip(back)));
    }
    Ok((
        found
            .into_iter()
            .filter(|(_, block)| block.as_slice().iter().any(|z| *z != Complex::ZERO))
            .collect(),
        worst,
    ))
}
