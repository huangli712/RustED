//
// Project : RustED (风荷)
// File    : src/realtime/lift.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the lift of a projected block to its parent sector and the
//           operator blocks read on the projected blocks
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::assembly::Action;
use crate::error::Error;
use crate::hilbert::Space;
use crate::realtime::kernel::Layout;

use crate::realtime::kernel::nothing;

/// The lift and the restriction of the blocks of a layout, through which
/// an operator is read between them from its action on the union.
pub(super) struct Lift<'a> {
    /// The zero operator on every block, which carries the lift and the
    /// restriction of the basis of its block.
    actions: Vec<Action<'a>>,
}

impl<'a> Lift<'a> {
    /// The lift and the restriction of the blocks of the `layout`.
    ///
    /// # Errors
    /// Returns the errors of `Action::on_block` for the zero operator.
    pub(super) fn new(space: &Space, layout: &'a Layout) -> Result<Lift<'a>, Error> {
        let actions = layout
            .blocks
            .iter()
            .map(|block| Action::on_block(space, nothing(), block, false))
            .collect::<Result<_, Error>>()?;
        Ok(Lift { actions })
    }

    /// The vector `x` of the block `p` lifted to the states of its
    /// parent.
    ///
    /// # Errors
    /// Returns the errors of `Action::lift`.
    pub(super) fn lift(&self, p: usize, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.actions[p].lift(x)
    }

    /// The vector `z` of the states of the parent of the block `p`
    /// restricted to the block.
    ///
    /// # Errors
    /// Returns the errors of `Action::restrict`.
    pub(super) fn restrict(&self, p: usize, z: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.actions[p].restrict(z)
    }
}

/// The blocks of the operator whose sparse matrices from the parents to
/// the union are in `on`, read from the block `q` one basis vector at a
/// time through `on[home of q]`, a column of the union for the states of
/// the parent of `q`: `(p, the block (p, q))` for every block `p` it
/// bridges, the diagonal one alone for `diagonal`, and the largest
/// relative residual of the images of the basis vectors of `q` outside
/// the blocks, `(1 - sum_p T_p T_p^dag) O T_q`, against one and the
/// largest element of an image. An operator leaving the blocks gives a
/// residual above `LEFT`.
///
/// # Errors
/// Returns the errors of `Lift::lift` and `Lift::restrict`.
pub(super) fn read(
    layout: &Layout,
    lift: &Lift<'_>,
    on: &[Csr],
    q: usize,
    diagonal: bool,
) -> Result<(Vec<(usize, DenseMat)>, f64), Error> {
    let width = layout.block_dim(q);
    let mut found: Vec<(usize, DenseMat)> = (0..layout.len())
        .filter(|p| !diagonal || *p == q)
        .map(|p| (p, DenseMat::zeros_shape(layout.block_dim(p), width)))
        .collect();
    let mut worst = 0.0_f64;
    for j in 0..width {
        let mut unit = vec![Complex::ZERO; width];
        unit[j] = Complex::ONE;
        // the image on the union of a basis vector of `q`
        let lifted = lift.lift(q, &unit)?;
        let image = on[layout.homes[q]].mat_vec(&lifted);
        // what of the image lies in no block
        let mut back = vec![Complex::ZERO; image.len()];
        for (p, block) in found.iter_mut() {
            let states: Vec<Complex> = layout.parents[*p]
                .iter()
                .map(|&position| image[position])
                .collect();
            let part = lift.restrict(*p, &states)?;
            for (i, &z) in part.iter().enumerate() {
                block.set(i, j, z);
            }
            let again = lift.lift(*p, &part)?;
            for (&position, &z) in layout.parents[*p].iter().zip(&again) {
                back[position] += z;
            }
        }
        let largest = image.iter().fold(0.0_f64, |most, z| most.max(z.abs()));
        let residual = image
            .iter()
            .zip(&back)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        worst = worst.max(residual / (1.0 + largest));
    }
    Ok((
        found
            .into_iter()
            .filter(|(_, block)| block.as_slice().iter().any(|z| *z != Complex::ZERO))
            .collect(),
        worst,
    ))
}
