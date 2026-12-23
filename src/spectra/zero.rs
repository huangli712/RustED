//
// Project : RustED (风荷)
// File    : src/spectra/zero.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function in the ground level of a
//           Hamiltonian
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::Expr;
use crate::sampling::{Call, Dynamics, DynamicsZeroOpts, Engine, Limits, SampleEstimate};

use crate::blocks::check_blocks;
use crate::diagonalization::diagonalize_lowest;
use crate::sampling::{
    check_broadening, check_frequency, check_krylov, check_whole, start_spectra,
};

/// Two eigenvalues of one level when they differ by at most this many
/// times `1 + |E|`: the ground multiplet of `dynamics_zero`.
const DEGENERACY: f64 = 1e-8;

/// The dynamical correlation function of the operators `a` and `b` in
/// the ground level of the Hamiltonian `h` on the `blocks` of `space`,
/// at every frequency of `omega`, in their order,
///
/// `C_ba(omega) = sum_n p_n sum_m <n|b|m><m|a|n> L(omega - (E_m - E_n))`,
///
/// over the states `|n>` of the ground level, each with the weight
/// `1 / g`: the level is that of `diagonalize_lowest` and of
/// `PartialSpectrum::ground_level`, the partners of a degenerate level
/// included. Every line is broadened with the line shape `L` of
/// `opts.broadening`, of unit integral. With `b` unset it is the
/// self-correlation of `a`, `<a^dag a>`, real and positive; `a` and `b`
/// need not be Hermitian, and no Hermiticity is checked.
///
/// The vector `v_n = a|n>` is taken in the block `a` maps the block of
/// the state into and `w_n = b^dag|n>` where `b` maps it: both blocks
/// must be among the `blocks`. In one block the Krylov space of `v_n`
/// under the Hamiltonian of that block, at most `opts.krylov` vectors,
/// gives the function: from its spectral measure when `b` is unset, or
/// from its continued fraction closed by `opts.terminator`, the Lorentzian
/// alone then, and from the lines of its Ritz states between `w_n` and
/// `v_n` otherwise. In
/// two different blocks the function is zero, the Hamiltonian mixing no
/// blocks. A vector that is zero adds nothing.
///
/// `norm` is `sum_n p_n <w_n|v_n>`, the integral of the unbroadened
/// spectrum. The errors are zero: no vector is random.
///
/// # Errors
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite, a block without a state, a broadening that is not finite and
/// positive, a square-root terminator with a line shape that is not
/// Lorentzian, no Krylov
/// vector, a shard in `opts.lanczos`, a block that an operator maps the
/// block of a state into and that is not among the `blocks`, and the
/// errors of `diagonalize_lowest`, of `PartialSpectrum::ground_level`
/// and of the operators; `Error::CapacityExceeded` when a Krylov basis
/// does not fit `opts.budget`.
pub fn dynamics_zero(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsZeroOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_zero";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_whole(CALLER, &opts.lanczos)?;
    // the ground level: every state of it with the weight `1 / g`
    let found = diagonalize_lowest(h, space, blocks, &opts.lanczos)?;
    let level = found.ground_level(h, DEGENERACY)?;
    let energy = level.energy;
    let states: Vec<(usize, Vec<Complex>, f64)> = level
        .states
        .into_iter()
        .map(|(b, state)| (b, state, energy))
        .collect();
    let weight = 1.0 / states.len() as f64;
    let raised = b.map(|b| b.dagger());
    let engine = Engine::enumerated(opts.krylov, opts.broadening, opts.terminator, opts.budget);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas: &[],
        omega,
        opts: &engine,
        limits,
    };
    let spectra = start_spectra(&call, blocks, a, raised.as_ref(), &states)?;
    let mut value = vec![Complex::ZERO; omega.len()];
    let mut norm = Complex::ZERO;
    for spectrum in &spectra {
        for (x, &y) in value.iter_mut().zip(&spectrum.value) {
            *x += y.scale(weight);
        }
        norm += spectrum.weight.scale(weight);
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value: vec![value],
        error: vec![vec![0.0; omega.len()]],
        norm: vec![SampleEstimate {
            mean: norm.re,
            error: 0.0,
        }],
    })
}
