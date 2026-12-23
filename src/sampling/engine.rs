//
// Project : RustED (风荷)
// File    : src/sampling/engine.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra of the start vectors of the dynamical
//           correlation functions
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::ops::Expr;

use crate::sampling::block::Held;
use crate::sampling::dynamics::{Call, Spectrum};
use crate::sampling::jump::{Jump, Places};

use crate::sampling::continued::spectrum;
use crate::sampling::jump::{cached, jump_of};

/// The spectrum of every state of `states`, in their order with its
/// energy: each state is in the block at its position of the `blocks`,
/// `v = a|n>` is taken where `a` maps that block and, when `raised` is
/// given, `w = raised|n>` where it maps the block. A state whose images
/// vanish, or fall in different blocks, adds nothing.
///
/// # Errors
///
/// Returns the errors of the allowances of the call, of `jump_of`, of the
/// places of the blocks, of `Jump::apply` and of `spectrum`.
pub(crate) fn start_spectra(
    call: &Call<'_>,
    blocks: &[BlockBasis],
    a: &Expr,
    raised: Option<&Expr>,
    states: &[(usize, Vec<Complex>, f64)],
) -> Result<Vec<Spectrum>, Error> {
    let (caller, limits) = (call.caller, call.limits);
    let mut held = Held::default();
    let mut places = Places::new(blocks);
    let mut within: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut across: Vec<Option<Jump>> = blocks.iter().map(|_| None).collect();
    let mut found = Vec::with_capacity(states.len());
    let nothing = || Spectrum {
        value: vec![Complex::ZERO; call.omega.len()],
        weight: Complex::ZERO,
    };
    for (b, state, energy) in states {
        let (b, energy) = (*b, *energy);
        let (peak, resident) = held.allowances(limits)?;
        let jump = cached(&mut within, b, &mut held, || {
            jump_of(caller, call.space, blocks, b, a, peak, resident)
        })?;
        let Some(to) = jump.target(b) else {
            found.push(nothing());
            continue;
        };
        let lift = match raised {
            None => None,
            Some(raised) => {
                let (peak, resident) = held.allowances(limits)?;
                Some(cached(&mut across, b, &mut held, || {
                    jump_of(caller, call.space, blocks, b, raised, peak, resident)
                })?)
            }
        };
        // the two images must live in the same block: in different
        // blocks the correlation function is zero
        if lift.is_some_and(|lift| lift.target(b) != Some(to)) {
            found.push(nothing());
            continue;
        }
        // the source block needs its Hamiltonian to lift its vectors
        // only when it is no Fock sector
        let lifted = !matches!(blocks[b], BlockBasis::Fock(_));
        if lifted {
            places.ensure(call, b, &mut held)?;
        }
        places.ensure(call, to, &mut held)?;
        let source = if lifted {
            Some(places.at(b, limits.total)?)
        } else {
            None
        };
        let target = places.at(to, limits.total)?;
        let v = jump.apply(caller, state, source, target)?;
        let w = match lift {
            None => None,
            Some(lift) => Some(lift.apply(caller, state, source, target)?),
        };
        found.push(spectrum(call, target, &v, w.as_deref(), energy)?);
    }
    Ok(found)
}
