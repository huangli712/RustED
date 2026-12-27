//
// Project : RustED (风荷)
// File    : src/sampling/engine.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra of the start vectors of the dynamical
//           correlation functions: the lines a start vector adds, the
//           spectrum of a state and the spectra of the states of a block
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::operators::Expr;
use crate::sampling::Call;
use crate::sampling::jump::{Jump, Places};
use crate::sampling::types::Held;

use crate::sampling::continued::spectrum;
use crate::sampling::jump::{cached, jump_of};

/// What one start vector adds at every inverse temperature, on the scale
/// of its `shift`: per row, the numerators of the correlation function
/// at every frequency, their sum, and the denominator they are divided
/// by; the imaginary parts of the same numbers beside.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lines {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(crate) shift: f64,

    /// One row per inverse temperature, of `2` numbers more than there
    /// are frequencies: the real parts.
    pub(crate) rows: Vec<Vec<f64>>,

    /// One row per inverse temperature of the same shape: the imaginary
    /// parts of the numerators and of their sum, and the denominator
    /// again. Zero without a second operator.
    pub(crate) imaginary: Vec<Vec<f64>>,
}

/// The broadened spectrum of one state at every frequency, and the
/// weight of its unbroadened spectrum.
pub(crate) struct Spectrum {
    /// The spectrum at every frequency.
    pub(crate) value: Vec<Complex>,

    /// The integral of the unbroadened spectrum, `<w|v>`.
    pub(crate) weight: Complex,
}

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

#[cfg(test)]
mod tests {
    use super::*;

    use fir::linalg::slice_dotc;

    use crate::assembly::Action;
    use crate::hilbert::{Charge, Sector};
    use crate::sampling::DynamicsTerminator;

    use super::super::continued::{continued, effective};
    use crate::krylov::tridiagonalize;
    use crate::testing::{chain, ground_states, sz};

    #[test]
    fn the_continued_fraction_and_its_terminator() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let block = BlockBasis::Fock(sector.clone());
        let states = ground_states(h, space, &sector);
        let state = &states[0].1;
        // `S^z_0 |0>` and the Krylov space it spans
        let action = Action::on_block(space, &sz(0), &block, false).expect("action");
        let v = action.apply(state).expect("apply");
        let weight = slice_dotc(&v, &v).re;
        let hamiltonian = Action::on_block(space, h, &block, true).expect("action");
        let matvec = |x: &[Complex]| hamiltonian.apply(x);
        let krylov = tridiagonalize(sector.len(), &matvec, &v, 40).expect("tridiagonalize");
        assert_eq!(krylov.alphas().len(), 40);
        assert_eq!(krylov.betas().len(), 40);
        assert_eq!(krylov.betas()[39], 0.0);
        assert!((krylov.norm() * krylov.norm() - weight).abs() <= 1e-12 * weight);
        let (theta, masses) = krylov.spectral_measure().expect("spectral measure");
        let resolvent = |z: Complex| {
            theta
                .iter()
                .zip(&masses)
                .map(|(&theta, &mass)| Complex::from(mass) / (z - Complex::from(theta)))
                .sum::<Complex>()
        };
        for z in [
            Complex::new(-4.3, 0.2),
            Complex::new(-4.0, 0.1),
            Complex::new(-3.75, 0.2),
            Complex::new(-2.0, 1.0),
        ] {
            let g = continued(
                krylov.alphas(),
                krylov.betas(),
                weight,
                z,
                DynamicsTerminator::Open,
            );
            let expected = resolvent(z);
            assert!(
                (g - expected).abs() <= 1e-12 * expected.abs(),
                "{z}: {g} against {expected}"
            );
        }
        // the square-root terminator
        let z = Complex::new(1.0e8, 0.5e8);
        let g = continued(
            krylov.alphas(),
            krylov.betas(),
            weight,
            z,
            DynamicsTerminator::SquareRoot,
        );
        let ratio = g * z / Complex::from(weight);
        assert!(
            (ratio - Complex::ONE).abs() <= 1e-6,
            "G z / |v|^2 at {z}: {ratio}"
        );
        for n in -40..=40 {
            for eta in [0.05, 0.2, 1.0] {
                let z = Complex::new(n as f64 / 20.0, eta);
                let g = continued(
                    krylov.alphas(),
                    krylov.betas(),
                    weight,
                    z,
                    DynamicsTerminator::SquareRoot,
                );
                assert!(g.im <= 1e-12 * g.abs(), "Im G at {z}: {g}");
            }
        }
        // the terminator of a matrix by hand
        let alphas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let betas = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0];
        assert_eq!(effective(&alphas, &betas), Some((6.5, 7.0)));
        assert_eq!(
            effective(&[0.0, 1.0, 2.0], &[1.0, 2.0, 0.0]),
            Some((1.0, 1.5))
        );
        assert_eq!(effective(&[0.0], &[0.0]), None);
    }
}
