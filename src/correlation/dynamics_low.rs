//
// Project : RustED (风荷)
// File    : src/correlation/dynamics_low.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function over the low states of a
//           block, the deterministic limit of the finite-temperature
//           Lanczos method
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::correlation::Dynamics;
use crate::error::Error;
use crate::ops::Expr;
use crate::sampling::{Call, DynamicsLowOpts, Engine, Limits, SampleEstimate};

use crate::blocks::check_blocks;
use crate::diagonalization::diagonalize_thermal;
use crate::sampling::{
    check_betas, check_broadening, check_frequency, check_krylov, check_whole, start_spectra,
};

/// The dynamical correlation function of the operators `a` and `b` over
/// the low states of the Hamiltonian `h` on the `blocks` of `space`, at
/// every inverse temperature of `betas` and every frequency of `omega`,
/// in their order: the function of `dynamics_zero` with the states `|n>`
/// the low states `diagonalize_thermal` keeps, at the largest inverse
/// temperature, and the weights
/// `p_n = e^{-beta e_n} / Z_kept`, `e_n` the energy above the lowest
/// one kept. Only the kept subspace is traced: what the enumeration left
/// out is left out, its `bound` telling how much that may weigh.
///
/// The blocks `a` and `b` map a block of the low states into must be
/// among the `blocks`; `norm` is `sum_n p_n <w_n|v_n>`; the errors are
/// zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for a block without a state, for what
/// `dynamics_zero` refuses, for no inverse temperature or one that is
/// not finite and non-negative, and the errors of `diagonalize_thermal`;
/// `Error::CapacityExceeded` when a Krylov basis does not fit
/// `opts.budget`.
#[allow(clippy::too_many_arguments)]
pub fn dynamics_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    betas: &[f64],
    a: &Expr,
    b: Option<&Expr>,
    omega: &[f64],
    opts: &DynamicsLowOpts,
) -> Result<Dynamics, Error> {
    const CALLER: &str = "dynamics_low";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_betas(CALLER, betas)?;
    check_whole(CALLER, &opts.lanczos)?;
    // the low states with their energies above the lowest one kept
    let largest = betas.iter().copied().fold(0.0, f64::max);
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        largest,
        opts.cutoff,
        opts.max_states,
        &opts.lanczos,
    )?;
    let states: Vec<(usize, Vec<Complex>, f64)> = found
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block
                .evals
                .iter()
                .zip(&block.evecs)
                .map(move |(&energy, state)| (b, state.clone(), energy))
        })
        .collect();
    let energies: Vec<f64> = found
        .blocks
        .iter()
        .flat_map(|block| block.evals.iter().copied())
        .collect();
    let raised = b.map(|b| b.dagger());
    let engine = Engine::enumerated(opts.krylov, opts.broadening, opts.terminator, opts.budget);
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas,
        omega,
        opts: &engine,
        limits,
    };
    let spectra = start_spectra(&call, blocks, a, raised.as_ref(), &states)?;
    // the weights of the low states at every inverse temperature, their
    // energies above the lowest one kept
    let mut value = Vec::with_capacity(betas.len());
    let mut norm = Vec::with_capacity(betas.len());
    for &beta in betas {
        let weights: Vec<f64> = energies
            .iter()
            .map(|energy| (-beta * (energy - found.emin)).exp())
            .collect();
        let kept: f64 = weights.iter().sum();
        let mut at = vec![Complex::ZERO; omega.len()];
        let mut trace = Complex::ZERO;
        for (spectrum, &weight) in spectra.iter().zip(&weights) {
            // the weight of a state over the kept subspace
            for (x, &y) in at.iter_mut().zip(&spectrum.value) {
                *x += y.scale(weight / kept);
            }
            trace += spectrum.weight.scale(weight / kept);
        }
        value.push(at);
        norm.push(SampleEstimate {
            mean: trace.re,
            error: 0.0,
        });
    }
    Ok(Dynamics {
        omega: omega.to_vec(),
        value,
        error: vec![vec![0.0; omega.len()]; betas.len()],
        norm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use fir::math::{grid, lorentzian};

    use crate::basis::{Charge, FactorId, Sector};
    use crate::correlation::dynamics_zero;
    use crate::lineshape::Broadening;
    use crate::ops::Elem;
    use crate::sampling::DynamicsZeroOpts;

    use crate::testing::{
        agree_complex, applied, chain, eta, fock_blocks, hopping, hubbard, lehmann_sum, sz,
        thermal_states,
    };
    use crate::vector::inner;

    /// The options of `dynamics_low` with the settings `opts` gives
    /// `dynamics_zero`: the same Krylov vectors, broadening, terminator,
    /// budget and Lanczos options.
    fn low_of(opts: &DynamicsZeroOpts) -> DynamicsLowOpts {
        DynamicsLowOpts {
            krylov: opts.krylov,
            broadening: opts.broadening,
            terminator: opts.terminator,
            budget: opts.budget,
            lanczos: opts.lanczos.clone(),
            ..DynamicsLowOpts::default()
        }
    }

    /// The low states: on the chain of ten sites, where three states
    /// carry the weight at `beta = 50`, `dynamics_low` is
    /// `dynamics_zero` within `1e-8`. On the Hubbard dimer, whose first
    /// excitation lies `1.53` above the ground state, at `beta = 2` with
    /// the cutoff `0` every one of the sixteen states is kept and the
    /// function is the thermal average over them to `1e-10`.
    #[test]
    fn the_low_states() {
        // the chain of ten sites: 252 states, more than the limit of the
        // states kept, so the rule of the weight decides
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let omega = grid(-1.0, 2.0, 0.05);
        let opts = DynamicsZeroOpts {
            krylov: sector.len(),
            broadening: Broadening::Lorentzian(0.2),
            ..DynamicsZeroOpts::default()
        };
        let zero =
            dynamics_zero(h, space, &blocks, &sz(0), None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(
            h,
            space,
            &blocks,
            &[50.0],
            &sz(0),
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the chain at beta = 50",
        );
        assert!((low.norm[0].mean - zero.norm[0].mean).abs() <= 1e-8);

        // the Hubbard dimer: sixteen states
        let (space, h) = hubbard(2, 2.0, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let a = hopping(0, 1);
        let omega = grid(-2.0, 2.0, 0.05);
        let opts = DynamicsZeroOpts {
            krylov: 16,
            broadening: Broadening::Lorentzian(0.1),
            ..DynamicsZeroOpts::default()
        };
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let low = dynamics_low(
            &h,
            &space,
            &blocks,
            &[50.0],
            &a,
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the dimer at beta = 50",
        );
        assert!((low.norm[0].mean - zero.norm[0].mean).abs() <= 1e-8);

        let whole = Sector::new(&space, &[]).expect("sector");
        assert_eq!(whole.len(), 16);
        let expected = lehmann_sum(
            &h,
            &a,
            None,
            &space,
            &thermal_states(&h, &space, &whole, 2.0),
            (&whole, &whole),
            (&omega, eta(opts.broadening)),
        );
        let opts = DynamicsLowOpts {
            cutoff: 0.0,
            ..low_of(&opts)
        };
        let low = dynamics_low(&h, &space, &blocks, &[2.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &expected,
            1e-10,
            "the thermal average at beta = 2",
        );
        let dense = a.assemble(&space, &whole, &whole, 0.0).expect("assemble");
        let squared = dense.matmul(&dense);
        let norm: f64 = thermal_states(&h, &space, &whole, 2.0)
            .iter()
            .map(|(_, state, weight)| weight * inner(state, &applied(&squared, state)).re)
            .sum();
        assert!(
            (low.norm[0].mean - norm).abs() <= 1e-10,
            "{} against {norm}",
            low.norm[0].mean
        );
    }

    /// The Hubbard atom at half filling has a twofold degenerate ground
    /// level: `a = n_up` maps one of its states onto itself and the
    /// other to nothing, so the trace over the level, each state with
    /// the weight `1 / 2`, is a line of weight `1 / 2` at zero
    /// frequency: by `dynamics_zero`, and by `dynamics_low` at `beta =
    /// 50`, where the other blocks are skipped.
    #[test]
    fn the_ground_level_is_traced_over_its_states() {
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let a = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(0))]);
        let omega = grid(-1.0, 1.0, 0.05);
        let opts = DynamicsZeroOpts::default();
        let zero =
            dynamics_zero(&h, &space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let expected: Vec<Complex> = omega
            .iter()
            .map(|&omega| Complex::from(0.5 * lorentzian(omega, 0.0, eta(opts.broadening))))
            .collect();
        agree_complex(&zero.value[0], &expected, 1e-12, "the line of weight 1 / 2");
        assert_eq!(zero.norm[0].mean, 0.5);
        let low = dynamics_low(
            &h,
            &space,
            &blocks,
            &[50.0],
            &a,
            None,
            &omega,
            &low_of(&opts),
        )
        .expect("dynamics_low");
        agree_complex(
            &low.value[0],
            &zero.value[0],
            1e-10,
            "the low states at beta = 50",
        );
        assert!((low.norm[0].mean - 0.5).abs() <= 1e-10);
    }
}
