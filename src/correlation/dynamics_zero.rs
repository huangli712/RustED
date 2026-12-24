//
// Project : RustED (风荷)
// File    : src/correlation/dynamics_zero.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the dynamical correlation function in the ground level of a
//           Hamiltonian
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::blocks::BlockBasis;
use crate::correlation::Dynamics;
use crate::error::Error;
use crate::ops::Expr;
use crate::sampling::{Call, DynamicsZeroOpts, Engine, Limits, SampleEstimate};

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

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::math::grid;
    use fir::sys::peak_rss_kib;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::lineshape::{Broadening, line};
    use crate::ops::{Elem, Term};
    use crate::sampling::DynamicsTerminator;

    use crate::testing::{
        agree_complex, applied, chain, column, eigen, eta, ground_states, lehmann_sum, splus, sz,
    };
    use crate::vector::inner;

    /// `S^-` of the site `site`.
    fn sminus(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sminus(FactorId::new(site))])
    }

    /// `S^z_q = sum_j e^{i q j} S^z_j` on the sites `0..sites`.
    fn szq(sites: usize, q: f64) -> Expr {
        Expr::from_terms(
            (0..sites)
                .map(|j| {
                    Term::new(
                        Complex::from_polar(1.0, q * j as f64),
                        vec![Elem::Sz(FactorId::new(j))],
                    )
                })
                .collect(),
        )
    }

    /// The peak of the resident set of the process, in bytes.
    fn peak() -> u64 {
        peak_rss_kib().expect("VmHWM") as u64 * 1024
    }

    /// The ground state of the `Sz = 0` sector of the spin-1/2 chain of
    /// ten sites, 252 states, `a = S^z_0` and `b` unset, at the half
    /// width `0.2`: on the complete Krylov space the spectrum is the
    /// explicit Lehmann sum to `1e-10`, on forty vectors within `1e-6`
    /// wherever the spectrum exceeds `1e-3`; `norm` is
    /// `<(S^z_0)^2> = 1 / 4`. Nothing is random and no error is
    /// reported.
    #[test]
    fn the_zero_temperature_spectrum_of_a_site_spin() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 252);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let opts = DynamicsZeroOpts {
            broadening: Broadening::Lorentzian(0.2),
            ..DynamicsZeroOpts::default()
        };
        let expected = lehmann_sum(
            h,
            &a,
            None,
            space,
            &ground_states(h, space, &sector),
            (&sector, &sector),
            (&omega, eta(opts.broadening)),
        );
        for (krylov, tolerance) in [(252, 1e-10), (40, 1e-6)] {
            let opts = DynamicsZeroOpts {
                krylov,
                ..opts.clone()
            };
            let found =
                dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
            assert_eq!(found.omega, omega);
            assert_eq!(found.value.len(), 1);
            assert_eq!(found.error, vec![vec![0.0; omega.len()]]);
            for (n, (x, &y)) in found.value[0].iter().zip(&expected).enumerate() {
                // the forty vectors are judged where there is a spectrum
                if krylov == 40 && y.abs() <= 1e-3 {
                    continue;
                }
                assert!(
                    (*x - y).abs() <= tolerance,
                    "{n}: {x} against {y}, missed {}",
                    (*x - y).abs()
                );
            }
            // a real and positive spectrum
            assert!(found.value[0].iter().all(|x| x.im == 0.0 && x.re >= 0.0));
            assert!(
                (found.norm[0].mean - 0.25).abs() <= 1e-10,
                "{}",
                found.norm[0].mean
            );
            assert_eq!(found.norm[0].error, 0.0);
        }
    }

    /// The lines of the Krylov spaces take the line shape of the engine:
    /// a Gaussian and a Voigt profile give, on the complete Krylov space,
    /// the explicit sums of the ground state over the eigenstates of the
    /// block, the diagonal spectrum and the cross one with
    /// `b = S^z_0 S^z_1`; a square-root terminator is refused with either,
    /// the fraction being taken at the complex energy.
    #[test]
    fn the_lines_take_the_shape_of_the_engine() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let b = Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(0)), Elem::Sz(FactorId::new(1))],
        );
        let omega = grid(-1.0, 2.0, 0.05);
        let state = &ground_states(h, space, &sector)[0].1;
        let (energies, vectors) = eigen(h, space, &sector);
        // `<m|a|n>` and `<m|b|n>` on the ground state
        let amplitudes = |operator: &Expr| -> Vec<Complex> {
            let dense = operator
                .assemble(space, &sector, &sector, 0.0)
                .expect("assemble");
            let image = applied(&dense, state);
            (0..energies.len())
                .map(|m| inner(&column(&vectors, m), &image))
                .collect()
        };
        let (on_a, on_b) = (amplitudes(&a), amplitudes(&b));
        // `sum_m <n|b|m><m|a|n> L(omega - (E_m - E_n))`, `b` the adjoint
        // of `a` when it is unset
        let reference = |b: Option<&[Complex]>, shape: Broadening| -> Vec<Complex> {
            omega
                .iter()
                .map(|&w| {
                    on_a.iter()
                        .enumerate()
                        .map(|(m, &x)| {
                            let strength = match b {
                                None => x.conj() * x,
                                Some(on_b) => on_b[m].conj() * x,
                            };
                            strength.scale(line(shape, w - (energies[m] - energies[0])))
                        })
                        .sum()
                })
                .collect()
        };
        for shape in [
            Broadening::Gaussian(0.15),
            Broadening::Voigt {
                sigma: 0.15,
                gamma: 0.1,
            },
        ] {
            let opts = DynamicsZeroOpts {
                broadening: shape,
                ..DynamicsZeroOpts::default()
            };
            for (with_b, b) in [(None, None), (Some(&b), Some(on_b.as_slice()))] {
                let found = dynamics_zero(h, space, &blocks, &a, with_b, &omega, &opts)
                    .expect("dynamics_zero");
                let expected = reference(b, shape);
                for (n, (x, y)) in found.value[0].iter().zip(&expected).enumerate() {
                    assert!(
                        (*x - *y).abs() <= 1e-10,
                        "{shape:?} at {n}: {x} against {y}"
                    );
                }
            }
            // a square-root terminator is taken at the complex energy
            let refused = dynamics_zero(
                h,
                space,
                &blocks,
                &a,
                None,
                &omega,
                &DynamicsZeroOpts {
                    terminator: DynamicsTerminator::SquareRoot,
                    ..opts.clone()
                },
            )
            .expect_err("not Lorentzian");
            assert!(
                matches!(&refused, Error::InvalidInput(message) if message.starts_with("dynamics_zero: the square-root terminator broadens Lorentzian")),
                "{refused}"
            );
        }
    }

    /// The ground state of the `Sz = 0` sector of the chain of ten
    /// sites with `a = S^+_0` and `b = S^-_1`: both images fall in the
    /// `Sz = 1` block, which must be among the blocks, and the spectrum
    /// and `norm` are the explicit Lehmann sum to `1e-10`. The
    /// non-Hermitian `S^z_q` at `q = 2 pi / 5` with `b` unset gives its
    /// own correlation `<a^dag a>`. Two images in different blocks give
    /// nothing. A Krylov basis beyond the budget and a target block that
    /// is not in the list are refused.
    #[test]
    fn the_cross_spectrum() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let even = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let odd = Sector::new(space, &[Charge::Sz2(2)]).expect("sector");
        let lower = Sector::new(space, &[Charge::Sz2(-2)]).expect("sector");
        assert_eq!((even.len(), odd.len(), lower.len()), (252, 210, 210));
        let omega = grid(0.0, 3.0, 0.05);
        let opts = DynamicsZeroOpts {
            krylov: 210,
            broadening: Broadening::Lorentzian(0.15),
            ..DynamicsZeroOpts::default()
        };
        // `a = S^+_0` and `b = S^-_1`: `w = S^+_1|0>` and `v = S^+_0|0>`
        let blocks = [
            BlockBasis::Fock(even.clone()),
            BlockBasis::Fock(odd.clone()),
        ];
        let found = dynamics_zero(
            h,
            space,
            &blocks,
            &splus(0),
            Some(&sminus(1)),
            &omega,
            &opts,
        )
        .expect("dynamics_zero");
        let expected = lehmann_sum(
            h,
            &splus(0),
            Some(&sminus(1)),
            space,
            &ground_states(h, space, &even),
            (&odd, &odd),
            (&omega, eta(opts.broadening)),
        );
        agree_complex(&found.value[0], &expected, 1e-10, "the cross spectrum");
        assert!(expected.iter().any(|x| x.abs() > 0.1));
        let states = ground_states(h, space, &even);
        let state = &states[0].1;
        let to_odd = |op: &Expr| op.assemble(space, &even, &odd, 0.0).expect("assemble");
        let v = applied(&to_odd(&splus(0)), state);
        let w = applied(&to_odd(&splus(1)), state);
        assert!(
            (found.norm[0].mean - inner(&w, &v).re).abs() <= 1e-10,
            "{} against {}",
            found.norm[0].mean,
            inner(&w, &v).re
        );

        // `S^z_q` is not Hermitian: `b` unset is `<a^dag a>`
        let blocks = [BlockBasis::Fock(even.clone())];
        let a = szq(10, 2.0 * PI / 5.0);
        let opts = DynamicsZeroOpts {
            krylov: 252,
            ..opts.clone()
        };
        let found =
            dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        let expected = lehmann_sum(
            h,
            &a,
            None,
            space,
            &ground_states(h, space, &even),
            (&even, &even),
            (&omega, eta(opts.broadening)),
        );
        agree_complex(
            &found.value[0],
            &expected,
            1e-10,
            "the correlation of S^z_q",
        );
        let dense = a.assemble(space, &even, &even, 0.0).expect("assemble");
        let norm = inner(state, &applied(&dense.adjoint(), &applied(&dense, state))).re;
        assert!((found.norm[0].mean - norm).abs() <= 1e-10);

        // the two images in two different blocks: nothing at all
        let blocks = [even.clone(), odd.clone(), lower.clone()].map(BlockBasis::Fock);
        let found = dynamics_zero(h, space, &blocks, &splus(0), Some(&splus(1)), &omega, &opts)
            .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| *x == Complex::ZERO));
        assert_eq!(found.norm[0].mean, 0.0);

        // the target block not in the list
        let blocks = [BlockBasis::Fock(even.clone())];
        let refused =
            dynamics_zero(h, space, &blocks, &splus(0), None, &omega, &opts).expect_err("refused");
        assert!(
            matches!(
                &refused,
                Error::InvalidInput(message) if message
                    == "dynamics_zero: the block the operator maps the block 0 into is not among \
                        the blocks"
            ),
            "{refused:?}"
        );

        // a Krylov basis beyond the budget
        let blocks = [
            BlockBasis::Fock(even.clone()),
            BlockBasis::Fock(odd.clone()),
        ];
        let refused = dynamics_zero(
            h,
            space,
            &blocks,
            &splus(0),
            None,
            &omega,
            &DynamicsZeroOpts {
                budget: 8,
                ..opts.clone()
            },
        )
        .expect_err("refused");
        assert!(
            matches!(
                refused,
                Error::CapacityExceeded { requested, limit }
                    if requested == 210 * 210 * 16 && limit == 8
            ),
            "{refused:?}"
        );
    }

    /// The `Sz = 0` sector of the Heisenberg ring of 22 sites, 705,432
    /// states, at zero temperature: `S(pi, omega)` from `a = sqrt(3 / 22)
    /// sum_j (-1)^j S^z_j`, whose square is the static structure factor
    /// of `spin_structure_factor`, the ground state being a singlet; on
    /// 300 Krylov vectors, at the half width `0.1`, on the grid from `0`
    /// to `4` by `0.02`. Against the Lanczos reference of
    /// `ref_dynamics.py`, an enumeration and a Lanczos
    /// of its own (numpy, full reorthogonalization, 300 vectors from `a
    /// |0>` itself): the weight within `1e-6` relative, the spectrum
    /// within `1e-6` of its maximum at every tenth point of the grid.
    /// Run in release:
    /// `cargo test --release --lib correlation::dynamics_zero::tests::dynamics_heisenberg_l22 -- --ignored --exact --nocapture`.
    #[test]
    #[ignore]
    fn dynamics_heisenberg_l22() {
        /// The reference weight, `S(pi) = <a^2>`: 3.527175309866415 on
        /// the ground state of the reference.
        const WEIGHT: f64 = 3.527175309866415;
        /// The reference spectrum, every tenth point of the grid.
        const SPECTRUM: [(f64, f64); 21] = [
            (0.0, 1.739056725699087),
            (0.2, 8.548514083119983),
            (0.4, 1.7306308481680939),
            (0.6, 0.5825671303895066),
            (0.8, 0.4714429932724539),
            (1.0, 1.5067321199906465),
            (1.2, 0.5710646748970462),
            (1.4, 0.2171178608060437),
            (1.6, 0.2212340099773124),
            (1.8, 0.7348299644815748),
            (2.0, 0.20968671277715908),
            (2.2, 0.12005233133206095),
            (2.4, 0.29113750300847824),
            (2.6, 0.1324972016706324),
            (2.8, 0.09957673768660584),
            (3.0, 0.08086675056088125),
            (3.2, 0.04096434842676121),
            (3.4, 0.023213617498777536),
            (3.6, 0.017344141347511468),
            (3.8, 0.013709783431760441),
            (4.0, 0.011440408862095859),
        ];
        const MAXIMUM: f64 = 8.548514083119983;

        let model = chain(22, 0.0, true);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 705_432);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let scale = (3.0f64 / 22.0).sqrt();
        let a = Expr::from_terms(
            (0..22)
                .map(|j| {
                    let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                    Term::new(
                        Complex::from(sign * scale),
                        vec![Elem::Sz(FactorId::new(j))],
                    )
                })
                .collect(),
        );
        let omega = grid(0.0, 4.0, 0.02);
        assert_eq!(omega.len(), 201);
        // the basis of 300 vectors on 705,432 states holds 3.39 GB
        let opts = DynamicsZeroOpts {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            budget: 4 << 30,
            ..DynamicsZeroOpts::default()
        };
        let began = std::time::Instant::now();
        let found =
            dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
        println!(
            "dynamics_heisenberg_l22: 705432 states, 300 Krylov vectors, {} s, peak {:.3} GiB",
            began.elapsed().as_secs_f64(),
            peak() as f64 / (1u64 << 30) as f64
        );
        println!(
            "dynamics_heisenberg_l22: S(pi) = norm = {:.15} against the reference {WEIGHT:.15}",
            found.norm[0].mean
        );
        assert!(
            (found.norm[0].mean - WEIGHT).abs() <= 1e-6 * WEIGHT,
            "{} against {WEIGHT}",
            found.norm[0].mean
        );
        for (n, &(at, expected)) in SPECTRUM.iter().enumerate() {
            let missed = (found.value[0][10 * n].re - expected).abs();
            println!(
                "dynamics_heisenberg_l22: S(pi, {:.1}) = {:.16e}, the reference {expected:.16e}, \
                 missed {missed:.3e}",
                at,
                found.value[0][10 * n].re
            );
            assert!(
                missed <= 1e-6 * MAXIMUM,
                "S(pi, {at}): {} against {expected}, missed {missed:e}",
                found.value[0][10 * n].re
            );
        }
    }
}
