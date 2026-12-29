//
// Project : RustED (风荷)
// File    : src/dynamics/zero.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : dynamical correlations of the ground multiplet
//

use fir::complex::Complex;

use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::budget::MemoryLimits;
use crate::dynamics::operator_pair::OperatorPair;
use crate::dynamics::state_spectrum::StateSpectrumRequest;
use crate::dynamics::{DynamicalSpectrum, DynamicsTerminator};
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::lineshape::Broadening;
use crate::operators::Expr;
use crate::sampling::SampleEstimate;

use crate::budget::VECTOR_BUDGET;

use crate::diagonalization::diagonalize_lowest;
use crate::dynamics::state_spectrum::start_spectra;
use crate::krylov::check_krylov;
use crate::lineshape::check_broadening;
use crate::spectral::check_frequency;

/// The options of `dynamics_zero`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsZeroOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The line shape every spectral line is broadened with, of unit
    /// integral.
    pub broadening: Broadening,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The options of the eigenpair search of the ground level.
    pub eigensolver: EigensolverOpts,
}

impl Default for DynamicsZeroOpts {
    /// Three hundred Krylov vectors, the Lorentzian of half width `0.1`,
    /// no terminator, the budget of the vectors and the default options
    /// of the eigenpair search.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: Broadening::Lorentzian(0.1),
            terminator: DynamicsTerminator::Open,
            budget: VECTOR_BUDGET,
            eigensolver: EigensolverOpts::default(),
        }
    }
}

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
/// the state into and `w_n = b^dag|n>` where `b^dag` maps it: both blocks
/// must be among the `blocks`. In one block the Krylov space of `v_n`
/// under the Hamiltonian of that block, at most `opts.krylov` vectors,
/// gives the function: from its spectral measure when `b` is unset, or
/// from its continued fraction closed by `opts.terminator`, the Lorentzian
/// alone then, and from the lines of its Ritz states between `w_n` and
/// `v_n` otherwise. In
/// two different blocks the function is zero, the Hamiltonian mixing no
/// blocks. A vector that is zero adds nothing.
///
/// `integrated_weight` is the real part of `sum_n p_n <w_n|v_n>`, the
/// unbroadened integral. The sampling errors are zero.
///
/// # Errors
/// Returns `Error::InvalidInput` for no frequency or one that is not
/// finite, a block without a state, a broadening that is not finite and
/// positive, a square-root terminator with a line shape that is not
/// Lorentzian, no Krylov
/// vector, a block that an operator maps the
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
) -> Result<DynamicalSpectrum, Error> {
    const CALLER: &str = "dynamics_zero";
    check_frequency(CALLER, omega)?;
    check_broadening(CALLER, opts.broadening)?;
    check_krylov(CALLER, opts.krylov)?;
    BlockDecomposition::check(space, blocks, CALLER)?;
    let limits = MemoryLimits::new(opts.budget)?;
    // the ground level: every state of it with the weight `1 / g`
    let found = diagonalize_lowest(h, space, blocks, &opts.eigensolver)?;
    let level = found.ground_level(h, DEGENERACY)?;
    let energy = level.energy;
    let states: Vec<(usize, Vec<Complex>, f64)> = level
        .states
        .into_iter()
        .map(|(b, state)| (b, state, energy))
        .collect();
    let weight = 1.0 / states.len() as f64;
    let operators = OperatorPair::new(a, b);
    let call = StateSpectrumRequest {
        caller: CALLER,
        h,
        space,
        omega,
        krylov: opts.krylov,
        broadening: opts.broadening,
        terminator: opts.terminator,
        budget: opts.budget,
        limits,
    };
    let spectra = start_spectra(&call, blocks, &operators, &states)?;
    let mut value = vec![Complex::ZERO; omega.len()];
    let mut trace = Complex::ZERO;
    for spectrum in &spectra {
        for (x, &y) in value.iter_mut().zip(&spectrum.value) {
            *x += y.scale(weight);
        }
        trace += spectrum.weight.scale(weight);
    }
    DynamicalSpectrum {
        omega: omega.to_vec(),
        value: vec![value],
        sampling_error: vec![vec![0.0; omega.len()]],
        integrated_weight: vec![SampleEstimate {
            mean: trace.re,
            error: 0.0,
        }],
        truncation: Vec::new(),
    }
    .checked_means(CALLER)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::PI;

    use fir::linalg::slice_dotc;
    use fir::math::grid;
    use fir::sys::peak_rss_kib;

    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::{Charge, FactorId, Sector};
    use crate::operators::{Elem, SpinComponent, Term};
    use crate::thermal::ThermalState;

    use crate::correlation::spin_structure_factor;
    use crate::diagonalization::diagonalize;
    use crate::lineshape::profile;
    use crate::operators::{density_scattering, spin_scattering};
    use crate::testing::{
        agree_complex, agree_real, applied, chain, column, eigen, eta, ground_states, lehmann_sum,
        spinless, splus, sz,
    };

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
    /// wherever the spectrum exceeds `1e-3`; `integrated_weight` is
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
            assert_eq!(found.sampling_error, vec![vec![0.0; omega.len()]]);
            assert!(found.truncation.is_empty());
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
                (found.integrated_weight[0].mean - 0.25).abs() <= 1e-10,
                "{}",
                found.integrated_weight[0].mean
            );
            assert_eq!(found.integrated_weight[0].error, 0.0);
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
                .map(|m| slice_dotc(&column(&vectors, m), &image))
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
                            strength.scale(profile(shape, w - (energies[m] - energies[0])))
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
    /// and `integrated_weight` are the explicit Lehmann sum to `1e-10`. The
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
            (found.integrated_weight[0].mean - slice_dotc(&w, &v).re).abs() <= 1e-10,
            "{} against {}",
            found.integrated_weight[0].mean,
            slice_dotc(&w, &v).re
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
        let norm = slice_dotc(state, &applied(&dense.adjoint(), &applied(&dense, state))).re;
        assert!((found.integrated_weight[0].mean - norm).abs() <= 1e-10);

        // the two images in two different blocks: nothing at all
        let blocks = [even.clone(), odd.clone(), lower.clone()].map(BlockBasis::Fock);
        let found = dynamics_zero(h, space, &blocks, &splus(0), Some(&splus(1)), &omega, &opts)
            .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| *x == Complex::ZERO));
        assert_eq!(found.integrated_weight[0].mean, 0.0);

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

    /// The lines of the structure factor of `S^z_q` on the open
    /// Heisenberg chain of eight sites at zero temperature at
    /// `q = pi / 2`, of the script, and the spectrum at their positions
    /// with the half width `0.05`.
    const CHAIN_HALF_LINES: [(f64, f64); 28] = [
        (0.3926921109250032, 0.000726870930206195),
        (0.8712035293100744, 0.019117978770987244),
        (1.266803242415981, 0.0021563964411960286),
        (1.3181749969160461, 6.198361519928912e-08),
        (1.5260989805597742, 0.11593746130861007),
        (1.700226232249721, 0.006488337712948162),
        (1.9505173378853926, 0.032238951620552965),
        (2.1466586171438924, 0.003170937366995034),
        (2.3782409766616297, 1.1879863065894989e-05),
        (2.3921699413362956, 0.001000974738939094),
        (2.6457472405360463, 2.2094379361046885e-08),
        (2.6474824501067644, 0.00024865277334162124),
        (2.7582907461071673, 2.1024089313939426e-06),
        (2.8889386352811472, 0.00012824939050438614),
        (2.927729245852735, 1.4862616658012155e-06),
        (3.058179138567095, 1.3789020354330042e-09),
        (3.1578978035009366, 0.00011670122079947992),
        (3.25467484717294, 4.1792545808201526e-07),
        (3.5026268184697793, 1.8463084311409896e-07),
        (3.542987551812403, 6.2942688044160075e-06),
        (3.695756294781531, 7.1922460313250186e-06),
        (3.910283684204148, 8.729201757609159e-06),
        (3.974429024376839, 4.660164004959042e-07),
        (4.152057598572725, 5.39614783402373e-08),
        (4.3258524235473885, 1.71573889056935e-07),
        (4.5454005037017255, 7.701212659755856e-09),
        (4.69836132489282, 1.4240659466938838e-09),
        (4.868631466372846, 1.1897040612625354e-08),
    ];

    const CHAIN_HALF_AT: [f64; 28] = [
        0.007713615873866912,
        0.12688135781199603,
        0.04383288131689298,
        0.050605863419004714,
        0.745399845269587,
        0.10632220287536875,
        0.21859186542248008,
        0.03849577432767154,
        0.012639392415765522,
        0.012741817120416025,
        0.004822914683948561,
        0.004810453266278123,
        0.0028416808470670073,
        0.002806063426991355,
        0.002369792431422471,
        0.001671709255642715,
        0.002025888736647659,
        0.0012745132107631098,
        0.0008644840358451748,
        0.0008426834519031721,
        0.000727384584407787,
        0.0006086770369575094,
        0.0005443297152076287,
        0.00045009692866809927,
        0.00039223855878666494,
        0.0003334838637198633,
        0.00030065078921730014,
        0.0002697002383478404,
    ];

    /// The same at `q = pi`.
    const CHAIN_PI_LINES: [(f64, f64); 16] = [
        (0.3926921109250032, 0.5558112434902632),
        (1.266803242415981, 0.008052153122101674),
        (1.3181749969160461, 0.13875902910051993),
        (1.9505173378853926, 0.0023522430027254743),
        (2.1466586171438924, 0.05024648664912025),
        (2.3782409766616297, 4.9845830480853704e-05),
        (2.7582907461071673, 0.013620055577436275),
        (2.8889386352811472, 0.00012774975424082705),
        (2.927729245852735, 8.264130688551667e-05),
        (3.058179138567095, 2.9368382874595605e-05),
        (3.5026268184697793, 7.352234105900461e-05),
        (3.695756294781531, 5.44812734700347e-06),
        (3.974429024376839, 2.7983527427124044e-07),
        (4.3258524235473885, 6.953845586836827e-08),
        (4.5454005037017255, 2.2878657591087876e-08),
        (4.868631466372846, 2.8128838044416506e-08),
    ];

    const CHAIN_PI_AT: [f64; 16] = [
        3.541457105288644,
        0.4937425242294953,
        0.9199632325369048,
        0.04423582480629671,
        0.32763350649668355,
        0.02056241924430997,
        0.09174848826376585,
        0.01608936546622852,
        0.011628287098829456,
        0.005675981775955456,
        0.0027244805386350706,
        0.0018850366252728345,
        0.001426277296593281,
        0.0010971328644324054,
        0.0009520982103354389,
        0.0007894850062769481,
    ];

    /// The integral of the spectrum of `S^z_q`, `<O_q^dag O_q>`, a third
    /// of the static structure factor of `spin_structure_factor`, for
    /// `q = 0`, `pi / 2` and `pi`.
    const CHAIN_NORM: [f64; 3] = [0.0, 0.1813705971126216, 0.7692101870662805];

    /// The structure factor of `S^z_q` on the open Heisenberg chain of
    /// eight sites at zero temperature against the script for `q = 0`,
    /// `pi / 2` and `pi`: the spectrum at the positions of the lines
    /// with the half width `0.05`, and its integral, a third of the
    /// static structure factor of `spin_structure_factor`.
    #[test]
    fn the_structure_factor_of_the_chain_meets_the_script() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let blocks = [BlockBasis::Fock(sector.clone())];
        let sites: Vec<FactorId> = (0..8).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..8).map(|site| site as f64).collect();
        // a thermal state whose weight lies on the ground state
        let diagonalized = diagonalize(
            h,
            space,
            &[BlockBasis::Fock(sector.clone())],
            &DiagonalizationOpts::default(),
        )
        .expect("diagonalize");
        let thermal = ThermalState::new(diagonalized, 200.0).expect("thermal state");
        let opts = DynamicsZeroOpts {
            krylov: sector.len(),
            broadening: Broadening::Lorentzian(0.05),
            ..DynamicsZeroOpts::default()
        };
        // `q = 0`: `S^z_q` is the total `S^z` over `sqrt(L)`, zero in the
        // sector of spin projection zero
        let zero =
            spin_scattering(space, &sites, &positions, 0.0, SpinComponent::Z).expect("operator");
        let found = dynamics_zero(h, space, &blocks, &zero, None, &[0.0, 1.0], &opts)
            .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| *x == Complex::ZERO));
        assert_eq!(found.integrated_weight[0].mean, 0.0);
        assert_eq!(CHAIN_NORM[0], 0.0);
        let statics = spin_structure_factor(&thermal, &sites, &positions, 0.0).expect("S(q)");
        assert!(statics.abs() <= 1e-12, "S(0) = {statics}");

        // `q` with the lines of the script and the spectrum at their
        // positions, the integral of the spectrum in `CHAIN_NORM`
        for (n, (q, lines, at)) in [
            (PI / 2.0, &CHAIN_HALF_LINES[..], &CHAIN_HALF_AT[..]),
            (PI, &CHAIN_PI_LINES[..], &CHAIN_PI_AT[..]),
        ]
        .into_iter()
        .enumerate()
        {
            let norm = CHAIN_NORM[n + 1];
            let a =
                spin_scattering(space, &sites, &positions, q, SpinComponent::Z).expect("operator");
            let omega: Vec<f64> = lines.iter().map(|line| line.0).collect();
            let found =
                dynamics_zero(h, space, &blocks, &a, None, &omega, &opts).expect("dynamics_zero");
            let spectrum: Vec<f64> = found.value[0].iter().map(|x| x.re).collect();
            agree_real(&spectrum, at, 1e-10, "the spectrum at the lines");
            assert!(found.value[0].iter().all(|x| x.im == 0.0));
            assert!(
                (found.integrated_weight[0].mean - norm).abs() <= 1e-10,
                "q = {q}: {} against {norm}",
                found.integrated_weight[0].mean
            );
            let statics =
                spin_structure_factor(&thermal, &sites, &positions, q).expect("S(q)") / 3.0;
            assert!(
                (found.integrated_weight[0].mean - statics).abs() <= 1e-10,
                "q = {q}: {} against S(q) / 3 = {statics}",
                found.integrated_weight[0].mean
            );
        }
    }

    /// The density operator of the ring of six spinless fermions at half
    /// filling: the integral of its spectrum is the number of pairs of an
    /// occupied and a free momentum at the distance `q` over `L`. The
    /// occupied momenta are `0` and `+- pi / 3`: three pairs at `pi`, two
    /// at `2 pi / 3`, one at `pi / 3`; at `q = 0` the operator is
    /// `N / sqrt(L)` and the integral `N^2 / L = 9 / 6`.
    #[test]
    fn the_density_operator_counts_the_pairs_of_momenta() {
        let (space, h, _, _) = spinless(6, -1.0);
        let blocks = [BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(3)]).expect("sector"),
        )];
        let modes: Vec<FactorId> = (0..6).map(FactorId::new).collect();
        let positions: Vec<f64> = (0..6).map(|site| site as f64).collect();
        for (n, expected) in [1.5, 1.0 / 6.0, 1.0 / 3.0, 0.5].into_iter().enumerate() {
            let q = 2.0 * PI * n as f64 / 6.0;
            let a = density_scattering(&space, &modes, &positions, q).expect("operator");
            let found = dynamics_zero(
                &h,
                &space,
                &blocks,
                &a,
                None,
                &[0.0],
                &DynamicsZeroOpts::default(),
            )
            .expect("dynamics_zero");
            assert!(
                (found.integrated_weight[0].mean - expected).abs() <= 1e-12,
                "q = {q}: {} against {expected}",
                found.integrated_weight[0].mean
            );
        }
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
            found.integrated_weight[0].mean
        );
        assert!(
            (found.integrated_weight[0].mean - WEIGHT).abs() <= 1e-6 * WEIGHT,
            "{} against {WEIGHT}",
            found.integrated_weight[0].mean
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
