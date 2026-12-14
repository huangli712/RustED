//
// Project : RustED (风荷)
// File    : src/krylov_spectrum/dynamics.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the types of the dynamical correlation functions: the options, the
//           result, and the records a call and a start vector carry
//

use fir::complex::Complex;

use crate::basis::Space;
use crate::iterative::EigensolverOpts;
use crate::ops::Expr;

use crate::budget::DENSE_BUDGET;

use super::{Limits, SampleEstimate};

/// The terminator of the continued fraction of a diagonal spectrum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DynamicsTerminator {
    /// None: the fraction ends where the tridiagonalization ended, and
    /// the spectrum is that of the Jacobi matrix of the Krylov space.
    #[default]
    None,

    /// The square root: beyond its last level the fraction is closed as
    /// a semi-infinite chain of the mean diagonal element and the mean
    /// coupling of the last quarter of the Jacobi matrix, not at all
    /// when every coupling there is zero.
    SquareRoot,
}

/// The options of `dynamics_zero`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsZeroOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The half width `eta` of the Lorentzian every spectral line is
    /// broadened with, of unit integral.
    pub broadening: f64,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The options of the Lanczos search of the ground level.
    pub lanczos: EigensolverOpts,
}

impl Default for DynamicsZeroOpts {
    /// Three hundred Krylov vectors, the half width `0.1`, no terminator,
    /// the dense budget and the default options of the Lanczos search.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: 0.1,
            terminator: DynamicsTerminator::None,
            budget: DENSE_BUDGET,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// The options of `dynamics_low`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsLowOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The half width `eta` of the Lorentzian every spectral line is
    /// broadened with, of unit integral.
    pub broadening: f64,

    /// The terminator of the continued fraction of a diagonal spectrum,
    /// used when `b` is unset.
    pub terminator: DynamicsTerminator,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`.
    pub budget: usize,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// The options of the Lanczos searches of the ground level and of the
    /// low states.
    pub lanczos: EigensolverOpts,
}

impl Default for DynamicsLowOpts {
    /// Three hundred Krylov vectors, the half width `0.1`, no terminator,
    /// the dense budget, the cutoff `1e-9`, twenty low states and the
    /// default options of the Lanczos searches.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: 0.1,
            terminator: DynamicsTerminator::None,
            budget: DENSE_BUDGET,
            cutoff: 1e-9,
            max_states: 20,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// A dynamical correlation function on a grid of frequencies.
#[derive(Clone, Debug, PartialEq)]
pub struct Dynamics {
    /// The frequencies, in the order given.
    pub omega: Vec<f64>,

    /// `value[k][w]`: the correlation function of the `k`-th inverse
    /// temperature, one row for `dynamics_zero`, at `omega[w]`.
    pub value: Vec<Vec<Complex>>,

    /// `error[k][w]`: the standard error of `value[k][w]`, zero when no
    /// random start vector enters the trace.
    pub error: Vec<Vec<f64>>,

    /// `norm[k]`: the integral of the unbroadened spectrum of the `k`-th
    /// inverse temperature, `sum_n p_n <n|b a|n>` over the states the
    /// trace runs, with its standard error.
    pub norm: Vec<SampleEstimate>,
}

/// What one start vector adds at every inverse temperature, on the scale
/// of its `shift`: per row, the numerators of the correlation function
/// at every frequency, their sum, and the denominator they are divided
/// by.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Lines {
    /// The lowest Ritz value of the Krylov space of the start vector.
    pub(crate) shift: f64,

    /// One row per inverse temperature, of `2` numbers more than there
    /// are frequencies.
    pub(crate) rows: Vec<Vec<f64>>,
}

/// The inputs of a call.
#[derive(Clone, Copy)]
pub(crate) struct Call<'a> {
    /// The public function, first in the messages of refusals.
    pub(crate) caller: &'a str,

    /// The Hamiltonian.
    pub(crate) h: &'a Expr,

    /// The space.
    pub(crate) space: &'a Space,

    /// The inverse temperatures, none for `dynamics_zero`.
    pub(crate) betas: &'a [f64],

    /// The frequencies.
    pub(crate) omega: &'a [f64],

    /// What the engine reads of the options.
    pub(crate) opts: &'a Engine,

    /// The limits of the whole call.
    pub(crate) limits: Limits,
}

/// What the admissions, the spectra and the samples of a call read of
/// the options: an entry puts it together from its own options.
#[derive(Clone, Copy)]
pub(crate) struct Engine {
    /// Largest Krylov dimension per vector, the dimension of the block at
    /// most.
    pub(crate) krylov: usize,

    /// The half width of the Lorentzian every line of the engine is
    /// broadened with.
    pub(crate) broadening: f64,

    /// The terminator of the continued fraction of a diagonal spectrum.
    pub(crate) terminator: DynamicsTerminator,

    /// Start vectors per block, none for a call over enumerated states.
    pub(crate) samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub(crate) seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time.
    pub(crate) budget: usize,
}

impl Engine {
    /// The engine of a call over enumerated states, its lines broadened
    /// with the half width `broadening` and a diagonal spectrum closed by
    /// the `terminator`: the calls of `dynamics_zero` and `dynamics_low`.
    pub(crate) fn enumerated(
        krylov: usize,
        broadening: f64,
        terminator: DynamicsTerminator,
        budget: usize,
    ) -> Self {
        Self {
            krylov,
            broadening,
            terminator,
            samples: 0,
            seed: 0,
            budget,
        }
    }

    /// The same with `samples` random start vectors of the seed `seed` in
    /// a block: the call of `dynamics_thermal`.
    pub(crate) fn sampled(self, samples: usize, seed: u64) -> Self {
        Self {
            samples,
            seed,
            ..self
        }
    }

    /// The engine of a call that broadens no line of the engine and draws
    /// no start vector, the call of `conductivity`: nothing reads the four
    /// options left out.
    pub(crate) fn plain(krylov: usize, budget: usize) -> Self {
        Self::enumerated(krylov, 0.0, DynamicsTerminator::None, budget)
    }
}

/// The broadened spectrum of one state at every frequency, and the
/// weight of its unbroadened spectrum.
pub(crate) struct Spectrum {
    /// The spectrum at every frequency.
    pub(crate) value: Vec<Complex>,

    /// The integral of the unbroadened spectrum, `<w|v>`.
    pub(crate) weight: Complex,
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId, Sector};
    use crate::blocks::BlockBasis;
    use crate::error::Error;
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Action, Elem, Term};

    use crate::dense::Matrix;
    use crate::dense::eigh;
    use crate::models::heisenberg_model;
    use crate::testing::{fock_blocks, hubbard};

    use crate::dynamics_low;
    use crate::dynamics_zero;

    use std::f64::consts::PI;

    use crate::iterative::tridiagonalize;
    use crate::vector::inner;

    use super::super::continued::{continued, effective};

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

    /// The frequencies from `first` to `last` by the step `step`, the
    /// last one included.
    fn grid(first: f64, last: f64, step: f64) -> Vec<f64> {
        let count = ((last - first) / step).round() as usize + 1;
        (0..count).map(|n| first + step * n as f64).collect()
    }

    /// `L_eta(x)`, the Lorentzian of the half width `eta`, of unit
    /// integral.
    fn lorentz(eta: f64, x: f64) -> f64 {
        eta / (PI * (x * x + eta * eta))
    }

    /// The spin-1/2 Heisenberg chain of `sites` sites of the exchange
    /// `1`, open or a `ring`, in the `field` on `S^z`.
    fn chain(sites: usize, field: f64, ring: bool) -> Model {
        heisenberg_model(&Heisenberg {
            sites: vec![1; sites],
            bonds: (0..if ring { sites } else { sites - 1 })
                .map(|i| (i, (i + 1) % sites, 1.0, 1.0))
                .collect(),
            field,
        })
        .expect("model")
    }

    /// `S^z` of the site `site`.
    fn sz(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Sz(FactorId::new(site))])
    }

    /// `S^+` of the site `site`.
    fn splus(site: usize) -> Expr {
        Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(site))])
    }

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

    /// `c^dag_{i up} c_{j up} + h.c.`
    fn hopping(i: usize, j: usize) -> Expr {
        let (one, two) = (2 * i, 2 * j);
        Expr::from_terms(vec![
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(one)),
                    Elem::Annihilate(FactorId::new(two)),
                ],
            ),
            Term::new(
                Complex::ONE,
                vec![
                    Elem::Create(FactorId::new(two)),
                    Elem::Annihilate(FactorId::new(one)),
                ],
            ),
        ])
    }

    /// `a x` for the dense `a`.
    fn applied(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|m| (0..a.ncols()).map(|n| a.get(m, n) * x[n]).sum())
            .collect()
    }

    /// The column `k` of the dense `a`.
    fn column(a: &Matrix, k: usize) -> Vec<Complex> {
        (0..a.nrows()).map(|m| a.get(m, k)).collect()
    }

    /// The eigenstates of the Hamiltonian on the Fock `sector`.
    fn eigen(h: &Expr, space: &Space, sector: &Sector) -> (Vec<f64>, Matrix) {
        let dense = h.assemble(space, sector, sector, 0.0).expect("assemble");
        let (energies, vectors) = eigh(&dense).expect("eigh");
        (energies, vectors)
    }

    /// The states of the ground level of the Fock `sector`, each with
    /// the weight `1 / g`.
    fn ground(h: &Expr, space: &Space, sector: &Sector) -> Vec<(Sector, Vec<Complex>, f64)> {
        let (energies, vectors) = eigen(h, space, sector);
        let states: Vec<Vec<Complex>> = energies
            .iter()
            .enumerate()
            .filter(|(_, energy)| (**energy - energies[0]).abs() <= 1e-8)
            .map(|(k, _)| column(&vectors, k))
            .collect();
        let weight = 1.0 / states.len() as f64;
        states
            .into_iter()
            .map(|state| (sector.clone(), state, weight))
            .collect()
    }

    /// Every state of the Fock `sector` at the inverse temperature
    /// `beta`, with the weight `e^{-beta (E - E_min)} / Z`.
    fn thermal_states(
        h: &Expr,
        space: &Space,
        sector: &Sector,
        beta: f64,
    ) -> Vec<(Sector, Vec<Complex>, f64)> {
        let (energies, vectors) = eigen(h, space, sector);
        let weights: Vec<f64> = energies
            .iter()
            .map(|energy| (-beta * (energy - energies[0])).exp())
            .collect();
        let kept: f64 = weights.iter().sum();
        energies
            .iter()
            .zip(&weights)
            .enumerate()
            .map(|(n, (_, weight))| (sector.clone(), column(&vectors, n), weight / kept))
            .collect()
    }

    /// Every number of `value` within `tolerance` of `expected`, number
    /// by number.
    fn agree(value: &[Complex], expected: &[Complex], tolerance: f64, what: &str) {
        assert_eq!(value.len(), expected.len(), "{what}: the lengths");
        for (n, (x, y)) in value.iter().zip(expected).enumerate() {
            let missed = (*x - *y).abs();
            assert!(
                missed <= tolerance,
                "{what} at {n}: {x} against {y}, missed {missed:e}"
            );
        }
    }

    /// The explicit Lehmann sum `sum_n p_n sum_m <n|b|m><m|a|n>
    /// L_eta(omega - (E_m - E_n))` over the `states`, each with its
    /// source sector, its vector and its weight, at every frequency of
    /// the `grid` with its broadening: `a` maps the source to the sector
    /// `to_a` and `b` maps `to_b` back to it; by dense matrices.
    fn lehmann(
        h: &Expr,
        a: &Expr,
        b: Option<&Expr>,
        space: &Space,
        states: &[(Sector, Vec<Complex>, f64)],
        targets: (&Sector, &Sector),
        grid: (&[f64], f64),
    ) -> Vec<Complex> {
        let (to_a, to_b) = targets;
        let (omega, eta) = grid;
        let (energies, vectors) = eigen(h, space, to_a);
        let mut found = vec![Complex::ZERO; omega.len()];
        for (source, state, weight) in states {
            // the energy of the state, in its own sector
            let dense = h.assemble(space, source, source, 0.0).expect("assemble");
            let energy = inner(state, &applied(&dense, state)).re;
            // `v = a|n>` on the eigenstates of the target of `a`
            let image = applied(
                &a.assemble(space, source, to_a, 0.0).expect("assemble"),
                state,
            );
            let v: Vec<Complex> = (0..energies.len())
                .map(|m| inner(&column(&vectors, m), &image))
                .collect();
            // `w = b^dag|n>` there: `b` maps `to_b` to the source, its
            // adjoint maps the source to `to_b`
            let raised = match b {
                None => image,
                Some(b) => {
                    let back = b
                        .assemble(space, to_b, source, 0.0)
                        .expect("assemble")
                        .adjoint();
                    applied(&back, state)
                }
            };
            let w: Vec<Complex> = (0..energies.len())
                .map(|m| inner(&column(&vectors, m), &raised))
                .collect();
            for m in 0..energies.len() {
                let strength = Complex::from(*weight) * (w[m].conj() * v[m]);
                for (x, &omega) in found.iter_mut().zip(omega) {
                    *x += strength * Complex::from(lorentz(eta, omega - (energies[m] - energy)));
                }
            }
        }
        found
    }

    /// The peak of the resident set of the process, in bytes.
    fn peak() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .expect("status")
            .lines()
            .find_map(|line| {
                let kilo = line.strip_prefix("VmHWM:")?.trim();
                kilo.split_whitespace()
                    .next()
                    .map(|kb| kb.parse::<u64>().expect("kB") * 1024)
            })
            .expect("VmHWM")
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
            broadening: 0.2,
            ..DynamicsZeroOpts::default()
        };
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &ground(h, space, &sector),
            (&sector, &sector),
            (&omega, opts.broadening),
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

    /// The continued fraction of the Jacobi matrix of the Krylov space
    /// of `S^z_0|0>` on forty vectors: without a terminator it is the
    /// resolvent of the spectral measure at every point to `1e-12`; with
    /// the square root it falls as `|v|^2 / z` far from the real axis
    /// and takes the upper half-plane into the lower one. The terminator
    /// is the mean of the last quarter of the matrix, of all of it below
    /// four levels, and nothing without a coupling.
    #[test]
    fn the_continued_fraction_and_its_terminator() {
        let model = chain(10, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        let block = BlockBasis::Fock(sector.clone());
        let states = ground(h, space, &sector);
        let state = &states[0].1;
        // `S^z_0 |0>` and the Krylov space it spans
        let action = Action::on_block(space, &sz(0), &block, false).expect("action");
        let v = action.apply(state).expect("apply");
        let weight = inner(&v, &v).re;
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
                DynamicsTerminator::None,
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
            broadening: 0.15,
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
        let expected = lehmann(
            h,
            &splus(0),
            Some(&sminus(1)),
            space,
            &ground(h, space, &even),
            (&odd, &odd),
            (&omega, opts.broadening),
        );
        agree(&found.value[0], &expected, 1e-10, "the cross spectrum");
        assert!(expected.iter().any(|x| x.abs() > 0.1));
        let states = ground(h, space, &even);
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
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &ground(h, space, &even),
            (&even, &even),
            (&omega, opts.broadening),
        );
        agree(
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
            broadening: 0.2,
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
        agree(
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
            broadening: 0.1,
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
        agree(
            &low.value[0],
            &zero.value[0],
            1e-8,
            "the low states of the dimer at beta = 50",
        );
        assert!((low.norm[0].mean - zero.norm[0].mean).abs() <= 1e-8);

        let whole = Sector::new(&space, &[]).expect("sector");
        assert_eq!(whole.len(), 16);
        let expected = lehmann(
            &h,
            &a,
            None,
            &space,
            &thermal_states(&h, &space, &whole, 2.0),
            (&whole, &whole),
            (&omega, opts.broadening),
        );
        let opts = DynamicsLowOpts {
            cutoff: 0.0,
            ..low_of(&opts)
        };
        let low = dynamics_low(&h, &space, &blocks, &[2.0], &a, None, &omega, &opts)
            .expect("dynamics_low");
        agree(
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
            .map(|&omega| Complex::from(0.5 * lorentz(opts.broadening, omega)))
            .collect();
        agree(&zero.value[0], &expected, 1e-12, "the line of weight 1 / 2");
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
        agree(
            &low.value[0],
            &zero.value[0],
            1e-10,
            "the low states at beta = 50",
        );
        assert!((low.norm[0].mean - 0.5).abs() <= 1e-10);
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
    /// `cargo test --release --lib correlation::dynamics::tests::dynamics_heisenberg_l22 -- --ignored --exact --nocapture`.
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
            broadening: 0.1,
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
