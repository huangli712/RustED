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

/// The options of `dynamics_thermal`.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsThermalOpts {
    /// Largest Krylov dimension per vector an operator is applied to,
    /// the dimension of the block at most.
    pub krylov: usize,

    /// The half width `eta` of the Lorentzian every spectral line is
    /// broadened with, of unit integral.
    pub broadening: f64,
    /// Start vectors per block. A block of fewer than two gives no
    /// standard error.
    pub samples: usize,

    /// Seed of the pseudo-random generator of the start vectors.
    pub seed: u64,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors of the start vectors handled at the same time, as
    /// `FtlmOpts::budget`.
    pub budget: usize,
}

impl Default for DynamicsThermalOpts {
    /// Three hundred Krylov vectors, the half width `0.1`, twenty start
    /// vectors, the seed `1` and the dense budget.
    fn default() -> Self {
        Self {
            krylov: 300,
            broadening: 0.1,
            samples: 20,
            seed: 1,
            budget: DENSE_BUDGET,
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

/// One start vector of a sharded estimate, as a part keeps it: the
/// position `b` of its block in the complete list of the blocks, its
/// number `i` among the start vectors of the block, and what it adds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    /// The position of the block in the complete list of the blocks.
    pub(crate) b: usize,

    /// The number of the start vector among those of the block.
    pub(crate) i: usize,

    /// The lowest Ritz value of the start vector and what it adds.
    pub(crate) lines: Lines,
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
    use crate::blocks::{BlockBasis, Projection};
    use crate::error::Error;
    use crate::iterative::Krylov;
    use crate::models::{Heisenberg, Model};
    use crate::ops::{Action, Elem, Term};

    use crate::dense::Matrix;
    use crate::dense::eigh;
    use crate::models::heisenberg_model;
    use crate::testing::{fock_blocks, hubbard};

    use crate::shard::Shard;

    use crate::{dynamics_merge, dynamics_thermal, dynamics_thermal_part};

    use crate::dynamics_low;
    use crate::dynamics_zero;

    use std::f64::consts::PI;

    use crate::iterative::tridiagonalize;
    use crate::vector::inner;

    use super::super::continued::{continued, effective};
    use super::super::jump::{Places, jump_of};
    use super::super::sampling::sample;
    use super::super::{Held, gaussian_start};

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

    /// `sum_j e^{-beta (theta_j - shift)} |j><j|` over the Ritz states
    /// of the Krylov `space`, densely on the states of its block.
    fn projected(space: &Krylov, beta: f64, shift: f64) -> Matrix {
        let (theta, vectors) = space.eigen().expect("eigen");
        let dim = space.basis()[0].len();
        let mut out = Matrix::zeros_shape(dim, dim);
        for (j, &theta) in theta.iter().enumerate() {
            let mut ritz = vec![Complex::ZERO; dim];
            for (n, q) in space.basis().iter().enumerate() {
                let c = vectors.get(n, j);
                for (x, &y) in ritz.iter_mut().zip(q) {
                    *x += c * y;
                }
            }
            let weight = Complex::from((-beta * (theta - shift)).exp());
            for (m, &up) in ritz.iter().enumerate() {
                for (n, &down) in ritz.iter().enumerate() {
                    out.add_to(m, n, weight * up * down.conj());
                }
            }
        }
        out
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

    /// The `Sz = 0` sector of the chain of eight sites, 70 states, with
    /// `a = S^z_0` at `beta = 2` on the complete Krylov space, where what
    /// a start vector adds is exact: with 32 start vectors the spectrum
    /// is the explicit thermal Lehmann sum within three standard errors
    /// at every frequency, and `norm` is `<a^2> = 1 / 4` within three
    /// errors and `1e-12`; with eight start vectors in two shards the
    /// merge is the call itself; a
    /// start vector of thirty vectors gives the numerator and the
    /// denominator of its two Krylov spaces, computed densely, to
    /// `1e-10`; with `a` the identity `norm` is `1`.
    #[test]
    fn the_thermal_spectrum() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 70);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let opts = DynamicsThermalOpts {
            krylov: 70,
            broadening: 0.2,
            samples: 32,
            ..DynamicsThermalOpts::default()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        assert_eq!(found.omega, omega);
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, opts.broadening),
        );
        assert_eq!(found.value.len(), 1);
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            let missed = (*x - *y).abs();
            assert!(
                missed <= 3.0 * bar,
                "at {n}: {x} against {y}, missed {missed:e}, the bar {bar}"
            );
        }
        assert!(found.error[0].iter().all(|&error| error > 0.0));
        assert!(
            (found.norm[0].mean - 0.25).abs() <= 3.0 * found.norm[0].error,
            "{} +- {}",
            found.norm[0].mean,
            found.norm[0].error
        );
        assert!((found.norm[0].mean - 0.25).abs() <= 1e-12);

        // eight start vectors in two shards: the merge is the call itself
        let opts = DynamicsThermalOpts {
            samples: 8,
            ..opts.clone()
        };
        let whole = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        let first = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(0, 2).expect("shard"),
        )
        .expect("part");
        let second = dynamics_thermal_part(
            h,
            space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(1, 2).expect("shard"),
        )
        .expect("part");
        assert_eq!(first.samples.len(), 4);
        assert_eq!(second.samples.len(), 4);
        let merged = dynamics_merge(&[first.clone(), second.clone()]).expect("merge");
        assert_eq!(merged, whole);
        // one start vector of thirty vectors: its numerator and its
        // denominator are those of the two Krylov spaces, computed
        // densely
        let opts = DynamicsThermalOpts {
            krylov: 30,
            ..opts.clone()
        };
        let engine = Engine::enumerated(
            opts.krylov,
            opts.broadening,
            DynamicsTerminator::None,
            opts.budget,
        )
        .sampled(opts.samples, opts.seed);
        let call = Call {
            caller: "test",
            h,
            space,
            betas: &[beta],
            omega: &omega,
            opts: &engine,
            limits: Limits::new(opts.budget).expect("limits"),
        };
        let mut held = Held::default();
        let mut places = Places::new(&blocks);
        places.ensure(&call, 0, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jump = jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump");
        let target = jump.target(0).expect("target");
        places.ensure(&call, target, &mut held).expect("place");
        let source = places.at(0, call.limits.total).expect("place");
        let place = places.at(target, call.limits.total).expect("place");
        let lines = sample(&call, opts.seed, 0, 0, source, &jump, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, sector.len(), &[]);
        let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
        let first = tridiagonalize(sector.len(), &matvec, &start, 30).expect("tridiagonalize");
        let image = jump.apply("test", &start, None, place).expect("apply");
        let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
        let second = tridiagonalize(sector.len(), &matvec, &image, 30).expect("tridiagonalize");
        let dense = a.assemble(space, &sector, &sector, 0.0).expect("assemble");
        let boltzmann = projected(&first, beta, lines.shift);
        let window = projected(&second, 0.0, 0.0);
        let numerator = inner(
            &start,
            &applied(
                &boltzmann,
                &applied(
                    &dense.adjoint(),
                    &applied(&window, &applied(&dense, &start)),
                ),
            ),
        )
        .re;
        let denominator = inner(&start, &applied(&boltzmann, &start)).re;
        assert!(
            (lines.rows[0][omega.len()] - numerator).abs() <= 1e-10 * numerator.abs(),
            "{} against {numerator}",
            lines.rows[0][omega.len()]
        );
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator.abs(),
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // `a` the identity: every numerator is its denominator
        let identity = Expr::new(Complex::ONE, vec![]);
        let opts = DynamicsThermalOpts {
            krylov: 70,
            ..opts.clone()
        };
        let found = dynamics_thermal(h, space, &blocks, &[beta], &identity, &omega, &opts)
            .expect("dynamics_thermal");
        assert!(
            (found.norm[0].mean - 1.0).abs() <= 1e-12,
            "{}",
            found.norm[0].mean
        );
        // every numerator is its denominator: no standard error beyond
        // the rounding
        assert!(found.norm[0].error <= 1e-12, "{}", found.norm[0].error);
        assert!(found.error[0].iter().all(|&error| error <= 1e-12));
    }

    /// The image of a start vector may lie in an invariant subspace
    /// smaller than the Krylov space asked for: on the one-particle block
    /// of the four-site Hubbard chain, eight states, `n_1` maps every
    /// vector onto one basis state, whose Krylov space, that of the four
    /// spin-down orbitals, ends after four vectors. A start vector of six
    /// vectors asked for adds the numerator and the denominator of its two
    /// Krylov spaces, computed densely with the four vectors of the second,
    /// to `1e-10`; the thermal and the zero-temperature calls stand, and
    /// two shards merge into the call.
    #[test]
    fn the_image_of_a_start_vector_ends_its_krylov_space() {
        let (space, h) = hubbard(4, 1.0, 2.0, 0.5);
        let sector = Sector::new(&space, &[Charge::NFermion(1)]).expect("sector");
        assert_eq!(sector.len(), 8);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = Expr::new(Complex::ONE, vec![Elem::Number(FactorId::new(1))]);
        let omega = grid(-2.5, 2.5, 0.1);
        let beta = 2.0;
        let opts = DynamicsThermalOpts {
            krylov: 6,
            broadening: 0.2,
            samples: 8,
            ..DynamicsThermalOpts::default()
        };
        let whole = dynamics_thermal(&h, &space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        assert!(whole.value[0].iter().all(|x| x.is_finite()));
        let found = dynamics_zero(
            &h,
            &space,
            &blocks,
            &a,
            None,
            &omega,
            &DynamicsZeroOpts {
                krylov: opts.krylov,
                broadening: opts.broadening,
                ..DynamicsZeroOpts::default()
            },
        )
        .expect("dynamics_zero");
        assert!(found.value[0].iter().all(|x| x.is_finite()));
        let first = dynamics_thermal_part(
            &h,
            &space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(0, 2).expect("shard"),
        )
        .expect("part");
        let second = dynamics_thermal_part(
            &h,
            &space,
            &blocks,
            &[beta],
            &a,
            &omega,
            &opts,
            Shard::new(1, 2).expect("shard"),
        )
        .expect("part");
        assert_eq!(dynamics_merge(&[first, second]).expect("merge"), whole);

        // one start vector: its numerator and its denominator are those of
        // its two Krylov spaces, computed densely; the second ends after
        // four of the six vectors asked for
        let engine = Engine::enumerated(
            opts.krylov,
            opts.broadening,
            DynamicsTerminator::None,
            opts.budget,
        )
        .sampled(opts.samples, opts.seed);
        let call = Call {
            caller: "test",
            h: &h,
            space: &space,
            betas: &[beta],
            omega: &omega,
            opts: &engine,
            limits: Limits::new(opts.budget).expect("limits"),
        };
        let mut held = Held::default();
        let mut places = Places::new(&blocks);
        places.ensure(&call, 0, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jump = jump_of("test", &space, &blocks, 0, &a, peak, resident).expect("jump");
        let target = jump.target(0).expect("target");
        places.ensure(&call, target, &mut held).expect("place");
        let source = places.at(0, call.limits.total).expect("place");
        let place = places.at(target, call.limits.total).expect("place");
        let lines = sample(&call, opts.seed, 0, 0, source, &jump, Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, sector.len(), &[]);
        let matvec = |x: &[Complex]| source.hamiltonian.apply(x);
        let first = tridiagonalize(sector.len(), &matvec, &start, 6).expect("tridiagonalize");
        let image = jump.apply("test", &start, None, place).expect("apply");
        let matvec = |x: &[Complex]| place.hamiltonian.apply(x);
        let second = tridiagonalize(sector.len(), &matvec, &image, 6).expect("tridiagonalize");
        assert_eq!(second.basis().len(), 4);
        let dense = a.assemble(&space, &sector, &sector, 0.0).expect("assemble");
        let boltzmann = projected(&first, beta, lines.shift);
        let window = projected(&second, 0.0, 0.0);
        let numerator = inner(
            &start,
            &applied(
                &boltzmann,
                &applied(
                    &dense.adjoint(),
                    &applied(&window, &applied(&dense, &start)),
                ),
            ),
        )
        .re;
        let denominator = inner(&start, &applied(&boltzmann, &start)).re;
        assert!(
            (lines.rows[0][omega.len()] - numerator).abs() <= 1e-10 * numerator.abs(),
            "{} against {numerator}",
            lines.rows[0][omega.len()]
        );
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator.abs(),
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );
    }

    /// The standard errors are the spread over independent groups: on
    /// the `Sz = 0` sector of the chain of six sites, 20 states, `a =
    /// S^z_0`, `beta = 2`, forty groups of 32 start vectors of their own
    /// seeds each give an estimate of the explicit thermal Lehmann sum;
    /// over the groups the root mean square of the deviations in units of
    /// the standard error lies between `0.5` and `1.8` at every frequency
    /// and between `0.7` and `1.4` over all of them, and no group is
    /// pulled more than four. The Jackknife error of a heavy-tailed
    /// sample is an approximation: on the sector of 70 states eight start
    /// vectors, the number the plan names, miss the spread by up to a
    /// factor of three.
    #[test]
    fn the_standard_errors_are_the_spread_over_the_groups() {
        let model = chain(6, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let sector = Sector::new(space, &[Charge::Sz2(0)]).expect("sector");
        assert_eq!(sector.len(), 20);
        let blocks = [BlockBasis::Fock(sector.clone())];
        let a = sz(0);
        let omega = grid(-1.0, 2.0, 0.05);
        let beta = 2.0;
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &thermal_states(h, space, &sector, beta),
            (&sector, &sector),
            (&omega, 0.2),
        );
        let (groups, per) = (40, 32);
        let mut squares = vec![0.0; omega.len()];
        let (mut all, mut largest) = (0.0f64, 0.0f64);
        for group in 0..groups {
            let opts = DynamicsThermalOpts {
                krylov: sector.len(),
                broadening: 0.2,
                samples: per,
                seed: 1 + group as u64,
                ..DynamicsThermalOpts::default()
            };
            let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
                .expect("dynamics_thermal");
            for (n, (square, (x, y))) in squares
                .iter_mut()
                .zip(found.value[0].iter().zip(&expected))
                .enumerate()
            {
                let pulled = (x.re - y.re) / found.error[0][n];
                *square += pulled * pulled;
                all += pulled * pulled;
                largest = largest.max(pulled.abs());
            }
        }
        for (n, square) in squares.iter().enumerate() {
            let rms = (square / groups as f64).sqrt();
            assert!((0.5..=1.8).contains(&rms), "at {n}: {rms}");
        }
        let rms = (all / (groups * omega.len()) as f64).sqrt();
        assert!(
            (0.7..=1.4).contains(&rms),
            "over all the frequencies: {rms}"
        );
        assert!(
            largest <= 4.0,
            "the largest deviation in units of the standard error: {largest}"
        );
    }

    /// The `Sz = 3` and `Sz = 4` sectors of the chain of eight sites
    /// with `a = S^+_0`: the first is mapped into the second through the
    /// transition table, the second, one state with every spin up taken
    /// as a block of an identity transform, to nothing. What a start
    /// vector of the first adds is exact at every frequency, against the
    /// dense propagation; a start vector of the second adds a numerator
    /// of zero and a denominator of one; and the thermal
    /// self-correlation of 64 start vectors is the explicit Lehmann sum
    /// over both sectors, the extinguished state carrying its weight,
    /// within four standard errors.
    #[test]
    fn a_block_the_operator_extinguishes_keeps_its_denominator() {
        let model = chain(8, 0.0, false);
        let (space, h) = (&model.space, &model.hamiltonian);
        let lower = Sector::new(space, &[Charge::Sz2(6)]).expect("sector");
        let upper = Sector::new(space, &[Charge::Sz2(8)]).expect("sector");
        assert_eq!((lower.len(), upper.len()), (8, 1));
        let blocks = [
            BlockBasis::Fock(lower.clone()),
            BlockBasis::Projected(Projection::identity(upper.clone())),
        ];
        let a = splus(0);
        let omega = grid(0.0, 2.0, 0.05);
        let beta = 3.0;
        let opts = DynamicsThermalOpts {
            krylov: 8,
            samples: 64,
            ..DynamicsThermalOpts::default()
        };
        // how `a` leaves the first block and extinguishes the second
        let engine = Engine::enumerated(
            opts.krylov,
            opts.broadening,
            DynamicsTerminator::None,
            opts.budget,
        )
        .sampled(opts.samples, opts.seed);
        let call = Call {
            caller: "test",
            h,
            space,
            betas: &[beta],
            omega: &omega,
            opts: &engine,
            limits: Limits::new(opts.budget).expect("limits"),
        };
        let mut held = Held::default();
        let mut places = Places::new(&blocks);
        places.ensure(&call, 0, &mut held).expect("place");
        places.ensure(&call, 1, &mut held).expect("place");
        let (peak, resident) = held.allowances(call.limits).expect("allowances");
        let jumps = [
            jump_of("test", space, &blocks, 0, &a, peak, resident).expect("jump"),
            jump_of("test", space, &blocks, 1, &a, peak, resident).expect("jump"),
        ];
        assert_eq!(jumps[0].target(0), Some(1));
        assert_eq!(jumps[1].target(1), None);
        let source = places.at(0, call.limits.total).expect("place");
        let place = places.at(1, call.limits.total).expect("place");

        // the extinguished block: a numerator of zero and a denominator
        // of one
        let lines = sample(&call, opts.seed, 1, 0, place, &jumps[1], None).expect("sample");
        assert!(lines.rows[0][..=omega.len()].iter().all(|&x| x == 0.0));
        assert_eq!(lines.rows[0][omega.len() + 1], 1.0);

        // a start vector of the other block against the dense
        // propagation: the start vector on the eigenstates of its
        // sector, its image on the one state of the other
        let lines = sample(&call, opts.seed, 0, 0, source, &jumps[0], Some(place)).expect("sample");
        let start = gaussian_start(opts.seed, 0, 0, lower.len(), &[]);
        let (e, vectors) = eigen(h, space, &lower);
        let (up, up_vectors) = eigen(h, space, &upper);
        let c: Vec<Complex> = (0..e.len())
            .map(|n| inner(&column(&vectors, n), &start))
            .collect();
        let dense = a.assemble(space, &lower, &upper, 0.0).expect("assemble");
        let amplitude = inner(&column(&up_vectors, 0), &applied(&dense, &start));
        let weights: Vec<f64> = e
            .iter()
            .map(|energy| (-beta * (energy - lines.shift)).exp())
            .collect();
        for (n, &omega) in omega.iter().enumerate() {
            let expected: f64 = (0..e.len())
                .map(|k| {
                    let a_k = inner(
                        &column(&up_vectors, 0),
                        &applied(&dense, &column(&vectors, k)),
                    );
                    weights[k]
                        * (c[k].conj() * a_k.conj() * amplitude).re
                        * lorentz(opts.broadening, omega - (up[0] - e[k]))
                })
                .sum();
            assert!(
                (lines.rows[0][n] - expected).abs() <= 1e-12,
                "at {n}: {} against {expected}",
                lines.rows[0][n]
            );
        }
        let denominator: f64 = (0..e.len()).map(|k| weights[k] * c[k].abs_sqr()).sum();
        assert!(
            (lines.rows[0][omega.len() + 1] - denominator).abs() <= 1e-12 * denominator,
            "{} against {denominator}",
            lines.rows[0][omega.len() + 1]
        );

        // the thermal self-correlation: the explicit average over both
        // sectors, the extinguished state carrying its weight alone
        let origin = e[0].min(up[0]);
        let mut states: Vec<(Sector, Vec<Complex>, f64)> = e
            .iter()
            .enumerate()
            .map(|(k, &energy)| {
                (
                    lower.clone(),
                    column(&vectors, k),
                    (-beta * (energy - origin)).exp(),
                )
            })
            .collect();
        states.push((
            upper.clone(),
            column(&up_vectors, 0),
            (-beta * (up[0] - origin)).exp(),
        ));
        let kept: f64 = states.iter().map(|(_, _, weight)| weight).sum();
        let states: Vec<(Sector, Vec<Complex>, f64)> = states
            .into_iter()
            .map(|(sector, state, weight)| (sector, state, weight / kept))
            .collect();
        let expected = lehmann(
            h,
            &a,
            None,
            space,
            &states,
            (&upper, &upper),
            (&omega, opts.broadening),
        );
        assert!(expected.iter().any(|y| y.abs() > 0.01));
        let found = dynamics_thermal(h, space, &blocks, &[beta], &a, &omega, &opts)
            .expect("dynamics_thermal");
        for (n, (x, (y, &bar))) in found.value[0]
            .iter()
            .zip(expected.iter().zip(&found.error[0]))
            .enumerate()
        {
            assert!(
                (*x - *y).abs() <= 4.0 * bar,
                "at {n}: {x} against {y}, the bar {bar}"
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
