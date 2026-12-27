//
// Project : RustED (风荷)
// File    : src/realtime/state.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the evolution of a state vector in real time, with the
//           single-time expectation values and the entanglement entropy
//

use std::slice::from_ref;

use fir::complex::Complex;

use fir::linalg::slice_dotc;

use crate::assembly::Action;
use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::krylov::PropagatorOpts;
use crate::operators::Expr;

use crate::blocks::check_block;
use crate::entanglement::{reduced_pure_state, von_neumann_entropy};
use crate::krylov::exp_iht;
use crate::symmetry::check_block_invariance;

/// The options of the evolution of a state.
#[derive(Clone)]
pub struct StateOpts {
    /// The single-time observables, measured on every recorded step:
    /// operators that stay in the block, a Fock sector or a projection.
    pub observables: Vec<Expr>,

    /// The factors of a subsystem: given, the entanglement entropy of
    /// the subsystem is computed on every recorded step.
    pub system: Option<Vec<FactorId>>,

    /// The largest number of Krylov vectors of a step, given to
    /// `exp_iht`: `0` leaves it to its certificate.
    pub krylov: usize,

    /// The relative error every step is certified to by `exp_iht`,
    /// `1e-12` by default. Its certificate carries a rounding margin
    /// that grows with the number of vectors, with the length of the
    /// step and with the width of the spectrum: with `krylov` left to
    /// the certificate, a step whose length times the width of the
    /// spectrum is above `2.2` is certified on the default tolerance
    /// with `16` vectors alone, and the evolution then ends in
    /// `Error::NotConverged` unless the tolerance is larger or the
    /// steps shorter.
    pub tolerance: f64,

    /// The state vector is recorded on every recorded step too:
    /// `StateTrajectory::states` then holds the state of each of them in
    /// the basis of the block, `16` bytes per amplitude, and is empty
    /// otherwise.
    pub keep_state: bool,
}

impl Default for StateOpts {
    /// No observable, no subsystem, the state not recorded, the basis
    /// left to the certificate and the tolerance of `exp_iht`.
    fn default() -> Self {
        StateOpts {
            observables: Vec::new(),
            system: None,
            krylov: 0,
            tolerance: 1e-12,
            keep_state: false,
        }
    }
}

/// The evolution of a state: what was recorded on the way.
#[derive(Clone, Debug)]
pub struct StateTrajectory {
    /// The times of the recorded steps, `k dt` at the step `k`: the
    /// step `0` and then every `stride` steps.
    pub times: Vec<f64>,

    /// `expectations[o][k]`, the expectation value of the observable
    /// `o` on the recorded step `k`.
    pub expectations: Vec<Vec<Complex>>,

    /// `entropies[k]`, the entanglement entropy of the subsystem on the
    /// recorded step `k`: empty without a subsystem.
    pub entropies: Vec<f64>,

    /// `states[k]`, the state vector on the recorded step `k`, in the
    /// basis of the block: empty unless `StateOpts::keep_state` is set.
    pub states: Vec<Vec<Complex>>,

    /// The largest difference of the norm of the state from that of
    /// the start over the steps, the diagnostic of `exp_iht`.
    pub norm_error: f64,

    /// `|<H>_final - <H>_initial|` under the constant Hamiltonian of
    /// `evolve_quench`, which conserves it: zero from `evolve_state`.
    pub energy_error: f64,
}

/// The tolerance an observable on a projected block is judged by
/// `check_block_invariance` with.
const BLOCK_TOLERANCE: f64 = 1e-12;

/// The recording of an evolution on a block.
struct Run<'a, 'b> {
    /// The options of the propagator of a step.
    propagator: PropagatorOpts,

    /// The observables on the block.
    observables: Vec<Action<'a>>,

    /// The subsystem whose entropy is recorded.
    system: Option<&'b [FactorId]>,

    /// What was recorded.
    times: Vec<f64>,

    /// The expectation value of every observable on every recorded
    /// step.
    expectations: Vec<Vec<Complex>>,

    /// The entropy of the subsystem on every recorded step.
    entropies: Vec<f64>,

    /// Whether the state vector is recorded.
    keep_state: bool,

    /// The state vector on every recorded step.
    states: Vec<Vec<Complex>>,

    /// The largest difference of the norm of the state from that of the
    /// start.
    norm_error: f64,

    /// The change of the energy.
    energy_error: f64,
}

impl<'a, 'b> Run<'a, 'b> {
    /// The recording on the block `basis` of the observables and of the
    /// subsystem of `opts`.
    ///
    /// # Errors
    /// Returns the errors of `observable`.
    fn new(
        space: &Space,
        basis: &'a BlockBasis,
        opts: &'b StateOpts,
    ) -> Result<Run<'a, 'b>, Error> {
        let observables: Vec<Action<'a>> = opts
            .observables
            .iter()
            .map(|expr| observable(space, expr, basis))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Run {
            propagator: PropagatorOpts {
                krylov: opts.krylov,
                tolerance: opts.tolerance,
                ..PropagatorOpts::default()
            },
            expectations: vec![Vec::new(); observables.len()],
            observables,
            system: opts.system.as_deref(),
            times: Vec::new(),
            entropies: Vec::new(),
            keep_state: opts.keep_state,
            states: Vec::new(),
            norm_error: 0.0,
            energy_error: 0.0,
        })
    }

    /// Record the state `psi` on the step `step` of the width `dt`.
    ///
    /// # Errors
    /// Returns the errors of the observables, of `reduced_pure_state` and of
    /// `von_neumann_entropy`.
    fn record(
        &mut self,
        space: &Space,
        basis: &BlockBasis,
        step: usize,
        dt: f64,
        psi: &[Complex],
    ) -> Result<(), Error> {
        self.times.push(step as f64 * dt);
        if self.keep_state {
            self.states.push(psi.to_vec());
        }
        for (action, values) in self.observables.iter().zip(&mut self.expectations) {
            values.push(expectation(action, psi)?);
        }
        if let Some(system) = self.system {
            let rho = reduced_pure_state(space, system, basis, psi)?;
            self.entropies.push(von_neumann_entropy(&rho)?);
        }
        Ok(())
    }

    /// One step of the width `dt` under the Hamiltonian whose action on
    /// the block is `action`: the state becomes `e^{-iH dt}` applied to
    /// it.
    ///
    /// # Errors
    /// Returns the errors of `exp_iht` and of the product.
    fn advance(&mut self, psi: &mut Vec<Complex>, dt: f64, action: &Action) -> Result<(), Error> {
        let step = exp_iht(psi.len(), |x| action.apply(x), psi, &[dt], &self.propagator)?;
        *psi = step.vectors.into_iter().next().expect("one time");
        self.norm_error = self.norm_error.max(step.norm_error);
        Ok(())
    }

    /// What was recorded.
    fn into_evolution(self) -> StateTrajectory {
        StateTrajectory {
            times: self.times,
            expectations: self.expectations,
            entropies: self.entropies,
            states: self.states,
            norm_error: self.norm_error,
            energy_error: self.energy_error,
        }
    }
}

/// The evolution of the state `psi` on the block `basis` of `space`
/// under the piecewise-constant Hamiltonian `steps`: `steps[k]` acts on
/// `[k dt, (k + 1) dt)`, a driven Hamiltonian being sampled by the
/// caller at the midpoints of the steps (`midpoint_steps`). A
/// coefficient of a step that depends on the time is read at the start
/// `t_k = k dt` of the step and held there. The state is recorded at
/// the step `0` and then every `stride` steps, the
/// observables of `opts` measured, the entropy of its subsystem computed and
/// the state vector kept when `opts.keep_state` is set. Every step is one
/// action of `exp_iht` on the state, the product being the action of the step
/// on the block, certified to the `tolerance` of `opts`.
///
/// # Errors
/// Returns `Error::InvalidInput` for a step `dt` that is not finite and
/// positive, a `stride` of `0`, no step, a state without one amplitude
/// per state of the block and an observable that leaves the block; the
/// errors of `Action::on_block` for the step Hamiltonians and the
/// errors of `exp_iht`, among them `Error::NotConverged` when a step is
/// not certified.
pub fn evolve_state(
    space: &Space,
    steps: &[Expr],
    basis: &BlockBasis,
    psi: &[Complex],
    dt: f64,
    stride: usize,
    opts: &StateOpts,
) -> Result<StateTrajectory, Error> {
    check("evolve_state", basis, psi, dt, stride)?;
    if steps.is_empty() {
        return Err(Error::InvalidInput(
            "evolve_state: at least one step is needed".to_owned(),
        ));
    }
    let mut run = Run::new(space, basis, opts)?;
    let mut state = psi.to_vec();
    run.record(space, basis, 0, dt, &state)?;
    for (k, step) in steps.iter().enumerate() {
        // a coefficient depending on the time is read at the start of the
        // step and held there
        let frozen = step.clone().freeze(k as f64 * dt);
        let action = Action::on_block(space, &frozen, basis, true)?;
        run.advance(&mut state, dt, &action)?;
        if (k + 1) % stride == 0 {
            run.record(space, basis, k + 1, dt, &state)?;
        }
    }
    Ok(run.into_evolution())
}

/// The evolution of the state `psi` on the block `basis` of `space`
/// under the constant Hamiltonian `h` for the `nt` steps of `dt`:
/// `evolve_state` with `nt` repetitions of `h`, the operator being
/// built once. The state is recorded as `evolve_state` records it, and
/// `energy_error` is the change of `<H>` from the first step to the
/// last, which the evolution conserves.
///
/// # Errors
/// Returns `Error::InvalidInput` for a step `dt` that is not finite and
/// positive, no step, a `stride` of `0`, a state without one amplitude
/// per state of the block and an observable that leaves the block; the
/// errors of `Action::on_block` and the errors of `exp_iht`, among them
/// `Error::NotConverged` when a step is not certified.
#[allow(clippy::too_many_arguments)]
pub fn evolve_quench(
    space: &Space,
    h: &Expr,
    basis: &BlockBasis,
    psi: &[Complex],
    dt: f64,
    nt: usize,
    stride: usize,
    opts: &StateOpts,
) -> Result<StateTrajectory, Error> {
    check("evolve_quench", basis, psi, dt, stride)?;
    if nt == 0 {
        return Err(Error::InvalidInput(
            "evolve_quench: at least one step is needed".to_owned(),
        ));
    }
    let mut run = Run::new(space, basis, opts)?;
    let action = Action::on_block(space, h, basis, true)?;
    let mut state = psi.to_vec();
    run.record(space, basis, 0, dt, &state)?;
    let first = expectation(&action, &state)?;
    for k in 0..nt {
        run.advance(&mut state, dt, &action)?;
        if (k + 1) % stride == 0 {
            run.record(space, basis, k + 1, dt, &state)?;
        }
    }
    run.energy_error = (expectation(&action, &state)? - first).abs();
    Ok(run.into_evolution())
}

/// What an evolution needs: a step, a stride and a state.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for a block without a state, and for a
/// step, a stride or a state that is not usable.
pub(crate) fn check(
    name: &str,
    basis: &BlockBasis,
    psi: &[Complex],
    dt: f64,
    stride: usize,
) -> Result<(), Error> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "{name}: the step must be finite and positive, got {dt}"
        )));
    }
    if stride == 0 {
        return Err(Error::InvalidInput(format!(
            "{name}: the stride must be at least 1"
        )));
    }
    check_block(basis, name)?;
    if psi.len() != basis.len() {
        return Err(Error::InvalidInput(format!(
            "{name}: the state has {} amplitudes for the {} states of the block",
            psi.len(),
            basis.len()
        )));
    }
    Ok(())
}

/// The observable on the block, refused when it leaves it: on a Fock
/// block by the leak rule of `Action::on_block`, on a projected one by
/// `check_block_invariance`, the compression of an operator that leaves
/// the block being defined all the same.
///
/// # Errors
///
/// Returns the errors of `check_block_invariance`.
pub(crate) fn observable<'a>(
    space: &Space,
    expr: &Expr,
    basis: &'a BlockBasis,
) -> Result<Action<'a>, Error> {
    if matches!(basis, BlockBasis::Projected(_)) {
        check_block_invariance(space, expr, from_ref(basis), BLOCK_TOLERANCE)?;
    }
    Action::on_block(space, expr, basis, false)
}

/// `<psi|A|psi>` for the operator whose action on the block is
/// `action`.
///
/// # Errors
///
/// Returns the errors of the action of the operator on the state.
pub(crate) fn expectation(action: &Action, psi: &[Complex]) -> Result<Complex, Error> {
    let image = action.apply(psi)?;
    Ok(slice_dotc(psi, &image))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use std::f64::consts::FRAC_1_SQRT_2;

    use fir::linalg::DenseMat;

    use fir::math::max_abs_diff;

    use crate::diagonalization::DiagOpts;
    use crate::hilbert::{Charge, Factor, Sector, Spin};
    use crate::krylov::EigensolverOpts;
    use crate::models::{Exchange, Hopping, Lattice, Model};
    use crate::operators::{Coef, Elem, Term};
    use crate::realtime::{EvolutionOpts, SpectralQuench, TrackSpec};
    use crate::symmetry::Translation;
    use crate::thermal::TpqOpts;

    use crate::dense::eigh;
    use crate::diagonalization::{diagonalize, diagonalize_lowest};
    use crate::entanglement::{reduced_ensemble, von_neumann_entropy};
    use crate::models::{heisenberg_lattice, hubbard_lattice};
    use crate::realtime::{drive, midpoint_steps};
    use crate::testing::{fock_blocks, hubbard, ring_translation};
    use crate::thermal::canonical_tpq;

    /// `<S^z_0 S^z_r(t)>` of the anisotropy quench of the ring of 14
    /// spins, `j = 0.4` and `delta = 2.5` before and `1` and `1` after, in
    /// the sector
    /// `Sz = 0`: `r = 0..7` and `t = 0..5`, by
    /// `ref_state_evolution.py`.
    const REFERENCE: [[f64; 8]; 6] = [
        [
            0.2500000000000001,
            -0.21263031372430363,
            0.1767351821911263,
            -0.17350276905651416,
            0.16924278202014836,
            -0.16846168926530322,
            0.16734103837988226,
            -0.16744846109007167,
        ],
        [
            0.2500000000000006,
            -0.1404442241125122,
            0.04716683880006429,
            -0.056844404013130706,
            0.05146779453887621,
            -0.05311311302063858,
            0.053638449096594286,
            -0.05374268257850678,
        ],
        [
            0.25000000000000017,
            -0.1291445289059367,
            0.04256831827119445,
            -0.02057067169209554,
            -0.014942425173578112,
            0.00939181884838488,
            -0.022131908118470663,
            0.01965879354100363,
        ],
        [
            0.2500000000000001,
            -0.12810768089756358,
            0.03704505548220077,
            -0.013356067081038571,
            -0.006387817492993055,
            0.023687046442105526,
            -0.05781273592989491,
            0.03986439895436815,
        ],
        [
            0.2500000000000001,
            -0.13066196716297948,
            0.04478285906748191,
            -0.03226137224372583,
            0.008510206262644829,
            -0.02649276935311459,
            0.02619161657804957,
            -0.03013714629671282,
        ],
        [
            0.25000000000000006,
            -0.16108444871822972,
            0.0890929464056336,
            -0.09514746453384715,
            0.09298717357622431,
            -0.09535301417989152,
            0.09187493308518485,
            -0.09474025127014889,
        ],
    ];

    /// The XXZ ring or the open chain of `n` spins of the exchange `j` at
    /// the anisotropy `delta`, the convention of `Heisenberg`.
    fn heisenberg(n: usize, j: f64, delta: f64, periodic: bool) -> Model {
        let lattice = Lattice::chain(n, periodic).expect("lattice");
        let exchange = Exchange {
            j: vec![j],
            delta: vec![delta],
            dm: vec![0.0],
            field: 0.0,
        };
        heisenberg_lattice(&lattice, &exchange).expect("model")
    }

    /// `S^z_i S^z_j`.
    fn zz(i: usize, j: usize) -> Expr {
        Expr::new(
            Complex::ONE,
            vec![Elem::Sz(FactorId::new(i)), Elem::Sz(FactorId::new(j))],
        )
    }

    /// The lowest state of `h` on the block, by the dense
    /// diagonalization.
    fn lowest(h: &Expr, space: &Space, basis: &BlockBasis) -> Vec<Complex> {
        let found =
            diagonalize(h, space, from_ref(basis), &DiagOpts::default()).expect("diagonalized");
        let evecs = &found.blocks()[0].evecs;
        (0..evecs.nrows()).map(|r| evecs.get(r, 0)).collect()
    }

    /// The product `a x` by the dense matrix `a`.
    fn applied(a: &DenseMat, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|i| {
                (0..a.ncols())
                    .map(|j| a.get(i, j) * x[j])
                    .fold(Complex::ZERO, |sum, z| sum + z)
            })
            .collect()
    }

    /// The largest distance of two lists of values.
    fn apart(found: &[Complex], expected: &[Complex]) -> f64 {
        assert_eq!(found.len(), expected.len(), "as many values as expected");
        max_abs_diff(found, expected)
    }

    /// The anisotropy quench of the chain of 8 spins from the ground
    /// state: the two correlation functions and the entropy of the left
    /// half agree with the dense evolution of the same state.
    #[test]
    fn a_quench_of_the_xxz_chain_agrees_with_the_dense_evolution() {
        let n = 8;
        let before = heisenberg(n, 0.4, 2.5, false);
        let after = heisenberg(n, 1.0, 1.0, false);
        let space = before.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("sector"));
        assert_eq!(basis.len(), 70);
        let psi = lowest(&before.hamiltonian, &space, &basis);
        let left: Vec<FactorId> = (0..n / 2).map(FactorId::new).collect();
        let observables = vec![zz(0, 1), zz(0, 3)];
        let opts = StateOpts {
            observables: observables.clone(),
            system: Some(left.clone()),
            krylov: 0,
            tolerance: 1e-12,
            keep_state: false,
        };
        let out = evolve_quench(
            &space,
            &after.hamiltonian,
            &basis,
            &psi,
            0.01,
            150,
            10,
            &opts,
        )
        .expect("evolved");
        assert_eq!(out.times.len(), 16);
        assert_eq!(out.entropies.len(), 16);
        // the quench changes the state: the first correlation moves
        let first = out.expectations[0][0];
        assert!(
            out.expectations[0]
                .iter()
                .any(|&x| (x - first).abs() > 0.01)
        );
        // cold enough for the thermal state of the dense evolution to be
        // the ground state: the first excited state lies 0.08 above it
        // and carries `exp(-800 x 0.08) = 8e-29` of the weight
        let dense = SpectralQuench::quench_constant(
            &before.hamiltonian,
            &after.hamiltonian,
            &space,
            from_ref(&basis),
            800.0,
            &DiagOpts::default(),
        )
        .expect("the dense evolution");
        for (o, observable) in observables.iter().enumerate() {
            let expected = dense
                .expectation(observable, &out.times)
                .expect("the expectation values");
            let gap = apart(&out.expectations[o], &expected);
            assert!(gap <= 1e-10, "the observable {o}: {gap:e}");
        }
        for (k, &t) in out.times.iter().enumerate() {
            let rho = dense
                .density_operator(&basis, t)
                .expect("the density operator");
            let reduced = reduced_ensemble(&space, &left, &[(1.0, &basis, &rho)])
                .expect("the reduced matrix");
            let expected = von_neumann_entropy(&reduced).expect("the entropy");
            let gap = (out.entropies[k] - expected).abs();
            assert!(gap <= 1e-10, "t = {t}: the entropy {gap:e}");
        }
        assert!(out.energy_error <= 1e-12, "{}", out.energy_error);
    }

    /// The quench of the Hubbard dimer from `U = 4` to `U = 2`, the
    /// lowest state of every sector: the energy after the quench is
    /// kept.
    #[test]
    fn a_quench_of_the_hubbard_dimer_keeps_its_energy() {
        let (space, before) = hubbard(2, 1.0, 4.0, 0.0);
        let (_, after) = hubbard(2, 1.0, 2.0, 0.0);
        let blocks = fock_blocks(&space);
        assert_eq!(blocks.len(), 5);
        for basis in &blocks {
            let psi = lowest(&before, &space, basis);
            let out = evolve_quench(
                &space,
                &after,
                basis,
                &psi,
                0.01,
                100,
                100,
                &StateOpts::default(),
            )
            .expect("evolved");
            assert!(
                out.energy_error <= 1e-12,
                "the block of {} states: the energy moved {:e}",
                basis.len(),
                out.energy_error
            );
            assert_eq!(out.times.len(), 2);
            assert!((out.times[1] - 1.0).abs() <= 1e-15);
            assert!(out.expectations.is_empty() && out.entropies.is_empty());
        }
    }

    /// A spin driven through its transverse axis: the step Hamiltonians
    /// of the midpoint rule given to `evolve_state` give the evolution
    /// of `drive`.
    #[test]
    fn a_driven_spin_agrees_with_the_dense_evolution() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let id = FactorId::new(0);
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        let h0 = Expr::new(Complex::ONE, vec![Elem::Sz(id)]);
        // `S^z + cos(3 t) S^x`
        let h = |t: f64| {
            Expr::from_terms(vec![
                Term::new(Complex::ONE, vec![Elem::Sz(id)]),
                Term::new(Complex::from(t.cos() / 2.0), vec![Elem::Splus(id)]),
                Term::new(Complex::from(t.cos() / 2.0), vec![Elem::Sminus(id)]),
            ])
        };
        let psi = lowest(&h0, &space, &basis);
        let (dt, nt, stride) = (0.01, 200, 20);
        let steps = midpoint_steps(nt, dt, h);
        let observable = h0.clone();
        let opts = StateOpts {
            observables: vec![observable.clone()],
            ..StateOpts::default()
        };
        let out = evolve_state(&space, &steps, &basis, &psi, dt, stride, &opts).expect("evolved");
        assert_eq!(out.times.len(), 11);
        assert!(out.energy_error == 0.0);
        let tracked = TrackSpec {
            modes: &[],
            observables: from_ref(&observable),
        };
        let dense = drive(
            &h0,
            h,
            nt,
            &space,
            from_ref(&basis),
            tracked,
            &EvolutionOpts::new(dt, 60.0),
        )
        .expect("driven");
        for (k, n) in (0..=nt).step_by(stride).enumerate() {
            let expected = dense.expectation(0, n).expect("the expectation value");
            let gap = (out.expectations[0][k] - expected).abs();
            assert!(gap <= 1e-8, "the step {n}: {gap:e}");
        }
    }

    /// A step whose coefficients depend on the time is evaluated at the
    /// start `t_k = k dt` of the step and held there: `t S^z` on the
    /// four steps of width `0.5` turns the `sigma^x` eigenstate by
    /// `dt (t_0 + t_1 + t_2 + t_3)`.
    #[test]
    fn a_step_in_coefficients_is_taken_at_the_start_of_its_step() {
        let space = Space::new(vec![Factor::Spin { site: 0, s2: 1 }]).expect("space");
        let id = FactorId::new(0);
        let basis = BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"));
        fn rising(t: f64) -> Complex {
            Complex::from(t)
        }
        let step = Expr::from_terms(vec![Term {
            coef: Coef::Time(Arc::new(rising)),
            ops: vec![Elem::Sz(id)],
        }]);
        // the `sigma^x` eigenstate of the eigenvalue `1`, up to a phase
        let psi = [Complex::from(FRAC_1_SQRT_2); 2];
        let sigma_x = Expr::from_terms(vec![
            Term::new(Complex::ONE, vec![Elem::Splus(id)]),
            Term::new(Complex::ONE, vec![Elem::Sminus(id)]),
        ]);
        let opts = StateOpts {
            observables: vec![sigma_x],
            ..StateOpts::default()
        };
        let steps = vec![step; 4];
        let out = evolve_state(&space, &steps, &basis, &psi, 0.5, 4, &opts).expect("evolved");
        let turned: f64 = 0.5 * (0.0 + 0.5 + 1.0 + 1.5);
        let found = out.expectations[0][1].re;
        assert!((found - turned.cos()).abs() < 1e-10, "<sigma^x> is {found}");
    }

    /// The quench `U = 4 -> 0` of the ring of 8 Hubbard sites from the
    /// lowest state of the block of momentum 0: the block and its Fock
    /// sector give the same expectation values, and the double occupancy
    /// of one site, that the translation does not leave invariant, is
    /// refused on the block.
    #[test]
    fn a_projected_block_gives_the_evolution_of_its_sector() {
        const SITES: usize = 8;
        let lattice = Lattice::chain(SITES, true).expect("ring");
        let hopping = Hopping {
            t: vec![1.0],
            flux: 0.0,
        };
        let before = hubbard_lattice(&lattice, &hopping, &[4.0; SITES], 0.0).expect("model");
        let after = hubbard_lattice(&lattice, &hopping, &[0.0; SITES], 0.0).expect("model");
        let image = ring_translation(&before, SITES);
        let modes: Vec<(FactorId, FactorId)> = (0..SITES)
            .map(|site| {
                (
                    before.mode_of(site, 0, Spin::Up),
                    before.mode_of(site, 0, Spin::Down),
                )
            })
            .collect();
        let space = before.space;
        let sector = Sector::new(&space, &[Charge::NUp(2), Charge::NDown(2)]).expect("sector");
        assert_eq!(sector.len(), 784);
        let fock = BlockBasis::Fock(sector.clone());
        let translation = Translation::new(&space, &sector, &image).expect("translation");
        let momentum = BlockBasis::Projected(translation.projection(0).expect("projection"));
        // the lowest state of the block, and the same state on the sector
        let lowest = diagonalize_lowest(
            &before.hamiltonian,
            &space,
            from_ref(&momentum),
            &EigensolverOpts::default(),
        )
        .expect("the lowest state");
        let psi = lowest.blocks[0].evecs[0].clone();
        let lifted = Action::on_block(&space, &after.hamiltonian, &momentum, true)
            .expect("the action")
            .lift(&psi)
            .expect("lifted");
        // the double occupancy summed over the sites, and the one of the
        // site 0
        let symmetric = Expr::from_terms(
            modes
                .iter()
                .map(|&(up, down)| {
                    let coefficient = Complex::from(1.0 / SITES as f64);
                    Term::new(coefficient, vec![Elem::Number(up), Elem::Number(down)])
                })
                .collect(),
        );
        let local = Expr::new(
            Complex::ONE,
            vec![Elem::Number(modes[0].0), Elem::Number(modes[0].1)],
        );
        let (dt, nt, stride) = (0.02, 50, 10);
        let opts = StateOpts {
            observables: vec![symmetric],
            ..StateOpts::default()
        };
        let on_block = evolve_quench(
            &space,
            &after.hamiltonian,
            &momentum,
            &psi,
            dt,
            nt,
            stride,
            &opts,
        )
        .expect("evolved on the block");
        let on_sector = evolve_quench(
            &space,
            &after.hamiltonian,
            &fock,
            &lifted,
            dt,
            nt,
            stride,
            &opts,
        )
        .expect("evolved on the sector");
        let gap = apart(&on_block.expectations[0], &on_sector.expectations[0]);
        assert!(gap <= 1e-10, "the block against the sector: {gap:e}");
        // the local double occupancy leaves the block of momentum 0
        let opts = StateOpts {
            observables: vec![local.clone()],
            ..StateOpts::default()
        };
        assert!(matches!(
            evolve_quench(
                &space,
                &after.hamiltonian,
                &momentum,
                &psi,
                dt,
                nt,
                stride,
                &opts
            ),
            Err(Error::InvalidInput(_))
        ));
        // on the sector it is taken, and the state of momentum 0 gives
        // it the value of the symmetric one
        let local = evolve_quench(
            &space,
            &after.hamiltonian,
            &fock,
            &lifted,
            dt,
            nt,
            stride,
            &opts,
        )
        .expect("evolved on the sector");
        let gap = apart(&on_block.expectations[0], &local.expectations[0]);
        assert!(gap <= 1e-10, "the local against the symmetric: {gap:e}");
    }

    /// The canonical state kept at `beta = 2` on the chain of 10 spins,
    /// evolved under the constant Hamiltonian to `t = 1.5`: the same
    /// state evolved through the eigenbasis of the block gives the same
    /// correlation functions.
    #[test]
    fn a_canonical_state_agrees_with_the_dense_evolution() {
        let n = 10;
        let model = heisenberg(n, 1.0, 1.0, false);
        let space = model.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("sector"));
        assert_eq!(basis.len(), 252);
        let opts = TpqOpts {
            keep: Some((0, 0)),
            ..TpqOpts::default()
        };
        let tpq = canonical_tpq(
            &model.hamiltonian,
            &space,
            from_ref(&basis),
            &[2.0],
            &[],
            &opts,
        )
        .expect("the canonical state");
        assert_eq!(tpq.states.len(), 1);
        let psi = &tpq.states[0].vector;
        let observables = vec![zz(0, 1), zz(0, 5)];
        let opts = StateOpts {
            observables: observables.clone(),
            ..StateOpts::default()
        };
        let out = evolve_quench(
            &space,
            &model.hamiltonian,
            &basis,
            psi,
            0.01,
            150,
            150,
            &opts,
        )
        .expect("evolved");
        assert_eq!(out.times.len(), 2);
        // the same state by the eigenbasis of the block
        let sector = basis.sector();
        let dense = model
            .hamiltonian
            .assemble(&space, sector, sector, 0.0)
            .expect("assembled");
        let (values, vectors) = eigh(&dense).expect("eigh");
        for (k, &t) in out.times.iter().enumerate() {
            let mut state = vec![Complex::ZERO; basis.len()];
            for (i, &theta) in values.iter().enumerate() {
                let overlap: Complex = (0..basis.len())
                    .map(|r| vectors.get(r, i).conj() * psi[r])
                    .fold(Complex::ZERO, |sum, z| sum + z);
                let weight = overlap * Complex::new(0.0, -theta * t).exp();
                for (r, x) in state.iter_mut().enumerate() {
                    *x += weight * vectors.get(r, i);
                }
            }
            for (o, observable) in observables.iter().enumerate() {
                let matrix = observable
                    .assemble(&space, sector, sector, 0.0)
                    .expect("assembled");
                let expected = slice_dotc(&state, &applied(&matrix, &state));
                let gap = (out.expectations[o][k] - expected).abs();
                assert!(gap <= 1e-10, "t = {t}, the observable {o}: {gap:e}");
            }
        }
    }

    /// The states `evolve_quench` and `evolve_state` record when
    /// `keep_state` is set are the states of the dense propagation on
    /// every recorded step, and none is recorded otherwise: the ring of
    /// 8 spins of the anisotropy `2.5` quenched to the isotropic point
    /// from its lowest state, and then driven by the two Hamiltonians
    /// alternating.
    #[test]
    fn the_state_is_recorded_when_asked() {
        let before = heisenberg(8, 0.4, 2.5, true);
        let after = heisenberg(8, 1.0, 1.0, true);
        let space = before.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("sector"));
        let psi = lowest(&before.hamiltonian, &space, &basis);
        let opts = StateOpts {
            keep_state: true,
            ..StateOpts::default()
        };
        // `e^{-i H t} psi` by the dense diagonalization of `h`
        let evolved = |h: &Expr, psi: &[Complex], t: f64| {
            let sector = basis.sector();
            let dense = h.assemble(&space, sector, sector, 0.0).expect("assembled");
            let (values, vectors) = eigh(&dense).expect("eigh");
            let mut state = vec![Complex::ZERO; basis.len()];
            for (i, &theta) in values.iter().enumerate() {
                let overlap: Complex = (0..basis.len())
                    .map(|r| vectors.get(r, i).conj() * psi[r])
                    .fold(Complex::ZERO, |sum, z| sum + z);
                let weight = overlap * Complex::new(0.0, -theta * t).exp();
                for (r, x) in state.iter_mut().enumerate() {
                    *x += weight * vectors.get(r, i);
                }
            }
            state
        };
        // the quench: the Hamiltonian of every step is the same
        let out = evolve_quench(&space, &after.hamiltonian, &basis, &psi, 0.1, 20, 5, &opts)
            .expect("evolved");
        assert_eq!(out.states.len(), out.times.len());
        for (k, &t) in out.times.iter().enumerate() {
            let expected = evolved(&after.hamiltonian, &psi, t);
            let gap = apart(&out.states[k], &expected);
            assert!(gap <= 1e-9, "the quench at t = {t}: {gap:e}");
        }
        // the drive: the two Hamiltonians alternate
        let steps: Vec<Expr> = std::iter::once(before.hamiltonian.clone())
            .chain(std::iter::once(after.hamiltonian.clone()))
            .cycle()
            .take(20)
            .collect();
        let out = evolve_state(&space, &steps, &basis, &psi, 0.1, 5, &opts).expect("evolved");
        assert_eq!(out.states.len(), out.times.len());
        assert_eq!(out.times, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        let mut state = psi.clone();
        let mut next = 1;
        for k in 0..steps.len() {
            let h = if k % 2 == 0 {
                &before.hamiltonian
            } else {
                &after.hamiltonian
            };
            state = evolved(h, &state, 0.1);
            if (k + 1) % 5 == 0 {
                let gap = apart(&out.states[next], &state);
                assert!(gap <= 1e-9, "the drive at the step {}: {gap:e}", k + 1);
                next += 1;
            }
        }
        // without the option no state is recorded
        let out = evolve_quench(
            &space,
            &after.hamiltonian,
            &basis,
            &psi,
            0.1,
            20,
            5,
            &StateOpts::default(),
        )
        .expect("evolved");
        assert_eq!(out.times.len(), 5);
        assert!(out.states.is_empty());
    }

    /// The precision gate: the anisotropy quench of the ring of 14 spins
    /// against the independent script. Minutes in a debug build: run it
    /// in a release build, by name and with `--ignored`.
    #[test]
    #[ignore]
    fn state_heisenberg_l14() {
        let n = 14;
        let before = heisenberg(n, 0.4, 2.5, true);
        let after = heisenberg(n, 1.0, 1.0, true);
        let space = before.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("sector"));
        assert_eq!(basis.len(), 3432);
        // the ground state of the ring before the quench
        let opts = EigensolverOpts {
            tolerance: 1e-13,
            ..EigensolverOpts::default()
        };
        let lowest = diagonalize_lowest(&before.hamiltonian, &space, from_ref(&basis), &opts)
            .expect("the lowest state");
        assert_eq!(lowest.blocks[0].evals.len(), 1);
        let psi = &lowest.blocks[0].evecs[0];
        let observables: Vec<Expr> = (0..8).map(|r| zz(0, r)).collect();
        let opts = StateOpts {
            observables,
            system: None,
            krylov: 64,
            tolerance: 1e-12,
            keep_state: false,
        };
        let started = std::time::Instant::now();
        let out = evolve_quench(
            &space,
            &after.hamiltonian,
            &basis,
            psi,
            0.01,
            500,
            100,
            &opts,
        )
        .expect("evolved");
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(out.times, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let mut worst = 0.0f64;
        for (r, values) in out.expectations.iter().enumerate() {
            for (k, &value) in values.iter().enumerate() {
                worst = worst.max((value.re - REFERENCE[k][r]).abs());
            }
        }
        println!(
            "\nstate_heisenberg_l14: {} states, 500 steps, {seconds:.1} s",
            basis.len()
        );
        println!(
            "state_heisenberg_l14: the norm kept to {:e}, the energy kept to {:e}",
            out.norm_error, out.energy_error
        );
        println!("state_heisenberg_l14: the largest difference from the script {worst:e}");
        assert!(worst <= 1e-9, "{worst:e}");
    }

    /// What cannot be evolved is refused before anything is computed.
    #[test]
    fn what_cannot_be_evolved_is_refused() {
        let model = heisenberg(8, 0.4, 2.5, true);
        let space = model.space;
        let basis = BlockBasis::Fock(Sector::new(&space, &[Charge::Sz2(0)]).expect("sector"));
        let psi = lowest(&model.hamiltonian, &space, &basis);
        let h = &model.hamiltonian;
        let opts = StateOpts::default();
        let refused = |name: &str, out: Result<StateTrajectory, Error>| match out {
            Err(Error::InvalidInput(message)) => {
                assert!(message.starts_with(name), "{message}")
            }
            Err(error) => panic!("another refusal: {error}"),
            Ok(out) => panic!("evolved, {} steps recorded", out.times.len()),
        };
        // the step, the number of steps, the stride, the length of the
        // state, no step
        refused(
            "evolve_quench:",
            evolve_quench(&space, h, &basis, &psi, 0.0, 10, 1, &opts),
        );
        refused(
            "evolve_quench:",
            evolve_quench(&space, h, &basis, &psi, -0.01, 10, 1, &opts),
        );
        refused(
            "evolve_quench:",
            evolve_quench(&space, h, &basis, &psi, 0.01, 0, 1, &opts),
        );
        refused(
            "evolve_quench:",
            evolve_quench(&space, h, &basis, &psi, 0.01, 10, 0, &opts),
        );
        refused(
            "evolve_quench:",
            evolve_quench(&space, h, &basis, &psi[..3], 0.01, 10, 1, &opts),
        );
        refused(
            "evolve_state:",
            evolve_state(&space, &[], &basis, &psi, 0.01, 1, &opts),
        );
        // a block without a state
        let empty = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(empty.is_empty());
        refused(
            "evolve_state: the block holds no state",
            evolve_state(&space, &[], &empty, &[], 0.01, 1, &opts),
        );
        refused(
            "evolve_quench: the block holds no state",
            evolve_quench(&space, h, &empty, &[], 0.01, 10, 1, &opts),
        );
        // an operator that leaves the sector
        let opts = StateOpts {
            observables: vec![Expr::new(Complex::ONE, vec![Elem::Splus(FactorId::new(0))])],
            ..StateOpts::default()
        };
        assert!(matches!(
            evolve_quench(&space, h, &basis, &psi, 0.01, 10, 1, &opts),
            Err(Error::InvalidInput(_))
        ));
    }

    /// A long step is certified on the tolerance the options give: the
    /// rounding margin of the certificate grows with the vectors, the
    /// step and the spectrum, so a step of `1` on the ring of eight spins
    /// is refused on the default tolerance, its bound still far below
    /// `1e-9`, and taken on `1e-8`, with the result of ten short steps.
    #[test]
    fn a_long_step_takes_the_tolerance_of_the_options() {
        let ring = Lattice::chain(8, true).expect("ring");
        let model = heisenberg_lattice(
            &ring,
            &Exchange {
                j: vec![1.0],
                delta: vec![1.0],
                dm: vec![0.0],
                field: 0.0,
            },
        )
        .expect("model");
        let space = &model.space;
        let basis = BlockBasis::Fock(Sector::new(space, &[]).expect("sector"));
        // a state without a symmetry, whose Krylov space is the whole sector
        let psi: Vec<Complex> = (0..basis.len())
            .map(|k| {
                Complex::new(
                    ((k * 37 + 1) % 61) as f64 / 61.0 - 0.5,
                    ((k * 53 + 2) % 59) as f64 / 59.0 - 0.5,
                )
            })
            .collect();
        let opts = StateOpts {
            observables: vec![model.hamiltonian.clone()],
            ..StateOpts::default()
        };
        let Err(Error::NotConverged { residual, .. }) =
            evolve_quench(space, &model.hamiltonian, &basis, &psi, 1.0, 1, 1, &opts)
        else {
            panic!("the step of 1 is certified on the default tolerance");
        };
        assert!(residual < 1e-9, "the bound {residual:e}");
        let loose = StateOpts {
            tolerance: 1e-8,
            ..opts.clone()
        };
        let one = evolve_quench(space, &model.hamiltonian, &basis, &psi, 1.0, 1, 1, &loose)
            .expect("one step of 1");
        let ten = evolve_quench(space, &model.hamiltonian, &basis, &psi, 0.1, 10, 1, &opts)
            .expect("ten steps of 0.1");
        let (a, b) = (one.expectations[0][1], ten.expectations[0][10]);
        assert!((a - b).abs() <= 1e-7, "{a} against {b}");
        assert!(one.energy_error <= 1e-7, "{}", one.energy_error);
    }
}
