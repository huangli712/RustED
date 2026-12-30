//
// Project : RustED (风荷)
// File    : src/greens/twotime.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the Green's functions of fermionic modes on a two-time evolution
//

use fir::complex::Complex;

use crate::blocks::BlockBasis;
use crate::error::Error;
use crate::hilbert::{FactorId, Space};
use crate::operators::{Elem, Expr};
use crate::realtime::{TwoTimeEvolution, TwoTimeOpts, TwoTimePair, TwoTimeStart};

use crate::realtime::evolve_two_time;

/// The Green's functions of fermionic modes on a two-time evolution: the
/// pairs `(c_a, c_b^dag)` and `(c_a^dag, c_b)` of every two of the modes
/// of `evolve_greens`, in the conventions of `OperatorEvolution`.
#[derive(Clone, Debug)]
pub struct GreenEvolution {
    /// The evolution, its pairs the ones above.
    evolution: TwoTimeEvolution,

    /// The modes, in the order given.
    modes: Vec<FactorId>,
}

impl GreenEvolution {
    /// The evolution the Green's functions are read from.
    pub fn evolution(&self) -> &TwoTimeEvolution {
        &self.evolution
    }

    /// The modes, in the order given.
    pub fn modes(&self) -> &[FactorId] {
        &self.modes
    }

    /// The recorded times: `times[n]` is `n stride dt`.
    pub fn times(&self) -> &[f64] {
        &self.evolution.times
    }

    /// The width of a step.
    pub fn dt(&self) -> f64 {
        self.evolution.dt
    }

    /// The stride of the recorded times.
    pub fn stride(&self) -> usize {
        self.evolution.stride
    }

    /// Number of steps.
    pub fn nsteps(&self) -> usize {
        self.evolution.nsteps
    }

    /// The largest time difference computed, in recorded steps, `None`
    /// for every pair.
    pub fn tau_max(&self) -> Option<usize> {
        self.evolution.tau_max
    }

    /// The bound on the weight the initial state of `TwoTimeStart::Low`
    /// omits, zero for the other initial states.
    pub fn bound(&self) -> f64 {
        self.evolution.bound
    }

    /// Whether `max_states` ended the enumeration of the initial state of
    /// `TwoTimeStart::Low` with states left.
    pub fn capped(&self) -> bool {
        self.evolution.capped
    }

    /// The largest difference of the norm of a propagated vector from
    /// that of its start over the steps, the diagnostic of `propagate`.
    pub fn norm_error(&self) -> f64 {
        self.evolution.norm_error
    }

    /// `G^>(t_n, t_m) = -i Tr[rho0 c_a(t_n) c_b^dag(t_m)]` of the modes `a`
    /// and `b`, for every pair of recorded times within `tau_max`.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidInput` for a mode that is not among the
    /// modes of the Green's functions, a recorded time that is not there
    /// and a pair of times that is not part of the result.
    pub fn greens_gtr(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        let (a, b) = (self.place(a)?, self.place(b)?);
        if n >= m {
            let value = self.evolution.correlator(self.pair(a, b, true), n, m)?;
            Ok(value.mean * Complex::new(0.0, -1.0))
        } else {
            // `G^>(t_n, t_m) = -conj(G^>(t_m, t_n))` with the modes exchanged
            Ok(self
                .greens_gtr(self.modes[b], self.modes[a], m, n)?
                .conj()
                .scale(-1.0))
        }
    }

    /// `G^<(t_n, t_m) = +i Tr[rho0 c_b^dag(t_m) c_a(t_n)]` of the modes `a`
    /// and `b`, for every pair of recorded times within `tau_max`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_gtr`.
    pub fn greens_les(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        let (a, b) = (self.place(a)?, self.place(b)?);
        if n >= m {
            let value = self.evolution.correlator(self.pair(a, b, false), n, m)?;
            Ok(value.mean.conj() * Complex::new(0.0, 1.0))
        } else {
            // `G^<(t_n, t_m) = -conj(G^<(t_m, t_n))` with the modes exchanged
            Ok(self
                .greens_les(self.modes[b], self.modes[a], m, n)?
                .conj()
                .scale(-1.0))
        }
    }

    /// `G^R(t_n, t_m) = -i Tr[rho0 {c_a(t_n), c_b^dag(t_m)}]` of the modes
    /// `a` and `b`, the `t^+` convention at equal times and `0` for
    /// `n < m`, as `OperatorEvolution::greens_ret`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_gtr`.
    pub fn greens_ret(
        &self,
        a: FactorId,
        b: FactorId,
        n: usize,
        m: usize,
    ) -> Result<Complex, Error> {
        self.place(a)?;
        self.place(b)?;
        if n >= m {
            Ok(self.greens_gtr(a, b, n, m)? - self.greens_les(a, b, n, m)?)
        } else {
            for k in [n, m] {
                if k >= self.evolution.times.len() {
                    return Err(Error::InvalidInput(format!(
                        "GreenEvolution: the time index {k} is beyond the {} recorded times",
                        self.evolution.times.len()
                    )));
                }
            }
            Ok(Complex::ZERO)
        }
    }

    /// `<c_a^dag(t_n) c_a(t_n)>`, the occupation of the mode `a` at the
    /// recorded time `n`.
    ///
    /// # Errors
    ///
    /// Returns the errors of `GreenEvolution::greens_les`.
    pub fn occupation(&self, a: FactorId, n: usize) -> Result<Complex, Error> {
        Ok(self.greens_les(a, a, n, n)? * Complex::new(0.0, -1.0))
    }

    /// The position of the `mode` among the modes of the Green's
    /// functions.
    fn place(&self, mode: FactorId) -> Result<usize, Error> {
        self.modes
            .iter()
            .position(|&known| known == mode)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "GreenEvolution: the mode {} is not among the modes of the Green's functions",
                    mode.index()
                ))
            })
    }

    /// The pair of the modes at the positions `a` and `b`: the one of
    /// `G^>`, `<c_a(t_n) c_b^dag(t_m)>`, or the one of `G^<`,
    /// `<c_a^dag(t_n) c_b(t_m)>`.
    fn pair(&self, a: usize, b: usize, greater: bool) -> usize {
        let count = self.modes.len();
        if greater {
            a * count + b
        } else {
            count * count + a * count + b
        }
    }
}

/// The Green's functions of the fermionic `modes` on the two-time
/// evolution of the initial state `start` under the `steps`:
/// `evolve_two_time` on the pairs `(c_a, c_b^dag)` and `(c_a^dag, c_b)` of
/// every two of the modes, read as `G^>`, `G^<` and `G^R` in the
/// conventions of `OperatorEvolution`. The images of `c_a^dag` and of
/// `c_a` must be among the `blocks`: with a Fock sector as the block of
/// the state its neighbouring sectors of one particle more and one less.
/// The cost is one propagation per pair of times and per mode, the
/// operators at the later time read against the same propagated image.
///
/// # Errors
///
/// Returns `Error::InvalidInput` for no mode or a mode that is not a
/// fermion, and the errors of `evolve_two_time`.
#[allow(clippy::too_many_arguments)]
pub fn evolve_greens(
    space: &Space,
    steps: &[Expr],
    blocks: &[BlockBasis],
    start: &TwoTimeStart<'_>,
    modes: &[FactorId],
    dt: f64,
    stride: usize,
    opts: &TwoTimeOpts,
) -> Result<GreenEvolution, Error> {
    if modes.is_empty() {
        return Err(Error::InvalidInput(
            "evolve_greens: at least one mode is needed".to_owned(),
        ));
    }
    for &mode in modes {
        space.check_fermion(mode, "evolve_greens")?;
    }
    let annihilate: Vec<Expr> = modes
        .iter()
        .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]))
        .collect();
    let create: Vec<Expr> = modes
        .iter()
        .map(|&mode| Expr::new(Complex::ONE, vec![Elem::Create(mode)]))
        .collect();
    // the pairs of `G^>` first, those of `G^<` after: `GreenEvolution::pair`
    let mut pairs = Vec::with_capacity(2 * modes.len() * modes.len());
    for x in &annihilate {
        for y in &create {
            pairs.push(TwoTimePair { x, y });
        }
    }
    for x in &create {
        for y in &annihilate {
            pairs.push(TwoTimePair { x, y });
        }
    }
    let evolution = evolve_two_time(space, steps, blocks, start, &pairs, dt, stride, opts)?;
    Ok(GreenEvolution {
        evolution,
        modes: modes.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::hilbert::{Factor, Sector};

    #[test]
    fn boson_pairs_are_correlators_but_not_fermion_greens() {
        let space = Space::new(vec![Factor::Boson {
            site: 0,
            orbital: 0,
            n_max: 2,
        }])
        .expect("space");
        let blocks = [BlockBasis::Fock(Sector::new(&space, &[]).expect("sector"))];
        let mode = FactorId::new(0);
        let steps = [Expr::new(Complex::ONE, vec![Elem::Number(mode)])];
        let start = TwoTimeStart::States(vec![(
            1.0,
            vec![Complex::ONE, Complex::ZERO, Complex::ZERO],
        )]);
        let opts = TwoTimeOpts::default();
        let b = Expr::new(Complex::ONE, vec![Elem::Annihilate(mode)]);
        let pairs = [TwoTimePair {
            x: &b,
            y: &b.dagger(),
        }];
        let evolution = evolve_two_time(&space, &steps, &blocks, &start, &pairs, 0.1, 1, &opts)
            .expect("boson correlator");
        assert_eq!(
            evolution.correlator(0, 0, 0).expect("b b^dag").mean,
            Complex::ONE
        );
        for id in [mode, FactorId::new(1)] {
            assert!(matches!(
                evolve_greens(&space, &steps, &blocks, &start, &[id], 0.1, 1, &opts),
                Err(Error::InvalidInput(message)) if message == format!("evolve_greens: the mode {} is not a fermion", id.index())
            ));
        }
    }
}
