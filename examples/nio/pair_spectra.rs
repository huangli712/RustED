//
// Project : RustED (风荷)
// File    : examples/nio/pair_spectra.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the spectra of a cluster whose states with a core hole are
//           resolved by the Lanczos resolvent instead of a diagonalization
//

//! The absorption and the scattering of chosen states of a cluster
//! without a core hole, the states with one resolved on their sparse
//! Hamiltonian: for a state `m` the vector `(z - H_h)^-1 D |m>` is solved
//! by the Lanczos method (`rusted::krylov::resolvent`) at the shifts `z`
//! of the photon energies, the absorption is read from its inner product
//! with `D |m>`, the scattering from what the emission carries back. The
//! final states of the scattering are either every eigenstate of the
//! cluster, diagonalized, and the scattering falls into lines, or they
//! are resolved by a second resolvent and the scattering is a curve. The
//! inner products `<b| (z - H)^-1 |b>` a curve is made of come from the
//! Lanczos measure of `b` (`Measure`): its Jacobi matrix is built once and
//! read on every shift by its continued fraction, and the solution a line
//! needs is the combination of the vectors of the recurrence
//! (`Measure::solve`). The spectra of the single ion are those of the
//! library (`spectra`).

use std::f64::consts::PI;

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use rusted::blocks::BlockBasis;
use rusted::diagonalization::{BlockSpectrum, Diagonalized};
use rusted::error::Error;
use rusted::hilbert::{Sector, Space};
use rusted::krylov::ResolventOpts;
use rusted::operators::Expr;
use rusted::xray::SpectralCurve;

use crate::checks::window;
use crate::pair::vectors;
use crate::spectra::{maxima, peak};
use rusted::krylov::resolvent;

/// An operator between the Fock states of two sectors, sparse: its rows
/// are the states it carries to, its columns those it acts on.
pub struct Operator {
    /// The operator.
    table: Csr,

    /// The number of rows.
    rows: usize,
}

impl Operator {
    /// The `op` from the Fock states of the `from` sector to those of
    /// the `to` sector.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions`.
    pub fn new(op: &Expr, space: &Space, from: &Sector, to: &Sector) -> Result<Operator, Error> {
        Ok(Operator {
            table: op
                .transitions(space, from, to, 0.0)?
                .to_csr(to.len(), from.len()),
            rows: to.len(),
        })
    }

    /// The operator on the vector `x`.
    ///
    /// # Errors
    /// Returns no error: `Csr::mat_vec` panics on a vector of the wrong
    /// length, a programming error.
    pub fn apply(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        Ok(self.table.mat_vec(x))
    }

    /// The number of rows and of columns when the operator is square.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The squared norm of the operator on the `state`: the weight of
    /// the measure of its right-hand side.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply`.
    pub fn weight(&self, state: &State) -> Result<f64, Error> {
        let rhs = self.apply(&state.vector)?;
        Ok(inner(&rhs, &rhs).re)
    }
}

/// A state without a core hole: its energy, its vector over the Fock
/// states of its sector and its population.
#[derive(Clone)]
pub struct State {
    /// Index in the energy-ordered spectrum, not in the selected ensemble.
    pub index: usize,

    /// The energy.
    pub energy: f64,

    /// The vector over the Fock states.
    pub vector: Vec<Complex>,

    /// The population.
    pub population: f64,
}

/// Every eigenstate of a sector without a core hole: the energies
/// ascending and the vectors over the Fock states, one per column.
pub struct Finals {
    /// The energies, ascending.
    pub energies: Vec<f64>,

    /// The vectors over the Fock states of the sector.
    pub vectors: DenseMat,

    /// The block of the spectrum each state comes from.
    pub blocks: Vec<usize>,
}

impl Finals {
    /// The states of the `spectrum`, by ascending energy over its
    /// blocks.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a spectrum without any block.
    pub fn of(spectrum: &Diagonalized) -> Result<Finals, Error> {
        let first = spectrum
            .blocks()
            .first()
            .ok_or_else(|| Error::InvalidInput("the spectrum holds no block".to_owned()))?;
        let n = first.basis.sector().len();
        let over: Vec<DenseMat> = spectrum.blocks().iter().map(vectors).collect();
        let mut order: Vec<(f64, usize, usize)> = spectrum
            .blocks()
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.evals.iter().enumerate().map(move |(m, &e)| (e, b, m)))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut found = DenseMat::zeros_shape(n, order.len());
        for (c, &(_, b, m)) in order.iter().enumerate() {
            for (s, &value) in column(&over[b], m).iter().enumerate() {
                found.set(s, c, value);
            }
        }
        Ok(Finals {
            energies: order.iter().map(|&(e, _, _)| e).collect(),
            vectors: found,
            blocks: order.iter().map(|&(_, b, _)| b).collect(),
        })
    }

    /// The `m`-th state with the `population`.
    ///
    /// # Panics
    /// Panics for a state the spectrum does not hold.
    pub fn state(&self, m: usize, population: f64) -> State {
        State {
            index: m,
            energy: self.energies[m],
            vector: column(&self.vectors, m),
            population,
        }
    }

    /// `<f| x>` for every final state `f`.
    pub fn amplitudes(&self, x: &[Complex]) -> Vec<Complex> {
        (0..self.vectors.ncols())
            .map(|f| {
                column(&self.vectors, f)
                    .iter()
                    .zip(x)
                    .map(|(a, b)| a.conj() * *b)
                    .sum()
            })
            .collect()
    }
}

/// Every state without a core hole a scattering can end on: its
/// energies and the amplitudes a vector has on them.
pub trait Final {
    /// The energies, ascending.
    fn energies(&self) -> &[f64];

    /// `<f| x>` for every final state `f`.
    fn amplitudes(&self, x: &[Complex]) -> Vec<Complex>;
}

impl Final for Finals {
    fn energies(&self) -> &[f64] {
        &self.energies
    }

    fn amplitudes(&self, x: &[Complex]) -> Vec<Complex> {
        Finals::amplitudes(self, x)
    }
}

/// Every eigenstate of a sector without a core hole whose diagonalization
/// was made on `parts` of the sector: the energies ascending over the
/// parts and, for each state, the part it comes from and its column
/// there. A state is held by the vectors of its part over the states of
/// the part alone, not over the whole sector.
pub struct Split {
    /// The sector.
    pub sector: Sector,

    /// The energies, ascending.
    pub energies: Vec<f64>,

    /// For each state the part it comes from and its column in that part.
    pub origin: Vec<(usize, usize)>,

    /// For each part the positions in the sector of its states, ascending.
    pub held: Vec<Vec<usize>>,

    /// The eigenvectors of the parts over their states, one per column.
    pub vectors: Vec<DenseMat>,

    /// For each part the place of each of its columns among the states.
    place: Vec<Vec<usize>>,
}

impl Split {
    /// The states of the `spectra`, one per `part` of the `sector`, by
    /// ascending energy.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a spectrum that is not the Fock
    /// block of its part and for a state of a part outside the sector.
    pub fn of(
        sector: &Sector,
        parts: &[Sector],
        spectra: &[BlockSpectrum],
    ) -> Result<Split, Error> {
        let refuse = |what: &str| Error::InvalidInput(format!("Split::of: {what}"));
        if parts.len() != spectra.len() {
            return Err(refuse("a part without its spectrum"));
        }
        let mut held = Vec::with_capacity(parts.len());
        let mut vectors = Vec::with_capacity(parts.len());
        let mut order: Vec<(f64, usize, usize)> = Vec::new();
        for (b, (part, spectrum)) in parts.iter().zip(spectra).enumerate() {
            let BlockBasis::Fock(block) = &spectrum.basis else {
                return Err(refuse("a spectrum that is not a Fock block"));
            };
            if block != part {
                return Err(refuse("a spectrum that is not the block of its part"));
            }
            held.push(
                part.states()
                    .iter()
                    .map(|&s| {
                        sector
                            .position(s)
                            .ok_or_else(|| refuse("a state of a part is outside the sector"))
                    })
                    .collect::<Result<_, _>>()?,
            );
            vectors.push(spectrum.evecs.clone());
            order.extend(spectrum.evals.iter().enumerate().map(|(m, &e)| (e, b, m)));
        }
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut place: Vec<Vec<usize>> = vectors.iter().map(|v| vec![0; v.ncols()]).collect();
        for (c, &(_, b, m)) in order.iter().enumerate() {
            place[b][m] = c;
        }
        Ok(Split {
            sector: sector.clone(),
            energies: order.iter().map(|state| state.0).collect(),
            origin: order.iter().map(|&(_, b, m)| (b, m)).collect(),
            held,
            vectors,
            place,
        })
    }

    /// The `m`-th state with the `population`: its vector over the Fock
    /// states of the sector.
    ///
    /// # Panics
    /// Panics for a state the split does not hold.
    pub fn state(&self, m: usize, population: f64) -> State {
        let (b, j) = self.origin[m];
        let mut vector = vec![Complex::ZERO; self.sector.len()];
        for (&s, v) in self.held[b].iter().zip(column(&self.vectors[b], j)) {
            vector[s] = v;
        }
        State {
            index: m,
            energy: self.energies[m],
            vector,
            population,
        }
    }

    /// The ascending index of the column `j` of the part `b`.
    ///
    /// # Panics
    /// Panics for a column the split does not hold.
    pub fn at(&self, b: usize, j: usize) -> usize {
        self.place[b][j]
    }
}

impl Final for Split {
    fn energies(&self) -> &[f64] {
        &self.energies
    }

    fn amplitudes(&self, x: &[Complex]) -> Vec<Complex> {
        let mut out = vec![Complex::ZERO; self.energies.len()];
        for b in 0..self.held.len() {
            // Accumulate V^dagger x by rows. Materializing an adjoint per
            // parallel initial state would cost 720 MiB per worker.
            let mut block = vec![Complex::ZERO; self.place[b].len()];
            for (row, &s) in self.held[b].iter().enumerate() {
                for (c, &v) in block.iter_mut().zip(self.vectors[b].row(row)) {
                    *c += v.conj() * x[s];
                }
            }
            for (&c, value) in self.place[b].iter().zip(block) {
                out[c] = value;
            }
        }
        out
    }
}

/// One transition after summing outgoing polarizations, including the population.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub initial: usize,
    pub end: usize,
    pub loss: f64,
    pub weight: f64,
}

/// Only polarizations of the same (initial, final) transition share a loss.
/// The intermediate solution is common to the outgoing channels.
pub fn scattered<F: Final>(
    state: &State,
    finals: &F,
    emit: &[Operator],
    solution: &[Complex],
) -> Result<Vec<Line>, Error> {
    let mut weights = vec![0.0; finals.energies().len()];
    for d in emit {
        let amplitudes = finals.amplitudes(&d.apply(solution)?);
        for (w, a) in weights.iter_mut().zip(amplitudes) {
            *w += state.population * a.abs_sqr();
        }
    }
    Ok(weights
        .into_iter()
        .enumerate()
        .filter(|&(_, w)| w != 0.0)
        .map(|(end, weight)| Line {
            initial: state.index,
            end,
            loss: finals.energies()[end] - state.energy,
            weight,
        })
        .collect())
}

/// The certified solution at a single incident energy for each initial state.
pub fn resolved_lines<F: Final>(
    h: &Operator,
    absorb: &Operator,
    emit: &[Operator],
    states: &[State],
    shift: Complex,
    finals: &F,
    opts: &ResolventOpts,
) -> Result<Vec<Line>, Error> {
    let mut lines = Vec::new();
    for state in states {
        let rhs = absorb.apply(&state.vector)?;
        let z = shift + Complex::from(state.energy);
        let solution = resolvent(h.rows, |x| h.apply(x), &rhs, &[z], opts)?;
        lines.extend(scattered(state, finals, emit, &solution[0])?);
    }
    Ok(lines)
}

pub const DD_WINDOW: (f64, f64) = (0.5, 1.5);
const GAIN: (f64, f64) = (-2.0, -0.1);

/// Peak measures and intensity-weighted final configuration probabilities:
/// transfer to Ni1, transfer to Ni2, ionic, and all other configurations.
pub struct Measures {
    pub maximum: f64,
    pub gain: Option<(f64, f64)>,
    pub dd: Option<(f64, f64, f64)>,
    pub shares: [f64; 4],
    pub gained: [f64; 4],
}

/// Find an interior gain peak, not the elastic tail at the window boundary.
/// The height reference is the maximum in the dd window, not the whole cut.
pub fn measured(
    found: &SpectralCurve,
    lines: &[Line],
    probabilities: impl Fn(usize) -> [f64; 3],
) -> Measures {
    let dd_height = peak(found, DD_WINDOW.0, DD_WINDOW.1).map_or(0.0, |p| p.1);
    let gain = maxima(found, GAIN.0, GAIN.1)
        .into_iter()
        .filter(|&(x, y)| x > GAIN.0 && x < GAIN.1 && y > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(x, y)| {
            (
                x,
                if dd_height > 0.0 {
                    y / dd_height
                } else {
                    f64::NAN
                },
            )
        });
    let mut shares = [0.0; 4];
    let mut gained = [0.0; 4];
    for line in lines {
        let part = if (DD_WINDOW.0..=DD_WINDOW.1).contains(&line.loss) {
            &mut shares
        } else if (GAIN.0..=GAIN.1).contains(&line.loss) {
            &mut gained
        } else {
            continue;
        };
        let [a, b, ionic] = probabilities(line.end);
        for (bin, p) in part
            .iter_mut()
            .zip([a, b, ionic, (1.0 - a - b - ionic).max(0.0)])
        {
            *bin += line.weight * p;
        }
    }
    for part in [&mut shares, &mut gained] {
        let total: f64 = part.iter().sum();
        if total > 0.0 {
            for value in part {
                *value /= total;
            }
        }
    }
    Measures {
        maximum: peak(found, -2.0, 4.0).map_or(0.0, |p| p.1),
        gain,
        dd: window(found, DD_WINDOW.0, DD_WINDOW.1),
        shares,
        gained,
    }
}

/// The widths of the lines, in eV: the half width of the core hole in
/// the propagation and the half width on the final states of a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Width {
    /// The half width `gamma_h` of the core hole.
    pub hole: f64,

    /// The half width `eta` on the final states.
    pub last: f64,
}

/// One pair of polarization channels through one Hamiltonian with a
/// core hole.
pub struct Channel<'a> {
    /// The Hamiltonian with a core hole.
    pub hamiltonian: &'a Operator,

    /// The absorption operator.
    pub absorption: &'a Operator,

    /// The emission operator.
    pub emission: &'a Operator,
}

impl Channel<'_> {
    /// What the emission carries back: the emission on
    /// `(omega_in + E_m + i gamma - H_h)^-1 D |m>`.
    fn carried(
        &self,
        state: &State,
        omega_in: f64,
        gamma: f64,
        lanczos: &ResolventOpts,
    ) -> Result<Vec<Complex>, Error> {
        let rhs = self.absorption.apply(&state.vector)?;
        let product = |x: &[Complex]| Ok(self.hamiltonian.table.mat_vec(x));
        let shift = Complex::new(omega_in + state.energy, gamma);
        let solved = resolvent(self.hamiltonian.rows, product, &rhs, &[shift], lanczos)?;
        self.emission.apply(&solved[0])
    }

    /// The scattering of the `state` into the `finals`: the lines `(final
    /// state, loss, intensity)`, the elastic line included. A state the
    /// absorption does not reach has none.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply` and `resolvent`.
    pub fn lines<F: Final>(
        &self,
        state: &State,
        omega_in: f64,
        gamma: f64,
        finals: &F,
        lanczos: &ResolventOpts,
    ) -> Result<Vec<(usize, f64, f64)>, Error> {
        let carried = self.carried(state, omega_in, gamma, lanczos)?;
        Ok(finals
            .amplitudes(&carried)
            .into_iter()
            .zip(finals.energies())
            .enumerate()
            .map(|(f, (a, &e))| (f, e - state.energy, state.population * a.abs_sqr()))
            .filter(|&(_, _, weight)| weight > 0.0)
            .collect())
    }

    /// The scattering of the `state` as a curve on the losses `loss`:
    /// what the emission carries back is resolved by the Hamiltonian
    /// `last` of the states without a core hole at the shifts `loss +
    /// E_m + i eta`, a Lorentzian of the half width `eta` on the final
    /// states.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply` and `resolvent`.
    pub fn curve(
        &self,
        last: &Operator,
        state: &State,
        omega_in: f64,
        width: Width,
        loss: &[f64],
        lanczos: &ResolventOpts,
    ) -> Result<Vec<f64>, Error> {
        let carried = self.carried(state, omega_in, width.hole, lanczos)?;
        let resolved = |x: &[Complex]| Ok(last.table.mat_vec(x));
        let shifts: Vec<Complex> = loss
            .iter()
            .map(|&l| Complex::new(l + state.energy, width.last))
            .collect();
        let solved = resolvent(last.rows, resolved, &carried, &shifts, lanczos)?;
        Ok(solved
            .iter()
            .map(|y| -state.population * inner(&carried, y).im / PI)
            .collect())
    }

    /// The scattering of the `state` as `curve`, the final resolvent read
    /// from the Lanczos measure of what the emission carries back: the
    /// curve, the steps of the measure and the change of its last
    /// doubling (`settled`).
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply`, `resolvent` and `settled`.
    pub fn measured(
        &self,
        last: &Operator,
        state: &State,
        omega_in: f64,
        width: Width,
        loss: &[f64],
        settling: Settling<'_>,
    ) -> Result<(Vec<f64>, usize, f64), Error> {
        let carried = self.carried(state, omega_in, width.hole, settling.lanczos)?;
        let points: Vec<f64> = loss.iter().map(|&l| l + state.energy).collect();
        let (found, steps, change) = settled(
            last,
            &carried,
            &points,
            width.last,
            settling.steps,
            settling.tolerance,
        )?;
        Ok((
            found.iter().map(|x| state.population * x).collect(),
            steps,
            change,
        ))
    }
}

/// The absorption of the `states` under the `absorption` through the
/// `hamiltonian` at the photon energies `omega`, the edge apart:
/// `-(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>` with `z_m = omega + E_m
/// + i gamma`, a Lorentzian of the half width `gamma` on the lines.
///
/// # Errors
/// Returns the errors of `Operator::apply` and `resolvent`.
pub fn absorption(
    hamiltonian: &Operator,
    absorption: &Operator,
    states: &[State],
    omega: &[f64],
    gamma: f64,
    lanczos: &ResolventOpts,
) -> Result<Vec<f64>, Error> {
    let product = |x: &[Complex]| Ok(hamiltonian.table.mat_vec(x));
    let mut intensity = vec![0.0; omega.len()];
    for state in states {
        if state.population == 0.0 {
            continue;
        }
        let rhs = absorption.apply(&state.vector)?;
        let shifts: Vec<Complex> = omega
            .iter()
            .map(|&w| Complex::new(w + state.energy, gamma))
            .collect();
        let solved = resolvent(hamiltonian.rows, product, &rhs, &shifts, lanczos)?;
        for (found, x) in intensity.iter_mut().zip(solved) {
            *found -= state.population * inner(&rhs, &x).im / PI;
        }
    }
    Ok(intensity)
}

/// The `sticks` `(position, weight)` broadened by the unit Lorentzian of
/// the half width `eta`, on the `points`.
pub fn lorentzian(points: &[f64], sticks: &[(f64, f64)], eta: f64) -> Vec<f64> {
    points
        .iter()
        .map(|x| {
            sticks
                .iter()
                .map(|&(position, weight)| {
                    weight * (eta / PI) / ((x - position) * (x - position) + eta * eta)
                })
                .sum()
        })
        .collect()
}

/// `<x|y>`.
fn inner(x: &[Complex], y: &[Complex]) -> Complex {
    x.iter().zip(y).map(|(a, b)| a.conj() * *b).sum()
}

/// The `j`-th column of the `m`.
fn column(m: &DenseMat, j: usize) -> Vec<Complex> {
    (0..m.nrows()).map(|s| m.get(s, j)).collect()
}

/// The steps of the Lanczos recurrence a measure starts with.
pub const START: usize = 128;

/// How a curve of the scattering is settled: the options of the
/// certified solution that carries the emission back, the steps the
/// Lanczos measure of it starts with and the change at its peak below
/// which the measure is taken as settled.
#[derive(Clone, Copy)]
pub struct Settling<'a> {
    /// The options of the certified solution.
    pub lanczos: &'a ResolventOpts,

    /// The steps the measure starts with.
    pub steps: usize,

    /// The change at the peak below which the measure is settled.
    pub tolerance: f64,
}

/// The Lanczos recurrence of a vector `b` under a Hermitian operator:
/// the Jacobi matrix of its Krylov space, built with a new direction
/// orthogonalized against prior vectors at every step, and the square
/// of the norm of `b`. `<b| (z - H)^-1 |b>` is the continued fraction of
/// the Jacobi matrix times that square: a curve of the vector is read on
/// any grid and with any line without a further product of the operator.
#[derive(Clone, Debug)]
pub struct Measure {
    /// The diagonal of the Jacobi matrix.
    diagonal: Vec<f64>,

    /// The off diagonal, one element fewer.
    off_diagonal: Vec<f64>,

    /// The square of the norm of `b`.
    weight: f64,

    /// Whether the recurrence ended because the Krylov space of `b` was
    /// exhausted: the measure is then exact.
    invariant: bool,

    /// The dimension of the operator.
    rows: usize,

    /// The vectors of the recurrence, when they were kept for `solve`.
    basis: Option<Vec<Vec<Complex>>>,
}

impl Measure {
    /// The first `steps` of the recurrence of the `vector` under the
    /// `operator`, fewer when the Krylov space is exhausted before.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply`.
    pub fn new(operator: &Operator, vector: &[Complex], steps: usize) -> Result<Measure, Error> {
        Measure::build(operator, vector, steps, false, steps)
    }

    /// As `new`, the vectors of the recurrence kept for `solve`.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply`.
    pub fn kept(operator: &Operator, vector: &[Complex], steps: usize) -> Result<Measure, Error> {
        Measure::build(operator, vector, steps, true, steps)
    }

    /// Short recurrence for large multi-shift solves only. Every solution
    /// is checked in the full space, with full reorthogonalization on retry.
    pub fn short(operator: &Operator, vector: &[Complex], steps: usize) -> Result<Measure, Error> {
        Measure::build(operator, vector, steps, true, 2)
    }

    /// The solution `(z - H) x = b` read from the kept basis: the norm
    /// of `b` times the combination of the vectors of the basis with the
    /// first column of the inverse of `z - T`, `T` the Jacobi matrix, the
    /// Lanczos approximation of the solution on the Krylov space of `b`.
    /// A vanishing `b` has the zero solution.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` without a kept basis or positive broadening.
    pub fn solve(&self, z: Complex) -> Result<Vec<Complex>, Error> {
        let basis = self
            .basis
            .as_ref()
            .ok_or_else(|| Error::InvalidInput("the measure kept no basis for solve".to_owned()))?;
        let k = self.diagonal.len();
        if k == 0 {
            return Ok(vec![Complex::ZERO; self.rows]);
        }
        if z.im <= 0.0 {
            return Err(Error::InvalidInput(
                "expected a retarded resolvent".to_owned(),
            ));
        }
        // Eliminate from the last row to the first. Positive Im z keeps
        // every pivot off the real axis. Only one column is needed.
        let mut pivot: Vec<_> = self
            .diagonal
            .iter()
            .map(|&a| z - Complex::from(a))
            .collect();
        for j in (1..k).rev() {
            let b = self.off_diagonal[j - 1];
            let correction = Complex::from(b * b) / pivot[j];
            pivot[j - 1] -= correction;
        }
        let mut x = vec![Complex::ZERO; self.rows];
        let mut c = Complex::from(self.weight.sqrt()) / pivot[0];
        for (j, v) in basis.iter().enumerate() {
            if j > 0 {
                c = c.scale(self.off_diagonal[j - 1]) / pivot[j];
            }
            for (x, &y) in x.iter_mut().zip(v) {
                *x += c * y;
            }
        }
        Ok(x)
    }

    /// The recurrence of the `vector`, its vectors kept for `solve` when
    /// `keep` is on.
    ///
    /// # Errors
    /// Returns the errors of `Operator::apply`.
    fn build(
        operator: &Operator,
        vector: &[Complex],
        steps: usize,
        keep: bool,
        orthogonalize: usize,
    ) -> Result<Measure, Error> {
        let weight = inner(vector, vector).re;
        let steps = steps.min(operator.rows());
        let mut found = Measure {
            diagonal: Vec::with_capacity(steps),
            off_diagonal: Vec::with_capacity(steps),
            weight,
            invariant: false,
            rows: operator.rows(),
            basis: keep.then_some(Vec::new()),
        };
        if weight == 0.0 || steps == 0 {
            found.invariant = true;
            return Ok(found);
        }
        let mut q: Vec<Complex> = vector
            .iter()
            .map(|z| z.scale(1.0 / weight.sqrt()))
            .collect();
        let mut previous = vec![Complex::ZERO; operator.rows()];
        let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(steps);
        let mut beta = 0.0;
        loop {
            basis.push(q.clone());
            let mut w = operator.apply(&q)?;
            let alpha = inner(&q, &w).re;
            for (x, (&a, &b)) in w.iter_mut().zip(q.iter().zip(&previous)) {
                *x = *x - Complex::from(alpha) * a - Complex::from(beta) * b;
            }
            for v in &basis[basis.len().saturating_sub(orthogonalize)..] {
                let c = inner(v, &w);
                for (x, &y) in w.iter_mut().zip(v) {
                    *x -= c * y;
                }
            }
            found.diagonal.push(alpha);
            let next = inner(&w, &w).re.sqrt();
            let extent = found
                .diagonal
                .iter()
                .fold(0.0f64, |largest, a| largest.max(a.abs()))
                + 1.0;
            if next <= 1e-10 * extent || found.diagonal.len() == steps {
                found.invariant = next <= 1e-10 * extent;
                if keep {
                    found.basis = Some(basis);
                }
                return Ok(found);
            }
            found.off_diagonal.push(next);
            previous.clone_from(&q);
            q = w.iter().map(|z| z.scale(1.0 / next)).collect();
            beta = next;
        }
    }

    /// The steps taken.
    pub fn steps(&self) -> usize {
        self.diagonal.len()
    }

    /// Whether the Krylov space of the vector was exhausted.
    pub fn invariant(&self) -> bool {
        self.invariant
    }

    /// `<b| (z - H)^-1 |b>` from the first `k` steps.
    fn value(&self, z: Complex, k: usize) -> Complex {
        let k = k.min(self.diagonal.len());
        let mut d = z - Complex::from(self.diagonal[k - 1]);
        for j in (0..k - 1).rev() {
            d = z
                - Complex::from(self.diagonal[j])
                - Complex::from(self.off_diagonal[j] * self.off_diagonal[j]) / d;
        }
        Complex::from(self.weight) / d
    }

    /// `-(1 / pi) Im <b| (x + i eta - H)^-1 |b>` at the `points`, the
    /// Lorentzian of the half width `eta` on the measure, from the first
    /// `k` steps.
    pub fn absorbed(&self, points: &[f64], eta: f64, k: usize) -> Vec<f64> {
        if self.diagonal.is_empty() {
            // the vector was zero: its measure is nothing
            return vec![0.0; points.len()];
        }
        points
            .iter()
            .map(|&x| -self.value(Complex::new(x, eta), k).im / PI)
            .collect()
    }
}

/// The curve of the `vector` of the half width `eta` on the `points`
/// once it has stopped changing (`settled_measure`), with the steps it
/// took and that change.
///
/// # Errors
/// Returns the errors of `Operator::apply`.
pub fn settled(
    operator: &Operator,
    vector: &[Complex],
    points: &[f64],
    eta: f64,
    steps: usize,
    tolerance: f64,
) -> Result<(Vec<f64>, usize, f64), Error> {
    let (found, steps, change) = settled_measure(operator, vector, points, eta, steps, tolerance)?;
    let whole = found.absorbed(points, eta, found.steps());
    Ok((whole, steps, change))
}

/// The Lanczos measure of the `vector` once its curve of the half width
/// `eta` on the `points` has stopped changing: the recurrence run for
/// `steps` and doubled until the curve of the whole Jacobi matrix and the
/// one of its first half agree in the Euclidean norm over the points,
/// within the `tolerance` of the norm of the curve, the Krylov space is
/// exhausted or the dimension of the operator is reached. The largest
/// difference at the peak would not do: the tail of a curve, a thousandth
/// of its peak and far from it, keeps oscillating long after the peak is
/// exact. The measure, the steps taken and that change are returned; the
/// measure is read on any grid by `Measure::absorbed`.
///
/// # Errors
/// Returns the errors of `Operator::apply`.
pub fn settled_measure(
    operator: &Operator,
    vector: &[Complex],
    points: &[f64],
    eta: f64,
    steps: usize,
    tolerance: f64,
) -> Result<(Measure, usize, f64), Error> {
    let top = operator.rows();
    let mut steps = steps.max(2).min(top);
    loop {
        let found = Measure::new(operator, vector, steps)?;
        let whole = found.absorbed(points, eta, found.steps());
        let half = found.absorbed(points, eta, (found.steps() / 2).max(1));
        let norm = whole.iter().map(|x| x * x).sum::<f64>();
        let change = (whole
            .iter()
            .zip(&half)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / norm.max(f64::MIN_POSITIVE))
        .sqrt();
        if found.invariant() || found.steps() == top || change <= tolerance {
            // the steps taken, before the measure is handed over
            let steps = found.steps();
            return Ok((found, steps, change));
        }
        steps = top.min(2 * steps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gain_uses_local_maximum_and_dd_height_and_keeps_mixed_transfer() {
        let curve = SpectralCurve {
            omega: vec![-2.0, -0.75, -0.3, -0.1, 0.0, 0.5, 1.0, 1.5],
            intensity: vec![0.0, 2.0, 1.0, 3.0, 10.0, 1.0, 4.0, 1.0],
        };
        let line = Line {
            initial: 2,
            end: 0,
            loss: -0.75,
            weight: 2.0,
        };
        let found = measured(&curve, &[line], |_| [0.427, 0.428, 0.1]);
        assert_eq!(found.gain, Some((-0.75, 0.5)));
        assert!((found.gained[0] + found.gained[1] - 0.855).abs() < 1e-12);
        assert!((found.gained[2] - 0.1).abs() < 1e-12);
        assert!((found.gained[3] - 0.045).abs() < 1e-12);
    }

    #[test]
    fn no_gain_from_elastic_tail() {
        let curve = SpectralCurve {
            omega: vec![-1.0, -0.2, -0.1, 0.0, 0.5, 1.0],
            intensity: vec![0.0, 0.01, 0.1, 1.0, 0.1, 0.02],
        };
        assert!(measured(&curve, &[], |_| [0.0; 3]).gain.is_none());
    }
}
