//
// Project : RustED (风荷)
// File    : src/xray/rixs.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resonant inelastic X-ray scattering spectrum
//

use fir::complex::Complex;

use crate::basis::{Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::krylov::ResolventOpts;
use crate::lineshape::{Broadening, LineWidth};
use crate::ops::Expr;
use crate::sparse::Csr;
use crate::thermal::ThermalState;
use crate::xray::common::SpectralCurve2D;
use crate::xray::path::Path;
use crate::xray::transient::TransientState;

use crate::blocks::check_blocks;
use crate::lineshape::line;
use crate::xray::common::{check_common, check_grid};
use crate::xray::path::positions;
use crate::xray::transient::coherence;

/// The options of a RIXS spectrum.
#[derive(Clone, Debug)]
pub struct RixsOpts {
    /// The incident photon energies, at least one.
    pub omega_in: Vec<f64>,

    /// The energy losses, at least one.
    pub loss: Vec<f64>,

    /// The energy added to the excitation energies `E_n - E_m` of the
    /// intermediate states, as in `XasOpts`; it cancels in the energy
    /// loss.
    pub edge: f64,

    /// The half width `gamma_h` of the Lorentzian of the lifetime of
    /// the core hole.
    pub gamma_h: f64,

    /// The initial states of a population below it are left out.
    pub cutoff: f64,

    /// The line shape of the lifetime of the final states, of unit
    /// integral.
    pub broadening: Broadening,

    /// Whether every line takes the width of the broadening, or the
    /// Lorentzian half width a table gives at its energy loss.
    pub width: LineWidth,

    /// Whether the elastic channel is kept.
    pub elastic: bool,

    /// A final state of an excitation energy `E_f - E_m` of at most
    /// this amount is elastic; the channel is dropped by `elastic`.
    pub elastic_tolerance: f64,
}

impl RixsOpts {
    /// The options with the `width` of the lines.
    pub fn width(mut self, width: LineWidth) -> Self {
        self.width = width;
        self
    }
}

/// The options of a RIXS spectrum are usable.
pub(super) fn check(opts: &RixsOpts) -> Result<(), Error> {
    check_grid(&opts.omega_in, "incident energies")?;
    check_grid(&opts.loss, "energy losses")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    opts.width.check(opts.broadening)?;
    if !opts.gamma_h.is_finite() || opts.gamma_h <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "the half width of the lifetime of the core hole must be finite and positive, got {}",
            opts.gamma_h
        )));
    }
    if !opts.elastic_tolerance.is_finite() || opts.elastic_tolerance < 0.0 {
        return Err(Error::InvalidInput(format!(
            "the tolerance of the elastic channel must be finite and non-negative, got {}",
            opts.elastic_tolerance
        )));
    }
    Ok(())
}

/// The RIXS spectrum of the `initial` thermal state, per pair of a
/// polarization channel of the incident light and one of the outgoing
/// light: the Kramers-Heisenberg sum
/// `I(omega_in, l) = sum_m p_m sum_f |A_f(omega_in)|^2 L(l - E_f + E_m)`
/// with the amplitude
/// `A_f = sum_n <f| D_out |n> <n| D_in |m> / (omega_in - edge - E_n + E_m + i gamma_h)`
/// over the initial eigenstates `m`, the eigenstates `n` of the
/// one-core-hole spectrum `hole` and the final eigenstates `f`, which
/// are the blocks of the `initial` spectrum without a core hole; `L` is
/// the unit line shape of the final states. `d_in` maps a state without
/// a core hole into one with a core hole, `d_out` the other way round,
/// the emission operator `outgoing_operators` gives. The energy loss is
/// the excitation energy of the final state, the `edge` cancels in it.
/// The populations are those of the `ThermalState`: a masked state
/// weighs nothing, a state of a population below `opts.cutoff` is left
/// out. Without `opts.elastic` every final state of an excitation energy
/// of at most `opts.elastic_tolerance` is dropped, whatever the basis of
/// a degenerate subspace. The spectra of the channels of the light are
/// averaged or summed by the caller.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty or non-finite grid, a
/// non-finite edge, a `cutoff` outside `[0, 1)`, a width of the
/// broadening that is not finite and positive, a table of widths that
/// is not usable, a `gamma_h` that is not finite and positive, a
/// negative or non-finite `elastic_tolerance`,
/// and for spectra that do not come from the same space, and the errors
/// of `Diagonalized::cross` for an operator that maps a state outside
/// the blocks of the other spectrum.
pub fn rixs(
    initial: &ThermalState,
    hole: &Diagonalized,
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    let first = initial.diagonalized();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "rixs: the initial and the intermediate states do not come from the same space"
                .to_owned(),
        ));
    }
    let z = initial.shifted_partition_function();
    // the final eigenstates, the blocks of `first` one after the other
    let mut offset = Vec::with_capacity(first.blocks().len() + 1);
    offset.push(0);
    for block in first.blocks().iter() {
        offset.push(offset[offset.len() - 1] + block.evals.len());
    }
    // the emission `V_r^dag D_out V_q` from every block of the states
    // with one core hole
    let emission: Vec<Vec<(usize, Matrix)>> = (0..hole.blocks().len())
        .map(|q| hole.cross(first, d_out, q, 0.0))
        .collect::<Result<_, _>>()?;
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    // the amplitude of every final eigenstate, for one initial state at
    // one incident energy
    let mut amplitude = vec![Complex::ZERO; *offset.last().expect("one offset")];
    for (p, block) in first.blocks().iter().enumerate() {
        let absorption = first.cross(hole, d_in, p, 0.0)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            for (i, &omega) in opts.omega_in.iter().enumerate() {
                amplitude.fill(Complex::ZERO);
                for (q, matrix) in &absorption {
                    let target = &hole.blocks()[*q];
                    for (n, &excited) in target.evals.iter().enumerate() {
                        let value = matrix.get(n, m);
                        if value == Complex::ZERO {
                            continue;
                        }
                        // `1 / (omega - edge - (E_n - E_m) + i gamma_h)`
                        let denominator =
                            Complex::new(omega - opts.edge - excited + energy, opts.gamma_h);
                        let propagated = value * denominator.conj() * (1.0 / denominator.abs_sqr());
                        for (r, emitted) in &emission[*q] {
                            for f in 0..first.blocks()[*r].evals.len() {
                                amplitude[offset[*r] + f] += emitted.get(f, n) * propagated;
                            }
                        }
                    }
                }
                for (r, final_block) in first.blocks().iter().enumerate() {
                    for (f, &final_energy) in final_block.evals.iter().enumerate() {
                        let scattered = amplitude[offset[r] + f];
                        if scattered == Complex::ZERO {
                            continue;
                        }
                        // the energy loss is the excitation energy of the
                        // final state
                        let loss = final_energy - energy;
                        if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                            continue;
                        }
                        let strength = population * scattered.abs_sqr();
                        let shape = opts.width.at(opts.broadening, loss);
                        for (j, &ell) in opts.loss.iter().enumerate() {
                            intensity[i][j] += strength * line(shape, ell - loss);
                        }
                    }
                }
            }
        }
    }
    Ok(SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}

/// The transient RIXS spectrum of the density matrix `rho`: the
/// amplitudes of `rixs` between every initial eigenstate `m` and every
/// final eigenstate `f`, `C_fm(omega_in) = sum_n <f| D_out |n> <n| D_in
/// |m> / (omega_in - edge - E_n + E_m + i gamma_h)`, are carried by the
/// whole density matrix and not by populations alone, and the lifetime
/// of the final states enters as the real amplitude `g_f = sqrt(L)` on
/// the path `(m, f)`,
/// `I = sum_f sum_{m m'} rho_{m m'} C_fm C_fm'^* g_f(l - E_f + E_m) g_f(l
/// - E_f + E_m')`: the paths towards one final state interfere. The
/// phases the equilibrium line shape leaves open are fixed by this
/// model. A path of an excitation energy of at most
/// `opts.elastic_tolerance` has the amplitude zero unless
/// `opts.elastic`. For a diagonal `rho` this is the Kramers-Heisenberg
/// sum of `rixs` without any cutoff.
///
/// # Errors
/// Returns the errors of `rixs` about the options, `Error::InvalidInput`
/// for a `hole` of another space than the spectrum of `rho`, and the
/// errors of `Diagonalized::cross` for an operator that maps a state
/// outside the blocks of the other spectrum.
pub fn rixs_transient(
    rho: &TransientState,
    hole: &Diagonalized,
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    let first = rho.spectrum();
    if first.space != hole.space {
        return Err(Error::InvalidInput(
            "rixs_transient: the states without a core hole and the intermediate ones do not come from the same space"
                .to_owned(),
        ));
    }
    // the emission `V_r^dag D_out V_q` from every block of the states
    // with one core hole
    let emission: Vec<Vec<(usize, Matrix)>> = (0..hole.blocks().len())
        .map(|q| hole.cross(first, d_out, q, 0.0))
        .collect::<Result<_, _>>()?;
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    // per block of the absorption, the amplitude of every intermediate
    // state towards every initial eigenstate at one incident energy
    let mut propagated: Vec<Vec<Vec<Complex>>> = Vec::new();
    // the amplitudes of one final state on its paths towards every
    // initial eigenstate, at one energy loss
    let mut paths = Vec::new();
    for (p, block) in first.blocks().iter().enumerate() {
        let density = rho.rho(p).expect("a block of the spectrum");
        let absorption = first.cross(hole, d_in, p, 0.0)?;
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            // `R_nm = <n| D_in |m> / (omega_in - edge - (E_n - E_m) + i gamma_h)`
            propagated.clear();
            for (q, matrix) in &absorption {
                let target = &hole.blocks()[*q];
                propagated.push(
                    target
                        .evals
                        .iter()
                        .enumerate()
                        .map(|(n, &energy)| {
                            block
                                .evals
                                .iter()
                                .enumerate()
                                .map(|(m, &initial)| {
                                    let denominator = Complex::new(
                                        omega - opts.edge - energy + initial,
                                        opts.gamma_h,
                                    );
                                    matrix.get(n, m)
                                        * denominator.conj()
                                        * (1.0 / denominator.abs_sqr())
                                })
                                .collect::<Vec<Complex>>()
                        })
                        .collect::<Vec<Vec<Complex>>>(),
                );
            }
            // `C_fm = sum_n <f| D_out |n> R_nm`, the sum over the
            // intermediate states of every block: the paths towards one
            // final state through different blocks interfere too
            for r in 0..first.blocks().len() {
                let final_block = &first.blocks()[r];
                for (f, &final_energy) in final_block.evals.iter().enumerate() {
                    let mut amplitudes = vec![Complex::ZERO; block.evals.len()];
                    for (s, (q, _)) in absorption.iter().enumerate() {
                        let Some((_, emitted)) =
                            emission[*q].iter().find(|(target, _)| *target == r)
                        else {
                            continue;
                        };
                        for (n, row) in propagated[s].iter().enumerate() {
                            for (m, &value) in row.iter().enumerate() {
                                amplitudes[m] += emitted.get(f, n) * value;
                            }
                        }
                    }
                    for (j, &ell) in opts.loss.iter().enumerate() {
                        paths.clear();
                        for (m, &c) in amplitudes.iter().enumerate() {
                            let loss = final_energy - block.evals[m];
                            let shape = opts.width.at(opts.broadening, loss);
                            if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                                paths.push(Complex::ZERO);
                            } else {
                                paths.push(c.scale(line(shape, ell - loss).sqrt()));
                            }
                        }
                        intensity[i][j] += coherence(density, &paths);
                    }
                }
            }
        }
    }
    Ok(SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}

/// A final block on the way back: the positions of the states of its
/// sector in the union of the final blocks, and its eigenvectors over
/// those states.
struct Final {
    /// The positions of the states of the sector in the union of the
    /// final blocks.
    places: Vec<usize>,

    /// The number of eigenstates.
    count: usize,

    /// `vectors[a][f]`: the component on the state `a` of the sector of
    /// the eigenstate `f`, the transform of a projected block applied.
    vectors: Vec<Vec<Complex>>,
}

/// The emission from the hole blocks into the final blocks.
struct Emission {
    /// The emission operator from the union of the hole blocks to the
    /// union of the final blocks, sparse.
    operator: Csr,

    /// The final blocks.
    finals: Vec<Final>,
}

impl Emission {
    /// The emission `d_out` from the union of the hole blocks of the
    /// `path` into the final blocks.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for final blocks sharing a state,
    /// the errors of `Expr::transitions` for an operator that maps a
    /// state of the hole blocks outside the final blocks, and of
    /// `Projection::materialize`.
    fn new(path: &Path, d_out: &Expr) -> Result<Emission, Error> {
        let first = path.first;
        let union = Sector::from_sorted(
            first
                .blocks()
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        );
        let count: usize = first
            .blocks()
            .iter()
            .map(|block| block.basis.sector().len())
            .sum();
        if union.len() != count {
            return Err(Error::InvalidInput(
                "the final blocks share a state".to_owned(),
            ));
        }
        let operator = d_out
            .transitions(path.space, &path.union, &union, 0.0)?
            .to_csr(union.len(), path.union.len())?;
        let mut finals = Vec::with_capacity(first.blocks().len());
        // the transforms of the final blocks, materialized once
        let transforms: Vec<Option<&Matrix>> = first
            .blocks()
            .iter()
            .map(|block| match &block.basis {
                BlockBasis::Fock(_) => Ok(None),
                BlockBasis::Projected(projection) => Ok(Some(projection.materialize()?)),
            })
            .collect::<Result<_, Error>>()?;
        for (block, transform) in first.blocks().iter().zip(&transforms) {
            let sector = block.basis.sector();
            // the eigenvectors over the states of the sector, the
            // transform of a projected block applied
            let vectors: Vec<Vec<Complex>> = (0..sector.len())
                .map(|a| {
                    (0..block.evals.len())
                        .map(|f| match transform {
                            None => block.evecs.get(a, f),
                            Some(transform) => (0..transform.ncols())
                                .map(|r| transform.get(a, r) * block.evecs.get(r, f))
                                .sum(),
                        })
                        .collect()
                })
                .collect();
            finals.push(Final {
                places: positions(sector, &union)?,
                count: block.evals.len(),
                vectors,
            });
        }
        Ok(Emission { operator, finals })
    }

    /// `D_out |x>` over the union of the final blocks.
    ///
    /// # Errors
    /// Returns the errors of `Csr::matvec`.
    fn back(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.operator.matvec(x)
    }

    /// `<f| D_out |x>` for every final eigenstate `f` of the final block
    /// `r`, `back` being `D_out |x>`.
    fn amplitudes(&self, r: usize, back: &[Complex]) -> Vec<Complex> {
        let block = &self.finals[r];
        (0..block.count)
            .map(|f| {
                block
                    .places
                    .iter()
                    .zip(&block.vectors)
                    .map(|(&u, row)| row[f].conj() * back[u])
                    .sum()
            })
            .collect()
    }
}

/// The RIXS spectrum of the `initial` thermal state, the one-core-hole
/// Hamiltonian `h_hole` resolved by the Lanczos tridiagonalization
/// instead of the diagonalization: for every initial state `m` and
/// incident energy the vector `(z_m - H_h)^-1 D_in|m>` is solved and
/// carried back by the emission `d_out` into the final eigenstates; the
/// amplitudes, the energy losses and the line of the final states are
/// those of `rixs`. The hole blocks are Fock blocks, the blocks of the
/// `initial` spectrum may be projected. The options are those of `rixs`;
/// `lanczos` certifies the solutions of the resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for a hole block without a state, the
/// errors of `rixs` about the options, the errors of the Lanczos path
/// about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `lanczos.krylov`
/// vectors, and the errors of `Expr::transitions`.
#[allow(clippy::too_many_arguments)]
pub fn rixs_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
    lanczos: &ResolventOpts,
) -> Result<SpectralCurve2D, Error> {
    check(opts)?;
    check_blocks(hole_blocks, "rixs_lanczos")?;
    let path = Path::new(initial, h_hole, space, hole_blocks, opts.edge, *lanczos)?;
    let emission = Emission::new(&path, d_out)?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    for (p, block) in first.blocks().iter().enumerate() {
        let absorption = path.absorption(d_in, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            let shifts = path.shifts(&opts.omega_in, energy, opts.gamma_h);
            let (_, solutions) =
                path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
            for (i, x) in solutions.iter().enumerate() {
                let back = emission.back(x)?;
                for (r, final_block) in first.blocks().iter().enumerate() {
                    for (scattered, &final_energy) in emission
                        .amplitudes(r, &back)
                        .into_iter()
                        .zip(&final_block.evals)
                    {
                        if scattered == Complex::ZERO {
                            continue;
                        }
                        // the energy loss is the excitation energy of the
                        // final state
                        let loss = final_energy - energy;
                        if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                            continue;
                        }
                        let strength = population * scattered.abs_sqr();
                        let shape = opts.width.at(opts.broadening, loss);
                        for (j, &ell) in opts.loss.iter().enumerate() {
                            intensity[i][j] += strength * line(shape, ell - loss);
                        }
                    }
                }
            }
        }
    }
    Ok(SpectralCurve2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::{FRAC_1_SQRT_2, PI};

    use fir::math::{lorentzian, stepped_grid, trapezoid};
    use fir::testing::is_close_slices;

    use crate::basis::{Charge, Sector, Space, State};
    use crate::blocks::{BlockBasis, Projection};
    use crate::diagonalization::DiagOpts;
    use crate::krylov::ResolventOpts;
    use crate::lineshape::{Broadening, LineWidth};
    use crate::xray::{IncidentLight, ScatteringGeometry, TransientState, XasOpts};

    use crate::dense::eigh;
    use crate::diagonalization::diagonalize;
    use crate::xray::xas_lanczos;
    use crate::xray::{incoming_operators, outgoing_operators, spectroscopy_sectors};
    use crate::xray::{xas, xas_transient};

    use crate::testing::{absorption, coherent_levels, pair, product};
    use crate::testing::{adjoint, blocks, diagonal, excitation, fermions, ion, number_operator};

    /// The matrix as its rows.
    fn rows(m: &Matrix) -> Vec<Vec<Complex>> {
        (0..m.nrows())
            .map(|i| (0..m.ncols()).map(|j| m.get(i, j)).collect())
            .collect()
    }

    /// The Hubbard atom over a core shell: the valence orbital `(0, 1)`
    /// and the core orbital `(2, 3)`, the spins up and down, the core
    /// level at `-5`.
    fn atom(u: f64, mu: f64) -> (Space, Expr) {
        let space = fermions(4);
        let h = pair(u, 0, 1)
            + number_operator(-mu, 0)
            + number_operator(-mu, 1)
            + number_operator(-5.0, 2)
            + number_operator(-5.0, 3);
        (space, h)
    }

    /// The states without a core hole: the valence orbital empty, singly
    /// or doubly occupied over the full core shell.
    fn ground(space: &Space) -> Sector {
        Sector::from_states(space, vec![0b1100, 0b1101, 0b1110, 0b1111]).expect("sector")
    }

    /// The states with one core hole: the valence orbital singly or
    /// doubly occupied.
    fn excited(space: &Space) -> Sector {
        Sector::from_states(space, vec![0b0101, 0b1001, 0b0110, 0b1010, 0b0111, 0b1011])
            .expect("sector")
    }

    /// The options of a spectrum of the atom.
    fn options(broadening: Broadening) -> RixsOpts {
        RixsOpts {
            omega_in: stepped_grid(2.0, 0.25, 40),
            loss: stepped_grid(0.0, 0.05, 201),
            edge: 1.3,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening,
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        }
    }

    /// The RIXS spectrum of the atom: `initial` holds the states without
    /// a core hole, `hole` the ones with one core hole, the emission is
    /// the Hermitian conjugate of the absorption.
    fn spectrum(initial: &ThermalState, hole: &Diagonalized, opts: &RixsOpts) -> SpectralCurve2D {
        let d_in = absorption();
        rixs(initial, hole, &d_in, &d_in.dagger(), opts).expect("rixs")
    }

    /// The Kramers-Heisenberg sum on dense matrices, independent of the
    /// blocks and of the transition tables: the eigenbases of the two
    /// sectors from the dense Hamiltonians and the operators between the
    /// Fock states.
    fn dense_rixs(
        space: &Space,
        h: &Expr,
        ground: &Sector,
        excited: &Sector,
        beta: f64,
        opts: &RixsOpts,
    ) -> SpectralCurve2D {
        let (hi, hh) = (
            h.assemble(space, ground, ground, 0.0).expect("assemble"),
            h.assemble(space, excited, excited, 0.0).expect("assemble"),
        );
        // the absorption lifts the states without a core hole into the
        // ones with one core hole, the emission brings them back
        let d_in = absorption();
        let absorb = d_in
            .assemble(space, ground, excited, 0.0)
            .expect("assemble");
        let emit = d_in
            .dagger()
            .assemble(space, excited, ground, 0.0)
            .expect("assemble");
        let (ei, vi) = eigh(&hi).expect("eigh");
        let (eh, vh) = eigh(&hh).expect("eigh");
        let emin = ei.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = ei.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        // in the eigenbases: `V_g^dag D_out V_h` and `V_h^dag D_in V_g`
        let emit = product(&product(&adjoint(&rows(&vi)), &rows(&emit)), &rows(&vh));
        let absorb = product(&product(&adjoint(&rows(&vh)), &rows(&absorb)), &rows(&vi));
        let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            for (m, &w) in weights.iter().enumerate() {
                for (f, &ef) in ei.iter().enumerate() {
                    let mut amplitude = Complex::ZERO;
                    for (n, &en) in eh.iter().enumerate() {
                        let denominator =
                            Complex::new(omega - opts.edge - en + ei[m], opts.gamma_h);
                        amplitude += emit[f][n]
                            * absorb[n][m]
                            * denominator.conj()
                            * (1.0 / denominator.abs_sqr());
                    }
                    let loss = ef - ei[m];
                    if !opts.elastic && loss.abs() <= opts.elastic_tolerance {
                        continue;
                    }
                    for (j, &ell) in opts.loss.iter().enumerate() {
                        intensity[i][j] +=
                            w / z * amplitude.abs_sqr() * line(opts.broadening, ell - loss);
                    }
                }
            }
        }
        SpectralCurve2D {
            omega_in: opts.omega_in.clone(),
            loss: opts.loss.clone(),
            intensity,
        }
    }

    /// `sum_m p_m ||D_out R_m D_in|m>||^2` by the dense spectral
    /// decomposition, `R_m = (omega - edge + E_m - H_h + i gamma)^-1`.
    fn dense_norm(
        space: &Space,
        h: &Expr,
        ground: &Sector,
        excited: &Sector,
        beta: f64,
        point: (f64, f64, f64),
    ) -> f64 {
        let (omega, edge, gamma) = point;
        let (hi, hh) = (
            h.assemble(space, ground, ground, 0.0).expect("assemble"),
            h.assemble(space, excited, excited, 0.0).expect("assemble"),
        );
        let d_in = absorption();
        let absorb = d_in
            .assemble(space, ground, excited, 0.0)
            .expect("assemble");
        let emit = d_in
            .dagger()
            .assemble(space, excited, ground, 0.0)
            .expect("assemble");
        let (ei, vi) = eigh(&hi).expect("eigh");
        let (eh, vh) = eigh(&hh).expect("eigh");
        let emin = ei.iter().copied().fold(f64::INFINITY, f64::min);
        let weights: Vec<f64> = ei.iter().map(|e| (-beta * (e - emin)).exp()).collect();
        let z: f64 = weights.iter().sum();
        let (ng, nh) = (ei.len(), eh.len());
        let mut total = 0.0;
        for m in 0..ng {
            // `D_in |m>` in the Fock basis of the states with one core
            // hole
            let lifted: Vec<Complex> = (0..nh)
                .map(|r| (0..ng).map(|c| absorb.get(r, c) * vi.get(c, m)).sum())
                .collect();
            // the resolvent applied, in the eigenbasis of the core-hole
            // Hamiltonian
            let solved: Vec<Complex> = (0..nh)
                .map(|r| {
                    (0..nh)
                        .map(|n| {
                            let overlap: Complex =
                                (0..nh).map(|c| vh.get(c, n).conj() * lifted[c]).sum();
                            let denominator = Complex::new(omega - edge + ei[m] - eh[n], gamma);
                            vh.get(r, n)
                                * overlap
                                * denominator.conj()
                                * (1.0 / denominator.abs_sqr())
                        })
                        .sum()
                })
                .collect();
            // `D_out` brings it back, the norm runs over every state
            // without a core hole
            let back: Vec<Complex> = (0..ng)
                .map(|r| (0..nh).map(|c| emit.get(r, c) * solved[c]).sum())
                .collect();
            total += weights[m] / z * back.iter().map(|y| y.abs_sqr()).sum::<f64>();
        }
        total
    }

    /// Whether every intensity of `found` is its `expected` one within
    /// `tolerance`, absolute and relative to the expected value.
    fn agree(found: &SpectralCurve2D, expected: &SpectralCurve2D, tolerance: f64) -> bool {
        found.omega_in == expected.omega_in
            && found.loss == expected.loss
            && found
                .intensity
                .iter()
                .zip(&expected.intensity)
                .all(|(a, b)| is_close_slices(a, b, tolerance, tolerance))
    }

    /// A lone empty valence level over a lone core level scatters
    /// elastically alone: the amplitude is the resolvent of the core-hole
    /// state at the energy `edge + epsilon_v - epsilon_c`, the line the
    /// one of the final states at the zero loss.
    #[test]
    fn a_lone_empty_level_scatters_elastically() {
        let space = fermions(2);
        // the valence level at `-1`, the core level at `-5`
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let opts = DiagOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b10]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let hole = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b01]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let d = excitation(0, 1);
        let opts = RixsOpts {
            omega_in: stepped_grid(1.0, 0.3, 21),
            loss: stepped_grid(-1.0, 0.05, 41),
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.15),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let found = rixs(&initial, &hole, &d, &d.dagger(), &opts).expect("rixs");
        assert_eq!(found.omega_in, opts.omega_in);
        assert_eq!(found.loss, opts.loss);
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            let propagator = 1.0 / ((omega - 4.0).powi(2) + 0.2_f64.powi(2));
            for (j, &ell) in opts.loss.iter().enumerate() {
                let expected = propagator * lorentzian(ell, 0.0, 0.15);
                assert!(
                    (found.intensity[i][j] - expected).abs() <= 1e-12 * (1.0 + expected),
                    "{omega} {ell}: {} vs {expected}",
                    found.intensity[i][j]
                );
            }
        }
        // without the elastic channel nothing is left
        let opts = RixsOpts {
            elastic: false,
            elastic_tolerance: 0.05,
            ..opts
        };
        let found = rixs(&initial, &hole, &d, &d.dagger(), &opts).expect("rixs");
        assert!(found.intensity.iter().flatten().all(|&i| i == 0.0));
    }

    /// The Hubbard atom agrees with the Kramers-Heisenberg sum on dense
    /// matrices, for a Lorentzian and for a Gaussian line.
    #[test]
    fn the_hubbard_atom_agrees_with_the_dense_sum() {
        let (space, h) = atom(4.0, 0.7);
        let (ground, excited) = (ground(&space), excited(&space));
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&ground)), &opts)
                .expect("initial"),
            5.0,
        )
        .expect("state");
        let hole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        for broadening in [Broadening::Lorentzian(0.15), Broadening::Gaussian(0.1)] {
            let opts = options(broadening);
            let found = spectrum(&initial, &hole, &opts);
            let expected = dense_rixs(&space, &h, &ground, &excited, 5.0, &opts);
            assert!(agree(&found, &expected, 1e-12), "{broadening:?}");
            assert!(found.intensity.iter().flatten().any(|&i| i > 1e-3));
        }
    }

    /// The transient spectrum of a diagonal density matrix is the
    /// Kramers-Heisenberg sum, the states with a core hole in several
    /// blocks: the paths towards one final state through different blocks
    /// of the intermediate states are summed before they interfere. The
    /// empty valence orbital of the Hubbard atom reaches the two core
    /// holes of a spin down through the absorption, both returning to the
    /// same final state: the two states in two blocks, the interference
    /// is lost unless the amplitudes are summed over the blocks.
    #[test]
    fn the_transient_spectrum_with_a_hole_in_several_blocks_is_the_dense_sum() {
        let (space, h) = atom(4.0, 0.7);
        let (ground, excited) = (ground(&space), excited(&space));
        let opts = DiagOpts::default();
        let first = diagonalize(&h, &space, &blocks(std::slice::from_ref(&ground)), &opts)
            .expect("initial");
        // the six states with one core hole in three blocks, the pair
        // `1001` and `0110` the empty valence orbital reaches split over
        // the first two
        let split = [
            Sector::from_states(&space, vec![0b1001, 0b0101, 0b0111]).expect("sector"),
            Sector::from_states(&space, vec![0b0110, 0b1010, 0b1011]).expect("sector"),
        ];
        assert_eq!(split[0].len() + split[1].len(), excited.len());
        let hole = diagonalize(&h, &space, &blocks(&split), &opts).expect("hole");
        let whole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        let initial = ThermalState::new(first.clone(), 5.0).expect("state");
        let z = initial.shifted_partition_function();
        let rho = first
            .blocks()
            .iter()
            .enumerate()
            .map(|(b, block)| {
                diagonal(
                    &(0..block.evals.len())
                        .map(|m| initial.weights(b)[m] / z)
                        .collect::<Vec<f64>>(),
                )
            })
            .collect();
        let transient = TransientState::new(first, rho).expect("transient");
        let opts = options(Broadening::Lorentzian(0.15));
        let d = absorption();
        let found = rixs_transient(&transient, &hole, &d, &d.dagger(), &opts).expect("rixs");
        let expected = dense_rixs(&space, &h, &ground, &excited, 5.0, &opts);
        // the paths through the two blocks do interfere: the sum block
        // by block is not the answer
        let whole = rixs_transient(&transient, &whole, &d, &d.dagger(), &opts).expect("rixs");
        assert!(agree(&whole, &expected, 1e-12));
        assert!(agree(&found, &expected, 1e-12));
    }

    /// Two valence levels without interaction scatter inelastically:
    /// the electron excited from the core into the empty level `v2`
    /// returns to the occupied one `v1` with a loss
    /// `epsilon_v2 - epsilon_v1`, or to `v2` elastically, with equal
    /// amplitudes; without the elastic channel the difference is the
    /// elastic line.
    #[test]
    fn two_valence_levels_scatter_inelastically_without_interaction() {
        let space = fermions(3);
        // `v1` at `-1` occupied, `v2` at `-0.4` empty, the core at `-5`
        let h = number_operator(-1.0, 0) + number_operator(-0.4, 1) + number_operator(-5.0, 2);
        let opts = DiagOpts::default();
        // `v1` occupied over the full core shell, and `v2` occupied: the
        // final state of the inelastic channel, without any population at
        // the low temperature
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b101, 0b110]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        // `v1` and `v2` occupied over one core hole
        let hole = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b011]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, 60.0)
            .expect("state")
            .truncate(1e-12)
            .expect("truncate")
            .state;
        let d_in = excitation(0, 2) + excitation(1, 2);
        let opts = RixsOpts {
            omega_in: stepped_grid(1.0, 0.3, 21),
            loss: stepped_grid(-0.5, 0.05, 41),
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let found = rixs(&initial, &hole, &d_in, &d_in.dagger(), &opts).expect("rixs");
        let without = RixsOpts {
            elastic: false,
            elastic_tolerance: 0.05,
            ..opts.clone()
        };
        let bare = rixs(&initial, &hole, &d_in, &d_in.dagger(), &without).expect("rixs");
        // the core-hole state lies `4.6` above the initial one
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            let propagator = 1.0 / ((omega - 4.6).powi(2) + 0.2_f64.powi(2));
            for (j, &ell) in opts.loss.iter().enumerate() {
                let elastic = propagator * lorentzian(ell, 0.0, 0.1);
                let inelastic = propagator * lorentzian(ell - 0.6, 0.0, 0.1);
                let found = found.intensity[i][j];
                assert!(
                    (found - elastic - inelastic).abs() <= 1e-12 * (1.0 + elastic + inelastic),
                    "{omega} {ell}: {found}"
                );
                assert!((bare.intensity[i][j] - inelastic).abs() <= 1e-12 * (1.0 + inelastic));
                assert!((found - bare.intensity[i][j] - elastic).abs() <= 1e-12 * (1.0 + elastic));
            }
        }
        // the inelastic line peaks at the loss `0.6 = epsilon_v2 - epsilon_v1`
        let (peak, _) = bare.intensity[0]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .expect("a grid");
        assert!((opts.loss[peak] - 0.6).abs() <= 1e-12);
    }

    /// The table of the widths sets the Lorentzian of every final-state
    /// line by its energy loss, on the path of the diagonalization and on
    /// the Lanczos path: the lines at the losses `0` and `0.6` of the two
    /// valence levels take the half widths `0.1` and `0.4`.
    #[test]
    fn the_table_of_the_widths_takes_the_energy_loss() {
        let space = fermions(3);
        // `v1` at `-1` occupied, `v2` at `-0.4` empty, the core at `-5`
        let h = number_operator(-1.0, 0) + number_operator(-0.4, 1) + number_operator(-5.0, 2);
        let opts = DiagOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b101, 0b110]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let excited = Sector::from_states(&space, vec![0b011]).expect("sector");
        let hole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        let initial = ThermalState::new(first, 60.0)
            .expect("state")
            .truncate(1e-12)
            .expect("truncate")
            .state;
        let d_in = excitation(0, 2) + excitation(1, 2);
        let opts = RixsOpts {
            omega_in: stepped_grid(1.0, 0.3, 21),
            loss: stepped_grid(-0.5, 0.05, 41),
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let table = opts
            .clone()
            .width(LineWidth::Table(vec![(0.0, 0.1), (0.6, 0.4)]));
        let found = rixs(&initial, &hole, &d_in, &d_in.dagger(), &table).expect("rixs");
        let solved = rixs_lanczos(
            &initial,
            &h,
            &space,
            &blocks(std::slice::from_ref(&excited)),
            &d_in,
            &d_in.dagger(),
            &table,
            &ResolventOpts {
                tolerance: 1e-10,
                krylov: 300,
                ..ResolventOpts::default()
            },
        )
        .expect("rixs by Lanczos");
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            // the core-hole state lies `4.6` above the initial one
            let propagator = 1.0 / ((omega - 4.6).powi(2) + 0.2_f64.powi(2));
            for (j, &ell) in opts.loss.iter().enumerate() {
                let expected =
                    propagator * (lorentzian(ell, 0.0, 0.1) + lorentzian(ell - 0.6, 0.0, 0.4));
                assert!(
                    (found.intensity[i][j] - expected).abs() <= 1e-12 * (1.0 + expected),
                    "{omega} {ell}: {} against {expected}",
                    found.intensity[i][j]
                );
                assert!(
                    (solved.intensity[i][j] - expected).abs() <= 1e-6 * (1.0 + expected),
                    "by Lanczos at {omega} {ell}: {} against {expected}",
                    solved.intensity[i][j]
                );
            }
        }

        // bad tables, and a table with another profile than the Lorentzian
        for width in [
            LineWidth::Table(vec![]),
            LineWidth::Table(vec![(1.0, 0.1), (0.0, 0.2)]),
            LineWidth::Table(vec![(0.0, 0.0)]),
        ] {
            let bad = opts.clone().width(width.clone());
            assert!(
                matches!(
                    rixs(&initial, &hole, &d_in, &d_in.dagger(), &bad),
                    Err(Error::InvalidInput(_))
                ),
                "{width:?}"
            );
        }
        let voigt = RixsOpts {
            broadening: Broadening::Voigt {
                sigma: 0.05,
                gamma: 0.05,
            },
            ..opts.clone()
        };
        assert!(rixs(&initial, &hole, &d_in, &d_in.dagger(), &voigt).is_ok());
        let bad = voigt.width(LineWidth::Table(vec![(0.0, 0.1)]));
        assert!(matches!(
            rixs(&initial, &hole, &d_in, &d_in.dagger(), &bad),
            Err(Error::InvalidInput(_))
        ));
        for broadening in [
            Broadening::Voigt {
                sigma: 0.0,
                gamma: 0.1,
            },
            Broadening::Voigt {
                sigma: 0.1,
                gamma: 0.0,
            },
        ] {
            let bad = RixsOpts {
                broadening,
                ..opts.clone()
            };
            assert!(
                matches!(
                    rixs(&initial, &hole, &d_in, &d_in.dagger(), &bad),
                    Err(Error::InvalidInput(_))
                ),
                "{broadening:?}"
            );
        }
    }

    /// The integral over the energy loss is the norm of the scattered
    /// state, `sum_m p_m ||D_out R_m D_in|m>||^2`: the final states are
    /// complete, the elastic channel is kept and the cutoff is zero.
    #[test]
    fn the_loss_integral_is_the_norm_of_the_scattered_state() {
        let (space, h) = atom(4.0, 0.7);
        let (ground, excited) = (ground(&space), excited(&space));
        // one block per occupation of the valence orbital, the final
        // states complete
        let opts = DiagOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[
                Sector::from_states(&space, vec![0b1100]).expect("sector"),
                Sector::from_states(&space, vec![0b1101, 0b1110]).expect("sector"),
                Sector::from_states(&space, vec![0b1111]).expect("sector"),
            ]),
            &opts,
        )
        .expect("initial");
        let initial = ThermalState::new(first, 5.0).expect("state");
        let hole =
            diagonalize(&h, &space, &blocks(std::slice::from_ref(&excited)), &opts).expect("hole");
        // `2001` losses by `0.005` from `-4` to `6`: the lines at
        // `-0.7`, `0` and `3.3`, ten points per standard deviation
        let opts = RixsOpts {
            omega_in: stepped_grid(3.0, 0.7, 15),
            loss: stepped_grid(-4.0, 0.005, 2001),
            edge: 1.3,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Gaussian(0.05),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let found = spectrum(&initial, &hole, &opts);
        for (i, &omega) in opts.omega_in.iter().enumerate() {
            let norm = dense_norm(&space, &h, &ground, &excited, 5.0, (omega, 1.3, 0.3));
            let integral = trapezoid(&found.intensity[i], 0.005);
            assert!(
                (integral - norm).abs() <= 1e-12 * (1.0 + norm),
                "{omega}: {integral} vs {norm}"
            );
        }
    }

    /// The spectrum does not depend on the basis of a degenerate
    /// subspace of the final states: the block of the singly occupied
    /// valence orbital on a basis turned by 45 degrees gives the
    /// spectrum of the Fock blocks.
    #[test]
    fn a_turned_basis_of_a_degenerate_subspace_leaves_the_spectrum() {
        let (space, h) = atom(4.0, 0.7);
        let single = Sector::from_states(&space, vec![0b1101, 0b1110]).expect("sector");
        let opts = DiagOpts::default();
        let fock = |sector: Vec<State>| {
            BlockBasis::Fock(Sector::from_states(&space, sector).expect("sector"))
        };
        let plain = diagonalize(
            &h,
            &space,
            &[
                fock(vec![0b1100]),
                fock(vec![0b1101, 0b1110]),
                fock(vec![0b1111]),
            ],
            &opts,
        )
        .expect("plain");
        let mut turn = Matrix::zeros(2);
        turn.set(0, 0, Complex::from(FRAC_1_SQRT_2));
        turn.set(0, 1, Complex::from(FRAC_1_SQRT_2));
        turn.set(1, 0, Complex::from(FRAC_1_SQRT_2));
        turn.set(1, 1, Complex::from(-FRAC_1_SQRT_2));
        let turned = diagonalize(
            &h,
            &space,
            &[
                fock(vec![0b1100]),
                BlockBasis::Projected(Projection::new(single, turn).expect("projection")),
                fock(vec![0b1111]),
            ],
            &opts,
        )
        .expect("turned");
        let hole = diagonalize(&h, &space, &blocks(&[excited(&space)]), &opts).expect("hole");
        let opts = options(Broadening::Lorentzian(0.15));
        let plain = spectrum(&ThermalState::new(plain, 5.0).expect("state"), &hole, &opts);
        let turned = spectrum(
            &ThermalState::new(turned, 5.0).expect("state"),
            &hole,
            &opts,
        );
        assert!(plain.intensity.iter().flatten().any(|&i| i > 1e-3));
        assert!(agree(&turned, &plain, 1e-12));
    }

    /// An empty or non-finite grid, a `gamma_h` or a width of the
    /// broadening that is not finite and positive, a cutoff outside
    /// `[0, 1)`, a negative tolerance, a non-finite edge and spectra of
    /// different spaces are refused.
    #[test]
    fn bad_options_are_refused() {
        let space = fermions(2);
        let h = number_operator(-1.0, 0) + number_operator(-5.0, 1);
        let opts = DiagOpts::default();
        let first = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b10]).expect("sector")]),
            &opts,
        )
        .expect("initial");
        let hole = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b01]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let initial = ThermalState::new(first, 1.0).expect("state");
        let d = excitation(0, 1);
        let refused = |opts: RixsOpts| {
            matches!(
                rixs(&initial, &hole, &d, &d.dagger(), &opts),
                Err(Error::InvalidInput(_))
            )
        };
        let good = RixsOpts {
            omega_in: vec![4.0],
            loss: vec![0.0],
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        assert!(rixs(&initial, &hole, &d, &d.dagger(), &good).is_ok());
        assert!(refused(RixsOpts {
            omega_in: vec![],
            ..good.clone()
        }));
        assert!(refused(RixsOpts {
            loss: vec![],
            ..good.clone()
        }));
        assert!(refused(RixsOpts {
            omega_in: vec![f64::NAN],
            ..good.clone()
        }));
        assert!(refused(RixsOpts {
            loss: vec![f64::INFINITY],
            ..good.clone()
        }));
        for gamma_h in [0.0, -0.2, f64::INFINITY] {
            assert!(refused(RixsOpts {
                gamma_h,
                ..good.clone()
            }));
        }
        for broadening in [Broadening::Lorentzian(0.0), Broadening::Gaussian(f64::NAN)] {
            assert!(refused(RixsOpts {
                broadening,
                ..good.clone()
            }));
        }
        for cutoff in [-0.1, 1.0] {
            assert!(refused(RixsOpts {
                cutoff,
                ..good.clone()
            }));
        }
        for elastic_tolerance in [-0.1, f64::NAN] {
            assert!(refused(RixsOpts {
                elastic_tolerance,
                ..good.clone()
            }));
        }
        assert!(refused(RixsOpts {
            edge: f64::NAN,
            ..good.clone()
        }));
        // another space
        let other = fermions(3);
        let foreign = diagonalize(
            &(number_operator(-1.0, 0) + number_operator(-5.0, 1) + number_operator(-5.0, 2)),
            &other,
            &blocks(&[Sector::from_states(&other, vec![0b001]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        assert!(rixs(&initial, &foreign, &d, &d.dagger(), &good).is_err());
    }

    /// The density matrix of the pure state of the components `psi`:
    /// `psi_m conj(psi_n)`.
    fn pure(psi: &[Complex]) -> Matrix {
        let mut rho = Matrix::zeros(psi.len());
        for (m, &a) in psi.iter().enumerate() {
            for (n, &b) in psi.iter().enumerate() {
                rho.set(m, n, a * b.conj());
            }
        }
        rho
    }

    /// Half the sum of the matrices `a` and `b`.
    fn average(a: &Matrix, b: &Matrix) -> Matrix {
        let mut out = Matrix::zeros(a.nrows());
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                out.set(i, j, (a.get(i, j) + b.get(i, j)).scale(0.5));
            }
        }
        out
    }

    /// Whether every `found` is its `expected` one within `tolerance`,
    /// absolute and relative to the expected value.
    fn close(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        is_close_slices(found, expected, tolerance, tolerance)
    }

    /// The Hubbard atom over the core shell with coherences within and
    /// beyond the twofold degenerate pair of the singly occupied valence
    /// orbital: the spectrum without a core hole, the one with a core
    /// hole, the absorption and four complex components in that
    /// eigenbasis, the pair first.
    fn coherent_atom() -> (Diagonalized, Diagonalized, Expr, Vec<Complex>) {
        let (space, h) = atom(4.0, 0.7);
        let opts = DiagOpts::default();
        let first = diagonalize(&h, &space, &blocks(&[ground(&space)]), &opts).expect("initial");
        let hole = diagonalize(&h, &space, &blocks(&[excited(&space)]), &opts).expect("hole");
        // the pair lies lowest
        assert!((first.blocks()[0].evals[0] - first.blocks()[0].evals[1]).abs() < 1e-12);
        assert!(first.blocks()[0].evals[2] - first.blocks()[0].evals[1] > 0.1);
        let psi = vec![
            Complex::new(0.5, -0.2),
            Complex::new(0.6, 0.1),
            Complex::new(0.3, 0.2),
            Complex::new(-0.1, 0.4),
        ];
        (first, hole, absorption(), psi)
    }

    /// Three valence levels `v1`, `v2`, `v3` over a core level: `v1` and
    /// `v2` are degenerate, `v3` lies higher. The states without a core
    /// hole hold two valence electrons, the state with a core hole holds
    /// all three and is reached from every one of them, so that the
    /// coherences count in both spectra. The pair `|13>`, `|23>` is
    /// degenerate, `|12>` lies lowest: the spectrum without a core hole,
    /// the one with a core hole, the absorption and three complex
    /// components in that eigenbasis.
    fn three_levels() -> (Diagonalized, Diagonalized, Expr, Vec<Complex>) {
        let space = fermions(4);
        // `v1` and `v2` at `-1`, `v3` at `-0.4`, the core level at `-5`
        let h = number_operator(-1.0, 0)
            + number_operator(-1.0, 1)
            + number_operator(-0.4, 2)
            + number_operator(-5.0, 3);
        let initial = Sector::from_states(&space, vec![0b1011, 0b1101, 0b1110]).expect("sector");
        let opts = DiagOpts::default();
        let first = diagonalize(&h, &space, &blocks(&[initial]), &opts).expect("initial");
        let hole = diagonalize(
            &h,
            &space,
            &blocks(&[Sector::from_states(&space, vec![0b0111]).expect("sector")]),
            &opts,
        )
        .expect("hole");
        let evals = &first.blocks()[0].evals;
        // `|12>` lies lowest, the pair is degenerate
        assert!(evals[1] - evals[0] > 0.1);
        assert!((evals[2] - evals[1]).abs() < 1e-12);
        let psi = vec![
            Complex::new(0.3, 0.2),
            Complex::new(0.5, -0.2),
            Complex::new(0.6, 0.1),
        ];
        (
            first,
            hole,
            excitation(0, 3) + excitation(1, 3) + excitation(2, 3),
            psi,
        )
    }

    /// The transient spectra do not depend on the basis of a degenerate
    /// subspace: the eigenvectors of the pair turned by a unitary and the
    /// density matrix turned with them give the same spectra, while the
    /// coherences do count.
    #[test]
    fn a_turned_basis_of_a_degenerate_subspace_leaves_the_transient_spectra() {
        let (first, hole, d, psi) = three_levels();
        // the unitary turn of the pair, on the eigenstates `1` and `2`
        let mut turn = Matrix::identity(psi.len());
        let (cos, sin) = (0.7_f64.cos(), 0.7_f64.sin());
        turn.set(1, 1, Complex::from(cos));
        turn.set(1, 2, Complex::from_polar(-sin, -1.1));
        turn.set(2, 1, Complex::from_polar(sin, 1.1));
        turn.set(2, 2, Complex::from(cos));
        let rho = pure(&psi);
        let mut blocks = first.blocks().to_vec();
        blocks[0].evecs = first.blocks()[0].evecs.matmul(&turn);
        let turned = Diagonalized::from_blocks(first.space.clone(), blocks);
        let plain = TransientState::new(first.clone(), vec![rho.clone()]).expect("transient");
        let turned = TransientState::new(turned, vec![turn.adjoint().matmul(&rho).matmul(&turn)])
            .expect("transient");
        let bare = TransientState::new(
            first,
            vec![diagonal(
                &psi.iter().map(|z| z.abs_sqr()).collect::<Vec<f64>>(),
            )],
        )
        .expect("transient");
        let xas_opts = XasOpts {
            omega: stepped_grid(2.0, 0.1, 60),
            edge: 1.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
        };
        let plain_xas = xas_transient(&plain, &hole, &d, &xas_opts).expect("xas_transient");
        let turned_xas = xas_transient(&turned, &hole, &d, &xas_opts).expect("xas_transient");
        let bare_xas = xas_transient(&bare, &hole, &d, &xas_opts).expect("xas_transient");
        assert!(close(&plain_xas.intensity, &turned_xas.intensity, 1e-12));
        // the coherences count
        assert!(!close(&plain_xas.intensity, &bare_xas.intensity, 1e-3));
        let rixs_opts = options(Broadening::Lorentzian(0.15));
        let plain_rixs =
            rixs_transient(&plain, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        let turned_rixs =
            rixs_transient(&turned, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        let bare_rixs =
            rixs_transient(&bare, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        assert!(agree(&plain_rixs, &turned_rixs, 1e-12));
        assert!(!agree(&plain_rixs, &bare_rixs, 1e-3));
    }

    /// The intensity is linear in the density matrix: the spectrum of
    /// half the sum of two density matrices is the average of their
    /// spectra; a hole of another space is refused.
    #[test]
    fn the_intensity_is_linear_in_the_density_matrix() {
        let (first, hole, d, psi) = coherent_atom();
        let other = vec![
            Complex::new(0.2, 0.5),
            Complex::new(-0.4, 0.1),
            Complex::new(0.5, 0.3),
            Complex::new(0.3, -0.2),
        ];
        let (one, two) = (pure(&psi), pure(&other));
        let mixed =
            TransientState::new(first.clone(), vec![average(&one, &two)]).expect("transient");
        let one = TransientState::new(first.clone(), vec![one]).expect("transient");
        let two = TransientState::new(first, vec![two]).expect("transient");
        let xas_opts = XasOpts {
            omega: stepped_grid(2.0, 0.1, 60),
            edge: 1.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
        };
        let mixed_xas = xas_transient(&mixed, &hole, &d, &xas_opts).expect("xas_transient");
        let one_xas = xas_transient(&one, &hole, &d, &xas_opts).expect("xas_transient");
        let two_xas = xas_transient(&two, &hole, &d, &xas_opts).expect("xas_transient");
        let mean: Vec<f64> = one_xas
            .intensity
            .iter()
            .zip(&two_xas.intensity)
            .map(|(a, b)| 0.5 * (a + b))
            .collect();
        assert!(close(&mixed_xas.intensity, &mean, 1e-12));
        let rixs_opts = options(Broadening::Lorentzian(0.15));
        let mixed_rixs =
            rixs_transient(&mixed, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        let one_rixs =
            rixs_transient(&one, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        let two_rixs =
            rixs_transient(&two, &hole, &d, &d.dagger(), &rixs_opts).expect("rixs_transient");
        for ((a, b), m) in one_rixs
            .intensity
            .iter()
            .zip(&two_rixs.intensity)
            .zip(&mixed_rixs.intensity)
        {
            for ((x, y), z) in a.iter().zip(b).zip(m) {
                assert!((z - 0.5 * (x + y)).abs() <= 1e-12 * (1.0 + z.abs()));
            }
        }
        // a hole of another space
        let other = fermions(2);
        let foreign = diagonalize(
            &number_operator(-1.0, 0),
            &other,
            &blocks(&[Sector::from_states(&other, vec![0b01]).expect("sector")]),
            &DiagOpts::default(),
        )
        .expect("hole");
        assert!(matches!(
            rixs_transient(&mixed, &foreign, &d, &d.dagger(), &rixs_opts),
            Err(Error::InvalidInput(_))
        ));
    }

    /// Two paths towards one final state interfere: after the quench the
    /// electron lifted from the core returns into `v1` or into `v2`, and
    /// the closed form carries the real amplitude `g = sqrt(L)` of the
    /// final state on every path; the elastic paths carry weight.
    #[test]
    fn two_paths_interfere() {
        let model = coherent_levels();
        let d_out = model.d.dagger();
        let t = 0.37;
        let rho = TransientState::from_real_time(&model.quench, t).expect("transient");
        let opts = RixsOpts {
            omega_in: stepped_grid(1.0, 0.3, 21),
            loss: stepped_grid(-1.0, 0.05, 41),
            edge: 0.0,
            gamma_h: 0.2,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.1),
            width: LineWidth::Constant,
            elastic: true,
            elastic_tolerance: 0.0,
        };
        let (absorption, emission, energies) = (model.absorption, model.emission, model.energies);
        let (mut kept, mut dropped) = (0.0, 0.0);
        for elastic in [true, false] {
            let opts = RixsOpts {
                elastic,
                elastic_tolerance: 0.05,
                ..opts.clone()
            };
            let found =
                rixs_transient(&rho, &model.hole, &model.d, &d_out, &opts).expect("rixs_transient");
            let g = |x: f64| Complex::from(line(opts.broadening, x).sqrt());
            for (i, &omega) in opts.omega_in.iter().enumerate() {
                for (j, &ell) in opts.loss.iter().enumerate() {
                    let mut expected = Complex::ZERO;
                    for f in 0..2 {
                        for m in 0..2 {
                            for n in 0..2 {
                                // `C_fm` and the losses of the two paths
                                let amplitude = |k: usize| {
                                    emission[f] * absorption[k]
                                        / Complex::new(
                                            omega - energies[2] + energies[k],
                                            opts.gamma_h,
                                        )
                                };
                                let (loss_m, loss_n) =
                                    (energies[f] - energies[m], energies[f] - energies[n]);
                                if !elastic
                                    && (loss_m.abs() <= opts.elastic_tolerance
                                        || loss_n.abs() <= opts.elastic_tolerance)
                                {
                                    continue;
                                }
                                expected += model.c[m]
                                    * model.c[n].conj()
                                    * Complex::from_polar(1.0, -(energies[m] - energies[n]) * t)
                                    * amplitude(m)
                                    * amplitude(n).conj()
                                    * g(ell - loss_m)
                                    * g(ell - loss_n);
                            }
                        }
                    }
                    assert!(
                        (found.intensity[i][j] - expected.re).abs() <= 1e-12 * (1.0 + expected.re),
                        "elastic {elastic}: {omega} {ell}"
                    );
                    if elastic {
                        kept += found.intensity[i][j];
                    } else {
                        dropped += found.intensity[i][j];
                    }
                }
            }
        }
        // the elastic paths carry weight
        assert!(kept > dropped);
    }

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// expected value.
    fn agree_within_peak(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        is_close_slices(found, expected, tolerance * peak, 0.0)
    }

    /// The spectra of the Lanczos path are those of the diagonalization:
    /// a `d` ion with one electron over a `p` core shell, `270` states
    /// with one core hole, absorption and scattering; a hole block
    /// without a state is refused.
    #[test]
    fn the_lanczos_spectra_are_the_diagonalized_ones() {
        let (space, h, transition) = ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        assert_eq!(first.iter().map(Sector::len).sum::<usize>(), 10);
        assert_eq!(holes.iter().map(Sector::len).sum::<usize>(), 270);
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let hole = diagonalize(&h, &space, &blocks(&holes), &opts).expect("hole");
        let light = IncidentLight::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let d_in = incoming_operators(&space, &transition, &light, None)
            .expect("operators")
            .remove(0);
        let d_out = outgoing_operators(
            &space,
            &transition,
            &light,
            ScatteringGeometry::pi([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("emission")
        .remove(0);

        let xas_opts = XasOpts {
            omega: stepped_grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
        };
        let expected = xas(&initial, &hole, &d_in, &xas_opts).expect("xas");
        let found = xas_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &xas_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect("xas_lanczos");
        assert!(expected.intensity.iter().all(|i| i.is_finite()));
        assert!(expected.intensity.iter().fold(0.0_f64, |p, &x| p.max(x)) > 0.1);
        assert!(agree_within_peak(
            &found.intensity,
            &expected.intensity,
            1e-10
        ));

        let rixs_opts = RixsOpts {
            omega_in: stepped_grid(9.0, 0.4, 15),
            loss: stepped_grid(-0.5, 0.1, 61),
            edge: 0.0,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            width: LineWidth::Constant,
            elastic: false,
            elastic_tolerance: 0.05,
        };
        let expected = rixs(&initial, &hole, &d_in, &d_out, &rixs_opts).expect("rixs");
        let found = rixs_lanczos(
            &initial,
            &h,
            &space,
            &blocks(&holes),
            &d_in,
            &d_out,
            &rixs_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect("rixs_lanczos");
        let peak = expected
            .intensity
            .iter()
            .flatten()
            .fold(0.0_f64, |p, &x| p.max(x));
        assert!(peak > 1e-3);
        for (a, b) in found.intensity.iter().zip(&expected.intensity) {
            assert!(agree_within_peak(a, b, 1e-10));
        }
        // a hole block without a state
        let void = BlockBasis::Fock(
            Sector::new(&space, &[Charge::NFermion(space.n_factors() + 1)]).expect("sector"),
        );
        assert!(void.is_empty());
        let err = rixs_lanczos(
            &initial,
            &h,
            &space,
            std::slice::from_ref(&void),
            &d_in,
            &d_out,
            &rixs_opts,
            &ResolventOpts {
                tolerance: 1e-11,
                krylov: 270,
                ..ResolventOpts::default()
            },
        )
        .expect_err("an empty hole block");
        assert!(
            matches!(err, Error::InvalidInput(ref message) if message == "rixs_lanczos: the block 0 holds no state"),
            "{err:?}"
        );
    }
}
