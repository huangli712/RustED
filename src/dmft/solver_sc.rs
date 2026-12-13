//
// Project : RustED (风荷)
// File    : src/dmft/solver_sc.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the superconducting impurity solver: the Nambu star bath, the
//           Lehmann Nambu Green's function and the normal path
//

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space, Spin};
use crate::dense::Matrix;
use crate::diagonalization::{DiagOpts, ThermalState};
use crate::dmft::BathFitOpts;
use crate::dmft::solver::{BathMethod, ImpurityInput, ImpurityOutput, SolverMode};
use crate::dmft::solver_lanczos::LanczosSolver;
use crate::error::Error;
use crate::greens::{AnomalousOpts, LehmannOpts};
use crate::ops::{Elem, Expr};

use crate::diagonalization::diagonalize;
use crate::dmft::bath_nambu::MERGE;
use crate::dmft::bath_nambu::{
    check as check_levels, couplings, delta as delta_nambu, fit as fit_nambu,
};
use crate::dmft::solver::{check, conserved_blocks, invert, solve_impurity, spectral};
use crate::dmft::solver_lanczos::correlators;
use crate::greens::{anomalous_single, iomega, lehmann_single};

/// The bath of a superconducting impurity problem: a star bath in the
/// Nambu spinor `(c, c^dag)` of the impurity modes, whose hybridization
/// function is
/// `Delta_N(z) = sum_k R_k / (z - eps_k) + tau_x R_k^T tau_x / (z + eps_k)`.
#[derive(Clone, Debug)]
pub enum ScBath {
    /// The star bath given directly: the `(energy, residue)` of its
    /// positive levels, ascending, the residues Hermitian positive
    /// semidefinite matrices over the spinor. The values of the
    /// hybridization data of the input are not read, their number of
    /// Matsubara indices sets the points of the output.
    Given(Vec<(f64, Matrix)>),

    /// The star bath fitted to the Matsubara data by the
    /// Levenberg-Marquardt method: `BathMethod::Fitted(poles)` of the
    /// normal input gives the number of its positive levels, the
    /// positive energies of its grid the range of their start.
    Fitted,
}

/// A superconducting impurity problem: the normal one, its anomalous
/// hybridization and its Nambu bath.
#[derive(Clone)]
pub struct ScImpurityInput<'a> {
    /// The normal problem: the hybridization function the Nambu bath
    /// represents with the anomalous one, the Hamiltonian of the
    /// impurity without `- mu N` and without the bath, its static
    /// pairing included, the thermodynamics, the grid of the fitted
    /// bath and the real frequencies. The solver runs in
    /// `SolverMode::Spectrum`, or in `SolverMode::Lanczos` with the
    /// default `LanczosSolver`, and takes the Matsubara data only.
    pub normal: ImpurityInput<'a>,

    /// The anomalous hybridization `Delta_s,ab(i omega_n)`, one matrix
    /// per Matsubara index of the normal problem.
    pub anomalous: &'a [Matrix],

    /// The Nambu bath.
    pub bath: ScBath,
}

/// The solution of a superconducting impurity problem on the Matsubara
/// axis.
#[derive(Clone, Debug)]
pub struct ScImpurityOutput {
    /// The normal component: `G_ab` and `Sigma_ab` are the particle
    /// blocks of the Nambu functions, with the occupations and the
    /// retarded Green's function with its spectral function. On the
    /// superconducting path `baths` is empty, `matrix_bath` is `None`
    /// and the retarded self-energy is empty: it would need the Nambu
    /// function on the real axis.
    pub normal: ImpurityOutput,

    /// `G_N(i omega_n) = [[G, F], [-F*, -G*]]`, the Green's function of
    /// the Nambu spinor `-<T Psi Psi^dag>`, one `2n x 2n` matrix per
    /// Matsubara index.
    pub g_nambu_iw: Vec<Matrix>,

    /// `Sigma_N(i omega_n) = (i omega_n + mu tau_z - Delta_N) - G_N^{-1}`
    /// with the hybridization function of the bath actually used: the
    /// convention of `ImpurityOutput::sigma_iw`, whose particle block it
    /// carries.
    pub sigma_nambu_iw: Vec<Matrix>,

    /// The Nambu star bath actually used: the `(energy, residue)` of its
    /// positive levels, ascending.
    bath: Vec<(f64, Matrix)>,

    /// The largest deviation of the hybridization function of that bath
    /// from the data on the Matsubara axis; of the bath discretization
    /// of the normal path there; `0` for a bath given directly.
    bath_residual: f64,
}

impl ScImpurityOutput {
    /// The Nambu star bath actually used: the `(energy, residue)` of its
    /// positive levels, ascending.
    pub fn bath(&self) -> &[(f64, Matrix)] {
        &self.bath
    }

    /// The largest deviation of the hybridization function of that bath
    /// from the data on the Matsubara axis; of the bath discretization of
    /// the normal path there; `0` for a bath given directly.
    pub fn bath_residual(&self) -> f64 {
        self.bath_residual
    }
}

/// The superconducting impurity problem at the finite temperature, on
/// the full spectrum of the `SolverMode::Spectrum` of the normal input
/// or on its lowest eigenpairs by the `LanczosSolver` of its
/// `SolverMode::Lanczos`: the Nambu bath gives one bath fermion per
/// coupling vector
/// of its residues, the Hamiltonian of the impurity, of the bath and of
/// their couplings `Psi^dag t b + h.c.` is diagonalized on the whole
/// Fock space, block by block on the sectors its terms keep (the fermion
/// parity once a coupling or a pairing term changes the particle
/// number), and the Nambu Green's function comes from the Lehmann
/// representation. An impurity without any anomalous part, in the data,
/// in its Hamiltonian or in the bath given directly, takes the normal
/// path of the solver of the mode, `FullSpectrum` or `LanczosSolver`.
///
/// # Errors
/// Returns `Error::InvalidInput` for an input the solver cannot use, and
/// the errors of the bath fit, of the diagonalization and of the Lehmann
/// representation.
pub(crate) fn solve_sc_impurity(
    input: &ScImpurityInput,
    opts: &DiagOpts,
) -> Result<ScImpurityOutput, Error> {
    let normal = &input.normal;
    // the checks of the normal problem, whatever the bath method it names
    check(&ImpurityInput {
        bath: BathMethod::Grid,
        ..normal.clone()
    })?;
    let poles = check_sc(input)?;
    let orbitals = normal.modes.len();
    if normal_path(input)? {
        // the normal path: the bath of the normal input, or the one the
        // Nambu star bath stands for
        let (output, bath, residual) = match &input.bath {
            ScBath::Fitted => {
                let output = solve_impurity(normal)?;
                let residual = output
                    .baths
                    .iter()
                    .flatten()
                    .map(|bath| bath.residual)
                    .fold(0.0f64, f64::max)
                    .max(
                        output
                            .matrix_bath
                            .as_ref()
                            .map_or(0.0, |star| star.residual),
                    );
                let bath = nambu_levels(&output, orbitals);
                (output, bath, residual)
            }
            ScBath::Given(levels) => {
                let star = star_levels(levels, orbitals).expect("a bath without anomalous block");
                let output = if star.is_empty() {
                    let none: Vec<Vec<(f64, f64)>> = vec![Vec::new(); orbitals];
                    solve_impurity(&ImpurityInput {
                        bath: BathMethod::Star(&none),
                        ..normal.clone()
                    })?
                } else {
                    solve_impurity(&ImpurityInput {
                        bath: BathMethod::MatrixStar(&star),
                        ..normal.clone()
                    })?
                };
                (output, levels.clone(), 0.0)
            }
        };
        return Ok(wrap(output, bath, residual));
    }
    // the Nambu bath
    let (levels, bath_residual) = match &input.bath {
        ScBath::Given(levels) => (levels.clone(), 0.0),
        ScBath::Fitted => fit_nambu(
            normal.delta_iw,
            input.anomalous,
            normal.beta,
            poles,
            normal.grid,
            &BathFitOpts::default(),
        )?,
    };
    // the bath fermions, one per coupling vector of the residues
    let mut factors: Vec<Factor> = (0..normal.space.n_factors())
        .map(|k| *normal.space.factor(FactorId::new(k)))
        .collect();
    let mut bath = Expr::default();
    for (eps, residue) in &levels {
        for coupling in couplings(residue)? {
            let site = FactorId::new(factors.len());
            // the spin of the impurity modes the fermion couples a
            // particle to, `Spin::Up` when there are none or both
            let spins: Vec<Spin> = (0..orbitals)
                .filter(|&a| coupling[a] != Complex::ZERO)
                .map(|a| match *normal.space.factor(normal.modes[a]) {
                    Factor::Fermion { spin, .. } => spin,
                    _ => Spin::Up,
                })
                .collect();
            let spin = match spins.first() {
                Some(spin) if spins.iter().all(|found| found == spin) => *spin,
                _ => Spin::Up,
            };
            factors.push(Factor::Fermion {
                site: site.index(),
                orbital: 0,
                spin,
            });
            bath = bath + Expr::new(Complex::from(*eps), vec![Elem::Number(site)]);
            // `Psi^dag t b`: the particle components create an impurity
            // fermion, the hole components annihilate one
            let mut hybridization = Expr::default();
            for (i, &t) in coupling.iter().enumerate() {
                if t == Complex::ZERO {
                    continue;
                }
                let mode = normal.modes[i % orbitals];
                let elem = if i < orbitals {
                    Elem::Create(mode)
                } else {
                    Elem::Annihilate(mode)
                };
                hybridization = hybridization + Expr::new(t, vec![elem, Elem::Annihilate(site)]);
            }
            bath = bath + hybridization.clone() + hybridization.dagger();
        }
    }
    let space = Space::new(factors)?;
    let mut hamiltonian = normal.h_int.clone() + bath;
    for &mode in normal.modes {
        hamiltonian = hamiltonian + Expr::new(Complex::from(-normal.mu), vec![Elem::Number(mode)]);
    }
    if normal.mode == SolverMode::Lanczos {
        // the kept states enumerated the same way, the resolvents by the
        // Arnoldi factorizations of the starts
        let blocks = conserved_blocks(&space, &hamiltonian)?;
        let zs: Vec<Complex> = (0..normal.delta_iw.len())
            .map(|n| Complex::new(0.0, iomega(normal.beta, n as i64)))
            .collect();
        let (g, f, ret, occupations, _) = correlators(
            &space,
            &hamiltonian,
            &blocks,
            normal.modes,
            normal.beta,
            &zs,
            normal.omega,
            normal.eta,
            true,
            &LanczosSolver::default(),
        )?;
        return nambu_output(normal, &levels, bath_residual, &g, &f, ret, occupations);
    }
    let blocks = conserved_blocks(&space, &hamiltonian)?;
    let diagonalized = diagonalize(&hamiltonian, &space, &blocks, opts)?;
    let state = ThermalState::new(diagonalized, normal.beta)?;
    // the Nambu Green's function from its two upper blocks
    let channels: Vec<(FactorId, FactorId)> = normal
        .modes
        .iter()
        .flat_map(|a| normal.modes.iter().map(move |b| (*a, *b)))
        .collect();
    let lehmann_opts = LehmannOpts {
        channels: channels.clone(),
        ..Default::default()
    };
    let lehmann = lehmann_single(&state, lehmann_opts.clone())?;
    let anomalous = anomalous_single(&state, AnomalousOpts { channels })?;
    let count = normal.delta_iw.len();
    let ns: Vec<i64> = (0..count).map(|n| n as i64).collect();
    let mut g = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    let mut f = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    let mut ret = vec![Matrix::zeros_shape(orbitals, orbitals); normal.omega.len()];
    for a in 0..orbitals {
        for b in 0..orbitals {
            let list = lehmann.term_list(a, b, &lehmann_opts)?;
            let paired = anomalous.imfreq(a, b, &ns)?;
            for (n, (g_ab, f_ab)) in list.iomega(&ns).into_iter().zip(paired).enumerate() {
                g[n].set(a, b, g_ab);
                f[n].set(a, b, f_ab);
            }
            if !normal.omega.is_empty() {
                for (k, z) in list
                    .retarded(normal.omega, normal.eta)?
                    .into_iter()
                    .enumerate()
                {
                    ret[k].set(a, b, z);
                }
            }
        }
    }
    let occupations = normal
        .modes
        .iter()
        .map(|mode| state.n(*mode))
        .collect::<Result<Vec<f64>, Error>>()?;
    nambu_output(normal, &levels, bath_residual, &g, &f, ret, occupations)
}

/// The superconducting solution from the upper blocks of the Nambu
/// Green's function: `G_ab(i omega_n)` and `F_ab(i omega_n)`, one
/// `orbitals x orbitals` matrix per Matsubara index, the retarded
/// `G^R_ab(omega + i eta)` and the occupations of the modes. The Nambu
/// matrix is `[[G, F], [-F*, -G*]]`, its self-energy
/// `Sigma_N = i omega_n + mu tau_z - Delta_N - G_N^{-1}` is taken with
/// the bath `levels` actually used, and the normal component carries the
/// particle blocks. The full spectrum and the Lanczos solver end here.
///
/// # Errors
/// Returns `Error::InvalidInput` for a singular Nambu Green's function.
fn nambu_output(
    normal: &ImpurityInput,
    levels: &[(f64, Matrix)],
    bath_residual: f64,
    g_blocks: &[Matrix],
    f_blocks: &[Matrix],
    ret: Vec<Matrix>,
    occupations: Vec<f64>,
) -> Result<ScImpurityOutput, Error> {
    let orbitals = normal.modes.len();
    let size = 2 * orbitals;
    let count = normal.delta_iw.len();
    let mut g = vec![Matrix::zeros_shape(size, size); count];
    for n in 0..count {
        for a in 0..orbitals {
            for b in 0..orbitals {
                let g_ab = g_blocks[n].get(a, b);
                let f_ab = f_blocks[n].get(a, b);
                // `G~ = -G^*` and `F^dag = -F^*`
                g[n].set(a, b, g_ab);
                g[n].set(a, orbitals + b, f_ab);
                g[n].set(orbitals + a, b, -f_ab.conj());
                g[n].set(orbitals + a, orbitals + b, -g_ab.conj());
            }
        }
    }
    // `Sigma_N = i omega + mu tau_z - Delta_N - G_N^{-1}` with the bath
    // actually used
    let mut sigma = Vec::with_capacity(count);
    for (n, green) in g.iter().enumerate() {
        let w = iomega(normal.beta, n as i64);
        let mut g0 = delta_nambu(levels, size, Complex::new(0.0, w)).scale(Complex::from(-1.0));
        for i in 0..size {
            let mu = if i < orbitals { normal.mu } else { -normal.mu };
            g0.add_to(i, i, Complex::new(mu, w));
        }
        let inverse = invert(green)?;
        for i in 0..size {
            for j in 0..size {
                g0.set(i, j, g0.get(i, j) - inverse.get(i, j));
            }
        }
        sigma.push(g0);
    }
    // the normal component: the particle blocks
    let mut g_normal = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    let mut s_normal = vec![Matrix::zeros_shape(orbitals, orbitals); count];
    for n in 0..count {
        for i in 0..orbitals {
            for j in 0..orbitals {
                g_normal[n].set(i, j, g[n].get(i, j));
                s_normal[n].set(i, j, sigma[n].get(i, j));
            }
        }
    }
    let a_omega = spectral(&ret);
    Ok(ScImpurityOutput {
        normal: ImpurityOutput {
            g_iw: g_normal,
            sigma_iw: s_normal,
            occupations,
            baths: Vec::new(),
            matrix_bath: None,
            g_omega: ret,
            a_omega,
            sigma_omega: Vec::new(),
        },
        g_nambu_iw: g,
        sigma_nambu_iw: sigma,
        bath: levels.to_vec(),
        bath_residual,
    })
}

/// Whether `solve_sc_impurity` takes the normal path for the `input`:
/// an impurity without an anomalous part, in the data, in its
/// Hamiltonian and in the bath given directly.
///
/// # Errors
/// Returns the errors of `pairing`.
pub(super) fn normal_path(input: &ScImpurityInput) -> Result<bool, Error> {
    let normal = &input.normal;
    let orbitals = normal.modes.len();
    let paired = pairing(normal)?.raw().iter().any(|z| *z != Complex::ZERO);
    let anomalous = input
        .anomalous
        .iter()
        .any(|matrix| matrix.raw().iter().any(|z| *z != Complex::ZERO));
    Ok(!paired
        && !anomalous
        && match &input.bath {
            ScBath::Fitted => true,
            ScBath::Given(levels) => star_levels(levels, orbitals).is_some(),
        })
}

/// Whether a superconducting impurity problem is complete and
/// consistent on top of its normal problem. Returns the number of
/// positive levels of a fitted bath, `0` for one given directly.
///
/// # Errors
/// Returns `Error::InvalidInput` for a solver mode other than
/// `SolverMode::Spectrum` and `SolverMode::Lanczos`, for imaginary-time
/// data, for anomalous
/// hybridization data that do not match the normal ones, for a bath
/// that is not one and for a fitted bath without its number of levels.
fn check_sc(input: &ScImpurityInput) -> Result<usize, Error> {
    let normal = &input.normal;
    if !matches!(normal.mode, SolverMode::Spectrum | SolverMode::Lanczos) {
        return Err(Error::InvalidInput(
            "a superconducting impurity problem is solved on the spectrum or by Lanczos".to_owned(),
        ));
    }
    if !normal.delta_tau.is_empty() || !normal.taus.is_empty() {
        return Err(Error::InvalidInput(
            "a superconducting impurity problem is discretized from the Matsubara data only"
                .to_owned(),
        ));
    }
    let orbitals = normal.modes.len();
    if input.anomalous.len() != normal.delta_iw.len()
        || !input
            .anomalous
            .iter()
            .all(|matrix| matrix.nrows() == orbitals && matrix.ncols() == orbitals)
    {
        return Err(Error::InvalidInput(format!(
            "a superconducting impurity problem: one {orbitals} x {orbitals} anomalous hybridization matrix per Matsubara index"
        )));
    }
    let finite = |matrix: &Matrix| {
        matrix
            .raw()
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
    };
    if !input.anomalous.iter().all(finite) {
        return Err(Error::InvalidInput(
            "a superconducting impurity problem: the anomalous hybridization must be finite"
                .to_owned(),
        ));
    }
    match &input.bath {
        ScBath::Given(levels) => {
            check_levels(levels, orbitals)?;
            Ok(0)
        }
        ScBath::Fitted => match &normal.bath {
            BathMethod::Fitted(poles) if *poles > 0 => Ok(*poles),
            _ => Err(Error::InvalidInput(
                "ScBath::Fitted takes the number of its levels from BathMethod::Fitted of the normal input, with at least one level"
                    .to_owned(),
            )),
        },
    }
}

/// The static pairing `Delta` of the Hamiltonian of the impurity, `H`
/// holding `1/2 sum_ij Delta_ij c^dag_i c^dag_j` and its conjugate for
/// the impurity modes: a term of the Hamiltonian that changes the fermion
/// number must be such a pairing or its conjugate.
///
/// # Errors
/// Returns `Error::InvalidInput` for a term that changes the fermion
/// number otherwise.
fn pairing(normal: &ImpurityInput) -> Result<Matrix, Error> {
    let orbitals = normal.modes.len();
    let mut out = Matrix::zeros_shape(orbitals, orbitals);
    for term in &normal.h_int.terms {
        let change: isize = term
            .ops
            .iter()
            .map(|elem| match elem {
                Elem::Create(_) => 1,
                Elem::Annihilate(_) => -1,
                _ => 0,
            })
            .sum();
        if change == 0 {
            continue;
        }
        // the impurity mode of every operation, `None` for an operation
        // that is neither a creation nor an annihilation
        let modes: Vec<Option<usize>> = term
            .ops
            .iter()
            .map(|elem| match elem {
                Elem::Create(id) | Elem::Annihilate(id) => {
                    normal.modes.iter().position(|mode| mode == id)
                }
                _ => None,
            })
            .collect();
        // the pairing creates two impurity fermions, its conjugate
        // annihilates them
        let pair = modes.len() == 2 && modes.iter().all(Option::is_some) && change.abs() == 2;
        if !pair {
            return Err(Error::InvalidInput(
                "a superconducting impurity problem: a term of the Hamiltonian that changes the fermion number must be the pairing of two impurity modes"
                    .to_owned(),
            ));
        }
        if change == 2 {
            let (i, j) = (modes[0].expect("a mode"), modes[1].expect("a mode"));
            if i != j {
                out.add_to(i, j, term.coef.at(0.0));
                out.add_to(j, i, -term.coef.at(0.0));
            }
        }
    }
    Ok(out)
}

/// The transpose of the matrix.
fn transpose(a: &Matrix) -> Matrix {
    let mut out = Matrix::zeros_shape(a.nrows(), a.ncols());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            out.set(j, i, a.get(i, j));
        }
    }
    out
}

/// The star bath of the normal path in place of the Nambu star bath
/// `levels`: the particles of a residue are a level on its energy, its
/// holes one on the opposite energy; `None` when a residue couples the
/// particles and the holes.
fn star_levels(levels: &[(f64, Matrix)], orbitals: usize) -> Option<Vec<(f64, Matrix)>> {
    let mut out = Vec::new();
    for (eps, residue) in levels {
        let mut particles = Matrix::zeros_shape(orbitals, orbitals);
        let mut holes = Matrix::zeros_shape(orbitals, orbitals);
        for i in 0..orbitals {
            for j in 0..orbitals {
                if residue.get(i, orbitals + j) != Complex::ZERO
                    || residue.get(orbitals + i, j) != Complex::ZERO
                {
                    return None;
                }
                particles.set(i, j, residue.get(i, j));
                holes.set(i, j, residue.get(orbitals + i, orbitals + j));
            }
        }
        let empty = |matrix: &Matrix| matrix.raw().iter().all(|z| *z == Complex::ZERO);
        let holes = transpose(&holes);
        let add = |a: &Matrix, b: &Matrix| -> Matrix {
            let mut out = a.clone();
            for i in 0..orbitals {
                for j in 0..orbitals {
                    out.add_to(i, j, b.get(i, j));
                }
            }
            out
        };
        if *eps == 0.0 {
            // the two poles of the level are one
            let both = add(&particles, &holes);
            if !empty(&both) {
                out.push((0.0, both));
            }
        } else {
            if !empty(&particles) {
                out.push((*eps, particles));
            }
            if !empty(&holes) {
                out.push((-*eps, holes));
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    Some(out)
}

/// The Nambu star bath of the bath the impurity saw on the normal path:
/// a level of the weight `W` on the energy `eps` is the residue
/// `diag(W, 0)` on `eps` when `eps > 0`, `diag(0, W^T)` on `-eps` when
/// `eps < 0` and `diag(W, W^T) / 2` on `0` otherwise; the levels of one
/// energy are merged.
fn nambu_levels(output: &ImpurityOutput, orbitals: usize) -> Vec<(f64, Matrix)> {
    let size = 2 * orbitals;
    // the weight of the particles and of the holes of every level
    let mut parts: Vec<(f64, Matrix, Matrix)> = Vec::new();
    let mut put = |eps: f64, weight: &Matrix| {
        let embed = |offset: usize, scale: f64| -> Matrix {
            let mut out = Matrix::zeros_shape(size, size);
            for i in 0..orbitals {
                for j in 0..orbitals {
                    out.set(offset + i, offset + j, weight.get(i, j).scale(scale));
                }
            }
            out
        };
        let none = Matrix::zeros_shape(size, size);
        let (eps, particles, holes) = if eps > 0.0 {
            (eps, embed(0, 1.0), none)
        } else if eps < 0.0 {
            (-eps, none, transpose(&embed(orbitals, 1.0)))
        } else {
            (eps, embed(0, 0.5), transpose(&embed(orbitals, 0.5)))
        };
        parts.push((eps, particles, holes));
    };
    if let Some(star) = &output.matrix_bath {
        for (eps, weight) in star.energies.iter().zip(&star.weights) {
            put(*eps, weight);
        }
    } else {
        for (a, bath) in output.baths.iter().enumerate() {
            if let Some(bath) = bath {
                for (eps, w) in bath.grid.iter().zip(&bath.weights) {
                    if *w == 0.0 {
                        continue;
                    }
                    let mut weight = Matrix::zeros_shape(orbitals, orbitals);
                    weight.set(a, a, Complex::from(*w));
                    put(*eps, &weight);
                }
            }
        }
    }
    parts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, Matrix)> = Vec::new();
    for (eps, particles, holes) in parts {
        let residue = {
            let mut residue = particles;
            for i in 0..size {
                for j in 0..size {
                    residue.add_to(i, j, holes.get(i, j));
                }
            }
            residue
        };
        match out.last_mut() {
            Some((last, sum)) if eps - *last <= MERGE * (1.0 + eps.abs()) => {
                for i in 0..size {
                    for j in 0..size {
                        sum.add_to(i, j, residue.get(i, j));
                    }
                }
            }
            _ => out.push((eps, residue)),
        }
    }
    out
}

/// The solution of the normal path: the Nambu functions are those of a
/// hybridization without an anomalous part, `[[G, 0], [0, -G^*]]`.
fn wrap(output: ImpurityOutput, bath: Vec<(f64, Matrix)>, bath_residual: f64) -> ScImpurityOutput {
    /// The matrix in the Nambu spinor of the normal path.
    fn nambu(matrix: &Matrix) -> Matrix {
        let orbitals = matrix.nrows();
        let mut out = Matrix::zeros_shape(2 * orbitals, 2 * orbitals);
        for i in 0..orbitals {
            for j in 0..orbitals {
                out.set(i, j, matrix.get(i, j));
                out.set(orbitals + i, orbitals + j, -matrix.get(i, j).conj());
            }
        }
        out
    }
    ScImpurityOutput {
        g_nambu_iw: output.g_iw.iter().map(nambu).collect(),
        sigma_nambu_iw: output.sigma_iw.iter().map(nambu).collect(),
        normal: output,
        bath,
        bath_residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dense::eigh;
    use crate::dmft::solver::{FullSpectrum, ImpuritySolver};
    use crate::dmft::uniform_grid;

    /// The space of `count` spinless fermionic modes and their ids.
    fn modes(count: usize) -> (Space, Vec<FactorId>) {
        let space = Space::new(
            (0..count)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("space");
        let ids = (0..count).map(FactorId::new).collect();
        (space, ids)
    }

    /// The space of one Hubbard site, the modes `(up, down)`, and their
    /// ids.
    fn atom() -> (Space, Vec<FactorId>) {
        let space = Space::new(vec![
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Up,
            },
            Factor::Fermion {
                site: 0,
                orbital: 0,
                spin: Spin::Down,
            },
        ])
        .expect("space");
        (space, vec![FactorId::new(0), FactorId::new(1)])
    }

    /// The hybridization function vanishing identically: `count`
    /// matrices of `orbitals x orbitals`.
    fn none(orbitals: usize, count: usize) -> Vec<Matrix> {
        vec![Matrix::zeros_shape(orbitals, orbitals); count]
    }

    /// Whether two lists of matrices agree entry by entry.
    fn agree(found: &[Matrix], exact: &[Matrix], tolerance: f64) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                f.nrows() == e.nrows()
                    && f.ncols() == e.ncols()
                    && (0..f.nrows()).all(|i| {
                        (0..f.ncols()).all(|j| (f.get(i, j) - e.get(i, j)).abs() < tolerance)
                    })
            })
    }
    /// A superconducting impurity problem of the `space` and its
    /// `modes` with the hybridization data `delta` and `anomalous`, the
    /// Hamiltonian `h_int` and the Nambu `bath`: `beta = 8`, `mu = 0.3`,
    /// the Matsubara data only.
    fn problem<'a>(
        space: &'a Space,
        modes: &'a [FactorId],
        delta: &'a [Matrix],
        anomalous: &'a [Matrix],
        h_int: Expr,
        bath: ScBath,
    ) -> ScImpurityInput<'a> {
        ScImpurityInput {
            normal: ImpurityInput {
                space,
                modes,
                delta_iw: delta,
                delta_tau: &[],
                taus: &[],
                grid: &[],
                beta: 8.0,
                mu: 0.3,
                h_int,
                mode: SolverMode::Spectrum,
                ensemble: &[],
                bath: BathMethod::Grid,
                omega: &[],
                eta: 0.0,
            },
            anomalous,
            bath,
        }
    }

    /// Whether two lists of matrices are equal entry by entry.
    fn equal(found: &[Matrix], exact: &[Matrix]) -> bool {
        found.len() == exact.len()
            && found.iter().zip(exact).all(|(f, e)| {
                f.nrows() == e.nrows()
                    && f.ncols() == e.ncols()
                    && f.raw().iter().zip(e.raw()).all(|(a, b)| a == b)
            })
    }

    /// Whether two Nambu star baths are equal level by level.
    fn same_levels(found: &[(f64, Matrix)], exact: &[(f64, Matrix)]) -> bool {
        found.len() == exact.len()
            && found
                .iter()
                .zip(exact)
                .all(|((eps, residue), (exact_eps, exact_residue))| {
                    eps == exact_eps
                        && equal(
                            std::slice::from_ref(residue),
                            std::slice::from_ref(exact_residue),
                        )
                })
    }

    /// Three coupling vectors with phases, of the spinor
    /// `(c_up, c_down, c_up^dag, c_down^dag)` of one orbital.
    fn couplings_of() -> Vec<Vec<Complex>> {
        vec![
            vec![
                Complex::new(0.7, -0.2),
                Complex::new(0.1, 0.5),
                Complex::new(-0.3, 0.4),
                Complex::new(0.6, 0.9),
            ],
            vec![
                Complex::new(-0.4, 0.1),
                Complex::new(0.2, -0.6),
                Complex::new(0.5, 0.3),
                Complex::new(0.1, -0.7),
            ],
            vec![
                Complex::new(0.3, 0.8),
                Complex::new(-0.6, -0.2),
                Complex::new(0.2, 0.1),
                Complex::new(-0.8, 0.4),
            ],
        ]
    }

    /// `sum t t^dag` over the coupling vectors.
    fn outer(couplings: &[Vec<Complex>]) -> Matrix {
        let size = couplings[0].len();
        let mut out = Matrix::zeros_shape(size, size);
        for t in couplings {
            for i in 0..size {
                for j in 0..size {
                    out.add_to(i, j, t[i] * t[j].conj());
                }
            }
        }
        out
    }

    /// The `rows`, `columns` block of a matrix in the Nambu spinor, `0`
    /// the particles and `1` the holes.
    fn block(matrix: &Matrix, rows: usize, columns: usize) -> Matrix {
        let half = matrix.nrows() / 2;
        let mut out = Matrix::zeros_shape(half, half);
        for i in 0..half {
            for j in 0..half {
                out.set(i, j, matrix.get(rows * half + i, columns * half + j));
            }
        }
        out
    }

    /// The BdG matrix `[[h, Delta], [-Delta*, -h^T]]` of the one-body
    /// Hamiltonian `h` and the pairing `Delta`, `Delta*` its entrywise
    /// conjugate.
    fn bdg(h: &Matrix, pairing: &Matrix) -> Matrix {
        let size = h.nrows();
        let mut out = Matrix::zeros_shape(2 * size, 2 * size);
        for i in 0..size {
            for j in 0..size {
                out.set(i, j, h.get(i, j));
                out.set(i, size + j, pairing.get(i, j));
                out.set(size + i, j, -pairing.get(i, j).conj());
                out.set(size + i, size + j, -h.get(j, i));
            }
        }
        out
    }

    /// The inverse of the square matrix by the Gauss-Jordan elimination
    /// with partial pivoting, for the references of the tests.
    fn inverse(a: &Matrix) -> Matrix {
        let size = a.nrows();
        let mut work = a.clone();
        let mut out = Matrix::identity(size);
        for col in 0..size {
            let pivot = (col..size)
                .max_by(|&x, &y| work.get(x, col).abs().total_cmp(&work.get(y, col).abs()))
                .expect("a column");
            for k in 0..size {
                if pivot != col {
                    let (x, y) = (work.get(pivot, k), work.get(col, k));
                    work.set(pivot, k, y);
                    work.set(col, k, x);
                    let (x, y) = (out.get(pivot, k), out.get(col, k));
                    out.set(pivot, k, y);
                    out.set(col, k, x);
                }
            }
            let lead = work.get(col, col);
            assert!(lead.abs() > 1e-14, "a singular matrix");
            for k in 0..size {
                out.set(col, k, out.get(col, k) / lead);
                work.set(col, k, work.get(col, k) / lead);
            }
            for r in 0..size {
                if r != col {
                    let factor = work.get(r, col);
                    for k in 0..size {
                        out.set(r, k, out.get(r, k) - factor * out.get(col, k));
                        work.set(r, k, work.get(r, k) - factor * work.get(col, k));
                    }
                }
            }
        }
        out
    }

    fn check_bdg_matrix_of_an_impurity_without_bath(mode: SolverMode) {
        let count = 8;
        // one spinless mode: the particle and the hole are `1 / (i omega)`,
        // the self-energy vanishes
        let (space, ids) = modes(1);
        let empty: Vec<(f64, Matrix)> = Vec::new();
        let zero = none(1, count);
        let mut input = problem(
            &space,
            &ids,
            &zero,
            &zero,
            Expr::default(),
            ScBath::Given(empty),
        );
        input.normal.mode = mode;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        assert!(found.bath().is_empty());
        assert_eq!(found.bath_residual(), 0.0);
        assert_eq!(found.normal.g_iw.len(), count);
        assert!(found.normal.sigma_omega.is_empty());
        for n in 0..count {
            // `mu` is `0.3`: the particle is `1 / (i w + mu)`, the hole `1 / (i w - mu)`
            let z = Complex::new(0.3, iomega(8.0, n as i64));
            let mut expected = Matrix::zeros_shape(2, 2);
            expected.set(0, 0, Complex::ONE / z);
            expected.set(1, 1, Complex::ONE / (z - Complex::from(0.6)));
            assert!(agree(&found.g_nambu_iw[n..n + 1], &[expected], 1e-13));
            let zero = Matrix::zeros_shape(2, 2);
            assert!(agree(&found.sigma_nambu_iw[n..n + 1], &[zero], 1e-13));
        }

        // the other mode gives the same figures within `1e-10`
        input.normal.mode = if mode == SolverMode::Spectrum {
            SolverMode::Lanczos
        } else {
            SolverMode::Spectrum
        };
        let other = solve_sc_impurity(&input, &DiagOpts::default()).expect("the other mode");
        assert!(
            agree(&other.g_nambu_iw, &found.g_nambu_iw, 1e-10),
            "{mode:?}"
        );
        assert!(
            agree(&other.sigma_nambu_iw, &found.sigma_nambu_iw, 1e-10),
            "{mode:?}"
        );
        // two spinless modes: a one-body Hamiltonian with a complex
        // hopping, a static pairing and a chemical potential
        let (space, ids) = modes(2);
        let mut h = Matrix::zeros_shape(2, 2);
        h.set(0, 0, Complex::from(0.3));
        h.set(1, 1, Complex::from(-0.4));
        h.set(0, 1, Complex::new(0.2, 0.1));
        h.set(1, 0, Complex::new(0.2, -0.1));
        let mut h_int = Expr::default();
        for i in 0..2 {
            for j in 0..2 {
                h_int = h_int
                    + Expr::new(
                        h.get(i, j),
                        vec![Elem::Create(ids[i]), Elem::Annihilate(ids[j])],
                    );
            }
        }
        // `H` holds `d c_0^dag c_1^dag + d* c_1 c_0`: `Delta_01 = d`
        let d = Complex::new(0.35, 0.15);
        h_int = h_int
            + Expr::new(d, vec![Elem::Create(ids[0]), Elem::Create(ids[1])])
            + Expr::new(
                d.conj(),
                vec![Elem::Annihilate(ids[1]), Elem::Annihilate(ids[0])],
            );
        let mut pairing = Matrix::zeros_shape(2, 2);
        pairing.set(0, 1, d);
        pairing.set(1, 0, -d);
        let empty: Vec<(f64, Matrix)> = Vec::new();
        let zero = none(2, count);
        let mut input = problem(&space, &ids, &zero, &zero, h_int, ScBath::Given(empty));
        input.normal.mode = mode;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        let h_n = bdg(&h, &pairing);
        for n in 0..count {
            // `(i omega + mu tau_z - h_N) G_N = 1`
            let mut a = h_n.scale(Complex::from(-1.0));
            for i in 0..4 {
                let mu = if i < 2 { 0.3 } else { -0.3 };
                a.add_to(i, i, Complex::new(mu, iomega(8.0, n as i64)));
            }
            let product = a.matmul(&found.g_nambu_iw[n]);
            assert!(agree(&[product], &[Matrix::identity(4)], 1e-12));
        }
        // the other mode gives the same figures within `1e-10`
        input.normal.mode = if mode == SolverMode::Spectrum {
            SolverMode::Lanczos
        } else {
            SolverMode::Spectrum
        };
        let other = solve_sc_impurity(&input, &DiagOpts::default()).expect("the other mode");
        assert!(
            agree(&other.g_nambu_iw, &found.g_nambu_iw, 1e-10),
            "{mode:?}"
        );
        assert!(
            agree(&other.sigma_nambu_iw, &found.sigma_nambu_iw, 1e-10),
            "{mode:?}"
        );
    }

    #[test]
    fn an_impurity_without_bath_is_its_bdg_matrix() {
        check_bdg_matrix_of_an_impurity_without_bath(SolverMode::Spectrum);
    }

    /// The same assertions with the Lanczos solver of the mode.
    #[test]
    fn an_impurity_without_bath_is_its_bdg_matrix_by_lanczos() {
        check_bdg_matrix_of_an_impurity_without_bath(SolverMode::Lanczos);
    }

    fn check_lehmann_nambu_function_of_the_atomic_superconductor(mode: SolverMode) {
        // one orbital with a repulsion and a static pairing
        let (space, ids) = atom();
        let (u, d) = (1.7, Complex::new(0.45, -0.2));
        let h_int = Expr::new(
            Complex::from(u),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        ) + Expr::new(d, vec![Elem::Create(ids[0]), Elem::Create(ids[1])])
            + Expr::new(
                d.conj(),
                vec![Elem::Annihilate(ids[1]), Elem::Annihilate(ids[0])],
            );
        let count = 10;
        let empty: Vec<(f64, Matrix)> = Vec::new();
        let zero = none(2, count);
        let mut input = problem(&space, &ids, &zero, &zero, h_int, ScBath::Given(empty));
        input.normal.mode = mode;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        // the reference: the states `|0>`, `|up>`, `|down>` and
        // `|up down>` with the matrix elements of the modes by hand
        let mu = Complex::from(0.3);
        let mut hamiltonian = Matrix::zeros_shape(4, 4);
        hamiltonian.set(1, 1, -mu);
        hamiltonian.set(2, 2, -mu);
        hamiltonian.set(3, 3, Complex::from(u) - mu.scale(2.0));
        hamiltonian.set(0, 3, d.conj());
        hamiltonian.set(3, 0, d);
        let (energies, vectors) = eigh(&hamiltonian).expect("the eigenstates");
        // `c_up |up> = |0>`, `c_up |up down> = |down>`,
        // `c_down |down> = |0>`, `c_down |up down> = -|up>`
        let mut up = Matrix::zeros_shape(4, 4);
        up.set(0, 1, Complex::ONE);
        up.set(2, 3, Complex::ONE);
        let mut down = Matrix::zeros_shape(4, 4);
        down.set(0, 2, Complex::ONE);
        down.set(1, 3, Complex::from(-1.0));
        let rotate =
            |operator: &Matrix| -> Matrix { vectors.adjoint().matmul(operator).matmul(&vectors) };
        let annihilate = [rotate(&up), rotate(&down)];
        let create = [annihilate[0].adjoint(), annihilate[1].adjoint()];
        let weights: Vec<f64> = energies
            .iter()
            .map(|e| (-8.0 * (e - energies[0])).exp())
            .collect();
        let partition: f64 = weights.iter().sum();
        // `(w_m + w_n) <m|a|n><n|b|m> / (i w + E_m - E_n)`
        let sum = |a: &Matrix, b: &Matrix, n: i64| -> Complex {
            let z = Complex::new(0.0, iomega(8.0, n));
            let mut out = Complex::ZERO;
            for m in 0..4 {
                for k in 0..4 {
                    let kernel = (a.get(m, k) * b.get(k, m)).scale(weights[m] + weights[k]);
                    out += kernel / (z + Complex::from(energies[m] - energies[k]));
                }
            }
            out.scale(1.0 / partition)
        };
        for n in 0..count as i64 {
            let mut expected = Matrix::zeros_shape(4, 4);
            for i in 0..2 {
                for j in 0..2 {
                    expected.set(i, j, sum(&annihilate[i], &create[j], n));
                    expected.set(i, 2 + j, sum(&annihilate[i], &annihilate[j], n));
                    expected.set(2 + i, j, sum(&create[i], &create[j], n));
                    expected.set(2 + i, 2 + j, sum(&create[i], &annihilate[j], n));
                }
            }
            let found = &found.g_nambu_iw[n as usize];
            assert!(agree(std::slice::from_ref(found), &[expected], 1e-12));
        }
        // the other mode gives the same figures within `1e-10`
        input.normal.mode = if mode == SolverMode::Spectrum {
            SolverMode::Lanczos
        } else {
            SolverMode::Spectrum
        };
        let other = solve_sc_impurity(&input, &DiagOpts::default()).expect("the other mode");
        assert!(
            agree(&other.g_nambu_iw, &found.g_nambu_iw, 1e-10),
            "{mode:?}"
        );
        assert!(
            agree(&other.sigma_nambu_iw, &found.sigma_nambu_iw, 1e-10),
            "{mode:?}"
        );
    }

    #[test]
    fn an_atomic_superconductor_has_the_lehmann_nambu_function() {
        check_lehmann_nambu_function_of_the_atomic_superconductor(SolverMode::Spectrum);
    }

    /// The same assertions with the Lanczos solver of the mode.
    #[test]
    fn an_atomic_superconductor_has_the_lehmann_nambu_function_by_lanczos() {
        check_lehmann_nambu_function_of_the_atomic_superconductor(SolverMode::Lanczos);
    }

    fn check_bdg_inverse_of_a_non_interacting_impurity_with_a_bath(mode: SolverMode) {
        // one orbital, no interaction, a Nambu star bath of two levels
        // and three bath fermions with phases
        let (space, ids) = atom();
        let t = couplings_of();
        let levels = vec![
            (0.8, outer(&[t[0].clone()])),
            (1.5, outer(&[t[1].clone(), t[2].clone()])),
        ];
        let count = 9;
        let zero = none(2, count);
        let mut input = problem(
            &space,
            &ids,
            &zero,
            &zero,
            Expr::default(),
            ScBath::Given(levels.clone()),
        );
        input.normal.mode = mode;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        assert!(same_levels(found.bath(), &levels));
        assert_eq!(found.bath_residual(), 0.0);
        // the reference: the BdG matrix of the impurity and of the three
        // bath fermions, `(c_up, c_down, b_1, b_2, b_3)`
        let bath: [&Vec<Complex>; 3] = [&t[0], &t[1], &t[2]];
        let mut h = Matrix::zeros_shape(5, 5);
        let mut pairing = Matrix::zeros_shape(5, 5);
        for (k, t) in bath.iter().enumerate() {
            h.set(2 + k, 2 + k, Complex::from([0.8, 1.5, 1.5][k]));
            for a in 0..2 {
                // `t[a] c_a^dag b` and `t[2 + a] c_a b`, whose conjugate
                // creates the pair `c_a^dag b^dag` with `-t[2 + a]^*`
                h.set(a, 2 + k, t[a]);
                h.set(2 + k, a, t[a].conj());
                pairing.set(a, 2 + k, -t[2 + a].conj());
                pairing.set(2 + k, a, t[2 + a].conj());
            }
        }
        let full = bdg(&h, &pairing);
        for n in 0..count {
            let w = iomega(8.0, n as i64);
            let mut a = full.scale(Complex::from(-1.0));
            for i in 0..10 {
                let mu = match i {
                    0 | 1 => 0.3,
                    5 | 6 => -0.3,
                    _ => 0.0,
                };
                a.add_to(i, i, Complex::new(mu, w));
            }
            let inverse = inverse(&a);
            // the impurity: the modes `0`, `1` and their holes `5`, `6`
            let places = [0, 1, 5, 6];
            let mut expected = Matrix::zeros_shape(4, 4);
            for i in 0..4 {
                for j in 0..4 {
                    expected.set(i, j, inverse.get(places[i], places[j]));
                }
            }
            assert!(agree(&found.g_nambu_iw[n..n + 1], &[expected], 1e-10));
        }
        // the other mode gives the same figures within `1e-10`
        input.normal.mode = if mode == SolverMode::Spectrum {
            SolverMode::Lanczos
        } else {
            SolverMode::Spectrum
        };
        let other = solve_sc_impurity(&input, &DiagOpts::default()).expect("the other mode");
        assert!(
            agree(&other.g_nambu_iw, &found.g_nambu_iw, 1e-10),
            "{mode:?}"
        );
        assert!(
            agree(&other.sigma_nambu_iw, &found.sigma_nambu_iw, 1e-10),
            "{mode:?}"
        );
    }

    #[test]
    fn a_non_interacting_impurity_with_a_bath_is_the_bdg_inverse() {
        check_bdg_inverse_of_a_non_interacting_impurity_with_a_bath(SolverMode::Spectrum);
    }

    /// The same assertions with the Lanczos solver of the mode.
    #[test]
    fn a_non_interacting_impurity_with_a_bath_is_the_bdg_inverse_by_lanczos() {
        check_bdg_inverse_of_a_non_interacting_impurity_with_a_bath(SolverMode::Lanczos);
    }

    #[test]
    fn the_normal_path_is_the_normal_solver() {
        let (space, ids) = modes(2);
        let count = 16;
        // a star bath of two levels and the Nambu star bath standing for it
        let v: Vec<Complex> = [Complex::new(0.6, 0.1), Complex::new(-0.2, 0.4)].to_vec();
        let w: Vec<Complex> = [Complex::new(0.3, -0.5), Complex::new(0.5, 0.2)].to_vec();
        let star = vec![
            (-2.0, outer(&[v.clone(), w.clone()])),
            (1.0, outer(std::slice::from_ref(&v))),
        ];
        let particles = outer(std::slice::from_ref(&v));
        let holes = outer(&[v.clone(), w.clone()]);
        let mut nambu = vec![
            (1.0, Matrix::zeros_shape(4, 4)),
            (2.0, Matrix::zeros_shape(4, 4)),
        ];
        for i in 0..2 {
            for j in 0..2 {
                nambu[0].1.set(i, j, particles.get(i, j));
                nambu[1].1.set(2 + i, 2 + j, holes.get(j, i));
            }
        }
        let h_int = Expr::new(
            Complex::from(1.3),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        );
        let zero = none(2, count);
        let omega = uniform_grid(-2.0, 2.0, 21).expect("the grid");
        let mut input = problem(
            &space,
            &ids,
            &zero,
            &zero,
            h_int.clone(),
            ScBath::Given(nambu.clone()),
        );
        input.normal.omega = &omega;
        input.normal.eta = 0.1;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        // the normal solver on the star the Nambu bath stands for
        let reference = FullSpectrum
            .solve(&ImpurityInput {
                bath: BathMethod::MatrixStar(&star),
                ..input.normal.clone()
            })
            .expect("the normal solution");
        assert!(equal(&found.normal.g_iw, &reference.g_iw));
        assert!(equal(&found.normal.sigma_iw, &reference.sigma_iw));
        assert!(equal(&found.normal.g_omega, &reference.g_omega));
        assert!(equal(&found.normal.a_omega, &reference.a_omega));
        assert!(equal(&found.normal.sigma_omega, &reference.sigma_omega));
        assert_eq!(found.normal.occupations, reference.occupations);
        let found_star = found.normal.matrix_bath.as_ref().expect("a star");
        let reference_star = reference.matrix_bath.as_ref().expect("a star");
        assert_eq!(found_star.energies, reference_star.energies);
        assert!(equal(&found_star.weights, &reference_star.weights));
        assert!(same_levels(found.bath(), &nambu));
        assert_eq!(found.bath_residual(), 0.0);
        // the Nambu functions of a hybridization without an anomalous part
        for n in 0..count {
            let g = &reference.g_iw[n];
            let mut expected = Matrix::zeros_shape(4, 4);
            for i in 0..2 {
                for j in 0..2 {
                    expected.set(i, j, g.get(i, j));
                    expected.set(2 + i, 2 + j, -g.get(i, j).conj());
                }
            }
            assert!(equal(&found.g_nambu_iw[n..n + 1], &[expected]));
        }

        // a fitted bath of the normal input: the normal solver again
        let grid = uniform_grid(-2.0, 2.0, 21).expect("the grid");
        let delta: Vec<Matrix> = (0..count)
            .map(|n| {
                let z = Complex::new(0.0, iomega(8.0, n as i64));
                let mut d = Matrix::zeros_shape(2, 2);
                d.set(
                    0,
                    0,
                    Complex::ONE / (z - Complex::from(0.4))
                        + Complex::from(0.5) / (z + Complex::from(1.1)),
                );
                d.set(1, 1, Complex::from(0.7) / (z - Complex::from(-0.6)));
                d
            })
            .collect();
        let mut input = problem(&space, &ids, &delta, &zero, h_int, ScBath::Fitted);
        input.normal.bath = BathMethod::Fitted(3);
        input.normal.grid = &grid;
        input.normal.omega = &omega;
        input.normal.eta = 0.1;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        let reference = FullSpectrum
            .solve(&input.normal)
            .expect("the normal solution");
        assert!(equal(&found.normal.g_iw, &reference.g_iw));
        assert!(equal(&found.normal.sigma_iw, &reference.sigma_iw));
        assert!(equal(&found.normal.g_omega, &reference.g_omega));
        assert!(equal(&found.normal.a_omega, &reference.a_omega));
        assert_eq!(found.normal.occupations, reference.occupations);
        // the Nambu bath reported is the one the impurity saw
        let residual = reference
            .baths
            .iter()
            .flatten()
            .map(|bath| bath.residual)
            .fold(0.0f64, f64::max);
        assert_eq!(found.bath_residual(), residual);
        for n in 0..count {
            let z = Complex::new(0.0, iomega(8.0, n as i64));
            let reported = delta_nambu(found.bath(), 4, z);
            for a in 0..2 {
                let d = reference.baths[a]
                    .as_ref()
                    .expect("a chain")
                    .delta(z)
                    .expect("the hybridization");
                assert!((reported.get(a, a) - d).abs() < 1e-12);
                assert!((reported.get(2 + a, 2 + a) + d.conj()).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn a_fitted_nambu_bath_is_the_data() {
        // the data of a Nambu star bath given directly: the fitted bath
        // gives the same Green's function
        let (space, ids) = atom();
        let t = couplings_of();
        let exact = vec![
            (0.8, outer(&[t[0].clone()])),
            (1.5, outer(&[t[1].clone(), t[2].clone()])),
        ];
        let count = 32;
        let full: Vec<Matrix> = (0..count as i64)
            .map(|n| delta_nambu(&exact, 4, Complex::new(0.0, iomega(8.0, n))))
            .collect();
        let delta: Vec<Matrix> = full.iter().map(|m| block(m, 0, 0)).collect();
        let anomalous: Vec<Matrix> = full.iter().map(|m| block(m, 0, 1)).collect();
        let h_int = Expr::new(
            Complex::from(1.3),
            vec![Elem::Number(ids[0]), Elem::Number(ids[1])],
        );
        let grid = vec![-3.0, 3.0];
        let mut input = problem(&space, &ids, &delta, &anomalous, h_int, ScBath::Fitted);
        input.normal.bath = BathMethod::Fitted(2);
        input.normal.grid = &grid;
        let found = solve_sc_impurity(&input, &DiagOpts::default()).expect("the solution");
        let reference = solve_sc_impurity(
            &ScImpurityInput {
                bath: ScBath::Given(exact.clone()),
                ..input.clone()
            },
            &DiagOpts::default(),
        )
        .expect("the solution");
        // the fit ends below its relative tolerance `1e-10` on the data
        assert!(
            found.bath_residual() < 1e-8,
            "the residual {}",
            found.bath_residual()
        );
        assert_eq!(found.bath().len(), 2);
        assert!(agree(&found.g_nambu_iw, &reference.g_nambu_iw, 1e-7));
        assert!(agree(
            &found.sigma_nambu_iw,
            &reference.sigma_nambu_iw,
            1e-6
        ));
    }

    #[test]
    fn a_superconducting_problem_refuses_what_it_cannot_use() {
        let (space, ids) = modes(2);
        let count = 6;
        let zero = none(2, count);
        let short = none(1, count);
        let mut data = none(2, count);
        data[0].set(0, 1, Complex::new(f64::NAN, 0.0));
        let imtime = none(2, 1);
        let grid = vec![-3.0, -1.0];
        let mut paired = none(2, count);
        paired[0].set(0, 1, Complex::from(0.1));
        let empty: Vec<(f64, Matrix)> = Vec::new();
        let refused = |input: &ScImpurityInput| {
            assert!(solve_sc_impurity(input, &DiagOpts::default()).is_err());
        };
        // the zero-temperature mode, imaginary-time data
        let mut input = problem(
            &space,
            &ids,
            &zero,
            &zero,
            Expr::default(),
            ScBath::Given(empty.clone()),
        );
        input.normal.mode = SolverMode::GroundState;
        refused(&input);
        input.normal.mode = SolverMode::Spectrum;
        input.normal.delta_tau = &imtime;
        refused(&input);
        // anomalous data that do not match the normal ones, or are not finite
        refused(&problem(
            &space,
            &ids,
            &zero,
            &short,
            Expr::default(),
            ScBath::Given(empty.clone()),
        ));
        refused(&problem(
            &space,
            &ids,
            &zero,
            &data,
            Expr::default(),
            ScBath::Given(empty.clone()),
        ));
        // a fitted bath without the number of its levels, without a
        // positive energy on its grid
        let mut input = problem(
            &space,
            &ids,
            &zero,
            &paired,
            Expr::default(),
            ScBath::Fitted,
        );
        input.normal.bath = BathMethod::Fitted(0);
        refused(&input);
        input.normal.bath = BathMethod::Grid;
        refused(&input);
        // a Nambu star bath has positive levels only
        input.normal.bath = BathMethod::Fitted(2);
        input.normal.grid = &grid;
        refused(&input);
        // a bath that is not one
        refused(&problem(
            &space,
            &ids,
            &zero,
            &zero,
            Expr::default(),
            ScBath::Given(vec![(1.0, Matrix::identity(3))]),
        ));
        // a Hamiltonian that changes the fermion number otherwise than
        // by a pairing of the impurity modes
        let lone = Expr::new(Complex::ONE, vec![Elem::Create(ids[0])]);
        refused(&problem(
            &space,
            &ids,
            &zero,
            &zero,
            lone,
            ScBath::Given(empty),
        ));
    }
}
