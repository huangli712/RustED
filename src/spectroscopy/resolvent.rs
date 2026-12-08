//
// Project : RustED (风荷)
// File    : src/spectroscopy/resolvent.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of the core-hole Hamiltonian by the Lanczos
//           tridiagonalization, and the spectra built through it
//

use std::f64::consts::PI;

use crate::basis::{BlockBasis, Sector, Space};
use crate::complex::Complex;
use crate::correlation::Broadening;
use crate::error::Error;
use crate::linalg::{Csr, Krylov, Matrix, Product};
use crate::ops::Expr;
use crate::spectroscopy::rixs::{RixsOpts, Spectrum2D};
use crate::spectroscopy::xas::{Spectrum, XasOpts};
use crate::spectrum::{Diagonalized, ThermalState};

use crate::correlation::line;
use crate::linalg::tridiagonalize;
use crate::spectroscopy::rixs::check;
use crate::spectroscopy::xas::{check_common, check_grid};

/// The number of Krylov vectors the resolvent starts with.
const START: usize = 8;

/// The solutions of `(z - H) x = b` for every `z` of `zs`, `H` given by
/// its product `matvec(x) = H x`: the Lanczos tridiagonalization of the
/// Krylov space of `b`, from `START` vectors doubled up to `max` (the
/// dimension of the space at most), shared by every `z`. Every `z` lies
/// in the upper half plane: `|(z - H)^-1| = 1 / min_j |z - E_j| <= 1 /
/// Im z`, so the true residual bounds the error,
/// `|x - x_m| <= |b - (z - H) x_m| / Im z`, computed with one more
/// product per `z` at every size of the basis. A `z` is accepted once
/// the bound is at most `tolerance` times the norm of its solution; the
/// closeness of two successive approximations is no criterion. A zero
/// `b` has the zero solution.
///
/// # Errors
/// Returns `Error::InvalidInput` for an empty space, `max = 0`, a
/// `tolerance` that is not finite and positive and a `z` that is not
/// finite or not in the upper half plane; `Error::NotConverged`, with
/// the largest relative bound left, when a `z` is still uncertified on a
/// basis that cannot grow: `max` vectors, the whole space, or the
/// invariant subspace of `b`; the errors of the product and of the
/// eigendecompositions pass on.
pub(crate) fn solve(
    matvec: &Product,
    b: &[Complex],
    zs: &[Complex],
    tolerance: f64,
    max: usize,
) -> Result<Vec<Vec<Complex>>, Error> {
    let dim = b.len();
    if dim == 0 || max == 0 {
        return Err(Error::InvalidInput(
            "resolvent: an empty space or no Krylov vector".to_owned(),
        ));
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "resolvent: the tolerance must be finite and positive, got {tolerance}"
        )));
    }
    for z in zs {
        if !z.is_finite() || z.im <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "resolvent: the shift {z} is not finite in the upper half plane"
            )));
        }
    }
    // a zero right-hand side has the zero solution
    if norm(b) == 0.0 {
        return Ok(zs.iter().map(|_| vec![Complex::ZERO; dim]).collect());
    }
    let cap = max.min(dim);
    let mut done: Vec<Option<Vec<Complex>>> = zs.iter().map(|_| None).collect();
    let mut m = START.min(cap);
    loop {
        let krylov: Krylov = tridiagonalize(dim, matvec, b, m)?;
        let pending: Vec<usize> = (0..zs.len()).filter(|k| done[*k].is_none()).collect();
        let shifts: Vec<Complex> = pending.iter().map(|&k| zs[k]).collect();
        let candidates = krylov.resolvents(&shifts)?;
        let mut worst: f64 = 0.0;
        for (k, x) in pending.iter().zip(candidates) {
            let product = matvec(&x)?;
            // `b - (z - H) x`, its norm over `Im z` bounds the error
            let residual: Vec<Complex> = b
                .iter()
                .zip(&x)
                .zip(&product)
                .map(|((&b, &x), &hx)| b + hx - zs[*k] * x)
                .collect();
            let bound = norm(&residual) / zs[*k].im;
            if bound <= tolerance * norm(&x) {
                done[*k] = Some(x);
            } else {
                worst = worst.max(bound / norm(&x).max(f64::MIN_POSITIVE));
            }
        }
        if done.iter().all(Option::is_some) {
            return Ok(done
                .into_iter()
                .map(|s| s.expect("a certified solution"))
                .collect());
        }
        // the basis cannot grow: what is left is not certified
        if krylov.invariant() || m == cap {
            return Err(Error::NotConverged {
                iterations: m,
                residual: worst,
            });
        }
        m = cap.min(m.saturating_mul(2));
    }
}

/// What certifies a solution of the resolvent.
struct Certificate {
    /// The relative error accepted.
    tolerance: f64,

    /// The largest number of Krylov vectors.
    krylov: usize,
}

/// A one-core-hole block on the Lanczos path: a Fock block, its product
/// sparse.
struct Hole {
    /// The positions of the states of the block in the union of the hole
    /// blocks.
    places: Vec<usize>,

    /// The product by the core-hole Hamiltonian.
    product: Csr,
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

/// The Lanczos path of the spectra: the one-core-hole blocks are Fock
/// blocks given by the caller, their union is the space of the
/// resolvent.
struct Path<'a> {
    /// The space.
    space: &'a Space,

    /// The spectrum of the initial states: its blocks are the final
    /// states.
    first: &'a Diagonalized,

    /// The hole blocks.
    holes: Vec<Hole>,

    /// The union of the hole blocks.
    union: Sector,

    /// The energy added to the excitation energies.
    edge: f64,

    /// The half width of the lifetime of the core hole, `Im z`.
    gamma: f64,

    /// What certifies a solution of the resolvent.
    certificate: Certificate,
}

impl<'a> Path<'a> {
    /// The path of the one-core-hole `blocks`: Fock blocks sharing no
    /// state, the Hamiltonian closing on each of them and Hermitian.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a spectrum of another space, a
    /// projected block, blocks sharing a state, a `gamma` that is not
    /// finite and positive and a certificate without a positive
    /// tolerance or without any Krylov vector, and the errors of
    /// `Expr::transitions` for a Hamiltonian that leaves a block or is
    /// not Hermitian.
    fn new(
        initial: &'a ThermalState,
        h_hole: &Expr,
        space: &'a Space,
        blocks: &[BlockBasis],
        edge: f64,
        gamma: f64,
        certificate: Certificate,
    ) -> Result<Path<'a>, Error> {
        let first = initial.diagonalized();
        if first.space != *space {
            return Err(Error::InvalidInput(
                "the initial states and the core-hole Hamiltonian do not come from the same space"
                    .to_owned(),
            ));
        }
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "the half width of the lifetime of the core hole must be finite and positive, got {gamma}"
            )));
        }
        if !certificate.tolerance.is_finite() || certificate.tolerance <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "the tolerance must be finite and positive, got {}",
                certificate.tolerance
            )));
        }
        if certificate.krylov == 0 {
            return Err(Error::InvalidInput(
                "at least one Krylov vector is needed".to_owned(),
            ));
        }
        let mut sectors: Vec<&Sector> = Vec::with_capacity(blocks.len());
        for block in blocks {
            match block {
                BlockBasis::Fock(sector) if !sector.is_empty() => sectors.push(sector),
                BlockBasis::Fock(_) => {}
                BlockBasis::Projected(_) => {
                    return Err(Error::InvalidInput(
                        "the one-core-hole blocks must be Fock blocks on the Lanczos path"
                            .to_owned(),
                    ));
                }
            }
        }
        let union = Sector::from_sorted(
            sectors
                .iter()
                .flat_map(|sector| sector.states().iter().copied())
                .collect(),
        );
        let count: usize = sectors.iter().map(|sector| sector.len()).sum();
        if union.len() != count {
            return Err(Error::InvalidInput(
                "the one-core-hole blocks share a state".to_owned(),
            ));
        }
        let mut holes = Vec::with_capacity(sectors.len());
        for sector in sectors {
            let n = sector.len();
            let product = h_hole
                .transitions(space, sector, sector, 0.0)?
                .to_csr(n, n)?;
            product.check_hermitian()?;
            holes.push(Hole {
                places: positions(sector, &union)?,
                product,
            });
        }
        Ok(Path {
            space,
            first,
            holes,
            union,
            edge,
            gamma,
            certificate,
        })
    }

    /// The shifts `omega - edge + energy + i gamma` of the incident
    /// energies `omega` for an initial state of the energy `energy`.
    fn shifts(&self, omega: &[f64], energy: f64) -> Vec<Complex> {
        omega
            .iter()
            .map(|&w| Complex::new(w - self.edge + energy, self.gamma))
            .collect()
    }

    /// The absorption operator from the `basis` of the initial states
    /// into the hole blocks, sparse.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions` for an operator that
    /// maps a state of the block outside the hole blocks.
    fn absorption(&self, d: &Expr, basis: &BlockBasis) -> Result<Csr, Error> {
        let sector = basis.sector();
        let n = sector.len();
        d.transitions(self.space, sector, &self.union, 0.0)?
            .to_csr(self.union.len(), n)
    }

    /// `(z_i - H_h)^-1 D|m>` over the union of the hole blocks for every
    /// shift `z_i` of `shifts`, and `D|m>`: the eigenstate `m` of the
    /// block of the `basis` with the eigenvectors `vectors`, carried by
    /// the absorption `d`.
    ///
    /// # Errors
    /// Returns the errors of `Projection::materialize`, `Csr::matvec`
    /// and `solve`.
    fn propagated(
        &self,
        d: &Csr,
        basis: &BlockBasis,
        vectors: &Matrix,
        m: usize,
        shifts: &[Complex],
    ) -> Result<(Vec<Complex>, Vec<Vec<Complex>>), Error> {
        // the transform of a projected block, materialized once
        let transform = match basis {
            BlockBasis::Fock(_) => None,
            BlockBasis::Projected(projection) => Some(projection.materialize()?),
        };
        // the eigenstate over the states of the sector, the transform
        // applied
        let state: Vec<Complex> = (0..basis.sector().len())
            .map(|a| match transform {
                None => vectors.get(a, m),
                Some(transform) => (0..transform.ncols())
                    .map(|r| transform.get(a, r) * vectors.get(r, m))
                    .sum(),
            })
            .collect();
        let lifted = d.matvec(&state)?;
        let mut out = vec![vec![Complex::ZERO; self.union.len()]; shifts.len()];
        for hole in &self.holes {
            let b: Vec<Complex> = hole.places.iter().map(|&u| lifted[u]).collect();
            if b.iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            let product = |x: &[Complex]| hole.product.matvec(x);
            let solved = solve(
                &product,
                &b,
                shifts,
                self.certificate.tolerance,
                self.certificate.krylov,
            )?;
            for (x, s) in out.iter_mut().zip(solved) {
                for (&u, z) in hole.places.iter().zip(s) {
                    x[u] = z;
                }
            }
        }
        Ok((lifted, out))
    }
}

/// The positions of the states of the `sector` in the `union`.
fn positions(sector: &Sector, union: &Sector) -> Result<Vec<usize>, Error> {
    sector
        .states()
        .iter()
        .map(|s| union.position(*s))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| Error::InvalidInput("a block holds a state outside the union".to_owned()))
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
                .blocks
                .iter()
                .flat_map(|block| block.basis.sector().states().iter().copied())
                .collect(),
        );
        let count: usize = first
            .blocks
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
        let mut finals = Vec::with_capacity(first.blocks.len());
        // the transforms of the final blocks, materialized once
        let transforms: Vec<Option<&Matrix>> = first
            .blocks
            .iter()
            .map(|block| match &block.basis {
                BlockBasis::Fock(_) => Ok(None),
                BlockBasis::Projected(projection) => Ok(Some(projection.materialize()?)),
            })
            .collect::<Result<_, Error>>()?;
        for (block, transform) in first.blocks.iter().zip(&transforms) {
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

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d`, the one-core-hole Hamiltonian `h_hole`
/// resolved by the Lanczos tridiagonalization instead of the
/// diagonalization: the resolvent of every initial state `m` is taken at
/// the complex energies `omega - edge + E_m + i gamma`, the Lorentzian
/// of the broadening being the line of the core hole,
/// `I(omega) = sum_m p_m -(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>`.
/// The hole blocks are Fock blocks, the blocks of the `initial` spectrum
/// may be projected. The populations, the `cutoff` and the `edge` are
/// those of `xas`; `tolerance` and `krylov` certify the solutions of the
/// resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options and for a broadening that is not Lorentzian, the errors of
/// the Lanczos path about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `opts.krylov`
/// vectors, and the errors of `Expr::transitions`.
pub fn xas_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d: &Expr,
    opts: &XasOpts,
) -> Result<Spectrum, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    let Broadening::Lorentzian(gamma) = opts.broadening else {
        return Err(Error::InvalidInput(
            "xas_lanczos: the Lanczos version broadens Lorentzian, the resolvent is taken at the complex energy"
                .to_owned(),
        ));
    };
    let path = Path::new(
        initial,
        h_hole,
        space,
        hole_blocks,
        opts.edge,
        gamma,
        Certificate {
            tolerance: opts.tolerance,
            krylov: opts.krylov,
        },
    )?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![0.0; opts.omega.len()];
    for (p, block) in first.blocks.iter().enumerate() {
        let absorption = path.absorption(d, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let shifts = path.shifts(&opts.omega, block.evals[m]);
            let (lifted, solutions) =
                path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
            for (i, x) in solutions.iter().enumerate() {
                intensity[i] -= population * inner(&lifted, x).im / PI;
            }
        }
    }
    Ok(Spectrum {
        omega: opts.omega.clone(),
        intensity,
    })
}

/// The RIXS spectrum of the `initial` thermal state, the one-core-hole
/// Hamiltonian `h_hole` resolved by the Lanczos tridiagonalization
/// instead of the diagonalization: for every initial state `m` and
/// incident energy the vector `(z_m - H_h)^-1 D_in|m>` is solved and
/// carried back by the emission `d_out` into the final eigenstates; the
/// amplitudes, the energy losses and the line of the final states are
/// those of `rixs`. The hole blocks are Fock blocks, the blocks of the
/// `initial` spectrum may be projected. The options are those of `rixs`;
/// `tolerance` and `krylov` certify the solutions of the resolvent.
///
/// # Errors
/// Returns the errors of `rixs` about the options, the errors of the
/// Lanczos path about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `opts.krylov`
/// vectors, and the errors of `Expr::transitions`.
pub fn rixs_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d_in: &Expr,
    d_out: &Expr,
    opts: &RixsOpts,
) -> Result<Spectrum2D, Error> {
    check(opts)?;
    let path = Path::new(
        initial,
        h_hole,
        space,
        hole_blocks,
        opts.edge,
        opts.gamma_h,
        Certificate {
            tolerance: opts.tolerance,
            krylov: opts.krylov,
        },
    )?;
    let emission = Emission::new(&path, d_out)?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![vec![0.0; opts.loss.len()]; opts.omega_in.len()];
    for (p, block) in first.blocks.iter().enumerate() {
        let absorption = path.absorption(d_in, &block.basis)?;
        for (m, &weight) in initial.weights(p).iter().enumerate() {
            let population = weight / z;
            if population < opts.cutoff {
                continue;
            }
            let energy = block.evals[m];
            let shifts = path.shifts(&opts.omega_in, energy);
            let (_, solutions) =
                path.propagated(&absorption, &block.basis, &block.evecs, m, &shifts)?;
            for (i, x) in solutions.iter().enumerate() {
                let back = emission.back(x)?;
                for (r, final_block) in first.blocks.iter().enumerate() {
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
                        for (j, &ell) in opts.loss.iter().enumerate() {
                            intensity[i][j] += strength * line(opts.broadening, ell - loss);
                        }
                    }
                }
            }
        }
    }
    Ok(Spectrum2D {
        omega_in: opts.omega_in.clone(),
        loss: opts.loss.clone(),
        intensity,
    })
}

/// The norm of `v`.
fn norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.abs_sqr()).sum::<f64>().sqrt()
}

/// `a^dag b`.
fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| x.conj() * y)
        .fold(Complex::ZERO, |sum, term| sum + term)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Factor, FactorId, Projection, Spin};
    use crate::linalg::eigh;
    use crate::ops::{Elem, Term};
    use crate::spectroscopy::{
        Geometry, Light, Transition, TransitionKind, outgoing_operators, rixs,
        spectroscopy_sectors, transition_operators, xas,
    };
    use crate::spectrum::{DiagOpts, diagonalize};
    use crate::testing::Rng;

    use crate::models::{CoulombTensor, CrystalField, Shell, Shells};

    use crate::models::{coulomb_expr, crystal_field, spin_orbit};
    use crate::testing::hermitian;

    /// The product by the matrix `a`.
    fn product(a: &Matrix) -> impl Fn(&[Complex]) -> Result<Vec<Complex>, Error> + '_ {
        move |x| {
            let mut y = vec![Complex::ZERO; a.nrows()];
            for (i, y_i) in y.iter_mut().enumerate() {
                for (j, &x_j) in x.iter().enumerate() {
                    *y_i += a.get(i, j) * x_j;
                }
            }
            Ok(y)
        }
    }

    /// `(z - A)^-1 b` by the dense spectral decomposition.
    fn dense(a: &Matrix, b: &[Complex], z: Complex) -> Vec<Complex> {
        let (values, vectors) = eigh(a).expect("eigh");
        let n = a.nrows();
        (0..n)
            .map(|r| {
                (0..n)
                    .map(|i| {
                        let overlap: Complex =
                            (0..n).map(|c| vectors.get(c, i).conj() * b[c]).sum();
                        vectors.get(r, i) * overlap / (z - Complex::from(values[i]))
                    })
                    .sum()
            })
            .collect()
    }

    /// `b - (z - A) x`.
    fn residual(a: &Matrix, b: &[Complex], z: Complex, x: &[Complex]) -> Vec<Complex> {
        (0..a.nrows())
            .map(|r| {
                let row: Complex = (0..a.ncols()).map(|c| a.get(r, c) * x[c]).sum();
                b[r] + row - z * x[r]
            })
            .collect()
    }

    /// The largest distance of the values `found` to `expected`, relative
    /// to the largest expected value.
    fn gap(found: &[Complex], expected: &[Complex]) -> f64 {
        let scale = expected
            .iter()
            .map(|z| z.abs())
            .fold(0.0, f64::max)
            .max(1e-300);
        found
            .iter()
            .zip(expected)
            .map(|(x, y)| (*x - *y).abs())
            .fold(0.0, f64::max)
            / scale
    }

    /// A random vector.
    fn random(n: usize, rng: &mut Rng) -> Vec<Complex> {
        (0..n)
            .map(|_| Complex::new(rng.next() - 0.5, rng.next() - 0.5))
            .collect()
    }

    /// A space of `n` fermionic modes on one site.
    fn fermions(n: usize) -> Space {
        let factors = (0..n)
            .map(|a| Factor::Fermion {
                site: 0,
                orbital: a,
                spin: Spin::Up,
            })
            .collect();
        Space::new(factors).expect("Space::new")
    }

    /// `coef` times the number operator of the mode `a`.
    fn number(coef: f64, a: usize) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::from(coef),
            vec![Elem::Number(FactorId::new(a))],
        )])
    }

    /// `c_a^dag c_b`.
    fn excitation(a: usize, b: usize) -> Expr {
        Expr::from_terms(vec![Term::new(
            Complex::ONE,
            vec![
                Elem::Create(FactorId::new(a)),
                Elem::Annihilate(FactorId::new(b)),
            ],
        )])
    }

    /// The orbital matrix `h` over the spin orbitals `2 a + s`.
    fn with_spin(h: &Matrix) -> Matrix {
        let n = h.nrows();
        let mut full = Matrix::zeros(2 * n);
        for a in 0..n {
            for b in 0..n {
                full.set(2 * a, 2 * b, h.get(a, b));
                full.set(2 * a + 1, 2 * b + 1, h.get(a, b));
            }
        }
        full
    }

    /// The ion with one electron in a `d` shell over a full `p` core
    /// shell: the Coulomb repulsion, the spin-orbit coupling and a cubic
    /// field of the valence shell, the core level at `-5`, the dipole
    /// transition from the core shell to the valence one. The space holds
    /// the ten valence spin orbitals, then the six core ones.
    fn ion() -> (Space, Expr, Transition) {
        let space = fermions(16);
        let ids: Vec<FactorId> = (0..16).map(FactorId::new).collect();
        let (valence, core) = (ids[..10].to_vec(), ids[10..].to_vec());
        let shells = Shells {
            shells: vec![Shell {
                l: 2,
                f: vec![6.0, 5.0, 3.5],
            }],
            inter: vec![],
        };
        let coulomb = coulomb_expr(
            &space,
            &CoulombTensor::from_shells(&shells).expect("tensor"),
            &valence,
        )
        .expect("coulomb");
        let field = with_spin(&crystal_field(CrystalField::Cubic { ten_dq: 1.5 }).expect("field"));
        let mut h = coulomb
            + Expr::from_one_body(&space, &valence, &spin_orbit(2, 0.25)).expect("spin orbit")
            + Expr::from_one_body(&space, &valence, &field).expect("field");
        for &c in &core {
            h = h + number(-5.0, c.index());
        }
        let transition = Transition {
            core,
            valence,
            kind: TransitionKind::Dipole { radial: 1.0 },
        };
        (space, h, transition)
    }

    /// A uniform grid from `start` by the `step`.
    fn grid(start: f64, step: f64, count: usize) -> Vec<f64> {
        (0..count).map(|k| start + step * k as f64).collect()
    }

    /// The Fock blocks of the `sectors`.
    fn blocks(sectors: &[Sector]) -> Vec<BlockBasis> {
        sectors.iter().cloned().map(BlockBasis::Fock).collect()
    }

    /// Whether `found` is `expected` within `tolerance` times the largest
    /// expected value.
    fn agree(found: &[f64], expected: &[f64], tolerance: f64) -> bool {
        let peak = expected.iter().fold(0.0_f64, |p, &x| p.max(x)).max(1e-300);
        found.len() == expected.len()
            && found
                .iter()
                .zip(expected)
                .all(|(x, y)| (x - y).abs() <= tolerance * peak)
    }

    /// With `max` the dimension of the space every shift is solved: the
    /// solutions are those of the dense spectral decomposition.
    #[test]
    fn a_complete_basis_solves_every_shift() {
        let mut rng = Rng(2026_1206);
        let zs = [
            Complex::new(1.3, 0.4),
            Complex::new(-0.7, 0.05),
            Complex::new(2.2, 2.0),
        ];
        for (n, real) in [(12, true), (20, false)] {
            let a = hermitian(n, real, &mut rng);
            let b = random(n, &mut rng);
            let matvec = product(&a);
            let solved = solve(&matvec, &b, &zs, 1e-12, n).expect("solve");
            assert_eq!(solved.len(), zs.len());
            for (x, &z) in solved.iter().zip(&zs) {
                assert!(gap(x, &dense(&a, &b, z)) < 1e-12, "n = {n}, z = {z}");
            }
        }
    }

    /// The certificate holds: the error of a solution is at most its
    /// residual over `Im z`, which is at most the tolerance times the
    /// norm of the solution.
    #[test]
    fn the_certificate_bounds_the_error() {
        let mut rng = Rng(77);
        let n = 24;
        let a = hermitian(n, false, &mut rng);
        let b = random(n, &mut rng);
        let gamma = 0.3;
        let zs: Vec<Complex> = [-2.0, -0.5, 0.0, 1.1, 3.0]
            .iter()
            .map(|&re| Complex::new(re, gamma))
            .collect();
        let matvec = product(&a);
        let solved = solve(&matvec, &b, &zs, 1e-6, n).expect("solve");
        for (x, &z) in solved.iter().zip(&zs) {
            let expected = dense(&a, &b, z);
            let error = gap(x, &expected) * norm(&expected);
            // the residual of the solution, taken again by its definition
            let bound = norm(&residual(&a, &b, z, x)) / gamma;
            assert!(
                error <= bound + 1e-12 * norm(&expected),
                "z = {z}: {error} vs {bound}"
            );
            assert!(bound <= 1e-6 * norm(x), "z = {z}");
        }
    }

    /// A start vector in an invariant subspace is solved by one vector;
    /// a zero right-hand side has the zero solution.
    #[test]
    fn an_eigenstate_is_solved_by_one_vector() {
        let mut rng = Rng(5);
        let n = 16;
        let a = hermitian(n, true, &mut rng);
        let (values, vectors) = eigh(&a).expect("eigh");
        let b: Vec<Complex> = (0..n).map(|r| vectors.get(r, 3)).collect();
        let z = Complex::new(0.9, 0.2);
        let matvec = product(&a);
        let solved = solve(&matvec, &b, &[z], 1e-12, n).expect("solve");
        let expected: Vec<Complex> = b
            .iter()
            .map(|x| *x / (z - Complex::from(values[3])))
            .collect();
        assert!(gap(&solved[0], &expected) < 1e-12);
        let zero = solve(&matvec, &vec![Complex::ZERO; n], &[z], 1e-12, n).expect("solve");
        assert!(zero[0].iter().all(|x| *x == Complex::ZERO));
    }

    /// A tolerance no rounding reaches is not certified on a basis that
    /// cannot grow: `NotConverged` carries the size of the basis and the
    /// bound left; a cap below the dimension ends the same way, and the
    /// error of the product passes on.
    #[test]
    fn what_is_not_certified_is_an_error() {
        let mut rng = Rng(9);
        let n = 16;
        let a = hermitian(n, false, &mut rng);
        let b = random(n, &mut rng);
        let zs = [Complex::new(0.4, 0.3)];
        let matvec = product(&a);
        assert!(matches!(
            solve(&matvec, &b, &zs, 1e-20, n),
            Err(Error::NotConverged {
                iterations,
                residual
            }) if iterations == n && residual > 0.0
        ));
        assert!(matches!(
            solve(&matvec, &b, &zs, 1e-14, 2),
            Err(Error::NotConverged {
                iterations,
                residual
            }) if iterations == 2 && residual > 0.0
        ));
        let failing = |_x: &[Complex]| -> Result<Vec<Complex>, Error> {
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5,
            })
        };
        assert!(matches!(
            solve(&failing, &b, &zs, 1e-6, 4),
            Err(Error::NotConverged {
                iterations: 3,
                residual: 0.5
            })
        ));
    }

    /// The sparse product of a Hamiltonian on a Fock block is the dense
    /// matrix product.
    #[test]
    fn the_sparse_product_is_the_dense_product() {
        let space = fermions(4);
        let h = excitation(0, 1)
            + excitation(1, 0)
            + number(-0.7, 0)
            + number(0.3, 2)
            + Expr::from_terms(vec![Term::new(
                Complex::from(4.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            )]);
        let sector = Sector::new(&space, &[]).expect("sector");
        let n = sector.len();
        let mut rng = Rng(3);
        let x = random(n, &mut rng);
        let sparse = h
            .transitions(&space, &sector, &sector, 0.0)
            .expect("transitions")
            .to_csr(n, n)
            .expect("csr")
            .matvec(&x)
            .expect("matvec");
        let a = h.assemble(&space, &sector, &sector, 0.0).expect("assemble");
        let mut dense = vec![Complex::ZERO; n];
        for (r, y) in dense.iter_mut().enumerate() {
            for (c, &x_c) in x.iter().enumerate() {
                *y += a.get(r, c) * x_c;
            }
        }
        assert!(gap(&sparse, &dense) < 1e-13);
    }

    /// The spectra of the Lanczos path are those of the diagonalization:
    /// a `d` ion with one electron over a `p` core shell, `270` states
    /// with one core hole, absorption and scattering.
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
        let light = Light::Linear {
            epsilon: [1.0, 0.0, 0.0],
        };
        let d_in = transition_operators(&space, &transition, &light, None)
            .expect("operators")
            .remove(0);
        let d_out = outgoing_operators(
            &space,
            &transition,
            &light,
            Geometry::pi([0.0, 0.0, 1.0], PI / 2.0),
        )
        .expect("emission")
        .remove(0);

        let xas_opts = XasOpts {
            omega: grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            tolerance: 1e-11,
            krylov: 270,
        };
        let expected = xas(&initial, &hole, &d_in, &xas_opts).expect("xas");
        let found = xas_lanczos(&initial, &h, &space, &blocks(&holes), &d_in, &xas_opts)
            .expect("xas_lanczos");
        assert!(expected.intensity.iter().all(|i| i.is_finite()));
        assert!(expected.intensity.iter().fold(0.0_f64, |p, &x| p.max(x)) > 0.1);
        assert!(agree(&found.intensity, &expected.intensity, 1e-10));

        let rixs_opts = RixsOpts {
            omega_in: grid(9.0, 0.4, 15),
            loss: grid(-0.5, 0.1, 61),
            edge: 0.0,
            gamma_h: 0.3,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.2),
            elastic: false,
            elastic_tolerance: 0.05,
            tolerance: 1e-11,
            krylov: 270,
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
        )
        .expect("rixs_lanczos");
        let peak = expected
            .intensity
            .iter()
            .flatten()
            .fold(0.0_f64, |p, &x| p.max(x));
        assert!(peak > 1e-3);
        for (a, b) in found.intensity.iter().zip(&expected.intensity) {
            assert!(agree(a, b, 1e-10));
        }
    }

    /// What cannot serve is refused: no Krylov vector, a tolerance that
    /// is not positive, a shift outside the upper half plane, a
    /// non-Hermitian Hamiltonian, a projected hole block, hole blocks
    /// sharing a state, a Gaussian broadening in `xas_lanczos` and a
    /// spectrum of another space.
    #[test]
    fn bad_requests_are_refused() {
        let mut rng = Rng(11);
        let a = hermitian(6, true, &mut rng);
        let b = random(6, &mut rng);
        let z = [Complex::new(0.5, 0.2)];
        let matvec = product(&a);
        for (zs, tolerance, max) in [
            (z, 1e-6, 0),
            (z, 0.0, 6),
            (z, f64::NAN, 6),
            ([Complex::new(0.5, 0.0)], 1e-6, 6),
            ([Complex::new(f64::INFINITY, 0.2)], 1e-6, 6),
        ] {
            assert!(matches!(
                solve(&matvec, &b, &zs, tolerance, max),
                Err(Error::InvalidInput(_))
            ));
        }

        let (space, h, transition) = ion();
        let valence = transition.valence.clone();
        let (first, holes) =
            spectroscopy_sectors(&space, &h, &h, &transition, &[(valence.as_slice(), 1)])
                .expect("sectors");
        let opts = DiagOpts::default();
        let initial = ThermalState::new(
            diagonalize(&h, &space, &blocks(&first), &opts).expect("initial"),
            20.0,
        )
        .expect("state");
        let d_in = transition_operators(
            &space,
            &transition,
            &Light::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let xas_opts = XasOpts {
            omega: grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            tolerance: 1e-11,
            krylov: 270,
        };
        // a Gaussian line needs the eigenstates
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &XasOpts {
                    broadening: Broadening::Gaussian(0.3),
                    ..xas_opts.clone()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a projected hole block: the first state of the sector alone
        let n = holes[0].len();
        let mut column = Matrix::zeros_shape(n, 1);
        column.set(0, 0, Complex::ONE);
        let projected = vec![BlockBasis::Projected(
            Projection::new(holes[0].clone(), column).expect("projection"),
        )];
        assert!(matches!(
            xas_lanczos(&initial, &h, &space, &projected, &d_in, &xas_opts),
            Err(Error::InvalidInput(_))
        ));
        // hole blocks sharing a state
        let twice = blocks(&[holes[0].clone(), holes[0].clone()]);
        assert!(matches!(
            xas_lanczos(&initial, &h, &space, &twice, &d_in, &xas_opts),
            Err(Error::InvalidInput(_))
        ));
        // a Hamiltonian that is not Hermitian
        let tilted = h.clone() + excitation(0, 2);
        assert!(xas_lanczos(&initial, &tilted, &space, &blocks(&holes), &d_in, &xas_opts).is_err());
        // a spectrum of another space
        let other = fermions(4);
        assert!(matches!(
            xas_lanczos(&initial, &h, &other, &blocks(&holes), &d_in, &xas_opts),
            Err(Error::InvalidInput(_))
        ));
        // a tolerance no rounding reaches
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &blocks(&holes),
                &d_in,
                &XasOpts {
                    tolerance: 1e-20,
                    ..xas_opts.clone()
                }
            ),
            Err(Error::NotConverged { .. })
        ));
    }
}
