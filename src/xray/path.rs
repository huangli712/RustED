//
// Project : RustED (风荷)
// File    : src/xray/path.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the path of the Lanczos spectra: the one-core-hole blocks, their
//           union, the resolvent on it and the emission back into the final
//           blocks
//

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::basis::{Sector, Space};
use crate::blocks::BlockBasis;
use crate::diagonalization::Diagonalized;
use crate::error::Error;
use crate::krylov::ResolventOpts;
use crate::ops::Expr;
use crate::sparse::Csr;
use crate::thermal::ThermalState;

use crate::krylov::{measure, resolvent};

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
pub(super) struct Path<'a> {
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

    /// The options of the resolvent: the tolerance certifies a solution,
    /// the budget bounds the Krylov basis.
    lanczos: ResolventOpts,
}

impl<'a> Path<'a> {
    /// The path of the one-core-hole `blocks`: Fock blocks sharing no
    /// state, the Hamiltonian closing on each of them and Hermitian.
    ///
    /// # Errors
    /// Returns `Error::InvalidInput` for a spectrum of another space, a
    /// projected block, blocks sharing a state and `lanczos` without a
    /// positive tolerance or without any Krylov vector, and the errors of
    /// `Expr::transitions` for a Hamiltonian that leaves a block or is
    /// not Hermitian.
    pub(super) fn new(
        initial: &'a ThermalState,
        h_hole: &Expr,
        space: &'a Space,
        blocks: &[BlockBasis],
        edge: f64,
        lanczos: ResolventOpts,
    ) -> Result<Path<'a>, Error> {
        let first = initial.diagonalized();
        if first.space != *space {
            return Err(Error::InvalidInput(
                "the initial states and the core-hole Hamiltonian do not come from the same space"
                    .to_owned(),
            ));
        }
        if !lanczos.tolerance.is_finite() || lanczos.tolerance <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "the tolerance must be finite and positive, got {}",
                lanczos.tolerance
            )));
        }
        if lanczos.krylov == 0 {
            return Err(Error::InvalidInput(
                "at least one Krylov vector is needed".to_owned(),
            ));
        }
        let mut sectors: Vec<&Sector> = Vec::with_capacity(blocks.len());
        for block in blocks {
            match block {
                BlockBasis::Fock(sector) => sectors.push(sector),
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
            lanczos,
        })
    }

    /// The shifts `omega - edge + energy + i gamma` of the incident
    /// energies `omega` for an initial state of the energy `energy`, the
    /// half width `gamma` of the lifetime of the core hole in their
    /// imaginary part.
    pub(super) fn shifts(&self, omega: &[f64], energy: f64, gamma: f64) -> Vec<Complex> {
        let half_widths = vec![gamma; omega.len()];
        self.shifts_at(omega, energy, &half_widths)
    }

    /// The same with the half width of every energy of the `omega`, that
    /// a table of widths gives there.
    pub(super) fn shifts_at(
        &self,
        omega: &[f64],
        energy: f64,
        half_widths: &[f64],
    ) -> Vec<Complex> {
        omega
            .iter()
            .zip(half_widths)
            .map(|(&w, &gamma)| Complex::new(w - self.edge + energy, gamma))
            .collect()
    }

    /// The absorption operator from the `basis` of the initial states
    /// into the hole blocks, sparse.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions` for an operator that
    /// maps a state of the block outside the hole blocks.
    pub(super) fn absorption(&self, d: &Expr, basis: &BlockBasis) -> Result<Csr, Error> {
        let sector = basis.sector();
        let n = sector.len();
        d.transitions(self.space, sector, &self.union, 0.0)?
            .to_csr(self.union.len(), n)
    }

    /// `D|m>` over the states of the sector of the `basis`: the
    /// eigenstate `m` of the block of the `basis` with the eigenvectors
    /// `vectors`, carried by the absorption `d`.
    ///
    /// # Errors
    /// Returns the errors of `Projection::materialize` and `Csr::matvec`.
    fn lifted(
        &self,
        d: &Csr,
        basis: &BlockBasis,
        vectors: &DenseMat,
        m: usize,
    ) -> Result<Vec<Complex>, Error> {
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
        d.matvec(&state)
    }

    /// `(z_i - H_h)^-1 D|m>` over the union of the hole blocks for every
    /// shift `z_i` of `shifts`, and `D|m>`.
    ///
    /// # Errors
    /// Returns the errors of `lifted`, of `Csr::matvec` and of
    /// `resolvent`, `Error::CapacityExceeded` among them when the Krylov
    /// basis of a hole block does not fit the budget of `lanczos`.
    pub(super) fn propagated(
        &self,
        d: &Csr,
        basis: &BlockBasis,
        vectors: &DenseMat,
        m: usize,
        shifts: &[Complex],
    ) -> Result<(Vec<Complex>, Vec<Vec<Complex>>), Error> {
        let lifted = self.lifted(d, basis, vectors, m)?;
        let mut out = vec![vec![Complex::ZERO; self.union.len()]; shifts.len()];
        for hole in &self.holes {
            let b: Vec<Complex> = hole.places.iter().map(|&u| lifted[u]).collect();
            if b.iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            let product = |x: &[Complex]| hole.product.matvec(x);
            // the public resolvent bounds the Krylov basis by the budget
            // before anything is built
            let solved = resolvent(b.len(), product, &b, shifts, &self.lanczos)?;
            for (x, s) in out.iter_mut().zip(solved) {
                for (&u, z) in hole.places.iter().zip(s) {
                    x[u] = z;
                }
            }
        }
        Ok((lifted, out))
    }

    /// The spectral measure of `D|m>` over the union of the hole blocks
    /// for the `shifts`: the Ritz energies of the Krylov space of the
    /// right-hand side of every hole block with the weights
    /// `|b|^2 |<e_1, v_i>|^2`, of sum `|b|^2`, on the basis `resolvent`
    /// certifies at the `shifts`. The lines of that measure, taken with
    /// the Lorentzian of the imaginary part of the shifts, are the
    /// spectrum `propagated` gives.
    ///
    /// # Errors
    /// Returns the errors of `lifted`, of `Csr::matvec` and of `measure`,
    /// `Error::CapacityExceeded` and `Error::NotConverged` among them.
    pub(super) fn measures(
        &self,
        d: &Csr,
        basis: &BlockBasis,
        vectors: &DenseMat,
        m: usize,
        shifts: &[Complex],
    ) -> Result<Vec<(f64, f64)>, Error> {
        let lifted = self.lifted(d, basis, vectors, m)?;
        let mut out = Vec::new();
        for hole in &self.holes {
            let b: Vec<Complex> = hole.places.iter().map(|&u| lifted[u]).collect();
            if b.iter().all(|z| *z == Complex::ZERO) {
                continue;
            }
            let product = |x: &[Complex]| hole.product.matvec(x);
            let (theta, weights) = measure(b.len(), product, &b, shifts, &self.lanczos)?;
            out.extend(theta.into_iter().zip(weights));
        }
        Ok(out)
    }
}

/// The emission from the hole blocks into the final blocks.
pub(super) struct Emission {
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
    pub(super) fn new(path: &Path, d_out: &Expr) -> Result<Emission, Error> {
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
        let transforms: Vec<Option<&DenseMat>> = first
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
    pub(super) fn back(&self, x: &[Complex]) -> Result<Vec<Complex>, Error> {
        self.operator.matvec(x)
    }

    /// `<f| D_out |x>` for every final eigenstate `f` of the final block
    /// `r`, `back` being `D_out |x>`.
    pub(super) fn amplitudes(&self, r: usize, back: &[Complex]) -> Vec<Complex> {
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

/// The positions of the states of the `sector` in the `union`.
fn positions(sector: &Sector, union: &Sector) -> Result<Vec<usize>, Error> {
    sector
        .states()
        .iter()
        .map(|s| union.position(*s))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| Error::InvalidInput("a block holds a state outside the union".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::Charge;
    use crate::diagonalization::DiagOpts;

    use crate::budget::DENSE_BUDGET;

    use crate::diagonalization::diagonalize;
    use crate::testing::{fermions, number_operator};

    /// A Krylov basis of a hole block that does not fit the budget of the
    /// Lanczos options is refused before anything is built: the path goes
    /// through the public resolvent, which bounds the basis by its budget.
    #[test]
    fn a_krylov_basis_beyond_the_budget_is_refused() {
        // a hole block of the 12870 states of the half filling
        let space = fermions(16);
        let union = Sector::new(&space, &[Charge::NFermion(8)]).expect("sector");
        let dim = union.len();
        assert_eq!(dim, 12870);
        let product = Csr::from_entries(dim, dim, Vec::new()).expect("product");
        // the spectrum of the initial states is not asked of on the way
        let small = fermions(1);
        let block = BlockBasis::Fock(Sector::new(&small, &[]).expect("sector"));
        let first = diagonalize(
            &number_operator(1.0, 0),
            &small,
            std::slice::from_ref(&block),
            &DiagOpts::default(),
        )
        .expect("spectrum");
        let path = Path {
            space: &space,
            first: &first,
            holes: vec![Hole {
                places: (0..dim).collect(),
                product,
            }],
            union,
            edge: 0.0,
            // as many Krylov vectors as states: 12870 * 16 * 12870 bytes,
            // beyond the 2 GiB given
            lanczos: ResolventOpts {
                tolerance: 1e-6,
                krylov: dim,
                budget: DENSE_BUDGET,
            },
        };
        // the absorption carries the first state into the first state of
        // the hole block, so that the right-hand side is not zero
        let n = block.sector().len();
        let absorption = Csr::from_entries(dim, n, vec![(0, 0, Complex::ONE)]).expect("absorption");
        let vectors = DenseMat::from_vec(
            n,
            n,
            vec![Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE],
        );
        let shifts = [Complex::new(0.5, 0.3)];
        match path.propagated(&absorption, &block, &vectors, 0, &shifts) {
            Err(Error::CapacityExceeded { requested, limit }) => {
                assert_eq!(requested, dim * 16 * dim);
                assert_eq!(limit, DENSE_BUDGET);
            }
            other => panic!("{other:?}"),
        }
    }
}
