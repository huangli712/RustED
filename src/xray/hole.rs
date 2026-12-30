//
// Project : RustED (风荷)
// File    : src/xray/hole.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the one-core-hole blocks, absorption and the Lanczos resolvent
//           for X-ray absorption and resonant inelastic scattering
//

use fir::complex::Complex;
use fir::linalg::DenseMat;
use fir::sparse::Csr;

use crate::blocks::BlockBasis;
use crate::diagonalization::{BlockSpectrum, Diagonalized};
use crate::error::Error;
use crate::hilbert::{Sector, Space};
use crate::krylov::ResolventOpts;
use crate::operators::Expr;
use crate::sparse::CsrExt;
use crate::thermal::ThermalState;

use crate::krylov::{resolvent, spectral_measure};

/// A one-core-hole block on the Lanczos path: a Fock block, its product
/// sparse.
struct CoreHoleBlock {
    /// The positions of the states of the block in the union of the hole
    /// blocks.
    places: Vec<usize>,

    /// The product by the core-hole Hamiltonian.
    product: Csr,
}

/// The Lanczos path of the spectra: the one-core-hole blocks are Fock
/// blocks given by the caller, their union is the space of the
/// resolvent.
pub(super) struct CoreHolePath<'a> {
    /// The space.
    space: &'a Space,

    /// The spectrum of the initial states: its blocks are the final
    /// states.
    first: &'a Diagonalized,

    /// The hole blocks.
    holes: Vec<CoreHoleBlock>,

    /// The union of the hole blocks.
    union: Sector,

    /// The energy added to the excitation energies.
    edge: f64,

    /// The options of the resolvent: the tolerance certifies a solution,
    /// the budget bounds the Krylov basis.
    lanczos: ResolventOpts,
}

impl<'a> CoreHolePath<'a> {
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
    ) -> Result<CoreHolePath<'a>, Error> {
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
            space,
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
            let product = h_hole.transitions(space, sector, sector, 0.0)?.to_csr(n, n);
            product.check_hermitian()?;
            holes.push(CoreHoleBlock {
                places: positions(sector, &union)?,
                product,
            });
        }
        Ok(CoreHolePath {
            space,
            first,
            holes,
            union,
            edge,
            lanczos,
        })
    }

    /// The space, the union of the hole blocks and the final blocks for emission.
    pub(super) fn emission_basis(&self) -> (&Space, &Sector, &[BlockSpectrum]) {
        (self.space, &self.union, self.first.blocks())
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
        Ok(d.transitions(self.space, sector, &self.union, 0.0)?
            .to_csr(self.union.len(), n))
    }

    /// `D|m>` over the states of the sector of the `basis`: the
    /// eigenstate `m` of the block of the `basis` with the eigenvectors
    /// `vectors`, carried by the absorption `d`.
    ///
    /// # Errors
    /// Returns the errors of `Projection::materialize`.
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
            .map(|a| lifted_entry(transform, vectors, a, m))
            .collect();
        Ok(d.mat_vec(&state))
    }

    /// `(z_i - H_h)^-1 D|m>` over the union of the hole blocks for every
    /// shift `z_i` of `shifts`, and `D|m>`.
    ///
    /// # Errors
    /// Returns the errors of `lifted` and of `resolvent`,
    /// `Error::CapacityExceeded` among them when the Krylov basis of a
    /// hole block does not fit the budget of `lanczos`.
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
            let product = |x: &[Complex]| Ok(hole.product.mat_vec(x));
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
    /// Returns the errors of `lifted` and of `measure`, `Error::CapacityExceeded`
    /// and `Error::NotConverged` among them.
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
            let product = |x: &[Complex]| Ok(hole.product.mat_vec(x));
            let (theta, weights) = spectral_measure(b.len(), product, &b, shifts, &self.lanczos)?;
            out.extend(theta.into_iter().zip(weights));
        }
        Ok(out)
    }
}

/// The positions of the states of the `sector` in the `union`.
pub(super) fn positions(sector: &Sector, union: &Sector) -> Result<Vec<usize>, Error> {
    sector
        .states()
        .iter()
        .map(|s| union.position(*s))
        .collect::<Option<Vec<usize>>>()
        .ok_or_else(|| Error::InvalidInput("a block holds a state outside the union".to_owned()))
}

/// The entry `a` of the eigenvector `m` of a block over the states of
/// its sector: the entry of the `vectors` for a Fock block, the product
/// `T v_m` with the `transform` of a projected block, its rows the
/// states of the sector.
pub(super) fn lifted_entry(
    transform: Option<&DenseMat>,
    vectors: &DenseMat,
    a: usize,
    m: usize,
) -> Complex {
    match transform {
        None => vectors.get(a, m),
        Some(transform) => (0..transform.ncols())
            .map(|r| transform.get(a, r) * vectors.get(r, m))
            .sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice::from_ref;

    use crate::diagonalization::DiagonalizationOpts;
    use crate::hilbert::Charge;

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
        let product = Csr::from_entries(dim, dim, Vec::new());
        // the spectrum of the initial states is not asked of on the way
        let small = fermions(1);
        let block = BlockBasis::Fock(Sector::new(&small, &[]).expect("sector"));
        let first = diagonalize(
            &number_operator(1.0, 0),
            &small,
            from_ref(&block),
            &DiagonalizationOpts::default(),
        )
        .expect("spectrum");
        let path = CoreHolePath {
            space: &space,
            first: &first,
            holes: vec![CoreHoleBlock {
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
        let absorption = Csr::from_entries(dim, n, vec![(0, 0, Complex::ONE)]);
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
