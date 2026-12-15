//
// Project : RustED (风荷)
// File    : src/spectroscopy/resolvent_absorption.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the resolvent of the core-hole Hamiltonian by the Lanczos
//           tridiagonalization: the path and the absorption through it
//

use std::f64::consts::PI;

use fir::complex::Complex;

use crate::basis::{Sector, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::diagonalization::{Diagonalized, ThermalState};
use crate::error::Error;
use crate::iterative::ResolventOpts;
use crate::lineshape::{Broadening, LineWidth};
use crate::ops::Expr;
use crate::sparse::Csr;
use crate::spectroscopy::common::SpectralCurve;

use crate::spectroscopy::xas::XasOpts;

use crate::iterative::resolvent;

use crate::spectroscopy::common::{check_common, check_grid};

use crate::vector::inner;

/// A one-core-hole block on the Lanczos path: a Fock block, its product
/// sparse.
struct Hole {
    /// The positions of the states of the block in the union of the hole
    /// blocks.
    places: Vec<usize>,

    /// The product by the core-hole Hamiltonian.
    product: Csr,
}

/// The Lanczos path of the spectra: the one-core-hole blocks are Fock
/// blocks given by the caller, their union is the space of the
/// resolvent.
pub(super) struct Path<'a> {
    /// The space.
    pub(super) space: &'a Space,

    /// The spectrum of the initial states: its blocks are the final
    /// states.
    pub(super) first: &'a Diagonalized,

    /// The hole blocks.
    holes: Vec<Hole>,

    /// The union of the hole blocks.
    pub(super) union: Sector,

    /// The energy added to the excitation energies.
    edge: f64,

    /// The half width of the lifetime of the core hole, `Im z`.
    gamma: f64,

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
    /// projected block, blocks sharing a state, a `gamma` that is not
    /// finite and positive and `lanczos` without a positive
    /// tolerance or without any Krylov vector, and the errors of
    /// `Expr::transitions` for a Hamiltonian that leaves a block or is
    /// not Hermitian.
    pub(super) fn new(
        initial: &'a ThermalState,
        h_hole: &Expr,
        space: &'a Space,
        blocks: &[BlockBasis],
        edge: f64,
        gamma: f64,
        lanczos: ResolventOpts,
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
            lanczos,
        })
    }

    /// The shifts `omega - edge + energy + i gamma` of the incident
    /// energies `omega` for an initial state of the energy `energy`.
    pub(super) fn shifts(&self, omega: &[f64], energy: f64) -> Vec<Complex> {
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
    pub(super) fn absorption(&self, d: &Expr, basis: &BlockBasis) -> Result<Csr, Error> {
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
    /// and `resolvent`, `Error::CapacityExceeded` among them when the
    /// Krylov basis of a hole block does not fit the dense budget.
    pub(super) fn propagated(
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

/// The X-ray absorption spectrum of the `initial` thermal state under
/// the absorption operator `d`, the one-core-hole Hamiltonian `h_hole`
/// resolved by the Lanczos tridiagonalization instead of the
/// diagonalization: the resolvent of every initial state `m` is taken at
/// the complex energies `omega - edge + E_m + i gamma`, the Lorentzian
/// of the broadening being the line of the core hole,
/// `I(omega) = sum_m p_m -(1 / pi) Im <m| D^dag (z_m - H_h)^-1 D |m>`.
/// The hole blocks are Fock blocks, the blocks of the `initial` spectrum
/// may be projected. The populations, the `cutoff` and the `edge` are
/// those of `xas`; `lanczos` certifies the solutions of the resolvent.
///
/// # Errors
/// Returns `Error::InvalidInput` for the errors of `xas` about the
/// options, for a broadening that is not Lorentzian or a table of
/// widths, the errors of
/// the Lanczos path about the hole blocks, `Error::NotConverged` when a
/// solution of the resolvent is not certified within `lanczos.krylov`
/// vectors, and the errors of `Expr::transitions`.
pub fn xas_lanczos(
    initial: &ThermalState,
    h_hole: &Expr,
    space: &Space,
    hole_blocks: &[BlockBasis],
    d: &Expr,
    opts: &XasOpts,
    lanczos: &ResolventOpts,
) -> Result<SpectralCurve, Error> {
    check_grid(&opts.omega, "energies")?;
    check_common(opts.edge, opts.cutoff, opts.broadening)?;
    let Broadening::Lorentzian(gamma) = opts.broadening else {
        return Err(Error::InvalidInput(
            "xas_lanczos: the Lanczos version broadens Lorentzian, the resolvent is taken at the complex energy"
                .to_owned(),
        ));
    };
    if matches!(opts.width, LineWidth::Table(_)) {
        return Err(Error::InvalidInput(
            "xas_lanczos: the Lanczos version takes the width of the broadening, the resolvent is taken at the complex energy"
                .to_owned(),
        ));
    }
    let path = Path::new(
        initial,
        h_hole,
        space,
        hole_blocks,
        opts.edge,
        gamma,
        *lanczos,
    )?;
    let first = initial.diagonalized();
    let z = initial.shifted_partition_function();
    let mut intensity = vec![0.0; opts.omega.len()];
    for (p, block) in first.blocks().iter().enumerate() {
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
    Ok(SpectralCurve {
        omega: opts.omega.clone(),
        intensity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::{Charge, FactorId};
    use crate::blocks::Projection;
    use crate::diagonalization::{DiagOpts, diagonalize};
    use crate::ops::{Elem, Term};
    use crate::spectroscopy::{
        IncidentLight, Transition, TransitionKind, incoming_operators, spectroscopy_sectors,
    };
    use crate::testing::{
        Rng, blocks, excitation, fermions, gap, number_operator, random, stepped_grid,
    };

    use crate::atomic::{CoulombTensor, CrystalField, SlaterShell, SlaterShells};

    use crate::atomic::{coulomb_expr, crystal_field, spin_orbit};

    use crate::budget::DENSE_BUDGET;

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
        let shells = SlaterShells {
            shells: vec![SlaterShell {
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
            h = h + number_operator(-5.0, c.index());
        }
        let transition = Transition {
            core,
            valence,
            kind: TransitionKind::Dipole { radial: 1.0 },
        };
        (space, h, transition)
    }

    /// The sparse product of a Hamiltonian on a Fock block is the dense
    /// matrix product.
    #[test]
    fn the_sparse_product_is_the_dense_product() {
        let space = fermions(4);
        let h = excitation(0, 1)
            + excitation(1, 0)
            + number_operator(-0.7, 0)
            + number_operator(0.3, 2)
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

    /// What cannot serve is refused: a non-Hermitian Hamiltonian, a
    /// projected hole block, hole blocks sharing a state, a Gaussian
    /// broadening in `xas_lanczos`, a spectrum of another space and a
    /// tolerance no rounding reaches.
    #[test]
    fn bad_requests_are_refused() {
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
        let d_in = incoming_operators(
            &space,
            &transition,
            &IncidentLight::Linear {
                epsilon: [1.0, 0.0, 0.0],
            },
            None,
        )
        .expect("operators")
        .remove(0);
        let xas_opts = XasOpts {
            omega: stepped_grid(8.5, 0.1, 60),
            edge: 0.0,
            cutoff: 0.0,
            broadening: Broadening::Lorentzian(0.3),
            width: LineWidth::Constant,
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
                },
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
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
            xas_lanczos(
                &initial,
                &h,
                &space,
                &projected,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // hole blocks sharing a state
        let twice = blocks(&[holes[0].clone(), holes[0].clone()]);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &space,
                &twice,
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::InvalidInput(_))
        ));
        // a Hamiltonian that is not Hermitian
        let tilted = h.clone() + excitation(0, 2);
        assert!(
            xas_lanczos(
                &initial,
                &tilted,
                &space,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            )
            .is_err()
        );
        // a spectrum of another space
        let other = fermions(4);
        assert!(matches!(
            xas_lanczos(
                &initial,
                &h,
                &other,
                &blocks(&holes),
                &d_in,
                &xas_opts,
                &ResolventOpts {
                    tolerance: 1e-11,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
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
                &XasOpts { ..xas_opts.clone() },
                &ResolventOpts {
                    tolerance: 1e-20,
                    krylov: 270,
                    ..ResolventOpts::default()
                }
            ),
            Err(Error::NotConverged { .. })
        ));
    }

    /// A Krylov basis of a hole block that does not fit the dense budget
    /// is refused before anything is built: the path goes through the
    /// public resolvent, which bounds the basis by its budget.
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
            gamma: 0.3,
            // as many Krylov vectors as states: 12870 * 16 * 12870 bytes,
            // beyond the 2 GiB of the dense budget
            lanczos: ResolventOpts {
                tolerance: 1e-6,
                krylov: dim,
                ..ResolventOpts::default()
            },
        };
        // the absorption carries the first state into the first state of
        // the hole block, so that the right-hand side is not zero
        let n = block.sector().len();
        let absorption = Csr::from_entries(dim, n, vec![(0, 0, Complex::ONE)]).expect("absorption");
        let vectors = Matrix::from_vec(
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
