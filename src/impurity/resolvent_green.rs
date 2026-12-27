//
// Project : RustED
// File    : src/impurity/resolvent_green.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : impurity Green's functions from the resolvents of kept states
//

use std::cell::Cell;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use fir::linalg::{slice_dotc, slice_norm};
use fir::math::{iomega, nan_max};

use crate::assembly::Action;
use crate::diagonalization::ThermalSpectrum;
use crate::error::Error;
use crate::hilbert::{FactorId, Sector};
use crate::impurity::input::ImpurityInput;
use crate::impurity::low_energy_options::{LowEnergyReport, LowEnergySolver};
use crate::krylov::ArnoldiOpts;
use crate::operators::{Elem, Expr};

use crate::assembly::apply_elem;
use crate::impurity::starts::operator_start;
use crate::krylov::arnoldi_resolvent;

/// All nonzero images under `elem` shift the conserved charges alike.
fn target(kept: &ThermalSpectrum, from: &Sector, elem: Elem) -> Option<usize> {
    let (image, _) = from
        .states()
        .iter()
        .find_map(|&state| apply_elem(&kept.space, state, elem))?;
    kept.blocks
        .iter()
        .position(|block| block.basis.sector().position(image).is_some())
}

/// Modes reaching the same target from one source with one particle sign.
struct Transition {
    source: usize,
    add: bool,
    modes: Vec<(usize, FactorId)>,
}

/// Group particle and hole starts by destination so that they share the
/// action of the Hamiltonian. A target need not hold a kept origin itself.
fn transitions(kept: &ThermalSpectrum, modes: &[FactorId]) -> Vec<Vec<Transition>> {
    let mut incoming: Vec<Vec<Transition>> = kept.blocks.iter().map(|_| Vec::new()).collect();
    for (source, block) in kept.blocks.iter().enumerate() {
        if block.evals.is_empty() {
            continue;
        }
        for add in [true, false] {
            for (a, &mode) in modes.iter().enumerate() {
                let elem = if add {
                    Elem::Create(mode)
                } else {
                    Elem::Annihilate(mode)
                };
                let Some(t) = target(kept, block.basis.sector(), elem) else {
                    continue;
                };
                match incoming[t].last_mut() {
                    Some(last) if last.source == source && last.add == add => {
                        last.modes.push((a, mode))
                    }
                    _ => incoming[t].push(Transition {
                        source,
                        add,
                        modes: vec![(a, mode)],
                    }),
                }
            }
        }
    }
    incoming
}

/// Offsets of the shifts from E_n, with the indices of +z, -z, +z* and
/// -z* for each output point. Matsubara points share conjugate shifts.
fn frequency_grid(input: &ImpurityInput) -> (Vec<Complex>, Vec<[usize; 4]>) {
    let (n, m) = (input.delta_iw.len(), input.omega.len());
    let mut offsets = vec![Complex::ZERO; 2 * n + 4 * m];
    let mut indices = Vec::with_capacity(n + m);
    for k in 0..n {
        let z = Complex::new(0.0, iomega(input.beta, k as i64));
        offsets[k] = z;
        offsets[n + k] = -z;
        indices.push([k, n + k, n + k, k]);
    }
    for (k, &omega) in input.omega.iter().enumerate() {
        let z = Complex::new(omega, input.eta);
        let i = 2 * n + k;
        offsets[i] = z;
        offsets[i + m] = -z;
        offsets[i + 2 * m] = z.conj();
        offsets[i + 3 * m] = -z.conj();
        indices.push([i, i + m, i + 2 * m, i + 3 * m]);
    }
    (offsets, indices)
}

/// Accumulate G_ab(z) and the independent estimate conj(G_ba(conj z)).
struct GreenSum {
    g: Vec<DenseMat>,
    mirrored: Vec<DenseMat>,
    offsets: Vec<Complex>,
    indices: Vec<[usize; 4]>,
    report: LowEnergyReport,
}

impl GreenSum {
    fn new(kept: &ThermalSpectrum, input: &ImpurityInput) -> Self {
        let (offsets, indices) = frequency_grid(input);
        let blank = || vec![DenseMat::zeros(input.modes.len()); indices.len()];
        Self {
            g: blank(),
            mirrored: blank(),
            offsets,
            indices,
            report: LowEnergyReport {
                kept: kept.blocks.iter().map(|block| block.evals.len()).sum(),
                omitted: kept.bound,
                capped: kept.capped,
                max_residual: 0.0,
                asymmetry: 0.0,
                products: 0,
            },
        }
    }

    /// One Arnoldi factorization per nonzero start serves both axes.
    fn add_state(
        &mut self,
        action: &Action<'_>,
        opts: &ArnoldiOpts,
        starts: &[(usize, Vec<Complex>)],
        add: bool,
        energy: f64,
        weight: f64,
    ) -> Result<(), Error> {
        if starts.is_empty() {
            return Ok(());
        }
        let shifts: Vec<Complex> = self
            .offsets
            .iter()
            .map(|&z| Complex::from(energy) + z)
            .collect();
        let products = Cell::new(0usize);
        let matvec = |x: &[Complex]| {
            products.set(products.get() + 1);
            action.apply(x)
        };
        for (s, start) in starts {
            let found = arnoldi_resolvent(action.dim(), matvec, start, &shifts, opts)?;
            let norm = slice_norm(start);
            for residual in found.residuals {
                self.report.max_residual = nan_max(self.report.max_residual, residual / norm);
            }
            for (a, partner) in starts {
                let (row, column) = if add { (*a, *s) } else { (*s, *a) };
                self.project(row, column, add, weight, partner, &found.solutions);
            }
        }
        self.report.products += products.get();
        Ok(())
    }

    /// For addition use q_ab(E_n + z), for removal -q_ba(E_n - z),
    /// where q is the resolvent between two starts of the same sign.
    fn project(
        &mut self,
        row: usize,
        column: usize,
        add: bool,
        weight: f64,
        partner: &[Complex],
        solutions: &[Vec<Complex>],
    ) {
        let signed = if add { weight } else { -weight };
        for (k, &[plus, minus, conjugate, anticonjugate]) in self.indices.iter().enumerate() {
            let (direct, reflected) = if add {
                (plus, conjugate)
            } else {
                (minus, anticonjugate)
            };
            let value = slice_dotc(partner, &solutions[direct]);
            let mirror = slice_dotc(partner, &solutions[reflected]);
            self.g[k].add_to(row, column, value.scale(signed));
            self.mirrored[k].add_to(column, row, mirror.conj().scale(signed));
        }
    }

    fn finish(mut self, count: usize) -> (Vec<DenseMat>, Vec<DenseMat>, LowEnergyReport) {
        for (g, mirror) in self.g.iter().zip(&self.mirrored) {
            for (&a, &b) in g.as_slice().iter().zip(mirror.as_slice()) {
                self.report.asymmetry = nan_max(self.report.asymmetry, (a - b).abs());
            }
        }
        let ret = self.g.split_off(count);
        (self.g, ret, self.report)
    }
}

/// The thermal sum of particle and hole resolvents over the kept origins,
/// normalized by their shifted partition function. Each target action is
/// released before building the next one.
pub(super) fn resolvent_green(
    kept: &ThermalSpectrum,
    hamiltonian: &Expr,
    input: &ImpurityInput,
    solver: &LowEnergySolver,
) -> Result<(Vec<DenseMat>, Vec<DenseMat>, LowEnergyReport), Error> {
    let opts = ArnoldiOpts {
        krylov: solver.krylov,
        tolerance: solver.tolerance,
        budget: solver.budget,
    };
    let mut sum = GreenSum::new(kept, input);
    for (block, incoming) in kept.blocks.iter().zip(transitions(kept, input.modes)) {
        if incoming.is_empty() {
            continue;
        }
        let to = block.basis.sector();
        let action = Action::on_block(&kept.space, hamiltonian, &block.basis, true)?;
        for channel in incoming {
            let source = &kept.blocks[channel.source];
            let from = source.basis.sector();
            for (&energy, state) in source.evals.iter().zip(&source.evecs) {
                let starts: Vec<_> = channel
                    .modes
                    .iter()
                    .filter_map(|&(a, mode)| {
                        let start = operator_start(&kept.space, mode, channel.add, from, to, state);
                        (slice_norm(&start) > 0.0).then_some((a, start))
                    })
                    .collect();
                let weight = (-kept.beta * (energy - kept.emin)).exp() / kept.z_kept;
                sum.add_state(&action, &opts, &starts, channel.add, energy, weight)?;
            }
        }
    }
    Ok(sum.finish(input.delta_iw.len()))
}
