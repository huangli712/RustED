//
// Project : RustED (风荷)
// File    : src/diagonalization/enumeration.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the thermal weights from the lowest eigenpairs: the states
//           enumerated by their Boltzmann weight and the spectrum found
//

use fir::complex::Complex;
use fir::parallel::Shard;

use crate::assembly::Action;
use crate::blocks::{BlockBasis, BlockDecomposition};
use crate::diagonalization::kept::PartialBlock;
use crate::diagonalization::lowest::LowestState;
use crate::diagonalization::retention::{RetentionRule, Tail};
use crate::error::Error;
use crate::hilbert::Space;
use crate::krylov::EigensolverOpts;
use crate::operators::Expr;

use crate::diagonalization::level::FALLBACKS;
use crate::diagonalization::retention::LEVEL;

use crate::diagonalization::lowest::search;
use crate::diagonalization::retention::omitted_weight;
use crate::vector::orthogonalize;

/// Thermal trace diagnostics on a retained set of eigenstates. The
/// omitted bound assumes each search found the lowest remaining level;
/// it is neither a residual nor a statistical error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalTruncation {
    /// Inverse temperature of this trace.
    pub beta: f64,
    /// Reference energy of the shifted Boltzmann weights.
    pub emin: f64,
    /// Shifted partition sum of the retained states.
    pub z_kept: f64,
    /// Conditional upper bound on omitted weight divided by `z_kept`.
    pub omitted_bound: f64,
    /// Number of retained states over all blocks.
    pub kept_states: usize,
    /// Whether the state limit stopped the underlying search.
    pub capped: bool,
}

/// The thermally relevant eigenpairs of a Hamiltonian on blocks,
/// found by `diagonalize_thermal`.
#[derive(Clone, Debug)]
pub struct ThermalSpectrum {
    /// The space.
    pub space: Space,

    /// The kept eigenpairs of every block, ascending in a block, none
    /// in a block without a kept state.
    pub blocks: Vec<PartialBlock>,

    /// The numerical options of the single-block searches.
    pub opts: EigensolverOpts,

    /// The inverse temperature.
    pub beta: f64,

    /// The lowest eigenvalue found, `E_ref`, the reference of the
    /// shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over `Z_K`: a conditional estimate, not a certificate, see
    /// `diagonalize_thermal`.
    pub bound: f64,

    /// The largest eigenvalue among the kept states.
    pub last: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left: false when every block is exhausted or the rule of the tail
    /// ended the enumeration.
    pub capped: bool,

    /// The blocks not reached before the global cutoff or state limit,
    /// each with its lowest probed eigenvalue.
    pub skipped: Vec<(usize, f64)>,

    pub(super) tails: Vec<Tail>,
}

impl ThermalSpectrum {
    /// Reweight both the retained states and the omitted tails at an
    /// inverse temperature already validated by the observable.
    pub(crate) fn truncation_at(&self, beta: f64) -> ThermalTruncation {
        let (z_kept, omitted_bound) = if beta == self.beta {
            (self.z_kept, self.bound)
        } else {
            let z = self
                .blocks
                .iter()
                .flat_map(|b| &b.evals)
                .map(|e| (-beta * (e - self.emin)).exp())
                .sum::<f64>();
            (z, omitted_weight(&self.tails, beta, self.emin) / z)
        };
        ThermalTruncation {
            beta,
            emin: self.emin,
            z_kept,
            omitted_bound,
            kept_states: self.blocks.iter().map(|b| b.evals.len()).sum(),
            capped: self.capped,
        }
    }

    /// `<O> = sum_n w_n <n|O|n> / Z_K` over the kept states, the weights
    /// `e^{-beta (E_n - E_ref)}`, by the action of `O` on the block
    /// through its transition table when it fits the budget, on the fly
    /// otherwise. The
    /// omitted states change the thermal average by at most
    /// `2 max_n |<n|O|n>| bound / (1 + bound)`, `n` over every state,
    /// under the premise of `diagonalize_thermal`.
    ///
    /// # Errors
    /// Returns the errors of `Expr::transitions`: among others
    /// `Error::InvalidInput` for an operator that leaves a block.
    pub fn expectation(&self, op: &Expr) -> Result<Complex, Error> {
        self.expectation_with_table(op, true)
    }

    /// `expectation` with the transition-table representation refused
    /// when `table` is false.
    ///
    /// # Errors
    /// Returns the errors of `expectation`.
    pub(super) fn expectation_with_table(&self, op: &Expr, table: bool) -> Result<Complex, Error> {
        let mut sum = Complex::ZERO;
        for block in &self.blocks {
            if block.evals.is_empty() {
                continue;
            }
            let action = Action::on_block_with_table(&self.space, op, &block.basis, false, table)?;
            for (energy, state) in block.evals.iter().zip(&block.evecs) {
                let weight = (-self.beta * (energy - self.emin)).exp();
                sum += action.quadratic(state)?.scale(weight);
            }
        }
        Ok(sum.scale(1.0 / self.z_kept))
    }
}

/// The blocks of the `held` bases, empty until a state is kept.
fn kept_blocks(held: &[(usize, &BlockBasis)]) -> Vec<PartialBlock> {
    held.iter()
        .map(|(_, basis)| PartialBlock {
            basis: (*basis).clone(),
            evals: Vec::new(),
            evecs: Vec::new(),
            residuals: Vec::new(),
            iterations: 0,
        })
        .collect()
}

/// A generic vector of the `dim` elements of the block `b`, orthogonal
/// to the `known` states: `starts(block, taken, dim, fallback)` is drawn
/// again at every fallback, a start vector that lies in the span of the
/// known states.
///
/// # Errors
/// Returns `Error::InvalidInput` when no such vector was drawn.
fn fresh_start(
    b: usize,
    known: &[Vec<Complex>],
    dim: usize,
    mut starts: impl FnMut(usize, usize, usize, usize) -> Vec<Complex>,
) -> Result<Vec<Complex>, Error> {
    let mut fallbacks = 0;
    let mut start = starts(b, known.len(), dim, fallbacks);
    while orthogonalize(&mut start, known) < 1e-8 {
        fallbacks += 1;
        if fallbacks == FALLBACKS {
            return Err(Error::InvalidInput(format!(
                "diagonalize_thermal: no generic vector orthogonal to the kept states of block {b}"
            )));
        }
        start = starts(b, known.len(), dim, fallbacks);
    }
    Ok(start)
}

/// Keep the state `low` in its `block`: its eigenvalue, its vector, its
/// residual and the products of its search.
fn record(block: &mut PartialBlock, low: LowestState) {
    block.evals.push(low.energy);
    block.evecs.push(low.state);
    block.residuals.push(low.residual);
    block.iterations += low.iterations;
}

/// `diagonalize_thermal` with the `starts` of the searches and the
/// transition-table representation refused when `table` is false:
/// `starts(block, taken, dim, fallback)` is a generic vector of `dim`
/// elements for the block `block` that holds `taken` kept states, made
/// orthogonal to them before the search; `fallback` counts the draws
/// before it, a start vector that lies in the span of the kept states
/// being drawn again.
///
/// # Errors
/// Returns the errors of `diagonalize_thermal`, and
/// `Error::InvalidInput` when no generic vector orthogonal to the kept
/// states can be drawn.
pub(super) fn enumerate(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    rule: &RetentionRule,
    plan: (&EigensolverOpts, Shard),
    table: bool,
    starts: &mut dyn FnMut(usize, usize, usize, usize) -> Vec<Complex>,
) -> Result<ThermalSpectrum, Error> {
    rule.check()?;
    BlockDecomposition::check(space, blocks, "diagonalize_thermal")?;
    let (opts, shard) = plan;
    let held: Vec<_> = blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| shard.holds(*b))
        .collect();
    let mut probes = Vec::with_capacity(held.len());
    let mut tails = Vec::with_capacity(held.len());
    for &(b, basis) in &held {
        let action = Action::on_block_with_table(space, h, basis, true, table)?;
        let low = search(&action, &[], starts(b, 0, action.dim(), 0), opts)?;
        tails.push(Tail {
            count: basis.len(),
            energy: low.energy,
        });
        probes.push(Some(low));
    }
    let emin = tails.iter().map(|t| t.energy).fold(f64::INFINITY, f64::min);
    if !emin.is_finite() {
        return Err(Error::InvalidInput(
            "diagonalize_thermal: the blocks hold no state".to_owned(),
        ));
    }
    let ground_blocks = tails
        .iter()
        .filter(|t| t.energy - emin <= LEVEL * (1.0 + emin.abs()))
        .count();
    if rule.max_states < ground_blocks {
        return Err(Error::InvalidInput(format!(
            "diagonalize_thermal: max_states {} cannot hold the {ground_blocks} blocks sharing the ground level",
            rule.max_states
        )));
    }

    let mut kept = kept_blocks(&held);
    let (mut z_kept, mut last, mut count) = (0.0, emin, 0usize);
    let mut active = None;
    let mut capped = false;
    while let Some((l, next)) = tails
        .iter()
        .enumerate()
        .filter(|(_, t)| t.count > 0)
        .min_by(|(_, a), (_, b)| a.energy.total_cmp(&b.energy))
        .map(|(l, t)| (l, t.energy))
    {
        if count != 0 && rule.settled(last, next, omitted_weight(&tails, rule.beta, emin), z_kept) {
            break;
        }
        if count == rule.max_states {
            capped = true;
            break;
        }
        let low = probes[l].take().ok_or_else(|| {
            Error::InvalidInput("diagonalize_thermal: missing block probe".to_owned())
        })?;
        let block = &mut kept[l];
        record(block, low);
        last = last.max(next);
        z_kept += (-rule.beta * (next - emin)).exp();
        count += 1;
        tails[l].count -= 1;
        // At the limit this block's last retained energy remains the
        // floor of its tail. It cannot establish a level boundary.
        if tails[l].count != 0 && count < rule.max_states {
            let (b, basis) = held[l];
            // Reuse the action on consecutive searches in the same block.
            // Never retain one Hamiltonian per block.
            let action = match active.take() {
                Some((index, action)) if index == l => action,
                _ => Action::on_block_with_table(space, h, basis, true, table)?,
            };
            let start = fresh_start(b, &block.evecs, basis.len(), &mut *starts)?;
            let low = search(&action, &block.evecs, start, opts)?;
            tails[l].energy = low.energy;
            probes[l] = Some(low);
            active = Some((l, action));
        }
    }
    let skipped = kept
        .iter()
        .enumerate()
        .filter(|(_, b)| b.evals.is_empty())
        .map(|(l, _)| (l, tails[l].energy))
        .collect();
    Ok(ThermalSpectrum {
        space: space.clone(),
        blocks: kept,
        opts: opts.clone(),
        beta: rule.beta,
        emin,
        z_kept,
        bound: omitted_weight(&tails, rule.beta, emin) / z_kept,
        last,
        capped,
        skipped,
        tails,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice::from_ref;

    use fir::linalg::DenseMat;
    use fir::parallel::Shard;

    use crate::blocks::Projection;
    use crate::diagonalization::{BlockSearchOpts, DiagonalizationOpts};
    use crate::hilbert::{Charge, Factor, FactorId, Sector, Spin};
    use crate::operators::{Elem, Term};

    use crate::dense::eigh;
    use crate::diagonalization::{diagonalize, diagonalize_thermal};
    use crate::testing::{
        against_replay, assert_close_within, fock_blocks, held_of, hubbard, kept, replay,
        sharded_chain, spectra,
    };

    /// A space of `n` fermionic modes.
    fn modes(n: usize) -> Space {
        Space::new(
            (0..n)
                .map(|site| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin: Spin::Up,
                })
                .collect(),
        )
        .expect("Space::new")
    }

    /// The diagonal Hamiltonian `sum_i levels[i] n_i`.
    fn diagonal(levels: &[f64]) -> Expr {
        Expr::from_terms(
            levels
                .iter()
                .enumerate()
                .map(|(i, level)| {
                    Term::new(Complex::from(*level), vec![Elem::Number(FactorId::new(i))])
                })
                .collect(),
        )
    }

    /// The Fock block of the fermion number `n` of the `space`.
    fn charged(space: &Space, n: usize) -> BlockBasis {
        BlockBasis::Fock(Sector::new(space, &[Charge::NFermion(n)]).expect("sector"))
    }

    #[test]
    fn a_cap_keeps_the_global_lowest_states_in_either_block_order() {
        let space = modes(2);
        let opts = EigensolverOpts::default();
        for (levels, expected) in [([1., 0.0625], vec![0.]), ([-2., 5.], vec![-2., 0.])] {
            let h = diagonal(&levels);
            for order in [[1, 0], [0, 1]] {
                let blocks = order.map(|n| charged(&space, n));
                let found =
                    diagonalize_thermal(&h, &space, &blocks, 1., 1e-9, expected.len(), &opts)
                        .expect("a cap on a non-degenerate level");
                let mut energies: Vec<_> = found
                    .blocks
                    .iter()
                    .flat_map(|b| b.evals.iter().copied())
                    .collect();
                energies.sort_by(f64::total_cmp);
                assert_close_within("lowest states", &energies, &expected, 1e-13);
                assert!(found.capped);
                assert!((found.emin - energies[0]).abs() <= 1e-13);
            }
        }
    }

    #[test]
    fn a_cap_inside_a_degenerate_level_is_not_a_cutoff_stop() {
        let space = modes(3);
        let blocks = [charged(&space, 1)];
        let found = diagonalize_thermal(
            &Expr::default(),
            &space,
            &blocks,
            1.0,
            0.9,
            2,
            &Default::default(),
        )
        .expect("two out of three partners");
        assert_eq!(kept(&found), 2);
        assert_eq!(found.bound, 0.5);
        assert!(found.capped);
    }

    #[test]
    fn zero_cutoff_never_discards_an_underflowed_intermediate_state() {
        let space = modes(1);
        let blocks = fock_blocks(&space);
        let h = diagonal(&[1.0]);
        let solve = |limit| {
            diagonalize_thermal(&h, &space, &blocks, 800.0, 0.0, limit, &Default::default())
                .expect("cold trace")
        };
        let all = solve(2);
        assert_eq!(kept(&all), 2);
        assert!(!all.capped);
        let one = solve(1);
        assert_eq!(kept(&one), 1);
        assert!(one.capped);
        assert_eq!(one.truncation_at(0.0).omitted_bound, 1.0);
    }

    #[test]
    fn the_cutoff_bounds_the_sum_of_all_omitted_blocks() {
        let space = Space::new(
            [Spin::Up, Spin::Down]
                .map(|spin| Factor::Fermion {
                    site: 0,
                    orbital: 0,
                    spin,
                })
                .to_vec(),
        )
        .expect("space");
        let blocks = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(up, down)| {
            BlockBasis::Fock(
                Sector::new(&space, &[Charge::NUp(up), Charge::NDown(down)]).expect("sector"),
            )
        });
        let h = diagonal(&[1., 1.]);
        let cutoff = 1e-9;
        let found = diagonalize_thermal(&h, &space, &blocks, 21., cutoff, 4, &Default::default())
            .expect("thermal");
        let exact = (1. + (-21.0f64).exp()).powi(2);
        assert!(!found.capped);
        assert!(found.bound <= cutoff, "{}", found.bound);
        assert!(exact - found.z_kept <= found.bound * found.z_kept + 1e-15);
        let hot = found.truncation_at(0.0);
        assert_eq!(hot.kept_states, 3);
        assert_eq!(hot.z_kept, 3.0);
        assert_eq!(hot.omitted_bound, 1.0 / 3.0);
    }

    /// `last` is the largest eigenvalue among the kept states, whatever
    /// the order of the blocks: a block listed last that keeps low states
    /// does not make it the energy of the state kept last.
    #[test]
    fn the_last_eigenvalue_is_the_largest_one_kept() {
        let space = modes(2);
        let h = diagonal(&[0.0, 6.0]);
        let blocks = [charged(&space, 1), charged(&space, 2), charged(&space, 0)];
        let found = diagonalize_thermal(
            &h,
            &space,
            &blocks,
            1.0,
            1e-6,
            10,
            &EigensolverOpts::default(),
        )
        .expect("enumerated");
        assert_eq!(kept(&found), 4);
        assert!(
            (found.last - 6.0).abs() < 1e-12,
            "the largest kept eigenvalue is 6, got {}",
            found.last
        );
    }

    /// Two Hubbard dimers without a bond between them, on the modes
    /// `(site, spin)`.
    fn two_dimers(t: f64, u: f64) -> (Space, Expr) {
        let factors: Vec<Factor> = (0..4)
            .flat_map(|site| {
                [Spin::Up, Spin::Down].map(move |spin| Factor::Fermion {
                    site,
                    orbital: 0,
                    spin,
                })
            })
            .collect();
        let space = Space::new(factors).expect("Space::new");
        let mut terms = Vec::new();
        for (a, b) in [(0usize, 2), (1, 3), (4, 6), (5, 7)] {
            for (x, y) in [(a, b), (b, a)] {
                terms.push(Term::new(
                    Complex::from(t),
                    vec![
                        Elem::Create(FactorId::new(x)),
                        Elem::Annihilate(FactorId::new(y)),
                    ],
                ));
            }
        }
        for a in [0usize, 2, 4, 6] {
            terms.push(Term::new(
                Complex::from(u),
                vec![
                    Elem::Number(FactorId::new(a)),
                    Elem::Number(FactorId::new(a + 1)),
                ],
            ));
        }
        (space, Expr::from_terms(terms))
    }

    /// The levels of a block come one by one, each the lowest one of the
    /// complement of those kept before: `diag(1, 2, 3)` is enumerated as
    /// `1, 2, 3`, the last search in a complement of dimension one, and
    /// a negative level in the complement is no obstacle.
    #[test]
    fn the_levels_of_a_block_come_one_by_one() {
        let space = modes(3);
        let blocks = vec![charged(&space, 1)];
        let opts = EigensolverOpts::default();
        for levels in [[1.0, 2.0, 3.0], [-2.0, -1.0, 3.0]] {
            let h = diagonal(&levels);
            let found =
                diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
            let kept = &found.blocks[0];
            assert_eq!(kept.evals.len(), 3);
            for (k, &level) in levels.iter().enumerate() {
                let missed = (kept.evals[k] - level).abs();
                assert!(missed <= 1e-12, "state {k}: {missed}");
            }
            assert!(!found.capped);
            assert!(found.skipped.is_empty());
            // at infinite temperature every weight is one
            assert_eq!((found.bound, found.z_kept), (0.0, 3.0));
            for (got, expected) in [(found.emin, levels[0]), (found.last, levels[2])] {
                assert!((got - expected).abs() <= 1e-12, "{got} against {expected}");
            }
        }
    }

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the partners of every level kept come one by one, as many
    /// as the dense spectrum holds.
    #[test]
    fn the_partners_of_an_excited_level_are_all_taken() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = EigensolverOpts::default();
        let found =
            diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts).expect("thermal");
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, beta, cutoff, limit).expect("replay");
        let worst = against_replay(&found, &dense, &replay);
        assert!(worst <= 1e-9, "{worst}");
        // A cutoff can stop only between levels. Only a hard cap may
        // split the final level.
        let kept = &found.blocks[0].evals;
        let mut complete = 0;
        let mut start = 0;
        while start < kept.len() {
            let mut end = start + 1;
            while end < kept.len() && kept[end] - kept[start] <= 1e-8 {
                end += 1;
            }
            if end < kept.len() || !found.capped {
                let partners = dense[0]
                    .iter()
                    .filter(|e| (**e - kept[start]).abs() <= 1e-8)
                    .count();
                assert_eq!(end - start, partners, "the level {}", kept[start]);
                if kept[start] > kept[0] + 1e-6 && end - start >= 2 {
                    complete += 1;
                }
            }
            start = end;
        }
        // an excited level is held with its partners
        assert!(complete >= 1, "{kept:?}");
    }

    /// At infinite temperature every weight is one: the rule of the tail
    /// never ends the enumeration, a small model is exhausted with no
    /// bound, and a limit cuts the block it reaches.
    #[test]
    fn at_infinite_temperature_only_the_limit_ends_the_enumeration() {
        let opts = EigensolverOpts::default();
        // the atom: every block is exhausted
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 4, &opts).expect("thermal");
        assert_eq!(kept(&found), 4);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
        // the dimer under a limit of three states
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found = diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 3, &opts).expect("thermal");
        assert!(found.capped);
        assert_eq!(kept(&found), 3);
        let per_block: Vec<usize> = found.blocks.iter().map(|b| b.evals.len()).collect();
        // The two-particle ground state and the one-particle doublet.
        assert_eq!(per_block, vec![0, 2, 1, 0, 0]);
        // `1 + (4 - 2) + (6 - 1) + 4 + 1` omitted states over three kept ones
        assert!((found.bound - 13.0 / 3.0).abs() <= 1e-12, "{}", found.bound);
        let dense = spectra(&h, &space, &blocks);
        let replay = replay(&dense, 0.0, 1e-6, 3).expect("replay");
        against_replay(&found, &dense, &replay);
    }

    /// A cap must accommodate all blocks sharing the ground level.
    #[test]
    fn two_blocks_at_the_same_energy_need_two_states() {
        let space = modes(2);
        // `E(N = 0) = E(N = 2) = 0`
        let h = Expr::from_terms(vec![
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(0))]),
            Term::new(Complex::from(-1.0), vec![Elem::Number(FactorId::new(1))]),
            Term::new(
                Complex::from(2.0),
                vec![
                    Elem::Number(FactorId::new(0)),
                    Elem::Number(FactorId::new(1)),
                ],
            ),
        ]);
        let blocks = vec![charged(&space, 0), charged(&space, 2)];
        let opts = EigensolverOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts);
        assert!(matches!(found, Err(Error::InvalidInput(_))), "{found:?}");
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 2, &opts).expect("thermal");
        assert_eq!(kept(&found), 2);
        assert!(!found.capped);
        assert_eq!(found.bound, 0.0);
    }

    /// A block whose weight underflows is skipped as a whole, whatever
    /// its place: it takes no state of the limit.
    #[test]
    fn a_block_whose_weight_underflows_is_skipped() {
        let space = modes(1);
        let h = diagonal(&[1000.0]);
        // by the index of the blocks: the level `1000` first, the empty state then
        let blocks = vec![charged(&space, 1), charged(&space, 0)];
        let opts = EigensolverOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, 1.0, 1e-6, 1, &opts).expect("thermal");
        assert_eq!(found.skipped, vec![(0, 1000.0)]);
        assert_eq!(kept(&found), 1);
        assert!(!found.capped);
        let got = (found.emin, found.last, found.z_kept, found.bound);
        assert_eq!(got, (0.0, 0.0, 1.0, 0.0));
    }

    /// The limitation the bound rests on: a start vector orthogonal to a
    /// state keeps the search from finding it when the search ends
    /// before the space is complete, and the lowest state of the
    /// complement passes for the lowest one. `bound` is no certificate.
    #[test]
    fn a_state_orthogonal_to_the_starts_is_not_found() {
        // the one-particle block of 22 modes, `diag(0, 1, 50, 51, .., 69)`
        let space = modes(22);
        let mut levels = vec![0.0, 1.0];
        levels.extend((50..70).map(f64::from));
        let h = diagonal(&levels);
        let blocks = vec![charged(&space, 1)];
        let sector = blocks[0].sector();
        let dense = h.assemble(&space, sector, sector, 0.0).expect("assemble");
        // the ground state and the component on it of a fixed generic vector
        let (_, vectors) = eigh(&dense).expect("eigh");
        let ground: Vec<Complex> = (0..22).map(|i| vectors.get(i, 0)).collect();
        let generic: Vec<Complex> = (0..22).map(|i| Complex::new(i as f64 + 1.0, 0.5)).collect();
        let overlap: Complex = ground
            .iter()
            .zip(&generic)
            .map(|(g, r)| g.conj() * *r)
            .sum();
        // twenty iterations of a block of 22 states: the search ends before the space is complete
        let opts = EigensolverOpts {
            max_basis: 20,
            ..EigensolverOpts::default()
        };
        let rule = RetentionRule {
            beta: 5.0,
            cutoff: 1e-6,
            max_states: 1,
        };
        let found = enumerate(
            &h,
            &space,
            &blocks,
            &rule,
            (&opts, Shard::whole()),
            true,
            &mut |_, _, _, _| {
                generic
                    .iter()
                    .zip(&ground)
                    .map(|(r, g)| *r - *g * overlap)
                    .collect()
            },
        )
        .expect("thermal");
        assert!((found.emin - 1.0).abs() <= 1e-8, "{}", found.emin);
        assert!(found.blocks[0].evals.iter().all(|e| *e > 0.5));
    }

    /// A `beta` that is not finite and non-negative, a `cutoff` outside
    /// `[0, 1)` and no state allowed are refused; a block of a dense
    /// transform is taken, the identity giving the Fock sector.
    #[test]
    fn the_thermal_enumeration_refuses_what_it_cannot_take() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let opts = EigensolverOpts::default();
        for (beta, cutoff, max_states) in [
            (-1.0, 1e-6, 8),
            (f64::NAN, 1e-6, 8),
            (5.0, 1.0, 8),
            (5.0, -1e-6, 8),
            (5.0, f64::INFINITY, 8),
            (5.0, 1e-6, 0),
        ] {
            assert!(
                diagonalize_thermal(&h, &space, &blocks, beta, cutoff, max_states, &opts).is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        // the identity projection is a block of a dense transform: the
        // enumeration of the Fock sector, by another path
        let sector = Sector::new(&space, &[Charge::NFermion(2)]).expect("sector");
        let projection =
            Projection::new(sector.clone(), DenseMat::identity(6)).expect("projection");
        let projected = vec![BlockBasis::Projected(projection)];
        let through =
            diagonalize_thermal(&h, &space, &projected, 5.0, 1e-6, 8, &opts).expect("thermal");
        let fock = vec![BlockBasis::Fock(sector)];
        let fock = diagonalize_thermal(&h, &space, &fock, 5.0, 1e-6, 8, &opts).expect("thermal");
        assert_close_within(
            "the identity projection",
            &through.blocks[0].evals,
            &fock.blocks[0].evals,
            1e-10,
        );
        // blocks without a state
        let found = diagonalize_thermal(&h, &space, &[], 5.0, 1e-6, 8, &opts);
        assert!(found.is_err());
    }

    /// Compare every retained level against the sorted dense trace, then
    /// check the bound independently and repeat in reverse block order.
    #[test]
    fn the_states_above_the_cutoff_come_in_any_order() {
        let limit = 64;
        let opts = EigensolverOpts::default();
        for (sites, t, u, mu) in [(1, 0.0, 4.0, 2.0), (2, 0.5, 1.0, 0.0), (3, 1.0, 4.0, 2.0)] {
            let (space, h) = hubbard(sites, t, u, mu);
            let blocks = fock_blocks(&space);
            let dense = spectra(&h, &space, &blocks);
            let emin = dense
                .iter()
                .map(|levels| &levels[0])
                .copied()
                .fold(f64::INFINITY, f64::min);
            let level = |a: f64, b: f64| (b - a).abs() <= 1e-8 * (1.0 + b.abs());
            // the inverse temperature of the second pass: the largest
            // of four at which `Z_0` is well above its largest term
            let weights = |beta: f64| -> Vec<f64> {
                dense
                    .iter()
                    .map(|levels| (-beta * (levels[0] - emin)).exp())
                    .collect()
            };
            let beta2 = [2.0, 1.0, 0.5, 0.25]
                .into_iter()
                .find(|&beta| {
                    let lowest = weights(beta);
                    let z0: f64 = lowest.iter().sum();
                    z0 >= 1.5 * lowest.iter().copied().fold(0.0, f64::max)
                })
                .expect("an inverse temperature of blocks of one weight");
            let lowest = weights(beta2);
            let z0: f64 = lowest.iter().sum();
            let top = lowest.iter().copied().fold(0.0, f64::max);
            // the heaviest level above the lowest of its block
            let weight = |e: f64| (-beta2 * (e - emin)).exp();
            let heaviest = dense
                .iter()
                .flat_map(|levels| {
                    levels[1..]
                        .iter()
                        .copied()
                        .filter(|e| !level(levels[0], *e))
                })
                .map(weight)
                .fold(0.0, f64::max);
            // the cutoff of the second pass: `1e-3` for the atom, whose
            // levels are single or degenerate with the lowest; else one
            // that lies between the heaviest level over `Z_0` and over
            // its largest term, left out by the sum and kept by the
            // largest term
            let split = if heaviest > 0.0 {
                heaviest * (1.0 / z0 + 1.0 / top) / 2.0
            } else {
                1e-3
            };
            for (beta, cutoff) in [(20.0, 1e-6), (beta2, split)] {
                let found = diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts)
                    .expect("by weight");
                assert!(!found.capped, "{sites} sites, beta {beta}");
                let exact = replay(&dense, beta, cutoff, limit).expect("dense replay");
                assert!(against_replay(&found, &dense, &exact) <= 1e-10);
                let weight = |e: f64| (-beta * (e - emin)).exp();
                let mut omitted = 0.0;
                let mut owed = 0.0;
                for (b, levels) in dense.iter().enumerate() {
                    let kept = found.blocks[b].evals.len();
                    assert_close_within(
                        "the kept energies",
                        &found.blocks[b].evals,
                        &levels[..kept],
                        1e-10,
                    );
                    let expect = levels
                        .iter()
                        .take_while(|&&e| e <= found.last || level(e, found.last))
                        .count();
                    assert_eq!(kept, expect, "{sites} sites, beta {beta}, block {b}");
                    omitted += levels[kept..].iter().map(|e| weight(*e)).sum::<f64>();
                    // a block without a kept state owes its whole
                    // weight, one ended by the rule the states left in
                    // it at the weight of the one found
                    owed += match kept {
                        0 => levels.len() as f64 * weight(levels[0]),
                        k if k < levels.len() => (levels.len() - k) as f64 * weight(levels[k]),
                        _ => 0.0,
                    };
                }
                assert!(
                    omitted <= owed * (1.0 + 1e-9),
                    "{sites} sites, beta {beta}: {omitted} omitted, {owed} owed"
                );
                if owed > 0.0 {
                    assert!(
                        (found.bound * found.z_kept / owed - 1.0).abs() <= 1e-9,
                        "{sites} sites, beta {beta}: {} owed against {owed}",
                        found.bound * found.z_kept
                    );
                } else {
                    // nothing is left out
                    assert_eq!(found.bound, 0.0, "{sites} sites, beta {beta}");
                }
                // the blocks without a kept state, in their order
                assert_eq!(
                    found.skipped.iter().map(|&(b, _)| b).collect::<Vec<_>>(),
                    (0..blocks.len())
                        .filter(|&b| found.blocks[b].evals.is_empty())
                        .collect::<Vec<_>>(),
                    "{sites} sites, beta {beta}"
                );
                assert!(
                    found.bound <= cutoff,
                    "{sites} sites, beta {beta}: {}",
                    found.bound
                );
                // the blocks in the opposite order keep the same states
                let mut reversed = blocks.clone();
                reversed.reverse();
                let other = diagonalize_thermal(&h, &space, &reversed, beta, cutoff, limit, &opts)
                    .expect("by weight");
                let last = blocks.len() - 1;
                for (b, block) in found.blocks.iter().enumerate() {
                    assert_close_within(
                        "the opposite order",
                        &block.evals,
                        &other.blocks[last - b].evals,
                        1e-10,
                    );
                }
                assert_eq!(other.capped, found.capped, "{sites} sites");
                assert!(
                    (other.z_kept / found.z_kept - 1.0).abs() <= 1e-12,
                    "{sites} sites: {} against {}",
                    other.z_kept,
                    found.z_kept
                );
                assert!(
                    (other.bound - found.bound).abs() <= 1e-9 * found.bound,
                    "{sites} sites: {} against {}",
                    other.bound,
                    found.bound
                );
            }
        }
    }

    /// A block whose whole weight is negligible keeps no state: the
    /// blocks that carry weight are the blocks that keep one. Without
    /// the rule that leaves a block out as a whole the states kept are
    /// the same, and only `skipped` tells.
    #[test]
    fn a_block_of_negligible_weight_keeps_no_state() {
        let (beta, cutoff, limit) = (20.0, 1e-6, 64);
        let (space, h) = hubbard(3, 1.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let dense = spectra(&h, &space, &blocks);
        let emin = dense
            .iter()
            .map(|levels| &levels[0])
            .copied()
            .fold(f64::INFINITY, f64::min);
        let weight = |e: f64| (-beta * (e - emin)).exp();
        let z0: f64 = dense.iter().map(|levels| weight(levels[0])).sum();
        // what a block left out as a whole may owe
        let share = cutoff * z0 / dense.len() as f64;
        let carried = dense
            .iter()
            .filter(|levels| levels.len() as f64 * weight(levels[0]) > share)
            .count();
        let found = diagonalize_thermal(
            &h,
            &space,
            &blocks,
            beta,
            cutoff,
            limit,
            &EigensolverOpts::default(),
        )
        .expect("by weight");
        assert!(!found.capped);
        assert!(carried < dense.len(), "no block is left out");
        let entered = found.blocks.len() - found.skipped.len();
        assert_eq!(
            entered, carried,
            "the blocks that keep a state against those that carry weight"
        );
    }

    /// The limit leaves out the states of the least weight, whatever
    /// the block they lie in: at infinite temperature one state kept
    /// out of the sixteen of the dimer owes the other fifteen. The
    /// lowest state of all is kept under a cutoff no state is above.
    #[test]
    fn the_limit_leaves_out_the_least_weight() {
        let opts = EigensolverOpts::default();
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let found =
            diagonalize_thermal(&h, &space, &blocks, 0.0, 1e-6, 1, &opts).expect("by weight");
        assert_eq!(kept(&found), 1);
        assert!(found.capped);
        // fifteen states of weight one over the one kept
        assert!((found.bound - 15.0).abs() <= 1e-12, "{}", found.bound);
        assert_eq!(found.skipped.len(), blocks.len() - 1);
        // the state kept is the ground state, in its block
        let dense = spectra(&h, &space, &blocks);
        let ground = dense
            .iter()
            .flatten()
            .copied()
            .fold(f64::INFINITY, f64::min);
        for block in &found.blocks {
            for energy in &block.evals {
                assert!(
                    (energy - ground).abs() <= 1e-12,
                    "{energy} against {ground}"
                );
            }
        }
        // The two partners at -0.5 together exceed the cutoff relative
        // to the ground state. The first complete level above them need
        // not be retained.
        let found =
            diagonalize_thermal(&h, &space, &blocks, 5.0, 0.9, 64, &opts).expect("by weight");
        assert_eq!(kept(&found), 3);
        assert!(!found.capped);
        assert!((found.emin - ground).abs() <= 1e-12);
        let z = 1.0 + 2.0 * (-5.0 * (-0.5 - ground)).exp();
        assert!((found.z_kept - z).abs() <= 1e-12);
        assert!((found.last + 0.5).abs() <= 1e-12);
        assert!(found.bound > 0. && found.bound <= 0.9);
        let exact = replay(&dense, 5.0, 0.9, 64).expect("dense replay");
        assert!(against_replay(&found, &dense, &exact) <= 1e-12);
        // the partner of a kept state comes with it: the atom at
        // `beta = 2`, its ground level a doublet under a cutoff above
        // every normalized weight, owes the two blocks of one state
        let (space, h) = hubbard(1, 0.0, 4.0, 2.0);
        let blocks = fock_blocks(&space);
        let found =
            diagonalize_thermal(&h, &space, &blocks, 2.0, 0.99, 64, &opts).expect("by weight");
        assert_eq!(kept(&found), 2);
        assert!(!found.capped);
        let dense = spectra(&h, &space, &blocks);
        assert_close_within("the doublet", &found.blocks[1].evals, &dense[1][..2], 1e-10);
        assert_eq!(found.skipped.len(), blocks.len() - 1);
        let owed = 2.0 * (-2.0 * (dense[0][0] - dense[1][0])).exp();
        assert!((found.z_kept - 2.0).abs() <= 1e-12);
        assert!((found.bound * found.z_kept / owed - 1.0).abs() <= 1e-12);
    }

    /// A block that holds two identical dimers has degenerate excited
    /// levels: the states of a level are of one weight, so the rule of
    /// the weight keeps a level with every partner, as the dense
    /// spectrum holds them.
    #[test]
    fn the_partners_of_a_level_come_with_it_by_weight() {
        let (space, h) = two_dimers(0.5, 3.0);
        let blocks = vec![charged(&space, 2)];
        let (beta, cutoff, limit) = (3.0, 1e-4, 64);
        let opts = EigensolverOpts::default();
        let found = diagonalize_thermal(&h, &space, &blocks, beta, cutoff, limit, &opts)
            .expect("by weight");
        let dense = spectra(&h, &space, &blocks);
        let kept = &found.blocks[0].evals;
        let mut doublets = 0;
        let mut start = 0;
        while start < kept.len() {
            let mut end = start + 1;
            while end < kept.len() && kept[end] - kept[start] <= 1e-8 {
                end += 1;
            }
            let partners = dense[0]
                .iter()
                .filter(|e| (**e - kept[start]).abs() <= 1e-8)
                .count();
            assert_eq!(end - start, partners, "the level {}", kept[start]);
            if kept[start] > kept[0] + 1e-6 && end - start >= 2 {
                doublets += 1;
            }
            start = end;
        }
        // an excited level is held with its partners
        assert!(doublets >= 1, "{kept:?}");
    }

    /// A `beta` that is not finite and non-negative, a `cutoff` outside
    /// `[0, 1)`, no state allowed and no block are refused. A shard
    /// enumerates the blocks it holds alone: as a list of their own.
    #[test]
    fn the_enumeration_by_weight_refuses_what_it_cannot_take() {
        let (space, h, blocks) = sharded_chain();
        for (beta, cutoff, max_states) in [
            (-1.0, 1e-6, 8),
            (f64::NAN, 1e-6, 8),
            (5.0, 1.0, 8),
            (5.0, -1e-6, 8),
            (5.0, f64::INFINITY, 8),
            (5.0, 1e-6, 0),
        ] {
            assert!(
                diagonalize_thermal(
                    &h,
                    &space,
                    &blocks,
                    beta,
                    cutoff,
                    max_states,
                    &EigensolverOpts::default()
                )
                .is_err(),
                "beta {beta}, cutoff {cutoff}, max_states {max_states}"
            );
        }
        assert!(
            diagonalize_thermal(&h, &space, &[], 5.0, 1e-6, 8, &EigensolverOpts::default())
                .is_err()
        );
        // the shard 1 of 2 holds the blocks of 66 and 495 states
        let held = held_of(blocks.len(), 1, 2);
        let alone: Vec<BlockBasis> = held.iter().map(|&b| blocks[b].clone()).collect();
        let whole = diagonalize_thermal(
            &h,
            &space,
            &alone,
            5.0,
            1e-8,
            6,
            &EigensolverOpts::default(),
        )
        .expect("the list");
        let part = BlockSearchOpts {
            eigensolver: &EigensolverOpts::default(),
            shard: Shard::new(1, 2),
        }
        .search_thermal(&h, &space, &blocks, 5.0, 1e-8, 6)
        .expect("the shard");
        assert_eq!(part.blocks.len(), held.len());
        for (one, other) in part.blocks.iter().zip(&whole.blocks) {
            assert_eq!(one.basis, other.basis);
            assert_close_within("the shard", &one.evals, &other.evals, 1e-10);
        }
        assert_eq!(part.capped, whole.capped);
        assert!((part.emin - whole.emin).abs() <= 1e-12);
        assert!((part.z_kept / whole.z_kept - 1.0).abs() <= 1e-12);
        assert!(
            (part.bound / whole.bound - 1.0).abs() <= 1e-9,
            "{} against {}",
            part.bound,
            whole.bound
        );
        for (l, _) in &part.skipped {
            assert!(*l < part.blocks.len(), "the skipped block {l}");
        }
    }

    /// The shards of the thermal enumeration count the blocks of the
    /// shard alone: on the same sectors, for one, two, three and five
    /// shards, the lowest eigenvalue met over all the shards is that of
    /// the call without shards, every state a shard keeps is an
    /// eigenvalue of the dense spectrum of its block, the result holds
    /// the blocks of the shard and `skipped` points into them; a shard
    /// that holds no state is refused as a list of empty blocks is.
    #[test]
    fn the_shards_of_the_thermal_enumeration_count_their_blocks_alone() {
        let (space, h, blocks) = sharded_chain();
        let opts = EigensolverOpts::default();
        let whole = diagonalize_thermal(&h, &space, &blocks, 5.0, 1e-8, 6, &opts).expect("whole");
        let dense: Vec<Vec<f64>> = blocks
            .iter()
            .map(|basis| {
                let found =
                    diagonalize(&h, &space, from_ref(basis), &DiagonalizationOpts::default())
                        .expect("dense");
                found.blocks()[0].evals.clone()
            })
            .collect();
        let mut kept = 0usize;
        for count in [1usize, 2, 3, 5] {
            let mut emin = f64::INFINITY;
            for index in 0..count {
                let held = held_of(blocks.len(), index, count);
                let what = format!("the shard {index} of {count}");
                let found = BlockSearchOpts {
                    eigensolver: &opts,
                    shard: Shard::new(index, count),
                }
                .search_thermal(&h, &space, &blocks, 5.0, 1e-8, 6);
                if held.is_empty() {
                    match found {
                        Err(Error::InvalidInput(message)) => {
                            assert!(message.contains("hold no state"), "{what}: {message}")
                        }
                        other => panic!("{what}: {other:?}"),
                    }
                    continue;
                }
                let part = found.expect("part");
                assert_eq!(part.blocks.len(), held.len(), "{what}");
                for (one, &b) in part.blocks.iter().zip(&held) {
                    assert_eq!(one.basis, blocks[b], "{what}");
                    assert_eq!(one.evals.len(), one.evecs.len(), "{what}, the block {b}");
                    for e in &one.evals {
                        kept += 1;
                        assert!(
                            dense[b]
                                .iter()
                                .any(|&d| (e - d).abs() <= 1e-10 * (1.0 + d.abs())),
                            "{what}, the block {b}: the eigenvalue {e} is not in the dense spectrum"
                        );
                    }
                }
                for (l, _) in &part.skipped {
                    assert!(*l < part.blocks.len(), "{what}: the skipped block {l}");
                }
                emin = emin.min(part.emin);
            }
            assert!(
                (emin - whole.emin).abs() <= 1e-10,
                "{count} shards: {emin} against {}",
                whole.emin
            );
        }
        assert!(kept > 0);
    }
}
