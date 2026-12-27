//
// Project : RustED (风荷)
// File    : src/symmetry/sun_highest.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the engine of the orbital SU(N): the highest weights and the
//           irreducible bases of a sector
//

use std::collections::BTreeMap;

use fir::complex::Complex;
use fir::linalg::DenseMat;

use crate::dense::MatrixExt;
use crate::error::Error;
use crate::hilbert::{Factor, FactorId, Sector, Space, State};
use crate::operators::{Elem, Expr, Term};

use crate::budget::DENSE_BUDGET;

use crate::assembly::to_dense;
use crate::budget::{dense, ensure};
use crate::dense::eigh;

/// The amplitudes whose squared norm falls below this fraction of the
/// squared norm of the vector they are the remainder of are rounding.
const LEFT: f64 = 1e-12;

/// An orbital of the SU(N) symmetry: the orbitals cover every fermion
/// mode of the space, a spinful one by its two modes, a spinless one by
/// its one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuNOrbital {
    /// The spin-up and the spin-down `FactorId` of a spinful orbital.
    Spinful(FactorId, FactorId),

    /// The `FactorId` of a spinless orbital.
    Spinless(FactorId),
}

/// A member `|lambda, w>` of an irreducible basis of the orbital SU(N):
/// the highest weight `lambda` of the representation and the weight
/// `w` of the member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuNMember {
    /// The highest weight `lambda = (lambda_1, ..., lambda_N)`, by
    /// descending components.
    pub lambda: Vec<usize>,

    /// The weight `w = (n_1, ..., n_N)`: the numbers of fermions of
    /// every orbital.
    pub weight: Vec<usize>,
}

/// The irreducible bases of one sector.
#[derive(Clone, Debug)]
pub(super) struct HighestWeightBlock {
    /// The sector.
    pub(super) from: Sector,

    /// The member of every column of every basis, the bases by
    /// ascending highest weight, the members of a basis by ascending
    /// weight.
    pub(super) members: Vec<SuNMember>,

    /// The first member of every basis in `members`, then the end.
    pub(super) starts: Vec<usize>,

    /// The transform of every basis: the columns are its members in
    /// the Fock basis of the sector.
    pub(super) transforms: Vec<DenseMat>,

    /// The highest weight of every basis.
    pub(super) highest: Vec<Vec<usize>>,
}

impl HighestWeightBlock {
    /// The irreducible bases of the `sector`, the sector number `k`.
    ///
    /// # Errors
    ///
    /// Returns `Error::CapacityExceeded` when the generators and the working
    /// matrices do not fit the budget, the errors of `dense_of` and of `eigh`,
    /// and `Error::InvalidInput` for a weight whose kernel is not one-
    /// dimensional, for a basis whose number of members misses the Weyl
    /// formula and for bases that do not hold the sector.
    pub(super) fn build(
        space: &Space,
        modes: &[Vec<FactorId>],
        sector: &Sector,
        k: usize,
    ) -> Result<HighestWeightBlock, Error> {
        let refuse = |what: String| Error::InvalidInput(format!("SuN::new: {what}"));
        let (n, d) = (modes.len(), sector.len());
        // the generators and the working matrices against the budget
        ensure(dense(d, d, n * n + 4), DENSE_BUDGET)?;
        // the rows of every weight, the weights in lexicographic order
        let mut rows: BTreeMap<Vec<usize>, Vec<usize>> = BTreeMap::new();
        for row in 0..d {
            rows.entry(weight(modes, space, sector.state(row)))
                .or_default()
                .push(row);
        }
        // the raising operators `E_ab` and the lowering ones `E_ba` of
        // `a < b`, the closure of the sector checked with them
        let mut raising: Vec<DenseMat> = Vec::new();
        let mut lowering: Vec<DenseMat> = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let dense_of = |x: usize, y: usize| -> Result<DenseMat, Error> {
                    generator(modes, x, y)
                        .transitions(space, sector, sector, 0.0)
                        .map(|table| to_dense(&table, d, d))
                        .map_err(|found| match found {
                            Error::InvalidInput(what) => refuse(format!(
                                "the sector {k} is not closed under the generators: {what}"
                            )),
                            other => other,
                        })
                };
                raising.push(dense_of(a, b)?);
                lowering.push(dense_of(b, a)?);
            }
        }
        // the kernel of `M = sum_{a < b} E_ba E_ab` on every weight:
        // the highest weight states, by ascending weight
        let mut highest: Vec<(Vec<usize>, DenseMat)> = Vec::new();
        for (w, rows) in &rows {
            let size = rows.len();
            let mut m = DenseMat::zeros(size);
            for (raise, lower) in raising.iter().zip(&lowering) {
                // the raising on the columns of the weight, then the
                // lowering back into it
                let mut columns = DenseMat::zeros_shape(d, size);
                for (j, &row) in rows.iter().enumerate() {
                    for target in 0..d {
                        columns.set(target, j, raise.get(target, row));
                    }
                }
                let back = lower.matmul(&columns);
                for (j, _) in rows.iter().enumerate() {
                    for (i, &target) in rows.iter().enumerate() {
                        m.add_to(i, j, back.get(target, j));
                    }
                }
            }
            let (values, vectors) = eigh(&m)?;
            let top = values.iter().copied().fold(1.0_f64, f64::max);
            let kernel: Vec<usize> = (0..size).filter(|&i| values[i] <= LEFT * top).collect();
            match kernel.as_slice() {
                [] => {}
                [single] => {
                    let mut vector = DenseMat::zeros_shape(d, 1);
                    for (i, &row) in rows.iter().enumerate() {
                        vector.set(row, 0, vectors.get(i, *single));
                    }
                    highest.push((w.clone(), vector));
                }
                _ => {
                    return Err(refuse(format!(
                        "the weight {w:?} in the sector {k}: a kernel of {} dimensions, not one",
                        kernel.len()
                    )));
                }
            }
        }
        let mut members = Vec::new();
        let mut starts = vec![0];
        let mut transforms = Vec::new();
        let mut weights: Vec<Vec<usize>> = Vec::new();
        for (lambda, start) in highest {
            let accepted = generate(&lambda, start, &lowering);
            let dimension = weyl(&lambda);
            if accepted.len() != dimension {
                return Err(refuse(format!(
                    "the basis of {lambda:?} in sector {k}: {} members, {dimension} by Weyl",
                    accepted.len()
                )));
            }
            for (w, _) in &accepted {
                members.push(SuNMember {
                    lambda: lambda.clone(),
                    weight: w.clone(),
                });
            }
            let mut transform = DenseMat::zeros_shape(d, accepted.len());
            for (column, (_, vector)) in accepted.iter().enumerate() {
                for row in 0..d {
                    transform.set(row, column, vector.get(row, 0));
                }
            }
            starts.push(members.len());
            transforms.push(transform);
            weights.push(lambda);
        }
        if members.len() != d {
            return Err(refuse(format!(
                "the bases of the sector {k} hold {} members for {d} states",
                members.len()
            )));
        }
        Ok(HighestWeightBlock {
            from: sector.clone(),
            members,
            starts,
            transforms,
            highest: weights,
        })
    }
}

/// The modes of every orbital, checked: all of one kind, every one a
/// fermion of the space in one orbital alone, every fermion mode of the
/// space in an orbital.
///
/// # Errors
///
/// Returns `Error::InvalidInput` when there is no orbital and when the
/// orbitals are of two kinds, for a mode that is not a fermion of the space,
/// for a mode that lies in two orbitals and for a fermion mode that lies in no
/// orbital.
pub(super) fn modes_of(
    space: &Space,
    orbitals: &[SuNOrbital],
) -> Result<Vec<Vec<FactorId>>, Error> {
    let refuse = |what: String| Error::InvalidInput(format!("SuN::new: {what}"));
    if orbitals.is_empty() {
        return Err(refuse("there is no orbital".to_owned()));
    }
    let spinful = matches!(orbitals[0], SuNOrbital::Spinful(..));
    let mut modes = Vec::with_capacity(orbitals.len());
    for (k, orbital) in orbitals.iter().enumerate() {
        if spinful != matches!(orbital, SuNOrbital::Spinful(..)) {
            return Err(refuse(format!(
                "the orbitals are of two kinds, the orbital {k} apart from the first"
            )));
        }
        modes.push(match *orbital {
            SuNOrbital::Spinful(up, down) => vec![up, down],
            SuNOrbital::Spinless(id) => vec![id],
        });
    }
    let mut taken = vec![false; space.n_factors()];
    for (k, orbital) in modes.iter().enumerate() {
        for &id in orbital {
            if id.index() >= space.n_factors()
                || !matches!(space.factor(id), Factor::Fermion { .. })
            {
                return Err(refuse(format!(
                    "the mode {} of the orbital {k} is not a fermion of the space",
                    id.index()
                )));
            }
            if taken[id.index()] {
                return Err(refuse(format!(
                    "the mode {} lies in two orbitals",
                    id.index()
                )));
            }
            taken[id.index()] = true;
        }
    }
    for (k, &covered) in taken.iter().enumerate() {
        if !covered && matches!(space.factor(FactorId::new(k)), Factor::Fermion { .. }) {
            return Err(refuse(format!(
                "the fermion mode {k} is in no orbital: the orbitals leave a part of the space"
            )));
        }
    }
    Ok(modes)
}

/// The expression `E_ab = sum_sigma c^dag_{a sigma} c_{b sigma}`.
pub(super) fn generator(modes: &[Vec<FactorId>], a: usize, b: usize) -> Expr {
    Expr::from_terms(
        modes[a]
            .iter()
            .zip(&modes[b])
            .map(|(&create, &annihilate)| {
                Term::new(
                    Complex::ONE,
                    vec![Elem::Create(create), Elem::Annihilate(annihilate)],
                )
            })
            .collect(),
    )
}

/// The weight of the `state`: the numbers of fermions of every orbital.
pub(super) fn weight(modes: &[Vec<FactorId>], space: &Space, state: State) -> Vec<usize> {
    modes
        .iter()
        .map(|orbital| {
            orbital
                .iter()
                .filter(|&&id| (state >> space.bit_offset(id)) & 1 == 1)
                .count()
        })
        .collect()
}

/// The dimension of the irreducible representation of `SU(N)` of the
/// highest weight `lambda`, the formula of Weyl: `prod_{i < j}
/// (lambda_i - lambda_j + j - i) / (j - i)`.
pub(super) fn weyl(lambda: &[usize]) -> usize {
    let n = lambda.len();
    let mut dimension = 1.0_f64;
    for i in 0..n {
        for j in i + 1..n {
            dimension *= (lambda[i] - lambda[j] + j - i) as f64 / (j - i) as f64;
        }
    }
    dimension.round() as usize
}

/// The members `(weight, vector)` of the irreducible basis of the
/// highest weight `lambda` whose highest weight state is the `start`:
/// the lowering operators `E_ba`, `a < b`, on every member, the weights
/// taken from the largest down; a new vector is made orthogonal to the
/// members of its weight already accepted and kept when the norm left
/// is more than `LEFT` of the norm of the member it comes from, so
/// that the image of a member an operator annihilates, rounding alone,
/// is not a member. The members are by ascending weight.
fn generate(
    lambda: &[usize],
    start: DenseMat,
    lowering: &[DenseMat],
) -> Vec<(Vec<usize>, DenseMat)> {
    // the accepted members with their weight and whether they have
    // generated already
    let mut accepted: Vec<(Vec<usize>, DenseMat, bool)> = vec![(lambda.to_vec(), start, false)];
    loop {
        // the next member: one that has not generated, of the largest
        // weight, the first accepted among equals
        let mut chosen: Option<usize> = None;
        let mut best: Vec<usize> = Vec::new();
        for (i, (w, _, done)) in accepted.iter().enumerate() {
            if !done && (chosen.is_none() || w > &best) {
                chosen = Some(i);
                best = w.clone();
            }
        }
        let Some(i) = chosen else {
            break;
        };
        accepted[i].2 = true;
        let orbitals = (0..lambda.len())
            .flat_map(|a| (a + 1..lambda.len()).map(move |b| (a, b)))
            .zip(lowering);
        for ((a, b), lower) in orbitals {
            if best[a] == 0 {
                continue;
            }
            // the norm of the member it comes from, a unit vector
            let source: f64 = (0..accepted[i].1.nrows())
                .map(|row| accepted[i].1.get(row, 0).abs_sqr())
                .sum::<f64>()
                .sqrt();
            let mut found = lower.matmul(&accepted[i].1);
            let target: Vec<usize> = best
                .iter()
                .enumerate()
                .map(|(orbital, &count)| {
                    count - usize::from(orbital == a) + usize::from(orbital == b)
                })
                .collect();
            for (other, vector, _) in &accepted {
                if *other == target {
                    let overlap: Complex = (0..found.nrows())
                        .map(|row| vector.get(row, 0).conj() * found.get(row, 0))
                        .sum();
                    for row in 0..found.nrows() {
                        found.add_to(row, 0, -(overlap * vector.get(row, 0)));
                    }
                }
            }
            let left: f64 = (0..found.nrows())
                .map(|row| found.get(row, 0).abs_sqr())
                .sum();
            if left > (LEFT * source) * (LEFT * source) {
                let scale = 1.0 / left.sqrt();
                for row in 0..found.nrows() {
                    found.set(row, 0, found.get(row, 0).scale(scale));
                }
                accepted.push((target, found, false));
            }
        }
    }
    accepted.sort_by(|x, y| x.0.cmp(&y.0));
    accepted
        .into_iter()
        .map(|(weight, vector, _)| (weight, vector))
        .collect()
}
