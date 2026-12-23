//
// Project : RustED (风荷)
// File    : src/greens/krylov.rs
// Author  : Li Huang (email: huangli at caep.cn)
// Purpose : the single-particle Lehmann representation over the low
//           states of a Hamiltonian, the states above them reached
//           through the Krylov spaces of the images
//

use std::collections::BTreeMap;

use fir::complex::Complex;

use crate::basis::{Factor, FactorId, Space};
use crate::blocks::BlockBasis;
use crate::dense::Matrix;
use crate::error::Error;
use crate::iterative::EigensolverOpts;
use crate::krylov::{Call, DynamicsTerminator, Engine, Held, Jump, Limits, Places};
use crate::lineshape::Broadening;
use crate::ops::{Elem, Expr};

use crate::greens::SingleParticleGreen;
use crate::greens::lehmann::Pair;

use crate::budget::{EIGH_COPIES, VECTOR_BUDGET};

use crate::blocks::check_blocks;
use crate::budget::dense;
use crate::diagonalization::diagonalize_thermal;
use crate::iterative::tridiagonalize;
use crate::krylov::{admitted, check_krylov, check_whole, jump_of};
use crate::vector::{inner, project};

use crate::greens::lehmann::kept;

/// The options of the single-particle Lehmann representation over the
/// low states.
#[derive(Clone, Debug)]
pub struct LehmannLowOpts {
    /// The channels `(a, b)` of `G_ab(tau) = -<T c_a(tau) c^dag_b>`.
    pub channels: Vec<(FactorId, FactorId)>,

    /// The bound on the omitted weight of the enumeration of the low
    /// states, its `cutoff`.
    pub cutoff: f64,

    /// The largest number of low states enumerated.
    pub max_states: usize,

    /// Largest Krylov dimension of the image of a kept state beside the
    /// kept states of the block it lands in, the dimension of that
    /// block at most.
    pub krylov: usize,

    /// Largest memory, in bytes, of the Krylov bases and the working
    /// vectors handled at the same time, as `FtlmOpts::budget`; the
    /// kernels of the channels count against it too.
    pub budget: usize,

    /// The options of the Lanczos searches of the low states.
    pub lanczos: EigensolverOpts,
}

impl Default for LehmannLowOpts {
    /// No channel, the cutoff `1e-9`, twenty low states, three hundred
    /// Krylov vectors, the budget of the vectors and the default options
    /// of the Lanczos searches.
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            cutoff: 1e-9,
            max_states: 20,
            krylov: 300,
            budget: VECTOR_BUDGET,
            lanczos: EigensolverOpts::default(),
        }
    }
}

/// The Lehmann representation over the low states and what the
/// enumeration left out.
#[derive(Clone, Debug)]
pub struct LowGreen {
    /// The representation: on every pair of blocks the kept states, the
    /// origins of the trace, and, masked, the Krylov states of the
    /// images `c^dag|s>` of the kept states `s`.
    pub green: SingleParticleGreen,

    /// The bound `sum_p b_p / Z_K` on the shifted weight of the omitted
    /// states over the kept ones, from the enumeration: a conditional
    /// estimate, not a certificate, see `diagonalize_thermal`.
    pub bound: f64,

    /// The lowest energy found, the reference of the shifted weights.
    pub emin: f64,

    /// `Z_K`, the shifted partition function of the kept states.
    pub z_kept: f64,

    /// Whether the limit `max_states` ended the enumeration with states
    /// left.
    pub capped: bool,
}

/// The kernel of the channels of one pair of blocks under construction,
/// the channels of one first operator: the rows are the kept states of
/// the block of origin, the columns the kept states of the block the
/// images land in, then the Krylov states of the image of every row.
struct Building {
    /// The shifted energies of the columns.
    cols: Vec<f64>,

    /// The kept states at the head of the columns.
    kept: usize,

    /// Per row, where its Krylov columns start.
    starts: Vec<usize>,

    /// Per channel and per row, the kernel on the kept columns and on
    /// the Krylov columns of the row, `None` without a link.
    rows: Vec<Vec<Option<Vec<Complex>>>>,
}

impl Building {
    /// The pair of `origins` kept rows and a block of `reached` kept
    /// states the images land in, of shifted energy already, with
    /// `channels` channels.
    fn new(reached: &[f64], origins: usize, channels: usize) -> Self {
        Building {
            cols: reached.to_vec(),
            kept: reached.len(),
            starts: vec![usize::MAX; origins],
            rows: vec![vec![None; origins]; channels],
        }
    }
}

/// An image whose remainder beside the kept states is below this part
/// of its squared norm, a millionth of a millionth of its norm, adds no
/// Krylov state: what is left is the rounding of the kept eigenvectors.
const LEFTOVER: f64 = 1e-16;

/// The single-particle Lehmann representation of the channels of `opts`
/// over the low states `diagonalize_thermal` keeps of the Hamiltonian
/// `h` on the `blocks` of `space` at the inverse temperature `beta`: the
/// representation of `lehmann_single` where no block can be
/// diagonalized as a whole.
///
/// The kept states are the origins of the trace, as the rows of every
/// kernel: the density matrix is cut to them and normalized by `Z_K`,
/// the shifted partition function of the kept states. An intermediate
/// state of the block the image `c^dag|s>` of a kept state `s` lands in
/// is kept exactly when the enumeration kept it; one above the kept
/// states is reached through the Krylov space of that image beside its
/// components on the kept ones, and stands as a column masked, as the
/// states `ThermalState::truncate` mask: `tau` weighs it by the origin
/// alone, `imfreq` by both ends, its own weight taken at its Ritz
/// energy, and `retarded`, `spectral_function` and `moment` by the
/// origin alone, as `LehmannTerms` weigh a masked state. `bound` tells
/// what the states left out may add. The kept states are those the
/// enumeration kept: when it splits a degenerate level the member kept
/// is its choice, and the representation is that of the kept states,
/// not of the level.
///
/// # Errors
/// Returns `Error::InvalidInput` for a channel naming a mode that is
/// not a fermion, no Krylov vector, a block without a state and Lanczos
/// options naming a shard;
/// the errors of `diagonalize_thermal`; those of `jump_of` and of
/// `Jump::apply` for an image that lies in no block given or leaves the
/// one it is taken to; and `Error::CapacityExceeded` when a Krylov basis
/// or the kernels exceed the budget of `opts`.
pub fn lehmann_low(
    h: &Expr,
    space: &Space,
    blocks: &[BlockBasis],
    beta: f64,
    opts: &LehmannLowOpts,
) -> Result<LowGreen, Error> {
    const CALLER: &str = "lehmann_low";
    check_krylov(CALLER, opts.krylov)?;
    check_blocks(blocks, CALLER)?;
    let limits = Limits::new(opts.budget)?;
    check_whole(CALLER, &opts.lanczos)?;
    let mut modes: Vec<FactorId> = Vec::new();
    for (a, b) in &opts.channels {
        for id in [*a, *b] {
            // the representation is fermionic: its Matsubara transform
            // and its time ordering are those of the fermions
            if id.index() >= space.n_factors()
                || !matches!(space.factor(id), Factor::Fermion { .. })
            {
                return Err(Error::InvalidInput(format!(
                    "{CALLER}: the mode {} is not a fermion",
                    id.index()
                )));
            }
            if !modes.contains(&id) {
                modes.push(id);
            }
        }
    }
    let index = |id: FactorId| modes.iter().position(|m| *m == id).expect("a listed mode");
    let channels: Vec<(usize, usize)> = opts
        .channels
        .iter()
        .map(|(a, b)| (index(*a), index(*b)))
        .collect();
    // an origin reaches its intermediate states through the creation
    // operators: the adjoints of the operators of the channels
    let ops: Vec<Expr> = modes
        .iter()
        .map(|id| Expr::new(Complex::ONE, vec![Elem::Create(*id)]))
        .collect();

    // the kept states
    let found = diagonalize_thermal(
        h,
        space,
        blocks,
        beta,
        opts.cutoff,
        opts.max_states,
        &opts.lanczos,
    )?;
    let emin = found.emin;
    // the plan of the Krylov calls: no line is drawn, the engine carries
    // the Krylov dimension and the budget alone
    let engine = Engine::enumerated(
        opts.krylov,
        Broadening::Lorentzian(0.1),
        DynamicsTerminator::Open,
        opts.budget,
    );
    let call = Call {
        caller: CALLER,
        h,
        space,
        betas: &[],
        omega: &[],
        opts: &engine,
        limits,
    };
    let mut held = Held::default();
    let mut places = Places::new(blocks);
    // the jump of every creation operator from every block, kept for the
    // whole call
    let mut jumps: Vec<Vec<Option<Jump>>> = (0..ops.len())
        .map(|_| (0..blocks.len()).map(|_| None).collect())
        .collect();
    // the pairs under construction, by the block of origin, the block
    // the images land in and the mode of the first operator of the
    // channel: the Krylov states of an image serve the channels of that
    // first operator alone
    let mut building: BTreeMap<(usize, usize, usize), Building> = BTreeMap::new();
    for (source, block) in found.blocks.iter().enumerate() {
        for (n, state) in block.evecs.iter().enumerate() {
            // the images of the origin under the creation operators and
            // the blocks they land in
            let mut images: Vec<Option<(usize, Vec<Complex>)>> = Vec::with_capacity(ops.len());
            for (a, op) in ops.iter().enumerate() {
                if jumps[a][source].is_none() {
                    let (peak, resident) = held.allowances(limits)?;
                    let jump = jump_of(CALLER, space, blocks, source, op, peak, resident)?;
                    held.resident += jump.bytes();
                    jumps[a][source] = Some(jump);
                }
                let jump = jumps[a][source].as_ref().expect("the jump built");
                let mut image = None;
                if let Some(to) = jump.target(source) {
                    // the block of origin needs its Hamiltonian to lift
                    // its vectors only when it is no Fock sector
                    let lifted = !matches!(blocks[source], BlockBasis::Fock(_));
                    if lifted {
                        places.ensure(&call, source, &mut held)?;
                    }
                    places.ensure(&call, to, &mut held)?;
                    let from = if lifted {
                        Some(places.at(source, limits.total)?)
                    } else {
                        None
                    };
                    let target = places.at(to, limits.total)?;
                    image = Some((to, jump.apply(CALLER, state, from, target)?));
                }
                images.push(image);
            }
            // the channels on the origin, by the block both images land
            // in and the mode of the first image: in different blocks
            // the Green's function of a channel is zero
            let mut linked: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (k, &(a, b)) in channels.iter().enumerate() {
                if let (Some((ta, _)), Some((tb, _))) = (&images[a], &images[b])
                    && ta == tb
                {
                    linked.entry((*ta, a)).or_default().push(k);
                }
            }
            for ((to, a), ks) in linked {
                let target = places.at(to, limits.total)?;
                let low = &found.blocks[to];
                let v = &images[a].as_ref().expect("an image").1;
                // the image beside the kept states of the block it lands
                // in: what is left of it goes through a Krylov space
                let mut rest = v.clone();
                project(&mut rest, &low.evecs);
                let (whole, left) = (inner(v, v).re, inner(&rest, &rest).re);
                let dim = target.basis.len();
                let krylov = opts.krylov.min(dim);
                let mut cols: Vec<f64> = Vec::new();
                let mut extras: Vec<Vec<Complex>> = Vec::new();
                if left > LEFTOVER * whole {
                    admitted(
                        &call,
                        &[(krylov, dim)],
                        dense(krylov, krylov, EIGH_COPIES + 1),
                        target.hamiltonian.lifted_bytes().unwrap_or(0),
                    )?;
                    let matvec = |x: &[Complex]| target.hamiltonian.apply(x);
                    let reached = tridiagonalize(dim, &matvec, &rest, krylov)?;
                    let (theta, vectors) = reached.eigen()?;
                    let start = reached.norm();
                    cols = theta.iter().map(|&theta| theta - emin).collect();
                    for &k in &ks {
                        // `w` beside the kept states, as `v`
                        let w = &images[channels[k].1].as_ref().expect("an image").1;
                        let mut other = w.clone();
                        project(&mut other, &low.evecs);
                        // `w` on the basis of `v`, then on the Ritz vectors
                        let on_basis: Vec<Complex> =
                            reached.basis().iter().map(|q| inner(q, &other)).collect();
                        let on_ritz: Vec<Complex> = (0..theta.len())
                            .map(|j| {
                                on_basis
                                    .iter()
                                    .enumerate()
                                    .map(|(p, &c)| c * vectors.get(p, j))
                                    .sum()
                            })
                            .collect();
                        // `<j|v>` lies in the first basis vector alone; the
                        // kernel is `<s|c_a|r><r|c_b^dag|s>`
                        extras.push(
                            (0..theta.len())
                                .map(|j| {
                                    (Complex::from(start) * vectors.get(0, j)).conj() * on_ritz[j]
                                })
                                .collect(),
                        );
                    }
                }
                let built = building.entry((source, to, a)).or_insert_with(|| {
                    let reached: Vec<f64> = low.evals.iter().map(|&e| e - emin).collect();
                    Building::new(&reached, block.evals.len(), channels.len())
                });
                built.starts[n] = built.cols.len();
                built.cols.extend_from_slice(&cols);
                for (i, &k) in ks.iter().enumerate() {
                    // the kernel on the kept columns, `<s|c_a|r><r|c_b^dag|s>`
                    let w = &images[channels[k].1].as_ref().expect("an image").1;
                    let mut values: Vec<Complex> = low
                        .evecs
                        .iter()
                        .map(|r| inner(r, v).conj() * inner(r, w))
                        .collect();
                    if let Some(extra) = extras.get(i) {
                        values.extend_from_slice(extra);
                    }
                    built.rows[k][n] = Some(values);
                }
            }
        }
    }

    let mut pairs = Vec::new();
    for ((source, _, _), built) in building {
        let rows = built.starts.len();
        let kernels: Vec<Option<Matrix>> = built
            .rows
            .iter()
            .map(|values| {
                let mut kernel = Matrix::zeros_shape(rows, built.cols.len());
                for (n, values) in values.iter().enumerate() {
                    let Some(values) = values else {
                        continue;
                    };
                    for (i, &z) in values.iter().enumerate() {
                        let col = if i < built.kept {
                            i
                        } else {
                            built.starts[n] + (i - built.kept)
                        };
                        kernel.set(n, col, z);
                    }
                }
                kept(kernel)
            })
            .collect();
        // the kernels are kept for the whole call
        let bytes: usize = kernels
            .iter()
            .flatten()
            .map(|kernel| dense(kernel.nrows(), kernel.ncols(), 1))
            .fold(0, usize::saturating_add);
        held.kept = held.kept.saturating_add(bytes);
        held.allowances(limits)?;
        // a pair no channel connects is left out
        if kernels.iter().all(Option::is_none) {
            continue;
        }
        let (cols, count) = (built.cols.len(), built.kept);
        pairs.push(Pair {
            rows: found.blocks[source]
                .evals
                .iter()
                .map(|e| e - emin)
                .collect(),
            cols: built.cols,
            row_masked: vec![false; rows],
            col_masked: (0..cols).map(|c| c >= count).collect(),
            kernels,
        });
    }
    Ok(LowGreen {
        green: SingleParticleGreen {
            beta,
            z_shift: found.z_kept,
            modes,
            channels,
            pairs,
        },
        bound: found.bound,
        emin,
        z_kept: found.z_kept,
        capped: found.capped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::basis::FactorId;
    use crate::diagonalization::{DiagOpts, Diagonalized, diagonalize, diagonalize_thermal};
    use crate::ops::Term;

    use crate::greens::LehmannOpts;
    use crate::greens::lehmann_single;
    use crate::matsubara::iomega;

    use crate::testing::{fock_blocks, hubbard, thermal};

    /// The channels of the modes of the first site, the annihilation of
    /// the first and the second one, and the first mode of the second
    /// site with the first of the first.
    fn channels() -> Vec<(FactorId, FactorId)> {
        vec![
            (FactorId::new(0), FactorId::new(0)),
            (FactorId::new(0), FactorId::new(1)),
            (FactorId::new(2), FactorId::new(0)),
        ]
    }

    /// The grid of `tau` on `[0, beta]` and the Matsubara indices.
    fn points(beta: f64) -> (Vec<f64>, Vec<i64>) {
        (
            vec![0.0, beta / 4.0, beta / 2.0, 0.75 * beta, beta],
            vec![-99, -5, -1, 1, 3, 5, 99],
        )
    }

    /// The largest distance of `tau`, of the Matsubara function and of
    /// the spectral function of the two representations on every channel.
    fn distance(one: &SingleParticleGreen, other: &SingleParticleGreen, beta: f64) -> f64 {
        let (grid, ns) = points(beta);
        let omega: Vec<f64> = (-10..=10).map(|k| 0.2 * f64::from(k)).collect();
        let mut worst = 0.0_f64;
        for &(a, b) in &one.channels {
            let x = one.term_list(a, b, &LehmannOpts::default()).expect("terms");
            let y = other
                .term_list(a, b, &LehmannOpts::default())
                .expect("terms");
            for (p, q) in x
                .tau(&grid)
                .expect("tau")
                .into_iter()
                .zip(y.tau(&grid).expect("tau"))
            {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x.imfreq(&ns).into_iter().zip(y.imfreq(&ns)) {
                worst = worst.max((p - q).abs());
            }
            for (p, q) in x
                .spectral_function(&omega, 0.3)
                .expect("spectral function")
                .into_iter()
                .zip(y.spectral_function(&omega, 0.3).expect("spectral function"))
            {
                worst = worst.max((p - q).abs());
            }
        }
        worst
    }

    /// The options of a partial enumeration: no thermal cutoff and
    /// twelve states at most, the lowest by weight, so that the kept
    /// states are few and the states left out many in every model of the
    /// tests.
    fn partial(channels: Vec<(FactorId, FactorId)>) -> LehmannLowOpts {
        LehmannLowOpts {
            channels,
            cutoff: 0.0,
            max_states: 12,
            ..LehmannLowOpts::default()
        }
    }

    /// The Hubbard ring of three sites under a potential that differs
    /// from a site to the next, `0.13`, `0.29` and `0.47`: no level of it
    /// is degenerate, so that no set of kept states splits a level.
    fn perturbed() -> (Space, Expr) {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let potential = [0.13, 0.29, 0.47]
            .iter()
            .enumerate()
            .flat_map(|(site, &v)| {
                [2 * site, 2 * site + 1].map(|mode| {
                    Term::new(Complex::from(v), vec![Elem::Number(FactorId::new(mode))])
                })
            })
            .collect();
        (space, h + Expr::from_terms(potential))
    }

    /// Whether the states kept of every block are whole levels: the
    /// enumeration and the dense spectrum may pick different vectors of a
    /// split level, and a single member of a level has no weight of
    /// transition of its own.
    fn whole_levels(diag: &Diagonalized, kept: &[usize]) {
        for (b, &k) in kept.iter().enumerate() {
            let evals = &diag.blocks()[b].evals;
            if k == 0 || k == evals.len() {
                continue;
            }
            assert!(
                evals[k] - evals[k - 1] > 1e-6,
                "the block {b}: the kept {k} states split the level at {}",
                evals[k]
            );
        }
    }

    /// The number of states the enumeration of the `opts` keeps in
    /// every block.
    fn kept(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        opts: &LehmannLowOpts,
    ) -> Vec<usize> {
        diagonalize_thermal(
            h,
            space,
            blocks,
            beta,
            opts.cutoff,
            opts.max_states,
            &opts.lanczos,
        )
        .expect("the enumeration")
        .blocks
        .iter()
        .map(|block| block.evals.len())
        .collect()
    }

    /// The reference over the kept states of every block by dense
    /// matrices, `kept[b]` of them in the block `b`: the origin of the
    /// trace is a kept state `x` and an intermediate state `y` is reached
    /// from it by `c^dag`, `tau` weighing the origin alone and the
    /// Matsubara function both ends, an omitted intermediate keeping its
    /// weight as the terms of a masked state do; `tau`, the Matsubara
    /// function and `Z_K` on every channel.
    fn reference(
        h: &Expr,
        space: &Space,
        blocks: &[BlockBasis],
        beta: f64,
        kept: &[usize],
        channels: &[(FactorId, FactorId)],
    ) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>, f64) {
        let diag = diagonalize(h, space, blocks, &DiagOpts::default()).expect("diagonalized");
        let emin = diag.emin;
        let weight =
            |block: usize, state: usize| (-beta * (diag.blocks()[block].evals[state] - emin)).exp();
        let z: f64 = (0..blocks.len())
            .map(|b| (0..kept[b]).map(|x| weight(b, x)).sum::<f64>())
            .sum();
        let (grid, ns) = points(beta);
        let mut tau = vec![vec![Complex::ZERO; grid.len()]; channels.len()];
        let mut imfreq = vec![vec![Complex::ZERO; ns.len()]; channels.len()];
        for (k, &(a, b)) in channels.iter().enumerate() {
            let (left, right) = (
                Expr::new(Complex::ONE, vec![Elem::Annihilate(a)]),
                Expr::new(Complex::ONE, vec![Elem::Annihilate(b)]),
            );
            for reached in 0..blocks.len() {
                // the links of the annihilation operators lead from the
                // intermediate states to the block of the origins
                let targets = diag.connect(&left, reached, 0.0).expect("the link");
                let others = diag.connect(&right, reached, 0.0).expect("the link");
                for (to, link) in &targets {
                    let Some((_, other)) = others.iter().find(|(t, _)| t == to) else {
                        continue;
                    };
                    for x in 0..kept[*to] {
                        // the origin and its weight
                        let (wx, ex) = (weight(*to, x), diag.blocks()[*to].evals[x]);
                        for y in 0..link.ncols() {
                            // `<x|c_a|y><y|c_b^dag|x>`
                            let kernel = link.get(x, y) * other.get(x, y).conj();
                            let ey = diag.blocks()[reached].evals[y];
                            // an intermediate state keeps its weight in
                            // the Matsubara function, as the terms of a
                            // masked state do
                            let wy = weight(reached, y);
                            for (i, &t) in grid.iter().enumerate() {
                                tau[k][i] -= wx * kernel * Complex::from((-t * (ey - ex)).exp())
                                    / Complex::from(z);
                            }
                            for (i, &index) in ns.iter().enumerate() {
                                let pole =
                                    Complex::new(0.0, iomega(beta, index)) + Complex::from(ex - ey);
                                imfreq[k][i] +=
                                    kernel * Complex::from(wx + wy) / pole / Complex::from(z);
                            }
                        }
                    }
                }
            }
        }
        (tau, imfreq, z)
    }

    /// With every state kept the reference is `lehmann_single`: `tau`
    /// and the Matsubara function within `1e-12` on every channel, the
    /// same partition function.
    #[test]
    fn the_reference_is_the_dense_representation() {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let kept: Vec<usize> = blocks.iter().map(BlockBasis::len).collect();
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let dense = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: channels(),
                ..LehmannOpts::default()
            },
        )
        .expect("the dense representation");
        let (grid, ns) = points(beta);
        for (k, &(a, b)) in dense.channels.iter().enumerate() {
            let terms = dense
                .term_list(a, b, &LehmannOpts::default())
                .expect("terms");
            let worst = gap(
                &(
                    terms.tau(&grid).expect("tau"),
                    terms.imfreq(&ns),
                    dense.z_shift,
                ),
                &(expected.0[k].clone(), expected.1[k].clone(), expected.2),
            );
            assert!(
                worst <= 1e-12,
                "the channel {k}: the largest distance {worst:e}"
            );
        }
        assert!((dense.z_shift - expected.2).abs() <= 1e-12 * expected.2);
    }

    /// The values of a channel of the representation over the low
    /// states: `tau`, the Matsubara function and `Z_K`.
    fn found(low: &LowGreen, k: usize) -> (Vec<Complex>, Vec<Complex>, f64) {
        let (grid, ns) = points(low.green.beta);
        let (a, b) = low.green.channels[k];
        let terms = low
            .green
            .term_list(a, b, &LehmannOpts::default())
            .expect("terms");
        (
            terms.tau(&grid).expect("tau"),
            terms.imfreq(&ns),
            low.z_kept,
        )
    }

    /// The largest distance of the values of two results.
    fn gap(
        one: &(Vec<Complex>, Vec<Complex>, f64),
        other: &(Vec<Complex>, Vec<Complex>, f64),
    ) -> f64 {
        one.0
            .iter()
            .chain(&one.1)
            .zip(other.0.iter().chain(&other.1))
            .map(|(p, q)| (*p - *q).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The largest distance to the reference on every channel.
    fn worst(low: &LowGreen, expected: &(Vec<Vec<Complex>>, Vec<Vec<Complex>>, f64)) -> f64 {
        (0..low.green.channels.len())
            .map(|k| {
                gap(
                    &found(low, k),
                    &(expected.0[k].clone(), expected.1[k].clone(), expected.2),
                )
            })
            .fold(0.0_f64, f64::max)
    }

    /// Every state kept, the representation over the low states is
    /// `lehmann_single`: the kernels of the kept states alone, no Krylov
    /// row, `tau`, the Matsubara function and the spectral function
    /// within `1e-12` on every channel, the same partition function and
    /// no omitted weight.
    #[test]
    fn every_state_kept_is_the_dense_representation() {
        let (space, h) = hubbard(3, 0.5, 1.0, 0.3);
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let opts = LehmannLowOpts {
            channels: channels(),
            cutoff: 0.0,
            max_states: usize::MAX,
            ..LehmannLowOpts::default()
        };
        let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
        assert_eq!(low.bound, 0.0);
        assert!(!low.capped);
        // no Krylov row: every row is a kept state
        for pair in &low.green.pairs {
            assert!(pair.row_masked.iter().all(|masked| !masked));
        }
        let dense = lehmann_single(
            &thermal(&h, &space, beta),
            LehmannOpts {
                channels: channels(),
                ..LehmannOpts::default()
            },
        )
        .expect("the dense representation");
        let worst = distance(&dense, &low.green, beta);
        assert!(worst <= 1e-12, "the largest distance {worst:e}");
        assert!((low.z_kept - dense.z_shift).abs() <= 1e-12 * dense.z_shift);
    }

    /// With states left out by the limit of the enumeration and a
    /// complete Krylov space, the Krylov states are the intermediate
    /// states left out: `tau`, the Matsubara function and `Z_K` are those
    /// of the dense reference within `1e-9` on every channel.
    #[test]
    fn the_krylov_states_are_the_states_left_out() {
        let (space, h) = perturbed();
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let krylov = blocks.iter().map(BlockBasis::len).max().unwrap_or(0);
        let opts = LehmannLowOpts {
            krylov,
            ..partial(channels())
        };
        let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
        // the limit leaves states out, the Krylov columns stand for those
        // met on the way, masked, and the origin of a trace is kept
        let kept = kept(&h, &space, &blocks, beta, &opts);
        let total: usize = blocks.iter().map(BlockBasis::len).sum();
        assert!(low.capped && kept.iter().sum::<usize>() < total, "{kept:?}");
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalized");
        whole_levels(&diag, &kept);
        assert!(
            low.green
                .pairs
                .iter()
                .all(|pair| pair.row_masked.iter().all(|masked| !*masked))
        );
        assert!(
            low.green.pairs.iter().any(|pair| pair
                .col_masked
                .iter()
                .filter(|masked| **masked)
                .count()
                >= 3)
        );
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let worst = worst(&low, &expected);
        assert!(worst <= 1e-9, "the largest distance {worst:e}");
        assert!((low.z_kept - expected.2).abs() <= 1e-12 * expected.2);
    }

    /// A shorter Krylov space reaches the intermediate states left out
    /// the less: the distance to the reference falls as the dimension
    /// grows, below `1e-9` once the space is complete.
    #[test]
    fn the_krylov_space_converges() {
        let (space, h) = perturbed();
        let blocks = fock_blocks(&space);
        let beta = 2.5;
        let krylov = blocks.iter().map(BlockBasis::len).max().unwrap_or(0);
        let opts = partial(channels());
        let kept = kept(&h, &space, &blocks, beta, &opts);
        let diag = diagonalize(&h, &space, &blocks, &DiagOpts::default()).expect("diagonalized");
        whole_levels(&diag, &kept);
        let expected = reference(&h, &space, &blocks, beta, &kept, &channels());
        let mut distances = Vec::new();
        for krylov in [2, 4, 6, krylov] {
            let opts = LehmannLowOpts {
                krylov,
                ..partial(channels())
            };
            let low = lehmann_low(&h, &space, &blocks, beta, &opts).expect("the low states");
            distances.push(worst(&low, &expected));
        }
        assert!(
            distances[0] > distances[1]
                && distances[1] > distances[2]
                && distances[2] > distances[3],
            "{distances:?}"
        );
        assert!(distances[3] <= 1e-9, "{distances:?}");
    }

    /// What cannot be taken is refused: a mode that is not a fermion, no
    /// Krylov vector, a budget that holds no Krylov basis.
    #[test]
    fn what_cannot_be_taken_is_refused() {
        let (space, h) = hubbard(2, 0.5, 1.0, 0.0);
        let blocks = fock_blocks(&space);
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            1.0,
            &LehmannLowOpts {
                channels: vec![(FactorId::new(99), FactorId::new(0))],
                ..LehmannLowOpts::default()
            },
        )
        .expect_err("not a fermion");
        assert_eq!(
            err.to_string(),
            "invalid input: lehmann_low: the mode 99 is not a fermion"
        );
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            1.0,
            &LehmannLowOpts {
                channels: channels(),
                krylov: 0,
                ..LehmannLowOpts::default()
            },
        )
        .expect_err("no Krylov vector");
        assert_eq!(
            err.to_string(),
            "invalid input: lehmann_low: at least one Krylov vector is needed"
        );
        let err = lehmann_low(
            &h,
            &space,
            &blocks,
            5.0,
            &LehmannLowOpts {
                budget: 1,
                ..partial(channels())
            },
        )
        .expect_err("no room");
        assert!(matches!(err, Error::CapacityExceeded { .. }), "{err}");
    }
}
