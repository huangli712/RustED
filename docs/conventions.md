# Conventions

The conventions of `RustED` are fixed once, here; the library itself
never adapts to another convention. The reference scripts and the
comparison suites that this document names were removed from the
repository on 2026-12-11; they are kept here as the record of how the
numbers of the tests were checked.

## Hilbert space

* A `Space` is built from a list of `Factor`s. A `FactorId` is the
  position of a factor in the list handed to `Space::new`; the space
  stores the factors fermions first, then bosons, then spins, each
  group in the order of the caller. `Space::storage_order()[slot]`
  is the identifier of the factor stored at `slot`.
* A `State` is a `u128`. The occupation of the first stored factor
  occupies the lowest bits: one bit per fermion, `bits(n_max)` bits per
  boson (`0..=n_max` levels) and `bits(s2)` bits per spin (`s2 + 1`
  levels, the value `m` meaning `S^z = m - S`).
* A `Sector` holds the states of fixed charges in ascending order;
  `Sector::position` ranks a state from its bits where the sector can
  be ranked and is a binary search elsewhere (Combinadic index). A
  sector is enumerated only after its size is counted, and a state
  list beyond 2 GiB is refused with `Error::CapacityExceeded`.
  Sectors share the ordered factor list of their `Space`. Equality
  requires the same factors and the same states, not pointer identity.
  Assembly and symmetry resolution reject a foreign sector even when
  the packed state bits coincide.
  `Sector::from_states(space, states)` builds a sector from an explicit
  list of states of the space (a constrained space), sorted ascending;
  the empty list, a state twice and a state outside the bit layout are
  refused with `Error::InvalidInput`.
* `assembly::leaks(space, sector, ops)` counts the pairs of a state of
  the `sector` and a target state outside of it that the sum of the `ops`
  maps onto each other at time zero: the applications of all the terms
  are summed per state and target state, the rounding carried along as
  for a transition table, and the pairs whose sum does not vanish are
  counted. Zero means that the operators map the sector into itself.
* The twice-spin charge `Charge::Sz2(z)` is `z = n_up - n_down` over the
  fermions plus `2m - s2` over the spin factors.
* A sector without a state is a legitimate object: `Sector::new`
  gives it for a charge no state carries, and the projection of a
  symmetry onto an irreducible representation the sector does not
  hold is empty, `is_empty` telling both. A block without a state is
  refused by every entry point that computes with blocks, before
  anything is computed, with `Error::InvalidInput` and the message
  `<entry>: the block <b> holds no state`, `b` the position of the
  block in the list; the transition table, the action on a block and
  `assembly::leaks` refuse a sector without a state the same way, and
  `build_blocks` returns no such block. A list without any block
  keeps the behaviour its entry point documents.

## Combinadic index

`Sector::position` ranks a state from its bits on the sectors that lend
themselves to it and is a binary search on the others; the list of the
states is kept and served the same way in both cases.

 * A sector is ranked when every slot of the space is a one-bit slot, an
   up or a down fermion or a spin `1/2`, and the charges fix one triple
   `(a, b, c)` of numbers among the up fermions, the down fermions and
   the spins: `NUp` fixes `a`, `NDown` `b`, `NFermion` the sum `a + b`,
   and `Sz2` the difference `a - b` plus `2c` less the number of spins.
   A candidate whose spin number does not fit the spins is skipped; no
   solution left, or several, leaves the sector unranked. `Sector::new`
   builds the table of binomial coefficients before it enumerates, and
   `Sector::from_occupations` ranks the groups of its occupations in
   the same way; a sector with a free factor, a boson or a spin, has no
   table and finds its states by the binary search.
 * The position of a state counts the states of the sector below it:
   over its set bits, from the highest, the product over the groups of
   the binomial coefficients that place the particles still free below
   that bit. A bit outside the groups, or a group not at its number,
   gives `None`. The coefficients are exact to `C(128, 64)` in a
   `u128`.
 * `Sector::from_states`, `from_sorted` and `fermion_parity` hold no
   table and rank nothing: the position is the binary search there.
   `states()` and `state()` are unchanged.
 * On the `Sz = 0` sector of 26 spins `1/2`, 10,400,600 states, a lookup
   takes about `0.31 us` ranked and `0.54 us` by the binary search, in
   release.

## Operators

* The operator product of a term acts right-to-left:
  `[a, b]` is `a b`, `b` acts first.
* Fermions obey the Jordan-Wigner rule of the ordered modes,
  `c_a |s> = (-1)^{popcount(s & ((1 << a) - 1))} |s without a>`; the
  sign only counts fermionic bits, so bosons and spins commute with
  the fermions exactly. This is the convention of `Feynman` and
  `nQIST`.
* A boson follows `b |n> = sqrt(n) |n - 1>` and
  `b^dag |n> = sqrt(n + 1) |n + 1>` up to `n_max`; a spin follows
  `S^+ |m> = sqrt((s2 - m)(m + 1)) |m + 1>` and
  `S^- |m> = sqrt(m (s2 - m + 1)) |m - 1>` (in units of `hbar`).
* `Elem::Project(id, v)` is the projector onto the occupation `v` of a
  factor. Operators on different factors commute (the fermionic ladder
  operators up to a sign); operators on one factor keep the order of
  the term.
* A transition table lists the non-zero elements `value` of a block at
  `(row, col)`: `row` is a position in the target sector, `col` a
  position in the source sector, the entries are sorted by
  `(col, row)` and equal positions are merged.
* A dense block of an operator `O` between the sectors `from`
  (columns) and `to` (rows) is `O[i][j] = <to_i | O | from_j>`, stored
  row-major. `Expr::assemble` refuses a block beyond 2 GiB.

* An operator that maps a state of the source sector outside the
  target sector is an error (`Error::InvalidInput`): the pair of
  sectors must match the operator. A block of an expression is checked
  with `Expr::check_hermitian`, which tolerates a violation of
  `1e-12` times the Frobenius norm.

* `Expr::from_dense_matrix(space, sector, a)` imports a Hermitian
  block: `a` is row-major with one row per state of `sector`, every
  non-zero element becomes one term made of the projector onto its
  column followed by the operators mapping the column state onto the
  row state, with the coefficient `a_ij / <i|O|j>`. The transition
  table of the block comes precomputed; it is returned as long as the
  expression is not combined with another one.

* `Expr::normalize` groups the operators of every term by factor and
  merges like terms; it never changes a transition table.

## Operator action

The entries that work without a dense matrix, `diagonalize_lowest`,
`diagonalize_thermal`, `ftlm`, `ftlm_tail` and the two `expectation`s of
their results, apply an operator on a block through one internal
representation chosen once, at the construction for the block, within
the allowances they are given; the representation itself is not public.

 * On a Fock block the candidates are tried in this order and the first
   whose bounds fit both allowances is taken: the transition table the
   expression keeps already (`Expr::from_dense_matrix`), the transition
   table from the bounds before any scan, the transition table from the
   counts of a scan of the compiled terms, and the rows path.
 * The rows path holds the terms of the adjoint expression, compiled
   into steps on the bits of a state, and the sector. The product of a
   row is the sum over these terms applied to the state of the row of
   `conj(coef * amplitude) x[s]`, `s` the state reached: one
   conjugation per element, on the coefficient of the row. A term that
   leaves the state unchanged takes the index of the row, one that
   moves the state outside the sector contributes nothing; the position
   of `s` is a lookup (`Combinadic index`).
 * The rows are taken in slices of 4096, the sum of a row never split;
   under the feature `parallel` the slices are spread over the threads
   from `65536` rows on. The product is the same bit for bit with one
   thread or many.
 * The sparse matrix of the table path is multiplied in the same way:
   `Csr::mat_vec` stays on one thread, and `Action::apply` hands the
   rows of the table to the threads from `65536` rows on, the sum of a
   row never split, the product the same to the bit. Measured in
   release on the `Sz = 0` sector of the ring of twenty spins, 184,756
   states: 3.8 ms alone, 1.2 ms among 18 threads; on the ring of
   twenty-two, 705,432 states: 20 ms and 5.4 ms. Sixty-four vectors at
   once take as long one shared product at a time as a pool of serial
   ones, 0.10 s against 0.09 s.
 * The table and the rows agree in rounding only: the sparse matrix
   accumulates a row in the order of the column index, the rows path in
   the order of the terms. Given `+1e16`, `-1e16` and `+1` from the
   columns 0, 2 and 1, the matrix gives exactly `0` and the rows
   exactly `1`. A product equal to the dense block bit for bit is
   promised for the table path alone.
 * Assembly, leakage checks and automatic partitioning use compensated
   sums before deciding whether a matrix element vanishes. For example,
   `1e16 + 1 - 1e16` at one source and target contributes exactly `1`.
 * The leak rule is the one of `Expr::transitions`: the applications of
   all the terms summed per state and target state, a pair whose sum
   does not vanish is a leak. The Hermiticity check is the one of
   `Csr::check_hermitian`, every entry against the conjugate of its
   mirror, the tolerance over the Frobenius norm of the entries. It
   streams over the columns and is the larger part of the construction
   on a large sector: about 70 s against 6.4 s a product on the `Sz =
   0` sector of 26 spins `1/2`, in release.
 * The bounds of the transition table are those of its three moments:
   the scan, the applications inside and outside alive together with
   the merged ones outside beside them; the merge, the merged entries
   beside the entries; the conversion, the table beside the arrays
   of the sparse matrix. Before any scan every application, states
   times terms, is taken as outside, then as inside; after a scan the
   counts give the bytes. Until 2026-12-11 the peak was three times
   the bytes of the scan: the Heisenberg expression with the sixteen
   Moriya terms of a zero Dm a bond, 380 terms on the ring of twenty,
   went over the default allowance on its `Sz = 0` sector of 184,756
   states and the rows were taken, 0.35 s a product in release. With
   three terms a bond the table is taken under the same allowance:
   51 MB held, 2.2 s to build, 4 to 10 ms a product on one thread,
   1.2 to 1.7 ms shared among the threads; its peak bound is 344 MiB
   for 257 MiB measured. The ring of twenty-two, 705,432 states, takes
   the table too, a bound of 1.41 GiB for 0.81 GiB measured, the
   difference the capacity of the merged entries reserved and never
   written.

## Structural projections

`BlockDecomposition` checks distinct parents for overlap and projections
of a shared sector for mutual orthogonality. A restricted trace does not
require all states of the space. An intermediate-state sum instead needs
all components of the operator image. `Diagonalized::targets` checks
that condition. Merely counting states of the parents is insufficient.
`diagonalize_lowest` also supports separate searches on overlapping
projections; do not sum those as a single ensemble.
`diagonalize` computes compressions: use `check_block_invariance` when
interpreting the supplied blocks as symmetries of the Hamiltonian.

A `BlockBasis::Projected` holds a `Projection` of a sector onto the
subspace of a symmetry: `from`, the projected sector, and a transform
`T` whose columns are the projected basis vectors in the Fock basis of
the sector. `T` is held as a dense matrix or as the data of the symmetry
it comes from, the orbits of a translation or the images of an
involution. The projection onto an irreducible representation the sector
does not hold is the empty projection: held without data, it has no
column and no transform, `is_empty` telling, and no matrix is ever built
for it. A `DenseMat` has at least one row and one column: its
constructors (`zeros`, `zeros_shape`, `identity`, `from_vec`, `from_real`)
panic on a shape with a zero, and so does `Csr::to_dense` for a matrix
without a row or a column.

 * `Z2::projection(parity)` and `Translation::projection(momentum)` give
   the structured forms `ProjectionRepr::Images` and
   `ProjectionRepr::Orbits`, respectively;
   `Z2::dense_projection` and `Translation::dense_projection` are
   `projection(..)?.into_dense()`, the dense transform of the same
   matrix. `Z2::projection` gives the dense one, once the budget is
   checked, when a phase is not exactly `+1` or `-1`: a symmetry with
   imaginary phases projects dense. `Su2::projection`, `Projection::new`
   and `Projection::identity` give dense transforms; `Projection::new`
   refuses a transform without one row per state of its sector, a sector
   without a state included, the empty projection being the one a symmetry
   gives. For an eigenspace or
   a momentum without a state `dense_projection` is refused with
   `Error::InvalidInput` naming it.
 * `transform()` returns the dense matrix: the one held, or the one
   generated from the data the first time it is asked for and kept from
   then on; a clone generates it again. It panics for the empty
   projection, which holds no transform, and when the matrix exceeds the
   dense budget of 2 GiB: such a projection is for the entries that act
   on its data. Inside the crate `materialize` and `into_dense` return
   `Error::InvalidInput` for the empty projection and
   `Error::CapacityExceeded` instead, before anything is allocated.
   `len`, `is_empty`, `from` and `held_states` generate nothing.
 * A projection is held in one of its forms: a dense transform, or the
   canonical data of a structured one, the orbits of a translation or
   the images of an involution, never the matrix. The constructor of the
   data checks it (the involution, the phases, the lengths, the order
   and the momentum, the period of every orbit, a position in one orbit
   at most) and the tables of the action are built on first use.
 * `build_blocks` returns structured projections for the blocks of the
   momenta alone or with the Fock methods (`Orbits`), of two
   translations (`Orbits2`) and for those of the involution with the
   Fock methods (`Images`); the blocks of the point group, of `Su2`, of
   `SuN` and of every mix of two symmetries are dense, and a sector a
   symmetry leaves stays a Fock block. An involution
   that leaves the sectors, the particle-hole transformation with the
   translation, keeps dense blocks.
 * A large block is built on its own: `Translation::new` or `Z2::new`
   once the sector, then `projection` for the one block wanted, dropped
   once used. `build_blocks` builds every block of its sectors, which
   on a sector of `1e7` states is the one thing not to do.
 * `src/blocks/transform.rs` owns the basis transforms. Neither operation
   requires a Hamiltonian or a placeholder operator. The lift of a vector
   `x` of the block is `u = T x`: `u[s] = T[s, a] x[a]` for a state `s`
   of the sector in the
   column `a`, `0` for a state in no column. The restriction of a
   vector `z` over the states of the sector is `y = T^dag z`:
   `y[a] = sum_s conj(T[s, a]) z[s]` over the states of the column `a`.
   Through a dense transform the lift walks the rows and the
   restriction the columns, a row read once for all its columns. For
   the orbits a state is placed by its orbit and its rotation and takes
   `sign e^{-i k r} / sqrt(period)`; for the images it takes the entry
   of its column, `1 / sqrt 2` for a member of a pair and `1` for a
   fixed state of the parity.

## Projected action

On a projected block the entries without a dense matrix act through the
compression `T^dag O T`: a vector of the block is lifted to the states
of the sector, `T x`, the operator is applied there by the rows path,
and the image is restricted, `T^dag (O T x)`. A structured block
generates nothing dense; a block held as a dense transform is taken the
same way, through its transform.

 * The operator is whatever it is on the sector, compressed. One the
   symmetry does not leave invariant is accepted and gives its
   compression, exactly as `Expr::assemble_projected` would; whether a
   block is invariant under an operator is `check_block_invariance`, a
   check apart that these entries do not make. The leak rule is the one
   of `Expr::transitions` on the sector.
 * Hermitian, when the entry asks it, means Hermitian on the states the
   block holds, the members of its orbits or the representatives of its
   columns with their images, with the absolute tolerance of the sector;
   a dense transform asks every matrix element of the sector. This is
   more than the compression being Hermitian, which an operator can be
   without being so on the held states: `c^dag_0 c_1 + c^dag_1 c_0 +
   c^dag_2 c_3` compresses to a Hermitian operator on the parity blocks
   of the particle-hole transformation, and is refused.
 * A product on a structured block needs two vectors over the states of
   the sector beside those of the block, the lifted vector and its
   image; `ftlm` counts them in its budget.
 * A dense transform is borrowed from the block and charged nowhere; its
   restriction is the same bit for bit with one thread or many, the sum
   of a column taken in the order of the rows.
 * The product agrees with the assembled block within
   `1e-13 (1 + |y|_inf)`, the diagonal and the quadratic form as much;
   the entries agree with the dense path on the eigenvalues within
   `1e-10` and on the expectations within `1e-12`.

## Green's functions

With `c` any fermionic operator and `beta` the inverse temperature:

* `G(tau) = -<T c(tau) c^dag(0)>` and `rho = -G(beta)`.
* `G(0^+) = -(1 - n)`.
* `G^R(t) = -i theta(t) <{c(t), c^dag}>`,
  `G^>(t) = -i <c(t) c^dag>` and `G^<(t) = +i <c^dag c(t)>`.
* `theta(0) = 1/2` is used only when an equal-time real-time value is
  requested explicitly; a two-time block takes the equal-time limit
  as `t^+`.
* The Lehmann sums shift the energies by the ground-state energy
  before exponentiating.
* Matsubara requests require finite `beta > 0`, indices in the closed
  interval `[-2^52, 2^52]` and finite frequencies. This includes combined
  indices of higher-order transforms. An infinite-temperature state is
  valid for static quantities, not for Matsubara transforms.
* `spectral_function` returns the real part of a channel of the Hermitian
  spectral matrix. For complex hopping, this need not be the negative
  imaginary part of the retarded entry divided by pi.

## Masked thermal weights

`ThermalState::truncate(cutoff)` masks every eigenstate whose normalized
weight `w_n / Z_shift` lies below `cutoff`: its weight is set to exactly
zero and the state flags it, nothing else changes (no eigenstate is
removed, `emin`, `Z_shift`, the other weights and the diagonalization
stay, and so do the intermediate states and the energies of the
propagation). The returned `MaskedThermalState { state, omitted }` reports
`omitted`, the sum of the masked weights over the `Z_shift` before the
masking, including all earlier cuts. A cutoff of zero adds no mask;
the evaluations are then
those of the state itself, bit for bit; a cutoff outside `[0, 1)` or one
that would mask every state is refused.

The thermodynamics of the truncated state keep the `Z_shift` of the
whole state: `ln_partition_function` and `free_energy` are those of
the untruncated state, while `energy`, `heat_capacity` and `entropy`
take the masked weights over that `Z_shift`, the kept ones summing to
`(1 - omitted) Z_shift`.

A masked state is no origin of a trace and counts with the weight zero.
The evaluators fall into four classes:

* Linear traces (`expectation`, `expectation_matrix`, `density_matrix`,
  `n`, `d`, the thermodynamic quantities, `reduced_thermal`) carry the
  masked weight on their single end:
  `|<O>_truncated - <O>| <= omitted * max_n |<n|O|n>|`.
* The time-ordered functions of the imaginary time (`SingleParticleGreen::tau`,
  `Susceptibility::tau`, `MultiTime::tau`,
  `TwoParticle::tau`, the chains of the three-point functions) mask the
  actual origin of the trace alone: a chain carries the masked weight
  of its origin, its propagation exponents are unchanged, and a chain
  whose origin is masked is left out as a whole. This is the trace over
  the unmasked states, `(1/Z) sum_{m unmasked} w_m <m|O(t_1) ... |m>`;
  the difference to the untruncated function is bounded by `omitted`
  times the largest value the kernel `<m|O(t_1) ... |m>` takes on a
  masked state, which is not small near a corner of the time cube when
  a masked state lies above an occupied one.
* The Matsubara transforms (`LehmannTerms::imfreq`,
  `Susceptibility::imfreq`, `TwoParticle::imfreq`, `ThreePoint::imfreq`,
  `ConnectedTwoParticle::imfreq`) are the transforms of the masked
  functions of the imaginary time: every kernel term is
  integrated from its origin,
  `-p_m K_mn expm1(beta (i w - Delta_nm)) / (i w - Delta_nm)` with the
  masked origin population `p_m` and `Delta_nm = E_n - E_m`, the states
  met on the way keeping their weight. With the fermionic
  `exp(i w beta) = -1` this is `p_m K_mn (1 + exp(-beta Delta_nm)) /
  (i w - Delta_nm)`: it is not the sum with both populations masked.
* The retarded and commutator kernels (`SingleParticleGreen::spectral_function`,
  `SingleParticleGreen::anticommutator`, `greens_gtr`, `greens_les`, `greens_ret`,
  `LehmannTerms::retarded`, `LehmannTerms::moment`) weight both ends with the
  masked populations, fermionic `p_m + p_n`, bosonic `p_m - p_n`; the
  anticommutator, the integral of the spectral function, is
  `1 - omitted`.

The `thermal_cutoff` of a term list prunes a term only when both of its
weights lie below it; it acts on the masked weights and is not merged
with the masking. The poles touching a masked state are not merged.
After the masking the relations that rest on the KMS condition (a
function of the imaginary time against its anticommutator continuation,
the Matsubara transform against the retarded one) no longer hold
exactly: their difference is estimated from `omitted` and the size of
the evaluated kernel, not by an unconditional `O(cutoff)`. The
representations carry the masks and the weights before the masking.

## Lehmann representation over the low states

`lehmann_low(h, space, blocks, beta, opts)` (`src/greens/low.rs`)
is
`lehmann_single` where no block can be diagonalized as a whole: the
channels of `LehmannLowOpts::channels` over the low states
`diagonalize_thermal` keeps of the Fock blocks. It returns a
`LowEnergyGreen { green, bound, emin, z_kept, capped }`, `green` a
`SingleParticleGreen` whose evaluations are those of any other.

The retained states are the origins of the trace, normalized by `Z_K`.
They do not limit the space of intermediate states. Build both images
`c^dag |s>` and `c |s>` from each retained state. A transition with both
ends retained occurs once. In the orthogonal complement, the Krylov
states of the addition channel supply masked columns and those of the
removal channel supply masked rows. This preserves the anticommutator
and the spectral moments when the empty state has negligible thermal
weight. Imaginary time still uses only unmasked origins, as above.

The low kernels and their working vectors count against `opts.budget`.
`opts.krylov` limits each Krylov basis separately. The omitted-weight
estimate describes the thermal trace, not the accuracy of this Krylov
approximation. A hard cap can split a degenerate level; the trace then
uses the particular states retained.

## Retarded response

`linear_response(state, a, b)` builds the retarded response `<<A; B>>^R` of
two operators of the same parity, every term alike, `A` evolving in time and
coming first, the order of `susceptibility`:

* `<<A; B>>^R(w) = sum_{mn} (p_m - xi p_n) <m|A|n><n|B|m> /
  (w - (E_n - E_m) + i eta)`, the commutator `xi = 1` for an even pair,
  the anticommutator `xi = -1` for an odd one: `-i` times the Fourier
  transform of `<[A(t), B]>` or `<{A(t), B}>` over the positive times,
  the negative of the Kubo susceptibility of an even pair. The poles sit
  at `E_n - E_m`. With `A = c_a` and `B = c^dag_a` it is the retarded
  Green's function behind `SingleParticleGreen::spectral_function`.
* `LinearResponse::spectral_function` is `- Im <<A; B>>^R(w + i eta) / pi`; its
  integral is the anticommutator `<{A, B}>` for an odd pair, the real
  part of the commutator `<[A, B]>` for an even one, zero for a
  Hermitian pair, whose two lines weigh the same.
* `LinearResponse::absorption` is `sum_{mn} p_m |<n|B|m>|^2 L(w - (E_n - E_m))`
  and `LinearResponse::emission` is
  `sum_{mn} p_n |<n|B|m>|^2 L(w + (E_n - E_m))`, over all pairs of
  blocks linked by `B`. A missing reverse link of `A` makes the response
  kernel zero but does not remove either spectral strength. `L` is a
  Lorentzian of half width `eta`,
  `(eta / pi) / (x^2 + eta^2)`, or a Gaussian of standard deviation
  `sigma`, both of unit integral.
* The populations are those of the thermal state, a state masked by
  `ThermalState::truncate` counting with the weight zero at both ends.

## Nonlinear response functions

`nonlinear_response(thermal, a, b, first, second, third)`
gives the response functions of the observable `B = b` to the
perturbation `-E(t) A`, `A = a`, on the thermal state, in the time
domain (`hbar = 1`), the real parts.

* `R^{(n)}(g_1, ..., g_n) = i^n <[[[B(T_0), A(T_1)], A(T_2)], ...,
  A(T_n)]>`, the nested commutator of Mukamel, PRE 68, 021111 (2003),
  with the absolute times `T_0 = g_1 + ... + g_n`, `T_j = g_{j+1} + ...
  + g_n` and `T_n = 0`: `g_1` the interval between `B` and the nearest
  `A`, `g_n` the one between the two earliest `A`, every `g_j > 0`. The
  orders `n = 1, 2, 3` are the slices `first`, `second` and `third`,
  one value returned per point.
* The average is the thermal one, `sum_n p_n <n| ... |n>`, a state
  masked by `ThermalState::truncate` counting with the population zero.
  The operators are taken at the time `0`, their coefficients held
  constant, and must be Hermitian: `max |O_nm - O_mn^dag|` is taken
  against `1e-12` times the Frobenius norm, as `Csr::check_hermitian`
  does.
* `i^n` times the nested commutator of Hermitian operators is real on
  a thermal state. The real part is returned, and an imaginary part
  above `1e-12` times the scale is `Error::InvalidInput`, the scale
  being the larger of the largest real part and the largest population
  times the modulus of a value of an ordered product. An order
  vanishing by a symmetry is rounding alone, its real part as much as
  its imaginary one, and is returned as zero.
* The first order is minus the retarded response of `linear_response`:
  `linear_response(thermal, b, a)` gives `<<B; A>>^R(t) = -i <[B(t), A]>`
  for `t > 0`, and `R^{(1)}(g) = i <[B(g), A]>`. Under the drive
  `- lambda E(t) A`, with the pulse over at the time `t`,
  `<B(t)> = <B> + sum_n lambda^n L_n(t)` with
  `L_n = int R^{(n)}(g) prod_j E(t - s_j) dg` over the ordered
  intervals, `s_j = g_1 + ... + g_j`. The perturbation series of
  `evolve_state` is the one of the pulse it is given, sampled at the
  midpoints of its steps.
* `diagonalized` is the diagonalization the thermal state was built
  from, `thermal.diagonalized()`; one of other blocks is refused. The
  propagation is dense, `Diagonalized::connect` giving both operators
  between the eigenstates of every pair of blocks. The dimension of the
  whole diagonalization is admitted by the dense budget before
  anything is built, `Error::CapacityExceeded` otherwise; an interval
  that is not finite and positive is `Error::InvalidInput`, and so is
  an operator taking a state of a block outside the diagonalization.

## Atomic shells

The atomic presets (`wigner_3j`, `gaunt`, `angular_momentum`, `spin_orbit`,
`crystal_field`, `CoulombTensor`, `Expr::from_coulomb`) follow the conventions
of `EDRIXS` wherever the two share a basis; `tests/edrixs_fixtures.rs`
compared them with the outputs of `EDRIXS 0.4.0`.

* The real spherical harmonics are those of `EDRIXS` (`tmat_c2r`):
  `Y_{l,0}` is the complex harmonic `Y_l^0` with the Condon-Shortley
  phase; for `m > 0`, `Y_{l,-m} = (Y_l^{-m} + (-1)^m Y_l^m) / sqrt(2)`
  is the harmonic of the cosine (`x`, `xz`, `x^2 - y^2`) and
  `Y_{l,m} = i (Y_l^{-m} - (-1)^m Y_l^m) / sqrt(2)` the one of the sine
  (`y`, `yz`, `xy`). The change of basis is unitary: `Y_{l,m} =
  sum_mu t[mu][m] Y_l^mu` and an operator `O` of the complex harmonics
  becomes `t^dag O t` in the real ones.
* The orbitals of a shell are in the order of `EDRIXS`: `p` is
  `(x, y, z)`, `d` is `(3z^2 - r^2, zx, zy, x^2 - y^2, xy)`, `f` is
  `(z(5z^2 - 3r^2), xz^2, yz^2, z(x^2 - y^2), xyz, x(x^2 - 3y^2),
  y(3x^2 - y^2))`: the magnetic numbers `-1, 1, 0` for `p`, then
  `0, -1, 1, -2, 2, ...` from `d` on. A spin orbital of a shell is
  `2 a + s`, the orbital `a` and the spin `s` (0 up, 1 down); several
  shells follow one another.
* `wigner_3j` takes the angular momenta and the projections doubled and
  evaluates Racah's formula with integer factorials. `gaunt(l1, m1, l2,
  m2, l3, m3)` is `int Y_{l1,m1} Y_{l2,m2} Y_{l3,m3} dOmega` for the
  real harmonics, zero when a selection rule fails: an odd sum of the
  three angular momenta, a violated triangle inequality, an odd number
  of sine-like harmonics (the product must be even under `y -> -y`). No
  published
  table of the real coefficients was available with a stated
  convention: the values are locked by the closed forms of the `p` and
  `d` harmonics, derived from the moments of the unit sphere
  `int x^a y^b z^c dOmega = 4 pi (a - 1)!! (b - 1)!! (c - 1)!! /
  (a + b + c + 1)!!` for even `a`, `b`, `c` (for instance
  `int z^2 z^2 (3z^2 - r^2) = sqrt(5 / pi) / 7`, `int x x (3z^2 - r^2)
  = -sqrt(5 / pi) / 10`, `int x y (x^2 - y^2) = sqrt(15 / pi) / 10`), by
  the expansion of a product of two harmonics and by the Slater tensors
  of `EDRIXS`, which carry the complex coefficients and the change of
  basis.
* `angular_momentum(l)` returns an `AngularMomentum { z, plus, minus }`,
  `L_z`, `L_+` and `L_-` of the orbitals alone, in the real basis; the
  three operators obey `[L_z, L_+-] = +- L_+-` and `L^2 = l (l + 1)`.
* `spin_orbit(l, zeta)` is `zeta [L_z S_z + (L_+ S_- + L_- S_+) / 2]`
  in the spin orbitals `2 a + s`: the levels are `-(l + 1) zeta / 2`
  (`j = l - 1 / 2`, `2l`-fold) and `l zeta / 2` (`j = l + 1 / 2`,
  `2l + 2`-fold); it is `atom_hsoc(case, soc)` of `EDRIXS` for the
  `p`, `d` and `f` shells, and refuses a `zeta` that is not finite.
  Its projection onto `zx`, `zy`, `xy` is
  `atom_hsoc('t2g', zeta)` of `EDRIXS` (the sign of the effective
  angular momentum is theirs).
* `crystal_field` returns the field of a `d` shell in the basis above,
  without the spin: the same block for the spin up and for the spin
  down, `with_spin(h)` of `src/dense/matrix.rs`, `h (x) I_2` over the
  spin orbitals `2 a + s`, is the matrix for `Expr::from_one_body`.
  The cubic field puts `e_g` at `0.6 10Dq` and `t_2g` at `-0.4 10Dq`.
  The tetragonal field adds `- 2 Ds - 6 Dt` to `3z^2 - r^2`,
  `- Ds + 4 Dt` to `zx` and `zy`, `2 Ds - Dt` to `x^2 - y^2` and `xy`;
  the `d1` and `d3` of `EDRIXS` are `E(xy) - E(zx) = 3 Ds - 5 Dt` and
  `E(x^2 - y^2) - E(3z^2 - r^2) = 4 Ds + 5 Dt`. The square planar field
  is the tetragonal one at `Dt = 2 10Dq / 35`.
* The trigonal field `(Dq, Dsigma, Dtau)` is the one of Sugano, Tanabe
  and Kamimura (`CrystalField::Trigonal { ten_dq, dsigma, dtau }`, its
  `ten_dq` being `10 Dq`), with the threefold axis along `[111]` of the
  cubic axes and the mirror plane through `x`: the diagonal of `t_2g` is
  `- 14 Dtau / 9` with `- Dsigma - 20 Dtau / 9` between its orbitals,
  `e_g` sits at `7 Dtau / 3`, and `(3 Dsigma - 5 Dtau)` couples the `e`
  orbitals that descend from `t_2g` to those that descend from `e_g`:
  `V(3z^2 - r^2, zx) = V(3z^2 - r^2, zy) = -(3 Dsigma - 5 Dtau) /
  (3 sqrt(3))`, `V(3z^2 - r^2, xy) = 2 (3 Dsigma - 5 Dtau) / (3 sqrt(3))`,
  `V(x^2 - y^2, zx) = -(3 Dsigma - 5 Dtau) / 3`,
  `V(x^2 - y^2, zy) = (3 Dsigma - 5 Dtau) / 3`. The cubic splitting is
  `10 Dq`. The levels are the singlet `- 4 Dq - 2 Dsigma - 6 Dtau` and
  the doublets `(E_e + E_t) / 2 +- sqrt((E_e - E_t)^2 + 8 (3 Dsigma -
  5 Dtau)^2 / 9) / 2` with `E_e = 6 Dq + 7 Dtau / 3` and
  `E_t = - 4 Dq + Dsigma + 2 Dtau / 3`. The diagonal energies are Eq. (1)
  of C. Pathiraja et al., Phys. Rev. Research 7, 043139 (2025), and the
  off-diagonal element `sqrt(2) (3 Dsigma - 5 Dtau) / 3` between the two
  `e` pairs is that of J. R. Perumareddi, Z. Naturforsch. A 28 (1973),
  the opposite sign in the `C3v` setting of the Crispy documentation
  (the two differ by the sign of one `e_g` partner). The passage from
  the cubic-parentage basis of the literature to the fixed real basis is
  a derivation of `RustED`: it is checked by the `D3d` symmetry of the
  matrix, by the levels and by the limit `Dq = Dtau = 0`, where the
  `t_2g` block is `cf_trigonal_t2g(-Dsigma)` of `EDRIXS`.
* `CoulombTensor` holds the unsymmetrized matrix elements
  `U_{ijkl} = <ij| V |kl>` of `order` spin orbitals, read by `order()`
  and `elements()` and built by `new`, `from_slater` or `from_kanamori`,
  which hold the `order^4` elements finite; real and with the
  symmetries `U_{ijkl} = U_{jilk} = U_{klij} = U_{lkji}`; the
  interaction is `Expr::from_coulomb`, `1 / 2 sum U_{ijkl} c_i^dag c_j^dag c_l
  c_k`. With the Slater integrals,
  `U_{ijkl} = delta_{s_i s_k} delta_{s_j s_l} sum_k F^k sum_m c^k(m_i, m_k; m)
  c^k(m_j, m_l; m)`, where `c^k(m, m'; q) = sqrt(4 pi / (2 k + 1)) int
  Y_{l,m} Y_{k,q} Y_{l',m'} dOmega` and the sum runs over the `2 k + 1`
  real harmonics of the degree `k` (the addition theorem). Within a
  shell `F^k` is its direct Slater integral for `k = 0, 2, ..., 2 l`,
  the exchange of equivalent electrons being the direct integral.
  Between two shells `a` and `b` the direct integrals `F^k` scatter the
  electrons one by one (`a` stays `a`, `b` stays `b`) for
  `k = 0, 2, ..., 2 min(l_a, l_b)` and the exchange ones `G^k` interchange
  the shells for `k = |l_a - l_b|, ..., l_a + l_b`. The `d^2` levels are
  the free-ion ones (`F0 - 8 F2 / 49 - 9 F4 / 441` for `^3F`, `F0 -
  3 F2 / 49 + 36 F4 / 441` for `^1D`, `F0 + 7 F2 / 49 - 84 F4 / 441`
  for `^3P`, `F0 + 4 F2 / 49 + F4 / 441` for `^1G`, `F0 + 14 F2 / 49 +
  126 F4 / 441` for `^1S`).
* `EDRIXS` stores `umat[i, j, k, l]` of `f_i^dag f_j^dag f_k f_l` with
  the factor `1 / 2` and the last two indices swapped: in the same basis
  `U_{ijkl} = 2 umat[i, j, l, k]`, in the real basis after the change of
  basis on each of the four indices. The Kanamori tensor of `EDRIXS`,
  `get_umat_kanamori(norb, U, J)`, is `CoulombTensor::from_kanamori(norb / 2,
  U, U - 2 J, J)`; it fills the ordered index pairs only, so the two are
  compared through their two-electron Hamiltonians. The two-electron
  states of `EDRIXS` are the occupation lists of its spin orbitals with
  the same Jordan-Wigner sign as `RustED`, mode 0 the lowest bit.

## Atomic data

`configuration_of(element, key)`, `edge`, `edge_lines`, `atomic_elements`
and `configurations` (`src/atomic/data.rs`) read the atomic data of EDRIXS
built into the crate: the table of `src/atomic/table.txt`, embedded as
`TEXT` by `src/atomic/text.rs`, parsed at the first call and kept, 62
elements, 11,876 configurations and 1,411 edges. The
numbers are those
of the Cowan code (`rcn31`), relativistic Hartree-Fock values of the
free ions in eV, as EDRIXS 0.4.0 holds them in
`edrixs/atom_data/<Symbol>.json`
(https://github.com/anx_vm/edrixs), a free software under
GPL-3.0-or-later as RustED is. The header of `src/atomic/text.rs`
tells the source, the license, the format of the table and the check.

 * A configuration key names one to three shells, `3d8`, `3d9_2p5` or
   `3d0_4p1_2p5`, a shell being written `n l^N`. `Configuration`
    (`src/atomic/configuration.rs`) gives the `l` of the shells in
   `orbitals` and their electrons in
   `occupations`, the flat list of the Slater integrals in `slater` as
   the table holds it, and `soc`, one a shell. A record of a core hole
   holds one electron more in a valence shell and the core shell one
   electron short of its full count, `3d9_2p5` for the edge `L` of
   `Ni`: there the last `soc` is the core shell's. A shell of fewer
   than two electrons takes the record of the two-electron one, `4f0`
   and `4f1` of `Ce` the same.
 * An edge key, `K`, `L1`, `L2`, `L3`, `L23`, `M1` to `M5`, `M23`,
   `M45`, `N1` to `N7` with `N23`, `N45` and `N67`, `O1` to `O5` with
   `O23` and `O45`, `P1` to `P3` with `P23`, holds the energies `ene`
   and the widths `gamma`: one a line, two for a merged edge in the
   order of its lines, `L23` being `L2` then `L3`. `gamma` is the full
   width at half maximum: the half width of the Lorentzian is half of
    it, the `gamma_c` of EDRIXS. Two edges of the files, `O45` of `Pu`
    and of `U`, hold two energies and one width: the table gives them
    the width of `O4` and `O5` twice, one a line, and a unit test checks
    every merged edge against its two lines.
 * The flat `slater` list follows `slater_integrals_name` of
   `edrixs/utils.py`: one shell `[F_11]`, two shells `[F_11, F_12,
   G_12, F_22]`, three shells `[F_11, F_12, G_12, F_22, F_13, G_13,
   F_23, G_23, F_33]`. `F_aa` is `F^k` for `k = 0, 2, ..., 2 l_a`;
   `F_ab` for `a < b` is `F^k` for `k = 0, 2, ..., 2 min(l_a, l_b)`;
   `G_ab` is `G^k` for `k = |l_a - l_b|, |l_a - l_b| + 2, ..., l_a +
   l_b`, as many of either. The file holds a prefix, which the zeros
   EDRIXS pads on the right complete: `Ni 3d8_2p5` has seven numbers
   of the nine, `F_22 = [0, 0]` being the rest.
 * `Configuration::slater()` cuts the list into the `SlaterShells` of "Atomic
   shells" by the rule above; a list longer than the full one, or a
   number of shells out of one to three, gives `Error::InvalidInput`.
   `coulomb(scale)` multiplies the `F^k` of `k >= 2` and every `G^k` by
   the scale and leaves the `F^0`, which a model fixes otherwise and
   `with_f0` sets, one a shell, on the list completed to its full
   length. `zeta` scales the spin-orbit couplings. The table holds
   neither a scale nor a default of `U`.
 * An element, a configuration or an edge the table does not hold gives
   `Error::InvalidInput`. `atomic_elements()` gives the symbols in the order
   of the alphabet and `configurations(element)` the configurations of an
   element, the edges apart. A malformed embedded table, which the
   tests of the module rule out, panics with the line, the element and
   the key.
* The table was written from the files of the project environment by
  `atom_data_export.py`, and its `--check` read it back and compared
  it with them value by value: `0 differences` on the table shipped.
 * A spectrum of an ion built from the table alone, as
   `tests/edrixs_fixtures.rs` compared with EDRIXS (`atom_ni`, the
   `d^8` ion of nickel by the dipole transition; `atom_ce`, the `f^1`
   ion of cerium by the quadrupole one `2p -> 4f`): the initial
   states hold the valence shell alone, `3d8`, the ones with a core
   hole the core shell too, `3d9_2p5`, and the Hamiltonian of the
   initial states carries the level of the full core shell as well,
   the constant EDRIXS adds to both sectors. The `F^0`, zero in the
   table, are the `get_F0` of EDRIXS on the scaled integrals,
   `(2 F^2 + 2 F^4) / 63` for `d`, `2 F^2 / 25` for `p` and
   `4 F^2 / 195 + 2 F^4 / 143 + 100 F^6 / 5577` for `f`, `with_f0`
   giving them to the side of RustED. The `L2` edge lies `3 / 2` of
   the spin-orbit constant of the core shell above the `L3` one, the
   `f^1` ion at 366 eV: the grid of `atom_ce` spans the `L3` edge
   alone.

## jj basis

`jj_basis(l, s2)` of `src/atomic/shell.rs` is the basis of the
eigenstates `|j m>` of `l . S` of one electron of the orbital `l` and
the spin `s2 / 2`: the columns are the states, `j` from `|l - s|` to
`l + s` and `m` from `j` down to `- j` within a `j`; the rows are the
spin orbitals `2 a + s` of `spin_orbit`, the orbital `a` in the order
of `real_order` and the spin `s` the projection `s2 / 2 - s`. A state
is `sum T[row][column] |spin orbital>`: `T^dag H T` carries `H` from
the spin orbitals to the `jj` basis. The coefficients are those of
`clebsch_gordan` in the complex harmonics, the orbital rows changed
to the real ones by the unitary change `real_basis(l)` of
`src/atomic/harmonics.rs`, the matrix `t` of `Y_{l,m} = sum_mu t[mu][a]
Y_l^mu` that `to_real` applies. For the `f` shell and the spin 1/2
`T^dag spin_orbit T` is
the diagonal of `l / 2` for the eight states of `j = 7 / 2` and
`-(l + 1) / 2` for the six of `j = 5 / 2`; the phases of the states
follow the Clebsch-Gordan coefficients.

## f-shell crystal field

`crystal_field_wybourne` of `src/atomic/wybourne.rs` is a crystal
field of a `d` or an `f` shell in the form of Wybourne, `Wybourne { l,
terms }` with the terms `(k, q, Re B^k_q, Im B^k_q)` of `q >= 0`:
`V = sum_{k q} B^k_q C^k_q` with `C^k_q = sqrt(4 pi / (2 k + 1))
Y_kq`, a term of `q > 0` standing with its partner `B^k_{-q} =
(-1)^q conj(B^k_q)` and `B^k_0` real. In the complex harmonics the
matrix is `(V)_{m' m} = (2 l + 1) sum_{k q} B^k_q (-1)^{m'} (l 0 k 0
| l 0) (l -m' k q | l m)`, the integral of the three spherical
harmonics, then `to_real`: the field is Hermitian, real and of zero
trace, all three checked within `1e-14`. Refused: a shell beyond `f`,
a `k` that is not a positive even number at most `2 l`, a `q` outside
`0 ..= k`, a `B^k_q` that is not finite and an imaginary `B^k_0`. The
field of a `d` shell of `crystal_field` is untouched.

`Wybourne::cubic_f(b4, b6)` is the cubic field of an `f` shell, `B^4_0 = b4`,
`B^4_4 = sqrt(5 / 14) b4`, `B^6_0 = b6` and `B^6_4 = - sqrt(7 / 2)
b6`, its levels a triplet, a singlet and a triplet. For a `d` shell
`B^4_4 = sqrt(5 / 14) B^4_0` is the cubic field of `10 Dq = B^4_0 /
2.1`: `t_2g` at `- 4 / 21` and `e_g` at `6 / 21` for `B^4_0 = 1`.

The fields of `crystal_field` in the form of Wybourne, by
`ref_cf.py`. The tetragonal one is `B^2_0 = - 7 Ds`,
`B^4_0 = 2.1 10Dq - 21 Dt` and `B^4_4 = sqrt(5 / 14) 2.1 10Dq`, the
matrix of RustED being traceless. The trigonal one is, in the frame of
its threefold axis `[111]` turned to `z`, `B^2_0 = - 7 Dsigma`,
`B^4_0 = - 21 Dtau` and `B^4_3 = - 2 sqrt(70) Dq`: the matrix of
RustED is carried there by a rotation of the frame, the form of
Wybourne being tied to the axis of the field. The reference of the
field is `tests/fixtures/cf_f.toml`, the numerical integral over the
sphere of ten fields of complex `B^k_q`; the formula of the three
symbols is that integral within `1e-14` by exact arithmetic.

## X-ray spectroscopy

The core orbitals and the valence orbitals are ordinary fermionic modes
of one `Space`; a core hole is one electron less in the core shell.

* `Sector::from_occupations(space, groups)` is the sector in which
  every group of modes holds its number of fermions: the groups must
  cover the fermionic modes exactly once, and the factors that are no
  fermions, the bosons, lie in no group and are free, every level of
  theirs in the sector. The size is the product of the binomial
  coefficients and of the numbers of levels of the free factors,
  counted and charged to the budget before anything is allocated; the
  states are enumerated group by group through the next combination,
  never filtered out of the whole space; a sector with a free factor
  has no table of positions.
* `spectroscopy_sectors(space, h_initial, h_hole, transition,
  valence_occupations)` gives the sectors without a core hole, the
  initial and the final states, and those with one core hole, the
  intermediate states. The first are the valence `valence_occupations`
  over a full core shell. The absorption operator moves an electron
  from the core shell to the valence orbitals, so an intermediate state
  has one valence electron more: every valence group that holds a
  reachable valence orbital and is not full gives a sector with one
  electron more there and one less in the core shell. The bosons of the
  `space` are free in both kinds of sectors: a phonon coupled to the
  core hole is solved exactly on the truncated boson, its Hamiltonian
  being part of `h_hole`. `h_initial` must close on the sector without a
  core hole and `h_hole` on the sectors with one (`assembly::leaks` is
  zero), or the request is refused naming the Hamiltonian; the sectors
  with a core hole that `h_hole` couples
  are merged into one closed block. The absolute energy of the core
  level enters a spectrum once, as the `edge` added to the energies of
  the intermediate states.
* `Diagonalized::cross(other, d, from, t)` gives the blocks of `other`
  the operator `d` connects the block `from` of the spectrum to, with
  `V_q^dag T_q^dag D T_p V_p` between their eigenstates; the two spectra
  come from the same space and `d` must map every state of the block
  `from` into the blocks of `other`.
* A `Transition` names the core shell and the valence shell as shells
  of `4 l + 2` spin orbitals `2 a + s`, the orbitals in the order of
  `EDRIXS` (see *Atomic shells*); the core shell is always complete,
  the valence shell complete or a part of one, `valence_shell` telling
  which; of a complete shell the angular momentum follows from the
  number of the modes.
  The matrix elements are those of the normalized spherical tensors,
  `C^k_q = sqrt(4 pi / (2 k + 1)) Y_{kq}`: a linear polarization
  `epsilon` gives the dipole `epsilon . r^` and a quadrupole transition
  the operator `(epsilon . r^)(k . r^)` for the photon traveling along
  `k`, the contraction of the five spherical components of the
  symmetrized `epsilon (x) k` tensor with the `C^2_q`. In the complex
  harmonics they are the standard
  `sqrt((2 l_c + 1) / (2 l_v + 1)) C(l_c 0 k 0 | l_v 0) C(l_c m_c k q |
  l_v m_v)`; `RustED` evaluates them through the Gaunt coefficients of
  the real harmonics. The radial matrix element multiplies them.
* A part of a shell as the valence shell, `ValenceShell::Part { l,
  harmonics }`: the valence orbitals are listed as `valence[2 i + s]`,
  the orbital `i` of the spin `s`, and `harmonics[i]` is the index of
  its real harmonic among the `2 l + 1` of the shell in the order of
  `EDRIXS`, the `t_2g` orbitals `[1, 2, 3]` and the `e_g` ones `[0, 4]`
  of a `d` shell; `l` is at most `4`, every harmonic within the shell
  and once, two spin orbitals per harmonic, otherwise
  `Error::InvalidInput`. Every multipole takes a part, the isotropic
  light too for the dipole: the operator is the one of the shell with
  the rows of its other orbitals left out, the magnetic dipole being
  built over the whole shell and read by the harmonics; the core shell
  stays complete. Under isotropic light the strengths of the parts add
  up to the strength of the shell for every core orbital, the `e_g`
  and the `t_2g` parts of a `d` shell sharing it as `2` to `3`. The
  absorption of a `d^9` ion out of its `e_g` part, the `t_2g` orbitals
  full, is that of the whole shell, the lines apart by the interaction
  of the extra electron with the `t_2g` ones; the sectors of
  `spectroscopy_sectors` follow the valence orbitals listed.
* `IncidentLight::Circular { handedness: h, axis }` is the polarization
  `(e_1 + i h e_2) / sqrt(2) = -h C^1_h` in the transverse frame of the
  axis, the vector `e_1` lying in the plane of the axis and `z` (or
  being `x` when the axis is along `z`) and `e_2 = axis x e_1`, a
  right-handed frame with the axis: `h = +1` raises the magnetic number
  of the electron by one with the axis as the quantization axis.
  Isotropic light is the three linear polarizations `x`, `y`, `z`, a
  dipole transition alone; unpolarized light is the two linear
  polarizations transverse to its direction, for a quadrupole
  transition as well. The spectra are averaged over the channels of a
  light, the operators are never averaged.
* The scattering `Geometry` gives the outgoing direction
  `cos(angle) incoming + sin(angle) e` and its polarizations: the
  scattering plane holds the incident direction and, for linearly
  polarized incident light, its polarization, otherwise the first
  transverse vector of the incident direction; the `azimuth` turns the
  plane around that direction. The `sigma` polarization `incoming x e`
  is perpendicular to the plane, the `pi` polarization `outgoing x
  sigma` lies in it; head-on, both transverse polarizations are
  counted. An emission operator is the Hermitian conjugate of the
  absorption operator of the outgoing polarization,
  `D_out^dag = sum_{vc} radial <v| T |c>^* c_c^dag c_v`: the amplitude
  of the outgoing photon enters conjugated, the incident one does not.
  An unanalyzed polarization sums the intensities of its channels. A
  circular analysis, `PolarizationAnalyzer::Circular { handedness }` or
  `ScatteringGeometry::circular`, counts `(sigma + i h pi) / sqrt(2)` in
  the right-handed frame `(sigma, pi, outgoing direction)`, the rule of
  `IncidentLight::Circular` with the outgoing direction as the axis, the
  handedness `+1` or `-1` alone, otherwise `Error::InvalidInput`; the two
  circular channels sum to the unanalyzed spectrum as the two linear
  ones do.
* `EDRIXS` builds its transition operators from the Clebsch-Gordan
  coefficients `C(l_c m_c k q | l_v m_v)` in the complex harmonics,
  without the factor `sqrt((2 l_c + 1) / (2 l_v + 1)) C(l_c 0 k 0 |
  l_v 0)`. A dipole operator of `RustED` is
  `dipole_trans_oper(l_v, l_c)` times that factor, in the real basis
  after the change of basis; a quadrupole one is `2 / 3` times it
  applied to `sum_i quadrupole_polvec(epsilon, k)_i
  quadrupole_trans_oper(l_v, l_c)_i` for `epsilon` transverse to `k`
  (their operator is `3 (epsilon . r^)(k . r^) / 2`). The factor lives
  in the radial matrix element.

* `xas` is `I(omega) = sum_m p_m sum_n |<n| D |m>|^2 L(omega -
  edge - E_n + E_m)`: the populations `p_m` are those of the
  `ThermalState`, a masked state weighs nothing and a state of a
  population below `cutoff` is left out; the energies are the absolute
  eigenvalues of the two spectra, `edge` places the spectrum when the
  Hamiltonians do not carry the binding energy of the core level; `L`
  is the unit line shape of the broadening, a Lorentzian or a Gaussian.
  A spectrum is per polarization channel, the channels of a light are
  averaged by the caller.
* `rixs` is the Kramers-Heisenberg sum
  `I(omega_in, l) = sum_m p_m sum_f |A_f|^2 L(l - E_f + E_m)` with
  `A_f = sum_n <f| D_out |n> <n| D_in |m> / (omega_in - edge - E_n +
  E_m + i gamma_h)`: `d_in` lifts a state without a core hole into one
  with a core hole, `d_out` is the emission operator `outgoing_operators`
  gives, mapping the other way round. The final states are the blocks of
  the `initial` spectrum: they must hold every state the emission
  reaches, `Diagonalized::cross` refuses one that leaves them. The energy
  loss is the excitation energy `E_f - E_m` of the final state, the
  `edge` cancels in it; `gamma_h` is the Lorentzian half width of the
  core-hole lifetime, the final states take any unit line shape.
  Without `elastic` every final state of an excitation energy of at
  most `elastic_tolerance` is dropped, whatever the basis of a degenerate
  subspace; the channels of an unanalyzed polarization are summed by the
  caller.
* `xas_lanczos` and `rixs_lanczos` take the one-core-hole Hamiltonian
  and its Fock blocks instead of its diagonalization: the blocks must be
  closed under the Hamiltonian, Hermitian and free of shared states,
  while the final blocks of the `initial` spectrum may be projected. For
  an initial state `m` the resolvent is taken at the complex energies
  `z = omega - edge + E_m + i gamma`, `I = sum_m p_m -(1 / pi) Im <phi_m|
  (z - H_h)^-1 |phi_m>` with `phi_m = D|m>`, which is the Lorentzian of
  half width `gamma`. `xas_lanczos` takes a Lorentzian, with the half
  width of the broadening or the one a table of widths gives at the
  energy of every point of the grid, and takes a Gaussian or a Voigt
  profile from the lines of the Ritz states of the Krylov bases the
  resolvent certifies at the energies, `I = sum_m p_m sum_j w_j L(omega -
  edge - theta_j + E_m)` over the spectral measure of every hole block
  (`spectral_measure` of `src/krylov/resolvent.rs`); the line
  shape of `rixs_lanczos` applies to the final states as in `rixs`.
  The Lanczos parameters, `krylov`, `tolerance` and `budget`, come
  from a `ResolventOpts` argument: `XasOpts` and `RixsOpts` carry the
  line shape and the energies alone.
  The resolvent is solved on the Krylov space of the right-hand side,
  from 8 vectors doubled up to `krylov`, every incident energy of one
  initial state sharing one basis. Since `|(z - H_h)^-1| <= 1 / Im z`,
  the true residual `r = |b - (z - H_h) x_m|` of a solution bounds its
  error by `r / Im z`, computed with one more product per energy at
  every size of the basis: an energy is accepted once the bound is at
  most `tolerance` times the norm of its solution, the closeness of two
  successive approximations is no criterion, and an energy still
  uncertified on a basis that cannot grow is `Error::NotConverged`.

* `TransientState` is the density matrix of the states without a core hole
  in the eigenbasis of the Hamiltonian they evolve under:
  `TransientState::from_real_time` puts the phase `e^{-i (E_k - E_l) t}` on
  `SpectralQuench::initial`, `rho_kl(t) = M_kl e^{-i (E_k - E_l) t}`. A closed
  system keeps the populations of that eigenbasis under a
  time-independent Hamiltonian: the time dependence lies in the
  coherences alone. `TransientState::new` takes any finite Hermitian positive
  semidefinite matrix.
  `TransientState::from_states(spectrum, states)` builds the matrix out of
  recorded state vectors instead: a state `(weight, block, psi)` lies on
  the block `block`, in the basis of the block, the one `evolve_state`
  and `evolve_quench` record their states in, and
  `rho_block = sum w V^dag |psi><psi| V`, `V` the eigenvectors of the
  block, the weights taken as they are, the trace of the matrix of a
  state of unit norm. A state with a part outside the eigenvectors its
  block keeps, beyond rounding, is refused, as is one of a weight that
  is not finite or negative; a `Diagonalized` keeps every eigenstate of
  its blocks, so the former arises from a spectrum built by hand alone.
* `xas_transient` replaces the populations by the whole matrix,
  `I(omega) = (gamma / pi) sum_n sum_{m m'} <n| D |m> rho_{m m'}
  conj(<n| D |m'>) / [(omega - edge - E_n + E_m + i gamma) (omega -
  edge - E_n + E_m' - i gamma)]`: the amplitude of an intermediate state
  is the resolvent at `omega + i gamma`, the line is Lorentzian alone and
  the cutoff is not applied, a coherence carrying the weight of both of
  its states.
* `rixs_transient` fixes the phases the equilibrium line shape leaves
  open by its detection model: the lifetime of the final states is the
  real amplitude `g_f = sqrt(L)` on every path `(m, f)`,
  `I = sum_f sum_{m m'} rho_{m m'} C_fm C_fm'^* g_f(l - E_f + E_m) g_f(l -
  E_f + E_m')` with `C_fm = sum_n <f| D_out |n> <n| D_in |m> /
  (omega_in - edge - E_n + E_m + i gamma_h)`, so that the paths towards
  one final state interfere; a path of an excitation energy of at most
  `elastic_tolerance` has the amplitude zero unless `elastic`. For a
  diagonal matrix both spectra are those of `xas` and of `rixs` without
  any cutoff.
* The spectra were checked against `EDRIXS 0.4.0` on three models
  (the presets `siam`, `1v1c` and `2v1c` of `rusted xas`). To reproduce
  the operator of `EDRIXS` itself the radial matrix element of a
  `Transition` is the reciprocal
  of the factor above, `1 / (sqrt((2 l_c + 1) / (2 l_v + 1)) C(l_c 0 1 0 |
  l_v 0))`, the intensities going with its square. At `thin = pi / 2`
  the light of `EDRIXS` travels along `-z`, its `pi` polarization is
  `-x`, its `sigma` one `y` and its left circular polarization
  `(e_x + i e_y) / sqrt(2)`: `IncidentLight::Linear`, `IncidentLight::Circular` of
  handedness `1` for left and `-1` for right of the axis of propagation,
  `Geometry::pi` and `Geometry::sigma` of the scattering angle `thin +
  thout`. The energies are absolute, the edge at zero, and the Boltzmann
  weights those of `beta = kelvin_to_beta(T)` over every initial
  eigenstate.
* A spectrum agrees within `1e-8` of the peak of its channel by the
  diagonalization and `1e-6` by the Lanczos path, a slice of the
  scattering being held to the peak of its incident energy but never
  below `1e-6` of the peak of its channel. The eigenvalues of both
  Hamiltonians agree within `1e-9` before any transition is taken: the
  quickest way to tell a Hamiltonian from a transition operator apart.
* `CoulombTensor::from_slater` indexes its Gaunt coefficients by the
  degree `k / 2`: the exchange between two shells picks the degrees
  `|l_a - l_b| + 2 step`, and the slots below `|l_a - l_b|` stay empty.
  The exchange with an `s` shell is `G^l / (2 l + 1)` on every orbital
  of the shell `l`.

* Voigt, widths and rotations. `Broadening::Voigt { sigma, gamma }` is
  the convolution of a Gaussian of the standard deviation `sigma` and a
  Lorentzian of the half width `gamma`, `Re w(z) / (sigma sqrt(2 pi))`
  with `z = (x + i gamma) / (sigma sqrt 2)`, `w` the Faddeeva function
  of `src/lineshape/faddeeva.rs`: the four rational approximations of
  Humlicek (J. Quant. Spectrosc. Radiat. Transfer 27 (1982) 437), of a
  relative error of the order of `1e-4`, `3.8e-5` at most over the two
  hundred points of `tests/fixtures/lineshape.toml`, the lower half
  plane by `w(z) = 2 e^{-z^2} - w(-z)`. The profile tends to the
  Gaussian as `gamma -> 0` and to the Lorentzian as `sigma -> 0`, and is
  of unit integral within `1e-4`. The response of
   `src/response/linear.rs`, `xas`, `rixs`, `rixs_lanczos` and
   `rixs_transient` take it, the dynamical correlation functions with
   them since 2026-12-22; `xas_transient` broadens
   Lorentzian alone, its amplitude carrying the resolvent at the width
   of the broadening.
* `LineWidth::Constant` gives every line the width of the broadening.
  `LineWidth::AtLinePosition` samples a table at the energy of the
  absorption line in `xas` and `xas_vibronic`, or the energy loss in
  RIXS. `LineWidth::AtObservationFrequency` sets the imaginary shift at
  each observation frequency in `xas_lanczos`. These are different
  models. Interchanging them is rejected, and `xas_transient` accepts
  neither table. Both use a Lorentzian with positive finite half widths
  linearly interpolated on strictly increasing finite energies and held
  at the endpoints. The core-hole half width `gamma_h` is separate.
* A `FrameRotation` turns the local coordinate axes of the ion: a matrix
  whose columns are the local axes in the laboratory frame, a vector `v`
  of the laboratory reading `r^T v` in the local frame.
  `rotation_from_axes(x_axis, y_axis)` orthonormalizes two axes, the third being
  their cross product; `rotation_zyz(alpha, beta, gamma)` turns by the Euler
  angles `z - y - z` of the moving frame, and `rotation_zyz(0, pi / 2, 0)`
  makes the laboratory `x` axis the local `z` axis. The absorption and
  the emission operators are built from the light in the frame of the
  ion, so the spectrum of the ion seen in turned local axes is the
  spectrum of the light of `rotated_light`, which reads the
  polarization, the axis and the direction in the turned frame, or of
  the light and the geometry of `rotated_scattering`, which reads the
  incident direction too: the `azimuth` of linearly polarized light
  stands, its scattering plane being held by the polarization, and is
  taken again in the turned frame for the other light. A matrix that is
  not a rotation, columns of unit length, orthogonal, of determinant
  `1` within `1e-12`, is refused.
* Magnetic dipole and octupole. `TransitionKind::MagneticDipole {
  radial_l, radial_s }` is `(L + 2 S) . (k x epsilon)` within a shell:
  `k` is the `direction` given to `incoming_operators`, `epsilon`
  the polarization of `IncidentLight::Linear`, and the core and the valence
  shell are of one angular momentum, otherwise `Error::InvalidInput`.
  `L` acts on the orbital in the basis of the real harmonics, by
  `angular_momentum`, `2 S` on the spin by the Pauli matrices, and
  `radial_l` and `radial_s` weigh the two parts.
  `TransitionKind::Octupole { radial }` is the rank three part of
  `(epsilon . r^)(k . r^)^2`: the two factors `k . r^` go to the rank
  two, `sum_jk k_j k_k gaunt(2, m, 1, j, 1, k)`, then with
  `epsilon . r^` to the rank three, `(4 pi / 3)^(3/2)` aside, the sums
  over the Cartesian components `-1, 1, 0`; the selection rules are
  those of the last Gaunt coefficient, `|l_v - l_c| <= 3 <= l_v + l_c`
  and `l_v + l_c + 3` even. Both need the `direction` and take no
  isotropic light, and their emission operators are the Hermitian
  conjugates of the absorption ones, as for the dipole and the
  quadrupole. The octupole operators agreed with the numerical
  integration of the removed case `e3_angular` within `1e-12`.
* The isotropic absorption of a rank-two transition. The quadrupole
  takes no isotropic light. The `isotropic` channel of EDRIXS for a
  quadrupole spectrum is the average of its five components, each
  taken as the operator. The polarization tensors `q(e, k)` of
  `quadrupole_polvec` are of the norm `sqrt(3) / 2` for `e`
  perpendicular to `k` and isotropic in their five dimensions, so the
  average of the absorption over the perpendicular photon frames is
  `3 / 4` of that channel, and six frames reproduce it exactly: `e`
  along a cube axis and `k` along another, `4 / 15` a frame; both
  along the two diagonals of the face normal to the third axis,
  `8 / 45` a frame; `sum w q q^dag` is the unit over five.
  `isotropic_quadrupole` of `tests/edrixs_fixtures.rs` built the
  isotropic absorption of the `f^1` ion of cerium this way, on the
  path of the diagonalization in `spectra_from_atom_data` and on the
  Lanczos one in `the_quadrupole_absorption_of_cerium_by_lanczos`, a
  case run in a release build alone: `xas_lanczos` builds the action
  of the Hamiltonian on the states with a core hole at every call.
* Core-level photoemission. `xps` of `src/xray/xps.rs` is
  `I(Omega) = sum_c sum_n p_n sum_f |<f| c |n>|^2 L(Omega - edge -
  E_f + E_n)`: `cores` holds one removal `c` per channel, an operator
  of one annihilation alone, the channels adding incoherently, a spin
  sum being two channels of the caller; `final_spectrum` is
  diagonalized on the states of one core electron fewer, of the same
  space. `XpsOpts { omega, edge, cutoff, broadening }` takes every
  `Broadening`, every line of the width of the broadening; `cutoff`
  lies in `[0, 1)`, and the messages begin with `xps:`. The lines
  come from `thermal_lines` of `src/xray/lines.rs`, the collector of
  the absorption too, `(edge + E_f - E_m, p_m |<f| D |m>|^2)` over
  the initial states of a population not below the cutoff. The
  integral of the spectrum is the thermal occupation of the removed
  electrons, the channels summed. The spectra and the lines are those
  of `ref_xps.py` within `1e-10`.
* The photoemission out of a transient state. `xps_transient(rho,
  final_spectrum, cores, opts)` of the same file takes a
  `TransientState` in place of the thermal state: the amplitudes
  `<f| c |n>` are carried by the whole density matrix, the line shape
  is the real amplitude `g = sqrt(L)` on the path `(n, f)` as in
  `rixs_transient`,
  `I(Omega) = sum_c sum_f sum_{n n'} <f| c |n> rho_{n n'} conj(<f| c |
  n'>) g(Omega - edge - E_f + E_n) g(Omega - edge - E_f + E_{n'})`, so
  that the paths towards one final state interfere; every `Broadening`
  is taken, the `cutoff` is not applied, and for a diagonal matrix the
  spectrum is that of `xps` without any cutoff. The density matrix
  comes from `TransientState::from_real_time` after a constant quench
  or from `TransientState::from_states` out of the states an evolution
  recorded, under a drive too: `evolve_state` with `keep_state`,
  `from_states` and `xps_transient` give the photoemission at every
  recorded time. The space of `final_spectrum` must be that of the
  spectrum of `rho`.
* Vibronic spectra. `xas_vibronic` of `src/xray/vibronic.rs`
  is the absorption with the core hole coupled to a dispersionless
  phonon, `H_f + omega0 b^dag b + M (b^dag + b)`, the oscillator in
  its vacuum before the absorption: every electronic line of the
  weight `w` at `omega_i` becomes its Franck-Condon series, the copy
  `n` at `omega_i - M^2 / omega0 + n omega0` of the weight
  `w e^{-g} g^n / n!`, `g = (M / omega0)^2`, the factors by
  `franck_condon(g, n)`, not normalized. The copies of a line stop
  where the factors have accumulated `0.999999` or at
  `CoreHolePhonon { n_max }`, the first reached; a coupling of zero is the
  absorption itself, to the bit. The electronic lines come from
  `collect`, every copy takes the line shape at its own position, and
  a table of widths follows the copies. The series is the explicit
  diagonalization with a boson factor within `1e-8`: `Factor::Boson`
  in the space, `M n_h (b^dag + b)` with `n_h` the number of the core
  holes, the sectors by the fermion charges alone holding every
  occupation of the boson.

## Times

The `tstp + 1` convention of `nQIST` (a Hamiltonian piece labelled by
a time step applies to the interval that follows it) was handled by
the reference exporter of the removed fixtures. `RustED` works with
plain times `t` and does not replicate it.

`WignerTransform` (`src/greens/wigner.rs`) samples the central
times `T_j = j dt` and the differences `tau_k = 2 k dt`,
`G^W(T_j, tau_k) = G(t_{j+k}, t_{j-k})`, on the centers
`k_max <= j <= nsteps - k_max`, where the window `tau_max = 2 k_max dt`
is complete. The retarded component is defined on `tau >= 0` alone and
takes the one-sided trapezoid rule of the step `2 dt`, half a weight at
`tau = 0` and at `tau_max`; the lesser one is defined on both sides and
takes the two-sided rule, the two times exchanged for `tau < 0`, half a
weight at `+-tau_max` alone. Both use the same even window `g`:

* `A^W(T, omega) = -(1 / pi) Im int_0^inf e^{i omega tau} G^{R,W}(T, tau)
  g(tau) dtau` and `f^W = G^{<,W} / (2 pi i A^W)`, zero where `A^W` is
  below `1e-12`.
* On a stationary state `A^W = sum_l A_l A^g(omega - E_l)` and
  `f^W = sum_l f_l A_l A^g / sum_l A_l A^g` with the kernel `A^g` of the
  discrete window, of unit integral: `f^W` is the constant `f(eps)` on
  the support of a single pole and equals `f(omega)` at the pole alone.
* The windows are `Rectangular`, `Gaussian { sigma }` and
  `CosineTaper { taper }`; the transform needs `k_max >= 1` with
  `2 k_max <= nsteps` and a tracked mode.
* `A^W` drifts with `T` under a quench that does not commute with the
  initial Hamiltonian, as the `U` quench of a three-site Hubbard chain,
  and stays put when the two commute. The Hubbard dimer keeps a
  stationary `A^W` under its `U` quench although the two Hamiltonians do
  not commute: there the lesser component carries the time dependence
  and `f^W` drifts.

The blocks of `OperatorEvolution::piecewise` (`src/realtime/evolution.rs`,
`src/blocks/layout.rs`) are Fock sectors or projections from `build_blocks`,
the parents of which are disjoint: the evolution runs on the union of the
parents, the whole space or the sectors kept, and the thermal state is
the one of the blocks given. With Fock blocks alone the operators are
matrices on the union, read block by block, and a step that mixes the
blocks turns the propagation dense on the union. Once a block is
projected every operator is a sparse matrix from each parent to the
union, read between the blocks one basis vector at a time through the
lift and the restriction of the block (`BlockBasis::lift`,
`BlockBasis::restrict`: a structured projection asks no dense transform),
and `h0`, every step and every tracked operator must keep the blocks:
one whose image leaves them, by more than `1e-10` of one and its largest
element, is refused. A block listed twice is refused, a parent shared by
projected blocks is not. The stored blocks are those between the
projected blocks and the traces are those of the Fock sectors: the
momentum blocks of the four-site Hubbard ring and its particle-number
sectors give the same Green's functions within `1e-12`.
`OperatorEvolution::block(p)` and `OperatorEvolution::n_blocks` name the
blocks. A step that keeps projected blocks is billed `32 sum_p d_p^2`,
its diagonal blocks and their propagator, no matrix on the union
standing beside them.

A driven Hamiltonian `h(t)` is integrated by two rules, both piecewise
constant for `OperatorEvolution::piecewise` (`src/realtime/drive.rs`, the
fourth-order rule in `src/realtime/magnus.rs`).
`drive` is the midpoint rule, of the second order, `drive_fourth_order`
the commutator-free fourth-order Magnus rule of `fourth_order_steps`: the
step `k` is two half steps of the constant Hermitian Hamiltonians
`((3 + 2 sqrt 3) h(t_k + c_1 dt) + (3 - 2 sqrt 3) h(t_k + c_2 dt)) / 6`
and `((3 - 2 sqrt 3) h(t_k + c_1 dt) + (3 + 2 sqrt 3) h(t_k + c_2 dt)) / 6`,
`c_1 = 1/2 - sqrt 3 / 6` and `c_2 = 1/2 + sqrt 3 / 6` the nodes of the
two-point Gauss rule, the first one acting first. The half step between
the two is a stage of the rule, of the second order alone: the evolution
of `drive_fourth_order` stores the operators at the steps `t_k` alone,
through the stride of `OperatorEvolution::strided`, `nt` steps of `dt`
with every value stored of the fourth order, the memory that of the
midpoint rule at the same `dt`. Under the non-commuting drive
`a(t) sigma^x + b(t) sigma^z` the distance of two evolutions shrinks by
four at each halving of the step under the first rule and by sixteen
under the second; `halving_error` measures it, and `drive_refined`
halves the step until it falls below a tolerance, the finer evolution
lying then a fifteenth of the distance from the limit. The weights of
the two half steps were told apart by the order measured, four for the
sequence taken the wrong way round, sixteen for the right one.

The out-of-time-order correlator `OperatorEvolution::otoc(w, v)`
(`src/correlation/otoc.rs`) is `F(t_n) = Tr[rho0 W^dag(t_n) V W(t_n) V]` with
`V` at `t = 0`, for two
operators in the index space of the stored operators of an `OperatorEvolution`:
the tracked annihilation operators first, then the observables of
`TrackSpec`, the index space of `OperatorEvolution::expectation`. `W` need
not be Hermitian, its adjoint is the one of the stored blocks. The trace
is the chain contraction `OperatorEvolution::chain`: the blocks of the factors
are multiplied along the chains of blocks and traced, with the weights
of the block the chain returns to, over the chains that close, then
divided by `Z_shift`. No parity is required, the product being of an
even parity on its own. `F = 1` when `W = V` is Hermitian, unitary and
conserved; `1 - Re F` is the symmetric correlator
`Tr[rho0 [W(t), V]^dag [W(t), V]] / 2` for Hermitian unitary operators.

`OperatorEvolution::correlator(chain)` is the thermal average `<X_1(t_n1)
... X_m(t_nm)>` of the tracked observables of `chain`, each `(observable,
time, dagger)` an observable by its index in
`OperatorEvolution::expectation` at the time `t_n`, its adjoint for
`dagger`: the chain contraction above on the indices of the observables,
a chain of two a two-time correlator. The Green's functions of the modes
are `greens_gtr`, `greens_les` and `greens_ret`.

The mixed branches `OperatorEvolution::greens_mixed` and
`OperatorEvolution::greens_mixed_transpose` (`src/greens/operator.rs`)
are
`G^{t tau}(t_n, tau) = -(1 / Z) Tr[e^{-(beta - tau) H0} c(t_n) e^{-tau H0}
c^dag]` and
`G^{tau t}(tau, t_n) = +(1 / Z) Tr[e^{-(beta - tau) H0} c^dag e^{-tau H0}
c(t_n)]`: the real-time branch is the stored Heisenberg operator, the
imaginary-time one the initial Hamiltonian. Their kernel is
`<a|c(t_n)|b><b|c^dag|a>`, `c^dag` at `t = 0`; `G^{t tau}` carries
`e^{-(beta - tau) e}` on the rows of a block pair and `e^{-tau e}` on the
columns, `G^{tau t}` the other way round. An `OperatorEvolution` keeps `beta` and
the eigenvalues of the blocks of `H0` shifted by `E_min` for these
weights, which never come from the Boltzmann weights, that may have
underflowed. `tau` lies in `[0, beta]`: at `tau = 0` and `tau = beta` the
branches are `-i G^>`, `i G^<` and `-i G^<`, `i G^>`; at `t = 0` they are
`G(tau)` and `-G(beta - tau)`.

`floquet` (`src/realtime/floquet.rs`) computes `FloquetSpectrum` from the
one-period propagator `U(T, 0)` of a driven Hamiltonian by the midpoint
rule of `drive`, `period / dt` a whole number, the step `k` assembled at
`t_k`: the propagators are accumulated block by block while every step
keeps the blocks (`cumulative` in `src/realtime/steps.rs`). Only
Hermitian solvers enter: the cosine `(U + U^dag) / 2` and the sine
`(U - U^dag) / (2 i)` commute; the eigenvectors of the cosine are
gathered into clusters of eigenvalues within
`max(1e-12, 10 ||U^dag U - I||)`, and the sine resolves the vectors of a
cluster. The phase of a state is `v^dag U v`; as `U(T) = e^{-i H T}`, the
quasi-energy is the angle of the phase over the period, the other way
round, folded into `(-Omega / 2, Omega / 2]`, `Omega = 2 pi / T`. Every
state is checked by its residual `||U v - e^{-i eps T} v||`, which may not
exceed the tolerance of the clusters by a factor of `100`. `floquet_error`
matches the quasi-energies of a halved step on the circle; the distance
is of second order in the step. The circularly driven two-level system
`H(t) = Delta sigma_z + A (cos Omega t sigma_x + sin Omega t sigma_y)` has
the quasi-energies `Omega / 2 +- sqrt((Delta - Omega / 2)^2 + A^2)`: in
the rotating frame the Hamiltonian is `(Delta - Omega / 2) sigma_z + A
sigma_x` and the rotation over a period is `-I`. The Sambe space of the
tests keeps the states whose eigenvectors live on the central components:
the ones next to the edge of the truncation are off.

The Floquet Green's function `floquet_green`
(`src/greens/floquet.rs`) takes a stationary state over the
Floquet states of `floquet` and resolves the micromotion in the photon
index: `m^{(n)}_{BA}` is the coefficient of `e^{-i n Omega t}` in
`<u_B(t)| c |u_A(t)>`, `|u_A(t)> = e^{i eps~_A t} U(t, 0) |u_A>`, taken
from the states at the step times of the period by a discrete Fourier
sum over `|n| <= photons`; the period is run three times, one propagator
held at a time. The state is `FloquetState`: `Prepared` the thermal
state of an undriven Hamiltonian, taken as its block-diagonal part over
the multiplets, the states of equal quasi-energy (`1e-8 Omega`), since
the coherences within a multiplet survive the stroboscopic evolution;
`Gibbs` the weights `e^{-beta eps~}` in the zone
`(reference - Omega / 2, reference + Omega / 2]`, using the same folding
rule as `FloquetSpectrum`; `Weights` the weights given. The representative
`eps~_A` of a multiplet is its dominant Fourier component: the
representative for which the sum over the multiplet of the weights of
the order zero of its modes is the strongest, searched `photons` on
either side of the representative closest to the period-averaged energy
and refused at the edge of the search; the sideband `n = 0` carries the
main weight. A Floquet-Gibbs state unfolded by the period-averaged
energy alone was rejected: for a strong resonant drive the two dressed
states of a two-level system fall into one zone and the excited one
takes the larger weight. The period-averaged spectral function of the
anticommutator, the Wigner transform of `G^R` averaged over the mean
time, is the sum over the pairs `A`, `A'` of a multiplet of `rho_{AA'}`
times the addition kernel `m^{(n)}_{A'B}(a) conj m^{(n)}_{AB}(b)` at
`(eps~_B - eps~_A) + n Omega` and the removal kernel `m^{(n)}_{BA}(a)
conj m^{(n)}_{BA'}(b)` at `(eps~_A - eps~_B) + n Omega`; without a
drive it is the spectral function of `lehmann_single`. `sideband`
resolves one order `n`, `retarded` the poles with `i eta`,
`density_matrix` the period-averaged `<c^dag_b c_a>` and
`occupation_at` the occupation at a step time. The tests take the Sambe
space as the reference, the principal replicas of the eigenvalues as
the Floquet states and the cross-component kernel
`sum_nu <A_nu| c |B_{nu - n}>` as the micromotion of the order `n`: the
undriven Green's function is `lehmann_single` to `1e-10` (also with the
levels an order of the period away from the first zone, the
quasi-energy unfolding onto the level), the driven Hubbard dimer agrees
to `8e-9`, the strongly driven two-level system to the step error, and
the coherences of a multiplet agree with the two-time functions
`Tr[rho X_1^dag c U(t_1, t_2) c^dag X_2]` evaluated from the propagators
to `1e-10` over three periods.

## Partial thermal spectra

`diagonalize_thermal` (`src/diagonalization/search.rs`) delegates
thermal enumeration to `src/diagonalization/enumeration.rs`. It keeps the
states of the blocks in ascending order, each one the lowest state in the
orthogonal complement of the ones kept before. The Lanczos search `deflated` of
`src/krylov/lanczos.rs` takes a list of orthonormal vectors to deflate:
it makes its start vector, every Krylov vector and every fresh direction
of a restart orthogonal to them, and counts the limit of the iterations,
the completeness and the restarts in the effective dimension, the
dimension less the number of the vectors; the operator stays the original
one, and without the list the run is the one of `lanczos`. The residual of
every kept pair is the true one, against the product of the block as
`Operator action` gives it. The search is the Lanczos one or the block
Davidson one of `opts.method`, under the budgets of `Krylov budgets and
thick restart`.

Probe every block for its lowest energy. Their minimum is `E_ref`.
Merge the ascending sequences of eigenpairs by energy, advancing only
one block after each selection. The order of the returned blocks stays
that of the input. `max_states` limits the entire trace; a limit below
the number of blocks sharing the ground level is refused.

With `k_p` states retained out of `D_p`, the omitted shifted weight of
block `p` is bounded by `(D_p - k_p) exp(-beta (E_p - E_ref))`. Use the
next probe for `E_p`, or the last retained level when the state limit
prevents another search. Stop at a level boundary once the **sum** over
blocks is at most `cutoff Z_K`. A zero cutoff disables this stop, even
when individual weights underflow. `capped` reports that the state
limit stopped the search. This includes a small tail when the end of a
degenerate level is not established. `bound` is the estimated omitted
weight divided by the retained shifted partition function `Z_K`. It is
conditional on finding the lowest remaining state in each search, not
a certificate. Under this
condition the error of `ThermalSpectrum::expectation` is at most
`2 max_n |<n|O|n>| bound / (1 + bound)`.

`ThermalTruncation` records `beta`, `emin`, `z_kept`, `omitted_bound`,
`kept_states` and `capped`. Reweight the retained states and the missing
levels separately for each requested inverse temperature. Storing energy
bounds instead of tiny weights avoids losing a tail to underflow at one
temperature before evaluating it at another.

## Dense Hermitian eigendecomposition

`eigh(a)` is `A = V diag(w) V^dag` of a Hermitian matrix: the eigenvalues
in ascending order and the unitary of the eigenvectors. Cyclic Jacobi
sweeps up to the order 3, Householder reduction to a tridiagonal matrix
and implicit QL iterations with shifts above, a routing set by a timing
of the two paths against the matrix order; under the feature `parallel`
the rows of the reduction are shared among the threads, the results
those of one thread bit for bit. `eigh_jacobi` and `eigh_householder`
take one path whatever the order, `eigh_with_budget` the budget in
place of the default 2 GiB.

 * An off-diagonal of the QL iterations is negligible below `EPSILON`
   times the sum of its two neighbours. A block that this test does
   not split within 60 sweeps turns the test lenient for the rest of
   the matrix: an off-diagonal below `EPSILON` times the largest entry
   is negligible as well. A graded matrix asks for it: the spectrum of
   the reduced density matrix of the left half chain of the ground
   state of the ring of twenty at `delta = 0.6` runs from `0.5` down
   to `1e-30`, the off-diagonals among its small eigenvalues are
   rounding that never passes the test of the neighbours, and `eigh`
   returned `NotConverged` after 61 sweeps. What converged before the
   lenient test is unchanged to the bit.
 * Measured in release on that matrix of order 1024: the Householder
   path 1.3 s, the Jacobi sweeps 66 s, the two spectra within
   `3.6e-14`, the two entropies within `3.3e-10`.
 * Refused: `InvalidInput` for a matrix that is not square or holds a
   non-finite element, `HermiticityViolation` for one that is not
   Hermitian within `1e-12`;
   `CapacityExceeded` beyond the budget; `NotConverged` when a block
   resists 60 sweeps under each test.
 * Kept by `graded_matrices_converge`, a Fourier mixture of the order
   64 whose spectrum runs down to `1e-63`, and by
   `the_entropy_of_half_the_ring_of_sixteen_spins`, the `256 x 256`
   matrix of the ring of sixteen that failed the same way.

## Krylov budgets and thick restart

`EigensolverOpts` carries what a search may hold: `budget`, the bytes of
the vectors the solver holds at one time (`VECTOR_BUDGET`, 10 GiB, by
default); `max_basis`, the largest Krylov dimension of a pass; and
`max_restarts`, the largest number of thick restarts of a pass (`1000`
by default). A vector over a space of `dim` states is `16 dim` bytes.

Since 2026-12-22 the entries that hold state vectors default to
`VECTOR_BUDGET`, 10 GiB, where they took `DENSE_BUDGET`, 2 GiB, before:
a vector of `10^7` states takes 160 MB, thirteen of which the dense
budget holds, under the twenty of the smallest Krylov space, against
sixty-seven under the vector budget, a search of fifty vectors with its
convergence check and its restart. The dense allocations keep
`DENSE_BUDGET`, and so do `DiagonalizationOpts`, `LehmannOpts`, the options of the
multi-time, two-particle, vertex and three-point functions and
`OperatorEvolutionOpts`. The budget is an admission threshold that reserves
nothing: `tests/scale.rs` pins `DENSE_BUDGET` for its searches and its
sampled estimates, its largest cases keeping there a basis of fifteen to
eighteen vectors with a peak resident memory under 8 GiB.

 * The capacity is the number of vectors the budget holds. A basis of
   `max_basis` vectors is kept whole with the `n_eigen` Ritz vectors and
   three working ones, when `max_basis + n_eigen + 3` fits: the search
   is then the Lanczos method with full reorthogonalization, without a
   restart, its Ritz pairs screened by the Sturm count, as before this
   change. Otherwise the budget holds the basis down, to the largest
   `m` with `m + k(m) + 3` fitting and `k(m) = min(2 n_eigen + 2,
   m / 2)`, and the search thick-restarts once the basis is full, at
   most `max_restarts` times.
 * Below `2 n_eigen + 4` vectors the search is refused before anything
   is built: `Error::CapacityExceeded` with `requested` what is held and
   the smallest basis with its kept vectors and the three working ones,
   `limit` the budget.
 * A thick restart keeps the `k(m)` lowest Ritz vectors, formed beside
   the old basis, and goes on from the residual: the projection becomes
   an arrow over a block tridiagonal matrix. The estimated residual
   `beta_last |y[last]|` screens the pairs, the true residual decides,
   and the eigendecomposition of the projection is checked against
   `1e-12 |T|_F` in place of the Sturm count.
 * The depth rule: a pair is accepted once the current Krylov block
   holds 20 vectors, earlier only when the space is complete, and the
   count starts again at every restart onto a fresh direction. A matrix
   whose recurrence breaks down at every step before that, the identity
   of order 30, ends in `Error::NotConverged`, and no verification
   search runs.
 * A pass that thick-restarted is verified: the budget less the
   `n_eigen` result vectors is admitted again and a second pass runs
   from another start of the internal generator, orthogonal to the
   deflated vectors and ignoring `opts.start`; the lower sum of the
   eigenvalues wins, equal sums keep the main result, and the
   verification starts no third pass. When that admission fails,
   `requested` is the need of the whole call and `limit` the whole
   budget. So the default budget, 12 vectors on a sector of 10,400,600
   states, refuses a search that thick-restarted at its verification,
   `Error::CapacityExceeded { requested: 2163324800, limit:
   2147483648 }`: thirteen vectors are asked for. The cases of the
   acceptance give such a search 5 GiB (`Scale acceptance`).
 * `iterations`, in the result of the solver and in every
   `PartialBlock`, counts the products of the recurrence: every vector
   generated by the passes, the thick restarts and the verification
   pass included, the two passes added. The products of the
   true-residual checks are not in it. The limit of the iterations, the
   completeness of the space and the restarts are counted in the
   effective dimension, the dimension less the deflated vectors.
 * The Lanczos method and the Davidson one share these rules. The
   thermal enumeration hands the partners of a level it has found to
   the next search as deflated vectors, so that the verification search
   cannot find one of them again.

## Block Davidson

`davidson(dim, matvec, diagonal, opts)` is the block Davidson method for
the lowest eigenpairs of a Hermitian operator given by its product and
its diagonal. `EigensolverOpts` selects it for the entries of the spectrum
with `method: EigenMethod::Davidson`. The `davidson_block_size` sets
`block`, the maximum number of correction vectors per round (one by
default). `lanczos` refuses the method, which needs the diagonal.

 * A round adds to the orthonormal subspace `V` the Jacobi corrections
   `r / (D - theta)` of the lowest Ritz pairs whose residual exceeds
   `tolerance`, `block` at a time, and random orthogonal vectors when the
   corrections collapse. The first vector of every round is a Krylov
   vector, the image by the operator of the last vector orthogonalized,
   until `V` holds 20 of them: with the Jacobi corrections alone a
   search on the two rings of three sites held the eigenvectors of two
   small invariant subspaces exactly and offered a higher exact pair as
   the lowest Ritz pair. After a restart the chain starts again from
   the lowest Ritz vector.
 * `FLOOR`, `1e-4` times the range of the diagonal: a denominator
   `D - theta` of a smaller magnitude takes the signed floor, `+floor`
   at exactly zero; a diagonal of zero range leaves the correction
   unpreconditioned.
 * `COLLAPSE`, `1e-8`: a candidate whose norm after its
   orthogonalization falls below this fraction of the norm it had is
   dropped. A candidate that shrank much is scaled and orthogonalized
   once more, the projections being relative to the size the vector
   had.
 * The block is cut to `n_eigen`: no round adds more vectors than pairs
   are wanted.
 * The projection `V^dag A V` is kept and extended by a row and a
   column per vector; the residual of a Ritz pair is the exact one,
   `(A V) y - theta V y`. A converged pair is accepted once the search
   used 20 products or its subspace spans the space.
 * The capacity rule is `2 (m + k(m)) + 3 <= cap`, a vector and its
   image per subspace vector, with the smallest subspace `n_eigen +
   block`; the `Error::CapacityExceeded` of the main pass and of the
   verification pass is raised before their initial blocks. The
   subspace holds at most `max_basis` vectors when the budget holds
   them; otherwise it restarts once full, keeping `k(m)` Ritz vectors
   through temporary slots, at most `max_restarts` times.
 * `iterations` counts the products of both passes, as for the Lanczos
   method; a search that restarted is verified by a second one within
   the same budget less its result vectors (`Krylov budgets and thick
   restart`).

## Finite-temperature Lanczos

`ftlm` (`src/thermal/ftlm.rs`) estimates the traces `Tr[O e^{-beta H}]`
over `R_p` start vectors of every block,
`(D_p / R_p) sum_r <r| O e^{-beta H} |r>`. `StartKind::Random` draws
real and imaginary components uniformly in `[-0.5, 0.5)` and normalizes
each vector. `StartKind::Basis` uses all `D_p` unit basis vectors
without sampling error. Each inverse temperature gives one
`ThermodynamicEstimate`, the same result type as in `ltlm`. The
exponential on a vector comes from the Krylov space of the vector,
`Q_m e^{-beta T_m} e_1`, exact for a Krylov dimension equal to the
dimension of the block: what remains is the sampling error, reported as
the standard error and propagated from the full covariance of the sums,
by the first order. The spectral measure of `T_m` gives the partition
function and the first two moments of the energy at every inverse
temperature at once, the exponentials the observables, the real part for
Hermitian ones. The sums are shifted by the lowest Ritz value met,
`E_min`: `Z e^{beta E_min}` is reported, with `E = <H>`,
`F = E_min - ln Z / beta` (`None` at `beta = 0`),
`S = ln Z + beta (E - E_min)` and `C = beta^2 (<H^2> - <H>^2)`; at
`beta = 0`, `S = ln D`. The start vectors are handled in parallel, as
many at a time as the budget holds the samples of (`FTLM without a
stored basis`); a fixed seed gives the same result, in parallel or not.
An observable must not leave a block. A call is cut into shards by
`ftlm_part` and `ftlm_merge` (`Shards`).

`ftlm_tail` estimates the spectral mass above a threshold per block,
`sum_{E_j > above[p]} e^{-beta (E_j - e_ref)} / z_kept`, with the shift
and the denominator of the `ThermalSpectrum` the thresholds come from: a
diagnostic of what the enumeration left out, to be set against its
`bound` only when the degenerate cluster at a threshold is kept as a
whole. Its standard error covers the sampling alone; a Krylov dimension
below the dimension of a block biases the step function.

## FTLM without a stored basis

`ftlm` chooses a path per block, by `opts.budget` alone, and
`ftlm_tail` takes the same: the Krylov bases of the start vectors are
kept when they fit, and a block whose bases do not fit is handled by
the three-term recurrence without them.

 * The stored path keeps the Krylov bases, built with full
   reorthogonalization, of the start vectors handled at the same time:
   `Q_m e^{-beta T_m} e_1` is exact for a Krylov dimension equal to the
   dimension of the block. It is taken when the peak of one sample fits
   `opts.budget`, and as many start vectors are handled at the same
   time as the budget holds samples of that peak.
 * The free path, `Tridiagonalization` and `tridiagonalize_free`, runs the
   recurrence without its basis and regenerates the vectors in a second
   pass, with the coefficients of the first, for the exponentials
   (`exp_minus`); the product of the operator must be deterministic. It
   is taken when its `5 + betas + observables` vectors of a block fit
   the budget, one start vector at a time; below that the block is
   refused with `Error::CapacityExceeded`, `requested` the peak of one
   sample and `limit` the budget of the call.
 * The free path is an approximation: the regenerated basis is
   orthogonal in rounding only, and the loss grows with the Krylov
   dimension. On the diagonal matrix of order 40 at `beta = 1e6` with
   `m = 40` it is off by `4.6e-5` relatively, where the stored basis is
   off by `3.5e-5`; on a block of 400 states at `m = 30` the sums are
   those of the stored bases within `1e-9`. `SampleEstimate.error` is the
   sampling error alone and does not cover this bias.
 * `FtlmOpts.budget` is the memory of the working vectors of the start
   vectors handled at the same time: the Krylov bases or the vectors of
   the recurrence, the exponentials and the images of the observables,
   and for a projected block the two vectors over the states of the
   parent sector as well (`Projected action`). The operators, the
   contributions and the samples of the whole call are accounted beside
   them: together they never exceed `opts.budget` and the dense budget
   added, and the small dense problem of a Krylov space is checked
   against the dense budget before anything runs.
 * The parallel strategy follows the block: one whose product is itself
   shared among the threads, the rows path and the table from `65536`
   states on,
   handles one start vector at a time; any other handles as many at a
   time as the budget holds samples. A fixed seed gives the same result
   in parallel or not.

## Lattices and model builders

`Lattice` (`src/models/lattice.rs`) describes a lattice of `cells`
cells
and the sites of a cell, `sites` in all: `chain(length, periodic)`,
`square(lx, ly, periodic)`, `triangular`, `honeycomb` and `kagome` of
the same three, the flag an axis, and `cubic(l)`, `bcc(l)` and `fcc(l)`,
periodic in every direction. An edge of zero gives `Error::InvalidInput`.

 * The site `(i, j)` of an `lx` by `ly` lattice has the index `ly i + j`,
   the direction `y` being the fastest, as the chain counts its sites
   from `0`. `position(site)` gives the coordinates in units of the
   lattice constants and `volume()` the volume of the lattice, its cells
   times that of a cell: `5` for a chain of five sites, `12` for the
   square lattice of 3 by 4 cells, `6 sqrt(3)` for the triangular, the
   honeycomb and the kagome ones of 3 by 4 cells.
 * `neighbours(s)` gives every unordered pair of sites at the distance
   of the shell `s` once, as a `Bond { from, to, vector }` taken from the
   site of the smaller index; `directed(s)` gives both directions. The
   shells follow the distance: on the square lattice of 4 by 4 they lie
   at `1`, `sqrt(2)`, `2` and `sqrt(5)`.
 * A bond across the boundary of a periodic lattice carries the
   displacement of the nearest image, the difference of the positions
   plus `-1`, `0` or `1` period along each axis. A periodic image is a
   whole period away, the extent of the block: `chain(2, true)` has two
   bonds on its first shell, both from the site `0` to the site `1`, of
   the vectors `-1` and `+1`.
 * `shift(axis)` gives the image of every site under the translation of
   one cell along the axis, `[1, 2, 3, 4, 0]` on the ring of five sites;
   on a lattice that is not periodic along the axis, or for an axis the
   lattice has not, it gives `Error::InvalidInput`.
 * The coordination numbers of the periodic lattices: chain `2`, square
   `4`, triangular `6`, honeycomb `3`, kagome `4`, cubic `6`, `bcc` `8`
   and `fcc` `12`.

The builders of `src/models/hubbard.rs`, `src/models/tj.rs`,
`src/models/heisenberg.rs` and `src/models/kondo.rs` take a lattice and
parameters by shells of distance, `Hopping { t, flux }` and
`ShellExchange { j, delta, dm, field }`;
only the shells the lists name are used, the others being left out.

 * `hubbard_lattice(lattice, hopping, u, mu)`: over the bonds of the
   shells `0 .. t.len()`,
   `t[s] (e^{i phi} c^dag_i c_j + e^{-i phi} c^dag_j c_i)`, then
   `sum_i u[i] n_iup n_idown - mu N`; the spin `s` of the site `i` is
   the mode `2 i + s`. On a ring it is `hubbard_cluster` with the same
   bonds.
 * The flux is in units of the flux quantum and sits on the bonds of the
   first shell alone: the whole flux on the bond across the boundary of
   a chain; on the square and the cubic lattice the Landau gauge,
   `2 pi flux x` on a bond along `+y` in the column `x` and
   `2 pi flux lx y` on a bond along `+x` across the boundary in the row
   `y`, the bonds being taken from the site of the smaller index. The
   flux through the lattice, `flux` times its plaquettes, must be a
   whole number of quanta: `0.5` is taken on the square lattice of 4 by
   3 and refused on 3 by 3.
 * Under the Peierls substitution `phi -> phi + A d_axis` on every bond,
   `d_axis` the component of the displacement of the bond along the
   axis, `lattice_current(lattice, hopping, axis)` is `dH / dA` at `A = 0`, a
   bond contributing `i t[s] d_axis (e^{i phi} c^dag_i c_j - e^{-i phi}
   c^dag_j c_i)` a spin, and `bond_kinetic` is `d^2H / dA^2`, the same
   with `- t[s] d_axis^2` and the sum in the place of the difference.
   Both are Hermitian and both are reproduced by the central differences
   of the Peierls Hamiltonian (`1e-7`).
 * On a ring the current is the translation invariant
   `i t sum_j (c^dag_j c_{j+1} - c^dag_{j+1} c_j)`. The bond across the
   boundary is taken from the site `0` towards the site `length - 1` and
   has the displacement `-1`, which turns its term around: written with
   the displacement `+1` of the other bonds it would be another
   operator, whose projection on a momentum block is `1 - 2 / length`
   times the current.
 * `heisenberg_lattice(lattice, exchange)`: the site `i` is the spin
   factor `i`; over the bonds of the shells `0 .. j.len()`,
   `j[s] (delta[s] S_i^z S_j^z + S_i^x S_j^x + S_i^y S_j^y)`,
   `D . (S_i x S_j)` with `D = dm[s] d_hat` along the bond, and the
   field `field sum_i S_i^z`, the convention of `heisenberg_cluster`: the
   isotropic exchange at `delta[s]` one, the `XX` coupling at zero. The
   sixteen terms of `D` are written
   for a shell of `dm[s]` nonzero alone: a shell of the Dm zero keeps
   three terms a bond (`Operator action`). A bond of a site onto itself
   has no Dzyaloshinskii-Moriya term.
 * The builders leave a term of the coefficient zero out, a coefficient
   that is not a number staying: the exchange `S^z S^z` at `j[s]` zero
   or `delta[s]` zero, and the two terms of the plane at `j[s]` zero
   (`heisenberg_lattice`); the coupling at `j_k` zero (`kondo_lattice`);
   the exchange of a shell at `j[s]` zero (`tj_lattice`); the hopping
   of a shell at `t[s]` zero in every builder and in `lattice_current` and
   `bond_kinetic`; the terms of a bond across the axis in `lattice_current`,
   `current_at` and `bond_kinetic`, of the coefficient zero in the two
   orders of the derivative (the current along the axis normal to a
   plane has no term and is the operator zero). A `U` of zero keeps
   its term, a `mu` of zero writes none, as before.
 * `tj_lattice`: the hopping kept out of the doubly occupied sites, a
   hop of the spin `s` from `b` to `a` being
   `(1 - n_{a, -s}) c^dag_{as} c_{bs} (1 - n_{b, -s})`, and the exchange
   `j[s] (S_i . S_j - n_i n_j / 4)`; `hopping.t` must cover the shells
   of `j`. The expression annihilates every state of a doubly occupied
   site: diagonalize it on a block without them, as the reference does,
   `ref_tj_ring.py`, Jordan-Wigner operators and the
   Gutzwiller projection, the ring of four sites at `1e-10`.
 * `kondo_lattice`: the itinerant electrons of `hopping`, a localized
   spin `1/2` on every site, the factor `2 n + i` for `n` sites, and the
   coupling `j_k sum_i s_i . S_i`. `chain(1, false)` with `t = [1.0]`
   gives the lattice without hopping.

## Krylov coefficients and the resolvent

The Lanczos recurrences of `src/krylov/tridiagonal.rs` come in two forms, as
"Partial thermal spectra" and "FTLM without a stored basis" tell: the
stored basis `LanczosBasis` and the basis-free `Tridiagonalization`.

 * `LanczosBasis::eigen()` is the eigendecomposition of the Jacobi matrix,
   taken once and kept: the values ascending, the eigenvectors by
   columns. `exp_minus`, `resolvents` and `spectral_measure` go through
   it, `basis()` gives the stored basis and `expand(coordinates)` the
   vector `sum_k coordinates[k] q_k` of that basis. The accessors
   changed none of the numbers: the outputs on three fixed inputs were
   the same bit for bit before and after.
 * `Tridiagonalization::eigen()` is kept the same way; `alphas`, `betas`,
   `norm` and `steps` are the recurrence itself; `terminal()` is the
   coupling measured at the step the recurrence stopped, the one the
   terminator continues from, and `0` when it stopped by a breakdown, on
   an invariant subspace. `expand(dim, matvec, start, coordinates)` is
   the second pass that builds the vector of the coordinates: one call
   serves every inverse temperature.
 * `tridiagonalize_deflated(dim, matvec, start, m, deflate)` builds the
   basis of `start` in the complement of the rows of `deflate`: the
   start is projected against them twice and normalized, and every new
   vector is orthogonalized twice against the basis and twice against
   them. With an empty table it is `tridiagonalize` bit for bit. A start
   whose norm off the deflating vectors is below `1e-8` of its norm is
   refused: it lies in their span, and its rounding would otherwise be
   normalized into a direction. The deflating vectors must be
   orthonormal, and neither `LanczosBasis` nor `Tridiagonalization` keeps a copy of
   them: the stored basis is built orthogonal to them in its first pass,
   and on the basis-free path the caller passes the projected product
   `P H P` to both passes.
 * A start vector lying in an invariant subspace exactly ends the
   recurrence with the subspace: one of dimension three, a block diagonal
   matrix and a start on its first three coordinates, in three steps on
   both paths. A subspace put together from the eigenvectors of `eigh`
   is invariant to the accuracy of the gap: eigenvalues a few
   hundredths apart give a third coupling of `1e-11` to `1e-13`, and the
   recurrence goes on in the rounding.

`resolvent(dim, matvec, b, zs, opts)` (`src/krylov/resolvent.rs`) gives
`(z - H)^-1 b` for every `z` of `zs`: one Krylov basis of `b` serves
them all, of `8` vectors at first, doubling up to `opts.krylov` or, at
`0`, up to what `opts.budget` holds. A solution is returned once its
true residual over `|Im z|` bounds its error by `opts.tolerance` times
its norm, in either half plane. A `z` on the real axis or not finite
gives `Error::InvalidInput`; a basis that cannot grow and leaves a `z`
uncertified gives `Error::NotConverged`, with the size of the basis and
the largest bound left. The solver of the X-ray spectra, `solve`, moved
here from `spectroscopy`: its callers pass the upper half plane only,
where the two forms of the divisor agree.

## Combinations of symmetry methods

`SymmetryMethod` (`src/symmetry/methods.rs`) names a way of cutting the
Hilbert space into blocks, `build_blocks` (`src/symmetry/blocks.rs`)
the pipeline, `SymmetrySpec` what the methods need on top of the
Hamiltonian. The pipeline has three stages:

 * The Fock sectors: the whole space, the numbers `Numbers`, the spin
   projection `Sz`, or both.
 * What cuts every sector: nothing; the momenta of a translation
   `Translation`; the point group `DihedralGroup`; the momenta `(kx, ky)`
   of two translations `Translation2D`; the irreducible representations
   of the orbital SU(N) `SuN`; or the automatic partition `AutoPartition`
   of the Hamiltonian, which takes the sectors whole as Fock blocks of
   subspaces. A sector the symmetry leaves open, or that does not fit it,
   stays whole.
 * What resolves the blocks: nothing, an `Involution`, the total spin
   `Su2`, or the involution inside the blocks of a definite total spin.
   Without a cut the involution projects the whole sector onto its two
   eigenspaces and `Su2` takes the coupled basis; with a cut both are
   diagonalized inside the blocks, `S^2` as an operator. The automatic
   partition resolves by the total spin alone: its blocks are subspaces
   an involution may map onto one another.

The automatic partition joins states only after contributions to the
same matrix element have been summed, using the assembly column scan.
A cancelled transition neither joins components nor leaves the sector
union. With `Su2`, the partition is closed under `S^2` before it is
resolved. Both routes count the same fermion pairs and local spins,
including mixed terms in `S^2`.

`TimeReversal` cuts nothing and is checked, the section below saying
how.

`SYMMETRY_COMBINATIONS` is the product of these choices, 154 entries,
every one verified on the 4-site Hubbard ring by the unit test of
`build_blocks`: the union of the spectra of the blocks of an entry is
the full spectrum, and the entries with the time reversal give the
blocks of those without it. The whole space carries no time reversal,
`T^2` being `(-1)^N` there. A combination that is not an entry is
refused, `lookup_symmetry_combination` naming the largest entry among
its methods as the fallback.

## Two-dimensional translations

`Translation2D::new(space, sector, x, y)`
(`src/symmetry/translation_2d.rs`) is the counterpart of `Translation` for the two
translations of a periodic lattice of two dimensions. `x` and `y` map the
factor `k` onto `x[k]` and `y[k]`: permutations of the fermionic modes
that move no other factor, neither the identity, commuting as
permutations of the modes and on every state of the sector, the
positions and the signs compared; the sector must be closed under both.
On the square lattice they are the images of the sites by
`Lattice::shift`, the spin `s` of a site going to the spin `s` of its
image.

 * The sign of a translation is the sign of the permutation of the
   occupied modes: the parity of the inversions among the images of all
   of them taken in the order of the modes, the modes of the two spins
   together, the sign of the reordering that puts the images back in
   ascending order. Counted spin by spin it would be the sign of another
   operator, which does not commute with the Hamiltonian; on a state the
   translation maps onto itself the two agree, which is what a trace
   needs.
 * The states of an orbit of the period `p` lie in the sector of the
   momentum `(kx, ky)` exactly when `e^{-i k . (a, b)}` is the sign of
   every `(a, b)` of its stabilizer, tested in integers: `2 (kx a ly +
   ky b lx)` is `0` modulo `2 lx ly` for the sign `+1` and `lx ly` for
   the sign `-1`. The orbits are walked from their lowest state by the
   pairs `(a, b)` in lexicographic order, `x^a` then `y^b`.
 * `order_x`, `order_y`, `orbits`, `representative(a)`, `period(a)`,
   `stabilizer(a)`, `holds(a, kx, ky)`, `dimension(kx, ky)` and
   `image_x` and `image_y`, with the amplitude of the image, tell the
   structure; `projection(kx, ky)` gives the structured projection
   `ProjectionRepr::Orbits2`. Like `Translation::dense_projection`,
   `dense_projection` returns its dense form and rejects a momentum
   without an orbit.
 * On the block the operator acts as on the momentum blocks of
   `Translation`, through `Action::Orbits2`: a vector is lifted by
   scattering the coefficient of a state into the column of its orbit,
   the operator of the sector acts, and the result is restricted by
   gathering `conj(coefficient) z` over the members of an orbit. The
   lookup tables take twenty bytes a state and a clone does not copy
   them: the basis holds the orders, the momentum and the orbits, with
   their members, their labels and their stabilizers, and
   `OrbitBasis2D::new` checks that the momentum holds every orbit before
   the tables are built.
 * `SymmetryMethod::Translation2D` has `build_blocks` give every momentum
   `(kx, ky)` of every Fock sector as such a projection, the images of
   the modes along the two axes being `SymmetrySpec::translation_x` and
   `SymmetrySpec::translation_y`; `Su2` and an involution are then
   resolved inside the momentum blocks. A sector the translations leave
   open stays whole.
 * The reference is `ref_orbits2d.py`, the dimensions
   from the traces of the elements of the group `Z_lx x Z_ly` and the
   number of orbits by the lemma of Burnside. On the `4 x 4` torus the
   `(4, 4)` sector of the Hubbard model, 3,312,400 states, has 207,184
   orbits, all of them held at `(0, 0)`, and the dimensions of the
   sixteen momenta add up to the sector; the nine blocks of the `3 x 3`
   torus carry the whole spectrum of its sector.

## Time reversal

`TimeReversal::new(space, sector, pairs, spins)` (`src/symmetry/
reversal.rs`) is the time reversal on a Fock sector.
`T c^dag_up T^-1 = c^dag_down` and `T c^dag_down T^-1 = - c^dag_up` on
the fermions, `pairs` naming the modes `(up, down)` it exchanges, every
fermionic mode exactly once; `T |S, m> = (-1)^(S - m) |S, -m>` on the
spin factors, `spins` naming every one of them, of a half-integer spin;
the bosonic modes stay. The image of a state replaces every occupied
mode by its image, an occupied down mode carrying `-1`, and the sign of
the reordering that puts the images back in ascending order multiplies
the amplitude. For spins `1/2`, `T |up> = |down>` and
`T |down> = - |up>`: the state of the up electron on the site `a` and
the down electron on the site `b`, written `c^dag_{a up} c^dag_{b down}`
in ascending order, is turned into `- c^dag_{a down} c^dag_{b up}` for
`a` apart from `b` and into `+` when they share the site. `T^2` is the
sign `(-1)` to the number of the fermions plus that of the spins, a
constant of the sector, read by `squares_to()`.

 * The closure of the sector under the reversal is checked on its
   states, `Sector` telling no charge: a sector of a fixed number of
   fermions or of equal numbers of spin up and spin down passes, `(1,
   0)` is refused. `check` compares the `space` handed to it with the
   one of the reversal, two lattices of the same sites sharing one
   space, the flux not being part of it.
 * `apply(v)` turns a vector: `(T v)[image[s]] = coefficient[s]
   conj(v[s])`.
 * `check(space, h, tolerance)` gives the largest deviation of
   `T H = H T` on the sector, the components of `T (H e_i)` and of
   `H (T e_i)` compared for every unit vector, in absolute value; above
   the tolerance it gives `Error::InvalidInput` with the deviation in
   its message. A real hopping and an interaction invariant under the
   rotations of the spin pass, under the flux of `pi` a plaquette as
   well; a flux of a quarter, a Zeeman field and a hopping of `i lambda`
   between the spins fail by `2 t`, `2 h S^z_max` and `2 lambda`.
 * On the `4 x 3` torus the `(2, 2)` sector of the Hubbard model, 4,356
   states, passes under the flux `0.5`, six flux quanta, with a
   deviation of `2e-15` (`tests/scale_phase2.rs`); under the flux `0.25`
   the check refuses it.
 * `SymmetryMethod::TimeReversal` has `build_blocks` check the reversal
   on every Fock sector it closes, `SymmetrySpec::pairs` the modes it
   exchanges and `SymmetrySpec::reversal_spins` the spin factors, within
   `1e-8`: a Hamiltonian it does not leave invariant is refused. It cuts
   no block, the Kramers degeneracy being one of the spectrum; the
   sectors the reversal maps onto another are passed over, and none
   being closed is refused.

## Free coupling trees

`Su2::with_tree` of `src/symmetry/su2.rs` couples the spin
objects of a `Space` by a tree of the caller, where `Su2::new`
couples the fermion pairs one by one from the left and then the spin
factors. `Su2Unit::Pair(up, down)` is the spin 1/2 of a fermion
pair and `Su2Unit::Spin(id)` the spin `S` of a spin-`S` factor;
the node `k < n` is the object `k` and the node `n + k` the fusion
`tree[k] = (a, b)` of two nodes defined before it, `n` the number of
objects. A node is a child at most once and every object a child once
when there are two or more, so that the `n - 1` fusions join the
objects into one tree whose root is the last node; one object alone
is the root and the tree empty. A spin outside the space and a spin
coupled twice are refused, and so is everything else, the messages
beginning with `Su2::with_tree:`.

Two multiplets of total spin `S_a` and `S_b` are fused as a multiplet
and an object are coupled by `Su2::new`: the highest weight of the
total spin `S` is `|S_a, S - S_b> |S_b, S_b>`, made orthogonal to the
members of the multiplets of larger total spin, and the `2 S + 1`
members are generated from it by the normalized `S^-` of the objects
under the two nodes. The occupations of the pairs are kept apart, as
the classes of `Su2::new`: a multiplet of a node is built for the
occupations the sectors hold alone. The ordering sign of `Su2::new`
turns the Fock states into the order of the pairs.

`Member.tree` holds twice the intermediate spins. By `Su2::new` they
are `S_1, ..., S_{n-1}`, the spin of the first `k` objects, the root
left out; by `Su2::with_tree` every intermediate spin of the tree in
its order, the root last. The tree `[(0, 1), (n, 2), (n + 1, 3), ...]`
over the objects of `Su2::new` gives the members and the transforms
of `Su2::new` to the bit, its labels being `S_2, ..., S_n`.

`Su2::new` itself is unchanged. The Clebsch-Gordan coefficients of
`clebsch_gordan` of `src/atomic/angular.rs` are those of the
Condon-Shortley convention, the stretched first spin positive:
`<j1 m1 j2 m2 | J M> = delta_{m1 + m2, M} (-1)^(j1 - j2 + M)
sqrt(2 J + 1) (j1 j2 J; m1 m2 -M)`, every quantum number twice as in
`wigner_3j`, and zero when a selection rule fails. The coupled basis
of `Su2` takes the stretched second spin positive: the two
conventions differ by `(-1)^(j1 + j2 - J)`.

## Orbital SU(N)

`SuN` of `src/symmetry/sun.rs` gives the irreducible bases of Fock
sectors under the orbital SU(N): `SuNOrbital::Spinful(up, down)` and
`SuNOrbital::Spinless(id)` name the orbitals, which cover every fermion
mode of the space and are all of one kind; the generators are
`E_ab = sum_sigma c^dag_{a sigma} c_{b sigma}`. On a sector closed
under them the representation decomposes into the irreducible ones of
the highest weights `lambda = (lambda_1 >= ... >= lambda_N >= 0)`, each
once; a sector of a fixed `N_up` and `N_down` keeps one component of
every spin multiplet.

The bases are built by the weights, the orbital occupations
`w = (n_1, ..., n_N)` of the states. On every weight the kernel of
`M = sum_{a < b} E_ba E_ab` is taken by `eigh`: an eigenvalue at most
`1e-12` of the larger of one and the largest eigenvalue of the weight
is in the kernel, the operator `E_ab` of `a < b` moving a fermion from
the orbital `b` to the orbital `a` and so raising the weight. A kernel
of one dimension is a highest weight state `|lambda>` of `lambda = w`;
none is no highest weight; more is refused, a factor beside the
orbitals giving the same highest weight once per occupation of it. The
members follow from `|lambda>` by the lowering operators `E_ba`, the
weights taken from the largest down, every new vector made orthogonal
to the members of its weight and kept when the norm left is more than
`1e-12` of the norm of the member it comes from: the image of a member
an operator annihilates is rounding alone. The dimension is the one of
the formula of Weyl, and the dimensions add up to the dimension of the
sector.

`SuN::member(block, k)` names the members of the bases of a sector one
after the other, the bases by ascending highest weight and the members
of a basis by ascending weight; `highest`, `n_members` and `dimension`
count them. `projection(block, lambda)` is the dense transform onto
one basis, `casimir(block, lambda)` the quadratic Casimir
`(1 / dim) Tr sum_{ab} E_ab E_ba - n^2 / N`, which is
`sum_i lambda_i (lambda_i + N + 1 - 2 i) - n^2 / N` with
`n = sum lambda_i`. A dense path: the `N (N - 1)` generators and four
working matrices of every sector are checked against `DENSE_BUDGET`
before they are built.

The Kanamori interaction of `kanamori_cluster` is invariant under the
cubic group and the spin, and not under the orbital SU(3): with
`U' = U - 2 J` the six orbital-symmetric singlets of two electrons
stand at `U' + J` (`^1 E`, `^1 T_2`) and `U + 2 J` (`^1 A_1`), and the
commutator of the Hamiltonian with the generators is not zero. It
commutes with them when `J = 0` and `U' = U` alone, a constant on a
sector.

`SymmetryMethod::SuN` has `build_blocks` give the irreducible bases of
every Fock sector as dense blocks, one per highest weight,
`SymmetrySpec::orbitals` naming the orbitals; the total spin and an
involution are then resolved inside them. The orbitals are built for
one sector at a time, the budget of the dense path being that of one
sector; a sector they do not fit stays whole, and the budget being
exceeded is `Error::CapacityExceeded`.

`holstein_cluster(cluster, g, omega, n_max)` (`src/models/holstein.rs`)
puts a local phonon of the frequency `omega[i]` on every site of a
cluster of the preset builders, truncated to the highest phonon number
`n_max`, the factor `n_fermions + i`: `H = H_cluster + sum_i omega[i]
b_i^dag b_i + g[i] n_i (b_i + b_i^dag)` over the total density `n_i` of
the site, without the zero-point energy; a Zeeman field is a term the
caller adds.

## Low-temperature Lanczos correction

`ltlm` (`src/thermal/ltlm.rs`) splits the states of a block `b` of
`D_b` states in two: the `M_b` low states `|b k>`, enumerated once at the
largest inverse temperature by `diagonalize_thermal` with
`LtlmOpts.cutoff`, `LtlmOpts.max_states` and `LtlmOpts.eigensolver`, and the
other `D_b - M_b` states, estimated over `R_b` start vectors Gaussian in
their orthogonal complement (`gaussian_unit`: every component
`N(0, 1) + i N(0, 1)` by Box-Muller, projected onto the complement and
normalized), where they are isotropic and `E |r><r|` is
`P_b / (D_b - M_b)`. With `E_ref` the lowest energy the enumeration found
over every block, `|psi_b r> = e^{-beta (H - E_ref) / 2} |b r>` and
`w_b k = e^{-beta (E_b k - E_ref)}`,

 * `Z = sum_b [ sum_k w_b k + ((D_b - M_b) / R_b) sum_r <psi_b r|psi_b r> ]`
   and `N[O] = sum_b [ sum_k w_b k <b k|O|b k>`
   `+ ((D_b - M_b) / R_b) sum_r <psi_b r|O|psi_b r> ]`,
   `<O> = N[O] / Z`: the symmetric form, every numerator a diagonal one.
   The Hamiltonian is one of the observables for the energy,
   `<psi|H^2|psi> = |H psi|^2` gives the heat capacity, and the estimate
   is exact for any `O`, commuting with `H` or not, once every state is a
   low state.
 * `<r| e^{-beta (H - shift)} |r>` and `|psi>` come from the Krylov space
   of the start vector in the complement of the low states, of dimension
   at most `LtlmOpts.krylov` and `D_b - M_b`: the spectral measure for
   the partition function, one eigendecomposition and `expand` for every
   `|psi>` at once. Each start vector shifts its own sums by its lowest
   Ritz value; the rows are rescaled to `E_ref` when they are summed,
   `E_ref` being the lowest Ritz value met when there is no enumeration.
 * `LtlmResult` holds the enumeration (`low`, the `ThermalSpectrum`, `None` for
   `max_states = 0`), the rows of `ftlm` for every inverse temperature
   (`results`, `emin` being `E_ref`), and the share of the low states in
   the partition function (`kept`).
 * The standard errors are a stratified Jackknife over the start
   vectors: for every start vector of a block the totals without it, the
   random part of the block rescaled to `R_b - 1` start vectors, give
   `theta_{b,-r}`, and the variance of a quantity is
   `sum_b (R_b - 1) / R_b sum_r (theta_{b,-r} - mean_r theta_{b,-r})^2`.
   A block of fewer than two start vectors gives none: `samples = 1`
   gives estimates without error bars. `SampleEstimate.error` is the sampling
   error alone, and the ratio `N / Z` of two estimates is biased by
   `O(1 / R)`.
 * The path of a block, the memory of its samples, the admission of the
   call and the samples handled at the same time are those of `ftlm`,
   the Hamiltonian counted as one more observable for its image. The
   eigenvectors of the low states are kept for the whole call and counted
   in it. A block on the free path runs the recurrence on `P H P`, the
   same product in its two passes: an approximation of the same kind as
   in `ftlm`, with no claim of exactness.
 * The exact low-state correction uses all the supplied blocks at once.
   `LtlmOpts.eigensolver` cannot select a shard. An observable
   that is not Hermitian on a block or leaves it is refused with
   `Error::InvalidInput`, the cause in the message.

## Canonical thermal pure quantum states

`canonical_tpq` (`src/thermal/tpq.rs`) estimates the traces over the
states of a block `b` of `D_b` states from `R_b` start vectors `|b r>`,
as `D_b / R_b` times their sum: Gaussian ones (`StartKind::Random`), or the
`D_b` unit vectors of the block (`StartKind::Basis`), whose sums are the
exact traces. With `s_br` the lowest Ritz value of the Krylov space of a
start vector, `(theta_j, w_j)` its spectral measure and `E_0` the lowest
`s_br` met,

 * `Z = sum_b (D_b / R_b) sum_r e^{-beta (s_br - E_0)} Z_br`, with
   `Z_br = sum_j w_j e^{-beta (theta_j - s_br)}`,
   `U = [sum_b (D_b / R_b) sum_r sum_j w_j theta_j e^{-beta (theta_j - E_0)}]`
   `/ Z`, the same with `theta_j^2` for `<H^2>`, and
   `<O> = [sum_b (D_b / R_b) sum_r e^{-beta (s_br - E_0)} <v_br|O|v_br>] / Z`
   for `|v_br> = e^{-beta (H - s_br) / 2} |b r>`, the energies `theta_j`
   those of `H` itself.
 * `TpqResult` gives `F = E_0 - ln Z / beta`, `S = ln Z + beta (U - E_0)` and
   `C = beta^2 (<H^2> - U^2)` at every inverse temperature, the partition
   function on the scale of `E_0`, the observables, and the states of the
   start vector `TpqOpts::keep` names, of unit norm (`TpqState`). For one
   block and one start vector these are the quantities of that single
   state, `F_r = s_r - ln(D_b Z_r) / beta` and `S_r = beta (U_r - F_r)`
   among them. The inverse temperatures must be positive.
 * Every start vector is tridiagonalized once, at most `TpqOpts.krylov`
   vectors: its spectral measure serves every inverse temperature, and
   the vectors `|v_br>` come from one eigendecomposition. The path of a
   block, the memory of its samples, the admission of the call and the
   samples handled at the same time are those of `ftlm`.
 * With `StartKind::Random` the standard errors are the stratified Jackknife
   of `ltlm`, and `SampleEstimate.error` is the sampling error alone: by the
   typicality of a random state the error of the energy of `R` start
   vectors is about `sqrt(Tr((H - U)^2 A^2) / (R Z^2))`,
   `A = e^{-beta (H - E_0)}`. On the sector of spin projection zero of
   the chain of ten sites at `beta = 2` that is `0.14` for `R = 4`, the
   thermal state spanning an effective dimension of `6.8`: more start
   vectors are needed than at a higher temperature or in a larger block.
   With `StartKind::Basis` the errors are zero.

## Approximation boundaries of the stochastic estimates

What `ftlm`, `ftlm_tail`, `ltlm`, `canonical_tpq` and `dynamics_thermal`
approximate, gathered from the sections above. `SampleEstimate.error`
and `DynamicalSpectrum.sampling_error` describe sampling alone: none
of the biases below is in them.

 * The Krylov truncation. Every exponential, spectral measure and line
   comes from Krylov spaces of at most `krylov` vectors, `200` by
   default in `FtlmOpts`, `LtlmOpts` and `TpqOpts`, `300` in
   `DynamicsThermalOpts`: exact when that is the dimension of the block
   on the path that keeps the bases, an approximation below, growing
   with the inverse temperature and the spread of the spectrum. A
   start vector of `dynamics_thermal` has two such spaces, one for the
   start vector and one for the image `a |r>`, and its Boltzmann factors
   and lines are those of both. The shift of the sums is the lowest Ritz
   value met, at or above the true ground energy: `<O> = N / Z` does not
   depend on it, `F`, `S` and `C` inherit the truncation.
 * The free path. When the Krylov bases of a block do not fit the budget,
   `ftlm`, `ftlm_tail` and `ltlm` run the three-term recurrence without
   them and regenerate the vectors in a second pass: the regenerated
   basis is orthogonal in rounding only, the loss growing with the
   Krylov dimension (`FTLM without a stored basis`); `ltlm` runs it on
   `P H P`, with no claim of exactness. The path follows the memory, not
   a choice: a larger `budget` removes this bias.
 * The sampling. `src/sampling/starts.rs` keeps two distinct random
   distributions: normalized uniform components for `ftlm` and normalized
   Gaussian vectors for `ltlm`, `canonical_tpq` and `dynamics_thermal`.
   In `ftlm` the error of a ratio is propagated from the full covariance of
   its sums to the first order, in `ltlm`, `canonical_tpq` and
   `dynamics_thermal` the stratified Jackknife is taken on the quantity
   itself. A block of fewer than two start vectors gives no error. The
   Jackknife error of few start vectors is small on heavy-tailed ones,
   by a third at eight: the agreement of an estimate with a reference is
   judged on 32. A ratio of two estimated sums, as `<O> = N / Z`, is
   biased by `O(1 / R)`. Where supported, `StartKind::Basis` removes
   sampling error, not Krylov truncation error.
 * The typicality of TPQ. `canonical_tpq` needs inverse temperatures
   that are finite and positive. The error of the energy of `R` start
   vectors is about `sqrt(Tr((H - U)^2 A^2) / (R Z^2))` with
   `A = e^{-beta (H - E_0)}`: small when the thermal state spans many
   states, large in a small block or at a low temperature, where more
   start vectors are needed (`Canonical thermal pure quantum states`).
 * The blocks. An observable that is not Hermitian on a block or leaves
   it is refused by `ftlm`, `ltlm` and `canonical_tpq`; in
   `dynamics_thermal` the operator `a` must map a block into a block of
   the list or onto nothing. A `b^dag` mapping it elsewhere leaves the
   denominators of the block alone. The trace runs over the blocks
   given: a sector left out of the list is left out of every estimate.
 * The low states. `ltlm` is exact once every state of a block is a low
   state; the enumeration of the low states couples the blocks, so a
   shard of it is refused. `dynamics_low` traces the kept subspace
   alone.
 * The omitted weight. The `bound` of `diagonalize_thermal` and the
   estimate of `ftlm_tail` hold only when a degenerate cluster at a
   threshold is kept as a whole; the standard error of `ftlm_tail`
   covers the sampling alone, and its step function is biased by a
   Krylov dimension below the dimension of the block.
 * The phases. `dynamics_thermal` uses random starts. For a real channel,
   a single contribution can still be complex. `integrated_weight`
   reports the real part of the integral.

## Shards

A `Shard` names one of `count` parts of a call, `Shard::index` and
`Shard::count` reading them: the fields are private and `Shard::new`,
which refuses `count == 0` and `index >= count`, is the only way to build
one, no entry checking a shard again. `holds(i)` is `i % count == index`,
and `Shard::whole()` is the one shard that holds
everything. Merging compatible sampling shards reproduces the complete
call bit for bit. A thermal search over a subset of blocks instead has
its own energy reference and stopping rule. Since 2026-12-21 `Shard`
is `fir::parallel::Shard`, imported from Fir as `Complex` is (`Shard`
stood at `rusted::shard` before), and `Shard::new` refuses by a panic,
an `Error::InvalidInput` before.

 * By block, `BlockSearchOpts { eigensolver, shard }` in
   `diagonalization`. Its `lowest` method searches indices `b` with
   `b % count == index`, each as in `diagonalize_lowest`. Its `thermal`
   method enumerates the blocks of this shard alone, with
   their positions in the complete list (the seeds of their start
   vectors come from them), its arrays counted in the order of the
   shard, `skipped` pointing into the blocks returned and `emin` the
   lowest eigenvalue of the shard. A shard without a block gives a
   spectrum without blocks, and the thermal enumeration of a shard
   without a block is refused as that of a list without blocks.
 * By block and start vector, `ftlm_part(h, space, blocks, betas,
   observables, opts, shard)`: of the block at the position `b` it
   takes the start vectors of the numbers `i` with
   `(b + i) % count == index`. The `FtlmPart` it returns holds the
   shard, the inverse temperatures, the number of observables, a
   manifest of every block of the input (its dimension,
   its number of start vectors, the kind of the start) and what every
   start vector adds to the traces.
 * A part is not an estimate: every start vector carries its own shift,
   its lowest Ritz value. `ftlm_merge(&[FtlmPart])` splices the start
   vectors back in the order of the blocks and of their numbers and
   sums them on the scale of the lowest Ritz value met over all the
   parts, as `ftlm` does.
 * `ftlm_merge` refuses what it cannot take, with a message telling
   what is wrong: parts that do not agree on the inverse temperatures or
   on the blocks of the input, a shard twice, a number of shard not
   below their count, a start vector outside the list of the blocks or
   not one of its own shard, a start vector missing or met twice,
   incompatible seeds, budgets or Krylov dimensions, malformed or non-finite
   trace rows, and no start vector at all. The Hamiltonian and the actual
   observables must still be the same, which the caller must ensure.
   The rows of the reduction are held within the dense budget.
 * A shard uses the same operator representations as the whole trace.
   It never spends skipped records on a transition table. If its own
   metadata prevents it from building a required table, the shard returns
   `Error::CapacityExceeded` rather than changing the summation order.
   `ftlm` keeps its own loop over blocks and shares the block computation
   with `ftlm_part`.
 * `ftlm_tail` is not sharded.

## Dynamical correlation functions

`src/dynamics/states.rs` and `src/dynamics/fraction.rs`
compute the spectrum of `<b(t) a>` or, with `b` absent, `<a^dag(t) a>`.
`DynamicalSpectrum` holds `omega`, `value`, `sampling_error`, the real
`integrated_weight` and any thermal `truncation` diagnostics. A zero
sampling error does not bound errors from truncation or Krylov projection.
`DynamicsZeroOpts` for `dynamics_zero`, with `krylov`, `broadening`,
`terminator`, `budget` and `eigensolver`; `DynamicsLowOpts` for
`dynamics_low`, the same with `cutoff` and `max_states`; and
`DynamicsThermalOpts` for `dynamics_thermal`, with `krylov`,
`broadening`, `samples`, `seed` and `budget`. `broadening` is a
`Broadening`, the Lorentzian of half width `0.1` by default: every line
of the spectral measure, of the Ritz states of a cross spectrum and of
a start vector of `dynamics_thermal` takes that line shape. All bound
the Krylov space by `krylov`, the dimension of the block
at most, and the memory by `budget`, as `FtlmOpts::budget` does; the
first two name the `terminator` of a diagonal spectrum, `Open` or
`SquareRoot`, and carry the options of the low eigenpair searches in
`eigensolver`. The fraction closed by the square-root terminator is taken
at the complex energy, its line a Lorentzian: another line shape is
refused with it, the `Open` terminator giving every line shape exactly.

 * `dynamics_zero(h, space, blocks, a, b, omega, opts)`: the states of
   the ground level, by `diagonalize_lowest` and `ground_level`, each
   with the weight `1 / g`. With `b` unset the spectrum of `a^dag a`,
   Hermitian or not, comes from the spectral measure of the Krylov space
   of `a |n>`, the energies those of `H`; with `b` set the cross spectrum
   comes from the resolvent between `b^dag |n>` and `a |n>` across the
   real axis. The diagonal integral is the squared norm of `a |n>`.
 * `dynamics_low(.., betas, ..)` enumerates at the smallest inverse
   temperature. Each temperature uses its own partition function and
   omitted-weight estimate over that common set of states.
 * `dynamics_thermal(.., betas, a, b, omega, opts)`: the form of the
   finite-temperature Lanczos method, on stored bases. A start vector
   gives the basis of `|r>` and that of `a |r>` in the block `a` maps
   its block into, and the overlap matrix `M = Q~^dag c Q` through the
   operator `c`, `b^dag` if supplied and `a` otherwise; the numerator of
   a line carries `e^{-beta (eps_i - s_r)} <r|i> <i|c^dag|j~> <j~| a r>`
   over the Ritz states and the denominator `|<r|i>|^2` times the
   Boltzmann factor. With `b` unset `c` is `a` and the function is the
   self-correlation `<a^dag a>`, real; with `b` set it is the cross
   correlation `<b a>`, complex. `sampling_error` is the larger standard
   error of the two parts. `integrated_weight` is the real integral. A
   `b^dag` mapping the block elsewhere than `a` leaves the denominators
   of the block alone. No continued
   fraction is closed, the terminator having no counterpart here.
   `dynamics_thermal_part(.., shard)` handles the pairs `(block, start
   vector)` the shard holds and `dynamics_merge` checks the sampling
   settings, memory budget, frequency and temperature grids, broadening,
   block records
   and both parts of the complex samples. Operator selection counts
   records in all preceding blocks; sample admission counts the records
   actually held. Errors are the stratified Jackknife of `ltlm`, taken
   over the real and the imaginary part alike.
 * A target must contain the actual image of the source subspace.
   Parent-sector membership is not sufficient for a projection. A zero
   image gives no transition; a nonzero image that cannot be represented
   by the required target is an error, not a zero contribution.
 * In a cross spectrum the resolvent is not taken once a frequency: the
   other image is projected onto the Krylov basis once, and every
   frequency is the sum of the lines of the Ritz states between the two
   images with the line shape of the options, the same Galerkin solution
   without a vector of the block a frequency.
 * The rows of a start vector of the finite-temperature form are exact,
   `9e-17` against the explicit sums; the Jackknife error of eight start
   vectors is small on heavy-tailed start vectors, by a third at times,
   so the agreement of an estimate with the exact spectrum is judged on
   32 of them.
 * The reference is `ref_dynamics.py`: the `Sz = 0`
   sector of the ring of 22 spins, 705,432 states, the operator
   `sqrt(3 / L) sum_j (-1)^j S^z_j`, whose square is `S(pi)` in the
   convention of `spin_structure_factor`: the sum rule
   `3.527175309866415` met to `2.6e-13` and the spectrum at 21
   frequencies to `5.7e-11` by `dynamics_heisenberg_l22` in a budget of
   4 GiB.

## Optical conductivity and Drude weight

`conductivity` (`src/transport/conductivity.rs`) gives the optical
conductivity of a lattice from its current `J = dH / dA` and the kinetic
energy of its bonds `tau = d^2H / dA^2`, the two `lattice_current` and
`bond_kinetic` of `models` give under the Peierls substitution, in units
`hbar = e = k_B = 1` and for the volume `Lattice::volume()`. The regular
part is made of unbroadened lines `(Delta, w)`, gathered in
`OpticalConductivity::lines` in ascending order of the position and broadened into
`sigma_reg` by the Lorentzian of the half width `ConductivityOpts::broadening`.

 * A line stands for a pair of states. From a kept state `n`, of the
   weight `p_n`, to a state `m` kept too, one line
   `pi (p_n - p_m) |J_nm|^2 / (V Delta)` at `Delta = E_m - E_n`; to a
   state left out, two lines, at `Delta` and at `-Delta`, each of the
   weight `pi p_n |J_nm|^2 / (V Delta)`: the commutator counts both
   directions of a pair, and a state left out is not counted from
   itself. A pair of a gap within `degeneracy` gives no line. With every
   state kept this is `pi (1 - e^{-beta omega}) C_JJ(omega) / (V omega)`
   away from zero frequency, `C_JJ` the correlation function of `J`: the
   spectral function of the retarded response `<<J; J>>^R` over `V`,
   every line divided by its own position, not by the frequency of a
   grid.
 * The populations are those of the kept subspace alone. At zero
   temperature (`beta = None`) the kept states are the ground level,
   every state of it with the weight `1 / g`; otherwise they are the low
   states `diagonalize_thermal` keeps at `beta`, with
   `p_n = e^{-beta (E_n - E_ref)} / Z_kept`, the blocks being taken in
   the order they are listed, as `diagonalize_thermal` takes them.
 * The Drude weight is that of Kohn,
   `D_opt = (<tau> / 2 - sum_n p_n S_n) / V` with
   `S_n = sum_{|E_m - E_n| > degeneracy} |J_nm|^2 / (E_m - E_n)`. At zero
   temperature it is the curvature of the lowest energy under the vector
   potential, `d^2 E_0 / dA^2 / (2 V)`, negative on a ring of `4n` sites,
   whose lowest energy sits at the flux `pi`. It is split into
   `DrudeWeight::regular = D_opt - D_deg` and
   `D_deg = beta / (2 V) sum_n p_n |P_{E_n} J|n>|^2`, the projection on
   the kept states degenerate with `n`: a diagnostic of the temperature,
   zero at zero temperature, taking no part in the sum rule.
 * The sum rule `2 pi D_opt + sum_lines w = pi <tau> / V` holds on the
   unbroadened lines: `OpticalConductivity::sum_rule` is the right side and
   `OpticalConductivity::residual` what the two sides miss each other, which the
   Krylov approximation of the transitions to the states left out and a
   degenerate multiplet cut by the limit on the low states make
   non-zero.
 * The transitions to the states left out come from the Krylov spectral
   measure of the image of `J` off the kept states, of at most
   `ConductivityOpts::krylov` vectors, kept orthogonal to them. An
   image that vanishes to the rounding gives none: it is told from the
   scale of the current on eight basis vectors of the block.
 * `J` and `tau` must be Hermitian and map every block into itself;
   otherwise `Error::InvalidInput`, as for a volume, a degeneracy or a
   width that is not finite and positive and for an inverse temperature
   that is not finite and positive.
 * `operators::spin_scattering` and `operators::density_scattering` build
   `O_q = (1 / sqrt(L)) sum_j e^{i q x_j} O_j` of the dynamical structure
   factor over the spin sites, `S^z_j` or `S^+_j`, or over the fermionic
   modes, `n_j`; `S(q, omega)` is the correlation function `dynamics_*`
   gives for them. With `S^z_j` its integral is a third of the static
   structure factor of `spin_structure_factor`,
   `S(q) = (1 / N) sum_{ij} e^{iq (r_i - r_j)} <S_i . S_j>`, on a state
   invariant under the rotations of the spin.
 * The reference is `ref_transport.py`, numpy over
   Jordan-Wigner fermions and explicit Lehmann sums: the ring of six
   spinless fermions (`<tau> = 4`, `D_opt = 1 / 3`, no line) and the
   Hubbard ring of four sites (`<tau> = 3.252050`, `S = 5.045147`,
   `D_opt = -0.854780` at zero temperature, and `D_deg = 0.010008` at
   `beta = 5` with every state kept), their lines and their conductivities
   met to `1e-10`; the open Heisenberg chain of eight sites gives the
   structure factor of `S^z_q` at `q = pi / 2` and `pi`.

## Impurity problem

`impurity_problem(input)` (`src/impurity/problem.rs`) builds the space,
`h_int - mu N + bath` and an `ImpurityBath`: `Chains` with one optional
chain per mode, or `MatrixStar` for the coupled matrix bath. Its mode
dimension must match the impurity. `BathMethod` is
`Grid`, the bath discretized on the grid of the input by a non-negative
least-squares fit of its Matsubara or its imaginary-time data, `Star`,
the levels given per mode, and `MatrixStar`, the star of an
off-diagonal hybridization given directly.

`ImpurityInput` describes the problem, not the solver. Pass a `SolverMode`
to `solve_impurity(input, mode)` for default settings, or call
`solver.solve(input)` for an explicit `ImpuritySolver`. `bethe_dmft` uses
only the supplied solver throughout its iterations.

Both frequency axes use the actual discrete bath in Dyson's equation.
For the spectral matrix use `(G^R dagger - G^R) / (2 pi i)`, not the
imaginary part of each entry. This distinction matters for complex
hopping. Only the full-spectrum output contains a `SingleParticleGreen`
and a `ThermalState`. `terms(a, b, &PoleReductionOpts)` applies
optional pruning and merging to an already constructed Green function.

For Bethe DMFT, `input_delta` is the target before fitting and
`candidate_delta = t^2 G` the field before mixing. Compare the candidate
with the target for convergence, then mix these same fields. The bath
fit residual is a separate diagnostic, `bath_residual`. Low-energy
reports are carried into the iteration history.

## Finite-temperature low-energy impurity solver

`LowEnergySolver` (`src/impurity/low_energy.rs`) is the impurity solver
for an impurity whose full spectrum is out of reach:
`solve_impurity(input, SolverMode::LowEnergy)` selects the defaults.
`solve_with_report` returns a `LowEnergyReport` beside the output.
`solver.eigensolver.method` selects Lanczos or Davidson for the
low states, independently of the Arnoldi resolvents. The Matsubara and the
retarded Green's functions are the sums of the resolvents
`q(z) = <u | (z - H)^-1 | u'>` of the Hamiltonian between the starts
`c^dag |n>` and `c |n>` of the kept states, on the blocks the starts
land in, with the shifted energies folded into the shifts:

 * `G_ab(z) = (1 / Z) sum_n w_n [q^{++}_ab(E_n + z) - q^{--}_ba(E_n - z)]`

the conventions of `lehmann_single`. The bath,
the Weiss field and the self-energy are those of `FullSpectrumSolver`.

The solver is in the manner of the Lanczos solver of EDIpack, which
keeps the low-lying states of `e^{-beta (E - E_0)}` below a cutoff and
evaluates the resolvents on the Krylov spaces of `c |n>` and
`c^dag |n>` (Amaricci et al., Comput. Phys. Commun. 273, 108261
(2022)), and at the scale of Liebsch and Ishida, who solved clusters of
twelve to fifteen levels, the largest sector of `4.1e7` states on
thirty-two processors, by full diagonalization up to about eight levels
and by the excited states of an Arnoldi process beyond (J. Phys.:
Condens. Matter 24, 053201 (2012)): eight bath levels per spin is
their cluster of nine levels, the largest sector of 15,876 states. The
resolvents come here from an Arnoldi factorization with shifted solves,
where both take the Lanczos recursion.

* The shifted trace follows `Partial thermal spectra`. The same global
  selection rule is used for the impurity, not a per-state threshold
  based on the first probe of each sector. `omitted` is the conditional
  estimate relative to `Z_K`. Raise `max_states` if `capped` is true.
* A start gives one Arnoldi basis (`arnoldi_resolvent`), of `krylov`
  vectors at most, that solves every frequency; a resolvent is returned
  when its true residual is at most `tolerance` times the norm of its
  start, and the solve fails with `Error::NotConverged` when the basis
  does not certify it. The basis needed grows with the width of the
  spectrum and shrinks with the distance of the lowest Matsubara point
  from the real axis: at `beta = 20` and `tolerance = 1e-10` the worst
  residual of a start is `8.6e-7` on 200 vectors and `1.9e-11` on 400
  for the blocks of 1,225 states of six bath levels per spin, and
  `4.2e-8` on 200, `6.1e-10` on 400 and `1.5e-14` on 512 for the blocks
  of 15,876 states of eight.
* The solve of the shifts of a start is the elimination with partial
  pivoting that the Hessenberg form of the projected matrix allows, a
  work of the order `m^2` for `m` vectors; until 2026-12-11 it was a
  Gauss-Jordan elimination of the whole matrix, of the order `m^3`.
  Measured in release at `m = 512`: one solve 0.56 ms against 60 ms,
  and the 64 Matsubara shifts of a start 0.045 s against 4.25 s, 37
  per cent of the 11.5 s of a start on the eight levels; the two
  solutions agree within `1.1e-15`.
* The references of the tests: on the eight-mode model of three bath
  levels per spin the solve with nothing left out meets the full
  spectrum within `2.8e-13` with the Lanczos search at `1e-12`, and
  within `1.1e-11` with its default; the mean-field loop with the
  default options takes the 33 iterations of the loop with the full
  spectrum and ends within `6.0e-13`; six bath levels per spin, 16,384
  states, meet the dense diagonalization of the reference script within
  `5.3e-12` in nine minutes and eight, 262,144 states, within
  `3.5e-11` in forty-six minutes.

## Krylov exponential action

`src/krylov/propagate.rs`: `propagate(dim, matvec, v, times, opts)` gives
`e^{-iHt} v` for every `t` of `times`, `H` a Hermitian operator of the
dimension `dim` given by its product `matvec(x) = H x`, with a
certificate of the error of the result. `PropagatorOpts { krylov,
tolerance, budget }` and `Propagated { vectors, iterations, defect,
norm_error }` are reached through `rusted::krylov`.

  * The start vector is tridiagonalized once by the three-term
    recurrence, that of Lanczos without reorthogonalization and
    without keeping the basis, and a second pass of the same
    recurrence expands every result; all the times share the two
    passes. Three vectors of the space and one output per time are
    alive, billed against `opts.budget` before anything is allocated.
  * The certificate: the approximation `psi_m(t)` of `m` vectors
    leaves the basis by the coupling `beta_m`, and `|e^{-iHt} v -
    psi_m(t)|` is at most `|v| [beta_m B(|t|) + 64 m eps |t| s]`, `s`
    the larger of `1` and of the largest eigenvalue of `T_m` in
    absolute value. `B(T)` bounds the integral of `|e_m^T e^{-isT_m}
    e_1|` over `[0, T]`, by the smaller of a bound of the energy and
    one of a series on each of `256` pieces. A result is returned once
    its error is certified at `opts.tolerance`; otherwise
    `Error::NotConverged`, with the number of vectors of the last
    attempt and the largest relative bound.
  * With `krylov` of `0` the basis is tried with `16`, `32`, `64`,
    `128` and `256` vectors, the dimension of the space at most, and
    the first certified one is kept; a positive `krylov` is used as it
    is, never enlarged, and cut to what `budget` holds, `budget / (16
    dim)` vectors: `12` at `1e7` states under the default budget.
  * The margin `64 m eps |t| s` grows with the number of vectors, with
    `|t|` and with the spectrum: at the default tolerance of `1e-12`
    it exceeds the tolerance from `32` vectors on unless `theta_max
    |t|` is below `2.2`. A long time is refused for that alone, and
    the caller gives `tolerance`: `PropagatorOpts::tolerance`, and for
    the steps of `evolve_state` and `evolve_quench`
    `StateEvolutionOpts::tolerance`, `1e-12` by default. The floor of `s` at `1`
    makes the couplings a breakdown
    drops, below `32 eps max(|alpha|, |beta|, 1)`, count.
  * The bound is tight where the integral it bounds is not tiny: on a
    spectrum of the width `30` with `24` vectors the ratio of the
    bound without the margin to the integral is `1.0017` at `t = 1`
    and `1.00004` at `t = 2`. On a dense spectrum it is a floor: the
    coupling the recurrence measures without reorthogonalization stays
    of the order of the spectrum at every dimension, and the bound
    comes down by what reaches the last vector alone.
  * The norm of the result is kept at every dimension of the basis and
    says nothing of the error: `norm_error` is a diagnostic, growing
    when the recurrence loses the orthogonality of its vectors.
  * Refused, `Error::InvalidInput`: no time or one that is not finite,
    a `v` that is zero, not finite or of another length than `dim`,
    and a `tolerance` that is not finite and positive.

## State-vector real-time channel

`src/realtime/state.rs` evolves one state vector on one block in real
time, for a block too large for the dense evolution of `OperatorEvolution` and
for operators of a single time: `StateEvolution { times, expectations,
entropies, states, norm_error, energy_error }` holds what was recorded, the
expectation value of the operator `o` at the recorded step `k` being
`expectations[o][k]` and `entropies[k]` being empty unless a subsystem
is given.

 * `evolve_state(space, steps, basis, psi, dt, stride, opts)`: `steps[k]`
   is the Hamiltonian of the step `k`, constant over the step of `dt`,
   and `steps.len()` steps are taken from the state `psi`. A driven
   problem takes the Hamiltonian at the midpoints of the steps, as
   `midpoint_steps` lists them and `OperatorEvolution::piecewise` follows
   them: a step with time-dependent coefficients has them frozen at its
   midpoint by `Expr::freeze`, and `evolve_state` freezes the step `k`
   at `k dt` before the operator is built.
 * `evolve_quench(space, h, basis, psi, dt, nt, stride, opts)`: the
   constant Hamiltonian `h`, its operator being built once;
   `energy_error` is the absolute change of `<H>` from the first step
   to the last, which the evolution conserves, and `0` for
   `evolve_state`.
 * The state is recorded on the step `0` and on every `stride`-th step
   after it, at the time `k dt`, the state vector too when
   `StateEvolutionOpts::keep_state` is set.
 * `StateEvolutionOpts { observables, system, krylov, tolerance, keep_state }`:
   the operators of a single time, constant and measured on the recorded
   steps only;
   the factors of the subsystem whose entanglement entropy is recorded;
   the number of Krylov vectors of a step, `0` choosing it as
   `PropagatorOpts::krylov` does; the relative error a step is
   certified to, given to `PropagatorOpts::tolerance`, `1e-12` by
   default. A step whose length times the width of the spectrum is
   above `2.2` is certified on the default with `16` vectors alone and
   ends in `NotConverged`: give a larger tolerance or shorter steps.
   `keep_state` records the state vector on every recorded step, `16`
   bytes per amplitude, and is off by default.
 * Every step is one call of `propagate` on the action of the Hamiltonian
   of the step on the block: a step that `propagate` does not certify
   within its tolerance is `Error::NotConverged`, and `norm_error` is
   the largest bound of the norm over the steps. The operators of two
   times still go through `OperatorEvolution`.
 * The operator of a step and the observables are built by
   `Action::on_block`: on a Fock block by its leak rule, on a projected
   one by `check_block_invariance`, so that an operator leaving the
   block is `Error::InvalidInput` before a step is taken. On a
   projected block the observables commute with the projection: the
   double occupancy of one site is refused on a block of a momentum,
   the sum of it over the sites is taken.
 * `reduced_pure_state(space, system, basis, psi)`, in
   `src/entanglement/reduced.rs`, is the reduced
   density matrix of the
   subsystem in the state `psi`: the states of the sector alone, a
   projected block lifted by `BlockBasis::lift`, the amplitudes grouped by
   the configuration of the environment as `reduced_ensemble` groups them
   and signed by the environment modes below the system; the matrix and
   the workspace of its eigendecomposition are billed against
   `DENSE_BUDGET` before anything is allocated, and the entropy is
   `von_neumann_entropy(rho)`: with its cutoff of `1e-12`, the entropy
   of a graded spectrum, as that of the left half chain of the ring of
   twenty spins, is given to about `1e-10` ("Dense Hermitian
   eigendecomposition"). The sign cancels between the two
   amplitudes of a matrix element in a block of a fixed particle number
   unless an environment mode lies between the modes of the system.
 * Refused, all `Error::InvalidInput` with the name of the function at
   the head of the message: a step that is not finite and positive, no
   step, a stride of `0`, a state without one amplitude per state of the
   block.
 * `SpectralQuench::quench_constant` starts from the thermal state at the
   inverse temperature given. Both Hamiltonians must preserve the supplied
   projected blocks. For the state to be the ground state the
   weight of the first excited state has to be small, and `60` leaves
   `1.5e-2` of it on the XXZ ring of 8 spins, whose gap is `0.07`. The
   comparisons of the tests agree with the dense evolution to
   `1.2e-14`.
 * The reference is `ref_state_evolution.py`: the
   anisotropy quench `delta = 0.6 -> 0` of the ring of 14 spins, the
   `Sz = 0` sector of 3432 states, `<S^z_0 S^z_r(t)>` for `r < 8` and
   `t < 6`; `state_heisenberg_l14`, in a release build, meets the 48
   values to `3.8e-15`.

## Two-time correlators from state vectors

`src/realtime/two_time.rs` takes the two-time correlators of a
piecewise-constant evolution from state vectors, for a block too large
for the stored operators of `OperatorEvolution`: the states at the
recorded times are propagated once and kept, then one column of the grid
of times is taken at a time.

 * `evolve_two_time(space, steps, blocks, start, pairs, dt, stride,
   opts)`: the steps are those of `evolve_state`, the step `k` frozen at
   `k dt`. With `U_k = e^{-i h_k dt}`, `W_n = U_{n-1} ... U_0`, the
   states `|phi_s>` and the weights `w_s` of the initial state and
   `|psi_k^s> = W_k |phi_s>`,
   `<X(t_n) Y(t_m)> = sum_s w_s <psi_n^s| X U_{n-1} ... U_m Y |psi_m^s>`
   for the recorded times `t_n = n stride dt`, `n >= m`.
 * `TwoTimePair { x, y }` is one correlator: `y` carries a state of
   `blocks[0]`, the block of the state, into the block of its image and
   `x` carries the image back into `blocks[0]`. Blocks must be mutually
   orthogonal. Find the image among `blocks` as in `dynamics_zero`:
   verify the actual image, not just the parent sector. For a single
   target, supply the block containing the whole image. A pair whose
   `y` annihilates every state is zero, as one whose image `x` carries
   into another block of the list; an image in none of the blocks is
   `Error::InvalidInput`. Pairs sharing `y`, the same reference, share
   its propagation.
 * The image `y|psi_m^s>` is propagated from `t_m` on, one `propagate` on
   the block of the image per step, and at every recorded `n` within
   `opts.tau_max` the propagated image is carried back by `x` and read
   against `|psi_n^s>`: the operators are never formed and the cost is
   one propagation per pair of times and per distinct `y`. The operator
   of a step is built within the remaining budget. A transition between
   projected blocks acts in their coordinates, after the image has been
   checked against the target subspace.
 * `TwoTimeStart`: `Thermal { h0, beta, samples, seed, krylov }`, the
   canonical trace over the initial block. Propagate normalized thermal
   vectors, weighting them by their original squared norms with the
   energy shifts restored. At `beta = 0` use Gaussian starts. Divide the
   summed numerator by the summed weight; do not average ratios.
   `Low { h0, beta, cutoff,
   max_states, eigensolver }`, the low states of `diagonalize_thermal` on a
   Fock sector with their Boltzmann weights over the kept ones, the
   result reporting the `bound` on the omitted weight and whether
   `max_states` capped the enumeration; `States(Vec<(weight, vector)>)`,
   a pure state or a mixture, the weights normalized to sum to one.
   Vectors must have finite, nonzero norm and are used as supplied.
 * `TwoTimeEvolution { dt, stride, nsteps, times, tau_max, values,
   bound, capped, norm_error }`: `values[pair][n]` holds the
   `TwoTimeEstimate { mean, error }` of the recorded times `m` with
   `n - tau_max <= m <= n`, `correlator(pair, n, m)` reading one and
   `computed(n, m)` telling whether a pair of times is part of the
   result. The standard error of `Thermal` accounts for the ratio of
   weighted sums and combines the two components in quadrature. It is
   zero for a single sample or a non-stochastic initial state.
 * `evolve_greens(space, steps, blocks, start, modes, dt, stride, opts)`,
   in `src/greens/twotime.rs`, requires fermion modes, as do the tracked
   modes of `OperatorEvolution`, `lehmann_single` and `floquet_green`.
   Generic `evolve_two_time` pairs and observables can still be bosonic.
   `evolve_greens` evaluates `(c_a, c_b^dag)` and `(c_a^dag, c_b)` for
   every two of the modes, read
   as `TwoTimeGreen::{greens_gtr, greens_les, greens_ret, occupation}`
   in the conventions of `OperatorEvolution`: `G^<(t_n, t_m)` is `+i` times
   the conjugate of `<c_a^dag(t_n) c_b(t_m)>`, and the half of the grid
   with `n < m` follows from `G^>(t_n, t_m) = -conj(G^>(t_m, t_n))` and
   `G^<(t_n, t_m) = -conj(G^<(t_m, t_n))` with the modes exchanged. With
   a Fock sector as the block of the state its neighbouring sectors of
   one particle more and one less must be among the `blocks`: the images
   of `c_b^dag` lie in the first, those of `c_b` in the second.
 * `TwoTimeOpts { krylov, tolerance, tau_max, budget }`: the settings of
   `propagate` as `StateEvolutionOpts` gives them; the largest time difference in
   recorded steps, every pair by default, a pair of times beyond it not
   part of the result and refused by `correlator`; the budget of the
   whole call, including the initial ensemble, the tables of the pairs,
   recorded states, results, step operators and propagation workspace.
   The default is `VECTOR_BUDGET`; insufficient space is reported as
   `Error::CapacityExceeded`.
 * Refused, all `Error::InvalidInput` with the name of the function at
   the head of the message: no step, a step or a stride that is not
   usable, steps that are not a whole number of strides, no block, a
   block without a state, no pair, no mode, a `tau_max` that is not
   below the recorded times, an initial state that cannot be taken.
 * The references are the full matrices of the whole space: the
   correlators of five pairs, across the neighbouring sectors and within
   the sector, over a mixture of two states, and `G^>`, `G^<`, `G^R` and
   the occupations at every pair of the recorded times over the thermal
   state, agree to `1e-10`; twenty-four thermal pure quantum states come
   within five standard errors of the exact thermal state; the momentum
   blocks of the ring of four sites agree with the Fock sectors to
   `1e-10`, the images in the momentum blocks of the sectors `(2, 1)` and
   `(0, 1)`.

## High-harmonic generation

`src/transport/hhg.rs`: `hhg(space, basis, psi, lattice, hopping, u,
mu, opts)` with `HhgOpts { pulse, axis, dt, nt, omegas, window,
krylov }` gives the current of the state `psi` on the block `basis`
under the pulse `opts.pulse` along the axis `opts.axis`, and its
spectrum; `HhgSpectrum` holds the instants,
the current, the frequencies and the intensity.

  * `Pulse { e0, omega, t0, sigma }` is the pulse of Murakami, PRB
    103, 035110 (2021), with `u = t - t0`: the field `E(t) = E0 g(u)
    [cos(Omega u) - (u / (Omega sigma^2)) sin(Omega u)]` and the
    vector potential `A(t) = -(E0 / Omega) g(u) sin(Omega u)`, `E =
    -dA/dt`, the envelope `g(u) = exp[-u^2 / (2 sigma^2)]`;
    `vector_potential` and `field` are the two. A bond of the
    displacement `d` along the axis carries the Peierls phase
    `A(t) d` (`e = hbar = 1`).
  * The step `k` of the width `dt` is driven by the Peierls
    Hamiltonian `hubbard_peierls` at the vector potential of the
    midpoint of the step, `(k + 1/2) dt`, and the state crosses a
    step by `propagate` with at most `krylov` vectors: the series of
    the drive is the one of the pulse sampled at the midpoints, as
    for `evolve_state`. At the end `t_k = k dt` of a step the current
    operator `J_axis = dH / dA`, `current_at` at `A(t_k)`, and the
    state are taken at the same instant and `<psi(t_k)|J_axis(t_k)
    |psi(t_k)>` is recorded: `nt + 1` values from the instant `0`.
  * The spectrum is `I(omega) = omega^2 |sum_k (J_k - J_bar) w(t_k)
    e^{i omega t_k} dt|^2`, `J_bar` the mean of the record and
    `w(t) = exp[-(t - t0)^2 / (2 window^2)]` the window, at every
    frequency of `omegas` as given: the multiples of `Omega` are not
    assumed.
  * The hopping must carry no flux: the state is taken to be the one
    before the pulse, without one. The system keeps oscillating after
    the pulse, so the record has to outlast it by several windows:
    cut `2.5` windows after the centre of the pulse, the dimer
    without the interaction left `4e-2` of its third harmonic between
    the harmonics; `6` windows leave `4.3e-7` at `3.5 Omega`.
  * What is found between the harmonics is the tail of the lines
    around: the harmonics and the side bands `w0 +- n Omega` of the
    transition frequency `w0`. For the dimer, `w0 = 2`: at `Omega =
    2.5` the ratio `I(3.5 Omega) / I(3 Omega)` is `4.3e-7` for `E0 =
    0.2` and `2.3e-6` for `E0 = 1`; in resonance, `Omega = 2`, it is
    `1.5e-4` at `E0 = 0.2` and `5.3e-3` at `E0 = 0.5`; at `Omega =
    1.5` the side band `w0 + 2 Omega = 5` lies a quarter from `3.5
    Omega` and the ratio is `2.8e-2`.
  * Refused, `Error::InvalidInput` with `hhg:` at the head of the
    message: an `omega` of the pulse, a `sigma` or a `window` that is
    not finite and positive, an `e0` or a `t0` that is not finite,
    `omegas` empty or holding a frequency that is not finite, a flux
    in the hopping, a step that is not finite and positive, no step,
    a state without one amplitude per state of the block, and a
    space other than the one of the lattice. The lattice, the `u`
    and the `axis` are judged by `hubbard_peierls` and `current_at`.
  * The tests: the Hubbard dimer agrees with the dense drive by the
    same step Hamiltonians, `OperatorEvolution::piecewise` tracking the
    current and the kinetic energy of the bonds at the vector
    potential zero, to `2.9e-14` over 400 steps; on a chain, every
    bond of the displacement `1`, `J(a) = cos(a) J(0) + sin(a) tau`.
    The open chain of 4 sites without the interaction agrees with
    `ref_hhg.py`, the single particles by a
    Runge-Kutta scheme under the Hamiltonians of the midpoints, to
    `3.6e-15`. For the dimer without the interaction the six
    intensities are those of the script, `1e-6` for the odd harmonics
    and `3.5 Omega`, `1e-5` for the even ones, which stand below
    `2e-11` of the third; the spectrum is even in the frequency.

## Contour Green's functions

`src/greens/contour.rs` gives `G_c(z_1, z_2) = -i Tr[rho T_c c_a(z_1)
c_b^dag(z_2)]` on the L-shaped contour from one `SingleParticleGreen`
representation, with `c_a(z) = e^{i z H} c_a e^{-i z H}`: the Matsubara
function on the imaginary branch, the two-branch Keldysh form on the
forward and the backward branch, and the three-branch
Konstantinov-Perel form on all three. The form of the definition is
the one of KeldyshED.jl; no paper accompanies it, and the branches are
tied together by the identities below.

 * `Branch::{Forward, Backward, Imaginary}`: `z = t` on the two real
   branches, any finite `t`; `z = -i tau` on the imaginary branch,
   `tau` in `[0, beta]`.
 * The order along the contour: the forward branch with the time
   ascending, the backward branch with the time descending, a smaller
   `t` lying later there, the imaginary branch with `tau` ascending,
   and every point of a branch after every point of the branch before
   it. `T_c` puts the operator of the later point on the left, the
   exchange of the two fermion operators giving a minus sign.
 * `ContourGreen::new(lehmann, a, b)` takes a channel of the
   representation and `component(branch1, time1, branch2, time2)` one
   point on each of two branches; `contour_green(..)` is the two in one
   call. Two points coinciding on a branch, a `tau` outside
   `[0, beta]`, a time that is not finite and a channel that was not
   computed are `Error::InvalidInput`, the message naming the method.
 * A representation with a masked state is refused: the identities
   below hold for the thermal trace over every state alone.
 * The sum is the kernel `K_rc` of `SingleParticleGreen`, the row state `r` and the
   column state `c`, with the phase `e^{i (E_r - E_c) (t_1 - t_2)}` and
   the weight of `tau`, `e^{-(beta - tau) E}` for the origin of the
   trace and `e^{-tau E}` for the other state. The origin is the row
   state and the factor `-i` when `z_1` lies later, the column state
   and `+i` otherwise. The real part of a point of the imaginary branch
   is zero; `tau` is zero between two real points, the `tau` of the
   imaginary point when there is one, and the distance of the two
   points on the imaginary branch.
 * With `G^>`, `G^<` and `G(tau)` the functions of `SingleParticleGreen`:
   `G(t, -i 0) = G^<(t)`, `G(t, -i beta) = -G^>(t)`,
   `G(-i 0, t) = G^>(-t)` and `G(-i beta, t) = -G^<(-t)`, the real
   point lying on either real branch; `G(-i tau_1, -i tau_2)` is
   `i G(tau_1 - tau_2)` for `tau_1 > tau_2` and
   `-i G(beta + tau_1 - tau_2)` for `tau_1 < tau_2`, the
   antiperiodicity `G(tau - beta) = -G(tau)` included; from the
   forward branch to itself `G^>(t_1 - t_2)` for `t_1 > t_2` and
   `G^<(t_1 - t_2)` for `t_1 < t_2`, from the backward branch to
   itself the other way round; from the forward to the backward branch
   `G^<(t_1 - t_2)`, from the backward to the forward one
   `G^>(t_1 - t_2)`. On the Hubbard dimer at `beta = 5` the identities
   hold to `2.3e-16`.
 * The reference is `ref_contour.py`, the dimer by
   dense matrices of numpy and `c(z)` explicit for each of its complex
   times, the trace and the ordering taken literally; the arrangement
   of its exponentials is checked against the definition at 40 digits
   by `mpmath`. `tests/fixtures/contour.toml` holds 27 cases, and
   `contour_green` meets its 54 values to `3e-15`.

## Executables

The executable `rusted` takes five commands, `dmft`, `impurity`,
`spin`, `quench` and `xas`: `rusted <command> --key value ...`. Its
source is `src/main.rs`, which dispatches on the first word to the
module of the command in `src/cli/`; the modules share the command
line of `src/cli/args.rs`. `rusted --help` lists the commands, and
`rusted <command> --help` the keys of a command.

The command line is a list of `--key value` pairs. A key takes `true` or
`false`, an integer, a finite number, a text or a list of texts
separated by commas, the empty value an empty list, and has a default
written as on the command line, `none` for the empty list; a
key without one must be given. A key that is not taken, a key given
twice, a key without a value, a value that is a key, an argument that is
not a key and a value of another type are refused: a message on the
standard error, the exit code `1` and nothing on the standard output,
the parameters being taken before anything is written. A model, a
lattice, an observable or a polarization that is not taken is refused
the same way. `--help` prints the keys with their types, their defaults
and their help, and exits with `0`.

The output is text: lines of comments, `#`, naming the command, its
parameters and its columns, then rows of a name and numbers in the
format `.15e`, sixteen significant digits. A row is `name value` for a
scalar and `name index values` for a table, a complex number its real
and imaginary part, a matrix a column per mode.

* `rusted dmft`: `iteration` the index, the residual of the Weiss
  field, the residual of the bath and the occupations; `converged`,
  `iterations`, `occupation` after the loop.
* `rusted impurity`: `energy`, `free`, `entropy`, `heat`,
  `ln-partition`, `occupation`, `g_tau`, `g_iw` and `a_omega`, and with a
  phonon `phonon`, `<b^dag b>`.
* `rusted spin`: `level` the index, the energy, the degeneracy and the
  gap; `correlation` the distance and `<S_0 . S_r>`.
* `rusted quench`: `expectation` the time, the real and the imaginary
  part of `<O(t)>`.
* `rusted xas`: `xas` the incident energy and the absorption;
  `rixs_pi`, `rixs_sigma` the incident energy, the energy loss and the
  intensity.

`--solver` picks the impurity solver of `rusted dmft`: `spectrum`,
the default and the full spectrum, `ground`, the zero temperature of
the ensemble, or `lanczos`, `LowEnergySolver` with `--cutoff`,
`--max-states` and `--krylov`, `1e-9`, `20` and `200` by default. By
`lanczos` four comments end the output, `# lanczos kept`, `# lanczos
omitted`, `# lanczos capped` and `# lanczos max_residual`, the report
of the last solve of the loop. CLI option names are unchanged.

The presets `siam`, `1v1c` and `2v1c` of `rusted xas` are the models of
the removed EDRIXS fixtures `spectra_siam`, `spectra_1v1c` and `spectra_2v1c`:
the shells, the levels, the spin-orbit couplings, the crystal field and
the Zeeman field are those of the fixtures, the Slater integrals, the
broadenings `eta`, `gamma-h` and `gamma-f`, the polarization, the
inverse temperature and the grids are on the command line. The isotropic
light has no direction: its absorption and its scattering average its
three linear incoming channels; `rixs_pi` and `rixs_sigma` count the
outgoing photon in the pi and in the sigma polarization. The dipole
operator carries the radial matrix element that gives the operator of
EDRIXS itself, the inverse of `sqrt((2 lc + 1) / (2 lv + 1)) C(lc 0 1 0 |
lv 0)` with `C(j1 0 j2 0 | J 0) = (-1)^(j1 - j2) sqrt(2 J + 1) (j1 j2 J;
0 0 0)`: `-1` for `siam`, `p` to `s`, `sqrt(5 / 2)` for `1v1c`, `p` to
`d`, and `sqrt(3)` for `2v1c`, `s` to `p`.

`--model impurity` of `rusted impurity` is the impurity in the energy
forms of the reference of nQIST, through `impurity_model`: `--orbitals`
`1`, `2` or `3`, `--u`, `--j`, `--delta`, `--bz`, `--kanamori` for the
full Kanamori interaction against the density-density one, `--eps-up` and
`--eps-down` the crystal fields of the single band; `--bath` the bath
levels `mode:eps:v`, one per entry, the mode `spin * norb + orb`; the
phonon of `--phonon-nph` levels, at least `2`, of the frequency
`--phonon-omega`, coupled by `--phonon-g` to the sum of the occupations
of all impurity modes, not their product.
Its rows are those of the other models, a column per fermionic mode, and
`phonon`.

`tests/executables.rs` runs the executable through
`CARGO_BIN_EXE_rusted` on fixed parameters. On the reference command
line of a command the output
is compared with its reference file in `tests/executables/expected/`,
made once and checked by hand: a comment as text, a number within
`1e-10`. The reference command line of `rusted impurity`, `rusted spin`
and `rusted quench` is also the one compared with the library, value by
value within `1e-10`, and so is a command line of every other model,
lattice and observable of the three commands. `rusted xas` is compared
with the library on the `1v1c` preset.

## Scale acceptance

`tests/scale.rs` holds twelve cases, all ignored, that run the entries
without a dense matrix on sectors of `1e7` states against numbers
computed independently of RustED, in numpy and scipy: the scripts
`ref_scale_*.py`, their outputs kept in
`tests/fixtures/scale/` and described in `tests/fixtures/README.md`. A
case runs on its own, in release, on the test binary of
`cargo test --release --test scale --no-run`:
`/usr/bin/time -v timeout 2h <binary> --ignored --nocapture --exact
<name>`. It prints the quantities of its gate, its `iterations`, its
seconds and its peak resident memory, read from `VmHWM`, which must
stay under 8 GiB. `cargo test --test scale` compiles the cases and runs
none. A reference energy is met within `1e-8` and every residual within
`1e-10`; the gates on `iterations`, 800 recursion products (1200 for
the thermal enumeration), are several times what the references met.
The Hubbard rings are at `t = 1`, `U = 4`, `mu = 0`, the spin ring at
`J = 1`, `delta = 1`, no field.

 * `heisenberg_l26_lowest`: the `Sz = 0` sector of 26 spins `1/2`,
   10,400,600 states, the lowest pair in a budget of 5 GiB against
   `E0 = -11.553638852185`.
 * `heisenberg_l26_thermal`: the same sector, the thermal enumeration
   at `beta = 40` keeping two states in a budget of 4 GiB, the
   reference energy and the two states kept.
 * `heisenberg_l26_ftlm`: the same sector, four random start vectors of
   a Krylov space of 50 in two shards, merged: the lowest Ritz value at
   most `1e-6` above the reference and not below it beyond `1e-8` (a
   Ritz value of that space, not a converged eigenvalue), the entropy
   `ln D` at `beta = 0` within `1e-9`, and the energies at `beta = 5`
   and `20` above the ground state by at most `0.7` and `0.25`.
 * `heisenberg_l26_parity`: the even block of the rotation by `pi`
   about `x`, 5,200,300 states and no fixed point, against the
   reference energy.
 * `hubbard_l14_lowest`: the `(7, 7)` sector of the ring of 14 sites,
   11,778,624 states, the lowest pair in a budget of 5 GiB against
   `E0 = -8.088349103862`.
 * `hubbard_l14_momentum` and `hubbard_l14_parity`: the momentum block
   `0` of the same sector, 841,332 states, and its even block under the
   spin inversion, 5,891,028 states and 3432 fixed points, each against
   the reference energy.
 * `hubbard_l12_ring_lowest`, `hubbard_l12_ring_momentum` and
   `hubbard_l12_ring_thermal_ftlm`: the `(6, 6)` sector of the ring of
   12 sites, 853,776 states: the lowest pair against
   `E0 = -6.920353562419`; the twelve momentum blocks, the smallest of
   their lowest eigenvalues against the same; the thermal enumeration
   at `beta = 30` and the entropy at `beta = 0` of two random start
   vectors, `ln 853776` within `1e-9`.
 * `hubbard_l8_projected`: the momentum and the parity blocks of four
   sectors of the ring of 8 sites, the three entries on a block held as
   the data of its projection against the same block held as its dense
   transform, from the same start vectors, every mean within `1e-9`
   relatively; an error bar beyond that within `1e-11` of the moments
   its samples are made of, the rounding of the samples.
 * `su2_l8_block`: the block `S = 0` of the `(4, 4)` sector of the
   ring of 8 sites, 1764 states, against the lowest eigenvalue of the
   sector within `1e-10`.

Twelve cases ran on 2026-12-08, `benches/log.md` holding the numbers;
two of the four full runs of the bench were left undone with the leave
of the user. Twelve passed, `heisenberg_l26_ftlm` with the gate on
`emin` the user set that day: the lowest Ritz value of a Krylov space
of 50 on the whole sector is `4e-7` above the ground state, where the
plan asked `1e-8`; the path is not the cause (`FTLM without a stored
basis`). The
ground state of the ring of 14 Hubbard sites was met in the block of
the momentum `0`, 85 products in one pass, again in the even block of
the spin inversion, 249 products in two passes, and on the whole
sector, 288 products in two passes; that of the ring of 26 spins `1/2`
in the parity block of the rotation by `pi` about the `x` axis, 170
products in two passes; the thermal enumeration of that sector at
`beta = 40` kept two states in 461 products.

`tests/scale_phase2.rs` holds the acceptance of the second scale-up at
a million states on the same pattern: six cases, all ignored, against
`ref_phase2.py`, and two written and not run,
`ltlm_heisenberg_l26` and `dynamics_heisenberg_l26`, which are not among
the cases that must pass: a case is run by its name. A reference energy
is met within `1e-8`, every residual within `1e-10`; no gate is set on
the seconds. The six passed on 2026-12-09, `benches/log.md` holding the
numbers.

 * `ltlm_heisenberg_l22`: the `Sz = 0` sector of the ring of 22 spins,
   705,432 states, at `beta = 10` and `20` with four low states and
   eight start vectors of a Krylov space of 100: the four low states
   against the reference, and the energy and the entropy within three
   standard errors of the reference, two of the estimate and `1e-4` and
   `1e-3`.
 * `tpq_heisenberg_l22`: the same sector with two start vectors, the
   energy within `5e-3 max(1, |E|)` of the reference of `ltlm`, the size
   of the typicality error.
 * `momentum2d_hubbard_square4x4`: the block of the momentum `(0, 0)`
   of the `(4, 4)` sector of the `4 x 4` torus, 3,312,400 states, its
   dimension and its lowest eigenvalue against the reference.
 * `time_reversal_hubbard_square4x3`: the `(2, 2)` sector of the `4 x 3`
   torus, 4,356 states, passes `TimeReversal::check` under the flux
   `0.5` and fails it under the flux `0.25`.
 * `conductivity_hubbard_l12`: the block of the momentum `0` of the
   `(6, 6)` sector of the Hubbard ring of 12 sites, the residual of the
   sum rule within `1e-6` of it. The ground state of the ring lies in
   the block of the momentum `pi`; the case closes the sum rule on the
   lowest state of the momentum `0`, as the plan wrote it.
 * `conductivity_hubbard_l12_pi`: the block of the momentum `pi` of the
   same sector, which holds the ground state of the ring, added by the
   decision of the user: its lowest eigenvalue against the reference of
   the ring, `<tau>` and `D_opt` against the reference within `1e-8`,
   and the sum rule.

## Public interface changes

What the scale-up of 2026-12-08 changed in the interface of the crate,
for a caller of the versions before it.

On 2026-12-12 the crate dropped `serde`: no public type is `Serialize`
or `Deserialize` any more. The sentences on JSON below describe the
scale-up as it was made.

 * `LanczosOpts` gained `budget`, `max_restarts`, `shard`, `method` and
   `block`: a struct literal that names every field does not compile
   any longer, `..Default::default()` completes it. Options read from
   JSON written before carry the defaults for the five, and are written
   with them from now on.
 * New at the root of the crate: `Shard`, `Eigensolver`, `davidson`,
   `FtlmPart`, `ftlm_part` and `ftlm_merge`.
 * The blocks of `build_blocks` are serialized in three forms
   (`Structural projections`). A dense projection is written as before,
   byte for byte, and every file written before is read; a structured
   projection writes its canonical data, which the versions before do
   not read.
 * `Projection::transform()` panics for a structured projection whose
   dense form does not fit the dense budget.
 * `diagonalize_lowest`, `diagonalize_thermal`, `ftlm`, `ftlm_tail` and
   the two `expectation`s take a projected block in either form; before
   they refused one held as a dense transform. On the Lanczos path of
   `xas_lanczos` and `rixs_lanczos` the one-core-hole blocks must still
   be Fock blocks.

The second scale-up, of 2026-12-09, added thirty-nine names to the root
of the crate and removed none, 229 before and 268 after:

 * the lattices and their models: `Lattice`, `Bond`, `Hopping`,
   `Exchange`, `hubbard_lattice`, `heisenberg_lattice`, `tj_lattice`,
   `kondo_lattice`, `current` and `bond_kinetic`;
 * the resolvent and the symmetries: `ResolventOpts`, `resolvent`,
   `Translation2d`, `TimeReversal`, `Kramers` and `kramers_partners`;
 * the thermal sums and the spectra: `Ltlm`, `LtlmOpts`, `ltlm`, `Tpq`,
   `TpqOpts`, `TpqState`, `canonical_tpq`, `Terminator`, `Dynamics`,
   `DynamicsOpts`, `DynamicsPart`, `dynamics_zero`, `dynamics_low`,
   `dynamics_thermal`, `dynamics_thermal_part` and `dynamics_merge`;
 * the transport: `SpinComponent`, `TransportOpts`, `Transport`,
   `Drude`, `conductivity`, `spin_scattering` and `density_scattering`.

A block of two translations, `Translation2d::projection`, is written in
a form of its own, with the orders, the momentum and the orbits: the
forms of before are read as before, and this one the versions before do
not read.

The steps after the tenth, of 2026-12-09 to 2026-12-11, added
forty-seven names to the root of the crate and removed none, 268
before and 315 after:

 * the response and the Green's functions on the contour:
   `Nonlinear`, `response_functions`, `Width`, `Branch`,
   `ContourGreen` and `contour_green`;
 * the linear algebra: `ArnoldiOpts`, `Shifted`, `arnoldi_resolvent`,
   `PropagatorOpts`, `Propagated` and `propagate`;
 * the atomic data and the momenta of the models: `AtomicShells`,
   `atom_data`, `atom_keys`, `edge_data`, `edge_data_all`, `elements`,
   `Wybourne`, `crystal_field_wybourne`, `cubic_f`, `clebsch_gordan`
   and `jj_basis`;
 * the propagation in time: `StateEvolution`, `StateOpts`,
   `evolve_state`, `evolve_quench`, `reduced_state`, `Pulse`, `Hhg`
   and `hhg`;
 * the spectra: `XpsOpts`, `xps`, `Phonon`, `franck_condon`,
   `xas_vibronic`, `Rotation`, `rotation`, `euler`, `rotated_light`
   and `rotated_scattering`;
 * the symmetries: `AngularObject`, `Orbital`, `SuN` and `SuNMember`;
 * the impurity solver: `LanczosSolver` and `LanczosReport`.

The count is that of the names in the re-exports in braces, as in the
paragraph above; `Complex` and `Error` are re-exported alone, and with
them the totals are 231 and 317.

The audit of 2026-12-14 renamed fifty names at the root of the crate,
removed one and published one, 316 before and after. A caller of the
versions before it renames:

 * the constants and the solvers: `TABLE` is `SYMMETRY_COMBINATIONS`,
   `LIND_BLAD_DIM` `LINDBLAD_MAX_DIM`, `Lanczos` `Eigenpairs`,
   `LanczosOpts` `EigensolverOpts`, `Shifted` `ArnoldiResolvent`,
   `FullSpectrum` `FullSpectrumSolver`, `GroundState`
   `GroundStateSolver`, `GroundLevel` `GroundSubspace` and `Estimate`
   `SampleEstimate`;
 * the symmetries and the bath: `Permutation` `BathPermutation`,
   `GroupAction` `BathGroupAction`, `symmetrize` `symmetrize_bath`,
   `break_symmetry` `break_bath_symmetry`, `Orbital` `SuNOrbital`,
   `AngularObject` `Su2Unit`, `Irrep` `DihedralIrrep`, `Partition`
   `FockPartition`, `combination` `lookup_symmetry_combination`,
   `Kramers` `KramersPartners` and `Translation2d` `Translation2D`;
 * the spectra and the propagation in time: `Rotation` `FrameRotation`,
   `rotation` `rotation_from_axes`, `euler` `rotation_zyz`, `Analyzer`
   `PolarizationAnalyzer`, `Light` `IncidentLight`, `Phonon`
   `CoreHolePhonon`, `Transient` `TransientState`, `Nonlinear`
   `NonlinearResponse`, `response_functions` `nonlinear_response`,
   `transition_operators` `incoming_operators`, `RealTime`
   `SpectralQuench`, `Evolution` `OperatorEvolution`, `StateEvolution`
   `StateTrajectory` and `Tracked` `TrackSpec`;
 * the Green's functions and the states: `Lehmann`
   `SingleParticleGreen`, `Anomalous` `AnomalousGreen`, `TermList`
   `LehmannTerms`, `moments` `green_moments`, `Truncated`
   `TruncatedThermal`, `PartialThermal` `PartialThermalState`,
   `entanglement_entropy` `von_neumann_entropy`, `reduced_pure`
   `reduced_ensemble` and `reduced_state` `reduced_pure_state`;
 * the atomic data and the models: `elements` `atomic_elements`,
   `cubic_f` `cubic_f_wybourne`, `Shell` `SlaterShell`, `Shells`
   `SlaterShells`, `AtomicShells` `ElementShells`, `hr_to_expr`
   `wannier_hr_to_expr` and `current` `lattice_current`.

Inside the types `Charge::Sz` is `Charge::Sz2`, twice the spin
projection; `Space::original_order` is `Space::storage_order`; the
Matsubara transform is `imfreq` on every type, `TermList::iomega` and
`MultiTime::matsubara` before; `KanamoriParams::n_orbital` is
`n_orbitals` and `Drude::kohn` is `Drude::regular`. The messages of the
errors name the new functions. `reduced_evolution_operator` is removed:
a caller takes `partial_trace`, which it called. `solve_sc_impurity` is
public and at the root of the crate.

The fifth stage of the audit remediation, of 2026-12-14, followed the
review of the names that mean something else than they say, 316 names
before it and 314 after:

 * `Vertex` `ConnectedTwoParticle`, `Width` `LineWidth`,
   `TwoParticleChannel` `TwoParticleModes`, and `otoc`
   `OperatorEvolution::otoc(w, v)`, a method of the evolution;
 * inside the types `SuN::members` is `n_members`; `Z2::project`,
   `Translation::project` and `Translation2D::project` are
   `dense_projection`; `OperatorEvolution::expectation_matrix` is
   `expectation`; `EigensolverOpts::tol` is `tolerance`; and the
   `weiss` of a `DmftStep` is the Weiss field the solver was given
   while `new_weiss` is the one it hands on, `delta` before.

`MatrixRef`, `Matrix::as_view` and `Matrices` are removed: a `DmftStep`
holds its four lists of matrices as `Vec<Matrix>`. `hhg` takes a
`HhgOpts` in place of seven of its arguments. `linear_response(state, a, b)`
evolves its first argument, `<<A; B>>^R`, as `susceptibility` does: a
caller that asks for `<<B; A>>^R` calls `linear_response(state, b, a)`.
`Exchange` takes the convention of `heisenberg_cluster`, the bond
`j[s] (delta[s] S_i^z S_j^z + S_i^x S_j^x + S_i^y S_j^y)` and the field
`field sum_i S_i^z`: a caller of the old `delta` takes `1` for the
isotropic exchange and rescales `j` and `delta` otherwise. `eigh`
returns `HermiticityViolation` for a matrix that is not Hermitian. The
fields of `Shard`, the `blocks` of a `Diagonalized` and the `terms` of
an `Expr` are private, read through `Shard::index`, `Shard::count`,
`Diagonalized::blocks` and `Expr::terms`; no entry checks a shard
again. `lindblad` lives in the module `lindblad`, in `open_system`
until 2026-12-15. The `stochastic` module is cut in two:
`krylov_spectrum` holds `dynamics_zero`, `dynamics_low`, `conductivity`
and the machinery the samplers share, the budgets, the draws, the parts
and the estimates, the module `spectra` for the three entries and the
module `krylov` for the machinery since 2026-12-15;
`stochastic` keeps `ftlm`, `ltlm`, `canonical_tpq`, `dynamics_thermal`
and their shards. The solver tests of the Lanczos spectra live in
`src/iterative/resolvent.rs` and the thermal tests of the partial
diagonalization in `src/diagonalization/weights.rs`. The messages of
the errors name the new functions.

The sixth stage of the audit remediation, of 2026-12-14, 314 names
before it and 316 after:

 * `DynamicsOpts` is three option types, one for an entry:
   `DynamicsZeroOpts` for `dynamics_zero`, with `krylov`, `broadening`,
   `terminator`, `budget` and `lanczos`; `DynamicsLowOpts` for
   `dynamics_low`, the same with `cutoff` and `max_states`; and
   `DynamicsThermalOpts` for `dynamics_thermal`, with `krylov`,
   `broadening`, `samples`, `seed` and `budget`. Their defaults are the
   values `DynamicsOpts` had.
 * `TransportOpts` holds `krylov`, `budget`, `cutoff`, `max_states` and
   `lanczos` itself, in place of its `dynamics`: the five of the nine
   fields `conductivity` read.
 * the setting `tol` of `rusted spin` is `tolerance`, as that of
   `rusted dmft` is; the first line of its reference file names it so.

Inside the modules the engine of the dynamical correlation functions is
cut into files: `dynamics.rs` holds the types, `admission.rs` the
checks of a call and the budget a block is admitted under, `jump.rs`
where an operator maps a block, `continued.rs` the continued fraction,
`sampling.rs` the start vectors of a block and `zero.rs` the entry
`dynamics_zero`, all under `src/krylov_spectrum/`; since 2026-12-15
`zero.rs` is one of `src/spectra/` and the others are under
`src/krylov/`. The trait `Source` of the samplers lives in
`src/stochastic/ftlm/reduce.rs`. The helpers `gap`, `random`,
`agree_within`, `sharded_chain` and `held_of` are defined once in
`src/testing.rs`, `gap` since 2026-12-16 the `max_abs_diff_rel` of
Fir. The private items of the two modules that shared a
name are renamed after their roles, `sample_block`, `KeptStates`,
`lines_bytes`, `FtlmCall` and `check_ftlm` among them, and the two
copies of `samples_of` are one function of `draw.rs`.

The seventh stage of the audit remediation, of 2026-12-15, 316 names
before it and 316 after:

 * `PointGroup` is `DihedralGroup`, the type and the variant
   `SymmetryMethod::DihedralGroup`: the dihedral group `D_n`, a rotation
   and a reflection. `Eigensolver`, the choice between `Lanczos` and
   `Davidson`, is `EigenMethod`; `EigensolverOpts` keeps its name.
 * `DynamicsTerminator::None` is `DynamicsTerminator::Open`: the
   continued fraction ends where the tridiagonalization ended, with no
   terminator appended. `SolverMode::Spectrum` is
   `SolverMode::FullSpectrum`, as its solver is `FullSpectrumSolver`;
   the setting `spectrum` of `rusted dmft` keeps its spelling.
 * `TransportOpts::width` is `TransportOpts::broadening`, the half width
   of the Lorentzian of the lines, as the three `Dynamics` options name
   theirs; its message reads "the broadening must be finite and
   positive".
 * `XasOpts` and `RixsOpts` hold the line shape and the energies alone:
   their `tolerance` and `krylov` are gone. `xas_lanczos` and
   `rixs_lanczos` take a `ResolventOpts` instead, its `krylov`,
   `tolerance` and `budget`.
 * `LineWidth::at` gives the `Broadening` of a line and cannot fail:
   every entry of a spectrum validates the width once, before a line is
   made.
 * `Expr::freeze(t)` is new: the expression with every time-dependent
   coefficient evaluated at `t` and fixed. `midpoint_steps` returns the
   steps frozen at their midpoints and `evolve_state` freezes the step
   `k` at `k dt` before the operator is built, so that a driven problem
   is integrated by the midpoint rule; before, the operators of
   `evolve_state` were built at the time `0`.
 * `nonlinear_response` takes one spectrum,
   `nonlinear_response(thermal, a, b, first, second, third)`: its
   `diagonalized` was the spectrum of `thermal` itself.
 * `Response::absorption` and `Response::emission` are documented by
   `B`, the operator they are computed from, over the pairs of blocks
   `A` links; the code is unchanged, and so is the thermodynamics of a
   truncated state, documented now: `ln_partition_function` and
   `free_energy` keep the `Z_shift` of the whole state.

The defects: the `x` component of `moriya` carries the sign of the cross
product as `y` and `z` do; a product of the wrong length is refused
where a solution is certified, in `arnoldi_resolvent`, in the two
certificates of `lanczos` and in `resolvent`, as it was in the Krylov
steps; `Su2::with_tree` refuses a spin outside the space and a spin
coupled twice; a bath is vacant when the data on the axis of the fit
is, not when the Matsubara diagonal alone is; `Tally::last` is the
largest kept eigenvalue; the superconducting loop checks the Green's
function, the self-energy and the new Weiss field before the residual
is taken; the Nambu fit keeps a finished fit when a later start does
not end. The messages of the new refusals begin with the name of the
entry.

The same rule is written once, the numbers unchanged: the bytes of a
reduction by `ftlm_reduction_bytes` of `src/stochastic/ftlm/reduce.rs`
and `dynamics_reduction_bytes` of
`src/stochastic/thermal.rs`, for the reduction and for the
merge alike; the admission test and the bytes of a compilation of
`table_under`, `build` and `by_rows` by `Bounds::fits` and
`compilation_bytes` of `src/ops/plan.rs`; `TridiagonalData` of
`src/iterative/krylov.rs` holds what `Krylov` and `Tridiagonal` shared;
the positions of the two orbit bases are one function of
`src/blocks/orbit.rs`; the Matsubara points of `src/bath/discretize.rs`
are `fir::math::iomega`.

The files renamed, each under the directory it was in: `t0.rs` is
`src/solver/ground.rs`, `sc.rs` is
`src/solver/superconducting.rs`, `lanczos.rs` of the impurity solvers
is `src/solver/lanczos_solver.rs`, `lanczos.rs` again since
2026-12-15, `bethe_sc.rs` is `src/dmft/superconducting.rs`,
`lanczos.rs` of the spectra was `resolvent_spectra.rs` under
`src/spectroscopy/`, split since in two, and under `src/bath/` the
prefix `bath_` is gone: `fit.rs`, `discretize.rs`,
`nambu/star.rs`, `nambu/fit.rs`, `nambu/residues.rs` and `symmetry.rs`,
whose messages begin with `star_symmetry:`.
`src/iterative/lanczos.rs` keeps its name, the eigensolver itself.
Split in the same stage: `entanglement.rs` and `statmech.rs`, single files
at the root of the crate before, are
`src/entanglement/entropy.rs` and `eth.rs` under
`src/statmech/`, since split in two, each under a facade of its name;
`ScImpurityOutput` lives in `src/solver/types.rs` and the Nambu
assembly in `src/solver/nambu.rs`; the kernel of the real-time
evolution is `src/realtime/kernel.rs` and its history
`src/realtime/history.rs`; the registry of the symmetries is
`src/symmetry/registry.rs` and the invariance check
`src/symmetry/invariance.rs`; `src/greens/moments.rs` holds the
operator moments; the reduction of FTLM is
`src/stochastic/ftlm/reduce.rs` and its block sampling
`src/stochastic/ftlm/block.rs`; the thermal sampling is
`src/stochastic/sampling.rs`.

The helpers of the tests that two or more modules had written the same
are defined once in `src/testing.rs`, 79 of them; the 17 that took a
name of their own are renamed after their roles, `block_spectrum`,
`chain_in_field`, `close_loosely`, `flux_ring`, `hamiltonian_block`,
`hubbard_site`, `lehmann_sum`, `matrices_agree`, `nambu_block`,
`number_operator`, `open_chain`, `product_by`, `product_with`,
`spin_up_fermions`, `stepped_grid`, `total_number`, `values_close`. No
test was added, removed or renamed. `stepped_grid` is one of
`fir::math` since 2026-12-16.

The architecture review of 2026-12-15 changed the shape of the crate for
a caller. Every module is public and nothing is re-exported at the root:
a caller takes `rusted::module::Name`, `rusted::error::Error` for
`Error`. The facades export the same 316 names, one public type is
renamed, `ScDmftResult` `ScDmftHistory`, and the modules are thirty:
the plan of a Krylov call that the Krylov spectra and the samplers share
is the module `krylov`, and `krylov_spectrum` and `open_system` are
`spectra` and `lindblad`. No test was added or removed.

Inside the crate the atomic data table is `src/atomic/table.txt`, read
by `include_str!`; under `src/atomic/` `atom_data.rs`, `atom_table.rs`,
crystal_field.rs` and `element_shells.rs` are `data.rs`, `table.rs`,
field.rs` and `configuration.rs`; under `src/solver/` `spectrum.rs` and
`lanczos_solver.rs` are `solve.rs` and `lanczos.rs`; under
`src/correlation/` `spin_obs.rs` is `static_spin.rs`;
`kanamori_offdiag_terms` is in `src/models/kanamori.rs`.

The eighth round, of 2026-12-15, split ten files along the seams between
their types. No public name, signature or number changed: the facades export
the same 316 names, and no test was added, removed or renamed.

Under `src/statmech/`, `eth.rs` is `levels.rs` and
`ensemble.rs`; `MatrixBath` of `src/bath/star.rs` is in
`src/bath/matrix.rs`, `LocalHamiltonian` of `src/models/impurity.rs` in
`src/models/local.rs`; the Runge-Kutta stepper of
`src/lindblad/master.rs` and `LindbladOpts` are in
`src/lindblad/integrator.rs`, the stepper taking the derivative as a
closure; the construction of the term list of `src/greens/terms.rs` is
in `src/greens/build.rs`, the admission ladder of
`src/iterative/eigensolver.rs` in `src/iterative/admission.rs`;
`resolvent_spectra.rs` under `src/spectroscopy/` is
`absorption.rs` and `scattering.rs`; the coupling engine
of `src/symmetry/su2.rs` is in `src/symmetry/coupling.rs`.

The three samplers have the same four files: the entries on top of a
reduction leaf and a block sampling leaf over a file of types,
`ftlm/types.rs`, `tpq/types.rs` and `ltlm/types.rs` under `src/stochastic/`,
with `tpq/block.rs`, `tpq/reduce.rs`, `ltlm/block.rs` and `ltlm/reduce.rs`.
No two files of a module import each other.

The ninth round, of 2026-12-15, split four more files the same way.
`Wybourne`, `crystal_field_wybourne` and `cubic_f_wybourne` of the crystal
field are in `src/atomic/wybourne.rs`, `src/atomic/field.rs` keeping the
parameterized field of a `d` shell; `Exchange`, `heisenberg_lattice` and the
Dzyaloshinskii-Moriya term are in `src/models/exchange.rs`,
`src/models/spin.rs` keeping `Heisenberg` and `heisenberg_model`; `Path`,
`path` and `sample_peak` are in `src/krylov/path.rs`, `src/krylov/block.rs`
keeping the limits of a call and what it holds; `ArnoldiResolvent`,
`ArnoldiOpts` and `arnoldi_resolvent` are in
`src/iterative/shifted.rs`, `src/iterative/arnoldi.rs` keeping the
Arnoldi factorization and the shifted solves on its basis. The facades
export the same names, no test was added, removed or renamed, and no two
files of a module import each other.

The files took one word each, of 2026-12-16: the thirty-three that held
two or three words keep their directories, `pair.rs`, `tripoint.rs` and
`multipoint.rs` under `src/correlation/`, `weights.rs` under
`src/diagonalization/`, `integrator.rs` under `src/lindblad/`,
`shifted.rs` under `src/iterative/` and `static_spin.rs` under
`src/correlation/`, `spin.rs`, among them; the samplers are directories
of `src/stochastic/`, `ftlm`, `ltlm` and `tpq`, each of `mod.rs`,
`entry.rs`, `block.rs`, `reduce.rs` and `types.rs`, with `shard.rs` and
`tail.rs` in `ftlm` too; the Nambu star bath is `src/bath/nambu/` of
`star.rs`, `fit.rs` and `residues.rs`. No public path changed and no
test was added or removed. The import section of the production code
writes every path in full, `crate::module::…`, and none of it
`super::`.

The tenth round, of 2026-12-16, unified the test helpers: the ten that
the files of one module held in identical copies are defined once in
`src/testing.rs`, `even_grid` beside `grid`, and the three copies of
`spectrum` gave way to the one already there. `with_spin`, the orbital
matrix `h` over the spin orbitals `2 a + s`, is the public
`dense::with_spin`, used by the presets of `rusted-xas` and by the test
`tests/executables.rs` as well. No test was removed or renamed; one was
added for `with_spin`. `even_grid` and `grid` are the `linspace` and
`grid` of Fir since 2026-12-16.

The helpers of `src/testing.rs` itself were read once more the same
day: of each pair that computed the same thing twice one stayed, and
its calls took its name. `hubbard_ring` stays for `ring`, `residue`
for `outer`, `random` for `vector`, `deviation` for `distance`,
`trapezoid` for `integrate`, `matrices_agree` (which also compares
the shapes) for `agree_matrices`, and `lorentzian(x, eta)` for
`lorentz(eta, x)`. `open_chain` and `chain_in_field` give way to
`chain` with `false` for a ring; `symmetries_of` is a call of
`ring_symmetries` on all the sites of the model. The matrix product
is written once: `product_by` lends the matrix to the closure and
`product_with` gives it, for the three closures of the Lanczos tests
that outlive it. `trapezoid` and `lorentzian` are those of Fir since
2026-12-16, the Lorentzian with its centre `0.0` given.

The eleventh round, of 2026-12-16, took out what the crate had written
twice with Fir. The crate kept its generators in `src/rng.rs`; they are
`Xorshift64`, `Lcg` and `mix_seed` of `fir::rng` since, the file is
deleted and the module `rusted::rng`, empty since the modules were made
public, is gone: the library has 29 public modules. `vector::inner`,
`norm`, `normalize` and `random_unit` and the `random_unit` of the FTLM
blocks call `fir::linalg`; the disjoint sets of the autopartition, in
`src/symmetry/autopartition.rs`, and the least common multiple of the
translations are those of `fir::combinatorics`, `DisjointSets::of` the
function `sets_of`; the Lorentzian and the Gaussian of `lineshape::line`
those of `fir::math`. In the tests `dense_weights`, `stepped_grid`,
`trapezoid`, `grid`, `even_grid`, `binomial`, `gap` and `lorentzian` of
`src/testing.rs` gave way to the functions of Fir at their calls, the
closeness of its helpers is `is_close` of `fir::testing`, the peak
resident set `peak_rss_kib` of `fir::sys` and the temporary file of the
Wannier90 test `TempFile`. No public name changed and no test was added
or renamed; the two of the deleted `rng.rs` are gone, covered by the
nineteen of `fir::rng`.

The removal of 2026-12-22 took out what neither the baseline nor the
spectra need: the superconducting impurity solver, its Nambu bath and the
superconducting DMFT loop (`solve_sc_impurity`, `ScBath`, `ScImpurityInput`,
`ScImpurityOutput`, `bethe_sc_dmft`, `ScDmftOpts`, `ScDmftHistory`,
`ScDmftStep`, `anomalous_single`, `AnomalousGreen`, `AnomalousOpts`), the
module `statmech` (`level_statistics`, `LevelStatistics`,
`diagonal_ensemble`, `DiagonalEnsemble`, `kullback_leibler`), the Wannier90
reader (`WannierHr`, `wannier_hr_to_expr`), the bath symmetrization
(`symmetrize_bath`, `break_bath_symmetry`, `BathGroupAction`,
`BathPermutation`) and the fitted bath (`BathMethod::Fitted`, `BathFit`,
`BathFitOpts`, `FitStatus`, `fit_star`, `refine_star`). The library has 26
public modules. The same day added, for the numerical baseline:
`ImpurityOutput::lehmann` and `ImpurityOutput::thermal`, `impurity_problem`
and `ImpurityProblem` in place of the private `build`,
`OperatorEvolution::correlator`, `models::holstein_cluster`, the model
`impurity` of `rusted impurity` and the empty list of its command line;
`tests/baseline_nqist.rs` and `tests/baseline_feynman.rs` reproduce the
references of the exact diagonalizations of nQIST and of Feynman,
`tests/fixtures/nqist_ed_crosscheck.toml` and
`tests/fixtures/feynman_ed_reference.toml`.

The same day wired the three symmetry tools that stood alone into
`build_blocks`: `SymmetryMethod::Translation2D`, `SuN` and
`TimeReversal`, with `Symmetries::translation_x`, `translation_y`,
`orbitals` and `reversal_spins`. `build_blocks` resolves the total spin
and the involution one after the other inside the blocks of a cut, and
the total spin inside the blocks of the automatic partition;
`SYMMETRY_COMBINATIONS` holds the product of the choices, 154 entries
against 41, `CombinationStatus` and the `status` of
`SupportedCombination` are gone with the experimental entry, which
behaved as the automatic partition alone. `spatial_blocks` is
`cut_blocks`. The same day gave `dynamics_thermal` and
`dynamics_thermal_part` the cross correlation: `b: Option<&Expr>` after
`a`, the overlap of the two Krylov spaces taken through `b`, what a
start vector adds keeping imaginary rows beside the real ones. The same
day put the line shapes of `lineshape` on the Krylov paths:
`DynamicsZeroOpts`, `DynamicsLowOpts` and `DynamicsThermalOpts` carry
`broadening: Broadening` instead of a half width, the spectral measure,
the lines of a cross spectrum and the start vectors of the thermal form
taking every line shape, the square-root terminator staying Lorentzian;
`xas_lanczos` takes a Gaussian, a Voigt profile and a table of half
widths, the first two through the spectral measure of the certified
basis (`measure` of `src/iterative/resolvent.rs`), and `Path` no longer
holds the half width of the core hole. The same day closed the two
malformed entries of `src/atomic/table.txt`, `O45` of `Pu` and of `U`
with two energies and one width in the files of EDRIXS: the width of
their lines is written twice, `edge_data_all` serves them, and a unit
test checks every merged edge against its two lines.

The same day let `OperatorEvolution::piecewise` take projected blocks
and the sectors kept alone: the `blocks` are Fock sectors or the
projected blocks of `build_blocks`, the parents of which are disjoint,
the evolution runs on the union of the parents and the thermal state is
the one of the blocks given; `OperatorEvolution::block` and
`OperatorEvolution::n_blocks` name the blocks. The constructors of
caller-defined matrices take the whole space as before. The same day
gave the driven evolution a fourth-order rule, `fourth_order_steps`,
`drive_fourth_order` and `drive_refined` of `src/realtime/drive.rs`, on
the stride of `OperatorEvolution::strided` (`pub(super)`, storing the
operators every `stride` steps); `drive` and `midpoint_steps` are
unchanged.

The same day raised the default budget of the entries that hold state
vectors from `DENSE_BUDGET` to the new `VECTOR_BUDGET` of
`src/budget.rs`, 10 GiB: `EigensolverOpts`, `FtlmOpts`, `LtlmOpts`,
`TpqOpts`, `DynamicsZeroOpts`, `DynamicsLowOpts`, `DynamicsThermalOpts`,
`ResolventOpts`, `ArnoldiOpts`, `PropagatorOpts`, the options of the
Lanczos impurity solver and `TransportOpts`. The dense allocations keep
`DENSE_BUDGET`; `tests/scale.rs` pins it for its searches and its
sampled estimates.

The same day gave `lehmann_low`, `LehmannLowOpts` and `LowGreen`
(`src/greens/krylov.rs`): the single-particle Lehmann representation
over the low states of `diagonalize_thermal`, the intermediate states
above them reached through the Krylov spaces of the images of the kept
states, the Krylov states masked as `ThermalState::truncate` masks.

The same day gave the Floquet Green's function `floquet_green`,
`FloquetGreen`, `FloquetGreenOpts` and `FloquetState`
(`src/realtime/floquet_green.rs`, re-exported by `realtime`): the
micromotion resolved in photons, the period-averaged spectral function,
its sidebands, the retarded function, the density matrix and the
occupations at the step times, over a stationary state over the Floquet
states, `Prepared`, `Gibbs` or `Weights`; `Propagator::on` of
`src/realtime/kernel.rs` became `pub(super)` for the sweep of the
period.

The same day gave the two-time correlators from state vectors,
`evolve_two_time` with `TwoTimeStart`, `TwoTimePair`, `TwoTimeOpts`,
`TwoTimeEvolution` and `TwoTimeEstimate`, and `evolve_greens` with
`GreenEvolution` (`src/realtime/two_time.rs`, re-exported by
`realtime`): the correlators of general pairs of operators at the
recorded times from a thermal pure quantum, a low-state or a given
initial state, one column of the grid at a time without a stored
operator, and the Green's functions of modes read from them;
`Jump::apply_with` was added to `src/krylov/jump.rs`, `Jump::apply`
delegating to it.

The same day opened the spectra of a transient state to the states an
evolution records: `StateOpts` gained `keep_state` and `StateTrajectory`
the field `states`, the state vector on every recorded step of
`evolve_state` and `evolve_quench` in the basis of the block, empty by
default; `TransientState::from_states` builds the density matrices on
the blocks of a `Diagonalized` from state vectors with weights; and
`xps_transient` of `src/spectroscopy/xps.rs` takes the core-level
photoemission out of a `TransientState`, re-exported by `spectroscopy`.

The same day let `Sector::from_occupations` take the factors that are
no fermions as free: the groups cover the fermionic modes once, every
boson and spin lies in no group and all of its levels belong to the
sector, without a table of positions; `spectroscopy_sectors` gives the
sectors of a space with phonons this way, and `xas`, `rixs`,
`xas_lanczos`, `rixs_lanczos`, `xas_transient` and `rixs_transient`
were tried on them. A mode of the space in no group is refused naming
a fermion, a boson in a group as a mode that is no fermion.

The same day let a `Transition` take a part of a shell as its valence
shell: the struct gained the field `valence_shell` of the new enum
`ValenceShell`, `Complete` or `Part { l, harmonics }`, the index of the
real harmonic of every valence orbital in the order of `EDRIXS`; every
struct literal of `Transition` names it; the operator of a part is the
one of the shell with the rows of the other orbitals left out, for
every multipole; `shells` of `src/spectroscopy/transition.rs` returns
the harmonics, and the error of a shell that is not `4 l + 2` spin
orbitals is unchanged for a shell declared complete.

The same day let a circular polarization of the outgoing photon be
counted: `PolarizationAnalyzer::Circular { handedness }` and
`ScatteringGeometry::circular(incoming, angle, handedness)`; `outgoing`
of `src/spectroscopy/transition.rs` returns its polarization channels as
complex vectors, `(sigma + i h pi) / sqrt(2)` for the circular analysis,
the rule of `IncidentLight::Circular` with the outgoing direction as the
axis; `rixs`, `rixs_transient` and `rixs_lanczos` take the emission
operators as before. `rusted xas` keeps its `rixs_pi` and `rixs_sigma`
columns.

On 2026-12-23 a block without a state came to be refused by every
entry point that computes with blocks, before anything is computed:
`Error::InvalidInput` with the message `<entry>: the block <b> holds no
state`, `b` the position of the block in the list given. An empty
sector stays a legitimate object, `Sector::new` giving it for a charge
no state carries and the projection onto an irreducible representation
the sector does not hold being empty; `BlockBasis::is_empty` tells.
The refusal replaced three behaviours: empty results from
`diagonalize`, `diagonalize_lowest`, `check_block_invariance`,
`reduced_pure_state` and `reduced_ensemble`; blocks skipped silently,
`OperatorEvolution`, `drive`, `floquet` and `floquet_green` leaving
them out of the numbering of their blocks, FTLM, LTLM, TPQ,
`dynamics_thermal`, `dynamics_low`, `conductivity`, `lehmann_low`,
`xas_lanczos` and `rixs_lanczos` keeping one entry per block; and the
error of a term mapping outside the target sector from
`op_in_eigenbasis`. `Expr::transitions`, `Expr::assemble_projected`,
`Action::on_block`, `Sector::leaking` and `Expr::from_dense_matrix`
refuse an empty sector or block the same way, and `SuN::new`,
`Su2::new`, `Su2::with_tree` and `connected_components` refuse an
empty sector by its position. `build_blocks` no longer returns the
empty eigenspace of an involution, as the other paths leave out the
empty projections. The special cases that handled empty blocks inside
the crate were removed with them. `tests/empty_blocks.rs` holds the
refusal of the stochastic and spectral entries. `Matrix` keeps a shape
with a zero, the dense form of an empty projection.

On the same day the empty projection, the projection of a symmetry
onto an irreducible representation its sector does not hold, came to be
held without data (`Kind::Empty` inside the crate) instead of as a
matrix without a column or as a structured basis without an orbit:
`Z2::projection`, `Translation::projection` and `Translation2D::projection`
still give it for such an eigenspace or momentum, `is_empty` telling.
`Z2::dense_projection`, `Translation::dense_projection` and
`Translation2D::dense_projection` are refused with `Error::InvalidInput`
for it, naming the eigenspace or the momentum; `Projection::transform`
panics for it; `Projection::materialize` and `Projection::into_dense`
return `Error::InvalidInput`; `Projection::new` refuses a transform
without a column and a sector without a state; `Projection::identity`
gives the empty projection of a sector without a state.
`DihedralGroup::project` gives the same blocks as before. No matrix is
built for an empty projection any more, and a structured basis is never
empty.

On the same day `Matrix` came to refuse a shape with a zero, the last
production sources of such shapes being gone with the empty projection:
`Matrix::zeros`, `Matrix::zeros_shape`, `Matrix::identity`,
`Matrix::from_vec` and `Matrix::from_real` panic with a message naming
the constructor and the shape (`Matrix::zeros_shape: a matrix has at
least one row and one column, not 0x3`), as the constructors of Fir's
`DenseMat` do. `Csr::to_dense` returns `Error::InvalidInput` for a matrix
without a row or a column. `MatrixBath::couplings` returns
`Error::InvalidInput` naming the level for a weight without a positive
eigenvalue, which connected no fermion through a matrix without a
column; `MatrixBath::problem` no longer has its check of a weight
without a row. `Projection::new` keeps its one check, a transform
without one row per state of its sector, the checks of a transform
without a column and of a sector without a state being covered by it.
The branch of `diagonal_of_left_factor` for an order of zero is gone.

On 2026-12-24 the modules of `src/` were regrouped in layers, a module
using the modules before it in its own layer and those of the layers
below: the base (`error`, `parallel`, `budget`, `grid`, `vector`,
`matsubara`, `dense`, `sparse`), the domain (`basis`, `atomic`, `bath`,
`lineshape`, `blocks`, `ops`, `models`, `symmetry`), the algorithms
(`krylov`, `diagonalization`, `sampling`, `realtime`), the properties
(`thermal`, `entanglement`, `greens`, `correlation`, `transport`,
`xray`) and the self-consistent loop (`impurity`, `dmft`). No public item
was renamed, and no test was added, removed or renamed; the tests move
with their modules and their files, so their paths in the test binary
changed with the module paths. The directories and the files:

 * `src/iterative/` is `src/krylov/`; its `krylov.rs` is `tridiagonal.rs`
   and `shifted.rs` is folded into `arnoldi.rs`.
 * `src/krylov/` is `src/sampling/`; its `admission.rs` is `checks.rs`,
   `sampling.rs` is `engine.rs`, and `dynamics.rs` is `call.rs`,
   `engine.rs` and `correlation/dynamics.rs`.
 * `src/spectra/` is gone: `zero.rs` is `correlation/dynamics_zero.rs`,
   `low.rs` is `correlation/dynamics_low.rs` and `transport.rs` is
   `src/transport.rs`.
 * `src/stochastic/` is gone: `draw.rs`, `ftlm/`, `ltlm/` and `tpq/`
   are under `src/thermal/`, `thermal.rs` is
   `correlation/dynamics_thermal.rs` and `sampling.rs` is
   `correlation/dynamics_sampling.rs`.
 * `diagonalization/thermal.rs` is `thermal/state.rs`.
 * Under `src/realtime/` only the algorithms stay: `state.rs`,
   `quench.rs`, `otoc.rs` and `hhg.rs` are under `src/correlation/`,
   and `two_time.rs`, `wigner.rs` and `floquet_green.rs` under
   `src/greens/`.
 * `src/spectroscopy/` is `src/xray/`; `absorption.rs` is
   `xas_lanczos.rs` and `scattering.rs` is `rixs_lanczos.rs`.
 * `src/solver/` is `src/impurity/`.
 * `diagonalization/weights.rs` is `partial_thermal.rs`,
   `symmetry/kramers.rs` is `diagonalization/kramers.rs`,
   `greens/retarded.rs` is `spectral.rs` and `greens/krylov.rs` is
   `low.rs`.
 * `coulomb_expr` left `atomic/coulomb.rs` for `src/ops/coulomb.rs`,
   `iomega` left `greens/frequency.rs` for `src/matsubara.rs`, and the
   parallel loops left `src/vector.rs` for `src/parallel.rs`.

The public paths changed with them, a braced list on the right standing
for the names of the braced list on the left:

 * `iterative::*` is `krylov::*`, `spectroscopy::*` is `xray::*` and
   `solver::*` is `impurity::*`.
 * `krylov::{DynamicsTerminator, DynamicsZeroOpts, DynamicsLowOpts,
   SampleEstimate, StartKind}` is `sampling::{...}`, and `krylov::Dynamics`
   is `correlation::Dynamics`.
 * `spectra::{dynamics_zero, dynamics_low}` is
   `correlation::{dynamics_zero, dynamics_low}`, and
   `spectra::{conductivity, Transport, TransportOpts, Drude}` is
   `transport::{...}`.
 * `stochastic::{dynamics_thermal, dynamics_thermal_part,
   dynamics_merge, DynamicsThermalOpts, DynamicsPart}` is
   `correlation::{...}`, and `stochastic::{Ftlm, FtlmOpts, FtlmPart,
   ftlm, ftlm_merge, ftlm_part, ftlm_tail, Ltlm, LtlmOpts, ltlm, Tpq,
   TpqOpts, TpqState, canonical_tpq}` is `thermal::{...}`.
 * `diagonalization::{ThermalState, TruncatedThermal}` is
   `thermal::{...}`, `symmetry::{KramersPartners, kramers_partners}` is
   `diagonalization::{...}`, and `atomic::coulomb_expr` is
   `ops::coulomb_expr`; `greens::iomega` stays, with `matsubara::iomega`
   beside it.
 * `realtime::{StateOpts, StateTrajectory, evolve_state, evolve_quench,
   SpectralQuench, Hhg, HhgOpts, Pulse, hhg}` is `correlation::{...}`,
   and `realtime::{TwoTimeStart, TwoTimePair, TwoTimeOpts,
   TwoTimeEstimate, TwoTimeEvolution, GreenEvolution, evolve_two_time,
   evolve_greens, FloquetState, FloquetGreenOpts, FloquetGreen,
   floquet_green, Wigner, WignerWindow}` is `greens::{...}`.
   `realtime::{EvolutionOpts, OperatorEvolution, TrackSpec, Floquet,
   drive, drive_fourth_order, drive_refined, fourth_order_steps,
   halving_error, midpoint_steps, floquet, floquet_error}` and
   `OperatorEvolution::otoc` keep their paths.

On 2026-12-24 thirteen files were split along the seams of their
content and `src/testing.rs` became a directory. No public item was
renamed: every name keeps its path through the facade of its module. No
test was added, removed or renamed; seven tests changed module with the
code they test, two from `thermal::draw` to `thermal::stratified` and
five from `xray::light` to `xray::rotation`.

 * `models/tj.rs` holds `tj_lattice` and `superexchange`, out of
   `models/hubbard.rs`; `cli/light.rs` the light presets, out of
   `cli/presets.rs`; `entanglement/reduced.rs` the reduced density
   matrices, out of `entanglement/entropy.rs`.
 * `xray/operators.rs` holds the four functions that turn light into
   operators, out of `xray/transition.rs`; `xray/rotation.rs` the
   rotation of the reference frame, out of `xray/light.rs`;
   `xray/xas_transient.rs` and `xray/rixs_transient.rs` the two transient
   spectra, `xray/transient.rs` keeping `TransientState`.
 * `symmetry/request.rs` holds `SymmetryMethod` and `Symmetries`, out of
   `symmetry/registry.rs`; `symmetry/highest.rs` the engine of the
   orbital SU(N) with `SuNOrbital` and `SuNMember`, `SuN` staying in
   `symmetry/sun.rs`.
 * `thermal/stratified.rs` holds the stratified Jackknife with `Draw`,
   out of `thermal/draw.rs`; `greens/two_time_green.rs` `GreenEvolution`
   and `evolve_greens`, out of `greens/two_time.rs`; `greens/single.rs`
   the construction of `SingleParticleGreen`, out of `greens/lehmann.rs`.
 * `realtime/steps.rs` holds the step Hamiltonian, its propagator and
   the carrier of the fast path, out of `realtime/kernel.rs`;
   `thermal/ftlm/merge.rs` the merge of the shards, out of
   `thermal/ftlm/shard.rs`.
 * `src/testing/` holds `space.rs`, `fixtures.rs`, `close.rs`,
   `operators.rs`, `models.rs`, `states.rs`, `reference.rs` and
   `replay.rs` behind the facade `mod.rs`, which exports the 109 names
   the tests use; a file of it uses the files below it by their paths,
   `space.rs` at the bottom.

What the splits opened to `pub(super)`, none of it public: `Block` of
`symmetry/highest.rs` with its five fields and its `build`, and the
functions `modes_of`, `generator`, `weight` and `weyl` of that file;
`FtlmPart` with its five fields, `FtlmManifest`, `FtlmSample`,
`Gathered` and `gather`, between `thermal/ftlm/shard.rs` and
`thermal/ftlm/merge.rs`; `Layout::embed` for `realtime/steps.rs`;
`shells`, `complex` and `absorption` for `xray/operators.rs`; `times`
of `testing/space.rs`.

Six seams were left as they were, the part to be moved reading private
fields of a type that stays: `impurity/lanczos.rs`, where `correlators`
reads the six fields of `LanczosSolver`; `krylov/tridiagonal.rs`, where
the three routines build `Krylov`, `Tridiagonal` and `TridiagonalData`;
`correlation/dynamics_thermal.rs`, where `dynamics_thermal` builds the
`DynamicsPart` that `dynamics_merge` reads; `atomic/data.rs`, where the
five queries read `Record`, `Element` and `Table`;
`realtime/evolution.rs` and `diagonalization/diagonalize.rs`, whose
seams lie inside the implementation of one type.

On 2026-12-24 forty-two files were split out along the seams a survey had cut
in a copy of the tree, letting the compiler list what crossed each one;
`src/transport.rs` and `src/models/lattice.rs` became the directories
`transport/` and `models/lattice/`. No public item was renamed: every name
keeps its path through the facade of its module. No test was added, removed or
renamed; eight tests changed module with the code they test,
`what_cannot_be_taken_is_refused` from `correlation::dynamics_thermal` to
`correlation::dynamics_merge`, the five tests of `lehmann_low` from
`greens::low` to `greens::lehmann_low`,
`sturm_count_agrees_with_the_dense_eigenvalues` from `krylov::lanczos` to
`krylov::sturm` and `a_krylov_basis_beyond_the_budget_is_refused` from
`xray::xas_lanczos` to `xray::path`.

 * `models/current.rs` holds `lattice_current`, `bond_kinetic` and
   `current_at`, out of `models/hopping.rs`; `models/types.rs` `BathCoupling`,
   `PhononCoupling` and `PhononSpec`, out of `models/impurity.rs`;
   `models/lattice/build.rs` the constructors of `Lattice` and the geometry of
   the cells, `models/lattice/mod.rs` keeping `Lattice`, `Bond` and the
   accessors.
 * `symmetry/models.rs` holds `spin_inversion` and `particle_hole`, out of
   `symmetry/z2.rs`; `symmetry/resolve.rs` the resolution of the cut blocks by
   the spin, by an involution and the check of the time reversal, out of
   `symmetry/combinations.rs`; `symmetry/types.rs` `Su2Unit`, `Su2Member` and
   `PartitionOpts`, out of `symmetry/su2.rs` and `symmetry/autopartition.rs`.
 * `impurity/conserved.rs` holds `conserved_blocks` and `seed`, out of
   `impurity/problem.rs`; `impurity/correlators.rs` `correlators` with its
   `target`, out of `impurity/lanczos.rs`.
 * `thermal/ftlm/starts.rs` holds the start vectors and
   `thermal/ftlm/contribute.rs` the contribution of one start vector with
   `Whole`, both out of `thermal/ftlm/block.rs`.
 * `realtime/magnus.rs` holds the fourth-order Magnus drive, out of
   `realtime/drive.rs`; `realtime/lift.rs` `Lift` and `read`, out of
   `realtime/kernel.rs`; `realtime/floquet_spectrum.rs` `spectrum` and
   `floquet_error`, out of `realtime/floquet.rs`; `realtime/request.rs`
   `EvolutionOpts` and `TrackSpec`, `realtime/material.rs` what an evolution
   reads its input into and `realtime/functions.rs` the evaluation of an
   `OperatorEvolution`, all three out of `realtime/evolution.rs`, which keeps
   the type, its constructors and its accessors.
 * `correlation/pulse.rs` holds `Pulse`, out of `correlation/hhg.rs`;
   `correlation/dynamics_merge.rs` the merge of the shards with `DynamicsPart`
   and `dynamics_merge`, out of `correlation/dynamics_thermal.rs`;
   `correlation/types.rs` `DynamicsThermalOpts`, `TwoParticleOpts`,
   `ThreePointOpts`, `VertexOpts`, `MultiTimeOpts`, `NonlinearResponse`,
   `StateOpts` and `StateTrajectory`, out of seven files.
 * `xray/path.rs` holds `Path` of the Lanczos spectra, out of
   `xray/xas_lanczos.rs`; `xray/angular.rs` the multipole operators, out of
   `xray/transition.rs`; `xray/types.rs` `RixsOpts`, out of `xray/rixs.rs`.
 * `krylov/shifted.rs` holds `arnoldi_resolvent` with its types, out of
   `krylov/arnoldi.rs`; `krylov/sturm.rs` the Sturm count, out of
   `krylov/lanczos.rs`; `krylov/space.rs` `Krylov`, out of
   `krylov/tridiagonal.rs`; `krylov/types.rs` `ResolventOpts`, out of
   `krylov/resolvent.rs`.
 * `greens/lehmann_low.rs` holds `lehmann_low`, out of `greens/low.rs`;
   `greens/starts.rs` the start states of `evolve_two_time` and
   `greens/request.rs` its request, out of `greens/two_time.rs`;
   `greens/floquet_state.rs` `FloquetState` and `FloquetGreenOpts`, out of
   `greens/floquet_green.rs`; `greens/types.rs` `LehmannLowOpts`,
   `ContourBranch`, `Pair` and `LehmannOpts`, out of `greens/low.rs`,
   `greens/contour.rs` and `greens/lehmann.rs`.
 * `diagonalization/partial_state.rs` holds `PartialThermalState`, out of
   `diagonalization/partial_thermal.rs`; `diagonalization/partial_spectrum.rs`
   `PartialSpectrum`, out of `diagonalization/partial.rs`;
   `diagonalization/operators.rs` the operator blocks between the eigenbases of
   a `Diagonalized` and `diagonalization/types.rs` `DiagOpts`, out of
   `diagonalization/diagonalize.rs`.
 * `ops/builders.rs` holds the construction of an `Action` and `ops/table.rs`
   `TransitionTable` with its `Entry` and `merge`, out of `ops/action.rs` and
   `ops/transitions.rs`; `bath/chain.rs` the chain of a discretized bath, out
   of `bath/star.rs`.
 * `sampling/types.rs` holds `Limits` and `Held`, out of `sampling/block.rs`;
   `atomic/types.rs` the Slater integrals, out of `atomic/coulomb.rs`;
   `transport/types.rs` `TransportOpts`, `Drude` and `Transport`;
   `dmft/types.rs` `DmftStep`, `DmftHistory` and `DmftOpts`, out of
   `dmft/bethe.rs`.

What the splits opened to `pub(super)`, none of it public: `build` and
`compressed` for `ops/action.rs`; `merge` for `ops/transitions.rs`; `BREAKDOWN`
for `bath/chain.rs`; `sturm_agrees` for `krylov/lanczos.rs`; `nothing` for
`realtime/lift.rs`; `CARTESIAN` for `xray/angular.rs`; `basis_of` and `carried`
for `symmetry/resolve.rs`, and `check_reversal`, `multiplets`,
`resolved_by_spin` and `resolved_by_involution` for `symmetry/combinations.rs`;
`NAME` for `greens/starts.rs`, and `Taken` with its five fields and `taken` for
`greens/two_time.rs`; `contribute` and `Whole::allowances` for
`thermal/ftlm/block.rs`; `folded` for `realtime/floquet_spectrum.rs` and
`spectrum` for `realtime/floquet.rs`; `complete_level` for
`diagonalization/partial_spectrum.rs`; `weiss` for `dmft/types.rs`;
`DYNAMICS_WORDS` for `correlation/dynamics_merge.rs`, and `DynamicsPart` with
`shard`, `betas`, `omega` and `blocks`, `ThermalManifest`, `manifest_of` and
`reduce_dynamics` for `correlation/dynamics_thermal.rs`; `TridiagonalData` with
`alphas`, `betas` and `norm` and its `eigen` and `spectral_measure` for
`krylov/space.rs`, and `Krylov` with `basis`, `tridiag` and `invariant` for
`krylov/tridiagonal.rs`; the eight fields `history`, `nsteps`, `pairs`,
`weights`, `beta`, `shifted`, `z_shift` and `modes` of `OperatorEvolution` for
`realtime/functions.rs`, and `Bridged` with its three fields, `Material` with
its three fields, `check_time` and the three readers `operators`, `dense` and
`projected` of `realtime/material.rs` for `realtime/evolution.rs`;
`Diagonalized` with its `blocks` and its `held` and `sector`, `through`,
`projected`, `left_factor` and `diagonal_of_left_factor` for
`diagonalization/operators.rs`; and in `models/lattice/build.rs` the accessors
of `mod.rs` reach `TOLERANCE`, `cell_vectors`, `cell_volume`, `offsets`,
`products`, `translation`, `norm`, `compare`, `reversed` and `representative`.
Five of them serve a test that stayed behind: `NODES` and `WEIGHTS` of
`realtime/magnus.rs`, `random_unit` of `thermal/ftlm/starts.rs`,
`expectation_with_table` of `diagonalization/partial_spectrum.rs`, `union` of
`diagonalization/operators.rs` and `height` of `models/lattice/build.rs`.

The entry above, on the thirteenth split, says that `correlators` of
`impurity/lanczos.rs` reads six private fields of `LanczosSolver`: that was
wrong, the fields are `pub`, and `correlators` left without opening anything.
The seams it named in `krylov/tridiagonal.rs`,
`correlation/dynamics_thermal.rs`, `realtime/evolution.rs` and
`diagonalization/diagonalize.rs` are split here, with what each opened. Left as
they were: `atomic/data.rs`, `krylov/davidson.rs`, the `Pass` of
`krylov/lanczos.rs` and `entanglement/reduced.rs`, whose halves read each
other's private members.

On 2026-12-25 the two files the low-temperature methods shared were
regrouped under the names of the steps they serve: `thermal/draw.rs` held
no draw, the draws being `draw_ltlm` and `draw_tpq` of the blocks of `ltlm`
and `tpq`, and `thermal/stratified.rs` took its name from one of its six
items. They are four files. `thermal/plan.rs` holds `Temperatures`, `Plan`
and `samples_of`; `thermal/block.rs` `refused`, `admit_draws` and
`draw_all`; `thermal/types.rs` `Draw` with `per_draw`; `thermal/reduce.rs`
`quantities`, `stratum_totals`, `rescaled` and `stratified`, with the two
tests of the Jackknife. `block` reads `plan` and `types`, `reduce` reads
`types`, and no two of the four import each other. No item was renamed,
none of them public, and no test was added, removed or renamed; the eleven
files of `ftlm`, `ltlm`, `tpq` and `correlation` that import the items
write the new paths.

On 2026-12-25 `dense::Matrix` became the `DenseMat` of Fir, an alias
(`pub type Matrix = DenseMat`): the two held the same row-major
`Vec<Complex>`, with the same constructors, readers, `adjoint` and `trace`,
and RustED had no reason to keep a copy of its own. What `DenseMat` lacks
is the public trait `dense::MatrixExt`, implemented for it in
`dense/matrix.rs`: `matmul` (the blocked product, shared among the threads
under the feature `parallel`), `hermitian_part`, `hadamard_reverse`,
`diagonal_of_product`, `invert` (the Gauss-Jordan elimination, a pivot of
at most `1e-300` being singular), `is_finite`, `add` and `sub`. A caller
brings the trait into the scope to have them, `use rusted::dense::MatrixExt;`
outside the crate and `use crate::dense::MatrixExt;` in it. Of the eight
only `matmul` was public before, the other seven `pub(crate)`. Three names
are the ones of Fir: `raw` and `raw_mut` are `as_slice` and
`as_slice_mut`, and the `scale` that returned a scaled copy is `scaled`
(the `scale` of Fir scales in place and returns `()`, so `*m = m.scale(z)`
would compile and assign nothing: the trait holds no `scale`). The messages
of the panics raised by the methods of Fir are the ones of Fir: `trace` of
a non-square matrix says `trace on non-square matrix` without the shape,
an element outside the matrix says `DenseMat::get` where it said
`Matrix::get`, and a shape without a row or a column is refused by the
messages of Fir. `with_spin`, the `eigh` family and the rest of `dense` are
as they were. No test was added, removed or renamed; the expected messages
of the seven panic tests of the constructors and of `trace` are the ones of
Fir, and the message of the shape check of `add` and `sub` is kept in the
trait.

On the same day the alias went: the matrix is `fir::linalg::DenseMat`
wherever it is named, imported from Fir as `Complex` is, by the crate
(`use fir::linalg::DenseMat;`) and by the examples and the tests. What
`rusted::dense` exports is what RustED writes itself: `MatrixExt` for
`DenseMat`, the `eigh` family and `with_spin`. The messages of the shape
checks of the trait name the type as the methods of Fir do
(`DenseMat::add: 1x2 against 2x1`), and so do the comments citing the
product. No item but the alias was renamed, and no test was added,
removed or renamed.

On 2026-12-25 the dot and cross products of `xray/light.rs` moved to
Fir, with the unit test and the transverse frame that stood beside them
and the cross product of a real and a complex vector of
`xray/angular.rs`: the module `geometry` of Fir, the free functions
`dot`, `cross`, `cross_complex`, `norm`, `is_unit` and `transverse` of
`[f64; 3]`, imported from Fir where they are used (`use
fir::geometry::{cross, dot, is_unit, transverse};`); `xray/light.rs`
keeps the light, the scattering geometry and `TOLERANCE`. `is_unit`
takes the tolerance for an argument and every call passes `TOLERANCE`;
the threshold of `transverse`, an axis lying along `z`, is `1e-12`
within Fir. The length is `norm`, combined as a hypotenuse:
`xray/rotation.rs` took it in place of the square root of the dot
product, where the last digits may differ, and `models/lattice` and
`models/exchange.rs` in place of the same expression written where it
stood. The public paths of RustED are unchanged, the six functions
having been internal to the crate, and no test was added, removed or
renamed.

On 2026-12-25 the sparse matrix of RustED became the `Csr` of Fir
(`fir::sparse::Csr`, imported from Fir as `Complex` and `DenseMat` are):
the structure, `from_entries`, `get`, `mat_vec`, `to_dense`, `bytes` and
the accessors were the same code in `src/sparse.rs`, which keeps what
RustED adds to it alone, the trait `CsrExt` for the `Csr` of Fir:
`matvec_shared`, the product with the rows shared among the threads for
`Action::apply`, refusing a vector of the wrong length with
`Error::InvalidInput` as before, and `check_hermitian`, the violation of
`Csr::hermiticity` against `1e-12` times the Frobenius norm. A triple
outside the matrix in `Csr::from_entries` and so in
`TransitionTable::to_csr`, a vector of the wrong length in `Csr::mat_vec`
and a matrix without a row or a column in `Csr::to_dense` panic as the
methods of Fir do: a programming error, not a caller error. The limit of
64 MiB on the dense form went with them, no production code having
called `to_dense`. Two things that needed the private fields of the
`Csr` of Fir are replaced. The memory of a table is charged by
`Csr::bytes`: a table merges equal positions and drops zeros before the
conversion, no entry is merged or dropped in `Csr::from_entries`, and
the capacity of its arrays is their length. The sorting buffer of a row
is no longer reserved: it grows in `Csr::from_entries` to less than
twice the longest row, the old and the new buffer together under three
times it, so the peak bound of the conversion, `csr_bounds`, reserves
three times `longest` pairs. `rusted::sparse` exports `CsrExt` alone.
Four tests of `src/sparse.rs` repeated those of Fir and are gone,
`is_the_dense_matrix`, `merges_and_drops`, `rejects_invalid_uses` and
`memory_formula`; `the_shared_product_is_the_serial_one` and
`hermiticity` stay, the latter without its non-square case, a panic now.

On 2026-12-25 the uniform grid of RustED became the `linspace` of Fir.
`uniform_grid` of `src/grid.rs` built its points by the formula of
`fir::math::linspace`, `a + (b - a) * i / (n - 1)`, and the module is
gone, `rusted::grid::uniform_grid` with it. The callers import the
function from Fir, `use fir::math::linspace;`: the commands `dmft`,
`impurity`, `quench` and `xas`, the example `bethe_dmft`, the tests
that drew a grid, and four places in the tests of
`correlation/response.rs`, `correlation/multipoint.rs` and
`greens/lehmann.rs` that wrote the formula out. Two things follow from
the function of Fir. The last point is exactly the upper bound, where
the formula left it off by a unit in the last place for about one
input in two. A single point is `[a]`: `rusted dmft --levels 1` is no
longer refused at the grid, the other commands refusing fewer than two
points before the call; a bound that is not finite cannot reach the
grid, the parser of the settings refusing it. The assertion of
`invalid_requests_are_rejected` in `bath/discretize.rs` that
`uniform_grid` refuses a single point is gone with its subject; the
functions of the bath still refuse a grid that is not finite,
increasing and not empty. Two tests are gone with the module,
`the_grid_holds_its_ends` and `what_cannot_be_a_grid_is_refused`; no
test was added or renamed. The import blocks of the files of this
change were ordered at the same time: by source `std`, `fir`, then the
rest, and within a source types, constants, functions, a blank line
between two groups.

On 2026-12-25 the directory `src/cli/` of the executable was renamed
`src/app/`, and its module with it: `main.rs` holds `mod app;` and
dispatches to `app::dmft` and the other four commands. The files and
their names are unchanged (`args.rs`, `dmft.rs`, `impurity.rs`,
`light.rs`, `presets.rs`, `quench.rs`, `spin.rs`, `xas.rs`), the header
of each names the new path, and the commands import one another as
`crate::app::...`. The executable and its command line are the same; the
crate docs of `lib.rs` and the section `Executables` above name the new
path.

On 2026-12-25 the fermionic Matsubara frequency `iomega` moved to Fir,
`fir::math::iomega` (`src/math/matsubara.rs` of Fir, with a unit test),
and `src/matsubara.rs` is gone with the re-export `greens::iomega`: the
eighteen files that used it import it from Fir (`use fir::math::iomega;`),
among them `src/bath/discretize.rs`, which had been the reason for the
module of the base layer, since `bath` does not import `greens`. The
crate docs of `lib.rs` name the base without `matsubara`, and the section
`Public interface changes` above names `fir::math::iomega`;
`rusted::matsubara::iomega` and `rusted::greens::iomega` no longer exist.
No test of RustED was added, removed or renamed.

On 2026-12-25 the parallel loops of RustED moved to Fir, the module
`parallel` of Fir gaining what `src/parallel.rs` had, with a unit test
each: `available_threads`, the threads the pool of Fir starts,
`map_indices(threads, count, f)`, `for_chunks_of(threads, states,
width, f)`, `map_items(threads, items, f)` and `try_map_items(threads,
items, f)`. `src/parallel.rs` is gone and the base of RustED is
`error`, `budget`, `vector`, `dense` and `sparse`. The seventeen files
that used the old names import the new ones from Fir, under the feature
`parallel`: `par_map` is `map_indices`, `par_chunks` is
`for_chunks_of`, whose closure receives the first item of its chunk
where it received the number of the chunk, `par_drain` is `map_items`,
`try_par_drain` is `try_map_items` and `threads` is
`available_threads`. Every loop takes its number of threads as the loops
of Fir do: the callers pass `available_threads()`, or a smaller number
as `at_once.min(available_threads())` in `sampling/block.rs`. The
wrapper `ops::plan::threads` stays, the checks of the columns of `ops`
keeping their own count. The results are those of before, in the order
of the items, and the failure of the first failing item for
`try_map_items`. No test of RustED was added, removed or renamed.

On 2026-12-27 the public names below changed without compatibility
aliases. The module paths are relative to `rusted`.

 * `realtime` now owns `TwoTimeStart`, `TwoTimePair`, `TwoTimeOpts`,
   `TwoTimeEstimate`, `TwoTimeEvolution` and `evolve_two_time` instead of
   `greens`. The fermionic adapter `greens::evolve_greens` and its result
   `greens::GreenEvolution` stay in `greens`.
 * `SpinComponent`, `spin_scattering` and `density_scattering` moved from
   `correlation` to `operators`. The method `OperatorEvolution::otoc`
   still has the same name and receiver.
 * Import `DynamicsTerminator`, `DynamicsZeroOpts` and `DynamicsLowOpts`
   from `dynamics` alongside `DynamicsThermalOpts`, not from `sampling`.
   The latter exports `SampleEstimate` and `StartKind`.

| Module | Previous type | Current type |
| --- | --- | --- |
| `bath` | `Bath` | `ChainBath` |
| `bath` | `MatrixBath` | `MatrixStarBath` |
| `transport` | `Transport` | `OpticalConductivity` |
| `transport` | `TransportOpts` | `ConductivityOpts` |
| `dynamics` | `Dynamics` | `DynamicalSpectrum` |
| `thermal` | `Ftlm` | `ThermodynamicEstimate` |
| `greens` | `LowGreen` | `LowEnergyGreen` |
| `models` | `Exchange` | `ShellExchange` |
| `diagonalization` | `DiagOpts` | `DiagonalizationOpts` |
| `diagonalization` | `PartialThermalState` | `ThermalSpectrum` |
| `realtime` | `StateOpts` | `StateEvolutionOpts` |
| `realtime` | `EvolutionOpts` | `OperatorEvolutionOpts` |
| `response` | `Response` | `LinearResponse` |
| `transport` | `Hhg` | `HhgSpectrum` |

`ThermodynamicEstimate` is the result at one inverse temperature shared
by `ftlm` and `ltlm`. `ThermalSpectrum` is the partial spectrum from
`diagonalize_thermal`, not a normalized `ThermalState`.

The following changes on 2026-12-27 separate solver selection from
physical input and name the returned quantities explicitly. There are no
aliases for the previous names.

| Module | Previous type | Current type |
| --- | --- | --- |
| `thermal` | `Ltlm` | `LtlmResult` |
| `thermal` | `Tpq` | `TpqResult` |
| `transport` | `Drude` | `DrudeWeight` |
| `greens` | `Wigner` | `WignerTransform` |
| `realtime` | `Floquet` | `FloquetSpectrum` |
| `symmetry` | `Symmetries` | `SymmetrySpec` |

 * Rename `lanczos` to `eigensolver` on `DynamicsZeroOpts`, `DynamicsLowOpts`,
   `LehmannLowOpts`, `ConductivityOpts`, `LtlmOpts`, `LanczosSolver` and
   `TwoTimeStart::Low`. The type remains `EigensolverOpts`; the algorithm
   can be Lanczos or Davidson. Resolvent options and CLI names are unchanged.
 * Remove `mode` from `ImpurityInput` and change `solve_impurity(&input)`
   to `solve_impurity(&input, mode)`. Calls through the solver trait and
   the signature of `bethe_dmft` are unchanged.

### Spectral and thermal contracts (2026-12-27)

These replacements have no compatibility aliases. The command-line
solver name `lanczos` is unchanged.

| Module | Previous | Current |
| --- | --- | --- |
| `impurity` | `LanczosSolver` | `LowEnergySolver` |
| `impurity` | `LanczosReport` | `LowEnergyReport` |
| `impurity` | `SolverMode::Lanczos` | `SolverMode::LowEnergy` |
| `dynamics` | `DynamicsThermalOpts` | `ThermalDynamicsOpts` |
| `DynamicalSpectrum` | `error` | `sampling_error` |
| `DynamicalSpectrum` | `norm` | `integrated_weight` |
| `EigensolverOpts` | `max_iter` | `max_basis` |
| `EigensolverOpts` | `block` | `davidson_block_size` |
| `DmftStep` | `weiss`, `new_weiss` | `input_delta`, `candidate_delta` |
| `DmftStep` | `bath` | `bath_residual` |

 * Move `EigensolverOpts.shard` to `diagonalization::BlockSearchOpts`.
   Call `lowest` or `thermal` on that plan to search a shard. The two
   free functions still take numerical options and search every block.
   `PartialSpectrum.shard` records the original indices for level
   completion. Obtain `ThermalSpectrum` from a search, not a struct
   literal: its private tails support reweighting at other temperatures.
 * `ThermalTruncation` accompanies the spectra of `dynamics_low` in
   temperature order, and finite-temperature `OpticalConductivity`.
 * Replace `baths` and `matrix_bath` on `ImpurityProblem` and
   `ImpurityOutput` with `bath: ImpurityBath`. Both `ImpurityOutput`
   and `DmftStep` expose `low_energy_report` when available.
 * `LehmannOpts` keeps `channels` and `budget`. Pass `PoleReductionOpts`
   to `term_list` for `pole_tol`, `coeff_tol` and `thermal_cutoff`.
   `LehmannTerms::imfreq` and `ThreePoint::imfreq` now return `Result`.
 * Replace `LineWidth::Table` with `AtLinePosition` for resolved lines
   or `AtObservationFrequency` for the Lanczos resolvent. The two tables
   are not interchangeable. Constant half widths remain valid for both.

### Atomic shell contracts (2026-12-29)

These replacements have no compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `atomic` | `CoulombTensor::from_shells` | `CoulombTensor::from_slater` |
| `atomic` | `ElementShells::shells` | `ElementShells::slater` |
| `atomic` | `InterShell` | `ShellPair` |
| `SlaterShells` | `inter` | `pairs` |
| `CoulombTensor` | fields `order`, `u` | `CoulombTensor::new`, `order()`, `elements()` |

 * Build a `CoulombTensor` by `new(order, u)`, `from_slater` or
   `kanamori`: `new` refuses no spin orbital, a number of elements other
   than `order^4` and an element that is not finite, and `coulomb_expr`
   no longer repeats those checks. Read the order and the elements by
   `order()` and `elements()`.
 * The real spherical harmonics of the shells, `real_order`,
   `real_transform`, `real_basis_transform` and `to_real`, are in
   `src/atomic/harmonics.rs`; `src/atomic/shell.rs` keeps the angular
   momentum, the spin-orbit coupling and the `jj` basis. `shells_of`,
   the shells of a configuration key, is with `layout` in
   `src/atomic/configuration.rs`.

### Bath discretizations (2026-12-29)

These replacements have no compatibility aliases. The chain fits live
in `bath::chain`, the matrix fit in `bath::matrix` and the shared
kernels in `bath::discretize`, which exports nothing; the module paths
of the functions are unchanged.

| Module | Previous | Current |
| --- | --- | --- |
| `bath` | `fit_matrix` | `fit_matrix_matsubara` |
| `ChainBath` | `weight` | `total_weight` |

### Bath (2026-12-30)

`src/bath/discretize.rs` is `measure.rs`: the grid, the relative weight
of a datum, the imaginary-time kernel and the hybridization function of a
positive measure on a grid, exported nowhere still. The scalar fit and
the chain are two steps: `fit_matsubara` and `fit_imtime` are the private
`measure_matsubara` and `measure_imtime` of `bath::chain`, the weights on
the grid with the leftovers of the solver left out and the residual,
followed by `chain_of_measure`, which `ChainBath::from_star` shares too.
The matrix fit takes the measures of its channels directly and builds no
chain per channel; `bath::matrix` no longer imports `ChainBath`. The
public interface is unchanged and no compatibility alias is needed.

What a bath must satisfy to be evaluated is checked where the bath is:
`ChainBath::checked_residual(caller)` and
`MatrixStarBath::checked_residual(caller, order)`, `pub(crate)`, carry
the checks of `ImpurityBath::checked_residual`, which keeps the one
chain per mode and the maximum; the messages are those of before,
`impurity solver: ...`. The errors of `MatrixStarBath::from_star` name
their caller once, the messages of its check no longer beginning with
`MatrixStarBath: `. The Hermiticity of a weight is checked against the
`HERMITICITY_TOLERANCE` of `dense`; the pole of `ChainBath::delta`
(`POLE`), the smallest eigenvalue a weight may have below zero
(`INDEFINITE`) and the eigenvalue under which a level connects no
fermion (`KEPT`) are named constants of the values of before.
`fit_matrix_matsubara` diagonalizes the Hermitian part of its spectral
weight: its results move in the last bits only. The star and matrix
test helpers of the module are private to their test modules.

### DMFT loop (2026-12-29)

These replacements have no compatibility aliases. The steps, the
history and the settings of the loop are in `src/dmft/history.rs`
(`iteration.rs` before), the Bethe loop with its convergence criterion
and the Weiss field `t^2 G` of a step in `src/dmft/bethe.rs`, and the
linear and Broyden mixing in `src/dmft/mixing.rs`; the module paths of
the library are unchanged.

| Module | Previous | Current |
| --- | --- | --- |
| `dmft` | `iteration.rs` | `history.rs` |
| `DmftOpts` | `new()` | `Default::default()` |

 * Build `DmftOpts` by `DmftOpts::default()` or a struct literal, like
   the other settings of the library.

### Correlation functions (2026-12-29)

These replacements have no compatibility aliases. The closed chains of
eigenstates and their search are in `src/correlation/chains.rs`
(`ChainSearch`, the orderings of one function sharing the budget), the
two-particle Green's function in `src/correlation/twopoint.rs`
(`pair.rs` before), the three-point susceptibility in
`src/correlation/tripoint.rs` with its triangle integral in
`src/correlation/triangle.rs`, the function of several imaginary times
in `src/correlation/multipoint.rs` and the connected two-particle
function in `src/correlation/connected.rs` (`vertex.rs` before); the
module paths of the library are unchanged.

| Module | Previous | Current |
| --- | --- | --- |
| `correlation` | `vertex` | `connected_two_particle` |
| `VertexOpts` | `channels`, `budget` | `ConnectedTwoParticleOpts` with `two_particle: TwoParticleOpts` |
| `TwoParticle` | `candidates(channel)` | `chains(channel)` |
| `ThreePoint` | `len()`, `is_empty()` | `chains()` |
| `MultiTime` | `len()`, `is_empty()` | `chains()` |
| `ThreePointOpts` | `modes: (FactorId, FactorId, FactorId, FactorId)` | `modes: ThreePointModes` |

 * The `budget` of `ThreePointOpts` and of `MultiTimeOpts` bounds the
   chains of the whole function, over its two regions or its `k!`
   orderings, as the one of `TwoParticleOpts` bounds the chains of a
   channel; it bounded the chains of one region or of one ordering
   before. The values of the functions are unchanged up to rounding.

### Line shapes (2026-12-29)

These replacements have no compatibility aliases. The line shapes
themselves, `Broadening`, `profile` and `check_broadening`, are in
`src/lineshape/broadening.rs` (`broaden.rs` before) with the Faddeeva
function of the Voigt profile in `src/lineshape/faddeeva.rs`; the half
width of the X-ray lines varying with the energy, `LineWidth`, is in
`src/xray/width.rs` and leaves the `lineshape` module.

| Module | Previous | Current |
| --- | --- | --- |
| `lineshape` | `LineWidth` | `xray::LineWidth` |
| `lineshape` | `line` | `profile` |

 * The width checks of the X-ray spectra are those of
   `check_broadening` under `xray`: "xray: the broadening must be
   finite and positive", "xray: the sigma of the broadening ..." and
   "xray: the gamma of the broadening ...".

### Line shapes (2026-12-30)

The two free functions of `src/lineshape/broadening.rs` are methods of
`Broadening`, still `pub(crate)`: `broadening.profile(x)` evaluates the
line shape and `broadening.check(caller)` refuses a width that is not
finite and positive, the messages those of `check_broadening` before.
Two methods take the place of the consumers taking the variants apart:
`Broadening::lorentzian()` gives the half width for a Lorentzian and
`None` otherwise, `Broadening::narrowest()` the half width of a
Lorentzian, the standard deviation of a Gaussian and the smaller of the
two of a Voigt profile. `xas_lanczos` certifies the bases at the
narrowest width and takes the lines for the profiles other than the
Lorentzian as before; `xas_transient`, the square-root terminator of the
enumerated states and the tables of `LineWidth` require the Lorentzian
through `lorentzian()`. The helper `eta` of `testing` makes the same
request for a test; the copy in the tests of `dynamics::ftlm` is gone.
The module exports `Broadening` alone. The public interface is
unchanged.

The caller of the absorption and emission spectra of a linear response
is `linear_response`, the lower case of the entry functions; before it
was `LinearResponse`, and the errors read "LinearResponse: the
broadening must be finite and positive, got 0". The errors of
`LinearResponse::retarded` keep their caller.

### Entanglement reductions (2026-12-30)

These changes keep the public names. The reduced density matrices of
`reduced_pure_state`, `reduced_ensemble` and `reduced_thermal` are built
by one kernel in `src/entanglement/reduced.rs`, the states of the sector
split by the index of the system; `reduced_pure_state` is the reduction
of one state through it, as `reduced_ensemble` of one column.

  * Every entry point bills the reduced matrix with the workspace of its
    eigendecomposition, and the split of the states of the sector,
    against `DENSE_BUDGET` before anything is allocated, and
    `partial_trace` the table of the states of the space and the reduced
    matrix. Before, only `reduced_pure_state` did: `reduced_ensemble`,
    `reduced_thermal` and `partial_trace` allocated the reduced matrix
    whatever its size.
  * The error of an empty system or of one outside the space names the
    entry point, "reduced_ensemble: at least one factor in the system",
    where every entry point said "partial trace"; the three reductions
    check the block, the space and the amplitudes before the system.
  * The values are unchanged, the two kernels of `reduced_pure_state` and
    of `reduced_ensemble` having summed in the same order.

### Responses (2026-12-30)

These replacements have no compatibility aliases. The bosonic
susceptibility is in `src/correlation/susceptibility.rs` and imported from
`correlation` (`response` before); the operators between the eigenstates
of the blocks, through which the nonlinear response propagates, are in
`src/response/eigenbasis.rs` (`block_operator.rs` before); the linear and
the nonlinear response stay in `src/response/linear.rs` and
`src/response/nonlinear.rs`.

| Module | Previous | Current |
| --- | --- | --- |
| `response` | `response` | `linear_response` |
| `response` | `Susceptibility`, `susceptibility` | `correlation::Susceptibility`, `correlation::susceptibility` |
| `response` | `block_operator.rs` | `eigenbasis.rs` |

### Hilbert spaces (2026-12-30)

These replacements have no compatibility aliases. The count of the
leaking pairs is the free function `rusted::assembly::leaking(space,
sector, ops)`; the method `Sector::leaking` is removed, and a sector
without a state is refused naming `assembly::leaking`. The tests of the
count and of the transition table on a constrained sector live with
`src/assembly/transitions.rs`.

| Module | Previous | Current |
| --- | --- | --- |
| `hilbert` | `Sector::leaking(space, ops)` | `assembly::leaking(space, sector, ops)` |

 * `Sector::from_occupations` no longer returns `DimensionOverflow`: a
   state list that cannot be held is `CapacityExceeded`, as for
   `Sector::new` and `Sector::fermion_parity`, the bytes billed through
   `budget::ensure`.

### X-ray spectroscopy (2026-12-30)

These replacements have no compatibility aliases. The builder of the width
model is `with_width`, the field `width` of `XasOpts` and `RixsOpts` being
read on its own.

| Module | Previous | Current |
| --- | --- | --- |
| `xray` | `XasOpts::width(w)`, `RixsOpts::width(w)` | `with_width(w)` |

### Models (2026-12-30)

These replacements have no compatibility aliases. The parameter
structures are named after their model, `Heisenberg`, `Kondo`, `Kanamori`
and `SpinBoson`; the inter-orbital `U'` is `u_prime`, and a field holding
twice a spin is `s2`, as in `Factor::Spin`.

| Module | Previous | Current |
| --- | --- | --- |
| `models` | `KanamoriParams` | `Kanamori` |
| `models` | `KanamoriParams::up`, `uniform(n, u, up, j)` | `Kanamori::u_prime`, `uniform(n, u, u_prime, j)` |
| `models` | `Heisenberg::sites`, `Kondo::spin`, `SpinBoson::spin` | `s2` |
| `models` | `heisenberg_model(&Heisenberg)` | `heisenberg_cluster(&Heisenberg)` |
| `models` | `LocalHamiltonian::norb()` | `n_orbitals()` |
| `models` | `SingleBand { eps_up, eps_do }` | `eps_up`, `eps_down` |
| `models` | `tj_lattice(lattice, hopping, j: Vec<f64>, mu)` | `j: &[f64]` |
| `models` | `kanamori_offdiag_terms` | not public, it stays in `src/models` |
| `cli` | `rusted impurity --up`, `--eps-do` | `--u-prime`, `--eps-down` |

 * The files of `src/models`: the constructors of `Lattice`
   (`lattice_build.rs`), the modes of the one-orbital cluster
   (`fermions.rs`) and `LocalHamiltonian` (`local.rs`) live in
   `lattice.rs`, `model.rs` and `impurity.rs`. The kind of a lattice is an
   enumeration behind `Lattice::name()`; the strings are no longer
   matched.
 * Every builder collects its terms: `kondo_model` and `spin_boson_model`
   no longer start their Hamiltonian with a term of the coefficient zero,
   and `kondo_model` takes the bath modes of `fermions(sites)`. The
   spin-flip and pair-hopping terms of the Kanamori interaction are
   written once for the cluster and the impurity layouts; the cluster
   now writes the second spin-flip term with its two orbitals in the
   other order, the same operator.
 * The errors name the function asked: a flux on a lattice without one
   is refused by `hubbard_lattice` as `hubbard_lattice:` (through
   `hubbard_peierls:` before), a shell the lattice has not by
   `Lattice::directed` as `Lattice::directed:` (through
   `Lattice::neighbours:` before) and an axis that is not one of the
   three by `lattice_current` as `lattice_current:` (through
   `current_at:` before). The bond checks of `hubbard_cluster`,
   `heisenberg_cluster`, `kondo_model` and `kanamori_cluster` share one
   message, `{caller}: the bond ({i}, {j}) is not between two distinct
   {what}`. `hhg` still reports the lattice, the `u` and the axis through
   `hubbard_peierls` and `current_at`.
 * The tests of the lattice constructors, of the shells and of
   `Lattice::shift` live in `src/models/lattice.rs`, those of
   `lattice_current` and `bond_kinetic` in `src/transport/current.rs`
   and those of `Model::mode_of` in `src/models/model.rs`;
    `testing::operator_block(operator, sites, charges)` is the dense block
    of an operator on the sector of the charges of a Hubbard cluster.

### Real time (2026-12-30)

These replacements have no compatibility aliases. The three helpers of
`realtime::state` stay `pub(crate)`; `transport::hhg` is their one user.

| Module | Previous | Current |
| --- | --- | --- |
| `realtime` | `operator_contractions.rs` | `contractions.rs` |
| `realtime` | `operator_request.rs` | `request.rs` |
| `realtime` | `projected_operators.rs` | `projected.rs` |
| `realtime` | `state_step.rs` | `advance.rs` |
| `realtime` | `two_time_estimate.rs` | `estimate.rs` |
| `realtime` | `two_time_plan.rs` | `plan.rs` |
| `realtime` | `two_time_start.rs` | `ensemble.rs` |
| `realtime` | `block_layout.rs` | `layout.rs` |
| `realtime` | `two_time.rs` | `twotime.rs` |
| `realtime` | `two_time_request.rs` | `correlator.rs` |
| `realtime` | `floquet_spectrum.rs` | `spectrum.rs` |
| `realtime` | `Period` | `FloquetPeriod` (`pub(crate)`, for `greens`) |
| `realtime` | `state::{check, expectation, observable}` | `check_state`, `expectation_on`, `block_observable` (`pub(crate)`) |
| `realtime` | `two_time_start::taken` | `ensemble::initial_ensemble` (`pub(super)`) |

 * Every file of `realtime` carries a single word. The requests of the
   operator evolution (`request.rs`) and of the two-time correlators
   (`correlator.rs`) are two families of types and keep two files; the
   period (`floquet.rs`) and its spectrum (`spectrum.rs`) likewise.

### Impurity solvers (2026-12-30)

These replacements have no compatibility aliases. The public types
keep their names (`FullSpectrumSolver`, `LowEnergySolver`); only the
files and the private helpers moved.

| Module | Previous | Current |
| --- | --- | --- |
| `impurity` | `full_spectrum.rs` | `spectrum.rs` |
| `impurity` | `low_energy.rs` | `low.rs` |
| `impurity` | `neighbour_sectors.rs` | `neighbour.rs` |
| `impurity` | `resolvent_green.rs` | `resolvent.rs` |
| `impurity` | `spectral_matrix.rs` | `spectral.rs` |
| `impurity` | `output::output` | `output::complete` (`pub(super)`) |
| `impurity` | `neighbour_sectors::spin` | `neighbour::mode_spin` (`pub(super)`) |

 * `impurity/mod.rs` carries no `#[cfg(test)]`: the test of
   `dmft::bethe` that used `dyson::dyson` writes the vanishing
   self-energy of its non-interacting solver itself.

### Krylov (2026-12-30)

These replacements have no compatibility aliases. The public types
keep their names; only the files and the private helpers moved.

| Module | Previous | Current |
| --- | --- | --- |
| `krylov` | `davidson_subspace.rs` | `subspace.rs` |
| `krylov` | `jacobi_matrix.rs` | `jacobi.rs` |
| `krylov` | `arnoldi_resolvent.rs` | `shifted.rs` |
| `krylov` | `lanczos_basis.rs` | `basis.rs` |
| `krylov` | `davidson::jacobi` | `davidson::precondition` (private) |

 * Every file of `krylov` carries a single word: the Arnoldi recurrence
   (`arnoldi.rs`) and the shifted solves from it (`shifted.rs`), the
   Lanczos solver (`lanczos.rs`) and its basis (`basis.rs`) are pairs of
   subjects with two single-word files each.

The review of the same day went further; `ArnoldiResolvent` is the only
public name that changed.

| Module | Previous | Current |
| --- | --- | --- |
| `krylov` | the bound of the integral in `propagate.rs` | `certificate.rs` |
| `krylov` | `LanczosBasis::continued_fraction` | `tridiagonal::continued_fraction` |
| `krylov` | `TridiagonalData` | `JacobiMatrix` |
| `krylov` | `ArnoldiResolvent` | `Solved` |
| `krylov` | `Arnoldi::shifts` | `Arnoldi::solve` |
| `krylov` | `resolvent::measure` | `resolvent::spectral_measure` |
| `krylov` | `workspace::admitted` | `workspace::peak_within` |
| `krylov` | `krylov::solve` | `krylov::dispatch` |
| `krylov` | `krylov::exp_iht` | `krylov::propagate`, the error prefix `propagate:` |

 * The residuals by name: `ritz::true_residual` (by the product),
   `davidson::residual_norm` and `davidson::residual_vector` (from the
   image), `tridiagonal::three_term` (the subtraction of the recurrence)
   and `Arnoldi::terminal`, the coupling that leaves the basis, as
   `Tridiagonal::terminal`.
 * The Lanczos and the Davidson solvers name their parts alike:
   `Search`, `deflated`, `capacity_with_restart` and `capacity`.
   `krylov::dispatch` routes a deflated search to the one of
   `opts.method` and refuses the Davidson method without a diagonal
   under its own name.
 * The entry points check their inputs through `product::check_space`
   and `product::check_start` beside `workspace::check_krylov`, each
   under the name of the entry: `resolvent` and `spectral_measure` no
   longer leak `tridiagonalize` in their messages.
 * `lanczos` ignores `davidson_block_size`, as `davidson` ignores
   `method`; the Davidson entry refuses a block of no vector.
 * The tests live with what they test: the Davidson tests of
   `dispatch.rs` in `davidson.rs`, the shifted solves of `arnoldi.rs`
   in `shifted.rs`, the Jacobi matrix and the stored basis with their
   own tests.

### Symmetry (2026-12-30)

These replacements have no compatibility aliases. The public types
keep their names (`Su2Member`, `Su2Unit`, `SuNMember`, `SuNOrbital`,
`Translation2D`); only the files moved.

| Module | Previous | Current |
| --- | --- | --- |
| `symmetry` | `su2_coupling.rs` | `coupling.rs` |
| `symmetry` | `su2_reduced.rs` | `reduced.rs` |
| `symmetry` | `sun_highest.rs` | `highest.rs` |
| `symmetry` | `translation_2d.rs` | `lattice.rs` |

 * `autopartition.rs` is one word and keeps its name.

### Transport (2026-12-30)

These replacements have no compatibility aliases. The public types
and functions keep their names; the private files were merged.

| Module | Previous | Current |
| --- | --- | --- |
| `transport` | `drude.rs` | merged into `optical.rs` (`DrudeSums`) |
| `transport` | `optical_transitions.rs` | merged into `conductivity.rs` |
| `transport` | `conductivity::kept` | `conductivity::kept_states` (private) |

 * `KeptStates` lives with `kept_states`, the function that builds it;
   `DrudeSums` lives with `DrudeWeight`, the result it is finished into.

### Thermal (2026-12-30)

`thermal` is cut into three subdirectories, one per method; the public
paths (`thermal::{ftlm, ftlm_part, ftlm_merge, ftlm_tail, ltlm,
canonical_tpq}` and the types) are unchanged. These replacements have no
compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `thermal` | `ftlm_options.rs` | `ftlm/options.rs` |
| `thermal` | `ftlm_plan.rs` | `ftlm/plan.rs` |
| `thermal` | `ftlm_block.rs` | `ftlm/block.rs` |
| `thermal` | `ftlm_contribute.rs` | `ftlm/contribute.rs` |
| `thermal` | `ftlm_reduce.rs` | `ftlm/reduce.rs` |
| `thermal` | `ftlm_merge.rs` | `ftlm/merge.rs` |
| `thermal` | `ftlm_shard.rs` | `ftlm/part.rs` |
| `thermal` | `ftlm_tail.rs` | `ftlm/tail.rs` |
| `thermal` | `ltlm_types.rs` | `ltlm/types.rs` |
| `thermal` | `ltlm_block.rs` | `ltlm/block.rs` |
| `thermal` | `ltlm_reduce.rs` | `ltlm/reduce.rs` |
| `thermal` | `tpq_types.rs` | `tpq/types.rs` |
| `thermal` | `tpq_block.rs` | `tpq/block.rs` |
| `thermal` | `tpq_reduce.rs` | `tpq/reduce.rs` |
| `thermal` | `basis_storage.rs` | `storage.rs` |
| `thermal` | `draw_plan.rs` | `plan.rs` |
| `thermal` | `draw_block.rs` | `admission.rs` |
| `thermal` | `block_operators.rs` | `operators.rs` |

 * `ftlm/part.rs` holds `FtlmPart` and `ftlm_part`, the part a shard
   takes; `thermal/plan.rs` (the plan of the draws of `ltlm` and `tpq`)
   and `ftlm/plan.rs` (the inputs of an `ftlm` call) are two layers.
 * The files at the top of `thermal` are shared: `state`, `weights`,
   `estimate` by all three methods; `storage`, `plan`, `admission`,
   `operators`, `propagate`, `thermodynamics`, `draw` by `ltlm` and `tpq`
   (`ftlm` has its own `contribute`); `initial` serves `realtime`.
 * `ftlm/plan.rs`'s `note` and `DISPATCHED` are test probes behind
   `cfg(test)`; the production path of `ftlm/block.rs` and `ftlm/tail.rs`
   calls nothing for them.
 * The probes of `verification.rs` (`PASSES`, `STARTS`, `note_pass`,
   `note_start`, `passes_run`, `verification_starts`, `forget_passes`)
   are compiled under `cfg(test)` alone; the production passes carry
   no empty call to them.

### Dynamical correlation functions (2026-12-30)

These replacements have no compatibility aliases. The options of
`dynamics_thermal` are `DynamicsThermalOpts`, the order of
`DynamicsZeroOpts` and `DynamicsLowOpts`; the table of `Spectral and
thermal contracts (2026-12-27)` recorded the opposite order.
`DynamicsPart` no longer holds a `terminator`: every part of the thermal
trace is open.

| Module | Previous | Current |
| --- | --- | --- |
| `dynamics` | `ThermalDynamicsOpts` | `DynamicsThermalOpts` |

 * Every file of `dynamics` carries a single word: `sampling.rs` is
   `ftlm.rs` (the finite-temperature Lanczos pairs), `operator_pair.rs`
   is `pair.rs`, `sample.rs` and `sample_reduction.rs` are `reduction.rs`
   (the spectral records of the start vectors and their reduction),
   `continued_fraction.rs` is `fraction.rs` and `state_spectrum.rs` is
   `states.rs`. The paths of these files are private.
 * `StateSpectrumRequest::new` checks the frequency grid, the line shape
   and the Krylov dimension and takes the limits of the budget for
   `dynamics_zero` and `dynamics_low`, as `DynamicsThermalOpts::request`
   does for `dynamics_thermal`.

### Operators (2026-12-30)

These replacements have no compatibility aliases. `hermitian_pair` takes
the coefficient first, as `Term::new` and `Expr::new` do, and keeps the
conjugated term first.

| Module | Previous | Current |
| --- | --- | --- |
| `operators` | `coulomb_expr(space, u, orbitals)` | `Expr::from_coulomb(space, u, orbitals)` |
| `operators` | `hermitian_pair(ops, coef)` | `hermitian_pair(coef, ops)` |
| `operators` | `cache.rs`, `parity.rs` | `table.rs`, `oddness.rs` |
| `operators` | `product::product` | private to `greens/moments.rs` |
| `operators` | `take_spin_pair`, `coupled_spins`, `coupled_spin_squared` | `symmetry::su2`, the last one as `coupled_total_squared(space, pairs, caller)` |

 * `Space::check_spin(id, caller)` returns twice the spin of a spin site
   or refuses it as `{caller}: the factor {id:?} is not a spin site`;
   `spin_total_squared`, `spin_magnetization`, `spin_correlation`,
   `spin_structure_factor`, `Su2::new` and `Su2::with_tree` name
   themselves in it (through `spin_of:` before). `coupled_spins` returns
   a `CoupledSpins { sites, taken }`.
 * `Expr::from_coulomb`, `Expr::from_one_body`, `spin_scattering`,
   `density_scattering` and `spin_total_squared` refuse a factor named
   twice as `{caller}: the factor {id:?} is named twice`
   (`hilbert::check_distinct`); the scattering operators refuse a factor
   outside the space as `Error::InvalidInput` instead of panicking.
 * `Expr::is_time_dependent()` tells whether a coefficient depends on the
   time, `Expr::frozen_at(&self, t)` freezes a clone, and the table an
   expression keeps is valid at every time: `cached_transitions` no
   longer takes the time.
 * `Expr::normalize` merges like terms through a hash index: a term keeps
   the place of its first appearance and the sums are the same;
   `Expr::from_coulomb` on a dense tensor of 16 spin orbitals takes 30 ms
   in release (550 ms before). `Coef`, `Term` and `Expr` implement
   `Debug`.
 * The tests of `oddness` live in `oddness.rs`; those of the scattering
   operators compare `sum_q O_q^dag O_q` with `sum_j O_j^2` over the wave
   numbers of a ring instead of comparing with the formula.

### Spectral (2026-12-30)

The internal `spectral` module keeps the grids, the links and the Lehmann
kernels; the X-ray lines moved to `xray`. The replacements have no
compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `xray` | `spectral::collect(initial, final, operator, edge, cutoff)` | `xray::lines::thermal_lines(..)`, a `Vec<Line { position, intensity }>` |
| `xray` | `spectral::broaden(omega, &[(position, intensity, Broadening)])` | `xray::lines::broaden(omega, &[Line], shape)`, `shape: impl Fn(&Line) -> Broadening`; `xps` broadens through it |
| `spectral` | `forward(diag, operators, source) -> (BTreeSet<usize>, Forward)` | `Forward::of(diag, operators, source)`, with `targets` and `links` |
| `spectral` | `links(diag, operators)` | `Links::of(diag, operators)`, indexed `[op][from]` |
| `spectral` | `leading_to` | private to `correlation/susceptibility.rs` |
| `spectral` | `check_frequency` | `check_frequencies` |

 * `check_beta(caller, beta)` requires a finite and positive inverse
   temperature (`Matsubara::new`, the impurity solver, `conductivity`) and
   `check_eta(caller, eta)` a finite and positive `eta`
   (`check_retarded_grid`, `FloquetGreen::retarded`,
   `LehmannTerms::spectral_function`); the messages are `{caller}: the
   inverse temperature must be finite and positive, got {beta}` and
   `{caller}: eta must be finite and positive, got {eta}`. `hhg`, `ltlm`
   and `canonical_tpq` check their grids through `check_frequencies` and
   `check_betas`: `hhg` reports `hhg: the frequencies must be finite`,
   `canonical_tpq` names the offending inverse temperature.
 * `spectral/lehmann.rs` and `spectral/links.rs` test their kernels
   directly: `boltzmann_quotient` against
   `(w_b - w_a) / (E_a - E_b + i omega)`, `accumulate_tau` against its
   double sum, `Links` and `Forward` on the Hubbard atom
   (`testing::atom_blocks(u, mu)`).

### Green's functions (2026-12-30)

These replacements have no compatibility aliases. The terms of a channel
are `SingleParticleGreen::terms(a, b, &PoleReductionOpts)`, named after
what they return.

| Module | Previous | Current |
| --- | --- | --- |
| `greens` | `SingleParticleGreen::term_list` | `SingleParticleGreen::terms` |

 * Every file of `greens` carries a single word: `lehmann_terms.rs` and
   `pole_reduction.rs` are `terms.rs` (the materialized terms, their
   construction with the pruning and the merging, and their evaluation);
   `lehmann_low.rs`, `low_transitions.rs` and `low_kernel.rs` are `low.rs`,
   `transitions.rs` and `kernel.rs`; `two_time.rs` and `operator_green.rs`
   are `twotime.rs` and `operator.rs`; `floquet_modes.rs`,
   `floquet_micromotion.rs` and `floquet_state.rs` are `modes.rs`,
   `micromotion.rs` and `state.rs`. The paths of these files are private.
 * The construction `lehmann_single` lives in `lehmann.rs` with the
   representation it builds; `equilibrium_time.rs` and
   `spectral_function.rs` held tests of the representation alone and
   joined its module of tests.
 * The entry points name themselves in their errors through a `CALLER`
   constant of their own file, `floquet.rs` and `low.rs`; the helpers
   import it.

### Command line (2026-12-30)

The executable changes nothing a user sees: the usage, the refusals and
the output of every command are those of before.

 * `src/cli/errors.rs` holds `message`, the message of an error of the
   library, for the commands that named it a closure before.
 * `Settings::at_least(name, least)` and `Settings::reals(name)` of
   `args.rs` replace the closures of the commands; the model of
   `rusted impurity` is built by `model`, beside `bath` and
   `density_couplings`.
 * `K_IN`, the direction of the incident photon, lives in `light.rs`.

### Single-word file names (2026-12-30)

The last four files named with two words took one word each; no public
path, no test and no output changed.

 * `blocks/orbit_2d.rs` joined `orbit.rs`: the orbits under a
   translation and under two commuting ones live together, the types
   keeping their names.
 * `operators/one_body.rs` joined `expr.rs`, the file of the type
   `from_one_body` is defined on; the `Result` of `std::fmt` is
   imported there as `FmtResult`, as in `blocks/transform.rs`.
 * `models/spin_boson.rs` is `boson.rs` and `xray/core_hole.rs` is
   `hole.rs`; `models::SpinBoson`, `models::spin_boson_model` and the
   paths within `xray` are those of before.

### Test helpers (2026-12-30)

`src/testing/` was read once more by topic; no test was added, removed
or renamed, and nothing outside the tests changed.

 * The files are `space.rs` (the spaces and their sectors), `blocks.rs`
   (the Fock and projected blocks: `blocks`, `fock_blocks`,
   `number_blocks`, `mixed_blocks`, `structured`, `sharded_chain`,
   `multiplets_of`), `operators.rs` (the operators and what is done with
   a dense matrix, `pair`, `c`, `cd` and `eigen` included), `models.rs`
   (the model Hamiltonians), `symmetry.rs` (`ring_symmetries`,
   `ring_particle_hole`, `ring_translation`, `translations`, `images`),
   `reference.rs` (the explicit reference computations, with
   `ordered_diagonal` and `dense_rixs`), `states.rs` (the spectra and
   the thermal states), `close.rs` (the closeness checks and the
   assertions, with `agree_within`, `agree_lowest`, `assert_lowest` and
   `distinct`), `actions.rs`, `fixtures.rs` and `replay.rs`. A file
   uses the files before it, `space.rs` first; `reference.rs` no longer
   imports `states.rs`.
 * The helpers a single test module used live in that module, private:
   `action_of_matrix` in `thermal/ftlm/block.rs`, `assert_agree` in
   `assembly/rows.rs`, `assert_close` in `assembly/dense.rs`,
   `spin_exchange` in `assembly/action.rs`, `spectral` in
   `krylov/arnoldi.rs`, `adjoint` and `product` in `xray/transition.rs`,
   `real_parts` and `imaginary_parts` (before `real` and `imaginary`)
   in `xray/geometry.rs`, `curves_agree` in `xray/rixs.rs`, `table` in
   `xray/xps.rs`, `text` in `greens/contour.rs`, `flux_ring`, `pairs`,
   `reversal` and `sector` in `symmetry/reversal.rs`, `matrix_star` and
   `rotated` in `bath/matrix.rs`, `star` and `reproduces` in
   `bath/chain.rs`. `empty_level`, `product_with` and `distinct` stay
   shared: each is the twin of the helper beside it.
 * Renamed, without alias: `states::dense` is `thermodynamics`,
   `states::whole` is `whole_matrix(expr, space)`; `table_bytes` and
   `dense_spectrum` take the operator before the space, as `eigen` and
   `thermal` do (`dense_block` keeps the space first). Deleted:
   `spin_up_fermions` and `three` (`modes(n).0`), `block_spectrum`
   (`spectrum(model, blocks)`), `symmetries_of`
   (`ring_symmetries(model, sites)`).

### Diagonalization (2026-12-30)

These replacements have no compatibility aliases. `Diagonalized::targets`
lists, for each operator, the blocks `connect` reaches, and checks that
the target blocks cover the image of every source column. The partners of
the eigenvectors under the time reversal, `kramers_partners` and
`KramersPartners`, are removed together with the two accessors of
`TimeReversal` that only they read: nothing asked for them, the Kramers
degeneracy being one of the spectrum. `PartialBlock`, `PartialSpectrum`
and `ThermalSpectrum` keep their names: a partial spectrum is the lowest
one or the thermally relevant one, of Fock blocks or of projected ones.

| Module | Previous | Current |
| --- | --- | --- |
| `diagonalization` | `Diagonalized::connected(from, ops, t)` | `Diagonalized::targets(from, ops, t)` |
| `diagonalization` | `kramers_partners`, `KramersPartners` | removed |

The files of `src/diagonalization/`, the last three being internal:

| Previous | Current |
| --- | --- |
| `block_search.rs` | `search.rs` |
| `thermal_search.rs`, `thermal_spectrum.rs` | `enumeration.rs` |
| `partial_spectrum.rs` and the search kernel of `search.rs` | `lowest.rs` |
| `partial_block.rs` | `kept.rs` |
| the completion of a level of `search.rs` | `level.rs` |
| `operators.rs` | `rotation.rs`, `links.rs` |
| `kramers.rs` | removed |
| `ground.rs` and the sparse-matrix `ground_level` | removed: `GroundStateSolver` takes the level from `diagonalize_lowest` and `PartialSpectrum::ground_level` |
| `Diagonalized::rotated_diagonal` | removed: `diagonal_of_rotated` gives the same diagonal bit for bit |
| the plain `orthogonalize` of the searches | `vector::orthogonalize` |

The last two lines change results in the last bits only, and were
verified apart from the rest. The ground state of the impurity solver
comes from the seeded search of `diagonalize_lowest` at the residual
`1e-12` it asked for before, the partners of a degenerate level from
searches that deflate the known states throughout, no longer from starts
projected alone. The start vectors of the thermal enumeration and of the
level completion are orthogonalized with `vector::orthogonalize`, as the
Krylov solvers do. `Diagonalized::rotated_diagonal` gave `Some` zeros for
an empty transition table where `diagonal_of_rotated` gives `None`: its
only caller filled the zeros either way.

### Assembly (2026-12-30)

These replacements have no compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `assembly` | `assembly::leaking(space, sector, ops)` | `assembly::leaks(space, sector, ops)` |
| `operators` | `assembly::to_dense(&table, rows, cols)` | `TransitionTable::to_dense(rows, cols)` |

`leaks` names a count, as `len` does; the count is the same. `to_dense`
is a method of its table, beside `to_csr`.

Inside the crate `assembly::build` is `Action::on_sector_within`, the
constructor of the action on a Fock sector: `build` was the only function
`action.rs` and `builder.rs` called in each other. `rows_within` is in
`rows.rs`, `count_columns` with `Counted` in `column.rs`, and
`builder.rs` keeps the choice among the candidates alone. `Carried` is
`Compensated` (`compensated.rs`), a compensated sum. `ColumnScan::leaks`
gives the applications outside merged by target state, and
`ColumnScan::leaking` whether any survives. `matrix.rs` is merged into
`dense.rs`, the two directions between an expression and a dense block.
`ScaledSquares`, the Frobenius norm of the values a streaming check
meets, is in `dense/hermiticity.rs` with the Hermiticity criteria;
`Images`, the images of the columns of a Fock block, is in `image.rs`;
the diagonal of an operator compressed into a block is in `diagonal.rs`.
`HamiltonianCache::at` refuses a block that was not built with
`Error::InvalidInput`, no longer with the error of a memory limit.
`BlockTransition::Leaves` holds `action`.

## Errors

Caller errors are values of `rusted::error::Error`, never panics:
`InvalidInput`, `DimensionOverflow`, `CapacityExceeded`,
`HermiticityViolation` and `NotConverged`. Assertions are reserved for
internal invariants and for programming errors such as an index out of
range.

### Symmetry blocks (2026-12-30)

The orbits of one translation and of two commuting ones are two topics
and live in two files: `blocks/orbit.rs` holds `Orbit`, `OrbitBasis` and
`OrbitTables`, `blocks/orbit2.rs` holds `Orbit2D`, `OrbitBasis2D` and
`OrbitTables2D`; the type names and the `crate::blocks::` paths do not
change. The one function they share, `positions`, stays in `orbit.rs`.

`Transform::of` is removed. The borrowed transform of a block is read
through two layers of `BlockBasis`: `transform()` matches the block to
its `Transform` and checks nothing, `view()` adds the refusal of a block
without a state and the lookup tables against the default budget. The
entries that charge the lookup tables against a budget of their own,
`Action::on_block_within` first of all, read `transform()`.

| Module | Previous | Current |
| --- | --- | --- |
| `blocks` | `blocks/orbit.rs` with the orbits of two translations | `blocks/orbit2.rs` |
| `blocks` | `Transform::of(basis)` | `BlockBasis::transform()` |

### Atomic (2026-12-30)

The record of the atomic data takes the name of its file, the two
`Result`s that could not fail are gone, and `spin_orbit` refuses a
`zeta` that is not finite as `crystal_field` refuses its parameters. The
replacements have no compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `atomic` | `ElementShells` | `Configuration` of `configuration.rs` |
| `atomic` | `atom_data(element, key)` | `configuration_of(element, key)` |
| `atomic` | `atom_keys(element)` | `configurations(element)` |
| `atomic` | `edge_data(element, edge)` | `edge(element, edge)` |
| `atomic` | `edge_data_all(element, edge)` | `edge_lines(element, edge)` |
| `atomic` | `CoulombTensor::kanamori(norb, u, up, j)` | `CoulombTensor::from_kanamori(norb, u, u_prime, j)` |
| `atomic` | `cubic_f_wybourne(b4, b6)` | `Wybourne::cubic_f(b4, b6)` |
| `atomic` | `angular_momentum(l) -> (L_z, L_+, L_-)` | `angular_momentum(l) -> AngularMomentum { z, plus, minus }` |
| `atomic` | `CrystalField::Trigonal { dq, dsigma, dtau }` | `CrystalField::Trigonal { ten_dq, dsigma, dtau }`, `ten_dq` being `10 Dq` |
| `atomic` | `real_transform(l, m, mu)`, `real_basis_transform(l)` | `real_coefficient(l, m, mu)`, `real_basis(l)`, both private |
| `atomic` | `between(a, b)`, `layout(l)` of `configuration.rs` | `pair_integrals(a, b)`, `slater_layout(l)` of `slater.rs`, both private |

 * `clebsch_gordan` returns `f64` and `jj_basis` a `DenseMat`: neither can
   fail, and their `Result` was documented "Never".
 * `spin_orbit(l, zeta) -> Result<DenseMat, Error>` reports
   `spin_orbit: zeta is not finite`; the messages of the record name
   `Configuration::` instead of `ElementShells::`, and a number of shells
   out of one to three is refused in one message, `{caller}: {n} shells,
   one to three`.
 * `CoulombTensor::from_slater` is `checked_pairs`, the refusals and the
   table of the integrals between the shells, and a private `Kernel` of
   the Gaunt blocks; the coefficients and the sums are built as before.
 * The test of the refusals of `Expr::from_coulomb` lives in
   `operators/coulomb.rs`, which had no tests.

### Function names (2026-12-31)

The review of every function name of the crate; the names of the tests
are sentences and stay as they are. The public `exp_iht` is in the
Krylov table above, the rest is private or `pub(crate)`.

| Module | Previous | Current |
| --- | --- | --- |
| `thermal`, `greens`, `diagonalization` | `ftlm_as`, `tail_as`, `tau_as`, `expectation_as` | `*_with_table`: the boolean `table` accepts the transition-table representation, `_as` read as a conversion |
| `thermal` | `admission::refused` | `admission::refusal`, the wrapped error |
| `sampling` | `shards::distinct` | `shards::check_distinct`, the shards have distinct labels |
| `blocks` | `projection::without_column` | `projection::no_column`, the error of an empty projection |
| `testing` | `sample_ops` | `sample_operators` |

 * `testing::near` is `slices_close` beside `matrices_close`; the
   private `near` of `realtime/twotime.rs` (two scalars) and of
   `xray/geometry.rs` (two `[f64; 3]`) are different things and stay.

### Function names, all of them (2026-12-31)

The review of every function of the crate, the private and `pub(crate)`
ones and the tests included. The words of the crate for an input it
cannot take are `refuse` and `refusal`; `reject` is gone from the
tests, their names and their comments. The public `exp_iht` is in the
Krylov table above.

| Scope | Previous | Current |
| --- | --- | --- |
| `realtime`, `greens` | `nsteps()` | `n_steps()`: the count accessors are `n_*` (`n_modes`, `n_blocks`, ...) |
| `xray` | `TransientState::rho(block)` | `density_matrix`: `rho` is a density matrix, not a block of one |
| `thermal` | `ThermalState::d(up, down)` | `double_occupancy` |
| `budget` | `dense(rows, cols, copies)` | `dense_bytes`: the bytes of `copies` dense `rows x cols` matrices of complex numbers |
| `diagonalization` | `full::spectrums`, `spectrums_serial`, `spectrums_parallel` | `spectra`, `spectra_serial`, `spectra_parallel`: one plural |
| `thermal` | `ftlm::merge::gather` | `splice_parts`: the parts are spliced into a `SplicedRun` |
| `dynamics` | `ftlm::counted` | `countable`: the bytes or the error of the peak |
| `krylov` | `certificate::weak` | `unusable`: a number the certificate cannot use |
| `krylov` | `Eigenpairs::counted` | `with_products`: the pairs with the products of the search |
| `impurity` | `ground::csr` | `sparse_hamiltonian` |
| `assembly` | `dense::pin`, `dense::steps` | `occupation_projector`, `steps_between` |
| `xray` | `geometry::complex`, `emission::back` | `to_complex`, `apply_outgoing` |
| `krylov`, `dense`, `impurity` | `admission::validate`, `eig::validate`, `ImpurityOutput::validate` | `check`: the crate validates nothing, it checks |
| `greens` | `lehmann::kept` | `non_zero`: the matrix when it holds a non-zero element, `None` for a kernel of zeros |
| `hilbert` | `space::request` | `admitted_states`: the capacity or the error of the budget |
| `realtime` | `preparation::operators`, `dense`, `projected` | `annihilation_operators`, `from_dense`, `from_projected` |
| `assembly` | `jump::fock`, `jump::covered` | `fock_jump`, `covered_jump` |
| `thermal` | `ftlm::block::operator` | `build_operator`: it allocates and checks the budget |

 * `InitialEnsemble::sampled` and `InitialEnsemble::low` stay: they are
   the constructors of the two kinds of ensemble, named after them.
 * The tests named by a label (`budget`, `hermiticity`, `three_orbitals`,
   `masked_states_in_the_susceptibility`, ...) are sentences saying what
   the test checks, about ninety of them; the three `#[ignore]` tests
   keep their names and the `cargo test` commands in their comments.
 * Three names promised more than their assertions, left without their
   allocation counters: `assembly/builder.rs` has
   `with_ample_allowances_the_transition_table_is_built`,
   `assembly/jump.rs`
   `an_oversized_fock_jump_is_refused_by_either_short_allowance_and_fits_with_ample_ones`
   and `realtime/twotime.rs`
   `the_full_ensemble_or_its_workspace_alone_can_exceed_the_budget`.
 * `testing/close.rs` has two families: the predicates `*_close`
   (`matrices_close`, `matrix_lists_close`, `eigenvalues_close`,
   `reals_close`, `slices_close`, `values_close`, `close_within_peak`)
   and the assertions `assert_*` (`assert_close`,
   `assert_close_loosely`, `assert_close_within`,
   `assert_within_relative`, `assert_reals_close`,
   `assert_complexes_close`, `assert_lowest_eigenvalues`, beside
   `assert_vectors_close` and `assert_lowest`); `agree`, `agree_within`,
   `agree_lowest`, `agree_real`, `agree_complex`, `slices_agree`,
   `matrices_agree`, `close`, `close_loosely` and `within_relative` are
   gone. `deviation`, `distinct` and `strong` are not comparisons and
   stay.
 * `testing/reference.rs`: `none` is `zero_hybridization`, `supported`
   is `supported_vector` and `eta` is `lorentzian_half_width`.

### Function names, second review (2026-12-31)

A second pass over every function, the public API first. A name says what
the function returns or checks: a count accessor starts with `n_`, a
constructor from a value is `from_...` or the noun it builds, a check is
`check_...`, an assertion of a test `assert_...`.

| Scope | Previous | Current |
| --- | --- | --- |
| `thermal`, `greens` | `ThermalState::n(mode)`, `SingleParticleGreen::n(mode)` | `occupation(mode)` |
| `xray` | `SpectralQuench::density_operator` | `density_matrix`, as `TransientState::density_matrix` |
| `operators` | `Expr::freeze`, `with_table`, `normalize` | `frozen`, `with_transitions`, `canonical_form`; `normalize` in `vector` and `symmetry` keeps its name, it normalizes a vector or a row |
| `blocks` | `Projection::from` | `sector()`: the sector the projection is made of, a method and not a constructor |
| `hilbert` | `Sector::fermion_parity(space, even)` | `from_fermion_parity` |
| `symmetry` | `DihedralGroup::project(irrep)` | `projection(irrep)`: a noun next to the constructor; the caller string of its error follows |
| `models` | `Lattice::neighbours(site)`, `directed(site)` | `bonds(site)`, `directed_bonds(site)` |
| `models` | `Kind::per_cell`, `volume` | `sites_per_cell`, `cell_volume` |
| `krylov` | `Eigenpairs::iterations()` | `products()`: the count of the products of the search, beside `with_products` |
| `greens` | `LehmannTerms::transform` | `imfreq_at`: the Matsubara transform of the terms at frequencies |
| `greens` | `FloquetGreen::poles`, `indices` | `pole_sum`, `photon_indices`; the comment of `resolved` says `Error::InvalidInput`, as it returns |
| `correlation` | `ConnectedTwoParticle::green` | `greens`: several functions |
| `greens` | `moments::green_moments` | `high_frequency_moments` |
| `atomic` | `Configuration::slater` | `slater_shells` |
| `atomic` | `atomic_elements` | `elements` |
| `xray` | `SpectralQuench::post`, `initial` | `post_quench`, `initial_density_matrix` |
| `blocks` | `BlockLayout::fock()` | `is_fock()` |
| `blocks` | `ProjectionRepr::ncolumns` | `n_columns` |
| `blocks` | `BlockDecomposition::orthonormal`, `complete` | `check_orthonormal`, `check_complete`: they return the error of a failing check |
| `blocks` | `ParityBasis::column_of`, `dimension` | `columns()`, `len()` |
| `diagonalization` | `Shard::lowest`, `thermal` | `search_lowest`, `search_thermal`: the verbs, as `diagonalize_lowest` |
| `diagonalization` | `lowest::lowest`, `generic` | `lowest_with_table`, as `ftlm_with_table`; `generic_start` |
| `dynamics` | `fraction::continued` | `continued_fraction` |
| `sampling` | `jackknife::stratified` | `stratified_variances` |
| `realtime` | `history::history`, `two_time` | `history_bytes`, `two_time_bytes`, as `budget::dense_bytes` |
| `realtime` | `Propagator::on(layout)` | `on_layout` |
| `impurity` | `dyson::real_axis` | `real_axis_self_energy` |
| `impurity` | `output::spectral` | `spectral_function` |
| `impurity` | `ImpurityInput::check` | `check_needs_matrix_star`: the boolean it returns |
| `bath` | `chain::measure_matsubara`, `measure_imtime` | `matsubara_measure`, `imtime_measure` |
| `assembly` | `compensated::compensated` | `compensated_sum`, the `CompensatedSum` it returns |
| `symmetry` | `Object::get`, `with` | `local_state`, `with_local_state` |
| `symmetry` | `SuN::dense(block, a, b)` | `dense_generator` |
| `vector` | `project(v, basis)` | `project_out`: it projects the span of `basis` out of `v` |
| `assembly`, `krylov` | `jump::uncovered`, `jump::split`, `davidson::stuck` | `uncovered_error`, `split_error`, `not_converged`: they build an `Error` |

 * The test helpers that assert are `assert_refused`
   (`assembly/transitions.rs`, `blocks/basis.rs`), `assert_matrices_close`
   (`assembly/dense.rs`, beside the shared `assert_close`),
   `assert_lowest_with_vectors` (`krylov/lanczos.rs`), `assert_invalid`
   (`models/lattice.rs`), `assert_unitary` (`symmetry/dihedral.rs`,
   `translation.rs`, `su2.rs`), `assert_whole_levels` (`greens/low.rs`),
   `assert_positions` (`hilbert/rank.rs`), `assert_lines_close` and
   `assert_meets_script` (`transport/conductivity.rs`),
   `assert_relatively_close` (`thermal/ftlm/trace.rs`),
   `assert_compression` (`assembly/action.rs`) and `assert_product_close`
   (`assembly/rows.rs`). The predicates that return a `bool` are
   `is_invalid_input` (`models/hubbard.rs`), `lists_close`
   (`dmft/bethe.rs`), `values_close` (`symmetry/su2.rs`) and
   `unitary_matrix` (`symmetry/z2.rs`). `testing/operators.rs::hermiticity`
   is `hermiticity_violation` and `assembly/action.rs::the_split` is
   `timed_split`.
 * The tests still named by a label are sentences, forty-nine of them:
   `what_is_refused` in `atomic/configuration.rs`, `atomic/data.rs`,
   `krylov/arnoldi.rs` and `krylov/shifted.rs` says what each refuses,
   `fermion_signs` is `creation_and_annihilation_carry_the_jordan_wigner_signs`,
   `fluctuation_and_dissipation` is
   `the_susceptibility_is_the_absorption_integral`, and so on. The
   `#[ignore]` tests keep their names.

### Type names (2026-12-31)

The review of every struct name of the crate; the enums and the type
aliases were not reviewed. The public types come first, the rest is
private, `pub(super)` or `pub(crate)`. No compatibility aliases.

| Module | Previous | Current |
| --- | --- | --- |
| `thermal` | `TruncatedThermal` | `MaskedThermalState`, the state whose weights are masked and the masked weights |
| `diagonalization` | `GroundSubspace` | `GroundLevel`, the ground level of a partial spectrum |
| `greens` | `GreenEvolution` | `TwoTimeGreen`, beside `SingleParticleGreen` and `TwoTimeEvolution` |
| `realtime` | `StateTrajectory` | `StateEvolution`, beside `OperatorEvolution` and `TwoTimeEvolution` |
| `models` | `BathCoupling` | `BathLevel`, a bath level coupled to the impurity mode |

| Module | Previous | Current |
| --- | --- | --- |
| `budget` | the field `MemoryLimits.total` | `MemoryLimits.peak`, as `StorageBounds.peak` |
| `thermal` | `FtlmCall`, `LtlmCall`, `TpqCall` | `FtlmRequest`, `LtlmRequest`, `TpqRequest`, as `StateSpectrumRequest` |
| `thermal` | `ftlm::Tail` | `TailRequest`; `diagonalization::Tail` is the tail of a block and stays |
| `thermal` | `ftlm::WholeRunUsage` | `budget::MemoryUsage`, whose `saturating_allowances` it was |
| `thermal` | `ftlm::Gathered` | `SplicedRun` |
| `diagonalization` | `Lowest` | `LowestState` |
| `greens`, `correlation`, `response` | `BlockPair`, `SusceptibilityBlock`, `ResponseBlock` | `BlockPairTerms`, the Lehmann terms of one pair of blocks |
| `greens` | `LehmannPole`, the private `Pole` | `LehmannTerm`, `MergedTerm` |
| `dynamics` | `BlockPair` | `BlockJumps`, the jumps from one source block |
| `krylov` | `Tridiagonal` | `Tridiagonalization`, beside `JacobiMatrix` |
| `krylov` | `PassStats` | `Tally`, as its field `tally` |
| `spectral` | `Matsubara` | `MatsubaraAxis` |
| `assembly` | `Compensated` | `CompensatedSum` |
| `assembly` | `Counted` | `CountedTerms` |
| `assembly` | `Preparation` | `PreparationBytes`, by `preparation_bytes` |
| `assembly` | `Violation` | `HermiticityTest`, the test of a range of columns |
| `assembly` | `Jump` | `JumpSearch`, the search; `BlockTransition` is the result |
| `assembly` | `Images` | `ImageSource`; the variant `ProjectionRepr::Images` stays |
| `symmetry` | `Local` | `LocalMultiplet` |
| `models` | `BondHop` | `BondHopping` |
| `cli` | `presets::Slater` | `SlaterIntegrals` |

 * `ftlm::Contribution` stays beside the `Draw` of `ltlm` and `tpq`: their
   rows are not the same, `3 + observables` numbers against
   `4 + observables`.
 * The error strings of the renamed types follow them, `TwoTimeGreen:`
   and `Tridiagonalization::expand:` among them; `Matsubara:` is the
   axis and stays.

### Module names (2026-12-31)

The three files of the entries of the sampling methods carried the name
of their directory; they are named by their subject now, the entries
they hold unchanged. No path outside `thermal` named them.

| Module | Previous | Current |
| --- | --- | --- |
| `thermal` | `ftlm/ftlm.rs` | `ftlm/trace.rs`, the thermal trace by `ftlm` |
| `thermal` | `ltlm/ltlm.rs` | `ltlm/correction.rs`, the low-temperature correction by `ltlm` |
| `thermal` | `tpq/tpq.rs` | `tpq/canonical.rs`, the canonical ensemble by `canonical_tpq` |

### File names (2026-12-31)

Every file is named by its subject. The files whose name said
something else than what they hold are renamed; the four files that held
one function or one type for a single consumer are merged into the file
of that consumer. The items and the `crate::` paths of the public
interface do not change; the paths of the private modules do.

| Module | Previous | Current |
| --- | --- | --- |
| `impurity` | `spectrum.rs` | `full.rs`, the `FullSpectrumSolver` |
| `thermal` | `ftlm/plan.rs` | `ftlm/call.rs`, the inputs and the validation of an `ftlm` call |
| `realtime` | `correlator.rs` | `options.rs`, `TwoTimeOpts`, `TwoTimePair` and `TwoTimeStart` |
| `blocks` | `orbit2.rs` | `orbit2d.rs`, `Orbit2D`, `OrbitBasis2D` and `OrbitTables2D` |
| `blocks` | `block.rs` | `basis.rs`, `BlockBasis` and its checks |
| `spectral` | `links.rs` | `targets.rs`, the `Links` of `Targets`; `diagonalization/links.rs` keeps its name |
| `symmetry` | `build.rs` | `blocks.rs`, `build_blocks` |
| `thermal` | `ftlm/contribute.rs` | `ftlm/contribution.rs`, the `Contribution` of a start vector |
| `operators` | `normalize.rs` | `canonical.rs`, the canonical order |
| `symmetry` | `resolve.rs` | `resolution.rs`, the resolution inside the cut blocks |
| `assembly` | `memory.rs` | `bounds.rs`, the `StorageBounds` and the bytes of a preparation |
| `thermal` | `ltlm/types.rs`, `tpq/types.rs` | `ltlm/options.rs`, `tpq/options.rs`, as `ftlm/options.rs` |
| `thermal` | `initial.rs` | `ensemble.rs`, the `InitialEnsemble` |
| `atomic` | `table.rs` | `text.rs`, the `TEXT` of `table.txt` |
| `xray` | `angular.rs` | `multipole.rs`, the multipole operators; `atomic/angular.rs` keeps its name |
| `symmetry` | `reduced.rs` | `ladder.rs`, the blocks of the ladder operators of the fermion pairs |

 * `realtime/spectrum.rs`, the `FloquetSpectrum`, `spectrum`, `folded`
   and `floquet_error`, is in `realtime/floquet.rs`.
 * `realtime/projected.rs`, the `read` of the projected operators, is in
   `realtime/preparation.rs`, its only consumer.
 * `impurity/spectral.rs`, the `spectral` matrix of a retarded Green's
   function, is in `impurity/output.rs`, its only consumer.
 * `impurity/dispatch.rs`, `SolverMode` and `solve_impurity`, is in
   `impurity/solver.rs` with the `ImpuritySolver` protocol.

### Test helpers (2026-12-31)

A helper that two test modules need lives in `src/testing/`; a test
module does not define again what `testing` exports, and a helper of
one test module stays next to it. The helpers of `testing` that several
modules had rewritten are added, and the ones that were too narrow are
generalized:

| Helper | Change |
| --- | --- |
| `space::sector(space, k)` | was `sector_of_two(space)`, the sector of two particles |
| `space::hubbard_sites(n)`, `hubbard_site()` | the space of `n` Hubbard sites; `hubbard_site` is the one of a site |
| `space::whole_sector(space)` | the whole space as one sector |
| `blocks::whole_block(space)` | the whole space as one Fock block |
| `blocks::sharded_chain(sites, particles)` | was the 6-site chain with 1 to 4 particles |
| `space::mixed_with_boson(n_max, s2)` | was a boson of `n_max = 1` and a spin 1/2 |
| `operators::one`, `sminus`, `sz_pair`, `zeeman` | a single element, `S^-`, `S^z_i S^z_j`, the Zeeman term of a site |
| `operators::dense_lowest_with_vectors` | the `n_eigen` lowest eigenpairs, vectors included |
| `close::assert_lowest_with_vectors` | `assert_lowest` and the vectors equal up to a phase |
| `close::assert_columns_orthonormal` | `m^dag m` is the identity within a tolerance |
| `states::spectrum_of(h, space, blocks)`, `thermal_on(h, space, blocks, beta)` | the inputs explicit; `spectrum` and `thermal` take a `Model` and the Fock blocks |
| `states::rows_bytes(expr, space, sector)` | the bytes of the rows path, next to `table_bytes` |
| `symmetry::pairs_of(model, sites)`, `sectors_of_sz(space)` | the pairs of a Hubbard model, the non-empty sectors of `2 S^z` |
| `reference::random_unit`, `block_diagonal`, `defects`, `sambe_matrix` | a unit random vector, a block diagonal operator with a trapped subspace, the defects of an eigendecomposition, the matrix of the Floquet Hamiltonian in the Sambe space |
| `models::core_shell_atom(u, mu)`, `two_site_ring(u)` | the X-ray atom over a core shell, the ring of two Hubbard sites of the X-ray references |
| `fixtures::table(value)`, `text(value)`, `table_of(text)` | the table or the text of a value, the table of the text of a fixture |
| `fixtures::fixture!("name.toml")` | the table of `tests/fixtures/name.toml`, embedded at the compile time |

 * `whole_sector(space)` replaces `Sector::new(space, &[]).expect(..)`
   in the tests, `whole_block(space)` the one block of the whole space
   written as a list.
 * `number_operator(coef, a)` keeps its `usize`: every caller passes an
   index; the helpers that took a `FactorId` call it with `.index()`.
 * `assert_lowest_with_vectors` asserts what `assert_lowest` asserts,
   so the reported residual is checked against the true one within
   `1e-12` where the Lanczos test had `1e-14`.
 * The `assert_unitary` of `symmetry/su2.rs` stays local: it checks
   the squareness and uses `values_close`, not a tolerance.
 * The `pairs(sites)` of `symmetry/reversal.rs` stays local: it counts
   the modes by index, without a model.
 * The accessors of the dispatched blocks of `ftlm` are the `pub(super)`
   `dispatched` and `forget` of `thermal/ftlm/call.rs`, next to
   `DISPATCHED`, not helpers of `testing`.
