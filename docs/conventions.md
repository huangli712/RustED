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
  `Sector::from_states(space, states)` builds a sector from an explicit
  list of states of the space (a constrained space), sorted ascending;
  the empty list, a state twice and a state outside the bit layout are
  refused with `Error::InvalidInput`.
* `Sector::leaking(space, ops)` counts the pairs of a state of the
  sector and a target state outside of it that the sum of the `ops`
  maps onto each other at time zero: the applications of all the terms
  are summed per state and target state, the rounding carried along as
  for a transition table, and the pairs whose sum does not vanish are
  counted. Zero means that the operators map the sector into itself.
* The twice-spin charge `Charge::Sz2(z)` is `z = n_up - n_down` over the
  fermions plus `2m - s2` over the spin factors.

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
   the same way.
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
   `Csr::matvec` stays on one thread, and `Action::apply` hands the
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

A `BlockBasis::Projected` holds a `Projection` of a sector onto the
subspace of a symmetry: `from`, the projected sector, and a transform
`T` whose columns are the projected basis vectors in the Fock basis of
the sector. `T` is held as a dense matrix or as the data of the symmetry
it comes from, the orbits of a translation or the images of an
involution.

 * `Z2::projection(parity)` and `Translation::projection(momentum)` give
   the structured form, `Kind::Orbits` and `Kind::Images` of the crate;
   `Z2::dense_projection` and `Translation::dense_projection` are
   `projection(..)?.into_dense()`, the dense transform of the same
   matrix. `Z2::projection` gives the dense one, once the budget is
   checked, when a phase is not exactly `+1` or `-1`: a symmetry with
   imaginary phases projects dense. `Su2::projection`, `Projection::new`
   and `Projection::identity` give dense transforms.
 * `transform()` returns the dense matrix: the one held, or the one
   generated from the data the first time it is asked for and kept from
   then on; a clone generates it again. It panics when the matrix
   exceeds the dense budget of 2 GiB: such a projection is for the
   entries that act on its data. Inside the crate `materialize` returns
   `Error::CapacityExceeded` instead, before anything is allocated.
   `len`, `is_empty` and `from` generate nothing.
 * A projection is held in one of its forms: a dense transform, or the
   canonical data of a structured one, the orbits of a translation or
   the images of an involution, never the matrix. The constructor of the
   data checks it (the involution, the phases, the lengths, the order
   and the momentum, the period of every orbit, a position in one orbit
   at most) and the tables of the action are built on first use.
 * `build_blocks` returns structured projections for the blocks of the
   momenta alone or with the Fock methods (`Orbits`) and for those of
   the involution with the Fock methods (`Images`); the blocks of the
   point group, of `Su2` and of every mix of two symmetries are dense,
   and a sector a symmetry leaves stays a Fock block. An involution
   that leaves the sectors, the particle-hole transformation with the
   translation, keeps dense blocks.
 * A large block is built on its own: `Translation::new` or `Z2::new`
   once the sector, then `projection` for the one block wanted, dropped
   once used. `build_blocks` builds every block of its sectors, which
   on a sector of `1e7` states is the one thing not to do.
 * The two formulas. The lift of a vector `x` of the block is `u = T
   x`: `u[s] = T[s, a] x[a]` for a state `s` of the sector in the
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

## Masked thermal weights

`ThermalState::truncate(cutoff)` masks every eigenstate whose normalized
weight `w_n / Z_shift` lies below `cutoff`: its weight is set to exactly
zero and the state flags it, nothing else changes (no eigenstate is
removed, `emin`, `Z_shift`, the other weights and the diagonalization
stay, and so do the intermediate states and the energies of the
propagation). The returned `TruncatedThermal { state, omitted }` reports
`omitted`, the sum of the masked weights over the `Z_shift` before the
masking. A cutoff of zero masks nothing and the evaluations are then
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
  `AnomalousGreen::tau`, `Susceptibility::tau`, `MultiTime::tau`,
  `TwoParticle::tau`, the chains of the three-point functions) mask the
  actual origin of the trace alone: a chain carries the masked weight
  of its origin, its propagation exponents are unchanged, and a chain
  whose origin is masked is left out as a whole. This is the trace over
  the unmasked states, `(1/Z) sum_{m unmasked} w_m <m|O(t_1) ... |m>`;
  the difference to the untruncated function is bounded by `omitted`
  times the largest value the kernel `<m|O(t_1) ... |m>` takes on a
  masked state, which is not small near a corner of the time cube when
  a masked state lies above an occupied one.
* The Matsubara transforms (`LehmannTerms::imfreq`, `AnomalousGreen::imfreq`,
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

## Retarded response

`response(state, a, b)` builds the retarded response `<<A; B>>^R` of two
operators of the same parity, every term alike, `A` evolving in time and
coming first, the order of `susceptibility`:

* `<<A; B>>^R(w) = sum_{mn} (p_m - xi p_n) <m|A|n><n|B|m> /
  (w - (E_n - E_m) + i eta)`, the commutator `xi = 1` for an even pair,
  the anticommutator `xi = -1` for an odd one: `-i` times the Fourier
  transform of `<[A(t), B]>` or `<{A(t), B}>` over the positive times,
  the negative of the Kubo susceptibility of an even pair. The poles sit
  at `E_n - E_m`. With `A = c_a` and `B = c^dag_a` it is the retarded
  Green's function behind `SingleParticleGreen::spectral_function`.
* `Response::spectral_function` is `- Im <<A; B>>^R(w + i eta) / pi`; its
  integral is the anticommutator `<{A, B}>` for an odd pair, the real
  part of the commutator `<[A, B]>` for an even one, zero for a
  Hermitian pair, whose two lines weigh the same.
* `Response::absorption` is `sum_{mn} p_m |<n|B|m>|^2 L(w - (E_n - E_m))`
  and `Response::emission` is
  `sum_{mn} p_n |<n|B|m>|^2 L(w + (E_n - E_m))`, over the pairs of
  blocks `A` links, defined by `B` alone: what the state `m` absorbs
  in reaching `n` through `B`, what the state `n` gives off in falling
  to `m` through `B`. `L` is a Lorentzian of half width `eta`,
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
* The first order is minus the retarded response of `response`:
  `response(thermal, b, a)` gives `<<B; A>>^R(t) = -i <[B(t), A]>` for
  `t > 0`, and `R^{(1)}(g) = i <[B(g), A]>`. Under the drive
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
`crystal_field`, `CoulombTensor`, `coulomb_expr`) follow the conventions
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
* `angular_momentum(l)` returns `(L_z, L_+, L_-)` of the orbitals
  alone, in the real basis; the three operators obey
  `[L_z, L_+-] = +- L_+-` and `L^2 = l (l + 1)`.
* `spin_orbit(l, zeta)` is `zeta [L_z S_z + (L_+ S_- + L_- S_+) / 2]`
  in the spin orbitals `2 a + s`: the levels are `-(l + 1) zeta / 2`
  (`j = l - 1 / 2`, `2l`-fold) and `l zeta / 2` (`j = l + 1 / 2`,
  `2l + 2`-fold); it is `atom_hsoc(case, soc)` of `EDRIXS` for the
  `p`, `d` and `f` shells. Its projection onto `zx`, `zy`, `xy` is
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
  and Kamimura, with the threefold axis along `[111]` of the cubic axes
  and the mirror plane through `x`: the diagonal of `t_2g` is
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
  `U_{ijkl} = <ij| V |kl>` of `order` spin orbitals, real and with the
  symmetries `U_{ijkl} = U_{jilk} = U_{klij} = U_{lkji}`; the
  interaction is `coulomb_expr`, `1 / 2 sum U_{ijkl} c_i^dag c_j^dag c_l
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
  `get_umat_kanamori(norb, U, J)`, is `CoulombTensor::kanamori(norb / 2,
  U, U - 2 J, J)`; it fills the ordered index pairs only, so the two are
  compared through their two-electron Hamiltonians. The two-electron
  states of `EDRIXS` are the occupation lists of its spin orbitals with
  the same Jordan-Wigner sign as `RustED`, mode 0 the lowest bit.

## Atomic data

`atom_data(element, key)`, `edge_data`, `edge_data_all`, `atomic_elements`
and `atom_keys` (`src/atomic/data.rs`) read the atomic data of EDRIXS
built into the crate: the table of `src/atomic/table.txt`, embedded as
`TEXT` by `src/atomic/table.rs`, parsed at the first call and kept, 62
elements, 11,876 configurations and 1,411 edges. The
numbers are those
of the Cowan code (`rcn31`), relativistic Hartree-Fock values of the
free ions in eV, as EDRIXS 0.4.0 holds them in
`edrixs/atom_data/<Symbol>.json`
(https://github.com/anx_vm/edrixs), a free software under
GPL-3.0-or-later as RustED is. The header of `src/atomic/table.rs`
tells the source, the license, the format of the table and the check.

 * A configuration key names one to three shells, `3d8`, `3d9_2p5` or
   `3d0_4p1_2p5`, a shell being written `n l^N`. `ElementShells`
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
   it, the `gamma_c` of EDRIXS. Two edges of the files, `O45` of `U`
   and of `Pu`, hold two energies and one width: the table keeps them
   as they are, and `edge_data_all` refuses them, no line of theirs
   being given.
 * The flat `slater` list follows `slater_integrals_name` of
   `edrixs/utils.py`: one shell `[F_11]`, two shells `[F_11, F_12,
   G_12, F_22]`, three shells `[F_11, F_12, G_12, F_22, F_13, G_13,
   F_23, G_23, F_33]`. `F_aa` is `F^k` for `k = 0, 2, ..., 2 l_a`;
   `F_ab` for `a < b` is `F^k` for `k = 0, 2, ..., 2 min(l_a, l_b)`;
   `G_ab` is `G^k` for `k = |l_a - l_b|, |l_a - l_b| + 2, ..., l_a +
   l_b`, as many of either. The file holds a prefix, which the zeros
   EDRIXS pads on the right complete: `Ni 3d8_2p5` has seven numbers
   of the nine, `F_22 = [0, 0]` being the rest.
 * `ElementShells::shells()` cuts the list into the `SlaterShells` of "Atomic
   shells" by the rule above; a list longer than the full one, or a
   number of shells out of one to three, gives `Error::InvalidInput`.
   `coulomb(scale)` multiplies the `F^k` of `k >= 2` and every `G^k` by
   the scale and leaves the `F^0`, which a model fixes otherwise and
   `with_f0` sets, one a shell, on the list completed to its full
   length. `zeta` scales the spin-orbit couplings. The table holds
   neither a scale nor a default of `U`.
 * An element, a configuration or an edge the table does not hold gives
   `Error::InvalidInput`. `atomic_elements()` gives the symbols in the order
   of the alphabet and `atom_keys(element)` the configurations of an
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
to the real ones by the unitary change `real_basis_transform(l)`, the
matrix `t` of `Y_{l,m} = sum_mu t[mu][a] Y_l^mu` that `to_real`
applies. For the `f` shell and the spin 1/2 `T^dag spin_orbit T` is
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

`cubic_f_wybourne(b4, b6)` is the cubic field of an `f` shell, `B^4_0 = b4`,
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
field is `tests/fixtures/cf_f.json`, the numerical integral over the
sphere of ten fields of complex `B^k_q`; the formula of the three
symbols is that integral within `1e-14` by exact arithmetic.

## Wannier90 hoppings

`WannierHr` reads the `seedname_hr.dat` files of Wannier90 and nothing
else: a comment line, `num_wann`, `nrpts`, the `nrpts` degeneracies by
lines of at most 15, then `nrpts * num_wann^2` entries
`Rx Ry Rz i j Re Im` with `i` and `j` from 1 to `num_wann`. The hopping
`H_ij(R) = <0 i| H |R j>` is stored as read, the degeneracy of a lattice
vector apart from it. `wannier_hr_to_expr` folds the hoppings onto a supercell:
`H_{(c,i),(c',j)} = sum_R weights(R) H_ij(R) / deg(R)` over the lattice
vectors with `c + R = c'` modulo the number of cells; the degeneracies
are divided out there and the `weights` carry the phases of a Bloch sum.

## X-ray spectroscopy

The core orbitals and the valence orbitals are ordinary fermionic modes
of one `Space`; a core hole is one electron less in the core shell.

* `Sector::from_occupations(space, groups)` is the sector in which
  every group of modes holds its number of fermions: the groups must
  cover the modes of a purely fermionic space exactly once. The size
  is the product of the binomial coefficients, counted and charged to
  the budget before anything is allocated; the states are enumerated
  group by group through the next combination, never filtered out of
  the whole space.
* `spectroscopy_sectors(space, h_initial, h_hole, transition,
  valence_occupations)` gives the sectors without a core hole, the
  initial and the final states, and those with one core hole, the
  intermediate states. The first are the valence `valence_occupations`
  over a full core shell. The absorption operator moves an electron
  from the core shell to the valence orbitals, so an intermediate state
  has one valence electron more: every valence group that holds a
  reachable valence orbital and is not full gives a sector with one
  electron more there and one less in the core shell. `h_initial` must
  close on the sector without a core hole and `h_hole` on the sectors
  with one (`Sector::leaking` is zero), or the request is refused naming
  the Hamiltonian; the sectors with a core hole that `h_hole` couples
  are merged into one closed block. The absolute energy of the core
  level enters a spectrum once, as the `edge` added to the energies of
  the intermediate states.
* `Diagonalized::cross(other, d, from, t)` gives the blocks of `other`
  the operator `d` connects the block `from` of the spectrum to, with
  `V_q^dag T_q^dag D T_p V_p` between their eigenstates; the two spectra
  come from the same space and `d` must map every state of the block
  `from` into the blocks of `other`.
* A `Transition` names two complete shells of `4 l + 2` spin orbitals
  `2 a + s`, the orbitals in the order of `EDRIXS` (see *Atomic
  shells*); the angular momentum follows from the number of the modes.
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
  An unanalyzed polarization sums the intensities of its channels.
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
  half width `gamma`: `xas_lanczos` broadens Lorentzian alone, the line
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
* `CoulombTensor::from_shells` indexes its Gaunt coefficients by the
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
  hundred points of `tests/fixtures/lineshape.json`, the lower half
  plane by `w(z) = 2 e^{-z^2} - w(-z)`. The profile tends to the
  Gaussian as `gamma -> 0` and to the Lorentzian as `sigma -> 0`, and is
  of unit integral within `1e-4`. The response of
  `src/correlation/response.rs`, `xas`, `rixs`, `rixs_lanczos` and
  `rixs_transient` take it; `xas_lanczos` and `xas_transient` broaden
  Lorentzian alone, their amplitude carrying the resolvent at the width
  of the broadening.
* `XasOpts` and `RixsOpts` hold a `width`. `LineWidth::Constant` gives
  every line the width of the broadening; `LineWidth::Table` holds pairs
  `(energy, half width)` and makes every line a Lorentzian of the half
  width interpolated linearly between the points at the position of the
  line, the photon energy of the absorption or the energy loss of the
  scattering, and held at the ends of the table. The table goes with
  `Broadening::Lorentzian` alone; it is not empty, its energies are
  finite and ascend strictly and its half widths are finite and
  positive. The half width `gamma_h` of the core hole stays. The method
  `width` of the two types sets it; `xas_lanczos` and `xas_transient`
  refuse a table.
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
* Core-level photoemission. `xps` of `src/spectroscopy/xps.rs` is
  `I(Omega) = sum_c sum_n p_n sum_f |<f| c |n>|^2 L(Omega - edge -
  E_f + E_n)`: `cores` holds one removal `c` per channel, an operator
  of one annihilation alone, the channels adding incoherently, a spin
  sum being two channels of the caller; `final_spectrum` is
  diagonalized on the states of one core electron fewer, of the same
  space. `XpsOpts { omega, edge, cutoff, broadening }` takes every
  `Broadening`, every line of the width of the broadening; `cutoff`
  lies in `[0, 1)`, and the messages begin with `xps:`. The lines
  come from `collect` of `src/spectroscopy/common.rs`, the collector of
  the absorption too, `(edge + E_f - E_m, p_m |<f| D |m>|^2)` over
  the initial states of a population not below the cutoff. The
  integral of the spectrum is the thermal occupation of the removed
  electrons, the channels summed. The spectra and the lines are those
  of `ref_xps.py` within `1e-10`.
* Vibronic spectra. `xas_vibronic` of `src/spectroscopy/vibronic.rs`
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

The Wigner transform (`src/realtime/wigner.rs`) samples the central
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

The out-of-time-order correlator `OperatorEvolution::otoc(w, v)`
(`src/realtime/otoc.rs`) is `F(t_n) = Tr[rho0 W^dag(t_n) V W(t_n) V]` with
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

The mixed branches `OperatorEvolution::greens_mixed` and
`OperatorEvolution::greens_mixed_transpose` (`src/realtime/evolution.rs`) are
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

The Floquet spectrum `floquet` (`src/realtime/floquet.rs`) takes the
one-period propagator `U(T, 0)` of a driven Hamiltonian by the midpoint
rule of `drive`, `period / dt` a whole number, the step `k` assembled at
`t_k`: the propagators are accumulated block by block while every step
keeps the blocks (`cumulative` in `src/realtime/evolution.rs`). Only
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

## Partial thermal spectra

The thermal enumeration `diagonalize_thermal`
(`src/diagonalization/partial.rs`) keeps the states of the blocks in
ascending order, each one the lowest state in the orthogonal complement of
the ones kept before. The Lanczos search `deflated` of
`src/iterative/lanczos.rs` takes a list of orthonormal vectors to deflate:
it makes its start vector, every Krylov vector and every fresh direction
of a restart orthogonal to them, and counts the limit of the iterations,
the completeness and the restarts in the effective dimension, the
dimension less the number of the vectors; the operator stays the original
one, and without the list the run is the one of `lanczos`. The residual of
every kept pair is the true one, against the product of the block as
`Operator action` gives it. The search is the Lanczos one or the block
Davidson one of `opts.method`, under the budgets of `Krylov budgets and
thick restart`.

A probe of the lowest state `E_p^0` of every block gives `E_ref`, their
minimum. A block is skipped as a whole when
`D_p e^{-beta (E_p^0 - E_ref)}` is at most `cutoff Z_K`, `Z_K` the shifted
partition function of the states kept so far, and the enumeration ends
when the omitted weight is at most `cutoff Z_K`: `(D_p - k_p) e^{-beta
(E_p,last - E_ref)}` in the block under enumeration, the whole weight of
the blocks not entered. The weight of a block is one exponential, so that
it does not underflow before its states one by one do. The first state of
an entered block is always kept, the other ones count against
`max_states`; the blocks are taken in the order they are listed, and the
blocks without a kept state are reported with the lowest eigenvalue of
their probe. Every state of normalized weight above `cutoff` is then
kept and the omitted weight is at most `bound Z_K`, `bound = sum_p b_p /
Z_K`: a conditional estimate, since a state orthogonal to the starts of
the searches is not found when a search ends before the space is
complete, and no start can be given. `PartialThermalState::expectation` changes
by at most `2 max_n |<n|O|n>| bound / (1 + bound)` against the full
thermal average.

## Dense Hermitian eigendecomposition

`eigh(a)` is `A = V diag(w) V^dag` of a Hermitian matrix: the eigenvalues
in ascending order and the unitary of the eigenvectors. Cyclic Jacobi
sweeps up to the order 3, Householder reduction to a tridiagonal matrix
and implicit QL iterations with shifts above, a routing measured by
`benches/eigh_threshold.rs`; under the feature `parallel` the rows of
the reduction are shared among the threads, the results those of one
thread bit for bit. `eigh_jacobi` and `eigh_householder` take one path
whatever the order, `eigh_with_budget` the budget in place of the
default 2 GiB.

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
the vectors the solver holds at one time (`DENSE_BUDGET`, 2 GiB, by
default); `max_iter`, the largest Krylov dimension of a pass; and
`max_restarts`, the largest number of thick restarts of a pass (`1000`
by default). A vector over a space of `dim` states is `16 dim` bytes.

 * The capacity is the number of vectors the budget holds. A basis of
   `max_iter` vectors is kept whole, with the `n_eigen` Ritz vectors and
   three working ones, when `max_iter + n_eigen + 3` fits: the search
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
with `method: EigenMethod::Davidson` and tunes it with `block`, the
number of correction vectors of a round (`DEFAULT_BLOCK`, `1`, by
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
   subspace holds at most `max_iter` vectors when the budget holds
   them; otherwise it restarts once full, keeping `k(m)` Ritz vectors
   through temporary slots, at most `max_restarts` times.
 * `iterations` counts the products of both passes, as for the Lanczos
   method; a search that restarted is verified by a second one within
   the same budget less its result vectors (`Krylov budgets and thick
   restart`).

## Finite-temperature Lanczos

`ftlm` (`src/stochastic/ftlm/entry.rs`) estimates the traces `Tr[O e^{-beta H}]`
over `R_p` start vectors of every block,
`(D_p / R_p) sum_r <r| O e^{-beta H} |r>`: the vectors uniform on the
unit sphere from a pseudo-random generator of the seed (`Start::Random`),
or the `D_p` unit basis vectors (`Start::Basis`, no sampling error). The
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
and the denominator of the `PartialThermalState` the thresholds come from: a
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
 * The free path, `Tridiagonal` and `tridiagonalize_free`, runs the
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

`Lattice` (`src/models/lattice.rs`) describes a lattice of `cells` cells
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

The builders of `src/models/hubbard.rs`, `src/models/exchange.rs` and
`src/models/kondo.rs` take a lattice and parameters by shells of
distance, `Hopping { t, flux }` and `Exchange { j, delta, dm, field }`;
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
   field `field sum_i S_i^z`, the convention of `heisenberg_model`: the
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

The Lanczos recurrences of `src/iterative/krylov.rs` come in two forms, as
"Partial thermal spectra" and "FTLM without a stored basis" tell: the
stored basis `Krylov` and the basis-free `Tridiagonal`.

 * `Krylov::eigen()` is the eigendecomposition of the Jacobi matrix,
   taken once and kept: the values ascending, the eigenvectors by
   columns. `exp_minus`, `resolvents` and `spectral_measure` go through
   it, `basis()` gives the stored basis and `expand(coordinates)` the
   vector `sum_k coordinates[k] q_k` of that basis. The accessors
   changed none of the numbers: the outputs on three fixed inputs were
   the same bit for bit before and after.
 * `Tridiagonal::eigen()` is kept the same way; `alphas`, `betas`,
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
   orthonormal, and neither `Krylov` nor `Tridiagonal` keeps a copy of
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

`resolvent(dim, matvec, b, zs, opts)` (`src/iterative/resolvent.rs`) gives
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

## Two-dimensional translations

`Translation2D::new(space, sector, x, y)` (`src/symmetry/
translation2d.rs`) is the counterpart of `Translation` for the two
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
   `Kind::Orbits2` and `dense_projection` its dense form.
 * On the block the operator acts as on the momentum blocks of
   `Translation`, through `Action::Orbits2`: a vector is lifted by
   scattering the coefficient of a state into the column of its orbit,
   the operator of the sector acts, and the result is restricted by
   gathering `conj(coefficient) z` over the members of an orbit. The
   lookup tables take twenty bytes a state and a clone does not copy
   them: the basis holds the orders, the momentum and the orbits, with
   their members, their labels and their stabilizers, and
   `Orbit2Basis::new` checks that the momentum holds every orbit before
   the tables are built.
 * `build_blocks` gives no block of two translations: the block is built
   from the translations and given to the calls in a list.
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
   0)` is refused. `check` and `kramers_partners` compare the `space`
   handed to them with the one of the reversal, two lattices of the same
   sites sharing one space, the flux not being part of it.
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
 * `kramers_partners(space, h, diagonalized, block, tr, tolerance)` is
   for a Fock block on the sector of the reversal only: for every
   eigenvector `v` of the block the partner `T v` is a unit vector
   (`1e-12`), orthogonal to `v` when `T^2 = -1`, and
   `(H - E) T v` lies below `tolerance (1 + |E|)`; `KramersPartners { partners }`
   gives them in the order of the eigenvalues. The overlap `<v | T v>`
   is zero beyond the rounding by the antiunitarity alone.
 * On the `4 x 3` torus the `(2, 2)` sector of the Hubbard model, 4,356
   states, passes under the flux `0.5`, six flux quanta, with a
   deviation of `2e-15` (`tests/scale_phase2.rs`); under the flux `0.25`
   the check refuses it.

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

## Low-temperature Lanczos correction

`ltlm` (`src/stochastic/ltlm/entry.rs`) splits the states of a block `b` of
`D_b` states in two: the `M_b` low states `|b k>`, enumerated once at the
largest inverse temperature by `diagonalize_thermal` with
`LtlmOpts.cutoff`, `LtlmOpts.max_states` and `LtlmOpts.lanczos`, and the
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
 * `Ltlm` holds the enumeration (`low`, the `PartialThermalState`, `None` for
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
 * A shard in `LtlmOpts.lanczos` is refused when the low states are
   enumerated, since the enumeration couples the blocks through `E_ref`
   and its rules: a shard of it is no piece of the whole. An observable
   that is not Hermitian on a block or leaves it is refused with
   `Error::InvalidInput`, the cause in the message.

## Canonical thermal pure quantum states

`canonical_tpq` (`src/stochastic/tpq/entry.rs`) estimates the traces over the
states of a block `b` of `D_b` states from `R_b` start vectors `|b r>`,
as `D_b / R_b` times their sum: Gaussian ones (`Start::Random`), or the
`D_b` unit vectors of the block (`Start::Basis`), whose sums are the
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
 * `Tpq` gives `F = E_0 - ln Z / beta`, `S = ln Z + beta (U - E_0)` and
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
 * With `Start::Random` the standard errors are the stratified Jackknife
   of `ltlm`, and `SampleEstimate.error` is the sampling error alone: by the
   typicality of a random state the error of the energy of `R` start
   vectors is about `sqrt(Tr((H - U)^2 A^2) / (R Z^2))`,
   `A = e^{-beta (H - E_0)}`. On the sector of spin projection zero of
   the chain of ten sites at `beta = 2` that is `0.14` for `R = 4`, the
   thermal state spanning an effective dimension of `6.8`: more start
   vectors are needed than at a higher temperature or in a larger block.
   With `Start::Basis` the errors are zero.

## Shards

A `Shard` names one of `count` parts of a call, `Shard::index` and
`Shard::count` reading them: the fields are private and `Shard::new`,
which refuses `count == 0` and `index >= count`, is the only way to build
one, no entry checking a shard again. `holds(i)` is `i % count == index`,
and `Shard::whole()` is the one shard that holds
everything. A call cut into shards gives the result of the whole call,
bit for bit, once its parts are put together. Since 2026-12-21 `Shard`
is `fir::parallel::Shard`, imported from Fir as `Complex` is (`Shard`
stood at `rusted::shard` before), and `Shard::new` refuses by a panic,
an `Error::InvalidInput` before.

 * By block, through `EigensolverOpts.shard`. `diagonalize_lowest`
   processes the blocks at the positions `b` of the complete list with
   `b % count == index`, each one as the call without shards does.
   `diagonalize_thermal` enumerates the blocks of the shard alone, with
   their positions in the complete list (the seeds of their start
   vectors come from them), its arrays counted in the order of the
   shard, `skipped` pointing into the blocks returned and `emin` the
   lowest eigenvalue of the shard. A shard without a block gives a
   spectrum without blocks, and the thermal enumeration of a shard
   whose blocks are all empty is refused as that of empty blocks.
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
   not one of its own shard, a start vector of a block missing (the
   message names every block and the numbers missing) or met twice,
   traces without a row of `3 + observables` finite numbers per inverse
   temperature, and no start vector at all. That the parts come of one
   Hamiltonian, one set of observables and one seed is for the caller
   to make sure of. The rows of the reduction are held within the dense
   budget.
 * A shard judges its transition tables as the call without shards
   would at the same point: a table is taken only if the whole call
   would still take it there, so that the parts merge into the whole
   bit for bit. `ftlm` keeps its own loop over the blocks, through the
   body `ftlm_part` uses, and does not go through a part itself.
 * `ftlm_tail` is not sharded.

## Dynamical correlation functions

The engine of the continued fraction, in `src/krylov/`, gives
the spectra of two operators `a` and `b`, the Fourier transform of the
correlation `<a(t) b^dag>`, on a grid of frequencies, every line
broadened by the Lorentzian of a half width `broadening` and of unit
integral; `Dynamics { omega, value, error, norm }` holds the spectrum,
its standard error and its integral. Every entry has its own options:
`DynamicsZeroOpts` for `dynamics_zero`, with `krylov`, `broadening`,
`terminator`, `budget` and `lanczos`; `DynamicsLowOpts` for
`dynamics_low`, the same with `cutoff` and `max_states`; and
`DynamicsThermalOpts` for `dynamics_thermal`, with `krylov`,
`broadening`, `samples`, `seed` and `budget`. All bound the Krylov
space an operator is applied in by `krylov`, the dimension of the block
at most, and the memory by `budget`, as `FtlmOpts::budget` does; the
first two name the `terminator` of a diagonal spectrum, `Open` or
`SquareRoot`, and carry the options of the Lanczos searches in
`lanczos`.

 * `dynamics_zero(h, space, blocks, a, b, omega, opts)`: the states of
   the ground level, by `diagonalize_lowest` and `ground_level`, each
   with the weight `1 / g`. With `b` unset the spectrum of `a^dag a`,
   Hermitian or not, comes from the spectral measure of the Krylov space
   of `a |n>`, the energies those of `H`; with `b` set the cross spectrum
   comes from the resolvent between `b^dag |n>` and `a |n>` across the
   real axis. The integral of a diagonal spectrum is the norm of
   `a |n>`.
 * `dynamics_low(.., betas, ..)`: the states kept by
   `diagonalize_thermal` at the largest inverse temperature, the
   populations over the kept subspace alone, as `ltlm` counts them, and
   the energies of the lines those of `H`.
 * `dynamics_thermal(.., betas, a, omega, opts)`: the form of the
   finite-temperature Lanczos method, on stored bases. A start vector
   gives the basis of `|r>` and that of `a |r>` in the block `a` maps
   its block into, and the overlap matrix `M = Q~^dag a Q`; the
   numerator of a line carries `e^{-beta (eps_i - s_r)} <r|i> <i|a^dag
   a|r>` over the Ritz states, the amplitude `<r|i>` once, and the
   denominator `|<r|i>|^2` times the Boltzmann factor.
   `dynamics_thermal_part(.., shard)` handles the pairs `(block, start
   vector)` the shard holds and `dynamics_merge` makes the checks of
   `ftlm_merge` and the reduction of the whole call; the errors are the
   stratified Jackknife of `ltlm`.
 * Where an operator maps a block: `Sector::leaking` tells the operators
   mapping the block into itself; otherwise the blocks are tried in
   ascending order of their sectors with `Expr::transitions`, the first
   holding the whole image being the target, an empty table meaning a
   jump to nothing. A target block not among the `blocks` gives
   `Error::InvalidInput`; a vector that is zero adds nothing.
 * In a cross spectrum the resolvent is not taken once a frequency: the
   other image is projected onto the Krylov basis once and the resolvent
   is evaluated with the eigendecomposition of the Jacobi matrix, the
   same Galerkin solution without a vector of the block a frequency.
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

`conductivity` (`src/spectra/transport.rs`) gives the optical
conductivity of a lattice from its current `J = dH / dA` and the kinetic
energy of its bonds `tau = d^2H / dA^2`, the two `lattice_current` and
`bond_kinetic` of `models` give under the Peierls substitution, in units
`hbar = e = k_B = 1` and for the volume `Lattice::volume()`. The regular
part is made of unbroadened lines `(Delta, w)`, gathered in
`Transport::lines` in ascending order of the position and broadened into
`sigma_reg` by the Lorentzian of the half width `TransportOpts::broadening`.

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
   `Drude::regular = D_opt - D_deg` and
   `D_deg = beta / (2 V) sum_n p_n |P_{E_n} J|n>|^2`, the projection on
   the kept states degenerate with `n`: a diagnostic of the temperature,
   zero at zero temperature, taking no part in the sum rule.
 * The sum rule `2 pi D_opt + sum_lines w = pi <tau> / V` holds on the
   unbroadened lines: `Transport::sum_rule` is the right side and
   `Transport::residual` what the two sides miss each other, which the
   Krylov approximation of the transitions to the states left out and a
   degenerate multiplet cut by the limit on the low states make
   non-zero.
 * The transitions to the states left out come from the Krylov spectral
   measure of the image of `J` off the kept states, of at most
   `TransportOpts::krylov` vectors, kept orthogonal to them. An
   image that vanishes to the rounding gives none: it is told from the
   scale of the current on eight basis vectors of the block.
 * `J` and `tau` must be Hermitian and map every block into itself;
   otherwise `Error::InvalidInput`, as for a volume, a degeneracy or a
   width that is not finite and positive and for an inverse temperature
   that is not finite and positive.
 * `spin_scattering` and `density_scattering` build the operators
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

## Bath symmetries

The tools of `src/bath/symmetry.rs` act on the star bath as levels
`(eps_k, W_k)`, the input of `MatrixBath::from_star`. The orbitals of the
weights are the fermionic modes of the impurity, the spin-up orbital `2 a`
before the spin-down orbital `2 a + 1` of every site `a`.

`BathGroupAction` gives the generators of the symmetry group: `SpinFlip`, a
rotation by `pi` about `S^x`, the signed permutation `P` with
`P[i, i ^ 1] = (-1)^i`; `ParticleHole { mu, orbitals }`, the element
`(eps, W) -> (2 mu - eps, P W^T P^dag)` in the representation of the
signed permutation `P`, the plain particle-hole for the identity;
`Orbitals(P)`, `(eps, W) -> (eps, P W P^dag)`; and `Composite`, the
group the actions generate. A signed permutation takes the orbital `i` to
`signs[i]` times the orbital `targets[i]`, its matrix `P` with
`P[i, targets[i]] = signs[i]`.

* `symmetrize_bath(levels, action)` averages over the whole finite group, the
  closure of the generators: every level under every element, the images
  sharing the level they land on, `1 / |G|` each, the output ascending in
  the energies with the levels of one energy merged. Averaging with a
  generator alone, `1 / 2 (W + P W P^dag)`, leaves the other elements out
  for a group of more than two elements: the three-cycle of three
  orbitals gives the circulant of the cyclic diagonals, the six
  permutations a weight of one diagonal and one off-diagonal entry. A
  missing particle-hole partner is a level of the output at the weight
  its partner's image brings. Symmetrizing an averaged bath gives it
  back; the weights stay Hermitian and positive semidefinite.
* The particle-hole image carries the transpose: for a Hermitian weight
  `W^T = W*`, not `W` itself. In the space of the hybridization function
  the element reads `Delta(z) -> -P Delta(2 mu - z)^T P^dag`, the sign
  that of the pole `1 / (z - (2 mu - eps))`.
* `break_bath_symmetry(levels, field, amplitude)` grows the weight of every
  level by `amplitude F F^dag`, the energies untouched: the weights stay
  positive semidefinite, `amplitude = 0` is the identity and a negative
  or non-finite amplitude is refused. What is broken is decided by the
  field alone; the symmetrization afterwards keeps the symmetric part of
  the increment, it does not restore the bath of before.

## Superconducting impurity

`solve_sc_impurity` of `src/solver/superconducting.rs` solves the
problem that `ScImpurityInput` describes on the finite-temperature full
spectrum:
`normal`, an `ImpurityInput`; `anomalous`, the anomalous hybridization
`Delta_s,ab(i w_n)` with one matrix per Matsubara index of the normal
problem; and `bath`, a `ScBath`. The solver runs in `SolverMode::FullSpectrum`
and takes the Matsubara data only.

* The Nambu spinor is `Psi = (c_1, ..., c_n, c_1^dag, ..., c_n^dag)` over
  the impurity modes in the order of `normal.modes`.
  `ScImpurityOutput::g_nambu_iw` holds `G_N(i w_n) = -<T Psi Psi^dag>` in
  the blocks `[[G, F], [F^dag, G~]]`: `G` from `lehmann_single`, `F` from
  `anomalous_single`, the blocks of the holes `G~ = -G*` and `F^dag = -F*`,
  the entrywise conjugates without a transpose.
* `ScBath::Given(levels)` is a star bath in that spinor, the levels of
  `src/bath/nambu/star.rs`: positive energies ascending, every residue a
  Hermitian positive semidefinite matrix of order `2 n`. Its
  hybridization function is
  `Delta_N(z) = sum_k R_k / (z - eps_k) + tau_x R_k^T tau_x / (z + eps_k)`,
  `tau_x` the exchange of a mode with its conjugate, the transpose that
  of the particle-hole image. A residue of rank `r` gives `r` bath
  fermions, one per coupling vector `t` of `R = sum t t^dag`,
  `H > eps b^dag b + Psi^dag t b + h.c.`; an eigenvalue below `1e-14`
  times the largest one gives none. A level of zero energy is admitted
  as any other: the zero level of the normal path enters as
  `diag(W, 0)`.
* The cost grows with the ranks of the residues: a level of rank `r`
  gives `r` bath fermions, the space of the diagonalization
  `2^(n + sum r_k)` states, cut by the parity. The residues of a
  superconducting fit are of full rank as a rule, `2 n` each: the
  anomalous weight of a single fermion is the geometric mean of its
  weights on the particles and on the holes, a small anomalous part
  needs several. One orbital with three fitted levels is then fourteen
  modes, `8192` states per sector, and the diagonalization reaches the
  memory budget of `DiagOpts`; one level, six modes, is what the loop
  of the tests affords.
* The Hamiltonian is `normal.h_int`, `- mu N` and the bath. A term of
  `h_int` that changes the fermion number must be the pairing of two
  impurity modes, `1/2 sum_ij Delta_ij c_i^dag c_j^dag` with its
  conjugate; anything else is refused. The Fock space is cut on the
  sectors the whole Hamiltonian keeps, the particle numbers when no term
  changes them, the parity otherwise.
* Without interaction `G_N` is the inverse of the BdG matrix,
  `(i w + mu tau_z - [[h, Delta], [-Delta*, -h^T]]) G_N = 1`: `h` the
  one-body part of `h_int` without `- mu N`, `Delta*` the entrywise
  conjugate.
* `Sigma_N(i w_n) = (i w_n + mu tau_z - Delta_N) - G_N^{-1}` with the
  hybridization function of the bath actually used, the convention of
  `ImpurityOutput::sigma_iw`: the one-body terms of the impurity are
  part of the self-energy. `normal.g_iw` and `normal.sigma_iw` are the
  particle blocks of the two functions, `normal.occupations` and
  `normal.g_omega` with `normal.a_omega` those of the impurity modes. On
  this path `normal.baths` is empty, `normal.matrix_bath` is `None` and
  `normal.sigma_omega` is empty, the Nambu function on the real axis is
  not built. The bath used and the largest deviation of its
  hybridization function from the data are returned by `bath()` and
  `bath_residual()`.
* An impurity without an anomalous part, in the data, in `h_int` and in
  the bath given directly, takes the normal path of `FullSpectrumSolver`:
  `ScBath::Given` on the star its residues stand for, `(eps, diag(P, H))`
  the levels `(eps, P)` and `(-eps, H^T)`, at zero energy `P + H^T`;
  `ScBath::Fitted` on the bath method of the normal input. `normal` is
  then what `solve_impurity` returns, bit for bit, the Nambu functions
  `[[G, 0], [0, -G*]]`, and `bath_residual()` the residual of that
  discretization.
* `ScBath::Fitted` fits the bath to the data. The number of its levels
  is the `poles` of `BathMethod::Fitted` of the normal input, at least
  one, the settings `BathFitOpts` of the normal input. The objective is
  the squared Frobenius distance of the two upper blocks of the model,
  `Delta` and `Delta_s`, to the data on every Matsubara point, relative
  to the largest entry of the data, without a weight and without a
  constraint on the moments; the blocks of the holes are the model's
  own. The particle-hole identity relates them to the upper blocks at
  the opposite index `-i w_n`, so `[[Delta, Delta_s], [-Delta_s^dag,
  -Delta^dag]]` is the function of the bath for real residues only,
  while the upper blocks of the data fix the bath, its blocks of the
  holes included. The model is linear in the residues, `R_k = [[P_k,
  Q_k], [Q_k^dag, H_k]]` with `P_k` and `H_k` Hermitian, and the fit
  runs in two stages.
  - The energies alone move, by the Levenberg-Marquardt method as their
    logarithms, the residues being the least squares ones at every
    energy: the entries of the data are solved per kind, the pair
    `(a, b)` with `(b, a)` of the normal block giving `P_k[a, b]` on
    the pole and `H_k[b, a]` on the opposite one, a diagonal entry
    `P_k[a, a]` and `H_k[a, a]`, a pair `(a, b)` with `(b, a)` of the
    anomalous block `Q_k[a, b]` and `Q_k[b, a]`, its diagonal entry
    `Q_k[a, a]` on the two poles together. The energies start from the
    positive ones of `normal.grid` when it holds exactly `poles` of
    them, a bath fitted before; else the levels are built one at a
    time, a new one where it lowers the objective most among `24`
    energies spread logarithmically over the positive range of the
    grid, one energy alone widened to the quarter below it, all the
    energies refined together after every addition.
  - The least squares residues positive semidefinite, an eigenvalue
    above `-1e-9` times the largest entry of the data counting as
    non-negative, the fit stands. A residue that needs a negative
    weight gives way to a run with the energies and the residues
    moving together, the residues projected to be Hermitian positive
    semidefinite inside the model: the objective is then the deviation
    of a bath that could be used. The residues move by their free
    entries and the Jacobian is taken by central differences, so that
    a direction the projection cut off opens again.
  A run ends below the tolerance, or stalls above it: the objective
  lowered by a relative `0.3` at most over the last ten accepted steps,
  a valley too flat to be worth following, that of a level whose weight
  vanishes. The output is ascending with the levels within `1e-12` of
  each other merged, the residues by their square root. A run that
  stalls returns the bath with its deviation, one that reaches the step
  bound above the tolerance while it still changes fails with
  `NotConverged { iterations, residual }`. On the Bethe lattice of
  `t = 1` the largest deviation from the data relative to its largest
  entry is `7.3e-4` with three levels, `1.1e-5` with four, `1.1e-6`
  with six, and stays near `1e-6` beyond: the numbers are in
  `benches/log.md`.
* What cannot be used fails with `InvalidInput`: the zero-temperature
  mode, imaginary-time data, anomalous data that do not match the normal
  ones or are not finite, a fitted bath without its number of levels or
  without a positive energy on its grid, a bath that is not one, a term
  that changes the fermion number otherwise than by a pairing.
* The references of the tests: an impurity without bath gives
  `G_N = (i w + mu tau_z)^{-1}` at `1e-13`; without interaction a bath of
  three fermions is the inverse of the BdG matrix of the impurity and of
  the bath assembled independently at `1e-10`; the interacting atom with
  a static pairing is the Lehmann sum of the four blocks written by hand
  at `1e-12`; a fitted bath gives the Green's function of the bath it was
  made from within `1e-7`.
  made from within `1e-7`.

## Superconducting DMFT loop

`bethe_sc_dmft` of `src/dmft/superconducting.rs` is the Bethe
lattice loop of the superconducting impurity: `bethe_sc_dmft(input,
t, opts)` with the
`ScImpurityInput` of the first iteration and `ScDmftOpts { dmft:
DmftOpts, pairing_seed: Matrix }`; it returns `ScDmftHistory { steps,
converged }`, a `ScDmftStep` per iteration with the Weiss field seen
`[Delta | Delta_s]`, the Nambu Green's function and self-energy, the new
Weiss field, its anomalous part, the pairing order parameter, the
occupations, the residual and the deviation of the bath.

* The map is `Delta_N = t^2 tau_z G_N tau_z`: the rows and the columns
  of the holes take the opposite sign, so `Delta = t^2 G` and
  `Delta_s = -t^2 F`.
* `pairing_seed` is a finite antisymmetric matrix over the impurity
  modes; it enters `h_int` as a static pairing of the first iteration
  only. Without it and without an anomalous part in the data the loop
  is the normal one.
* An impurity without an anomalous part, in the data and in `h_int`,
  takes the normal path, and the loop is `bethe_dmft` step by step, bit
  for bit, with the linear and with the Broyden mixing: the zero
  anomalous columns of the field change no floating-point sum.
* A fitted bath follows the Weiss field: from the second
  superconducting iteration on, the fit starts from the energies of the
  bath of the iteration before, passed as the grid of the normal input.
  The normal path keeps the grid of the input, so that `bethe_dmft` is
  reproduced. A bath given directly cannot follow the Weiss field: the
  loop stops after one step, whose residual is the distance between
  `t^2 tau_z G_N tau_z` and the hybridization function of that bath.
* The residual is the relative distance of the new Weiss field to the
  one the impurity saw, the data for a fitted bath and the function of
  the bath for one given directly; the mixing of `DmftOpts` acts on
  `[Delta | Delta_s]` as one matrix per Matsubara index.
* The Green's function, the self-energy and the new Weiss field are
  checked before the residual is taken, their shapes and their
  finiteness, as `bethe_dmft` checks them; the messages begin with
  `bethe_sc_dmft`.
* The order parameter is the largest modulus of the anomalous part at
  the first Matsubara index.
* The references of the tests: a bath given directly gives one step and
  the Bethe residual of an independently assembled BdG inverse at
  `1e-12`; the normal branch is `bethe_dmft` bit for bit; `U = 0`
  without a source keeps the anomalous part empty; the attractive
  Hubbard atom `U = -2` at `beta = 20` with a bath of one fitted level
  ends superconducting with the linear and with the Broyden mixing at
  one fixed point (the numbers in `benches/log.md`).
## Finite-temperature Lanczos impurity solver

`LanczosSolver` (`src/solver/lanczos.rs`) is the impurity solver
for an impurity whose full spectrum is out of reach:
`SolverMode::Lanczos` in the input, and `solve_with_report(input)`
returns the `LanczosReport` beside the output. The Matsubara and the
retarded Green's functions are the sums of the resolvents
`q(z) = <u | (z - H)^-1 | u'>` of the Hamiltonian between the starts
`c^dag |n>` and `c |n>` of the kept states, on the blocks the starts
land in, with the shifted energies folded into the shifts:

 * `G_ab(z) = (1 / Z) sum_n w_n [q^{++}_ab(E_n + z) - q^{--}_ba(E_n - z)]`
 * `F_ab(z) = (1 / Z) sum_n w_n [q^{+-}_ab(E_n + z) - q^{+-}_ba(E_n - z)]`

the conventions of `lehmann_single` and `anomalous_single`. The bath,
the Weiss field and the self-energy are those of `FullSpectrumSolver`, and a
superconducting input takes the branch of `Superconducting impurity`
with these functions in place of the full spectrum.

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

* The kept states come from `enumerate_by_weight` of
  `src/diagonalization/partial.rs`: the searches of `Partial thermal spectra`
  under the rule of the weight alone. A first pass probes the lowest
  state of every block; `Z_0` is the sum of their shifted weights and
  `N` their number. The blocks are taken by their lowest state,
  ascending, and a block of whole weight at most `cutoff Z_0 / N` is
  left out. In an entered block the states come in ascending order and
  the first level of shifted weight at most `cutoff Z_0` ends the
  block: its first state that is not the partner of a state kept, two
  eigenvalues being of one level within `1e-8 (1 + |E|)`.
  The lowest state of all is always kept, a level never cut, and the
  partition function `Z_K` of the kept states is at least
  `Z_0 (1 - N cutoff)`: a state of normalized weight above
  `cutoff / (1 - N cutoff)` is kept.
* `omitted` is the weight owed over `Z_K`: the whole weight of a block
  left out and `(D_p - k_p)` times the weight of the state that ended
  an entered block. A conditional estimate, not a certificate, about
  `cutoff` times the dimension of a block that ends by the rule: the
  solve reports `2.0e-9` for `1e-9` on the three bath levels per spin
  of the mean-field loop, `6.7e-8` for `1e-10` on six and `4.4e-6` on
  eight.
* `max_states` ends the enumeration where it is reached and leaves out
  the blocks of the least weight; `capped` tells it and no limit is
  refused. The default `20` holds the 12 states the three-level model
  needs at `beta = 15`.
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
  `3.5e-11` in forty-six minutes (the numbers in `benches/log.md`).
* `diagonalize_thermal` is not used: it takes the blocks in the order
  they are listed, and a block ends only when it is exhausted or the
  omitted weight over all the blocks is small, so the blocks listed
  before the relevant ones are enumerated whole. On the star bath of
  eight levels per spin, the sectors by particle number, a limit of 600
  states is spent on the 502 states of the blocks `(0, 0)` to `(0, 7)`
  and 98 of `(1, 2)`: the block of the ground state is never reached.

## Eigenstate thermalization

`level_statistics` (`src/statmech/levels.rs`) takes a spectrum and
returns its `LevelStatistics`: the energies sorted and the ones within
`1e-12 (1 + |E|)` of their neighbour merged into one level, of the
degeneracy met and the mean energy, so that a degeneracy makes no
spacing; the spacings of the consecutive levels; their ratios
`r_n = min(delta_n, delta_{n+1}) / max(delta_n, delta_{n+1})`, in `[0,
1]` and free of any scale, so that the levels need no unfolding; the mean
of the ratios; its histogram on `bins` bins of equal width on `[0, 1]`,
a ratio of exactly one in the last bin; and the level density
`(L - 1) / (E_max - E_min)`. The mean ratio is about `0.5307` for the
Gaussian orthogonal ensemble, `0.5996` for the Gaussian unitary one and
`0.3863` for uncorrelated levels; equally spaced levels with noise give
`0.5` and are no reference for the Poisson spectrum. Fewer than three
levels leave no ratio and are refused. The tests draw about ten thousand
ratios from the middle half of the spectra of small random matrices
(seven hundred of the order 32, four hundred and fifty of the order 48),
the dense `eigh` being `O(n^3)`: the standard error of the mean is about
`0.003` for that many, the ratios of neighbours being correlated.

`diagonal_ensemble` takes the `SpectralQuench` of a quench and returns its
`DiagonalEnsemble`: the initial density matrix in the eigenbasis of the
post-quench Hamiltonian per block, `rho_DE = sum_E P_E rho0 P_E`, the
coherence between two levels removed and the one inside a level kept.
The eigenvalues within `1e-12 (1 + |E|)` of their neighbour are one
level, over all the blocks, at their mean energy; `probabilities` is
`p_E = Tr[P_E rho0 P_E]`, `energy` the mean `sum_E p_E E` and `entropy`
the von Neumann entropy of the blocks put together. A degenerate level is
one shell on purpose: the eigenvectors inside it are the eigensolver's
choice and nothing of the ensemble depends on it, a state coherent over
the shell keeps its coherence where the diagonal elements of a basis
alone would lose it. `expectation` and `fluctuation` take the evolution
the ensemble was made from and an operator that leaves its blocks:
`Tr[rho_DE O]` and `sqrt(<O^2>_DE - <O>_DE^2)`. `renyi(alpha)` is
`renyi_entropy` on every block that carries more than `1e-12` per state
and `ln sum_b Tr[rho_b^alpha] / (1 - alpha)` over the blocks.

`thermal_probabilities(beta)` is the canonical distribution on the same
levels, `g_E e^{-beta (E - E_min)} / Z`, so that `divergence(beta)`,
`kullback_leibler(probabilities, thermal_probabilities(beta))`, compares
the two distributions grouped the same way. `kullback_leibler(p, q)`
takes two distributions: `0 ln 0` counts nothing and a group with weight
in `p` and none in `q` gives an infinite divergence.
`effective_temperature(table)` takes the points `(beta, E)` of a
strictly monotone table and returns the inverse temperature whose
linearly interpolated energy is the mean energy of the ensemble, a point
of the table giving its own; a mean energy outside the table is refused.

## Krylov exponential action

`src/iterative/propagate.rs`: `exp_iht(dim, matvec, v, times, opts)` gives
`e^{-iHt} v` for every `t` of `times`, `H` a Hermitian operator of the
dimension `dim` given by its product `matvec(x) = H x`, with a
certificate of the error of the result. `PropagatorOpts { krylov,
tolerance, budget }` and `Propagated { vectors, iterations, defect,
norm_error }` are reached through `rusted::iterative`.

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
    `StateOpts::tolerance`, `1e-12` by default. The floor of `s` at `1`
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
for operators of a single time: `StateTrajectory { times, expectations,
entropies, norm_error, energy_error }` holds what was recorded, the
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
   after it, at the time `k dt`.
 * `StateOpts { observables, system, krylov, tolerance }`: the operators
   of a single time, constant and measured on the recorded steps only;
   the factors of the subsystem whose entanglement entropy is recorded;
   the number of Krylov vectors of a step, `0` choosing it as
   `PropagatorOpts::krylov` does; the relative error a step is
   certified to, given to `PropagatorOpts::tolerance`, `1e-12` by
   default. A step whose length times the width of the spectrum is
   above `2.2` is certified on the default with `16` vectors alone and
   ends in `NotConverged`: give a larger tolerance or shorter steps.
 * Every step is one call of `exp_iht` on the action of the Hamiltonian
   of the step on the block: a step that `exp_iht` does not certify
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
   `src/entanglement/entropy.rs`, is the reduced
   density matrix of the
   subsystem in the state `psi`: the states of the sector alone, a
   projected block lifted by `Action::lift`, the amplitudes grouped by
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
   inverse temperature given: for the state to be the ground state the
   weight of the first excited state has to be small, and `60` leaves
   `1.5e-2` of it on the XXZ ring of 8 spins, whose gap is `0.07`. The
   comparisons of the tests agree with the dense evolution to
   `1.2e-14`.
 * The reference is `ref_state_evolution.py`: the
   anisotropy quench `delta = 0.6 -> 0` of the ring of 14 spins, the
   `Sz = 0` sector of 3432 states, `<S^z_0 S^z_r(t)>` for `r < 8` and
   `t < 6`; `state_heisenberg_l14`, in a release build, meets the 48
   values to `3.8e-15`.

## High-harmonic generation

`src/realtime/hhg.rs`: `hhg(space, basis, psi, lattice, hopping, u,
mu, opts)` with `HhgOpts { pulse, axis, dt, nt, omegas, window,
krylov }` gives the current of the state `psi` on the block `basis`
under the pulse `opts.pulse` along the axis `opts.axis`, and its
spectrum; `Hhg` holds the instants,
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
    step by `exp_iht` with at most `krylov` vectors: the series of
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
   by `mpmath`. `tests/fixtures/contour.json` holds 27 cases, and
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
separated by commas, and has a default written as on the command line; a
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
  `ln-partition`, `occupation`, `g_tau`, `g_iw` and `a_omega`.
* `rusted spin`: `level` the index, the energy, the degeneracy and the
  gap; `correlation` the distance and `<S_0 . S_r>`.
* `rusted quench`: `expectation` the time, the real and the imaginary
  part of `<O(t)>`.
* `rusted xas`: `xas` the incident energy and the absorption;
  `rixs_pi`, `rixs_sigma` the incident energy, the energy loss and the
  intensity.

`--solver` picks the impurity solver of `rusted dmft`: `spectrum`,
the default and the full spectrum, `ground`, the zero temperature of
the ensemble, or `lanczos`, `LanczosSolver` with `--cutoff`,
`--max-states` and `--krylov`, `1e-9`, `20` and `200` by default. By
`lanczos` four comments end the output, `# lanczos kept`, `# lanczos
omitted`, `# lanczos capped` and `# lanczos max_residual`, the report
of the last solve of the loop: the loop reaches a solver through
`ImpuritySolver::solve`, which carries no report, so the command
wraps the solver in an adapter that keeps the report of the last
`solve_with_report`. By `spectrum` the output is that of the
reference file, unchanged.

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
   `PropagatorOpts`, `Propagated` and `exp_iht`;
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
`HhgOpts` in place of seven of its arguments. `response(state, a, b)`
evolves its first argument, `<<A; B>>^R`, as `susceptibility` does: a
caller that asks for `<<B; A>>^R` calls `response(state, b, a)`.
`Exchange` takes the convention of `heisenberg_model`, the bond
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
are `greens::iomega`.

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

## Errors

Caller errors are values of `rusted::error::Error`, never panics:
`InvalidInput`, `DimensionOverflow`, `CapacityExceeded`,
`HermiticityViolation` and `NotConverged`. Assertions are reserved for
internal invariants and for programming errors such as an index out of
range.
