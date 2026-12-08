# Conventions

The conventions of `RustED` are fixed once, here. Benchmark fixtures
record them in their metadata and the reference tools under
`tools/edref` translate the conventions of the compared codes; the
library itself never adapts to another convention.

## Hilbert space

* A `Space` is built from a list of `Factor`s. A `FactorId` is the
  position of a factor in the list handed to `Space::new`; the space
  stores the factors fermions first, then bosons, then spins, each
  group in the order of the caller. `Space::original_order()[slot]`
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
* The twice-spin charge `Charge::Sz(z)` is `z = n_up - n_down` over the
  fermions plus `2m - s2` over the spin factors.

## Combinadic index

`Sector::position` ranks a state from its bits on the sectors that lend
themselves to it and is a binary search on the others; the list of the
states is kept and served the same way in both cases.

 * A sector is ranked when every slot of the space is a one-bit slot, an
   up or a down fermion or a spin `1/2`, and the charges fix one triple
   `(a, b, c)` of numbers among the up fermions, the down fermions and
   the spins: `NUp` fixes `a`, `NDown` `b`, `NFermion` the sum `a + b`,
   and `Sz` the difference `a - b` plus `2c` less the number of spins.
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
 * Nothing of it is written: a sector read from JSON holds no table and
   ranks nothing, `Sector::from_states`, `from_sorted` and
   `fermion_parity` never do, and the position is the binary search
   there. `states()`, `state()` and the serialization are unchanged.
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

## Structural projections

A `BlockBasis::Projected` holds a `Projection` of a sector onto the
subspace of a symmetry: `from`, the projected sector, and a transform
`T` whose columns are the projected basis vectors in the Fock basis of
the sector. `T` is held as a dense matrix or as the data of the symmetry
it comes from, the orbits of a translation or the images of an
involution.

 * `Z2::projection(parity)` and `Translation::projection(momentum)` give
   the structured form, `Kind::Orbits` and `Kind::Images` of the crate;
   `Z2::project` and `Translation::project` are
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
 * Three forms in JSON. A dense projection is written with the keys
   `from` and `transform`, byte for byte as before this change, and the
   files written before are read. A structured one writes its canonical
   data only, `from` with `orbits` or `from` with `images`, never the
   matrix; read back, the data is checked (the involution, the phases,
   the lengths, the order and the momentum, the period of every orbit,
   a position in one orbit at most) and the tables of the action are
   built again on first use.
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
propagation). The returned `Truncated { state, omitted }` reports
`omitted`, the sum of the masked weights over the `Z_shift` before the
masking. A cutoff of zero masks nothing and the evaluations are then
those of the state itself, bit for bit; a cutoff outside `[0, 1)` or one
that would mask every state is refused.

A masked state is no origin of a trace and counts with the weight zero.
The evaluators fall into four classes:

* Linear traces (`expectation`, `expectation_matrix`, `density_matrix`,
  `n`, `d`, the thermodynamic quantities, `reduced_thermal`) carry the
  masked weight on their single end:
  `|<O>_truncated - <O>| <= omitted * max_n |<n|O|n>|`.
* The time-ordered functions of the imaginary time (`Lehmann::tau`,
  `Anomalous::tau`, `Susceptibility::tau`, `MultiTime::tau`,
  `TwoParticle::tau`, the chains of the three-point functions) mask the
  actual origin of the trace alone: a chain carries the masked weight
  of its origin, its propagation exponents are unchanged, and a chain
  whose origin is masked is left out as a whole. This is the trace over
  the unmasked states, `(1/Z) sum_{m unmasked} w_m <m|O(t_1) ... |m>`;
  the difference to the untruncated function is bounded by `omitted`
  times the largest value the kernel `<m|O(t_1) ... |m>` takes on a
  masked state, which is not small near a corner of the time cube when
  a masked state lies above an occupied one.
* The Matsubara transforms (`TermList::iomega`, `Anomalous::imfreq`,
  `Susceptibility::imfreq`, `TwoParticle::imfreq`,
  `ThreePoint::imfreq`, `Vertex::imfreq`) are the transforms of the
  masked functions of the imaginary time: every kernel term is
  integrated from its origin,
  `-p_m K_mn expm1(beta (i w - Delta_nm)) / (i w - Delta_nm)` with the
  masked origin population `p_m` and `Delta_nm = E_n - E_m`, the states
  met on the way keeping their weight. With the fermionic
  `exp(i w beta) = -1` this is `p_m K_mn (1 + exp(-beta Delta_nm)) /
  (i w - Delta_nm)`: it is not the sum with both populations masked.
* The retarded and commutator kernels (`Lehmann::spectral_function`,
  `Lehmann::anticommutator`, `greens_gtr`, `greens_les`, `greens_ret`,
  `TermList::retarded`, `TermList::moment`) weight both ends with the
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
serialized representations carry the masks and the weights before the
masking; a document written without them masks nothing.

## Retarded response

`response(state, a, b)` builds the retarded response `<<B; A>>^R` of two
operators of the same parity, every term alike, `B` evolving in time and
coming first:

* `<<B; A>>^R(w) = sum_{mn} (p_m - xi p_n) <m|B|n><n|A|m> /
  (w - (E_n - E_m) + i eta)`, the commutator `xi = 1` for an even pair,
  the anticommutator `xi = -1` for an odd one: `-i` times the Fourier
  transform of `<[B(t), A]>` or `<{B(t), A}>` over the positive times,
  the negative of the Kubo susceptibility of an even pair. The poles sit
  at `E_n - E_m`. With `B = c_a` and `A = c^dag_a` it is the retarded
  Green's function behind `Lehmann::spectral_function`.
* `Response::spectral_function` is `- Im <<B; A>>^R(w + i eta) / pi`; its
  integral is the anticommutator `<{B, A}>` for an odd pair, the real
  part of the commutator `<[B, A]>` for an even one, zero for a
  Hermitian pair, whose two lines weigh the same.
* `Response::absorption` is `sum_{mn} p_m |<n|A|m>|^2 L(w - (E_n - E_m))`
  and `Response::emission` is
  `sum_{mn} p_n |<n|A|m>|^2 L(w + (E_n - E_m))`, defined by `A` alone:
  what the state `m` absorbs in reaching `n`, what the state `n` gives
  off in falling to `m`. `L` is a Lorentzian of half width `eta`,
  `(eta / pi) / (x^2 + eta^2)`, or a Gaussian of standard deviation
  `sigma`, both of unit integral.
* The populations are those of the thermal state, a state masked by
  `ThermalState::truncate` counting with the weight zero at both ends.

## Atomic shells

The atomic presets (`wigner_3j`, `gaunt`, `angular_momentum`, `spin_orbit`,
`crystal_field`, `CoulombTensor`, `coulomb_expr`) follow the conventions
of `EDRIXS` wherever the two share a basis; `tests/edrixs_fixtures.rs`
compares them with the outputs of `EDRIXS 0.4.0`.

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
  down is the matrix for `Expr::from_one_body`.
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

## Wannier90 hoppings

`WannierHr` reads the `seedname_hr.dat` files of Wannier90 and nothing
else: a comment line, `num_wann`, `nrpts`, the `nrpts` degeneracies by
lines of at most 15, then `nrpts * num_wann^2` entries
`Rx Ry Rz i j Re Im` with `i` and `j` from 1 to `num_wann`. The hopping
`H_ij(R) = <0 i| H |R j>` is stored as read, the degeneracy of a lattice
vector apart from it. `hr_to_expr` folds the hoppings onto a supercell:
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
* `Light::Circular { handedness: h, axis }` is the polarization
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
  in the radial matrix element; the fixtures record it.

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
  The resolvent is solved on the Krylov space of the right-hand side,
  from 8 vectors doubled up to `krylov`, every incident energy of one
  initial state sharing one basis. Since `|(z - H_h)^-1| <= 1 / Im z`,
  the true residual `r = |b - (z - H_h) x_m|` of a solution bounds its
  error by `r / Im z`, computed with one more product per energy at
  every size of the basis: an energy is accepted once the bound is at
  most `tolerance` times the norm of its solution, the closeness of two
  successive approximations is no criterion, and an energy still
  uncertified on a basis that cannot grow is `Error::NotConverged`.

* `Transient` is the density matrix of the states without a core hole
  in the eigenbasis of the Hamiltonian they evolve under:
  `Transient::from_real_time` puts the phase `e^{-i (E_k - E_l) t}` on
  `RealTime::initial`, `rho_kl(t) = M_kl e^{-i (E_k - E_l) t}`. A closed
  system keeps the populations of that eigenbasis under a
  time-independent Hamiltonian: the time dependence lies in the
  coherences alone. `Transient::new` takes any finite Hermitian positive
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
* The spectra are checked against `EDRIXS 0.4.0` on three models
  (`tests/fixtures/edrixs/spectra_{siam,1v1c,2v1c}`, see
  `tests/fixtures/README.md`). To reproduce the operator of `EDRIXS`
  itself the radial matrix element of a `Transition` is the reciprocal
  of the factor above, `1 / (sqrt((2 l_c + 1) / (2 l_v + 1)) C(l_c 0 1 0 |
  l_v 0))`, the intensities going with its square. At `thin = pi / 2`
  the light of `EDRIXS` travels along `-z`, its `pi` polarization is
  `-x`, its `sigma` one `y` and its left circular polarization
  `(e_x + i e_y) / sqrt(2)`: `Light::Linear`, `Light::Circular` of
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

## Times

The `tstp + 1` convention of `nQIST` (a Hamiltonian piece labelled by
a time step applies to the interval that follows it) is handled by
`tools/edref` when it exports the fixtures. `RustED` works with plain
times `t` and does not replicate it.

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

The out-of-time-order correlator `otoc` (`src/realtime/otoc.rs`) is
`F(t_n) = Tr[rho0 W^dag(t_n) V W(t_n) V]` with `V` at `t = 0`, for two
operators in the index space of the stored operators of an `Evolution`:
the tracked annihilation operators first, then the observables of
`Tracked`, the index space of `Evolution::expectation_matrix`. `W` need
not be Hermitian, its adjoint is the one of the stored blocks. The trace
is the chain contraction `Evolution::chain`: the blocks of the factors
are multiplied along the chains of blocks and traced, with the weights
of the block the chain returns to, over the chains that close, then
divided by `Z_shift`. No parity is required, the product being of an
even parity on its own. `F = 1` when `W = V` is Hermitian, unitary and
conserved; `1 - Re F` is the symmetric correlator
`Tr[rho0 [W(t), V]^dag [W(t), V]] / 2` for Hermitian unitary operators.

The mixed branches `Evolution::greens_mixed` and
`Evolution::greens_mixed_transpose` (`src/realtime/evolution.rs`) are
`G^{t tau}(t_n, tau) = -(1 / Z) Tr[e^{-(beta - tau) H0} c(t_n) e^{-tau H0}
c^dag]` and
`G^{tau t}(tau, t_n) = +(1 / Z) Tr[e^{-(beta - tau) H0} c^dag e^{-tau H0}
c(t_n)]`: the real-time branch is the stored Heisenberg operator, the
imaginary-time one the initial Hamiltonian. Their kernel is
`<a|c(t_n)|b><b|c^dag|a>`, `c^dag` at `t = 0`; `G^{t tau}` carries
`e^{-(beta - tau) e}` on the rows of a block pair and `e^{-tau e}` on the
columns, `G^{tau t}` the other way round. An `Evolution` keeps `beta` and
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
(`src/spectrum/partial.rs`) keeps the states of the blocks in
ascending order, each one the lowest state in the orthogonal complement of
the ones kept before. The Lanczos search `deflated` of
`src/linalg/lanczos.rs` takes a list of orthonormal vectors to deflate:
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
complete, and no start can be given. `PartialThermal::expectation` changes
by at most `2 max_n |<n|O|n>| bound / (1 + bound)` against the full
thermal average.

## Krylov budgets and thick restart

`LanczosOpts` carries what a search may hold: `budget`, the bytes of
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
its diagonal. `LanczosOpts` selects it for the entries of the spectrum
with `method: Eigensolver::Davidson` and tunes it with `block`, the
number of correction vectors of a round (`DEFAULT_BLOCK`, `1`, by
default). `lanczos` refuses the method, which needs the diagonal.

 * A round adds to the orthonormal subspace `V` the Jacobi corrections
   `r / (D - theta)` of the lowest Ritz pairs whose residual exceeds
   `tol`, `block` at a time, and random orthogonal vectors when the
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

`ftlm` (`src/spectrum/ftlm.rs`) estimates the traces `Tr[O e^{-beta H}]`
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
and the denominator of the `PartialThermal` the thresholds come from: a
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
   those of the stored bases within `1e-9`. `Estimate.error` is the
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
   shared among the threads, the rows path from `65536` states on,
   handles one start vector at a time; any other handles as many at a
   time as the budget holds samples. A fixed seed gives the same result
   in parallel or not.

## Shards

A `Shard { index, count }` names one of `count` parts of a call:
`Shard::new` refuses `count == 0` and `index >= count`, `holds(i)` is
`i % count == index`, and `Shard::whole()` is the one shard that holds
everything. A call cut into shards gives the result of the whole call,
bit for bit, once its parts are put together.

 * By block, through `LanczosOpts.shard`. `diagonalize_lowest`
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
   `(b + i) % count == index`. The `FtlmPart` it returns, which is
   JSON, holds the shard, the inverse temperatures, the number of
   observables, a manifest of every block of the input (its dimension,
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

## Bath symmetries

The tools of `src/dmft/bath_symmetry.rs` act on the star bath as levels
`(eps_k, W_k)`, the input of `MatrixBath::from_star`. The orbitals of the
weights are the fermionic modes of the impurity, the spin-up orbital `2 a`
before the spin-down orbital `2 a + 1` of every site `a`.

`GroupAction` gives the generators of the symmetry group: `SpinFlip`, a
rotation by `pi` about `S^x`, the signed permutation `P` with
`P[i, i ^ 1] = (-1)^i`; `ParticleHole { mu, orbitals }`, the element
`(eps, W) -> (2 mu - eps, P W^T P^dag)` in the representation of the
signed permutation `P`, the plain particle-hole for the identity;
`Orbitals(P)`, `(eps, W) -> (eps, P W P^dag)`; and `Composite`, the
group the actions generate. A signed permutation takes the orbital `i` to
`signs[i]` times the orbital `targets[i]`, its matrix `P` with
`P[i, targets[i]] = signs[i]`.

* `symmetrize(levels, action)` averages over the whole finite group, the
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
* `break_symmetry(levels, field, amplitude)` grows the weight of every
  level by `amplitude F F^dag`, the energies untouched: the weights stay
  positive semidefinite, `amplitude = 0` is the identity and a negative
  or non-finite amplitude is refused. What is broken is decided by the
  field alone; the symmetrization afterwards keeps the symmetric part of
  the increment, it does not restore the bath of before.

## Superconducting impurity

`solve_sc_impurity` of `src/dmft/solver.rs` solves the problem that
`ScImpurityInput` describes on the finite-temperature full spectrum:
`normal`, an `ImpurityInput`; `anomalous`, the anomalous hybridization
`Delta_s,ab(i w_n)` with one matrix per Matsubara index of the normal
problem; and `bath`, a `ScBath`. The solver runs in `SolverMode::Spectrum`
and takes the Matsubara data only.

* The Nambu spinor is `Psi = (c_1, ..., c_n, c_1^dag, ..., c_n^dag)` over
  the impurity modes in the order of `normal.modes`.
  `ScImpurityOutput::g_nambu_iw` holds `G_N(i w_n) = -<T Psi Psi^dag>` in
  the blocks `[[G, F], [F^dag, G~]]`: `G` from `lehmann_single`, `F` from
  `anomalous_single`, the blocks of the holes `G~ = -G*` and `F^dag = -F*`,
  the entrywise conjugates without a transpose.
* `ScBath::Given(levels)` is a star bath in that spinor, the levels of
  `src/dmft/bath_nambu.rs`: positive energies ascending, every residue a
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
  the bath given directly, takes the normal path of `FullSpectrum`:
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

`bethe_sc_dmft` of `src/dmft/bethe_sc.rs` is the Bethe lattice loop of
the superconducting impurity: `bethe_sc_dmft(input, t, opts)` with the
`ScImpurityInput` of the first iteration and `ScDmftOpts { dmft:
DmftOpts, pairing_seed: Matrix }`; it returns `ScDmftResult { steps,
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
* The order parameter is the largest modulus of the anomalous part at
  the first Matsubara index.
* The references of the tests: a bath given directly gives one step and
  the Bethe residual of an independently assembled BdG inverse at
  `1e-12`; the normal branch is `bethe_dmft` bit for bit; `U = 0`
  without a source keeps the anomalous part empty; the attractive
  Hubbard atom `U = -2` at `beta = 20` with a bath of one fitted level
  ends superconducting with the linear and with the Broyden mixing at
  one fixed point (the numbers in `benches/log.md`).
## Eigenstate thermalization

`level_statistics` (`src/correlation/eth.rs`) takes a spectrum and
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

`diagonal_ensemble` takes the `RealTime` of a quench and returns its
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

## Executables

The five executables `rusted-dmft`, `rusted-impurity`, `rusted-spin`,
`rusted-quench` and `rusted-xas` are the binaries of the crate in
`src/bin/`. They share the command line of `src/bin/common/args.rs`,
included by the `mod common;` of every one of them: a `.rs` file under
`src/bin/` is a program of its own to Cargo, so the shared module lives
in the directory `common/`. The module is compiled into every program
and each one uses a part of it, which its `allow(dead_code)` says.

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

The output is text: lines of comments, `#`, naming the program, its
parameters and its columns, then rows of a name and numbers in the
format `.15e`, sixteen significant digits. A row is `name value` for a
scalar and `name index values` for a table, a complex number its real
and imaginary part, a matrix a column per mode.

* `rusted-dmft`: `iteration` the index, the residual of the Weiss
  field, the residual of the bath and the occupations; `converged`,
  `iterations`, `occupation` after the loop.
* `rusted-impurity`: `energy`, `free`, `entropy`, `heat`,
  `ln-partition`, `occupation`, `g_tau`, `g_iw` and `a_omega`.
* `rusted-spin`: `level` the index, the energy, the degeneracy and the
  gap; `correlation` the distance and `<S_0 . S_r>`.
* `rusted-quench`: `expectation` the time, the real and the imaginary
  part of `<O(t)>`.
* `rusted-xas`: `xas` the incident energy and the absorption;
  `rixs_pi`, `rixs_sigma` the incident energy, the energy loss and the
  intensity.

The presets `siam`, `1v1c` and `2v1c` of `rusted-xas` are the models of
the EDRIXS fixtures `spectra_siam`, `spectra_1v1c` and `spectra_2v1c`:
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

`tests/executables.rs` runs each program through `CARGO_BIN_EXE_*` on
fixed parameters. On the reference command line of a program the output
is compared with its reference file in `tests/executables/expected/`,
made once and checked by hand: a comment as text, a number within
`1e-10`. The reference command line of `rusted-impurity`, `rusted-spin`
and `rusted-quench` is also the one compared with the library, value by
value within `1e-10`, and so is a command line of every other model,
lattice and observable of the three programs. `rusted-xas` is compared
with the library on the `1v1c` preset and with the fixtures of its
three presets on the parameters of each, the Slater integrals given on
the command line key by key: the absorption of the five polarizations
within `1e-8` of the peak of its channel and the scattering of the four
channels of the fixture within `1e-8` of the peak of its incident
energy. Its reference file lies with every second absorption point and
every point of its scattering on the grid of the fixture.

## Scale acceptance

`tests/scale.rs` holds twelve cases, all ignored, that run the entries
without a dense matrix on sectors of `1e7` states against numbers
computed independently of RustED, in numpy and scipy: the scripts
`tools/edref/python/ref_scale_*.py`, their outputs kept in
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

## Public interface changes

What the scale-up of 2026-12-08 changed in the interface of the crate,
for a caller of the versions before it.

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

## Errors

Caller errors are values of `rusted::Error`, never panics:
`InvalidInput`, `DimensionOverflow`, `CapacityExceeded`,
`HermiticityViolation` and `NotConverged`. Assertions are reserved for
internal invariants and for programming errors such as an index out of
range.
