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
  `Sector::position` is a binary search. A sector is enumerated only
  after its size is counted, and a state list beyond 2 GiB is refused
  with `Error::CapacityExceeded`.
* The twice-spin charge `Charge::Sz(z)` is `z = n_up - n_down` over the
  fermions plus `2m - s2` over the spin factors.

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

## Times

The `tstp + 1` convention of `nQIST` (a Hamiltonian piece labelled by
a time step applies to the interval that follows it) is handled by
`tools/edref` when it exports the fixtures. `RustED` works with plain
times `t` and does not replicate it.

## Errors

Caller errors are values of `rusted::Error`, never panics:
`InvalidInput`, `DimensionOverflow`, `CapacityExceeded`,
`HermiticityViolation` and `NotConverged`. Assertions are reserved for
internal invariants and for programming errors such as an index out of
range.
