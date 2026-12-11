# Benchmark log

## eigh_threshold: the routing threshold of `eigh` (2026-12-03)

Machine: Intel Core Ultra 5 125H (18 logical CPUs), linux x86_64.
Toolchain: rustc 1.98.0 (stable), the release profile of `cargo bench`.

Commands: `cargo bench --bench eigh_threshold` for the orders up to
512, then `EIGH_SIZES=1,2,3` and `EIGH_SIZES=1024` with the same bench.
The orders up to 64 are the mean over 200 calls, 128 to 256 over 5
calls, the larger ones a single call. The matrices are random
Hermitian; the real kind has its imaginary parts set to zero. The
column `gap` is the largest difference between the eigenvalues of the
two paths.

Seconds of one call:

| n | kind | Jacobi | Householder | Jacobi / Householder | gap |
|---:|---|---:|---:|---:|---:|
| 1 | real | < 1e-6 | < 1e-6 | - | 0 |
| 1 | complex | < 1e-6 | < 1e-6 | - | 0 |
| 2 | real | < 1e-6 | < 1e-6 | - | 1.11e-16 |
| 2 | complex | 1e-6 | 1e-6 | 1.0 | 1.11e-16 |
| 3 | real | 1e-6 | 1e-6 | 1.0 | 2.22e-16 |
| 3 | complex | 3e-6 | 2e-6 | 1.5 | 4.44e-16 |
| 4 | real | 2e-6 | 1e-6 | 2 | 3.33e-16 |
| 4 | complex | 4e-6 | 2e-6 | 2 | 5.55e-16 |
| 8 | real | 0.000011 | 0.000005 | 2.2 | 1.78e-15 |
| 8 | complex | 0.000028 | 0.000006 | 4.7 | 2.22e-15 |
| 16 | real | 0.000071 | 0.000028 | 2.5 | 2.89e-15 |
| 16 | complex | 0.000265 | 0.000041 | 6.5 | 5.77e-15 |
| 32 | real | 0.000612 | 0.000143 | 4.3 | 7.99e-15 |
| 32 | complex | 0.001737 | 0.000241 | 7.2 | 2.53e-14 |
| 64 | real | 0.005229 | 0.001595 | 3.3 | 1.33e-14 |
| 64 | complex | 0.021343 | 0.001951 | 10.9 | 5.86e-14 |
| 128 | real | 0.090973 | 0.020091 | 4.5 | 4.44e-14 |
| 128 | complex | 0.216813 | 0.015898 | 13.6 | 2.33e-13 |
| 256 | real | 1.086718 | 0.128776 | 8.4 | 1.17e-13 |
| 256 | complex | 2.762066 | 0.131108 | 21.1 | 8.67e-13 |
| 512 | real | 15.945198 | 1.302380 | 12.2 | 3.07e-13 |
| 512 | complex | 28.270897 | 1.608255 | 17.6 | 2.57e-12 |
| 1024 | real | 186.781698 | 15.853519 | 11.8 | 1.00e-12 |
| 1024 | complex | 390.149205 | 22.000032 | 17.7 | 7.04e-12 |

The rows of the order 1024 were measured while other jobs shared the
machine; a quiet earlier run of the same solvers gave 92.8 s and 16.5 s
for the real kind and 260.1 s and 16.5 s for the complex kind, the same
ratios within the noise.

### Decision

The Householder path is faster than the Jacobi path at every order from
4 on, and the two paths are indistinguishable below the resolution of
the timer up to the order 3. The routing threshold of `eigh` is
therefore `JACOBI_THRESHOLD = 3` in `src/linalg/eig.rs`, the largest
order at which the Jacobi path is not slower. The initial guess of the
plan, 1500, would have spent 390 s instead of 22 s on a complex matrix
of the order 1024. The threshold only routes: `eigh_jacobi` and
`eigh_householder` serve every order within the byte budget.

The eigenvalues of the two paths agree within 7.1e-12 up to the order
1024.

## capacity: time and peak memory at the promised capacities (2026-12-05)

Machine: Intel Core Ultra 5 125H (14 cores, `nproc` 18), 31 GiB of
memory, linux x86_64.
Toolchain: rustc 1.98.0 (stable), the release profile of `cargo bench`,
the default features (the feature `parallel` on).

Commands: `cargo bench --bench capacity -- <case>`, one process per
case (`dense-<D>`, `lanczos-63504`, `two-time-512-300`, `lehmann-16`).
The program prints the seconds of every stage and the peak resident set
of its own process so far (the `VmHWM` of Linux), so the peak of a
stage includes that of the former ones.
`CAPACITY_BUDGET_GIB=<n>` gives the `diagonalize` and `lehmann` stages
of `lehmann-16` a budget of `n` GiB instead of the default 2 GiB.
Other jobs shared the machine (load averages 4 to 7) and the CPU mixes
fast and slow cores, so one thread runs at one of two speeds: the order
1000 took 7.8 s alone and 10.1 to 11.0 s while three other cases were
starting. Take the seconds as within 30 per cent, the bytes as exact.

| case | stage | seconds | peak RSS |
|---|---|---:|---:|
| dense-1000 | `eigh`, complex Hermitian | 7.8 | 86 MiB |
| dense-3000 | `eigh` | 305.8 | 757 MiB |
| dense-5000 | `eigh` | 1964.9 | 2.05 GiB |
| lanczos-63504 | sparse matrix of the transition table | 0.25 | 69 MiB |
| lanczos-63504 | Lanczos, 95 iterations | 1.15 | 118 MiB |
| two-time-512-300 | `Evolution::quench_matrices` | 71.3 | 1.223 GiB |
| lehmann-16 | `diagonalize`, default budget | 4160.0 | 3.35 GiB |
| lehmann-16 | `diagonalize`, budget 6 GiB | 1763.0 | 3.88 GiB |
| lehmann-16 | `lehmann_single`, budget 6 GiB | 972.9 | 5.44 GiB |
| lehmann-16 | `tau`, 1001 points | 135.0 | 5.44 GiB |

### The dense path

A random Hermitian matrix of the order `D`; the residual `|A v - E v|`
of the lowest eigenpair is at most 9.7e-13. The peak resident set is
the five dense matrices `eigh` is billed for (76 MiB, 687 MiB and
1.82 GiB) plus about a tenth. From the order 1000 to 3000 the time
grows by 39, from 3000 to 5000 by 6.4, against 27 and 4.6 for a cubic
law: the larger matrices fall out of the caches. The order 5000 ran
together with `lehmann-16`.

### Lanczos on the 63,504 states of the 10-site chain

The half-filled spin-zero sector of the 10-site Hubbard chain, a dense
block of 60 GiB, is held as a sparse matrix of 698,292 entries built
from its transition table in 0.25 s. The lowest eigenpair is found in
95 iterations, `E0 = -5.380618820` with a residual of 9.5e-11; the
peak holds the basis of 95 vectors, 96.5 MB.

### The two-time evolution

One tracked mode on 512 states over 300 steps: the history takes
1,262,485,504 bytes and the working matrices 16,777,216, together
1,279,262,720 bytes, the estimate of `capacity::two_time`. The peak of
1.223 GiB stays below the accepted 1.24 GiB.

### The Lehmann representation of 16 spin orbitals

The 8-site Hubbard chain in the 81 sectors of `N_up` and `N_down`,
the largest of 4900 states, one channel `(0, 0)` at `beta = 10`.

- With the default budget the channel is refused before a kernel is
  built: `Error::CapacityExceeded { requested: 2663052800, limit:
  2147483648 }`. The kernels of an up-spin mode cover the adjacent
  pairs of sectors, `C(16,7) C(16,8) = 147,232,800` elements or
  2,355,724,800 bytes, and the links of the largest block
  `4900 x 3920 x 16 = 307,328,000` bytes more. The budget has to be
  raised for it, for instance `LehmannOpts { budget: 4 << 30, .. }`.
- The default budget serializes the heavy blocks: a round holds five
  dense matrices per block, so the block of 4900 states is alone in its
  round and those of 3920 share theirs with one of 3136. With 2 GiB the
  diagonalization took 4160 s, with 6 GiB the heavy blocks share two
  rounds and it took 1763 s. (The first run at 6 GiB took 2032 s while
  the run at 2 GiB was still going.)
- `lehmann_single` took 973 s: every connected pair is rotated into
  the eigenbases, two dense products per pair, `sum D_to D_from (D_to +
  D_from)` complex multiply-adds, 1.7e11 for the pair `4900 x 3920`
  alone. The peak of 5.44 GiB holds the eigenvectors of the 81 blocks
  (`C(16,8)^2` elements, 2.47 GiB), the kernels (2.19 GiB) and the links
  and products of one pair.
- The 1001 points of `G(tau)` took 135 s, 0.135 s per point: every
  point sums the 147,232,800 kernels, 2.19 GiB streamed per point, so
  the sum is bound by the memory bandwidth and not by the processors.
  The pruned `TermList` is the way to evaluate many points.

### `connect` without the dense blocks (2026-12-05)

`Diagonalized::connect` built the dense block of the operator for
every connected pair, its adjoint and two products. It now takes
`V_to^dag D` from the transition table alone, a sparse operator having
one entry per column, and multiplies by `V_from` in blocks of 512 KiB
of rows shared among the threads. The sums run in the order of
`Matrix::matmul` with the same zeros skipped: the results are the same
bit for bit (`connect_is_the_rotated_dense_block` and
`the_product_is_the_matmul`), and the whole test suite passed
unchanged. On the heaviest pair, `4900 x 3920`, the products took
177.9 s before and 8 s after; blocks of 1 MiB took 8.8 to 10.4 s and
blocks of 4 MiB 16 to 20 s.

| `lehmann-16`, budget 6 GiB | before | after |
|---|---:|---:|
| `diagonalize` | 1763.0 s | 1425.0 s |
| `lehmann_single` | 972.9 s | 40.9 s |
| peak RSS | 5.44 GiB | 5.43 GiB |
| `tau`, 1001 points | 135.0 s | 118.3 s |

The diagonalization and the 1001 points of `G(tau)` do not depend on
the change; both ran on a quieter machine (a load of 2 against 4 to
7). The peak stays: the eigenvectors (2.47 GiB) and the kernels
(2.19 GiB) are kept, only the adjoint and the dense blocks of one pair
went. `G(tau)` is still bound by the memory bandwidth.

### The expectations without the dense blocks (2026-12-05)

`ThermalState::expectation` and `RealTime::expectation` built the
dense block of the operator on every block, its adjoint and two
products. Both now call `Diagonalized::rotated`, which `connect` uses
too: two Fock blocks take the matrix from the transition table alone,
a projected block keeps the dense block for its transform. The
expectations are the same bit for bit
(`expectation_is_the_rotated_dense_block` in both modules, with Fock
and projected blocks). The change also mends `connect` for a
projected block on the side of the source and a Fock block on the
side of the target, where the first version of the fast path took the
block of the untransformed sector for the transformed one
(`connect_with_projected_blocks`).

| release | before | after |
|---|---:|---:|
| `ThermalState::expectation`, a hopping, 4900 states | 211.2 s | 8.5 s |
| `RealTime::expectation`, a hopping, 3 times, 1225 states | 3.61 s | 0.29 s |

The diagonalization of the block of 4900 states took 692 s on its
own, single-threaded.

The public `Diagonalized::op_in_eigenbasis` takes the same route too
(`op_in_eigenbasis_is_the_rotated_dense_block`, every pair of the
mixed blocks), so its cost on a pair of blocks is the one `connect`
was timed at above.

### The audit measurements (2026-12-05, afternoon)

`benches/audit_perf.rs` runs one case per process
(`cargo bench --bench audit_perf -- p4-tau-6`) and prints a line per
stage: the seconds and the peak resident set of the process so far in
KiB. The numbers below were taken in release with a load average of 5
to 7 from other jobs, every change against its baseline of the same
afternoon, and a change was kept only when the measurement showed it.

#### `eigh`: the QL on contiguous columns, then the rows shared

| `p1-eigh` | before | QL column-major | plus the threads |
|---|---:|---:|---:|
| real 512 | 0.964 s | 0.348 s | 0.204 s |
| complex 512 | 1.312 s | 0.839 s | 0.311 s |
| real 1024 | 10.107 s | 3.224 s | 1.198 s |
| complex 1024 | 13.113 s | 7.299 s | 2.034 s |

The QL accumulated the rotations on a row-major `z`: every rotation
walked two columns with a stride of `n` elements, 8 of the 64 bytes of
each cache line. `z` is now transposed in place by blocks before and
after the QL, the two columns a rotation acts on are contiguous. With
that alone the complex 1024 split into 4.04 s of Householder reduction,
0.64 s of QL and 1.48 s of the final product, so the rows of the
reduction and of the product are shared among the threads as well,
with the feature `parallel` (`eigh`, and `diagonalize` when
`opts.parallel` is on). Every step keeps the arithmetic of a row
unchanged: the results are those of the single-threaded computation bit
for bit, 20 fixed matrices of orders 1 to 511, real and complex, hashed
before the first change and after the last, give the same bits
(`threads_do_not_change_a_bit`). `dense-1000` of the `capacity` bench,
7.8 s in the table above, takes 1.9 s. The peak of the complex 1024
went from 92 to 76 MiB, the final product is written directly.

#### `FullSpectrum` on the particle-number sectors

| `p2-dmft` | before | after |
|---|---:|---:|
| 8 modes, 256 states | 0.224 s, 27 MiB | 0.016 s, 6.7 MiB |
| 12 modes, 4096 states | one block, whose 16 kernels take `16 * 4096^2 * 16` B = 4 GiB, twice the default budget: refused | 2.48 s, 478 MiB |

The solver diagonalized the whole Fock space as one block. It takes
the finest of the particle-number sectors the terms of the Hamiltonian
keep: `N_up` and `N_down`, else `N`, else the fermion parity, else the
whole space (`conserved_blocks`).

#### `assemble_projected` from the transition table

| `p3-projected-6`, sector of 924 states, block of 400 | before | after |
|---|---:|---:|
| `assemble_projected` | 0.026 s | 0.012 s |
| peak RSS | 33.6 MiB | 16.6 MiB |

The dense block of the sectors, `|sector|^2` elements, is gone:
`T_to^dag D` (or `D T_from`) comes from the entries of the table, the
sums of `Matrix::matmul` in the same order, bit for bit over 16 pairs
of block bases and two operators. `p3-projected-7`, a sector of 3432
states and a block of 1225, takes 0.19 s and 154 MiB without the
dense block of 188 MiB; its baseline was not run.

#### `Lehmann::tau`: the factors of the columns once per pair

| `p4-tau-6`, 1001 points | before | after |
|---|---:|---:|
| `tau` | 0.787 s | 0.106 to 0.117 s |

`value` took an exponential per element; it takes one per column and
per row now, the same values bit for bit (64 channels on the 4-site
chain, 201 points and the anticommutators, hashed). The "`G(tau)` is
still bound by the memory bandwidth" of the section above was an
inference: with the kernels in the cache the time went to the
exponentials.

#### `lehmann_single`: the links borrowed, then no kernel of zeros

| `lehmann_single` | before | links borrowed | no kernel of zeros |
|---|---:|---:|---:|
| `p5-kernels-6-1` | 0.133 s, 48.4 MiB | 0.122 s, 40.9 MiB | 0.117 s, 40.4 MiB |
| `p5-kernels-6-2` | 0.245 s, 59.2 MiB | 0.204 s, 56.4 MiB | 0.190 s, 42.4 MiB |

The links were cloned once per channel; they are read where they are,
and a channel a pair does not connect gets no product. The last column
is the second change, measured in a copy of the tree next to its
baseline under the same load: a channel keeps no kernel on a pair of
blocks without both of its links there or with a kernel that vanishes
on it. `Pair.kernels` is a `Vec<Option<Matrix>>`, `None` where the zero
matrix stood, and every evaluation passes such a pair by (`term_list`
keeps its rows of zero terms).

| `p2-dmft-2` | before | after |
|---|---:|---:|
| `FullSpectrum`, 12 modes | 2.564 s, 476 MiB | 2.416 s, 209 MiB |

With the sectors of `N_up` and `N_down` one spin only leads a block to
each of its targets: of the 16 channels, 12 had a zero kernel on every
pair, 24 channel equivalents against the 8 connected ones, three
quarters of the kernels. On particle-number sectors a spin-off channel
is not zero element by element, both annihilators linking the same
pair of blocks with dense matrices in the eigenbases, and it keeps its
kernel. The values are those of the zero kernels bit for bit: 36
channels of the 3-site chain on its spin-resolved sectors, every
evaluation hashed before and after
(`a_channel_without_a_link_has_no_kernel` tells a pair without a link
from one with it).

#### The expectations of an operator diagonal in the Fock basis

| `p6-expectation-1024` | before | after |
|---|---:|---:|
| a number | 0.097 s | 0.007 s |
| a pair of numbers | 0.054 s | 0.003 s |

`rotated_diagonal` gives the diagonal of `V^dag D V` from the
transition table, the sums of `left_factor` and `Matrix::matmul` in
the same order (`expectation_is_the_rotated_dense_block`).

#### The propagator of a distinct step in one copy

| | before | after |
|---|---:|---:|
| `p7-steps-256-150`, peak RSS | 760 MiB | 612 MiB |
| `p8-observables-256-100-2`, peak RSS | 716 MiB | 617 MiB |

A block-diagonal step kept its propagator block by block and on the
whole space; the blocks are kept alone and placed on the layout when a
dense step needs them. The times went from 37.1 to 26.0 s and from 29.7
to 23.6 s with the change of `eigh`.

#### The steps of an evolution are billed

The Hamiltonian and the propagator of every distinct step join the
two-time estimate against the budget before the propagator is built:
`16 (dim^2 + sum_p d_p^2)` for a step that keeps the blocks, `32 dim^2`
for one that mixes them, and the history gets what is left of the
budget. This changes the contract pinned before by
`the_two_time_estimate_is_billed_before_the_first_step`, the budget
being the estimate and the steps now and the estimate alone before;
the user chose it (2026-12-05) after the estimate was found to leave
the 300 MiB of the 150 distinct steps of `p7-steps-256-150` unbilled.
The memory does not move: the budget is honest about the steps, it
does not free them, and `Evolution::memory_bytes` does not report
them.

#### Left as it is

A scalar observable stores its blocks like a tracked mode, 100 MiB for
100 steps on 256 states in `p8-observables-256-100-2`, although only
`expectation_matrix` reads them: the user keeps the storage as it is
(2026-12-05).

### The masked weights and the occupations from the kernels (2026-12-06)

`benches/capacity.rs` runs the cases `truncate-16` and `density-16`:
the 8-site Hubbard chain `t = 1`, `U = 4`, `mu = 2` at `beta = 20`, in
the 81 sectors of `N_up` and `N_down` (65,536 states, the largest sector
4900), the channel `(0, 0)` alone, the budget raised to 6 GiB through
`CAPACITY_BUDGET_GIB`. Release, the shortest of three runs per
evaluation. The two cases ran at the same time on the 18 cores, which
slowed the diagonalizations down.

#### `ThermalState::truncate` at `1e-8`

| `truncate-16` | plain | truncated |
|---|---:|---:|
| states keeping their weight | 65,536 | 8 |
| `lehmann_single` | 45.5 s | 46.3 s |
| `Lehmann::tau`, 101 points | 4.665 s | 0.009 s |
| `ThermalState::density_matrix`, one mode | 40.7 s | 42.5 s |
| `G(0^+)` | -0.500000000 | -0.499999991 |
| `G(beta)` | -0.500000000 | about -1e-9 |

`omitted = 1.85e-8`. The diagonalization took 452 s (a peak of
4.2 GiB), the whole case 13.6 min with a peak of 7.9 GiB for the two
states and the kernels.

`Lehmann::tau` passes the rows of the masked origins by: 518 times
faster. The masked `G(tau)` is the particle part alone, though. At half
filling and `beta = 20` the hole contribution, the value `-0.5` at
`tau = beta`, is carried by chains whose origin is a high-energy state
of the neighbouring sectors, of a population below `1e-8`: the masked
function falls from `-0.5` to `0` where the true one is symmetric,
`G(tau) = G(beta - tau)`. The truncation is exact for `tau` small
against `beta` (the error is bounded by `omitted` times the kernel on
the masked states, see `docs/conventions.md`) and useless near
`tau = beta` here. `density_matrix` does not profit: its time is that
of the connections of the mode, the loop over the weights being a small
part.

#### `Lehmann::n` against `ThermalState::n`

| `density-16`, the mode 0 | `ThermalState::n` | `Lehmann::n` |
|---|---:|---:|
| `beta = 20` | 36.983 s | 0.144 s |

257 times faster, the gate of 5 met: `ThermalState::n` connects the
mode block by block, two dense products per block, `Lehmann::n` sums
the kernels it already holds. Both give `<n_0> = 0.5`. The
diagonalization took 634 s here, `lehmann_single` 37.1 s.

### The finite-temperature Lanczos method (2026-12-06)

`ftlm` on the half-filled sector of the eight-site Hubbard chain,
`hubbard(8, 1.0, 4.0, 2.0)`, 12870 states: twenty random starts of a
Krylov dimension of 100, the feature `parallel` on 18 threads, release
(`cargo test --release the_half_filled_chain -- --ignored --nocapture`).

| `beta` | `E` | `C` | `S` |
|---|---:|---:|---:|
| 2 | -19.207 +- 0.048 | 3.00 +- 0.09 | 4.03 +- 2.32 |
| 5 | -20.063 +- 0.026 | 2.05 +- 0.24 | 1.48 +- 16.37 |

The twenty starts took 1.75 s. The energy and the heat capacity carry
the error of twenty samples; the entropy, the logarithm of the
partition function, does not: at `beta = 5` the exponential sits on a
few low-energy samples and its error bar is worthless with `R = 20`.
The entropy needs many more starts, or a low-temperature correction
outside the method.

Correction (2026-12-09): the error bars of the entropy in the table
above came from a gradient that missed the dependence of `U = A / Z` on
`Z`, `dS / dZ = 1 / Z` instead of `(1 - beta U) / Z`, and were larger
than the sampling error by the order of `1 + beta |E_min|`. The same
twenty starts with the gradient corrected, in release (2.47 s, another
test running beside):

| `beta` | `E` | `C` | `S` |
|---|---:|---:|---:|
| 2 | -19.207 +- 0.048 | 3.00 +- 0.09 | 4.03 +- 0.051 |
| 5 | -20.063 +- 0.026 | 2.05 +- 0.24 | 1.48 +- 0.090 |

The estimates are those of the first table. Twenty seeds of the same
twenty starts put the reported error of the entropy at `0.87` and
`0.99` of the scatter of the seeds at `beta = 2` and `5`, the energy at
`0.92` and `0.80`, the heat capacity at `0.92` and `0.86`: the entropy
carries the error of twenty samples like the other two, and the
sentences above on the entropy are withdrawn.

The statistical acceptance of the tests is the `Sz = 0` sector of the
spin-1/2 Heisenberg chain of ten sites (252 states), `R = 200`, five
seeds: 168.7 s in debug, one thousand tridiagonalizations of 252
vectors, each seed within four standard errors of the exact energy and
bond correlation, the mean of the five within two standard errors of
that mean. The test is ignored as heavy; a lighter copy, the chain of
nine sites (126 states), `R = 40`, three seeds, runs in the regular
suite with the module in 3 s.

### The executables (2026-12-06)

The five executables of `src/bin/` on their default command line and on
the reference command line of `tests/executables/expected/`: the
smallest of three runs in debug and of five in release, the binaries
run directly, 18 cores.

| program | command line | debug | release |
|---|---|---:|---:|
| `rusted-dmft` | default: `beta = 20`, 64 points, 27 iterations | 0.87 s | 0.14 s |
| `rusted-dmft` | reference: `beta = 10`, 32 points, 19 iterations | 0.51 s | 0.09 s |
| `rusted-impurity` | default: the Hubbard atom | 3.3 ms | 1.6 ms |
| `rusted-impurity` | reference | 2.9 ms | 2.0 ms |
| `rusted-spin` | default: the chain of 8 sites, 16 pairs per sector | 0.20 s | 0.04 s |
| `rusted-spin` | reference: the ring of 6 sites | 5.3 ms | 1.7 ms |
| `rusted-quench` | default: the dimer, 101 times | 3.5 ms | 2.1 ms |
| `rusted-quench` | reference | 2.1 ms | 1.9 ms |
| `rusted-xas` | default: `siam`, 101 energies, 3 incident ones | 6.0 ms | 2.6 ms |
| `rusted-xas` | reference | 4.2 ms | 2.3 ms |
| `rusted-xas` | `1v1c` on the default grids | 68 ms | 14 ms |

The whole of `tests/executables.rs`, thirty-six runs of the programs,
the five of a refused command line included, and their comparisons,
takes 1.2 s in debug. The release build of the five
binaries takes 9.5 s once the library is built. The DMFT loop is the
only program whose time is not that of its start: each of its
iterations solves the impurity on a bath of three levels per spin, eight
modes, and fits the bath again.

### The superconducting impurity (2026-12-06)

The Nambu star bath of `src/dmft/bath_nambu.rs` fitted to the Bethe
hybridization function of `t = 1` and `mu = 0.3` at `beta = 20` on the
first 32 Matsubara points, `BathFitOpts` by default: the largest
deviation from the data relative to its largest entry, and the time in
debug. The grid is `[-2, -0.25, 0.25, 2]`, the levels are built one at
a time over `[0.25, 2]`.

| levels | deviation | time |
|---:|---:|---:|
| 2 | 1.50e-2 | 0.06 s |
| 3 | 7.28e-4 | 0.17 s |
| 4 | 1.06e-5 | 0.47 s |
| 6 | 1.07e-6 | 2.4 s |
| 8 | 8.43e-7 | 10.7 s |
| 10 | 1.11e-6 | 21.6 s |

Up to four levels the deviation is the smallest one a bath of positive
residues reaches, found independently with a general least squares over
the same parametrization in Python; beyond it stays near `1e-6`, the
fit ends in a local minimum. A fit that starts from the energies of a
bath fitted before, the second iteration of a loop on, took 81 ms for
three levels.

The loop of `bethe_sc_dmft` in debug. The normal branch and `bethe_dmft`
agree step by step on the repulsive Hubbard atom `U = 3`, 25 iterations
with the linear mixing of `0.5`, the test with both mixings in 7.5 s.
`U = 0` without a source ends at a Green's function that deviates from
the continuous one by `0.047` with three fitted levels on
`uniform_grid(-2, 2, 3)`: the discretization error of that bath, whose
normal fit deviates by `0.026` at the lattice solution. At the
continuous solution one application of the map moves by `0.028` with
three levels and by `0.0029` with four, the Nambu fit by `6.7e-4` and
by `9.8e-6`.

The attractive Hubbard atom `U = -2` at `beta = 20` with one fitted
level ends superconducting: 168 iterations with the linear mixing of
`0.3` from a seed of `0.1`, 24 with the Broyden mixing of `0.5` and a
memory of 5 from a seed of `0.5`, the pairing order parameter `0.78474`
in both and the Nambu Green's functions equal within `1e-6`, the test
in 3.9 s. A seed of `0.1` with the Broyden mixing ends at the normal
solution: the basin of the superconducting answer is narrow with a bath
of one level. Three levels are out of reach of the dense solver: the
residues of full rank make fourteen modes, the first iteration took
275 s and the second asked for 5 GiB against the budget of 2 GiB.

## Phase 1 acceptance (2026-12-08)

The records of the first segment of the scale-up, made on 2026-12-08:
the Lanczos search, the finite-temperature Lanczos method without the
Krylov bases, the block Davidson method, the momentum block of the
thirteen-site Hubbard ring, the two sectors of `1e7` states, the two
benchmarks in full and the acceptance cases at `1e7` states. The cases
that must pass are on their own in the sections that follow; those of
`1e7` states are written and not run.

### The Lanczos search after the thick restart (2026-12-08)

The thick restart and the verification search were built into
`src/linalg/lanczos.rs` without a change of the run that never
restarts: the golden values of three fixed cases, recorded before the
change, are reproduced to the bit. The lowest five eigenpairs of the
4900-state block of the 8-site Hubbard chain, the test
`lowest_five_of_the_4900_block`, take that path, the default budget
holding the 300 vectors asked for. `cargo test --release --lib --no-run`,
then the binary with `--ignored --exact
linalg::lanczos::tests::lowest_five_of_the_4900_block --nocapture`,
under `/usr/bin/time -v`.

| stage | time |
|---|---:|
| `lanczos`, 165 iterations, residuals below 2.6e-13 | 0.643 s |
| the dense spectrum, `eigh` of the 4900 x 4900 block | 155.8 s |
| the whole test | 157.0 s |

The peak resident set of the process is 1,525,776 KiB, the dense
spectrum and its copies: the search itself holds its basis of 165
vectors, 12.9 MB.

### The finite-temperature Lanczos method without the Krylov bases (2026-12-08)

`ftlm-12870`: the `Sz = 0` sector of the spin-1/2 ring of 16 sites,
12,870 states, 20 random starts of a Krylov space of 100 vectors at
`beta = 5`, the Hamiltonian its own observable; `ftlm-free-12870`: the
same with a budget of seven vectors per start, which holds the start
vectors without their Krylov bases. `cargo bench --bench capacity --
<case>`, the release profile of `cargo bench`.

| case | budget | before | after |
|---|---|---:|---:|
| `ftlm-12870` | default, the bases kept | 2.615 s, 429,560 KiB | 2.429 s, 430,152 KiB |
| `ftlm-free-12870` | `7 * 12870 * 16` bytes | refused, `CapacityExceeded { requested: 20592000, limit: 1441440 }` | 1.232 s, 37,120 KiB |

Both cases print the same sums to the six digits of the bench, `Z =
1.620992 +- 0.267406`, `E = -6.990245 +- 0.024885`, `C = 1.9779 +-
0.2182`, and the stored case the same numbers before and after the
change. The free path handles one start vector at a time, its budget
holds one sample, and spends no time on the reorthogonalization.

### The block Davidson method on a Kanamori block (2026-12-08)

`davidson-kanamori`: a block of the Kanamori atom, five orbitals with
`U = 4`, `U' = 2`, `J = 1`, at five electrons and `Sz = 1/2`, 100
states, its diagonal 16, 18 or 20 and four to seven entries per row;
the lowest five eigenpairs at a residual of `1e-10`, by the Lanczos
search and by the block Davidson one of two correction vectors. `cargo
bench --bench capacity -- davidson-kanamori`.

| method | products | seconds | residual of the lowest pair |
|---|---:|---:|---:|
| Lanczos | 100 | 0.009 | 5.2e-15 |
| Davidson, block 2 | 20 | 0.000 | 1.4e-14 |

`E0 = 10.000000000` with both. The Lanczos search ends with the
complete space, the Davidson one at the twenty products the depth rule
asks for.

### The momentum block of the thirteen-site Hubbard ring (2026-12-08)

The momentum `6` block of the sector of 6 spin-up and 6 spin-down
electrons of the 13-site Hubbard ring (`t = 1`, `U = 4`, `mu = 2`):
2,944,656 states, the block held as the orbits the momentum keeps,
226,512 states, its lowest eigenpair by `diagonalize_lowest` on the
structured projection, nothing dense generated. The ignored test
`spectrum::partial::tests::the_momentum_block_of_the_thirteen_site_ring`
of the release profile: `cargo test --release --lib -- --ignored
--nocapture the_momentum_block_of_the_thirteen_site_ring`.

| stage | seconds | peak resident memory |
|---|---:|---:|
| `Sector::new`, the 2,944,656 states | 0.156 | |
| `Translation::new` and `projection(6)`, the block of 226,512 states | 1.610 | |
| `diagonalize_lowest`, 100 iterations, `E0 = -32.353917567`, residual `1.874e-11` | 261.281 | 0.853 GiB |

Recorded without a threshold; the peak is under the 8 GiB the test
asserts. The whole run took 263.1 s of wall time and 56 m 10 s of
processor time, the threads of the feature `parallel` on the rows of
the sector: one product walks the 2,944,656 states once per term of the
Hamiltonian.

### The stages of the two sectors of `1e7` states (2026-12-08)

Measured before the runs of the acceptance, so that the times of its
cases could be foreseen. The bench gives what the public interface
allows: `cargo bench --bench capacity -- <case> brief` ends
`lanczos-26-heisenberg` and `lanczos-14-hubbard-ring` after a short
search, the lowest state looked for in a basis of 25 vectors with one
thick restart allowed, which the search refuses once the restart is
spent (`NotConverged`, by design); the stage lines hold the seconds and
the resident memory in kB. What only the crate can measure is in the
two ignored tests of `ops::action`, `cargo test --release --lib --
--ignored --nocapture --exact ops::action::tests::<name>`: the operator
with its Hermiticity check, a product, and a product on a million rows
split into the position lookups it makes, timed alone, and the rest,
the collection of the rows (three measurements each, the smallest
kept).

| stage | Heisenberg ring, 26 sites, `Sz = 0` | Hubbard ring, 14 sites, `(7, 7)` |
|---|---:|---:|
| the sector, 10,400,600 / 11,778,624 states | 0.387 s | 0.615 s |
| the projection: `Z2::new`, the even block of 5,200,300 states / `Translation::new`, the momentum block `0` of 841,332 states | 11.896 s | 6.978 s |
| one million position lookups | 0.454 s | 0.483 s |
| the arithmetic of a reorthogonalization step, a vector against five others | 0.365 s | 0.431 s |
| the operator with its Hermiticity check, the rows path | 70.4 s | 106.6 s |
| a product, the rows path, the threads of `parallel` on the rows | 6.397 s | 8.977 s |
| a product on a million rows, one thread | 3.330 s | 5.373 s |
| the lookups it makes, timed alone | 3.208 s | 4.512 s |
| the collection of the rows, the rest | 0.122 s | 0.861 s |
| one reorthogonalization step against the basis, 25 / 21 vectors | 0.208 s | 0.244 s |
| the short search, 25 / 38 recursion products with the operator built | 234.256 s | 456.441 s |
| the peak resident memory of the bench, the search in a budget of 5 GiB | 5.04 GiB | 5.62 GiB |
| the peak resident memory of the test of `ops::action` | 4.500 GiB | 4.394 GiB |

The product is the position lookups: 96% of it on the Heisenberg
sector and 84% on the Hubbard one, one thread, the collection of the
rows the rest. A recursion step of the search costs about 6.3 s on the
Heisenberg sector and 8.7 s on the Hubbard one (the short search without
the operator built, by its recursion products), where the model of the
plan, made before any measurement at this size, foretold 1.8 to 6 s.
The times of the cases foreseen from these numbers, before they ran:

| case | recursion products foreseen | time foreseen |
|---|---:|---:|
| `hubbard_l12_ring_lowest` | about 220, one pass without a restart | 3 min |
| `hubbard_l12_ring_thermal_ftlm` | about 600 | 7 min |
| `hubbard_l8_projected`, `su2_l8_block` | small blocks | 5 min |
| `hubbard_l12_ring_momentum` | 12 blocks of about 80 each | 12 min |
| `heisenberg_l26_ftlm` | 200, two shards, the path without a basis | 25 min |
| `heisenberg_l26_lowest` | about 220, the main search and its verification | 25 min |
| `heisenberg_l26_thermal` | about 440 | 50 min |
| `heisenberg_l26_parity`, `hubbard_l14_momentum`, `hubbard_l14_parity` | about 220 each | 20 to 40 min each |
| `hubbard_l14_lowest` | about 300 | 45 min |

### `ftlm-26-heisenberg` in full (2026-12-08)

The bench binary alone, of `cargo bench --bench capacity --no-run`,
under `/usr/bin/time -v`, at the request of the user: the computation
of the case `heisenberg_l26_ftlm` of the acceptance, the finite
temperature Lanczos method with four random start vectors of a Krylov
space of 50 in two shards, after the stages the bench shares.

| stage | seconds | the peak resident set so far |
|---|---:|---:|
| the sector, 10,400,600 states | 0.576 | 0.16 GiB |
| one million position lookups | 0.851 | 0.16 GiB |
| the shard 0 of the two | 902.659 | 0.78 GiB |
| the shard 1 of the two | 843.579 | 0.78 GiB |

29:07.68 in all, the processor time of 5 h 49 min, about
12 cores on the average; `emin = -11.553638455913`, `E(0) = -0.260510`,
`E(5) = -11.206938`, `E(20) = -11.528138`, `S(0) = 16.157374`, the
values of the case of the acceptance, whose shards took 902.9 s and
852.5 s. A first start was stopped after two minutes and begun again:
the monitor of the process watched the wrapper `/usr/bin/time`, not the
bench (the section in the evidence of step 13); the bench was not at
fault.

### `lanczos-26-heisenberg` in full (2026-12-08)

The bench binary alone, of `cargo bench --bench capacity --no-run`,
under `/usr/bin/time -v`, at the request of the user: after the stages
the bench shares, the computation of the case `heisenberg_l26_lowest`
of the acceptance, the lowest state of the sector in a budget of 5 GiB.

| stage | seconds | the peak resident set so far |
|---|---:|---:|
| the sector, 10,400,600 states | 0.733 | 0.16 GiB |
| the even parity block, 5,200,300 states | 14.402 | 0.93 GiB |
| one million position lookups | 0.541 | 0.93 GiB |
| the arithmetic of a reorthogonalization step | 0.767 | 1.48 GiB |
| the search, the main pass and its verification | 2112.241 | 5.20 GiB |

The parity block is dropped once timed: the search runs on the whole
sector, as the case of the acceptance does.

35:29.65 in all, the processor time of 6 h 33 min, about
11 cores on the average; 213 recursion products, `E0 = -11.553638852185`,
the residual `2.733e-11`, the values of the case of the acceptance, whose
search took 2,048.8 s; the peak resident set 5.20 GiB, above the
4.81 GiB of that case as the short search of the bench was (5.04 GiB).

### The acceptance cases at `1e7` states (2026-12-08)

`tests/scale.rs`, each case on its own in release, on the test binary
of `cargo test --release --test scale --no-run`, under `/usr/bin/time
-v` and `timeout 2h`, one test a run (`--exact`). `iterations` counts
the recursion products of the passes, the thick restarts and the
verification pass included; the seconds are those of the whole case.
The twelve cases were run, seven in a first wave and five later at the
request of the user. The four full runs of the bench were left undone
with the leave of the user, the whole set taking hours at the 6 to 10
s a product of these sectors; `ftlm-26-heisenberg` and
`lanczos-26-heisenberg` ran in full later, at the request of the user
too (the sections before).

| case | the quantities of its gate | `iterations` | seconds | peak |
|---|---|---:|---:|---:|
| `su2_l8_block` | the lowest pair of the `S = 0` block, 1,764 states, `-4.603526299989`, the sector's own within `-1.8e-15`; residual `1.3e-11` | 60 | 9.4 | 2.67 GiB |
| `hubbard_l12_ring_lowest` | `E0 = -6.920353562419`, `+4.6e-13` against the reference; residual `5.2e-11` | 115 | 91.7 | 1.54 GiB |
| `hubbard_l12_ring_thermal_ftlm` | `emin` `+5.1e-13` against the reference; the entropy at `beta = 0` off `ln D` by `+2.1e-14` | | 216.0 | 2.96 GiB |
| `hubbard_l12_ring_momentum` | the twelve momentum blocks, 71,112 to 71,188 states, their residuals at most `9.7e-11`; the smallest of their lowest eigenvalues `-6.920353562419`, the reference | 75 to 120 a block | 957.2 | 0.30 GiB |
| `hubbard_l8_projected` | 36 blocks, the momentum and the parity ones of four sectors; every mean within `1e-9` relatively of the dense projection, the largest difference met `1.2e-7`, an error bar within the rounding of its samples | | 1,076.0 | 0.64 GiB |
| `heisenberg_l26_lowest` | `E0 = -11.553638852185`, `-2.6e-13` against the reference; residual `2.7e-11` | 213 | 2,048.8 | 4.81 GiB |
| `heisenberg_l26_ftlm` | with the gate the user set on `emin`: `+3.963e-7` against the reference, at most `1e-6` and not below it beyond `1e-8` (the plan asked `1e-8`); the entropy `+3.6e-15`, `E(0) = -0.260510`, `E(5) = -11.206938 +- 0.039721`, `0.347` above the ground state (at most `0.7`), `E(20) = -11.528138 +- 0.006138`, `0.026` above it (at most `0.25`) | 200, four starts of 50 in two shards, 902.906 s and 852.486 s | 1756.0 | 0.78 GiB |
| `hubbard_l14_momentum` | `E0 = -8.088349103862`, `-3.9e-13` against the reference; residual `2.8e-11` | 85, one pass without a restart | 1,137.4 | 3.08 GiB |
| `heisenberg_l26_parity` | `E0 = -11.553638852185`, `-3.1e-13` against the reference; residual `4.4e-11` | 170 | 1,570.9 | 2.99 GiB |
| `hubbard_l14_parity` | `E0 = -8.088349103862`, `-3.3e-13` against the reference; residual `1.8e-11` | 249 | 3,294.0 | 3.12 GiB |
| `heisenberg_l26_thermal` | `emin = -11.553638852185`, `-1.9e-13` from the reference; two states kept, the highest `-11.384556427953`, their residuals `2.4e-12` and `1.8e-11` | 461, the two searches and their verification passes | 3,816.0 | 4.35 GiB |
| `hubbard_l14_lowest` | `E0 = -8.088349103863`, `-7.8e-13` against the reference; residual `4.7e-11` | 288 | 2,617.7 | 4.75 GiB |

Not run: of the bench, two cases in full, `thermal-26-heisenberg`
and `lanczos-14-hubbard-ring`. `hubbard_l8_projected` ran while the
closing tests of the documentation step did, and took longer for it.

The lowest state of the `Sz = 0` sector of 26 spins `1/2`: 213
recursion products for the main search, the verification pass and its
checks, 34 min; the peak of 4.81 GiB is the 21 vectors of the basis, the
sector and the vectors of the block, within the budget of 5 GiB.

The ground state of the `(7, 7)` sector of the Hubbard ring of 14
sites lies in the block of the momentum `0`, 841,332 states: 85
products in one pass, without a restart, 19 min at about 12 s a
product; the peak of 3.08 GiB. The case ran later, at the request of
the user, under a load of the machine of about 20, with a line on its
progress every 30 s (`watch` of `tests/scale.rs`): the operator was
built in about 85 s, then the products.

The ground state of the `Sz = 0` sector of 26 spins `1/2` lies in the
even block of the rotation by `pi` about the `x` axis, 5,200,300
states, no fixed point: 170 products in two passes, the search and its
verification, 26 min; the peak of 2.99 GiB, in the default budget (a
basis of 18 vectors, thick restarts). The case ran at the request of
the user too, with the line of progress: the operator in about 60 s on
about three cores, then about 9 s a product.

The ground state of the `(7, 7)` sector of the Hubbard ring of 14
sites lies in the even block of the spin inversion, 5,891,028 states
with 3,432 fixed points: 249 products in two passes, the search and
its verification, 55 min; the peak of 3.12 GiB, in the default budget
(a basis of 15 vectors, thick restarts). It ran at the request of the
user too, with the line of progress: the operator in about 60 s on one
core, then about 13 s a product, the machine loaded up to 48 by other
work and leaving this run seven to twelve cores.

The thermal enumeration of the `Sz = 0` sector of 26 spins `1/2` at
`beta = 40`, two states kept: `emin` `-1.9e-13` from the reference, the
second state `-11.384556427953`, their residuals `2.4e-12` and
`1.8e-11`; 461 products, the two searches and their verification
passes, 64 min; the peak of 4.35 GiB, the budget of 4 GiB holding the
vectors of the solver, the operator and the kept states beside it. It
ran at the request of the user too, with the line of progress: the
operator in about 90 s, then about 8 s a product.

The ground state of the `(7, 7)` sector of the Hubbard ring of 14
sites on its whole 11,778,624 states: 288 products in two passes, the
search and its verification, 44 min; the peak of 4.75 GiB within the
budget of 5 GiB. It ran last, at the request of the user too, with the
line of progress: the operator in about 60 s on one core, then about
9 s a product.

The gate of `heisenberg_l26_ftlm` on `emin` does not fit the method.
`emin` is the lowest Ritz value met, here of four random start vectors
in a Krylov space of 50 on the whole sector, not a converged
eigenvalue: the lowest state of the same sector needs 105 products for
a residual of `1e-10`. The gate was set from the reference run on the
orbits of the momentum `pi`, 400,024 states, where 50 steps reach
`2.7e-13` of the ground state; a random start vector of the whole
sector, all momenta, converges more slowly, and the reference FTLM
itself, with 60 vectors and six starts, has one shift `5e-8` above the
ground state (`ref_thermal.txt`). The path is not the cause: with the
bases kept and with the free recurrence `emin` is the same at every
Krylov dimension on the rings of 14 and 18 sites (the `Sz = 0` sectors
of 3,432 and 48,620 states, four random starts):

| Krylov dimension | 40 | 50 | 60 | 70 | 80 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| 14 sites, both paths | `+1.7e-9` | `-2e-14` | `-2e-14` | | | |
| 18 sites, both paths | `+3.9e-10` | `1e-14` | `1e-14` | `1e-14` | `1e-14` | `1e-14` |

`emin - E0`, the two paths equal to `1e-14` in every entry. A run of
the two paths on the sector of 26 sites itself was not completed: its
preliminary search for `E0`, in the default budget, was refused at its
verification (`CapacityExceeded { requested: 2163324800, limit:
2147483648 }`, thirteen vectors against the twelve the budget holds).
The gate was left as the plan wrote it for the user to decide, and the
user set it on 2026-12-08: the Krylov space of 50 kept, `emin` at most
`1e-6` above the reference and not below it beyond `1e-8`. The case ran
again with that gate and passes (the row above; the first run, with
the gate of the plan, took 30:25.41).

## Phase 2 acceptance (2026-12-09)

`tests/scale_phase2.rs`, five cases on their own in release, on the test
binary of `cargo test --release --test scale_phase2 --no-run`, under
`/usr/bin/time -v` and `timeout 2h`, one test a run (`--exact`); the
seconds are those a case prints from its start to its end, the peak
the resident memory `/usr/bin/time` reports at its exit. No gate is
set on the seconds. The references come from
`tools/edref/python/ref_phase2.py`, independent of RustED (numpy and
scipy), run with the project environment
`tools/edref/env-edrixs/bin/python -B`, one case a run; its output is
kept at the end of this section. The five cases ran twice, before and
after the lines on their progress were added to the file; the rows are
of the second run. The Hubbard models are at `t = 1`, `U = 4`,
`mu = 0`, the spin ring at `J = 1`, `delta = 1`, no field.

| case | the quantities of its gate | seconds | peak |
|---|---|---:|---:|
| `time_reversal_hubbard_square4x3` | the `(2, 2)` sector of the `4 x 3` torus under the flux `0.5`, 4,356 states, `T^2 = +1`; the deviation of `T H T^-1 - H` `2.0e-15`, at most `1e-10`, the reference `0`; under the flux `0.25` refused, the deviation `2`, the reference `2.0` | 3.1 | 0.01 GiB |
| `tpq_heisenberg_l22` | the `Sz = 0` sector of the ring of 22 spins, 705,432 states, two start vectors of a Krylov space of 100; the energy at `beta = 10` `-9.707967792 +- 2.216e-2`, `+3.268e-2` from the reference `-9.740649523`, the window `4.870e-2`; at `beta = 20` `-9.774466470 +- 5.614e-3`, `+8.091e-3`, the window `4.891e-2` | 46.0 | 2.39 GiB |
| `conductivity_hubbard_l12` | the block of the momentum `0` of the `(6, 6)` sector of the Hubbard ring of 12 sites, 71,188 states: `<tau> = 11.407132076`, `D_opt = 0.089723751`, the sum rule `2.986380194`, its residual `1.8e-15`, at most `1e-6` of it; 200 lines, 70 of a weight above `1e-6`; the reference `<tau>` and `D_opt` the same nine digits | 251.4 | 0.53 GiB |
| `ltlm_heisenberg_l22` | the same sector, four low states, the reference within `1e-12`, their residuals at most `5.4e-11`, the cap reached; at `beta = 10` the energy `-9.742722920 +- 1.513e-3`, `-2.07e-3` from the reference `-9.740649523 +- 1.365e-3`, the window `7.220e-3`, the entropy `0.627660562 +- 1.835e-2`, the reference `0.652010939 +- 1.660e-2`, the window `8.750e-2`; at `beta = 20` the energy `-9.782564478 +- 1.414e-5`, `-6.7e-6` from the reference `-9.782557755 +- 1.515e-5`, the window `1.737e-4`, the entropy `0.106915933 +- 3.137e-4`, the reference `0.107062734 +- 3.368e-4`, the window `2.638e-3` | 380.5 | 4.45 GiB |
| `momentum2d_hubbard_square4x4` | the block of the momentum `(0, 0)` of the `(4, 4)` sector of the `4 x 4` torus, 3,312,400 states: 207,184 states, the dimension of the reference; `E0 = -17.534897796641`, `-2.2e-13` against the reference; residual `4.0e-11`; 75 recursion products | 438.9 | 0.99 GiB |

The five passed. Not run: `ltlm_heisenberg_l26` and
`dynamics_heisenberg_l26`, the `Sz = 0` sector of the ring of 26 spins,
written only; they are not among the cases that must pass, so a case is
run by its name. In the first run, without the lines on the progress,
the cases took 1.8, 39.1, 228.4, 435.6 and 491.1 s with the peaks 0.01,
2.40, 0.53, 4.47 and 0.99 GiB; the printed quantities were the same, the
estimates depending on the seed only.

What the lines on the progress tell, printed every 30 s: the processor
time of the process and its resident memory. In
`momentum2d_hubbard_square4x4` the sector, the two translations and the
block of 207,184 states took 6 s; the first 30 s of the search ran at
1 core in 0.65 GiB, the following 390 s at 13 to 16 cores, the resident
memory rising from 0.76 to 0.98 GiB. In `ltlm_heisenberg_l22` the first
240 s ran at 11 to 14 cores in 0.5 to 1.2 GiB, then 30 s at 2 cores
while the resident memory rose to 3.13 GiB, then 90 s at 3 cores in
4.36 to 4.37 GiB. In `conductivity_hubbard_l12` the first 120 s ran at
11 to 14 cores, 60 s at 5 to 6, the last 30 s at 14, in 0.19 to 0.27
GiB.

The lowest state of the block of the momentum `0` of the Hubbard ring of
12 sites is not the ground state of the ring: `-6.670141145793` against
`-6.920353562419`, which lies in the block of the momentum `pi`, as a
ring of `4 n` sites has its ground state at the flux `pi`. The case
closes the sum rule on the lowest state of the momentum `0`, as the plan
wrote it; the sum rule is an identity of the spectral measure and closes
on the lowest state of any block. The gate was left as the plan wrote it
for the user to decide whether the case should take the block of the
momentum `pi` instead.

The user chose to add a case on that block and to keep this one:
`conductivity_hubbard_l12_pi`, run on 2026-12-09 on the binary of the
final file, in the same way as the five.

| case | the quantities of its gate | seconds | peak |
|---|---|---:|---:|
| `conductivity_hubbard_l12_pi` | the block of the momentum `pi` of the `(6, 6)` sector of the Hubbard ring of 12 sites, 71,188 states, the dimension of `ref_orbits.txt`; its lowest state `-6.920353562419`, `+3.5e-13` from the ground state of the ring, the residual `5.8e-11` in 75 recursion products; `<tau> = 11.672063631` and `D_opt = -0.114030713`, of it degenerate `0`, the nine digits of the script; the sum rule `3.055739113`, the residual `1.8e-15`; 200 lines, 68 of a weight above `1e-6` | 268.3 | 0.65 GiB |

It passed. The search of the ground state took the first 60 s at about
12 cores in 0.20 GiB; the conductivity the following 210 s at 11 to 14
cores, one interval of 30 s at 6, the resident memory rising from 0.20
to 0.32 GiB.

The script, in the project environment, under `/usr/bin/time -v`:

| case | seconds | peak |
|---|---:|---:|
| `check` | 4.3 | 0.09 GiB |
| `time_reversal` | 1.8 | 0.86 GiB |
| `ltlm` (the reference of `tpq` too) | 89.7 | 0.80 GiB |
| `conductivity` | 28.4 | 0.60 GiB |
| `conductivity_pi` | 26.9 | 0.61 GiB |
| `momentum2d` | 59.0 | 2.78 GiB |

`check` runs the machinery against dense constructions on small
lattices: the hops against the Jordan-Wigner tensor products, the blocks
of the momentum zero of a ring and of two tori against the traces of
the group and three defects (`1e-14`), and the correction against the
exact spectrum of the ring of 12 spins with the eigenvectors of the
complement as its start vectors (`1e-9`). The reference lines were the
same with the `python3` of the system, of another scipy.

Two errors of the script were caught by its disagreement with RustED on
the case of the conductivity, the sum rule of RustED closing in both:
the ground state was searched with the hopping alone, the interaction
left out; and the bond across the boundary of the ring carried its
current with the displacement of the other bonds, against the Peierls
substitution. That current is not translation invariant: its projection
on the block of the momentum `0` is `1 - 2 / 12` of the current, and
`S = sum_m |J_0m|^2 / (E_m - E_0)` and `<J^2>` came out at `25 / 36` of
theirs, `3.213111824` for `4.626881027`. With the two corrected the
`D_opt` of RustED is the one of the script to the nine digits printed,
`<tau>` too: two constructions of the block and of the measure, the
orbits of the translation in real arithmetic on the one side and the
structured projection in complex arithmetic on the other.

The output of the script, the project environment:

```text
[time_reversal] the (2, 2) sector of the 4 by 3 torus: 4356 states, T^2 = +1 on 4356 of them
[time_reversal] the flux 0.5, 6 flux quanta on 12 plaquettes: the largest element of H 8.0, of T H T^-1 - H 0.0e+00
[time_reversal] the flux 0.25, 3 flux quanta on 12 plaquettes: the largest element of H 8.0, of T H T^-1 - H 2.0e+00
[time_reversal] the whole case: 1.4 s, the peak 0.86 GiB

[ltlm] the Sz = 0 sector of the ring of 22 spins: 705432 states, 8834696 entries, one-sided Hermiticity defect 2.9e-15
[ltlm] the table: 1.6 s, the peak 0.35 GiB
[ltlm] the low state 0: E = -9.786880651766, residual 2.1e-11, 80 steps
[ltlm] the low state 1: E = -9.588107240606, residual 1.4e-11, 90 steps
[ltlm] the low state 2: E = -9.471090152201, residual 1.4e-11, 90 steps
[ltlm] the low state 3: E = -9.334834758319, residual 1.9e-12, 100 steps
[ltlm] a start vector: 707182.494443 of its norm off the low states
[ltlm] a start vector: 706690.464647 of its norm off the low states
[ltlm] a start vector: 706337.857960 of its norm off the low states
[ltlm] a start vector: 705120.535901 of its norm off the low states
[ltlm] a start vector: 704627.610254 of its norm off the low states
[ltlm] a start vector: 705577.696050 of its norm off the low states
[ltlm] a start vector: 707735.337136 of its norm off the low states
[ltlm] a start vector: 705547.017595 of its norm off the low states
[ltlm] the recursion products: 87.7 s, the peak 0.80 GiB
[ltlm] beta = 10: energy -9.740649523005 +- 1.365e-03, entropy 0.652010938993 +- 1.660e-02
[ltlm] beta = 20: energy -9.782557755371 +- 1.515e-05, entropy 0.107062734003 +- 3.368e-04
[tpq] beta = 10: the energy of reference -9.740649523005, the window 5e-3 max(1, |E|) = 4.870e-02
[tpq] beta = 20: the energy of reference -9.782557755371, the window 5e-3 max(1, |E|) = 4.891e-02
[ltlm] the whole case: 87.7 s, the peak 0.80 GiB

[conductivity] the tables: 853776 states, 11176704 entries: 3.5 s, the peak 0.57 GiB
[conductivity] the block of the momentum 0: 71188 states, 71188 by the traces, the defect of the block 7.8e-13
[conductivity] the ground state: E0 = -6.670141145793 (the Hamiltonian on the sector -6.670141145793), residual 1.1e-12, 90 steps
[conductivity] <tau> = 11.407132076129, <J^2> = 16.689245736
[conductivity] the ground state: 4.3 s, the peak 0.57 GiB
[conductivity] the dimension 40: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 60: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 80: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 100: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 120: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 150: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 200: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 250: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] the dimension 300: the measure sums to 16.689245736, S = 4.626881027, D_opt = 0.089723751
[conductivity] pi <tau> / V = 2.986380194, 2 pi D_opt + 2 pi S / V = 2.986380194
[conductivity] the whole case: 20.1 s, the peak 0.60 GiB

[momentum2d] the sector: 3312400 states, the table 88109840 entries: 18.5 s, the peak 2.78 GiB
[momentum2d] the orbits: 16.3 s, the peak 2.78 GiB
[momentum2d] one-sided Hermiticity defect 2.9e-15, the defect of the block 7.8e-13
[momentum2d] the dimension of the block (0, 0): 207184 by the orbits, 207184 by the traces; 207184 orbits, 3312400 states
[momentum2d] the checks: 3.3 s, the peak 2.78 GiB
[momentum2d] the lowest eigenvalue of the block (0, 0), 207184 states: -17.534897796641, residual 4.1e-12, 80 steps
[momentum2d] the whole case: 20.3 s, the peak 2.78 GiB

[conductivity_pi] the tables: 853776 states, 11176704 entries: 3.1 s, the peak 0.57 GiB
[conductivity_pi] the block of the momentum pi: 71188 states, 71188 by the traces, the defect of the block 7.7e-13
[conductivity_pi] the ground state: E0 = -6.920353562419 (the Hamiltonian on the sector -6.920353562419), residual 1.4e-12, 80 steps
[conductivity_pi] <tau> = 11.672063630562, <J^2> = 20.332579912
[conductivity_pi] the ground state: 6.1 s, the peak 0.57 GiB
[conductivity_pi] the dimension 40: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 60: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 80: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 100: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 120: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 150: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 200: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 250: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] the dimension 300: the measure sums to 20.332579912, S = 7.204400371, D_opt = -0.114030713
[conductivity_pi] pi <tau> / V = 3.055739113, 2 pi D_opt + 2 pi S / V = 3.055739113
[conductivity_pi] the whole case: 26.9 s, the peak 0.61 GiB
```

## Phase 3 acceptance (2026-12-09)

The third segment is the spectroscopy on the atomic data: the table of
EDRIXS built into the crate, the Voigt line shape, a width varying with
the energy and the local axes, the magnetic dipole and the octupole, the
photoemission, the phonon satellites, the Clebsch-Gordan coefficients,
the free coupling trees, the `jj` basis and the crystal field of the `f`
shell, the orbital SU(N). Its cases are unit tests and integration
tests; one is ignored and runs in a release build alone. The seconds are
those of a debug build, the release ones in brackets.

| suite | the cases | seconds | release |
|---|---|---:|---:|
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 9.68 | 1.05 |
| `cargo test --release --test edrixs_fixtures -- --ignored` | 1 passed, `the_quadrupole_absorption_of_cerium_by_lanczos` | | 43.81 |
| `spectra_from_atom_data` alone | the `d^8` ion of nickel, 45 initial and 60 core-hole states, the dipole absorption in five channels and the scattering in four channels at eight incident energies, on the two paths; the `f^1` ion of cerium, 14 and 546 states, the quadrupole absorption in five channels, the isotropic one by six photon frames, on the path of the diagonalization | 5.34 | 0.65 |
| `cargo test --lib spectroscopy::xps` | 4 | 0.26 | 0.05 |
| `cargo test --lib spectroscopy::vibronic` | 6 | 2.76 | 0.34 |
| `cargo test --test executables` | 11 | 1.87 | |
| `cargo test --lib` | 760 passed, 0 failed, 12 ignored | 229.54 | |

The ignored case is the ten spectra of the `f^1` ion on the Lanczos
path, four polarized channels and six frames of the isotropic one.
`xas_lanczos` builds the action of the Hamiltonian of the core-hole
states, 1,273 terms on 546 states, at every call: 4.3 s to 5.0 s a
spectrum in a release build and 38 s to 50 s in a debug one, the path of
the diagonalization of a spectrum 0.03 s. The dimension of the Krylov
space is no part of it, 250 vectors giving the spectra of 546 within
`1e-13` in the same seconds. The memory is small, 33 MB. Before the case
was split off, the test took 416 s alone in a debug build; it is left to
a release build by decision, the path of the diagonalization staying in
the debug suite.

The references come from `tools/edref/python/edrixs_ref.py`, run with
the project environment `tools/edref/env-edrixs/bin/python -B`, the
fourteen spectra cases in 12.6 s and 340 MB at the peak. The two ions
take every atomic parameter from `get_atom_data` of EDRIXS, the Slater
integrals and the spin-orbit couplings of `3d8` and `3d9_2p5`, of `4f1`
and `4f2_2p5`, at the scale `0.8`; the `F^0`, zero in the table, are the
`get_F0` of EDRIXS. The grid of `atom_ce` spans the `L3` edge alone, 501
points from `-117.96` to `-108.28`, the `L2` edge lying 366 eV higher.
The `f^1` ion misses EDRIXS, in every channel, by at most `7.2e-5`
tolerances of `1e-8` of the peak on the path of the diagonalization and
by `6.4e-7` tolerances of `1e-6` on the Lanczos one.

Two points of the comparison were settled on the way. The operator of
RustED is `2 / 3` of `normalization` times the quadrupole operator of
EDRIXS, the radial matrix element reproducing EDRIXS `3 / (2
normalization)`: with the factor of the dipole alone the absorption came
out at `4 / 9` of EDRIXS. The isotropic channel of EDRIXS is the average
of the five components of the quadrupole operator, each taken as the
operator, which the quadrupole of RustED refuses, taking no isotropic
light: it is `4 / 3` of the average of the absorption over the
perpendicular photon frames, exact, and six frames reproduce it, three
of the cube axes and three of the diagonals of the cube faces.

### The state-vector channel of the ring of 14 spins (2026-12-09)

The precision gate of the state-vector real-time channel,
`state_heisenberg_l14`, ignored and run alone in a release build: the
anisotropy quench `delta = 0.6 -> 0` of the Heisenberg ring of 14 spins
in the sector `Sz = 0`, 3432 states, from the ground state before the
quench, `dt = 0.01`, 500 steps, 64 Krylov vectors a step, the eight
correlations `<S^z_0 S^z_r>` recorded at `t = 0` to `5`.

| suite | the cases | seconds | peak memory |
|---|---|---:|---:|
| `cargo test --lib realtime::state` | 6 passed, 1 ignored | 12.62 | |
| `cargo test --lib realtime::reduced` | 12 passed | 0.01 | |
| `cargo test --release --lib realtime::state::tests::state_heisenberg_l14 -- --ignored --exact --nocapture` | 1 passed | 12.47 | 35,308 kB |

The largest difference from the 48 values of
`tools/edref/python/ref_state_evolution.py` is `3.8e-15` against the
`1e-9` of the gate; the norm is kept to `1.4e-14` and the energy after
the quench to `1.3e-13`. The seconds and the memory of the gate are
those of the test binary under `/usr/bin/time -v`, 23.55 s of user time
on 226 per cent of a processor; the other two rows are debug builds. A
first run of the same test took 10.42 s and 35,512 kB.
The script takes 37.9 s for the ring of 14 spins with numpy, and checks
itself on the ring of 8 spins against an explicit time stepping, to
`1.1e-9`.

## Phase 4 acceptance (2026-12-10)

The fourth segment is the real time and the response beyond the linear
one: the Krylov exponential action, the state-vector channel with the
entanglement, the contour Green's functions, the nonlinear response
functions and the high harmonics. Its cases are unit tests and
integration tests; two are ignored and run in a release build alone,
`tests/scale_phase4.rs`. The seconds are those of a debug build.

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib linalg::propagate` | 12 | 5.54 |
| `cargo test --lib linalg::eig` | 7 | 0.26 |
| `cargo test --lib realtime::reduced` | 13 | 3.62 |
| `cargo test --lib realtime::state` | 6 passed, 1 ignored | 11.80 |
| `cargo test --lib realtime::hhg` | 5 | 1.91 |
| `cargo test --lib greens::contour` | 6 | 0.01 |
| `cargo test --lib correlation::nonlinear` | 8 | 4.30 |
| `cargo test --lib correlation::response` | 14 | 1.67 |
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 10.72 |
| `cargo test --test executables` | 11 | 1.61 |
| `cargo test --test pomerol_fixture` | 1 | 0.10 |
| `cargo test --lib` | 803 passed, 0 failed, 13 ignored | 259.84 |

The two cases of `tests/scale_phase4.rs` ran on their own in release, the
first on the test binary of `cargo test --release --test scale_phase4
--no-run`, the second on the one of `cargo test --release --lib
--no-run`, under `/usr/bin/time -v` and a timeout of two hours, one test
a run (`--exact`). The seconds are those a case prints from its start to
its end, the peak the resident memory `/usr/bin/time` reports at its
exit. No gate is set on the seconds.

| case | the quantities of its gate | seconds | peak |
|---|---|---:|---:|
| `state_heisenberg_l14` | the precision gate of the state-vector channel, the anisotropy quench of the ring of 14 spins, 3432 states, 500 steps of `dt = 0.01`, 64 Krylov vectors a step; the 48 correlations within `3.8e-15` of `tools/edref/python/ref_state_evolution.py`, the gate `1e-9`; the norm kept to `1.4e-14`, the energy to `1.3e-13` | 18.2 | 0.014 GiB |
| `state_heisenberg_l20` | the scale gate, the same quench `delta = 0.6 -> 0` on the ring of 20 spins, the sector `Sz = 0` of 184,756 states, from the ground state searched in the default budget, `dt = 0.05`, 200 steps, 24 Krylov vectors a step; `<S^z_0 S^z_r>` for `r = 1, 5, 10` and the entropy of the left half chain every 20 steps, 11 records; the record at the instant 0 equal to the ground level; the norm kept to `1.1e-13`, the energy to `1.0e-12`, the gates `1e-9` | 92.913 | 0.500 GiB |

The first run of `state_heisenberg_l20` failed: the ground state found
in 46.0 s, then `the evolution: NotConverged { iterations: 61, residual:
0.1452140732034421 }`. Two defects of the library came out of it, both
changed by decision of the user.

 * The dense eigensolver did not converge on the reduced density matrix
   of the left half chain, 1024 x 1024: `eigh` and `eigh_householder`
   gave that error in 1.1 s, `eigh_jacobi` converged in 63 s. The matrix
   is graded, its eigenvalues running from `0.5` down to `1e-30`; the QL
   iterations measured an off-diagonal against its two neighbours alone,
   which along the small eigenvalues asks for `1e-39` while the
   off-diagonals sit at the rounding of the matrix. A block that this
   test does not split within 60 sweeps now turns the test lenient for
   the rest of the matrix (`Dense Hermitian eigendecomposition` of the
   conventions); what converged before is unchanged to the bit, kept by
   `the_unrestarted_search_is_unchanged_to_the_bit` and
   `a_lattice_hybridization_is_fitted`, two tests of exact bits. The
   stall is kept by
   `graded_matrices_converge` and by
   `the_entropy_of_half_the_ring_of_sixteen_spins`, the ring of 16 being
   the smallest whose half chain met it. On the matrix of order 1024 the
   two paths agree within `3.6e-14` on the spectrum and `3.3e-10` on the
   entropy, the Householder path 1.3 s, the Jacobi sweeps 66 s.
 * The propagation took 19.7 s a step by the rows path: the Heisenberg
   expression held 380 terms, the sixteen Moriya terms of the zero Dm a
   bond among them, and their applications pushed the bound of the
   transition table over the default allowance. The sparse matrix itself
   holds 51 MB and gives a product in 4 to 10 ms against 0.35 s. The
   builder writes the Moriya terms for a shell of a nonzero Dm alone
   now: the ground state of the case in 7.6 s against 46.0 s, the case
   in 92.913 s where the steps alone needed 66 min by the
   measurement of a probe, `seth2016_table1` in 38.47 s in a debug build
   where it took 55.69 s. The precision gate of the ring of 14 took
   18.33 s of wall clock where it took 12.47 s: the table of a small
   block is applied by one thread, and the rows were the quicker on
   3432 states.

The failure paths of `state_heisenberg_l20`, a copy of the file with one
wrong figure each, run by name in release: the sector of 184,755 states
fails at its dimension, the tolerance of the residual at `1e-15` in the
search (`NotConverged { iterations: 300, residual: 5.2e-14 }`), six
Krylov vectors at the first step (`NotConverged { iterations: 6,
residual: 4.3e-9 }`), the tolerance of the conservation at `1e-16` on
the norm (`1.1e-13`); the four exit with 101. Not run:
`state_heisenberg_l26`, 10,400,600 states, written for a run by hand.

The records of the two cases:

```

running 1 test

state_heisenberg_l14: 3432 states, 500 steps, 18.2 s
state_heisenberg_l14: the norm kept to 1.3655743202889425e-14, the energy kept to 1.2523337734902335e-13
state_heisenberg_l14: the largest difference from the script 3.83026943495679e-15
test realtime::state::tests::state_heisenberg_l14 ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 815 filtered out; finished in 18.33s



running 1 test
test state_heisenberg_l20 ... state_heisenberg_l20: the work begins
state_heisenberg_l20: 184756 states, the ground state -5.770439180996, its residual 6.0e-14, 90 products, 7.6 s
state_heisenberg_l20: 30 s in, processor 65 s, resident 0.25 GiB
state_heisenberg_l20: 60 s in, processor 131 s, resident 0.25 GiB
state_heisenberg_l20: t =  0.00, <S^z_0 S^z_1> = -0.214061971
state_heisenberg_l20: t =  1.00, <S^z_0 S^z_1> = -0.142564822
state_heisenberg_l20: t =  2.00, <S^z_0 S^z_1> = -0.131505923
state_heisenberg_l20: t =  3.00, <S^z_0 S^z_1> = -0.132806746
state_heisenberg_l20: t =  4.00, <S^z_0 S^z_1> = -0.132289993
state_heisenberg_l20: t =  5.00, <S^z_0 S^z_1> = -0.131204111
state_heisenberg_l20: t =  6.00, <S^z_0 S^z_1> = -0.135186838
state_heisenberg_l20: t =  7.00, <S^z_0 S^z_1> = -0.153264204
state_heisenberg_l20: t =  8.00, <S^z_0 S^z_1> = -0.161335069
state_heisenberg_l20: t =  9.00, <S^z_0 S^z_1> = -0.129392251
state_heisenberg_l20: t = 10.00, <S^z_0 S^z_1> = -0.135849273
state_heisenberg_l20: t =  0.00, <S^z_0 S^z_5> = -0.172505131
state_heisenberg_l20: t =  1.00, <S^z_0 S^z_5> = -0.057184184
state_heisenberg_l20: t =  2.00, <S^z_0 S^z_5> = -0.007899933
state_heisenberg_l20: t =  3.00, <S^z_0 S^z_5> = -0.003515764
state_heisenberg_l20: t =  4.00, <S^z_0 S^z_5> = +0.002170016
state_heisenberg_l20: t =  5.00, <S^z_0 S^z_5> = -0.000001485
state_heisenberg_l20: t =  6.00, <S^z_0 S^z_5> = -0.032320479
state_heisenberg_l20: t =  7.00, <S^z_0 S^z_5> = -0.075890206
state_heisenberg_l20: t =  8.00, <S^z_0 S^z_5> = -0.082561476
state_heisenberg_l20: t =  9.00, <S^z_0 S^z_5> = -0.034536282
state_heisenberg_l20: t = 10.00, <S^z_0 S^z_5> = -0.002367175
state_heisenberg_l20: t =  0.00, <S^z_0 S^z_10> = +0.170877772
state_heisenberg_l20: t =  1.00, <S^z_0 S^z_10> = +0.057749221
state_heisenberg_l20: t =  2.00, <S^z_0 S^z_10> = +0.002218866
state_heisenberg_l20: t =  3.00, <S^z_0 S^z_10> = -0.023662353
state_heisenberg_l20: t =  4.00, <S^z_0 S^z_10> = -0.062836335
state_heisenberg_l20: t =  5.00, <S^z_0 S^z_10> = -0.010002853
state_heisenberg_l20: t =  6.00, <S^z_0 S^z_10> = +0.037950393
state_heisenberg_l20: t =  7.00, <S^z_0 S^z_10> = +0.064013645
state_heisenberg_l20: t =  8.00, <S^z_0 S^z_10> = +0.078927393
state_heisenberg_l20: t =  9.00, <S^z_0 S^z_10> = +0.031928036
state_heisenberg_l20: t = 10.00, <S^z_0 S^z_10> = +0.000771062
state_heisenberg_l20: the record at the instant 0 against the ground level, 0e0
state_heisenberg_l20: the entropy of the left half chain, at most 6.931472
state_heisenberg_l20: t =  0.00, the entropy of the left half chain 1.067889759
state_heisenberg_l20: t =  1.00, the entropy of the left half chain 1.474667274
state_heisenberg_l20: t =  2.00, the entropy of the left half chain 2.077452735
state_heisenberg_l20: t =  3.00, the entropy of the left half chain 2.567265622
state_heisenberg_l20: t =  4.00, the entropy of the left half chain 2.672388788
state_heisenberg_l20: t =  5.00, the entropy of the left half chain 2.678505654
state_heisenberg_l20: t =  6.00, the entropy of the left half chain 2.402678143
state_heisenberg_l20: t =  7.00, the entropy of the left half chain 2.145441548
state_heisenberg_l20: t =  8.00, the entropy of the left half chain 2.101754973
state_heisenberg_l20: t =  9.00, the entropy of the left half chain 2.238100288
state_heisenberg_l20: t = 10.00, the entropy of the left half chain 2.422121491
state_heisenberg_l20: the norm kept to 1.1e-13, the energy kept to 1.0e-12
state_heisenberg_l20: 92.913 s, peak 0.500 GiB
ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out; finished in 92.92s

```

## Phase 5 acceptance (2026-12-10)

The fifth segment is the impurity solver beyond the full spectrum: the
Arnoldi factorization with the shifted solves, and the finite-temperature
Lanczos impurity solver on the kept eigenpairs of the blocks. Its cases
are unit tests and integration tests; two are ignored and run in a release
build alone, `tests/dmft_lanczos.rs`. The seconds are those of a debug
build.

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib linalg::arnoldi` | 6 passed | 0.13 |
| `cargo test --lib spectrum::partial` | 24 passed, 2 ignored | 128.57 |
| `cargo test --lib dmft::solver::tests` | 19 passed | 0.26 |
| `cargo test --lib dmft::solver_lanczos` | 3 passed | 0.20 |
| `cargo test --test dmft_lanczos` | 3 passed, 2 ignored | 23.25 |
| `cargo test --test dmft_bethe` | 2 passed | 0.95 |
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 8.63 |
| `cargo test --test executables` | 11 passed | 1.37 |
| `cargo test --test krylov_comparison` | 1 passed | 0.95 |
| `cargo test --test pomerol_fixture` | 1 passed | 0.08 |
| `cargo test --test seth2016_table1` | 2 passed | 32.73 |
| `cargo test --lib` | 819 passed, 13 ignored | 204.50 |

The chain of the gate ran from 15:40:17 to 15:44:58; `cargo test --lib`
took 204.50 s of it, for the 819 cases passed, none failed and 13
ignored. The figure of `spectrum::partial` is that of a run of the
module alone.

The two cases of `tests/dmft_lanczos.rs` ran on their own in release, on
the test binary of `cargo test --release --test dmft_lanczos --no-run`,
under `/usr/bin/time -v` and a timeout of ninety minutes, one test a run
(`--exact`). The seconds are those a case prints from the start of the
solve to its end, the peak the resident memory `/usr/bin/time` reports at
its exit. No gate is set on the seconds.

| case | the quantities of its gate | seconds | peak |
|---|---|---:|---:|
| `six_bath_levels_agree_with_the_dense_diagonalization` | six levels per spin, 14 modes, 16,384 states, the largest block of 1,225: `g_iw` against the dense diagonalization within `1e-8` on a basis of 400 vectors | 538.95 | 0.020 GiB |
| `eight_bath_levels_agree_with_the_dense_diagonalization` | eight levels per spin, 18 modes, 262,144 states, the largest block of 15,876: `g_iw` against the dense diagonalization within `1e-8` on a basis of 512 vectors | 2762.23 | 0.185 GiB |

The output of `six` (`dmft_lanczos_six.json`, 538.95 s by the case,
8:58.95 by `/usr/bin/time`, a peak of 21128 kB):

```text
running 1 test
test six_bath_levels_agree_with_the_dense_diagonalization has been running for over 60 seconds
dmft_lanczos_six.json: 538.95 s, 60 states kept for 60 origins in the reference, 6.669e-8 left out, capped false, max residual 9.243e-15, asymmetry 1.385e-15, 105616 products; the Green's function 5.315e-12, the off-diagonal 0.000e0, the occupations 4.005e-13
test six_bath_levels_agree_with_the_dense_diagonalization ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out; finished in 538.95s
	User time (seconds): 555.54
	System time (seconds): 6.01
	Percent of CPU this job got: 104%
	Elapsed (wall clock) time (h:mm:ss or m:ss): 8:58.95
	Average shared text size (kbytes): 0
	Average unshared data size (kbytes): 0
	Average stack size (kbytes): 0
	Average total size (kbytes): 0
	Maximum resident set size (kbytes): 21128
	Average resident set size (kbytes): 0
	Major (requiring I/O) page faults: 0
	Minor (reclaiming a frame) page faults: 592826
	Voluntary context switches: 135257
	Involuntary context switches: 3311667
	Swaps: 0
	File system inputs: 0
	File system outputs: 0
	Socket messages sent: 0
	Socket messages received: 0
	Signals delivered: 0
	Page size (bytes): 4096
	Exit status: 0
```
The output of `eight` (`dmft_lanczos.json`, 2762.23 s by the case,
46:02.24 by `/usr/bin/time`, a peak of 193940 kB):

```text
running 1 test
test eight_bath_levels_agree_with_the_dense_diagonalization has been running for over 60 seconds
dmft_lanczos.json: 2762.23 s, 60 states kept for 62 origins in the reference, 4.429e-6 left out, capped false, max residual 1.506e-14, asymmetry 3.020e-15, 138240 products; the Green's function 3.539e-11, the off-diagonal 0.000e0, the occupations 7.037e-13
test eight_bath_levels_agree_with_the_dense_diagonalization ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out; finished in 2762.23s
	User time (seconds): 2815.61
	System time (seconds): 25.96
	Percent of CPU this job got: 102%
	Elapsed (wall clock) time (h:mm:ss or m:ss): 46:02.24
	Average shared text size (kbytes): 0
	Average unshared data size (kbytes): 0
	Average stack size (kbytes): 0
	Average total size (kbytes): 0
	Maximum resident set size (kbytes): 193940
	Average resident set size (kbytes): 0
	Major (requiring I/O) page faults: 0
	Minor (reclaiming a frame) page faults: 4193203
	Voluntary context switches: 925992
	Involuntary context switches: 7167057
	Swaps: 0
	File system inputs: 0
	File system outputs: 0
	Socket messages sent: 0
	Socket messages received: 0
	Signals delivered: 0
	Page size (bytes): 4096
	Exit status: 0
```

The same loop on the command line, `rusted-dmft` in release on `--beta 10
--n 32 --levels 3 --max-iter 40 --tolerance 1e-6`, the reference command
line of the program, by the two solvers: 19 iterations by either, the
occupations after the loop within `3.0e-14` and every number of the loop
within `6.4e-10`. By `lanczos` the last solve kept 16 states, `omitted` was
`2.075e-8`, and its resolvents are certified to `4.1e-15`. Three runs a
solver, `/usr/bin/time` for the wall clock and the resident memory, the peak
that of the first run. No gate is set on the seconds.

| solver | seconds | peak |
|---|---:|---:|
| `spectrum` | 0.13, 0.10, 0.11 | 6748 kB |
| `lanczos` | 0.84, 0.84, 0.86 | 4464 kB |

By `spectrum` the output is the reference file, byte for byte. Measured on
2026-12-11 at 00:27, after the keys of the solver entered `rusted-dmft`.

The gate after the last changes, on 2026-12-11 from 00:00 to 00:49:

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib spectrum::partial` | 25 passed, 2 ignored | 137.84 |
| `cargo test --lib dmft::` | 76 passed, 1 ignored | 10.74 |
| `cargo test --test dmft_lanczos` | 3 passed, 2 ignored | 24.22 |
| `cargo test --test executables` | 13 passed | 44.74 |
| `cargo test --test scale_phase5` | 1 ignored | 0.00 |
| `cargo test --bins` | 5 passed in each of the five programs | 0.00 |
| `cargo clippy --all-targets -- -D warnings` | nothing reported | |

`cargo test --lib` was not run again in whole: the suite has one case more
than the 819 of the table above, and the modules touched were run.
`tests/scale_phase5.rs` holds the case of twelve bath levels per spin, 26
modes and the largest block of 2,944,656 states, written and not run.

## Final acceptance (2026-12-11)

The cases that must pass are the ignored ones of the five segments. They
ran once more in release on the sources at the end of the plan, each by
its name alone in its process, on the test binaries that
`cargo test --release --lib --test scale_phase2 --test scale_phase4
--no-run` built at 01:18, under `/usr/bin/time -v` and a timeout of two
hours. By the leave of the user four cases ran at a time, the quick ones
first. The machine has 18 logical processors and several of the cases
use more than one thread, so the seconds are those of a loaded machine:
they are above the seconds of the phase sections above, where a case ran
alone. The gates do not depend on the load, and every case passed with
exit code 0.

| case | the gates, as the case prints them | seconds | peak |
|---|---|---:|---:|
| `time_reversal_hubbard_square4x3` | 4356 states, `T^2 = +1`, the deviation of `T H T^-1 - H` 1.959e-15, at most 1e-10 | 3.04 | 0.011 GiB |
| `state_heisenberg_l14` | 3432 states, 500 steps; the norm kept to 1.4e-14, the energy to 1.3e-13; 3.83e-15 against the script | 18.6 | 0.015 GiB |
| `tpq_heisenberg_l22` | beta 10: energy -9.707967792 +- 2.216e-2 against -9.740649523, the window 4.870e-2; beta 20: energy -9.774466470 +- 5.614e-3 against -9.782557755, the window 4.891e-2 | 108.34 | 2.403 GiB |
| `conductivity_hubbard_l12` | `<tau>` 11.407132076, `D_opt` 0.089723751, the sum rule 2.986380194 with the residual 1.776e-15, 200 lines | 420.51 | 0.526 GiB |
| `state_heisenberg_l20` | 184756 states; the ground state -5.770439180996, residual 6.0e-14, 5.6 s; the entropy of the left half chain 1.067889759 at `t = 0` and 2.6785 at `t = 5`, at most 6.931472; the norm kept to 1.1e-13, the energy to 1.0e-12 | 493.30 | 0.501 GiB |
| `conductivity_hubbard_l12_pi` | the lowest state of the block -6.920353562419, +3.517e-13 against the ground state of the ring; `<tau>` 11.672063631 against 11.672063630562, `D_opt` -0.114030713 against -0.114030713, the sum rule 3.055739113 | 615.08 | 0.649 GiB |
| `ltlm_heisenberg_l22` | 4 low states, `emin` -9.786880651766; beta 10: energy -9.742722920 +- 1.513e-3 against -9.740649523, the window 7.220e-3, the entropy 0.627660562 +- 1.835e-2 against 0.652010939, the window 8.750e-2; beta 20: energy -9.782564478 +- 1.414e-5 against -9.782557755, the window 1.737e-4, the entropy 0.106915933 +- 3.137e-4 against 0.107062734, the window 2.638e-3 | 821.06 | 4.417 GiB |
| `momentum2d_hubbard_square4x4` | the block of the momentum (0, 0) of 207184 states; `E0` -17.534897796641, -2.238e-13 against the reference, the window 1e-8; residual 4.007e-11 | 591.31 | 0.994 GiB |
| `dynamics_heisenberg_l22` | 705432 states, 300 Krylov vectors; `S(pi)` 3.527175309865492 against 3.527175309866415; `S(pi, omega)` at 21 points, at most 5.689e-11 against the reference, the gate 1e-6 of 8.548514083119983 | 593.32 | 3.497 GiB |

The seconds are those the case prints from its start to its end, and the
peak is the resident set size `/usr/bin/time` measured, the same to three
digits. Alone, in the phase sections above: `time_reversal_hubbard_square4x3`
3.1, `state_heisenberg_l14` 18.2, `state_heisenberg_l20` 92.913,
`tpq_heisenberg_l22` 46.0, `conductivity_hubbard_l12` 251.4,
`conductivity_hubbard_l12_pi` 268.3, `ltlm_heisenberg_l22` 380.5,
`momentum2d_hubbard_square4x4` 438.9. `dynamics_heisenberg_l22` had no
seconds in this log before, and alone it has not been measured.

The case of eight bath levels,
`eight_bath_levels_agree_with_the_dense_diagonalization` of
`tests/dmft_lanczos.rs`, was not run again, by the decision of the user:
its result is the one of 2026-12-10 in the Phase 5 section, 2762.23 s and
3.5e-11 against the reference with the gate 1e-8. The cases of `1e7`
states are written and not run: `ltlm_heisenberg_l26` and
`dynamics_heisenberg_l26` of `tests/scale_phase2.rs`,
`state_heisenberg_l26` of `tests/scale_phase4.rs`, and
`twelve_bath_levels_are_solved` of `tests/scale_phase5.rs`.

The debug gate after the review of the code, which changed doc comments
only, from 01:33 to 01:42 on 2026-12-11, with the release cases of the
table running at the same time until 01:37:

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib` | 820 passed, 0 failed, 13 ignored | 356.64 |
| `cargo test --test dmft_bethe` | 2 passed | 4.00 |
| `cargo test --test dmft_lanczos` | 3 passed, 2 ignored | 25.00 |
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 10.00 |
| `cargo test --test executables` | 13 passed | 47.00 |
| `cargo test --test feynman_fixtures` | 4 passed | 1.00 |
| `cargo test --test fixture_roundtrip` | 1 passed | 1.00 |
| `cargo test --test kb_eigh` | 1 passed | 0.00 |
| `cargo test --test krylov_comparison` | 1 passed | 2.00 |
| `cargo test --test nqist_fixtures` | 9 passed | 12.00 |
| `cargo test --test pomerol_fixture` | 1 passed | 0.00 |
| `cargo test --test pomerol_pairing` | 1 passed | 1.00 |
| `cargo test --test pomerol_three_point` | 1 passed | 0.00 |
| `cargo test --test pomerol_two_particle` | 1 passed | 2.00 |
| `cargo test --test pyed_multi_time` | 1 passed | 8.00 |
| `cargo test --test scale` | 0 passed, 12 ignored | 0.00 |
| `cargo test --test scale_phase2` | 0 passed, 8 ignored | 1.00 |
| `cargo test --test scale_phase4` | 0 passed, 2 ignored | 0.00 |
| `cargo test --test scale_phase5` | 0 passed, 1 ignored | 0.00 |
| `cargo test --test seth2016_table1` | 2 passed | 35.00 |
| `cargo test --test spin_vs_fermion` | 3 passed | 0.00 |
| `cargo clippy --all-targets -- -D warnings` | nothing reported | |
| `rustfmt --edition 2024 --check` on every `.rs` of `src` and `tests` | exit 0, no diff | |

## Follow-up decisions (2026-12-11)

The ten points left open by the final acceptance were put to the user
one by one on 2026-12-11. Two of them were measured first and the user
left their decision to the measurements; what was measured is here, in
release on an otherwise idle machine unless said.

### The sparse product among the threads

`Csr::matvec` was on one thread while the rows path had been shared from
`65536` rows on: since the step 24 the large Heisenberg blocks take the
sparse matrix and had lost the threads. Measured on the `Sz = 0` sector
of the ring, 18 threads, the quickest of twelve products:

| ring | rows | entries | alone | among the threads |
|---|---:|---:|---:|---:|
| 20 | 184,756 | 2,066,052 | 3.8 ms | 1.2 ms |
| 22 | 705,432 | 8,834,696 | 20 ms | 5.4 ms |

Sixty-four vectors against the ring of 20, the quickest of three
rounds: a pool of serial products 0.09 s, one shared product at a time
0.10 s, a pool of shared products 0.15 s. Since the change
`Action::apply` hands the rows of the table to the threads from `65536`
rows on (`Csr::matvec_shared`), the sum of a row never split, the
product the same to the bit; `rows_parallel` says so, and the typicality
codes take one start vector at a time on such a block.

### The solve of the shifts of an Arnoldi basis

Every shift was a Gauss-Jordan elimination of the whole `m x m`
projected matrix. The matrix is `z I - H`, it changes with the shift, so
one factorization cannot serve every shift; the Hessenberg form allows
an elimination of the order `m^2` a shift (`solve_shifted`). Measured on
a random Hessenberg matrix, the quickest of 64:

| `m` | full elimination | Hessenberg solve | 64 shifts |
|---:|---:|---:|---|
| 256 | 7.2 ms | 0.11 ms | 0.61 s against 0.012 s |
| 512 | 60 ms | 0.56 ms | 4.25 s against 0.045 s |

The two solutions agree within `1.1e-15`. The 4.25 s were 37 per cent of
the 11.5 s of a start on the eight bath levels (the step 26 probe).

### The bounds of the transition table

The peak of the candidate was bounded by three times the bytes of the
scan, and before any scan every application was charged twice. The
bounds are now the largest of the three moments of the construction:
the scan with the merged applications outside beside it, the merge with
the merged entries beside the entries, the table beside the arrays of
the sparse matrix. Measured on the `Sz = 0` sector, the high water mark
of the process during the build under the default allowance:

| ring | before any scan | from the counts | measured | path |
|---|---:|---:|---:|---|
| 20 | 2.66 GB, now 0.99 GiB | 516 MiB, now 344 MiB | 257 MiB | table, the counting pass gone |
| 22 | 4.47 GB | 2.115 GiB, now 1.41 GiB | 0.81 GiB | rows, now table |

The bound is above the measurement by the capacity of the merged
entries, reserved for every application and written for the entries
alone. The old bound refused the ring of twenty-two by five per cent.
Three more cases, each in a process of its own: the ring of 18, 48,620
states, 1,338,480 applications inside and none outside, a bound of
117,304 kB for 62,444 kB measured; `S^x_0 S^x_1` on the ring of 20, a
leak refused after the scan, 97,240 inside and 87,516 outside, 14,965 kB
for 10,856 kB; `S^z_0 S^z_1` and three-spin products that cancel outside
on the ring of 20, 184,756 inside and 875,160 outside, 87,819 kB for
66,716 kB. The height of the bound is under no unit test: the tests of
`src/ops/action.rs` take it from the same functions as the build.

### The gate and the cases again

The debug gate on the text of the ten changes, from 04:16 to 04:22 on
2026-12-11:

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib` | 825 passed, 0 failed, 13 ignored | 223.94 |
| `cargo test --test dmft_bethe` | 2 passed | 1.23 |
| `cargo test --test dmft_lanczos` | 3 passed, 2 ignored | 7.63 |
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 9.60 |
| `cargo test --test executables` | 13 passed | 20.20 |
| `cargo test --test feynman_fixtures` | 4 passed | 1.23 |
| `cargo test --test fixture_roundtrip` | 1 passed | 0.00 |
| `cargo test --test kb_eigh` | 1 passed | 0.11 |
| `cargo test --test krylov_comparison` | 1 passed | 1.00 |
| `cargo test --test nqist_fixtures` | 9 passed | 11.21 |
| `cargo test --test pomerol_fixture` | 1 passed | 0.08 |
| `cargo test --test pomerol_pairing` | 1 passed | 0.01 |
| `cargo test --test pomerol_three_point` | 1 passed | 0.01 |
| `cargo test --test pomerol_two_particle` | 1 passed | 1.10 |
| `cargo test --test pyed_multi_time` | 1 passed | 6.98 |
| `cargo test --test scale` | 0 passed, 12 ignored | 0.00 |
| `cargo test --test scale_phase2` | 0 passed, 8 ignored | 0.00 |
| `cargo test --test scale_phase4` | 0 passed, 2 ignored | 0.00 |
| `cargo test --test scale_phase5` | 0 passed, 1 ignored | 0.00 |
| `cargo test --test seth2016_table1` | 2 passed | 35.42 |
| `cargo test --test spin_vs_fermion` | 3 passed | 0.34 |
| `cargo clippy --all-targets -- -D warnings` | nothing reported | |
| `rustfmt --edition 2024 --check` on every `.rs` of `src` and `tests` | exit 0, no diff | |

The release cases, built at 03:18 on a text whose production code is
that of the final text, the nine first four at a time from 03:18 to
03:32, then the solver cases one at a time. In brackets the final
acceptance of the same day, four at a time as well, and the two solver
cases of 2026-12-10, alone:

| case | seconds | peak GiB |
|---|---:|---:|
| `time_reversal_hubbard_square4x3` | 3.00 [3.04] | 0.011 [0.011] |
| `state_heisenberg_l14` | 13.65 [18.6] | 0.014 [0.015] |
| `tpq_heisenberg_l22` | 83.79 [108.34] | 1.321 [2.403] |
| `conductivity_hubbard_l12` | 326.91 [420.51] | 0.526 [0.526] |
| `state_heisenberg_l20` | 368.25 [493.30] | 0.500 [0.501] |
| `conductivity_hubbard_l12_pi` | 495.72 [615.08] | 0.649 [0.649] |
| `ltlm_heisenberg_l22` | 585.55 [821.06] | 2.017 [4.417] |
| `momentum2d_hubbard_square4x4` | 491.09 [591.31] | 0.994 [0.994] |
| `dynamics_heisenberg_l22` | 470.31 [593.32] | 3.494 [3.497] |
| `the_quadrupole_absorption_of_cerium_by_lanczos` | 128.96 among four [43.8 alone] | 0.029 |
| `six_bath_levels_agree_with_the_dense_diagonalization` | 84.99 [544] | 0.020 [0.021] |
| `eight_bath_levels_agree_with_the_dense_diagonalization` | 1898.27 [2762] | 0.179 [0.175] |

All exit 0, no gate changed. The two cases of the ring of 22 spins take
the sparse matrix since the bounds changed: their products were those of
the rows path. The two solver cases are faster by the Hessenberg solve:
the six levels by 6.4, the eliminations being nearly the whole of a
start there, the eight levels by 1.5. `state_heisenberg_l14` keeps its
3.83e-15 against the script, `dynamics_heisenberg_l22` misses the
reference by 5.7e-11 at the worst, `momentum2d_hubbard_square4x4` its
`E0` by 2.2e-13. The cases of `tests/scale.rs` at `1e7` states were not
run again: they take no sparse matrix and their path is the same.

## The bonds across the axis, the long lines, the gate again (2026-12-11)

The fourth of the points left open after the follow-up, then the gate
and every case on the text of the change. The change is the commit
`ada8211` and three lines of a test after it, not committed.

`current`, `current_at` and `bond_kinetic` wrote four terms of the
coefficient zero for every bond across the axis. `bond_terms` of
`src/models/builders.rs` leaves such a bond out now: a coefficient that
is not a number keeps its terms, and the three functions and the
convention say so. The operators are the same to the bit.
`the_terms_left_out_change_no_operator` builds them on the 3 x 3 square
with a flux, three axes and the two orders of the derivative, and finds
them equal to those of the terms over every bond of the lattice, on the
block of two electrons up and two down. The counting test has the
square too: half the terms along an axis, none along the axis normal to
the plane, every term for a hopping that is not a number and, by the
three lines after the commit, for one of `1e-13`. The seventeen lines
over 100 columns in the tests of three of the four files (13 in
`src/correlation/dynamics.rs`, 2 in `src/correlation/transport.rs`, 2
in `src/symmetry/spatial/translation2d.rs`) were wrapped; the tokens
of the three files, as the lexer of `proc-macro2` gives them (a string
cooked and joined with the one next to it), are those of `4bb67bf`,
24515, 12845 and 10914. One line over 100 columns remains in the four
files, a doc comment of `src/correlation/dynamics.rs` holding a
command; 115 remain in the other files, none of them touched.

The breaks, each in a copy of the tree outside the repository, the
twelve tests of the module of the builders:

| break | caught by |
|---|---|
| the branch never taken | `terms_of_a_zero_coefficient_are_left_out` |
| a coefficient that is not a number left out too | the same |
| a threshold of `1e-12` for the coefficient zero | the same, by the three lines after the commit; before them nothing, 12 passed |
| the sign of the backward term of the current | `current_and_bond_kinetic_are_the_peierls_derivatives` |
| the sign of the backward term of the kinetic energy | the same |

The new test guards the leaving out alone: its reference is the formula
of the production code over every bond.

The debug gate, from 20:44 to 21:01, one `cargo test --no-fail-fast`
on the text with the three lines, the machine carrying other cases
meanwhile:

| suite | the cases | seconds |
|---|---|---:|
| `cargo test --lib` | 826 passed, 13 ignored | 705.38 |
| the unit tests of `rusted-dmft` | 5 passed | 0.00 |
| the unit tests of `rusted-impurity` | 5 passed | 0.01 |
| the unit tests of `rusted-quench` | 5 passed | 0.01 |
| the unit tests of `rusted-spin` | 5 passed | 0.00 |
| the unit tests of `rusted-xas` | 5 passed | 0.01 |
| `cargo test --test dmft_bethe` | 2 passed | 4.77 |
| `cargo test --test dmft_lanczos` | 3 passed, 2 ignored | 25.20 |
| `cargo test --test edrixs_fixtures` | 13 passed, 1 ignored | 32.45 |
| `cargo test --test executables` | 13 passed | 53.03 |
| `cargo test --test feynman_fixtures` | 4 passed | 5.12 |
| `cargo test --test fixture_roundtrip` | 1 passed | 0.00 |
| `cargo test --test kb_eigh` | 1 passed | 0.64 |
| `cargo test --test krylov_comparison` | 1 passed | 7.14 |
| `cargo test --test nqist_fixtures` | 9 passed | 40.09 |
| `cargo test --test pomerol_fixture` | 1 passed | 1.09 |
| `cargo test --test pomerol_pairing` | 1 passed | 0.09 |
| `cargo test --test pomerol_three_point` | 1 passed | 0.05 |
| `cargo test --test pomerol_two_particle` | 1 passed | 2.60 |
| `cargo test --test pyed_multi_time` | 1 passed | 21.46 |
| `cargo test --test scale` | 0 passed, 12 ignored | 0.00 |
| `cargo test --test scale_phase2` | 0 passed, 8 ignored | 0.00 |
| `cargo test --test scale_phase4` | 0 passed, 2 ignored | 0.00 |
| `cargo test --test scale_phase5` | 0 passed, 1 ignored | 0.00 |
| `cargo test --test seth2016_table1` | 2 passed | 91.02 |
| `cargo test --test spin_vs_fermion` | 3 passed | 0.83 |
| the doc-tests | 0 passed | 0.00 |
| `cargo clippy --all-targets -- -D warnings` | nothing reported | |
| `cargo fmt --all --check` | exit 0, no diff | |
| `rustfmt --edition 2024 --check` on every `.rs` of `src` and `tests` | exit 0, no diff | |

908 passed, 0 failed, 39 ignored; `cargo test` in 1006 s.
The same gate ran from 14:11 to 14:15 on the text of the commit alone:
the same suites and counts, exit 0 each, `cargo test` in 269 s. The
machine was restarted at about 20:24 and `/tmp` emptied with it: the
log of that gate and the files of the chain of the afternoon are gone,
their figures are those the session read as they were written.

The release cases, the test binaries built at 14:16 on the text of the
commit, every ignored case that is meant to run by its exact name, one
test thread, thirty-five cases, all exit 0 and no gate changed. In
brackets the figures of the run before: the follow-up of the night for
the twelve of the acceptance (four at a time as here, the two solver
cases alone), the acceptance of 2026-12-08 for the cases of
`tests/scale.rs`; the lib cases without brackets have no earlier figure
in this log. The ten of the acceptance four at a time from 14:23 to
14:35, the cerium case among them; the seventeen older ones from 14:35
to 15:14, thirteen four at a time and four two at a time; the two
solver cases alone from 15:14 to 15:52; the six cases of
`tests/scale.rs` at `1e7` states two at a time from 15:53, four of them
done by 18:41.

| case | seconds | peak GiB |
|---|---:|---:|
| `time_reversal_hubbard_square4x3` | 1.84 [3.00] | 0.011 [0.011] |
| `state_heisenberg_l14` | 11.61 [13.65] | 0.015 [0.014] |
| `the_quadrupole_absorption_of_cerium_by_lanczos` | 106.7 [128.96 among four] | 0.029 [0.029] |
| `tpq_heisenberg_l22` | 49.86 [83.79] | 1.320 [1.321] |
| `state_heisenberg_l20` | 316.5 [368.25] | 0.500 [0.500] |
| `conductivity_hubbard_l12` | 278.6 [326.91] | 0.525 [0.526] |
| `conductivity_hubbard_l12_pi` | 424.5 [495.72] | 0.648 [0.649] |
| `ltlm_heisenberg_l22` | 440.4 [585.55] | 2.122 [2.017] |
| `momentum2d_hubbard_square4x4` | 404.5 [491.09] | 0.994 [0.994] |
| `dynamics_heisenberg_l22` | 389.1 [470.31] | 3.505 [3.494] |
| `six_bath_levels_agree_with_the_dense_diagonalization` | 104.8 [84.99] | 0.020 [0.020] |
| `eight_bath_levels_agree_with_the_dense_diagonalization` | 2,237.0 [1898.27] | 0.176 [0.179] |

| case | seconds | peak GiB |
|---|---:|---:|
| `su2_l8_block` | 17.28 [9.4] | 2.673 [2.67] |
| `hubbard_l12_ring_lowest` | 49.70 [91.7] | 1.818 [1.54] |
| `the_dense_blocks_of_the_eight_site_ring` | 169.4 | 3.856 |
| `the_half_filled_chain_of_eight_sites_in_release` | 2.24 | 0.385 |
| `five_seeds_of_the_heisenberg_sector_land_within_the_error_bars` | 10.77 | 0.103 |
| `momentum_blocks_of_the_half_filled_eight_site_ring` | 4.94 | 0.426 |
| `lowest_five_of_the_4900_block` | 247.9 | 1.456 |
| `twenty_spin_orbitals_at_half_filling` | 180.5 | 0.451 |
| `memory_gate_d512_nt300` | 20.52 | 1.223 |
| `hubbard_l12_ring_momentum` | 1,056.8 [957.2] | 0.305 [0.30] |
| `hubbard_l12_ring_thermal_ftlm` | 180.8 [216.0] | 2.718 [2.96] |
| `hubbard_l8_projected` | 997.7 [1,076.0] | 0.694 [0.64] |
| `the_momentum_block_of_the_thirteen_site_ring` | 425.0 | 0.855 |
| `the_sz_zero_sector_of_26_spins_is_ranked` | 11.27 | 0.309 |
| `hubbard_l14_momentum` | 1,110.2 [1,137.4] | 3.078 [3.08] |
| `the_sector_of_26_spins_is_applied_row_by_row` | 171.1 | 4.501 |
| `the_sector_of_the_fourteen_site_ring_is_applied_row_by_row` | 317.6 | 4.395 |

| case | seconds | peak GiB |
|---|---:|---:|
| `heisenberg_l26_lowest` | 3,121.6 [2,048.8] | 4.810 [4.81] |
| `hubbard_l14_lowest` | 5,354.1 [2,617.7] | 4.745 [4.75] |
| `heisenberg_l26_parity` | 2,578.3 [1,570.9] | 2.988 [2.99] |
| `hubbard_l14_parity` | 4,755.9 [3,294.0] | 3.121 [3.12] |
| `heisenberg_l26_thermal` | 4,483.1 [3,816.0] | 4.345 [4.35] |
| `heisenberg_l26_ftlm` | 1,601.3 [1,756.0] | 0.779 [0.78] |

The record of the last two was lost in the restart; they ran again from
20:34 to 22:15, one at a time, on the binary of 14:16: the
first with the debug gate of the evening (17 minutes) and the lib cases
below (20 minutes) as its load, the second after them. The thirteen
cases of the lib test binary ran again on the binary
of 21:03, built from the text with the three lines (the test module is
the only code that differs), three at a time from 21:03 to
those of 14:16. In brackets the figures of the afternoon:

| case | seconds | peak GiB |
|---|---:|---:|
| `the_dense_blocks_of_the_eight_site_ring` | 344.8 [169.4] | 3.856 [3.856] |
| `the_sector_of_26_spins_is_applied_row_by_row` | 299.2 [171.1] | 4.501 [4.501] |
| `the_sector_of_the_fourteen_site_ring_is_applied_row_by_row` | 388.5 [317.6] | 4.395 [4.395] |
| `dynamics_heisenberg_l22` | 611.8 [389.1] | 3.500 [3.505] |
| `lowest_five_of_the_4900_block` | 743.4 [247.9] | 1.455 [1.456] |
| `the_momentum_block_of_the_thirteen_site_ring` | 476.4 [425.0] | 0.855 [0.855] |
| `twenty_spin_orbitals_at_half_filling` | 350.5 [180.5] | 0.404 [0.451] |
| `memory_gate_d512_nt300` | 45.03 [20.52] | 1.222 [1.223] |
| `five_seeds_of_the_heisenberg_sector_land_within_the_error_bars` | 23.07 [10.77] | 0.104 [0.103] |
| `the_sz_zero_sector_of_26_spins_is_ranked` | 32.44 [11.27] | 0.309 [0.309] |
| `momentum_blocks_of_the_half_filled_eight_site_ring` | 52.67 [4.94] | 0.426 [0.426] |
| `the_half_filled_chain_of_eight_sites_in_release` | 5.52 [2.24] | 0.376 [0.385] |
| `state_heisenberg_l14` | 48.98 [11.61] | 0.015 [0.015] |

The two solver cases took longer than in the night (104.8 s against
84.99, 2,237.0 s against 1,898.27) and the other ten of the acceptance
less (`tpq_heisenberg_l22` 49.86 s against 83.79,
`dynamics_heisenberg_l22` 389.1 s against 470.31); the machine was not
mine alone meanwhile (another session had a test binary and editors on
it), and the cause of neither difference was looked for. Of the
thirty-five cases the change is on the path of the two conductivity
cases alone, on a ring along their axis where no bond is left out. The
six cases at `1e7` states took 0.9 to 2.0 times the seconds
of 2026-12-08, when they ran under other loads: the first four two at a
time, the fifth with the gate and the lib cases of the evening as its
load, the sixth after them.

Not run, four ignored cases that say so themselves:
`ltlm_heisenberg_l26` and `dynamics_heisenberg_l26` ("written only,
not run"), `state_heisenberg_l26` (written, not run, by the plan) and
`twelve_bath_levels_are_solved` ("no reference at this size").
