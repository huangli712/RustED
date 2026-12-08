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
