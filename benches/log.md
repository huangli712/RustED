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
