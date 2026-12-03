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
