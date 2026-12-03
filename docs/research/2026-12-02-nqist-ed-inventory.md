# nQIST ED Module — Feature Inventory for RustED

Scope: `/home/yun/Working/devel/nQIST` only. All paths absolute; all line numbers verified by reading the source. The crate has one dependency (`kadanoffbaym`, a local path crate at `/home/yun/Working/devel/KadanoffBaym`) and no other third-party crates (`/home/yun/Working/devel/nQIST/Cargo.toml:7-13`; `Cargo.lock` lists only `kadanoffbaym 0.7.4` and `nqist 0.1.0`).

Headline finding: **nQIST's ED is an impurity-only, dense, full-Fock-space exact diagonalization of (impurity ⊗ discrete bath ⊗ optional truncated phonon)**. It is explicitly *not* a DMFT solver (`/home/yun/Working/devel/nQIST/src/ed.rs:5-10`: "NOT a DMFT solver: no bath fitting, no self-consistency loop"). There is no lattice ED (no Heisenberg chain, no t-J, no k-space/momentum sectors). The only symmetry used for the ED itself is the Jordan-Wigner bitmask encoding; the impurity-only `(N_up, N_dn)` sector structure is used only to *build* the impurity blocks, not to block-diagonalize the joint space.

---

## 1. Location & structure

Single crate `nqist`, flat `src/`, no sub-crates. ED is four files (plus the backend in the dependency):

| File | LOC | Role |
|---|---|---|
| `/home/yun/Working/devel/nQIST/src/ed.rs` | 1234 | **The ED module proper**: `EdReference` (equilibrium Lehmann), `EdEvolution` (real-time unitary evolution), `BathCoupling`, `PhononCoupling`, `PhononSpec`, `hamiltonian_at[_phonon]`, Jordan-Wigner string kernel `apply_ops`. |
| `/home/yun/Working/devel/nQIST/src/hilbert.rs` | 409 | Impurity Fock space with `(N_up,N_dn)` or `(N)` sectors; sector-blocked c/c† operators. Shared with every solver (not ED-only). |
| `/home/yun/Working/devel/nQIST/src/hamilton.rs` | 1666 | `LocalHamiltonian` enum (5 fixed models + general `Terms`), `OpTerm`, `Term`, `sector_block`, `from_terms`, `from_fock_matrix`, Kanamori off-diagonal strings. Shared with every solver. |
| `/home/yun/Working/devel/nQIST/src/observable.rs` | 481 | Solver observables (not ED); calls `ed::hamiltonian_at` once in a test (`:447`). |
| `/home/yun/Working/devel/KadanoffBaym/src/linalg/{mat.rs,eigh.rs,mul.rs}` | 495 / 310 / — | `DenseMat` (row-major `Vec<Complex>`, `mat.rs:21-33`) and `eigh` (complex cyclic Jacobi, `eigh.rs:22-81`). |

Module tree (`/home/yun/Working/devel/nQIST/src/lib.rs:16-32`): `boson, dmft, ed, hamilton, hilbert, io, ipt, nca, observable, oca, progress, solver, spectral, xca, xca_bridge, xca_dlr, xca_rt`. `#![forbid(unsafe_code)]` (`lib.rs:14`).

Additional **test-local inline EDs** that do NOT use `ed.rs` but duplicate its function (RustED should be able to replace these too):
- `/home/yun/Working/devel/nQIST/tests/xca_twoband_dimer/main.rs:63-139` — `impurity_energy` + `twoband_exact`: hand-built 64-state dense ED with its own JW hopping loop, `eigh`, and Lehmann sum.
- `/home/yun/Working/devel/nQIST/src/xca_rt/tests.rs:8878-9042` — `rt_ed_reference_error_sequence`: inline 64-state **real-symmetric cyclic Jacobi** (`:8955-8998`, own implementation, 200 sweeps, threshold `1e-20`) + Lehmann `G^<(t)`.

---

## 2. Supported models

Models are specified through `LocalHamiltonian` (`/home/yun/Working/devel/nQIST/src/hamilton.rs:46-151`). All time-dependent parameter arrays follow the PPSC convention: index `tstp + 1`, length `nt + 2`, so index 0 is the equilibrium value (`hamilton.rs:42-45`). `mu` is a scalar (time-independent).

```rust
pub enum LocalHamiltonian {                                   // hamilton.rs:47
    SingleBand { mu: f64, u: Vec<f64>, eps_up: Vec<f64>, eps_do: Vec<f64> },          // :52-61
    TwoBand { mu: f64, u: Vec<f64>, j: Vec<f64>, delta: Vec<f64>, bz: Vec<f64> },     // :70-81
    TwoBandKanamori { mu, u, j, delta, bz },                                           // :92-103
    ThreeBand { mu, u, j, delta, bz },                                                  // :113-124
    ThreeBandKanamori { mu, u, j, delta, bz },                                          // :132-143
    Terms(Vec<Term>),                                                                    // :150
}
```

Energy forms (quoted from the doc comments):
- **SingleBand** (norb=1, `:48-51`): `H = U n_up n_dn + (eps_up - mu - U/2) n_up + (eps_do - mu - U/2) n_dn` — particle-hole-symmetric form. Assembler `:304-318`.
- **TwoBand / TwoBandKanamori** (norb=2, `:62-70`): `H = Bz m + 0.5 delta (n1 - n2) - mu n - 0.5(3U - 5J) n + U (n1u n1d + n2u n2d) + (U - 2J) n1 n2 - J (n1u n2u + n1d n2d)`, `m = n1u - n1d + n2u - n2d`. Assembler `:319-373`; pair energies U, U−2J, U−3J (`:68-69`), closed-form gate at `:741-791`.
- **ThreeBand / ThreeBandKanamori** (norb=3, `:104-112`): `H = Bz m + 0.5 delta (n1 - n2 - n3) - mu n - 0.5(5U - 10J) n + U Σ n_iu n_id + (U - 2J)(n1n2 + n1n3 + n2n3) - J Σ_{i<j}(n_iu n_ju + n_id n_jd)`. Assembler `:374-443`.
- **Kanamori off-diagonal (spin-flip + pair-hopping)** for any `norb ≥ 2`, `hamilton.rs:572-620`:
  ```rust
  pub fn kanamori_offdiag_terms_norb(norb: usize, j: f64) -> Vec<OpTerm>   // :572
  pub fn kanamori_offdiag_terms(j: f64) -> Vec<OpTerm>                      // :558 (norb = 2 wrapper)
  ```
  spin-flip `-J (c†_{a,u} c_{a,d})(c†_{b,d} c_{b,u}) + h.c.` (`:579-597`), pair-hopping `+J c†_{a,u} c†_{a,d} c_{b,d} c_{b,u} + h.c.` (`:598-616`). Multiplet closed forms gated at `:872-920` (two-band) and `:1044-1078` (three-band).
- **General `Terms`** (`hamilton.rs:33-37`, `:144-150`):
  ```rust
  pub struct Term { pub coeff: Vec<Complex>, pub ops: Vec<(usize, bool)> }     // :34-37
  pub fn from_terms(hs: &HilbertSpace, terms: Vec<Term>) -> Result<LocalHamiltonian, String>   // :160
  pub fn from_fock_matrix(hs: &HilbertSpace, h: &[Complex], nt: usize) -> Result<LocalHamiltonian, String>  // :218
  ```
  `from_fock_matrix` converts any Hermitian `nh × nh` row-major Fock matrix into `|row><col|` strings with spectator projectors `(1 - n_b)` (`:234-274`); complex coefficients supported (test `:1196-1233`).

Bath and phonon are ED-level inputs (`ed.rs`):
```rust
pub struct BathCoupling { pub imp_mode: usize, pub eps: f64, pub v: f64 }        // ed.rs:46-50
pub struct PhononCoupling { pub ops: Vec<(usize, bool)>, pub lambda: Vec<f64> }  // ed.rs:62-66
pub struct PhononSpec { pub nph: usize, pub omega: f64, pub couplings: Vec<PhononCoupling> }  // ed.rs:72-79
pub use crate::hamilton::OpTerm;                                                   // ed.rs:55
pub struct OpTerm { pub coeff: Complex, pub ops: Vec<(usize, bool)> }             // hamilton.rs:20-23
```

Each `BathCoupling` contributes `eps * n_b + v (c†_{imp} c_b + c†_b c_{imp})` (`ed.rs:583-605`). Phonon: `H_ph = omega b†b + Σ_k lambda_k(t) F_k (b + b†)` with `nph` retained levels (`ed.rs:68-70`, `:609-642`); the Holstein vertex used everywhere is the doublon `DOCC = [(0,true),(0,false),(1,true),(1,false)]` (`ed.rs:974`; `examples/ed_crosscheck.rs:27`).

**Not present** (verified by reading `hamilton.rs` fully): Heisenberg, t-J, Kondo, Anderson-with-Δ(iω), plaquette, lattice chains, spin-orbit, anomalous/superconducting terms (no `(m,true),(n,true)`-only terms in any fixed model; `OpTerm` *could* express them but nothing exercises it — *unverified* whether the Hermiticity guard at `ed.rs:644-652` would pass for an anomalous term, since it requires `h = h†` which BdG terms violate unless doubled).

---

## 3. Basis & Hilbert space

- **Encoding**: occupation bitmask `u64`. Impurity bit = `spin * norb + orb` (`hilbert.rs:101-103`; two-band layout `0=1u,1=2u,2=1d,3=2d` per `ed.rs:22-23`). Bath modes occupy the bits **above** the `2*norb` impurity bits in `bath` order (`ed.rs:24-25`, `:552-553`).
- **Composite layout** (fermion + phonon): `idx = f | (p << nfbits)` where `f` = fermion bits, `p` = phonon number; `dim = 2^nfbits * nph` (`ed.rs:85-107`). `nph = 1` is the fermion-only layout (`ed.rs:34-35`).
- **Fermionic signs**: Jordan-Wigner `(-1)^{number of occupied bits below the mode}`:
  ```rust
  fn apply_ops(ops: &[(usize, bool)], mut st: u64) -> Option<(u64, Complex)>   // ed.rs:489-513
  ```
  right-to-left application (`:491`), `odd = (st & (bit - 1)).count_ones() % 2 == 1` (`:493`), `None` on Pauli blocking (`:495-497`, `:503-505`). Hand-rule test `:811-827`. Impurity-only sector operators use the identical rule (`hilbert.rs:109-121`).
- **Symmetries exploited by the ED itself: none beyond the bitmask.** The joint space is fully diagonalized at dimension `2^(2norb + nbath) * nph` with no block partitioning (`ed.rs:158-161`). The `(N_up, N_dn)` / `N` sectors of `HilbertSpace` (`hilbert.rs:17-26`) are used only (a) to pull the impurity blocks via `sector_block` (`ed.rs:560-576`) and (b) by every solver. No total-S, momentum, point-group, spin-inversion, or particle-hole projection exists in the ED code.
- **Impurity Hilbert space** (shared layer): `build(norb, class)` (`hilbert.rs:125-190`), `norb ≤ 31` asserted (`:127`), states ascending per sector (`:139-170`), `Sector { dim, sig: Sign, npart, states }` (`:30-41`), `COp { blocks: Vec<Option<(usize, DenseMat)>> }` (`:48-52`), `flavor(orb, spin, cre) = cre*norb*2 + spin*norb + orb` (`:81-85`).

---

## 4. Hamiltonian construction

- **Storage**: dense `DenseMat` (row-major `Vec<Complex>`) for the full joint space (`ed.rs:555`). No sparse storage, no matrix-free, no cached index maps beyond the lazy `c_eig` cache (.
- **Assembly** `joint_hamiltonian` (`ed.rs:544-654`), private; public wrappers:
  ```rust
  pub fn hamiltonian_at(ham: &LocalHamiltonian, hs_imp: &HilbertSpace, bath: &[BathCoupling],
                        terms: &[OpTerm], tstp: i64) -> DenseMat                         // ed.rs:658-664
  pub fn hamiltonian_at_phonon(ham, hs_imp, bath, terms, tstp, phonon: &PhononSpec) -> DenseMat  // ed.rs:670-679
  ```
  Steps: (1) scatter each impurity sector block `H_imp ⊗ I_bath ⊗ I_ph` into every bath configuration and phonon number (`:559-576`); (2) add diagonal `Σ eps_b n_b` and `omega * p` (`:577-590`); (3) bath hopping via `apply_term` with both h.c. directions (`:591-605`); (4) caller `OpTerm`s (`:606-608`); (5) e-ph terms with `sqrt(p)` / `sqrt(p+1)` boson matrix elements (`:611-642`); (6) **Hermiticity guard** `|h_ij - h_ji*|² < 1e-24` else panic (`:644-652`).
- `apply_term` (`ed.rs:527-536`): loops over every basis state, applies the string, accumulates `coeff * sign` at `[target, idx]`.
- **Time dependence**: `tstp = -1` is the equilibrium slice; `tstp ≥ 0` reads the post-quench values (`hamilton.rs:489-494`, `ed.rs:656-657`).
- **Two mechanically independent compilers** are cross-checked element-wise ("Tier 0a"): solver-side chain of sector `COp` blocks (`hamilton.rs:506-538`, `add_term_via_cop`) vs ED-side full-space string application — `hamilton.rs:821-869` (two-band, `< 1e-24`) and `:1081-1125` (three-band, `< 1e-14`).

---

## 5. Diagonalization backend

- **Dense only**, via `kadanoffbaym::linalg::eigh` (`ed.rs:40`):
  ```rust
  pub fn eigh(a: &DenseMat) -> (Vec<f64>, DenseMat)   // KadanoffBaym/src/linalg/eigh.rs:22
  ```
  Complex cyclic Jacobi with unitary two-point rotations (`eigh.rs:14-17`), `MAX_SWEEPS = 100` (`:36`), tolerance `1e-15 * ||A||_F` (`:37`), asserts Hermitian within `1e-12` (`:24-27`), eigenvalues ascending, columns eigenvectors (`:11-13`). **No LAPACK, no ndarray/nalgebra/sprs, no Lanczos/Arnoldi.**
- **Full spectrum always** (`ed.rs:161`): `let (evals, evecs) = eigh(&h);`. No partial eigensolver path.
- **Matrix products**: triple-loop `mat_mul` with zero-skip (`KadanoffBaym/src/linalg/mat.rs:221-246`). **No parallelism** anywhere (no rayon, no threads; KadanoffBaym `Cargo.toml` has empty `[dependencies]`).
- **Propagator**: `exp(-i h dt)` via spectral decomposition `V diag(e^{-iE dt}) V†` (`ed.rs:735-744`, `spectral_propagator`). Thermal density matrix `e^{-βh0}/Z` shifted by `E_min` (`ed.rs:747-763`).

---

## 6. Observables

### `EdReference` (equilibrium, `ed.rs:121-323`)
```rust
pub fn build(ham: &LocalHamiltonian, hs_imp: &HilbertSpace, bath: &[BathCoupling,
             terms: &[OpTerm], beta: f64) -> EdReference                                   // :138-144
pub fn build_with_phonon(ham, hs_imp, bath, terms, beta, phonon: Option<&PhononSpec>) -> EdReference  // :150-157
pub fn dim(&self) -> usize                    // :177
pub fn nmodes(&self) -> usize                 // :181
pub fn eigenvalues(&self) -> &[f64]           // :185
pub fn partition(&self) -> f64                // :190  (shifted by Emin)
pub fn greens_tau(&self, mode: usize, tau: f64) -> f64                 // :205  -<c(τ)c†>, Lehmann
pub fn greens_gtr(&self, mode: usize, t: f64) -> Complex                // :220  -i<c(t)c†>
pub fn greens_les(&self, mode: usize, t: f64) -> Complex                // :236  +i<c†c(t)>
pub fn greens_ret(&self, mode: usize, t: f64) -> Complex                // :253  -i<{c(t),c†}>, t>0, no theta
pub fn spectral_function(&self, mode: usize, omega: &[f64], eta: f64) -> Vec<f64>  // :270  Lorentzian A(ω) = -(1/π) Im G^R
pub fn expectation(&self, ops: &[(usize, bool)]) -> Complex             // :294  thermal <O> of any string
pub fn phonon_number(&self) -> f64                                       // :311  <b†b>
```
- Boltzmann weights `e^{-β(E - Emin)}`, `zpart = Σ` (`:162-164`). **Specific heat / entropy are not provided** as functions; `Z(β)` is exposed (`:190`) so a caller could finite-difference — `examples/ed_crosscheck.rs:321-327` computes the thermal energy `Σ E_n w_n / Z` manually from `eigenvalues()` + `partition()`.
- `c_eig(mode)` is lazily cached per mode in a `RefCell<Vec<Option<DenseMat>>>` (`:131-132`, `:194-201`): `V† c_mode V`.
- Matsubara sum is O(dim²) per `(mode, τ)` (`:208-214`); spectral function skips zero weights (`:279-281`).
- Densities and double occupancies are obtained via `expectation` on number strings (`examples/ed_crosscheck.rs:328-337`; `examples/accuracy_vs_ed.rs:399-401`).
- **Not present**: correlation functions ⟨S_z S_z⟩/⟨S_+ S_-⟩ from ED (those come from `Solver::Xca` against TRIQS, `docs/XCA_DLR_INTEGRATION.md:224`), self-energy, susceptibilities, structure factor, entanglement entropy, Lanczos recursion, form factors, Matsubara-frequency G(iω), Keldysh.

### `EdEvolution` (quenched real time, `ed.rs:334-484`)
```rust
pub fn build(h0: &DenseMat, h_steps: &[DenseMat], dt: f64, beta: f64, modes: &[usize]) -> EdEvolution       // :347-353 (piecewise-constant)
pub fn build_with_layout(h0, h_steps, dt, beta, modes, nfbits: usize) -> EdEvolution                     // :361-368
pub fn build_quench(h0: &DenseMat, h1: &DenseMat, nt: usize, dt: f64, beta: f64, modes: &[usize]) -> EdEvolution  // :400-407
pub fn build_quench_with_layout(h0, h1, nt, dt, beta, modes, nfbits: usize) -> EdEvolution               // :414-422
pub fn ntimes(&self) -> usize                                            // :448
pub fn greens_gtr(&self, mode: usize, n: usize, np: usize) -> Complex   // :453
pub fn greens_les(&self, mode: usize, n: usize, np: usize) -> Complex   // :460
pub fn greens_ret(&self, mode: usize, n: usize, np: usize) -> Complex   // :468  (0 for np > n; anticommutator at equal times)
```
- Method: Heisenberg-evolved annihilation matrices `A(t_n) = U† c U` stored for every tracked mode and every step (`:338-340`, `:371-389`); `G` from `Tr[ρ0 A A†]` (`:452-476`). Consecutive identical `h_steps` share one propagator (`:378-381`, `same_matrix` threshold `1e-24`, `:722-732`).
- **Memory**: `modes.len() * (nsteps + 1) * dim²` complex (`ed.rs:332-333`).
- `EdEvolution::build` / `build_with_layout` (piecewise-constant, non-quench) have **no call sites** in src/tests/examples (verified by grep at  — *unverified* against any external reference; the single-quench paths are gated.

---

## 7. Impurity-specific features

- **Bath**: discrete, caller-supplied levels only (`BathCoupling`). No hybridization-function input Δ(iω), no bath discretization, no DMFT loop coupling (`ed.rs:8-10`). The solver-side Δ(τ) is built analytically per level in the tests (`tests/singleband_dimer/main.rs:61-63`, `k_tau`), independently of the ED.
- **Spin-orbit / off-diagonal hybridization**: not in any fixture. Mechanically, `BathCoupling.imp_mode` can point at any impurity mode (spin-up or spin-down: `tests/singleband_dimer/main.rs:46-59` couples one bath site per spin), but the hybridization is always spin-diagonal `v c†_imp c_b`.
- **Superconducting / anomalous**: absent (see  note).
- **Electron-phonon (Holstein)**: one Einstein mode, truncated to `nph` levels, arbitrary fermionic vertex string `ops`, time-dependent `lambda[tstp+1]` (`ed.rs:57-79`). Truncation-convergence gates: `ed.rs:1100-1132`, `tests/holstein_dimer/main.rs:336-354`.
- **Parameter quenches exercised**: U, J, Bz, delta, lambda (`examples/ed_crosscheck.rs:136-145`, `:147-231`); hopping quench `t 1.0 → 0.8` exists only in `ppsc_ref` against C++ PPSC, not ED (`scripts/heavy_gates.sh:79-82`).

---

## 8. Output & interface

- **API only**: structs/functions above. No serialization, no JSON/HDF5/binary writer for ED results. Eigenvalue access is `&[f64]`; eigenvectors are private (`evals`, `evecs` fields at `ed.rs:126-127` are not exposed) — RustED consumers in nQIST never need eigenvectors directly.
- **Text dump format** (the only "file format"), `examples/ed_crosscheck.rs:258-394`, documented in `/home/yun/Working/devel/nQIST/scripts/ed_crosscheck/dumpformat.py:3-20`:
  ```
  MODEL  <name> variant=<v> norb=<n> beta=<b> ntau=<n> nbath=<n> dim=<d> dt=<h> nt=<n>
  PARAM  <name> mu= u= j= delta= bz= eps_up= eps_do=
  QUENCH <name> param=<p> from=<x> to=<x>
  BATH   <name> imp_mode=<m> eps=<x> v=<x>
  PHONON <name> nph=<n> omega=<x> lambda=<x> ops=<mode>:<0|1>,...
  Z      <name> <zpart> <emin>
  EV     <name> <E0> <E1> ...
  OBS    <name> <key> <value>          (energy, n<mode>, docc_<a>_<b>, nphonon)
  M      <name> <mode> <i> <tau> <G>
  RTEQ   <name> <kind> <mode> <t> <Re> <Im>       (kind in ret|les|gtr)
  RT     <name> <kind> <mode> <n> <np> <Re> <Im>
  ```
  all floats `{:.16e}`. Reader/writer `dumpformat.py:87-180`.
- **CLI**: two examples: `cargo run --release --example ed_crosscheck -- > nqist.txt` (`ed_crosscheck.rs:12`) and `cargo run --release --example accuracy_vs_ed -- [--only a,b] [--quick]` with env `NQIST_ACC_PROFILE=1` (`accuracy_vs_ed.rs:20-27`).
- **External calibration** (`/home/yun/Working/devel/nQIST/scripts/ed_crosscheck/`): `run.sh` (`:24-40`) dumps nQIST, rebuilds every model with PyED (`pyed_ref.py`) and Pomerol (`pomerol_ref.cpp`, `CMakeLists.txt`), compares with `compare.py`. Tolerances `DEFAULT_ABS = 1e-10`, `DEFAULT_Z_REL = 1e-12` (`compare.py:17-18`). Recorded result 2026-11-25: all 8 models PASS, worst deviations 2.3e-13 (holstein spectrum) down to 1e-15 (`README.md:74-89`).
- **Test fixtures / snapshots**: `data/triqs_xca/*/ed/{summary.txt,G_tau_dense.txt}` are **PyED-generated external references** for TRIQS/xca validation (`data/triqs_xca/hubbard/beta50/ed/summary.txt:1-2`), not outputs of `nqist::ed`. `data/ppsc/*` are C++ PPSC goldens.

---

## 9. Call sites (benchmark usage)

### Library-internal (non-benchmark)
| Site | Use | Tolerance |
|---|---|---|
| `/home/yun/Working/devel/nQIST/src/xca_bridge.rs:64` | `ed::hamiltonian_at(ham, hs, &[], &[], tstp).raw()` → `H_loc` for `xca_dlr::FockSpace` (`Model::new`, `:61-115`) | — |
| `/home/yun/Working/devel/nQIST/src/xca_bridge.rs:2143` | `ed::hamiltonian_at(...)` as base for a complex-hopping two-band model fed to `from_fock_matrix` | — |
| `/home/yun/Working/devel/nQIST/src/hamilton.rs:849, :1106` | Tier 0a: sector-block compiler vs ED string compiler | `< 1e-24` (2-band), `< 1e-14` (3-band) |
| `/home/yun/Working/devel/nQIST/src/hamilton.rs:1372` | `from_fock_matrix` round-trip via `hamiltonian_at` | exact `==` |
| `/home/yun/Working/devel/nQIST/src/observable.rs:447` | `hamiltonian_at` → `from_fock_matrix` → observables parity | `≤ 1e-13` (`:478`) |

### Equilibrium Matsubara gates (quantity: `max |G_solver(τ_m) − ed.greens_tau(mode, τ_m)|` over interior points `m = 1..ntau−1`)
| File:line | Solver | Budget |
|---|---|---|
| `/home/yun/Working/devel/nQIST/tests/singleband_dimer/main.rs:170-179` (via `:224-232`) | NCA | `4.5e-2` (`:231`) |
| same `:236-246` | OCA | `1.0e-2` (`:245`; measured 4.09e-3 / 3.44e-3) |
| same `:578-588` | XCA(1)/XCA(2) | `4.5e-2` / `1.0e-2` (`:580`) |
| same `:194-210` (atomic, V=0) | NCA/OCA/XCA | `< 1e-6` (`:208`) |
| `/home/yun/Working/devel/nQIST/tests/xca_twoband_dimer/main.rs:1354-1405` (Kanamori) | NCA / OCA | `1.5e-2` / `1.0e-3` (`:1398`, `:1402`) |
| same `:1418-1475` | Ppsc vs Xca + ED | `ed_budget = [1.5e-2, 1.0e-3]` (`:1443`); `|Ppsc−Xca| < 1e-6` (`:1468`) |
| same `:1555-1601` (Bz field) | NCA / OCA | `2.0e-2` / `1.0e-3` (`:1597`, `:1601`) |
| same `:1618-1715` (atomic) | NCA/OCA/XCA | `< 1e-6` (`:1712`) |
| same `:1988-2020` (density, orders 1/2/3) | XCA | `1.1e-2` / `1.0e-3` / `1.0e-4` (`:2018-2020`) |
| `/home/yun/Working/devel/nQIST/tests/threeband_dimer/main.rs:545-601` | NCA/XCA1 `2.0e-2`; OCA/XCA2 `2.0e-3` (density); Kanamori+Bz: `2.5e-2` / `1.5e-3` | per-test |
| same `:333-358` (atomic) | Ppsc `< 5.0e-6` coarse + `fine < 0.2*coarse` (`:350-357`); Xca `< 1.0e-9` (`:344-347`) | |
| `/home/yun/Working/devel/nQIST/tests/holstein_dimer/main.rs:496-517` (phonon, nph=12) | NCA / OCA | `5.0e-2` / `1.0e-2` (`:515-516`); spin symmetry `1e-8` |
| same `:523-546` | XCA(1)/XCA(2) | same budgets |
| same `:367-388`, `:429-462` | coupling-normalization scan | `physical*5 < ppsc`; `right < 0.2*e` |

### Real-time quench gates (quantity: `|G^R(n,j) − ev.greens_ret|`, `|G^<(j,n) − ev.greens_les|` at a few `(n,j)` pairs)
| File:line | Budget |
|---|---|
| `tests/singleband_dimer/main.rs:466-543` | NCA `8.0e-2`, OCA `1.0e-2` (`:539`); OCA V/2 scaling `w_half < w/8` (`:555-558`) |
| `tests/xca_twoband_dimer/main.rs:1226-1312` | order 1 `7.0e-2`, order 2 `1.0e-2` (`:1302-1306`) |
| `tests/threeband_dimer/main.rs:948-1060` | NCA `8.0e-2` (density) / `1.0e-1` (Kanamori); OCA `5.0e-3` (`:1035-1039`) |
| `tests/holstein_dimer/main.rs:770-837` | NCA `8.0e-2`, OCA `2.0e-2` (`:815`); V/2 `w_half < w/4` (`:833-836`) |
| `tests/spectral_dimer/main.rs:226-304` | A(ω) vs `ed.spectral_function`: `worst < 8.0e-2`, integrated weight `1.0e-2`, ED self-FT `< 3.0e-2`, FDT `1.0e-1`, Hann `5.0e-2` (`:24-26`, `:287-303`) |
| `tests/spectral_dimer/main.rs:458-588` | Wigner spectra vs `EdEvolution`: `2.5e-2` ret, `2.0e-2` less/gtr (`:27-29`) |

### ED self-consistency gates (internal, `ed.rs` tests `:769-1234`)
JW hand rules `:811`; two-level spectrum `:830` (`1e-12`); partition vs sector-eigh `:856` (`1e-12`, `1e-10`); anticommutator `G^>(0)−G^<(0) = −i` `:879` (`1e-20`); no-quench evolution ≡ Lehmann `:892` (`1e-18`); single-level closed form `:923` (`1e-24`); phonon layout ≡ fermion-only `:977` (`1e-12`/`1e-28`); displaced-oscillator spectrum `:1029` (`1e-9`); thermal phonon number `:1064` (`1e-8`); atomic A(ω) two Lorentzians `:1209` (`1e-12`). External: `tests/xca_twoband_dimer/main.rs:147-179` and `:1731-1760` tie the hand-built `twoband_exact` to `EdReference` at `1e-12` / `1e-10`.

---

## 10. Scale

| Fixture | norb | nbath | nph | dim | β | τ grid | rt grid |
|---|---|---|---|---|---|---|---|
| singleband dimer | 1 | 2 | 1 | 16 | 5 | ntau 96 | nt 40 × h 0.025 (NCA), nt 24 × h 0.025 (OCA) |
| two-band dimer | 2 | 2 | 1 | 64 | 5 | 96 | nt 40 / 24, `H_RT` *unverified* (not read) |
| three-band dimer | 3 | 3 | 1 | 512 | 5 | 64 (128 for rt) | nt 24 × h 0.025, window 0.6 |
| Holstein dimer | 1 | 2 | 12 (tests) / 16 (crosscheck) | 192 / 256 | 5 | 64 | `nt = 0.6/h`, h 0.025 default, `NQIST_H` env override (`holstein_dimer/main.rs:732-736`) |
| crosscheck | all | — | — | up to 4096 (3-band × 16 ph: *not run*; holstein only) | 5 | 96/64 | nt 12 × h 0.05 |

`tests/threeband_dimer/main.rs:237` asserts `ed.dim() == 512`; `tests/holstein_dimer/main.rs:285` asserts `16 * NPH`.
**Timings**: only instrumented in logs ("building 512-state ED quench reference … ready in {:?}", `threeband_dimer/main.rs:950-959`); no number is recorded in code/docs — *unverified*. The heavy-gate ETAs (`scripts/heavy_gates.list`) are solver costs, not ED. The 512×512 complex Jacobi + 25 propagator multiplications is the largest ED workload.

---

## 11. Dependencies

`/home/yun/Working/devel/nQIST/Cargo.toml:7-13`: `kadanoffbaym = { path = "../KadanoffBaym" }`, `edition = "2024"`, `[profile.release] opt-level = 3, lto = "thin", codegen-units = 1`. KadanoffBaym `Cargo.toml` has **empty** `[dependencies]`, `license = "GPL-3.0-only"`. ED uses exactly: `kadanoffbaym::complex::Complex`, `kadanoffbaym::linalg::{DenseMat, eigh}` (`ed.rs:39-40`), `kadanoffbaym::types::Sign` (`hilbert.rs:8`). RustED therefore needs to reproduce `DenseMat::{zeros, zeros_shape, identity, get, set, size, nrows, ncols, raw, adjoint, mat_mul}` and `eigh`.

---

## 12. Known limitations, TODOs, pain points

- **Stale doc**: `/home/yun/Working/devel/nQIST/docs/FEASIBILITY.md:2109-2111` says "an ED with a phonon mode, which `ed.rs` does not currently provide" — but `PhononSpec` / `build_with_phonon` / `hamiltonian_at_phonon` exist (`ed.rs:72-79`, `:150`, `:670`) and are gated by `tests/holstein_dimer`. The note predates the phonon addition (FEASIBILITY.md dated Nov 24; holstein_dimer Nov 24 04:29).
- **O(dim²) Lehmann loops** per `(mode, τ)` / `(mode, t)` (`ed.rs:208-214`, `:223-231`, `:239-247`, `:256-264`, `:275-289`): fine at dim ≤ 512, prohibitive beyond ~10⁴.
- **Memory** of `EdEvolution` grows as `modes × (nsteps+1) × dim²` (`ed.rs:332-333`).
- **Hermiticity guard is a hard `assert!`** with `1e-24` (`ed.rs:647-650`): a missing h.c. panics rather than returning `Err` (unlike `from_terms`, which returns `Result`).
- **Phonon truncation must be chosen by the caller**; convergence must be checked manually (`ed.rs:1100-1132`; `holstein_dimer/main.rs:336-354`). Pomerol only builds `2^k` levels, so the crosscheck fixes `NPH = 16` (`ed_crosscheck.rs:23-25`).
- `EdEvolution::build`/`build_with_layout` (piecewise-constant) have **no test or call site** (grep at  — *unverified*.
- `norb ≤ 31` hard assert in `hilbert::build` (`hilbert.rs:127`); `Layout::dim` uses `1usize << nfbits` (`ed.rs:97`), so the joint space is bounded by `usize` bits in practice.
- Eigenvectors are never exposed; no Matsubara-frequency representation.
- `#![forbid(unsafe_code)]` (`lib.rs:14`) — the whole stack is safe Rust; the Jacobi backend is scalar.

---

## 13. Design notes / equations in docs

- No dedicated ED design document. The design lives in the `ed.rs` header (`:1-36`): joint-space layout, mode convention, right-to-left strings, explicit h.c. requirement, phonon packing.
- `scripts/ed_crosscheck/README.md:1-93`: role of the module ("the arbiter of every solver-vs-ED gate"), the two independent external references, model list, tolerances, result table.
- Hamiltonian equations: `hamilton.rs:48-51`, `:62-70`, `:104-112` (quoted in ; multiplet closed forms in test comments `:872-880`, `:1044-1050`.
- Lehmann formulas implemented (`ed.rs`): `G(τ) = -(1/Z) Σ_ij w_i |c_ij|² e^{-τ(E_j − E_i)}` (`:205-216`); `G^>(t) = -i/Z Σ_ij w_i |c_ij|² e^{i(E_i−E_j)t}` (`:220-233`); `G^<(t)` with `w_j` (`:236-249`); `G^R` with `w_i + w_j` (`:253-266`); `A(ω) = (1/πZ) Σ_ij (w_i+w_j)|c_ij|² η/[(ω−E_j+E_i)² + η²]` (`:270-291`).
- `docs/XCA_DLR_INTEGRATION.md:49-52`: `H_loc` for the DLR engine is built by `ed::hamiltonian_at`, `c_a` assembled from `hs.ops`.
- `docs/FEASIBILITY.md:194-201`: the inline 64-state Jacobi ED reference of the m=3 real-time validation (error sequence 0.0671 → 0.0630 → 0.0523).

<results>
<files>
- /home/yun/Working/devel/nQIST/src/ed.rs - The ED module: EdReference, EdEvolution, BathCoupling, PhononSpec, hamiltonian_at[_phonon], JW kernel apply_ops, 15 unit tests
- /home/yun/Working/devel/nQIST/src/hamilton.rs - LocalHamiltonian (5 fixed models + Terms), OpTerm/Term, sector_block, from_terms, from_fock_matrix, Kanamori strings
- /home/yun/Working/devel/nQIST/src/hilbert.rs - Impurity Fock space with (N_up,N_dn)/N sectors and sector-blocked c/c† operators
- /home/yun/Working/devel/KadanoffBaym/src/linalg/eigh.rs - Diagonalization backend: complex cyclic Jacobi eigh
- /home/yun/Working/devel/KadanoffBaym/src/linalg/mat.rs - DenseMat (row-major Vec<Complex>) with triple-loop mat_mul
- /home/yun/Working/devel/nQIST/examples/ed_crosscheck.rs - Text dump of all 8 fixtures in the cross-check record format
- /home/yun/Working/devel/nQIST/examples/accuracy_vs_ed.rs - NCA/OCA/XCA accuracy vs ED on all fixtures (G(τ), n, docc)
- /home/yun/Working/devel/nQIST/scripts/ed_crosscheck/README.md - External calibration (PyED, Pomerol), tolerances 1e-10 abs / 1e-12 rel Z, result table
- /home/yun/Working/devel/nQIST/scripts/ed_crosscheck/dumpformat.py - Record format spec and reader/writer
- /home/yun/Working/devel/nQIST/scripts/ed_crosscheck/compare.py - Comparison tolerances and join keys
- /home/yun/Working/devel/nQIST/tests/singleband_dimer/main.rs - 16-state ED benchmark call sites and budgets
- /home/yun/Working/devel/nQIST/tests/xca_twoband_dimer/main.rs - 64-state ED benchmarks, hand-built twoband_exact inline ED, budgets
- /home/yun/Working/devel/nQIST/tests/threeband_dimer/main.rs - 512-state ED benchmarks and budgets
- /home/yun/Working/devel/nQIST/tests/holstein_dimer/main.rs - Fermion+phonon ED (dim 192) benchmarks and budgets
- /home/yun/Working/devel/nQIST/tests/spectral_dimer/main.rs - spectral_function and EdEvolution Wigner-spectrum gates
- /home/yun/Working/devel/nQIST/src/xca_bridge.rs - Library consumer: ed::hamiltonian_at → xca_dlr FockSpace (Model::new)
- /home/yun/Working/devel/nQIST/src/xca_rt/tests.rs - Inline 64-state real Jacobi ED (rt_ed_reference_error_sequence), not using ed.rs
- /home/yun/Working/devel/nQIST/Cargo.toml - Single dependency kadanoffbaym; no LAPACK/rayon/sparse crates
- /home/yun/Working/devel/nQIST/docs/FEASIBILITY.md - Stale note claiming ed.rs lacks a phonon mode; inline-ED validation record
</files>

<answer>
nQIST's ED module is a dense, full-Fock-space, bitmask-encoded exact diagonalization of an impurity plus a handful of discrete bath levels plus an optional truncated Einstein phonon, diagonalized with a pure-Rust complex cyclic Jacobi (`kadanoffbaym::linalg::eigh`). RustED must reproduce, at minimum: (1) the six `LocalHamiltonian` variants — single-band Hubbard (p-h form), two- and three-band Kanamori density-density, two- and three-band full rotationally-invariant Kanamori with spin-flip/pair-hopping strings, and a general complex operator-string form with `from_fock_matrix`; (2) `BathCoupling` discrete baths and `PhononSpec` (nph levels, time-dependent lambda, arbitrary fermionic vertex); (3) Jordan-Wigner string application with bit = spin*norb + orb and bath bits above the impurity bits; (4) a Hermitian full-spectrum dense eigensolver at dim ≤ 512 (512×512 complex) plus spectral propagators exp(-iH dt) and thermal density matrices; (5) Lehmann observables G(τ), G^>(t), G^<, G^R, Lorentzian A(ω), Z, thermal ⟨O⟩ for any string, ⟨b†b⟩, full eigenvalue list; (6) stepwise unitary evolution for single and piecewise-constant quenches with two-time G^{>,<,R}(t_n, t_np); (7) a text dump in the exact crosscheck record format so the PyED/Pomerol calibration (1e-10 abs, 1e-12 rel Z) can be rerun. No lattice models, no symmetry sectoring beyond the bitmask, no sparse/Lanczos path, no self-energy/susceptibility/entanglement, no file I/O beyond the text dump exist to replicate. The current consumers never read eigenvectors, never go beyond dim 512 (fermion) / 256 (with phonon), and rely on absolute tolerances from 1e-6 (atomic quadrature) up to 1e-1 (real-time NCA).
</answer>

<next_steps>
For RustED's feature boundary: treat the 20 public items in  as the mandatory API surface, keep the Jordan-Wigner mode convention (bit = spin*norb + orb, bath bits above, phonon number above the fermion bits) bit-for-bit so the existing fixtures and the crosscheck dump remain valid, and plan a sparse/Lanczos path only if larger baths are a goal — nothing in nQIST exercises it. Where a verbatim behavioural detail matters for the gates: Hermiticity guard, `nph = 1` ≡ fermion-only layout, `greens_ret` returning 0 for np > n, and the `tstp + 1` time-array convention. Uncertainties flagged in the report: `H_RT` of the two-band real-time fixture, the piecewise-constant `EdEvolution::build` path (untested upstream), and whether anomalous terms would pass the Hermiticity assert.
</next_steps>
</results>