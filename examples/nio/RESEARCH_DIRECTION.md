# Can a finite L-edge probe isolate one complex multiplet coherence?

**Follow-up:** [Relaxation counterexample and a Cu M-edge control](READOUT.md).
The stationary null below does not imply a null for time-dependent populations.
The Cu test uses a different symmetry and does not inherit the Ni XAS prohibition.

**Decision, 2026-12-28.** Stop the original pump-sign proposal. Keep the
three-probe-phase test below as a **methods result for a cubic ion**, not an
explanation of the UV-pumped NiO data. It separates one symmetry component
of a coherence from *every stationary density matrix*, including alignment
inside degenerate levels. In the noise-free calculation both quadratures can
be recovered at one delay. The required preparation, count rate and phase
control have not been demonstrated for NiO.

![Two stationary-free RIXS contrasts versus delay, bandwidth and extra timing jitter](figures/fig21_coherence.png)

The plotted quantities are fractions of the mean **Raman-prepared gain-band**
intensity. They are neither fractions of the equilibrium RIXS peak nor
predictions for the full pumped sample. The curves illustrate a freely evolving
post-pump state, not 400 fs of demonstrated coherence survival.

## Reproduce

From the RustED root, with the sibling Fir dependency present:

```sh
cargo run --locked --release --example nio_coherence_time
python3 -B -W error examples/nio/coherence.py
python3 -B -W error examples/nio/plot_coherence.py
```

- [Rust driver](../nio_coherence_time.rs): reuse `model.rs` and `spectra.rs`;
  solve the 190 valence and 120 intermediate states, export all three complex
  dipoles, generators, energies, evolved states and reference cuts under
  `target/nio-coherence/`. No changes to the library or the static tables.
- [Analysis](coherence.py): NumPy 2.1.3 and SciPy 1.15.3. [Plot](plot_coherence.py):
  Matplotlib 3.10.0. The Python calculation uses one BLAS thread. The Rust
  example took about 15 s after compilation; the analysis took 93 s and about
  237 MiB peak RSS on this machine. Results are in [data/coherence](data/coherence/).
- The working tree with concurrent RustED refactoring and a separate source
  snapshot of `bfadd337` with Fir `51ffb94`, both with these same new files,
  gave byte-identical results for all 53 raw files, 15 TSV tables and Fig. 21.
  This checks reproducibility, not the Hamiltonian against a different solver.
- [Checks](data/coherence/checks.tsv): 64 groups of numerical checks. A failed
  check raises an exception. The small input-column cutoff retains whole
  levels; the maximum discarded density norm was below 1e-9. Intermediate and
  final states are not truncated. Energies are in eV; delays are in fs.

## 1. Why the earlier 2% signal is withdrawn

The stationary part of a post-pump state is the infinite-time average

$$\mathcal P_H(\rho)=\sum_E P_E\rho P_E,\qquad C=\rho-\mathcal P_H(\rho).$$

The projectors include all partners of each energy (numerical tolerance
1e-8 eV). This does **not** remove stationary polarization or coherence within
one degenerate level. Deleting entries outside the numerical diagonal instead
changes the answer under a rotation inside such a level.

[Snapshot audit](data/coherence/snapshot.tsv), old grid and geometry, raw
incident energy -5.94 eV, core HWHM 0.24 eV, final Gaussian **sigma** 0.09 eV,
no elastic lines. Each fraction is a maximum absolute difference divided by
the maximum of the full spectrum over the same loss grid, not a local ratio.

| Initial state | Entrywise deletion | Inter-energy contribution |
|---|---:|---:|
| Original one-vector preparation | 2.02051% | 0.008497% |
| Equal ground triplet | 0.007761% | 0.007761% |

The old width scan also held the RIXS core width fixed, and two fixed-cut
indices missed the grid origin. Both are corrected. The finite-pulse test
below uses a different resolution convention and includes elastic paths.

The old drive is $i[N_d,H]$ with the actual hybridizations, a **scalar** under
cubic rotations. The ligand combinations are not oxygen positions. This is a
synthetic test, not the optical current of the solid. The reference reproduces
the old midpoint pulse on $u\in[-4,4]$ in inverse eV; the [sign test](data/coherence/pump_sign.tsv)
uses $\pm0.05\exp(-u^2/3)\sin(\Omega u)$ on $[-8,8]$ with independent adaptive
propagation, followed by free evolution to 120 fs from pulse center. The
5.5–8.5 eV **energy-window** population is 0.03798 at 6.826 eV and 0.0000325 at
4.66 eV. This is not a charge projector or an optical-accessibility bound.
At 6.826 eV, the pump-sign odd RIXS fraction changes from 2.28e-11 for a
0.09 eV probe sigma to 0.00418 at 2 eV. The Gaussian overlap of pathways
separated by 6.826 eV explains why bandwidth matters. Neither sign reversal
nor the XAS/RIXS peak ratio establishes a universal coherence selection rule.

## 2. Finite pulse, lifetime and integration

Use a weak, coherent incident probe after preparation, a time-independent
Hamiltonian during detection, electric dipoles, a common core half-width
$\Gamma$, and frequency-resolved emission with **no emission-time gate**.
Write $D_{ni}$ for absorption, $B_{fn}$ for emission, $w$ for the carrier and
$\ell=w-\omega_{out}$ for loss. For intensity standard deviation $s$ and
chirp sign and strength $b$, take

$$F_b(x)=(2\pi s^2)^{-1/4}\exp[-(1-i b)x^2/(4s^2)].$$

The density matrix is evaluated at the probe center. Integrating first over
the core propagation time $t'-t\ge0$ and then over the absorption time gives

$$A^b_{fi}(\ell)=F_b(\ell-E_f+E_i)\sum_n
\frac{B_{fn}D_{ni}}{w-\ell+E_f-E_n+i\Gamma},\qquad
I_b(\ell)=\sum_{fij}A^b_{fi}\rho_{ij}A^{b*}_{fj}.$$

The Gaussian is even, so the sign of its argument is immaterial here. The
**emitted** frequency fixes the resolvent at a common final state, not the
incident carrier. Convolve the intensity, not the amplitude, with the detector
response. Sum unanalysed outgoing polarizations incoherently. This reduction
of the ordered amplitude times its conjugate does not cover pump/probe overlap.
Direct time quadrature at three losses and $b=0,\pm1$ gave a maximum relative
kernel error of 9.90e-13. Independent fixed-cut calculations reproduced
RustED's *snapshot* XAS and RIXS to absolute errors below 1.4e-15.

For the unchirped, pulse-integrated XAS probability the contribution of
$(i,j,n)$ is $D_{ni}D^*_{nj}\rho_{ij}$ times

$$e^{-\Delta_{ij}^2/(8s^2)} V_{s,\Gamma}(w-E_n+(E_i+E_j)/2),
\qquad \Delta_{ij}=E_i-E_j,$$

where $V$ is the unit-area Gaussian–Lorentzian convolution. This follows by
multiplying the two Gaussian amplitudes and averaging a common Lorentzian
shift of the core energy. It is not a general transmission or fluorescence
model. The [full carrier integral](data/coherence/integral.tsv) therefore
multiplies each dipole product by the real overlap above. In contrast, the
RustED snapshot product of two normalized retarded/advanced amplitudes
integrates to $2i\Gamma/(\Delta_{ij}+2i\Gamma)$ by residues. Both factors
are one at equal energy. Summing the three incident dipoles gives
$\sum_a D_a^\dagger D_a=(2/5)(10-N_d)$; inter-energy matrix elements need
not vanish. Independent infinite-line quadrature agreed within 4.5e-15.
A snapshot is not obtained by simply replacing the pulse width by a lifetime.

## 3. A cubic polarization difference invisible to dipole XAS

The calculation uses the Table S1 single-ion Hamiltonian in [NOTES.md](NOTES.md),
without an exchange field unless specified. The first two excited triplets
are at 1.038931 and 1.086740 eV. Their total, spin-orbit-coupled $C_4$
characters are +1 and -1, identifying $T_{1g}$ and $T_{2g}$ in the cubic
model. Their separation is **47.80893 meV** (period **86.5041 fs**). The
midpoint $c=1.062835$ eV sets the two-color separation and the gain window;
it was not fit to the experimental transient.

**Conditional preparation.** Retain the weak stimulated Raman branch with
absorption from a high color $i$ and stimulated emission into a low color
$j$. Both are transform-limited, with spectral intensity sigma 0.05 eV.
Their carriers are the calculated isotropic L3 maximum $w_0$ and $w_0-c$.
For each initial ground partner $g$, integrate the complex amplitude

$$R^{ij}_{fg}=\int d\omega\;F_H(\omega)F_L^*(\omega+E_g-E_f)
\sum_n\frac{(D_j^\dagger)_{fn}(D_i)_{ng}}{\omega+E_g-E_n+i\Gamma}.$$

Form $\rho^{ij}=R^{ij}\rho_g R^{ij\dagger}$, with the whole ground triplet
equally weighted. No other final level is selected by hand. Use a common
normalization $Z=\sum_{ij}\mathrm{Tr}\rho^{ij}/6$ over the six ordered pairs:

$$M=\frac{\sum_{ij}\rho^{ij}}{6Z},\quad
S=\frac{\rho^{xy}+\rho^{yz}+\rho^{zx}-\rho^{yx}-\rho^{zy}-\rho^{xz}}{6Z}.$$

$M\pm S$ are positive. $S$ is a **difference**, not an isolated physical state.
The two groups must be compared at matched fluence, not normalized separately.
The simulation omits absolute Raman yield, competing pathways, real core
population, Auger damage and other backgrounds.

**Selection rule.** Cubic operations permute the three axes up to signs;
axis signs cancel in each branch density. The alternating sum changes sign
under an odd permutation and is even under inversion, hence transforms as
$A_{2g}$. An E1 XAS tensor transforms as
$T_{1u}\otimes T_{1u}=A_{1g}+E_g+T_{1g}+T_{2g}$, with no $A_{2g}$.
This holds for each pair of initial energies and *complete* intermediate
energy projector. The maximum of the nine signed XAS tensor elements divided
by the corresponding maximum for $M$ is 6.85e-14. A single unprojected
preparation is not XAS-dark. The four-dipole RIXS intensity admits $A_{2g}$;
cycling the probe instead of the preparation gives the same projected
coefficient in the cubic limit. Neither the raw XAS nor the raw RIXS signal
is required to vanish.

## 4. Two contrasts at one delay, no fitted static offset

Probe at $w=w_0-c$, $\Gamma=0.24$ eV, $s=28.909$ meV. The 25 meV detector
sigma gives 90 meV combined Gaussian FWHM in quadrature. This partition is a
design choice, not an inferred beamline specification. Use crossed $x\to y$
polarizations. Write $U_b,L_b$ for the signed RIXS intensities integrated
over the upper and lower halves of $[-c-0.15,-c+0.15]$ eV in **loss**.
For the same delay and identical incident spectral intensity, measure three
spectral phases $0,+b,-b$ and construct

$$W_b=U_b+L_b,\qquad D_b=U_b-L_b,$$

$$Q=W_0-(W_b+W_{-b})/2,\qquad H=(D_b-D_{-b})/2.$$

This is one delay, **not** one shot: the explicit preparation cycle requires
six ordered settings at each of the three phases. In a common $(f,i,j)$
term the probe phase factor is $\exp(i\theta)$, where
$\theta=b\Delta_{ij}[\ell-E_f+(E_i+E_j)/2]/(2s^2)$. Thus $Q$ weights the
interference by $1-\cos\theta$, and $H$ by $i\sin\theta$ with opposite signs
in the two halves. **Both vanish for every $E_i=E_j$**, including non-diagonal
matrices inside a degenerate level, before any energy or polarization sums.
The odd integrand would largely cancel in an unsplit symmetric band. The null
requires a stationary Hamiltonian, equal spectral intensities and matched
response; a nonzero contrast alone does not identify which levels interfered.

[Results](data/coherence/chirp.tsv) for $b=1$ (26.81 fs transform-limited
and 37.91 fs chirped intensity FWHM). Normalize by the unchirped gain-window
signal from $\mathcal P_H(M)$, 0.0415468 in the calculation's units. Amplitudes
are sinusoidal coefficients, not peak-to-peak values.

| Readout | 47.81 meV amplitude | Stationary contribution |
|---|---:|---:|
| Unshaped polarization difference | 15.696% | 0.364% |
| Chirp-even difference $Q$ | 4.453% | zero |
| Chirp-odd difference without splitting | 0.538% | zero |
| Chirp-odd split window $H$ | 5.882% | zero |

[Delay trace](data/coherence/delay.tsv): at 120 fs the two signed differences
are -2.5825% and +4.7600%. A fit without the level spacing as input recovers
the gap within 4.2e-10 eV in noiseless data. [Polarization tests](data/coherence/polarization.tsv):
interchanging $xy$ and $yx$ reverses both signals; $xx$ extinguishes them.
For incident $x$ and incident wavevector along $(0,1,1)$, summing outgoing
polarizations at a signed rotation $\alpha$ within the $yz$ plane produces
$\sin(2\alpha)$ times the unnormalized $xy$ coefficient. At 125 degrees the
normalized amplitudes are 1.94% and 2.56%, with a null at 90 degrees.
Circular helicity reversal alone does not isolate the coherence here.

### What is recovered

$T_{1g}\otimes T_{2g}$ contains $A_{2g}$ once. On the chosen ordered triplet
pair the projected kernels are therefore complex multiples $g_r u$ of a
single unit tensor, with its phase fixed by the unchirped detector. In the
code the contraction is $\sum_{ij} K_{ij}\rho_{ij}$ without conjugating $K$.
The target coordinate is $v=\sum u_{ij}S_{ij}$ on that pair. Each contrast is
$2\mathrm{Re}(g_r v)$ plus contributions from **other gaps**. The detector
calibration uses dipoles and levels only, not the unknown state. Invert the
real matrix with rows $2(\mathrm{Re}\,g_r,-\mathrm{Im}\,g_r)$.

The two rows are separated by **89.46 degrees** in magnitude (signed gain
phase -89.46 degrees), condition number **1.32**. At $b=1.25$ the latter is
1.013 without noise weighting; this is not necessarily the best count-rate
choice. The projected norm is [0.120644, not the unprojected 0.278028](data/coherence/inversion.tsv).
At four delays, for the original state and a separate test with 37% retained
coherence and 1.17 rad added target phase, the maximum [complex-coordinate
error](data/coherence/quadratures.tsv) was 5.94e-10. No other delay or known
dc value enters the inversion. This precision is internal consistency, not
experimental accuracy. The ideal preparation makes other harmonics negligible;
without that isolation, a single delay yields only two linear combinations,
not a general density-matrix reconstruction.

## 5. How this could fail

- **Spin-orbit and field controls.** The [control table](data/coherence/controls.tsv)
  ranks individual harmonics by the unshaped signed signal. With 3d spin-orbit
  coupling set to zero the target levels coalesce; a 17.05% stationary
  polarization difference remains, but no 47.81 meV beat. Halving the
  coupling gives 21.69 meV; multiplying by 1.25 gives 62.55 meV. Removing
  ligand hybridization and recentering the pump and window gives a 55.41 meV
  beat with $Q,H$ amplitudes 8.71%, 9.54%. This is an ionic limit, **not** a
  second material or cluster. Adding $h_z S_z$ to the 3d shell breaks cubic
  symmetry. At 10 meV the two largest unshaped harmonics are 39.52 and
  57.90 meV; at 120 meV the largest is 109.93 meV. The signed XAS tensor is
  no longer zero (ratios about 0.088 and 0.087, not spectral peak ratios).
  These controls thermally weight the three lowest states at 300 K. The
  stationary phase null survives; the isolated-pair inversion need not.
- **Probe model.** The [width scan](data/coherence/widths.tsv) varies the probe core
  HWHM independently of incident bandwidth at fixed preparation. For the
  nominal unchirped case, freezing the intermediate propagator at $w+E_i$
  instead of $w-\ell+E_f$ gives 17.30% instead of 15.70%. The raw complex
  harmonic has 22.66% relative error and -10.77 degrees of phase bias; these
  are not errors in the *total* intensity. The [settings scan](data/coherence/settings.tsv)
  varies pump bandwidth, detector resolution and probe detuning.
- **Timing.** For *additional*, independent Gaussian jitter of FWHM $J$,
  multiply a beat of energy $d$ by $\exp[-(dJ/\hbar)^2/(16\ln2)]$.
  [At 25 fs](data/coherence/timing.tsv) the predicted $Q,H$ amplitudes are
  3.31%, 4.37%; at 100 fs, 0.038%, 0.051%. Do not use an overall instrumental
  resolution as extra jitter on top of its constituent pulse widths.
  [Dephasing](data/coherence/dephasing.tsv) only scales pre-existing
  inter-energy coherence before the probe. It does not simulate decoherence,
  population relaxation or a varying Hamiltonian during a chirped pulse.
  Those processes can themselves produce differences for nonstationary samples.
- **Phase and intensity stability.** Without spectral mutual coherence across
  47.81 meV, these cross terms disappear. The [mismatch test](data/coherence/mismatch.tsv)
  splits carrier or width errors symmetrically between opposite chirps,
  recalibrating the loss axis. A 10 meV differential carrier error leaks
  -0.378% of the mean stationary signal into the odd readout before the
  polarization difference, +0.00777% of the reference after it. These are
  specific simulations, not bounds on all possible systematic errors.
- **Counting statistics.** For $N$ detected gain-band photons divided equally
  among the three phases, matched preparation settings and independent Poisson
  counts, neglect background and uncertainty of the reference. The normalized
  signed sum at one phase has variance about $3/N$. Squaring the weights gives
  $4.5/N$ for $Q$ and $1.5/N$ for $H$. At each channel's own extremum a
  five-standard-deviation signal would need roughly 56,700 and 10,800 total
  photons, respectively, at the nominal amplitudes. Uniform full-cycle fitting
  of one known-frequency quadrature costs about twice as many. These are
  optimistic detected-count estimates, not incident fluxes or acquisition times.
  If only a fraction $f$ of the measured band carries the contrast, counts
  scale as $1/f^2$ at fixed contrast per prepared ion. Attenuation by timing
  jitter incurs the same inverse-square penalty.

## 6. Scope relative to prior work and next decision

Literature check, 2026-12-28 (targeted, not exhaustive):

- [Chen et al., PRB 99, 104306](https://doi.org/10.1103/PhysRevB.99.104306)
  and [Jost et al., PRX 15, 011012](https://doi.org/10.1103/PhysRevX.15.011012)
  already treat time-resolved scattering and, in the latter case, full
  multiplet wave packets, Rabi dynamics and anti-Stokes features. Finite
  probes are also treated in [molecular tr-RIXS](https://arxiv.org/abs/2403.11005).
- [Polarization-dependent RIXS tensors](https://arxiv.org/abs/2510.12891)
  and [multipole selection rules](https://arxiv.org/abs/2612.17831) preclude
  claiming the general four-dipole tensor or higher-rank sensitivity as new.
  The latter distinguishes valence RIXS from core-final-state RXES.
- [One-photon phase control](https://doi.org/10.1063/1.3491366),
  [stimulated X-ray Raman preparation](https://arxiv.org/abs/2606.22102)
  and [FEL interferometry](https://arxiv.org/abs/2010.00230) are adjacent
  rather than evidence that these matched probes already exist at the Ni edge.
- [Merzoni et al.](https://arxiv.org/abs/2504.16653), Methods, report an
  approximately 90 meV combined energy resolution and about 100 fs overall
  time resolution with optical pumping. The [qRIXS timing benchmark](https://arxiv.org/abs/2611.36999)
  is 0.146(15) ps in its stated test configuration. Neither demonstrates the
  assumed preparation, timing or chirp reversal. The new signal is around
  **-1.063 eV**, not the reported -0.75 eV feature.

The candidate contribution is narrower: two stationary-free contrasts from
three matched spectral phases, a split gain window, and a cubic polarization
cycle giving a well-conditioned inversion of one XAS-dark tensor component at
one delay. No direct match was found in the targeted searches; that is not a
priority claim. A publication needs a derivation of identifiability in the
presence of nearby transitions and independent tests beyond the same ion.

**Next decision:** first test whether a physically realizable light source,
preparation yield, sample symmetry and count budget permit the inversion.
Use a second system or a nontrivial symmetry-lowering model, noisy held-out
states, competing Raman pathways, and time-dependent relaxation during the
probe. If time-dependent populations alone mimic both quadratures within
those uncertainties, or if no feasible combination of mutual coherence,
timing and counts survives, stop the experimental-readout claim. Do not
resume transient fitting of the failed NiO dimers on that basis.

**Validation update, 2026-12-28.** The blind model-mismatch benchmark rejected
unconditional absolute-phase recovery: a shared 3 fs clock shift passed 98.88%
of the held-out fits while producing a 14.29-degree bias. A subsequent fair-cost
calculation used 372,074 total detected gain photons, charged 0.01 time units per
setting, 0.10 for a common calibration and 0.10 for chirp setup, and allowed
rapidly interleaved TL scans through six delays. The strict chirp-versus-TL risk
separation survives two and three TL delays, but not four delays at six energy
bins; 12--48 bins restore only a narrow four-delay separation. A log-correlated
visibility-drift simulation gives p90 relative-phase errors of 3.74 degrees for
one chirped setting and 5.71 degrees for six interleaved TL settings in the
slow-differential case. These are a bounded-estimator result and a finite
simulation, not a universal instrument advantage. The remaining publishable
claim is conditional: phase shaping can protect identifiability when visibility
changes between delays and the competing TL schedule is restricted, while a
stable visibility and enough TL delays can remove the advantage. See
[VALIDATION.md](VALIDATION.md) §§4--5 and [fig26/27](figures/fig26_fair_cost.png).

**Corrections to the earlier resource note.** The 38-mode neutral space has
73,815 states, but about 18.5k is a $C_4$ block *before* an additional
commuting site parity, not after. An estimated 9.3k block would need about
6.5 GiB for five dense complex matrices alone. This is not a measured peak
or proof of feasibility; RAM alone did not exclude that dimer. The historical
small symmetric dimer also failed the static check. The previously quoted
50% and 37% were inverted ratios: $I(0.75)/\max_{[0.9,1.2]} I$ in the saved
zero-temperature curves was about 2.01 and 2.66, not 0.50 and 0.37. This is
only an audit of a discarded exploratory model, not part of the new evidence.
The independent static constraints on the asymmetric dimer remain in
[NOTES.md](NOTES.md).
