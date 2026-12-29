# Distinguishing a multiplet coherence from loss during a chirped probe

**Decision (2026-12-28).** Keep the conditional spectroscopy problem. Do not
interpret a nonzero chirp difference alone as a coherence witness, or the
Cu calculation below as a measurement proposal already validated for a solid.
The strongest result is a way to test the interpretation: change the preparation
symmetry, swap the two detection directions, and use the energy distribution
of the same counts to check the lifetime model before trusting a phase.

![Population, chirp, leakage, exposure and noise tests](figures/fig22_readout.png)

## Reproduce

From the RustED root with the sibling Fir checkout:

```sh
cargo run --locked --release --example nio_coherence_time
python3 -B -W error examples/nio/readout.py
python3 -B -W error examples/nio/plot_readout.py
```

[Driver](../nio_coherence_time.rs) → `target/nio-coherence/` →
[analysis](readout.py) → [tables](data/coherence/readout/) → [plots](plot_readout.py).
The analysis imports [coherence.py](coherence.py), not its output tables.
The [previous calculation](RESEARCH_DIRECTION.md) defines the carrier, loss,
phase, and dipole conventions. Unless specified, widths are in eV; lifetimes
and delays are in fs. `rate=0` means infinite lifetime. `photons=0` denotes
noiseless means in the lifetime tables, not an empty measurement.

Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, Matplotlib 3.10.0; one BLAS thread.
The new calculation took about 15 s and 163 MiB peak RSS after the Rust export.
The working tree during refactoring (HEAD `20bf2e3f` at the last export) and
an isolated source snapshot of RustED `bfadd337` with Fir `51ffb94`, each with
the same new driver and scripts, agreed byte-for-byte on 87 raw files, 15 new
TSVs and the 15 earlier TSVs. The [new checks](data/coherence/readout/checks.tsv)
cover 516 numerical comparisons in 49 groups. Reproducibility is not evidence
of model accuracy. These are simulated spectra and simulated photon counts.

## 1. A counterexample to a stronger interpretation of the Ni null

For truly stationary blocks, matched probe spectral intensities give identical
probabilities regardless of spectral phase. The Ni combinations $Q,H$ therefore
reject every $P_E\rho P_E$. **An energy-diagonal state losing population during
the probe is not stationary.**

One explicit alternative is a bright branch created at time zero that jumps
to a dark sink. Only a ket that survives up to absorption contributes here.
For delay $T$ and population loss rate $r=1/\tau$, replace the incident
Gaussian amplitude at $x=\ell-E_f+E_i$ by

$$F_b^{(r)}(x,T)=\frac{e^{-rT/2}}{2} F_b(z)\,\mathrm{erfc}\left(
-\frac{sT}{\hbar\sqrt{a}}+\frac{i z\sqrt{a}}{2s}\right),\qquad
z=x-i\hbar r/2,\quad a=1-i b.$$

Here $F_b(z)\propto\exp[-a z^2/(4s^2)]$. This is the transform of the field
multiplied by the survival amplitude on the causal interval starting at
preparation. Direct quadrature agrees within 3e-14. We do not multiply a
stationary intensity by the population at the central delay. The sink has
no scattering into this window, no return process and no effect on the
intermediate propagator. This is a counterexample, not a general bath model.
The fast calculation keeps the ground-return gain paths, verified against all
final states in the free, narrow-band limit. The causal calculation is for
that branch only.

[No inter-energy coherence](data/coherence/readout/loss.tsv), Ni, 120 fs:
applying the stationary inverse to two decaying preparations gives the
following **spurious magnitude as a fraction of the original target
coordinate**, at equal observed gain counts. This is not a false-positive
probability.

| Lifetime | Dephased Raman mixture | Opposite populations within the 1.009 eV doublet |
|---:|---:|---:|
| 20 fs | 1.451% | 63.61% |
| 40 fs | 0.394% | 17.29% |
| 80 fs | 0.137% | 6.00% |

The doublet test uses two positive density matrices, not a bare signed
operator. At 20 fs only 0.291% of the original Raman reference counts remain
for the first case, and 0.233% for the second. Per preparation the apparent
fractions are only 0.00423% and 0.148%. The earlier stationary theorem still
holds; neither of these time-dependent samples satisfies its hypothesis.

## 2. A different null: an isolated pair of Kramers doublets

The Cu model has one hole in ten 3d spin orbitals and one hole in six 3p spin
orbitals in the intermediate state. Closed shells contribute constants.
[Malvestuto et al., PRB 99, 115120 (2019)](https://doi.org/10.1103/PhysRevB.99.115120),
Table I and the M-edge discussion, give orbital-only hole energies
$(1.832,1.77,1.77,0,1.58)$ for $(3z^2-r^2,zx,zy,x^2-y^2,xy)$, 3d spin-orbit
coupling 0.102, a 2.41 core splitting and 1.6 core FWHM. We use core HWHM 0.8.
The common carrier reference is the numerical M3 maximum defined by `Ion.edge`
using its fixed 0.24 alignment width, not a fit to an absolute photon energy.

[Calculated doublets](data/coherence/readout/copper_levels.tsv) are at 0,
1.561205, 1.710643, 1.765358 and 1.960733 eV. A separate complex-harmonic
one-hole matrix gives the same energies. The selected pair has a 54.7154 meV
gap and a 75.585 fs period. The paper lists 1.711 and 1.756 eV with SOC
(45 meV apart), and discusses a splitting of order 50 meV. **Our model does
not exactly reproduce that table.** CuGeO3 is orthorhombic. This is a local
Cu-inspired model, not a structural, magnetic or optical fit to CuGeO3.

A weak transform-limited optical pulse is centered on the pair midpoint
$c=1.738001$ eV. Its magnetic field couples to $L+2S$ on the Cu 3d shell.
The two in-plane directions differ by 90 degrees, starting at angle $\phi$.
Use the whole equally populated ground doublet. With a common normalization,
let $M$ and $S$ be the half-sum and half-difference of the prepared states.
The M-edge probe has incoming polarization $z$, carrier $w_0-c$, and loss
window $[-c-0.15,-c+0.15]$. A detection arm sums the two transverse outgoing
polarizations $u=(\cos\phi,\sin\phi,0)$ and $z$ incoherently; the other
replaces $u$ by $z\times u$. The arms thus view different directions, not
two polarizations at one direction. No elastic background, detector tails,
scattering-volume mismatch or competing excitation yield is assumed unless
explicitly added.

- In the fourfold case $R S R^\dagger=-S$ for a quarter-turn $R$. The two
  rotation eigenphases in each isolated doublet are $\pm\pi/4$ or
  $\pm3\pi/4$. Products of one eigenvalue and the conjugate of another
  **within** a doublet give $1,\pm i$, never $-1$. Therefore $P_E S P_E=0$.
  Equal evolution of the two pump settings cannot give a population difference
  from those identical stationary blocks. The decaying control remains null
  below 2e-15 relative to the detected reference. A general nonequilibrium
  environment need not respect that equality.
- [Breaking fourfold symmetry](data/coherence/readout/distortion.tsv) by a
  bare $E_{zx}-E_{zy}$ splitting of 25 meV makes the axial stationary false
  coordinate 83.93% of nominal. With $\phi=45^\circ$, the alternative pump
  settings are related by reflection, up to signs. Each projected density
  from a linear M1 pump is time-reversal even and thus scalar in an isolated
  Kramers pair; reflection equates their traces. The stationary difference
  vanishes numerically for all tested splittings through 100 meV. This needs
  both the symmetry of the local model and a nonmagnetic preparation. It is
  not guaranteed by Kramers degeneracy alone.
- Unlike the Ni projection, **Cu is not XAS-dark**. For the 45-degree pump,
  [unchirped absorption](data/coherence/readout/copper_xas.tsv) is null along
  the three axes for the selected harmonic, but the two in-plane diagonals
  have opposite cosine contrasts of 26.95% of the prepared absorption. In the
  ideal M1 estimate below that would be only about 2.21 parts per million of
  the corresponding equilibrium absorption at 1 mJ/cm², before losses. It is
  a possible phase reference, not an independent two-quadrature measurement.

## 3. Chirp design and what is identifiable

Cu uses the **sum** and **upper-minus-lower** gain signals from the signed
preparation, at one chirp when loss is known or negligible. These are not
Ni's three-phase $Q,H$. Calibrate the detector on the ordered lower/upper
block only. If its two complex response rows are multiples $g_r u$ of a
unit tensor, the two real measurements determine $v=\sum u_{ij}S_{ij}$
through rows $2(\mathrm{Re}\,g_r,-\mathrm{Im}\,g_r)$. No injected phase is
used. [Held-out states](data/coherence/readout/blind.tsv) include reduced
coherence and a phase shift in both systems. This does not reconstruct an
entire complex matrix.

For a symmetric wide window, one final energy, slowly varying resolvent,
incident intensity sigma $s$ and Gaussian detector sigma $s_d$, the
interference is proportional to $e^{-x^2/(2s^2)}e^{-ib\Delta x/(2s^2)}$
about the gain center, with positive gap $\Delta$. The detector multiplies
the split integrand by $\mathrm{erf}(x/(\sqrt{2}s_d))$. Integrating gives

$$\frac{g_{\rm split}}{g_{\rm sum}}=-i\,\mathrm{erfi}\left(
\frac{b\Delta}{2\sqrt{2}\sqrt{s^2+s_d^2}}\right),\qquad
b_{\rm balance}=2.069552\,\frac{\sqrt{s^2+s_d^2}}{\Delta}.$$

This balances sensitivities, **not** necessarily statistical information.
For $s=28.909$ meV and $s_d=25$ meV the [prediction](data/coherence/readout/design.tsv)
is $b=1.44561$ for Cu. The full numerical kernel gives condition number 1.00388
there. The comparable Ni raw sum/split test gives 1.09175 at $b=1.65444$;
Ni still needs its background control. [Cu with b=1.5](data/coherence/readout/copper_chirp.tsv)
has 48.33 fs probe FWHM, amplitudes 20.20% and 21.21% of the mean prepared
gain band, relative phase -89.93 degrees and condition number 1.0503. Without
chirp the condition number is 1574. None of these amplitudes is a fraction
of the full sample spectrum.

**An absolute leakage bound.** For an arbitrary trace-one positive Cu state,
apply the full four-rotation alternating cycle, not an assumed two-setting
preparation. Using all final states, compose the inverse with the detector
and subtract the desired real and imaginary observables to obtain Hermitian
error operators $A,B$. The maximum absolute complex error over all states is

$$\max_\theta\lambda_{\max}(A\cos\theta+B\sin\theta).$$

This follows by maximizing the projection of the error vector, then the
expectation over states. The maximum on 1,024 equally spaced angles is a
lower bound attained in projection by an eigenvector. Dividing by
$\cos(\pi/1024)$ bounds the continuous maximum from above. For the computed
free finite-window kernels at $b=1.5$, [the upper bound](data/coherence/readout/leakage.tsv)
is 0.00008322 at nominal bandwidth, 0.02704 at 50 meV, and 0.18722 at 80 meV.
This is an absolute coordinate, not percent error and not a bound on phase
near zero. It covers other electronic coherences in this model, not decay,
unknown Hamiltonians, detector calibration or vibrational final states.

## 4. Tests on nonnegative counts

[Counting trials](data/coherence/readout/counts.tsv) use 12,000 uniformly
random phases per scenario. Each physical setting supplies Poisson counts;
subtraction is performed afterwards. `photons` is the expected reference
count across settings, not incident flux. An additional Gaussian timing
error is specified by its FWHM. The 1% two-coordinate null test uses a
quadratic form with estimated Poisson covariance and a two-degree-of-freedom
chi-squared threshold. Phase errors are absolute wrapped angles over **all**
nonzero-signal trials, not selected detections. With 10,000 reference photons,
25 fs jitter and undiluted full coherence, the one-arm 90th percentiles are
53.00 degrees for Ni and 6.68 degrees for Cu. At 10% prepared contribution and
90% balanced flat background they become 156.77 and 82.74 degrees. This is
an equal-detected-count sensitivity comparison, not equal experimental cost.

**Rejecting an exposure imbalance.** One-arm Cu differences are not immune
to common intensity errors. Use mirror-related settings $p=+,-$ and two
viewing arms $a=1,2$. Ideally a simultaneous swap leaves the spectra unchanged.
For each chirp and energy bin use geometric means

$$A=\sqrt{N_{+1}N_{-2}},\qquad B=\sqrt{N_{+2}N_{-1}}.$$

Divide $A+B$ and $A-B$ by the sum of $A+B$ over energy for that chirp.
A separable factor $g_p h_a$ cancels at the level of noiseless intensities
if the product is energy independent or the spectral response is calibrated.
For detection, test independence of the two-by-two count table separately
in each half and sum the two Pearson statistics. This is not dividing noisy
numbers and assuming the resulting differences are still Poisson.

[Null trials](data/coherence/readout/swap.tsv), one million reference photons,
no interlevel coherence, 1% differential pump exposure:

| Test | Fraction called positive at nominal 1% |
|---|---:|
| Single arm, tetragonal | 98.29% |
| Swapped arms, efficiencies 0.7 and 1.3 | 1.04% |
| Same, plus 1% nonseparable pump-by-arm drift | 96.80% |
| 25 meV distortion, diagonal settings, separable gains | 0.95% |
| Same distortion, axial settings, separable gains | 100% |

A systematic interaction between pump and arm can look exactly like a
signal. The paired estimator is not a cure for joint drift. The statistical
uncertainty of a simulated 1% false-positive rate is about 0.09 percentage
points (one standard error). The two-arm test uses a different statistic and
geometry from the single-arm test; neither assumes measured detector data.

## 5. Recover phase and test a lifetime assumption at one nominal delay

![Cu symmetry, alternative preparation and refitting the same counts](figures/fig23_kinetics.png)

The Cu test uses both signs of $b=1.5$, both mirrored pump orientations and
both arms. This is one nominal delay of 120 fs, **not one exposure**. The
injected retention is 0.8. The benchmark contains independent arrival-time
errors of 25 fs FWHM, one percent exposure imbalance, arm efficiencies of
0.7 and 1.3, and no unmodelled backgrounds. It assumes many weak shots per
setting. We average the intensities over the actual arrival time by Gaussian
quadrature, including survival and phase evolution, **before** drawing counts.
The target phase is the phase at the nominal center, not the phase of the
surviving jitter-averaged ensemble.

For a common rate, each chirp gives a normalized upper fraction of the mean
spectrum. At a trial rate each gives an estimate of the lower population.
Match those estimates in $[0,0.06]$ per fs, then solve a real linear problem
for the phase coordinate from the signed bins. The long-delay calibration
averages a matrix element with $\omega_{ij}=(E_i-E_j)/\hbar$ by the factor

$$\exp\left[\frac{\sigma_T^2}{2}
\left(\frac{r_i+r_j}{2}+i\omega_{ij}\right)^2\right].$$

It is not just the dephasing factor $\exp(-\sigma_T^2\omega_{ij}^2/2)$.
Early shots are brighter. Ignoring this changes the phase even in noiseless
data: 6.47 degrees at an 83 fs lifetime, 14.51 degrees at 37 fs. The forward
calculation retains the finite start time; calibration neglects its effect on
the jitter factor, not the central causal response.

[Common-rate trials](data/coherence/readout/kinetics.tsv), ideal tetragonal
model, 4,096 phases, 10,000 expected detected photons. Entries are 90th
percentiles of absolute phase error in degrees. `phase_only` fits the rate
but ignores its weighting of the shot timings.

| Injected lifetimes (fs) | No loss in fit | Phase-only jitter | Joint fit | Relative counts before exposure adjustment |
|---|---:|---:|---:|---:|
| 83 / 83 | 32.67 | 13.10 | 8.92 | 0.205 |
| 37 / 37 | 69.75 | 22.06 | 10.21 | 0.0475 |
| 50 / 140 | 41.12 | 27.70 | 23.50 | 0.350 |

The first two cases work under the imposed common-rate law, but attaining
the same statistics can cost much more exposure. In the third case the
noiseless common-rate fit already has an 11.41 degree median phase bias.
A small signed-fit residual at realistic counts need not reveal this error.

### Same photons, two different lifetimes

The two normalized half-window means provide only two independent scalars
for two rates and one population fraction. This is a rank obstruction for
**mean-only calibration**, not a proof that no other nonlinear fit can work.
We keep six 50 meV bins across the same 300 meV window. Even with the same
90 meV Gaussian resolution, the Jacobian of the two normalized mean spectra
has rank three at all three injected parameter sets. Finer binning does not
improve the instrument resolution. It preserves shape information.

[Paired experiment](data/coherence/readout/resolved.tsv): 2,048 unknown phases.
Draw the six-bin counts once and aggregate those same events before forming
the two-bin estimates. For six bins, fit the mean spectra by bounded weighted
least squares (rates 0–0.06 per fs, lower population 0.02–0.98 **at the probe**),
then use the signed spectra for the two linear quadratures. The two-bin case
uses the earlier estimator. Comparing the two six-bin fits isolates the
additional freedom in the lifetime law. The rows below are 90th percentiles
of phase error, in degrees, at 100,000 expected photons summed over settings.

| Lower / upper lifetime (fs) | Two bins, shared | Six bins, shared | Six bins, separate |
|---|---:|---:|---:|
| 83 / 83 | 2.86 | 2.36 | 2.33 |
| 50 / 140 | 15.81 | 12.00 | 4.44 |
| 140 / 50 | 4.42 | 3.82 | 2.32 |

At 10,000 counts in the 50/140 case the corresponding errors are 23.84,
18.25 and 14.56 degrees. The lower-level fraction is 0.44 initially and
0.14381 at the probe center. For separate rates the noiseless maximum phase
error over these tests was below 0.0014 degrees. This is a local, conditional
test with known line energies and Gaussian width, fixed time response, and
loss into a dark reservoir, not a global uniqueness proof. Neither unknown
pure dephasing during the pulse nor redistribution between bright levels is
identified by this fit. The phase at the probe is not the original pump phase.

## 6. Preparation and material limits

[Optical scale](data/coherence/readout/optical.tsv): for a vacuum plane wave
and a spin-orbital magnetic moment in Bohr magnetons, first-order absorption
gives a pulse factor $(\mu_B/\hbar)^2(\mu_0 F/c_{\rm light})\sqrt{\pi/2}\,\hbar/s_p$
times the thermally averaged squared transition amplitude weighted by the
unit-peak intensity envelope. At pump sigma 35 meV (22.14 fs intensity FWHM),
1 mJ/cm² gives **3.70e-6 prepared ions per ion**. The calculation ignores
local fields, heating, saturation and competing paths. This very small
fraction is not the fraction of counts in the anti-Stokes window. Conversion
requires cross sections, collection efficiency and backgrounds. Nothing here
establishes that even 10,000 useful photons are obtainable.

A magnetic-only account of the optical band is not warranted. The 1.7 eV
CuGeO3 band has evidence for [phonon assistance](https://doi.org/10.1103/PhysRevB.54.R11030),
[temperature-dependent oscillator strength](https://doi.org/10.1103/PhysRevB.96.075437)
and [coherent vibrational control](https://doi.org/10.1038/s41567-020-01098-8).
The [alternative preparation](data/coherence/readout/phonon.tsv) is a
symmetry-allowed limiting model, not an extraction of material parameters.
A local odd $z$ displacement enables a spin-preserving electric dipole
connecting $x^2-y^2$ to $zx$ and $zy$ with opposite signs. For propagation
along $z$, $E$ is proportional to $(B_y,-B_x,0)$. In each oscillator channel
first sum paths to the *same* phonon record. Trace over creation and
annihilation records with weights $n+1,n$ and pump detunings shifted by
$+\hbar\Omega,-\hbar\Omega$. No later phonon dynamics is included. Use 131
and 478 cm⁻¹ as separate sensitivity scales from the vibrational literature,
not as assigned local eigenvectors or a simultaneous fit to bulk CuGeO3.

For a common record at 131 cm⁻¹ and 300 K the conditional amplitudes are
18.93% and 19.88%, with the same sum-channel phase as M1. Giving the two
Cartesian paths distinguishable environmental records instead multiplies
the interference by their real overlap; orthogonal records give zero. This
is a limiting distinguishability test, not a measured visibility. The
amplitudes are normalized separately by preparation mechanism. Thus neither
the presence nor the absence of this signal uniquely identifies the optical
excitation pathway.

## 7. What remains before a paper claim

**Follow-up:** [Held-out spectra and a conditional relative-phase bound](VALIDATION.md).
The test below has now been run. Agreement at unseen delays does not establish
an absolute phase when the clock or spectral mutual coherence is uncalibrated.

Chirp alone is not new. For example, [PRA 99, 013425 (2019)](https://doi.org/10.1103/PhysRevA.99.013425)
uses chirped stimulated scattering to launch and read a *core* wave packet.
Here a separate pump prepares a *valence* coherence, and the detector counts
spontaneously emitted photons. The candidate contribution is the combination
of a symmetry test for population contamination, a chirp balance rule, an
observable leakage bound, and lifetime calibration at fixed delay. This is
not a priority claim. See also the [earlier comparison](RESEARCH_DIRECTION.md).

The blinded **model-mismatch** benchmark has now been run in
[VALIDATION](VALIDATION.md): bright-to-bright transfer, pure dephasing during
detection, imperfect spectral mutual coherence, line drift, spectrometer tails,
timing bias and population-only controls. A 3 fs clock shift passes the held-out
spectra while biasing the absolute phase, so the absolute-phase claim is
withdrawn. The follow-up fair-cost calculation charges delay settings and chirp
calibration, compares rapid interleaved TL scans through six delays, and adds a
temporally correlated visibility drift. It leaves a conditional result, not a
universal chirp advantage. A materials claim additionally requires local
octahedral axes and domains, a justified pump operator, independently measured
visibility and differential timing, and measured count budgets. No lifetime or
noise level in this note was inferred from a CuGeO3 pump–probe measurement.
