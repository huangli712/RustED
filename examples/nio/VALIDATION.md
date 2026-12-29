# Can a phase inferred from Cu M-edge gain survive an unseen delay?

## Test contract (set before computing the challenge)

Use the Cu-inspired [readout](READOUT.md) and RustED dipoles, not a fit to CuGeO3.
The six-bin, two-rate estimator sees **only** counts at 120 fs. Two independent
spectra, a quarter and half of the nominal 54.715 meV beat period later, are
held out. Use the same two chirps (+1.5 and -1.5), two mirrored pumps and two
arms at all delays. Do not renormalize exposure to compensate for later decay.
The nominal exposure corresponds to 100,000 expected counts across settings
at the first delay. Keep the 25 fs FWHM timing distribution, 90 meV combined
resolution, 50 and 140 fs lower and upper lifetimes, initial lower population
0.44 and initial retention 0.8 as the reference. Use random phases and
nonnegative Poisson draws. This is a synthetic, algorithmically blinded test,
not experimental data or an independent investigator blind.

1. Predict the *shape and signed contrast* in all six bins of both held-out
   spectra without fitting any new kinetic parameters. Use a weighted sum of
   squared paired residuals across both delays. Fix its cutoff at the 99th
   percentile of 8192 independent reference trials; do not tune it on the
   challenges. This is a pointwise calibration, not a universal p-value.
2. Separately test whether a time-independent pump-by-arm bias plus arbitrary
   separable intensity changes can explain the observations. Use the central
   four bins, both chirps and all three times; quote a simultaneous 99% lower
   bound on the joint gain variation needed under the population null. Report
   results both for zero drift and a **hypothetical** independently certified
   1% allowance. Do not assume that calibration exists on a real instrument.
3. For 2048 new trials per case report the held-out rejection fraction, the
   absolute wrapped phase error at nominal 120 fs (90th percentile), including
   all signal trials, and how often errors above 10 degrees escape rejection.
   Never score a phase on a zero-coherence state. Show coverage as well as
   conditional errors. An undetected systematic bias above this target is a
   failure of unconditional phase readout, even if a signal is detectable.
4. Generate the unseen data in the time domain, independently of the spectral
   fit. Challenge it with incoherent downhill transfer, pure dephasing, line
   drift, spectrometer wings, imperfect spectral mutual coherence, timing bias,
   joint gain error and population-only controls. Include adversarial data
   that are identical at the level of counting statistics. No claim of phase
   identification if an alternative survives without external calibration.

## Outcome (2026-12-28)

**Reject the unconditional absolute-phase claim.** A time-zero shift looks
like a different prepared state even in six bins at three delays. The useful
positive result is narrower: with a calibrated spectral response and a common
clock, one chirped setting can separate **two unknown phases relative to each
other** when visibility can change between delays. This is an experimental
design calculation for a Cu-inspired ion, not data from a solid. If visibility
is stable, two unchirped measurements can already suffice.

From the repository root (sibling Fir, NumPy, SciPy, Matplotlib):

```sh
cargo run --locked --release --example nio_coherence_time
python3 -B -W error examples/nio/validation.py
python3 -B -W error examples/nio/relative.py
python3 -B -W error examples/nio/separation.py
python3 -B -W error examples/nio/fair_cost.py
python3 -B -W error examples/nio/plot_validation.py
python3 -B -W error examples/nio/plot_fair_cost.py
```

The [RustED driver](../nio_coherence_time.rs) supplies the Cu multiplet
energies and complex dipoles. The three analyses import functions, **not**
previous fitted tables. [validation.py](validation.py) implements the locked
challenge above. [relative.py](relative.py) and [separation.py](separation.py)
are **exploratory follow-ups chosen after seeing the failure**, not further
holdouts. All counts are expected *detected gain photons*, not incident flux.
There are no dark counts or extra fluorescence unless explicitly stated. The
[14 tables](data/coherence/validation/) are small; the Monte Carlo samples are
regenerated from seeds. On RustED `d08bb3ae` and Fir `51ffb94` the 87 exported
files matched the previous run byte-for-byte. The three Python calculations
took about 15, 19 and 3 seconds respectively with one BLAS thread, at most
about 0.5 GiB RSS. See [checks](data/coherence/validation/checks.tsv) and
[design checks](data/coherence/validation/design_checks.tsv). A fresh-directory
repeat using the verified exports reproduced all 14 tables and both figures
byte-for-byte. These tests check the implementation, not whether a sample
realizes the assumed dynamics.

## 1. An independent forward model

Use the two bright Kramers doublets and their return to the ground doublet
in [READOUT](READOUT.md), with times in fs, energies in eV and
$\hbar=0.6582119569$ eV fs. Include all six core states, incoherently sum both
transverse polarizations in each arm and sum photons in six 50 meV bins.
The motion during the pulse is **not** a frozen density matrix. Populations
obey $\dot p_1=-r_1p_1+k p_2$, $\dot p_2=-(r_2+k)p_2$. Loss is to a dark sink.
The downhill jump leaves a record. Pure dephasing has one projector jump of
rate $d$ per doublet. Put $a=(r_1+d,r_2+k+d)$ and

$$\phi_{1,2}(t)=\pm[\Delta t+\dot\Delta(t-120)^2/2]/(2\hbar).$$

The two-time absorption factors, excluding the initial cross amplitude, are

$$C_{jj}(t,t')=p_j(\min(t,t'))e^{-a_j|t-t'|/2}
 e^{i[\phi_j(t)-\phi_j(t')]},\quad
 C_{12}(t,t')=e^{-(a_1 t+a_2 t')/2+i[\phi_1(t)-\phi_2(t')]}.$$

Jumps before **both** absorption events feed a population, not a coherent
amplitude. The jump environment acts on neither the core nor the ground.
The [time integral](validation.py) contracts these factors with the incident
field correlation averaged over arrival times and the emitted-frequency
resolvent products from RustED. The time interval is 0–380 fs at 0.5 fs spacing.
A last-jump integral using a matrix exponential checks the populations. For
the reference, a separate causal frequency-domain calculation with arrival
quadrature agrees to $2.8\times10^{-9}$ relative to the largest coefficient.
Only the bright-pair gain branch is modeled; effects of other electronic or
vibrational returns overlapping this branch are not bounded by this test.

The signed initial cross coordinate has length $0.8\sqrt{0.44(0.56)/2}$
and uniformly random phase, except for weak or incoherent controls. Each
positive count rate includes the original 1% pump exposure difference and
0.7/1.3 relative arm efficiencies. Joint gain multiplies opposite pump–arm
pairs by $1\pm g$. Extra spread is a Gaussian distribution of linear spectral
phase (group delay), **not general partial coherence**. Detector wings replace
a fraction of the 25 meV response sigma by 80 meV. The sweep changes the
gap symmetrically about a fixed midpoint. All injections are in
[settings.tsv](data/coherence/validation/settings.tsv).

## 2. What predicting two delays does and does not test

![Prediction tests and population controls](figures/fig24_validation.png)

Use the old two-rate energy-domain model. Fit normalized means, then signed
quadratures, at 120 fs only. At $\delta t$ advance populations by the fitted
survivals and the cross coefficient by
$\exp[(-\bar r+i\Delta/\hbar)\delta t]$, then renormalize. At 138.896 and
157.793 fs compare both paired mean and signed spectra, normalized within
chirp, with the predictions. Weight squared differences by total raw counts
in that chirp and delay divided by the predicted mean bin fraction. This is
not a Poisson likelihood and does **not** check absolute yield. The independent
99th-percentile threshold is 107.8423. The reference totals are about 100,000,
86,037 and 74,258. Comparing different challenges at fixed first-delay signal
can require different exposures.

[All 18 cases](data/coherence/validation/challenge.tsv); entries below are
fractions of **all** trials, not conditioned on acceptance. `missed_bad` means
accepted **and** phase error above 10°. Phase is defined at nominal 120 fs.

| Injected change | Rejected | Phase error p90 | Missed bad |
|---|---:|---:|---:|
| Matched | 1.46% | 4.53° | 0% |
| 150 fs upper-to-lower transfer | 86.28% | 9.41° | 0.59% |
| 100 fs pure dephasing | 100% | 31.32° | 0% |
| Gap sweep 15 meV per 100 fs | 100% | 5.65° | 0% |
| 5% detector wings | 100% | 6.60° | 0% |
| +3 fs time zero | 1.12% | 17.92° | 92.63% |
| Extra 16 fs rms spread | 0.73% | 23.51° | 87.84% |
| One tenth of nominal cross amplitude | 0.63% | 39.40° | 65.97% |

Rejection is useful for some wrong line shapes or dynamics, not a measure
of phase accuracy. The original 99% cutoff is not recalibrated per row.

### A clock ambiguity even without an estimator

For a pure exponential coefficient with exponent $z$, an unknown clock
offset $h$ and extra Gaussian rms spread $s$ multiply the long-delay signal
by $\exp(zh+z^2s^2/2)$. Use $z=-r_j$ for populations and $z=-\bar r+i\omega$
for the coherence, $\omega=\Delta/\hbar$. The phase change is
$\omega(h-\bar r s^2)$; the relative timing-coherence factor at the gap is
$e^{-\omega^2s^2/2}$. The effective state stays positive. In the causal
simulation the turn-on prevents exact aliasing, so [alias.tsv](data/coherence/validation/alias.tsv)
quantifies the residual instead of assuming equality.

A stronger [two-world test](data/coherence/validation/clock_pair.tsv) uses
$h=\pm3$ fs. Counterrotate and rescale the initial coefficients by $e^{-zh}$,
allowing unknown preparation yield (normalize to 100,000 expected first-delay
counts before the signed contribution). The two initial lower fractions are
0.43052 and 0.44952. Their phases at the nominal probe center differ by
**28.577°**. On all three delays, for any common phase, bound each difference
of Poisson means by its constant plus harmonic modulus, and each denominator
from below by constant minus modulus. Then

$$D_{\rm KL}(P_1\Vert P_2)\le\sum_i(\mu_i-\nu_i)^2/\nu_i,
\qquad {\rm TV}\le\sqrt{D_{\rm KL}/2}.$$

The 0.5 fs calculation gives $D_{\rm KL}\le1.96\times10^{-5}$ and total
variation at most 0.00313. Choosing the nearer phase converts any estimate
within 10° to a correct binary decision. With equal priors, the minimum
binary error is $(1-{\rm TV})/2$: hence **any** estimator has at least
49.84% risk of error above 10° in at least one of these worlds. This is a
finite-count bound, not a claim of exact equality at infinite exposure.
An independently constrained yield, preparation or onset measurement can
remove the ambiguity. The gap corresponds to 4.763° per fs; 2.10 fs consumes
the entire 10° budget before photon noise.

### Reject a specific population null, not every incoherent model

For each central bin and chirp let $L_t=\log(\mu_{+1}\mu_{-2}/(\mu_{+2}\mu_{-1}))$.
Allow arbitrary time-dependent row and column gains, any **static** joint
response per bin, and unknown joint multipliers in $[1-g,1+g]$. Under a
population null with identical mirrored spectra,
$\max L_t-\min L_t\le8\operatorname{atanh}g$. This bound is attainable.
Use equal-tailed Garwood intervals with a Bonferroni adjustment for 96 cell
means. The largest positive lower-minus-upper over times in a given bin,
maximized over bins and chirps, gives a simultaneous 99% lower bound after
applying $\tanh(\cdot/8)$. Zero cells are not filled with pseudocounts.

With a fixed 1% joint bias and populations only, a single-time independence
test calls 28.47% positive. The drift bound exceeds 1% in **0 of 2,048**
trials for each of four population controls. It also certifies none of the
weak-coherence trials. In the matched row it exceeds 1% in all trials;
98.54% also pass the held-out fit. The +3 fs case still passes both in
98.88% of trials. This is a test of **time-varying nonseparability**, not
absolute phase or a unique microscopic origin. If arbitrary joint drift is
allowed, a [population-only mimic](data/coherence/validation/mimic.tsv)
multiplies each cell by its exact target/population ratio. With retention
0.024 this requires at most 0.794% variation and reproduces the full Poisson
law. The assumed 1% limit is not a measured calibration.

## 3. Relative phase without a detector calibration: a useful negative control

Consider two interleaved preparations A and B with relative phase $\delta$.
Neither phase is given to the estimator. Take two delays separated by a
quarter period. At a given chirp, let $u,v$ be the two signed half-window
vectors for A and $w,x$ those for B. Suppose all four are images under the
same nonsingular real matrix of unit vectors at angles
$\theta,\theta+\pi/2,\theta+\delta,\theta+\delta+\pi/2$, each with its own
positive scale. This permits unknown loss of contrast. A common unknown
rotation of the two phases drops out. Write $[u,v]=\det(u,v)$. Then

$$[u,x][w,v]=K\cos^2\delta,\qquad [u,w][v,x]=K\sin^2\delta,$$

where $K$ is the product of all four scales times the squared determinant.
Use the sign of each bracket sum relative to $[u,v]+[w,x]$. Add the resulting
complex estimates over the two chirps before taking the argument. The code
clips negative noisy products to zero, never discarding a bad trial. Tested
on 4,096 random maps and scales. If the time step actually advances the phase
by $\alpha$, the inferred sine instead follows $\sin\delta/\sin\alpha$ with
clipping in the tested quadrant convention. A 45 rather than 54.715 meV
splitting gives a noiseless worst sampled error of 15.98°.

[Interleaved comparison](data/coherence/validation/relative.tsv), 4,096
simulated phase pairs per row. A starts at retention 0.8, B at 0.6. Unless
noted the chirps are ±1.5. The fitted column uses the previous ±1.5 filters
even on the two chirp-mismatch rows. The ordinary transform-limited (TL)
comparison adds all bins at each time and uses the two sums as quadratures.
It draws independent counts at matched total mean; **it is not the best
possible unchirped estimator**.

| Change, about 372,000 photons in total | Area p90 | Fitted p90 | TL sum p90 |
|---|---:|---:|---:|
| Reference | 6.76° | 5.35° | 6.10° |
| Both clocks +3 fs | 6.72° | 5.63° | 6.01° |
| Only B +3 fs | 19.38° | 18.68° | 19.10° |
| Independent 0.4–1 factors at each preparation and delay | 10.70° | 7.81° | 18.34° |
| Same 1% joint bias | 16.22° | 8.51° | 11.54° |

With no extra changes the area method loses to the simpler TL sum. The
visibility stress case motivates a comparison **against all estimators of
the raw counts**, not just against this particular sum.

## 4. A conditional separation for the full six-bin counting experiment

![Phase information, risk bounds and gain sensitivity](figures/fig25_separation.png)

This is a separate, idealized design comparison. Fix the nominal dynamics,
energy response and timing model of §1; **both methods get the same known
calibration**. Use balanced exposures for the two signs. Two preparations
now have the same nominal retention 0.8, each multiplied by a nuisance
visibility $r_{jt}\in[f,1]$ for preparation $j$ and delay $t$. The setting
can be a mixture of phase-locked and phase-randomized shots with the same
populations. A different fraction is allowed at each acquisition, but it is
common to all six bins and all pump/arm cells of that acquisition. It is
not an arbitrary spectral background, a varying phase, or a measurement of
actual shot stability. The two phases share a clock; both are unknown.

The score is **worst-case probability of absolute wrapped relative-phase
error greater than 10°**. Always return an estimate. The expected count
budget $N$ includes both preparations, both mirror pumps, both arms and every
bin. Comparisons are at equal detected counts, not necessarily equal fluence.
For the illustrative $f=0.65$, $N=372074$ (the earlier two-delay total):

| Design | Risk bound | Direction of bound |
|---|---:|---|
| Unchirped, at most two delays per preparation | 20.898% | lower, any estimator |
| Unchirped, at most three delays per preparation | 10.069% | lower, any estimator |
| One delay, 120 fs, $b=-1$ | 7.357% | upper, explicit estimator |
| **Different assumption:** TL at 120 and 138.896 fs, stable visibility | 0.0692% | upper, explicit estimator |

These **are not observed error rates**. The first three rows show a strict
separation for this nuisance class, not a universal advantage of chirp. See
[risk.tsv](data/coherence/validation/risk.tsv) for count and visibility scans.
At $f=0.4$ and this count budget the bounds do not separate. At 1.5 million
counts and the same $f=0.4$ they do. Choices of $b$, $f$ and examples are
exploratory. The bounds range over phases, not over all physical Hamiltonians.

### Measurement model

Within a bin $k$ combine the two identical positive-sign pump/arm cells,
and likewise the two negative cells. The conditional split is a fair coin
and carries no phase information. At a setting with expected count $n$,
independent Poisson means are

$$\mu_{k\pm}=\frac{n w_k}{2}(1\pm a_k^T z),\qquad
 z=r(\cos\phi,\sin\phi)^T,\qquad \sum_k w_k=1.$$

Here $w$ is the normalized unsigned spectrum; $a$ contains the real and
negative imaginary cross coefficients divided by the unsigned intensity.
Free evolution and decay from preparation to this delay are included in
$a$. The same phase convention is used at all times. Balanced raw Poisson
counts are a design assumption: dividing a noisy cell by its efficiency
does not restore this law. Every alternative below is nonnegative.

### Lower bound, including an extra delay

For each preparation an unchirped design fixes at most $m=2$ or $3$ delays
**before** seeing counts. Any time in $[120,120+\pi/\omega]$ fs is allowed
(120 to approximately 157.793 fs, one half period).
Delays and budget allocations may differ between preparations. This statement
is for these six bins, probe bandwidth, mirror settings, and delay range; it
does not cover adaptive schedules, more times, different polarizations or
unbinned energies.

Construct phases $\phi_0\pm\eta$ with $\eta=6°$ for A, and reverse the
perturbations for B. The two hypotheses then have relative phases 24° apart,
even if the centers differ. For each time choose an axis as specified below.
Among $m$ axes modulo $\pi$ there is a gap of at least $\pi/m$. Its midpoint
is at least $h=\pi/(2m)$ from every axis. Use this midpoint as $\phi_0$.
At each time set the larger perpendicular projection's visibility to $f$;
scale up the smaller projection to equal it. This is possible because the
projections have the same sign and the maximum required visibility is

$$R=f\sin(h+\eta)/\sin(h-\eta)\le1.$$

The difference in $z$ is along the chosen axis and has norm at most
$L=f\sin(2\eta)/\sin(h-\eta)$. For the probabilities $p=\mu/n$, the squared
speed of $\sqrt p$ along a straight segment with tangent $d$ equals
$\sum_k w_k(a_k^Td)^2/[4(1-(a_k^Tz)^2)]$. Take the weak eigenvector of

$$G_R(t)=\sum_k\frac{w_k a_k a_k^T}{1-R^2\|a_k\|^2}$$

as each axis. Integration gives a squared root-distance per photon at most
$D_*=L^2\sup_t\lambda_{\min}(G_R(t))/4$. Any preallocated photon budget thus
has $D=\sum_i(\sqrt{\mu_i}-\sqrt{\nu_i})^2\le ND_*$. The affinity of the
product Poisson laws is exactly $e^{-D/2}$. Total variation is bounded by
$\sqrt{1-e^{-D}}$. Since the two 10° success regions are disjoint, testing
the nearer phase gives the following minimax lower bound:

$$\sup_{\phi,r}\Pr(\mathrm{error}>10^\circ)\ge (1-\sqrt{1-e^{-ND_*}})/2.$$

**Continuous-delay check.** The code both enumerates 78 pairs and 286 triples
on a 13-point grid and bounds the response *between* the grid points. For
the latter, first extend the TL Gaussian to negative times. After dividing
out $e^{-\bar r(t-120)}$ and a common phase rotation the unnormalized unsigned
bins become $c_1 e^{-d}+c_2 e^d$, $d=(r_1-r_2)(t-120)/2$ (here $r_i$ are
loss rates). The complex cross vector $y$ becomes constant. For the omitted
field at rate $r_i$, tilted by a two-time mean decay $q$ in the timing
average, its integrated absolute tail relative to the zero-detuning envelope
is bounded at the earliest delay by

$$\Phi\!\left(\frac{-120+r_i s_t^2/2+q\sigma_T^2}{\sqrt{s_t^2+\sigma_T^2}}\right),
\qquad s_t^2=\hbar^2/(2\sigma^2).$$

Sum both field tails, multiplying by absolute path weights before integrating
in energy. Subtract the population errors and use the smaller endpoint of
each exponential on each of 256 intervals to obtain a bin floor $c^-$. For
the cross error $\epsilon_y$, test the Rayleigh quotient on the co-rotated
first weak vector $e$. Bound its numerator by $(|e^T y|+\epsilon_y)^2$ (real
two-vector notation) and its denominator by
$\sum_k c^-_k$ times $c^-_k[1-R^2((|y_k|+\epsilon_{yk})/c^-_k)^2]$ per bin
from below. This controls the weak eigenvalue without assuming monotonicity.
The numerical inputs use the stipulated 2 meV emitted-energy quadrature;
these are model bounds, not interval-arithmetic validation of RustED itself.

The [fixed-pair control](data/coherence/validation/third_time.tsv) explains
why a single hand-picked example would be misleading. Adding the midpoint
to the original two times reduces the upper bound on that *binary* error to
$1.49\times10^{-5}$. At the same three times a **different** pair gives an
error lower bound of 24.75%. The worst case is chosen after the design, not
after the observed counts.

### Achievable upper bound and an important control

Use only $b=-1$ at 120 fs, with equal expected counts $n=N/2$ for A and B.
Let $G=\sum_k w_k a_k a_k^T$ and $l_k=G^{-1}a_k$. Apply the exported
[real and imaginary weights](data/coherence/validation/filter.tsv) to the raw
signed counts and take the difference of the two arguments. The [template](data/coherence/validation/template.tsv)
uses only the calibrated response, never either true phase. For
$Z=\sum_k l_k(N_{k+}-N_{k-})$, the mean is $nz$ and covariance $nG^{-1}$.
Every one-sided angular deviation beyond $x$ up to 10° requires crossing a
line a distance at least $nf\sin x$ from the mean. A zero vector can be
counted as a failure. The Bernstein bound for a sum of independent weighted
Poisson residuals in the normal direction is

$$U(x)=\exp\left[-\frac{n(f\sin x)^2}{2/\lambda_{\min}(G)+2(\max_k\|l_k\|)f\sin x/3}\right].$$

It follows by bounding the log moment generating function of each centered
Poisson term with jump size at most $M$ by its variance times
$t^2/[2(1-tM/3)]$ for $0<t<3/M$. The two exposures are independent. Given
an absolute error $y$ for A, B must cross one of the two remaining boundaries
for the relative error to exceed $T=10°$. For $y\le T$ the conditional
probability is at most $g(y)=\min(1,U(T)+U(T-y))$, using the looser $U(T)$
for the farther boundary. Cap $y$ at $T$ for larger errors. On a uniform
grid $x_0=0,\ldots,x_{400}=T$, the upper staircase is

$$g(0)+\sum_{i=0}^{399}[g(x_{i+1})-g(x_i)]\min(1,2U(x_i)).$$

This step uses a tail inequality, not an assumed normal distribution of phase.
A different chirp sign is not generally equivalent during loss. The weak
per-count eigenvalue is 0.007786 for $b=-1$, against 0.0000906 for TL at
the same delay: the emitted-energy bins carry a second phase direction.
Halving the time step changed the reported risk entries by less than
$2\times10^{-10}$; the independent causal transform checks the chosen
chirped kernel to $2\times10^{-10}$ of its largest coefficient. A separate
spot check at 0.5 meV energy steps with 44-node arrival quadrature gave a
filter identity error of $1.86\times10^{-11}$ or less. For 29 unchirped
delays the sampled per-photon maxima were $1.11140\times10^{-6}$ and
$2.72831\times10^{-6}$, inside the two continuous envelopes.

**If visibility is constant within each preparation**, two TL exposures give
one linear system in the same $z$. Stack the calibrated templates at 120 and
138.896 fs, with equal expected counts, and apply the same upper bound. The
very small TL upper bound in the table means the nuisance assumption matters;
it does not prove TL is optimal. This is not a comparison against every
unchirped experiment. Good reasons to stabilize an experiment may outweigh
any reason to add spectral phase control.

### How the positive result can fail

[Stress test](data/coherence/validation/calibration.tsv) of the frozen $b=-1$
filter, 16,384 random phase pairs, both visibilities 0.65. The guarantee above
is for the matched response only. These p90 errors are sample statistics.

| Change | Both preparations | B only |
|---|---:|---:|
| Matched | 4.49° | — |
| +3 fs time offset | 4.64° | 17.79° |
| Extra 16 fs rms spread | 10.97° | 23.04° |
| 150 fs downhill transfer | 5.34° | 8.78° |
| 100 fs pure dephasing | 15.66° | 21.95° |
| 5% detector wings | 5.05° | 5.22° |
| 1% joint bias | 11.60° | 8.39° |

A common clock approximately rotates both complex signals alike; this does not
protect against differential timing, changes of phase during the pulse or
arbitrary response distortions. For a flat sign gain $1\pm g$ the mean of
the nominal filter also picks up $ng\sum w_k l_k$. In the bound replace
$f\sin x$ by its positive part after subtracting $|g|\|\sum w_k l_k\|$
and multiply the variance term by $1+|g|\max\|a_k\|$. For example the
nominal-filter upper bound at $|g|=0.0003$ is 9.92%, not a calibrated
instrument tolerance. These counts use fixed exposure, not retrospective
normalization by sign.

Alternatively center the contrast rows $a_k-\sum_j w_j a_j$ before forming
$G$ and $l_k$. This keeps unit signal response and annihilates the one flat
bias direction. [Same 32,768 pairs of photon draws](data/coherence/validation/offset.tsv)
per setting: at zero bias the p90 cost is 4.55° to 6.74°; at 1% the error
falls from 11.62° to 6.71°. The centered worst-case guarantee is much looser
(60.55% at 1% gain). This correction is not a remedy for energy-dependent
gain or unmatched sample dynamics.

## 5. Fair cost, correlated visibility, and more unchirped delays

The earlier 7.357% chirped upper bound versus the 10.069% three-delay unchirped lower bound used the same number of useful detected photons. That comparison did not charge a delay setting, a pulse-shaper calibration, or a common reference. It is therefore not an equal-beamtime comparison. `fair_cost.py` adds those costs without changing the locked holdout.

The normalized wall-clock budget is two time units. The no-overhead reference is 372,074 useful detected gain photons. A setting overhead $h$, a common calibration cost $q$, and a chirp setup cost $c$ leave

$$N=N_0\max(T-n_{\rm setting}h-q-c,0)/T.$$

The reference rows use $h=0.01$, $q=0.10$, and $c=0.10$ for the chirped measurement; transform-limited (TL) scans have $c=0$. The explicit chirped estimator and the adversarial unchirped lower bound are the same bounds as §4, evaluated after this count reduction. The four-delay construction uses a 5-degree perturbation, giving two hypotheses separated by 20 degrees at the 10-degree target. For visibility floor 0.65, this construction cannot be extended to six or more delays; no universal claim about those schedules is inferred from the missing bound.

| Energy bins | Chirped upper | TL 2-delay lower | TL 3-delay lower | TL 4-delay lower |
|---:|---:|---:|---:|---:|
| 6  | 11.37% | 26.23% | 16.48% | 8.26% |
| 12 | 7.09%  | 25.18% | 15.25% | 7.20% |
| 24 | 6.17%  | 24.88% | 14.91% | 6.92% |
| 48 | 5.96%  | 24.80% | 14.83% | 6.84% |

Thus the strict bound separation survives the fair cost for two and three TL delays. With six 50-meV bins it does **not** survive four delays; finer binning restores only a narrow separation. Finer binning does not improve the 90-meV instrument resolution and is not free of calibration and background systematics.

### Temporally correlated visibility drift

The same script simulates four rapid acquisition cycles, with all preparation/delay settings randomly interleaved or grouped. The visibility is a log Ornstein--Uhlenbeck process, clipped to $[0.65,1]$, with mean 0.82. The slow differential case uses correlation time 16 setting blocks, common log-amplitude standard deviation 0.06, and preparation-differential standard deviation 0.08. The estimator knows only the calibrated spectral response and permits one unknown visibility in $[0.65,1]$ per preparation and delay; it does not use the simulated drift trajectory. Every row has 1,024 random phase pairs and the same wall-clock cost model.

| Case | Chirp p90 | TL 2 p90 | TL 3 p90 | TL 4 p90 | TL 6 p90 |
|---|---:|---:|---:|---:|---:|
| Stable visibility | 3.88° | 26.98° | 11.65° | 7.78° | 5.83° |
| Slow differential drift | 3.74° | 26.77° | 10.95° | 7.13° | 5.71° |
| Fast differential drift | 3.87° | 26.46° | 11.35° | 7.98° | 5.84° |
| Differential clock, 3 fs rms | 23.78° | 36.14° | 24.51° | 24.51° | 23.76° |
| External reference, residual 0.5 fs | 5.42° | 29.54° | 11.56° | 8.57° | 7.13° |

These are Monte Carlo p90 values from a bounded weighted least-squares estimator, not minimax bounds. They show that rapid interleaving makes the chosen correlated drift only mildly worse than the stable case, and that six TL delays become competitive with one chirped delay. A differential clock error is not removed by interleaving; the external-reference row assumes that an independent reference really reduces it to 0.5 fs and charges 0.20 additional time units. A common clock reference does not measure preparation-differential timing or visibility.

The new tables are [fair_cost/summary.tsv](data/coherence/validation/fair_cost/summary.tsv), [fair_cost/bounds.tsv](data/coherence/validation/fair_cost/bounds.tsv), and [fair_cost/correlated_drift.tsv](data/coherence/validation/fair_cost/correlated_drift.tsv). The plots are [fig26_fair_cost.png](figures/fig26_fair_cost.png) and [fig27_correlated_drift.png](figures/fig27_correlated_drift.png). `fair_cost.py` runs the response construction, cost-adjusted bounds, correlated-drift simulation, and 42 internal numerical checks.

## 6. Experimental and literature checks

- [Chen et al., PRB 99, 104306](https://doi.org/10.1103/PhysRevB.99.104306)
  treat the finite tr-RIXS process. [Radionov and Popova-Gorelova, J. Phys.
  Chem. Lett. (2026), Eq. 1](https://doi.org/10.1021/acs.jpclett.6c00998)
  already use the Gaussian coherent sum and emitted-energy denominator to
  image nonstationary electron–hole dynamics. Neither finite pulses nor
  coherent spontaneous RIXS are novelty claims. [PRA 99, 013425](https://doi.org/10.1103/PhysRevA.99.013425)
  uses chirped **stimulated** scattering to prepare and read a core wave
  packet. In contrast, the present question concerns limits of estimation
  in a spontaneous, energy-resolved measurement of two prepared valence states.
  The Poisson inequalities and projection geometry are standard tools.
- [CuGeO3 at ALS](https://doi.org/10.1103/PhysRevB.99.115120) established
  static Cu M-edge spectra around 74–78 eV. [Femtosecond CuGeO3 RIXS](https://doi.org/10.1038/s41535-021-00350-5)
  is at the **oxygen K edge**; it does not demonstrate this protocol.
  [FLASH FL15](https://photon-science.desy.de/facilities/flash/beamlines/beamlines_fl14__fl15_flash1/cluster-03_eng.html)
  covers 36–210 eV, but lists 170–300 fs total time resolution. The
  [instrument paper](https://doi.org/10.1063/4.0000029) reports a 4 kHz
  example and Co M-edge pump–probe measurements. Total resolution must not
  be entered as extra jitter on top of the explicit probe envelope.
- [FERMI M-edge RIXS](https://doi.org/10.1038/srep38796) demonstrated
  about 120 meV on KCoF3. [FEL spectral phase shaping](https://doi.org/10.1038/s41586-024-08209-y)
  was demonstrated at 21 eV on helium, and [single-shot XUV field measurements](https://www.osti.gov/pages/biblio/2563746)
  have been reported. These are different operating points. The selected
  $b=-1$ requires approximately $-259$ fs² group-delay dispersion with the
  stated spectral phase convention, 68.08 meV incident intensity FWHM,
  58.87 meV detector FWHM and a 37.91 fs probe before additional jitter.
- In 12 live hours, 260,295 and 372,074 recorded gain events require 6.03
  and 8.61 useful events/s. At an illustrative 4 kHz the latter is 0.00215
  per shot, at 50 Hz it is 0.172. They are not all emitted photons or all
  spectrometer counts. Acquisition overhead, fluence limits and background
  rejection make these optimistic requirements. The small [M1 yield](READOUT.md)
  is a serious obstacle. No checked source establishes all these parameters,
  two controlled preparations and sufficient anti-Stokes counts together.

**Decision.** Keep the timing obstruction and the conditional comparison as a methods result, but withdraw any unconditional claim that a chirped probe is better. The equal-cost check shows a real conditional separation for two and three TL delays, while four or more interleaved TL delays become competitive; the correlated-drift simulation does not create a universal chirp advantage. Do not claim absolute phase recovery, a material prediction or experimental readiness. A paper-level test still needs a physical way to implement the two preparations, measure visibility and differential timing independently, and compare against an equally costly multi-delay TL schedule. If visibility is demonstrably stable, or if a calibrated optical/XAS reference makes the TL schedule adequate, the present argument does not justify a phase-shaped instrument. The earlier NiO static P/M gate remains.
