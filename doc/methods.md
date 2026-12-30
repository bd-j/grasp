# Methods: how grasp computes

This page describes how grasp computes what [`overview.md`](overview.md)
says it computes: the plans the `Smoother` is built on, step by step, with the
choices made at each and their reasons, and what each costs in accuracy. The
terms are defined in [`glossary.md`](glossary.md). Below, `h` is the input's
sample spacing and `Δx` the working grid's step, both in the working
coordinate, and σ the dispersion of the smoothed result.

## One FFT for every kernel of constant width

Every smoothing operation is

```text
f_out(λ) = ∫ K(λ, λ′) f(λ′) dλ′.
```

For each family of kernels there is a coordinate `x(λ)` in which K depends
only on `x − x′`, and on a grid uniform in x the smoothing is a convolution:
one multiplication in Fourier space, `F_out(ν) = H(ν) F(ν)`, with H the
kernel's transfer function. A velocity dispersion, rotation, macroturbulence
and an LSF of constant resolving power all have constant width in
`x = c ln λ`, where a redshift is also a shift, by `c ln(1 + z)`. Their
transfer functions multiply, so one FFT applies them all, and output pixels
of one width in `ln λ` join them as one more factor. An LSF whose width
varies with λ is applied afterwards, by banded sums.

`grasp.fft.FFTPlan` is the plan for kernels of constant width. It is built
from concrete numbers: the input's description, the outputs' wavelengths,
the largest half-width of the kernels it must hold (its reach), and the range
of redshifts. Building it fixes every array shape, which JAX needs. Its call
is then pure JAX, and differentiable in the flux, every kernel parameter, and
z. The caller multiplies the kernels' transfer functions on `plan.nu`:

```python
from grasp import kernels
from grasp.fft import FFTPlan

plan = FFTPlan(Samples(wave_rest), wave_obs, "velocity", reach=8 * 300.0 + 100.0,
               z_range=(1.0, 1.2))
H = kernels.gaussian_transfer(plan.nu, 150.0) * kernels.rotation_transfer(plan.nu, 40.0, 0.6)
flux_obs = plan(flux, H, z=1.1)
```

The `Smoother` builds these plans, and multiplies its named kernels' transfer
functions itself.

**Build a plan once, and reuse it.** A plan's grids are fixed when it is
built, so its small errors, mainly the output interpolation (step 4), barely
change with the kernels' parameters, and they cancel in the change a
parameter makes. On a line forest, with the cubic from `h/4`, the change a
velocity dispersion of 0.1–2 km/s makes was right to 5.1e-6 of itself, even
where it was smaller than the absolute error, 2.1e-7 (`tests/test_lines.py`;
[`accuracy.md`](accuracy.md)). Rebuilding the plan for each value moves its
grids, and that cancellation is lost.

## Step 1: reading the input onto the working grid

The input's reading ([`sampling.md`](sampling.md)) is a transfer function Φ
on the values' transform. How grasp applies it depends on whether the values
lie on a **lattice**, uniform in the working coordinate:

- **Band-limited readings, on their lattice.** The lattice itself is the
  working grid, `Δx = h`: the values are the band-limited function's values
  at its nodes, and nothing need be done. For pixel averages read as
  band-limited, the transform is divided by the pixel's `sinc(νh)`.

- **Other readings, on a lattice.** The working grid is `OVERSAMPLE_IN` = 4
  times finer, `Δx = h/4`. The values are placed on it, with zeros between
  them, and its transform is multiplied by `4 Φ(νh)`. This is the reading's
  exact transform below the fine grid's Nyquist frequency, 2 cycles per
  sample, and what lies above it is the reading's content there, which the
  kernels remove: a Gaussian of σ = 0.5 sample leaves 1e-8 of it.

- **Off any lattice,** no grid contains the values, and the band-limited
  readings are refused. The others are piecewise polynomials between the
  values (flat, linear or cubic), and grasp takes their Fourier coefficients
  exactly, by spreading (below), up to the Nyquist frequency of a grid of a
  quarter of the median spacing.

Values near a lattice are taken to lie on it (`snap=True`, the default), or
kept where they are (`snap=False`). Kept off it, a band-limited reading moves
them onto it to first order, `g − δ g′`, with `g′` the band-limited
derivative and δ each value's offset, which costs one more pair of FFTs per
call; the other readings take them where they are, by spreading.

**The cubic reading's margin.** The cardinal cubic spline is not local: a
value's influence falls by `2 − √3` = 0.268 per sample. So a plan reading the
cubic spline reads `CUBIC_MARGIN` = 24 samples beyond its kernels' reach,
where that influence has fallen below 1e-13. On a lattice the spline is then
the cardinal spline of the window; off a lattice, the natural spline of the
values the plan holds, solved in each call by a tridiagonal solve. Both are
the natural spline of the whole input to better than 1e-13 at the outputs.

### Exact coefficients off a lattice: spreading

Off a lattice, an `FFTPlan` takes the Fourier coefficients of the reading
exactly, as a nonuniform FFT of type 1 does (Barnett et al. 2019), with no
dependency beyond NumPy (`grasp.spreading`).

- **The box.** The plan holds the values its outputs need at every redshift
  in its range, in a box fixed in the rest frame. Less the straight line
  through its end values, the reading is zero at both ends of the box, so its
  periodic copy is continuous.

- **Spreading.** The reading is integrated against a Kaiser-Bessel window, 13
  nodes wide, centered on each node of a grid of step `Δx/2`. That grid is
  Fourier transformed, and each coefficient divided by the window's
  transform, which has a closed form. On each piece between two values the
  reading is a polynomial, so each node's integral is a fixed combination of
  the window's moments over the overlap, tabulated once; each piece reaches
  about 25 nodes, with up to four weights each. A call applies them with one
  `segment_sum` and takes one FFT of twice the grid's length.

- **The reading, not its derivatives.** The reading's second derivative is a
  row of spikes at the values, whose transform is cheap, but it must be
  divided by `(2πν)²` to give the reading's, which multiplies the error at low
  frequencies by up to the box's length squared. Integrating the reading
  itself does not.

- **The redshift** is a phase ramp on the box's coefficients, the whole of
  it.

Measured against `grasp.reference`, on values whose spacings scatter by ±30%,
with lines one sample wide under a Gaussian of one sample, and the outputs
evaluated exactly: 2.3e-13 and 5.1e-12 at 2,000 and 200,000 samples
(`tests/test_fft.py`); and 4.4e-12 (linear), 2.5e-10 (cubic) and 3.4e-12
(pixels) on the forest of `tests/test_readings.py`.

### Pixels read as flat: the restored line's staircase

Step 3 removes a straight line before the FFT and adds it back afterwards.
Every point-value reading reproduces a straight line, but the flat reading of
a line's pixel averages is a staircase: the line, plus a sawtooth
`b (c_i − x)` within each pixel i of center `c_i`, for a slope b. So for
pixels read as flat, a plan also adds that sawtooth's Fourier coefficients,
computed once when the plan is built (in closed form on a lattice, by
spreading off one), times the line's slope in each call. On
pixels of one width the sawtooth is periodic and any Gaussian kernel nearly
removes it, but on pixels of uneven width it has content at low frequency:
without it, a continuum rising by 2e-3 per pixel was missed by 3.7e-5; with
it, by 6.8e-14 (`tests/test_readings.py`).

## Step 2: redshift

On a lattice, the observed window starts at a rest-frame position
`a = (x₀ − c ln(1+z) − x_rest,0)/h`, in values. Its integer part selects
the window's values (`jax.lax.dynamic_slice`); the fractional part φ is a
phase ramp, `exp(2πiνφh)`. Both are exact for the band-limited working grid,
and the result is smooth in z: d/dz is continuous across whole steps
(tested). Because z is traced, it cannot be checked against the plan's range
inside the call; a z outside it silently gives wrong values, as the window is
clamped. The `Smoother` checks it, and returns NaN.

## Step 3: the window's ends

The window is periodic in an FFT, so its ends meet. The plan subtracts the
straight line through the window's end values, pads the residual with zeros
to a length with no prime factor above 7, and adds the line back after
smoothing. Neither wraparound nor the seam then reaches the outputs, which
lie at least the reach inside the window; a plan refuses an input that does
not cover that, at every z in its range. The exception is a kernel whose
wings fall as `t⁻²`, such as the diffraction kernels and the Lorentzian:
some of their light lies beyond any reach, and there the line through the
window's ends stands in for the input beyond the window, and the ends wrap
onto each other ([`kernels.md`](kernels.md), The reach of kernels with t⁻²
wings).

A kernel of unit area and mean `μ = ∫ t K(t) dt` maps the line `a + b x` to
`a + b (x − μ)`, so the line is restored shifted by the kernels' mean, which
the caller passes (`mean=`; means add under convolution). Symmetric kernels
have μ = 0; the Gauss-Hermite series with `h₃ ≠ 0` does not, and restored
unshifted, a continuum of slope b would be off by `b μ`, 4.5e-3 in
`tests/test_fft.py`.

**Band-limited readings: a taper.** The detrended residual is zero at the
window's ends, but its slope is not, so it meets the zero padding with a
kink. A kink's transform is large up to the Nyquist frequency, and so is a
narrow kernel's transfer function; their product spreads the kink far into
the window, falling only as `1/d` with the distance d from the window's end:
with `σ_k` = 0.25 sample, 7.5e-4 to 1.2e-3 within 16 samples, and still 1e-4
at 128. More reach cannot fix a `1/d` error cheaply. Instead the residual is
tapered to zero over `TAPER` = 16 samples at each end, with a raised cosine,
and the window grows by that much. The error is then under 3.4e-6 right up to
the window's ends. The other readings are local enough to need no taper.

## Step 4: evaluating the outputs

The smoothed spectrum is a band-limited function on the working grid. To
evaluate it at the outputs, the plan pads its transform with zeros, an exact
upsampling, and interpolates from the finer grid. Every interpolation is a
factor in Fourier space (a prefilter), applied before the inverse FFT, and
then a few fixed weights per output (`fft.interpolation_taps`). The user
chooses it with `interpolation=`; by default it is `"bandlimited"` for
band-limited readings and `"cubic"` for the others:

- **`"bandlimited"`:** the exact value, by Kaiser-Bessel interpolation from a
  grid twice as fine as the working grid, the reverse of spreading (a
  nonuniform FFT of type 2): each output reads 14 coefficients, and errs by
  about 1e-11. `upsample` does not apply. For band-limited readings it is
  also the fastest: its grid is twice as fine as the working grid, where the
  cubic's is four times ([`accuracy.md`](accuracy.md)).

- **`"cubic"`:** the cubic B-spline through the upsampled grid,
  of step `δ = h/X` (`upsample=X`, a power of two, 4 by default). Its
  coefficients are the grid's values divided in Fourier space by
  `(2 + cos 2πνδ)/3`, and each output reads four of them. Its error is at
  most `(5/384) δ⁴ f⁗`, which for a Gaussian line is `(5/128)(δ/σ)⁴` of its
  depth; measured, about a fifth of that.

- **`"linear"`:** linear interpolation from the same grid, with an error of
  about `δ²/(8σ²)` of a feature's depth.

The straight line removed in step 3 is added at each output exactly.

Each halving of δ makes linear interpolation 4 times more accurate and cubic
16 times, and costs about twice as much: the upsampled grid's inverse FFT is
most of a call's cost. Measured against the smoothed window evaluated exactly,
on separated lines of `σ_t` = 2.1 h (`tests/test_fft.py`), as a fraction of
their depth:

| δ | `h/32` | `h/8` | `h/4` | `h/2` | `h` |
| --- | --- | --- | --- | --- | --- |
| linear | 9.2e-6 | 1.5e-4 | | | |
| cubic | | 3.2e-8 | 5.1e-7 | 8.8e-6 | 1.6e-4 |

The band-limited evaluation, on the same lines: 2.3e-11. What each setting
costs is measured in [`accuracy.md`](accuracy.md).

**Kernels narrower than a sample, on readings that are not band-limited.**
Their working grid is already `h/4`, so their default, the cubic from `h/4`, adds no upsampling, and
under a kernel much narrower than a sample that grid still holds the
reading's corners, near its own Nyquist frequency. On a one-sample dip under
a Gaussian of σ = 0.25 sample, linear from `h/32` is then the more accurate,
3.2e-4 against 7.9e-4; from σ = 0.5 sample on the default is (8.5e-5 against
1.3e-4), and cubic from `h/8` is at every width (`tests/test_fft.py`,
test_unresolved_features).

## Ringing

A transfer function is applied only up to the working grid's Nyquist
frequency. For the band-limited readings that loses nothing, since their
spectrum has nothing above it. The other readings have content there, and
their working grid, 4 times finer than the samples, cuts it off at 2 cycles
per sample. Gaussians lose nothing at that frequency: `H` there is below
1e-8 for σ ≥ 0.5 sample. But the transforms of the top-hat, rotation and
macroturbulence kernels fall only as `ν⁻¹`, `ν^(−3/2)` and `ν⁻²`, so on
features sharper than the working grid, such as an unresolved line or a
step, the part cut off rings, as a truncated Fourier series does (Gibbs
ringing).

![A step smoothed by a bare top-hat 3 samples wide, and grasp's difference
from the exact result](figures/ringing_step.png)

*A step between two samples, read as straight lines and smoothed by a bare
top-hat 3 samples wide. Top: the input samples (gray) and the exact result
(`grasp.reference`). Bottom: grasp's difference from the exact result, with
the outputs evaluated exactly. On grasp's working grid (solid) it oscillates
at the grid's Nyquist period, half a sample, from the corners of the
smoothed ramp, by up to 2.9e-4. A working grid 16 times finer than the
samples (dashed) cuts that to 1.6e-5, and a Gaussian of σ = 0.5 sample
convolved with the top-hat (blue) to 1.2e-7.*

The size of the error follows from what is cut off. A feature whose
smoothed transform is `F(ν)` changes by at most `2 ∫_N^∞ |F(ν)| dν` when
everything above the frequency N is dropped. For a one-sample dip of depth
0.8, under a top-hat 3 samples wide, that bound is 6.6e-4 at N = 2, and the
error measured on the dip is 4.0e-4; under rotation and macroturbulence of
2.5 samples, 5.4e-5 and 5.1e-5, against 4.0e-5 and 4.5e-5 measured.

![The transform of a smoothed one-sample dip, and the largest error from
cutting it off above a frequency N](figures/ringing_spectrum.png)

*Left: the transform of a one-sample dip of depth 0.8 read as straight
lines, `0.8 sinc²(ν)` (gray), smoothed by a bare top-hat (yellow), rotation
(orange) and macroturbulence (green), and by the top-hat convolved with a
Gaussian of σ = 0.5 sample (blue). The shaded band lies above the working
grid's Nyquist frequency, and is cut off. Right: the bound `2 ∫_N^∞ |F|
dν` on the error from cutting off everything above N, for the same
kernels. The vertical lines mark grasp's working grid and one 16 times
finer than the samples.*

Measured against the reference on the step and the dip, with the outputs
evaluated exactly (`notebooks/ringing.ipynb`; `tests/test_fft.py`,
test_unresolved_features, bounds them):

| Kernel | largest error at width w (samples) |
| --- | --- |
| top-hat, full width w | 1.9e-3 (w = 1), 4.0e-4 (3), 1.2e-4 (10), 3.9e-5 (30) |
| rotation, v sin i = w, ε = 0.6 | 1.8e-4 (1), 4.0e-5 (2.5), 4.6e-6 (10), 1.1e-6 (25) |
| macroturbulence, ζ = w | 2.5e-4 (1), 4.5e-5 (2.5), 1.7e-6 (10), 2.4e-7 (25) |
| Gaussian, σ = w, for comparison | 1.1e-5 (0.25), 3.5e-12 (0.5), 1.9e-12 (1), 9.2e-13 (2) |

A bare Lorentzian, whose transform falls exponentially as `exp(−2πγ|ν|)`,
errs on the dip by 3.0e-4 at γ = 0.25 sample, 6.6e-6 at 0.5 and 4.1e-9 at 1
([`kernels.md`](kernels.md), Lorentzian and Voigt): like the Gaussian, it
rings only when narrower than about a sample.

The errors fall with width as the transforms fall with frequency: about
1.2e-3/w for the top-hat, 1.8e-4/w^(3/2) for rotation and 2.5e-4/w² for
macroturbulence. So a bare top-hat must span about 12 samples to reach
1e-4. The Gaussian is cut off too, but only at σ = 0.25 sample, where its
`H` at 2 cycles per sample is still 7e-3, does that show.

![The largest error on a step and a one-sample dip against the kernel's
width, for each kernel](figures/ringing_width.png)

*The largest error on the step and the dip against the kernel's width w,
in samples: the top-hat's full width, rotation's v sin i (ε = 0.6),
macroturbulence's ζ and the Gaussian's σ. Filled symbols are grasp's
working grid; open circles, the top-hat on a working grid 16 times finer
than the samples. The dotted lines are the power laws above.*

A Gaussian factor of σ = 0.5 sample in the product cuts the ringing about a
thousandfold: on the same step and dip, a top-hat 1, 3 and 10 samples wide
errs by 1.7e-6, 3.1e-7 and 9.4e-8 instead of 1.7e-3, 2.4e-4 and 1.2e-4
(`tests/test_fft.py`, test_gaussian_factor_removes_ringing). Every
instrument has such a factor; the XSL test spectra (Gaussian ⊗ rotation ⊗
pixel) are matched to ≤ 3.9e-6. For a bare kernel, the remedy is a finer
working grid, not a finer output grid: 16 times finer than the samples cuts
the top-hat's error by 16 to 30 times. grasp's is fixed at 4 times
(`grasp.fft.OVERSAMPLE_IN`, a module constant, not an option). A sampled
kernel does worse: sampling rounds a top-hat's edges over one grid step.

## Output pixels

`grasp.pixels.PixelPlan` returns the smoothed spectrum's average over each
output pixel, in λ, `∫ f dλ / Δλ`, as a detector measures it. It chooses how,
when it is built:

| Pixels | How | Cost | Error |
| --- | --- | --- | --- |
| one width in the working coordinate: log-λ pixels in velocity, linear pixels in λ | **fused**: the pixel's top-hat joins the kernels' product as `sinc(νΔ)`, and the result is evaluated at the pixel centers | none | the output interpolation's |
| any other edges, such as linear pixels in velocity | **segment sums** on the upsampled grid | one gather and one `segment_sum` per call | at most the interpolation's bound; exact for `"bandlimited"` |
| `Samples` outputs | **point values** at the given wavelengths | none | at a pixel's center, misses its average by about `Δ²/(24σ²)` |

**Fused.** When the pixels' widths agree to 1e-6 of their mean in the working
coordinate, every pixel is the same top-hat, and its transfer function joins
the product at no cost. In velocity, a top-hat in `c ln λ` averages in `ln λ`
rather than in λ; over a pixel the λ measure grows by `Δ/c`, so the two
averages differ by about `Δ² f′/(12c)`: under 1e-6 for 10 km/s pixels.

**Segment sums.** For any other edges, the plan integrates its interpolant of
the upsampled grid exactly over each pixel, with the λ measure: by
Gauss-Legendre quadrature on each grid step the pixel overlaps (2 points for
the linear and cubic interpolants, exact for a cubic; 4 for the
Kaiser-Bessel interpolant), spread over the nodes the interpolant reads
there. That gives static weights, applied in each call by one `segment_sum`
over the pixels. The straight line is added at each pixel's λ-weighted mean
position, where a line's average falls.

**Flux.** Unit-area kernels move flux but keep it, and so do pixel averages:
each line's flux summed over its pixels is what the input carries, up to two
factors that are physics, not error: `(1 + z)` with flux densities not
rescaled, and `1 + var/(2c²)` for kernels in velocity of variance var (1.1e-7
for a rotation of v sin i = 300 km/s). Beyond those, on isolated lines with
pixels 1.8–4 times their width, segment sums keep each line's flux to
≤ 1.6e-11 under Gaussian and rotation kernels, fused pixels to ≤ 1.1e-6, and
point samples lose 0.3–56% of it (`tests/test_pixels.py`).

## Banded sums: an LSF that varies with λ

An LSF or PRF whose width varies with λ (`LSF(sigma_lambda=...)`,
`PRF(...)`) is applied by `grasp.direct.BandedPlan`, in two passes:

1. **Kernels of constant width.** An `FFTPlan` reads the input, shifts it by
   the redshift, and applies the kernels of constant velocity width, then
   hands over its result on its working grid (`FFTPlan.working`). Those
   values are band-limited whatever the reading.

2. **The instrument.** Static weights turn the working grid into the outputs:
   `out_p = Σ_j W_pj f_j`. Each weight has two parts. The inner part is the
   instrument's profile at a point, from each node: a trapezoid sum over the
   nodes within 8σ, exact for band-limited functions once the profile's
   Gaussian factor spans `MIN_SIGMA` = 1.5 grid steps, whatever K is; `K ⊗ G`
   is evaluated by inverting the product of their transfer functions. The
   outer part averages it over each output pixel in λ, by Gauss-Legendre
   quadrature, 8 points on each sub-interval no wider than σ (whose error
   on a Gaussian is about 3e-17), or takes it at one point:
   for `Samples` outputs, and for a PRF, at each pixel's midpoint in λ.
   Output-centered weights are normalized to sum to 1 for each output.

Why these sums are exact, the two conventions, and how the input's resolution
is removed are in [`lsf_and_prf.md`](lsf_and_prf.md). Two practical details
follow here.

**Narrow LSFs: an upsampled handoff.** Where the profile's Gaussian factor is
narrower than 1.5 steps of the working grid, pass 1 hands over a grid an
integer factor finer, the smallest for which it spans 1.5 steps. The finer
grid is exact: padding the band-limited transform with zeros evaluates the
same function between the nodes. This happens for coarsely sampled inputs
whose own resolution is close to the LSF's: at the red end of PRISM on an
R = 500 library at 2 samples per FWHM, the effective σ is 0.73 of the input's
step, so the factor is 2. A plan refuses a factor above 16.

**Dense outputs: knots.** Every output costs about `16 σ/Δx` weights,
however close it is to the next, so outputs much denser than the LSF, such as
a smoothed spectrum on the input's own grid, would cost in proportion to
their number. Where an LSF's outputs are denser than `knots_per_sigma` per σ
of its Gaussian (8 by default), `BandedPlan` sums at knots instead, uniform
in `u = ∫ dλ/σ`, that many per unit of u, and interpolates the outputs by a
not-a-knot cubic spline in u (one tridiagonal solve per call), or averages
the spline over each pixel. Only where it pays: where the knots are also
fewer than the outputs. The spline's end conditions err more near its end
knots, up to 9.4 times its error elsewhere, so the knots reach
`KNOT_MARGIN` = 4 knot intervals past the first and last outputs, as far as
the input covers, which brings the end outputs to the interior's accuracy
(`tests/test_accuracy.py`). Its error falls as the fourth power of the
knots' spacing: on native C3K near Hα and Ca H and K under an LSF rising
from 0.15 to 0.39 Å, sampled every 0.02 Å, 4.9e-6 and 1.6e-5 of the local
flux at 4 knots per σ, and 3.0e-7 and 9.6e-7 at 8 (`tests/test_direct.py`).
The cost is in [`accuracy.md`](accuracy.md).

**Why not a warp.** The change of coordinate `x = ∫ dλ/σ(λ)` makes a
Gaussian LSF of varying σ a unit Gaussian in x, nearly, so that an FFT could
apply it. In λ, its kernel is then `N(x(λ) − x(λ′); 1)/σ(λ′)`, which is
neither convention: to first order in σ′ it shifts each output's kernel by
`σσ′/2` and skews it by `3σ′`. Measured against output-centered kernels on
the test spectra, the warp erred by ≤ 7e-7 of the local flux for DESI, MILES
and the NIRSpec gratings, but by 2.2e-4 for NIRSpec PRISM, whose σ changes by
up to 2% of itself per σ. Banded sums are exact for all of them, and cost
about 16 multiply-adds per node of the working grid for pixels one σ wide,
less than the FFT before them; grasp does not build the warp.

## Stitched inputs: one spectrum per segment

An input stitched from segments (`Stitched`) lies on no single lattice, but
each segment lies on its own, so `grasp.stitched.StitchedPlan` smooths each
segment as a spectrum of its own: a `PixelPlan`, or with an instrument in λ a
`BandedPlan`, each over the outputs its segment covers, with the segment's
own reading and resolution. A segment uniform in λ is read in λ, where
kernels of constant velocity width and redshifts cannot be applied, so the
plan refuses them for it.

Near a jump an output's kernels read values from both sides, and no single
kernel reproduces the truth. Those outputs are marked not valid, and they
are NaN (`jumps="strict"`, the default), so a fit that does not mask them
fails loudly; or, with `jumps="pad"`, each segment is extended past the jump
by its neighbor's values, interpolated linearly onto its own lattice, and
every output is finite. The padding's errors reach no farther than the
kernels: where strict mode gives a value, padding changes it by ≤ 4e-12 for
the synthetic forest and the MILES and DESI test spectra, and by 2e-8 for
PRISM. The zone not valid spans about 8–12 σ of the LSF on each side of a
jump in strict mode, and 6–9 padded; inside it, padded values err by 2e-3 to
3e-3 of the local flux under an instrument, and 1.4e-2 without one
(`tests/test_stitched.py`).

## References

- Barnett, A. H., Magland, J. & af Klinteberg, L. 2019, SIAM J. Sci.
  Comput. 41, C479: the nonuniform FFT by spreading with an exponential of a
  semicircle, of which the Kaiser-Bessel window is a close relative.
- Beatty, P. J., Nishimura, D. G. & Pauly, J. M. 2005, IEEE Trans. Med.
  Imaging 24, 799: the Kaiser-Bessel window's shape parameter for a given
  oversampling.

See [`references.md`](references.md) for the others.
