# Accuracy

This page defines what grasp's results are compared against, how accurate
that truth is, what limits grasp's own accuracy, and what each of the options
that trade accuracy against speed costs and buys. The terms are defined in
[`glossary.md`](glossary.md); below, `h` is the input's sample spacing, `Δx`
the working grid's step (`h` for band-limited readings, `h/4` for the
others), and σ the dispersion of the smoothed result.

## The reference: what "correct" means

[`grasp.reference`](../src/grasp/reference.py) is a slow, brute-force NumPy
implementation that defines the correct answer:

- **The input's reading.** Straight lines between the values, linear in the
  kernel's coordinate (`ln λ` for velocity kernels, λ for wavelength
  kernels); or flat within each pixel, between given edges. Band-limited and
  cubic-spline readings are evaluated on a grid 64 times finer
  (`reference.bandlimited`, a Kaiser-windowed sinc over ±64 values;
  `reference.cubic`, the natural spline), whose own error is a blur of
  variance `(h/64)²/6`, or extrapolated from two such grids.

- **Smoothing.** The exact integral of the reading against the kernel, from
  closed-form antiderivatives of the kernel: Gaussian, top-hat, Gray's
  rotation and macroturbulence profiles, the Gauss-Hermite series and the
  truncated Moffat. Gaussians are integrated to ±8σ, which neglects a tail
  mass of 1.2e-15.

- **Output-centered kernels.** The kernel for the output at λ is centered on
  λ and has the width the resolution specifies at λ. grasp's input-centered
  option is tested against brute-force quadrature instead
  ([`lsf_and_prf.md`](lsf_and_prf.md)).

- **Pixel averages.** `(1/Δ) ∫ f dλ` over each pixel, by Gauss-Legendre
  quadrature, exact to rounding for functions smooth on the sub-pixel
  scale.

- **Strictness.** Outputs whose kernel leaves the input are NaN, never
  renormalized.

It is checked against closed forms (`tests/test_reference.py`): a Gaussian
line smoothed by a Gaussian of fixed or output-centered varying width, a
step, a line under a top-hat and under rotation, pixel averages, constants and
straight lines, all to ≤ 1e-8 and most to ≤ 1e-12.

## The test spectra

The realistic test cases in [`tests/data`](../tests/data/README.md) are built
from C3K spectra at their native λ/Δλ ≈ 300,000 ([`c3k.md`](c3k.md)), with
the LSFs and pixel grids of real spectrographs. Each truth is computed by the
reference from the *native* spectrum: the rest-frame broadening on a fine
grid, then the redshift, then the instrument's LSF averaged over each pixel.
grasp, in turn, smooths either the native spectrum or an intermediate-
resolution input made from it, removing that input's own resolution, so a
truth checks the whole chain against an answer that never saw the input.

Each truth is computed twice, the second time at twice the resolution, and
the largest per-pixel relative difference, including deep line cores, is
recorded: ≤ 4e-6 for Gaussian broadening, ≤ 9e-6 for rotation, whose sharp
edges converge more slowly (`tests/data/summary.md`). grasp's largest
relative error against each, with its default settings, where the outputs
are valid (`tests/test_smoother.py`, `test_pixels.py`, `test_direct.py`,
`test_stitched.py`):

| Truths | Instrument, pixels | What it exercises | grasp's error |
| --- | --- | --- | --- |
| XSL (Ca H&K, Ca triplet, CO; v sin i to 300 km/s) | constant R, log-λ pixels | one FFT, fused pixels, rotation | ≤ 3.9e-6 |
| UVES (Ca H&K, Hα) | R = 80,000, 0.1 Å pixels | segment sums; pixels wider than the LSF | ≤ 9.3e-6 |
| NGSL | a Moffat in Å, sampled | a sampled kernel in λ, at 1.3–1.7 pixels per FWHM | ≤ 1.8e-6 |
| MILES, DESI (z = 0, 0.5), NIRSpec G140M, G235M, G395M, PRISM | varying LSFs in λ, σ_v to 400 km/s | banded sums, the input's resolution removed | ≤ 2.0e-6 |
| PRISM on a stitched R3K-like library, z = 1.1 | NIRSpec PRISM | stitched segments at 2 samples per FWHM | ≤ 1.5e-5 |
| MILES, DESI on a library stitched across resolution families | constant Å and varying | segments in ln λ and in λ | ≤ 2.0e-6, ≤ 2.9e-6 |
| no instrument, stitched R3K-like, σ_v = 400 km/s | point samples | one FFT per segment | ≤ 1.1e-5 (strict), ≤ 1.4e-5 (padded) |

These are near each truth's own convergence. The tests' target is 1e-4.

## The error budget

These are the sources of error in grasp, in the order a plan meets them.

1. **The input's reading.** This is a modeling choice more than an error:
   each reading is a different spectrum, and grasp computes each exactly, to
   within the items below. How far apart they are is in
   [`sampling.md`](sampling.md): after smoothing to `σ_t`, the linear
   reading differs from the band-limited one by about `h²/(12σ_t²)` of a
   line's depth, and the cubic spline by order `h⁴/σ_t⁴`. On a lattice, the
   readings that are not band-limited are exact up to the 4× grid's Nyquist
   frequency, beyond which the kernels remove their content; off a lattice
   they are exact by spreading, to about 1e-11 (`tests/test_readings.py`,
   `tests/test_fft.py`). Native C3K, snapped onto its lattice, matches the
   reference's band-limited reading to 9.5e-6 of its largest flux at the
   width of the UVES LSF.

2. **The window's ends.** None reach the outputs: a plan refuses an input
   that does not cover the outputs plus the kernels' reach, and the reading's
   margin, at every redshift in its range. The periodic seam is continuous
   after the line is removed (< 1e-10, tested), and band-limited windows are
   tapered, which brings a narrow kernel's error near the window's ends under
   3.4e-6 ([`methods.md`](methods.md), step 3).

3. **Ringing,** from top-hat, rotation and macroturbulence kernels on
   features sharper than the working grid: about 1.2e-3/w for a bare top-hat
   w samples wide, 1.8e-4/w^(3/2) for rotation, and 2.5e-4/ζ² for
   macroturbulence, with the outputs evaluated exactly. A Gaussian factor of σ = 0.5 sample in the product cuts
   it about a thousandfold, which every instrument provides
   ([`methods.md`](methods.md), Ringing).

4. **Evaluating the outputs.** By default, for band-limited readings, the
   outputs are evaluated exactly, to about 1e-11; for the other readings, by
   the cubic B-spline from a grid of step `h/4`, which errs by at most
   `(5/128)(δ/σ)⁴` of a line's depth for a step δ, and in practice about a
   fifth of that. Linear interpolation errs by about `δ²/(8σ²)` (below, The
   knobs). Pixel averages integrate the same interpolant, and inherit its
   error.

5. **Banded sums** for an LSF or PRF in λ: exact for band-limited input once
   the LSF's Gaussian factor spans 1.5 grid steps, ≤ 1.1e-12 against a
   closed form under an LSF as steep as NIRSpec PRISM's, for any shape
   convolved with a Gaussian ([`lsf_and_prf.md`](lsf_and_prf.md)); and the
   knots for dense outputs (below, The knobs).

6. **The input's resolution** is removed in quadrature, which is exact for
   Gaussians; without it the truths above are missed by 1.7e-4 to 1.1e-2.
   Near a stitched input's jumps no single kernel reproduces the truth, and
   those outputs are marked not valid.

7. **Point samples instead of pixel averages.** Not an error of grasp's, but
   the largest an unwary user can make: a point sample at a pixel's center
   misses the pixel's average by about `Δ²/(24σ²)` of a line's depth, and
   point samples lose a line's flux once it is narrower than about 1.5
   pixels ([`sampling.md`](sampling.md), The output). For a Gaussian of the
   LSF's width:

   | Pixels per FWHM | 2 | 3 | 4 | 5 | 7 | 10 | 20 |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | sample against average | 5.5% | 2.5% | 1.4% | 0.92% | 0.47% | 0.23% | 0.06% |

**Errors that cancel.** A plan's grids are fixed when it is built, so its
errors, mostly item 4, are nearly the same for any kernel of similar width.
With one plan reused, they cancel in the change a parameter makes. On a line
forest at 3 samples per FWHM, smoothed to an 8 km/s instrument plus a
velocity dispersion of 0.1–2 km/s, the cubic from `h/4` errs by 2.1e-7, more
than the change the smallest dispersion makes, yet that change is right to
5.1e-6 of itself; with the default exact evaluation the error is 2.7e-11, and
the change right to 2.0e-9 of itself (`tests/test_lines.py`). Gradients and
fits are therefore affected far less than the absolute errors suggest;
rebuilding a plan for each parameter value loses this.

## The knobs: accuracy against speed

Three options trade accuracy against speed. What each costs and buys is
measured by [`notebooks/accuracy.ipynb`](notebooks/accuracy.ipynb), on an
Apple-silicon CPU with JAX 0.12, as the time of one jitted call (the
fastest of seven). The times scale with the input's size, and are meant for
comparing settings.

**The output interpolation** (`interpolation=`, `upsample=`). A forest of
lines at 3 samples per FWHM, 100,000 samples on a lattice in ln λ, smoothed
by a Gaussian of `σ_k` = 1 or 3 samples, and evaluated at 20,000 wavelengths
off the grid's nodes. Each setting's error is its largest difference from
the exact evaluation (`interpolation="bandlimited"`), so it is the
interpolation's alone.

![Each output interpolation's error against its time per call, for two
widths of the smoothed lines](figures/knobs_interpolation.png)

*The largest error of each setting of the output interpolation, against the
time per call, for lines smoothed to `σ_t` = 1.6 (left) and 3.3 (right)
samples: linear (green) and the cubic B-spline (orange) from grids of step
`h/X`, labeled, and the exact evaluation (blue line, whose error is zero
here). The dashed line is the band-limited reading's own error, against the
lines smoothed in closed form.*

| Setting | ms per call | error, `σ_t` = 1.6 | error, `σ_t` = 3.3 |
| --- | --- | --- | --- |
| linear from `h/8` | 4.7–6.2 | 5.7e-4 | 9.8e-5 |
| linear from `h/32` | 29 | 3.7e-5 | 6.2e-6 |
| cubic from `h/2` | 1.6–1.8 | 4.6e-5 | 1.7e-6 |
| cubic from `h/4` (default for other readings) | 3.1 | 3.4e-6 | 1.1e-7 |
| cubic from `h/8` | 4.9–5.0 | 2.0e-7 | 8.2e-9 |
| cubic from `h/16` | 14 | 1.3e-8 | 4.3e-10 |
| band-limited (exact; default here) | 1.7–1.8 | — | — |

The cubic B-spline is far better than linear interpolation at any cost: from
`h/4` it is 11 times more accurate than linear from `h/32`, at a ninth of the
cost. Each halving of the step makes it about 16 times more accurate and the
call about 1.5–3 times slower. At `σ_t` = 1.6 samples the default's 3.4e-6
is about three times the band-limited reading's own error, 1.2e-6.

**For band-limited readings the exact evaluation is both the most accurate
and the fastest,** because its grid is only twice as fine as the working
grid, where the cubic's is four times. The same holds for pixel
averages: on 100,000 samples under a Gaussian of 1.5 samples, with pixels
about 2.5 samples wide, fused pixels take 2.1 ms exactly against 3.0 ms by the cubic, pixels
averaged by segment sums 4.3 against 4.7 ms, and one point sample per input
sample 2.1 against 3.3 ms. For the other readings, whose working grid is
already 4 times finer than their values, the exact evaluation's grid is 8
times finer, and it costs 1.6–2 times the cubic's: 7.3, 12.4 and 8.9 ms
against 4.6, 6.1 and 4.7 ms. So the default is the exact evaluation for
band-limited readings, and the cubic from `h/4` for the others; `upsample=`
applies to the cubic and linear interpolations only.

**The knots** (`knots_per_sigma=`), for outputs denser than the LSF under an
LSF in λ. Native C3K near Hα, under an LSF whose σ rises from 0.15 to 0.39 Å,
evaluated every 0.02 Å (about 20 outputs per σ), against every output summed
itself:

![The knots' error against their time per call](figures/knobs_knots.png)

*The largest relative error of the outputs interpolated from knots, against
the time per call, for 2, 4 and 8 knots per σ of the LSF (labeled), and the
time with every output summed (dashed). At 16 knots per σ the knots
outnumber the outputs, and every output is summed.*

| `knots_per_sigma` | sums per call | ms per call | largest relative error |
| --- | --- | --- | --- |
| None (every output) | 2500 | 1.64 | — |
| 8 (default) | 1594 | 1.02 | 3.4e-7 |
| 4 | 798 | 0.61 | 6.4e-6 |
| 2 | 400 | 0.33 | 1.3e-4 |

The error falls as the fourth power of the knots' spacing, and the cost in
proportion to their number.

**The readings.** The forest above, smoothed by `σ_k` = 1 sample, on its
lattice and with its wavelengths jittered off it by up to 0.3 of a step, each
with its default output evaluation:

| Reading | input | build and compile (s) | ms per call |
| --- | --- | --- | --- |
| `"bandlimited"` | on a lattice | 0.08 | 1.8 |
| `"cubic"` | on a lattice | 0.19 | 4.7 |
| `"linear"` | on a lattice | 0.08 | 4.3 |
| `"cubic"` | off a lattice | 0.77 | 11.0 |
| `"linear"` | off a lattice | 0.60 | 9.8 |

The readings that are not band-limited work on a grid 4 times finer, and off
a lattice they add the spreading, about twice the call and ten times the
build. The reading should be chosen for what the values are
([`sampling.md`](sampling.md)); these costs rarely decide it.

## Targets

The tests use these targets:

- analytic cases ≤ 1e-8;

- relative error ≤ 1e-4 against the test truths, where the outputs are
  valid;

- gradients pass `jax.test_util.check_grads`.
