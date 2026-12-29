# Sampling: what lies between the samples

A spectrum handed to grasp is a set of numbers at a set of wavelengths. It
does not say what happens *between* those wavelengths, but smoothing needs
the spectrum everywhere: a kernel of dispersion σ integrates the spectrum over
a range of about ±4σ, wherever the samples fall. So every smoothing method
makes an assumption about what lies between the samples, whether it states it
or not. grasp asks the user to state it, for the input, and says exactly what
its outputs are. When the features in a spectrum, and the kernel, span many
samples, the assumption hardly matters. When they span only a few, as for
undersampled detectors, for libraries sampled at 2 samples per FWHM, or for a
narrow instrumental profile applied to a model at its native resolution, it
can dominate the answer.

This page describes the assumptions grasp offers, what each does to a
spectrum, and how much they differ; how to choose between them; and what the
outputs are. The figures and numbers are made by
[`notebooks/sampling.ipynb`](notebooks/sampling.ipynb).

## Terms

- **Sample spacing `h`.** The distance between neighboring values, in the
  plan's working coordinate: km/s for `c ln λ`, Å for λ. A spectrum uniform
  in ln λ at λ/Δλ = 300,000, as native C3K is, has `h` = 1.0 km/s. Widths
  "in samples" are in units of `h`.

- **Samples per FWHM.** The FWHM of a feature or of a resolution element,
  divided by `h`. For a Gaussian, `FWHM = 2.355 σ`.

- **Frequency ν.** In cycles per unit of the working coordinate, or, times
  `h`, in cycles per sample.

- **Nyquist frequency.** `1/(2h)`, or 0.5 cycles per sample: the highest
  frequency that samples at spacing `h` can represent.

- **Aliasing.** Content above the Nyquist frequency folds back onto lower
  frequencies when a spectrum is sampled (below). No reading of the samples
  can undo it.

- **Lattice.** Positions `x₀ + k h` for integers k, uniform in the working
  coordinate. Values whose positions lie within `LATTICE_TOL` = 0.01 h of a
  least-squares lattice count as near one (`grasp.grids.lattice`).

- **Reading.** What a method takes to lie between the values (next
  sections). The term is grasp's own.

The [glossary](glossary.md) collects these and the other terms used in this
manual.

## What the values are

The first question is what each number *is*. grasp describes a spectrum, the
input and the output alike, with one of two classes
([`grasp.sampling`](../src/grasp/sampling.py)):

- **`Samples(wave)`: point values.** Each number is the spectrum's value at
  one wavelength. Synthetic spectra are usually of this kind: SYNTHE, which
  computes the C3K library, evaluates each line's profile and solves the
  radiative transfer at each point of its wavelength grid
  ([`c3k.md`](c3k.md)).

- **`Pixels(edges)`: pixel averages.** Each number is the average of the
  spectrum over a pixel, `∫ f dλ / Δλ` between two edges. A detector measures
  this, and so an extracted spectrum is of this kind; some model codes, and
  libraries rebinned to a common grid, store averages over bins.

The second question is what lies between, or within, the values. That is the
reading, given with the input (`Samples(wave, reading=...)`,
`Pixels(edges, reading=...)`). Outputs take no reading: grasp computes the
smoothed spectrum, and returns its point values or its pixel averages, as
asked (The output, below).

## Five readings

![The same samples of a Gaussian line, at 2 and 5 samples per FWHM, read four
ways, and each point-value reading minus the line](figures/readings_between.png)

*A Gaussian absorption line of depth 0.6, sampled at 2 (left) and 5 (right)
samples per FWHM. Top: the line (gray), its point values (dots), and the
spectrum each reading puts between them. The orange steps are the line's
averages over pixels one sample wide, read as flat within each pixel. Bottom:
each point-value reading minus the line. The flat reading's difference is
not shown: it is dominated by its steps, up to 0.2 at 2 samples per FWHM and
0.085 at 5.*

**Point values** (`Samples`):

- **`"bandlimited"`, the default.** The spectrum has no content above the
  Nyquist frequency, and the values determine it exactly: it is their sinc
  interpolant. This is what an FFT assumes when it multiplies the values'
  transform by a kernel's transfer function. It needs the values on a uniform
  lattice in the working coordinate.

- **`"cubic"`.** The interpolating cubic spline: a cubic between each pair of
  values, passing through every value, with two continuous derivatives. On a
  lattice it is the cardinal spline; elsewhere grasp uses the natural spline
  (zero second derivative at the ends), whose difference from any other end
  condition dies away within a few samples of the input's ends.

- **`"linear"`.** Straight lines between the values. `np.interp`, sedpy and
  grasp's reference implementation all assume this.

**Pixel averages** (`Pixels`):

- **`"constant"`, the default.** The spectrum is flat within each pixel, at
  that pixel's value: a histogram. This is the assumption behind
  flux-conserving rebinning.

- **`"bandlimited"`.** The spectrum is band-limited, and its averages over the
  pixels are the values. It needs pixels of one width in the working
  coordinate.

At 2 samples per FWHM, the straight lines cut across the core, with a
largest error of 0.057 of the continuum; the cubic spline's is 0.0099, and
the sinc interpolant's 0.0048. At 5 samples per FWHM they are 0.015, 2.6e-4
and 1e-11. The sinc interpolant, which needs the values everywhere, wiggles
far from the line at 2 samples per FWHM: that is the line's aliased content
spread across the window.

## The readings in Fourier space

Every reading of uniformly spaced values is linear in the values: the
spectrum it describes is the values convolved with some function φ, one per
value, centered on it. So in Fourier space every reading multiplies the
values' transform by φ's transform, Φ(ν):

```text
F_reading(ν) = Φ(ν h) · Σ_i f_i exp(−2πiν x_i)
```

where `f_i` are the values at positions `x_i`, `h` their spacing, and the sum
is the values' discrete transform. The readings differ only in Φ
([`grasp.readings`](../src/grasp/readings.py)):

| Reading | φ | Φ(x), x = ν h | Φ at Nyquist |
| --- | --- | --- | --- |
| `Samples`, `"bandlimited"` | the sinc | 1 for \|x\| < 1/2, 0 above | 1 (and 0 just above) |
| `Samples`, `"cubic"` | the cardinal cubic spline | sinc⁴(x) / (2/3 + cos(2πx)/3) | 0.49 |
| `Samples`, `"linear"` | a triangle, one sample to each side | sinc²(x) | 0.41 |
| `Pixels`, `"constant"` | a top-hat one pixel wide | sinc(x) | 0.64 |
| `Pixels`, `"bandlimited"` | the sinc, with the pixel divided out | 1/sinc(x) for \|x\| < 1/2, 0 above | π/2 |

![The samples' power spectrum with its aliased copies, each reading's Φ, and
each reading's power spectrum](figures/readings_fourier.png)

*The line at 2 samples per FWHM, in Fourier space. Left: the power
spectrum of the samples (dark), as a fraction of its value at ν = 0, and of
the line itself (dashed). Middle: each reading's Φ. Right: each reading's
power spectrum, Φ² times the samples'. The dotted line marks the Nyquist
frequency.*

Three things can be read off the figure.

- **The samples' transform repeats.** It is the line's own transform plus a
  copy centered on every multiple of the sampling frequency `1/h`, because
  samples cannot tell ν from ν ± 1/h. Near the Nyquist frequency the line's
  transform and the first copy overlap, and the samples hold their sum: that
  overlap is the aliasing.

- **Inside the band (below Nyquist), every reading but the band-limited ones
  blurs.** Wherever Φ < 1 the reading suppresses real content, as a kernel
  would. Straight lines behave like a band-limited spectrum smoothed by an
  extra kernel of variance `h²/6` (Φ ≈ 1 − (πνh)²/3 at low frequency), and the
  flat pixel reading like one of variance `h²/12`. The cubic spline's Φ is
  flat to fourth order, 1 − (πνh)⁴/45, so its blur is of order h⁴.

- **Above the band, every reading but the band-limited ones lets the copies
  back in,** weighted by Φ², which vanishes only at their centers. The flat
  reading does so most, with lobes falling as 1/ν; straight lines less,
  as 1/ν²; the cubic spline least, as 1/ν⁴.

![Two sinusoids, at 0.3 and 0.7 cycles per sample, through the same
samples](figures/aliasing.png)

*Aliasing. A sinusoid at 0.7 cycles per sample (orange), above the Nyquist
frequency, has the same samples as one at 0.3 (blue). Once sampled, the two
cannot be told apart.*

The interpolating splines form a family: degree 1 is the linear reading,
degree 3 the cubic, and as the degree grows they converge to the band-limited
reading (Aldroubi, Unser & Eden 1992). grasp offers degrees 1 and 3.

## How much the reading matters

Smoothing removes the high frequencies where the readings differ, so the
readings' differences shrink as the kernel grows. The question in practice is
how wide the total smoothing must be before the reading no longer matters, to
a given accuracy. The figure answers it for a forest of Gaussian absorption
lines of depth 0.1–0.6, sampled at 2 and 3 samples per FWHM, and smoothed by
Gaussians of dispersion `σ_k` with grasp. The outputs are evaluated exactly
(`interpolation="bandlimited"`; [`methods.md`](methods.md)), and compared
with the lines smoothed in closed form, so each error is the reading's own.
For the two pixel readings the values are the lines' averages over pixels one
sample wide.

![The largest error of each reading against the kernel's width, for lines at
2 and 3 samples per FWHM](figures/readings_error.png)

*Each reading's largest error, in units of the continuum, against the
dispersion `σ_k` of the smoothing kernel, in samples, for lines at 2 (left) and
3 (right) samples per FWHM. The linear and flat-pixel curves lie on top of
each other from `σ_k` ≈ 0.5 sample.*

| Lines at 3 samples per FWHM | `σ_k` = 0.5 | 1 | 1.5 | 2 | 3 |
| --- | --- | --- | --- | --- | --- |
| `"bandlimited"` | 3.9e-5 | 1.1e-6 | 8.0e-9 | 1.5e-10 | 3.6e-12 |
| `"cubic"` | 2.3e-3 | 8.1e-4 | 2.6e-4 | 7.5e-5 | 1.1e-5 |
| `"linear"` | 4.0e-2 | 2.2e-2 | 1.1e-2 | 5.3e-3 | 2.5e-3 |
| `Pixels`, `"constant"` | 4.2e-2 | 2.2e-2 | 1.1e-2 | 5.3e-3 | 2.5e-3 |
| `Pixels`, `"bandlimited"` | 3.7e-5 | 1.0e-6 | 5.5e-9 | 5.7e-11 | 3.9e-12 |

There are several features worth pointing out.

First, **the readings rank as their Φ inside the band**, by orders of
magnitude. The linear reading's error falls only as `h²/(12σ_t²)` of a line's
depth, the extra variance `h²/6` spread over the smoothed line's total
variance `σ_t²`: 2.5e-3 even at `σ_k` = 3 samples. The cubic spline's falls as
`h⁴/σ_t⁴`, 1.1e-5 there. The band-limited reading's error is the aliasing
alone, which any smoothing removes quickly: below 1e-5 from `σ_k` ≈ 1 sample at
3 samples per FWHM, and from `σ_k` ≈ 2 samples at 2 per FWHM, where it levels
off near 1e-6.

Second, **the linear and flat-pixel readings converge.** The pixel averages
are the lines already smoothed by a pixel's top-hat, of variance `h²/12`, and
the flat reading adds another `h²/12`; together, the `h²/6` of straight lines.

Third, **pixel averages read as band-limited do better than point values read
as band-limited** at 2 samples per FWHM: 8.4e-8 against 1.0e-6 at `σ_k` = 3
samples. The pixel's top-hat has already damped the content near and above
the Nyquist frequency before sampling, so the averages are less aliased than
the point values.

Finally, **features too narrow for the sampling are lost to every reading.**
At 2 samples per FWHM and `σ_k` = 0.25 sample, the best reading still misses
by 8e-3. That content was lost when the model was sampled.

The band-limited reading has one cost: between the values it can go below
zero near saturated line cores, which a positive spectrum never does. On a
saturated line, `exp(−τ₀ exp(−u²/2s²))` with s = 1.2 samples and τ₀ = 1000,
whose flat-bottomed core has sharp shoulders, the band-limited reading goes
down to −0.041 of the continuum with no smoothing, −7.4e-3 after a kernel of
`σ_k` = 0.5 sample and −4.1e-5 after 1 sample, and stays above zero from
1.6 samples on. The cubic spline goes below zero as much, −0.048 and
−9.6e-3. Straight lines never do, but grasp's working grid holds them only up
to its Nyquist frequency, so unsmoothed they dip to −4.3e-3. At those widths
every reading misses the core by percents anyway. No linear reading avoids
this: a reading that never goes below zero, such as a monotone cubic, is not
linear in the values, so a sum of spectra would no longer smooth to the sum
of the smoothed spectra, and it could not be a fixed transfer function.

## Choosing a reading

In practice, the user should:

- **Give grasp spectra at their native sampling,** rather than resampled
  first. Resampling is itself a reading, made by whatever tool did it.

- **Keep the default, `"bandlimited"`, for model spectra computed on a uniform
  grid and for smoothed libraries,** such as C3K, MILES or FSPS's libraries.
  It is the most accurate reading wherever it applies.

- **Use `"cubic"` for point values on no lattice,** such as an observed
  spectrum whose wavelength solution is not uniform, or a library uniform in
  λ smoothed by kernels in velocity. It is far more accurate than straight
  lines, at the cost of a tridiagonal solve in each call. Use `"linear"` to
  reproduce sedpy or `np.interp`, or where the reading must stay between its
  neighboring values.

- **Describe binned spectra as `Pixels`,** read as `"bandlimited"` when the
  pixels have one width in the working coordinate, and as `"constant"`
  otherwise.

- **Keep the total smoothing `σ_t` above about 1.4 samples** for a band-limited
  input to be read to 1e-4, and above about 2 samples for 1e-5 (the table
  above; [`accuracy.md`](accuracy.md)).

- **Expect percent-level differences from the continuous model** wherever its
  features are narrower than about 2 samples per FWHM, such as saturated
  cores and unresolved lines, until `σ_k` ≳ 3 samples. No reading recovers
  them.

## Lattices, and values near one

The band-limited readings need values on a **lattice**, uniform in the plan's
working coordinate (`c ln λ` for velocity kernels and redshifts). A plan
refuses any other input, and asks for a reading that is not band-limited.
The other readings take any spacing:

- **On a lattice,** grasp puts the values on a grid 4 times finer, with zeros
  between them, and multiplies its transform by the reading's Φ. This is exact
  up to that grid's Nyquist frequency, 2 cycles per sample.

- **Off any lattice,** the readings are piecewise polynomials (flat, linear or
  cubic between the values), and grasp takes their Fourier coefficients
  exactly, by "spreading", a nonuniform FFT in grasp's own code
  ([`methods.md`](methods.md)).

Stored wavelengths are often rounded, so the values of a uniform grid lie
near a lattice but not exactly on it. Native C3K's wavelengths, stored in Å
to 1e-4 Å, lie within 0.004 h of SYNTHE's lattice in ln λ. Two cases look
alike in the data, and the user says which with `snap`:

- **`snap=True`, the default.** The model was computed on the lattice and
  only its stored wavelengths are rounded, so the values are taken to lie on
  the fitted lattice. This is native C3K's case.

- **`snap=False`.** The model was computed at the stored wavelengths. A
  band-limited reading moves each value onto the lattice to first order,
  `f − δ f′`, with `f′` the band-limited derivative and δ the value's offset;
  the other readings take the values where they are, by spreading.

The wrong choice costs about δ times the local slope. On lines at 3 samples
per FWHM computed at positions within 0.004 h of a lattice, smoothed by
`σ_k` = 1 sample and read as band-limited, snapping them errs by 7.8e-4 of
the continuum, and moving them onto the lattice by 3.4e-6.

## The output: point samples or pixel averages

The output is described like the input, by what its values are:
`Samples(wave)` for point values of the smoothed spectrum, and
`Pixels(edges)` for its averages over the pixels between `edges`. A detector
measures pixel averages, so a prediction of a measured spectrum should be
`Pixels`. Point values are what a smoothed model library, to be read again
later, usually needs.

![A smoothed line at 2 pixels per FWHM: its pixel averages and its point
samples at two pixel phases, and the line flux each keeps, against output
pixels per FWHM](figures/output_sampling.png)

*Left: a smoothed Gaussian line (gray), at 2 output pixels per FWHM, with its
averages over the pixels (steps) and its values at the pixels' centers
(circles), for two placements of the pixels a quarter of a pixel apart.
Right: the worst error, over eight pixel phases, of the line's flux summed over
the pixels, `Σ (1 − value) Δλ`, against output pixels per FWHM.*

Pixel averages keep a line's flux exactly, at any sampling and any pixel
phase. Point samples do not: they lose up to 57% of a line's flux at 0.6
pixels per FWHM, 0.8% at 1.2, 6e-4 at 1.5 and 2e-6 at 2. Near the line's
core a point sample at a pixel's center differs from the pixel's average by
about `Δ²/(24σ²)` of the line's depth, for a pixel of width Δ and a smoothed
line of dispersion σ: 0.9% at 5 pixels per FWHM. grasp never point-samples
unless the output is `Samples`.

Under an instrument, the pixels interact with its line-spread function: an
LSF is averaged over the pixels, while a pixel response function already
includes them ([`lsf_and_prf.md`](lsf_and_prf.md)).

## Stitched inputs

Model libraries are often stitched from **segments**, each smoothed to its
own resolution and sampled at its own density. C3K's R3K library, for
example, is at R = 3000 below 9100 Å and R = 500 above, each at 2 samples per
FWHM. The whole lies on no lattice, so it could only be read as straight
lines, whose `h²/6` blur would broaden the R = 500 segment by 11%. But each
segment lies on a lattice of its own. So grasp smooths each segment as a
spectrum of its own, with its own reading and resolution:

```python
library = grasp.Stitched([grasp.Samples(wave_blue, sigma_v=sigma_from_R(3000)),
                          grasp.Samples(wave_red, sigma_v=sigma_from_R(500))])
```

Near a jump between segments an output's kernel reads values from both
sides, and no single kernel reproduces the truth. The `Smoother` marks those
outputs (`valid` is False), and makes them NaN (`jumps="strict"`, the
default) or fills them from the segment on their side, padded past the jump
(`jumps="pad"`). See [`usage.md`](usage.md) and [`methods.md`](methods.md).

## References

- Aldroubi, A., Unser, M. & Eden, M. 1992, Signal Processing 28, 127:
  cardinal splines converge to the band-limited interpolator as their degree
  grows.
- Robertson, J. G. 2017, PASA 34, e035
  ([arXiv:1707.06455](https://arxiv.org/abs/1707.06455)): detector sampling,
  pixel phase, and why 2 pixels per FWHM is not the Nyquist limit.
