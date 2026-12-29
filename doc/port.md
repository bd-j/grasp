# Porting from smooth: what differs, and why

grasp restarts the prototype in `~/Projects/smooth`, which was also
imported as `grasp` and is the source of the numerical engine. smooth's
`PLAN.md` and `doc/dev-history.md` hold the measurements and the options
tried there; they are not repeated here. This page records every place
where grasp departs from smooth, and why. Where the numerics are unchanged
the code was ported as it was. It is for developers, and is not part of the
manual.

## Interface

- **Description objects in place of plan keywords.** smooth's plans took
  `wave_in`, `reading=`, `snap=`, `output=` (None or `"sample"`) and
  `wave_out`, and its `Smoother` took `sigma_in=`, `breaks=` and `jumps=`
  besides. grasp describes the input and the output each with one object:
  `Samples(wave, reading, sigma_v, sigma_lambda, snap)` for point values,
  `Pixels(edges, reading, ...)` for pixel averages, and
  `Stitched([Samples, ...], jumps)` for a stitched input
  (`grasp.sampling`). *Why:* the user chose it (2026-12-23), so that what
  each value is, what lies between the values, and the input's own
  resolution are stated where the `Smoother` is built, for the input and the
  output alike (README, Assumptions). The plans take the same objects.

- **The input's resolution belongs to the input.** smooth's `sigma_in=` (a
  dispersion in km/s, or a `(wave, σ)` table, or a list per segment) is now
  `sigma_v=` (km/s) or `sigma_lambda=` (Å, a constant or a table) on the
  input object, and per segment on each `Samples` of a `Stitched`. *Why:*
  the resolution is a property of the input, and two keywords with fixed
  units replace one whose units depended on its type.

- **`LSF` and `PRF` in place of `VelocityLSF`, `Profile`, `lsf=` and
  `pixel_response=`.** smooth said what the instrument was by the keyword
  (`lsf=` or `pixel_response=`) and which coordinate by the type
  (`VelocityLSF` in km/s, `Profile` in Å). grasp says the first by the
  type (`LSF` or `PRF`, `grasp.instrument`) and the second by the keyword
  (`sigma_v=` or `sigma_lambda=`). `sigma_lambda` takes a constant, a table
  or a function, where `Profile` took only a function. `centered=` moved
  from the plan onto the `LSF` or `PRF`. *Why:* the README's terms (LSF and
  pixel response function, PRF), and the profile's convention is a property
  of the instrument model, not of the plan.

- **`Smoother.summary()`.** A new method that states, in words, what the
  plan assumes and does: what the input's values are and how they are read,
  whether they lie on a lattice, the input's resolution, the outputs, the
  instrument, the traced parameters and their bounds, and the method chosen.
  *Why:* the README asks that assumptions be exposed to the user; a plan
  chosen by rule should say which rule it followed.

- **`Smoother.accuracy()`.** A new method, whose result `summary()` also
  prints: a-priori bounds on the plan's errors, from the reference line's
  transform in Fourier space (`grasp.accuracy`; doc/accuracy.md). *Why:*
  the README asks for "some kind of estimate of the error induced by the
  chosen algorithm or kernel size".

- **No sedpy drop-in.** smooth's `grasp.smoothspec` (`compat.py`) and its
  tests are not ported. *Why:* the user's choice (2026-12-23); the README
  says sedpy's API need not be matched. It can return as `grasp.compat` if
  prospector needs it.

## Readings

- **Two new readings of the input, and one vocabulary.** smooth read an
  input as band-limited or piecewise-linear. grasp adds the interpolating
  cubic spline (`Samples(reading="cubic")`) and two readings of pixel
  averages: flat within each pixel (`Pixels`, the default `"constant"`)
  and band-limited (`Pixels(reading="bandlimited")`). Sampled kernels take
  the same five readings (`grasp.readings`), renamed from smooth's
  `"band-limited"` and `"bin-average"` to `"bandlimited"` and
  `"bandlimited-average"`. *Why:* the README asks for these four
  interpretations, selectable for input and output, and CLAUDE.md asks
  that alternatives be kept as options with recommended defaults. smooth
  had declined the cubic reading (its `doc/sampling_rate.md`, Splines),
  since where the band-limited reading applies it is as good or far
  better; it is offered here because it also applies off a lattice, where
  the band-limited reading does not, and errs at order h⁴ there rather than
  the linear reading's h².

- **One path for every reading on a lattice.** smooth's linear reading on a
  lattice interpolated the input onto a grid four times finer and
  multiplied its transform by `sinc²(νΔx)`, Δx being that grid's step.
  grasp puts the values on that grid with zeros between them and multiplies
  by `4 Φ(νh)`, the reading's own factor at the values' spacing h. For the
  linear reading the two are the same function below the grid's Nyquist
  frequency (an identity: the fine grid's linear interpolant *is* the input's).
  The window is now sliced in whole values, and the fraction of a value's
  spacing left over is a phase ramp, where smooth sliced in steps of the
  fine grid. *Why:* every reading is then a transfer function on the same
  path, so the cubic and pixel readings need no code of their own on a
  lattice.

- **Spreading for every reading off a lattice.** smooth's
  `spreading.hat_weights` gave the exact coefficients of the linear reading
  off a lattice. grasp's `spreading.piecewise_weights` does so for pieces
  of degree 0 (pixels, between given edges), 1 and 3 (the natural cubic
  spline, whose second derivatives are solved in each call), with φ's
  moments tabulated to the third power. *Why:* the cubic and pixel readings
  off a lattice, by the same exact method.

- **The pixel reading restores the line's staircase.** smooth's plans
  remove the straight line through the window's end values before the FFT
  and restore it after, as a line, which every reading smooth had
  reproduces. The pixel reading (`"constant"`) does not: the average of a
  line over each pixel, read as flat, is a staircase, the line plus a
  sawtooth `b (c_i − x)` in each pixel. grasp adds that sawtooth's Fourier
  coefficients, static and computed once when the plan is built (in closed
  form on a lattice, `fft._sawtooth_lattice`; by spreading off one,
  `fft._sawtooth`), times the line's traced slope. *Why:* on pixels of
  uneven width the sawtooth has low-frequency content, and restoring a
  bare line missed the exact reading by 3.7e-5 of the flux on a continuum
  rising by 2e-3 per pixel; with the sawtooth, 6.8e-14
  (`tests/test_readings.py`).

- **A margin for the cubic reading.** A plan reading the cubic spline reads
  `CUBIC_MARGIN = 24` values beyond the kernels' reach, where the cardinal
  spline has decayed by 0.268²⁴ ≈ 5e-14. *Why:* the spline is not local,
  though far more nearly so than the sinc, so the window's ends would
  otherwise reach the outputs. The band-limited readings keep smooth's
  taper.

## Outputs

- **A band-limited output interpolation.** smooth interpolated the outputs
  from its upsampled grid linearly or by the cubic B-spline. grasp adds
  `interpolation="bandlimited"`: the exact value of the smoothed
  band-limited spectrum at each output, by Kaiser-Bessel interpolation from
  a grid twice as fine as the working grid (a type-2 NUFFT, the reverse of
  the spreading smooth already had; about 1e-11). *Why:* the README asks for
  the band-limited interpretation on the output side too, and it gives a
  setting whose interpolation error is negligible, for checks and for
  reference-quality outputs.

- **The default output interpolation depends on the reading.** smooth's
  default was the cubic B-spline from `h/4` for every reading (the user's
  choice there). grasp's is the exact evaluation for band-limited readings,
  and the cubic from `h/4` for the others (the user, 2026-12-29);
  `upsample=` applies to the cubic and linear interpolations only. *Why:*
  for band-limited readings the exact evaluation is also the faster, since
  its grid is twice as fine as the working grid where the cubic's is four
  times: 1.7–2.1 against 3.0–3.3 ms per call on 100,000 samples
  (`doc/accuracy.md`). For the other readings it would cost 1.6–2 times as
  much. Two tests' allowances changed with it: `test_library_smoothing` now
  adds the reading's own aliasing (≤ 6e-6) to the interpolation's bound, and
  `test_single_line_off_lattice` allows 1.2e-4 beyond it, where its own
  docstring had measured 1.02e-4 against an allowance of 8e-5 that the cubic's
  bound had covered.

- **The straight line is restored at the outputs.** smooth added the line
  it removed before the FFT to the upsampled grid's values, which linear
  and cubic B-spline interpolation reproduce exactly. grasp adds it at each
  output (or at each pixel's λ-weighted mean position) after interpolating
  the residual. *Why:* Kaiser-Bessel interpolation does not reproduce a
  line exactly from its values; for the other two interpolations the result
  is the same.

## Banded sums

- **The knots reach past the end outputs.** smooth's knots, for outputs
  denser than `knots_per_sigma` per σ, ended on the first and last
  outputs; grasp's reach `KNOT_MARGIN` = 4 knot intervals past them, as far
  as the input covers (`BandedPlan.knot_margins` says how far), and
  `summary()` says when they stop short. *Why:* the not-a-knot spline's end
  conditions made the end outputs err 6.6–9.4 times more than the others,
  on separated lines (`tests/test_accuracy.py`), which the a-priori bounds
  showed; 2 intervals bring that to 1.10 times, and 4 to 1.00. On native
  C3K the largest error at 4 knots per σ fell from 1.2e-5 to 4.9e-6 (Hα)
  and from 2.1e-5 to 1.6e-5 (Ca H&K). Stopping short where the input ends,
  instead of asking for more input, keeps every setup grasp accepted
  before; `fft.output_range` now handles inputs off a lattice too, for this.

- **The pixel average's sub-intervals are one σ wide.** smooth averaged an
  LSF's weights over each pixel by 8 Gauss-Legendre points on sub-intervals
  no wider than half the LSF's σ, as its truths do; grasp's are one σ wide
  (`direct.SUB_FRACTION`). *Why:* Gauss-Legendre's error on a Gaussian with
  8 points over one σ is about 3e-17 of its peak, and the weights agree
  with the half-σ ones to 1e-17; the build is 1.5 times faster at 10⁶
  samples (`doc/benchmarks.md`).

- **A PRF's weights sum over frequencies by Horner's rule.** smooth took one
  complex exponential per node and frequency in inverting `H_K H_G`; grasp
  takes one per node and evaluates the sum, a polynomial in
  `e^{2πiΔν t}`, by Horner's rule. The weights agree to 1e-17. *Why:* the
  build is 4–5 times faster, and needs no array over nodes and
  frequencies.

## Kernels

- **The masked fiber.** smooth documented a fiber image clipped by a slit
  mask but left it to the caller, as samples. grasp has
  `kernels.masked_fiber_profile` and `masked_fiber_transfer`, the latter
  by Gauss-Legendre quadrature in `θ = arcsin(t/r)`, which makes the
  clipped half-ellipse smooth; it is differentiable in both widths, on both
  sides of `a = r` (behind a double `where`). *Why:*
  the README asks for fiber kernels, including masked fibers.

- **A kernel K the same at every wavelength.** An LSF's or PRF's
  `transfer(nu, lam)` may now return shape `(1, F)`, ignoring λ; the banded
  plan broadcasts it. smooth required `(L, F)`, which `Profile.from_table`
  met by broadcasting itself. `kernels.masked_fiber_transfer` broadcasts
  over arrays of widths, as the other kernels do. *Why:* a fixed K, such as
  a masked fiber, can then be written as a plain lambda.

## Reference

- **The reference reads pixels and cubic splines.** `reference.convolve`
  takes `reading="constant"`, integrating each pixel's value against the
  kernel's antiderivative exactly, and `reference.cubic` evaluates the
  natural cubic spline on a finer grid. *Why:* truths for the new readings.

## Environment

- **A new mamba env, `grasp`,** cloned from smooth's env `smooth`, with
  `grasp-spec` installed in editable mode from this repository. *Why:* the
  user's choice (2026-12-23); both packages import as `grasp`, so each
  needs its own env.

## Benchmarks

- **The timing benchmarks** (`tests/test_timing.py`, `pytest -m timing`)
  keep smooth's grid of cases (inputs of 10⁴–10⁶ samples, kernels of 2–2000
  samples, typical and dense outputs) and what each records, on the new
  interface. Three changes. The cases for smooth's `smoothspec` are gone with
  it; sedpy's own `smoothspec` stays as a point of comparison, skipped if
  sedpy is absent. The output grids timed besides the default are the cubic
  from `h/4` (smooth's default), `h/8` and `h/2`, and linear from `h/32`,
  since the default for these band-limited inputs is now the exact
  evaluation. And the input's other readings are timed on and off a
  lattice (`fft_linear`, `fft_cubic`, `fft_pixels` and their `_off` forms,
  and `fft_pixels_bandlimited`), where smooth timed only the linear one.
  *Why:* to measure the new readings and default, with the cases otherwise
  comparable to smooth's run.

## Tests

smooth's test suite was ported module by module to the new interface,
keeping every test, tolerance and quoted number (2026-12-23). Every value an
assertion compares was printed under both packages and agrees to four
digits, except as noted above. Where a docstring's quoted number did not
reproduce under smooth itself, it was corrected (e.g. the conventions'
difference on the steep forest, 1.6e-3 → 1.9e-3). Not ported:
`test_compat.py`, with the sedpy drop-in. New: `test_readings.py`,
`test_sampling.py` and `test_docs.py` (the manual's examples run).

## Figures

- **The ringing figures** (`notebooks/ringing.ipynb`, from smooth's
  `gibbs_ringing.ipynb`) evaluate the outputs exactly
  (`interpolation="bandlimited"`) instead of by the cubic from `h/32`, so
  that every difference from the reference is the working grid's cut-off.
  The top-hat, rotation and macroturbulence errors agree with smooth's to
  two digits; the Gaussian's fall from 1.7e-8–7.7e-11 (σ = 0.5–2 samples),
  which were the interpolation's, to about 1e-12. smooth's "cut corners"
  figure is dropped, since the linear reading's working grid contains every
  sample and cuts no corner. *Why:* to show the ringing alone.
