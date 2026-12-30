# Implementation plan: `grasp`, differentiable spectral smoothing

This plan turns the goals in [`README.md`](README.md) into the package
`grasp` (distributed as `grasp-spec`). It describes the current design and
what is left to build. Superseded designs, and options tried and dropped,
are in [`doc/dev-history.md`](doc/dev-history.md).

grasp restarts the prototype in `~/Projects/smooth` (also imported as
`grasp`), whose numerical engine was built and measured over ten phases. The
engine is ported here, largely unchanged in its numerics. What changes is
the public interface, which now states every assumption about the input and
the output explicitly, the readings offered (cubic splines and pixel
averages are added), and the documentation, which is rewritten as a
pedagogical manual for astronomers. Measurements quoted below as "(smooth)"
were made there and are re-checked here by the ported tests. Every
departure from smooth, and why, is recorded in [`doc/port.md`](doc/port.md).

## Status (2026-12-29)

**Phase 1 (port and interface) is done.** The engine is ported, with the new
readings (cubic; pixels flat or band-limited), the band-limited output
interpolation, the masked fiber and the description objects; the `Smoother`
is built on them, with `summary()`. smooth's tests are ported (every
asserted value agrees with smooth's to four digits), and new tests cover the
readings, the objects, the a-priori bounds and the manual's examples: 619
tests in about five minutes
(`~/miniforge3/envs/grasp/bin/python -m pytest`).

**Kernels added after the port (2026-12-29):** seeing clipped by a slit,
Gaussian (closed form, by the Faddeeva function; it raised the JAX floor to
0.12) and Moffat (Gauss-Legendre quadrature in `t − s = α sinh ξ`), and the
projected exponential disk of a slitless source, each with tests, a section
of `doc/kernels.md` and a `doc/usage.md` example; the diffraction
kernels, sinc² and the projected Airy pattern, the first band-limited
analytic kernels, whose `t⁻²` wings are handled by keeping H whole (§5);
and (2026-12-30) the Lorentzian and the Voigt profile, whose wings are
handled the same way. The one kernel item left in `TODO.md` is fitting
instrumental parameters.

**Phase 2 (the manual) is nearly done:** overview, glossary, sampling,
kernels, diffraction in a slit's LSF (2026-12-30), LSF and PRF, usage,
methods, accuracy, C3K and references are written, with eight notebooks and
their figures (the ringing figures, 2026-12-29, were the last). Left: a read
for consistency, and the pedagogical document (`TODO.md`).

**Phase 3 is done but for a GPU run:** the timing benchmarks are ported
and run (`doc/benchmarks.md`), the builds they pointed to are faster, and
`Smoother.accuracy()` bounds a plan's errors a priori (D13). **Next:** see
the handoff below.

**Workflow:** branches merged locally into `main` with `--no-ff`, then
pushed; no pull requests (the user, 2026-12-29).

## Handoff: the next session starts here (2026-12-29)

**Read first:** `CLAUDE.md`; `README.md` (the goals); this plan (design
D1–D12, §5 decisions); `TODO.md` (what is left, the open questions, and
what is not yet requested); `doc/port.md` (every departure
from the prototype `~/Projects/smooth`, and why); `doc/dev-history.md`;
`doc/README.md` (the manual's map). For prose, follow the writing-style
skill (`~/.claude/skills/writing-style/SKILL.md`); for figures, the dataviz
skill and `doc/notebooks/figstyle.py` (the palette in fixed order, one color
per reading in every figure).

**How to work here:**

- Env: `~/miniforge3/envs/grasp/bin/python` (grasp installed editable;
  astro-sedpy for the timing comparison only). Tests:
  `python -m pytest` (619, about 6 minutes). Benchmarks: `pytest -m timing`
  (417 cases, about 15 minutes; run on an idle machine, never beside other
  tests or agents; results in the gitignored `tests/timing_results/`).

- Notebooks are `# %%` scripts, the source of truth; build and run one with
  `cd doc/notebooks && python make_notebook.py <name>.py`, which writes the
  `.ipynb` (committed, with outputs) and the figures in `doc/figures/`.

- `tests/test_docs.py` runs every code block of `doc/usage.md`, so editing
  that page can break the suite. `doc/overview.md` quotes the printed
  output of `notebooks/overview.ipynb`.

- Every number in the manual comes from a test or a notebook; re-measure
  rather than estimate, and say where it comes from.

- Record any departure from smooth in `doc/port.md`; superseded designs of
  grasp's own in `doc/dev-history.md`. Defaults and interface choices are
  the user's: measure, recommend, and ask.

- Git: one branch per task; `git status` first, and stage only the files
  the task touched (`sandbox/` is the user's, untracked: leave it); commit
  messages start with `[Area]`; **ask the user before merging into `main`
  (`--no-ff`) and before pushing** to `origin`; no pull requests. `git
  merge -F` does not read the message from standard input: write it to a
  file.

- Another agent may be working in the main checkout. Then work in a git
  worktree instead: `git worktree add -b <branch> .claude/worktrees/<branch>
  main` (the folder is excluded in `.git/info/exclude`), and remove it once
  merged. The editable install imports the main checkout's `src`, so in a
  worktree run everything with `PYTHONPATH=src`, and the notebooks with the
  worktree's `src` as an absolute path (their kernel runs from
  `doc/notebooks`); check with `python -c "import grasp; print(grasp.__file__)"`.

- The shell is zsh: an unquoted variable holding several words is one
  argument, not several.

- Regenerating the test truths (`tests/data/make_test_data.py`, about 30
  minutes) needs the C3K HDF5 file and the NIRSpec FITS tables listed in
  `tests/data/README.md`; nothing planned needs it.

**What is left** is in `TODO.md`. In the order recommended: the manual's
read for consistency and its pedagogical form; then the open questions. Ask
before building anything under "Not requested yet".

## 1. The core idea: one pipeline for every kernel

Every smoothing operation is

```text
f_out(λ) = ∫ K(λ, λ') f(λ') dλ'
```

For each kernel family there is a coordinate `x(λ)` in which `K` depends only
on `x − x'`. On a grid uniform in `x`, smoothing is a convolution, a single
multiply in Fourier space, `F_out(ν) = H(ν) · F(ν)`.

| Kernel family | Working coordinate `x` | Examples |
| --- | --- | --- |
| Constant in velocity | `c ln λ` (km/s) | σ_v, rotation, macroturbulence, constant-R LSF |
| Constant in wavelength | `λ` (Å) | constant-Å LSFs, linear pixels |
| Varying with λ | none: applied directly, by banded sums | DESI, NIRSpec, any LSF with σ(λ) |

Kernels that share a coordinate combine by multiplying their transfer
functions before any transform, `H = Π H_i`, so one FFT applies all of them.
An instrument whose width varies with λ needs a second pass.

## 2. Design decisions

The labels D1–D12 are cited from the code, so keep them stable.

### D1. Description objects for the input and the output

The input and the output are each described by one of two classes, which
say what each value is and what lies between the values:

- `Samples(wave, reading=...)`: point values at wavelengths `wave`. As an
  input, `reading` says what lies between them: `"bandlimited"` (the
  default; the sinc interpolant, which needs a uniform lattice in the
  working coordinate), `"cubic"` (the interpolating cubic spline) or
  `"linear"` (straight lines).

- `Pixels(edges, reading=...)`: averages over the pixels between `edges`.
  As an input, `reading` is `"constant"` (the default; the spectrum is flat
  within each pixel, a histogram) or `"bandlimited"` (a band-limited
  spectrum whose pixel averages are the values; lattice only).

An input may also carry its own resolution (`sigma_v`, km/s, or
`sigma_lambda`, Å) and `snap` (samples near a lattice). An input stitched
from segments of different resolution is `Stitched([Samples, ...])`. As an
output, `Samples(wave)` asks for point values of the smoothed spectrum and
`Pixels(edges)` for its averages over the pixels, as a detector measures
them; outputs take no reading or resolution.

The user chose this interface (2026-12-23) over smooth's flat keywords, so
that every assumption is visible where the `Smoother` is built.

### D2. The instrument: an LSF or a PRF, never a bare width

- `LSF(sigma_v=...)`: a line-spread function of constant velocity width,
  before the pixels; it joins the velocity kernels' product (one FFT).

- `LSF(sigma_lambda=...)`: an LSF whose dispersion in Å may vary with λ;
  applied after the FFT by banded sums, averaged over the output pixels or
  taken at the output samples.

- `PRF(sigma_lambda=...)`: a pixel response function, which already
  includes the pixel (the analog of imaging's effective PSF); taken at each
  output pixel's midpoint in λ with no further average. Pixels output only.

Either may be a Gaussian or any kernel K convolved with one, `K ⊗ G`, with
K given by its transfer function and reach. LSFs and PRFs in λ take the
convention `centered="output"` (default; keeps constants) or `"input"`
(conserves flux; how a spectrograph spreads light). A Gaussian in ln λ and
one in λ at the same R are different kernels (1.3e-4 apart at R = 500 on
native C3K; smooth), so the coordinate is the user's choice, never inferred.

### D3. Static plan, traced parameters

JAX needs static shapes. A plan is built from concrete numbers and fixes
every array shape. Its call is pure JAX: jit, grad and vmap friendly.

| Traced (differentiable) | Static (fixed in the plan) |
| --- | --- |
| flux | wavelengths, pixel edges |
| σ_v, h₃, h₄, v sin i, ε, ζ | the instrument (LSF, PRF) |
| redshift z | the input's resolution |
| sampled-kernel values | the readings, the knobs |

The `Smoother` takes bounds on the traced parameters (`bounds=`), which set
the plan's reach and redshift range, and returns NaN outside them.

### D4. Readings as transfer functions

Every linear reading of uniform samples is the samples convolved with some
function φ, so in Fourier space it is the samples' transform times φ's
transform Φ(ν). With `x = ν h` (cycles per sample):

| reading | Φ(x) |
| --- | --- |
| `"linear"` | sinc²(x) |
| `"cubic"` | sinc⁴(x) / (2/3 + cos(2πx)/3) |
| `"bandlimited"` | 1 for \|x\| < 1/2, else 0 |
| pixels, `"constant"` | sinc(x) |
| pixels, `"bandlimited"` | 1/sinc(x) for \|x\| < 1/2, else 0 |

- **On a lattice** (samples, or pixel centers, uniform in the working
  coordinate, exactly or within `LATTICE_TOL` when snapped):
  band-limited readings use the lattice as the working grid. The others put
  the samples on a grid `OVERSAMPLE_IN = 4` times finer, zeros between,
  and multiply by Φ, exact up to that grid's Nyquist frequency.

- **Off a lattice**: band-limited readings are refused. The others are
  piecewise polynomials (degree 0, 1 or 3) whose Fourier coefficients are
  taken exactly by spreading, a type-1 NUFFT in grasp's own code
  (`grasp.spreading`; smooth Phase 6 for degree 1). The cubic reading off a
  lattice is the natural cubic spline, solved in each call.

- **Margins.** The band-limited readings taper the window's ends over
  `TAPER = 16` samples; the cubic reading reads `CUBIC_MARGIN = 24` samples
  beyond the reach, where its cardinal spline has decayed below 1e-13.

- **Sampled kernels** take the same readings (`kernels.sampled_transfer`).

### D5. Order of operations and redshift

1. Read the rest-frame input onto a grid uniform in the working coordinate
   (D4).
2. Redshift: in ln λ a shift by `c ln(1+z)`, an integer slice plus a phase
   ramp (exact for the band-limited working grid, smooth in z); off a
   lattice, the whole shift is a phase ramp on a box fixed in the rest
   frame.
3. Remove the straight line through the window's ends; restore it after,
   shifted by the kernels' mean (`mean=`).
4. Multiply by the kernels' transfer functions: σ_v (or the Gauss-Hermite
   series), rotation, macroturbulence, a velocity LSF, a fused pixel.
5. An LSF or PRF in λ: banded sums on the working grid (D7).
6. Output: point values, interpolated from an upsampled grid (D6); or pixel
   averages, fused as `sinc(νΔ)` when the pixels have one width in the
   working coordinate, else integrated exactly over each pixel (segment
   sums).

### D6. Output interpolation: an accuracy knob

The smoothed spectrum is held as a band-limited function on the working
grid. Values at the outputs come from a finer grid, by `interpolation=`:

- `"bandlimited"`: the exact value, by a type-2 NUFFT (Kaiser-Bessel
  interpolation from a grid twice as fine as the working grid, ~1e-11);
  `upsample` does not apply. The default for band-limited readings, where
  it is also the fastest (the user, 2026-12-29).
- `"cubic"`: the cubic B-spline from a grid of step `h/X` (`upsample=X`, a
  power of two, 4 by default), prefiltered in Fourier space; error at most
  `(5/128)(δ/σ)⁴` of a feature's depth for a step δ. The default for the
  other readings, whose working grid is already `h/4`.
- `"linear"`: from the same grid, about `δ²/(8σ²)`.

Every interpolant is a Fourier-space prefilter followed by static taps. The
straight line removed in step 3 is added at each output exactly.

### D7. LSFs that vary with λ: banded sums

An LSF or PRF in λ is applied by static weights on the FFT pass's working
grid, which is band-limited: a trapezoid sum, exact once its Gaussian factor
spans `MIN_SIGMA = 1.5` grid steps (the handoff grid is upsampled exactly
where it does not), and a Gauss-Legendre average over each pixel. Dense
outputs (more than `knots_per_sigma = 8` per σ) are interpolated from sums
at knots by a cubic spline; the knots reach `KNOT_MARGIN = 4` knot intervals
past the end outputs, as far as the input covers. The input's resolution is
subtracted from the Gaussian factor in quadrature, in Å, in the observed
frame. The static warp
`x = ∫ dλ/σ` stays deferred (dev-history).

### D8. Edges, wraparound and ringing

Plans refuse inputs that do not cover the outputs plus the reach (and the
reading's margin) at every z; there is no edge mask. The detrended window
is zero-padded, so nothing wraps. The exception is a kernel whose wings
fall as `t⁻²` (the diffraction kernels, the Lorentzian): some of its light
lies beyond any reach, and there the straight line through the window's
ends stands in for the input beyond it, and the window's ends wrap onto
each other at the FFT's period (§5, Reach). Bare top-hat, rotation and
macroturbulence kernels ring on unresolved features; any Gaussian factor of
σ ≥ 0.5 input pixels removes it.

### D9. Precision

float64 only. The library never sets `jax_enable_x64`; plans raise if it is
off; `tests/conftest.py` sets it. Grids are built in NumPy float64.

### D10. The reference is the ground truth

`grasp.reference` is a slow NumPy implementation: exact integrals of the
piecewise-linear and piecewise-constant readings against closed-form kernel
antiderivatives, and band-limited and cubic readings evaluated on a fine
grid. It made the test truths in `tests/data`.

### D11. Resolution conventions

`R = λ/FWHM`; widths are dispersions σ unless named `fwhm`; exact constants
(`CKMS = 299792.458`, `SIGMA_TO_FWHM = 2√(2 ln 2)`).

### D12. Dependencies

Runtime: numpy, scipy, jax (0.12 or later, for `jax.scipy.special.wofz`,
which `kernels.slit_transfer` needs; 0.10 lacks it). Development
(`environment.yml`, env `grasp`):
pytest, ipython, jupyterlab, nbconvert, matplotlib (notebooks only), h5py
and astropy (`tests/data/make_test_data.py` only).

### D13. A-priori error bounds

`Smoother.accuracy(**params)` bounds the errors a plan makes, and
`summary()` prints them (`grasp.accuracy`; doc/accuracy.md, An a-priori
estimate). Each is `2 ∫ |V Φ H| E dν`: the reference line's values'
transform V, the reading Φ, the kernels' product H, and the step's error
factor E (the cut-off above the working grid's Nyquist frequency; the
output interpolation, `2(1 − T)`; banded sums' aliases; the knots). The
reference line is the narrowest the input can hold, of unit depth: its own
resolution, else one sample. By default the kernels are the worst case the
bounds allow, σ_v at its smallest and no others, since any kernel of
positive profile and unit area only lowers the bounds; the call's
parameters evaluate them elsewhere. Measured, the bounds are within
1.04–1.8 times the errors; where the input does not reach far enough for
the knots' margin, the end outputs may exceed them, up to 10 times, and
`summary()` says so.

## 3. Layout

```text
src/grasp/
  resolution.py   constants, sigma_from_R, subtract_quadrature
  kernels.py      profiles and transfer functions; sampled kernels
  readings.py     the readings' transfer functions and margins (D4)
  grids.py        coordinates, lattices, FFT lengths, output checks
  spreading.py    Kaiser-Bessel spreading and interpolation (NUFFT types 1 and 2)
  sampling.py     Samples, Pixels, Stitched (D1)
  instrument.py   LSF, PRF (D2)
  fft.py          FFTPlan: readings, redshift, kernels, output interpolation
  pixels.py       PixelPlan: fused pixels, segment sums, point samples
  accuracy.py     a-priori error bounds in Fourier space (D13)
  direct.py       BandedPlan: LSFs and PRFs in λ (D7)
  stitched.py     StitchedPlan: one spectrum per segment
  smoother.py     Smoother: named kernels and bounds, plan by rule, jitted call
  reference.py    NumPy reference (D10)
tests/            one test file per module, end-to-end cases, timing
doc/              the manual, figures and notebooks; see doc/README.md
```

## 4. Phases

### Phase 1: port and interface (done, 2026-12-23)

Ported smooth's engine; added the cubic and pixel readings (D4), with the
static sawtooth that keeps the pixel reading exact under the restored line,
the band-limited output interpolation (D6) and the masked-fiber kernel;
built the description objects and the `Smoother` on them; ported the tests
(three subagents, one module group each, each measuring every asserted value
under both packages) and added tests of the new readings, the objects and
the manual's examples. Differences from smooth: `doc/port.md`.

### Phase 2: the manual (nearly done)

The documentation rewritten as a pedagogical manual for astronomers, with
figures made by notebooks kept as `# %%` scripts (`doc/notebooks/`,
`make_notebook.py`): an overview of the physical chain, a glossary, sampling
and the readings, kernels, the LSF and the PRF, usage for common input and
output cases (run by `tests/test_docs.py`), methods, accuracy and the knobs.
The few numbers the manual first quoted from the prototype were re-measured
on grasp (`notebooks/sampling.ipynb`), and the knobs timed
(`notebooks/accuracy.ipynb`). Left: `TODO.md`, Manual.

### Phase 3: speed and accuracy reports

- **Timing benchmarks** (done, 2026-12-29): `tests/test_timing.py`
  (`pytest -m timing`), smooth's grid of cases on the new interface, with
  the new readings and output evaluations; one full run (14.5 minutes on a
  10-core CPU) in `doc/benchmarks.md`. sedpy (`astro-sedpy`, a
  development-only dependency) is timed for scale. Found while running
  them: the pixel reading's sawtooth took 4 s to build at 10⁶ by
  spreading, now in closed form on a lattice (0.23 s).
- **Faster builds** (done, 2026-12-29), with the same weights to rounding
  or closer to exact: segment sums of the exact evaluation from the
  window's tabulated moments (3.0 → 0.41 s at 10⁶), spreading's moments
  once per piece end (4.1–5.0 → 1.3–2.0 s), banded sums on Gauss-Legendre
  sub-intervals of one σ and by Horner's rule over frequencies (Gaussian
  LSF 2.0 → 1.4 s, PRF 7.3 → 1.4 s); the calls are unchanged.
- **A-priori error bounds** (done, 2026-12-29): D13.
- **Left:** a GPU run (`TODO.md`).

## 5. Decisions

- **Package:** import name `grasp`, distribution `grasp-spec`.
- **Interface** (the user, 2026-12-23): description objects (D1).
- **sedpy drop-in** (`smoothspec`): not ported for now (the user,
  2026-12-23); add as `grasp.compat` if prospector needs it.
- **Environment** (the user, 2026-12-23): a new mamba env `grasp`, cloned
  from `smooth`, with `grasp-spec` installed in editable mode from this repo.
- **Git:** this repository starts a fresh history (the user, 2026-12-23);
  branches are merged locally with `--no-ff` and pushed, with no pull
  requests (the user, 2026-12-29).
- **Readings:** all of D4 are offered, under the README's rule that
  alternatives are kept as user-selectable options with recommended
  defaults. smooth had declined the cubic reading as no better than the
  band-limited one where that applies; it is offered here because it also
  works off a lattice, between the linear and band-limited readings.
- **Test data:** smooth's `tests/data`, copied unchanged (every file under
  1 MB).
- **Default output interpolation** (the user, 2026-12-29): exact
  (`"bandlimited"`) for band-limited readings, the cubic from `h/4` for the
  others. Measured: for band-limited readings the exact evaluation is also
  faster than the cubic from `h/4`, 1.7–2.1 against 3.0–3.3 ms per call
  for point samples and fused pixels, 4.3 against 4.7 ms for segment sums,
  on 100,000 samples; for the other readings it would cost 1.6–2 times the
  cubic's (`doc/accuracy.md`).

- **A-priori error bounds** (the user, 2026-12-29): evaluated by default at
  the worst case the bounds allow, overridable by the call's parameters;
  quoted for the narrowest line the input can hold (its own resolution,
  else one sample wide).

- **Reach of kernels with `t⁻²` wings** (the user, 2026-12-29): keep H
  whole. The kernels give their ideal, band-limited transfer functions, and
  the reach, the user's `reach=`, sets only how much of the input each
  output reads: the FFT route applies H to the outputs ± the reach, the
  banded route uses `K ⊗ G` periodized over its band and normalized, and
  both keep flux. Measured against dropping the light beyond the reach and
  against truncating and renormalizing: 3–40 times more accurate after a
  continuum polynomial at 30 and 100 FWHM, and no new code
  (`doc/kernels.md`, The reach of kernels with t⁻² wings;
  `sandbox/diffraction-reach/`; `doc/dev-history.md`). The Lorentzian,
  measured after (2026-12-30), follows the same rule and ranks the options
  in the same order.

## 6. Open questions

The open questions, and the features not yet requested, are kept in
`TODO.md`.
