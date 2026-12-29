# Benchmarks: what each method costs

grasp offers several ways to smooth a spectrum ([`methods.md`](methods.md)),
and they cost differently as the input grows, the kernel widens and the
outputs crowd. This page describes the timing benchmarks,
`tests/test_timing.py`, and what they measured on one CPU. What each
setting buys in accuracy is in [`accuracy.md`](accuracy.md).

## Terms

- **Sample:** one of the input's wavelengths. Widths and pixels below are
  counted in input samples, the step `h` of the input's lattice in ln λ
  ([`glossary.md`](glossary.md)).

- **`N_in`:** the number of input samples. **`N_out`:** the number of
  outputs, pixels or point samples.

- **`w`:** the kernel's width, a Gaussian dispersion σ in samples.

- **Typical and dense outputs:** typical pixels are `0.94 w` samples wide,
  2.5 per FWHM of a Gaussian of σ = `w`, as observed spectra are sampled;
  dense ones are one sample wide, as a smoothed spectrum kept on the input's
  grid is.

- **Build:** constructing a plan, in NumPy, once. **Compile:** `jax.jit`
  tracing and compiling the call, once per plan, measured as the first call
  less the fastest. **Forward:** one call, once compiled. **Gradient:** the
  value and gradient of the outputs' sum of squares in the flux and σ_v, one
  call. **Batch:** one call of `jax.vmap` over the flux and σ_v, for 16 or
  128 spectra.

- **Output evaluation:** how the outputs are evaluated from the smoothed
  spectrum ([`methods.md`](methods.md), step 4): exactly, the default for
  band-limited inputs, from a grid twice as fine as the working grid; or by
  the cubic B-spline or linearly from a grid of step `h/X`, written
  `cubic4` for the cubic from `h/4`.

- **Banded weights:** the static weights of a banded plan, about
  `16 σ/Δx` per output, with Δx the step of the grid it reads
  ([`lsf_and_prf.md`](lsf_and_prf.md)).

All times are wall-clock milliseconds, the fastest of at least 3 runs.

## Running them

```sh
pytest -m timing                      # every case: about 15 minutes on a 10-core CPU
pytest -m timing -k "banded and N1e5" # a subset
pytest -m timing -s                   # and print a summary table
```

Each case's record goes into `tests/timing_results/<host>-<platform>.json`,
replacing the record with the same id, so a subset updates the file. The
file is not committed: costs depend on the machine. A record holds the case,
`N_out`, the sizes that set its cost (the FFT's length, the upsampled grid,
the output evaluation, the banded, segment-sum or spreading weights, the
handoff factor, the knots), each cost's fastest and median time and its
number of runs, and the date.

## The cases

**Inputs.** Synthetic: `N_in` ∈ {10⁴, 10⁵, 10⁶} samples uniform in ln λ
over 4000–8000 Å, with white noise for the flux; the cost does not depend on
the content. The range is a factor 2 in λ, so an LSF of constant width in Å
changes its width in samples by only a factor 2 across it. For the readings
off a lattice, the same samples, or the pixel edges, are each moved by up to
±0.3 of their spacing, at random.

**Widths:** `w` ∈ {2, 20, 200, 2000} samples.

**Outputs.** Typical or dense, over the input less `15 w + 40` samples at
each end, which holds every method's reach, so all the methods of one case
share their outputs. Point samples are at the pixels' centers.

**Methods.** Each plan is called through `jax.jit`, with a traced Gaussian
σ_v whose transfer function is computed inside the call. The input is read
as band-limited, and the outputs evaluated exactly, unless named:

| Case | Plan | Outputs | σ_v |
| --- | --- | --- | --- |
| `fft_sample` | `PixelPlan`, the bare `FFTPlan` | point samples | `w` |
| `pixel_fused` | `PixelPlan`, the pixel's top-hat fused into the FFT | pixels uniform in ln λ | `w` |
| `pixel_segments` | `PixelPlan`, segment sums | as many pixels, uniform in λ | `w` |
| `banded_lsf_const` | `BandedPlan`, a Gaussian `LSF` of constant width in Å | pixels uniform in ln λ | `w/4` |
| `banded_lsf_var` | `BandedPlan`, a Gaussian `LSF` with σ ∝ λ² | pixels uniform in ln λ | `w/4` |
| `banded_lsf_var_sample` | as `banded_lsf_var` | point samples | `w/4` |
| `banded_response_const` | `BandedPlan`, a `PRF`, G ⊗ the pixel's top-hat, G of constant width in Å | pixels uniform in ln λ | `w/4` |
| `banded_response_var` | as `banded_response_const`, G with σ ∝ λ² | pixels uniform in ln λ | `w/4` |
| `fft_linear`, `fft_cubic` | `PixelPlan`, the input read as straight lines or the cubic spline, on its lattice (`w` = 20 only) | point samples | `w` |
| `fft_linear_off`, `fft_cubic_off` | as above, on the moved samples: by spreading | point samples | `w` |
| `fft_pixels`, `fft_pixels_off` | `PixelPlan`, the input as pixel averages read flat, on its lattice and on moved edges | point samples | `w` |
| `fft_pixels_bandlimited` | `PixelPlan`, pixel averages read as band-limited | point samples | `w` |

The banded profiles are `w` samples wide at the outputs' middle; constant in
Å, a width falls by a factor 2 in samples across the input, and ∝ λ² it
rises by 2. A Gaussian LSF's weights are in closed form; a PRF's come from
inverting its transfer function, as any `K ⊗ G` does. The banded plans trace
a σ_v of `w/4`, for a first pass to compute.

At `w` = 20 and typical outputs, a `Smoother` builds the same plans
(`smoother_*`), to show what it adds; the FFT's outputs are also timed with
the cubic from `h/4`, `h/8` and `h/2`, and linear from `h/32`; and sedpy's
`smoothspec` is timed for scale, by FFT (`fftsmooth=True`) and directly, at
the pixels' centers: `"vel"` with σ = `w` samples, and `"lsf"` with the
varying LSF.

**Skipped**, with the reason recorded (77 of 417 cases):

- outputs that would cover less than a quarter of the input (`w` = 2000 at
  10⁴);
- more than 10⁸ banded or segment-sum weights, estimated;
- batches of more than 2×10⁶ samples in all;
- sedpy's direct methods beyond `N_out × N_in` = 5×10⁷.

## Results on a CPU

Apple silicon, 10 cores, 32 GB; macOS, JAX 0.12, NumPy 2.5, sedpy 0.4.1.
One full run of 14.5 minutes, on 2026-12-29; the cases of pixel averages
read flat were re-timed after their build was made cheaper (below), and so,
later that day, were the cases whose builds were made faster after it
(segment sums, spreading off a lattice and banded sums; 195 cases, 8.3
minutes; What follows). Their calls did not change, and the tables keep
the full run's. Between runs, jitted calls agree within a few percent.

### The FFT path, banded sums and segment sums

Forward and gradient, typical outputs, `w` = 20:

| Case | forward, 10⁴ | 10⁵ | 10⁶ | gradient, 10⁴ | 10⁵ | 10⁶ |
| --- | --- | --- | --- | --- | --- | --- |
| `fft_sample` | 0.137 | 1.58 | 20.6 | 0.273 | 3.58 | 42.7 |
| `pixel_fused` | 0.135 | 1.64 | 20.5 | 0.255 | 3.46 | 42.7 |
| `pixel_segments` | 0.242 | 2.47 | 29.1 | 0.366 | 4.34 | 51.0 |
| `banded_lsf_const` | 0.706 | 7.53 | 77.9 | 0.897 | 9.77 | 103 |
| `banded_lsf_var` | 0.680 | 7.48 | 76.8 | 0.862 | 9.72 | 102 |
| `banded_lsf_var_sample` | 0.646 | 7.09 | 74.3 | 0.842 | 9.27 | 98.2 |
| `banded_response_const` | 0.681 | 7.48 | 76.5 | 0.879 | 9.63 | 99.1 |
| `banded_response_var` | 0.678 | 7.47 | 77.4 | 0.889 | 9.64 | 101 |

- **An FFT call costs about 20 ns per input sample** (10 ns per point of its
  grid, twice as fine as the input), whatever the kernel's width and however
  many outputs there are; fused pixels cost nothing more.

- **Segment sums cost 1.4–1.8 times a sampled FFT call.**

- **For kernels of constant width, the FFT path is 3.6–5 times faster than
  banded sums**, which are therefore for LSFs that vary with λ. A banded call
  costs about 4.2 ns per weight, the first pass included, the same for an
  LSF or a PRF, constant or varying, as samples or pixels.

- **A gradient costs about 2 forward calls by FFT, and 1.3 banded.**

### Output evaluation

The FFT's outputs at `w` = 20, typical outputs, by output evaluation: exact
(the default here), the cubic B-spline from `h/4` (the default for other
readings), linear from `h/32`, and the cubic from `h/8` and `h/2`:

| Case | `N_in` | exact | cubic4 | linear32 | cubic8 | cubic2 |
| --- | --- | --- | --- | --- | --- | --- |
| `fft_sample` | 10⁴ | 0.137 | 0.214 | 1.56 | 0.367 | 0.132 |
| `fft_sample` | 10⁵ | 1.58 | 2.78 | 20.6 | 5.16 | 1.55 |
| `fft_sample` | 10⁶ | 20.6 | 34.4 | 255 | 65.7 | 19.6 |
| `pixel_fused` | 10⁶ | 20.5 | 35.7 | 256 | 64.5 | 20.2 |
| `pixel_segments` | 10⁶ | 29.1 | 49.8 | 375 | 95.9 | 27.4 |
| `fft_sample`, gradient | 10⁶ | 42.7 | 69.3 | 516 | 128 | 43.0 |
| `pixel_segments`, gradient | 10⁶ | 51.0 | 85.7 | 680 | 160 | 49.2 |
| `pixel_segments`, build | 10⁶ | 411 | 852 | 3312 | 1779 | 442 |

- **The exact evaluation is as fast as the cubic from `h/2`,** whose error is
  about 5e-5 of a narrow line's depth ([`accuracy.md`](accuracy.md)), and
  1.7 times faster than the cubic from `h/4`: its grid is twice as fine as
  the working grid, where the cubic's is four times.

- **Linear interpolation from `h/32`** costs 12 times the exact evaluation,
  and is less accurate than the cubic from `h/4`.

- **Segment sums of the exact evaluation build fastest** of the settings
  timed: 0.41 s at 10⁶, against 0.44 s for the cubic from `h/2` and 0.85 s
  for the cubic from `h/4`. Each node's Kaiser-Bessel window is integrated over
  each pixel from its tabulated moments, one weight per pixel and node
  (by 4 Gauss-Legendre points per grid step, merged per pixel and node, it
  took 3.0 s). It has a third fewer weights than the cubic's, and its calls
  are faster. Building is once per plan.

- **Dense outputs** cost little more: at 10⁶, 30.4 ms exact, against 37.1 ms
  by the cubic from `h/4`.

### The readings

The input's readings at `w` = 20, typical outputs, point samples:

| Case | forward, 10⁴ | 10⁵ | 10⁶ | gradient, 10⁶ | build, 10⁴ | 10⁵ | 10⁶ | compile, 10⁶ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fft_sample` (band-limited) | 0.137 | 1.58 | 20.6 | 42.7 | 0.91 | 6.1 | 56 | 111 |
| `fft_linear` | 0.345 | 4.78 | 54.8 | 118 | 64 | 60 | 89 | 189 |
| `fft_cubic` | 0.344 | 4.33 | 54.1 | 115 | 83 | 140 | 156 | 208 |
| `fft_pixels` | 0.346 | 4.41 | 55.4 | 122 | 45 | 57 | 230 | 270 |
| `fft_pixels_bandlimited` | 0.136 | 1.62 | 20.6 | 43.3 | 0.99 | 8.1 | 70 | 96 |
| `fft_linear_off` | 0.651 | 8.40 | 100 | 217 | 12 | 95 | 1288 | 744 |
| `fft_cubic_off` | 0.821 | 10.1 | 114 | 260 | 30 | 233 | 2037 | 1213 |
| `fft_pixels_off` | 0.628 | 8.00 | 105 | 199 | 16 | 229 | 1736 | 680 |

- **The band-limited readings are the fastest,** of point values or of pixel
  averages alike: their working grid is the input's lattice.

- **The other readings on a lattice cost 2.5–3 times as much,** on a working
  grid 4 times finer than the input, with the output evaluated by the cubic
  from `h/4`, their default.

- **Off a lattice, spreading doubles the call again,** and takes 1.3–2.0 s
  to build at 10⁶: the weights come from the spreading window's tabulated
  moments for each piece and node, about 52 per sample for straight lines,
  104 for the cubic spline, which also solves a tridiagonal system in each
  call. (Computing the window's moments at each piece's ends once, and
  only the powers each reading needs, cut the build from 4.1–5.0 s.)

- **The pixel reading's line correction** (the restored line's staircase;
  [`methods.md`](methods.md)) is in closed form on a lattice: before it was,
  `fft_pixels` took 4.0 s to build at 10⁶, and `fft_pixels_off`, which needs
  spreading, 7.3 s.

### Dense outputs under an LSF: knots

Outputs under an LSF denser than `knots_per_sigma` = 8 per σ are
interpolated from banded sums at knots that many per σ: here the dense cases
at `w` ≥ 20, one output per sample. Forward calls:

| Case | `N_in` | `w` = 2 (each output) | 20 | 200 | 2000 |
| --- | --- | --- | --- | --- | --- |
| `banded_lsf_const` | 10⁴ | 2.50 | 4.85 | 1.88 | — |
| `banded_lsf_const` | 10⁵ | 26.0 | 48.2 | 44.7 | 19.3 |
| `banded_lsf_var_sample` | 10⁵ | 25.2 | 48.9 | 44.8 | 19.2 |
| `banded_lsf_const` | 10⁶ | 286 | skipped | skipped | skipped |

- **The cost does not grow with the width:** the knots are 8 per σ whatever
  σ is.

- **At 10⁶, the knots' weights,** about 1.3×10⁸, pass the benchmarks' limit
  of 10⁸, so those cases are skipped.

- **Building** takes 0.40 s at 10⁵, `w` = 20 (40,518 knots), against 0.54 s
  at `w` = 2, where each output is summed. A gradient costs 1.2 forward
  calls.

### Width and output density

Forward, `N_in` = 10⁵, by `w`:

| Case | outputs | `w` = 2 | 20 | 200 | 2000 |
| --- | --- | --- | --- | --- | --- |
| `fft_sample` | typical | 2.13 | 1.58 | 1.45 | 0.987 |
| `fft_sample` | dense | 2.52 | 2.58 | 2.78 | 1.50 |
| `pixel_segments` | typical | 4.55 | 2.47 | 2.10 | 1.29 |
| `pixel_segments` | dense | 6.47 | 6.51 | 6.20 | 3.06 |
| `banded_lsf_var` | typical | 14.7 | 7.48 | 6.96 | 3.02 |
| `banded_lsf_var` | dense | 25.6 | 48.1 | 44.8 | 19.3 |

- **The FFT path's cost does not depend on `w`, and little on the outputs'
  density.** It falls at `w` = 2000 only because the outputs then cover less
  of the input.

- **A banded output summed itself costs `16 σ/Δx` weights,** so its cost is
  about constant for typical outputs, which are fewer as `w` grows; dense
  ones come from knots. At `w` = 2 the handoff grid is upsampled ×2 (the LSF
  falls to 1.4 samples at one end, below `MIN_SIGMA` = 1.5).

- **For dense outputs the FFT path is 10–21 times faster** than banded sums
  (at 10⁴: 2.47, 4.44 and 1.87 ms banded at `w` = 2, 20 and 200, against
  0.191, 0.208 and 0.129 ms). At 10⁶ and `w` = 2: 151 ms (typical) and
  282 ms (dense) banded, against 25.5 and 29.8 ms.

### Building and compiling

Build, typical outputs:

| Case | `w` = 20, 10⁴ | 10⁵ | 10⁶ | `w` = 2, 10⁶ |
| --- | --- | --- | --- | --- |
| `fft_sample` | 0.91 | 6.1 | 56 | 218 |
| `pixel_fused` | 31 | 34 | 83 | 224 |
| `pixel_segments` | 3 | 26 | 411 | 1184 |
| `banded_lsf_var` | 25 | 147 | 1397 | 2843 |
| `banded_lsf_var_sample` | 5.9 | 56 | 441 | 1024 |
| `banded_response_var` | 114 | 287 | 1420 | 3274 |

- **Banded plans take 0.4–1.4 s to build at 10⁶.** What they cost is
  their exponentials: one per node and Gauss-Legendre point for a Gaussian
  LSF, 8 points per σ of pixel; and, for a PRF, whose weights come from
  inverting its transfer function, one complex one per node, the sum over
  frequencies following by Horner's rule. At 10⁶ and `w` = 20 that is 26 µs
  per pixel for a Gaussian LSF, 8 µs per point sample and 27 µs per PRF
  pixel; at `w` = 2000, whose bands are 100 times longer, 2.6 ms, 0.7 ms
  and 2.3 ms. (With 16 points per σ of pixel, and one complex exponential
  per node and frequency, they took 37 and 137 µs per pixel.)

- `pixel_fused` takes about 30 ms even at 10⁴: it computes its pixel's
  transfer function eagerly in JAX, whose first call for each array shape
  compiles. The benchmarks clear JAX's caches between cases, so each pays it.

- **Compile** (`w` = 20, typical): about 40 ms at 10⁴; at 10⁶, 0.11 s for a
  sampled FFT call, 0.09 s fused, 0.15 s for segment sums and 0.57 s banded.
  A gradient takes 1.2–2 times as long to compile.

### Batches

Per spectrum, `w` = 20, typical outputs:

| Case | single call, 10⁴ | batch of 16 | batch of 128 | single call, 10⁵ | batch of 16 |
| --- | --- | --- | --- | --- | --- |
| `fft_sample` | 0.137 | 0.043 | 0.035 | 1.58 | 0.64 |
| `pixel_segments` | 0.242 | 0.051 | 0.046 | 2.47 | 0.75 |
| `banded_lsf_var` | 0.680 | 0.127 | 0.122 | 7.48 | 1.49 |

`jax.vmap` spreads a batch over the CPU's cores: a spectrum costs 2.5–5.6
times less in a batch.

### The `Smoother` adds nothing measurable

A `Smoother` builds the same plans, with its checks and its kernels'
transfer functions inside the jitted call. Its forward calls match the
plans' within 9% at every size (`w` = 20, typical outputs), and its gradients
within 6% but for two cases at 10⁵ (17% and 28%, within the run-to-run
scatter of those cases).

### sedpy, for scale

sedpy's `smoothspec`, called eagerly, against a grasp plan built once, at the
typical outputs' centers, `w` = 20:

| Call | 10⁴ | 10⁵ | 10⁶ |
| --- | --- | --- | --- |
| grasp, Gaussian in velocity (`fft_sample`) | 0.137 | 1.58 | 20.6 |
| sedpy, `"vel"`, by FFT | 0.378 | 4.69 | 34.4 |
| sedpy, `"vel"`, direct | 47.2 | skipped | skipped |
| grasp, varying LSF, point samples (`banded_lsf_var_sample`) | 0.646 | 7.09 | 74.3 |
| sedpy, `"lsf"`, by FFT | 0.215 | 2.31 | 28.4 |
| sedpy, `"lsf"`, direct | 27.9 | skipped | skipped |

- **A grasp call is 1.7–3 times faster than sedpy's FFT** for a Gaussian in
  velocity, with its plan built once (56 ms at 10⁶); and it is exact for the
  input's band-limited reading, with no wraparound at the window's ends.

- **For an LSF that varies, sedpy's FFT is 2.6–3.1 times faster** than
  grasp's banded sums. It smooths on a grid warped to make the LSF of one
  width, which is approximate to first order in dσ/dλ; grasp's banded sums
  are exact for any variation ([`methods.md`](methods.md), Why not a warp).
  sedpy's direct sum is exact too, and 43 times slower than grasp at 10⁴.

## What follows

The builds the first run pointed to were made faster on 2026-12-29, with
the same weights to rounding, or closer to exact:

1. Segment sums of the exact evaluation, 7.4 times at 10⁶: the
   Kaiser-Bessel window is integrated over each pixel from its tabulated
   moments, as spreading does, instead of by Gauss-Legendre points. They
   now agree with adaptive quadrature to 1e-13, against 1e-8 before
   (`tests/test_pixels.py`).

2. Spreading off a lattice, 2–3 times: the window's cumulative moments are
   computed once for each piece's end and the nodes its window reaches,
   and only to the power each reading needs.

3. Banded sums, 1.5 times for a Gaussian LSF and 4–5 times for a PRF:
   Gauss-Legendre sub-intervals of one σ instead of half a σ (their error
   on a Gaussian is about 3e-17), and Horner's rule over the frequencies
   at which a K ⊗ G is inverted.

Left: the segment sums of the cubic and linear interpolants could take the
same route as the exact one, the B-spline's moments tabulated instead of
Gauss-Legendre points; they now build more slowly than it (0.85 s at 10⁶
for the cubic from `h/4`). A GPU run is left for when one is available.
