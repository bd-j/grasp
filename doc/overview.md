# Overview: smoothing model spectra

Comparing a model spectrum with an observed one requires bringing the model
to the resolution, the wavelength frame and the sampling of the data. Ideally
the model is always convolved to the data, and never the data to the model:
this is forward modeling. grasp is a Python package, built on JAX, that does
this smoothing for stellar and galaxy model spectra, differentiably, so that
fits can use gradients with respect to the kinematic parameters and the
redshift. It makes every assumption about the input and the output explicit,
and offers the alternatives as options, with recommended defaults and the
knobs that trade accuracy against speed.

This page describes the problem, the physical chain grasp models, and what
the user gives grasp. The rest of the manual is listed in [`README.md`](README.md).

## The problem

When comparing model galaxy spectra to observed spectra there are (at least)
three resolutions to consider. These are 1) the line-of-sight velocity
distribution (LOSVD) of the galaxy's stars, which broadens every line; 2) the
observed-frame line-spread function (LSF) of the instrument, which may vary
across the spectrum; and 3) the rest-frame resolution the model library
already has. On top of these come the redshift, which stretches the spectrum,
and the detector, which averages it over pixels that may undersample it.

So a model spectrum, given at a set of rest-frame wavelengths, must be
broadened in velocity, shifted to the observed frame, smoothed by the
instrument, with the library's own resolution removed, and averaged over the
detector's pixels:

![A model spectrum broadened by a velocity dispersion, redshifted, smoothed by
an instrument's LSF, and averaged over detector pixels](figures/chain.png)

*The chain, for native C3K's solar spectrum near Ca H and K (gray, top),
sampled at λ/Δλ = 300,000. Top: broadened by a velocity dispersion of
σ_v = 60 km/s, in the rest frame. Middle: shifted to z = 0.1, and smoothed by
an LSF of R = 2000 constant in velocity. Bottom: averaged over detector pixels
1.5 Å wide (yellow), about two per FWHM. Made by
[`notebooks/overview.ipynb`](notebooks/overview.ipynb).*

In math, each output pixel p, covering observed wavelengths `[a_p, b_p]`, is

```text
out_p = (1/Δ_p) ∫_{a_p}^{b_p} dλ ∫ L(λ, λ′) ∫ V(λ′/(1+z), λ_r) f(λ_r) dλ_r dλ′,
```

where `f(λ_r)` is the model in the rest frame, V the kernel of the LOSVD (and
of any other broadening in the rest frame, such as a star's rotation), z the
redshift, L the instrument's LSF less the model's own resolution, and
`Δ_p = b_p − a_p`. Each step is a convolution in some coordinate: the LOSVD in
`ln λ`, where it has constant width; the redshift a shift in `ln λ`; the LSF in
λ, or in `ln λ` if its resolving power is constant; and the pixel, a top-hat in
λ. grasp combines the steps that share a coordinate into one multiplication in
Fourier space, so one FFT applies all of them, and applies an LSF whose width
varies with λ directly, with weights computed once ([`methods.md`](methods.md)).

## What the user gives grasp

The model is given as numbers at a set of wavelengths, and the result is
wanted as numbers at another. Neither says what lies between the numbers,
but smoothing needs it, and when features span only a few samples the
assumption dominates the answer. So grasp asks for it, together with
everything else that stays fixed, in a few objects:

```python
import jax
jax.config.update("jax_enable_x64", True)
import grasp
from grasp import LSF, Pixels, Samples, Smoother, sigma_from_R

smoother = Smoother(
    Samples(wave_rest, reading="bandlimited",            # the input, rest frame
            sigma_v=sigma_from_R(10_000)),               #   and its own resolution
    Pixels(edges_obs),                                   # the output: detector pixels
    lsf=LSF(sigma_lambda=desi_sigma),                    # the instrument, before its pixels
    bounds=dict(sigma_v=500.0, z=(0.0, 1.0)),            # what will vary, and how far
)
flux_obs = smoother(flux_rest, sigma_v=150.0, z=0.4)    # jitted, differentiable
print(smoother.summary())                                # every assumption, in words
```

- **The input** is `Samples` (point values at wavelengths) or `Pixels`
  (averages over pixels between edges), with a reading: what lies between
  the values. Band-limited, the sinc interpolant, is the default, and the
  most accurate for model spectra computed on a uniform grid; a cubic spline,
  straight lines, or flat pixels are the alternatives. The input also carries
  its own resolution, which grasp removes. See [`sampling.md`](sampling.md).

- **The output** is `Samples` (point values of the smoothed spectrum) or
  `Pixels` (its averages over each pixel, as a detector measures them).

- **The instrument** is an `LSF`, the profile before the detector's pixels,
  or a `PRF`, a pixel response function, which already includes them; its
  width is constant in velocity (`sigma_v`, one FFT with the other kernels) or
  a function of wavelength (`sigma_lambda`). See
  [`lsf_and_prf.md`](lsf_and_prf.md).

- **The kernels** are named by the bounds of their parameters, which may
  change from call to call: a velocity dispersion `sigma_v`, Gauss-Hermite
  moments `h3` and `h4`, rotation `vsini` with limb darkening `epsilon`,
  macroturbulence `zeta`, and the redshift `z`. See [`kernels.md`](kernels.md).

A `Smoother` is built once, from these, and then called many times, as in a
fit or a sampler. Building it fixes every array shape, which JAX needs; the
call is then compiled once and is differentiable in the flux and every
bounded parameter, and maps over batches of spectra or parameters with
`jax.vmap`. Outside its bounds a call returns NaN, so that a fit that strays
there fails loudly rather than silently. `smoother.summary()` states what
the plan assumes and does, and bounds its errors
([`accuracy.md`](accuracy.md), An a-priori estimate), for example:

```text
Input (rest frame):
  18233 point values, 3830.01–4069.99 Å; between them: band-limited (sinc
  interpolant); on a ln λ lattice, h = 0.99931 km/s; no resolution of its own
Output (observed frame):
  51 pixel averages (∫ f dλ / Δλ), 4312–4388.5 Å
Instrument:
  LSF before the pixels, Gaussian σ = 63.655 km/s constant in velocity; joins
  the kernels' FFT
Kernels (traced, with their bounds):
  sigma_v: 200.0
  z: (0.09, 0.11)
Method:
  one FFT in velocity (ln λ), working grid 0.9993 km/s, reach 1679 km/s
  (pixels.PixelPlan)
  pixels: integrated over each pixel (segment sums)
  outputs evaluated exactly (band-limited, by Kaiser-Bessel interpolation)
Accuracy (a-priori bounds, as fractions of the reference line's depth;
Smoother.accuracy):
  the worst case in the bounds (sigma_v = 0), on a single value one sample
  wide (h = 0.9993 km/s), of unit depth
  cut-off (ringing) 0.0e+00, output evaluation 3.0e-11: at most 3.0e-11
```

Common cases are worked through in [`usage.md`](usage.md).

## Assumptions

grasp assumes throughout that:

- **the input is a noiseless model.** Smoothing an observed spectrum is
  possible, but its noise would be correlated by the smoothing, and grasp
  does nothing about that;

- **the input is in the rest frame,** and the output and the instrument in
  the observed frame. grasp maps wavelengths; scaling flux densities by
  `(1 + z)` is the user's;

- **the input covers what the outputs need:** each output's kernels, out to
  where they are negligible, at every redshift within the bounds. grasp
  refuses an input that does not, and says which wavelengths are missing,
  rather than returning values affected by the input's ends;

- **every kernel has unit area,** and moves flux but keeps it;

- **resolutions combine in quadrature,** which is exact for Gaussians. The
  input's own resolution is removed only from Gaussian kernels, or from the
  Gaussian factor of the instrument;

- **64-bit floats.** grasp requires `jax_enable_x64`, and never sets it
  itself.

## Accuracy and speed

grasp's results are checked against a slow, brute-force reference
implementation (`grasp.reference`), against closed forms, and against test
spectra built from the C3K library smoothed to the LSFs and pixels of real
instruments (MILES, NGSL, XSL, UVES, DESI and NIRSpec). With its defaults it
matches those truths to ≤ 2e-5 of the local flux, and most to a few times
1e-6. The knobs that trade accuracy against speed, and what each costs and
buys, are in [`accuracy.md`](accuracy.md).
