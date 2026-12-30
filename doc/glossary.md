# Conventions and glossary

This page fixes grasp's units and conventions, and defines the terms used
throughout the manual. Terms that grasp coins for itself are marked as such;
the others are used as astronomers use them, with the definition grasp holds
to stated where usage varies.

## Units and conventions

- **Wavelengths** are in Å, and grasp does not convert between air and
  vacuum.

- **Velocities** are in km/s, with `c = 299792.458` km/s
  (`grasp.CKMS`).

- **Widths are dispersions σ,** unless named `fwhm`. For a Gaussian,
  `FWHM = 2√(2 ln 2) σ ≈ 2.3548 σ` (`grasp.SIGMA_TO_FWHM`).

- **Resolving power** is `R = λ/FWHM`. `grasp.sigma_from_R(R)` gives the
  dispersion in km/s of a Gaussian of that resolving power. (sedpy's `"R"`
  meant λ/σ_λ; grasp's does not.)

- **Frames.** The input is in the rest frame; the outputs and the instrument
  are in the observed frame, `λ_obs = (1 + z) λ_rest`. grasp maps
  wavelengths only: scaling flux densities by `(1 + z)` is the user's.

- **Flux** can be any density. Pixel averages are taken over wavelength,
  `∫ f dλ / Δλ`, which is what a detector measures for `F_λ`.

- **Precision.** grasp requires 64-bit floats in JAX. Call
  `jax.config.update("jax_enable_x64", True)` before using it; grasp never
  changes the setting itself, and its plans raise an error if it is off. In
  32-bit floats, neighboring values of `ln λ` near 9000 Å are 9.5e-7 apart,
  about one sample at R = 300,000.

## Resolution and kernels

**Kernel.** The function a spectrum is convolved with to smooth it,
`f_out(λ) = ∫ K(λ, λ') f(λ') dλ'`. grasp's kernels have unit area, so they move
flux but keep it. A kernel whose shape depends only on `x − x'` in some
coordinate `x(λ)` is a convolution in that coordinate ([Working
coordinate](#grasps-own-terms)).

**Dispersion.** The standard deviation σ of a kernel or of a line's profile:
`σ² = ∫ t² K(t) dt` for a symmetric kernel of unit area. Widths add in
quadrature under convolution, `σ_total² = σ_1² + σ_2²`, for any shapes.
(Spectroscopists also use "dispersion" for the wavelength step per detector
pixel, dλ/dx; this manual calls that the pixel width.)

**Resolution.** How finely a spectrum distinguishes wavelengths: the width of
the profile a monochromatic line takes in it. grasp gives it as a dispersion,
in km/s for widths constant in velocity (`sigma_v`) or in Å
(`sigma_lambda`), or as a resolving power R for an instrument. A spectrum's
**own resolution** (its "input resolution") is the smoothing it already
carries, as a library smoothed to R = 3000 does; grasp subtracts it in
quadrature from the smoothing it applies, which is exact for Gaussians.

**Line-spread function (LSF).** The profile that light of one wavelength
takes on the detector, *before* the detector's pixels average it: the image
of the slit or fiber, blurred by the optics. Its width may vary with λ. See
[`lsf_and_prf.md`](lsf_and_prf.md).

**Pixel response function (PRF).** A pixel's value for monochromatic light,
as a function of the light's wavelength: the LSF averaged over the pixel.
It is the spectroscopic analog of imaging's effective PSF (Anderson & King
2000), and a row of a resolution matrix (Bolton & Schlegel 2010). See
[`lsf_and_prf.md`](lsf_and_prf.md).

**Line-of-sight velocity distribution (LOSVD).** The distribution of the
stars' velocities along the line of sight, which broadens a galaxy's
spectrum. grasp's kernels for it are a Gaussian of dispersion `σ_v`, and the
Gauss-Hermite series about it, with coefficients `h₃` (skewness) and `h₄`
(kurtosis) (van der Marel & Franx 1993). See [`kernels.md`](kernels.md).

**Rotation, `v sin i` and ε.** A rotating star's surface broadens its lines
by the projected equatorial velocity `v sin i`; the kernel is Gray's, with
linear limb darkening ε. **Macroturbulence, ζ.** Gray's radial-tangential
model of large-scale surface motions. See [`kernels.md`](kernels.md).

**Transfer function.** A kernel's Fourier transform, `H(ν) = ∫ K(t)
exp(−2πiνt) dt`, with `H(0) = 1` for unit area. Convolution is
multiplication of transforms, so kernels that share a coordinate combine by
multiplying their transfer functions.

**Output-centered and input-centered.** Two conventions for a kernel whose
width varies with wavelength. Output-centered: the output at λ sees the
spectrum through the kernel of the width at λ, centered on λ; constants are
kept exactly. Input-centered: light of wavelength λ′ is spread by the
kernel of the width at λ′, centered on λ′, as a spectrograph spreads it;
flux is conserved exactly. They differ at first order in dσ/dλ. See
[`lsf_and_prf.md`](lsf_and_prf.md).

## Sampling

**Sample, sample spacing h.** A value of a spectrum at one wavelength (a
point value), or over one pixel (a pixel average). The spacing `h` is the
distance between neighboring samples, in the working coordinate.

**Sampling rate.** How many samples span a feature or a resolution element,
usually given as samples (or pixels) per FWHM. Native C3K is sampled at
λ/Δλ = 300,000; a library at R = 3000 sampled at 2 samples per FWHM has
`h` = 50 km/s.

**Nyquist frequency.** `1/(2h)`, half a cycle per sample: the highest frequency
uniformly spaced samples can represent.

**Undersampled.** Sampled so coarsely that the samples cannot represent the
spectrum's structure: content lies above the Nyquist frequency. Note that 2
samples per FWHM is not the Nyquist limit for a Gaussian, which has content
at every frequency; a Gaussian line at 2 samples per FWHM keeps 2.8% of its
amplitude at the Nyquist frequency ([`sampling.md`](sampling.md)). Robertson (2017) shows
that most LSFs are aliased at this rate.

**Aliasing.** When a spectrum with content above the Nyquist frequency is
sampled, that content folds back onto lower frequencies: samples cannot tell
the frequency ν from `ν ± 1/h`. It cannot be undone once the spectrum is
sampled.

**Band-limited.** Having no content above some frequency. Point values of a
spectrum band-limited below their Nyquist frequency determine it exactly,
as its sinc interpolant.

**Pixel phase.** Where a feature falls within a pixel. Point samples of an
undersampled spectrum depend strongly on it; pixel averages much less.

## grasp's own terms

**Reading** (grasp's term). What a spectrum's values are taken to be, and what
lies between them: the band-limited, cubic-spline or linear reading of point
values, or the flat or band-limited reading of pixel averages. Every reading
of uniformly spaced values is a transfer function Φ applied to the values'
transform. See [`sampling.md`](sampling.md).

**Lattice** (grasp's term). Positions `x₀ + k h`, for integers k, uniform in
the working coordinate. Values within 0.01 h of a least-squares lattice count
as near one; `snap` says whether they are taken to lie on it. The
band-limited readings need values on a lattice.

**Working coordinate.** The coordinate in which a plan's kernels have
constant width, and in which it works on a uniform grid: `c ln λ` (km/s) for
kernels constant in velocity, such as σ_v, rotation, an LSF of constant R and
the redshift, which is a shift there; or λ (Å) for kernels constant in
wavelength.

**Working grid.** The uniform grid in the working coordinate on which a plan
holds the smoothed spectrum, as a band-limited function: the input's own
lattice for a band-limited reading, and 4 times finer for the others.

**Reach** (grasp's term). The half-width beyond which a kernel is negligible:
8σ for a Gaussian, `v sin i` for rotation. A plan's reach is that of the
product of its kernels, and sets how much input beyond each output it needs.
A plan refuses inputs that do not cover the outputs plus the reach, rather
than returning values affected by the input's ends. Kernels whose wings fall
as `t⁻²`, such as the diffraction kernels and the Lorentzian, have no such
half-width: their reach is the user's choice, set by a tolerance on the
light beyond it ([`kernels.md`](kernels.md), The reach of kernels with t⁻²
wings).

**Taper.** The smooth roll-off to zero applied to the ends of a band-limited
input's window, over 16 samples, before the FFT. The sinc interpolant is not
local, so without it the window's abrupt ends would spread errors far
inside it. See [`methods.md`](methods.md).

**Upsampled grid, interpolation.** The smoothed spectrum is evaluated at the
outputs from a grid finer than the working grid, by an interpolation the
user chooses (`interpolation=`, `upsample=`): an accuracy knob. See
[`methods.md`](methods.md) and [`accuracy.md`](accuracy.md).

**Banded sums.** How grasp applies an LSF or PRF whose width varies with
wavelength: each output is a weighted sum of the working grid's values
within the kernel's reach of it, with weights computed once. The weights
form a banded matrix. See [`methods.md`](methods.md).

**Warp.** A change of coordinate `x = ∫ dλ/σ(λ)` that makes a kernel of
varying width σ(λ) nearly constant in width, so that an FFT could apply it.
grasp does not use one, because the kernel in the warped coordinate is only
approximately constant, with an error first order in dσ/dλ; banded sums are
exact instead. See [`methods.md`](methods.md).

**Spreading.** How grasp takes the exact Fourier coefficients of a reading
of values on no lattice: a nonuniform FFT, in grasp's own code. See
[`methods.md`](methods.md).

**Traced and static.** A `Smoother` is built once from everything that stays
fixed (static): the wavelengths, the readings, the instrument and the bounds
on the parameters. It is then called with what may vary from call to call
(traced): the flux, σ_v, h₃, h₄, v sin i, ε, ζ and z, all of which carry
gradients.

**Stitched input, segment, jump.** An input made of segments of different
resolution and sampling, joined at jumps. grasp smooths each segment on its
own, and marks the outputs near a jump, whose kernels read both sides, as not
valid. See [`sampling.md`](sampling.md).
