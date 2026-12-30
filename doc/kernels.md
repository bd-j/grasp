# Kernels

A kernel is the function a spectrum is convolved with to smooth it
([glossary](glossary.md)). grasp smooths by multiplying the Fourier transform
of a spectrum by each kernel's transfer function `H(ν)`, the kernel's own
Fourier transform, so a kernel enters grasp through its transfer function.
This page describes the kernels in [`grasp.kernels`](../src/grasp/kernels.py):
for each, its profile `K(t)`, its transfer function, what its parameters
mean, how it behaves under autodiff, and how the user gives it to grasp. The
physical kernels come first, then the instrumental ones, then kernels given
as samples. The figures, and the numbers not checked by a test, are made by
[`notebooks/kernels.ipynb`](notebooks/kernels.ipynb).

## Conventions

- Every kernel has **unit area**, so it moves flux but keeps it, and

  ```text
  H(ν) = ∫ K(t) exp(−2πiνt) dt,      H(0) = 1,
  ```

  where `t` is the offset from the kernel's center and ν the frequency, in
  cycles per unit of `t`.

- Offsets, widths and frequencies share units, set by the kernel's
  working coordinate ([glossary](glossary.md#grasps-own-terms)):

  | Kernel family | t | widths | ν |
  | --- | --- | --- | --- |
  | velocity | km/s, `t = c Δln λ` | km/s | s/km |
  | wavelength | Å | Å | 1/Å |

- Widths are dispersions σ unless named otherwise. For a Gaussian,
  `FWHM = 2√(2 ln 2) σ ≈ 2.3548 σ`.

- Every function is written in JAX, and is differentiable in its width
  and shape parameters (all but the Moffat's, whose normalization is
  computed with SciPy and so is static). The Gaussian, Gauss-Hermite, top-hat, rotation and
  macroturbulence transfer functions are also finite at zero width, where
  `H = 1` and the gradient is zero. The diffraction kernels' and the
  Lorentzian's are 1 there too, but their gradient is not zero
  (Diffraction, and Lorentzian and Voigt, below).

- Kernels that share a coordinate combine by multiplying their transfer
  functions, so one FFT applies them all.

## How the user gives grasp a kernel

There are three ways, depending on what the kernel stands for. The examples
on this page take the imports of [`usage.md`](usage.md).

**Physical kernels, by name.** The `Smoother` names the kernels of a star's
or a galaxy's own broadening, all constant in velocity, by the bounds of
their parameters: a Gaussian of dispersion `sigma_v` (σ_v), the
Gauss-Hermite series about it (`h3`, `h4`), rotation (`vsini`, with limb
darkening `epsilon`), and macroturbulence (`zeta`). Their parameters are
traced: they may change from call to call, and carry gradients
([`overview.md`](overview.md)).

```python
smoother = Smoother(Samples(wave), Pixels(edges), bounds=dict(vsini=50.0, zeta=10.0))
flux_out = smoother(flux, vsini=5.0, epsilon=0.6, zeta=4.0)
```

**Instrumental kernels, as an LSF or a PRF.** An instrument's line-spread
function or pixel response function is a Gaussian G, or any kernel K
convolved with one, `K ⊗ G`: G by its dispersion (`sigma_v=` in km/s, or
`sigma_lambda=` in Å), K by its transfer function and its reach, the
half-width beyond which it is negligible (`transfer=`, `reach=`); with
`sigma_v`, K must be symmetric. The instrument is static: it is fixed when the `Smoother` is built
([`lsf_and_prf.md`](lsf_and_prf.md)). Splitting off G has two uses. The
input's own resolution is subtracted from G in quadrature, which is exact
for Gaussians and for nothing else; and in λ, the banded sums that apply the
instrument are exact only for a kernel smoothed by a Gaussian of at least
1.5 grid steps ([`lsf_and_prf.md`](lsf_and_prf.md), Banded sums). The
fiber LSF below is an example. G also stands for the blurs of a real
instrument that no closed-form K describes: optical aberrations, defocus,
flexure during an exposure, the detector's charge diffusion. Each is small,
and several convolved together tend toward a Gaussian, so one G, of their
combined dispersion, absorbs them. A blur large or lopsided enough to change
the LSF's shape, rather than only widen it, is better measured and given
as a table (`LSF.from_table`).

**Any product of transfer functions, through the plans.** The plans
underneath the `Smoother` (`grasp.fft.FFTPlan`, `grasp.pixels.PixelPlan`,
`grasp.direct.BandedPlan`) take the product of transfer functions on their
own frequencies, `plan.nu`. This is the way for kernels the `Smoother` does
not name, such as a measured LSF of constant width in Å given as samples
([`usage.md`](usage.md), Kernels beyond the named ones). The plans do not
subtract an input's resolution from such kernels; the `Smoother` does that
for its own.

## At a glance

Every kernel in `grasp.kernels`, with its parameters, what it stands for
and how it is given to grasp, how its transfer function is computed, and
the far wings of its profile and of its transfer function. The reach is the
half-width a plan reads out to (the `reach=` of an LSF or a PRF; for the
named kernels, the `Smoother` sets it from the bounds). A kernel's
transform falls as fast as its profile is smooth: a step at an edge gives
`ν⁻¹`, an infinite slope `ν^(−3/2)`, a kink or a cusp `ν⁻²`, and `t⁻²`
wings a kink in H at `ν = 0` (Which kernels are band-limited, below).

| Kernel (functions) | Parameters | Role, and how it is given | Transfer function | Band-limited | Extent (reach) | Wings of K(t) | \|H(ν)\| at high ν |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gaussian (`gaussian_*`) | σ | physical (σ_v, named) and instrumental (G of an LSF or PRF) | closed form | no | infinite (8σ) | `exp(−t²/2σ²)` | `exp(−2π²σ²ν²)` |
| Gauss-Hermite series (`gauss_hermite_*`) | σ, h₃, h₄ | physical, an LOSVD (named); asymmetric for h₃ ≠ 0 | closed form, complex | no | infinite (8σ, plus its mean) | Gaussian × polynomial; may be negative | Gaussian × polynomial |
| Rotation (`rotation_*`) | v sin i, ε | physical (named) | closed form, with J₁ | no | v sin i | zero beyond v sin i | `ν^(−3/2)`; `ν⁻²` at ε = 1 |
| Macroturbulence (`macroturbulence_*`) | ζ | physical (named) | closed form | no | infinite (8ζ/√2) | `ζ exp(−t²/ζ²)/(√π t²)` | `ν⁻²` (a cusp) |
| Top-hat (`tophat_*`) | full width | instrumental: a pixel, a filled slit (K) | closed form | no | width/2 | zero beyond | `ν⁻¹` |
| Projected circle (`projected_circle_*`) | radius r | instrumental: a fiber's image (K) | closed form, with J₁ | no | r | zero beyond | `ν^(−3/2)` |
| Fiber LSF (`fiber_transfer`) | FWHM | instrumental: the circle ⊗ the Gaussian of least FWHM | closed form; no profile | no | infinite: as an LSF, the circle is K (r) and the Gaussian G | Gaussian | Gaussian × `ν^(−3/2)` |
| Masked fiber (`masked_fiber_*`) | r, mask half-width a | instrumental (K) | quadrature (Gauss-Legendre) | no | min(a, r) | zero beyond | `ν⁻¹` for a < r; `ν^(−3/2)` for a ≥ r |
| Seeing clipped by a slit (`slit_*`) | seeing σ, slit half-width a, offset s | instrumental (K); asymmetric for s ≠ 0 | closed form, with the Faddeeva function; complex | no | a | zero beyond | `ν⁻¹` |
| Moffat seeing in a slit (`slit_moffat_*`) | seeing FWHM, β, a, s | instrumental (K); asymmetric for s ≠ 0 | quadrature (Gauss-Legendre in ξ) | no | a | zero beyond | `ν⁻¹` |
| Projected exponential disk (`exponential_disk_*`) | scale length h | the source, slitless (K) | closed form; profile by quadrature | no | infinite (36 h) | `√\|t\| exp(−\|t\|/h)` | `ν⁻³` |
| sinc² (`sinc2_*`) | first zero δ | instrumental: diffraction, a rectangular pupil (K) | closed form | yes, zero above 1/δ | infinite (the user's choice) | `δ/(2π² t²)`, on average | `1 − νδ`, linear to zero at 1/δ |
| Projected Airy pattern (`projected_airy_*`) | δ | instrumental: diffraction, a circular pupil (K) | closed form; profile by quadrature and an asymptotic form | yes, zero above 1/δ | infinite (the user's choice) | `2δ/(π³ t²)`, on average | `∝ (1 − νδ)^(3/2)` near 1/δ, zero above |
| Lorentzian (`lorentzian_*`) | half-width γ | instrumental: a Fabry-Pérot (K); also natural and pressure broadening | closed form | no | infinite (the user's choice) | `γ/(π t²)` | `exp(−2πγ\|ν\|)` |
| Voigt (`voigt_profile`) | σ, γ | the Lorentzian as K ⊗ the Gaussian as G | the product of theirs; no function | no | infinite (the user's choice) | `γ/(π t²)` | `exp(−2πγ\|ν\| − 2π²σ²ν²)` |
| Generalized Gaussian (`generalized_gaussian_profile`) | FWHM, β | instrumental: measured LSF shapes | none: sampled | no | infinite (the samples' extent) | `exp(−\|t/α\|^β)` | `ν^−(1+β)`, unless β is even |
| Moffat, truncated (`moffat_profile`) | FWHM, β, cutoff | instrumental: scattered light, NGSL's LSF | none: sampled | no | cutoff | `\|t\|^(−2β)`, then zero | `ν⁻¹` (a small step at the cutoff) |
| Sampled (`sampled_transfer`) | the samples, their spacing Δt, a reading | any kernel given as values | exact for the reading | for the band-limited readings, above `1/(2Δt)` | the samples' extent | set by the samples | set by the reading: `ν⁻²` for `"linear"` |

![Each kernel's profile at a common FWHM against the Gaussian of that FWHM,
in four groups](figures/kernels.png)

*Every kernel in `grasp.kernels` at the same FWHM (dark), against the
Gaussian of that FWHM (dashed). Offsets are in units of the FWHM, and
profiles have unit area. Top row: the physical kernels the `Smoother`
names, with the Gauss-Hermite series at h₃ = 0.1, h₄ = −0.05 and rotation at
ε = 0.6. Middle row: instrumental kernels with closed-form transfer
functions; the masked fiber is clipped at a = 2r/3 and convolved with a
Gaussian of σ_G = r/15, for a fiber image of radius r; and a point source's
seeing, of FWHM 0.6 w, is clipped by a slit of width w at whose center it
sits, and convolved with a Gaussian of σ_G = w/10 (Moffat seeing in a slit
is compared with it in Seeing clipped by a slit, below). Bottom row: a
slitless source's kernel, the projected exponential disk; and two measured
LSF shapes with no closed-form transfer function, used as samples:
Robertson's (2017) fit to AAOmega's LSF, and NGSL's Moffat, truncated at
11.6 FWHM. Fourth row: the kernels whose wings fall as `t⁻²`: the
diffraction kernels, sinc² (a rectangular pupil) and the projected Airy
pattern (a circular pupil), whose transfer functions are zero above a
frequency; the Lorentzian; and the Voigt profile, a Lorentzian convolved
with a Gaussian, here of equal FWHM.*

![The upper envelopes of the transfer functions of the physical, the
instrumental and the diffraction kernels, and of the Lorentzian and the Voigt
profile, against frequency](figures/kernels_transfer.png)

*How fast the transfer functions fall, for the kernels of the first,
second and fourth rows of `kernels.png` above, at the same FWHM. Several oscillate, so each curve is the upper
envelope, the largest `|H|` at or above each frequency; for the complex
Gauss-Hermite series it is that of `|H|`. The Gaussian of the same FWHM is
dashed in every panel. Top left: the physical kernels. Top right: the
instrumental kernels; the labels at right give the asymptotic power laws.
Bottom: the kernels of the fourth row, whose profiles fall as `t⁻²` far
from their centers (t, as everywhere on this page, being the offset from the
center, not a frequency). Bottom left: the diffraction kernels, sinc²
(solid) and the projected Airy pattern (dash-dot), whose transfer functions
are zero above `ν = 1/δ`, 0.886/FWHM and 1.002/FWHM, so their envelopes drop
off the log axis there. Bottom right: the Lorentzian (dotted), whose
transfer function falls exponentially, as `exp(−2πγν)`, and the Voigt
profile with Lorentzian and Gaussian parts of equal FWHM (long dashes),
whose transfer function falls faster still where its Gaussian part takes
over. The eight colors being taken, the bottom panels are drawn in the
kernels' dark ink, as above, each kernel in a line style of its own.*

The envelope bounds what a working grid drops above its Nyquist frequency.
A kernel whose transform is cut there while still large "rings": the
smoothed spectrum oscillates around sharp features, as a truncated Fourier
series does (Gibbs ringing; [`methods.md`](methods.md)). There are three
kinds of shape:

- **Sharp edges:** the top-hat, rotation, the projected circle, the
  masked fiber and seeing clipped by a slit. Their transforms fall slowly,
  as `ν⁻¹` (a step at the edge) or `ν^(−3/2)` (an infinite slope), so a
  bare kernel rings. A Gaussian factor in the product damps the transform
  above the Nyquist frequency, and the ringing with it; the fiber LSF, the
  masked fiber ⊗ G and the slit ⊗ G are such products.
  Robertson's fiber LSF and the generalized Gaussian with β > 2 have flatter
  tops than a Gaussian, but smooth edges.

- **A cusp:** macroturbulence. At the same FWHM it has a lower peak and
  broader wings than the Gaussian, and its transform falls as `ν⁻²`.

- **Heavy wings:** the Moffat, whose wings fall as a power law out to its
  truncation, and the diffraction kernels, the Lorentzian and the Voigt
  profile, whose wings fall as `t⁻²` without end. The diffraction kernels'
  transforms vanish above a frequency and the Lorentzian's falls
  exponentially, so none of them rings much, but the light in their wings
  sets their reach (The reach of kernels with t⁻² wings, below).

**Which kernels are band-limited.** Two of the kernels with a closed form
are band-limited: sinc² and the projected Airy pattern, whose transfer
functions are zero above `ν = 1/δ` (Diffraction, below). A pupil of finite
size passes no spatial frequency above its size over the wavelength, and
these kernels are its diffraction patterns. Since every instrument has a
pupil, every physical LSF is band-limited too, though usually far above the
frequencies its pixels sample ([`diffraction.md`](diffraction.md)). Every
other transfer function in `grasp.kernels` is nonzero at arbitrarily high
frequencies. What differs from kernel to kernel is how fast it falls:

- **Kernels of finite extent** cannot be band-limited, since a function that
  is zero outside an interval has a transform that is zero over no interval.
  A step at the edge makes the transform fall as `ν⁻¹`: the top-hat, the
  masked fiber whose mask clips the image (`a < r`), seeing clipped by a
  slit, and the truncated Moffat, whose step at its cutoff is small. An edge of infinite slope makes
  it fall as `ν^(−3/2)`: the projected circle, and rotation for ε < 1. At
  ε = 1 rotation's edge is a kink instead, and its transform falls as `ν⁻²`
  (the notebook).

- **The Gaussian and the Gauss-Hermite series** extend to infinity. Their
  transforms fall faster than any power of ν, as `exp(−2π²σ²ν²)` (times a
  polynomial in ν, for the series), but are zero over no range of
  frequencies.

- **Macroturbulence** extends to infinity too, and its cusp at the center
  makes its transform fall as `ν⁻²`.

- **The projected exponential disk** extends to infinity too. Its slope is
  continuous at the center, but its curvature diverges there, as `ln|t|`,
  and its transform falls as `ν⁻³`.

- **The diffraction kernels** are band-limited, and so extend to infinity:
  a band-limited function cannot be zero over an interval. Their wings
  fall as `t⁻²`, which is the kink of H at `ν = 0`.

- **The Lorentzian** extends to infinity too, with the same `t⁻²` wings
  and the same kink at `ν = 0`. It is smooth everywhere on the real line,
  and its transform falls exponentially, as `exp(−2πγ|ν|)`, but is never
  zero. The Voigt profile's falls as the faster of that and its
  Gaussian's.

- **The generalized Gaussian** is the Gaussian at β = 2. For β not an even
  integer, `|t|^β` is not smooth at the center, and the transform falls as
  `ν^−(1+β)`: as `ν^−3.42` for Robertson's fit to AAOmega (the notebook).

- **Products with a Gaussian**, `K ⊗ G`, such as the fiber LSF, the
  masked fiber ⊗ G and the slit ⊗ G, fall as fast as G's transform once
  it is the smaller factor, and are band-limited only if K is.

- **Sampled kernels read as band-limited** (`"bandlimited"` and
  `"bandlimited-average"`) are band-limited by construction: their transfer
  functions are zero above the samples' Nyquist frequency, `1/(2Δt)`
  (Sampled kernels, below). With the diffraction kernels, they are the
  band-limited kernels grasp offers.

A kernel need not be band-limited for a plan to be exact. A band-limited
input has no content above its lattice's Nyquist frequency, so the product
of its transform with the kernel's is exact on the lattice, whatever the
kernel's transform does above that frequency. The kernel's high frequencies
matter when the input is not band-limited (the linear, cubic and flat
readings, [`sampling.md`](sampling.md)), where a transform cut at the
Nyquist frequency while still large rings, as above.

## Physical kernels

### Gaussian

```text
K(t) = exp(−t²/2σ²) / (σ √(2π))
H(ν) = exp(−2π²σ²ν²)
```

- σ is the dispersion, not the FWHM. In the `Smoother` it is `sigma_v`, in
  km/s, the line-of-sight velocity dispersion of a galaxy's stars or any
  other Gaussian broadening constant in velocity. Its reach is 8σ, beyond
  which the tails hold 1.2e-15 of the area.

- **Gaussians compose in quadrature,** `σ² = σ₁² + σ₂²`. The `Smoother`
  merges `sigma_v`, an `LSF(sigma_v=...)` and the input's own resolution
  into one Gaussian, of dispersion `√(σ_v² + σ_LSF² − σ_in²)`. The
  subtraction is `grasp.resolution.subtract_quadrature`, which returns 0,
  with a zero gradient, when the target is not broader than the input; the
  plain square root would have an infinite derivative there. The `Smoother`
  itself returns NaN when the velocity Gaussian is narrower than the input's
  resolution ([`usage.md`](usage.md)).

### Gauss-Hermite series

The line-of-sight velocity distribution (LOSVD) of a galaxy departs from a
Gaussian, and the Gauss-Hermite series of van der Marel & Franx (1993)
measures how: h₃ is the lowest-order antisymmetric departure (skewness) and
h₄ the lowest-order symmetric one (kurtosis). With `w = t/σ` and `α` the
unit Gaussian `exp(−w²/2)/√(2π)`,

```text
K(t) = γ α(w) [1 + h₃ H₃(w) + h₄ H₄(w)] / σ,
H₃(w) = (2w³ − 3w)/√3,   H₄(w) = (4w⁴ − 12w² + 3)/√24,   γ = 1/(1 + (√6/4) h₄),
```

where σ is the dispersion of the series' Gaussian term, and the `H_m` are
the Hermite polynomials as van der Marel & Franx normalize them
(`H_m^phys/√(2^m m!)`, orthogonal under α²). Each term is its own Fourier
transform (their eq. A7), so with `k = 2πσν`,

```text
H(ν) = γ exp(−k²/2) [1 + i h₃ H₃(k) + h₄ H₄(k)].
```

- **In the `Smoother`,** `h3` and `h4` are bounded with `sigma_v`, and shape
  its Gaussian into this series: the σ of the series is σ_v. Their bounds
  may be at most 0.5 (`smoother.H_BOUND_MAX`), far beyond observed profiles
  (|h| ≲ 0.15) and well short of h₄ = −4/√6, where the series' area
  vanishes. The series' Gaussian factor is merged with the instrument's and
  the input's resolution as above; removing the input's resolution leaves
  the series' shape, which is set by σ_v, unchanged.

- **Analytic, never sampled.** `gauss_hermite_transfer` is exact however
  narrow σ is, even below a grid step, where a kernel sampled at the grid's
  nodes loses its shape and its mean (Cappellari 2017). At σ = 0.3 grid
  steps, with h₃ = 0.2 and h₄ = 0.15, a line smoothed by the transfer
  function matches its closed form to 3.3e-13; by the kernel sampled at the
  nodes, it misses by 1.1e-3 (`tests/test_fft.py`, `test_gauss_hermite_narrow`).
  Gradients in σ, h₃ and h₄ come from autodiff, and are finite also at
  σ = 0, where `H = 1`.

- **Unit area.** γ makes `H(0) = 1` for any h₃ and h₄. The h's keep their
  meaning: the series' Gauss-Hermite moments, `(2√π/γ) ∫ K α(w) H_m(w) dt`,
  return 1, 0, 0, h₃ and h₄ for m = 0 to 4 (van der Marel et al. 1994, II,
  eq. 21; `tests/test_kernels.py`, `test_gauss_hermite_moments`).

- **h₃ moves the kernel.** Its mean is `μ = √3 σ h₃ γ`
  (`gauss_hermite_mean`; van der Marel & Franx 1993, eq. 18), and h₃ > 0
  puts the tail toward positive t, to the red. A plan removes the straight
  line through its window's ends before the FFT and restores it after, and
  must restore it shifted by the kernels' mean, so it must be told μ
  (`mean=`); the `Smoother` passes it itself. Without it, a continuum of
  slope b is off by `b μ`: 4.5e-3 for σ = 50 km/s, h₃ = 0.1, h₄ = −0.05 and
  a continuum rising by 0.5 per 1000 km/s (`tests/test_fft.py`,
  `test_gauss_hermite_line`).

- **No h₁ or h₂.** To first order they change V and σ (Rix et al. 1997,
  eq. 12), so a fit with σ free would be degenerate along h₂. The series
  starts at h₃, as van der Marel & Franx's and pPXF's do
  ([`references.md`](references.md)).

- **Negative wings.** The series can dip below zero away from its center:
  to −2.1% of its peak at h₃ = 0.1 (h₄ = 0), and −4.7% at h₃ = 0.08 with
  h₄ = −0.05 (the notebook). Van der Marel & Franx call this "no great
  disadvantage" for fitting; grasp allows it.

- **Against pPXF.** The series, the `H_m` and the sign of h₃ are pPXF's
  (Cappellari 2017, eqs. 13–15), so V, σ, h₃ and h₄ mean the same. pPXF
  does not normalize the series, so its template weights carry the factor
  `1 + (√6/4) h₄` that γ divides out here. Cappellari's transform has `i^m`
  where grasp's has `(−i)^m`, because his Fourier convention has the
  opposite sign.

### Rotation

Gray's (2005) profile for a rigidly rotating star with linear limb darkening
ε, with `u = t / v sin i`, is

```text
K(t) = [c₁ √(1 − u²) + c₂ (1 − u²)] / v sin i     for |u| ≤ 1, and 0 beyond,
c₁ = 2(1 − ε) / (π (1 − ε/3)),   c₂ = ε / (2 (1 − ε/3)),
```

where `v sin i` is the projected equatorial velocity, which is also the
profile's half-width. With `x = 2πν v sin i`,

```text
H(ν) = c₁ π J₁(x)/x + c₂ 4 (sin x − x cos x)/x³,
```

where J₁ is the Bessel function of the first kind of order 1.

- **In the `Smoother`,** `vsini` is bounded, and `epsilon` is given with it
  at each call, checked to lie in [0, 1]. The reach is `v sin i`.

- **At zero.** Both terms tend to finite limits at `x → 0`
  (`J₁(x)/x → 1/2`, `(sin x − x cos x)/x³ → 1/3`), giving
  `H(0) = c₁π/2 + 4c₂/3 = 1`. Below `x = 0.1` they are evaluated from their
  Taylor series (error ~1e-12), so `H` and its gradients are finite at
  `v sin i = 0` and at `ν = 0`.

- **J₁** is not in `jax.scipy.special`: its `bessel_jn` fails above
  x ≈ 25, and its second derivative is wrong at small x. grasp evaluates
  Bessel's integral `J₁(x) = (1/2π) ∫ cos(θ − x sin θ) dθ` by the trapezoid
  rule on 64 nodes below x = 25. The integrand is periodic, so this
  converges exponentially, and its derivatives with it: within 7.8e-16 of
  `scipy.special.j1` (the notebook). Above x = 25 it uses Hankel's
  asymptotic expansion to the x⁻⁷ term, within 6.2e-12 of SciPy's up to
  x = 3000 (the notebook; `tests/test_kernels.py`, `test_j1`, bounds it at
  2e-11).

- **Ringing.** The profile's edges have an infinite slope, so `H` falls only
  as `x^(−3/2)`. A bare rotation kernel rings like the top-hat, though less:
  ≲ 5e-4/w on unresolved features, for `v sin i` = w input pixels
  (`tests/test_fft.py`, `test_unresolved_features`).

### Macroturbulence (radial-tangential)

Gray's (2005, §17.4) radial-tangential model of large-scale motions in a
star's photosphere. A fraction `A_R` of the surface moves radially and the
rest, `A_T = 1 − A_R`, tangentially, each with speeds distributed as
`exp(−(v/ζ)²)`. At angle θ from disk center, with `μ = cos θ`, the radial
motions project onto the line of sight as a Gaussian `exp(−(t/ζμ)²)`, and
the tangential ones as `exp(−(t/ζ√(1 − μ²))²)`. Integrated over the disk
without limb darkening, with weight `2μ dμ`, both components give the same
profile. With `a = |t|/ζ` and `b = πζν`,

```text
K(t) = 2 [exp(−a²) − √π a erfc(a)] / (√π ζ)
H(ν) = ∫₀¹ 2μ exp(−b²μ²) dμ = (1 − exp(−b²)) / b².
```

- Gray's 2nd edition (1992) gives this transform too
  ([`references.md`](references.md)).

- **ζ** (`zeta` in the `Smoother`) is Gray's ζ_RT, the most probable speed of
  each component, not a dispersion. The profile's rms width is `ζ/2` and its
  FWHM `0.69945 ζ`. It has a cusp at `t = 0`, so it is narrower at half
  maximum than a Gaussian of the same rms: FWHM/rms is 1.40, against 2.35.
  The `Smoother`'s reach for it is 8 dispersions of its widest component,
  `8ζ/√2`.

- **One width.** Gray's model with separate speeds `ζ_R` and `ζ_T` is
  `A_R H(ν; ζ_R) + A_T H(ν; ζ_T)`: a *sum* of transfer functions, not a
  product. When `ζ_R = ζ_T`, the area fractions drop out. The `Smoother`
  takes one ζ; the sum can be given to the plans.

- **No limb darkening,** as in Gray's formula. With limb darkening, the
  radial and tangential profiles differ.

- **At zero.** `H` falls as `ν⁻²`, because of the cusp. Below `b² = 0.1` it
  is evaluated from its Taylor series (error < 1e-17), behind a double
  `where`, so `H` and its gradients are finite at `ζ = 0` and at `ν = 0`.

- **Ringing.** A bare kernel errs by about 4e-4/ζ², and at most 6.0e-4/ζ², on
  unresolved features, for ζ in input pixels (`tests/test_fft.py`,
  `test_unresolved_features`). About half of that is Gibbs ringing. The
  rest is the output interpolation of the sharp peak that the cusp leaves in
  the result.

## Instrumental kernels

### Top-hat

```text
K(t) = 1/w  for |t| < w/2, and 0 beyond
H(ν) = sinc(νw) = sin(πνw)/(πνw)
```

- `w` is the full width. A top-hat is a detector pixel: when the output
  pixels have one width in the working coordinate, a plan applies the pixel
  average as `sinc(νΔ)` in the kernels' product (it "fuses" the pixels).
  It is also the K of the PRF of an ideal pixel under a Gaussian LSF
  ([`usage.md`](usage.md)).

- `sinc` falls only as `1/ν`. Cut at the working grid's Nyquist frequency,
  a bare top-hat rings: about 1.5e-3/w on unresolved features, for a width
  of w input pixels (`tests/test_fft.py`, `test_unresolved_features`). A
  Gaussian factor in the product damps it ([`methods.md`](methods.md)).

### Projected circle (fiber image)

The image of a uniformly illuminated fiber face, projected onto the
dispersion direction, is a half-ellipse:

```text
K(t) = 2 √(1 − (t/r)²) / (π r)     for |t| ≤ r,
H(ν) = 2 J₁(u)/u,   u = 2πν r,
```

where `r` is the radius of the fiber image.

- This is the ε = 0 rotation profile with `v sin i = r`, and it shares that
  implementation (`projected_circle_profile`, `projected_circle_transfer`).

- Bolton & Schlegel (2010) describe fiber PSFs the same way: a sharp
  top-hat fiber image convolved with optical aberrations. The image's
  edges have an infinite slope, so its transform falls as `ν^(−3/2)`, and it
  is not band-limited.

### Fiber LSF (Robertson 2017)

Robertson (2017) models a fiber-fed spectrograph's LSF as the projected
circle convolved with "the Gaussian that produces the minimum final FWHM".
The half-ellipse alone has `FWHM = √3 r`. A small Gaussian blur first
*narrows* it, because the flat top rounds off, before widening it. Solving
numerically,

```text
σ = 0.23972 r   gives the minimum   FWHM = 1.64453 r,
H(ν) = 2 J₁(u)/u · exp(−2π²σ²ν²),   u = 2πν r.
```

- `fiber_transfer(nu, fwhm)` is this LSF for a given total FWHM. The
  constants are `FIBER_SIGMA_OVER_RADIUS` and `FIBER_FWHM_OVER_RADIUS`.

- **As an instrument,** split the LSF into its two factors, so that the
  Gaussian is G and the projected circle K. For a fiber LSF of FWHM 30 km/s,
  constant in velocity:

  ```python
  fwhm = 30.0                                            # km/s
  r = fwhm / kernels.FIBER_FWHM_OVER_RADIUS              # the fiber image's radius
  fiber = LSF(sigma_v=kernels.FIBER_SIGMA_OVER_RADIUS * r,
              transfer=lambda nu: kernels.projected_circle_transfer(nu, r), reach=r)
  ```

  This is the LSF of `fiber_transfer(nu, fwhm)`, and it lets the `Smoother`
  subtract the input's resolution from G.

- **Checks.** The tests check that the FWHM comes out as requested, and that
  a blur 5% wider or narrower gives a broader profile
  (`tests/test_kernels.py`, `test_fiber_lsf`). The minimum is flat: a blur
  1% wider raises the FWHM by only 7.0e-6 of the circle's (the notebook).
  Robertson (2013, §6), which defines the profile, gives the same minimum
  for a projected circle of unit FWHM: a Gaussian of FWHM 0.3259, and a
  final FWHM of 0.9494. grasp's constants give 0.32591 and 0.94947 there,
  so they agree to his four digits (he truncates the last). His blur of FWHM
  0.595, which restores a final FWHM of 1.00, gives 0.99998
  (`test_fiber_lsf_robertson_2013`).

- Real fiber LSFs differ from this. Robertson's measured AAOmega profile
  (including the pixel) is `I ∝ exp(−0.1854 |p|^2.4174)`, with p in pixels
  (FWHM 3.45 pixels): a generalized Gaussian, below.

### Masked fiber

A slit mask narrower than the fiber image clips the image's sides, as in the
design of ViaSpec, the spectrograph of the Via survey. The projected profile
is then the half-ellipse cut off at the mask's half-width `a < r`, and
renormalized to unit area:

```text
K(t) = 2 √(1 − (t/r)²) / (π r A)     for |t| ≤ a, and 0 beyond,
A = (2/π) (s √(1 − s²) + arcsin s),   s = a/r,
```

where `r` is the radius of the fiber image, `a` the mask's half-width, and A
the fraction of the image's light the mask keeps. With `a ≥ r` the mask
clips nothing, and the kernel is the projected circle. The spectrograph's
optics then blur the clipped image, so the LSF is `K ⊗ G`, with G a
Gaussian.

![The fiber image, the image clipped by a mask, and the top-hat of the
mask's width, bare and blurred by the optics](figures/masked_fiber.png)

*The masked fiber, for a fiber image of radius r and a mask of half-width
a = 2r/3. Left: the fiber image on the slit (gray), the image clipped by the
mask (blue), and the top-hat of the mask's full width 2a (dashed), each of
unit area. Right: each convolved with the optics' Gaussian, of σ = r/15. A
blur much narrower than the image leaves the mask's edges sharp, so the mask
sets the profile's shape.*

**The transfer function.** The clipped half-ellipse has corners at `±a`, so
its transform has no closed form, and sampling it would round them off.
`masked_fiber_transfer` instead substitutes `t = r sin θ`, under which the
profile becomes `cos² θ`, smooth over the whole range kept:

```text
H(ν) = (2 / (π A)) ∫_{−θ_a}^{θ_a} cos² θ cos(u sin θ) dθ,   u = 2πν r,   θ_a = arcsin(a/r),
```

and integrates it by Gauss-Legendre quadrature in θ, on `n_nodes` nodes
(128 by default). The integrand oscillates about `u θ_a / π` times, so the
quadrature is accurate to about 1e-12 for `u ≲ n_nodes/2`:

- Against 2048 nodes, the default 128 differ by at most 1.9e-13 up to
  u = 100, for a = r/2, 2r/3 and r, and by 1.1e-7 at u = 128 for a = r, the
  most oscillatory case (the notebook).

- With `a ≥ r` it matches `projected_circle_transfer` to 5.0e-13 (128 nodes
  up to u = 64, and 512 up to u = 250), which is the error of that
  function's J₁ above x = 25 (`tests/test_kernels.py`,
  `test_masked_fiber_unmasked`).

- For masks clipping hard, lightly or not at all, its area is within 2.2e-16
  of 1 and `H` within 1.1e-14 of a numerical transform of the profile
  (`test_masked_fiber_transfer`).

The clipped edges are steps of height `K(a)`, so for `a < r` the
transform falls as `K(a)/(πν)` at high frequencies, as a top-hat's does:
within 0.1% of that by `ν = 10/r` for a = r/2 and 2r/3 (the notebook). Only
the optics' Gaussian makes it fall faster.

How far in `u` the quadrature must hold depends on the blur. Beyond
`u = 64`, G's factor `exp(−u²σ_G²/2r²)` is below `exp(−32)` = 1.3e-14 for
σ_G ≥ r/8, so the default 128 nodes then serve any plan; a banded plan
evaluates K's transfer function no further than that point,
`u = 8r/σ_G`, in any case. For a narrower blur, or a bare kernel at high
frequencies, raise `n_nodes` to about `16 r/σ_G`: 240 for the example
below, whose blur is r/15.

**Gradients.** The kernel is differentiable in both widths, r and a, on both
sides of `a = r`. At `a = r` the area A and the angle θ_a have infinite
derivatives, so for `a ≥ r` grasp takes `θ_a = π/2` and `A = 1` directly,
behind a double `where`, and the gradients are finite there too. The
first derivative in a is continuous at `a = r`, where it is zero (the
boundary term vanishes with `cos θ_a`), but the second is not: as the mask
opens toward the image's edge, `H` approaches its unclipped value as
`(r − a)^(3/2)`, and its derivative as `(r − a)^(1/2)` (the notebook). The
tests check both gradients against finite differences on both sides of
`a = r`, and against their unclipped values at and beyond it
(`test_masked_fiber_gradients`).

**As an instrument.** Give the mask as K and the optics as G. In λ, for a
fiber image of radius 0.15 Å, a mask of half-width 0.1 Å and optics of
σ = 0.01 Å, much narrower than the image ([`usage.md`](usage.md)):

```python
fiber = LSF(sigma_lambda=0.01,                                      # the optics' blur, Å
            transfer=lambda nu, lam: kernels.masked_fiber_transfer(nu, 0.15, 0.1,
                                                                   n_nodes=256),
            reach=lambda lam: np.full(np.shape(lam), 0.1))           # the mask's half-width
```

K's reach is the mask's half-width, `min(a, r)`; the plan adds 8σ_G for G.
An image whose size is constant in velocity instead, over the range fitted,
joins the kernels' FFT as `LSF(sigma_v=..., transfer=lambda nu:
kernels.masked_fiber_transfer(nu, r, a), reach=a)`, with r, a and σ_G in
km/s. There the transfer function is evaluated only up to the working
grid's Nyquist frequency, `1/(2h)` for a working grid of step h (the
input's lattice step for band-limited readings, a quarter of it for the
others), so the default 128 nodes serve while `πr/h ≲ 64`.

**Two approximations, and the optics' σ.**

- **The slit approximation** replaces the clipped image by the top-hat of
  the mask's full width, `tophat_transfer(nu, 2 * a)`. The clipped
  half-ellipse is a rounded top-hat: at `a = r/2` its edges are 0.87 of its
  center, and at `a = 2r/3` 0.75. The top-hat is broader in dispersion, by
  1.9% at `a = r/2` and 3.8% at `a = 2r/3`; convolved with the optics'
  Gaussian of σ = r/15, its FWHM is 1.333 r against the masked fiber's
  1.290 r (the notebook). `masked_fiber_transfer` makes the approximation
  unnecessary.

- **The optics' blur** from a ray trace is often quoted as a radial rms in
  two dimensions. For a circular Gaussian that is √2 times the dispersion
  along the dispersion direction, which is G's σ.

### Seeing clipped by a slit

A slit spectrograph's arc lamps and sky lines fill its slit, so the LSF they
measure is the top-hat of the slit's width, blurred by the optics. A point
source fills the slit only when the seeing is much broader than the slit.
Otherwise the light that enters the slit is the seeing profile, summed along
the slit and cut off at the slit's edges, centered wherever the source sits
in the slit. Projected into λ (the slit's width on the detector, times the
dispersion), this is the K of the LSF, and the spectrograph's optics are its
G. With t measured from the slit's center,

```text
K(t) = φ(t − s) / A     for |t| ≤ a, and 0 beyond,
A = [erf((a − s)/√2σ) + erf((a + s)/√2σ)] / 2,
```

where φ is the Gaussian of unit area and dispersion σ (the seeing, along
the dispersion direction), a the slit's half-width, s the source's offset
from the slit's center, and A the fraction of the seeing's light that the
slit passes. Offsets are measured from the slit's center because that is
where a filled slit puts its light, and so where a wavelength solution from
arc lines puts each wavelength. For Gaussian seeing, the kernel is
`slit_profile(t, sigma, half_width, offset)`, its transfer function
`slit_transfer` and its mean `slit_mean`. Seeing with the broader wings of a
Moffat profile is `slit_moffat_profile`, `slit_moffat_transfer` and
`slit_moffat_mean` (Moffat seeing, below).

![The seeing, the light a slit passes from a centered and an off-center
source, and the filled slit, bare and blurred by the optics](figures/slit.png)

*Seeing clipped by a slit of width w = 2a. Left: the seeing, of FWHM 0.6 w
(gray); the light the slit passes from a source at its center (blue) and
from one w/4 off center (orange); and the filled slit, the top-hat of width
w (dashed). Each has unit area, and the dotted lines are the slit's edges.
Right: each convolved with the optics' Gaussian, of σ = w/10. The
off-center source's kernel is asymmetric; the short mark is its mean,
0.176 w.*

**How much it matters.** A point source's LSF is narrower than the filled
slit's, the more so the better the seeing. With optics of σ = w/10, and the
seeing's FWHM in units of the slit's width w (the notebook):

| Seeing FWHM / w | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 3.0 |
| --- | --- | --- | --- | --- | --- | --- |
| LSF FWHM / the filled slit's | 0.464 | 0.641 | 0.786 | 0.868 | 0.945 | 0.987 |
| Light the slit passes, A (s = 0) | 0.997 | 0.950 | 0.859 | 0.761 | 0.568 | 0.305 |
| Mean / s, for s = w/4 | 0.901 | 0.706 | 0.515 | 0.375 | 0.188 | 0.050 |

So an LSF measured from arcs or sky lines is broader than a star's: 1.56
times in FWHM when the seeing's FWHM is 0.6 of the slit's width, and still
15% broader when it equals the slit's width. A velocity dispersion fitted
under the arcs' LSF is then biased low. NIRSpec's nominal resolving power,
quoted for a uniformly illuminated shutter, is too low for compact sources
for the same reason, though there the slit is diffraction-limited
(Diffraction-limited slits, below).

**An off-center source.** With `s ≠ 0` the kernel is asymmetric, and its
mean is

```text
μ = s + σ² [φ(−a − s) − φ(a − s)] / A,
```

which lies between 0 (seeing much broader than the slit) and s (a slit much
wider than the seeing). Every line moves by μ: the wavelength error of a
source off the slit's center, which over a short range of λ is the same as
a small change of redshift. The table's last row gives it: at s = w/4, the
lines move by 0.90 s when the seeing's FWHM is 0.4 w, and by 0.05 s when it
is 3 w. A plan restores the straight line it removes before the FFT shifted
by the kernels' mean ([`methods.md`](methods.md), Step 3), so it must be
passed μ (`mean=`), as for the Gauss-Hermite series. A line on a sloped
continuum, smoothed by the slit from a source at its center, inside it and
beyond its edge, matches its closed form to 3.5e-13 with μ, and misses by
`b μ`, b the slope, without (`tests/test_fft.py`, `test_slit_line`).

**The transfer function.** With `lo = −a − s` and `hi = a − s` the slit's
edges seen from the source, and `z(e) = (e + 2πiσ²ν)/(√2σ)`,

```text
H(ν) = exp(−2πiνs) exp(−2π²σ²ν²) [erf(z(hi)) − erf(z(lo))] / (2A).
```

As written, erf of a complex argument grows as `exp(2π²σ²ν²)`, and
overflows by σν ≈ 6; JAX's `erf` takes only real arguments in any case.
`slit_transfer` writes it with the Faddeeva function w,
`erf(z) = 1 − exp(−z²) w(iz)`, under which the growing factors cancel
analytically. For an edge `e ≥ 0`,

```text
exp(−2π²σ²ν²) erf(z(e)) = exp(−2π²σ²ν²) − exp(−e²/2σ²) exp(−2πiνe) w(iz(e)),
```

where `Im(iz) ≥ 0`, so `|w| ≤ 1` and nothing overflows; an edge below zero
follows from erf being odd. The Gaussian terms of the two edges cancel
exactly when the source lies beyond the slit's edge, and are combined before
the bounded terms so that none of the latter's digits are lost. w is
`jax.scipy.special.wofz`, which JAX 0.12 has and 0.10 does not; grasp
requires JAX 0.12 or later for it.

- Against adaptive quadrature of the profile, for seeing narrower than,
  like and broader than the slit, from a source at the slit's center,
  inside it, on its edge and beyond it, at frequencies up to where erf of a
  complex argument overflows, H is within 3.7e-14, its area within 2.2e-16
  of 1, and its mean within 2.2e-16 of `slit_mean` (`tests/test_kernels.py`,
  `test_slit_transfer`).

- At high frequency, H is a series in `1/(2πiν)` whose terms are the
  jumps at the slit's edges in K and its derivatives. At ν = 1000.37/a,
  with σ = a, H matches the first three terms to 7.6e-12 of |H|, the
  fourth term's share (`test_slit_edges`).

- The closed form loses digits as the seeing broadens past the slit. The
  slit then passes a small share of the light, `A ≈ 0.8 a/σ`, and the
  Faddeeva function's own error is divided by it. Against SciPy's erf of a
  complex argument, where that does not overflow, H is within 5.1e-15 for
  σ = a, 3.7e-14 for σ = 3a, 2.7e-13 for σ = 10a, 4.3e-12 for σ = 100a and
  3.7e-11 for σ = 1000a (the notebook). Seeing so broad fills the slit:
  already at a seeing FWHM of 3w (σ = 2.5a), the LSF's FWHM is within 1.3%
  of the filled slit's.

The slit's edges are steps of height `K(±a)`, so H falls as `ν⁻¹`, as the
top-hat's does, and a bare K rings. It is always used as K ⊗ G.

**Limits.** With the slit much wider than the seeing (a = 50σ) the kernel
is the seeing's Gaussian moved to the source, `exp(−2πiνs)
exp(−2π²σ²ν²)`, and its mean is s, both exactly. With seeing much broader
than the slit (σ = 1000a) it is the slit's top-hat, but for the seeing's
slope and curvature across the slit, of order `(a/σ)²`: 1.2e-7 at
s = 0.2a, where its mean is `s a²/(3σ²)`, the slope's share
(`test_slit_limits`).

**Gradients.** The kernel is differentiable in σ, a and s, including with
the source on the slit's edge, where `slit_transfer` switches that edge's
sign though the function is analytic there; the tests check the gradients
against finite differences, at the center, inside, on the edge and beyond
it (`test_slit_gradients`). σ must be positive: at σ = 0 the kernel is a
delta function at s.

**Moffat seeing.** Seeing has broader wings than a Gaussian. A Moffat
profile, `(1 + r²/α²)^−β` at a distance r from the source, describes it
better, with `β ≈ 4.765` for the PSF of atmospheric turbulence (Trujillo et
al. 2001) and smaller β for broader wings. Summed along the slit it is a
Moffat of index `β − ½` with the same α, so

```text
K(t) = (1 + (t − s)²/α²)^−(β−½) / A     for |t| ≤ a, and 0 beyond,
α = FWHM / (2 √(2^(1/β) − 1)),
```

where FWHM is the seeing's (its radial profile's) and A the integral of the
summed Moffat over the slit. The sum along the slit holds to 7.0e-16
against the 2D Moffat integrated numerically
(`test_slit_moffat_summed_along_slit`). It is exact only when the
extraction sums the slit's whole length: unlike a Gaussian, a Moffat is not
separable in the two directions, so a shorter extraction changes the
profile. `slit_moffat_profile(t, fwhm, beta, half_width, offset)` takes the
seeing's FWHM and β, greater than 1; as β grows at a fixed FWHM, the Moffat
tends to the Gaussian of that FWHM.

![Gaussian and Moffat seeing of the same FWHM summed along the slit, and the
light each puts through it, blurred by the optics, against the filled
slit](figures/slit_moffat.png)

*Gaussian and Moffat seeing of the same FWHM, 0.6 w, from a source at the
center of a slit of width w. Left: the seeing summed along the slit,
unclipped: Gaussian (blue), and Moffat with β = 4.765 (yellow) and 2.5
(pink); the dotted lines are the slit's edges. Right: the light each puts
through the slit, convolved with the optics' Gaussian of σ = w/10, against
the filled slit (dashed). Each profile has unit area.*

At the same FWHM, Moffat seeing loses more light at the slit's edges than
Gaussian seeing does, and gives a slightly broader LSF: summed along the
slit, a Moffat has the smaller index `β − ½` and so is broader than its
radial profile, while a Gaussian is not. An off-center source's lines move
less, because the slit keeps more of the wing toward its center than of the
wing toward its near edge, and a Moffat's wings hold more of the light. With
optics of σ = w/10 (the notebook):

| Seeing FWHM / w | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 3.0 |
| --- | --- | --- | --- | --- | --- | --- |
| LSF FWHM / the filled slit's, Gaussian | 0.464 | 0.641 | 0.786 | 0.868 | 0.945 | 0.987 |
| β = 4.765 | 0.497 | 0.678 | 0.810 | 0.880 | 0.948 | 0.987 |
| β = 2.5 | 0.536 | 0.717 | 0.833 | 0.892 | 0.952 | 0.988 |
| Light the slit passes, Gaussian | 0.997 | 0.950 | 0.859 | 0.761 | 0.568 | 0.305 |
| β = 4.765 | 0.972 | 0.890 | 0.786 | 0.689 | 0.509 | 0.273 |
| β = 2.5 | 0.908 | 0.799 | 0.692 | 0.600 | 0.439 | 0.234 |
| Mean / s for s = w/4, Gaussian | 0.901 | 0.706 | 0.515 | 0.375 | 0.188 | 0.050 |
| β = 4.765 | 0.828 | 0.622 | 0.454 | 0.334 | 0.173 | 0.048 |
| β = 2.5 | 0.736 | 0.543 | 0.398 | 0.297 | 0.159 | 0.045 |

**The Moffat's transfer function.** The clipped Moffat has no closed-form
transform, so `slit_moffat_transfer` integrates by Gauss-Legendre
quadrature, as `masked_fiber_transfer` does, on `n_nodes` nodes (128 by
default), and its area and mean come from the same quadrature. Integrated in
t, the Moffat's poles at `t = s ± iα` lie close to the slit when the seeing
is narrow, and the quadrature converges slowly. With `t − s = α sinh ξ` the
profile times dt becomes `α cosh^(2−2β) ξ dξ`, whose singularities lie at
`ξ = ±iπ/2` however narrow the seeing, over an interval that grows only as
`ln(a/α)`, so `slit_moffat_transfer` integrates in ξ. For seeing of FWHM
0.02 w and β = 2.5, from a source a quarter of the slit's width off center,
128 nodes in t miss by 2.2e-3 up to 20 oscillations across the slit, and 128
in ξ by 7.8e-16; from a FWHM of 0.1 w up, both are exact to rounding (the
notebook). The integrand oscillates `2νa` times across the slit. Against
512 nodes, the default 128 are within 1.1e-14 up to 20 oscillations and
1.0e-11 up to 30, for the seeing's FWHM from 0.02 to 5 slit widths, β from
1.5 to 4.765, the source centered or off center (`test_slit_moffat_nodes`).
As for the masked fiber, how far the quadrature must hold depends on the
plan (As an instrument, below).

- Against adaptive quadrature of the profile, for the seeing's FWHM from a
  fortieth of the slit's width to its width, β from 1.5 to 4.765, and the
  source at the slit's center, inside it, on its edge and beyond it, up to
  25 oscillations across the slit: area within 1.3e-14 of 1, H within
  2.4e-14, and the mean within 1.5e-14 (`test_slit_moffat_transfer`).

- **Limits** (`test_slit_moffat_limits`). As β grows at a fixed FWHM, H
  tends to the Gaussian slit's closed form, `slit_transfer`, as `1/β`:
  4.2e-5 at β = 1e4 and 4.2e-7 at 1e6, an independent check of both. With a
  slit 200α wide (β = 4.765, so that the light beyond it is of order
  1e-15), H is the unclipped Moffat's transform, `z^μ K_μ(z) / (2^(μ−1)
  Γ(μ))` with `z = 2πα|ν|`, `μ = β − 1` and K_μ the modified Bessel
  function of the second kind, moved to the source: within 4.6e-15 up to
  ν = 1/α, with the 512 nodes that the 200 oscillations across the slit
  need. With seeing of FWHM 2000a it is the slit's top-hat, to 1.6e-7.

- **Gradients.** The kernel is differentiable in the seeing's FWHM, β, a
  and s, through the quadrature; the tests check them against finite
  differences, the mean's too, with the source at the slit's center,
  inside, on its edge and beyond it (`test_slit_moffat_gradients`).

**As an instrument.** Give the clipped seeing as K and the optics as G. In
λ, for a slit 0.6 Å wide on the detector, seeing of FWHM 0.4 Å, a source
0.1 Å off center and optics of σ = 0.06 Å ([`usage.md`](usage.md), A point
source in a slit):

```python
sigma_seeing = 0.4 / grasp.SIGMA_TO_FWHM
in_slit = LSF(sigma_lambda=0.06,                                    # the optics' blur, Å
              transfer=lambda nu, lam: kernels.slit_transfer(nu, sigma_seeing, 0.3, 0.1),
              reach=lambda lam: np.full(np.shape(lam), 0.3))        # the slit's half-width
```

For Moffat seeing of β = 4.765, the transfer function is instead
`kernels.slit_moffat_transfer(nu, 0.4, 4.765, 0.3, 0.1)`, with the seeing's
FWHM and β. K's reach is the slit's half-width, whatever the seeing and the
offset: the kernel is zero beyond the slit. A slit width, seeing and offset
given in arcseconds become Å through the dispersion, which varies with λ,
so `transfer` and `reach` may compute them from `lam`. An LSF in λ takes an
asymmetric K: the banded sums invert its complex transfer function, and an
off-center slit ⊗ G, Gaussian or Moffat, errs on unit tones by at most
3.2e-11 up to 0.3 cycles per grid step (`tests/test_direct.py`,
`test_kernel_tones`). An LSF in velocity (`sigma_v=`) takes only a
symmetric K, so there the source must be at the slit's center (`s = 0`).
The plans take any product of transfer functions, with the mean as
`mean=`.

For Moffat seeing, the default 128 nodes must cover the frequencies a plan
evaluates. A banded plan evaluates K's transfer function no further than
`ν = 4/(πσ_G)` (Masked fiber, above), where the slit holds `2.5 a/σ_G`
oscillations, so the default serves while `a ≲ 8σ_G`: here `a = 5σ_G`, 13
oscillations. An LSF in velocity is evaluated up to the working grid's
Nyquist frequency, `1/(2h)`, where the slit holds `a/h` oscillations, so the
default serves while the slit's half-width is at most about 20 grid steps.
Beyond either, raise `n_nodes` to about four times the oscillations.

**What it leaves out.**

- **A shorter extraction, or other seeing profiles.** For Moffat seeing,
  an extraction shorter than the slit changes the profile, as above. A
  measured seeing profile, or Moffat seeing summed over part of the slit,
  can be summed numerically, clipped at the slit's edges, and given as a
  table (`LSF.from_table`).

- **An extended source.** The light on the slit is then the source's
  profile convolved with the seeing. For a Gaussian source of dispersion
  σ_src, it is a Gaussian of `σ² = σ_seeing² + σ_src²`, which
  `slit_transfer` takes as its σ.

- **Diffraction-limited slits.** All of the above treats the light in the
  slit as incoherent, so that the slit clips its intensity. A
  diffraction-limited image on a slit of about its size is coherent across
  the slit: the slit clips the field, the light its edges diffract is partly
  lost at the spectrograph's pupil, and the LSF is not the clipped PSF ⊗ the
  optics. NIRSpec's micro-shutters, 0.2″ wide, under JWST's PSF are such a
  case. de Graaff et al. (2024) model them by Fourier optics, and find a
  point source's resolving power in G395H about 1.9 times the nominal value
  for a uniformly illuminated shutter at 2.9 µm, falling to about 1.5 times
  at 5.1 µm ([`references.md`](references.md)). Such an LSF enters grasp as
  a table (`LSF.from_table`), not as this kernel. When the light across a
  slit is coherent, and why grasp offers no kernel for it, is described in
  [`diffraction.md`](diffraction.md) (Coherent light).

### Projected exponential disk (a slitless source)

In slitless spectroscopy (a grism or a prism, with no slit), each part of an
extended source is dispersed from its own position. A point source's
spectrum is smoothed by the PSF alone; an extended source's is also smoothed
by its own image, summed perpendicular to the dispersion and projected into
λ (the plate scale times the dispersion). The source plays the part of a
slit whose width is its size along the dispersion. For an exponential disk,
`exp(−r/h) / (2πh²)` of scale length h on the sky, that sum is

```text
K(t) = |t| K₁(|t|/h) / (πh²),       H(ν) = (1 + (2πhν)²)^(−3/2),
```

where K₁ is the modified Bessel function of the second kind of order 1, and
h is now the disk's scale length along the dispersion, in the units of t.
The transfer function follows from the projection-slice theorem: summing an
image along a line keeps the slice of its 2D transform along the
perpendicular direction, and the disk's 2D transform is
`(1 + (2πhk)²)^(−3/2)`. The kernel is `exponential_disk_profile(t, h)` and
`exponential_disk_transfer(nu, h)`; it is symmetric, so its mean is 0.

- **An inclined disk.** The same theorem gives the kernel of an elliptical
  disk, with scale lengths `h_maj` and `h_min` along its axes and its major
  axis at an angle φ to the dispersion: the slice through its 2D transform
  is the circular disk's, at the scale length
  `h = √(h_maj² cos²φ + h_min² sin²φ)`. This holds for any elliptical
  profile, and to 2.2e-16 against the inclined disk summed numerically
  (`tests/test_kernels.py`, `test_exponential_disk_inclined`). A disk of
  axis ratio q has `h_min = q h_maj`.

- **Sizes.** The kernel's FWHM is 2.514 h, and the disk's half-light radius
  on the sky, which imaging measures, is 1.678 h (the notebook). So a disk
  of half-light radius 0.3″ through a grism of 350 Å per arcsec, its major
  axis along the dispersion, smooths by a kernel of FWHM 157 Å.

- **The wings** fall as `√|t| exp(−|t|/h)`, more slowly than a Gaussian's.
  Beyond 10 h they hold 1.2e-4 of the light, beyond 20 h 7.7e-9, and beyond
  36 h 1.1e-15, the Gaussian's share beyond its reach of 8σ (the notebook).
  So the reach is 36 h, which is 14 times the FWHM; a smaller reach costs
  less in banded sums, at the price of the light beyond it.

- **The profile.** JAX has no K₁, so `exponential_disk_profile` takes the
  sum along the line directly, `K(t) = (1/(πh)) ∫₀^∞ exp(−√((t/h)² + w²)) dw`,
  by the trapezoid rule in τ with `w = exp((π/2) sinh τ)`, on 161 nodes. It
  matches SciPy's K₁ to 1.7e-16 of the peak, `1/(πh)`, from t = 0 to 60 h,
  including t = 0, where the form with K₁ is 0/0; and the disk summed along
  lines by adaptive quadrature to 2.2e-16 (`test_exponential_disk_profile`).
  The transfer function needs no K₁.

- **Its transform** falls as `ν⁻³` (the notebook): the profile's slope is
  continuous at the center, but its curvature diverges as `ln|t|`. It
  matches a numerical transform of the profile to 1e-10, like the other
  closed forms, and is differentiable in h, with `H = 1` and a zero gradient
  at h = 0 (`test_transfer_is_transform_of_profile`,
  `test_transfer_gradients`, `test_zero_width_gradients`).

**As an instrument.** Give the disk as K and the PSF as G, in λ when the
disk's scale length is constant in Å, as under a grism of constant Å per
pixel ([`usage.md`](usage.md), An extended source without a slit):

```python
disk = LSF(sigma_lambda=21.0,                                      # the PSF, Å
           transfer=lambda nu, lam: kernels.exponential_disk_transfer(nu, 70.8),
           reach=lambda lam: np.full(np.shape(lam), 36 * 70.8))    # 36 h, Å
```

A diffraction-limited PSF's width grows as λ, and can be given as a function
of `lam`; under a prism, whose dispersion varies strongly with λ, so do the
disk's scale length and reach in Å. An LSF in velocity takes the disk too
(it is symmetric), where its scale length in km/s is constant over the range
fitted. In the banded sums, the disk ⊗ G errs on the unit tones of
`test_kernel_tones` by at most 2.3e-12 up to 0.3 cycles per grid step, and
2.6e-7 near the Nyquist frequency.

**What it leaves out.**

- **Other profiles.** A Gaussian source's kernel is a Gaussian, which joins
  G. A Sérsic profile of index other than 1 has no closed-form slice, and
  neither does a real galaxy's image: the source's direct image, summed
  perpendicular to the dispersion and projected into λ, is a table
  (`LSF.from_table`).

- **A spectrum that varies across the source.** The kernel smooths the
  spectrum only if the spectrum is the same everywhere in the source. Line
  emission distributed differently from the continuum, or color gradients,
  need a kernel each: smooth each component of the model with its own scale
  length, and add them. Each roll angle of a slitless survey has its own φ,
  and so its own kernel.

### Diffraction: sinc² and the projected Airy pattern

A grating of N grooves, used in order m, spreads monochromatic light by its
interference function, which is the diffraction pattern of the beam's
pupil. For a pupil uniformly illuminated over a rectangle, near each order
this is sinc², with first zeros at ±δ:

```text
K(t) = sinc²(t/δ) / δ,      H(ν) = max(0, 1 − |ν|δ),
```

where `sinc(x) = sin(πx)/(πx)` and `δ = λ/(mN)`, so that the diffraction
limit of the resolving power is mN. A collimated beam is usually round, so
the pupil is a disk rather than a rectangle. Its footprint on the grating
is then an ellipse, which changes only δ: N is the number of grooves across
the footprint along the dispersion. The disk's diffraction pattern is the
Airy pattern, and summed perpendicular to the dispersion it is

```text
K(t) = δ H₁(2πt/δ) / (π² t²),      K(0) = 8/(3πδ),
H(ν) = (2/π) [arccos q − q √(1 − q²)]   for q = |ν|δ ≤ 1, and 0 beyond,
```

where H₁ is the Struve function of order 1. H is the circular pupil's
modulation transfer function along one axis: summing an image along a line
keeps the slice of its 2D transform perpendicular to that line (the
projection-slice theorem, as for the exponential disk above). The kernels
are `sinc2_profile(t, delta)` and `sinc2_transfer(nu, delta)`, and
`projected_airy_profile(t, delta)` and `projected_airy_transfer(nu, delta)`.
Both are symmetric, so their mean is 0.

![The diffraction kernels' profiles and transfer functions at a common
FWHM, against the Gaussian, and the light beyond a reach](figures/diffraction.png)

*sinc² (blue) and the projected Airy pattern (orange), at a common FWHM,
against the Gaussian of that FWHM (dashed). Left: the profiles, of unit
area. Center: the transfer functions, which are zero above `ν = 1/δ`,
0.886/FWHM for sinc² and 1.002/FWHM for the projected Airy pattern. Right:
the light beyond a reach R on both sides, `2 ∫_R^∞ K dt`, which falls only
as `1/R` for both, and faster than any power for the Gaussian.*

- **Widths.** The FWHM is 0.8859 δ for sinc² and 1.0017 δ for the
  projected Airy pattern (`SINC2_FWHM_OVER_DELTA`,
  `PROJECTED_AIRY_FWHM_OVER_DELTA`; `test_diffraction_fwhm`). The 2D Airy
  pattern has dark rings, but its projection has no zeros: `H₁(z) ≥ 0.198`
  for z ≥ 1, so the profile only ripples about its mean wing, while sinc²
  falls to zero at every multiple of δ (the notebook).

- **Band-limited.** H is zero above `ν = 1/δ`. So the FFT applies these
  kernels exactly, with no ringing, even without a Gaussian factor, and
  samples every δ/2 hold them exactly: 1.77 samples per FWHM for sinc², as
  Robertson (2017) notes, and 2.00 for the projected Airy pattern.

- **The wings** fall as `t⁻²`. Their mean is `δ/(2π² t²)` for sinc² and
  `2δ/(π³ t²)` for the projected Airy pattern, so the light beyond a reach
  R on both sides is `δ/(π² R)` and `4δ/(π³ R)` for R ≫ δ: 0.114 and 0.129
  divided by R/FWHM. From quadrature of the profiles (the notebook):

  | R / FWHM | 3 | 10 | 30 | 100 | 300 | 1000 |
  | --- | --- | --- | --- | --- | --- | --- |
  | sinc² | 3.6e-2 | 1.1e-2 | 3.8e-3 | 1.1e-3 | 3.8e-4 | 1.1e-4 |
  | projected Airy | 4.3e-2 | 1.3e-2 | 4.3e-3 | 1.3e-3 | 4.3e-4 | 1.3e-4 |

  A Gaussian holds 1.6e-12 of its light beyond 3 FWHM. The variance of
  these kernels is infinite, and no practical reach makes the light beyond
  it negligible; how grasp handles that light is the next section.

- **The profiles.** sinc²'s is in closed form. JAX has no Struve function,
  so `projected_airy_profile` is computed in two parts. Below `|t| = 8δ` it
  is the inverse transform of H, written with `q = cos θ`,

  ```text
  K(t) = (4/(πδ)) ∫₀^{π/2} (θ − sin θ cos θ) sin θ cos(2πt cos θ/δ) dθ,
  ```

  whose integrand is smooth, by Gauss-Legendre quadrature on 64 nodes.
  That quadrature needs about 2.5 nodes per δ of `|t|`, and beyond that it
  fails abruptly, by up to half the peak. So beyond 8δ the profile takes
  the Struve function's asymptotic form,
  `H₁(z) = Y₁(z) + (2/π)(1 + z⁻² − 3z⁻⁴ + 45z⁻⁶ − …)`, with Y₁ from
  Hankel's expansion, as `_j1` takes J₁. The profile matches SciPy's
  `struve` to 4.1e-15 of its peak at every t from 0 to 1000δ
  (`test_projected_airy_profile_struve`). The plans use only H.

- **Checks.** The shared check that each transfer function is the
  transform of its profile integrates the profile over a finite support,
  which would leave out about `δ/(π² support)` of the light. These kernels
  are checked the other way, the profile against the inverse transform of
  H over its finite band, `K(t) = 2 ∫₀^{1/δ} H(ν) cos(2πνt) dν`: to 1.9e-16
  (sinc²) and 7.1e-16 (Airy) of the peak, out to 300δ
  (`test_diffraction_profile_is_inverse_transform`).

- **Gradients.** Both are differentiable in δ, and the profiles in t too
  (`test_diffraction_gradients`). At δ = 0, `H = 1`, but its gradient is
  not zero as it is for the other kernels: `dH/dδ = −|ν|` for sinc² and
  `−4|ν|/π` for the projected Airy pattern. This kink of H at `ν = 0` is
  the `t⁻²` wings (`test_diffraction_zero_width_gradients`).

**Where they matter.** Behind a seeing-limited slit, diffraction is small:
δ is `(λ/D)/φ` of the slit's image, for a telescope of diameter D and a
slit of width φ on the sky, 1–10% for most such slits, so the diffraction
limit of the resolving power, mN, lies 10–100 times above the slit's. It
rounds the slit's edges and adds faint `t⁻²` wings: a filled slit's LSF is
the slit's top-hat ⊗ the pattern, the product `tophat_transfer(nu, w) *
projected_airy_transfer(nu, delta)` ([`diffraction.md`](diffraction.md),
which gives its closed forms and explains what the Gaussian G stands for
beside it). Diffraction sets the LSF of slitless spectra of point sources
from space, and of diffraction-limited spectrographs. For a grism near a
pupil, the grating's diffraction and the telescope's PSF are the same
thing, and a point source's LSF is the PSF summed perpendicular to the
dispersion: for an unobstructed circular pupil of diameter D, the projected
Airy pattern with δ = λ/D on the sky, times the dispersion in Å per radian.
With a constant Å per pixel, δ in Å then grows as λ, so it is constant in
velocity, and the kernel joins the FFT's product.

**As an instrument.** Give the diffraction kernel as K. In velocity,
`sigma_v = 0` is allowed with a K, and since H is zero above `1/δ` the FFT
applies K exactly with no Gaussian, for an input with no resolution of its
own (an input's resolution is removed from a Gaussian, so it needs one).
For a grism whose point sources have δ = 912 km/s, a 2.4 m pupil under 46 Å
per pixel of 0.13″ ([`usage.md`](usage.md), A point source through a grism):

```python
delta = 912.0                                                     # km/s
airy = LSF(sigma_v=0.0, transfer=lambda nu: kernels.projected_airy_transfer(nu, delta),
           reach=100 * kernels.PROJECTED_AIRY_FWHM_OVER_DELTA * delta)   # 100 FWHM
```

A real instrument has some blur besides diffraction, from aberrations or
the detector's charge diffusion, so a Gaussian G is physical too, and it
takes the input's resolution (the pixels themselves are averaged over by
grasp, for an LSF). In λ an LSF needs one:
the banded sums are exact only for a K smoothed by a Gaussian of at least
`MIN_SIGMA` = 1.5 grid steps ([`lsf_and_prf.md`](lsf_and_prf.md)), and
they evaluate K's transfer function up to `ν = 4/(πσ_G)` (Masked fiber,
above). Under a grism of constant Å per pixel, δ in Å grows as λ, and so
does the reach:

```python
per_lambda = 912.0 / grasp.CKMS                                   # δ / λ
airy = LSF(sigma_lambda=4.0,                                      # the blur, Å
           transfer=lambda nu, lam: kernels.projected_airy_transfer(nu, per_lambda * lam),
           reach=lambda lam: 100 * kernels.PROJECTED_AIRY_FWHM_OVER_DELTA * per_lambda * lam)
```

The reach sets how much of the input each output reads, and is the user's
choice (The reach of kernels with t⁻² wings, below). In the banded sums
the diffraction kernels ⊗ G, of FWHM 10 grid steps under G of σ = 1.5
steps, err on unit tones by at most 3.6e-5 of their amplitude at a reach of
100 FWHM (`tests/test_direct.py`, `test_wings_banded`).

**What they leave out.**

- **Other pupils.** A central obstruction makes the pupil an annulus, whose
  transfer function also has a closed form (O'Neill 1956), not built here.
  Spiders and segments have none, so a real telescope's PSF, summed
  perpendicular to the dispersion (e.g. from STPSF), is a table
  (`LSF.from_table`). So is a PSF with aberrations larger than the blur G
  stands for, or a pupil illuminated unevenly.

- **A finite extraction.** The projected profile sums the pattern over the
  whole direction perpendicular to the dispersion. An extraction aperture
  of finite height leaves out the pattern's perpendicular wings, which
  changes the profile and gives it an area below 1, the aperture
  correction. Such a profile is a table too.

### Lorentzian and Voigt

```text
K(t) = (γ/π) / (t² + γ²),      H(ν) = exp(−2πγ|ν|),
```

where γ is the half-width at half maximum, so the FWHM is 2γ. As an
instrument, the Lorentzian is a Fabry-Pérot's transmission near each
order, in the limit of high finesse; it may also stand for the scattered
light in the wings of gratings and optics, though that has not been
checked against a measured LSF. In a star it is the natural and pressure
broadening of a line. The kernel is `lorentzian_profile(t, gamma)` and
`lorentzian_transfer(nu, gamma)`; it is symmetric, so its mean is 0.

The **Voigt profile** is the Lorentzian convolved with a Gaussian of
dispersion σ:

```text
K(t) = Re w(z) / (σ √(2π)),   z = (t + iγ) / (σ√2),
H(ν) = exp(−2πγ|ν| − 2π²σ²ν²),
```

where w is the Faddeeva function. It is `voigt_profile(t, sigma, gamma)`,
which takes w from `jax.scipy.special.wofz`. Its transfer function is
`gaussian_transfer(nu, sigma) * lorentzian_transfer(nu, gamma)`, and in
grasp it needs no function of its own: an LSF already splits its kernel
into a K and a Gaussian G, so a Voigt LSF is the Lorentzian as K and the
Gaussian as G, and the input's resolution is removed from G.

![The Lorentzian and the Voigt profile at a common FWHM, against the
Gaussian, on log axes](figures/lorentzian.png)

*The Lorentzian (blue) and the Voigt profile with Lorentzian and Gaussian
parts of equal FWHM (orange), at a common FWHM, against the Gaussian of
that FWHM (dashed). Left: the profiles, of unit area, on a log axis, where
the `t⁻²` wings show. Right: the transfer functions, also on a log axis,
where the Lorentzian's `exp(−2πγ|ν|)` is a straight line; the Voigt's
bends toward the Gaussian's at high frequency.*

- **The Voigt's width.** Its FWHM is close to
  `f_V ≈ 0.5346 f_L + √(0.2166 f_L² + f_G²)`, with `f_L = 2γ` and
  `f_G = 2.3548 σ` (Olivero & Longbothum 1977): within 2.4e-4 of the exact
  FWHM for every `f_L/f_G` from 10⁻³ to 10³ (the notebook).

- **The wings** fall as `γ/(π t²)`, so the light beyond a reach R on both
  sides is `1 − (2/π) arctan(R/γ)`, about `2γ/(πR)`, or 0.318 divided by
  R/FWHM: 2.8 times the sinc²'s (the notebook).

  | R / FWHM | 3 | 10 | 30 | 100 | 300 | 1000 |
  | --- | --- | --- | --- | --- | --- | --- |
  | Lorentzian | 1.1e-1 | 3.2e-2 | 1.1e-2 | 3.2e-3 | 1.1e-3 | 3.2e-4 |

  Its variance is infinite, as the diffraction kernels' is, and its reach
  is handled in the same way (The reach of kernels with t⁻² wings, below).
  A Voigt's wings are the Lorentzian's: the Gaussian does not change them.

- **Not band-limited, but hardly ringing.** H falls exponentially, so a
  working grid that cuts it off at its Nyquist frequency drops
  `exp(−πγ/Δx)` there, for a grid step Δx. On a one-sample dip read as
  straight lines, on grasp's working grid 4 times finer than the samples, a
  bare Lorentzian errs by 3.0e-4 at γ = 0.25 sample, 6.6e-6 at 0.5 and
  4.1e-9 at 1 (the notebook, against the dip smoothed exactly). It behaves
  like the Gaussian, not like the kernels with sharp edges
  ([`methods.md`](methods.md), Ringing). Band-limited readings lose nothing
  at any width.

- **Checks.** As for the diffraction kernels, the profile is checked
  against the inverse transform of H, cut where `H = e⁻⁴⁰`: to 4.4e-16 of
  the peak out to 300γ (`test_lorentzian_profile_is_inverse_transform`).
  The Voigt profile matches SciPy's `voigt_profile` to 3.9e-14 of its peak,
  from nearly Gaussian to nearly Lorentzian (`test_voigt_profile`); it is
  the Gaussian at γ = 0, to 3.9e-14, the Lorentzian as σ → 0, and the
  inverse transform of the product of the two transfer functions, to
  2.7e-15 (`test_voigt_limits_and_transform`).

- **Gradients.** The Lorentzian is differentiable in γ, and the Voigt
  profile in σ and γ, including γ = 0 (`test_lorentzian_voigt_gradients`).
  At γ = 0, `H = 1`, but `dH/dγ = −2π|ν|`, not zero: the kink of the `t⁻²`
  wings (`test_lorentzian_zero_width_gradients`).

**As an instrument.** Give the Lorentzian as K. In velocity, with a
Gaussian G the LSF is a Voigt profile, here a Lorentzian of FWHM 200 km/s
under a Gaussian of 30 km/s:

```python
voigt = LSF(sigma_v=30.0,                                       # the Gaussian part, km/s
            transfer=lambda nu: kernels.lorentzian_transfer(nu, 100.0),   # γ, km/s
            reach=100 * 200.0)                                   # 100 FWHM of the Lorentzian
```

`sigma_v = 0` gives the bare Lorentzian, for an input with no resolution of
its own. In λ the LSF needs a G of at least `MIN_SIGMA` grid steps, as any
K does ([`lsf_and_prf.md`](lsf_and_prf.md)). Through the FFT route the
Lorentzian, bare or under G, matches the lines it smooths to 9.6e-14 of
the continuum, and in the banded sums it errs on unit tones by at most
9.0e-5 at a reach of 100 FWHM: the same 0.029 of the light beyond the band
as the diffraction kernels (`tests/test_smoother.py`,
`test_wings_lsf_in_velocity`; `tests/test_direct.py`, `test_wings_banded`).
The reference has the Lorentzian too, by its antiderivatives, `arctan` and
`log`, over a finite cutoff (`tests/test_reference.py`,
`test_gaussian_line_lorentzian`, which smooths a Gaussian line into a Voigt
line).

### The reach of kernels with t⁻² wings

A plan reads the input out to a reach beyond each output. For the other
kernels the reach is where the kernel ends (the slit's half-width, v sin i),
or where the light beyond it is negligible: 8σ for the Gaussian, and 36 h
for the exponential disk, beyond which 1.1e-15 of the light lies. The
wings of the diffraction kernels and of the Lorentzian fall as `t⁻²`, so
the light beyond a reach R falls only as `1/R`: leaving out 1e-3 takes 114
FWHM (sinc²), 129 FWHM (the projected Airy pattern) or 318 FWHM (the
Lorentzian), and 1e-6 more than 10⁵ FWHM. A Gaussian G does not help,
since `K ⊗ G` has the same wings: the Voigt profile's are the
Lorentzian's. So the reach must be set by a tolerance, and something must
be done with the light beyond it.

grasp keeps H whole. The transfer functions are the ideal, band-limited
ones, and the reach sets only how much of the input each output reads.
What becomes of the light beyond the reach depends on the route:

- **The FFT route** (an LSF in velocity) applies H whole, to a window of the
  outputs ± the reach and the reading's margin. It removes the straight
  line through the window's end values before the FFT and restores it
  after ([`methods.md`](methods.md), Step 3), and a symmetric
  kernel of unit area maps a straight line to itself, so beyond the window
  that line stands in for the input. The window's two ends also wrap onto
  each other at the FFT's period, at least twice the reach apart. The
  kernel keeps its unit area and its band limit. On Gaussian lines on a
  straight continuum, the plan matches this description to 1.9e-13 of the
  continuum, and the wraparound alone is 2.4e-6 at a reach of 50δ
  (`tests/test_smoother.py`, `test_wings_lsf_in_velocity`).

- **The banded route** (an LSF or a PRF in λ) sums each output over the
  grid nodes within its band, the reach plus 8σ_G on each side. It finds
  `K ⊗ G` by inverting `H_K H_G` with a frequency step of one over the
  band's width, so its weights are `K ⊗ G` periodized at that width, taken
  over one period, and (output-centered) normalized: the light beyond the
  band is folded back into it, and flux is kept. The weights match that
  form to 5.8e-15 of their largest (`test_wings_banded`).

**Why this choice.** Two others were measured first: to drop the light
beyond the reach, so that the kernel's area is 1 − ε, as an aperture drops
a PSF's far wings; or to truncate the profile at the reach and renormalize
it, as for the Moffat, at the cost of a band limit that holds only to about
ε. Each was applied to two test spectra, with kernels of FWHM 600 km/s
(R = 500, `composite_R3k_prism`, outputs at 7500–10,000 Å) and 150 km/s
(R = 2000, `composite_R10k_nir`, outputs at 12,000–14,500 Å), and compared
with the whole kernel applied to the whole input, continued beyond its ends
by the straight line through them. The largest error at the outputs,
relative to the local flux, after a cubic in ln λ is fitted to it and
removed (the raw error in parentheses), for sinc²
(`sandbox/diffraction-reach/measure.py`):

| reach | drop | truncate and renormalize | banded, as grasp does | FFT, as grasp does |
| --- | --- | --- | --- | --- |
| R = 500, 30 FWHM | 5.4e-4 (4.1e-3) | 5.4e-4 (6.1e-4) | 1.3e-4 (4.9e-4) | 3.8e-5 (3.4e-4) |
| R = 500, 100 FWHM | 1.3e-4 (1.0e-3) | 1.3e-4 (3.6e-4) | 3.8e-5 (3.0e-4) | 3.5e-5 (3.1e-4) |
| R = 2000, 30 FWHM | 3.2e-4 (4.1e-3) | 3.2e-4 (3.5e-4) | 4.3e-5 (9.9e-5) | 1.6e-5 (9.0e-5) |
| R = 2000, 100 FWHM | 1.0e-4 (1.3e-3) | 1.0e-4 (1.4e-4) | 5.7e-6 (6.0e-5) | 2.6e-6 (5.8e-5) |

The projected Airy pattern's errors are within a factor of 1.6 of these.
The Lorentzian's, at the same FWHM, are 1.4–2.9 times larger after the
polynomial, as its wings hold 2.8 times the light, and rank the options in
the same order: at 30 and 100 FWHM, 4.9e-6 to 7.4e-5 for the FFT route and
1.6e-5 to 3.7e-4 for the banded one, against 1.9e-4 to 1.0e-3 for the
other two (the same script). Several things follow. First, dropping the light is the renormalized kernel
times `1 − ε`, so the two agree once any normalization is fitted, and
without one the dropped light is itself the error, ε. Second, the raw errors of
every option stop falling beyond about 30 FWHM. With an infinite variance,
the whole kernel applied to a curved continuum depends on the spectrum far
away: the continuum's curvature, `f″t²/2`, times the `t⁻²` wings, adds
light in proportion to the distance, out to where the spectrum (or the
bandpass) ends. Even the reference itself moves by 4e-6 (R = 500) and
1.6e-5 (R = 2000) of the local flux when the input is continued beyond its
ends by its end values instead of the line. A continuum polynomial absorbs
this, and after one the errors fall roughly as `1/R`. Third, the plans as
they are, with H whole, did better than both other options at every reach
from 3 to 100 FWHM: by 3–40 times after the polynomial at 30 and 100 FWHM.
At 300 FWHM, on the R = 500 spectrum, all four were within 1.5 times of
each other (2.2–3.2e-5). And they keep flux, and needed no new code.

**Choosing a reach.** The error is about the light beyond the reach times
the spectrum's departure from a smooth continuum, at the outputs nearest
the window's ends; outputs farther inside see more of the input. So with a
continuum polynomial in the fit, a reach of 100 FWHM held the errors in the
table above below 4e-5 of the local flux for both routes, and 30 FWHM did
so for the FFT route; the examples in this manual use 100 FWHM. The reach
has two costs. The input must cover the outputs ± the reach, which is a
factor 1.22 in λ on each side at 100 FWHM and R = 500, and 1.36 at R = 328
(the grism of [`usage.md`](usage.md)). And the banded sums cost in
proportion to it.

In practice the far wings of a measured LSF are also set by scattered light
as much as by diffraction, so beyond some tens of FWHM a measured table
(`LSF.from_table`) may describe the instrument better than the ideal
pattern.

### Generalized Gaussian

```text
K(t) = exp(−|t/α|^β) / (2α Γ(1 + 1/β)),   α = FWHM / (2 (ln 2)^(1/β)),
```

where β is the shape exponent and Γ the gamma function.

- β = 2 is a Gaussian, β = 1 a Laplacian, and β → ∞ tends to a top-hat.
  β > 2 gives the flat top and low wings of fiber LSFs, which a Gaussian
  cannot fit: Robertson (2017) fits AAOmega with β = 2.4174 (FWHM
  3.450 pixels, including the pixel; `tests/test_kernels.py`,
  `test_generalized_gaussian_aaomega`). Rix & White (1992) used the same
  family, a Gaussian whose exponent differs from 2, for the kurtosis of a
  galaxy's LOSVD.

- **No closed-form transform** for general β, so it is used as a **sampled
  kernel** (below): sample `generalized_gaussian_profile(t, fwhm, beta)` and
  pass the samples to `sampled_transfer`.

- The profile and its normalization (`gammaln`) are pure JAX, so gradients
  with respect to **both the width and the shape β** flow through the
  samples (`test_generalized_gaussian_shape_gradient`). This is the
  simplest way to fit an LSF's shape.

### Moffat (truncated)

```text
K(t) ∝ (1 + (t/α)²)^−β     for |t| ≤ cutoff, and 0 beyond,
α = FWHM / (2 √(2^(1/β) − 1)),
```

where β is the power-law index and `cutoff` the half-width at which the
profile is truncated.

- The Moffat has a Gaussian-like core and power-law wings, which suit
  scattered light. NGSL's measured LSF is a Moffat with β = 1.52 and a core
  FWHM of 3.54 Å on G430L (8.38 Å on G750L), truncated at ±15 detector
  pixels (41.2 and 73.2 Å) ([`tests/data/README.md`](../tests/data/README.md)).

- **Normalization** is in closed form,
  `∫(1 + u²)^−β du = u ₂F₁(½, β; 3/2; −u²)`, evaluated with SciPy, so the
  shape parameters are static.

- **No closed-form transform.** The transform of the untruncated Moffat
  needs the modified Bessel function K_(β−½), which JAX lacks, and
  truncation removes any closed form. So the Moffat is used as a **sampled
  kernel**. Sampled every 0.01 Å, it reproduces the NGSL truths to 1.8e-6
  (G430L) and 1.4e-7 (G750L) of the local flux, nearly all of it from the
  sampling; every 0.0025 Å, to 4.1e-7 and 5.7e-8 (`tests/test_pixels.py`,
  `test_ngsl_truths`). [`usage.md`](usage.md) works this case through.

- The reference implementation (`grasp.reference`) has an exact Moffat,
  from closed-form antiderivatives, for building truths.

## Sampled kernels

A kernel can be given as samples `k_j` at uniformly spaced offsets `t_j`,
`Δt` apart: any LSF without a closed form (NGSL's Moffat), a binned LOSVD,
or a pixel response measured by an experiment. As for a spectrum
([`sampling.md`](sampling.md)), what lies between the samples is a choice,
the **reading**, and grasp offers the same five (`reading=` in
`kernels.sampled_transfer`, the plans' `sampled_transfer`, and
`LSF.from_table` and `PRF.from_table`; see
[`grasp.readings`](../src/grasp/readings.py)). With

```text
D(ν) = Σ_j k_j exp(−2πiν t_j) / Σ_j k_j
```

the samples' normalized discrete Fourier transform, each reading gives a
kernel of unit area with an exact transform, `H(ν) = Φ(νΔt) D(ν)`:

| `reading=` | the samples are | between or within them | Φ(x), x = νΔt |
| --- | --- | --- | --- |
| `"linear"` (the default) | point values | straight lines, falling to zero one step beyond each end | sinc²(x) |
| `"cubic"` | point values | the interpolating cubic spline | sinc⁴(x) / (2/3 + cos(2πx)/3) |
| `"bandlimited"` | point values | no content above their Nyquist frequency, `1/(2Δt)` | 1 for \|x\| < 1/2, else 0 |
| `"constant"` | averages over bins Δt wide | flat within each bin (a histogram) | sinc(x) |
| `"bandlimited-average"` | averages over bins Δt wide | a band-limited kernel | 1/sinc(x) for \|x\| < 1/2, else 0 |

**Which reading.** Each kind of sample has a reading that recovers what was
sampled. The table gives, for a Gaussian of σ = 100 km/s sampled off any
lattice, the change in σ each reading makes and its largest error in `H` up
to ν = 1/4 s/km, the Nyquist frequency of a 2 km/s grid. The linear,
band-limited and band-limited-average entries are checked by
`tests/test_kernels.py` (`test_sampled_reading_table`,
`test_sampled_reading_variance`); the cubic and constant ones are from the
notebook.

| Samples, Δt | `"linear"` | `"cubic"` | `"bandlimited"` | `"constant"` | `"bandlimited-average"` |
| --- | --- | --- | --- | --- | --- |
| point values, 10 km/s | +0.083%, 6.1e-4 | 0, 3.0e-7 | **0, 4.3e-16** | +0.042%, 9.8e-3 | −0.042%, 3.1e-4 |
| point values, 37 km/s | +1.13%, 8.3e-3 | 0, 6.4e-5 | **0, 3.6e-16** | +0.57%, 3.8e-2 | −0.57%, 4.2e-3 |
| bin averages, 37 km/s | +1.70%, 1.2e-2 | +0.57%, 4.2e-3 | +0.57%, 4.2e-3 | +1.13%, 3.8e-2 | **0, 1.0e-15** |

- **The linear reading** broadens what was sampled by a variance of
  `Δt²/6`, the hat function's, as the linear reading of a spectrum does.
  Bin averages carry the bin's own `Δt²/12` (Sheppard's correction), so the
  linear reading of a histogram is `Δt²/4` too broad. It is the default
  because it is local, keeps non-negative samples non-negative, and rounds
  sharp kernels without ringing. It suits free non-parametric bins, sharp
  kernels, and samples so fine that `Δt²/6` is negligible against the
  kernel's variance.

- **The cubic reading** adds no variance (its Φ is `1 − (πx)⁴/45` at low
  frequency), and errs 2–3 orders of magnitude less than the linear reading
  on point values of a smooth kernel, but between the samples it can go
  negative.

- **The band-limited readings** are exact for a smooth kernel that is well
  sampled: to 1e-15 at σ = 2.7 Δt, and 2.7e-9 at σ = 2 Δt. At σ = Δt, as
  for the rows of DESI's resolution matrix (Bolton & Schlegel 2010), no
  reading recovers the kernel: the band-limited reading misses by 7.2e-3,
  the Gaussian's own transfer function at the samples' Nyquist frequency,
  and the linear one by 5.7e-2 (`test_sampled_reading_table`). Undersampled
  or sharp, they ring, and between the samples they can go negative. Use
  `"bandlimited"` for point values of a smooth function (a profile
  tabulated from a formula, or a pixel response measured at sub-pixel
  offsets) and `"bandlimited-average"` for averages over bins as wide as
  the spacing (a histogram LOSVD).

- **The flat reading** (`"constant"`) is the histogram itself. It suits
  bin averages that are meant literally, as a kernel that is flat within
  each bin.

- **A pixel response given as a table** is point values of a smooth
  function, so `"bandlimited"`, and it already contains the pixel:
  `PRF.from_table` makes it a `PRF`, never an `LSF`, or the pixel is counted
  twice ([`lsf_and_prf.md`](lsf_and_prf.md)).

**Evaluation.**

- `kernels.sampled_transfer` evaluates `H` as a direct sum, at a cost of
  (frequencies) × (samples), which suits short kernels.

- A plan's `sampled_transfer` (`FFTPlan.sampled_transfer`, and
  `PixelPlan.sampled_transfer`, which calls it) evaluates the linear reading
  by interpolating the kernel onto the plan's working grid and taking one
  FFT. That is exact when the samples fall on grid nodes, matching the
  direct sum to 1e-12 (`tests/test_fft.py`,
  `test_sampled_transfer_matches_direct`), and otherwise accurate to second
  order in the grid step for smooth kernels. A kernel with sharp edges, like
  the top-hat, gets them rounded over one grid step; use its analytic
  transform instead. The band-limited readings vanish above `1/(2Δt)`, so
  it evaluates them as a direct sum over the plan's frequencies below that:
  exact for any offsets, at a cost that is small when Δt is coarse, which
  is when these readings matter. The cubic and flat readings are a direct
  sum over every frequency: exact, at a cost of (frequencies) × (samples).

- Measured on a Gaussian line smoothed by a Gaussian of σ = 40 km/s given
  every 15.3 km/s, off the plan's grid: read to match its samples
  (`"bandlimited"` for point values, `"bandlimited-average"` for bin
  averages), the result matches the closed form as closely as the analytic
  Gaussian's does (below 1e-10); read as
  straight lines, it misses by 2.8e-3 (points) and 4.2e-3 (bins)
  (`tests/test_fft.py`, `test_sampled_reading_line`).

**Properties.**

- The kernel need not be symmetric; an asymmetric kernel has a complex `H`.

- `H` is linear in `k` apart from the normalization, under every reading,
  so gradients with respect to the sample values come from autodiff with
  no extra code, even though no analytic shape parameter exists.

- An asymmetric kernel's mean is `Σ_j t_j k_j / Σ_j k_j` under every
  reading, since every Φ is even and flat at ν = 0. A plan restores the
  straight line it removes before the FFT shifted by the kernels' mean, so
  pass it as `mean=` to the plan's call (as for the Gauss-Hermite series).

## Kernels whose shape varies with wavelength

Any kernel here can be the K of an instrument in λ whose scale or shape
varies with λ, `LSF(sigma_lambda=..., transfer=..., reach=...)` or the same
for a `PRF` ([`lsf_and_prf.md`](lsf_and_prf.md)). Then `transfer(nu, lam)`
is K's transfer function at frequencies `nu` of shape `(1, F)` for the
profile at wavelengths `lam` of shape `(L, 1)`, returning `(L, F)`, and
`reach(lam)` its half-width at each λ. The analytic transfer functions in
`grasp.kernels` broadcast so when their widths are computed from `lam`; for
example, a fiber image whose radius `r_of(lam)` grows with λ:

```python
lsf = LSF(sigma_lambda=sigma_of,
          transfer=lambda nu, lam: kernels.projected_circle_transfer(nu, r_of(lam)),
          reach=r_of)
```

A sampled kernel's `sampled_transfer` takes one array of frequencies, so it
is called on the flattened frequencies and reshaped; `LSF.from_table` and
`PRF.from_table` do this for a table that is the same at every wavelength.
With the Gaussian factor G of at least 1.5 grid steps, the banded sums are
exact for sharp kernels too. On unit tones, the top-hat, rotation,
macroturbulence, projected circle, fiber LSF, exponential disk, generalized
Gaussian and Moffat, each convolved with G, err by at most 1.6e-11 up to 0.3
cycles per grid step, and the off-center slits, Gaussian and Moffat,
asymmetric, by 3.2e-11 and 2.6e-11; near the Nyquist frequency they err by
at most 3.2e-6, below the 1.5e-5 of the Gaussian alone. Without G, a top-hat
10 grid steps wide, summed at the nodes, errs by up to 8.5e-2
(`tests/test_direct.py`, `test_kernel_tones`).

## Validation

[`tests/test_kernels.py`](../tests/test_kernels.py) checks:

- each analytic transfer function against a numerical Fourier transform of
  its profile, to 1e-10, the Gauss-Hermite series' and the masked fiber's
  too, with their unit area; the series' mean, and its moments, which
  return h₃ and h₄;

- the macroturbulence profile against Gray's radial and tangential disk
  integrals, by quadrature, to 1e-12;

- J₁ against `scipy.special.j1` up to x = 3000, to 2e-11;

- the masked fiber against the projected circle when the mask clips nothing,
  and its profile's support;

- seeing clipped by a slit against quadrature, its area and mean too, for
  sources at, inside, on the edge of and beyond the slit, to 3.7e-14; at
  high frequency, against the jumps at its edges, to 7.6e-12 of |H|; its
  limits, the seeing's Gaussian and the slit's top-hat; and its profile's
  support;

- Moffat seeing clipped by a slit against quadrature, its area and mean
  too, to 2.4e-14; the 2D Moffat summed along the slit, to 7.0e-16; its
  default 128 nodes against 512, by oscillations across the slit; and its
  limits: the Gaussian slit as β grows, the unclipped Moffat in a wide slit,
  and the slit's top-hat;

- the projected exponential disk's profile against SciPy's K₁, to 1.7e-16
  of its peak, and against the disk summed along lines; and an inclined
  disk's projection against the profile at its scale length along the
  dispersion, to 2.2e-16;

- the diffraction kernels' profiles against the inverse transforms of their
  band-limited transfer functions, to 7.1e-16 of the peak; the projected
  Airy profile against SciPy's Struve function, to 4.1e-15; their FWHM;
  and their finite gradients at zero width, `−|ν|` and `−4|ν|/π`;

- a filled slit under each diffraction pattern, the inverse transform of
  `tophat_transfer` times the pattern's transfer function, against its
  closed form: Casini & de Wijn's eq. 24 for sinc², to 8.9e-16 of the
  peak, and for the projected Airy pattern the difference of its
  antiderivative across the slit, to 1.5e-10, the accuracy of SciPy's
  `it2struve0` ([`diffraction.md`](diffraction.md));

- the Lorentzian against the inverse transform of its transfer function,
  to 4.4e-16, and its gradient at zero width, `−2π|ν|`; the Voigt profile
  against SciPy's, to 3.9e-14, and its limits, the Gaussian and the
  Lorentzian;

- sampled kernels against the transforms of their interpolants, including
  an asymmetric one, to 1e-11, and the change in variance each reading
  makes;

- Robertson's fiber constants against his paper, and the generalized
  Gaussian against his AAOmega fit;

- gradients of every width and shape parameter (including ε, h₃, h₄, both
  widths of the masked fiber, the slit's σ (or FWHM and β), a and s, the
  disk's scale length, the diffraction kernels' δ, the Lorentzian's γ, the
  Voigt's σ and γ, and sampled values)
  against finite differences, to second order, and finite, zero gradients
  at zero width.

[`tests/test_fft.py`](../tests/test_fft.py) checks the Gauss-Hermite series
through a plan: a line on a sloped continuum against its closed form, on a
lattice (1.9e-13 at z = 0, 1.6e-12 at z = 0.1) and off any lattice by
spreading (9.5e-13), and narrower than a grid step (3.3e-13); the same for
the slit, centered and off center (3.5e-13); and the bare top-hat, rotation
and macroturbulence kernels on unresolved features, against the reference.
[`tests/test_smoother.py`](../tests/test_smoother.py) and
[`tests/test_direct.py`](../tests/test_direct.py) check the diffraction
kernels and the Lorentzian through the FFT and banded routes (The reach of
kernels with t⁻² wings, above), and
[`tests/test_reference.py`](../tests/test_reference.py) the reference's
sinc² and Lorentzian, by their antiderivatives.

## References

- Bolton, A. S. & Schlegel, D. J. 2010, PASP 122, 248: fiber PSFs, and
  resolution matrices.

- Cappellari, M. 2017, MNRAS 466, 798: the Gauss-Hermite series by its
  analytic transform.

- Casini, R. & de Wijn, A. G. 2014, arXiv:1409.0137: a filled slit under
  diffraction, for incoherent and coherent light
  ([`diffraction.md`](diffraction.md)).

- de Graaff, A. et al. 2024, A&A (arXiv:2308.09742): the resolving power
  of NIRSpec's micro-shutters for a point source, by Fourier optics.

- Gray, D. F. 2005, *The Observation and Analysis of Stellar Photospheres*,
  3rd ed.: rotation and radial-tangential macroturbulence.

- Rix, H.-W. & White, S. D. M. 1992, MNRAS 254, 389; Rix, H.-W. et al.
  1997, ApJ 488, 702: LOSVD families, and why the series has no h₁ or h₂.

- Olivero, J. J. & Longbothum, R. L. 1977, JQSRT 17, 233: an approximation
  to the Voigt profile's FWHM.

- O'Neill, E. L. 1956, JOSA 46, 285: the transfer function of an annular
  pupil (not built).

- Robertson, J. G. 2013, PASA 30, e048; 2017, PASA 34, e035: the projected
  circle and the fiber LSF; sinc² as the band-limited LSF.

- Trujillo, I. et al. 2001, MNRAS 328, 977
  ([astro-ph/0109067](https://arxiv.org/abs/astro-ph/0109067)): the Moffat
  index β ≈ 4.765 that best matches the PSF of atmospheric turbulence.

- van der Marel, R. P. & Franx, M. 1993, ApJ 407, 525; van der Marel, R. P.
  et al. 1994, MNRAS 268, 521 and 271, 99: the Gauss-Hermite series.

See [`references.md`](references.md) for what grasp takes from each.
