# Diffraction in a slit spectrograph's LSF

The line-spread function (LSF) of a slit spectrograph is often modeled as the
image of its slit blurred by a Gaussian. But the spectrograph diffracts, and
the diffraction pattern of a rectangular pupil is sinc², not a Gaussian. This
page describes where diffraction enters the LSF, how wide it is against the
slit, what the Gaussian stands for, when the light in the slit is coherent,
and why every LSF is band-limited, with what each means for grasp. The
kernels it uses are described in [`kernels.md`](kernels.md) (Top-hat, and
Diffraction: sinc² and the projected Airy pattern), and the closed forms
come from Casini & de Wijn (2014; [`references.md`](references.md)).

The page uses the following notation, with offsets t, widths and
frequencies ν in the working coordinate of [`kernels.md`](kernels.md) (Å,
or km/s):

- **w** is the full width of the slit's geometric image on the detector,
  times the dispersion.

- **δ** is the first zero of the diffraction pattern of the spectrograph's
  pupil, `δ = λ/(mN)` for a grating of N grooves illuminated, used in order
  m, as in [`kernels.md`](kernels.md). In angle it is λ/W, for a pupil of
  width W along the dispersion.

- **D** is the telescope's diameter, and **φ** the slit's width on the sky.

- **σ_G** is the dispersion of the Gaussian G of an LSF `K ⊗ G`.

## The LSF of a filled slit

Follow monochromatic light that fills the slit, as an arc lamp's or the
sky's does. The collimator and the camera image each point of the slit onto
the detector, but not sharply: the beam is cut off by the spectrograph's
pupil (the grating, or whichever smaller aperture bounds the collimated
beam), so each point becomes the pupil's diffraction pattern, P, centered on
its geometric image.
If the light is incoherent across the slit, the patterns from different
points add in intensity. The optics' aberrations and the detector's charge
diffusion then blur the result, and the pixels average it. In math,

```text
LSF = Π_w ⊗ P_δ ⊗ G,      H(ν) = sinc(νw) H_P(ν) exp(−2π²σ_G²ν²),
```

where `Π_w` is the top-hat of full width w, `P_δ` the diffraction pattern
of first zero δ and `H_P` its transfer function, G the Gaussian of the
remaining blur, ⊗ convolution, and `sinc(x) = sin(πx)/(πx)`. grasp applies
the pixel average separately ([`lsf_and_prf.md`](lsf_and_prf.md)). So the
diffraction pattern is convolved with the slit's image whatever else blurs
it; what the Gaussian stands for is discussed below.

P is the squared modulus of the Fourier transform of the light's amplitude
across the pupil. For a pupil lit uniformly over a rectangle it is sinc²,
and for a uniformly lit disk, summed perpendicular to the dispersion, it is
the projected Airy pattern. In a spectrograph fed by a telescope, the
collimator images the telescope's pupil onto the grating, so P is the
telescope's own diffraction pattern, at the scale it has on the slit: for an
unobstructed circular pupil, the projected Airy pattern rather than sinc². A
central obstruction or spiders change P ([`kernels.md`](kernels.md), What
they leave out). A pupil lit unevenly has weaker sidelobes and a more
Gaussian core; a fiber's output beam, whose edges focal ratio degradation
softens, is an example.

For sinc² the filled slit's LSF has a closed form (Wadsworth 1897, rederived
by Casini & de Wijn 2014 as their eq. 24):

```text
K(t) = [Si(2θ₋) + Si(2θ₊) − sin²θ₋/θ₋ − sin²θ₊/θ₊] / (πw),      θ± = π(w/2 ± t)/δ,
```

where Si is the sine integral. (The paper's form has a plateau of 1 in a
wide slit; dividing by w gives unit area.) The projected Airy pattern has an
analog, derived here. Its profile, `K(t) = δ H₁(z)/(π²t²)` with
`z = 2π|t|/δ`, is `(2/π) H₁(z)/z² dz` in z, and the Struve functions'
recurrences give `H₁/z² = H₀/(2z) − (H₁/z)′/2`. So its antiderivative is

```text
A(t) = ∫₀^t K = sign(t) {1/2 − [H₁(z)/z + I(z)]/π},      I(z) = ∫_z^∞ H₀(s)/s ds,
```

where H₀ and H₁ are the Struve functions of order 0 and 1, and I is
SciPy's `it2struve0`, π/2 at z = 0. The filled slit is then
`K(t) = [A(t + w/2) − A(t − w/2)] / w`.

grasp needs neither form, since the LSF is the product of transfer functions
that `grasp.kernels` already has. In velocity, for a slit whose image is 60
km/s wide (R ≈ 5000) and a pattern of δ = 1 km/s:

```python
w, delta = 60.0, 1.0                                               # km/s
lsf = LSF(sigma_v=15.0,                                            # the other blurs
          transfer=lambda nu: kernels.tophat_transfer(nu, w)
                              * kernels.projected_airy_transfer(nu, delta),
          reach=w / 2 + 100 * kernels.PROJECTED_AIRY_FWHM_OVER_DELTA * delta)
```

The reach follows [`kernels.md`](kernels.md) (The reach of kernels with t⁻²
wings): the slit's half-width plus 100 FWHM of the pattern.
`test_filled_slit_diffraction` checks the inverse transform of each product
against its closed form, for w = 0.3, 3 and 30 δ: to 8.9e-16 of the peak
for sinc², and to 1.5e-10 for the projected Airy pattern, whose closed form
is limited by SciPy's `it2struve0` (within 1.9e-9 of mpmath's at z = 30).

## How wide diffraction is

How large is δ against w? Casini & de Wijn write the resolving power of the
slit's image and of the diffraction pattern with the same factor of the
grating's angles (their eqs. 33 and 34), so the ratio of the two widths
depends on two angles only: the slit's width seen from the collimator,
`w_S/f_C`, and the pupil's diffraction width, `λ/W`, where `w_S` is the
slit's width, `f_C` the collimator's focal length and W the beam's width at
the pupil. When the spectrograph takes the telescope's beam and no more,
`W/f_C = D/F`, with F the telescope's focal length, and

```text
δ/w = (λ/W) / (w_S/f_C) = (λ/D) / φ,
```

where `φ = w_S/F`. That is, δ/w is one over the slit's width in units of
λ/D. The grating's anamorphic magnification multiplies both widths, and
cancels. The same ratio sets how far the diffraction limit of the resolving
power, mN, lies above the slit's: by `w/δ = φD/λ`. For a few cases
(`sandbox/slit-diffraction/widths.py`):

| Slit, telescope, λ | λ/D | δ/w | w/δ |
| --- | --- | --- | --- |
| 1″, 6.5 m, 500 nm | 0.016″ | 0.016 | 63 |
| 0.5″, 10 m, 2.2 µm | 0.045″ | 0.091 | 11 |
| NIRSpec's 0.2″ shutter, 6.5 m, 3 µm | 0.095″ | 0.48 | 2.1 |
| NIRSpec's 0.2″ shutter, 6.5 m, 5 µm | 0.159″ | 0.79 | 1.3 |

So behind a seeing-limited slit, δ is 1–10% of w. Diffraction then rounds
the top-hat's edges over about δ, and adds wings that fall as `t⁻²`. The
wings hold little light, but, as for the bare pattern, the light beyond a
reach R ≫ w falls only as `4δ/(π³R)`: for δ = w/50 it is 8.7e-4 beyond 3w
from the center, and 2.6e-4 beyond 10w (the script). Diffraction shapes the
LSF's core only for slits a few λ/D wide or narrower, such as NIRSpec's
shutters at long wavelengths or slits behind adaptive optics, and there the
light is also coherent across the slit (Coherent light, below).

## What the Gaussian stands for

If the pattern is not a Gaussian, why is an LSF so often modeled as the
slit's image convolved with one? There are two reasons. First, in a
seeing-limited spectrograph the other blurs are usually wider than δ: the
camera's aberrations and defocus, the detector's charge diffusion, and
flexure during an exposure are typically held to about a pixel, while δ is
a few percent of the slit's image, which spans 2–4 pixels. Several such
blurs convolved together tend toward a Gaussian, and when δ ≪ σ_G the core
of `P ⊗ G` is close to a Gaussian too. So G stands for the optics as a whole, with the
diffraction pattern hidden in its core ([`kernels.md`](kernels.md), How the
user gives grasp a kernel). Second, Gaussians are convenient: their widths
add in quadrature.

However, no Gaussian has P's wings. The `t⁻²` wings survive any
convolution, so a model with G alone gets the core right and leaves out the
wings' light, `4δ/(π³R)` beyond R as above. Including P in the product, as
in the example above, puts them back.

The second reason fails where the slit and diffraction have about the same
width. Casini & de Wijn compare the FWHM of the filled slit's LSF with the
quadrature sum `√(w² + δ²)` often used for it, taking δ as diffraction's
width (their Fig. 2). From their eqs. 24 and 17, for incoherent and
coherent light (below; the script):

| w/δ | 0.1 | 0.3 | 1 | 2 | 3 | 10 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FWHM / √(w² + δ²), incoherent | 0.883 | 0.865 | 0.799 | 0.916 | 0.960 | 0.996 | 1.000 |
| FWHM / √(w² + δ²), coherent | 0.882 | 0.853 | 0.668 | 0.560 | 0.821 | 0.945 | 0.996 |

The quadrature sum is right for a wide slit. In the diffraction limit it is
13% too large, since sinc²'s FWHM is 0.886 δ, and in between it is too large
by up to 25% for incoherent light (at w ≈ δ) and 80% for coherent light (at
w ≈ 1.9 δ). grasp never adds a K's width in quadrature: it subtracts the
input's resolution from G alone, which is exact for Gaussians
([`lsf_and_prf.md`](lsf_and_prf.md), The input's own resolution).

## Coherent light

All of the above assumes the light is incoherent across the slit, so that
the patterns from its points add in intensity. For coherent light they add
in amplitude: the field, not the intensity, is the slit's image convolved
with the pattern's amplitude, and the LSF is the field's squared modulus.
For a rectangular pupil, and a field of uniform amplitude across the slit,
Casini & de Wijn's eq. 17 gives

```text
K(t) ∝ [Si(θ₋) + Si(θ₊)]²,
```

with θ± as above. When w and δ are comparable it is narrower than the
incoherent LSF, by up to a factor of 1.64 in FWHM, at w = 2δ (the script).

A telescope makes even an extended, incoherent source partially coherent
in its focal plane, over about λ/D on the sky (the van Cittert–Zernike
theorem), and a point source's image is coherent throughout. So the light is
incoherent across a slit many λ/D wide, as every seeing-limited slit is, and
eq. 24 holds there. Where the two forms differ, w ≈ δ to 3δ, the slit is
one to three λ/D wide, and neither describes an astronomical source: an
extended source is partially coherent across it, and a point source's field
follows the Airy amplitude rather than a constant. The slit also diffracts
light outside the telescope's pupil as the collimator images it, which the
spectrograph partly loses. Such an LSF comes from a Fourier-optics model of
the instrument, as de Graaff et al. (2024) build for NIRSpec, and enters
grasp as a table (`LSF.from_table`; [`kernels.md`](kernels.md), Seeing
clipped by a slit). So grasp offers no kernel for eq. 17. It suits a
laboratory source, such as a laser, that fills a slit with uniform coherent
light.

## Every LSF is band-limited

For incoherent light, the transfer function of an optical system is the
autocorrelation of its pupil, so it is zero above W/λ, the pupil's width
over the wavelength, whatever the aberrations: they lower it within that
band, but cannot extend it (a standard result of Fourier optics; e.g.
Goodman 1996). In the spectrum's coordinate that frequency is 1/δ.
Coherent light is limited the same way: the pupil passes the field's
frequencies up to half of 1/δ, and the intensity, the field's squared
modulus, reaches 1/δ. Every other factor of
the LSF (the slit, the seeing, charge diffusion, the pixel's own
`sinc(νΔ)`) multiplies the transfer function, so none can extend the band
either. The LSF on the detector, averaged over pixels or not, is therefore
band-limited at `ν = 1/δ`. The Gaussian G is not band-limited, which is
unphysical far above 1/δ; with P in the product, that no longer matters.

The band limit rarely helps, though. A band-limited LSF is held exactly by
samples every δ/2, so it removes aliasing only for pixels of δ/2 or less.
For a slit whose image spans 2 pixels, the cutoff lies w/δ times above the
pixels' Nyquist frequency: 63 times for the 1″ slit in the table above, and
1.3–2.1 times for NIRSpec's shutters. Between the two, the transfer function
is the slit's sinc, whose sidelobes fall only as `ν⁻¹`, times G's and P's,
and that is what aliases. The band limit pays off only where δ is about a
pixel: slitless spectra from space, slits behind adaptive optics, and
NIRSpec at its longest wavelengths. There the diffraction kernels can stand
alone ([`kernels.md`](kernels.md), Diffraction).

For grasp, this means:

- **The FFT route** applies the product whole, with no ringing, if the
  working grid's Nyquist frequency reaches 1/δ, that is, for an input
  sampled every δ/2 or finer. For the 1″ slit above at R ≈ 5000, that is a
  step of about 0.5 km/s. On a coarser grid the product is cut where the
  slit's and G's factors are already small, as it would be without P.

- **The reach.** A band-limited LSF has no finite extent, and truncating it
  at a reach breaks the band limit, which is why grasp keeps H whole
  ([`kernels.md`](kernels.md), The reach of kernels with t⁻² wings).

- **The banded sums** in λ require a G of at least `MIN_SIGMA` = 1.5 grid
  steps, because a sum over the grid's nodes is exact only for weights with
  little content above the grid's Nyquist frequency
  ([`lsf_and_prf.md`](lsf_and_prf.md), Banded sums). In principle, a K
  band-limited at `1/δ ≤ 1/(2Δx)`, a δ of at least two grid steps Δx,
  meets that by itself. Whether `banded_weights` could then do without G
  has not been checked. It would matter only for the diffraction-limited
  cases above, and only for inputs with no resolution of their own, since
  an input's resolution is subtracted from G.

## References

- Casini, R. & de Wijn, A. G. 2014, arXiv:1409.0137: the filled slit's LSF
  under diffraction, for incoherent (eq. 24) and coherent (eq. 17) light,
  and the error of the quadrature sum.

- de Graaff, A. et al. 2024, A&A (arXiv:2308.09742): NIRSpec's
  micro-shutters, by Fourier optics.

- Goodman, J. W. 1996, *Introduction to Fourier Optics*, 2nd ed.: the
  optical transfer function (not read for grasp; cited by Casini & de
  Wijn).

- Wadsworth, F. L. O. 1897, Phil. Mag. 43, 317: the incoherent filled slit
  (not read for grasp; cited by Casini & de Wijn).

See [`references.md`](references.md) for what grasp takes from Casini & de
Wijn and from de Graaff et al.
