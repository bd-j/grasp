# Usage: common cases

This page works through the cases grasp is built for, from a library smoothed
to a lower resolution to a galaxy model observed through a spectrograph whose
resolution varies, and the choices each involves. Every example runs as
written on the test spectra in `tests/data` (`tests/test_docs.py` runs them
all), which are cutouts of the C3K model library
([`c3k.md`](c3k.md)). The concepts are in [`overview.md`](overview.md),
[`sampling.md`](sampling.md) and [`lsf_and_prf.md`](lsf_and_prf.md).

Every example starts with:

```python
import sys

import jax
jax.config.update("jax_enable_x64", True)   # grasp requires 64-bit floats
import jax.numpy as jnp
import numpy as np

import grasp
from grasp import LSF, PRF, Pixels, Samples, Smoother, Stitched, kernels, sigma_from_R

sys.path.insert(0, "tests")
from testdata import load_input            # the test spectra, as dicts of arrays
```

## A library at a lower resolution

A native model spectrum, smoothed to R = 3000 and resampled at 2.5 samples per
FWHM, uniform in ln λ, as a new library. A Gaussian of constant R is constant
in velocity, so it is an `LSF(sigma_v=...)`: the instrument the new library
represents. The output is point values, which whoever uses the library will
read again, band-limited if they are wise.

```python
native = load_input("native_sun_cahk")          # R ≈ 300,000, 3830–4070 Å
step = grasp.CKMS / 3000 / 2.5                    # km/s: 2.5 samples per FWHM
new_wave = np.exp(np.arange(np.log(3880.0), np.log(4020.0), step / grasp.CKMS))

library = Smoother(Samples(native["wave"]), Samples(new_wave),
                   lsf=LSF(sigma_v=sigma_from_R(3000)))
flux_R3000 = library(jnp.asarray(native["flux"]))
```

There are no traced parameters, so the call takes the flux alone. Native C3K
lies on a lattice in ln λ (its stored wavelengths are rounded, which
`snap=True`, the default, takes into account), so the default band-limited
reading applies.

## A galaxy through a spectrograph

A composite stellar population at R = 15,000, broadened by a velocity
dispersion, redshifted, and observed through DESI's LSF, whose resolving power
rises from 2000 to 5000 across the spectrum, onto 0.8 Å pixels. The library's
own resolution is given with the input, and is removed from the instrument's.

```python
model = load_input("composite_R15k_desi")       # R = 15,000, 3000–9950 Å


def desi_sigma(lam):
    """Dispersion (Å) of DESI's LSF, from its resolving power."""
    R = np.interp(lam, [3600.0, 5780.0, 7570.0, 9824.0], [2000.0, 3200.0, 4100.0, 5000.0])
    return lam / (grasp.SIGMA_TO_FWHM * R)


edges = np.arange(4500.0, 6000.0, 0.8)           # observed pixel edges
galaxy = Smoother(Samples(model["wave"], sigma_v=sigma_from_R(15_000)), Pixels(edges),
                  lsf=LSF(sigma_lambda=desi_sigma),
                  bounds=dict(sigma_v=400.0, z=(0.2, 0.4)))
flux_obs = galaxy(jnp.asarray(model["flux"]), sigma_v=150.0, z=0.3)
print(galaxy.summary())
```

The bounds say which parameters the call takes, and how far they may go: the
plan's window must hold the widest kernel and every redshift. A call outside
them returns NaN. The LSF varies with λ, so it is applied after the FFT by
banded sums; `summary()` says so.

The model here is the stars alone. Sky left in the data by an imperfect
subtraction lies at zero redshift and is broadened by the instrument alone,
and a model that omits it biases σ_v. Sargent et al. (1978) found, with
their Fourier method, `Δσ_v/σ_v ≈ (3/2)(ΔN_s/N_s)(N_s/N_G)`, where
ΔN_s/N_s is the subtraction's error relative to the sky and N_s/N_G the
sky's strength relative to the galaxy's: an error of 20% in a sky as bright
as the galaxy changes σ_v by 30% ([`references.md`](references.md)). The
measured sky is already on the data's pixels, so a fit can include a
multiple of it without smoothing.

## A star, with rotation and macroturbulence

A native stellar spectrum near Hα, broadened by rotation and radial-tangential
macroturbulence, and observed at R = 80,000 onto 0.1 Å pixels. Rotation's
limb-darkening coefficient ε is given with `vsini` at each call.

```python
star = load_input("native_sun_halpha")          # 6500–6630 Å
uves = Smoother(Samples(star["wave"]), Pixels(np.arange(6530.0, 6600.0, 0.1)),
                lsf=LSF(sigma_v=sigma_from_R(80_000)),
                bounds=dict(vsini=50.0, zeta=10.0))
flux_star = uves(jnp.asarray(star["flux"]), vsini=5.0, epsilon=0.6, zeta=4.0)
```

The LSF is constant in velocity, so it joins rotation and macroturbulence in
one FFT. The 0.1 Å pixels are wider than the LSF's FWHM (0.08 Å), so pixel
averages, not point samples, are what matter here: point samples would miss by
up to 60% of the local flux ([`sampling.md`](sampling.md)).

## An irregularly sampled input

Point values on no lattice, such as an observed spectrum or a library uniform
in λ smoothed by kernels in velocity, cannot be read as band-limited: a plan
refuses them, and says why. The cubic spline is the next most accurate
reading, and straight lines the most local.

```python
rng = np.random.default_rng(1)
keep = np.sort(rng.choice(star["wave"].size, star["wave"].size // 3, replace=False))
wave_irregular, flux_irregular = star["wave"][keep], star["flux"][keep]

try:
    Smoother(Samples(wave_irregular), Pixels(np.arange(6530.0, 6600.0, 0.2)),
             lsf=LSF(sigma_v=sigma_from_R(20_000)))
except ValueError as error:
    print(error)   # "... cannot be read as band-limited; choose a reading ..."

irregular = Smoother(Samples(wave_irregular, reading="cubic"),
                     Pixels(np.arange(6530.0, 6600.0, 0.2)),
                     lsf=LSF(sigma_v=sigma_from_R(20_000)))
flux_irregular_obs = irregular(jnp.asarray(flux_irregular))
```

Off a lattice, grasp takes the reading's Fourier coefficients exactly, so the
only error is the reading's own ([`methods.md`](methods.md)).

## Wavelengths near a lattice

Stored wavelengths are often rounded copies of a uniform grid. Values within
0.01 of a step of a uniform lattice are taken to lie on it by default
(`snap=True`); if the model was computed at the stored wavelengths instead,
say so with `snap=False`:

```python
on_lattice = Samples(native["wave"])               # rounded copies of SYNTHE's grid
where_stored = Samples(native["wave"], snap=False)  # computed at the stored values
```

## A binned input

An input given as averages over pixels, such as a library rebinned to a
common grid, is `Pixels`. Here the bins are made from the native spectrum
itself: a `Smoother` with no kernels and pixel outputs is a rebinning, exact
for the input's reading.

```python
bins = np.arange(6505.0, 6625.0, 0.05)                       # 0.05 Å bins, uniform in λ
rebin = Smoother(Samples(star["wave"]), Pixels(bins))
binned = rebin(jnp.asarray(star["flux"]))

from_bins = Smoother(Pixels(bins), Pixels(np.arange(6530.0, 6600.0, 0.2)),
                     lsf=LSF(sigma_v=sigma_from_R(20_000)))
flux_from_bins = from_bins(binned)
```

The bins are uniform in λ, not in ln λ, so they lie on no lattice in the
velocity coordinate, and are read as flat within each bin (the default for
`Pixels`). Bins of one width in ln λ could be read as band-limited instead,
with `Pixels(edges, reading="bandlimited")`, which is far more accurate
([`sampling.md`](sampling.md)).

## An input with its own resolution

A library smoothed to a resolution of its own carries it with the input, as a
dispersion in velocity (`sigma_v`, km/s, for constant R) or in wavelength
(`sigma_lambda`, Å, constant or a table). grasp subtracts it in quadrature:
from the velocity Gaussian when there is no instrument in λ, or from the
instrument's Gaussian when there is one. With no instrument, the velocity
dispersion must be at least the input's; below it, the call returns NaN.
Only Gaussians count: an input coarser than the kernels' Gaussian part cannot
be brought to the output, however broad the other kernels are
([`lsf_and_prf.md`](lsf_and_prf.md), An input coarser than the kernels'
Gaussian part).

```python
opt = load_input("composite_R10k_opt")              # R = 10,000
out_wave = np.exp(np.arange(np.log(4200.0), np.log(6500.0), 30.0 / grasp.CKMS))
kinematics = Smoother(Samples(opt["wave"], sigma_v=sigma_from_R(10_000)), Samples(out_wave),
                      bounds=dict(sigma_v=300.0))
flux_sigma = kinematics(jnp.asarray(opt["flux"]), sigma_v=100.0)
too_narrow = kinematics(jnp.asarray(opt["flux"]), sigma_v=10.0)   # below the input's 12.7 km/s
assert np.isnan(too_narrow).all()
```

A resolution constant in Å in the rest frame, under an instrument in λ, is
`(1 + z)` times broader in the observed frame. It can be removed from the
instrument only at a fixed redshift, so with it the bounds must not include
`z` ([`lsf_and_prf.md`](lsf_and_prf.md)).

## A stitched library

A library stitched from segments of different resolution and sampling, such
as C3K's R3K library (R = 3000 below 9100 Å, R = 500 above), is described
segment by segment. Each segment is smoothed on its own lattice, with its own
resolution.

```python
r3k = load_input("composite_r3k_like")
blue = r3k["wave"] < 9100.0
library = Stitched([Samples(r3k["wave"][blue], sigma_v=sigma_from_R(3000)),
                    Samples(r3k["wave"][~blue], sigma_v=sigma_from_R(500))])
out_wave = np.exp(np.arange(np.log(8000.0), np.log(11000.0), 200.0 / grasp.CKMS))
stitched = Smoother(library, Samples(out_wave), bounds=dict(sigma_v=600.0))
flux_stitched = stitched(jnp.asarray(r3k["flux"]), sigma_v=400.0)
print(f"{np.sum(~stitched.valid)} outputs near the jump read both segments")
assert np.isnan(np.asarray(flux_stitched)[~stitched.valid]).all()
```

`stitched.valid` marks the outputs whose kernels reach across the jump, where
no single kernel reproduces the truth. They are NaN (`jumps="strict"`, the
default), so a fit that does not mask them fails loudly; with
`Stitched([...], jumps="pad")` they are filled from the segment on their side,
padded past the jump, and are finite but approximate.

## A pixel response function, or an LSF of another shape

An instrument's PRF, which already includes its pixels, is given as a `PRF`.
For an ideal pixel of width Δ under a Gaussian LSF, the PRF is that Gaussian
convolved with the pixel's top-hat, `K ⊗ G` with K the top-hat; so it must
give the same pixel averages as the LSF does:

```python
G, width = 0.25, 0.2                                          # Å
edges_prf = np.arange(6530.0, 6600.0, width)
top_hat = PRF(sigma_lambda=G, transfer=lambda nu, lam: kernels.tophat_transfer(nu, width),
              reach=lambda lam: np.full(np.shape(lam), width / 2))
with_prf = Smoother(Samples(star["wave"]), Pixels(edges_prf), prf=top_hat)
with_lsf = Smoother(Samples(star["wave"]), Pixels(edges_prf), lsf=LSF(sigma_lambda=G))
flux = jnp.asarray(star["flux"])
assert np.allclose(with_prf(flux), with_lsf(flux), rtol=1e-10)
```

A measured PRF, given as a table, is `PRF.from_table(t, k, sigma)`; see
[`lsf_and_prf.md`](lsf_and_prf.md). An LSF of another shape is given the same
way, as a kernel K convolved with a Gaussian G. A fiber-fed spectrograph whose
fiber image, of radius 0.15 Å, is clipped by a slit mask of half-width 0.1 Å,
and blurred by optics much sharper than the image. A blur this narrow leaves
the mask's transfer function large out to high frequencies, and its quadrature
then takes more nodes than the default 128 ([`kernels.md`](kernels.md), Masked
fiber):

```python
fiber = LSF(sigma_lambda=0.01,                                      # the optics' blur, Å
            transfer=lambda nu, lam: kernels.masked_fiber_transfer(nu, 0.15, 0.1,
                                                                   n_nodes=256),
            reach=lambda lam: np.full(np.shape(lam), 0.1))           # the mask's half-width
masked = Smoother(Samples(star["wave"]), Pixels(np.arange(6530.0, 6600.0, 0.1)), lsf=fiber)
flux_fiber = masked(jnp.asarray(star["flux"]))
```

## A point source in a slit

A point source fills a slit only when the seeing is much broader than the
slit. Otherwise the light that enters the slit is the seeing profile cut off
at the slit's edges, centered on the source: narrower than the filled slit
that arc lamps and sky lines measure, and moved when the source is off the
slit's center ([`kernels.md`](kernels.md), Seeing clipped by a slit). For a
slit 0.6 Å wide on the detector, seeing of FWHM 0.4 Å, a source 0.1 Å off
the slit's center, and optics of σ = 0.06 Å:

```python
w, seeing, s = 0.6, 0.4, 0.1                  # Å on the detector: slit width, seeing FWHM, offset
sigma_seeing = seeing / grasp.SIGMA_TO_FWHM
half = lambda lam: np.full(np.shape(lam), w / 2)       # K's reach: the slit's half-width
in_slit = LSF(sigma_lambda=0.06,                        # the optics' blur, Å
              transfer=lambda nu, lam: kernels.slit_transfer(nu, sigma_seeing, w / 2, s),
              reach=half)
filled = LSF(sigma_lambda=0.06, transfer=lambda nu, lam: kernels.tophat_transfer(nu, w),
             reach=half)
pixels = Pixels(np.arange(6530.0, 6600.0, 0.2))
flux = jnp.asarray(star["flux"])
flux_star = Smoother(Samples(star["wave"]), pixels, lsf=in_slit)(flux)
flux_arcs = Smoother(Samples(star["wave"]), pixels, lsf=filled)(flux)
shift = kernels.slit_mean(sigma_seeing, w / 2, s)
print(f"lines move by {shift:.3f} Å; Hα's core is {flux_star.min():.3f} in the slit, "
      f"{flux_arcs.min():.3f} under the arcs' LSF")
assert flux_star.min() < flux_arcs.min()
```

The star's LSF has a FWHM of 0.42 Å against the filled slit's 0.60 Å, so its
lines are deeper than the arcs' LSF predicts. Every line also moves by the
kernel's mean, 0.066 Å (3.0 km/s at Hα): the wavelength error of a source off
the slit's center, which over a short range of wavelength is the same as a
small change of redshift. The widths here are constants in Å. A slit width,
seeing and offset given in arcseconds become Å through the dispersion, which
varies with λ, so `transfer` and `reach` would compute them from `lam`. The
kernel is asymmetric when the source is off center, so it is given in λ, as
here; an LSF in velocity (`sigma_v=`) takes only symmetric kernels, so there a
centered source (`s = 0`) is the only choice.

## An extended source without a slit

Without a slit, each part of an extended source is dispersed from its own
position, so its spectrum is smoothed by its image, summed perpendicular to
the dispersion, as well as by the PSF ([`kernels.md`](kernels.md), Projected
exponential disk). A galaxy at z = 1 whose disk has a scale length of 0.2″
along the dispersion, through a grism of 46 Å per pixel of 0.13″, with a PSF
of σ = 0.06″, against a point source:

```python
per_arcsec = 46.0 / 0.13                  # Å per arcsec along the dispersion
h = 0.2 * per_arcsec                      # the disk's scale length along the dispersion, Å
psf = 0.06 * per_arcsec                   # the PSF's dispersion, Å
disk = LSF(sigma_lambda=psf,
           transfer=lambda nu, lam: kernels.exponential_disk_transfer(nu, h),
           reach=lambda lam: np.full(np.shape(lam), 36 * h))     # the light beyond: 1.1e-15
grism = Pixels(np.arange(11000.0, 16500.0, 46.0))
library = Samples(model["wave"], sigma_v=sigma_from_R(15_000))
flux = jnp.asarray(model["flux"])
flux_disk = Smoother(library, grism, lsf=disk, bounds=dict(z=(1.0, 1.0)))(flux, z=1.0)
flux_point = Smoother(library, grism, lsf=LSF(sigma_lambda=psf),
                      bounds=dict(z=(1.0, 1.0)))(flux, z=1.0)
roughness = lambda f: np.std(np.diff(np.asarray(f) / np.mean(f)))
assert roughness(flux_disk) < roughness(flux_point)
```

The disk's own FWHM, 2.514 h = 178 Å, is 3.6 times the PSF's 50 Å, so the
galaxy's spectrum is much smoother than a point source's: its scatter from
pixel to pixel is 0.8% against 2.1%. The disk's wings fall slowly, so its
reach is 36 h, beyond which they hold 1.1e-15 of the light; a reach of 10 h
costs less and leaves out 1.2e-4. The scale length is the disk's along the
dispersion: for a disk with scale lengths `h_maj` and `h_min` along its axes,
its major axis at an angle φ to the dispersion, it is
`√(h_maj² cos²φ + h_min² sin²φ)`, and an exponential disk's half-light radius
on the sky is 1.678 times its scale length. The PSF is the Gaussian G; a
diffraction-limited PSF's width grows as λ, and can be given as a function of
`lam`.

## A point source through a grism

From space, a slitless point source's LSF is the telescope's PSF, summed
perpendicular to the dispersion. For an unobstructed circular pupil of
diameter D that is the projected Airy pattern, whose scale is δ = λ/D on the
sky ([`kernels.md`](kernels.md), Diffraction). Through a grism of 46 Å per
pixel of 0.13″, δ in Å grows as λ, so the kernel is constant in velocity
and joins the FFT's product. A star, observed at 1.2–1.5 µm through a 2.4 m
pupil, with the optics' and the detector's blur as a Gaussian of 100 km/s:

```python
nir = load_input("composite_R10k_nir")            # R = 10,000, 7000–25,000 Å
per_arcsec = 46.0 / 0.13                           # Å per arcsec along the dispersion
delta = grasp.CKMS * 206265.0 / 2.4e10 * per_arcsec    # λ/D for D = 2.4 m, km/s: 912
fwhm = kernels.PROJECTED_AIRY_FWHM_OVER_DELTA * delta
point = Samples(nir["wave"], sigma_v=sigma_from_R(10_000))
grism = Pixels(np.arange(12000.0, 15000.0, 46.0))


def airy(reach):
    """The projected Airy pattern ⊗ the blur, read out to ``reach`` FWHM."""
    return LSF(sigma_v=100.0, transfer=lambda nu: kernels.projected_airy_transfer(nu, delta),
               reach=reach * fwhm)


flux_nir = jnp.asarray(nir["flux"])
flux_100 = Smoother(point, grism, lsf=airy(100))(flux_nir)
flux_30 = Smoother(point, grism, lsf=airy(30))(flux_nir)
assert np.max(np.abs(flux_30 / flux_100 - 1)) < 1e-3
```

The kernel's FWHM is 913 km/s, R = 328. Its wings fall as `t⁻²`, so no
reach holds all of its light: beyond 100 FWHM lies 1.3e-3 of it, and beyond
30 FWHM 4.3e-3. The plan applies the transfer function whole, and the reach
sets only how much of the input each output reads (kernels.md, The reach of
the diffraction kernels). Against a reach of 150 FWHM, these pixels change by
at most 7.1e-5 of the flux at 100 FWHM, and 2.2e-4 at 30 FWHM; after a cubic
in λ is fitted to the change and removed, by 6.4e-7 and 3.1e-6. The input
must cover the outputs ± the reach, here a factor of 1.36 in λ on each side
at 100 FWHM. With no blur and an input of no resolution of its own,
`sigma_v=0.0` would do: the transfer function is zero above `1/δ`, so the
FFT applies the kernel exactly, with no ringing. The input's resolution,
here R = 10,000, is removed from the Gaussian, so this example needs one.

## Gradients, compilation and batches

A call is compiled once, the first time, and is differentiable in the flux and
in every bounded parameter. `jax.vmap` maps it over spectra or parameters.

```python
model_flux = jnp.asarray(model["flux"])
data = galaxy(model_flux, sigma_v=150.0, z=0.3)
chi2 = lambda s, z: jnp.sum((galaxy(model_flux, sigma_v=s, z=z) - data)**2)
gradient = jax.grad(chi2, argnums=(0, 1))(140.0, 0.3)
grid = jax.vmap(lambda s: galaxy(model_flux, sigma_v=s, z=0.3))(jnp.linspace(50.0, 300.0, 8))
```

Build a `Smoother` once and reuse it for every parameter value. Its grids are
fixed when it is built, so its small errors barely change with the
parameters, and they cancel in the change a parameter makes, which is what a
fit's gradient sees ([`accuracy.md`](accuracy.md)).

## Accuracy against speed

Three options trade accuracy against speed ([`accuracy.md`](accuracy.md)):

- `interpolation=` and `upsample=`: how the outputs are evaluated from the
  smoothed spectrum, with no instrument in λ. By default it is exact
  (`"bandlimited"`) for band-limited readings, where it is also the
  fastest, and the cubic B-spline from a grid of step `h/4` for the others,
  which errs by at most `(5/128)(h/4σ)⁴` of a line's depth for a smoothed
  line of dispersion σ; with `interpolation="cubic"`, `upsample=8` makes it
  16 times more accurate, at about twice the cost of a call.

- `knots_per_sigma=`: with an LSF in λ, outputs denser than this many per σ
  of the LSF are interpolated from sums at knots (8 by default); `None` sums
  every output.

```python
narrow = dict(lsf=LSF(sigma_v=sigma_from_R(80_000)))         # σ = 1.6 samples of native C3K
outputs = Samples(np.linspace(6530.0, 6600.0, 2000))
flux = jnp.asarray(star["flux"])
exact = Smoother(Samples(star["wave"]), outputs, interpolation="bandlimited", **narrow)(flux)
for upsample in (4, 8, 16):
    cubic = Smoother(Samples(star["wave"]), outputs, interpolation="cubic", upsample=upsample,
                     **narrow)(flux)
    print(f"cubic from h/{upsample}: {np.max(np.abs(cubic - exact)):.1e} from the exact value")
```

With σ = 1.6 samples, the cubic from `h/4` is within 2.6e-7 of the exact
value (the continuum is about 1), from `h/8` within 1.6e-8 and from `h/16`
within 1.1e-9: each halving of the step gains a factor of about 16.

`accuracy()` bounds these errors before any call, and `summary()` prints
the bounds ([`accuracy.md`](accuracy.md), An a-priori estimate):

```python
for upsample in (4, 8, 16):
    smoother = Smoother(Samples(star["wave"]), outputs, interpolation="cubic",
                        upsample=upsample, **narrow)
    bounds = smoother.accuracy()
    print(f"cubic from h/{upsample}: at most {bounds['output']:.1e}")
print(bounds["reference"])
```

The bounds are 1.3e-6, 8.0e-8 and 5.0e-9, about five times the errors on
the solar spectrum: they are quoted for a single value one sample wide, the
sharpest line the input can hold, and C3K's lines are wider. An input that
gives its own resolution (`sigma_v=`) is bounded on a line of that width
instead. With kernels in the bounds, `accuracy()` takes the worst case they
allow, σ_v at its smallest; `smoother.accuracy(sigma_v=50.0)` evaluates the
bounds at a given value instead.

## Kernels beyond the named ones

The `Smoother` names a fixed set of kernels. Others, such as a measured LSF
constant in λ applied by FFT, go through the plans underneath, which take
any product of transfer functions (`grasp.fft`, `grasp.pixels`,
`grasp.direct`). For example, NGSL's LSF, a truncated Moffat profile of
constant width in Å, as samples, on 2.747 Å pixels:

```python
from grasp.pixels import PixelPlan

ngsl = load_input("native_sun_ngsl430")
plan = PixelPlan(Samples(ngsl["wave"], reading="cubic"), Pixels(np.arange(3900.0, 4200.0, 2.747)),
                 "wavelength", reach=41.2)
t = np.arange(-41.2, 41.2001, 0.01)                              # Å
moffat = kernels.moffat_profile(t, fwhm=3.54, beta=1.52, cutoff=41.2)
flux_ngsl = plan(jnp.asarray(ngsl["flux"]), plan.sampled_transfer(t, moffat))
```

Native C3K lies on no lattice in λ, so it is read as a cubic spline here. A
plan does not subtract an input's resolution from the caller's kernels; the
`Smoother` does that for its own.
