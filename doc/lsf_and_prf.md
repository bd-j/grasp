# The line-spread function and the pixel response function

A spectrograph images each wavelength of the light it receives onto a range
of positions on its detector, and the detector's pixels then average what
falls on them. These are two different steps, and confusing them applies the
pixel twice or not at all. grasp therefore keeps them apart, by analogy with
imaging, where the point-spread function (PSF) is distinguished from the
pixel-convolved, "effective" PSF:

- the **line-spread function (LSF)** is the profile of monochromatic light
  on the detector, *before* the pixels;

- the **pixel response function (PRF)** is a pixel's value for monochromatic
  light, as a function of the light's wavelength: the LSF averaged over the
  pixel.

This page describes the two, how grasp is told which it is given, the two
conventions for an instrument whose resolution varies with wavelength, and
how grasp applies such an instrument. The figures are made by
[`notebooks/lsf_and_prf.ipynb`](notebooks/lsf_and_prf.ipynb).

## One wavelength, and one pixel

![Monochromatic light spread over a detector's pixels by a Gaussian LSF, and
one pixel's response to light of every wavelength](figures/lsf_prf.png)

*Left: monochromatic light, 0.3 pixel from a pixel's center, spread by a
Gaussian LSF of σ = 0.6 pixel (blue); each pixel collects the light that falls
on it (bars). Right: one pixel's value as the light's wavelength moves across
it, the PRF (yellow), which is the LSF convolved with the pixel's top-hat;
the LSF itself (blue); and the LSF convolved with the pixel twice (dashed).
The dots are the pixels at left: each is the PRF at that pixel's offset from
the light.*

We use the following notation. A pixel p covers wavelengths `[a_p, b_p]`, of
width `Δ_p = b_p − a_p` and midpoint `c_p`; the kernel `K(λ, λ′)` is the light
of wavelength λ′ that lands at λ on the detector, per unit wavelength; and the
spectrum arriving at the instrument is `f(λ′)`, after any physical broadening
and the redshift. Then the spectrum on the detector, before the pixels, is

```text
g(λ) = ∫ K(λ, λ′) f(λ′) dλ′,
```

and pixel p's value is its average over the pixel,

```text
out_p = (1/Δ_p) ∫_{a_p}^{b_p} g(λ) dλ = ∫ R_p(λ′) f(λ′) dλ′,
R_p(λ′) = (1/Δ_p) ∫_{a_p}^{b_p} K(λ, λ′) dλ,
```

where `R_p(λ′)` is pixel p's response to light of wavelength λ′, its PRF. For
an LSF of constant width and pixels of one width, every pixel's PRF is the
same function of the offset `λ′ − c_p`: the LSF convolved with the pixel's
top-hat, of dispersion `√(σ² + Δ²/12)` for a Gaussian LSF of dispersion σ.
This is Robertson's (2017) model of a detector, and the analog of imaging's
effective PSF (Anderson & King 2000), whose value at an offset is a pixel's
value for a point source there. A row of the resolution matrix that DESI
provides with each extracted spectrum (Bolton & Schlegel 2010) is one pixel's
PRF.

## Telling grasp which it is given

grasp is told by type, never given a bare width
([`grasp.instrument`](../src/grasp/instrument.py)):

| Given | Includes the pixels? | grasp's outputs |
| --- | --- | --- |
| `LSF(...)` | no | averages the smoothed spectrum over each output pixel (`Pixels`), or takes it at each output wavelength (`Samples`) |
| `PRF(...)` | yes | takes the profile at each output pixel's midpoint in λ, with no further average; `Pixels` outputs only |

```python
lsf = grasp.LSF(sigma_lambda=lambda lam: lam / (2.355 * R_of(lam)))
smoother = grasp.Smoother(source, grasp.Pixels(edges), lsf=lsf)

prf = grasp.PRF.from_table(offsets, arc_line_profile, sigma=0.2)
smoother = grasp.Smoother(source, grasp.Pixels(edges), prf=prf)
```

**Applying the pixel twice** is the error to guard against. A PRF given as an
LSF is averaged over the pixels once more, which adds a variance `Δ²/12` (the
dashed curve above). For the instruments behind grasp's tests, if their
quoted resolutions were PRFs used as LSFs:

| Instrument | σ | Δ | σ grows by | a line as narrow as the LSF loses, of its depth |
| --- | --- | --- | --- | --- |
| NIRSpec, 2.2 px per FWHM | 0.93 px | 1 px | 4.7% | 2.3% |
| DESI at 5780 Å, R = 3200 | 0.77 Å | 0.8 Å | 4.4% | 2.2% |
| MILES, FWHM 2.5 Å | 1.06 Å | 0.9 Å | 3.0% | 1.5% |
| XSL UVB | 13 km/s | 10 km/s | 2.4% | 1.2% |

Giving an LSF where a PRF is meant errs by the same amounts the other way.
grasp cannot tell the two apart by looking at them, which is why the user must
say. Published resolutions rarely say which they describe either. A width
fitted with templates that were never averaged over the data's pixels has the
pixels in it, and so is closer to a PRF; DESI's quoted resolutions, for
example, are FWHMs of the PSF convolved with the CCD's pixels
(`tests/data/README.md` gives the evidence for each test instrument).

**A PRF given as a table.** An experiment usually supplies a PRF as numbers:
a line's response across the pixels, measured at many sub-pixel offsets (arc
lines at many pixel phases, as an effective PSF is built from many stars).
`PRF.from_table(t, k, sigma)` takes the samples `k` at offsets `t` (Å),
reads them as band-limited by default, and splits off a small Gaussian of
dispersion `sigma` (below). The same constructor makes a tabulated LSF,
`LSF.from_table`. Measured on a table of the response of 0.5 Å pixels to a
Gaussian LSF of σ = 0.5 Å, sampled every 0.1 Å, against the closed form for the
LSF's pixel averages: 9.4e-13 given as a PRF, and 4.6e-3, the pixel counted
twice, given as an LSF (`tests/test_direct.py`).

## Resolution that varies with wavelength

An instrument's resolution usually changes across a spectrum: DESI's
resolving power rises from about 2000 to 5000, and NIRSpec PRISM's from about
30 to 300. Then the kernel is different at each wavelength, and there are two
ways to say which width applies where (σ′ is `dσ/dλ`):

- **Output-centered,** `K(λ, λ′) = N(λ′ − λ; σ(λ))`, with N a Gaussian of the
  given dispersion. Each position on the detector sees the spectrum through a
  Gaussian of the width *there*. Each pixel's kernel integrates to one, so a
  constant spectrum is kept exactly. This is grasp's default, and the
  convention of its reference implementation and test truths.

- **Input-centered,** `K(λ, λ′) = N(λ − λ′; σ(λ′))`. Light of each wavelength
  is spread by the width at *that* wavelength. This is the physical picture
  of a spectrograph, which images each wavelength at its own place with the
  width found there; an LSF measured from arc lines is of this kind. Each
  wavelength's light sums to one over the detector, so flux is conserved
  exactly.

![The kernels three outputs see in each convention, under an LSF whose width
grows steeply with wavelength](figures/centered.png)

*The kernel seen by outputs at λ = 4, 10 and 16 (dotted), as a function of the
input wavelength λ′, when σ grows from 0.5 at λ = 0 by 0.1 per unit of λ: far
steeper than any real instrument, to make the difference visible.
Output-centered (solid), a Gaussian of the width at the output;
input-centered (dashed), each input's own Gaussian, evaluated at the output.*

Seen from one output, the input-centered kernel is shifted toward larger σ by
about `2σσ′`, skewed by about `6σ′`, and its area differs from one by `σ′²`
(1.010 in the figure, for σ′ = 0.1). So the two conventions differ at first
order in σ′, and each misses what the other keeps exactly at order `σ′²`.
On a forest of lines under an LSF with σ′ = 0.015, as steep as NIRSpec
PRISM's, the two differ by 1.9e-3 of the continuum; for the NIRSpec gratings,
DESI and MILES (σ′ ≈ 1e-5) the difference is about 1e-6
(`tests/test_direct.py`). grasp offers both, at the same cost:
`LSF(..., centered="output")`, the default, or `centered="input"`, and the
same for a PRF. An output-centered PRF is a row of the weight matrix below,
one pixel's response; an input-centered one is a column, how one wavelength
spreads over the pixels, as an arc line measures it.

## How grasp applies it: banded sums

No coordinate makes a kernel whose width varies with λ a single convolution,
so an FFT cannot apply it. grasp applies it directly instead. Smoothing is an
integral of the spectrum against a kernel, and over a grid an integral is a
sum: each output pixel is a weighted sum of the values of a band-limited
working grid within the kernel's reach of it,

```text
out_p = Σ_j W_pj f_j,      W_pj = R_p(λ_j) Δλ_j,
```

where `f_j` is the spectrum at the grid's node `λ_j`, after an FFT pass that
applies the physical kernels and the redshift, and `Δλ_j` the grid's step
there. The weights are computed once, when the plan is built, and a call is
one multiply and one add per weight. Only nodes within 8σ of a pixel have a
weight, so `W` is a banded matrix, whose band widens with σ.

![The banded weight matrix, as log of each weight, and three of its
rows](figures/banded_matrix.png)

*Left: the weights of 40 output pixels, each 2 grid steps wide, under an LSF
whose σ grows from 1.5 to 3.5 grid steps across them (`grasp.direct.banded_weights`);
the color is the base-10 logarithm of each weight, and white is no weight.
Right: three rows of the matrix, each one pixel's PRF at the grid's nodes.*

**Why a sum over the nodes is exact.** For a band-limited function, the
trapezoid rule over a uniform grid is exact for a Gaussian weight that spans
enough grid steps: its error is below `exp(−π²(σ/Δx)²/2)` times the function's
content near the Nyquist frequency, for a grid step Δx. Measured on unit tones,
which are band-limited, smoothed and averaged over pixels one σ wide:

| σ in grid steps | 0.3 cycles per step | 0.45 | 0.5 (Nyquist) |
| --- | --- | --- | --- |
| 1.0 | 2.2e-5 | 1.5e-3 | 3.7e-3 |
| 1.25 | 3.8e-8 | 3.4e-5 | 2.0e-4 |
| 1.5 | 1.7e-11 | 2.9e-7 | 4.5e-6 |
| 2.0 | 5.5e-14 | 3.8e-12 | 1.4e-16 |

So the weights need the LSF to span `MIN_SIGMA` = 1.5 grid steps. Real spectra
have far less than unit content near the Nyquist frequency: a library at 3
samples per FWHM keeps about 3e-4 of it there, so the error is about 1e-9.
Where the LSF is narrower than 1.5 steps of the working grid, as for a coarsely
sampled input whose own resolution is close to the LSF's, the FFT pass hands
over a grid an integer factor finer. That grid is exact too: the working
grid's values are band-limited, and padding their transform with zeros
evaluates the same function between the nodes.

**LSFs of other shapes.** A sum over the nodes is exact only for weights that
are smooth on the grid. A top-hat's edges, or a fiber image's, fall between
nodes, and the sum then misses by up to 8e-2 (top-hat), 2.2e-2 (fiber image)
or 1.1e-2 (rotation profile), at a FWHM of 10 grid steps. But every real
instrument blurs its LSF by some Gaussian, from its optics and its detector,
and a kernel K convolved with a Gaussian G of at least 1.5 grid steps is smooth
enough: every shape tried then errs less than a bare Gaussian does
(`tests/test_direct.py`). So grasp takes an LSF or PRF of any shape as
`K ⊗ G`: G by its dispersion (`sigma_lambda`), and K by its transfer function
and its reach (`transfer=`, `reach=`). grasp evaluates `K ⊗ G` at the nodes by
inverting the product of their transfer functions. K's scale and shape may
vary with λ too. Splitting off G has a second use: the input's own resolution
is subtracted from G in quadrature (below), which is exact for Gaussians and
for nothing else.

## The input's own resolution

An input that is already smoothed, such as a library at R = 10,000, should be
smoothed only by the difference between the instrument and its own
resolution. grasp subtracts the input's resolution from the instrument's
Gaussian factor in quadrature, in Å, in the observed frame:

```text
σ_eff(λ)² = σ(λ)² − σ_in,obs(λ)²,      σ_in,obs(λ) = (1 + z) σ_in(λ/(1 + z)),
```

where `σ_in` is the input's resolution in the rest frame. Its resolution is
given with the input, as a dispersion in velocity (`sigma_v`, for a library
of constant R) or in Å (`sigma_lambda`). Two conditions follow. First, the
instrument must be broader than the input everywhere; a plan refuses
`σ_eff² ≤ 0`. Second, the weights are fixed when the plan is built, but z may
vary within its bounds, so `σ_in,obs` must not depend on z. For constant R it
does not, `σ_in,obs(λ) = λ/(2.355 R)` at any z; a width constant in Å in the
rest frame is `(1 + z)` times broader in the observed frame, and a plan refuses
it unless z is fixed.

## What the test instruments' sources quote

Few sources say whether a quoted resolution describes the LSF or the PRF, so
most of these are inferred from how the value was measured. The evidence, with
quotes, is in [`tests/data/README.md`](../tests/data/README.md).

- **NGSL: an LSF.** Its Moffat profile was fitted with pixel integration.
- **MILES: a PRF, inferred.** Its 2.5 Å FWHM was fitted with templates
  rebinned to a scale finer than MILES's pixels.
- **XSL: leaning to a PRF, inferred,** for the same reason.
- **NIRSpec: ambiguous;** a design value of 2.2 pixels per resolution element.
- **UVES: ambiguous, leaning to a PRF.**
- **DESI: a PRF,** by the measurement's description.

The test truths use every quoted value as an LSF. That makes them consistent
test cases, but where a source quotes a PRF, the truth's instrument is broader
than the real one by a pixel's `Δ²/12`.

## References

- Anderson, J. & King, I. R. 2000, PASP 112, 1360: the effective PSF.
- Bolton, A. S. & Schlegel, D. J. 2010, PASP 122, 248
  ([arXiv:0911.2689](https://arxiv.org/abs/0911.2689)): resolution matrices
  for extracted spectra.
- Bryson, S. T. et al. 2010, ApJL 713, L97: Kepler's pixel response function.
- Robertson, J. G. 2017, PASA 34, e035
  ([arXiv:1707.06455](https://arxiv.org/abs/1707.06455)): detector sampling
  of an LSF.

See [`references.md`](references.md) for what grasp takes from each.
