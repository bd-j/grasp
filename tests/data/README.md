# Test data

Realistic test cases for grasp, built from the C3K model library and the line
spread functions and pixel grids of real spectrographs. Everything here is
made by [`make_test_data.py`](make_test_data.py):

```sh
python tests/data/make_test_data.py    # in the `grasp` env; ~30 min
```

It needs the native C3K file and the NIRSpec FITS tables listed below, plus
`h5py` and `astropy`. The tests themselves only need NumPy, and load the
files with [`tests/testdata.py`](../testdata.py).

| Directory | Contents |
| --- | --- |
| `inputs/` | rest-frame input spectra that grasp smooths |
| `truths/` | the correct smoothed, redshifted, pixel-averaged results |
| `instruments/` | NIRSpec dispersion tables, converted from the JDox FITS files |
| [`summary.md`](summary.md) | every truth file, its pixels, parameter sets and convergence |

## Source spectra

- **Library:** C3K v2.3, grid `vt10_allfal` (microturbulence 1 km/s, tuned
  line list), solar metallicity, [α/Fe] = 0:
  `~/Projects/c3k-fsps-lib/output/c3k_v2.3/vt10_allfal/spec/c3k_v2.3_feh+0.00_afe+0.0.spec.h5`.
- **Coverage:** 3000–25000 Å, in 636,080 wavelengths.
- **Sampling:** SYNTHE's own output grid, uniform in ln λ at
  λ/Δλ = 300,000, so the sample spacing is h = 0.9993 km/s. The stored
  wavelengths are rounded, so the spacings vary by up to about ±1%, although
  every sample lies within 0.004 h of the uniform lattice. That lattice is
  SYNTHE's: uniform in ln(λ/nm), in steps of ln(1 + 1/300,000)
  (`synthe.for`), and the file stores its wavelengths in Å, rounded to
  1e-4 Å.
- **Properties:** how SYNTHE computes the spectra, what they contain near the
  Nyquist frequency, and what that means for smoothing them are in
  [`doc/c3k.md`](../../doc/c3k.md).
- **Stars:** the grid points nearest to the targets below.

  | name | target | grid point |
  | --- | --- | --- |
  | `sun` | 5800 K, log g 4.4 | 5750 K, 4.5 |
  | `kgiant` | 4500 K, 2.0 | 4500 K, 2.0 |
  | `adwarf` | 9500 K, 4.0 | 9500 K, 4.0 |
  | `mdwarf` | 3500 K, 5.0 | 3500 K, 5.0 |

- **Flux units:** the library's F_ν is converted to F_λ (∝ F_ν/λ²) and
  normalized to a median of 1 over 5450–5550 Å.
- **Composite "galaxy":** 0.2 `adwarf` + 0.4 `sun` + 0.3 `kgiant` + 0.1
  `mdwarf`, using the normalized F_λ.

## Inputs

All inputs are in the rest frame, in F_λ.

- **Native cutouts** (`native_<star>_<region>`) are the C3K samples
  themselves, with no input resolution. They are used for the
  high-resolution instruments (XSL, UVES) and for NGSL, whose Moffat LSF
  cannot be subtracted in quadrature from a Gaussian input resolution.
- **Uniform-resolution inputs** (`<mix>_R<R>_<use>`) are smoothed from the
  native spectrum with a Gaussian of constant R = λ/FWHM, and sampled
  uniformly in ln λ at 5 pixels per FWHM. They are stored compactly as
  `ln_wave0`, `dln_wave` and `flux`; the loader rebuilds `wave`. The input
  resolution is the `R` key.
- **Stitched inputs** have different resolution and sampling in different
  wavelength segments, like many model libraries. Each segment is smoothed
  from the native spectrum separately and sampled at its own density. The
  segments are described by `seg_kind` (`velocity`: `seg_value` is R;
  `wavelength`: `seg_value` is the FWHM in Å), `seg_lo` and `seg_hi`.
  - `composite_r3k_like` copies `segments_R3K.yml` of c3k-fsps-lib: R = 3000
    below 9100 Å and R = 500 above, at 2 pixels per FWHM.
  - `composite_mixed_stitch` switches resolution family: R = 10,000 below
    6000 Å and a constant 1.0 Å FWHM above, at 5 pixels per FWHM.

Each input is cut short where its own smoothing kernel would leave the native
range.

## Truths

Each truth file is named `<instrument>__<input>[suffix]` and holds one row
per parameter set (z, σ_v, v sin i). It is computed from the *native*
spectrum, not from the input, with [`grasp.reference`](../../src/grasp/reference.py):

1. **Physical broadening** in the rest frame: a Gaussian in velocity (σ_v)
   or Gray's rotation profile (v sin i, limb darkening ε = 0.6). It is
   evaluated on a grid uniform in ln λ with a step of 1% of the narrowest
   total kernel dispersion.
2. **Redshift**, by scaling the wavelengths by (1 + z). Flux densities are
   not rescaled.
3. **The instrument LSF** in the observed frame. It is a Gaussian, or a
   truncated Moffat for NGSL, and *output-centered*: the kernel at λ has the
   width of the LSF at λ. The result is averaged over each pixel by 8-point
   Gauss-Legendre quadrature, on sub-intervals no wider than half the total
   kernel dispersion (the core dispersion for the Moffat).

Every quoted instrument resolution is used as an LSF, before the pixels,
and the pixels then average it. The sources do not all quote one: some quote
a pixel response, which already includes the pixels (LSF or pixel response,
below; [`doc/lsf_and_prf.md`](../../doc/lsf_and_prf.md)). So the
truths are consistent test cases, but where a source quotes a pixel
response, the truth's instrument is broader than the real one by a pixel's
top-hat.

So a test that runs grasp on an intermediate-resolution input, subtracting
the input resolution, checks the whole chain against an answer that never saw
that input.

**Reading the native spectrum.** Where grasp reads the native cutout itself
by default as band-limited, the truth does too: XSL and UVES, whose LSFs are
constant in velocity, so in ln λ, where the cutout lies on SYNTHE's lattice.
There `reference.bandlimited` reads the samples on that exact lattice, with
a windowed sinc onto a grid 64 times finer (128 for the second computation,
below), which the stages then integrate piecewise-linearly. Everywhere else
the native spectrum is read as piecewise-linear: NGSL, whose Moffat is
constant in λ, where the cutout lies on no lattice, and the smoothed inputs
and their truths, which share that definition. Each truth file records its
reading.

**Convergence.** Each truth is computed twice, the second time with the
stage-1 step and the pixel sub-intervals halved. The finer result is stored,
and `convergence` records the largest per-pixel relative difference between
the two. It is ≤ 4e-6 for Gaussian broadening and ≤ 9e-6 for rotation,
whose sharp-edged profile converges more slowly. These are relative to the
local flux, including deep line cores. See [`summary.md`](summary.md).

**Pixels.** Each case keeps only the contiguous pixels whose kernels (8σ,
with 5% margin, plus the physical kernel's support) fit inside the input at
every z in the case.

**Instrument-free case.** `none__composite_r3k_like` has point samples at
`wave_out`, on a 50 km/s log grid, of the native spectrum smoothed by
σ_v = 400 km/s.

### File contents

| Key | Meaning |
| --- | --- |
| `edges` | observed-frame pixel edges (Å), or `wave_out` for point samples |
| `truth` | shape `(n_params, n_pix)` |
| `z`, `sigma_v`, `vsini` | one per row; velocities in km/s |
| `epsilon` | limb darkening of the rotation profile |
| `convergence` | one per row (see above) |
| `reading` | how the native spectrum was read: `bandlimited` or `linear` (see above) |
| `input`, `instrument` | names of the input file and instrument |
| `lsf_kind` | `wavelength` (`lsf_sigma` in Å), `velocity` (`lsf_sigma` in km/s), `table` (`lsf_wave` in Å and `lsf_R` = λ/FWHM, linearly interpolated), or `moffat` (`lsf_fwhm`, `lsf_beta` and truncation half-width `lsf_cutoff`, in Å) |

## Instruments

Values were checked against the sources below on 2026-11-11. Where a source
did not give a value, the value used is marked **assumed**.

| Instrument | LSF | Pixels | Sources and notes |
| --- | --- | --- | --- |
| `miles` | FWHM = 2.5 Å, constant in Å | 0.9 Å, 3525–7500 Å | Resolution: [MILES library page](https://research.iac.es/proyecto/miles/pages/stellar-libraries/miles-library.php), Falcón-Barroso et al. 2011. 0.9 Å/px: the instrument setups in Sánchez-Blázquez et al. 2006 ([astro-ph/0607009](https://arxiv.org/abs/astro-ph/0607009), Table 2); the released sampling is assumed to be the same. |
| `ngsl_g430l`, `ngsl_g750l` | Moffat, β = 1.52, core FWHM 3.54 Å (G430L) and 8.38 Å (G750L), constant in Å within a grating, truncated at ±15 detector pixels (41.2 Å, 73.2 Å) and renormalized | 2.747 Å and 4.879 Å; cutouts 3800–4300 Å (sun) and 6400–6900 Å (M dwarf) | Measured against XSL, with pixel integration, in the NGSL project (`~/Projects/ngsl/docs/LSF.md`, `common/lsf.py`). That fit is much better than a Gaussian: NGSL has a scattered-light halo with ~2.4% of the power beyond ±10 Å on G430L. The same β is used for G750L. |
| `xsl_uvb`, `xsl_vis`, `xsl_nir` | σ = 13, 11, 16 km/s, constant in velocity | log-λ at R = 30,000 (c/30,000 ≈ 10.0 km/s) | Resolution: [XSL DR3](https://arxiv.org/abs/2110.10188), Verro et al. 2022, quoted as σ, not FWHM (R = 9793, 11573, 7956), as measured for DR2 by [Gonneau et al. 2020](https://arxiv.org/abs/2001.03080), §4.2. Sampling: verified on the DR3 files in the NGSL project (`~/Projects/ngsl/docs/DATA.md`). Cutouts: Ca H&K, Ca triplet, CO bandheads. |
| `uves_cahk`, `uves_halpha` | R = 80,000 (FWHM), constant in velocity | 0.1 Å linear | R and coverage: [UVES POP](https://www.eso.org/sci/observing/tools/uvespop.html), Bagnulo et al. 2003, The Messenger 114, 10. The 0.1 Å grid is that of the copy the NGSL project uses (`~/Projects/ngsl/data/uves_pop`, `CDELT1` = 0.1 Å, files re-processed with model fits), whose usable resolution is R ≈ 18,000 at the Balmer break (`~/Projects/ngsl/docs/DATA.md`). ESO's own POP product is finer: 0.0125–0.015 Å per pixel by setting ([POP legend](https://www.eso.org/sci/observing/tools/uvespop/legend.html)). So the pixel, not the LSF, dominates here. Cutouts: Ca H&K and Hα. |
| `desi` | R(λ) continuous, piecewise linear: 2000 at 3600 Å, 3200 at 5780 Å, 4100 at 7570 Å, 5000 at 9824 Å | 0.8 Å, 3600–9824 Å | Per-arm R ≈ 2000–3200, 3200–4100, 4100–5000 and the 0.8 Å grid: [arXiv:2608.28740](https://arxiv.org/abs/2608.28740). Other DESI papers give R up to ~5500 at 9800 Å. The knots join the arm ranges at the overlap midpoints, where the arm values differ by ≲ 1%. |
| `prism`, `g140m`, `g235m`, `g395m` | R(λ) from the JDox tables: a resolution element of 2.2 detector pixels, taken as the FWHM | detector pixels from the dispersion dλ/ds; nominal ranges 0.60–5.30, 0.97–1.89, 1.66–3.17, 2.87–5.27 µm | [NIRSpec dispersers and filters](https://jwst-docs.stsci.edu/jwst-near-infrared-spectrograph/nirspec-instrumentation/nirspec-dispersers-and-filters); URLs and md5s are in the headers of `instruments/*.txt`. R = λ/(2.2·dλ/ds) exactly in all four tables. These are the nominal, uniformly illuminated curves; point sources reach higher R, up to about 1.9 times in G395H ([de Graaff et al. 2024](https://arxiv.org/abs/2308.09742), App. A), which is not modeled: the shutters are diffraction-limited, beyond `kernels.slit_transfer` ([`doc/kernels.md`](../../doc/kernels.md), Seeing clipped by a slit). |

### LSF or pixel response

Which of the two each source's value describes, checked on 2026-12-10
([`doc/lsf_and_prf.md`](../../doc/lsf_and_prf.md)). An LSF is the
profile before the detector's pixels; a pixel response includes them. Few
sources say which, so most verdicts are inferred from how the value was
measured. A width fitted by sampling a broadened template at the observed
pixels absorbs the pixels; one fitted with the template integrated over
them does not.

- **NGSL: an LSF.** Fitted to XSL spectra with pixel integration, and it
  "must be applied that way" (`~/Projects/ngsl/docs/LSF.md`).

- **MILES: a pixel response (inferred).** Falcón-Barroso et al. 2011
  ([arXiv:1107.2303](https://arxiv.org/abs/1107.2303), §2.2) fitted MILES
  spectra with pPXF against higher-resolution templates: "Before running
  pPXF, both the data and templates were re-binned to a common velocity
  scale of 25 km s−1." That is finer than the 0.9 Å pixels (36–77 km/s), so
  the templates were never averaged over a MILES pixel, and the fitted
  width absorbs it. Beifiori et al. 2011
  ([arXiv:1012.3428](https://arxiv.org/abs/1012.3428)) also fitted with
  pPXF "in the pixel scale", and got 2.54 Å. As an LSF, 2.5 Å would be
  about 2.42 Å, less one 0.9 Å top-hat in quadrature.

- **XSL: leaning to a pixel response (inferred).** Gonneau et al. 2020
  (§4.2.1): "The spectral resolution is described by the velocity
  dispersion measurements of the pPXF fit, as the template spectrum has a
  much higher resolution (R ∼ 500 000 …)." The fits were to the DR2
  spectra, sampled linearly at 0.15 Å (UVB, VIS) and 0.6 Å (NIR) by the
  pipeline, so whatever smoothed them before the fit (the detector's pixels
  and the pipeline's resampling) is in σ. Neither paper says how the
  templates were rebinned.

- **UVES: ambiguous, leaning to a pixel response.** Bagnulo et al. 2003
  (p. 10): "With a slit width of 0.5", the achieved spectral resolution
  R = λ/∆λ is about 80000", without saying how it was found. The UVES User
  Manual (P117, Fig. 2.7) gives R "measured … as part of the pipeline
  processing" from the FWHM of ThAr lines in detector pixels: about 80,000
  in the blue at 0.5″ (FWHM about 2.4 px), where the design predicts 65,000.
  If the quoted value is that measurement, it is a pixel response in the
  detector's pixels, and the LSF's R is 3–4% higher.

- **DESI: a pixel response.** Abareshi et al. 2022
  ([arXiv:2205.10939](https://arxiv.org/abs/2205.10939), §XIII.4), the
  source of the R values arXiv:2608.28740 quotes: "we measured the 2D PSF of
  each fiber… convolved this model with the CCD pixels, projected the model
  onto the dispersion axis, and then measured the FWHM of the profile." The
  pixels are the CCD's (about 0.6 Å per row), not the 0.8 Å output grid.
  DESI calls this the LSF: Guy et al. 2023
  ([arXiv:2209.14482](https://arxiv.org/abs/2209.14482), Fig. 13) note that
  the PSF "is not convolved with the pixel size, so this is different from
  the line spread function FWHM".

- **NIRSpec: ambiguous; a design value.** JDox: "The resolving power is
  computed assuming a spectral resolution element size of 2.2 pixels
  (typically a fully illuminated aperture for the IFU, the MOS and the FS
  mode 200 mas slits)." Jakobsen et al. 2022
  ([arXiv:2202.03305](https://arxiv.org/abs/2202.03305), §2.4) call it "an
  assumed spectral resolution element spanning 2.2 detector pixels", and
  the design makes the 200 mas slit "project to two pixels" (§2.1). The
  FITS headers say only "2.2-pixel spectral resolution element", not FWHM.
  No source says whether the 2.2 pixels are a FWHM, or before or after the
  pixels. As a slit's projected width, it is closer to an LSF.
