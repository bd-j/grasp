# References

What grasp takes from each source. The sources for instrument values in the
test data are listed in [`tests/data/README.md`](../tests/data/README.md).

## Robertson, J. G. 2017

"Detector sampling of optical/IR spectra: how many pixels per FWHM?",
PASA 34, e035 ([doi:10.1017/pasa.2017.29](https://doi.org/10.1017/pasa.2017.29),
[arXiv:1707.06455](https://arxiv.org/abs/1707.06455)). It quantifies how
pixel sampling and *pixel phase* (where a line falls within a pixel) bias
fitted line positions, widths and peaks, and how much noise they add.

- **Pixel integration.** A detector is modeled as the LSF convolved with a
  pixel-wide top-hat, then sampled at pixel centers. That is grasp's fused
  `sinc(νΔ)`, and it is why pixel integration is the default
  ([`methods.md`](methods.md), Output pixels).

- **2 px per FWHM is not the Nyquist limit.** Most LSFs alias at that
  sampling. Only a sinc² LSF (a diffraction-limited slit) is band-limited, at
  1.77 px/FWHM ([`sampling.md`](sampling.md)). grasp has it as
  `kernels.sinc2_profile` and `sinc2_transfer`, with the projected Airy
  pattern, a circular pupil's, which is band-limited at 2.00 px/FWHM
  ([`kernels.md`](kernels.md), Diffraction). For high-precision
  work he quotes Chance et al. (2005), 4.5–6.5 px/FWHM for a Gaussian LSF
  after pixel convolution, and HARPS, at 3.2 px/FWHM.

- **Pixel phase matters at low sampling.** Errors at ~2 px/FWHM depend on
  where features fall within pixels. So grasp's tests on undersampled cases
  scan sub-pixel shifts. Widths suffer most (§4, Figs 11 and 12): at
  1.5 px/FWHM and phase 0.5, the random error of a fitted width is 1.7×
  its finely sampled value for a Gaussian LSF, and almost 4× for the fiber
  LSF. Half-pixel dithering removes the aliasing.

- **Asymmetric LSFs** (§7; conclusion 6). Pixelization biases fitted
  wavelengths by an amount that depends on the pixel phase and that high
  S/N does not reduce. The bias is small for well-sampled symmetric LSFs,
  but "greatly increased by asymmetry in the LSF". This would apply to a
  Gauss-Hermite LSF with h₃ ≠ 0 ([`kernels.md`](kernels.md), Gauss-Hermite
  series; van der Marel & Franx 1993, below).

- **Simulate the actual LSF** rather than rely on rules of thumb. That is the
  role of grasp's test truths.

- **LSF forms** ([`kernels.md`](kernels.md)):
  - Gaussian, Lorentzian, and sinc².
  - The fiber LSF: the projected circle convolved with "the Gaussian that
    produces the minimum final FWHM". The paper gives no closed form; grasp's
    is `fiber_transfer`.
  - AAOmega's empirical profile `I = 0.28 exp(−0.1854 |p|^2.4174)`, with p in
    pixels. This is a generalized Gaussian.

## Robertson, J. G. 2013

"Quantifying resolving power in astronomical spectra", PASA 30, e048
([doi:10.1017/pasa.2013.26](https://doi.org/10.1017/pasa.2013.26)); "Paper
1" of the above. It shows that the FWHM measures resolution inconsistently
across LSF shapes, and puts resolving power on a consistent scale.

- **The projected circle** (Table 1): `K(x) = 2 √(a² − x²) / (π a²)` for
  `|x| ≤ a`, with FWHM `a√3` and equivalent width `πa/2`. This is grasp's
  `projected_circle_profile`, with `a` its radius `r`. He notes that the
  same profile is a narrow line broadened by a rapidly rotating star, which
  is grasp's rotation profile at ε = 0 ([`kernels.md`](kernels.md)).

- **The fiber LSF** (§6, Figs 6 and 7): the projected circle convolved with
  a Gaussian for the spectrograph's aberrations. A small blur *narrows* the
  FWHM, by up to 5%, because the flat top rounds off. For a circle of unit
  FWHM, the FWHM is least, 0.9494, under a Gaussian of FWHM 0.3259. That
  case is "the convolved projected circle" of both papers. grasp's
  constants `FIBER_SIGMA_OVER_RADIUS` and `FIBER_FWHM_OVER_RADIUS`, derived
  from the 2017 description, give 0.32591 and 0.94947 there: the same to
  his four digits (`test_fiber_lsf_robertson_2013`;
  [`kernels.md`](kernels.md)).

- **Resolving power on a consistent scale** (§§3–5). He uses two criteria.
  By the first, two lines are just resolved when each disturbs the other's
  fitted flux as much as two sinc² LSFs at the Rayleigh separation do. By
  the second, two LSFs resolve equally well when each measures a narrow
  line's wavelength equally well, at equal flux and noise. Each turns the
  FWHM into a resolution element, `δλ = α FWHM` for the first and
  `δλ = β FWHM` for the second. The values of β (Table 2) are 1.129 for
  sinc², 1.127 for a Gaussian, 1.605 for a Lorentzian (`kernels.lorentzian_*`), and 0.943 for the
  convolved projected circle. So at the same FWHM a fiber LSF resolves
  about 20% better than a Gaussian, and a Lorentzian about 30% worse.
  In grasp, R always describes a width: `R = λ/FWHM`
  ([`glossary.md`](glossary.md)). A resolving power
  quoted on Robertson's scale, `λ/(β FWHM)`, must be multiplied by β to
  give grasp's R.

## Bolton, A. S. & Schlegel, D. J. 2010

"Spectro-Perfectionism: an algorithmic framework for photon noise-limited
extraction of optical fiber spectroscopy", PASP 122, 248
([arXiv:0911.2689](https://arxiv.org/abs/0911.2689)). This is the extraction
method used by BOSS and DESI. An extracted spectrum is "not ... a model for
the flux of the observed source itself, but rather ... a properly calibrated
1D compression of the instrumental response to an observation of that
source" (§1).

- **Extraction** (§2, eqs. 2–4): the CCD pixels are `p = A f + n`, where f
  holds the amplitudes of monochromatic inputs at a discrete set of
  wavelengths `λ_ℓ`, and each column of A is the 2D image of one of them.
  Their spacing is set empirically, about 1.2–1.3 per CCD row in their
  tests; finer spacing makes the inversion singular.

- **Resolution matrix** (§3, eqs. 9–16). The solution f is deconvolved and
  rings. With `Q` the square root of its inverse covariance, `R = s⁻¹Q`
  has rows that each sum to 1 and is band-diagonal, and `f̃ = R f` has
  uncorrelated errors and the instrument's own resolution. A theoretical
  model is compared with the data as `R f`, each element of `f̃` "a
  weighted sum over the elements of the theoretical input spectrum".

- **For grasp.** R's rows are pixel responses that change with
  wavelength, one per extracted pixel, and they include the pixel
  ([`lsf_and_prf.md`](lsf_and_prf.md)). But they are not
  band-limited tables. They are defined only at the `λ_ℓ`, acting on the
  model's amplitudes there, about 3 per FWHM of the PSF core in the
  paper's tests (σ = 1.1 pixels), and the PSFs behind them are not
  band-limited (next item). So R is applied as given, a matrix on the
  model's values at the `λ_ℓ`, which grasp would make with the kinematics
  but no instrument, and with no further pixel average (not yet
  built). DESI's pipeline paper (Guy et al. 2023, Appendix D) applies
  R to the model's samples on its 0.8 Å grid, warns that resampling the
  model to the grid first is incorrect, and, for models with lines
  narrower than the grid, interpolates each row onto a finer grid
  ([`lsf_and_prf.md`](lsf_and_prf.md)). That interpolation is
  a reading of the rows, and DESI's rows are sampled about once per σ.
  Measured on a Gaussian row tabulated once per σ, as DESI's are (σ ≈ 0.8
  Å on the 0.8 Å grid; `tests/test_kernels.py`,
  `test_sampled_reading_table` and `test_sampled_reading_variance`): read
  as piecewise-linear it is 8.0% too broad
  in σ, with errors in its transfer function up to 5.7e-2; read as
  band-limited it has the right σ but errs by 7.2e-3, its transfer
  function at the grid's Nyquist frequency. So R is exact only as given,
  on the model's samples, and real rows, from PSFs that are not
  band-limited, would do worse.

- **Fiber PSFs** are "the convolution of a sharp 'top-hat' fiber image with a
  set of optical aberrations". So they are not band-limited, and the Nyquist
  criterion does not set their sampling (§2): "an appropriately critical
  extraction sampling must be made according to more empirical factors".
  This is Robertson's point too.

## de Graaff, A. et al. 2024

"Ionised gas kinematics and dynamical masses of z ≳ 6 galaxies from
JADES/NIRSpec high-resolution spectroscopy", A&A
([arXiv:2308.09742](https://arxiv.org/abs/2308.09742)). It measures the
gas kinematics of six galaxies at 5.5 < z < 7.4 with a forward model of
NIRSpec's micro-shutter array (`msafit`), which follows the light of the
source through the shutter, the spectrograph and the detector. Because the
model includes the source's morphology, "the point source resolution is of
relevance" (App. A), not the nominal one.

- **The point source's LSF** (§3.2, App. A). The PSFs are built by Fourier
  optics, "tracing monochromatic point sources through NIRSpec" at
  positions every 0.02″ across the shutter, and include "the diffraction
  and light losses ... caused by the masking by the micro-shutter slitlets
  and spectrograph pupil". The shutters' open area is about 0.2″ × 0.46″,
  JWST's PSF is diffraction-limited beyond 3.2 µm, and the detector's 0.1″
  pixels undersample it at all wavelengths. So "there is a strong variation
  of the PSF shape within the shutter", and "the position of the flux
  centroid within the shutter therefore strongly affects the shape of the
  flux distribution on the detector".

- **Against the nominal resolving power** (Fig. A.1). The JDox curves are
  pre-launch estimates "for a uniformly-illuminated slit". For a point
  source at the shutter's center, G395H's resolving power is "substantially
  higher": about 1.9 times the nominal at 2.9 µm, falling to about 1.5
  times at 5.1 µm (read from Fig. A.1), "due to the fact that the ratio
  between the spatial PSF FWHM and the slit width increases with
  wavelength". The point source's dispersion is σ ≈ 25–30 km/s at the
  wavelengths they fit (§4.1). They estimate a 10–20% systematic uncertainty
  in the PSF's FWHM, and caution that their LSF "does not include
  broadening that is usually introduced by the reduction pipeline when
  resampling and combining data from multiple exposures".

- **For grasp.** This is a point source in a slit, as for grasp's
  `slit_transfer` ([`kernels.md`](kernels.md), Seeing clipped by a slit),
  but in the regime that kernel leaves out: a slit about as wide as a
  diffraction-limited PSF, where the slit clips the field rather than the
  intensity. Such an LSF enters grasp as a table (`LSF.from_table`). grasp's
  NIRSpec test instruments take the JDox curves (`tests/data/README.md`),
  so they describe a uniformly illuminated shutter.

## Casini, R. & de Wijn, A. G. 2014

"On the Instrument Profile of Slit Spectrographs"
([arXiv:1409.0137](https://arxiv.org/abs/1409.0137)). They derive the LSF of a slit
spectrograph by the operator calculus of Fourier optics, for a slit filled
with incoherent or coherent light, with the grating (or the collimator's
smallest aperture) limiting the beam. They use it to test the common
estimate of the LSF's width as the quadrature sum of the slit's and
diffraction's widths. grasp takes the closed forms and the test; the
derivation is summarized in [`diffraction.md`](diffraction.md).

- **The incoherent LSF** (§II.A, eq. 24): the slit's image convolved with
  sinc², in closed form with the sine integral, Wadsworth's (1897) result.
  In grasp it is `tophat_transfer × sinc2_transfer`, and
  `test_filled_slit_diffraction` checks it against eq. 24 to 8.9e-16 of
  the peak. The same test checks the projected Airy pattern under a slit
  against an analog derived for grasp ([`diffraction.md`](diffraction.md)).

- **The coherent LSF** (§II, eq. 17): the square of the slit's image
  convolved with sinc, for a field of uniform amplitude across the slit.
  grasp does not build it: where it differs from eq. 24, the slit is one
  to three λ/D wide, and astronomical light there is neither uniform nor
  fully coherent ([`diffraction.md`](diffraction.md), Coherent light).

- **Two parameters** (§II): the LSF depends only on `γ_S = w_S/f_C`, the
  slit's width seen from the collimator, and `γ_G = λ/w_G`, the pupil's
  diffraction width, both multiplied by the anamorphic magnification
  `r = cos α/cos β`. These are grasp's w and δ. With their resolving powers
  in the seeing and diffraction limits (§III, eqs. 33–34), and a
  spectrograph that takes the telescope's beam and no more, they give
  `δ/w = (λ/D)/φ`, for a slit of width φ on the sky.

- **The quadrature sum** (Fig. 2): `√(γ_S² + γ_G²)` is right for
  `γ_S ≫ γ_G`, 13% too large in the diffraction limit, and too large by up
  to 25% (incoherent) and 80% (coherent) in between. Reproduced from eqs.
  17 and 24 (`sandbox/slit-diffraction/widths.py`): 25.2% at `γ_S = 0.95 γ_G`
  and 79.9% at `γ_S = 1.86 γ_G`. They also write that the incoherent FWHM
  exceeds the coherent "by as much as 40%". The same equations give up to
  64%, at `γ_S = 2 γ_G`, as their own two extremes, so close in `γ_S/γ_G`,
  imply.

- **Resolution and sampling** (§III, eqs. 25–31). For an LSF of FWHM Δ_LSF
  sampled by pixels of width δ_cam, with `ζ = Δ_LSF/δ_cam`, they propose a
  resolution element `Δλ(ζ) = δ_cam √(ζ² + 4 exp(−α ζ^q))`, with
  `α = ln(4/3)` and q between 2.5 and 3, a rule of thumb that is 2δ_cam for
  ζ ≲ 2 and Δ_LSF beyond. grasp does not use it: it applies the LSF and
  the pixels themselves, rather than estimating a resolution.

## Anderson, J. & King, I. R. 2000

"Toward High-Precision Astrometry with WFPC2. I. Deriving an Accurate
Point-Spread Function", PASP 112, 1360. *Not yet read in this project;
summarized from its well-known method.*

- **The effective PSF.** The instrument's PSF convolved with the pixel's
  response, so that its value at an offset Δ is a pixel's value for a point
  source at Δ. A row of grasp's banded weight matrix is the same thing for
  a spectrum ([`lsf_and_prf.md`](lsf_and_prf.md)).
- **Recovering it finely sampled** from many stars at different positions
  within their pixels. Arc lines at many pixel phases could do the same for
  a spectrograph's pixel response.

## Bryson, S. T. et al. 2010

"The Kepler Pixel Response Function", ApJ 713, L97. *Not yet read in this
project.* Kepler's name for the effective PSF: the response of a pixel to
a point source, as a function of the source's position
([`lsf_and_prf.md`](lsf_and_prf.md)).

## Gray, D. F. 2005

*The Observation and Analysis of Stellar Photospheres*, 3rd edition
(Cambridge University Press).

- **Radial-tangential macroturbulence** (§17.4, p. 433). Gray's model:
  fractions `A_R` and `A_T` of the surface move radially and tangentially,
  with speeds distributed as `exp(−(v/ζ)²)`. Each is projected onto the line
  of sight and integrated over the disk. grasp's
  `macroturbulence_profile` and `macroturbulence_transfer` are closed forms
  of that integral without limb darkening, where the two components give
  the same profile ([`kernels.md`](kernels.md)). The tests check them
  against Gray's θ-integrals by quadrature.
- **Its Fourier transform.** The 2nd edition (1992, p. 409) writes the
  profile in a different form (eq. 18.9), and gives its transform (eq. 18.10),
  `[1 − exp(−(πζν)²)]/(πζν)²` in grasp's notation. That is
  `macroturbulence_transfer` exactly. Since the tests check that grasp's
  profile and transfer function are a Fourier pair, grasp's profile is
  Gray's too.
- **Rotation profile.** Gray's rotational broadening profile with linear
  limb darkening ε, `rotation_profile` and `rotation_transfer`
  ([`kernels.md`](kernels.md)). Section and page not yet checked.

## Olivero, J. J. & Longbothum, R. L. 1977

"Empirical fits to the Voigt line width: A brief review", JQSRT 17, 233.
*Not read in this project.* The approximation to the Voigt profile's FWHM,
`f_V ≈ 0.5346 f_L + √(0.2166 f_L² + f_G²)`, as it is widely quoted. Checked
here against the exact FWHM of `voigt_profile`: within 2.4e-4 for every
`f_L/f_G` from 10⁻³ to 10³ (`notebooks/kernels.ipynb`; [`kernels.md`](kernels.md),
Lorentzian and Voigt).

## Sargent, W. L. W. et al. 1977 and 1978

"Velocity dispersions for 13 galaxies", ApJ 212, 326 (with Schechter,
Boksenberg and Shortridge; 1977ApJ...212..326S), and "Dynamical evidence
for a central mass concentration in the galaxy M87", ApJ 221, 731 (with
Young, Boksenberg, Shortridge, Lynds and Hartwick; 1978ApJ...221..731S).
The first introduces the Fourier quotient method for velocity dispersions.
The second applies it to M87 and NGC 3379 and tests it further; only its
§§III–V bear on grasp.

- **The Fourier quotient** (1977 §III, eqs. 1–2; 1978 eq. 8). The galaxy's
  spectrum G and a template star's S lie on one lattice in ln λ (1024
  channels of Δ ln λ = 7.5e-5, 22.5 km/s). The quotient of their discrete
  Fourier transforms is fitted by

  ```text
  G̃(k) / S̃(k) = γ exp[−½ (2πks/n)² + 2πikζ/n],   s = σ / (c Δ ln λ),   ζ = ln(1 + z) / Δ ln λ,
  ```

  where k is the frequency bin, n the number of channels, s and ζ the
  dispersion and the redshift in channels, and γ the strength of the
  galaxy's lines relative to the star's. That is the transfer function of
  a Gaussian LOSVD, with the redshift as a phase ramp, as in grasp's FFT
  route ([`methods.md`](methods.md)). The dispersion sets the modulus and
  the redshift the phase, so the fitted cz and σ_v are uncorrelated
  (r = 1e-8; 1978 §V, item 7). The line strength and the dispersion are
  not: r(γ, σ_v) = 0.4.

- **Preparing the spectra** (1977 §III). Channels not common to both
  spectra, and 64 more at each end, are set to zero. The rest are divided
  by their mean, the mean is subtracted, and a cosine bell tapers a
  fraction f = 0.2 of the data at each end, to keep the jump between the
  two ends, which the transform treats as periodic, from ringing into the
  low frequencies. grasp instead removes the straight line through its
  window's end values and tapers 16 samples, all outside the outputs
  ([`methods.md`](methods.md)). Note that the window multiplies the galaxy
  *after* its broadening and the template before it, so the quotient is
  the kernel's transform only approximately. A mask does the same, more
  strongly (below).

- **The band** (1977 eqs. 6–7; 1978 §IV). χ² is summed over
  k_L ≤ k ≤ k_H, weighted by the quotient's errors. Below k_L = 2/f = 10
  lie the differences between the two continua and the bell's own
  transform. In 1977, k_H is the first k at which `Σ_{l=k+1}^{k+5} Q/ΔQ`
  falls below 10, where the noise takes over. In 1978 it is fixed for each
  galaxy "to ensure uniformity" (80 for M87, 40 for NGC 3379), and both
  values fall where the Gaussian's transfer function is about 0.05. For
  M32 the 1977 fit used a fifth of the 512 frequencies, so its spectrum
  was "very much overresolved".

- **Noise in Fourier space** (1977 eqs. 3–5). For photon counts, each
  Fourier coefficient has a variance equal to the total number of counts,
  the same at every k. The window's effect on it follows (eq. 4), and the
  fractional errors of G̃ and S̃ add in quadrature in the quotient, to
  first order (eq. 5). Covariances between frequencies are not considered.
  The fits gave χ²/ν of 3 to 10, which the authors attribute to
  differences between the galaxy and template spectra, and perhaps to
  velocity distributions that are not Gaussian.

- **Tests** (1977 §IV; 1978 §V). Stars broadened by Gaussians of known σ,
  from 60 to 600 km/s, are recovered about 5% low (1977 Fig. 3).
  Different spectral regions, templates and bands of frequency agree.
  Noise added to the galaxy changes σ_v little down to about 10⁵ counts
  (1978 Fig. 7). Noise in the template matters more, because the quotient
  divides by S̃, which approaches zero at some k: the method failed with
  5 × 10⁵ counts or fewer in the template, and the authors ask for at
  least 10⁶. A noisy, featureless continuum up to ten times the galaxy's,
  added to it, left cz, γ and σ_v unchanged.

- **Sky subtraction** (1978 eq. 9). Sky left in the galaxy's spectrum, or
  subtracted in excess, changes σ_v by

  ```text
  Δσ_v / σ_v ≈ (3/2) (ΔN_s / N_s) (N_s / N_G),
  ```

  where ΔN_s/N_s is the subtraction's error relative to the sky (positive
  when sky is left in) and N_s/N_G the sky's strength relative to the
  galaxy's. The relation was found empirically, by adding sky to an M87
  spectrum. An error of 20% moved σ_v by 70 km/s, "either way, depending on
  the sign of the error" ([`usage.md`](usage.md), A galaxy through a
  spectrograph).

- **The method in a Monte Carlo** (a scratch check, 2026-12-29; scripts in
  `sandbox/fourier-quotient/`, untracked). The 1977 recipe was applied to
  the C3K Sun (`native_sun_ngsl430`), made by grasp onto the same 1024
  channels through a Gaussian LSF of 22 km/s, with Poisson noise in the
  galaxy and a noise-free template of the same star (so there is no
  template mismatch), over 400 realizations. Its scatter in σ_v is
  compared with the Cramér-Rao bound from a fit of the same pixels with a
  free amplitude, γ, z and a multiplicative Legendre polynomial of degree 4.

  - Eq. 7 as written, with the usual covariance of a least-squares fit,
    gives formal errors 0.96–1.28 times the actual scatter. That is two
    errors that cancel. Eq. 7 divides |Q − B|² by the variance of the whole
    complex value, half of which belongs to each of its real and imaginary
    parts, so the errors are overstated by √2. Corrected for that, they
    are 9–27% too small, because the window correlates neighboring
    frequencies and the fit takes them as independent.

  - The noise-based k_H costs information. For σ_v = 60 and 150 km/s with
    3 × 10⁵ counts in the galaxy, the scatter is 2.5 and 1.8–1.9 times
    the bound, and σ_v is 1.0–1.3% and 2.0–2.7% low (two sets of
    realizations). A k_H fixed where 2πks/n = 3.5 (at the true s) brings
    these to 1.2 times the bound and 0.1–0.3% low. With 3 × 10⁶ counts the scatter is 1.1–1.3 times the
    bound either way.

  - Three masked gaps of 31 channels each (set to the mean) raise the
    scatter to 1.3–2.1 times the bound, and bias σ_v by up to 1.2%, about
    its standard deviation.

  - A template with 10⁶ counts widens the scatter by 9–27%, with
    3 × 10⁵ counts in the galaxy.

- **Where the information on σ lies.** For a Gaussian kernel, white noise
  and a template whose transform has a flat modulus, the information on σ
  at each frequency goes as u⁴ exp(−u²), with u = 2πνσ (2πks/n above).
  It peaks at u = √2, where the transfer function is e⁻¹, and 97% of it
  lies below u = 2.45, where the transfer function is 0.05: the 1978
  cuts. The 1977 rule stopped at u = 1.39 for σ_v = 150 km/s and
  3 × 10⁵ counts, below which lies 43%.

- **For grasp.** grasp does not fit. A fit wholly in Fourier space would
  need the data on a lattice in ln λ, which means rebinning them (Rix &
  White 1992, below). With masks, or noise that varies along the spectrum,
  it would also need the covariance between frequencies, which is dense:
  that is the pixel-space χ² again, by Parseval's theorem (van der Marel
  et al. 1994, below). What grasp takes from these papers is where the
  information on a kernel's parameters lies, which says how accurate the
  smoothing must be, and two figures for the manual: the quotient against
  the Gaussian's transfer functions (1977 Fig. 2) and the recovery of a
  known σ (Fig. 3); both are in `TODO.md`. The cuts of the band have
  pixel-space counterparts, which belong to the fitting code, not to grasp
  (the user, 2026-12-29). The cut at k_L is a low-order polynomial, marginalized over.
  The cut at k_H is the noise's own weighting or, where the model is
  unreliable at high frequencies, a covariance for the model's errors
  (Czekala et al. 2015, ApJ 812, 128; not read in this project).

## Rix, H.-W. & White, S. D. M. 1992

"Optimal estimates of line-of-sight velocity distributions from absorption
line spectra of galaxies: nuclear discs in elliptical galaxies", MNRAS 254,
389 (1992MNRAS.254..389R). It fits a galaxy spectrum in pixel space with a
template broadened by the line-of-sight velocity distribution (LOSVD),
taken either as free samples or from a parametric family.

- **Pixel space rather than Fourier space** (§§2.3, 3). The broadened
  template is compared with the galaxy at its pixels, weighted by the
  noise. Unlike Fourier methods, this needs no tapering ("belling") of the
  spectrum's ends, and features in different parts of the spectrum do not
  "crosstalk". grasp serves the same kind of fit: it returns the model at
  the data's pixels.

- **The LOSVD as samples** (§3.1). The template is shifted by whole pixels
  in ln λ, and the coefficients of the M shifted copies (M ≈ 20–30) are the
  LOSVD; the model is linear in them. In grasp this is a sampled kernel
  (`FFTPlan.sampled_transfer`; [`kernels.md`](kernels.md)), also linear in
  its samples, with a transform that is exact for its piecewise-linear
  interpolant. The samples need not lie on the data's grid.

- **Rebinning** (§§3.1, 3.5). They rebin the data to uniform ln λ,
  accepting "a slight loss of information" and ignoring the correlated
  noise this creates. They warn that template and galaxy must be rebinned
  the same way, "otherwise the difference in the effective smoothing will
  systematically affect the derived LOSVDs". grasp never rebins the data:
  it carries the model to the data's pixels, with the pixel average made
  explicit ([`methods.md`](methods.md), Output pixels).

- **Parametric families** (§3.4): a Gaussian; a double Gaussian (six
  parameters), for a disk inside a hot spheroid; and, for the kurtosis of
  anisotropic systems, a Gaussian whose exponent differs from 2. The last
  is grasp's generalized Gaussian, with gradients in the exponent β
  ([`kernels.md`](kernels.md)). The Gauss-Hermite terms h₃ and h₄ are *not*
  in this paper; they come from van der Marel & Franx (1993) and Gerhard
  (1993), and are used with this fitting method by van der Marel et al.
  (1994), below.

- **Template mismatch** (§3.5). A 3% rms mismatch between galaxy and
  template gives errors of 2–3% of the LOSVD's peak, and at high S/N it
  can mimic a second component. Kernel-shape parameters fitted through
  grasp (β, or h₃ and h₄) are as exposed to this as theirs were.

## van der Marel, R. P. & Franx, M. 1993

"A new method for the identification of non-Gaussian line profiles in
elliptical galaxies", ApJ 407, 525 (1993ApJ...407..525V; vdMF below). It
introduces the Gauss-Hermite parameterization of the velocity profile
(the LOSVD), and fits it in Fourier space.

- **The series** (§2.2, eqs. 5–10). Any profile can be expanded about any
  Gaussian (γ, V, σ) as `(γ/σ) α(w) Σ_{j≥0} h_j H_j(w)`, with
  `w = (v − V)/σ` and `α(w) = exp(−w²/2)/√(2π)`; about the best-fitting
  Gaussian, h₀ = 1 and h₁ = h₂ = 0 (eq. 8). In practice they fix
  (h₀, h₁, h₂) = (1, 0, 0) and fit (γ, V, σ, h₃, h₄) together (eq. 9),
  which differs from the best-fitting Gaussian's moments only at second
  order in the h_j (eq. 10). The parameters' errors are nearly
  uncorrelated (eq. 11), their reason for preferring this to a double
  Gaussian.

- **The Hermite polynomials** (Appendix A, eqs. A4–A6):
  `H_j(w) = H_j^phys(w)/√(2^j j!)`, with `H_j^phys` the physicists'
  Hermite polynomials, so `H₃ = (2√2 w³ − 3√2 w)/√6` and
  `H₄ = (4w⁴ − 12w² + 3)/√24`. They are orthogonal under α²:
  `∫ H_m H_n α² dw = δ_mn / (2√π)`.

- **The Fourier transform** (eq. A7, from Gradshteyn & Ryzhik 7.376.1):

  ```text
  ∫ H_j(y) α(y) exp(2πify) dy = √(2π) i^j H_j(2πf) α(2πf).
  ```

  Each term of the series transforms into itself. This is the closed form
  that grasp's Gauss-Hermite kernel uses (`kernels.gauss_hermite_transfer`). With
  grasp's convention, `exp(−2πiνt)`, the factor `i^j` becomes `(−i)^j`.

- **Moments** (§2.4, eqs. 15–18). To lowest order in h₃ and h₄, the area
  is `γ(1 + (√6/4) h₄)`, the mean `V + √3 σ h₃`, the dispersion
  `σ(1 + √6 h₄)`, the skewness `4√3 h₃` and the kurtosis `3 + 8√6 h₄`. For
  the series itself the area and mean are exact, which grasp's unit area
  and its mean shift use. h₃ > 0 puts the peak at negative w and the tail
  at positive w (Fig. 1). The wings "can be slightly negative", so they
  compute moments from `max(L, 0)` (eq. 16): "Even though negative wings
  are unphysical this is no great disadvantage of our method."

- **Fourier fitting** (§§2.1, 4). χ² is summed over wavenumbers between
  an upper cutoff, beyond which the instrument leaves no information, and
  a lower one, below which an inverted cosine bell filters out the
  continuum subtraction's residue. That filter shifts h₃ and h₄ by ±0.02
  to 0.03, about as much as template mismatch does (Table 2), and spoils
  the orthogonality a little. Pixel-space fits (Rix & White 1992; van der
  Marel et al. 1994) have no such filter.

- **Gerhard (1993)** (end of Appendix B) used the series independently,
  but about the profile's true dispersion rather than the best-fitting
  Gaussian's, and there is no simple relation between the two sets of
  coefficients. pPXF and the field follow vdMF (Cappellari 2017).

## van der Marel, R. P. et al. 1994 (Papers I and II)

"Velocity profiles of galaxies with claimed black holes – I. Observations
of M31, M32, NGC 3115 and NGC 4594", MNRAS 268, 521 (with Rix, Carter,
Franx, White and de Zeeuw; 1994MNRAS.268..521V), and "– II. f(E, L_z)
models for M32", MNRAS 271, 99 (with Evans, Rix, White and de Zeeuw;
1994MNRAS.271...99V). Paper I measures velocity profiles with the
Gauss-Hermite series of van der Marel & Franx (1993; vdMF) and the
pixel-space fit of Rix & White (1992).

- **The Gauss-Hermite series** (I, eq. 2):

  ```text
  L(v) = (γ/σ) α(w) [1 + Σ_{j=3}^{N} h_j H_j(w)],   w = (v − V)/σ,
  α(w) = exp(−w²/2) / √(2π)
  ```

  where `L(v)` is the velocity profile (the LOSVD), v the line-of-sight
  velocity, γ the line strength, V and σ the mean and dispersion of the
  Gaussian term, and `H_j` the Hermite polynomials of vdMF's Appendix A,
  orthogonal under the weight α². The even `h_j` describe symmetric
  departures from a Gaussian and the odd ones antisymmetric departures;
  h₃ is the lowest-order antisymmetric term (skewness) and h₄ the
  lowest-order symmetric one (kurtosis). They use N = 6.

- **Coefficients are moments** (II, eqs. 20–21). For any (γ, V, σ), the
  full series (from j = 0) converges to the profile when the `h_j` are its
  Gauss-Hermite moments, `h_j = (2√π/γ) ∫ L(v) α(w) H_j(w) dv`. Taking
  (γ, V, σ) as the best-fitting Gaussian gives h₀ = 1 and h₁ = h₂ = 0,
  which is why the series starts at h₃.

- **The `H_j`** are vdMF's (above). For a series built with them, the
  moments of eq. 21 return the coefficients to 1e-10 (measured in a
  scratch script, 2026-12-19).

- **Pixel or Fourier space** (I, §3.3). By Parseval's theorem the two χ²
  are the same, and the two codes agree "to a high level of accuracy". The
  authors prefer pixel space, which needs no tapering and masks emission
  lines simply.

- **Negative wings** (II, §5.2). The series "can have slightly negative
  and oscillatory wings". To compute its classical moments (mean, rms and
  skewness), they set the profile to zero beyond its first zero on each
  side of the mean.

- **For grasp.** grasp's Gauss-Hermite kernel is this series with h₃ and
  h₄, of unit area, applied by its closed-form transfer function
  ([`kernels.md`](kernels.md), Gauss-Hermite series). The moments of eq. 21
  return its coefficients (`test_gauss_hermite_moments`). With h₃ ≠ 0 the
  kernel's mean moves by `√3 σ h₃ γ`. This shift is why Paper I finds the
  mean streaming velocity lower than the V of the best-fitting Gaussian:
  there h₃ has the opposite sign to V. grasp's plans restore the straight
  line they remove shifted by it (`mean=`).

## Saha, P. & Williams, T. B. 1994

"Unfolding kinematics from galaxy spectra: a Bayesian method", AJ 107,
1295 (1994AJ....107.1295S). The LOSVD (their "broadening function") is
fitted by Metropolis sampling of its posterior, either in about 40 free
velocity bins with a prior against troughs, or as a parametric
"quasi-Gaussian".

- **The original pixels** (§§1, 3). They fit the galaxy spectrum on its
  own CCD pixels, because rebinning "the low S/N galaxy spectrum would
  introduce correlations in adjacent bins", and contaminated pixels can
  then simply be left out. The model is linear in the binned LOSVD `B_m`:
  `d_i ≈ Σ_m R_im B_m` (eq. 12), where `R_im` convolves the template with
  velocity bin m and maps the result onto galaxy pixel i, through the
  slit's tilt and S-distortion. So χ² is quadratic in `B_m`, and its
  coefficients are computed once (eqs. 13a–b). grasp's banded weight
  matrix is the same kind of operator for a fixed kernel, and a sampled
  kernel is linear in its samples, so a fit built on grasp could do the
  same.

- **The quasi-Gaussian** (§4, eqs. 16–18):

  ```text
  f(x) = (1 + ν x²)^(−1/μ),   x = (v − v₀)/σ,   ν = exp(μ/2) − 1,
  B(v) = f[x − δ f(x)]
  ```

  where μ runs from a Gaussian (μ → 0, with σ its dispersion) to a
  Lorentzian (μ = 1), σ is always the half-width at 1/√e of the peak, and
  the shear δ skews the profile. Unlike the Gauss-Hermite series, "this
  nearly Gaussian model is always non-negative". Its symmetric part is
  grasp's Moffat, with β = 1/μ and α = σ/√ν
  ([`kernels.md`](kernels.md)). The shear leaves it no closed-form
  transform, so in grasp it would be a sampled kernel. Its transform
  normalizes it, and gradients in μ and δ flow through the samples, as
  for the generalized Gaussian. It is the alternative if the
  Gauss-Hermite series' negative wings matter ([`kernels.md`](kernels.md),
  Gauss-Hermite series).

- **The rest** (the posterior sampling, the prior against troughs, and
  the template built by least squares) belongs to the fit.

## Rix, H.-W. et al. 1997

"Dynamical modeling of velocity profiles: the dark halo around the
elliptical galaxy NGC 2434", ApJ 488, 702 (with de Zeeuw, Cretton, van der
Marel and Carollo; 1997ApJ...488..702R). Schwarzschild orbit-superposition
models are fitted to the Gauss-Hermite moments of observed velocity
profiles. Only §§2.2–2.3 bear on grasp.

- **Why h₁ and h₂ appear** (eqs. 9–12). Here the moments `h_m`, m = 1, …, M
  (M is typically 4), are taken about a fixed (V_l, σ_l) at each position
  l, because moments add linearly over orbits while V and σ do not. To
  first order in ΔV/σ, Δσ/σ and the higher `h_m`,

  ```text
  Δh₁ = −ΔV / (√2 σ),   Δh₂ = −Δσ / (√2 σ),
  ```

  where ΔV and Δσ are errors in V_l and σ_l. That is, h₁ and h₂ carry the
  mean and the dispersion. The observed profiles have h₁ = h₂ = 0, by the
  choice of (V_l, σ_l) as their best-fitting Gaussians. h₀ measures the
  line strength, and is not fitted. A check of eq. 12: a Gaussian 0.1%
  wider than the σ the moments are taken about has h₂ = 7.064e-4, against
  7.071e-4 from the formula.

- **For grasp.** A kernel with σ and h₂ both free is degenerate to first
  order, so grasp's series has h₃ and h₄ only (the user, 2026-12-19).

- **The rest**, including the orbit library, the non-negative least
  squares fit and the FFT convolution of model images with the seeing (in
  space, not wavelength), has no counterpart in grasp.

## Cappellari, M. & Emsellem, E. 2004

"Parametric recovery of line-of-sight velocity distributions from
absorption-line spectra of galaxies via penalized likelihood", PASP 116,
138 ([arXiv:astro-ph/0312201](https://arxiv.org/abs/astro-ph/0312201)).
The original pPXF.

- **Conventions** (§2, eqs. 3–4). The spectra are rebinned to uniform
  ln λ. The LOSVD is vdMF's series with M = 4, starting at h₃, with no h₁
  or h₂. It is not normalized to unit area: the template weights absorb
  its area.

- **The convolution's numerics are not described.** The simulations
  (§3.1) oversample the spectrum 30 times by smooth interpolation,
  convolve, and integrate over the 60 km/s SAURON pixels. For fits of
  (V, σ) first, whose bias is the subject there, "no improvement is
  observed if the template is oversampled before convolving it with a
  well sampled LOSVD". Cappellari (2017) later found that oversampling
  biases σ low.

- **The penalty** (§3.3, eqs. 6–12): `χ²_p = χ² (1 + λ² D²)`, with
  `D² ≈ Σ h_m²` (eq. 8) the rms deviation from the best-fitting Gaussian,
  applied by perturbing the residuals, and typically λ = 0.7. It pulls
  h₃ and h₄ toward 0 where the data cannot constrain them.

- **Degeneracies** (§3.1). When the LOSVD is not well sampled, "an
  asymmetry in the profile can be compensated, during the Gaussian fit,
  by a small V shift, while a symmetric deviation from a Gaussian is
  nearly equivalent to a change of σ". Below σ ≈ 2 pixels a
  curved valley in χ² couples σ and h₄ ("The Nyquist critical frequency
  for h₄ is ~σ/2").

- **For grasp.** The penalty belongs to a fit; `D² ≈ Σ h_m²` would serve
  as a prior in a fit built on grasp. The σ–h₄ valley is the
  undersampled cousin of the exact first-order degeneracy between σ and
  h₂, which is why grasp leaves h₂ out.

## Cappellari, M. 2017

"Improving the full spectrum fitting method: accurate convolution with
Gauss-Hermite functions", MNRAS 466, 798
([arXiv:1607.08538](https://arxiv.org/abs/1607.08538); read from the
arXiv source). An updated summary of pPXF, then the fix for kinematics
when σ is below the velocity step of the pixels.

- **The problem** (§4.2). pPXF convolved its templates with the LOSVD
  sampled at the pixel centers (eq. 31), as IDL's `GAUSS_SMOOTH`, SciPy's
  `gaussian_filter` and Astropy's `Gaussian1DKernel` do. Below
  σ ≈ Δx/2 such a kernel is a poor LOSVD: centered on a pixel at
  σ = Δx/2 it is (0.14, 1, 0.14). In his tests, with pixels of
  σ_inst = 70 km/s, velocity errors grew from 0.3 km/s to 20 km/s.
  Oversampling the template by interpolation recovered V but biased σ
  low, like a 3% overestimate of σ_inst, because the interpolated
  template is smoother than the real spectrum. Integrating the LOSVD over
  the pixels instead "is *not* a correct solution": it adds a convolution
  with a pixel-wide box.

- **The fix** (§§4.3–4.4). Multiply the template's FFT by the analytic
  Fourier transform of the Gauss-Hermite LOSVD (eq. 38), whose terms are
  eigenfunctions of the transform (vdMF, eq. A7). A velocity is then a
  phase. V and σ came out unbiased at every σ he tried. It works, he
  argues, because the templates are band-limited by their Gaussian LSF
  and Nyquist sampled, so they are "completely determined by their
  samples". For templates whose LSF is constant in km/s, the
  resolution-matching Gaussian joins the same transform, as
  `σ² → σ² + σ_diff²`.

- **Conventions** (eqs. 13–15). vdMF's form, with
  (h₀, h₁, h₂) = (1, 0, 0) and `H_m = H_m^phys/√(m! 2^m)`, not normalized
  to unit area. His Fourier convention is `exp(+iωt)`, hence `i^m` where
  grasp has `(−i)^m`.

- **Velocity** (eqs. 6–8): `V ≡ c Δln λ = c ln(1 + z)`, and "the well
  known approximation z ≈ V/c should *never* be used". This is grasp's
  convention ([`glossary.md`](glossary.md)).

- **Templates of another resolution** (§2.2, eqs. 2–5). The matching
  kernel varies with λ, so the convolution is "general", done by direct
  summation, and open to the same undersampling.

- **Pixel-integrated emission lines** (eq. 28): a Gaussian line
  integrated over each pixel, as an erf difference. Leaving out the pixel
  integration biases σ like an underestimate of σ_inst by more than 3%.

- **The LSF's own accuracy** (§4.4). σ_inst is known to ±3% at best, so
  below σ ≈ σ_inst/2 the bias in σ is set by the LSF. The gain is an
  accurate V at any σ.

- **For grasp.**
  - grasp applies *every* kernel this way, by its analytic transfer
    function, so the undersampled kernel never arises for
    an analytic kernel; grasp's Gauss-Hermite kernel uses eq. 38
    (`kernels.gauss_hermite_transfer`). A sampled kernel in grasp still
    needs samples that resolve it.
  - His band-limited argument is grasp's band-limited reading of an
    input, and his interpolated-template bias is what the piecewise-linear
    reading does to band-limited samples: a blur of variance h²/6
    ([`sampling.md`](sampling.md)).
  - Folding σ_diff into the transform is grasp's `LSF(sigma_v=...)`, which
    joins the FFT's product of kernels. The λ-dependent kernel by direct
    summation is grasp's banded sums ([`methods.md`](methods.md), Banded
    direct).
  - His pixel-integrated lines are grasp's pixel averages, applied to
    every output ([`methods.md`](methods.md), Output pixels).
  - The differences are grasp's unit area (pPXF's template weights carry
    the factor `1 + (√6/4) h₄`) and the sign convention above. V, σ and
    the h_m mean the same.

## Getreuer, P. 2013

"A survey of Gaussian convolution algorithms", Image Processing On Line
3, 286 ([doi:10.5201/ipol.2013.87](https://doi.org/10.5201/ipol.2013.87)).
It compares about a dozen ways of convolving sampled data with a
Gaussian, for images. Cappellari (2017) calls his method "a
generalization of the algorithm 5" here.

- **Algorithm 5** (§3.2.1, eqs. 25–28). Mirror-pad the N samples to 2N,
  take the DFT, multiply by the Gaussian's analytic transfer function, and
  invert. The result is the input convolved with `g^sinc`, the Gaussian
  band-limited to the sampling. For samples read as band-limited (sinc
  interpolation), these are the exact samples of the continuous
  convolution. This is grasp's FFT method with the band-limited reading,
  except that grasp removes a straight line and adds reach instead of
  mirroring the ends.

- **What counts as exact.** His reference is the normalized *sampled*
  Gaussian (eq. 9; §5, eq. 50). So the DFT method's "error" at small σ
  (Fig. 9: 1e-1 to 1 at σ = 0.5 samples, machine precision by
  σ ≈ 2.5) is its distance from the sampled kernel. That distance
  (Table 1) is `exp(−π²σ²/2)`, the Gaussian's transfer function at
  Nyquist: 7.2e-3 at σ = 1 sample and 2.7e-9 at σ = 2. For band-limited
  data it is the *sampled* Gaussian that errs, by this amount, which is
  Cappellari's point too. In grasp the same quantity, 1.5e-5 at
  σ = 1.5 grid steps, sets `MIN_SIGMA` for banded sums
  ([`lsf_and_prf.md`](lsf_and_prf.md)).

- **Point samples and pixel averages.** His "nearest-neighbor" kernel is
  the Gaussian convolved with a one-sample box, which is grasp's pixel
  average. It differs from the sampled Gaussian by 1.6e-4 even at σ = 16
  samples (Table 1), falling only as σ⁻². So at grasp's accuracy it
  matters, for any realistic width, whether an output is a point sample
  or a pixel average.

- **Boundaries** (§2.2): constant, zero or mirror extension, and mirror
  is chosen. Boundary errors are not measured, because the reference
  uses the same extension.

- **Discretizations as readings** (eqs. 12–14). He defines the discrete
  kernel of a reading φ of the samples as `G_σ ⊗ φ`, sampled at the
  nodes: `g^nearest` for a box, `g^sinc` for sinc interpolation. This is
  grasp's reading of an input ([`sampling.md`](sampling.md),
  Five readings): the band-limited reading's kernel is `g^sinc`, and the
  piecewise-linear reading's is `G_σ` convolved with the hat function.

- **Truncation** (Theorem 1, eqs. 20–24): a band of half-width r,
  renormalized, errs by at most twice the Gaussian's mass beyond r (the
  mass alone, without renormalizing), so r can be set from a tolerance.
  For grasp's `NSIGMA = 8` that mass is 1e-15; 6 would leave 2e-9 and
  drop 25% of the banded weights.

- **Tried for grasp, not adopted.** `g^sinc` as banded weights, to remove
  the aliasing that sets `MIN_SIGMA`: in a truncated band its sinc tails
  cost as much as the aliasing they remove: measured on unit tones, 100 to
  1000 times worse at 0.3 cycles per step, and no better near Nyquist.

- **Not relevant:** the recursive (Deriche, Young–van Vliet) and
  box-filter approximations, with errors from 6e-4 to 0.2 at σ = 5
  (Table 3); and the DCT variant of algorithm 5, whose mirror extension
  serves only symmetric kernels, where grasp also shifts by z and takes
  asymmetric kernels.

## Kelson, D. D. et al. 2000

"The evolution of early-type galaxies in distant clusters II: internal
kinematics of 55 galaxies in the z = 0.33 cluster CL1358+62", ApJ 531, 159
([arXiv:astro-ph/9908257](https://arxiv.org/abs/astro-ph/9908257)). Its
§§4–5 measure velocity dispersions by a pixel-space fit.

- **Matching a resolution that varies** (§4.3). The galaxy's LSF,
  measured per slitlet from sky lines ("well fit by pure Gaussians"), and
  the template's, from a solar spectrum fitted to twilight, are each a
  cubic in wavelength. The templates are convolved with a Gaussian of
  their quadrature difference, one set of templates per slitlet. The
  result is checked by re-measuring the templates' resolution, which
  "agreed with the sky line widths to within a few percent". This is the
  job of grasp's banded sums for an LSF whose σ varies with λ, and of
  `resolution.subtract_quadrature`. How they applied their varying
  Gaussian is not described.

- **Fit in pixel space, broaden in Fourier space** (§5.2.3, eq. 9). The
  data are rebinned to log λ once, by chaining the rectification and
  dispersion solutions into a single interpolation. A multiplicative
  polynomial, an additive one, and low-order sines and cosines sit
  outside the convolution.

- **Sensitivity to the LSF** (§§4.2, 9.1). An error of 5 km/s in the
  template's resolution changes σ by about 2.5% at σ = 100 km/s. Using
  arc-line widths (55 km/s) instead of the solar-derived 45 km/s biases σ
  by −3% at 100 km/s, and −0.3% at 300 km/s.

- **Not covered:** the kernel's sampling, pixel integration, the edges,
  and σ below the resolution.

## Westfall, K. B., Bershady, M. A. & Verheijen, M. A. W. 2011

"The DiskMass Survey. III. Stellar kinematics via cross-correlation",
ApJS 193, 21
([doi:10.1088/0067-0049/193/1/21](https://doi.org/10.1088/0067-0049/193/1/21)).
A cross-correlation method for Gaussian LOSVDs that handles masked
spectra.

- **Convolve, then censor** (§§2.2, 2.4, 2.5). The model is masked and
  trimmed exactly as the data are, after the convolution. Ends "that
  suffer from boundary errors in the convolution" are cut from both, and
  the galaxy's range is the template's less the kernel's width. Before the
  FFT they subtract the mean and zero-pad by at least the kernel's length,
  with no apodization. This is grasp's design: a window wider than the
  outputs by the kernel's reach ([`methods.md`](methods.md)), with masks
  left to the fit.

- **Undersampled kernels** (§3): "discrete convolutions are
  systematically in error when B is undersampled", so below
  σ ≈ 0.85 pixel they split each pixel into up to 8 sub-pixels,
  convolve, and average back. grasp's analytic transfer functions need no
  such step at any σ.

- **Resolution matching** (Appendix, eq. A1). The template is convolved
  with a Gaussian of
  `σ² = σ²_galaxy[λ(1 + z)] − σ²_template[λ] + σ²_off`, the galaxy's
  LSF taken at the observed wavelength, as grasp applies an instrument in
  the observed frame ([`overview.md`](overview.md)). The constant σ_off keeps the kernel
  "large enough to avoid systematic errors in the discrete convolution
  due to sampling issues", and is taken out of the result in quadrature
  (eqs. A2, A8). With exact kernels it is unnecessary.

- **Biases** (§4, Fig. 1). The standard cross-correlation, applied to
  masked data, gives σ about 10% low. In their tests pPXF (v4.5) read
  about 25% high at σ = 5 km/s (0.66 pixel), "strongly biased toward
  larger velocity dispersion because the LOSVD is undersampled", which is
  the problem Cappellari (2017) fixed. They note that their own code made
  the test spectra.

- h₃ and h₄ are out of scope.

## Other methods cited by Cappellari (2017)

*Not read in this project; described from Cappellari's citations.* None
seems to bear on grasp's numerics beyond the entries above.

- **Gerhard 1993** (MNRAS 265, 213): the Gauss-Hermite series about the
  true dispersion, fitting all its moments. It matters only to users who
  compare with that convention (see vdMF above).

- **Bender, Saglia & Gerhard 1994** (MNRAS 269, 785): cited for vdMF's
  form becoming the standard.

- **van der Marel 1994** (MNRAS 270, 271): cited for pixel-space
  fitting.

- **Schechter & Gunn 1979; Tonry & Davis 1979:** with Sargent et al. 1977
  (read, above), the Fourier quotient and cross-correlation methods, which
  already used the Gaussian's analytic Fourier transform, in Fourier space.

- **Sarzi et al. 2006** (GANDALF): Gaussian emission lines added to
  stellar templates convolved with fixed stellar kinematics.

- **Cid Fernandes et al. 2005** (STARLIGHT) and **Tojeiro et al. 2007**
  (VESPA): star-formation histories by full-spectrum fitting, cited for
  the discretized integral over age.

- **Berger & Simental 1999** (Proc. SPIE 3753, 124): two-dimensional
  Gauss-Hermite functions convolved analytically with Gaussians, to
  deconvolve images.

- **Yan et al. 2016** ([arXiv:1607.08613](https://arxiv.org/abs/1607.08613)):
  the source of σ_inst's ±3% accuracy in MaNGA.

## Ocvirk, P. et al. 2006

"STECKMAP: STEllar Content and Kinematics from high resolution galactic
spectra via Maximum A Posteriori", MNRAS 365, 74 (with Pichon, Lançon and
Thiébaut;
[doi:10.1111/j.1365-2966.2005.09323.x](https://doi.org/10.1111/j.1365-2966.2005.09323.x)).
It recovers a stellar age distribution, an age–metallicity relation and an
LOSVD together, all non-parametric, with smoothness penalties. Its discrete
form of the LOSVD convolution (§§2.2, 3.1) is grasp's problem. grasp
already treats each part of it, and exactly where they approximate.

- **An exact convolution in ln λ** (eqs. 2–7). With `w = ln λ` and
  `u = ln(1 + v/c)`, the spectrum broadened by an LOSVD g(v) is a standard
  convolution in w, `φ(w) = c ∫ F(w − u) g(u) du`, where F is the
  rest-frame spectrum and g is written as a function of u. grasp's
  velocity coordinate is `c ln λ` ([`glossary.md`](glossary.md)), so
  its σ_v kernel is a Gaussian in `c ln(1 + v/c)`, not in v. The two differ
  at second order in v/c: a Gaussian of dispersion σ in v has its mean in
  `c u` at `−σ²/2c`, −0.15 km/s for σ = 300 km/s.

- **Top-hats and point samples** (eqs. 13–14). The LOSVD is a sum of p
  top-hats of width δu, and the model spectrum is averaged over pixels of
  width δw at a constant step in ln λ. They then drop both widths ("≃"),
  so the model is `s = K g` with `K_ij = F(w_i − u_j)`. grasp keeps both:
  a sampled kernel's transform is exact for its piecewise-linear
  interpolant, with the factor `sinc²(νΔt)` ([`kernels.md`](kernels.md)),
  and pixel averages are exact, with the factor `sinc(νΔ)`
  ([`methods.md`](methods.md), Output pixels).

- **The FFT** (eqs. 17–19). K is a Toeplitz matrix, and zero-padding g to
  the template's length m makes it circulant, so that
  `s = 𝓕⁻¹ diag(𝓕F) 𝓕 g`, where 𝓕 is the discrete Fourier operator. That
  treats the template as periodic, so each end of the model mixes with the
  other; the paper does not discuss it. grasp's window covers the outputs
  plus the kernel's reach on each side, and its plan removes the straight
  line through the window's ends before zero-padding, so no output sees
  an edge or the periodic seam ([`methods.md`](methods.md)).

- **Gradients** of the penalized χ² are derived by hand (Appendix). In
  grasp they come from autodiff, and are linear in a sampled kernel's
  values.

- **Regularization** (a Laplacian penalty on the LOSVD, positivity by
  reparametrization, and the penalty's weight by generalized
  cross-validation) belongs to the fit, not to the smoothing.

## Jethwa, P. et al. 2026

"3D full spectrum fitting: algorithm comparison", A&A (2026),
[arXiv:2511.03663](https://arxiv.org/abs/2511.03663). Read from the arXiv
source, taken to be the published paper (aa57989-25), which the
publisher's site would not serve to a script. It compares two
recoveries of non-parametric population–kinematic distributions from
integral-field data on mock cubes: PNKR, a projected Nesterov–Kaczmarz
reconstruction (Hinterer et al. 2023), and Bayes-LOSVD (Falcón-Barroso &
Martig 2021).

- **The forward model** (eq. 1):
  `ȳ(x, λ) = ∫∫∫ (1 + v/c)⁻¹ S(λ/(1 + v/c), z, t) f(x, v, z, t) dt dz dv`,
  linear in the distribution f over position x, velocity v, metallicity
  z and age t, with S the single stellar population spectra. As in
  Ocvirk et al. (2006), it is an exact convolution in ln λ, grasp's
  velocity coordinate. f is binned in 41 velocities of about 37 km/s over
  ±750 km/s, 12 metallicities and 13 ages: about 6×10⁶ unknowns for a
  30 × 30 cube.

- **The convolution's numerics are not given.** The mocks come from
  popkinmocks (Jethwa 2023), which "re-samples the SSPs in the equivalent
  log λ, and evaluates equation (1) using Fast Fourier Transforms";
  nothing is said of the resampling, the shape of a velocity bin, pixel
  integration or the edges. No LSF is applied "beyond that inherent to the
  SSP templates". The mocks and the fits share the templates, grid and
  bins, so the discretization's error is never tested.

- **Bins and pixels** (§2.2, Fig. 2). For an absorption line two pixels
  wide, neighboring velocity bins become degenerate ("zig-zagging"
  posterior samples). That is the inversion's ill-conditioning, not an
  error of the forward model.

- **Cost** (§4, Appendix A): PNKR takes 1–15 h per run, and ages were
  thinned from 38 to 13 to keep runs under about 48 h. Bayes-LOSVD takes
  3–30 min per spaxel, its NumPyro version about 10 times faster than
  Stan, and warming it up on all spaxels at once was "prohibitively
  slow".

- **For grasp.** They note that real data need the LSF, the PSF and
  calibration added, and that "since the PNKR algorithm is tailored to
  the mathematical structure of the model, modifications to the forward
  model may require alterations to the inference algorithm", whereas
  Bayes-LOSVD keeps model and inference apart. A separate, differentiable
  forward model is what grasp provides.
  - A binned LOSVD is a sampled kernel in grasp: linear in its samples,
    so the Jacobian, and the model matrix a Kaczmarz sweep needs, are
    exact. What a bin means is a choice of reading
    ([`kernels.md`](kernels.md), Sampled kernels): the piecewise-linear
    default keeps non-negative samples non-negative, while
    `reading="bandlimited-average"` is exact for a histogram of a smooth
    LOSVD.
    At their 37 km/s bins, the two differ by 1.7% in σ for an LOSVD of
    σ = 100 km/s.
  - NumPyro runs on JAX, as grasp does.
  - Their LOSVDs are bimodal and asymmetric, so the plans must be given
    each one's mean (`mean=`), to restore the straight line they remove.
  - Mocks made at high resolution, with exact pixel averages, and fitted
    with their 37 km/s bins would measure the discretization error that
    their setup cannot.

## VIA ViaSpec simulator

Internal: `~/Projects/via/viasim/viasim/SpecSim`.

- `lsf.py` models a **masked fiber**: the fiber output clipped by a slit
  mask (120 µm, demagnified ×0.298 at the detector), then blurred by the
  optics.
  - Its original form was top-hat ⊗ Gaussian, with an exact erf-based FWHM.
    The 2D rms radius was divided by √2 to get the 1D σ.
  - Its current form is slitsim's tabulated FWHM(λ), rescaled by mask width
    and used as a Gaussian. That is a `table` LSF in the terms of grasp's
    test data.
- `psf.py` is the telescope PSF (von Kármán plus diffraction) and fiber
  throughput, not an LSF.
- grasp's exact masked-fiber profile is in [`kernels.md`](kernels.md).
