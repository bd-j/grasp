# TODO

## Kernels

- [ ] Add more kernels: sinc^2, Airy disk, Lorentzian, Voigt, seeing clipped by slit, projected exponential disk.

  - **Why.** grasp's instrumental kernels cover fibers, bare and masked, and measured shapes given as tables. Missing are the two cases that set the LSF of most other spectrographs: a slit that a point source underfills, and no slit at all, where the source's own image on the detector plays the slit's role. The diffraction profiles and the Lorentzian are also standard LSF forms (Robertson 2013, 2017; `doc/references.md`). Each has a closed-form transfer function. The numbers below come from scratch checks (2026-12-29), and are to be re-measured by the tests and `notebooks/kernels.py` when the kernels are built.

  - **Seeing clipped by a slit.** The light of a point source that enters a slit is the seeing profile, summed along the slit, between the slit's edges. Projected into λ (the slit's width on the detector, times the dispersion), this is the K of the LSF, and the spectrograph's optics are G. With t measured from the source's center,

    ```text
    K(t) = P(t) / A   for lo ≤ t ≤ hi, and 0 beyond,      lo = −w/2 − s,   hi = w/2 − s,
    ```

    where P is the seeing profile summed along the slit, of unit area, w the slit's width, s the source's offset from the slit's center, and `A = ∫ P dt` over [lo, hi] the fraction of the light the slit passes. For Gaussian seeing of dispersion σ, P is that Gaussian. For Moffat seeing of index β and scale α, P is a Moffat of index β − ½ with the same α (checked to 1e-14). That holds when the extraction sums the whole length of the slit; a shorter extraction changes P for any seeing profile that is not separable in x and y, as the Moffat is not.

    For Gaussian seeing, with `z(a) = (a + 2πiσ²ν)/(√2 σ)`,

    ```text
    H(ν) = exp(−2π²σ²ν²) [erf(z(hi)) − erf(z(lo))] / [erf(hi/√2σ) − erf(lo/√2σ)].
    ```

    As written it is unusable at high frequency: erf of a complex argument grows as `exp(2π²σ²ν²)`, and JAX's `erf` takes only real arguments. With the Faddeeva function, `erf(z) = 1 − exp(−z²) w(iz)`, the growing factors cancel analytically. JAX 0.12 has `jax.scipy.special.wofz`, which matches SciPy's to 6e-14 and differentiates correctly. In that form H matches quadrature to 4e-15 up to νσ = 50, and its gradient in σ matches finite differences. Moffat seeing has no closed form: integrate by Gauss-Legendre quadrature over [lo, hi], as `masked_fiber_transfer` does, and let the two share a private helper.

    - **How much it matters.** The limits are the seeing's own profile (a slit much wider than the seeing) and the top-hat of a filled slit, which grasp has. In between, the point source's LSF is narrower than the filled slit's. With the optics a Gaussian of σ = 0.15 w for both, the ratio of FWHMs is:

      | seeing FWHM / w | 0.4 | 0.6 | 0.8 | 1.0 | 1.5 | 3.0 |
      | --- | --- | --- | --- | --- | --- | --- |
      | LSF FWHM / filled slit's | 0.53 | 0.68 | 0.80 | 0.87 | 0.94 | 0.985 |

      So an LSF measured from arcs or sky lines, which fill the slit, is too broad for a star in good seeing, and biases σ_v. `tests/data/README.md` notes the same effect for NIRSpec ("point sources reach higher R, which is not modeled"), but see the coherence caveat below.

    - **An off-center source.** With s ≠ 0, K is asymmetric. For Gaussian seeing its mean is `μ = σ² [P(lo) − P(hi)] / A` (checked), the wavelength error of a source off the slit's center. A plan must be passed it as `mean=`.

    - **Edges.** K has steps at the slit's edges, so H falls as ν⁻¹ and a bare K rings, as the top-hat does. It is always used as K ⊗ G.

    - **An extended source** in the slit: P is the source's profile convolved with the seeing, summed along the slit. For a Gaussian source it is a Gaussian of `σ² = σ_seeing² + σ_source²`.

    - **Coherence.** All of the above takes the light in the slit to be incoherent, so that the slit clips the intensity. A diffraction-limited image on a slit of about its size (NIRSpec's 0.2″ shutters at long wavelengths, slits behind adaptive optics) is coherent across the slit: the slit clips the field, and the LSF is not the clipped PSF ⊗ the optics. de Graaff et al. (2024, msafit; arXiv:2308.09742) model NIRSpec's micro-shutter array by Fourier optics, and find a point source's R up to about twice the nominal value for a filled shutter. Such an LSF enters grasp as a table (`LSF.from_table`), not as this kernel.

  - **sinc² (diffraction by a rectangular pupil).** A grating with N grooves illuminated spreads monochromatic light in order m by its interference function, which near each order is sinc² with first zeros at ±δ, `δ = λ/(mN)` (so R = mN). This is the diffraction pattern of the beam's pupil. For a uniformly illuminated rectangular grating,

    ```text
    K(t) = sinc²(t/δ) / δ,      H(ν) = max(0, 1 − |ν|δ),
    ```

    where `sinc(x) = sin(πx)/(πx)`. The FWHM is 0.8859 δ, and the inverse transform of the triangle matches sinc² to 2e-16. H is zero above ν = 1/δ, so K is band-limited, a first among grasp's analytic kernels (Robertson 2017: Nyquist-sampled at 1.77 pixels per FWHM). The FFT therefore applies it exactly, with no ringing, even without G.

  - **Airy disk, projected (diffraction by a circular pupil).** A collimated beam is usually round, so the pupil is a disk rather than a rectangle. (Its footprint on the grating is an ellipse, which changes only δ: `δ = λ/(mN)` with N the grooves across the footprint along the dispersion.) The Airy pattern, summed perpendicular to the dispersion, is

    ```text
    K(t) = δ H₁(2πt/δ) / (π² t²),   K(0) = 8/(3πδ),
    H(ν) = (2/π) [arccos q − q √(1 − q²)]   for q = |ν|δ ≤ 1, and 0 beyond,
    ```

    where H₁ is the Struve function of order 1. H is the circular pupil's modulation transfer function along one axis (the projection-slice theorem), again band-limited. The FWHM is 1.0017 δ, and the Struve form matches the inverse transform of H to 7e-11. JAX has no Struve function, but grasp needs only H; the profile, for the reference and the notebook, is SciPy's `struve`. An annular pupil (a central obstruction) also has a closed-form transfer function (O'Neill 1956; not checked). Spiders and segments do not, so a real telescope's PSF, summed perpendicular to the dispersion (e.g. from STPSF), is a table.

    - **Where the diffraction kernels matter.** Behind a seeing-limited slit, diffraction is negligible: an echelle's diffraction limit, R = mN, is several 10⁵. It sets the LSF of slitless spectra of point sources from space, and of diffraction-limited spectrographs. For a grism near a pupil, the grating's diffraction and the telescope's PSF are the same thing. With a constant Å per pixel, δ in Å grows as λ, so R is constant and K is constant in velocity: it joins the FFT's product.

  - **Lorentzian.**

    ```text
    K(t) = (γ/π) / (t² + γ²),      H(ν) = exp(−2πγ|ν|),
    ```

    where γ is the half-width at half maximum (FWHM 2γ). The transform matches a numerical one to 7.5e-11. As an instrument, it is a Fabry-Pérot's transmission near each order, in the limit of high finesse. It may also serve for the scattered-light wings of gratings and optics (not checked against a measured LSF). H has a kink at ν = 0, which is the t⁻² wings (see Reach, below).

  - **Voigt.** The Lorentzian convolved with a Gaussian, `H(ν) = exp(−2πγ|ν| − 2π²σ²ν²)`. In grasp this is K = the Lorentzian and G = the Gaussian, which an LSF already splits, so the input's resolution is removed from G; nothing new is needed beyond the Lorentzian. Its FWHM is close to `f_V ≈ 0.5346 f_L + √(0.2166 f_L² + f_G²)` (Olivero & Longbothum 1977), within 2.3e-4 of the exact FWHM for f_L/f_G from 0.2 to 3 (against `scipy.special.voigt_profile`). The profile, where needed, is the real part of the Faddeeva function, so `wofz` in JAX.

  - **Projected exponential disk (slitless, extended source).** With no slit, each part of an extended source is dispersed from its own position. So the LSF is the source's surface brightness summed perpendicular to the dispersion, projected into λ (plate scale times dispersion), and convolved with the PSF. By the projection-slice theorem, its transfer function is the 2D transform of the image taken along the dispersion direction. For an exponential disk of scale length h,

    ```text
    K(t) = |t| K₁(|t|/h) / (π h²),      H(ν) = (1 + (2πhν)²)^(−3/2),
    ```

    where K₁ is the modified Bessel function of the second kind. K has unit area and a FWHM of 2.514 h. H matches a numerical transform to 2.5e-9, the quadrature's accuracy, and falls as ν⁻³. The wings beyond 35 h hold 3e-15 of the light, which sets the reach. JAX has no K₁, but grasp needs only H, which is elementary. For an elliptical source with scale lengths a and b along its axes, at an angle φ between its major axis and the dispersion, `h = √(a² cos²φ + b² sin²φ)`; this holds for any elliptical profile.

    - **Other sources.** A Gaussian source gives a Gaussian, which grasp has. A Sérsic profile of other index has no closed form. The source's direct image, summed perpendicular to the dispersion, is a table, which is how grism pipelines do it (CESS, arXiv:2401.04171; Euclid's SIR, arXiv:2503.15307). CESS finds that the size matters more than the Sérsic index.

    - **Two coordinates.** Under a grism of constant Å per pixel the source's kernel is constant in Å, but the PSF is constant in velocity. So the whole slitless LSF is an LSF in λ, with K(λ) = the source ⊗ the PSF.

    - **Caveat.** The LSF is a convolution of the spectrum only if the spectrum is the same everywhere in the source. Line emission distributed differently from the continuum, or color gradients, need a kernel each, so smooth those components separately. Each roll angle has its own φ, and so its own kernel.

  - **Reach of the diffraction kernels, the Lorentzian and the Voigt.** Their wings fall as t⁻². So their variance is infinite (the Lorentzian has no mean either, only a symmetric principal value), and any finite reach R leaves out a fraction of the light:

    ```text
    sinc²            1/(π² R/δ) = 0.114 / (R/FWHM)
    projected Airy   4/(π³ R/δ) = 0.129 / (R/FWHM)
    Lorentzian       2γ/(π R)   = 0.318 / (R/FWHM)
    ```

    The sinc² and Lorentzian rows match quadrature; the Airy row is from its asymptotic wings, `K → 2δ/(π³t²)`. To leave out only 1e-3 of the light takes a reach of 114, 129 or 318 FWHM, and 1e-6 a reach of 10⁵ FWHM or more. A Gaussian G does not help: K ⊗ G has the same wings. So grasp's reach rules (8σ for the Gaussian, the support for the other kernels) do not apply. The reach enters in two places:

    - **The FFT route** applies H whole, but to a window of the outputs ± the reach (D8). Light from beyond the window is missed, and the wings of features near one end of the window wrap around to the other. Both errors are of the order of the light beyond the reach, times the amplitude of the residual (the straight line through the window's ends is removed first and restored exactly). A wider window costs little (about 20 ns per input sample, `doc/benchmarks.md`), but the input must cover it: at R = 1000, a reach that leaves out 1e-4 of a sinc²'s light is 1100 FWHM, 3.4×10⁵ km/s, more than a factor of 3 in λ on each side.

    - **The banded route** sums each output over the nodes within the reach, at a cost proportional to the reach, and drops the rest outright.

    So the reach must be set by a tolerance on the light left out, and there is a choice of what to do with that light. One possibility is to drop it, so that the kernel's area is 1 − ε. That is what an extraction aperture does to the far wings, and it can be corrected as an aperture correction is. Another is to truncate the profile at the reach and renormalize it, as for the Moffat. Flux is then conserved, but H is no longer zero above 1/δ (the truncation convolves H with a sinc), so the band limit holds only to about ε. Measured LSFs are tables of finite extent anyway, so in practice the far wings may be better given as a measured table than as the ideal pattern. To decide after measuring both options on the test spectra.

  - **Update.** `grasp.kernels` (profiles, transfer functions, `__all__`), `doc/kernels.md` (a section for each kernel; the slit and slitless cases; the reach), `notebooks/kernels.py` (the at-a-glance figures), `doc/references.md` (de Graaff et al. 2024; Olivero & Longbothum 1977; O'Neill 1956 if the annular pupil is added), `tests/data/README.md` (the NIRSpec note), and tests. The tests should check each H against a numerical transform of its profile, unit area, the clipped Gaussian's mean, the Moffat seeing's sum along the slit, and gradients against finite differences. They should also check the limits: the slit kernel tends to the top-hat for broad seeing and to the Gaussian for a wide slit, and the Voigt tends to the Lorentzian and to the Gaussian.

- [ ] Add ability to fit instrumental kernel parameters: seeing, off-center, etc.

  - **The limitation.** The instrument is static (PLAN.md D3). An `LSF` or `PRF` holds fixed widths and a K given by a transfer function with no free parameters, fixed when the `Smoother` is built. Only the physical kernels (σ_v, h₃, h₄, v sin i, ε, ζ) and z are traced. But several instrumental parameters change from one observation to the next, and are often fitted, or marginalized over, along with σ_v:

    - the seeing, and the source's offset in the slit (seeing clipped by a slit, above);

    - a slitless source's scale length and orientation (the projected exponential disk, above);

    - a scale factor on a nominal width σ(λ), e.g. NIRSpec's R(λ), which is too low for a source that underfills the shutter (`tests/data/README.md`);

    - an LSF's shape: a generalized Gaussian's β, or the h₃ and h₄ of a Gauss-Hermite LSF;

    - the samples of an LSF given as a table, for a non-parametric LSF.

    Currently each new value needs a new `Smoother` (a build and a compile, and no gradient), or the plans called directly. This is the instrumental half of the handoff's item 5 in PLAN.md (traced kernels beyond the named ones).

  - **The velocity route is close.** An LSF constant in velocity is multiplied into the velocity kernels' product at each call (`Smoother._transfer`), in JAX, and every transfer function in `grasp.kernels` is differentiable in its widths and shapes. What is missing is the interface: a K whose transfer function takes named parameters, e.g. `transfer(nu, **params)`, and bounds on them that set the reach, as `vsini` and `zeta` do, with NaN outside the bounds. G's σ could be traced the same way, since the input's resolution is already removed from the whole Gaussian part, `√(σ_v² + σ_G²)`, in each call. The slit kernel's reach is its support, `w/2 + |s|`, whatever the seeing, so only s needs a bound. The plans themselves already take any product of traced transfer functions. So a kernel of constant width in Å, such as the slitless disk under a grism of constant Å per pixel, can be fitted now through `FFTPlan` or `PixelPlan` with `kind="wavelength"`, though the `Smoother` has no such route (handoff, item 5).

  - **The λ route is the hard part.** A `BandedPlan` builds its weights once, in NumPy: K's transfer function is evaluated, inverted onto the grid around each output, and averaged over the pixel (`grasp.direct`). There are three ways to free them:

    1. **Build the weights in JAX at each call.** This is exact and differentiable, with shapes fixed by the bounds (the band of nodes each output reads). It costs a build at each call, which has not been measured.

    2. **Weights linear in the parameters.** With G fixed, the weights are linear in K. So a K that is a fixed combination `Σ_m c_m K_m` has weights `Σ_m c_m W_m`, divided by `Σ_m c_m` for unit area. Build the M sets of weights once, and the c_m can be traced exactly, at about M times the cost of a call. This covers a table with free samples (each sample's basis function is a K_m), and mixtures of fixed profiles. It does not cover a width, an offset or a shape, which enter nonlinearly.

    3. **Interpolate over a grid of parameter values.** Build the weights at a few values of each parameter (e.g. eight seeing widths across its bounds), and interpolate the banded sums between them by a cubic in the parameter. This is approximate, with an error set by the grid's spacing that must be measured, but differentiable. A call costs about four sets of sums per parameter, and the build grows as the product of the grids' sizes. Linearizing about a nominal value, `W(p₀) + (p − p₀) ∂W/∂p`, is the two-point case, adequate for small departures such as a scale factor near 1.

    Start with the velocity route, which is cheap. Then option 2, which is exact, for tables; and option 3 only when a nonlinear parameter in λ is needed.

  - **Degeneracies.** A fit must contend with them, through priors or calibration data. The source's offset in the slit moves every line by the kernel's mean, a fixed number of pixels, which over a short range in λ is a velocity shift. The seeing broadens lines much as σ_v does, and only the clipped shape tells them apart; a scale factor on σ_G is the same. A traced offset also moves the kernel's mean, which the plan needs at each call (`mean=`, already traced).

  - **Update.** `grasp.instrument` (a K with parameters, and their names), `grasp.smoother` (bounds on instrumental parameters, the reach, `summary()`), PLAN.md D2 and D3 (the instrument is no longer wholly static), `doc/lsf_and_prf.md`, `doc/usage.md` (an example fit with free seeing), and tests. The tests should check that a traced result equals a `Smoother` built at the fixed value, gradients against finite differences, and NaN outside the bounds.

## Input resolution

- [ ] In the λ route (an LSF or PRF in λ, banded sums), let σ_v absorb the part of the input's resolution that the instrument's Gaussian cannot.

  - **The limitation.** With an instrument in λ, the `Smoother` removes the input's resolution σ_in only from the instrument's Gaussian G (`BandedPlan`), never from the physical σ_v that the FFT pass applies. So it refuses (`σ_eff² ≤ 0`) any instrument whose G is narrower than σ_in, even when the total Gaussian part, √(σ_v² + σ_G²), is broad enough. Example: a 30 km/s model under σ_v = 150 km/s and an LSF in λ with G = 20 km/s. The velocity route has no such limit; it removes σ_in from √(σ_v² + σ_G²) in each call.

  - **The fix.** Split σ_in in two when the plan is built:

    - Remove from G as much as it can give up, leaving a floor `σ_floor(λ)` that the banded sums need (positive, and close enough to `MIN_SIGMA` grid steps that the handoff grid stays within `MAX_FACTOR`).

    - Remove the remainder, `σ_rem`, from σ_v in each call, as `subtract_quadrature(σ_v, σ_rem)`.

    - The FFT pass applies a Gaussian constant in velocity, so `σ_rem` must be one constant (km/s): the smallest for which `σ_G(λ)² − σ_in,obs(λ)² + (σ_rem λ/c)² ≥ σ_floor(λ)²` at every output λ. The weights stay static, and σ_v stays traced.

    - When `σ_rem > 0`, the call returns NaN for `σ_v < σ_rem`, as the velocity route does below the input's resolution; the plan should still refuse when there is no σ_v bound to take `σ_rem`. When `σ_rem = 0`, nothing changes.

  - **A second option.** Remove all of a velocity σ_in from σ_v, and none from G, as a user-selectable choice. That is exact for an input whose resolution is a Gaussian in velocity: it avoids the 1–2e-6 difference between a Gaussian in ln λ and one in λ (`sandbox/coarse-input-fiber/gaussian_part.py`). The cost is NaN for every σ_v < σ_in. An input whose resolution is given in Å (`sigma_lambda`) would stay with G, since removing it from σ_v is exact only to the extent that a Gaussian in λ is one in ln λ.

  - **Update.** `Smoother.summary` (state the split), the `Smoother` docstring, `doc/lsf_and_prf.md` (The input's own resolution; An input coarser than the kernels' Gaussian part, which now says "the instrument's G alone"), `doc/usage.md` (An input with its own resolution), and tests: the example above, exact against a native input; NaN below `σ_rem`; and unchanged results when G alone suffices.


## Accuracy and speed (Phase 3)

- [x] An a-priori error estimate, which the README asks for ("some kind of estimate of the error induced by the chosen algorithm or kernel size").

  - **Done (2026-12-29):** `Smoother.accuracy(**params)`, printed by `summary()`; `grasp.accuracy`; `doc/accuracy.md`, An a-priori estimate. Each bound is `2 ∫ |V Φ H| E dν` for the step's error factor E, on the narrowest line the input can hold. The user chose the worst case the bounds allow as the default, overridable by the call's parameters, and the narrowest input line (the input's own resolution, else one sample) as the reference. Measured, the bounds are within 1.04–1.8 times the errors (`tests/test_accuracy.py`).

  - **What.** Bounds from the formulas in `doc/accuracy.md`, computed from the plan and reported by `Smoother.summary()` or a method of its own: the output evaluation (`(5/128)(δ/σ)⁴` for the cubic, `δ²/(8σ²)` linear, about 1e-11 exact), ringing (what the working grid cuts off, `2 ∫_N^∞ |F H| dν`; `doc/methods.md`, Ringing), the knots under an LSF in λ, the taper near a band-limited window's ends, and, as a note rather than an error, how far the reading is from the band-limited one (`h²/(12σ_t²)` for straight lines) and point samples from pixel averages (`Δ²/(24σ²)`).

  - **Open point.** Every term depends on the width σ_t of the narrowest smoothed feature, and σ_v may be 0. Candidates: the instrument's Gaussian, the input's own resolution, a width the user gives, or the narrowest the bounds allow (which combines the first two). Propose, then ask the user.

  - **Update.** `grasp.smoother`, `doc/accuracy.md`, `doc/usage.md`, tests that each bound holds on the cases of `tests/test_fft.py` and the test truths.

- [x] Speedups the benchmarks point to (`doc/benchmarks.md`, What follows).

  - **Done (2026-12-29):** at 10⁶ samples, segment sums of the exact evaluation build in 0.41 s (was 3.0 s), spreading off a lattice in 1.3–2.0 s (4.1–5.0 s), a Gaussian LSF's banded sums in 1.4 s (2.0 s) and a PRF's in 1.4 s (7.3 s); the calls are unchanged.

  - **Segment sums of the exact evaluation** build 3.6 times slower than the cubic's (3.0 s against 0.85 s at 10⁶): each pixel integrates the Kaiser-Bessel interpolant by 4 Gauss-Legendre points per grid step, each reading 14 nodes. Integrating the window over each step from its tabulated moments, as spreading does, would replace the points.

  - **The banded build's exponentials:** one per node and Gauss-Legendre point for a Gaussian LSF (37 µs per pixel at 10⁶, w = 20), and one complex one per node and frequency for a PRF (137 µs per pixel). Fewer points per pixel, or a closed form where σ hardly changes across a pixel.

  - **The spreading build off a lattice:** 4–5 s at 10⁶, about 52 weights per sample for straight lines and 104 for the cubic spline.

- [ ] Extend the knots a few intervals past the end outputs. Within about 6 knot intervals of the first and last outputs, the not-a-knot spline errs 6–9 times more than in the interior, where the a-priori bound holds (`tests/test_accuracy.py`, test_bounds_hold_on_knots: 1.2e-6 against 1.9e-7 at 8 knots per σ). Six more knots at each end would bring the end outputs to the interior's accuracy, at the cost of needing the input to cover `6σ/knots_per_sigma` more at each end (0.75σ at the default), which could refuse a setup that now just covers its outputs. Ask before changing.

- [ ] Optionally, segment sums of the cubic and linear interpolants from the B-spline's tabulated moments, as the exact evaluation's now are: they build more slowly than it (0.85 s at 10⁶ for the cubic from `h/4`, against 0.41 s).

- [ ] A GPU run of the benchmarks, with float32 against float64 (PLAN.md D9: float64 only, for now), when a GPU is available.

## Manual (Phase 2)

- [ ] Optionally, smooth's `banded.ipynb` figures for `doc/lsf_and_prf.md`: one pixel as a weighted sum; why a sum over the nodes is exact for a Gaussian and not for a top-hat; the two passes.

- [ ] A read of the whole manual for consistency. Five pages were written by one agent and four by others: check the voice, the terms against `doc/glossary.md`, repetition between `methods.md`, `lsf_and_prf.md` and `sampling.md`, and that each page stands alone.

- [ ] The pedagogical document the README asks the manual to become. Agree its form with the user first (TeX Live is installed, with latexmk and xelatex; pandoc is not). The pages read in the order of `doc/README.md`.

## Open questions

- [ ] **Output projections.** Point samples are values, not projections: a smoothed spectrum undersampled by its output grid aliases. An output that is the best approximation under a given reading (e.g. low-passed at the output's Nyquist frequency before sampling) is possible; is it wanted?

- [ ] **DESI resolution matrices** as a PRF given per pixel (deferred in smooth; needs test data).

## Not requested yet: ask before building

- [ ] The sedpy drop-in, `grasp.compat.smoothspec`, if prospector needs it (not ported, the user, 2026-12-23).

- [ ] `Pixels` segments in a `Stitched` input.

- [ ] A `Smoother` working in λ, for kernels of constant width in Å with no velocity kernels. The plans already do this (`FFTPlan` or `PixelPlan` with `kind="wavelength"`).

- [ ] Traced kernels beyond the named ones in the `Smoother`, e.g. a sampled LOSVD. Its instrumental half is the item on fitting instrumental parameters, under Kernels.
