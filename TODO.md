# TODO

## Documentation

- [ ] Add a 'what grasp does' and 'what grasp does not do' section
  
  - The latter might include things like smoothing from arbitrary wavelength dependent kernel to another arbitrary kernel

  - De-convolve
  - Do any fitting
  - smooth the errors.

- [ ] Motivation section.  Generally, we want to infer parameters of the kernel (e.g. to measure rotation, or to measure the LOSVD of the stars or gas in a galaxy).  Alternatively, we may want to account for  -- or marginalize over -- the kernel parameters to get to the parameters of interest (metallicity, logg, whatever).  Various options: fitting in Fourier space, fitting in pixel space.


## Kernels

- [ ] Add more kernels: sinc^2, Airy disk, Lorentzian, Voigt. (Done: seeing clipped by a slit, Gaussian and Moffat, `kernels.slit_*` and `kernels.slit_moffat_*`; the projected exponential disk of a slitless source, `kernels.exponential_disk_*`; `doc/kernels.md`.)

  - **Why.** Left are the diffraction profiles, which set the LSF of a slitless point source from space and of diffraction-limited spectrographs, and the Lorentzian and Voigt. All are standard LSF forms (Robertson 2013, 2017; `doc/references.md`), each with a closed-form transfer function. The numbers below come from scratch checks (2026-12-29), and are to be re-measured by the tests and `notebooks/kernels.py` when the kernels are built.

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

  - **Update.** `grasp.kernels` (profiles, transfer functions, `__all__`), `doc/kernels.md` (a section for each kernel; the reach), `notebooks/kernels.py` (the at-a-glance figures), `doc/references.md` (Olivero & Longbothum 1977; O'Neill 1956 if the annular pupil is added), and tests. The tests should check each H against a numerical transform of its profile, unit area, and gradients against finite differences. They should also check the limits: the Voigt tends to the Lorentzian and to the Gaussian.

- [ ] Add ability to fit instrumental kernel parameters: seeing, off-center, etc.

  - **The limitation.** The instrument is static (PLAN.md D3). An `LSF` or `PRF` holds fixed widths and a K given by a transfer function with no free parameters, fixed when the `Smoother` is built. Only the physical kernels (σ_v, h₃, h₄, v sin i, ε, ζ) and z are traced. But several instrumental parameters change from one observation to the next, and are often fitted, or marginalized over, along with σ_v:

    - the seeing (its σ, or its FWHM and β), and the source's offset in the slit (`kernels.slit_transfer`, `slit_moffat_transfer`);

    - a slitless source's scale length along the dispersion, from its size and orientation (`kernels.exponential_disk_transfer`);

    - a scale factor on a nominal width σ(λ), e.g. NIRSpec's R(λ), which is too low for a source that underfills the shutter (`tests/data/README.md`);

    - an LSF's shape: a generalized Gaussian's β, or the h₃ and h₄ of a Gauss-Hermite LSF;

    - the samples of an LSF given as a table, for a non-parametric LSF.

    Currently each new value needs a new `Smoother` (a build and a compile, and no gradient), or the plans called directly. This is the instrumental half of the handoff's item 5 in PLAN.md (traced kernels beyond the named ones).

  - **The velocity route is close.** An LSF constant in velocity is multiplied into the velocity kernels' product at each call (`Smoother._transfer`), in JAX, and every transfer function in `grasp.kernels` is differentiable in its widths and shapes. What is missing is the interface: a K whose transfer function takes named parameters, e.g. `transfer(nu, **params)`, and bounds on them that set the reach, as `vsini` and `zeta` do, with NaN outside the bounds. G's σ could be traced the same way, since the input's resolution is already removed from the whole Gaussian part, `√(σ_v² + σ_G²)`, in each call. The slit kernel's reach is the slit's half-width, whatever the seeing and the offset (offsets are from the slit's center), so neither needs a bound; only the slit's width, if fitted, does. The plans themselves already take any product of traced transfer functions. So a kernel of constant width in Å, such as the slitless disk under a grism of constant Å per pixel, can be fitted now through `FFTPlan` or `PixelPlan` with `kind="wavelength"`, though the `Smoother` has no such route (handoff, item 5).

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

- [ ] Consider an input whose resolution is not a Gaussian.

  - **Why.** An input states its resolution only as a Gaussian dispersion (`sigma_v` or `sigma_lambda`), which grasp removes from the kernels' Gaussian part in quadrature (`doc/lsf_and_prf.md`, The input's own resolution). But an empirical library has the LSF of the spectrograph that observed it, e.g. NGSL's Moffat (`tests/data/README.md`). And a template star observed through the data's own instrument carries that instrument's LSF, whatever its shape; this is the case behind the Fourier quotient (Sargent et al. 1977, `doc/references.md`), where the instrument divides out.

  - **The quotient.** In Fourier space the input is `F(ν) H_in(ν)` and the output asks for `F(ν) H_t(ν)`, so the input is multiplied by

    ```text
    Q(ν) = H_t(ν) / H_in(ν),
    ```

    where F is the transform of the unsmoothed spectrum, H_in the transfer function of the input's resolution, and H_t the product of every kernel's. For a Gaussian H_in this is the present quadrature subtraction. An input that stated its resolution as `K_in ⊗ G_in`, as an `LSF` does, could still have G_in removed in quadrature, so that only K_in would be divided out.

  - **Deconvolution.** Wherever Q exceeds 1 the quotient deconvolves: it restores frequencies that the input's resolution damped, and amplifies by the same factor any departure of the input from its stated resolution, its rounding (float32 storage) and, for an observed template, its noise. In `doc/lsf_and_prf.md` (Deconvolution by hand) a gain of 3e6 left errors of 5e-6 at best, on a model that was exactly a Gaussian-smoothed spectrum. Q is unbounded unless H_t falls at least as fast as H_in and vanishes wherever H_in does (the zeros of a top-hat's sinc, or above the band limit of a diffraction kernel). Q ≤ 1 at every ν is safe. It holds when H_in is a factor of H_t, as for the template above, where Q is the product of the other factors; for a Gaussian H_in it is the present condition σ_t ≥ σ_in. A Q that is bounded but exceeds 1 is the doubtful middle. For example, a Lorentzian input of half-width γ under a Gaussian H_t of dispersion σ gives `Q = exp(2πγ|ν| − 2π²σ²ν²)`, whose maximum is `exp(γ²/2σ²)` (1.65 at γ = σ), and whose kink at ν = 0 gives the kernel negative wings, `−γ/(πt²)`, with the Lorentzian's reach problem (under Kernels, above). Strictness first: the plan would report Q's maximum and refuse one above 1 by more than a tolerance.

  - **Kernels that vary with λ.** The quotient is exact only for convolutions, with both kernels constant in the transform's coordinate. In the velocity route that means an input's resolution constant in velocity, of any shape (a library of constant R); Q would then multiply into the product at each call. In the λ route there is no single quotient. The banded sums already invert a local transfer function around each output (`grasp.direct`), and remove σ_in that way, through σ_eff(λ); they could invert a local `H_t(ν; λ)/H_in(ν; λ)` instead. That is approximate where either kernel changes over its own reach, by an amount to be measured, as for the warp (under Accuracy and speed, below). Redshift adds a constraint: the input's kernel is stretched by (1 + z) into the observed frame, so the weights stay static only if that does not depend on z, i.e. if the kernel is constant in velocity, as for σ_in now. The template is a case in point: its LSF, redshifted, matches the data's at the same observed λ only at z = 0 or for an LSF constant in velocity. Otherwise even there Q is the other kernels' product only approximately, and it may exceed 1.

  - **Update.** `grasp.sampling` (an input's resolution as a kernel), `grasp.smoother` and `grasp.direct` (the quotient, its maximum, `summary()`), `doc/lsf_and_prf.md` (The input's own resolution; An input coarser than the kernels' Gaussian part, which says the input's resolution "can be removed only from a Gaussian"), `doc/usage.md`, and tests: an input smoothed by a known non-Gaussian kernel and then by the rest, against a native input smoothed once by all of them; Q's maximum; and refusal of an unbounded Q.


## Accuracy and speed (Phase 3)

- [ ] Say what the plan's errors do to the fitted parameters, at the data's S/N.

  - **Why.** `Smoother.accuracy()` bounds the smoothing's errors as fractions of a reference line's depth (`doc/accuracy.md`, An a-priori estimate). A user wants to know instead whether those errors move σ_v, z, h₃ or h₄ by an amount that matters against the parameters' own uncertainties. That depends on the noise, and on where in frequency the information on each parameter lies: an error at frequencies where the data carry no information costs nothing.

  - **Where the information lies.** For a Gaussian kernel, white noise and a template whose transform has a flat modulus, the information on σ at frequency ν goes as `u⁴ exp(−u²)`, with `u = 2πνσ`. It peaks where the kernel's transfer function is e⁻¹, and 97% of it lies where the transfer function exceeds 0.05, which is where Sargent et al. (1978) cut their Fourier fits (`doc/references.md`). A real template's transform is not flat, so the actual weight at each frequency is `|∂H/∂θ|² |S̃|²` over the noise's power, which grasp can compute. This may also inform the open question on output projections.

  - **What.** For a fit linearized about θ, with noise covariance C at the outputs and Jacobian `J = ∂m/∂θ` (JAX gives it through the `Smoother`), an error δm in the model shifts the parameters by

    ```text
    δθ = A δm,   A = (Jᵀ C⁻¹ J)⁻¹ Jᵀ C⁻¹.
    ```

    There are two ways to use it. First, the worst case: with every output's error at most the bound ε (in flux units, e.g. times the continuum for a normalized spectrum), `|δθ_i| ≤ ε Σ_j |A_ij|`. This is conservative, since it lets errors of either sign add. Second, the shift itself: δm measured on the user's own spectrum, as the plan's output less that of a more accurate plan (e.g. a finer working grid). Either is compared with the Cramér-Rao error, `√[(Jᵀ C⁻¹ J)⁻¹]_ii`.

  - **Form.** Start as a section of `doc/accuracy.md` with a worked example on a test spectrum: σ_v's shift from the bound, and from the measured δm, against its Cramér-Rao error at a few S/N, in `notebooks/accuracy.py`. A helper (e.g. a method of the `Smoother` taking θ and the noise) only if the example shows it is needed: ask.

  - **Update.** `doc/accuracy.md`, `notebooks/accuracy.py`, `doc/usage.md` (Accuracy against speed), and tests for any helper.

- [ ] A warp, as a user-selectable alternative to banded sums for an LSF in λ, where it is accurate enough.

  - **What.** The static change of coordinate `x = ∫ dλ/σ(λ)`, built once, makes a Gaussian LSF of varying σ nearly a unit Gaussian in x, so an FFT can apply it: the first pass's band-limited spectrum is evaluated on a grid uniform in x (exactly, by the Kaiser-Bessel interpolation it already has), multiplied by the unit kernel's transfer function, and evaluated at the outputs. Any K of fixed shape applies the same way, if all its widths scale together. This is the README's "resampling onto irregular wavelength/velocity grids (for variable kernels)". Not to be confused with a traced warp (smooth's Phase 8: gradients in the LSF's shape), which stays unbuilt.

  - **Why it may pay.** Banded sums cost about `16 σ/Δx` weights per output, so they grow with the LSF's width and with the outputs' density; an FFT does not. In the benchmarks, sedpy's warped FFT (`smoothtype="lsf"`) is 2.6–3.1 times faster than grasp's banded sums for point samples at `w` = 20 (28 against 74 ms at 10⁶), and for outputs denser than the LSF grasp's own FFT path is 10–21 times faster than banded sums, knots included (`doc/benchmarks.md`). A smoothed library kept on the input's grid is the case that would gain most.

  - **Accuracy.** The warp is approximate to first order in σ′ = dσ/dλ: in λ its kernel is `N(x(λ) − x(λ′); 1)/σ(λ′)`, neither convention, shifted by `σσ′/2` and skewed by `3σ′`. Measured in smooth with the reference: ≤ 7e-7 of the local flux for MILES, DESI and the NIRSpec gratings, but 2.2e-4 for NIRSpec PRISM, whose σ changes by up to 2% of itself per σ (`doc/methods.md`, Why not a warp). On a unit-depth line as narrow as the kernel the error is about `0.1 g` of its depth, with g the scale's derivative, for every shape tried (smooth PLAN.md D4). Subtracting an input resolution in quadrature changes the kernel's shape in x unless σ_in scales with σ.

  - **The check.** The error is known before any call from σ(λ) alone, so: measure it against banded sums (exact) on the test truths and on LSFs of chosen σ′, as a function of max |σ′| over the outputs; add it to `Smoother.accuracy()` as the warp's term; and offer the warp as an option (e.g. `lsf_method="banded" | "warp"`), perhaps with an `"auto"` that takes the warp where its bound is below a tolerance and it is faster, as the README's "automatic choice of the most efficient method" suggests. Time it against banded sums and sedpy in `tests/test_timing.py`.

  - **History.** smooth planned the warp as the method for varying LSFs and deferred it (2026-12-08) once banded sums proved exact and cheap for pixels about one σ wide, keeping it as an option for outputs much denser than the LSF (smooth `doc/dev-history.md`, Variable LSFs). grasp's `doc/methods.md` (Why not a warp) and `doc/glossary.md` (Warp) say grasp does not build it; they would change.

  - **Update.** `grasp.direct` or a module of its own, `grasp.smoother` (the option, `summary()`, `accuracy()`), `doc/methods.md`, `doc/lsf_and_prf.md`, `doc/glossary.md`, `doc/accuracy.md`, `doc/usage.md`, `doc/benchmarks.md`, and tests: warp against banded sums and the reference, its error against σ′, and the bound holding.

- [ ] Optionally, segment sums of the cubic and linear interpolants from the B-spline's tabulated moments, as the exact evaluation's now are: they build more slowly than it (0.85 s at 10⁶ for the cubic from `h/4`, against 0.41 s).

- [ ] A GPU run of the benchmarks, with float32 against float64 (PLAN.md D9: float64 only, for now), when a GPU is available.

## Manual (Phase 2)

- [ ] Optionally, smooth's `banded.ipynb` figures for `doc/lsf_and_prf.md`: one pixel as a weighted sum; why a sum over the nodes is exact for a Gaussian and not for a top-hat; the two passes.

- [ ] A read of the whole manual for consistency. Five pages were written by one agent and four by others: check the voice, the terms against `doc/glossary.md`, repetition between `methods.md`, `lsf_and_prf.md` and `sampling.md`, and that each page stands alone.

- [ ] The pedagogical document the README asks the manual to become. Agree its form with the user first (TeX Live is installed, with latexmk and xelatex; pandoc is not). The pages read in the order of `doc/README.md`.

- [ ] Two figures after Sargent et al. (1977) for the pedagogical document (`doc/references.md`).

  - **The quotient** (their Fig. 2). A C3K spectrum broadened by σ_v through grasp, with photon noise, its transform divided by that of the unbroadened spectrum, against the Gaussian transfer functions of three σ. It shows smoothing as a product in Fourier space, the frequency at which the noise takes over, the low frequencies that the continuum and the window's ends disturb, and the band that carries the information on σ (under Accuracy and speed, above).

  - **Recovery of a known σ** (their Figs. 3 and 7). σ_out/σ_in against σ_in, from many noise realizations fitted in pixel space through grasp, down to σ below a pixel and near the input's own resolution, where discrete convolutions are biased (Westfall et al. 2011 found pPXF v4.5 25% high at 0.66 pixel). The Fourier quotient on the same spectra would show the contrast: in the Monte Carlo of `doc/references.md` its scatter in σ is 1.1–2.5 times the pixel-space bound, and with the 1977 rule for k_H it is biased 1–3% low.

  - **Update.** A notebook (or sections of an existing one), its figures in `doc/figures/` following `figstyle.py`, and the pedagogical document, whose form is still to be agreed.

## Open questions

- [ ] **Output projections.** Point samples are values, not projections: a smoothed spectrum undersampled by its output grid aliases. An output that is the best approximation under a given reading (e.g. low-passed at the output's Nyquist frequency before sampling) is possible; is it wanted?

- [ ] **DESI resolution matrices** as a PRF given per pixel (deferred in smooth; needs test data).

- [ ] **A covariance for the model's errors** (Czekala et al. 2015, ApJ 812, 128; not read in this project). A fit can carry the model's expected error as a covariance, stationary with a chosen power spectrum, rather than ignore it (template mismatch at high frequencies) or refuse the model (one coarser than the kernels' Gaussian part, `sandbox/coarse-input-fiber/`). Could grasp supply that power spectrum, e.g. from the kernels' transfer functions, the input's resolution and a finer model of a similar star? The fit itself, like the polynomials that stand in for Sargent et al.'s low-frequency cut, belongs to the fitting code, not to grasp (the user, 2026-12-29). To think about; nothing to build yet.

## Not requested yet: ask before building

- [ ] The sedpy drop-in, `grasp.compat.smoothspec`, if prospector needs it (not ported, the user, 2026-12-23).

- [ ] `Pixels` segments in a `Stitched` input.

- [ ] A `Smoother` working in λ, for kernels of constant width in Å with no velocity kernels. The plans already do this (`FFTPlan` or `PixelPlan` with `kind="wavelength"`).

- [ ] Traced kernels beyond the named ones in the `Smoother`, e.g. a sampled LOSVD. Its instrumental half is the item on fitting instrumental parameters, under Kernels.
