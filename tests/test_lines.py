"""Gaussian lines, smoothed by grasp and in closed form.

Every input is sampled on a grid of spacing h = 1, so widths are in input
pixels. Smoothing a Gaussian line by a Gaussian has a closed form
(`analytic.line_forest`), so every error is grasp's or the reading's.

- **Line forests.** Absorption or emission lines at random sub-pixel
  positions, already smoothed to ``sigma_in``, stand in for a smoothed model
  library (doc/sampling.md, Smoothed libraries). Smoothing is linear, so
  an emission forest's errors mirror an absorption forest's; both are run, to
  catch anything that assumes flux below the continuum.
- **Single lines.** Isolated emission lines, by px/FWHM, for two readings
  of the input (band-limited and linear), for samples near a lattice, and for output pixels wider than
  the lines (`PixelPlan`).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from grasp import kernels
from grasp.direct import BandedPlan
from grasp.fft import FFTPlan
from grasp.instrument import LSF
from grasp.pixels import PixelPlan
from grasp.reference import pixel_average
from grasp.resolution import SIGMA_TO_FWHM
from grasp.sampling import Pixels, Samples
from analytic import gaussian_line_tophat, interpolation_bound, line_forest

# lines every ~6 pixels at random sub-pixel positions, with amplitudes 0.1-0.6
RNG = np.random.default_rng(7)
X = np.arange(2000.0)
CENTERS = np.arange(30.0, 1970.0, 6.0)
CENTERS = CENTERS + RNG.uniform(-1.5, 1.5, CENTERS.size)
AMPLITUDES = RNG.uniform(0.1, 0.6, CENTERS.size)
X_OUT = np.sort(RNG.uniform(400.0, 1600.0, 1500))
SIGNS = {"absorption": -1.0, "emission": 1.0}


def forest(kind, x, sigma_in, sigma):
    """The forest of lines of width ``sigma_in``, smoothed to ``sigma``, at ``x``."""
    return line_forest(x, CENTERS, SIGNS[kind] * AMPLITUDES, sigma_in, sigma)


@pytest.mark.parametrize("kind", SIGNS)
@pytest.mark.parametrize("px_per_fwhm", [3.0, 4.0, 5.0])
def test_library_smoothing(kind, px_per_fwhm):
    """A library read as band-limited (the default) and smoothed by σ_k = 1-3 px matches the closed form.

    What remains is the final interpolation to the outputs, within its
    bound (`analytic.interpolation_bound`; doc/methods.md, step 4), and the
    reading's aliasing, which errs by < 6e-6 at these widths
    (doc/sampling.md). Measured, by the default exact evaluation, so the
    reading's alone: 1.3e-6, 2.5e-9 and 1.5e-9 at 3, 4 and 5 px/FWHM; by
    the cubic from h/4: 3.0e-6, 1.1e-6 and 5.7e-7 (linear from h/32: 2.1e-5,
    1.4e-5, 9.5e-6).
    """
    sigma_in = px_per_fwhm / SIGMA_TO_FWHM
    flux = jnp.asarray(forest(kind, X, sigma_in, sigma_in))
    plan = FFTPlan(Samples(X), X_OUT, "wavelength", reach=8 * 3.0 + 3)
    assert plan.bandlimited
    for sigma_k in (1.0, 2.0, 3.0):
        sigma_t = np.hypot(sigma_in, sigma_k)
        out = plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k))
        truth = forest(kind, X_OUT, sigma_in, sigma_t)
        bound = interpolation_bound(plan.fine_step, sigma_t, plan.interpolation) + 6e-6
        assert np.max(np.abs(out - truth)) < bound, f"sigma_k = {sigma_k}"


@pytest.mark.parametrize("sigma_k", [0.0, 0.25, 0.5])
def test_library_window_ends(sigma_k):
    """A library read as band-limited is right up to the ends of the plan's window.

    Without a taper, the kink where the window's detrended residual meets the
    zero padding reaches far inside: at 5 px/FWHM and σ_k = 0.25 px it errs
    by 7.5e-4 at 10 px from the window's ends, falling only as 1/d. The
    taper (readings.TAPER samples at each end) removes it, so outputs right
    next to the window's ends are within the output interpolation plus 1e-5.
    """
    sigma_in = 5.0 / SIGMA_TO_FWHM
    sigma_t = np.hypot(sigma_in, sigma_k)
    flux = jnp.asarray(forest("emission", X, sigma_in, sigma_in))
    x_out = np.arange(400.0, 600.0, 0.05) + 0.0137      # dense, from the window's low end in
    plan = FFTPlan(Samples(X), x_out, "wavelength", reach=8 * sigma_k + 3)
    out = plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k))
    truth = forest("emission", x_out, sigma_in, sigma_t)
    bound = interpolation_bound(plan.fine_step, sigma_t, plan.interpolation) + 1e-5
    assert np.max(np.abs(out - truth)) < bound


@pytest.mark.parametrize("kind", SIGNS)
def test_small_kernel_changes(kind):
    """With one plan, the change made by a small σ_v is right to 0.2% of itself.

    For example: a library at σ_in = 4 km/s and 3 px per FWHM (so h = 3.14
    km/s), smoothed to an 8 km/s instrument plus a velocity dispersion σ_v,
    with the kernel √(8² + σ_v² − 4²). grasp's absolute error, mostly the
    output interpolation, is nearly the same at every σ_v, so it cancels in
    the change, which shrinks as σ_v². Measured, by the default exact
    evaluation: an error of 2.7e-11, and the change right to 2.0e-9 of itself
    (the cubic from h/4: 2.1e-7 and 5.1e-6; linear from h/32: 4.1e-6 and
    6.5e-5).
    """
    h = SIGMA_TO_FWHM * 4.0 / 3                       # km/s per pixel
    sigma_in, sigma_inst = 4.0 / h, 8.0 / h
    flux = jnp.asarray(forest(kind, X, sigma_in, sigma_in))
    # one plan for every σ_v, as in a fit; its reach covers the largest σ_v
    reach = 8 * np.sqrt(sigma_inst**2 + (2.0 / h)**2 - sigma_in**2) + 3
    plan = FFTPlan(Samples(X), X_OUT, "wavelength", reach=reach)

    def smooth(sigma_v):
        """grasp's result and the closed form, for a dispersion σ_v (pixels)."""
        sigma_k = np.sqrt(sigma_inst**2 + sigma_v**2 - sigma_in**2)
        out = np.asarray(plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k)))
        return out, forest(kind, X_OUT, sigma_in, np.hypot(sigma_inst, sigma_v))

    out0, truth0 = smooth(0.0)
    for sigma_v_kms in (2.0, 0.5, 0.1):
        out, truth = smooth(sigma_v_kms / h)
        signal = truth - truth0
        assert np.max(np.abs((out - out0) - signal)) < 2e-3 * np.max(np.abs(signal))


@pytest.mark.parametrize("kind", SIGNS)
def test_small_kernel_changes_two_passes(kind):
    """σ_v by FFT, then an instrument that varies with λ by banded sums: exact, and so are the changes.

    The library and σ_v of `test_small_kernel_changes`, with an instrument
    rising from 7.6 to 8.4 km/s across the outputs, less the library's
    4 km/s, averaged over pixels 0.8-1.2 px wide (`direct.BandedPlan`). The
    second pass reads the first's grid as band-limited, so nothing is
    interpolated. Measured: an error of 3.2e-11, and the change right to
    2.6e-9 of itself (one pass: 2.1e-7 and 5.1e-6).
    """
    h = SIGMA_TO_FWHM * 4.0 / 3                       # km/s per pixel
    sigma_in = 4.0 / h
    inst = lambda x: (7.6 + 0.8 * (x - 400.0) / 1200.0) / h
    edges = np.cumsum(np.r_[500.37, np.random.default_rng(3).uniform(0.8, 1.2, 990)])
    flux = jnp.asarray(forest(kind, X, sigma_in, sigma_in))
    source = Samples(X, sigma_lambda=(X[[0, -1]], np.full(2, sigma_in)))
    plan = BandedPlan(source, Pixels(edges), "wavelength", reach=8 * 2.0 / h,
                      instrument=LSF(sigma_lambda=inst))

    def smooth(sigma_v):
        """grasp's pixel averages and the closed form's, for a dispersion σ_v (pixels)."""
        out = np.asarray(plan(flux, kernels.gaussian_transfer(plan.nu, sigma_v)))
        exact = lambda x: forest(kind, x, sigma_in, np.hypot(inst(x), sigma_v))
        return out, pixel_average(exact, edges, n_sub=4)

    out0, truth0 = smooth(0.0)
    assert np.max(np.abs(out0 - truth0)) < 1e-9
    for sigma_v_kms in (2.0, 0.5, 0.1):
        out, truth = smooth(sigma_v_kms / h)
        signal = truth - truth0
        assert np.max(np.abs(out - truth)) < 1e-9
        assert np.max(np.abs((out - out0) - signal)) < 1e-6 * np.max(np.abs(signal))


# Single lines: eight emission lines of unit amplitude on a unit continuum,
# each at a different sub-pixel phase, and far enough apart that each is
# effectively alone. Errors are in units of the smoothed line's peak,
# sigma_in / sigma_t.
PHASES = np.arange(8) / 8
X_SINGLE = np.arange(-50.0, 450.0)
LINES = 60.0 + 40.0 * np.arange(8) + PHASES
X_SINGLE_OUT = np.sort(RNG.uniform(40.0, 360.0, 4000))


def single_lines(x, centers, sigma_in, sigma):
    """Unit lines of width ``sigma_in`` at ``centers``, smoothed to ``sigma``, at ``x``."""
    return line_forest(x, centers, np.ones(len(centers)), sigma_in, sigma)


def pixel_layout(width):
    """Output pixels of ``width``, and eight line centers at phases j/8 within a pixel.

    The lines are ≥ 30 px apart, and the pixels reach 15 px (≥ 6 σ_t for the
    widths used here) beyond the first and last lines. Returns the pixel
    edges and the line centers.
    """
    step = np.ceil(30.0 / width)
    margin = np.ceil(15.0 / width)
    edges = 50.37 + width * np.arange(2 * margin + 7 * step + 2)
    centers = 50.37 + width * (margin + step * np.arange(8) + PHASES)
    return edges, centers


def line_fluxes(x, values, width, centers):
    """Each line's flux, Σ (values − 1) × width over the points nearest its center.

    Line by line, because summed over the eight phases the phase-dependent
    errors cancel.
    """
    nearest = np.argmin(np.abs(np.asarray(x)[:, None] - np.asarray(centers)[None, :]), axis=1)
    return np.array([np.sum(values[nearest == j] - 1) * width for j in range(len(centers))])


@pytest.mark.parametrize("px_per_fwhm", [1.5, 2.0, 3.0, 5.0])
def test_single_line_piecewise_linear(px_per_fwhm):
    """Read as piecewise-linear, a line is broadened by the hat's variance h²/6.

    With `Samples(reading="linear")` the input is read as piecewise-linear: the
    band-limited reading smoothed by the linear-interpolation hat, whose
    variance is h²/6 (doc/sampling.md). That lowers the peak of a line
    of total width σ_t by about h²/(12σ_t²) of itself. Measured within 10% of
    that for σ_k = 0.5-2 px.
    """
    sigma_in = px_per_fwhm / SIGMA_TO_FWHM
    flux = jnp.asarray(single_lines(X_SINGLE, LINES, sigma_in, sigma_in))
    plan = FFTPlan(Samples(X_SINGLE, reading="linear"), X_SINGLE_OUT, "wavelength",
                   reach=8 * 2.0 + 3)
    assert not plan.bandlimited
    for sigma_k in (0.5, 1.0, 2.0):
        sigma_t = np.hypot(sigma_in, sigma_k)
        out = plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k))
        truth = single_lines(X_SINGLE_OUT, LINES, sigma_in, sigma_t)
        err = np.max(np.abs(out - truth)) * sigma_t / sigma_in
        assert err == pytest.approx(1 / (12 * sigma_t**2), rel=0.1), f"sigma_k = {sigma_k}"


@pytest.mark.parametrize("px_per_fwhm", [3.0, 4.0, 5.0])
def test_single_line_bandlimited(px_per_fwhm):
    """Read as band-limited, a line at ≥ 3 px/FWHM is right to the output interpolation.

    The interpolation to the outputs errs by at most its bound
    (`analytic.interpolation_bound`; doc/methods.md, step 4), and the
    reading adds < 3.5e-5 of the peak for σ_k ≥ 0.5 px. Measured, by the
    default exact evaluation, so the reading's alone: 3.4e-5 at 3 px/FWHM,
    5.8e-8 at 4 and 1.8e-11 at 5 (the cubic from h/4: 3.9e-5, 3.1e-6,
    1.3e-6; linear from h/32, whose bound the dense outputs reach: 9.6e-5,
    3.9e-5, 2.6e-5).
    """
    sigma_in = px_per_fwhm / SIGMA_TO_FWHM
    flux = jnp.asarray(single_lines(X_SINGLE, LINES, sigma_in, sigma_in))
    plan = FFTPlan(Samples(X_SINGLE), X_SINGLE_OUT, "wavelength", reach=8 * 2.0 + 3)
    assert plan.bandlimited
    for sigma_k in (0.5, 1.0, 2.0):
        sigma_t = np.hypot(sigma_in, sigma_k)
        out = plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k))
        truth = single_lines(X_SINGLE_OUT, LINES, sigma_in, sigma_t)
        err = np.max(np.abs(out - truth)) * sigma_t / sigma_in
        assert err < interpolation_bound(plan.fine_step, sigma_t, plan.interpolation) + 5e-5, \
            f"sigma_k = {sigma_k}"


@pytest.mark.parametrize("snap", [True, False])
def test_single_line_off_lattice(snap):
    """Samples up to 0.004 h off a lattice: each `snap` option is right for its own case.

    - snap=True is right when the stored positions are rounded copies of the
      lattice the model was computed on (as native C3K's are);
    - snap=False is right when the model was computed at the stored
      positions; the band-limited reading then moves the samples onto the
      lattice to first order, g − δ g′.

    Either way, at 3 px/FWHM a line is right to the output interpolation plus
    1.2e-4 of its peak. Measured with the default exact evaluation, at
    σ_k = 0.5 px: snap=True 1.02e-4, the reading's own 3.4e-5 (the same
    lines on the lattice) and the rest from the lattice fit, whose origin is
    off by ~δ/√N; snap=False 3.6e-5. (The allowance was 8e-5 while the
    default was the cubic from h/4, whose bound covered the rest.) The other
    option errs by ≥ 1.1e-3: about δ × the line's slope.
    """
    sigma_in = 3.0 / SIGMA_TO_FWHM
    delta = 0.004 * np.random.default_rng(5).uniform(-1, 1, X_SINGLE.size)
    stored = X_SINGLE + delta
    computed_at = X_SINGLE if snap else stored
    flux = jnp.asarray(single_lines(computed_at, LINES, sigma_in, sigma_in))
    right = FFTPlan(Samples(stored, snap=snap), X_SINGLE_OUT, "wavelength", reach=8 * 2.0 + 3)
    wrong = FFTPlan(Samples(stored, snap=not snap), X_SINGLE_OUT, "wavelength",
                    reach=8 * 2.0 + 3)
    for sigma_k in (0.5, 1.0, 2.0):
        sigma_t = np.hypot(sigma_in, sigma_k)
        truth = single_lines(X_SINGLE_OUT, LINES, sigma_in, sigma_t)
        errors = []
        for plan in (right, wrong):
            # jit, so the move onto the lattice runs traced
            out = jax.jit(lambda f: plan(f, kernels.gaussian_transfer(plan.nu, sigma_k)))(flux)
            errors.append(np.max(np.abs(out - truth)) * sigma_t / sigma_in)
        bound = interpolation_bound(right.fine_step, sigma_t, right.interpolation) + 1.2e-4
        assert errors[0] < bound < 1e-3 < errors[1], f"sigma_k = {sigma_k}"


@pytest.mark.parametrize("pixel_over_sigma", [0.5, 1.0, 2.0, 4.0])
def test_single_line_pixel_integration(pixel_over_sigma):
    """Output pixels wider than the line: pixel averages and line flux match the closed form.

    The input is well sampled (3 px/FWHM, read as band-limited). Output
    pixels are Δ = 0.5-4 σ_t wide, so 4.7 down to 0.59 output px/FWHM, and
    the eight lines sit at eight phases within a pixel. The pixels have one
    width, so `PixelPlan` fuses their top-hat with the Gaussian kernel
    (PLAN.md D5).

    Both the pixel averages and each line's flux, Σ (out - 1) Δ over its
    pixels, are limited by the interpolation to the outputs, within its
    bound (`analytic.interpolation_bound`), and by the reading, which adds
    < 3.5e-5. Measured, by the default exact evaluation: averages ≤ 2.5e-5
    of the peak, flux ≤ 3.2e-6, nearly all the reading's (the cubic from
    h/4: 2.6e-5 and 3.2e-6; linear from h/32: 8.1e-5 and 2.1e-5). Point
    samples (`Samples` outputs) are the smoothed line at the pixel centers,
    to the same bound; they lose 1.4% of the flux at 1.2 px/FWHM and 60% at
    0.6 (doc/accuracy.md).
    """
    sigma_in = 3.0 / SIGMA_TO_FWHM
    for sigma_k in (0.5, 2.0):
        sigma_t = np.hypot(sigma_in, sigma_k)
        width = pixel_over_sigma * sigma_t
        edges, centers = pixel_layout(width)
        flux = jnp.asarray(single_lines(X_SINGLE, centers, sigma_in, sigma_in))
        mid = 0.5 * (edges[1:] + edges[:-1])
        H = kernels.gaussian_transfer
        plan = PixelPlan(Samples(X_SINGLE), Pixels(edges), "wavelength", reach=8 * sigma_k + 3)
        assert plan.fused
        # outputs on nodes of the upsampled grid would hide the interpolation error
        t = (plan.centers - plan.plan.x0) / plan.plan.fine_step
        assert np.ptp(t - np.floor(t)) > 0.5
        out = np.asarray(plan(flux, H(plan.nu, sigma_k)))

        peak = sigma_in / sigma_t
        truth = 1 + sum(gaussian_line_tophat(mid, c, sigma_t, -peak, width) - 1 for c in centers)
        bound = interpolation_bound(plan.plan.fine_step, sigma_t, plan.plan.interpolation) + 5e-5
        assert np.max(np.abs(out - truth)) / peak < bound, f"sigma_k = {sigma_k}"
        # at 3 px/FWHM the samples' flux (h = 1) is each line's to ~1e-14
        samples = line_fluxes(X_SINGLE, np.asarray(flux), 1.0, centers)
        pixels = line_fluxes(mid, out, width, centers)
        assert np.max(np.abs(pixels / samples - 1)) < bound, f"sigma_k = {sigma_k}"

        sampler = PixelPlan(Samples(X_SINGLE), Samples(mid), "wavelength", reach=8 * sigma_k + 3)
        points = np.asarray(sampler(flux, H(sampler.nu, sigma_k)))
        exact = single_lines(mid, centers, sigma_in, sigma_t)
        assert np.max(np.abs(points - exact)) / peak < bound, f"sigma_k = {sigma_k}"
