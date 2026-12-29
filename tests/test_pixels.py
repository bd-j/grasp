"""Tests for grasp.pixels: pixel averages (fused or segment sums), point samples, and the truths.

Pixel averages are in λ, ``∫ f dλ / Δλ`` (PLAN.md D5). Pixels of one width
in the working coordinate are fused into the kernels' product as a top-hat;
others are averaged by segment sums on the plan's upsampled grid.
"""

import importlib.util

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.integrate import quad

from grasp import kernels, pixels, spreading
from grasp.fft import FFTPlan, interpolation_taps
from grasp.grids import midpoints, to_coord
from grasp.pixels import PixelPlan, mean_position, pixel_weights
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from grasp.sampling import Pixels, Samples
from analytic import gaussian_line, gaussian_line_tophat, interpolation_bound
from test_lines import PHASES, X_SINGLE, single_lines
from testdata import DATA, load_input, load_truth

SIGMA_IN = 3.0 / SIGMA_TO_FWHM                   # single lines at 3 px per FWHM
# output interpolations: linear from h/32, the cubic B-spline from h/4, and the
# exact band-limited value (the default for band-limited readings)
SETTINGS = [("linear", 32), ("cubic", 4), ("bandlimited", None)]


def test_weights_average_in_lambda():
    """Segment-sum weights average constants exactly, and linear functions in λ.

    In velocity (x = c ln λ) the λ-average of x − a over [a, b] is
    c (u/(1 − e^(−u)) − 1) with u = (b − a)/c: Δ²/(12c) above the
    x-average. In wavelength the two are the same.
    """
    x0, step = 990.0, 1 / 32
    x_edges = np.array([1000.0, 1007.5, 1007.6, 1031.0])
    xs = x0 + step * np.arange(2000)
    for kind in ("velocity", "wavelength"):
        node, pixel, weight = pixel_weights(x0, step, x_edges, kind, "cubic")
        # to rounding, summed over ~1000 weights
        assert np.allclose(np.bincount(pixel, weights=weight), 1.0, rtol=0, atol=1e-13)
        a, b = x_edges[:-1], x_edges[1:]
        mean = np.bincount(pixel, weights=weight * (xs[node] - a[pixel]))
        if kind == "velocity":
            u = (b - a) / CKMS
            exact = CKMS * (u / -np.expm1(-u) - 1)
        else:
            exact = (b - a) / 2
        # rounding is ~c × 1e-16 = 3e-11; the λ term Δ²/(12c) is 1.6e-5 for Δ = 7.5
        assert np.max(np.abs(mean - exact)) < 1e-9


@pytest.mark.parametrize("interpolation", ["linear", "cubic", "bandlimited"])
def test_weights_integrate_the_interpolant(interpolation):
    """In wavelength, segment sums are the exact average of the grid's interpolant.

    Piecewise-linear through the values ``y``, or the cubic B-spline or
    Kaiser-Bessel window whose coefficients they are (`fft.FFTPlan.fine`),
    against a dense trapezoid, to within the trapezoid's own error.
    Measured: 6.2e-8 (linear), 8.8e-9 (cubic) and 7.6e-9 (band-limited);
    `test_kaiser_bessel_weights` checks the last more closely.
    """
    rng = np.random.default_rng(2)
    x0, step = 0.0, 0.25
    y = rng.normal(size=200)
    x_edges = np.sort(rng.uniform(1.0, 48.0, 30))
    node, pixel, weight = pixel_weights(x0, step, x_edges, "wavelength", interpolation)
    out = np.bincount(pixel, weights=weight * y[node])
    # dense trapezoid of the interpolant over each pixel
    for p, (a, b) in enumerate(zip(x_edges[:-1], x_edges[1:])):
        x = np.linspace(a, b, 20001)
        t = (x - x0) / step
        j = np.floor(t).astype(int)
        offsets, w = interpolation_taps(t - j, interpolation)
        f = np.sum(w * y[j[:, None] + offsets], axis=-1)
        assert out[p] == pytest.approx(np.trapezoid(f, x) / (b - a), abs=1e-7)


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("kind, x0, step", [("wavelength", 0.0, 0.25),
                                          ("velocity", CKMS * np.log(5000.0), 150.0)])
def test_kaiser_bessel_weights(kind, x0, step):
    """The Kaiser-Bessel interpolant's segment sums are its exact λ-average over each pixel.

    The window is integrated over each pixel from its tabulated moments,
    with the λ measure ``e^((x − a)/c)`` in velocity expanded over the
    window (`pixels._kaiser_bessel_weights`), against adaptive quadrature
    of the interpolant (which warns of rounding at 1e-13 in velocity).
    Measured: 4.2e-14 (λ), 1.9e-13 (velocity, a step of 150 km/s, so the
    window spans 1950 km/s). Gauss-Legendre at 4 points per step, as
    before, erred by 1.2e-8 and 8.5e-9.
    """
    rng = np.random.default_rng(5)
    span = 200 * step
    y = rng.normal(size=240)
    x_edges = np.sort(x0 + rng.uniform(20 * step, span - 20 * step, 11))
    node, pixel, weight = pixel_weights(x0, step, x_edges, kind, "bandlimited")
    out = np.bincount(pixel, weights=weight * y[node])
    half = spreading.WIDTH * step / 2

    def interpolant(x):
        m = np.arange(int((x - x0 - half) / step) - 1, int((x - x0 + half) / step) + 2)
        return np.sum(y[m] * spreading.kernel((x - x0 - m * step) / half))

    for p, (a, b) in enumerate(zip(x_edges[:-1], x_edges[1:])):
        measure = ((lambda x: np.exp((x - a) / CKMS)) if kind == "velocity"
                   else (lambda x: 1.0))
        # in the offset from a, which large coordinates in velocity would round
        total = quad(lambda u: interpolant(a + u) * measure(a + u), 0, b - a, limit=400,
                     epsabs=1e-13, epsrel=1e-13)[0]
        norm = CKMS * np.expm1((b - a) / CKMS) if kind == "velocity" else b - a
        assert out[p] == pytest.approx(total / norm, abs=1e-12)


@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
@pytest.mark.parametrize("pixel_over_sigma", [0.5, 1.0, 2.0, 4.0])
def test_variable_pixels(pixel_over_sigma, interpolation, upsample):
    """Pixels whose widths vary by ±15% (segment sums) match the closed form.

    Eight single lines at 3 px per FWHM, each at a different phase within
    its pixel, smoothed by σ_k = 0.5 and 2 px. Segment sums integrate the
    piecewise-linear interpolant of the h/32 grid exactly, which errs by
    about (h/32)²/(12σ_t²) of the peak; the reading adds < 5e-5 (measured:
    up to 8.1e-5 in all linearly from h/32, 4.3e-5 by the cubic from h/4,
    and 3.9e-5, the reading's alone, by the default exact evaluation, at
    0.5 σ_t and σ_k = 0.5 px).
    """
    for sigma_k in (0.5, 2.0):
        sigma_t = np.hypot(SIGMA_IN, sigma_k)
        mean_width = pixel_over_sigma * sigma_t
        n = int(300 / mean_width)
        widths = mean_width * np.linspace(0.85, 1.15, n)
        edges = 50.37 + np.concatenate([[0.0], np.cumsum(widths)])
        mid = 0.5 * (edges[1:] + edges[:-1])
        chosen = np.linspace(10, n - 10, 8).astype(int)
        centers = mid[chosen] + widths[chosen] * (PHASES - 0.5)
        flux = single_lines(X_SINGLE, centers, SIGMA_IN, SIGMA_IN)
        plan = PixelPlan(Samples(X_SINGLE), Pixels(edges), "wavelength", reach=8 * sigma_k + 3,
                         interpolation=interpolation, upsample=upsample)
        assert not plan.fused
        out = np.asarray(plan(jnp.asarray(flux), kernels.gaussian_transfer(plan.nu, sigma_k)))
        peak = SIGMA_IN / sigma_t
        truth = 1 + sum(gaussian_line_tophat(mid, c, sigma_t, -peak, widths) - 1 for c in centers)
        step = plan.plan.fine_step
        bound = (step**2 / (12 * sigma_t**2) if interpolation == "linear"
                 else interpolation_bound(step, sigma_t, interpolation)) + 5e-5
        assert np.max(np.abs(out - truth)) / peak < bound, f"sigma_k = {sigma_k}"


@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
def test_fused_matches_segment_sums(interpolation, upsample):
    """Where pixels have one width, the fused top-hat and segment sums agree.

    Both are within the output interpolation of the closed form; they differ
    by less than that bound.
    """
    sigma_k = 1.0
    sigma_t = np.hypot(SIGMA_IN, sigma_k)
    width = 1.3 * sigma_t
    edges = 50.37 + width * np.arange(int(300 / width))
    mid = 0.5 * (edges[1:] + edges[:-1])
    centers = mid[np.linspace(10, mid.size - 10, 8).astype(int)] + width * (PHASES - 0.5)
    flux = jnp.asarray(single_lines(X_SINGLE, centers, SIGMA_IN, SIGMA_IN))

    grid = dict(interpolation=interpolation, upsample=upsample)
    fused = PixelPlan(Samples(X_SINGLE), Pixels(edges), "wavelength", reach=8 * sigma_k + 3,
                      **grid)
    assert fused.fused
    out_fused = np.asarray(fused(flux, kernels.gaussian_transfer(fused.nu, sigma_k)))
    # the same pixels by segment sums, on a plan whose window covers the edges,
    # with the straight line added at each pixel's mean position
    plan = FFTPlan(Samples(X_SINGLE), edges, "wavelength", reach=8 * sigma_k + 3, **grid)
    node, pixel, weight = pixel_weights(plan.x0, plan.fine_step, edges, "wavelength",
                                        interpolation)
    y, line = plan.fine(flux, kernels.gaussian_transfer(plan.nu, sigma_k))
    k = (mean_position(edges, "wavelength") - plan.x0) / plan.dx
    out_sums = np.bincount(pixel, weights=weight * np.asarray(y)[node]) + np.asarray(line(k))

    peak = SIGMA_IN / sigma_t
    truth = 1 + sum(gaussian_line_tophat(mid, c, sigma_t, -peak, width) - 1 for c in centers)
    bound = interpolation_bound(plan.fine_step, sigma_t, interpolation)
    for out in (out_fused, out_sums):
        assert np.max(np.abs(out - truth)) / peak < bound + 5e-5
    assert np.max(np.abs(out_fused - out_sums)) / peak < bound


@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
def test_point_samples(interpolation, upsample):
    """`Samples` outputs are the smoothed spectrum at the wavelengths given."""
    sigma_k = 1.0
    sigma_t = np.hypot(SIGMA_IN, sigma_k)
    samples = 51.37 + 2.0 * np.arange(139) + 0.3 * np.sin(np.arange(139))
    flux = jnp.asarray(single_lines(X_SINGLE, [120.3, 200.7], SIGMA_IN, SIGMA_IN))
    plan = PixelPlan(Samples(X_SINGLE), Samples(samples), "wavelength", reach=8 * sigma_k + 3,
                     interpolation=interpolation, upsample=upsample)
    assert not plan.fused
    assert np.array_equal(plan.centers, samples)
    out = np.asarray(plan(flux, kernels.gaussian_transfer(plan.nu, sigma_k)))
    truth = single_lines(plan.centers, [120.3, 200.7], SIGMA_IN, sigma_t)
    bound = interpolation_bound(plan.plan.fine_step, sigma_t, interpolation) + 5e-5
    assert np.max(np.abs(out - truth)) * sigma_t / SIGMA_IN < bound


# --- flux ------------------------------------------------------------------------

# five isolated lines, 1200 km/s apart, on a log-uniform 2 km/s grid, at 3 px per
# FWHM and five sub-pixel phases
H_V = 2.0
XV = CKMS * np.log(5000.0) + H_V * np.arange(8000)
LAM_V = np.exp(XV / CKMS)
SIGMA_V_IN = 3.0 / SIGMA_TO_FWHM * H_V
LINES_V = XV[2000] + 1200.0 * np.arange(5) + H_V * np.arange(5) / 5
PROFILES_V = [np.exp(-0.5 * ((XV - c) / SIGMA_V_IN)**2) for c in LINES_V]
CONTINUUM_V = np.exp(-3 * (XV - XV[0]) / CKMS)          # λ^-3


def variance(profile, half):
    """A kernel's variance, by quadrature of its profile over ±half."""
    t = np.linspace(-half, half, 400001)
    k = profile(t)
    return np.trapezoid(t**2 * k, t) / np.trapezoid(k, t)


# transfer function and variance (km/s)² of each kernel
FLUX_KERNELS = {
    "gaussian": (lambda nu: kernels.gaussian_transfer(nu, 5.0), 25.0),
    "rotation ⊗ gaussian": (
        lambda nu: kernels.rotation_transfer(nu, 300.0, 0.6) * kernels.gaussian_transfer(nu, 1.6),
        variance(lambda t: kernels.rotation_profile(t, 300.0, 0.6), 300.0) + 1.6**2),
    "macroturbulence": (lambda nu: kernels.macroturbulence_transfer(nu, 5.0),
                        variance(lambda t: kernels.macroturbulence_profile(t, 5.0), 100.0)),
}


def per_line(edges, values, z):
    """Σ values × Δλ over the pixels nearest each line, in the observed frame."""
    mid = 0.5 * (edges[1:] + edges[:-1])
    observed = (1 + z) * np.exp(LINES_V / CKMS)
    nearest = np.argmin(np.abs(mid[:, None] - observed[None, :]), axis=1)
    return np.array([np.sum((values * np.diff(edges))[nearest == j]) for j in range(len(LINES_V))])


@pytest.mark.parametrize("z", [0.0, 0.5])
@pytest.mark.parametrize("pixels", ["log 10 km/s", "linear 0.37 Å"])
def test_flux_conservation(pixels, z):
    """Pixel averages conserve each line's flux, and the flux a line absorbs from a sloped continuum.

    The samples carry each line's flux in λ, h Σ (f_i − 1) λ_i / c (equal to
    the line's own to 2e-14 at 3 px per FWHM). In the observed frame, with
    flux densities not rescaled, that flux is (1 + z) times larger. A kernel
    in velocity also raises it by ∫ K(u) e^(u/c) du = 1 + var/(2c²): 1.1e-7
    for the rotation (v sin i = 300 km/s). Checked for emission lines on a
    unit continuum, and for the flux that absorption lines (depth 0.8) take
    from a λ^-3 continuum, which is that continuum smoothed alone minus the
    spectrum. The lines' smoothed width is σ_t ≈ 5.6 km/s (Gaussian).

    Measured, against those expectations:

    - segment sums (linear pixels): ≤ 1.6e-11 for the Gaussian and the
      rotation; 2e-8 for macroturbulence, whose slowly falling transform
      leaves ringing tails across the lines' summation windows;
    - fused (log pixels): ≤ 1.1e-6, the same for every output
      interpolation from linear h/32 to cubic h/64, so not the
      interpolation; not traced further;
    - point samples, for contrast, lose 0.3-0.4% of a line's flux on the
      log pixels (1.8 σ_t wide) and 11-56% on the linear ones (2.6-4 σ_t).
    """
    lo = (1 + z) * np.exp(LINES_V[0] / CKMS) - 15
    hi = (1 + z) * np.exp(LINES_V[-1] / CKMS) + 15
    match pixels:
        case "log 10 km/s":
            edges = np.exp(np.arange(CKMS * np.log(lo), CKMS * np.log(hi), 10.0) / CKMS)
        case "linear 0.37 Å":
            edges = np.arange(lo, hi, 0.37) + 0.0137
    plan = PixelPlan(Samples(LAM_V), Pixels(edges), "velocity", reach=8 * 5.0 + 320.0,
                     z_range=(z, z))
    assert plan.fused == (pixels == "log 10 km/s")
    bound = 3e-6 if plan.fused else 5e-8

    emission = jnp.asarray(1 + sum(PROFILES_V))
    absorption = jnp.asarray(CONTINUUM_V * (1 - 0.8 * sum(PROFILES_V)))
    carried = np.array([H_V * np.sum(p * LAM_V / CKMS) for p in PROFILES_V])
    absorbed = np.array([H_V * np.sum(0.8 * p * CONTINUUM_V * LAM_V / CKMS) for p in PROFILES_V])
    for name, (transfer, var) in FLUX_KERNELS.items():
        H = transfer(plan.nu)
        factor = (1 + z) * (1 + var / (2 * CKMS**2))
        flux = per_line(edges, np.asarray(plan(emission, H, z)) - 1, z)
        assert np.max(np.abs(flux / (factor * carried) - 1)) < bound, name
        taken = per_line(edges, np.asarray(plan(jnp.asarray(CONTINUUM_V), H, z) - plan(absorption, H, z)), z)
        assert np.max(np.abs(taken / (factor * absorbed) - 1)) < bound, name

    sampler = PixelPlan(Samples(LAM_V), Samples(midpoints(edges, "velocity")), "velocity",
                        reach=8 * 5.0 + 320.0, z_range=(z, z))
    H, var = FLUX_KERNELS["gaussian"]
    flux = per_line(edges, np.asarray(sampler(emission, H(sampler.nu), z)) - 1, z)
    assert np.max(np.abs(flux / ((1 + z) * carried) - 1)) > 1e-3


UVES = ["uves_cahk__native_sun_cahk", "uves_cahk__native_adwarf_cahk",
        "uves_halpha__native_sun_halpha", "uves_halpha__native_adwarf_halpha"]


@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
@pytest.mark.parametrize("name", UVES)
def test_uves_truths(name, interpolation, upsample):
    """UVES: Gaussian LSF ⊗ rotation, averaged over 0.1 Å pixels by segment sums, within 1e-4.

    The LSF is constant in velocity (σ = 1.59 km/s, about 1.6 native pixels)
    and the pixels in λ, so they are not one top-hat in the working
    coordinate. Measured: ≤ 2.0e-5 of the local flux, ≤ 7.3e-6 of the
    largest, linear from h/32; ≤ 9.3e-6, the truths' own floor, cubic from
    h/4 and band-limited. Point samples would miss by up to 60%: the pixels
    (7.5 km/s at 4000 Å) are twice the LSF's FWHM.
    """
    truth = load_truth(name)
    assert truth["reading"] == "bandlimited"
    data = load_input(truth["input"])
    for row, vsini in enumerate(truth["vsini"]):
        plan = PixelPlan(Samples(data["wave"]), Pixels(truth["edges"]), "velocity",
                         reach=8 * truth["lsf_sigma"] + vsini + 2, interpolation=interpolation,
                         upsample=upsample)
        assert not plan.fused
        H = kernels.gaussian_transfer(plan.nu, truth["lsf_sigma"])
        if vsini:
            H = H * kernels.rotation_transfer(plan.nu, vsini, truth["epsilon"])
        out = np.asarray(plan(jnp.asarray(data["flux"]), H))
        assert np.max(np.abs(out / truth["truth"][row] - 1)) < 1e-4, f"v sin i = {vsini}"


@pytest.mark.parametrize("name", ["xsl_uvb__native_sun_cahk", "xsl_vis__native_sun_cat",
                                  "xsl_nir__native_sun_co", "xsl_uvb__native_kgiant_cahk"])
@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
def test_xsl_truths(name, interpolation, upsample):
    """XSL: Gaussian LSF ⊗ rotation ⊗ log-λ pixel (fused), from native C3K read as band-limited, within 1e-4.

    Measured: ≤ 4.0e-6 of the local flux, linear from h/32; ≤ 3.9e-6, the
    truths' own floor, cubic from h/4 and band-limited.
    """
    truth = load_truth(name)
    assert truth["reading"] == "bandlimited"
    data = load_input(truth["input"])
    for row, vsini in enumerate(truth["vsini"]):
        plan = PixelPlan(Samples(data["wave"]), Pixels(truth["edges"]), "velocity",
                         reach=8 * truth["lsf_sigma"] + vsini, interpolation=interpolation,
                         upsample=upsample)
        assert plan.fused
        H = kernels.gaussian_transfer(plan.nu, truth["lsf_sigma"])
        if vsini:
            H = H * kernels.rotation_transfer(plan.nu, vsini, truth["epsilon"])
        out = np.asarray(plan(jnp.asarray(data["flux"]), H))
        assert np.max(np.abs(out / truth["truth"][row] - 1)) < 1e-4, f"v sin i = {vsini}"


def test_xsl_segment_sums(monkeypatch):
    """XSL's log-λ pixels by segment sums instead of fused: both match the truths, and each other.

    Segment sums average in λ and the fused top-hat in c ln λ, so the two
    differ by about Δ² f′/(12c) (doc/methods.md, Output pixels). Forced by
    `pixels.WIDTH_RTOL` = 0, on the four XSL truths, every row. Measured,
    by the default exact evaluation, as by the cubic from h/4: segment sums
    ≤ 3.2e-6 of the local flux against the truths, the truths' own floor,
    and ≤ 2.2e-6 against the fused pixels (linear from h/32: 3.8e-6 and
    2.0e-6).
    """
    for name in ["xsl_uvb__native_sun_cahk", "xsl_vis__native_sun_cat", "xsl_nir__native_sun_co",
                 "xsl_uvb__native_kgiant_cahk"]:
        truth = load_truth(name)
        data = load_input(truth["input"])
        flux = jnp.asarray(data["flux"])
        for row, vsini in enumerate(truth["vsini"]):
            reach = 8 * truth["lsf_sigma"] + vsini
            source, target = Samples(data["wave"]), Pixels(truth["edges"])
            fused = PixelPlan(source, target, "velocity", reach=reach)
            with monkeypatch.context() as m:
                m.setattr(pixels, "WIDTH_RTOL", 0.0)
                sums = PixelPlan(source, target, "velocity", reach=reach)
            assert fused.fused and not sums.fused
            H = kernels.gaussian_transfer(fused.nu, truth["lsf_sigma"])
            if vsini:
                H = H * kernels.rotation_transfer(fused.nu, vsini, truth["epsilon"])
            out_fused, out_sums = np.asarray(fused(flux, H)), np.asarray(sums(flux, H))
            assert np.max(np.abs(out_sums / truth["truth"][row] - 1)) < 1e-5, f"{name}, row {row}"
            assert np.max(np.abs(out_sums / out_fused - 1)) < 5e-6, f"{name}, row {row}"


@pytest.mark.parametrize("name", ["ngsl_g430l__native_sun_ngsl430",
                                  "ngsl_g750l__native_mdwarf_ngsl750"])
def test_ngsl_truths(name):
    """NGSL: sampled, truncated Moffat ⊗ linear pixel (fused), from native C3K, within 1e-5.

    The Moffat is constant in λ, where native C3K lies on no lattice, so the
    input is read as piecewise-linear, like the truth, by its exact
    coefficients. Measured: 1.8e-6 (G430L) and 1.4e-7 (G750L), nearly all
    of it the kernel's own sampling every 0.01 Å: sampled every 0.0025 Å,
    4.1e-7 and 5.7e-8. A working grid 4x finer than the input, which cut
    corners, erred by up to 9.8e-5.
    """
    truth = load_truth(name)
    assert truth["reading"] == "linear"
    data = load_input(truth["input"])
    cutoff = truth["lsf_cutoff"]
    plan = PixelPlan(Samples(data["wave"], reading="linear"), Pixels(truth["edges"]),
                     "wavelength", reach=cutoff)
    assert plan.fused
    t = np.arange(-cutoff, cutoff + 1e-9, 0.01)
    k = kernels.moffat_profile(t, truth["lsf_fwhm"], truth["lsf_beta"], cutoff)
    out = np.asarray(plan(jnp.asarray(data["flux"]), plan.sampled_transfer(t, k)))
    assert np.max(np.abs(out / truth["truth"][0] - 1)) < 1e-5


# the truths' own pipeline, to recompute them at shifted pixel edges
_spec = importlib.util.spec_from_file_location("make_test_data", DATA / "make_test_data.py")
make_test_data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_test_data)


@pytest.mark.parametrize("name, center, n_pix", [
    ("uves_cahk__native_sun_cahk", 3933.66, 40),            # Ca K
    ("uves_cahk__native_sun_cahk", 3968.47, 40),            # Ca H
    ("uves_halpha__native_sun_halpha", 6562.8, 40),
    ("ngsl_g430l__native_sun_ngsl430", 3933.66, 16),
    ("ngsl_g750l__native_mdwarf_ngsl750", 6562.8, 16),
])
def test_pixel_phase_scan(name, center, n_pix):
    """Undersampled outputs at eight pixel phases, not one (Robertson 2017).

    The UVES pixels are twice the LSF's FWHM, and NGSL's are 0.6-0.8 of it.
    Around the strongest lines, the pixel edges are shifted by j/8 of a
    pixel, and the truth is recomputed by the truths' own pipeline
    (`make_test_data.truth`, no physical broadening). Pixel averages stay
    within 1e-4 of the local flux at every phase. Measured: ≤ 9.6e-6 (UVES,
    Ca K; 2.4e-5 with linear interpolation from h/32) and ≤ 2.1e-6 (NGSL,
    Ca H&K region). Point samples, for contrast,
    swing with the phase: 15-88% off in the Ca K core.
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    instr = make_test_data.instruments()[truth["instrument"]]
    i = np.searchsorted(truth["edges"], center)
    base = truth["edges"][i - n_pix // 2:i + n_pix // 2 + 1]
    width = np.diff(base).mean()
    for phase in np.arange(8) / 8:
        edges = base + phase * width
        ref = make_test_data.truth(data["wave"], data["flux"], instr, edges, 0.0, 0.0, 0.0,
                                   refine=1, reading=truth["reading"])
        if instr["kind"] == "moffat":
            cutoff = instr["cutoff"]
            plan = PixelPlan(Samples(data["wave"], reading="linear"), Pixels(edges),
                             "wavelength", reach=cutoff)
            t = np.arange(-cutoff, cutoff + 1e-9, 0.01)
            H = plan.sampled_transfer(t, kernels.moffat_profile(t, instr["fwhm"], instr["beta"], cutoff))
        else:
            plan = PixelPlan(Samples(data["wave"]), Pixels(edges), "velocity",
                             reach=8 * instr["sigma"] + 2)
            H = kernels.gaussian_transfer(plan.nu, instr["sigma"])
        out = np.asarray(plan(jnp.asarray(data["flux"]), H))
        assert np.max(np.abs(out / ref - 1)) < 1e-4, f"phase {phase}"


@pytest.mark.parametrize("interpolation, upsample", SETTINGS)
@pytest.mark.parametrize("output", ["pixels", "samples"])
def test_gradients(output, interpolation, upsample):
    """Autodiff matches finite differences for σ and z, through segment sums and point samples."""
    x = CKMS * np.log(5000.0) + 2.0 * np.arange(6000)
    x0 = x[3000] + 0.3
    line = jnp.asarray(gaussian_line(x, x0, 30.0, 0.6))
    # pixels of 0.2 Å, so not one width in velocity, around the line at z = 0.1
    edges = 1.1 * np.exp(x0 / CKMS) + 0.2 * np.arange(-12, 13)
    target = Pixels(edges) if output == "pixels" else Samples(midpoints(edges, "velocity"))
    plan = PixelPlan(Samples(np.exp(x / CKMS)), target, "velocity", reach=8 * 60.0,
                     z_range=(0.1, 0.1005), interpolation=interpolation, upsample=upsample)
    assert not plan.fused
    check_grads(lambda s: plan(line, kernels.gaussian_transfer(plan.nu, s), 0.1), (40.0,), order=1)
    H = kernels.gaussian_transfer(plan.nu, 40.0)
    check_grads(lambda z: plan(line, H, z), (0.1002,), order=1, eps=1e-7)


def test_strictness():
    """Plans refuse edges that do not increase, and unknown outputs."""
    wave = np.exp((CKMS * np.log(5000.0) + 2.0 * np.arange(6000)) / CKMS)
    with pytest.raises(ValueError, match="increasing"):
        PixelPlan(Samples(wave), Pixels([5100.0, 5099.0, 5101.0]), "velocity", reach=10.0)
    with pytest.raises(TypeError, match="output must be Samples or Pixels"):
        PixelPlan(Samples(wave), np.array([5100.0, 5101.0]), "velocity", reach=10.0)
