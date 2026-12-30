"""Tests for grasp.smoother: the public plan, by named kernels, instrument and bounds (PLAN.md D1, D3).

Three kinds of test:

- **every instrument case end to end:** the stored truths through a
  `Smoother` built once per truth, with bounds covering all its rows: XSL
  and UVES (an `LSF` in velocity, fused or by segment sums), MILES, DESI
  and NIRSpec (an `LSF` in λ, banded), and the stitched truths, with and
  without an instrument. The NGSL Moffat, a sampled kernel in λ, goes
  through the plans directly (`tests/test_pixels.py`);
- **plumbing:** the `Smoother` gives exactly what its plan gives with the
  kernels composed by hand, for point values and pixel averages as input;
- **the call:** NaN outside the bounds, names checked, and grad, jit and
  vmap.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from grasp import kernels, reference
from grasp.direct import BandedPlan
from grasp.instrument import LSF, PRF
from grasp.pixels import PixelPlan
from grasp.readings import TAPER
from grasp.reference import pixel_average
from grasp.resolution import CKMS, SIGMA_TO_FWHM, sigma_from_R
from grasp.sampling import Pixels, Samples, Stitched
from grasp.smoother import Smoother
from analytic import line_forest
from test_direct import (AMPLITUDES, CENTERS, FLUX, H_KMS, SIGMA_LINE, TRUTHS, WAVE, steep_lsf,
                         truth_lsf)
from test_stitched import check_jumps, inside, stitched_forest, stitched_input
from testdata import load_input, load_truth

VELOCITY = ["xsl_uvb__native_sun_cahk", "xsl_vis__native_sun_cat", "xsl_nir__native_sun_co",
            "xsl_uvb__native_kgiant_cahk", "uves_cahk__native_sun_cahk",
            "uves_cahk__native_adwarf_cahk", "uves_halpha__native_sun_halpha",
            "uves_halpha__native_adwarf_halpha"]
STITCHED = ["prism__composite_r3k_like", "miles__composite_mixed_stitch",
            "desi__composite_mixed_stitch"]


def truth_bounds(truth):
    """Bounds covering every row of a truth: σ_v and v sin i where any row has one, and z's range."""
    bounds = dict(z=(truth["z"].min(), truth["z"].max()))
    for name in ("sigma_v", "vsini"):
        if truth[name].max() > 0:
            bounds[name] = truth[name].max()
    return bounds


def truth_params(truth, row, bounds):
    """A truth row's parameters, for a Smoother with ``bounds``."""
    params = dict(z=truth["z"][row])
    if "sigma_v" in bounds:
        params["sigma_v"] = truth["sigma_v"][row]
    if "vsini" in bounds:
        params.update(vsini=truth["vsini"][row], epsilon=truth["epsilon"])
    return params


@pytest.mark.parametrize("name", VELOCITY)
def test_velocity_truths(name):
    """XSL and UVES through one Smoother per truth, for every v sin i, within 1e-4.

    An `LSF` of the truth's σ in velocity joins rotation in one FFT: XSL's
    log-λ pixels are fused, UVES's 0.1 Å pixels averaged by segment sums.
    The plan's reach holds the largest v sin i, 300 km/s, for every row.
    Measured: ≤ 3.9e-6 (XSL) and ≤ 9.3e-6 (UVES) of the local flux, as
    with a plan per row (`tests/test_pixels.py`).
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    bounds = truth_bounds(truth)
    smoother = Smoother(Samples(data["wave"]), Pixels(truth["edges"]), bounds=bounds,
                        lsf=LSF(sigma_v=truth["lsf_sigma"]))
    assert isinstance(smoother.plan, PixelPlan) and smoother.plan.fused == name.startswith("xsl")
    flux = jnp.asarray(data["flux"])
    for row in range(truth["truth"].shape[0]):
        out = np.asarray(smoother(flux, **truth_params(truth, row, bounds)))
        assert np.max(np.abs(out / truth["truth"][row] - 1)) < 1e-4, f"row {row}"


@pytest.mark.parametrize("name", TRUTHS)
def test_banded_truths(name):
    """MILES, DESI and NIRSpec through one Smoother per truth, to 1e-5 of the local flux.

    An `LSF` in λ, banded after the FFT. The input's resolution is a
    dispersion in velocity (constant R, ``Samples(sigma_v=...)``), which
    becomes an exact table in Å for the instrument. As in
    `test_direct.test_truths`, the pixels within `TAPER` + 6 input samples
    of the truth's ends are dropped. Measured: ≤ 2.0e-6, as
    `test_direct.test_truths`.
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    margin = np.exp((TAPER + 6) * data["dln_wave"])
    edges = truth["edges"]
    keep = np.flatnonzero((edges[:-1] > edges[0] * margin) & (edges[1:] < edges[-1] / margin))
    edges = edges[keep[0]:keep[-1] + 2]
    bounds = truth_bounds(truth)
    smoother = Smoother(Samples(data["wave"], sigma_v=sigma_from_R(data["R"])), Pixels(edges),
                        bounds=bounds, lsf=LSF(sigma_lambda=truth_lsf(truth)))
    assert isinstance(smoother.plan, BandedPlan)
    flux = jnp.asarray(data["flux"])
    for row in range(truth["truth"].shape[0]):
        out = np.asarray(smoother(flux, **truth_params(truth, row, bounds)))
        expected = truth["truth"][row, keep[0]:keep[-1] + 1]
        assert np.max(np.abs(out / expected - 1)) < 1e-5, f"row {row}"


@pytest.mark.parametrize("jumps", ["strict", "pad"])
@pytest.mark.parametrize("name", STITCHED)
def test_stitched_truths(name, jumps):
    """The stitched truths with an instrument, to 2e-5 of the local flux where valid.

    Each segment's resolution on its own `Samples`: ``sigma_v`` for
    constant R, ``sigma_lambda`` for MILES's constant 1 Å FWHM
    (`test_stitched.stitched_input`). As `test_stitched.test_truths`.
    Measured, in both modes: 1.5e-5 (PRISM), 2.0e-6 (MILES), 2.9e-6
    (DESI), as there.
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    z = truth["z"][0]
    start, stop = inside(truth["edges"], data["wave"], z, TAPER + 6)
    smoother = Smoother(stitched_input(data, jumps), Pixels(truth["edges"][start:stop + 1]),
                        bounds=dict(z=(z, z)), lsf=LSF(sigma_lambda=truth_lsf(truth)))
    out = np.asarray(smoother(jnp.asarray(data["flux"]), z=z))
    check_jumps(out, smoother.plan, jumps)
    assert np.array_equal(smoother.valid, smoother.plan.valid) and 0 < np.sum(~smoother.valid)
    error = np.abs(out / truth["truth"][0, start:stop] - 1)
    assert np.max(error[smoother.valid]) < 2e-5


@pytest.mark.parametrize("jumps", ["strict", "pad"])
def test_stitched_no_instrument(jumps):
    """`none__composite_r3k_like`: σ_v = 400 km/s on each segment of constant R, sampled where the truth is.

    The `Smoother` removes each segment's resolution from σ_v. As
    `test_stitched.test_no_instrument`. Measured where valid: ≤ 9.8e-6
    strict, 1.4e-5 padded, as there (1.1e-5 strict with linear
    interpolation from h/32).
    """
    truth = load_truth("none__composite_r3k_like")
    data = load_input(truth["input"])
    sigma_v = truth["sigma_v"][0]
    w = truth["wave_out"]
    n = TAPER + 6 + int(np.ceil(8 * sigma_v / (CKMS * np.log(w[1] / w[0]))))
    keep = np.flatnonzero((w > w[0] + n * (data["wave"][1] - data["wave"][0]))
                          & (w < w[-1] - n * (data["wave"][-1] - data["wave"][-2])))
    start, stop = keep[0], keep[-1] + 1
    smoother = Smoother(stitched_input(data, jumps), Samples(w[start:stop]),
                        bounds=dict(sigma_v=sigma_v))
    out = np.asarray(smoother(jnp.asarray(data["flux"]), sigma_v=sigma_v))
    check_jumps(out, smoother.plan, jumps)
    error = np.abs(out / truth["truth"][0, start:stop] - 1)
    assert np.max(error[smoother.valid]) < 2e-5


@pytest.mark.parametrize("R", [500, 3000])
@pytest.mark.parametrize("name", ["native_sun_cahk", "native_kgiant_cat"])
def test_constant_R_two_kernels(name, R):
    """An LSF in velocity and one in λ of the same constant R are different kernels, and each is exact.

    A Gaussian in ln λ of σ = c/(2.355 R), and one in λ of σ = λ/(2.355 R),
    differ in shape at order 1/R. On native C3K, sampled every FWHM/4 and
    read as the reference reads it (piecewise-linear, samples kept where
    they are stored, so the piecewise-linear reading takes their exact
    coefficients), each matches its own reference to ≤ 3.0e-9 of the
    local flux, while the two differ by, measured:

    =====================  =========  ==========
    largest difference     R = 500    R = 3000
    =====================  =========  ==========
    Ca H&K, the Sun        1.3e-4     4.0e-5
    Ca triplet, K giant    5.4e-5     1.3e-5
    =====================  =========  ==========

    So the `Smoother` never chooses between them: the keyword says which.
    """
    data = load_input(name)
    wave, flux = data["wave"], data["flux"]
    s_ln = 1 / (SIGMA_TO_FWHM * R)
    lo, hi = wave[0] * np.exp(14 * s_ln), wave[-1] * np.exp(-14 * s_ln)
    step = SIGMA_TO_FWHM * s_ln * lo / 4
    samples = np.arange(lo + 0.37 * step, hi, step)
    args = (Samples(wave, reading="linear", snap=False), Samples(samples))
    velocity = np.asarray(Smoother(*args, lsf=LSF(sigma_v=sigma_from_R(R)))(jnp.asarray(flux)))
    in_lambda = np.asarray(Smoother(*args, lsf=LSF(sigma_lambda=lambda lam: lam * s_ln))(
        jnp.asarray(flux)))
    truth_v = reference.convolve(np.log(wave), flux, np.log(samples), "gaussian", s_ln)
    truth_l = reference.convolve(wave, flux, samples, "gaussian", samples * s_ln)
    assert np.max(np.abs(velocity / truth_v - 1)) < 1e-7
    assert np.max(np.abs(in_lambda / truth_l - 1)) < 1e-7
    assert np.max(np.abs(velocity / in_lambda - 1)) > 1e-5


def wings_np(name, width, sigma_g=0.0):
    """A kernel with ``t⁻²`` wings, ⊗ a Gaussian of ``sigma_g``: profile and transfer in NumPy and SciPy.

    The sinc² or projected Airy pattern of first zero δ = ``width``, or the
    Lorentzian of half-width γ = ``width``, apart from `grasp.kernels`. A
    Gaussian, given only with the Lorentzian, makes the Voigt profile.
    """
    from scipy.special import struve, voigt_profile

    def profile(t):
        if name == "sinc2":
            return np.sinc(t / width)**2 / width
        if name == "lorentzian":
            return (voigt_profile(t, sigma_g, width) if sigma_g > 0
                    else width / (np.pi * (t**2 + width**2)))
        a = np.maximum(np.abs(t), 1e-100)
        return np.where(np.abs(t) > 0, width * struve(1, 2 * np.pi * a / width) / (np.pi**2 * a**2),
                        8 / (3 * np.pi * width))

    def transfer(nu):
        q = np.minimum(np.abs(nu) * width, 1.0)
        match name:
            case "sinc2":
                H = 1 - q
            case "projected_airy":
                H = 2 / np.pi * (np.arccos(q) - q * np.sqrt(1 - q**2))
            case "lorentzian":
                H = np.exp(-2 * np.pi * width * np.abs(nu))
        return H * np.exp(-2 * (np.pi * sigma_g * nu)**2)

    return profile, transfer


@pytest.mark.parametrize("name, width, sigma_g", [("sinc2", 200.0, 0.0),
                                                  ("projected_airy", 200.0, 0.0),
                                                  ("lorentzian", 100.0, 0.0),
                                                  ("lorentzian", 100.0, 30.0)])
def test_wings_lsf_in_velocity(name, width, sigma_g):
    """A kernel with ``t⁻²`` wings as an LSF in velocity: H whole, applied exactly.

    ``LSF(sigma_v=σ_G, transfer=K, reach=R)``, with K the sinc² or the
    projected Airy pattern of δ = 200 km/s, with no Gaussian, or the
    Lorentzian of γ = 100 km/s, bare and under σ_G = 30 km/s (a Voigt), and
    R = 10⁴ km/s, on five Gaussian lines (σ = 20 km/s) on a continuum
    straight in ln λ, sampled every 10 km/s and read as band-limited. The
    FFT route applies H whole to its window, the outputs ± R and the
    reading's margin: the straight line through the window's ends stands for
    the input beyond it (here the continuum), and the window's ends wrap
    onto each other at the FFT's period P (doc/kernels.md, The reach of
    kernels with t⁻² wings). The truth is the continuum less the lines
    smoothed by the kernel periodized at P, ``(1/P) Σ_j H(j/P)
    exp(2πijt/P)``, summed up to the working grid's Nyquist frequency, as
    the FFT does (the diffraction kernels' H is zero beyond 1/δ, and the
    Lorentzian's is 2.3e-14 there): measured within 1.9e-13 (sinc²),
    1.5e-13 (Airy), 9.6e-14 (Lorentzian) and 7.9e-14 (Voigt) of the
    continuum, the output interpolation's own error. Smoothed by the kernel
    itself, by direct sums, the lines differ by 2.4e-6, 2.2e-6, 5.5e-6 and
    5.5e-6: the wraparound, about the lines' area times the kernel at the
    wrapped distance, at least 2R.
    """
    h, reach = 10.0, 1e4
    wave = np.exp(np.log(4500.0) + h / CKMS * np.arange(11025))
    x = CKMS * np.log(wave)
    continuum = lambda lam: 1.2 - 1.5 * np.log(lam / 5500.0)
    centers = np.array([5350.0, 5420.0, 5500.0, 5560.0, 5650.0])
    depths = np.array([0.1, 0.6, 0.3, 0.45, 0.2])
    lines = sum(d * np.exp(-0.5 * (CKMS * np.log(wave / c) / 20.0)**2)
                for c, d in zip(centers, depths))
    transfer = dict(sinc2=kernels.sinc2_transfer, projected_airy=kernels.projected_airy_transfer,
                    lorentzian=kernels.lorentzian_transfer)[name]
    lsf = LSF(sigma_v=sigma_g, transfer=lambda nu: transfer(nu, width), reach=reach)
    out_wave = wave[(wave > 5300.0) & (wave < 5700.0)][::5]
    smoother = Smoother(Samples(wave), Samples(out_wave), lsf=lsf)
    out = np.asarray(smoother(jnp.asarray(continuum(wave) - lines)))

    # the lines' residual smoothed by the kernel periodized at the FFT's period, and by itself
    profile, transfer_np = wings_np(name, width, sigma_g)
    fft = smoother.plan.plan
    period = fft.n * fft.dx
    keep = lines > 1e-17
    t = CKMS * np.log(out_wave)[:, None] - x[None, keep]
    periodic = np.full(t.shape, 1.0)
    for j in np.array_split(np.arange(1, fft.n // 2), 32):
        periodic += 2 * np.cos(2 * np.pi * t[..., None] * j / period) @ transfer_np(j / period)
    wrapped = continuum(out_wave) - h * (periodic / period) @ lines[keep]
    whole = continuum(out_wave) - h * profile(t) @ lines[keep]
    assert np.max(np.abs(out - wrapped)) < 1e-12
    assert 1e-6 < np.max(np.abs(out - whole)) < 1e-5


# ---- plumbing, bounds and the call, on the line forest of tests/test_direct.py

EDGES = 1.1 * 4990.0 + 0.45 * np.arange(41)
REST_EDGES = 4990.0 + 0.45 * np.arange(41)
BOUNDS = dict(sigma_v=50.0, vsini=30.0, zeta=20.0, z=(0.1, 0.1005))
PARAMS = dict(sigma_v=20.0, vsini=12.0, epsilon=0.6, zeta=8.0, z=0.1002)
# an LSF in velocity: G of 10 km/s ⊗ a top-hat 8 km/s wide; and the input's resolution
LSF_V = LSF(sigma_v=10.0, transfer=lambda nu: kernels.tophat_transfer(nu, 8.0), reach=4.0)
SIGMA_IN = 3.0
# the reach a Smoother gives BOUNDS and LSF_V
REACH = 8 * np.hypot(50.0, 10.0) + 30.0 + 8 * 20.0 / np.sqrt(2) + 4.0


def by_hand(nu, p, sigma_in=SIGMA_IN, lsf=LSF_V):
    """The kernels' product at ``nu``, composed by hand as the plans take it."""
    g = np.sqrt(p["sigma_v"]**2 + (lsf.sigma_v if lsf else 0.0)**2 - (sigma_in or 0.0)**2)
    H = (kernels.gaussian_transfer(nu, g) * kernels.rotation_transfer(nu, p["vsini"], p["epsilon"])
         * kernels.macroturbulence_transfer(nu, p["zeta"]))
    return H * lsf.transfer(nu) if lsf else H


@pytest.mark.parametrize("interpolation, upsample", [("linear", 32), ("cubic", 4),
                                                     ("bandlimited", None)])
@pytest.mark.parametrize("output", ["pixels", "samples"])
def test_matches_pixel_plan(output, interpolation, upsample):
    """With no instrument in λ, the Smoother is a PixelPlan with the kernels composed by hand.

    Every kernel at once: σ_v, rotation, macroturbulence and an LSF in
    velocity with a kernel K, the input's resolution removed from the
    Gaussian, at a redshift; the output interpolation passed through.
    Measured: equal to within 2.0e-15, the rounding of the jitted call (the
    plan jitted by hand differs from itself as much; unjitted, they are
    equal).
    """
    target = Pixels(EDGES) if output == "pixels" else Samples(EDGES)
    grid = dict(interpolation=interpolation, upsample=upsample)
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), target, bounds=BOUNDS, lsf=LSF_V, **grid)
    plan = PixelPlan(Samples(WAVE), target, "velocity", REACH, z_range=BOUNDS["z"], **grid)
    out = np.asarray(smoother(jnp.asarray(FLUX), **PARAMS))
    expected = np.asarray(plan(jnp.asarray(FLUX), by_hand(plan.nu, PARAMS), PARAMS["z"]))
    assert np.max(np.abs(out - expected)) < 1e-14


# pixel averages of the forest of tests/test_direct.py, over pixels centered on
# WAVE in ln λ, so that they lie on its lattice
PIXEL_EDGES = np.exp(np.log(4900.0) + H_KMS / CKMS * (np.arange(WAVE.size + 1) - 0.5))
PIXEL_FLUX = pixel_average(
    lambda lam: line_forest(lam, CENTERS, AMPLITUDES, SIGMA_LINE, SIGMA_LINE), PIXEL_EDGES)


@pytest.mark.parametrize("reading", [None, "bandlimited"])
def test_pixels_input_matches_pixel_plan(reading):
    """A `Pixels` input, flat in each pixel or band-limited, is a PixelPlan with kernels composed by hand.

    Pixel averages of the forest over pixels of 2 km/s on a ln λ lattice,
    read by either pixel reading, with every kernel of
    `test_matches_pixel_plan` and the input's resolution removed. Measured:
    equal to within 8.9e-16.
    """
    smoother = Smoother(Pixels(PIXEL_EDGES, reading=reading, sigma_v=SIGMA_IN), Pixels(EDGES),
                        bounds=BOUNDS, lsf=LSF_V)
    plan = PixelPlan(Pixels(PIXEL_EDGES, reading=reading), Pixels(EDGES), "velocity", REACH,
                     z_range=BOUNDS["z"])
    out = np.asarray(smoother(jnp.asarray(PIXEL_FLUX), **PARAMS))
    expected = np.asarray(plan(jnp.asarray(PIXEL_FLUX), by_hand(plan.nu, PARAMS), PARAMS["z"]))
    assert np.max(np.abs(out - expected)) < 1e-14


def test_matches_banded_plan():
    """With an instrument in λ, the Smoother is a BandedPlan given the input's resolution as a table.

    σ_v, rotation and macroturbulence in the first pass, at full width; the
    input's resolution, a dispersion in velocity, removed from the
    instrument's Gaussian instead. Measured: equal to within 3.3e-16.
    """
    lsf = LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.1))
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(EDGES), bounds=BOUNDS, lsf=lsf)
    reach = 8 * 50.0 + 30.0 + 8 * 20.0 / np.sqrt(2)
    table = np.array([WAVE[0] / 2, 2 * WAVE[-1]])
    plan = BandedPlan(Samples(WAVE, sigma_lambda=(table, table * SIGMA_IN / CKMS)), Pixels(EDGES),
                      "velocity", reach, lsf, z_range=BOUNDS["z"])
    out = np.asarray(smoother(jnp.asarray(FLUX), **PARAMS))
    expected = np.asarray(plan(jnp.asarray(FLUX), by_hand(plan.nu, PARAMS, None, None),
                               PARAMS["z"]))
    assert np.max(np.abs(out - expected)) < 1e-14


def small_smoother(instrument="velocity"):
    """A Smoother over 40 pixels of the forest with every kernel, a redshift and the input's resolution."""
    lsf = LSF_V if instrument == "velocity" else LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.1))
    return Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(EDGES), bounds=BOUNDS, lsf=lsf)


@pytest.mark.parametrize("case", ["velocity", "lambda", "stitched"])
def test_summary(case):
    """`Smoother.summary` names the input's reading, the instrument and the method the plan chose."""
    match case:
        case "velocity":
            smoother = Smoother(Samples(WAVE, reading="cubic", sigma_v=SIGMA_IN), Pixels(EDGES),
                                bounds=BOUNDS, lsf=LSF_V)
            expected = ("interpolating cubic spline", "LSF before the pixels",
                        "constant in velocity", "pixels.PixelPlan")
        case "lambda":
            smoother = small_smoother("lambda")
            expected = ("band-limited (sinc interpolant)", "LSF before the pixels",
                        "σ(λ) in Å", "direct.BandedPlan")
        case "stitched":
            source, _ = stitched_forest("wavelength")
            smoother = Smoother(source, Pixels(np.arange(4980.0, 5020.0, 0.45)),
                                lsf=LSF(sigma_lambda=steep_lsf))
            expected = ("stitched from 2 segments", "band-limited (sinc interpolant)",
                        "LSF before the pixels", "σ(λ) in Å", "stitched.StitchedPlan")
    text = smoother.summary()
    assert isinstance(text, str)
    for phrase in expected:
        assert phrase in text, (phrase, text)


@pytest.mark.parametrize("name, value", [("sigma_v", 50.01), ("sigma_v", -0.01),
                                         ("vsini", 30.01), ("vsini", -0.01),
                                         ("zeta", 20.01), ("zeta", -0.01),
                                         ("epsilon", 1.01), ("epsilon", -0.01),
                                         ("z", 0.10051), ("z", 0.09999)])
def test_nan_outside_bounds(name, value):
    """A parameter outside its bounds makes every output NaN; at the bounds, every output is finite."""
    smoother = small_smoother()
    flux = jnp.asarray(FLUX)
    assert np.all(np.isnan(np.asarray(smoother(flux, **(PARAMS | {name: value})))))
    edge = dict(sigma_v=50.0, vsini=30.0, zeta=20.0, epsilon=1.0, z=0.1005)[name]
    if value < PARAMS[name]:
        edge = dict(sigma_v=0.0, vsini=0.0, zeta=0.0, epsilon=0.0, z=0.1)[name]
    assert np.all(np.isfinite(np.asarray(smoother(flux, **(PARAMS | {name: edge})))))


def test_nan_below_input_resolution():
    """A velocity Gaussian narrower than the input's resolution makes every output NaN; at it, none."""
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(REST_EDGES),
                        bounds=dict(sigma_v=50.0))
    flux = jnp.asarray(FLUX)
    assert np.all(np.isnan(np.asarray(smoother(flux, sigma_v=2.99))))
    assert np.all(np.isfinite(np.asarray(smoother(flux, sigma_v=3.0))))


def test_call_names():
    """The call takes exactly the parameters given bounds, with ε for v sin i."""
    smoother = small_smoother()
    flux = jnp.asarray(FLUX)
    with pytest.raises(TypeError, match=r"missing \['epsilon'\]"):
        smoother(flux, **{k: v for k, v in PARAMS.items() if k != "epsilon"})
    narrow = Smoother(Samples(WAVE), Pixels(REST_EDGES), bounds=dict(sigma_v=50.0))
    with pytest.raises(TypeError, match=r"no bounds for \['z'\]"):
        narrow(flux, sigma_v=20.0, z=0.0)


@pytest.mark.parametrize("instrument", ["velocity", "lambda"])
def test_gradients(instrument):
    """Autodiff through the Smoother matches finite differences for every traced parameter."""
    smoother = small_smoother(instrument)
    flux = jnp.asarray(FLUX)
    for name in ("sigma_v", "vsini", "epsilon", "zeta"):
        check_grads(lambda v: smoother(flux, **(PARAMS | {name: v})), (PARAMS[name],), order=1)
    check_grads(lambda z: smoother(flux, **(PARAMS | {"z": z})), (PARAMS["z"],), order=1,
                eps=1e-7)


# ---- the Gauss-Hermite series on σ_v

BOUNDS_GH = BOUNDS | dict(h3=0.3, h4=0.3)
PARAMS_GH = PARAMS | dict(h3=0.12, h4=-0.08)
# the reach a Smoother adds for the series: its largest mean within the bounds
GH_SHIFT = abs(float(kernels.gauss_hermite_mean(50.0, 0.3, -0.3)))


def by_hand_gh(nu, p, sigma_in=SIGMA_IN, lsf=LSF_V):
    """`by_hand`, with the series' factor about σ_v alone."""
    series = (kernels.gauss_hermite_transfer(nu, p["sigma_v"], p["h3"], p["h4"])
              / kernels.gaussian_transfer(nu, p["sigma_v"]))
    return by_hand(nu, p, sigma_in, lsf) * jnp.where(jnp.isfinite(series), series, 0.0)


def test_gauss_hermite_matches_pixel_plan():
    """With h₃ and h₄, the Smoother is a PixelPlan with the series composed by hand and its mean passed.

    Every kernel at once, as `test_matches_pixel_plan`, with the series'
    factor about σ_v (its Gaussian merged with the LSF's G, less the input's
    resolution) and the restored line shifted by its mean. The reach grows
    by the series' largest mean within the bounds. Measured: equal to
    within 1.1e-15, the jitted call's rounding (`test_matches_pixel_plan`).
    """
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(EDGES), bounds=BOUNDS_GH,
                        lsf=LSF_V)
    plan = PixelPlan(Samples(WAVE), Pixels(EDGES), "velocity", REACH + GH_SHIFT,
                     z_range=BOUNDS["z"])
    mean = kernels.gauss_hermite_mean(PARAMS_GH["sigma_v"], PARAMS_GH["h3"], PARAMS_GH["h4"])
    out = np.asarray(smoother(jnp.asarray(FLUX), **PARAMS_GH))
    expected = np.asarray(plan(jnp.asarray(FLUX), by_hand_gh(plan.nu, PARAMS_GH), PARAMS_GH["z"],
                               mean))
    assert np.max(np.abs(out - expected)) < 1e-14


def test_gauss_hermite_matches_banded_plan():
    """With h₃ and h₄ and an instrument in λ, the Smoother is a BandedPlan whose first pass has the series.

    As `test_matches_banded_plan`, with the series' factor in the first pass
    and its mean passed. Measured: equal to within 4.4e-16.
    """
    lsf = LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.1))
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(EDGES), bounds=BOUNDS_GH, lsf=lsf)
    reach = 8 * 50.0 + GH_SHIFT + 30.0 + 8 * 20.0 / np.sqrt(2)
    table = np.array([WAVE[0] / 2, 2 * WAVE[-1]])
    plan = BandedPlan(Samples(WAVE, sigma_lambda=(table, table * SIGMA_IN / CKMS)), Pixels(EDGES),
                      "velocity", reach, lsf, z_range=BOUNDS["z"])
    mean = kernels.gauss_hermite_mean(PARAMS_GH["sigma_v"], PARAMS_GH["h3"], PARAMS_GH["h4"])
    out = np.asarray(smoother(jnp.asarray(FLUX), **PARAMS_GH))
    expected = np.asarray(plan(jnp.asarray(FLUX), by_hand_gh(plan.nu, PARAMS_GH, None, None),
                               PARAMS_GH["z"], mean))
    assert np.max(np.abs(out - expected)) < 1e-14


@pytest.mark.parametrize("stitched", [False, True])
def test_gauss_hermite_straight_line(stitched):
    """A straight line in c ln λ comes out shifted by the series' mean, alone or stitched from two segments.

    σ_v = 40 km/s, h₃ = 0.2, h₄ = −0.1: μ = 14.8 km/s. Every plan restores
    the line it removed shifted by μ, so the samples are ``a + b (x − μ)``.
    Stitched, the input is split at 5050 Å. Measured: 2.4e-14, alone and
    stitched (where valid).
    """
    x = CKMS * np.log(WAVE)
    samples = np.linspace(4960.0, 5140.0, 50)
    source = (Stitched([Samples(WAVE[WAVE < 5050.0]), Samples(WAVE[WAVE >= 5050.0])])
              if stitched else Samples(WAVE))
    smoother = Smoother(source, Samples(samples), bounds=dict(sigma_v=50.0, h3=0.3, h4=0.3))
    flux = 2.0 + 1e-4 * (x - x[4500])
    out = np.asarray(smoother(jnp.asarray(flux), sigma_v=40.0, h3=0.2, h4=-0.1))
    mean = float(kernels.gauss_hermite_mean(40.0, 0.2, -0.1))
    expected = 2.0 + 1e-4 * (CKMS * np.log(samples) - mean - x[4500])
    assert np.max(np.abs(out - expected)[smoother.valid]) < 1e-13


@pytest.mark.parametrize("name, value", [("h3", 0.301), ("h3", -0.301), ("h4", 0.301),
                                         ("h4", -0.301)])
def test_gauss_hermite_nan_outside_bounds(name, value):
    """|h₃| or |h₄| beyond its bound makes every output NaN; at ±bound every output is finite."""
    smoother = Smoother(Samples(WAVE), Pixels(REST_EDGES),
                        bounds=dict(sigma_v=50.0, h3=0.3, h4=0.3))
    flux = jnp.asarray(FLUX)
    params = dict(sigma_v=20.0, h3=0.1, h4=0.1)
    assert np.all(np.isnan(np.asarray(smoother(flux, **(params | {name: value})))))
    edge = np.sign(value) * 0.3
    assert np.all(np.isfinite(np.asarray(smoother(flux, **(params | {name: edge})))))


def test_gauss_hermite_zero_is_gaussian():
    """With h₃ = h₄ = 0 the Smoother gives what it gives with σ_v alone.

    The series' bounds widen the reach, so the window differs. Measured:
    1.1e-12, near the window's end.
    """
    flux = jnp.asarray(FLUX)
    plain = Smoother(Samples(WAVE), Pixels(REST_EDGES), bounds=dict(sigma_v=50.0))
    gh = Smoother(Samples(WAVE), Pixels(REST_EDGES), bounds=dict(sigma_v=50.0, h3=0.3, h4=0.3))
    difference = np.asarray(gh(flux, sigma_v=20.0, h3=0.0, h4=0.0)) - np.asarray(
        plain(flux, sigma_v=20.0))
    assert np.max(np.abs(difference)) < 5e-12


@pytest.mark.parametrize("instrument", ["velocity", "lambda"])
def test_gauss_hermite_gradients(instrument):
    """Autodiff matches finite differences for h₃, h₄ and σ_v with the series on."""
    lsf = LSF_V if instrument == "velocity" else LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.1))
    smoother = Smoother(Samples(WAVE, sigma_v=SIGMA_IN), Pixels(EDGES), bounds=BOUNDS_GH, lsf=lsf)
    flux = jnp.asarray(FLUX)
    for name in ("h3", "h4", "sigma_v"):
        check_grads(lambda v: smoother(flux, **(PARAMS_GH | {name: v})), (PARAMS_GH[name],),
                    order=1)


def test_gauss_hermite_strictness():
    """h₃ and h₄ need a σ_v bound, and bounds in (0, H_BOUND_MAX]."""
    source, target = Samples(WAVE), Pixels(REST_EDGES)
    with pytest.raises(ValueError, match="bound sigma_v too"):
        Smoother(source, target, bounds=dict(h3=0.1))
    with pytest.raises(ValueError, match=r"\|h4\|"):
        Smoother(source, target, bounds=dict(sigma_v=50.0, h4=0.6))
    with pytest.raises(ValueError, match=r"\|h3\|"):
        Smoother(source, target, bounds=dict(sigma_v=50.0, h3=0.0))


def test_jit_and_vmap():
    """The call batches over parameters and fluxes, inside an outer jit too, as single calls give."""
    smoother = small_smoother()
    flux = jnp.asarray(FLUX)
    batch = jax.jit(jax.vmap(lambda s: smoother(flux, **(PARAMS | {"sigma_v": s}))))(
        jnp.array([5.0, 20.0]))
    assert batch.shape == (2, 40)
    assert np.allclose(batch[1], smoother(flux, **PARAMS))
    fluxes = jnp.stack([flux, 2 * flux])
    batch = jax.vmap(lambda f: smoother(f, **PARAMS))(fluxes)
    assert np.allclose(batch[1], 2 * smoother(flux, **PARAMS))


def test_strictness():
    """The Smoother refuses malformed inputs and outputs, unknown or bad bounds, and options that do not apply."""
    sigma = lambda lam: steep_lsf(lam)
    lsf, prf = LSF(sigma_lambda=sigma), PRF(sigma_lambda=sigma)
    source, edges = Samples(WAVE), Pixels(REST_EDGES)
    # the input and the output: description objects, and an output takes no reading
    with pytest.raises(TypeError, match="the input must be"):
        Smoother(WAVE, edges)
    with pytest.raises(TypeError, match="the output must be"):
        Smoother(source, REST_EDGES)
    with pytest.raises(ValueError, match="takes no reading"):
        Smoother(source, Pixels(REST_EDGES, reading="constant"))
    # bounds: known names, positive widths, and a redshift range
    with pytest.raises(ValueError, match="unknown bounds"):
        Smoother(source, edges, bounds=dict(R=3000.0))
    with pytest.raises(ValueError, match="positive"):
        Smoother(source, edges, bounds=dict(sigma_v=0.0))
    with pytest.raises(ValueError, match="pair"):
        Smoother(source, edges, bounds=dict(z=(0.2, 0.1)))
    # the instrument: at most one, an LSF or a PRF, each well formed
    with pytest.raises(ValueError, match="at most one"):
        Smoother(source, edges, lsf=lsf, prf=prf)
    with pytest.raises(TypeError, match="lsf must be an LSF"):
        Smoother(source, edges, lsf=10.0)
    with pytest.raises(ValueError, match="zero or positive"):
        LSF(sigma_v=-1.0)
    with pytest.raises(ValueError, match="its reach"):
        LSF(sigma_v=1.0, transfer=lambda nu: np.ones(nu.shape))
    with pytest.raises(TypeError, match="prf must be a PRF"):
        Smoother(source, edges, prf=LSF(sigma_v=1.0))
    # the input's resolution: in λ only with an instrument in λ, and a Gaussian to leave
    with pytest.raises(ValueError, match="instrument in λ only"):
        Smoother(Samples(WAVE, sigma_lambda=(np.array([4000.0, 6000.0]), np.array([0.1, 0.1]))),
                 edges, bounds=dict(sigma_v=50.0))
    with pytest.raises(ValueError, match="removed from a Gaussian"):
        Smoother(Samples(WAVE, sigma_v=3.0), edges)
    with pytest.raises(ValueError, match="removed from a Gaussian"):
        Smoother(Samples(WAVE, sigma_v=3.0), edges,
                 lsf=LSF(sigma_v=0.0, transfer=lambda nu: np.ones(nu.shape), reach=1.0))
    # options that do not apply: a convention for an LSF of constant width
    with pytest.raises(ValueError, match="centered"):
        LSF(sigma_v=10.0, centered="input")
    # the output interpolation: not for banded sums on the working grid
    with pytest.raises(ValueError, match="interpolation= and upsample= do not apply"):
        Smoother(source, edges, lsf=lsf, interpolation="linear")
    with pytest.raises(ValueError, match="interpolation= and upsample= do not apply"):
        Smoother(source, edges, prf=prf, upsample=8)
    # the knots: for an LSF in λ only, and passed on to its plan
    with pytest.raises(ValueError, match="knots_per_sigma"):
        Smoother(source, edges, lsf=LSF(sigma_v=10.0), knots_per_sigma=4)
    with pytest.raises(ValueError, match="knots_per_sigma"):
        Smoother(source, edges, prf=prf, knots_per_sigma=4)
    dense = Samples(4995.0 + 0.01 * np.arange(1001))
    assert Smoother(source, dense, lsf=lsf).plan.knots is not None
    assert Smoother(source, dense, lsf=lsf, knots_per_sigma=None).plan.knots is None
