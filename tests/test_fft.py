"""Tests for grasp.fft.FFTPlan: accuracy, edges, ringing, gradients, and native C3K."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import erf
from jax.test_util import check_grads

from grasp import kernels, reference
from grasp import fft
from grasp.fft import FFTPlan, output_range
from grasp.grids import lattice
from grasp.readings import TAPER
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples
from analytic import (gaussian_line, gaussian_line_gaussian, gaussian_line_gauss_hermite,
                      gaussian_line_slit, interpolation_bound)
from testdata import load_input

# a Gaussian absorption line (σ = 30 km/s) on a uniform 2 km/s grid, read as band-limited
X = CKMS * np.log(5000.0) + 2.0 * np.arange(6000)
WAVE = np.exp(X / CKMS)
X0 = X[3000] + 0.3
LINE = gaussian_line(X, X0, 30.0, 0.6)


def line_plan(z_range=(0.0, 0.0), sigma_max=50.0, n_out=61):
    """Plan with outputs around the line, in the observed frame of z_range[0]."""
    wave_out = np.exp((X0 + np.linspace(-300, 300, n_out)) / CKMS) * (1 + z_range[0])
    return (FFTPlan(Samples(WAVE), wave_out, "velocity", reach=8 * sigma_max, z_range=z_range),
            wave_out)


@pytest.mark.parametrize("z", [0.0, 0.1])
def test_bandlimited_analytic(z):
    """A Gaussian line smoothed by a Gaussian, with and without redshift, is exact."""
    plan, wave_out = line_plan((z, z))
    assert plan.bandlimited
    out = plan(jnp.asarray(LINE), kernels.gaussian_transfer(plan.nu, 50.0), z)
    truth = gaussian_line_gaussian(CKMS * np.log(wave_out / (1 + z)), X0, 30.0, 0.6, 50.0)
    assert np.max(np.abs(out - truth)) < 1e-10


def test_edges_power_law():
    """A steep power law smoothed right up to the input's ends: exp(x) ⊗ G = exp(x + s²/2).

    In x = c ln λ, λ^-3 is exp(-3x/c); the window's ends are where the
    periodic FFT would show any edge or wraparound error.
    """
    f = np.exp(-3 * (X - X[0]) / CKMS)
    sigma, reach = 50.0, 400.0
    margin = reach + 2.0 * (TAPER + 10)            # 10 samples inside the taper
    x_out = np.linspace(X[0] + margin, X[-1] - margin, 50)
    plan = FFTPlan(Samples(WAVE), np.exp(x_out / CKMS), "velocity", reach=reach)
    out = plan(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, sigma))
    truth = np.exp(-3 * (x_out - X[0]) / CKMS + (3 * sigma / CKMS)**2 / 2)
    assert np.max(np.abs(out / truth - 1)) < 1e-10


def test_default_interpolation():
    """The default output evaluation is exact for band-limited readings, the cubic from h/4 otherwise."""
    banded, wave_out = line_plan()
    linear = FFTPlan(Samples(WAVE, reading="linear"), wave_out, "velocity", reach=400.0)
    assert banded.interpolation == "bandlimited" and banded.upsample is None
    assert banded.oversample_out == 2
    assert linear.interpolation == "cubic" and linear.upsample == fft.UPSAMPLE == 4
    for reading in ("bandlimited", "bandlimited-average", "cubic", "linear", "constant"):
        assert fft.default_interpolation(reading) == ("bandlimited" if "bandlimited" in reading
                                                      else "cubic")


def test_plan_keeps_its_upsampling(monkeypatch):
    """Both readings end on the same output step, h / upsample, and a plan keeps the step it was built with."""
    _, wave_out = line_plan()
    banded = FFTPlan(Samples(WAVE), wave_out, "velocity", reach=400.0, interpolation="cubic")
    linear = FFTPlan(Samples(WAVE, reading="linear"), wave_out, "velocity", reach=400.0)
    assert banded.bandlimited and not linear.bandlimited
    assert banded.upsample == linear.upsample == fft.UPSAMPLE
    assert banded.dx / banded.oversample_out == pytest.approx(linear.dx / linear.oversample_out)
    H = kernels.gaussian_transfer(banded.nu, 50.0)
    before = np.asarray(banded(jnp.asarray(LINE), H))
    monkeypatch.setattr(fft, "UPSAMPLE", 4)
    assert np.array_equal(np.asarray(banded(jnp.asarray(LINE), H)), before)


# --- output interpolation (PLAN.md D6) ----------------------------------------

# 30 Gaussian lines of σ = 3 km/s (1.5 h), depth 0.5, 60 km/s apart, smoothed by
# σ_k = 3 km/s: σ_t = 2.1 h, and depth 0.5 σ/σ_t once smoothed
SEP_LINES = X[2000] + 0.37 + 60.0 * np.arange(30)
SEPARATED = 1 - sum(1 - gaussian_line(X, c, 3.0, 0.5) for c in SEP_LINES)


def exact_window(plan, flux, transfer):
    """The plan's smoothed window as a function: its trigonometric polynomial plus the line, exactly.

    Returns a function of coordinates (observed frame, z = 0), so that only
    the output interpolation separates a plan's outputs from it.
    """
    G, line = plan._smoothed(flux, transfer, 0.0)
    G = np.asarray(G)
    k = np.arange(G.size)
    c = np.where((k == 0) | ((plan.n % 2 == 0) & (k == G.size - 1)), 1.0, 2.0)

    def window(x):
        t = (np.asarray(x) - plan.x0) / plan.dx
        trig = (np.exp(2j * np.pi * np.outer(t, k) / plan.n) @ (c * G)).real / plan.n
        return trig + np.asarray(line(t))
    return window


@pytest.mark.parametrize("interpolation, upsample", [("linear", 32), ("linear", 8),
                                                     ("cubic", 8), ("cubic", 4), ("cubic", 2),
                                                     ("cubic", 1), ("bandlimited", None)])
def test_output_interpolation(interpolation, upsample):
    """The output interpolation alone, against the smoothed window evaluated exactly, within its bound.

    At 400 random outputs among the separated lines. The bounds, for a
    Gaussian of depth d and width σ_t on a grid of step δ = h/upsample:
    ``δ² d / (8 σ_t²)`` linear, the leading term of its error, which the
    worst outputs nearly reach; ``(5/384) δ⁴ · 3 d / σ_t⁴`` cubic, the
    cubic spline's bound, with the fourth derivative 3 d / σ_t⁴ at a
    line's center. The band-limited interpolation, by the Kaiser-Bessel
    window from a grid of h/2, is exact but for the window's own error,
    bounded by 1e-10 (`analytic.interpolation_bound`). Measured, as a
    fraction of the bound: linear 0.96 (h/32, 9.2e-6) and 0.98 (h/8); cubic
    0.19-0.23, from 3.2e-8 (h/8), 5.1e-7 (h/4) and 8.8e-6 (h/2) to 1.6e-4
    (h/1); band-limited 0.23 (2.3e-11).
    """
    rng = np.random.default_rng(7)
    x_out = np.sort(rng.uniform(SEP_LINES[0] - 30.0, SEP_LINES[-1] + 30.0, 400))
    plan = FFTPlan(Samples(WAVE), np.exp(x_out / CKMS), "velocity", reach=24.0,
                   interpolation=interpolation, upsample=upsample)
    # the band-limited interpolation reads a grid twice as fine as the working grid
    fine = 2 if interpolation == "bandlimited" else upsample
    assert plan.fine_step == pytest.approx(2.0 / fine)
    f, H = jnp.asarray(SEPARATED), kernels.gaussian_transfer(plan.nu, 3.0)
    err = np.max(np.abs(np.asarray(plan(f, H)) - exact_window(plan, f, H)(x_out)))
    sigma_t = np.hypot(3.0, 3.0)
    depth = 0.5 * 3.0 / sigma_t
    step = plan.fine_step
    match interpolation:
        case "linear":
            bound = step**2 * depth / (8 * sigma_t**2)
        case "cubic":
            bound = 5 / 384 * step**4 * 3 * depth / sigma_t**4
        case "bandlimited":
            bound = interpolation_bound(step, sigma_t, interpolation)
    assert err < (1.1 if interpolation == "linear" else 1.0) * bound


def test_cubic_on_the_grid():
    """At the upsampled grid's nodes the cubic B-spline returns the grid's values: the prefilter inverts it.

    Outputs on nodes of the h/4 grid, where linear interpolation returns
    the grid's values. Measured: 2.3e-12, the outputs' coordinates (c ln λ,
    about 2.6e6 km/s) being rounded to 1e-9 of a step. Without the
    prefilter, 8.2e-4.
    """
    # outputs a whole number of steps from the window's start (the reach and
    # margin, 24 + 20 h, are 128 steps of h/4)
    x_out = SEP_LINES[0] + 0.5 * np.arange(400)
    f = jnp.asarray(SEPARATED)
    out = {}
    for interpolation in ("linear", "cubic"):
        plan = FFTPlan(Samples(WAVE), np.exp(x_out / CKMS), "velocity", reach=24.0,
                       interpolation=interpolation, upsample=4)
        t = (x_out - plan.x0) / plan.fine_step
        assert np.max(np.abs(t - np.round(t))) < 1e-6
        out[interpolation] = np.asarray(plan(f, kernels.gaussian_transfer(plan.nu, 3.0)))
    assert np.max(np.abs(out["cubic"] - out["linear"])) < 1e-10


def test_no_wraparound():
    """A strong line near one end of the input leaves the other end untouched."""
    spike = gaussian_line(X, X[150], 3.0, -50.0)       # bright emission line
    x_out = X[-1] - 500 - np.arange(10) * 10.0
    plan = FFTPlan(Samples(WAVE), np.exp(x_out / CKMS), "velocity", reach=400.0)
    H = kernels.gaussian_transfer(plan.nu, 50.0)
    assert np.max(np.abs(plan(jnp.asarray(spike), H) - 1.0)) < 1e-12


@pytest.mark.parametrize("kernel", ["gaussian", "rotation"])
def test_piecewise_linear_matches_reference(kernel):
    """An input off any lattice, read as piecewise-linear, matches the reference.

    The input spacings vary randomly by up to 1%, so the samples wander off
    any uniform lattice, and the plan takes their interpolant's exact
    Fourier coefficients (`grasp.spreading`). Measured: 2.6e-10 (Gaussian,
    the output interpolation) and 1.3e-7 (rotation, whose slowly falling
    transform the working grid's Nyquist frequency cuts; doc/methods.md,
    Gibbs ringing). A grid 4x finer than the input, which cannot contain
    the samples, cut corners by 2.1e-5. (Native C3K's spacings vary too, but
    it stays near a lattice: see test_native_c3k_linear.)
    """
    rng = np.random.default_rng(1)
    x = CKMS * np.log(5000.0) + np.cumsum(1.0 + 0.01 * rng.uniform(-1, 1, 6000))
    f = gaussian_line(x, x[3000], 2.0, 0.8) * gaussian_line(x, x[3100], 1.5, 0.5)
    x_out = x[2800:3300:7]
    plan = FFTPlan(Samples(np.exp(x / CKMS), reading="linear"), np.exp(x_out / CKMS),
                   "velocity", reach=100.0)
    assert not plan.bandlimited and lattice(x) is None
    if kernel == "gaussian":
        H, kw = kernels.gaussian_transfer(plan.nu, 11.0), dict(width=11 / CKMS)
    else:
        H, kw = kernels.rotation_transfer(plan.nu, 20.0, 0.6), dict(width=20 / CKMS, epsilon=0.6)
    out = plan(jnp.asarray(f), H)
    ref = reference.convolve(x / CKMS, f, x_out / CKMS, kernel, **kw)
    assert np.max(np.abs(out / ref - 1)) < 1e-6


def scattered_lines(n_in, seed):
    """Samples 0.9 Å apart on average, each spacing scattered by ±30%, with lines one sample wide.

    Returns the samples' wavelengths, their flux (a unit continuum less
    n_in/8 Gaussian lines of σ = 0.9 Å and depths 0.1-0.5), and the mean
    spacing.
    """
    rng = np.random.default_rng(seed)
    h = 0.9
    x = 4000.0 + np.concatenate([[0.0], np.cumsum(h * (1 + 0.3 * rng.uniform(-1, 1, n_in - 1)))])
    centers = rng.uniform(x[0], x[-1], n_in // 8)
    depths = rng.uniform(0.1, 0.5, centers.size)
    f = np.ones(n_in)
    near = np.searchsorted(x, centers)
    for offset in range(-7, 8):
        j = np.clip(near + offset, 0, n_in - 1)
        np.add.at(f, j, -depths * np.exp(-0.5 * ((x[j] - centers) / h)**2))
    return x, f, h


@pytest.mark.parametrize("n_in", [2_000, 200_000])
def test_off_lattice_exact(n_in):
    """Off any lattice, the piecewise-linear reading is exact, however long the input.

    No uniform grid contains samples whose spacings scatter by ±30%, so the
    plan takes their interpolant's exact Fourier coefficients by spreading
    (`grasp.spreading`). With lines one sample wide under a Gaussian of one
    sample, the smoothed spectrum on the working grid's nodes, where no
    output interpolation enters, matches the reference to 2.3e-13 (2,000
    samples) and 5.1e-12 (200,000), in λ. A grid 4x finer than the input,
    which cut corners, erred by 9.6e-3 and 7.4e-3.
    """
    x, f, h = scattered_lines(n_in, 7)
    assert lattice(x) is None
    y = np.sort(np.random.default_rng(8).uniform(x[0] + 20 * h, x[-1] - 20 * h, 1000))
    plan = FFTPlan(Samples(x, reading="linear"), y, "wavelength", 8 * h)
    values = np.asarray(plan.working(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, h)))
    nodes = plan.x0 + plan.dx * np.arange(values.size)
    inside = np.flatnonzero((nodes > y[0]) & (nodes < y[-1]))
    keep = inside[::max(1, inside.size // 2000)]
    ref = reference.convolve(x, f, nodes[keep], "gaussian", h)
    assert np.max(np.abs(values[keep] / ref - 1)) < 1e-10


def miles_lines():
    """MILES's sampling, 0.9 Å uniform in λ, which lies on no lattice in velocity, with lines.

    Returns the wavelengths and the flux: a unit continuum less 300 Gaussian
    lines of σ = 60 km/s, about one sample, and depths 0.1-0.5.
    """
    wave = np.arange(4000.0, 6000.0, 0.9)
    x = CKMS * np.log(wave)
    rng = np.random.default_rng(3)
    centers, depths = rng.uniform(x[0], x[-1], 300), rng.uniform(0.1, 0.5, 300)
    return wave, 1 - np.sum(depths[:, None] * np.exp(-0.5 * ((x - centers[:, None]) / 60.0)**2),
                            axis=0)


@pytest.mark.parametrize("z", [0.0, 0.01])
def test_off_lattice_redshift(z):
    """Off any lattice, a redshift is a phase ramp on the coefficients of a box fixed in the rest frame.

    MILES's sampling read in velocity, smoothed by σ = 100 km/s, at z = 0
    and 0.01 in one plan for 0 ≤ z ≤ 0.01. From an output grid of h/32, so
    that the output interpolation is small, the outputs match the reference
    to 1.2e-10 at both redshifts.
    """
    wave, f = miles_lines()
    x = CKMS * np.log(wave)
    x_rest = np.sort(np.random.default_rng(9).uniform(x[0] + 5000, x[-1] - 5000, 500))
    plan = FFTPlan(Samples(wave, reading="linear"), np.exp(x_rest / CKMS) * (1 + z),
                   "velocity", 800.0, z_range=(0.0, 0.01), upsample=32)
    out = plan(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, 100.0), z)
    ref = reference.convolve(x / CKMS, f, x_rest / CKMS, "gaussian", 100.0 / CKMS)
    assert np.max(np.abs(out / ref - 1)) < 1e-9


def test_off_lattice_independent_of_reach():
    """Off any lattice, the outputs do not depend on the plan's reach or its other outputs.

    The plan's box holds whatever input its outputs need, and their
    coefficients are exact. So on MILES's sampling at σ = 100 km/s, a plan
    of twice the reach, given 200 more outputs further out, returns the same
    values. Measured: 3.0e-7 of the local flux, the output interpolation's
    phase, which moves with the window (3.2e-9 from h/16).
    """
    wave, f = miles_lines()
    x = CKMS * np.log(wave)
    rng = np.random.default_rng(4)
    x_out = np.sort(rng.uniform(x[0] + 4000, x[-1] - 4000, 1000))
    x_more = np.sort(np.concatenate([x_out, rng.uniform(x[0] + 3500, x[0] + 4000, 200)]))
    sigma = 100.0
    out = {}
    for x_o, reach in ((x_out, 8 * sigma), (x_more, 16 * sigma)):
        plan = FFTPlan(Samples(wave, reading="linear"), np.exp(x_o / CKMS), "velocity", reach)
        out[reach] = np.asarray(plan(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, sigma)))
    wider = out[16 * sigma][np.searchsorted(x_more, x_out)]
    assert np.max(np.abs(wider / out[8 * sigma] - 1)) < 1e-6


def test_off_lattice_gradients():
    """Through the exact coefficients, autodiff matches finite differences for the flux, σ and z."""
    wave, f = miles_lines()
    x = CKMS * np.log(wave)
    plan = FFTPlan(Samples(wave, reading="linear"), np.exp((x[1000:1100:10] + 7.0) / CKMS),
                   "velocity", 8 * 120.0, z_range=(0.0, 0.001))
    f = jnp.asarray(f)
    H = kernels.gaussian_transfer(plan.nu, 100.0)
    check_grads(lambda s: plan(f, kernels.gaussian_transfer(plan.nu, s), 0.0005), (100.0,),
                order=1)
    check_grads(lambda z: plan(f, H, z), (0.0005,), order=1, eps=1e-7)
    check_grads(lambda g: plan(g, H, 0.0005), (f,), order=1)


NATIVE = ["native_sun_halpha", "native_sun_cahk", "native_kgiant_cat"]
# SYNTHE's grid is uniform in ln(λ / nm), in steps of ln(1 + 1/300,000)
# (synthe.for); native C3K stores rounded copies of it, in Å
SYNTHE_RATIOLG = np.log1p(1 / 300_000)


@pytest.mark.parametrize("name", NATIVE)
def test_native_c3k_bandlimited(name):
    """Native C3K at the UVES LSF width (σ = 1.6 km/s), read by default, matches the reference.

    By default the samples are snapped to the lattice fitted to them and read
    as band-limited. The reference reads them as band-limited on SYNTHE's own
    lattice, which the fit misses by < 7e-5 h. Measured: ≤ 9.5e-6 of the
    cutout's largest flux (1.2e-5 with linear interpolation from h/32).
    """
    data = load_input(name)
    k = np.round(np.log(data["wave"] / 10) / SYNTHE_RATIOLG)
    x = CKMS * (np.log(10) + k * SYNTHE_RATIOLG)
    x_out = np.linspace(x[0] + 8 * 1.6 + 120, x[-1] - 8 * 1.6 - 120, 1500) + 0.37
    plan = FFTPlan(Samples(data["wave"]), np.exp(x_out / CKMS), "velocity", reach=8 * 1.6 + 2)
    assert plan.bandlimited
    out = np.asarray(plan(jnp.asarray(data["flux"]), kernels.gaussian_transfer(plan.nu, 1.6)))
    x_fine, f_fine = reference.bandlimited(x / CKMS, data["flux"], 64)
    ref = reference.convolve(x_fine, f_fine, x_out / CKMS, "gaussian", 1.6 / CKMS)
    assert np.max(np.abs(out - ref)) < 3e-5 * np.max(ref)


@pytest.mark.parametrize("name", NATIVE)
def test_native_c3k_linear(name):
    """Native C3K at the UVES LSF width, read as piecewise-linear where stored, matches the reference.

    Its wavelengths are stored rounded to 1e-4 Å, so its samples lie within
    0.004 h of a uniform ln λ lattice but not on it. Kept where they are
    (snap=False), no grid contains them, so the plan takes their
    interpolant's exact coefficients: the error is ≤ 5.5e-7 of the cutout's
    largest flux, from the output interpolation (measured). A grid aligned
    with the lattice, which cut corners by the rounding, erred by up to
    3.5e-5. The working grid keeps a quarter of the fitted lattice's step.
    """
    data = load_input(name)
    x = CKMS * np.log(data["wave"])
    origin, step = lattice(x)
    x_out = np.linspace(x[0] + 8 * 1.6 + 50, x[-1] - 8 * 1.6 - 50, 1500) + 0.37
    plan = FFTPlan(Samples(data["wave"], reading="linear", snap=False), np.exp(x_out / CKMS),
                   "velocity", reach=8 * 1.6 + 2)
    assert not plan.bandlimited and not plan.on_lattice
    assert plan.dx == pytest.approx(step / 4)
    out = np.asarray(plan(jnp.asarray(data["flux"]), kernels.gaussian_transfer(plan.nu, 1.6)))
    ref = reference.convolve(x / CKMS, data["flux"], x_out / CKMS, "gaussian", 1.6 / CKMS)
    assert np.max(np.abs(out - ref)) < 3e-6 * np.max(ref)


def test_sampled_transfer_matches_direct():
    """The plan's FFT evaluation of a sampled kernel matches the direct sum."""
    plan, _ = line_plan()
    # knots every 2 grid steps, so the interpolant is the same function on the grid
    t = np.linspace(-40.0, 40.0, 21)
    k = jnp.asarray(np.exp(-0.5 * (t / 12.0)**2))
    direct = kernels.sampled_transfer(jnp.asarray(plan.nu[:2000]), t, k)
    assert np.max(np.abs(plan.sampled_transfer(t, k)[:2000] - direct)) < 1e-12


@pytest.mark.parametrize("kind, reading", [("point", "bandlimited"),
                                           ("bin", "bandlimited-average")])
def test_sampled_reading_line(kind, reading):
    """A Gaussian line smoothed by a sampled Gaussian, read to match its samples, is exact.

    σ = 40 km/s given every 15.3 km/s, off the 2 km/s grid, as point samples
    or bin averages. The plan's transfer function is the direct sum below the
    samples' Nyquist and zero above, and the result matches the closed form,
    as the analytic Gaussian's does. Read as piecewise-linear, the same samples
    broaden the kernel by Δt²/6 and miss by 2.8e-3 (points) and 4.2e-3 (bins).
    """
    plan, wave_out = line_plan()
    dt, sigma = 15.3, 40.0
    t = np.arange(-10 * sigma - 0.37 * dt, 10 * sigma, dt)
    if kind == "point":
        k = np.exp(-0.5 * (t / sigma)**2)
    else:
        k = np.diff(erf(np.stack([t - dt / 2, t + dt / 2]) / (np.sqrt(2) * sigma)), axis=0)[0]
    k = jnp.asarray(k)
    H = plan.sampled_transfer(t, k, reading)
    inside = plan.nu * dt < 0.5
    direct = kernels.sampled_transfer(jnp.asarray(plan.nu[inside]), t, k, reading)
    assert np.max(np.abs(H[inside] - direct)) < 1e-14 and np.all(H[~inside] == 0)
    truth = gaussian_line_gaussian(CKMS * np.log(wave_out), X0, 30.0, 0.6, sigma)
    assert np.max(np.abs(plan(jnp.asarray(LINE), H) - truth)) < 1e-10
    linear = plan(jnp.asarray(LINE), plan.sampled_transfer(t, k, "linear"))
    assert np.max(np.abs(linear - truth)) > 1e-3


# --- the Gauss-Hermite series: an asymmetric kernel and the restored line ------

SLOPE = 0.5 / 1000  # a continuum rising by 0.5 per 1000 km/s


@pytest.mark.parametrize("z", [0.0, 0.1])
def test_gauss_hermite_line(z):
    """A line on a sloped continuum, smoothed by the series: exact once the line is restored shifted by μ.

    σ = 50 km/s, h₃ = 0.1, h₄ = −0.05, so μ = √3 σ h₃ γ = 8.93 km/s. The
    plan removes the straight line through the window's ends and adds it
    back after; restored at ``x − μ`` (``mean=μ``), the output matches the
    closed form (`analytic.gaussian_line_gauss_hermite`): measured 1.9e-13
    (z = 0) and 1.6e-12 (z = 0.1). Restored unshifted, it misses by
    ``b μ`` = 4.47e-3, b the slope.
    """
    plan, wave_out = line_plan((z, z))
    x_rest = CKMS * np.log(wave_out / (1 + z))
    sigma, h3, h4 = 50.0, 0.1, -0.05
    mean = float(kernels.gauss_hermite_mean(sigma, h3, h4))
    f = jnp.asarray(LINE + SLOPE * (X - X0))
    H = kernels.gauss_hermite_transfer(plan.nu, sigma, h3, h4)
    truth = (gaussian_line_gauss_hermite(x_rest, X0, 30.0, 0.6, sigma, h3, h4)
             + SLOPE * (x_rest - mean - X0))
    assert np.max(np.abs(np.asarray(plan(f, H, z, mean)) - truth)) < 1e-10
    unshifted = np.max(np.abs(np.asarray(plan(f, H, z)) - truth))
    assert unshifted == pytest.approx(SLOPE * mean, rel=1e-3)


@pytest.mark.parametrize("offset", [0.0, 15.0, -40.0])
def test_slit_line(offset):
    """A line on a sloped continuum, smoothed by seeing clipped by a slit: exact once restored shifted by the mean.

    Seeing of σ = 25 km/s through a slit of half-width 30 km/s (the seeing's
    FWHM 0.98 of the slit's width), from a source at the slit's center,
    inside it, and beyond its edge. The slit's mean (`kernels.slit_mean`)
    is 0, 5.79 and −13.66 km/s. Restored at ``x − μ`` (``mean=μ``), the
    output matches the closed form (`analytic.gaussian_line_slit`):
    measured 3.4e-13, 2.8e-13 and 3.5e-13. Restored unshifted, it misses by
    ``b μ``, b the slope: 2.9e-3 and 6.8e-3.
    """
    plan, wave_out = line_plan()
    x_rest = CKMS * np.log(wave_out)
    sigma, half_width = 25.0, 30.0
    mean = float(kernels.slit_mean(sigma, half_width, offset))
    f = jnp.asarray(LINE + SLOPE * (X - X0))
    H = kernels.slit_transfer(plan.nu, sigma, half_width, offset)
    truth = (gaussian_line_slit(x_rest, X0, 30.0, 0.6, sigma, half_width, offset)
             + SLOPE * (x_rest - mean - X0))
    assert np.max(np.abs(np.asarray(plan(f, H, 0.0, mean)) - truth)) < 1e-10
    if offset:
        unshifted = np.max(np.abs(np.asarray(plan(f, H)) - truth))
        assert unshifted == pytest.approx(SLOPE * abs(mean), rel=1e-3)


def test_gauss_hermite_off_lattice():
    """Off any lattice the restored line, taken from the spreading box's ends, is shifted by μ too.

    The scattered samples of `test_off_lattice_exact` on a sloped continuum,
    read as piecewise-linear by spreading, under the series (σ = 1.5 Å,
    h₃ = 0.15, h₄ = 0.1), on the working grid's nodes, against the
    reference with h₃ negated (it correlates). Measured: 9.5e-13 with
    ``mean=μ``, and 3.5e-4 without, ``b μ`` with b the slope through the
    spreading box's end samples.
    """
    x, f, h = scattered_lines(2000, 7)
    slope = 1e-3  # per Å, the continuum's
    f = f + slope * (x - x[0])
    y = np.sort(np.random.default_rng(8).uniform(x[0] + 20 * h, x[-1] - 20 * h, 500))
    sigma, h3, h4 = 1.5, 0.15, 0.1
    mean = float(kernels.gauss_hermite_mean(sigma, h3, h4))
    plan = FFTPlan(Samples(x, reading="linear"), y, "wavelength", 8 * sigma + mean)
    H = kernels.gauss_hermite_transfer(plan.nu, sigma, h3, h4)
    nodes = plan.x0 + plan.dx * np.arange(plan.n_data)
    inside = np.flatnonzero((nodes > y[0]) & (nodes < y[-1]))
    keep = inside[::max(1, inside.size // 1000)]
    ref = reference.convolve(x, f, nodes[keep], "gausshermite", sigma, h3=-h3, h4=h4)
    error = lambda m: np.max(np.abs(np.asarray(plan.working(jnp.asarray(f), H, mean=m))[keep]
                                     - ref))
    assert error(mean) < 1e-11
    assert error(0.0) > 1e-4


def test_gauss_hermite_narrow():
    """The series narrower than the grid step is exact by its transfer function, where its samples fail.

    σ = 0.6 km/s on the 2 km/s grid, h₃ = 0.2, h₄ = 0.15: the regime of
    Cappellari (2017). The analytic transfer function matches the closed
    form: measured 3.3e-13. The kernel sampled at the grid's nodes, as
    pPXF did before, misses by 1.1e-3: it has lost its shape and its mean.
    """
    plan, wave_out = line_plan()
    x = CKMS * np.log(wave_out)
    sigma, h3, h4 = 0.6, 0.2, 0.15
    mean = float(kernels.gauss_hermite_mean(sigma, h3, h4))
    truth = gaussian_line_gauss_hermite(x, X0, 30.0, 0.6, sigma, h3, h4)
    H = kernels.gauss_hermite_transfer(plan.nu, sigma, h3, h4)
    assert np.max(np.abs(np.asarray(plan(jnp.asarray(LINE), H, 0.0, mean)) - truth)) < 1e-10
    t = 2.0 * np.arange(-4, 5)
    k = jnp.asarray(kernels.gauss_hermite_profile(t, sigma, h3, h4))
    sampled = plan(jnp.asarray(LINE), plan.sampled_transfer(t, k), 0.0, mean)
    assert np.max(np.abs(np.asarray(sampled) - truth)) > 5e-4


# --- ringing, and narrow, wide and noisy cases --------------------------------

# a uniform 1 Å grid, read as piecewise-linear like the reference, and two
# unresolved features at pixel 1500: a step between samples, and a one-sample dip
XU = 5000.0 + np.arange(3000.0)
UNRESOLVED = {"step": (XU > XU[1500] + 0.37).astype(float),
              "dip": np.where(np.arange(XU.size) == 1500, 0.2, 1.0)}


# half-width of each kernel's support, as the reference integrates it
HALF_WIDTH = {"gaussian": lambda w: 8 * w, "tophat": lambda w: w / 2,
              "rotation": lambda w: w, "macroturbulence": lambda w: 8 * w / np.sqrt(2)}


def smooth_uniform(f, kernel, width, x_out):
    """Smooth ``f`` on XU with FFTPlan and with the reference.

    ``width`` is σ for "gaussian", the full width for "tophat", v sin i for
    "rotation" (ε = 0.6) and ζ for "macroturbulence", in input pixels. Returns
    (plan, FFT result, reference).
    """
    half = HALF_WIDTH[kernel](width)
    plan = FFTPlan(Samples(XU, reading="linear"), x_out, "wavelength", reach=half + 2.0)
    match kernel:
        case "gaussian":
            H, shape = kernels.gaussian_transfer(plan.nu, width), {}
        case "tophat":
            H, shape = kernels.tophat_transfer(plan.nu, width), {}
        case "rotation":
            H, shape = kernels.rotation_transfer(plan.nu, width, 0.6), dict(epsilon=0.6)
        case "macroturbulence":
            H, shape = kernels.macroturbulence_transfer(plan.nu, width), {}
    out = np.asarray(plan(jnp.asarray(f), H))
    return plan, out, reference.convolve(XU, f, x_out, kernel, width, **shape)


@pytest.mark.parametrize("feature", list(UNRESOLVED))
@pytest.mark.parametrize("kernel, widths", [("gaussian", [0.25, 0.5, 1.0, 3.0]),
                                            ("tophat", [1.0, 3.0, 10.0, 30.0]),
                                            ("rotation", [0.5, 1.0, 2.5, 10.0]),
                                            ("macroturbulence", [0.5, 1.0, 2.5, 10.0])])
def test_unresolved_features(feature, kernel, widths):
    """Narrow kernels on unresolved features match the reference, within known bounds.

    The working grid is 4x finer than the input and contains every input
    sample, so it reproduces the piecewise-linear input exactly. (An offset
    grid would cut the corners at every sample: ~2e-3 for σ = 1 pixel.) What
    remains:

    - Gaussian: the output interpolation, the cubic B-spline from h/4 by
      default. For the linear reading that is its working grid itself,
      which still holds the corners' content under a kernel narrower than
      a pixel. Measured: 7.9e-4, 8.5e-5, 5.9e-6 and 6.4e-8 at σ = 0.25,
      0.5, 1 and 3 input pixels; the bound is 1e-5/σ⁴. Linear from h/32
      erred by 3.2e-4, 1.3e-4, 2.9e-5 and 3.2e-6: better at 0.25 px only
      (doc/methods.md, step 4).
    - Top-hat and rotation: Gibbs ringing, from transforms that decay slowly
      past the working grid's Nyquist frequency. Measured: ≈ 1.5e-3/w and
      ≲ 5e-4/w for widths of w input pixels; the bounds are 2x those.
    - Macroturbulence: ringing, and output interpolation of the sharp peak the
      kernel's cusp leaves, in about equal parts. Measured: ≈ 4e-4/ζ², at most 6.0e-4/ζ², for ζ in
      input pixels; the bound is 1e-3/ζ².
    """
    for w in widths:
        half = HALF_WIDTH[kernel](w)
        # outputs offset from the samples, so the plan's window is too
        x_out = XU[1500] + 0.37 + np.linspace(-3 * half - 10, 3 * half + 10, 801)
        plan, out, ref = smooth_uniform(UNRESOLVED[feature], kernel, w, x_out)
        match kernel:
            case "gaussian":
                bound = 1e-5 / w**4
            case "tophat":
                bound = 3e-3 / w
            case "rotation":
                bound = 1e-3 / w
            case "macroturbulence":
                bound = 1e-3 / w**2
        assert np.max(np.abs(out - ref)) < bound, f"width {w}"


@pytest.mark.parametrize("sigma", [1.0, 3.0])
def test_white_noise(sigma):
    """White noise, which has the most power near Nyquist, matches the reference.

    The error is the final interpolation. Measured, by the cubic from h/4,
    the default for this linear reading: 3.5e-5 for noise smoothed to σ = 1 pixel, and 2.6e-7 to 3
    pixels (linear from h/32: ~1.2e-4/σ²); the bound is 3e-4/σ².
    """
    noise = np.random.default_rng(3).normal(size=XU.size)
    x_out = 0.37 + np.linspace(XU[0] + 8 * sigma + 30, XU[-1] - 8 * sigma - 30, 2001)
    _, out, ref = smooth_uniform(noise, "gaussian", sigma, x_out)
    assert np.max(np.abs(out - ref)) < 3e-4 / sigma**2


def test_wide_kernel():
    """A Gaussian with σ = 5% of the input range, whose reach covers 80% of it, is exact.

    The input is a steep power law plus a line, so the detrended residual is
    far from flat; convolution is linear, so the truth is the sum of the two
    closed forms.
    """
    sigma = 0.05 * (X[-1] - X[0])
    f = np.exp(-3 * (X - X[0]) / CKMS) + LINE - 1
    x_out = X0 + np.linspace(-1000, 1000, 41)
    plan = FFTPlan(Samples(WAVE), np.exp(x_out / CKMS), "velocity", reach=8 * sigma)
    out = plan(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, sigma))
    truth = (np.exp(-3 * (x_out - X[0]) / CKMS + (3 * sigma / CKMS)**2 / 2)
             + gaussian_line_gaussian(x_out, X0, 30.0, 0.6, sigma) - 1)
    assert np.max(np.abs(out - truth)) < 1e-9


# --- gradients ---------------------------------------------------------------

def test_gradients():
    """Autodiff matches finite differences for σ, v sin i, z and sampled-kernel values."""
    plan, _ = line_plan((0.1, 0.1005), sigma_max=60.0, n_out=11)
    f = jnp.asarray(LINE)
    check_grads(lambda s: plan(f, kernels.gaussian_transfer(plan.nu, s), 0.1), (40.0,), order=1)
    check_grads(lambda v: plan(f, kernels.rotation_transfer(plan.nu, v, 0.6), 0.1), (20.0,),
                order=1)
    H = kernels.gaussian_transfer(plan.nu, 40.0)
    check_grads(lambda z: plan(f, H, z), (0.1,), order=1, eps=1e-7)
    t = np.linspace(-30.0, 30.0, 13)
    check_grads(lambda k: plan(f, plan.sampled_transfer(t, k), 0.1),
                (jnp.asarray(np.exp(-0.5 * (t / 10.0)**2)),), order=1)


def test_redshift_gradient_is_smooth():
    """d/dz is continuous, including where the integer part of the shift changes."""
    plan, _ = line_plan((0.099, 0.101), n_out=5)
    f, H = jnp.asarray(LINE), kernels.gaussian_transfer(plan.nu, 40.0)
    # z steps of ~1/7 of a grid pixel, across several integer shifts
    zs = 0.1 + np.linspace(-4, 4, 57) * plan.dx / CKMS
    grads = jax.vmap(jax.jacfwd(lambda z: plan(f, H, z)))(jnp.asarray(zs))
    fd = np.array([(plan(f, H, z + 1e-9) - plan(f, H, z - 1e-9)) / 2e-9 for z in zs])
    assert np.max(np.abs(grads - fd)) < 1e-5 * np.max(np.abs(grads))


def test_jit_and_vmap():
    """The call compiles and batches over redshift."""
    plan, _ = line_plan((0.0, 0.002))
    H = kernels.gaussian_transfer(plan.nu, 50.0)
    batch = jax.jit(jax.vmap(lambda z: plan(jnp.asarray(LINE), H, z)))(jnp.array([0.0, 0.001, 0.002]))
    assert batch.shape == (3, 61)
    assert np.allclose(batch[1], plan(jnp.asarray(LINE), H, 0.001))


@pytest.mark.parametrize("source", [
    Samples(WAVE), Samples(WAVE, reading="cubic"),
    Samples(np.exp((X + 0.3 * np.sin(np.arange(X.size))) / CKMS), reading="linear"),
    Pixels(np.exp((X[0] - 1.0 + 2.0 * np.arange(X.size + 1)) / CKMS)),
    Pixels(np.exp((X[0] - 1.0 + 2.0 * np.arange(X.size + 1)
                   + 0.4 * np.sin(np.arange(X.size + 1))) / CKMS)),
], ids=["bandlimited", "cubic", "linear-off", "pixels", "pixels-off"])
def test_output_range(source):
    """A plan accepts the outputs `output_range` gives, on a lattice or off one, and not far beyond."""
    reach, z_range = 300.0, (0.0, 0.005)
    lo, hi = output_range(source, "velocity", reach, z_range)
    FFTPlan(source, np.exp(np.array([lo, hi]) / CKMS), "velocity", reach, z_range=z_range)
    with pytest.raises(ValueError, match="does not cover"):
        FFTPlan(source, np.exp(np.array([lo - 20.0, hi]) / CKMS), "velocity", reach,
                z_range=z_range)


def test_strictness():
    """Plans refuse uncovered outputs, redshifts in wavelength, and impossible readings.

    A log-uniform input lies on no lattice in λ, so it cannot be read as
    band-limited there.
    """
    with pytest.raises(ValueError, match="need rest-frame input from .* Å, and it covers"):
        FFTPlan(Samples(WAVE), WAVE[[10, 20]], "velocity", reach=400.0)
    with pytest.raises(ValueError):
        FFTPlan(Samples(WAVE), WAVE[[3000]], "wavelength", reach=1.0, z_range=(0.0, 0.1))
    with pytest.raises(ValueError, match="cannot be read as band-limited"):
        FFTPlan(Samples(WAVE), WAVE[[3000]], "wavelength", reach=1.0)
    with pytest.raises(ValueError, match="reading must be one of"):
        FFTPlan(Samples(WAVE, reading="quadratic"), WAVE[[3000]], "velocity", reach=10.0)
    # the output interpolation: a known one, from a grid h/X with X a power of
    # two, at least OVERSAMPLE_IN for the linear reading; the band-limited one
    # sets its own grid
    with pytest.raises(ValueError, match="interpolation must be one of"):
        FFTPlan(Samples(WAVE), WAVE[[3000]], "velocity", reach=10.0, interpolation="quadratic")
    for upsample in (0, 3, 12, 4.5):
        with pytest.raises(ValueError, match="power of two"):
            FFTPlan(Samples(WAVE), WAVE[[3000]], "velocity", reach=10.0, upsample=upsample)
    with pytest.raises(ValueError, match="at least 4 for reading 'linear'"):
        FFTPlan(Samples(WAVE, reading="linear"), WAVE[[3000]], "velocity", reach=10.0,
                upsample=2)
    with pytest.raises(ValueError, match="sets its own grid"):
        FFTPlan(Samples(WAVE), WAVE[[3000]], "velocity", reach=10.0,
                interpolation="bandlimited", upsample=8)


def test_requires_float64():
    """Plans refuse to work in float32; grasp never turns float64 on itself."""
    with jax.enable_x64(False), pytest.raises(RuntimeError):
        FFTPlan(Samples(WAVE), WAVE[[3000]], "velocity", reach=10.0)
    assert jax.config.jax_enable_x64


@pytest.mark.parametrize("width, bare, damped", [(1.0, 1.7e-3, 1.7e-6), (3.0, 2.4e-4, 3.1e-7),
                                                 (10.0, 1.2e-4, 9.4e-8)])
def test_gaussian_factor_removes_ringing(width, bare, damped):
    """A Gaussian factor of σ = 0.5 sample cuts a top-hat's ringing about a thousandfold.

    A step and a one-sample dip, read as straight lines, smoothed by a bare
    top-hat ``width`` samples wide, and by the same top-hat convolved with a
    Gaussian of σ = 0.5 sample, against the reference, with the outputs
    evaluated exactly. Measured: ``bare`` and ``damped`` (doc/methods.md,
    Ringing). The truth for the convolved kernel is the top-hat's reference,
    on a grid 200 times finer, smoothed again by the Gaussian.
    """
    n = 2000
    x = CKMS * np.log(5000.0) + np.arange(n, dtype=float)
    f = np.where(np.arange(n) >= 1000, 1.0, 0.5)
    f[1500] -= 0.8
    x_out = x[800] + np.linspace(0, 900, 3001) + 0.123
    errors = []
    for sigma in (0.0, 0.5):
        plan = FFTPlan(Samples(np.exp(x / CKMS), reading="linear"), np.exp(x_out / CKMS),
                       "velocity", width / 2 + 8 * max(sigma, 0.1) + 2, interpolation="bandlimited")
        H = kernels.tophat_transfer(plan.nu, width) * kernels.gaussian_transfer(plan.nu, sigma)
        out = np.asarray(plan(jnp.asarray(f), H))
        if sigma == 0:
            truth = reference.convolve(x, f, x_out, "tophat", width)
        else:
            x_fine = np.linspace(x[700], x[1800], 220_001)
            truth = reference.convolve(x_fine, reference.convolve(x, f, x_fine, "tophat", width),
                                       x_out, "gaussian", sigma)
        errors.append(np.max(np.abs(out - truth)))
    assert errors[0] < 1.3 * bare and errors[1] < 1.3 * damped
    assert errors[1] < errors[0] / 500
