"""Tests for the readings of an input (PLAN.md D4) and the band-limited output (PLAN.md D6).

Each reading is checked against an independent truth on the same values:

- ``"linear"`` and pixels' ``"constant"``: `reference.convolve`, which
  integrates the reading exactly against the kernel's antiderivative;
- ``"cubic"``: the natural cubic spline (`reference.cubic`) on a grid 32
  times finer, integrated piecewise-linearly with the kernel narrowed by that
  grid's own blur, ``(h/32)²/6`` in variance;
- the band-limited readings: the closed form of the smoothed lines, of which
  the values are point samples or pixel averages.

The outputs are evaluated exactly (``interpolation="bandlimited"``), so the
errors are the readings' own. The values are a forest of Gaussian lines of
σ = 15 km/s on a lattice of h = 10 km/s in ln λ (3.5 values per FWHM),
smoothed by a Gaussian of 12 km/s, on a lattice and jittered off it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from grasp import kernels, readings, reference
from grasp.fft import FFTPlan
from grasp.pixels import PixelPlan
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples

H = 10.0           # the values' spacing, km/s
N = 2000
SIGMA_LINE = 15.0  # the lines' dispersion, km/s
SIGMA_K = 12.0     # the kernel's dispersion, km/s
REACH = 8 * SIGMA_K
X = CKMS * np.log(5000.0) + H * np.arange(N)
RNG = np.random.default_rng(3)
CENTERS = X[200] + RNG.uniform(0, (N - 400) * H, 60)
AMPLITUDES = RNG.uniform(0.1, 0.6, 60)
X_OUT = np.sort(X[400] + RNG.uniform(0, (N - 800) * H, 300))
# values jittered off the lattice by up to 0.3 of a step
X_JITTER = X + RNG.uniform(-0.3, 0.3, N) * H


def forest(x, sigma):
    """The lines, each of area ``amplitude × SIGMA_LINE``, smoothed to dispersion ``sigma``."""
    x = np.asarray(x, float)
    return 1 - sum(a * SIGMA_LINE / sigma * np.exp(-0.5 * ((x - c) / sigma)**2)
                   for a, c in zip(AMPLITUDES, CENTERS))


def forest_average(x_edges):
    """The lines' averages over pixels between ``x_edges``, in x, by Gauss-Legendre."""
    g, w = np.polynomial.legendre.leggauss(16)
    mid, half = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * np.diff(x_edges)
    points = mid[:, None] + half[:, None] * g
    return (forest(points.ravel(), SIGMA_LINE).reshape(points.shape) * w).sum(axis=1) / 2


def wave(x):
    """Wavelengths (Å) of velocity coordinates (km/s)."""
    return np.exp(np.asarray(x) / CKMS)


def smooth(source, x_out=X_OUT, sigma=SIGMA_K, **options):
    """``source`` smoothed by a Gaussian of ``sigma`` (km/s), evaluated exactly at ``x_out``."""
    options.setdefault("interpolation", "bandlimited")
    plan = FFTPlan(source, wave(x_out), "velocity", REACH, **options)
    flux = jnp.asarray(forest(X, SIGMA_LINE) if isinstance(source, Samples) else source.flux)
    return np.asarray(plan(flux, kernels.gaussian_transfer(plan.nu, sigma))), plan


def cubic_truth(x, f, factor=32):
    """The natural cubic spline through ``(x, f)``, smoothed, extrapolated from finer grids.

    The spline on grids ``factor`` and ``2 factor`` times finer than the
    values, integrated piecewise-linearly, carries those grids' blur, which
    falls as the square of their step: Richardson's extrapolation removes it.
    """
    out = [reference.convolve(*reference.cubic(x, f, k), X_OUT, "gaussian", SIGMA_K)
           for k in (factor, 2 * factor)]
    return (4 * out[1] - out[0]) / 3


def test_transfer_functions():
    """Each reading's Φ at 0 and at the Nyquist frequency, and its margin and degree.

    Φ(0) = 1 for all. At Nyquist (x = 1/2): sinc² = 4/π² (0.405) for straight
    lines, sinc⁴/(1/3) = 48/π⁴ (0.493) for the cubic spline, and 2/π for a
    pixel's top-hat; the band-limited readings stop below it.
    """
    for reading in readings.READINGS:
        assert np.isclose(readings.transfer(0.0, reading), 1.0)
    assert np.isclose(readings.transfer(0.5, "linear"), 4 / np.pi**2)
    assert np.isclose(readings.transfer(0.5, "cubic"), 48 / np.pi**4)
    assert np.isclose(readings.transfer(0.5, "constant"), 2 / np.pi)
    assert np.isclose(readings.transfer(0.4999, "bandlimited-average"), 1 / np.sinc(0.4999))
    for reading in readings.BANDLIMITED:
        assert readings.transfer(0.5, reading) == 0
        assert readings.degree(reading) is None
        assert readings.margin(reading) == readings.TAPER
    assert [readings.degree(r) for r in ("constant", "linear", "cubic")] == [0, 1, 3]
    assert readings.margin("cubic") == readings.CUBIC_MARGIN
    # the cardinal cubic spline decays by 2 − √3 per sample: under 1e-13 at the margin
    assert (2 - np.sqrt(3))**readings.CUBIC_MARGIN < 1e-13
    with pytest.raises(ValueError, match="reading"):
        readings.transfer(0.1, "quadratic")


def test_linear_on_and_off_lattice():
    """Straight lines between the values, exactly, on a lattice and off it.

    On the lattice the values are zero-stuffed onto a grid 4 times finer and
    multiplied by sinc²; off it, their interpolant's coefficients are spread
    exactly. Measured against `reference.convolve`: 4.9e-12 and 4.4e-12.
    """
    f = forest(X, SIGMA_LINE)
    out, plan = smooth(Samples(wave(X), reading="linear"))
    assert plan.on_lattice
    assert np.max(np.abs(out - reference.convolve(X, f, X_OUT, "gaussian", SIGMA_K))) < 1e-10
    fj = forest(X_JITTER, SIGMA_LINE)
    plan = FFTPlan(Samples(wave(X_JITTER), reading="linear"), wave(X_OUT), "velocity", REACH,
                   interpolation="bandlimited")
    assert not plan.on_lattice
    out = np.asarray(plan(jnp.asarray(fj), kernels.gaussian_transfer(plan.nu, SIGMA_K)))
    assert np.max(np.abs(out - reference.convolve(X_JITTER, fj, X_OUT, "gaussian", SIGMA_K))) < 1e-10


def test_cubic_on_and_off_lattice():
    """The interpolating cubic spline, on a lattice and off it, against the natural spline.

    On the lattice the plan multiplies the zero-stuffed values by the
    spline's Φ, the cardinal spline of the window, which the margin makes
    the natural spline of the whole input to 1e-13. Off it, the natural
    spline through the box's values is solved in each call and spread
    exactly. Measured: 1.0e-10 on the lattice and 2.5e-10 off it, the
    extrapolated truth's own error.
    """
    f = forest(X, SIGMA_LINE)
    out, plan = smooth(Samples(wave(X), reading="cubic"))
    assert plan.on_lattice
    assert np.max(np.abs(out - cubic_truth(X, f))) < 5e-10
    fj = forest(X_JITTER, SIGMA_LINE)
    plan = FFTPlan(Samples(wave(X_JITTER), reading="cubic"), wave(X_OUT), "velocity", REACH,
                   interpolation="bandlimited")
    assert not plan.on_lattice
    out = np.asarray(plan(jnp.asarray(fj), kernels.gaussian_transfer(plan.nu, SIGMA_K)))
    assert np.max(np.abs(out - cubic_truth(X_JITTER, fj))) < 5e-10


def test_readings_ordered():
    """Against the smoothed lines themselves, the readings rank as their Φ inside the band.

    Each reading's error, from the values at 3.5 per FWHM, smoothed by a
    kernel of 1.2 values: straight lines blur by a variance h²/6, about
    ``d h²/(12σ_t²)`` at a line's peak (1.1e-2 measured); the cubic spline by
    order h⁴ (2.0e-4); the band-limited reading only aliases (2.8e-9).
    """
    truth = forest(X_OUT, np.hypot(SIGMA_LINE, SIGMA_K))
    errors = {r: np.max(np.abs(smooth(Samples(wave(X), reading=r))[0] - truth))
              for r in ("linear", "cubic", "bandlimited")}
    assert errors["bandlimited"] < 1e-8
    assert 1e-5 < errors["cubic"] < 1e-3
    assert 1e-3 < errors["linear"] < 3e-2
    assert errors["bandlimited"] < errors["cubic"] / 1000 < errors["linear"] / 1000


def test_pixels_constant_on_and_off_lattice():
    """Pixel averages read as flat within each pixel, exactly, against `reference.convolve`.

    On pixels of one width in ln λ the values are zero-stuffed and
    multiplied by sinc(νΔ); on pixels whose edges are jittered by up to 0.3
    of a pixel, the histogram's coefficients are spread exactly. The lines
    sit on a continuum rising by 0.01 per pixel, whose staircase the plan
    restores (`fft._sawtooth`): restored as a straight line instead, it
    missed the jittered pixels by 3.7e-5 for a slope a fifth as steep.
    Measured: 4.5e-12 and 3.4e-12.
    """
    x_edges = X[0] + H * (np.arange(N + 1) - 0.5)
    for edges in (x_edges, x_edges + np.r_[0, RNG.uniform(-0.3, 0.3, N - 1), 0] * H):
        mid = 0.5 * (edges[1:] + edges[:-1])
        values = forest_average(edges) + 1e-3 * (mid - mid[0])
        source = Pixels(wave(edges))
        plan = FFTPlan(source, wave(X_OUT), "velocity", REACH, interpolation="bandlimited")
        assert plan.on_lattice == (edges is x_edges)
        out = np.asarray(plan(jnp.asarray(values), kernels.gaussian_transfer(plan.nu, SIGMA_K)))
        truth = reference.convolve(edges, values, X_OUT, "gaussian", SIGMA_K, reading="constant")
        assert np.max(np.abs(out - truth)) < 1e-10


def test_pixels_bandlimited():
    """Pixel averages read as band-limited: the box divided out, against the smoothed lines.

    The values are averages over pixels one value wide of the lines, which
    the band-limited reading of pixel averages undoes exactly below the
    Nyquist frequency. Measured: 2.6e-9, the lines' own aliasing, as for
    point values; read as point values instead they miss by the pixel's
    blur, 5.7e-3.
    """
    x_edges = X[0] + H * (np.arange(N + 1) - 0.5)
    values = forest_average(x_edges)
    truth = forest(X_OUT, np.hypot(SIGMA_LINE, SIGMA_K))
    plan = FFTPlan(Pixels(wave(x_edges), reading="bandlimited"), wave(X_OUT), "velocity", REACH,
                   interpolation="bandlimited")
    out = np.asarray(plan(jnp.asarray(values), kernels.gaussian_transfer(plan.nu, SIGMA_K)))
    assert np.max(np.abs(out - truth)) < 1e-8
    plan = FFTPlan(Samples(wave(X)), wave(X_OUT), "velocity", REACH, interpolation="bandlimited")
    out = np.asarray(plan(jnp.asarray(values), kernels.gaussian_transfer(plan.nu, SIGMA_K)))
    assert np.max(np.abs(out - truth)) > 1e-3


@pytest.mark.parametrize("reading", ["bandlimited", "cubic", "linear"])
def test_redshift(reading):
    """A redshift moves every reading's result as a whole, on and off a lattice.

    Outputs at ``(1 + z)`` times the rest-frame ones, at z = 0.0123 in a
    plan for 0.012–0.013, match the plan at z = 0 to ≤ 7.1e-12, and d/dz is
    the finite difference's.
    """
    z = 0.0123
    for x in (X, X_JITTER) if reading != "bandlimited" else (X,):
        f = jnp.asarray(forest(x, SIGMA_LINE))
        rest = FFTPlan(Samples(wave(x), reading=reading), wave(X_OUT), "velocity", REACH,
                       interpolation="bandlimited")
        plan = FFTPlan(Samples(wave(x), reading=reading), wave(X_OUT) * (1 + z), "velocity",
                       REACH, z_range=(0.012, 0.013), interpolation="bandlimited")
        H_k = kernels.gaussian_transfer(plan.nu, SIGMA_K)
        out = np.asarray(plan(f, H_k, z))
        expected = np.asarray(rest(f, kernels.gaussian_transfer(rest.nu, SIGMA_K)))
        assert np.max(np.abs(out - expected)) < 3e-10
        check_grads(lambda z: plan(f, H_k, z)[::25], (z,), order=1, modes=["rev"], eps=1e-8)


def test_cubic_gradients_off_lattice():
    """The natural spline's solve differentiates: gradients in the flux and the kernel's width."""
    fj = jnp.asarray(forest(X_JITTER, SIGMA_LINE))
    plan = FFTPlan(Samples(wave(X_JITTER), reading="cubic"), wave(X_OUT[::10]), "velocity", REACH)

    def f(flux, sigma):
        return plan(flux, kernels.gaussian_transfer(plan.nu, sigma))

    check_grads(f, (fj, SIGMA_K), order=1, modes=["rev"], eps=1e-4)
    out = jax.jit(f)(fj, SIGMA_K)
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("reading", ["bandlimited", "cubic", "linear"])
def test_bandlimited_output_samples(reading):
    """The band-limited output interpolation is exact: it agrees with the cubic one from a fine grid.

    Kaiser-Bessel evaluation from a grid twice as fine as the working grid,
    against the cubic B-spline from ``h/64``, whose own error is
    ``(5/128)(δ/σ)⁴`` ≈ 1e-10 here: ≤ 1.4e-11. From the default ``h/4`` the
    cubic misses by up to 9.6e-7.
    """
    exact, _ = smooth(Samples(wave(X), reading=reading))
    fine, _ = smooth(Samples(wave(X), reading=reading), interpolation="cubic", upsample=64)
    default, _ = smooth(Samples(wave(X), reading=reading), interpolation="cubic")
    assert np.max(np.abs(exact - fine)) < 2e-10
    assert np.max(np.abs(exact - default)) > 1e-8


def test_bandlimited_output_pixels():
    """Pixel averages of the band-limited output: segment sums of the Kaiser-Bessel interpolant.

    Pixels of random widths (0.5 to 2 values) in λ, which are not one width
    in ln λ, so they are averaged by segment sums, against the closed form
    of the smoothed lines averaged in λ: ≤ 1e-8, the input's aliasing. The
    cubic and linear interpolations err by their own bounds.
    """
    sigma_t = np.hypot(SIGMA_LINE, SIGMA_K)
    widths = RNG.uniform(0.5, 2.0, 200) * H
    x_edges = X[600] + np.concatenate([[0.0], np.cumsum(widths)])
    edges = wave(x_edges)
    g, w = np.polynomial.legendre.leggauss(16)
    mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * np.diff(edges)
    lam = mid[:, None] + half[:, None] * g
    truth = (forest(CKMS * np.log(lam), sigma_t) * w).sum(axis=1) / 2
    errors = {}
    for interpolation in ("bandlimited", "cubic", "linear"):
        plan = PixelPlan(Samples(wave(X)), Pixels(edges), "velocity", REACH,
                         interpolation=interpolation,
                         upsample={"bandlimited": None, "cubic": 4, "linear": 32}[interpolation])
        assert not plan.fused
        out = np.asarray(plan(jnp.asarray(forest(X, SIGMA_LINE)),
                              kernels.gaussian_transfer(plan.nu, SIGMA_K)))
        errors[interpolation] = np.max(np.abs(out - truth))
    assert errors["bandlimited"] < 1e-8
    assert errors["bandlimited"] < errors["cubic"] < errors["linear"]


def test_refusals():
    """Band-limited readings need a lattice; the band-limited output sets its own grid."""
    with pytest.raises(ValueError, match="lattice"):
        FFTPlan(Samples(wave(X_JITTER)), wave(X_OUT), "velocity", REACH)
    x_edges = X[0] + H * (np.arange(N + 1) - 0.5)
    jittered = x_edges + np.r_[0, RNG.uniform(-0.3, 0.3, N - 1), 0] * H
    with pytest.raises(ValueError, match="lattice"):
        FFTPlan(Pixels(wave(jittered), reading="bandlimited"), wave(X_OUT), "velocity", REACH)
    near = x_edges + np.r_[0, RNG.uniform(-0.005, 0.005, N - 1), 0] * H
    with pytest.raises(ValueError, match="snap=False"):
        FFTPlan(Pixels(wave(near), reading="bandlimited", snap=False), wave(X_OUT), "velocity",
                REACH)
    with pytest.raises(ValueError, match="upsample"):
        FFTPlan(Samples(wave(X)), wave(X_OUT), "velocity", REACH, interpolation="bandlimited",
                upsample=8)
    with pytest.raises(ValueError, match="upsample"):
        FFTPlan(Samples(wave(X), reading="cubic"), wave(X_OUT), "velocity", REACH, upsample=2)
