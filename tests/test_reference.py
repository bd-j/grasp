"""Validate the NumPy reference implementation against closed-form results.

Inputs are sampled densely enough that the piecewise-linear interpolant of an
analytic function is within ~1e-10 of the function itself, so differences from
the closed forms measure the reference's own accuracy.
"""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from grasp import reference
from analytic import (gaussian_line, gaussian_line_gaussian, gaussian_line_tophat,
                      step_gaussian, rotation_profile, gaussian_line_rotation,
                      gaussian_line_macroturbulence, gaussian_line_moffat,
                      gaussian_line_gauss_hermite)

# dense input grid (spacing 2.5e-4) and a set of output points well inside it
X = np.linspace(-20.0, 20.0, 160_001)
X_OUT = np.linspace(-5.0, 5.0, 101)
LINE = dict(x0=0.3, sigma_line=1.0, depth=0.6)


def line_input():
    """Densely sampled Gaussian absorption line."""
    return gaussian_line(X, LINE["x0"], LINE["sigma_line"], LINE["depth"])


@pytest.mark.parametrize("sigma", [0.3, 1.0, 1.5])
def test_gaussian_line_gaussian(sigma):
    """Gaussian line smoothed by a Gaussian kernel."""
    out = reference.convolve(X, line_input(), X_OUT, "gaussian", sigma)
    truth = gaussian_line_gaussian(X_OUT, **LINE, sigma_kernel=sigma)
    assert np.max(np.abs(out - truth)) < 1e-8


def test_variable_width_gaussian():
    """Output-centered kernel: each output sees a Gaussian of its own width."""
    sigma = 0.5 + 0.1 * (X_OUT + 5)
    out = reference.convolve(X, line_input(), X_OUT, "gaussian", sigma)
    truth = gaussian_line_gaussian(X_OUT, **LINE, sigma_kernel=sigma)
    assert np.max(np.abs(out - truth)) < 1e-8


@pytest.mark.parametrize("width", [0.2, 1.0, 3.0])
def test_gaussian_line_tophat(width):
    """Gaussian line averaged over a top-hat."""
    out = reference.convolve(X, line_input(), X_OUT, "tophat", width)
    truth = gaussian_line_tophat(X_OUT, **LINE, width=width)
    assert np.max(np.abs(out - truth)) < 1e-8


def test_step_gaussian():
    """A step smoothed by a Gaussian is an error function.

    The step lies midway between two samples, so its interpolant is a narrow
    symmetric ramp whose effect is second order in the sample spacing.
    """
    x0 = 0.5 * (X[80_000] + X[80_001])
    f = (X > x0).astype(float)
    out = reference.convolve(X, f, X_OUT, "gaussian", 0.7)
    assert np.max(np.abs(out - step_gaussian(X_OUT, x0, 0.7))) < 1e-8


@pytest.mark.parametrize("epsilon", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("half_width", [0.5, 2.0])
def test_gaussian_line_rotation(epsilon, half_width):
    """Gaussian line smoothed by the rotation kernel, against adaptive quadrature."""
    x_out = X_OUT[::10]
    out = reference.convolve(X, line_input(), x_out, "rotation", half_width,
                             epsilon=epsilon)
    truth = gaussian_line_rotation(x_out, **LINE, half_width=half_width, epsilon=epsilon)
    assert np.max(np.abs(out - truth)) < 1e-8


@pytest.mark.parametrize("epsilon", [0.0, 0.6, 1.0])
def test_rotation_profile(epsilon):
    """A narrow line broadened by rotation takes the shape of the rotation profile.

    The line is narrow (sigma = 1e-3 of the half-width) and has unit area, so
    the result approaches the profile itself. The line's own width adds a
    correction of about sigma^2 G''/2, which grows toward the profile edges
    where G'' diverges, so the comparison stays within |u| < 0.8 (the exact
    check is `test_gaussian_line_rotation`).
    """
    half_width, sigma_line = 2.0, 2e-3
    depth = 1 / (np.sqrt(2 * np.pi) * sigma_line)    # unit-area line
    f = 1 - gaussian_line(X, 0.0, sigma_line, depth)  # emission line, zero continuum
    t = np.linspace(-0.8, 0.8, 33) * half_width
    out = reference.convolve(X, f, t, "rotation", half_width, epsilon=epsilon)
    assert np.allclose(out, rotation_profile(t, half_width, epsilon), rtol=1e-5)


@pytest.mark.parametrize("zeta", [0.5, 2.0])
def test_gaussian_line_macroturbulence(zeta):
    """Gaussian line smoothed by RT macroturbulence, against a disk average of Gaussians."""
    x_out = X_OUT[::10]
    out = reference.convolve(X, line_input(), x_out, "macroturbulence", zeta)
    truth = gaussian_line_macroturbulence(x_out, **LINE, zeta=zeta)
    assert np.max(np.abs(out - truth)) < 1e-8


@pytest.mark.parametrize("beta", [1.52, 3.0])
def test_gaussian_line_moffat(beta):
    """Gaussian line smoothed by a truncated Moffat, against adaptive quadrature."""
    shape = dict(fwhm=0.8, beta=beta, cutoff=6.0)
    x_out = X_OUT[::10]
    out = reference.convolve(X, line_input(), x_out, "moffat", shape["fwhm"],
                             beta=beta, cutoff=shape["cutoff"])
    truth = gaussian_line_moffat(x_out, **LINE, **shape)
    assert np.max(np.abs(out - truth)) < 1e-8


@pytest.mark.parametrize("h3, h4", [(0.1, -0.05), (-0.2, 0.15)])
def test_gaussian_line_gauss_hermite(h3, h4):
    """Gaussian line smoothed by the Gauss-Hermite series, against its closed form.

    The reference correlates, ``∫ f(x + t) K(t) dt``, so the convolution with
    h₃ is the reference given −h₃ (the series' mirror image).
    """
    out = reference.convolve(X, line_input(), X_OUT, "gausshermite", 0.8, h3=-h3, h4=h4)
    truth = gaussian_line_gauss_hermite(X_OUT, **LINE, sigma=0.8, h3=h3, h4=h4)
    assert np.max(np.abs(out - truth)) < 1e-8


def test_sinc2_moments():
    """The sinc² kernel's antiderivatives, in closed form with Si and Ci, against quadrature.

    ``∫ K`` and ``∫ t K`` over intervals on either side of zero and across
    it, as `convolve` takes their differences. Measured: within 1.1e-16.
    """
    delta = 1.3
    K = lambda t: np.sinc(t / delta)**2 / delta
    for a, b in ((-7.3, -2.1), (-0.4, 0.0), (0.0, 0.25), (-1.9, 3.7), (2.0, 41.0)):
        m0, m1 = reference._moments(np.array([a, b]), "sinc2", delta)
        assert np.diff(m0)[0] == pytest.approx(quad(K, a, b, limit=400, epsabs=1e-16)[0],
                                               abs=1e-15)
        assert np.diff(m1)[0] == pytest.approx(
            quad(lambda t: t * K(t), a, b, limit=400, epsabs=1e-16)[0], abs=1e-15)


def test_gaussian_line_sinc2():
    """A Gaussian line smoothed by the whole sinc², against the inverse transform of its product.

    The reference integrates sinc² over ``|t| ≤ cutoff`` only, so it smooths
    the line's residual from the unit continuum, which is zero well within
    the cutoff (13 σ of the line from every output); the continuum maps to
    itself. The truth is ``1 − d σ √(2π) 2∫₀^{1/δ} (1 − νδ) exp(−2π²σ²ν²)
    cos(2πν(x − x₀)) dν``, the line's transform times the triangle,
    inverted over the band. Measured: within 2.2e-9, the piecewise-linear
    interpolant's own error, as for the other kernels.
    """
    delta = 0.8
    x_out = X_OUT[::10]
    out = 1 + reference.convolve(X, line_input() - 1, x_out, "sinc2", delta, cutoff=15.0)
    s, d, x0 = LINE["sigma_line"], LINE["depth"], LINE["x0"]
    band = lambda nu: (1 - nu * delta) * np.exp(-2 * (np.pi * s * nu)**2)
    truth = 1 - d * s * np.sqrt(2 * np.pi) * np.array([
        2 * quad(band, 0, 1 / delta, weight="cos", wvar=2 * np.pi * (x - x0), epsabs=1e-15)[0]
        for x in x_out])
    assert np.max(np.abs(out - truth)) < 1e-8


def test_lorentzian_moments():
    """The Lorentzian's antiderivatives, arctan and log, against quadrature.

    ``∫ K`` and ``∫ t K`` over intervals on either side of zero and across
    it. Measured: within 1.3e-15.
    """
    gamma = 1.3
    K = lambda t: gamma / (np.pi * (t**2 + gamma**2))
    for a, b in ((-7.3, -2.1), (-0.4, 0.0), (0.0, 0.25), (-1.9, 3.7), (2.0, 41.0)):
        m0, m1 = reference._moments(np.array([a, b]), "lorentzian", gamma)
        assert np.diff(m0)[0] == pytest.approx(quad(K, a, b, epsabs=1e-16)[0], abs=1e-14)
        assert np.diff(m1)[0] == pytest.approx(quad(lambda t: t * K(t), a, b, epsabs=1e-16)[0],
                                               abs=1e-14)


def test_gaussian_line_lorentzian():
    """A Gaussian line smoothed by the whole Lorentzian is a Voigt line, against SciPy's ``voigt_profile``.

    As for sinc², the reference smooths the line's residual from the unit
    continuum, zero well within the cutoff. The truth is
    ``1 − d σ √(2π) V(x − x₀; σ, γ)``. Measured: within 1.5e-9, the
    piecewise-linear interpolant's own error.
    """
    from scipy.special import voigt_profile

    gamma = 0.4
    x_out = X_OUT[::10]
    out = 1 + reference.convolve(X, line_input() - 1, x_out, "lorentzian", gamma, cutoff=15.0)
    s, d, x0 = LINE["sigma_line"], LINE["depth"], LINE["x0"]
    truth = 1 - d * s * np.sqrt(2 * np.pi) * voigt_profile(x_out - x0, s, gamma)
    assert np.max(np.abs(out - truth)) < 1e-8


def test_gauss_hermite_shifts_lines():
    """The series maps a straight line to itself shifted by its mean (the reference correlating, by −μ)."""
    f = 2.0 + 0.3 * X
    out = reference.convolve(X, f, X_OUT, "gausshermite", 0.8, h3=0.15, h4=-0.1)
    mean = np.sqrt(3) * 0.8 * 0.15 / (1 - np.sqrt(6) / 4 * 0.1)
    assert np.max(np.abs(out - (2.0 + 0.3 * (X_OUT + mean)))) < 5e-12


@pytest.mark.parametrize("kernel, width, shape", [("gaussian", 0.8, {}),
                                                  ("tophat", 2.5, {}),
                                                  ("rotation", 1.7, dict(epsilon=0.0)),
                                                  ("rotation", 1.7, dict(epsilon=0.6)),
                                                  ("rotation", 1.7, dict(epsilon=1.0)),
                                                  ("macroturbulence", 1.7, {}),
                                                  ("moffat", 0.8, dict(beta=1.52, cutoff=6.0))])
def test_linear_preserved(kernel, width, shape):
    """Symmetric unit-area kernels reproduce constants and straight lines exactly."""
    f = 2.0 + 0.3 * X
    out = reference.convolve(X, f, X_OUT, kernel, width, **shape)
    assert np.max(np.abs(out - (2.0 + 0.3 * X_OUT))) < 1e-12


def test_exponential_gaussian():
    """exp(x) smoothed by a Gaussian of dispersion s is exp(x + s^2/2).

    In ``x = ln λ`` this is a straight line in λ smoothed in velocity, which
    rises by the factor exp(s^2/2). The piecewise-linear interpolant of exp(x)
    itself sits above exp(x) by h^2/12 = 5.2e-9 on average, so that sets the
    tolerance.
    """
    s = 0.5
    h = X[1] - X[0]
    out = reference.convolve(X, np.exp(X), X_OUT, "gaussian", s)
    assert np.allclose(out, np.exp(X_OUT + s**2 / 2), rtol=1.1 * h**2 / 12, atol=0)


def test_nan_beyond_input():
    """Outputs whose kernel support leaves the input range are NaN, others are not."""
    x_out = np.array([-14.0, 0.0, 14.0])
    out = reference.convolve(X, np.ones_like(X), x_out, "gaussian", 1.0)
    assert np.isnan(out[0]) and np.isnan(out[2]) and np.isfinite(out[1])


def test_bad_arguments():
    """Unknown kernels, non-positive widths and missing epsilon raise."""
    f = np.ones_like(X)
    with pytest.raises(ValueError):
        reference.convolve(X, f, X_OUT, "boxcar", 1.0)
    with pytest.raises(ValueError):
        reference.convolve(X, f, X_OUT, "gaussian", 0.0)
    with pytest.raises(ValueError):
        reference.convolve(X, f, X_OUT, "rotation", 1.0)
    with pytest.raises(ValueError):
        reference.convolve(X, f, X_OUT, "moffat", 1.0, beta=1.5)


def test_pixel_average_polynomial():
    """8-node Gauss-Legendre quadrature is exact for polynomials up to degree 15."""
    edges = np.array([0.0, 0.3, 1.0, 2.5])
    poly = np.polynomial.Polynomial(np.arange(1.0, 17.0) / 10)
    integral = poly.integ()
    truth = np.diff(integral(edges)) / np.diff(edges)
    out = reference.pixel_average(poly, edges)
    assert np.allclose(out, truth, rtol=1e-13, atol=0)


@pytest.mark.parametrize("n_sub", [1, 3])
def test_pixel_average_line(n_sub):
    """Pixel averages of a Gaussian line match the top-hat closed form."""
    width = 0.4
    centers = np.arange(-3.0, 3.0, width) + width / 2
    edges = np.append(centers - width / 2, centers[-1] + width / 2)
    func = lambda x: gaussian_line(x, LINE["x0"], LINE["sigma_line"], LINE["depth"])
    out = reference.pixel_average(func, edges, n_sub=n_sub)
    truth = gaussian_line_tophat(centers, **LINE, width=width)
    assert np.max(np.abs(out - truth)) < 1e-12


# --- band-limited reading -----------------------------------------------------

# coarse uniform samples (h = 0.7), for the band-limited reading
XC = -200.0 + 0.7 * np.arange(600)


def test_bandlimited_reading():
    """Band-limited signals are read to < 2e-7 between samples, and constants exactly.

    Six cosines at random frequencies up to 0.4 cycles per sample: the
    windowed sinc's response there is within 5e-8 of 1 (measured 8.8e-8 for
    the sum). The fine grid starts SINC_HALF samples in, where the window
    first lies inside the input.
    """
    rng = np.random.default_rng(0)
    nus, phases = rng.uniform(0, 0.4 / 0.7, 6), rng.uniform(0, 2 * np.pi, 6)
    signal = lambda x: sum(np.cos(2 * np.pi * n * x + p) for n, p in zip(nus, phases))
    x_fine, f_fine = reference.bandlimited(XC, signal(XC), 16)
    assert x_fine[0] == XC[reference.SINC_HALF]
    assert x_fine[1] - x_fine[0] == pytest.approx(0.7 / 16)
    assert np.max(np.abs(f_fine - signal(x_fine))) < 2e-7
    _, f_const = reference.bandlimited(XC, np.full(XC.size, 3.0), 8)
    assert np.max(np.abs(f_const - 3.0)) < 1e-14


def test_bandlimited_line_smoothing():
    """A Gaussian line at 3 px/FWHM, read as band-limited and smoothed, matches the closed form.

    Integrating the fine grid piecewise-linearly blurs it by (h/64)²/6,
    which lowers the smoothed line's peak by d (h/64)²/(12σ_t²) = 1.82e-6,
    for its smoothed depth d. Measured: 1.82e-6; the reading itself adds
    nothing visible.
    """
    sigma_line, sigma = 3 * 0.7 / 2.3548, 1.6 * 0.7
    f = gaussian_line(XC, 10.33, sigma_line, 0.6)
    x_fine, f_fine = reference.bandlimited(XC, f, 64)
    x_out = 10.33 + np.linspace(-8.0, 8.0, 161)
    out = reference.convolve(x_fine, f_fine, x_out, "gaussian", sigma)
    truth = gaussian_line_gaussian(x_out, 10.33, sigma_line, 0.6, sigma)
    sigma_t = np.hypot(sigma_line, sigma)
    blur = 0.6 * sigma_line / sigma_t * (0.7 / 64)**2 / (12 * sigma_t**2)
    assert np.max(np.abs(out - truth)) < 1.5 * blur


def test_bandlimited_strictness():
    """The band-limited reading refuses non-uniform or too-short inputs."""
    with pytest.raises(ValueError, match="uniformly spaced"):
        reference.bandlimited(XC + 0.01 * np.sin(XC), np.ones(XC.size), 4)
    with pytest.raises(ValueError, match="more than"):
        reference.bandlimited(XC[:100], np.ones(100), 4)


# --- constant and cubic readings ------------------------------------------------

def test_constant_reading():
    """The constant reading smoothed by a Gaussian is Σ f_i [Φ((b_i − x)/σ) − Φ((a_i − x)/σ)].

    Pixels between edges a_i and b_i, of random widths 0.2 to 0.6, with
    random values f_i; Φ is the normal CDF. The reference stops at NSIGMA
    dispersions, and the sum here takes every pixel. Measured: 6.7e-16
    (σ = 0.3) and 1.3e-15 (σ = 1.5).
    """
    rng = np.random.default_rng(3)
    edges = np.cumsum(rng.uniform(0.2, 0.6, 400))
    edges -= edges[200]
    f = 1 + rng.normal(0, 0.3, 399)
    x_out = np.linspace(-20.0, 20.0, 41)
    for sigma in (0.3, 1.5):
        out = reference.convolve(edges, f, x_out, "gaussian", sigma, reading="constant")
        cdf = ndtr((edges[None, :] - x_out[:, None]) / sigma)
        truth = np.sum(f * np.diff(cdf, axis=1), axis=1)
        assert np.max(np.abs(out - truth)) < 1e-14
    with pytest.raises(ValueError, match="one more edge"):
        reference.convolve(edges, np.append(f, 1.0), x_out, "gaussian", 1.0, reading="constant")


def test_cubic_reading():
    """The cubic reading is the natural cubic spline, and smoothing it converges as factor⁻².

    Unevenly spaced samples (0.5 to 0.9 apart) of a Gaussian line. The fine
    grid holds every sample, and the reading there is scipy's natural
    spline. `convolve` integrates the fine grid piecewise-linearly, which
    blurs it by a variance (h/factor)²/6, so each doubling of the factor
    divides the error by 4. Against adaptive quadrature of the spline times
    a Gaussian: 8.3e-5, 2.1e-5, 5.2e-6 and 1.3e-6 at factors 8 to 64,
    ratios 3.9995, 3.9999 and 4.0000 (the Richardson limit of factors 64
    and 128 is within 3.9e-12 of the quadrature).
    """
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.uniform(0.5, 0.9, 200))
    x -= x[100]
    f = gaussian_line(x, LINE["x0"], LINE["sigma_line"], LINE["depth"])
    spline = CubicSpline(x, f, bc_type="natural")
    x_fine, f_fine = reference.cubic(x, f, 8)
    assert x_fine.size == 8 * (x.size - 1) + 1 and np.array_equal(x_fine[::8], x)
    assert np.allclose(np.diff(x_fine).reshape(-1, 8), np.diff(x)[:, None] / 8,
                       rtol=1e-12, atol=0)
    assert np.array_equal(f_fine, spline(x_fine)) and np.allclose(f_fine[::8], f, rtol=1e-14, atol=0)

    # the spline smoothed by a Gaussian, by adaptive quadrature between the samples
    sigma = 1.1
    x_out = np.linspace(-5.0, 5.0, 21)
    truth = np.zeros(x_out.size)
    for j, xo in enumerate(x_out):
        lo, hi = xo - reference.NSIGMA * sigma, xo + reference.NSIGMA * sigma
        integrand = lambda t: spline(t) * np.exp(-0.5 * ((t - xo) / sigma)**2)
        truth[j] = quad(integrand, lo, hi, points=x[(x > lo) & (x < hi)], limit=500,
                        epsabs=1e-14, epsrel=1e-13)[0] / (np.sqrt(2 * np.pi) * sigma)
    errors = []
    for factor in (8, 16, 32, 64):
        out = reference.convolve(*reference.cubic(x, f, factor), x_out, "gaussian", sigma)
        errors.append(np.max(np.abs(out - truth)))
    assert errors[-1] < 2e-6
    assert np.allclose(np.array(errors[:-1]) / errors[1:], 4.0, rtol=0.01)
