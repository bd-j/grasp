"""Closed-form smoothing results used as truth in the tests.

All functions work in a generic coordinate ``x`` (λ for wavelength kernels,
``ln λ`` for velocity kernels). Lines are absorption lines on a unit
continuum, ``1 - depth * exp(-(x - x0)^2 / (2 sigma^2))``, except in
`line_forest`, whose lines can be absorption or emission.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import erf, ndtr

__all__ = ["gaussian_line", "gaussian_line_gaussian", "gaussian_line_tophat",
           "gaussian_line_slit", "step_gaussian", "rotation_profile", "gaussian_line_rotation",
           "macroturbulence_profile", "gaussian_line_macroturbulence", "moffat_profile", "gaussian_line_moffat", "line_forest",
           "interpolation_bound"]


def gaussian_line(x, x0, sigma, depth):
    """Gaussian absorption line on a unit continuum."""
    return 1 - depth * np.exp(-0.5 * ((x - x0) / sigma)**2)


def gaussian_line_gaussian(x, x0, sigma_line, depth, sigma_kernel):
    """Gaussian line smoothed by a Gaussian: widths add in quadrature, area is kept."""
    sigma_tot = np.hypot(sigma_line, sigma_kernel)
    return gaussian_line(x, x0, sigma_tot, depth * sigma_line / sigma_tot)


def gaussian_line_gauss_hermite(x, x0, sigma_line, depth, sigma, h3, h4):
    """Gaussian line smoothed by the Gauss-Hermite series (`grasp.kernels.gauss_hermite_profile`).

    The series' transform is a polynomial in ν times a Gaussian, so the line
    becomes its area times derivatives of the Gaussian N of dispersion
    ``S = hypot(σ_line, σ)``:
    ``γ [N − h₃ (2σ³N‴ + 3σN′)/√3 + h₄ (4σ⁴N⁗ + 12σ²N″ + 3N)/√24]``.
    """
    s = np.hypot(sigma_line, sigma)
    u = np.asarray(x) - x0
    n = np.exp(-0.5 * (u / s)**2) / (s * np.sqrt(2 * np.pi))
    d1 = -u / s**2 * n
    d2 = (u**2 / s**4 - 1 / s**2) * n
    d3 = (-u**3 / s**6 + 3 * u / s**4) * n
    d4 = (u**4 / s**8 - 6 * u**2 / s**6 + 3 / s**4) * n
    gamma = 1 / (1 + np.sqrt(6) / 4 * h4)
    profile = gamma * (n - h3 * (2 * sigma**3 * d3 + 3 * sigma * d1) / np.sqrt(3)
                       + h4 * (4 * sigma**4 * d4 + 12 * sigma**2 * d2 + 3 * n) / np.sqrt(24))
    return 1 - depth * sigma_line * np.sqrt(2 * np.pi) * profile


def gaussian_line_tophat(x, x0, sigma_line, depth, width):
    """Gaussian line averaged over a top-hat of full width ``width``."""
    a = (x - x0 + width / 2) / (np.sqrt(2) * sigma_line)
    b = (x - x0 - width / 2) / (np.sqrt(2) * sigma_line)
    area = sigma_line * np.sqrt(np.pi / 2) * (erf(a) - erf(b))
    return 1 - depth * area / width


def gaussian_line_slit(x, x0, sigma_line, depth, sigma, half_width, offset):
    """Gaussian line smoothed by Gaussian seeing clipped by a slit (`grasp.kernels.slit_profile`).

    The kernel is the Gaussian of dispersion σ centered on ``s = offset``,
    kept for ``|t| ≤ a``, over its area A. At an offset ``u = x − x0`` from
    the line, the product of the kernel's Gaussian and the line's is the
    Gaussian of dispersion ``S = hypot(σ_line, σ)`` at ``u − s``, times a
    Gaussian in t of mean ``m = (s σ_line² + u σ²)/S²`` and dispersion
    ``σ σ_line / S``, which the slit clips like the kernel.
    """
    u = np.asarray(x) - x0
    s2 = sigma_line**2 + sigma**2
    m = (offset * sigma_line**2 + u * sigma**2) / s2
    sc = sigma * sigma_line / np.sqrt(s2)
    kept = ndtr((half_width - m) / sc) - ndtr((-half_width - m) / sc)
    area = ndtr((half_width - offset) / sigma) - ndtr((-half_width - offset) / sigma)
    n = np.exp(-0.5 * (u - offset)**2 / s2) / np.sqrt(2 * np.pi * s2)
    return 1 - depth * sigma_line * np.sqrt(2 * np.pi) * n * kept / area


def step_gaussian(x, x0, sigma):
    """Unit step at ``x0`` (0 below, 1 above) smoothed by a Gaussian."""
    return ndtr((x - x0) / sigma)


def rotation_profile(t, half_width, epsilon):
    """Gray's rotational broadening profile with linear limb darkening.

    Normalized to unit area in ``t``; zero for ``|t| > half_width``.
    """
    u = np.clip(t / half_width, -1, 1)
    g = (2 * (1 - epsilon) * np.sqrt(1 - u**2) + 0.5 * np.pi * epsilon * (1 - u**2))
    return g / (np.pi * (1 - epsilon / 3) * half_width)


def gaussian_line_rotation(x, x0, sigma_line, depth, half_width, epsilon):
    """Gaussian line smoothed by the rotation kernel.

    There is no closed form, so this integrates the two analytic functions
    with adaptive quadrature. It is independent of the reference
    implementation, which works from sampled data.
    """
    kernel = lambda t: rotation_profile(t, half_width, epsilon)
    return _quad_smooth(x, x0, sigma_line, depth, kernel, half_width)


def macroturbulence_profile(t, zeta, component):
    """One component of Gray's radial-tangential macroturbulence, in Gray's form.

    The disk integral over the angle θ from disk center, by adaptive
    quadrature, with no limb darkening::

        radial:      2/(√π ζ) ∫ exp(-(t / (ζ cos θ))^2) sin θ dθ
        tangential:  2/(√π ζ) ∫ exp(-(t / (ζ sin θ))^2) cos θ dθ

    over 0 < θ < π/2. ``component`` is ``"radial"`` or ``"tangential"``.
    """
    match component:
        case "radial":
            proj, weight = np.cos, np.sin
        case "tangential":
            proj, weight = np.sin, np.cos

    def one(ti):
        integrand = lambda th: np.exp(-(ti / (zeta * proj(th)))**2) * weight(th)
        value, _ = quad(integrand, 0, np.pi / 2, epsabs=1e-15, epsrel=1e-13, limit=400)
        return 2 * value / (np.sqrt(np.pi) * zeta)

    return np.array([one(ti) for ti in np.atleast_1d(t)])


def gaussian_line_macroturbulence(x, x0, sigma_line, depth, zeta):
    """Gaussian line smoothed by Gray's radial-tangential macroturbulence.

    The kernel is a disk average of Gaussians ``exp(-(t/(ζμ))^2)``, of
    dispersion ``ζμ/√2``, with weight ``2μ dμ``. So the result is that average
    of `gaussian_line_gaussian`, by adaptive quadrature over μ. It is
    independent of the reference implementation's antiderivatives.
    """
    def one(xi):
        integrand = lambda mu: 2 * mu * gaussian_line_gaussian(
            xi, x0, sigma_line, depth, zeta * mu / np.sqrt(2))
        value, _ = quad(integrand, 0, 1, epsabs=1e-14, epsrel=1e-13, limit=200)
        return value
    return np.array([one(xi) for xi in np.atleast_1d(x)])


def moffat_profile(t, fwhm, beta, cutoff):
    """Moffat profile truncated at ``|t| = cutoff`` and normalized to unit area."""
    alpha = fwhm / (2 * np.sqrt(2**(1 / beta) - 1))
    norm, _ = quad(lambda s: (1 + (s / alpha)**2)**-beta, -cutoff, cutoff,
                   epsabs=1e-14, epsrel=1e-13, limit=200)
    return np.where(np.abs(t) <= cutoff, (1 + (t / alpha)**2)**-beta / norm, 0.0)


def gaussian_line_moffat(x, x0, sigma_line, depth, fwhm, beta, cutoff):
    """Gaussian line smoothed by a truncated Moffat, by adaptive quadrature."""
    kernel = lambda t: moffat_profile(t, fwhm, beta, cutoff)
    return _quad_smooth(x, x0, sigma_line, depth, kernel, cutoff)


def line_forest(x, centers, amplitudes, sigma_lines, sigma):
    """Gaussian lines on a unit continuum, smoothed to dispersion ``sigma``.

    Each line starts with dispersion ``sigma_lines`` and amplitude
    ``amplitudes[k]``: positive for emission, negative for absorption.
    Smoothing by a Gaussian keeps each line's area, so at dispersion
    ``sigma`` its amplitude is scaled by ``sigma_lines / sigma``.

    Parameters
    ----------
    x : ndarray
        Coordinates at which to evaluate the forest.
    centers, amplitudes : ndarray
        Line centers (units of ``x``) and amplitudes, one per line.
    sigma_lines : float
        Dispersion of every line before smoothing.
    sigma : float or ndarray
        Dispersion after smoothing, one value or one per ``x``; at least
        ``sigma_lines``.

    Returns
    -------
    flux : ndarray, shaped like ``x``
    """
    x = np.asarray(x, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), x.shape)
    flux = np.ones_like(x)
    for c, a in zip(centers, amplitudes):
        flux += a * sigma_lines / sigma * np.exp(-0.5 * ((x - c) / sigma)**2)
    return flux


def _quad_smooth(x, x0, sigma_line, depth, kernel, support):
    """Integrate a Gaussian line against ``kernel`` over ``|t| <= support``."""
    def one(xi):
        integrand = lambda t: gaussian_line(xi - t, x0, sigma_line, depth) * kernel(t)
        value, _ = quad(integrand, -support, support, epsabs=1e-14, epsrel=1e-13, limit=200)
        return value
    return np.array([one(xi) for xi in np.atleast_1d(x)])


def interpolation_bound(step, sigma, interpolation):
    """The output interpolation's error for a Gaussian of width ``sigma``, per unit depth.

    From a grid of step ``step`` (`fft.FFTPlan.fine_step`). Linear: the
    leading term, ``step² / (8σ²)``, which the worst outputs nearly reach.
    Cubic: the cubic spline's bound, ``(5/384) step⁴`` times the fourth
    derivative at the center, ``3/σ⁴`` (doc/methods.md). Band-limited: the
    Kaiser-Bessel interpolation's own error, about 1e-11, taken as 1e-10.
    """
    match interpolation:
        case "linear":
            return step**2 / (8 * sigma**2)
        case "cubic":
            return 5 / 128 * (step / sigma)**4
        case "bandlimited":
            return 1e-10
