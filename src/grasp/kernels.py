"""Smoothing kernels: real-space profiles and their Fourier transforms.

Every kernel has unit area. Profiles are functions of the offset ``t`` from
the kernel center, and transfer functions of the frequency ``nu`` in cycles
per unit of ``t``::

    H(ν) = ∫ K(t) exp(-2πiνt) dt,   H(0) = 1.

Offsets, widths and frequencies share units: km/s (and s/km) for velocity
kernels, where ``t = c Δln λ``; Å (and 1/Å) for wavelength kernels.

All functions are written in JAX and are differentiable in their width
parameters, including at zero width. See doc/kernels.md.
"""

import math

import jax.numpy as jnp
import jax.scipy.special as jss
import numpy as np

from grasp import readings

__all__ = ["gaussian_profile", "gaussian_transfer", "tophat_profile", "tophat_transfer",
           "rotation_profile", "rotation_transfer", "macroturbulence_profile",
           "macroturbulence_transfer", "gauss_hermite_profile", "gauss_hermite_transfer",
           "gauss_hermite_mean", "projected_circle_profile",
           "projected_circle_transfer", "fiber_transfer", "masked_fiber_profile",
           "masked_fiber_transfer", "slit_profile", "slit_transfer", "slit_mean",
           "slit_moffat_profile", "slit_moffat_transfer", "slit_moffat_mean",
           "exponential_disk_profile", "exponential_disk_transfer",
           "sinc2_profile", "sinc2_transfer", "projected_airy_profile",
           "projected_airy_transfer", "lorentzian_profile", "lorentzian_transfer",
           "voigt_profile", "generalized_gaussian_profile", "moffat_profile",
           "sampled_transfer",
           "FIBER_SIGMA_OVER_RADIUS", "FIBER_FWHM_OVER_RADIUS", "SINC2_FWHM_OVER_DELTA",
           "PROJECTED_AIRY_FWHM_OVER_DELTA"]

# trapezoid nodes for Bessel's integral in `_j1`
_THETA = 2 * np.pi * np.arange(64) / 64

# nodes and weights of ∫₀^∞ f(w) dw by the trapezoid rule in τ, w = exp((π/2) sinh τ),
# for `exponential_disk_profile`: step 0.05 over |τ| ≤ 4 (161 nodes)
_DISK_TAU = np.linspace(-4.0, 4.0, 161)
_DISK_W = np.exp(0.5 * np.pi * np.sinh(_DISK_TAU))
_DISK_C = 0.05 * _DISK_W * 0.5 * np.pi * np.cosh(_DISK_TAU)


def gaussian_profile(t, sigma):
    """Gaussian of dispersion ``sigma``.

    Parameters
    ----------
    t : array
        Offsets from the center.
    sigma : float
        Dispersion, in the units of ``t``.

    Returns
    -------
    K : array
    """
    return jnp.exp(-0.5 * (t / sigma)**2) / (sigma * jnp.sqrt(2 * jnp.pi))


def gaussian_transfer(nu, sigma):
    """Fourier transform of `gaussian_profile`: ``exp(-2 π² σ² ν²)``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    sigma : float
        Dispersion; zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    return jnp.exp(-2 * (jnp.pi * sigma * nu)**2)


def tophat_profile(t, width):
    """Top-hat of full width ``width``: ``1/width`` for ``|t| < width/2``.

    Parameters
    ----------
    t : array
        Offsets from the center.
    width : float
        Full width, in the units of ``t``.

    Returns
    -------
    K : array
    """
    return jnp.where(jnp.abs(t) < width / 2, 1 / width, 0.0)


def tophat_transfer(nu, width):
    """Fourier transform of `tophat_profile`: ``sinc(ν width)``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    width : float
        Full width; zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    return jnp.sinc(nu * width)


def _rotation_coefficients(epsilon):
    """Weights of the sqrt(1-u^2) and (1-u^2) terms of Gray's profile, per unit u."""
    c1 = 2 * (1 - epsilon) / (jnp.pi * (1 - epsilon / 3))
    c2 = epsilon / (2 * (1 - epsilon / 3))
    return c1, c2


def rotation_profile(t, vsini, epsilon):
    """Gray's rotational broadening profile with linear limb darkening.

    Parameters
    ----------
    t : array
        Velocity offsets from the center (km/s).
    vsini : float
        Projected rotational velocity (km/s), the half-width of the profile.
    epsilon : float
        Linear limb-darkening coefficient, 0 to 1.

    Returns
    -------
    K : array
        Zero for ``|t| > vsini``.
    """
    c1, c2 = _rotation_coefficients(epsilon)
    u2 = jnp.minimum((t / vsini)**2, 1.0)
    return (c1 * jnp.sqrt(1 - u2) + c2 * (1 - u2)) / vsini


def rotation_transfer(nu, vsini, epsilon):
    """Fourier transform of `rotation_profile`.

    With ``u = 2π ν vsini``::

        H = c1 π J1(u)/u + c2 4 (sin u - u cos u)/u³

    where ``c1`` and ``c2`` are the profile's weights. Near ``u = 0`` both
    terms are evaluated from their Taylor series, so ``H`` and its gradients
    are finite for any ``vsini >= 0``.

    Parameters
    ----------
    nu : array
        Frequencies (s/km).
    vsini : float
        Projected rotational velocity (km/s); zero gives ``H = 1``.
    epsilon : float
        Linear limb-darkening coefficient, 0 to 1.

    Returns
    -------
    H : array
    """
    c1, c2 = _rotation_coefficients(epsilon)
    u = 2 * jnp.pi * jnp.abs(nu) * vsini

    # J1(u)/u and (sin u - u cos u)/u^3, from series below u = 0.1 (error ~1e-12)
    small = u < 0.1
    us = jnp.where(small, 1.0, u)
    u2 = u**2
    j1_over_u = jnp.where(small, 0.5 - u2 / 16 + u2**2 / 384 - u2**3 / 18432,
                          _j1(us) / us)
    sph = jnp.where(small, 1 / 3 - u2 / 30 + u2**2 / 840 - u2**3 / 45360,
                    (jnp.sin(us) - us * jnp.cos(us)) / us**3)
    return c1 * jnp.pi * j1_over_u + c2 * 4 * sph


def macroturbulence_profile(t, zeta):
    """Gray's radial-tangential macroturbulence profile, integrated over the disk.

    Gray (2005, §17.4): parts of the surface move radially and the rest
    tangentially, with speeds distributed as ``exp(-(v/ζ)^2)``. At ``μ = cos θ``
    from disk center they project onto the line of sight as Gaussians of width
    ``ζ μ`` (radial) and ``ζ sqrt(1 - μ^2)`` (tangential). Without limb
    darkening both integrate over the disk to the same profile. With
    ``a = |t|/ζ``::

        K = 2 (exp(-a^2) - sqrt(π) a erfc(a)) / (sqrt(π) ζ)

    It has a cusp at ``t = 0`` and an rms width of ``ζ/2``. Gray's model with
    area fractions ``A_R + A_T = 1`` and separate ``ζ_R``, ``ζ_T`` is
    ``A_R K(t; ζ_R) + A_T K(t; ζ_T)``.

    Parameters
    ----------
    t : array
        Velocity offsets from the center (km/s).
    zeta : float
        Gray's ζ_RT (km/s), the most probable speed of each component.

    Returns
    -------
    K : array
    """
    a = jnp.abs(t) / zeta
    return (2 * (jnp.exp(-a**2) - jnp.sqrt(jnp.pi) * a * jss.erfc(a))
            / (jnp.sqrt(jnp.pi) * zeta))


def macroturbulence_transfer(nu, zeta):
    """Fourier transform of `macroturbulence_profile`.

    The profile is a disk average of Gaussians of width ``ζ μ`` with weight
    ``2μ dμ``, so with ``b = π ζ ν``::

        H = ∫_0^1 2μ exp(-b^2 μ^2) dμ = (1 - exp(-b^2)) / b^2

    It decays as ``b^-2``. Below ``b^2 = 0.1`` it is evaluated from its Taylor
    series, so ``H`` and its gradients are finite for any ``zeta >= 0``.

    Parameters
    ----------
    nu : array
        Frequencies (s/km).
    zeta : float
        Gray's ζ_RT (km/s); zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    x = (jnp.pi * zeta * nu)**2

    # Σ (-x)^k / (k+1)! below x = 0.1 (error < 1e-17); the double `where`
    # keeps both branches finite, so their gradients are too
    small = x < 0.1
    xs = jnp.where(small, x, 0.0)
    xl = jnp.where(small, 1.0, x)
    series = sum((-xs)**k / math.factorial(k + 1) for k in range(10))
    return jnp.where(small, series, -jnp.expm1(-xl) / xl)


def _hermite(w):
    """The Hermite polynomials ``H₃`` and ``H₄`` of van der Marel & Franx (1993, eq. A5).

    ``H_m = H_m^phys / √(2^m m!)``, orthogonal under ``α²(w)``.
    """
    return (2 * w**3 - 3 * w) / np.sqrt(3), (4 * w**4 - 12 * w**2 + 3) / np.sqrt(24)


def _gauss_hermite_gamma(h4):
    """The normalization ``γ`` that gives the series unit area: ``1/(1 + (√6/4) h₄)``."""
    return 1 / (1 + np.sqrt(6) / 4 * h4)


def gauss_hermite_profile(t, sigma, h3, h4):
    """Gauss-Hermite series with h₃ and h₄, of unit area (van der Marel & Franx 1993).

    ``K(t) = γ α(w) [1 + h₃ H₃(w) + h₄ H₄(w)] / σ``, with ``w = t/σ``, ``α``
    the unit Gaussian, ``H₃ = (2w³ − 3w)/√3``, ``H₄ = (4w⁴ − 12w² + 3)/√24``,
    and ``γ = 1/(1 + (√6/4) h₄)``. h₃ > 0 puts the tail toward positive t;
    the mean is `gauss_hermite_mean`. The wings can be negative.

    Parameters
    ----------
    t : array
        Offsets from the kernel's center (the V of the series is 0).
    sigma : float
        Dispersion of the Gaussian term.
    h3, h4 : float
        Coefficients of the antisymmetric and symmetric terms.

    Returns
    -------
    K : array
    """
    w = t / sigma
    H3, H4 = _hermite(w)
    alpha = jnp.exp(-0.5 * w**2) / jnp.sqrt(2 * jnp.pi)
    return _gauss_hermite_gamma(h4) * alpha * (1 + h3 * H3 + h4 * H4) / sigma


def _gauss_hermite_series(nu, sigma, h3, h4):
    """`gauss_hermite_transfer` divided by `gaussian_transfer`: ``γ [1 + i h₃ H₃(k) + h₄ H₄(k)]``."""
    H3, H4 = _hermite(2 * jnp.pi * sigma * nu)
    return _gauss_hermite_gamma(h4) * (1 + 1j * h3 * H3 + h4 * H4)


def gauss_hermite_transfer(nu, sigma, h3, h4):
    """Fourier transform of `gauss_hermite_profile`.

    Each term of the series transforms into itself (van der Marel & Franx
    1993, eq. A7), so with ``k = 2πσν``::

        H(ν) = γ exp(−k²/2) [1 + (−i)³ h₃ H₃(k) + (−i)⁴ h₄ H₄(k)]
             = γ exp(−k²/2) [1 + i h₃ H₃(k) + h₄ H₄(k)]

    Complex, as the kernel is asymmetric when h₃ ≠ 0. ``H(0) = 1`` for any
    h₃ and h₄, and at σ = 0, with finite gradients.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of the width.
    sigma, h3, h4 : float
        As for `gauss_hermite_profile`.

    Returns
    -------
    H : complex array
    """
    return gaussian_transfer(nu, sigma) * _gauss_hermite_series(nu, sigma, h3, h4)


def gauss_hermite_mean(sigma, h3, h4):
    """Mean of `gauss_hermite_profile`: ``√3 σ h₃ γ`` (van der Marel & Franx 1993, eq. 18).

    A plan's line restoration needs it (`fft.FFTPlan`, ``mean=``).

    Parameters
    ----------
    sigma, h3, h4 : float
        As for `gauss_hermite_profile`.

    Returns
    -------
    mean : float
    """
    return np.sqrt(3) * sigma * h3 * _gauss_hermite_gamma(h4)


def projected_circle_profile(t, radius):
    """Projection of a uniformly illuminated disk: the image of a fiber face.

    ``K = 2 sqrt(1 - (t/radius)^2) / (π radius)``, a half-ellipse. It is the
    ε = 0 rotation profile with ``vsini = radius``. Robertson (2017)
    convolves it with a Gaussian to model fiber-fed spectrographs; that is a
    product of transfer functions here.

    Parameters
    ----------
    t : array
        Offsets from the center.
    radius : float
        Radius of the projected fiber image, in the units of ``t``.

    Returns
    -------
    K : array
    """
    return rotation_profile(t, radius, 0.0)


def projected_circle_transfer(nu, radius):
    """Fourier transform of `projected_circle_profile`: ``2 J1(u)/u``, ``u = 2πν radius``."""
    return rotation_transfer(nu, radius, 0.0)


# Robertson (2017)'s fiber LSF is the projected circle convolved with "the
# Gaussian that produces the minimum final FWHM". Solving numerically, that is
# σ = 0.23972 r, giving FWHM = 1.64453 r (a bare half-ellipse has FWHM √3 r).
# Robertson (2013, §6), which defines the profile, gives the same to his four
# digits: a blur of FWHM 0.3259 and a final FWHM of 0.9494, per unit-FWHM circle.
FIBER_SIGMA_OVER_RADIUS = 0.23972
FIBER_FWHM_OVER_RADIUS = 1.64453


def fiber_transfer(nu, fwhm):
    """Fiber-fed spectrograph LSF of Robertson (2017), with total width ``fwhm``.

    A projected circle (the fiber image, radius ``r``) convolved with the
    Gaussian of dispersion ``0.23972 r``, which minimizes the result's FWHM
    (``1.64453 r``). The transform is ``2 J1(u)/u · exp(-2π²σ²ν²)``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of the width.
    fwhm : float
        FWHM of the LSF.

    Returns
    -------
    H : array
    """
    radius = fwhm / FIBER_FWHM_OVER_RADIUS
    return (projected_circle_transfer(nu, radius)
            * gaussian_transfer(nu, FIBER_SIGMA_OVER_RADIUS * radius))


def _legendre(lo, hi, n_nodes):
    """Gauss-Legendre nodes and weights on ``[lo, hi]``, along a new last axis.

    ``lo`` and ``hi`` broadcast, so each interval of an array of them gets its
    own ``n_nodes`` nodes (static); ``Σ w f(x)`` is then ``∫ f`` over each.
    """
    g, w = np.polynomial.legendre.leggauss(n_nodes)
    half = 0.5 * (jnp.asarray(hi) - jnp.asarray(lo))[..., None]
    mid = 0.5 * (jnp.asarray(hi) + jnp.asarray(lo))[..., None]
    return mid + half * g, half * w


def _masked(radius, half_width):
    """The mask's angle ``θ_a = arcsin(a/r)`` and the area of the half-ellipse it keeps.

    The area of the unit half-ellipse ``(2/π) √(1 − u²)`` within ``|u| ≤ s``
    is ``(2/π) (s √(1 − s²) + arcsin s)``. Both have infinite derivatives at
    ``s = 1``, so a mask at least as wide as the image (``a ≥ r``) takes
    ``θ_a = π/2`` and the whole area directly, behind a double `where`: the
    gradients are finite on both sides.
    """
    s_raw = half_width / radius
    clipped = s_raw < 1
    s = jnp.where(clipped, s_raw, 0.5)
    theta = jnp.where(clipped, jnp.arcsin(s), jnp.pi / 2)
    area = jnp.where(clipped, 2 / jnp.pi * (s * jnp.sqrt(1 - s**2) + jnp.arcsin(s)), 1.0)
    return theta, area


def masked_fiber_profile(t, radius, half_width):
    """The image of a fiber face clipped by a slit mask: a truncated half-ellipse, of unit area.

    A slit mask of half-width ``a`` narrower than the fiber image (radius
    ``r``) cuts off its sides, as in the VIA ViaSpec design
    (doc/kernels.md). The profile is `projected_circle_profile` for
    ``|t| ≤ a``, zero beyond, renormalized to unit area. With ``a ≥ r`` it is
    the projected circle. The spectrograph's optics blur it further: multiply
    the transfer function by a Gaussian's.

    Parameters
    ----------
    t : array
        Offsets from the center.
    radius : float
        Radius ``r`` of the projected fiber image, in the units of ``t``.
    half_width : float
        Half-width ``a`` of the mask, in the units of ``t``.

    Returns
    -------
    K : array
        Zero for ``|t| > min(a, r)``.
    """
    _, area = _masked(radius, half_width)
    inside = jnp.abs(t) <= jnp.minimum(half_width, radius)
    u2 = jnp.minimum((t / radius)**2, 1.0)
    return jnp.where(inside, 2 * jnp.sqrt(1 - u2) / (jnp.pi * radius), 0.0) / area


def masked_fiber_transfer(nu, radius, half_width, n_nodes=128):
    """Fourier transform of `masked_fiber_profile`, by Gauss-Legendre quadrature.

    With ``t = r sin θ`` the clipped half-ellipse becomes ``cos² θ`` over
    ``|θ| ≤ θ_a = arcsin(a/r)``, which is smooth, so::

        H(ν) = (2 / (π A)) ∫_{−θ_a}^{θ_a} cos² θ cos(u sin θ) dθ,   u = 2πν r

    where A is the area kept (`masked_fiber_profile`). The integrand
    oscillates about ``u θ_a / π`` times, so ``n_nodes`` Gauss-Legendre nodes
    give ``H`` to about 1e-12 for ``u ≲ n_nodes / 2`` (tested). JAX
    throughout, so the gradients with respect to ``radius`` and
    ``half_width`` are exact too, and finite on both sides of ``a = r``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of the widths.
    radius : float
        Radius of the projected fiber image.
    half_width : float
        Half-width of the mask; at least ``radius`` gives the projected circle.
    n_nodes : int, optional
        Gauss-Legendre nodes on ``[−θ_a, θ_a]`` (static).

    Returns
    -------
    H : array
    """
    theta_a, area = _masked(radius, half_width)
    # the quadrature runs along a new last axis; the widths broadcast with nu
    theta, w = _legendre(-theta_a, theta_a, n_nodes)
    u = 2 * jnp.pi * jnp.asarray(nu)[..., None] * jnp.asarray(radius)[..., None]
    integral = jnp.sum(w * jnp.cos(theta)**2 * jnp.cos(u * jnp.sin(theta)), axis=-1)
    return 2 * integral / (jnp.pi * area)


def _slit_edges(half_width, offset):
    """The slit's edges as seen from the source, ``lo = −a − s`` and ``hi = a − s``, each as (sign, |edge|).

    The sign is +1 at zero, so each edge's formula below has a fixed form on
    each side of zero, and ``|edge| = sign · edge`` has the right derivative.
    """
    edges = []
    for edge in (-half_width - offset, half_width - offset):
        sign = jnp.where(edge >= 0, 1.0, -1.0)
        edges.append((sign, sign * edge))
    return edges


def _slit_area(sigma, half_width, offset):
    """The fraction of the seeing's light that falls within the slit, ``A``.

    ``A = [erf(hi/√2σ) − erf(lo/√2σ)] / 2``, written with ``erfc`` of each
    edge's magnitude, so that a source near or beyond an edge, where both
    erf are close to ±1, loses no digits to cancellation.
    """
    (s_lo, e_lo), (s_hi, e_hi) = _slit_edges(half_width, offset)
    r = jnp.sqrt(2.0) * sigma
    return 0.5 * ((s_hi - s_lo) - s_hi * jss.erfc(e_hi / r) + s_lo * jss.erfc(e_lo / r))


def slit_profile(t, sigma, half_width, offset=0.0):
    """A point source's Gaussian seeing profile clipped by a slit, of unit area.

    The light that enters a slit of half-width ``a`` from a source at
    ``offset`` s from the slit's center, summed along the slit: the Gaussian
    of dispersion σ centered on the source, for ``|t| ≤ a``, zero beyond,
    renormalized to unit area (doc/kernels.md). Offsets ``t`` are measured
    from the slit's center, where a filled slit (an arc lamp, a sky line)
    puts its light, so the kernel's mean is the wavelength error of an
    off-center source (`slit_mean`). The spectrograph's optics blur it
    further: multiply the transfer function by a Gaussian's.

    Parameters
    ----------
    t : array
        Offsets from the slit's center.
    sigma : float
        Dispersion of the seeing profile along the dispersion direction, in
        the units of ``t``; positive.
    half_width : float
        Half-width ``a`` of the slit, in the units of ``t``.
    offset : float, optional
        Offset s of the source from the slit's center, positive toward
        positive t.

    Returns
    -------
    K : array
        Zero for ``|t| > a``.
    """
    inside = jnp.abs(t) <= half_width
    return (jnp.where(inside, gaussian_profile(t - offset, sigma), 0.0)
            / _slit_area(sigma, half_width, offset))


def slit_transfer(nu, sigma, half_width, offset=0.0):
    """Fourier transform of `slit_profile`, in closed form.

    With ``lo = −a − s`` and ``hi = a − s`` the slit's edges seen from the
    source, and ``z(e) = (e + 2πiσ²ν)/(√2 σ)``::

        H(ν) = exp(−2πiνs) exp(−2π²σ²ν²) [erf(z(hi)) − erf(z(lo))] / (2A)

    where A is the fraction of the light the slit passes. As written, erf of
    a complex argument grows as ``exp(2π²σ²ν²)``. With the Faddeeva function
    w, ``erf(z) = 1 − exp(−z²) w(iz)``, the growing factors cancel
    analytically, leaving for an edge ``e ≥ 0``::

        exp(−2π²σ²ν²) erf(z(e)) = exp(−2π²σ²ν²) − exp(−e²/2σ²) exp(−2πiνe) w(iz(e)),

    in which ``Im(iz) ≥ 0`` and so ``|w| ≤ 1``; an edge below zero follows
    from erf being odd. The result is exact at every frequency, with no
    quadrature, and differentiable in σ, ``a`` and s. Complex, as the kernel
    is asymmetric when ``s ≠ 0``; its mean is `slit_mean`.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of the widths.
    sigma, half_width, offset : float
        As for `slit_profile`.

    Returns
    -------
    H : complex array
    """
    r = jnp.sqrt(2.0) * sigma

    def bounded(sign, e):
        """The bounded part X of ``exp(−2π²σ²ν²) erf(z(edge)) = sign · [exp(−2π²σ²ν²) − X]``."""
        iz = (-2 * jnp.pi * sigma**2 * nu * sign + 1j * e) / r
        return jnp.exp(-0.5 * (e / sigma)**2 - 2j * jnp.pi * nu * sign * e) * jss.wofz(iz)

    # the Gaussian terms of the two edges cancel exactly when their signs agree
    # (a source beyond the slit's edge), as in `_slit_area`
    (s_lo, e_lo), (s_hi, e_hi) = _slit_edges(half_width, offset)
    numerator = ((s_hi - s_lo) * gaussian_transfer(nu, sigma)
                 - s_hi * bounded(s_hi, e_hi) + s_lo * bounded(s_lo, e_lo))
    return (jnp.exp(-2j * jnp.pi * nu * offset) * numerator
            / (2 * _slit_area(sigma, half_width, offset)))


def slit_mean(sigma, half_width, offset=0.0):
    """Mean of `slit_profile`: ``s + σ² [φ(lo) − φ(hi)] / A``.

    φ is the unit Gaussian of dispersion σ, and ``lo = −a − s`` and
    ``hi = a − s`` are the slit's edges seen from the source. It lies between
    0 (a filled slit) and s (a slit much wider than the seeing). A plan's
    line restoration needs it (`fft.FFTPlan`, ``mean=``).

    Parameters
    ----------
    sigma, half_width, offset : float
        As for `slit_profile`.

    Returns
    -------
    mean : float
    """
    lo, hi = -half_width - offset, half_width - offset
    return offset + sigma**2 * ((gaussian_profile(lo, sigma) - gaussian_profile(hi, sigma))
                                / _slit_area(sigma, half_width, offset))


def _moffat_alpha(fwhm, beta):
    """The scale α of a Moffat ``(1 + r²/α²)^-β`` of the given FWHM: ``fwhm / (2 √(2^(1/β) − 1))``."""
    return fwhm / (2 * jnp.sqrt(2**(1 / beta) - 1))


def _slit_moffat_points(fwhm, beta, half_width, offset, n_nodes):
    """Moffat seeing clipped by a slit, as point masses: nodes ``t_k``, weights ``c_k`` (Σ = 1), and the area.

    The seeing summed along the slit is ``P(t) = (1 + (t − s)²/α²)^−(β−½)``.
    Its poles at ``t = s ± iα`` lie close to the slit when the seeing is
    narrow, where Gauss-Legendre quadrature in t converges slowly. With
    ``t − s = α sinh ξ``, ``P dt = α cosh^(2−2β) ξ dξ``, whose singularities
    lie at ``ξ = ±iπ/2`` whatever α, over an interval that grows only as
    ``ln(a/α)``: the quadrature runs in ξ, between the slit's edges. The
    weights are the quadrature's masses, normalized; the area is ``∫ P dt``
    over the slit, which normalizes the profile.
    """
    alpha = _moffat_alpha(fwhm, beta)
    xi, w = _legendre(jnp.arcsinh((-half_width - offset) / alpha),
                      jnp.arcsinh((half_width - offset) / alpha), n_nodes)
    # the quadrature's nodes run along a new last axis; the widths broadcast
    alpha, beta, offset = (jnp.asarray(x)[..., None] for x in (alpha, beta, offset))
    mass = w * alpha * jnp.cosh(xi)**(2 - 2 * beta)
    area = jnp.sum(mass, axis=-1)
    return offset + alpha * jnp.sinh(xi), mass / area[..., None], area


def slit_moffat_profile(t, fwhm, beta, half_width, offset=0.0, n_nodes=128):
    """A point source's Moffat seeing profile clipped by a slit, of unit area.

    Moffat seeing ``(1 + r²/α²)^-β``, summed along the slit, is a Moffat of
    index ``β − ½`` with the same α, ``(1 + (t − s)²/α²)^−(β−½)``. As for
    `slit_profile`, it is centered on the source, at ``offset`` s from the
    slit's center, kept for ``|t| ≤ a`` and renormalized to unit area, with
    ``t`` measured from the slit's center (doc/kernels.md). The sum along
    the slit is exact when the extraction sums the slit's whole length. The
    area comes from the quadrature of `slit_moffat_transfer`.

    Parameters
    ----------
    t : array
        Offsets from the slit's center.
    fwhm : float
        FWHM of the seeing (its radial profile's), in the units of ``t``.
    beta : float
        The seeing's Moffat index β, greater than 1; ``β → ∞`` is a Gaussian
        of the same FWHM.
    half_width : float
        Half-width ``a`` of the slit, in the units of ``t``.
    offset : float, optional
        Offset s of the source from the slit's center, positive toward
        positive t.
    n_nodes : int, optional
        Gauss-Legendre nodes for the area (static).

    Returns
    -------
    K : array
        Zero for ``|t| > a``.
    """
    alpha = _moffat_alpha(fwhm, beta)
    _, _, area = _slit_moffat_points(fwhm, beta, half_width, offset, n_nodes)
    inside = jnp.abs(t) <= half_width
    return jnp.where(inside, (1 + ((t - offset) / alpha)**2)**(0.5 - beta), 0.0) / area


def slit_moffat_transfer(nu, fwhm, beta, half_width, offset=0.0, n_nodes=128):
    """Fourier transform of `slit_moffat_profile`, by Gauss-Legendre quadrature.

    The clipped Moffat has no closed-form transform. With ``t − s = α sinh ξ``
    the profile becomes ``α cosh^(2−2β) ξ``, whose singularities lie at
    ``ξ = ±iπ/2`` however narrow the seeing, and::

        H(ν) = Σ_k c_k exp(−2πiν t_k),   t_k = s + α sinh ξ_k,

    with ``ξ_k`` the Gauss-Legendre nodes between the slit's edges and
    ``c_k`` their masses, normalized, so ``H(0) = 1`` exactly. The integrand
    oscillates ``2νa`` times across the slit, and the default 128 nodes give
    H to 1e-14 up to 20 oscillations and 1e-11 up to 30, for seeing from much
    narrower than the slit to much broader (tested; doc/kernels.md). JAX throughout,
    so differentiable in ``fwhm``, ``beta``, ``half_width`` and ``offset``.
    Complex, as the kernel is asymmetric when ``s ≠ 0``; its mean is
    `slit_moffat_mean`.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of the widths.
    fwhm, beta, half_width, offset : float
        As for `slit_moffat_profile`.
    n_nodes : int, optional
        Gauss-Legendre nodes across the slit (static).

    Returns
    -------
    H : complex array
    """
    t, c, _ = _slit_moffat_points(fwhm, beta, half_width, offset, n_nodes)
    return jnp.sum(c * jnp.exp(-2j * jnp.pi * jnp.asarray(nu)[..., None] * t), axis=-1)


def slit_moffat_mean(fwhm, beta, half_width, offset=0.0, n_nodes=128):
    """Mean of `slit_moffat_profile`, by the quadrature of `slit_moffat_transfer`.

    It lies between 0 (seeing much broader than the slit) and s (a slit much
    wider than the seeing). A plan's line restoration needs it
    (`fft.FFTPlan`, ``mean=``).

    Parameters
    ----------
    fwhm, beta, half_width, offset : float
        As for `slit_moffat_profile`.
    n_nodes : int, optional
        Gauss-Legendre nodes across the slit (static).

    Returns
    -------
    mean : float
    """
    t, c, _ = _slit_moffat_points(fwhm, beta, half_width, offset, n_nodes)
    return jnp.sum(c * t, axis=-1)


def exponential_disk_profile(t, h):
    """An exponential disk's surface brightness summed along a line: a slitless source's kernel, of unit area.

    Without a slit, each part of an extended source is dispersed from its
    own position, so a spectrum is smoothed by the source's image summed
    perpendicular to the dispersion (doc/kernels.md). For a disk
    ``exp(−r/h) / (2πh²)`` of scale length h,

        K(t) = (1/(πh)) ∫₀^∞ exp(−√((t/h)² + w²)) dw = |t| K₁(|t|/h) / (πh²),

    where K₁ is the modified Bessel function of the second kind, which JAX
    lacks. The integral is taken by the trapezoid rule in τ, with
    ``w = exp((π/2) sinh τ)``, on 161 nodes. It matches the profile from
    SciPy's K₁ at every t to about 4e-15 of the peak, ``K(0) = 1/(πh)``
    (tested), and it is differentiable in h and finite at t = 0, where the
    form with K₁ is 0/0.

    Parameters
    ----------
    t : array
        Offsets from the center.
    h : float
        Scale length of the disk along the dispersion direction, in the
        units of ``t``; positive.

    Returns
    -------
    K : array
    """
    x = jnp.asarray(t / h)[..., None]
    return jnp.sum(_DISK_C * jnp.exp(-jnp.sqrt(x**2 + _DISK_W**2)), axis=-1) / (jnp.pi * h)


def exponential_disk_transfer(nu, h):
    """Fourier transform of `exponential_disk_profile`: ``(1 + (2πhν)²)^(−3/2)``.

    The disk's 2D transform is ``(1 + (2πhk)²)^(−3/2)``, and summing it along
    a line keeps the slice of that transform along the perpendicular
    direction (the projection-slice theorem).

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    h : float
        Scale length of the disk along the dispersion direction; zero gives
        ``H = 1``.

    Returns
    -------
    H : array
    """
    return (1 + (2 * jnp.pi * h * nu)**2)**-1.5


def sinc2_profile(t, delta):
    """Diffraction by a rectangular pupil, near one order of a grating: ``sinc²(t/δ)/δ``.

    A grating of N grooves, illuminated uniformly over a rectangle, spreads
    monochromatic light in order m by its interference function, which near
    each order is ``sinc²(t/δ)``, with ``sinc(x) = sin(πx)/(πx)`` and first
    zeros at ``±δ = ±λ/(mN)`` (doc/kernels.md). The FWHM is
    `SINC2_FWHM_OVER_DELTA` δ. The wings fall as ``t⁻²``: the light beyond a
    reach R on both sides is ``δ/(π² R)`` for ``R ≫ δ``.

    Parameters
    ----------
    t : array
        Offsets from the center.
    delta : float
        The first zero δ, in the units of ``t``; positive.

    Returns
    -------
    K : array
    """
    return jnp.sinc(t / delta)**2 / delta


def sinc2_transfer(nu, delta):
    """Fourier transform of `sinc2_profile`: the triangle ``max(0, 1 − |ν|δ)``.

    It is zero above ``ν = 1/δ``, so the kernel is band-limited. Its kink at
    ``ν = 0`` is the profile's ``t⁻²`` wings: at δ = 0, ``H = 1`` but
    ``dH/dδ = −|ν|``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    delta : float
        The first zero δ; zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    return jnp.maximum(0.0, 1 - jnp.abs(nu) * delta)


# the projected Airy profile: Gauss-Legendre nodes in θ on [0, π/2] below
# |t| = _AIRY_SWITCH δ, where 64 nodes give it to 2e-15 of its peak (about 2.5
# nodes per δ of |t| are needed); the Struve function's asymptotic form beyond
_AIRY_SWITCH = 8.0
_AIRY_G, _AIRY_W = np.polynomial.legendre.leggauss(64)
_AIRY_THETA = 0.25 * np.pi * (_AIRY_G + 1)
_AIRY_C = 0.25 * np.pi * _AIRY_W * (_AIRY_THETA - np.sin(_AIRY_THETA) * np.cos(_AIRY_THETA)) \
    * np.sin(_AIRY_THETA)


def projected_airy_profile(t, delta):
    """Diffraction by a circular pupil: the Airy pattern summed perpendicular to the dispersion.

    For a round beam, whose footprint on the grating spans N grooves along
    the dispersion, the Airy pattern summed along the other axis is

        K(t) = δ H₁(2πt/δ) / (π² t²),   K(0) = 8/(3πδ),

    with ``δ = λ/(mN)`` and H₁ the Struve function of order 1, which JAX
    lacks (doc/kernels.md). Below ``|t| = 8δ`` it is the inverse transform
    of `projected_airy_transfer`, written with ``q = |ν|δ = cos θ``::

        K(t) = (4/(πδ)) ∫₀^{π/2} (θ − sin θ cos θ) sin θ cos(2πt cos θ/δ) dθ,

    whose integrand is smooth, by Gauss-Legendre quadrature on 64 nodes.
    Beyond, it is the Struve function's asymptotic form, ``H₁ = Y₁ +
    (2/π)(1 + z⁻² − 3z⁻⁴ + …)``, with Y₁ from Hankel's expansion (as in
    `_j1`). Both match SciPy's ``struve`` to about 1e-14 of the peak, at
    every t (tested), and the profile is differentiable in t and δ. The FWHM
    is `PROJECTED_AIRY_FWHM_OVER_DELTA` δ. The wings fall as ``2δ/(π³t²)``:
    the light beyond a reach R on both sides is ``4δ/(π³ R)`` for ``R ≫ δ``.

    Parameters
    ----------
    t : array
        Offsets from the center.
    delta : float
        The scale δ = λ/(mN), in the units of ``t``; positive. It is the
        first zero of the circular pupil's transfer function, ``1/δ``.

    Returns
    -------
    K : array
    """
    x = jnp.abs(t / delta)
    near = x < _AIRY_SWITCH

    # near: the quadrature in θ, along a new last axis
    xn = jnp.where(near, x, 0.0)[..., None]
    k_near = 4 / jnp.pi * jnp.sum(_AIRY_C * jnp.cos(2 * jnp.pi * xn * np.cos(_AIRY_THETA)),
                                  axis=-1)

    # far: H₁(z) = Y₁(z) + (2/π) Σ_k (−1)^(k+1) ((2k − 1)!!)² / (2k − 1) z^(−2k)
    z = 2 * jnp.pi * jnp.where(near, _AIRY_SWITCH, x)
    w = 1 / z
    p, q = _hankel_pq(w)
    chi = z - 0.75 * jnp.pi
    y1 = jnp.sqrt(2 / (jnp.pi * z)) * (p * jnp.sin(chi) + q * jnp.cos(chi))
    w2 = w**2
    series = 1 + w2 * (1 + w2 * (-3 + w2 * (45 + w2 * (-1575 + w2 * 99225))))
    k_far = 4 * (y1 + 2 / jnp.pi * series) / z**2
    return jnp.where(near, k_near, k_far) / delta


def projected_airy_transfer(nu, delta):
    """Fourier transform of `projected_airy_profile`: the circular pupil's MTF along one axis.

    With ``q = |ν|δ``::

        H(ν) = (2/π) [arccos q − q √(1 − q²)]   for q ≤ 1, and 0 beyond,

    the slice of the 2D transform of the Airy pattern (the
    projection-slice theorem). It is zero above ``ν = 1/δ``, so the kernel
    is band-limited. Its kink at ``ν = 0`` is the profile's ``t⁻²`` wings:
    at δ = 0, ``H = 1`` but ``dH/dδ = −4|ν|/π``. Above ``q = 1`` both
    branches are kept finite, so the gradients are finite everywhere.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    delta : float
        The scale δ = λ/(mN); zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    q = jnp.abs(nu) * delta
    inside = q < 1
    qs = jnp.where(inside, q, 0.0)
    return jnp.where(inside, 2 / jnp.pi * (jnp.arccos(qs) - qs * jnp.sqrt(1 - qs**2)), 0.0)


def lorentzian_profile(t, gamma):
    """Lorentzian of half-width at half maximum ``gamma``: ``(γ/π) / (t² + γ²)``.

    A Fabry-Pérot's transmission near each order, in the limit of high
    finesse, and the natural and pressure broadening of a spectral line
    (doc/kernels.md). The FWHM is 2γ. The wings fall as ``γ/(π t²)``: the
    light beyond a reach R on both sides is ``1 − (2/π) arctan(R/γ)``, about
    ``2γ/(π R)`` for ``R ≫ γ``.

    Parameters
    ----------
    t : array
        Offsets from the center.
    gamma : float
        Half-width at half maximum γ, in the units of ``t``; positive.

    Returns
    -------
    K : array
    """
    return gamma / (jnp.pi * (t**2 + gamma**2))


def lorentzian_transfer(nu, gamma):
    """Fourier transform of `lorentzian_profile`: ``exp(−2πγ|ν|)``.

    It falls exponentially, but is not band-limited. Its kink at ``ν = 0``
    is the profile's ``t⁻²`` wings: at γ = 0, ``H = 1`` but
    ``dH/dγ = −2π|ν|``.

    Parameters
    ----------
    nu : array
        Frequencies, in cycles per unit of ``t``.
    gamma : float
        Half-width at half maximum γ; zero gives ``H = 1``.

    Returns
    -------
    H : array
    """
    return jnp.exp(-2 * jnp.pi * gamma * jnp.abs(nu))


def voigt_profile(t, sigma, gamma):
    """The Voigt profile: a Lorentzian of half-width γ convolved with a Gaussian of dispersion σ.

    ``K(t) = Re w(z) / (σ √(2π))``, with ``z = (t + iγ)/(σ√2)`` and w the
    Faddeeva function (`jax.scipy.special.wofz`), which matches SciPy's
    ``voigt_profile`` to about 4e-14 of the peak (tested). γ = 0 gives the
    Gaussian, and σ → 0 the Lorentzian. Its transfer function is
    ``gaussian_transfer(nu, sigma) * lorentzian_transfer(nu, gamma)``, which
    an `LSF` forms itself from a Gaussian G and the Lorentzian as K, so it
    has no function of its own. Its FWHM is about
    ``0.5346 f_L + √(0.2166 f_L² + f_G²)``, with ``f_L = 2γ`` and
    ``f_G = 2.3548 σ``, within 2.4e-4 of the exact FWHM (Olivero &
    Longbothum 1977; the kernels notebook).

    Parameters
    ----------
    t : array
        Offsets from the center.
    sigma : float
        Dispersion of the Gaussian, in the units of ``t``; positive.
    gamma : float
        Half-width at half maximum of the Lorentzian; zero or positive.

    Returns
    -------
    K : array
    """
    z = (t + 1j * gamma) / (jnp.sqrt(2.0) * sigma)
    return jnp.real(jss.wofz(z)) / (sigma * jnp.sqrt(2 * jnp.pi))


# the FWHM of `sinc2_profile` and of `projected_airy_profile`, per unit δ (the
# kernels notebook, and tests/test_kernels.py)
SINC2_FWHM_OVER_DELTA = 0.8858929
PROJECTED_AIRY_FWHM_OVER_DELTA = 1.0016623


def generalized_gaussian_profile(t, fwhm, beta):
    """Generalized Gaussian ``K ∝ exp(-|t/α|^β)``, of unit area.

    ``β = 2`` is a Gaussian and ``β = 1`` a Laplacian, and ``β → ∞`` tends
    to a top-hat. ``β > 2`` gives the flat top and low wings of fiber LSFs:
    Robertson (2017) fits AAOmega with ``β = 2.4174``. Here
    ``α = fwhm / (2 (ln 2)^(1/β))`` and the area is ``2 α Γ(1 + 1/β)``.

    The transform has no closed form for general β, so use it as a sampled
    kernel. Everything here is JAX, so gradients with respect to ``fwhm``
    and ``beta`` flow through the samples.

    Parameters
    ----------
    t : array
        Offsets from the center.
    fwhm : float
        Full width at half maximum, in the units of ``t``.
    beta : float
        Shape exponent, > 0.

    Returns
    -------
    K : array
    """
    alpha = fwhm / (2 * jnp.log(2.0)**(1 / beta))
    norm = 2 * alpha * jnp.exp(jss.gammaln(1 + 1 / beta))
    return jnp.exp(-jnp.abs(t / alpha)**beta) / norm


def moffat_profile(t, fwhm, beta, cutoff):
    """Moffat profile truncated at ``|t| = cutoff`` and renormalized.

    ``K ∝ (1 + (t/α)^2)^-β`` with ``α = fwhm / (2 sqrt(2^(1/β) - 1))``. The
    truncated profile has no closed-form transform (the untruncated one needs
    a modified Bessel function of the second kind, which JAX lacks), so it is
    used through sampled kernels: sample it with this function and pass the
    samples to `sampled_transfer` or `grasp.fft.FFTPlan.sampled_transfer`.
    The normalization uses the closed form ``∫ (1+u²)^-β du = u ₂F₁(½, β; 3/2; -u²)``,
    evaluated with SciPy, so ``fwhm``, ``beta`` and ``cutoff`` are static.

    Parameters
    ----------
    t : array
        Offsets from the center.
    fwhm : float
        FWHM of the untruncated profile, in the units of ``t``.
    beta : float
        Power-law index.
    cutoff : float
        Truncation half-width, in the units of ``t``.

    Returns
    -------
    K : array
        Zero for ``|t| > cutoff``.
    """
    from scipy.special import hyp2f1

    alpha = fwhm / (2 * np.sqrt(2**(1 / beta) - 1))
    u_max = cutoff / alpha
    norm = 2 * alpha * u_max * hyp2f1(0.5, beta, 1.5, -u_max**2)
    return jnp.where(jnp.abs(t) <= cutoff, (1 + (t / alpha)**2)**-beta / norm, 0.0)


def _j1(u):
    """Bessel function of the first kind J1, for ``u >= 0``.

    Below u = 25 it uses Bessel's integral
    ``J1(u) = (1/2π) ∫ cos(θ - u sin θ) dθ`` over one period, by the
    trapezoid rule on 64 nodes. The integrand is periodic, so this converges
    exponentially: it is exact to ~1e-15, and so are its derivatives.
    (`jax.scipy.special.bessel_jn` is not used: it fails above u ≈ 25 and
    its second derivative is wrong at small u.) Above u = 25 it uses
    Hankel's asymptotic expansion, whose truncation error there is ~1e-11.
    """
    small = u < 25.0
    us = jnp.where(small, u, 25.0)
    ul = jnp.where(small, 25.0, u)
    j_small = sum(jnp.cos(th - us * jnp.sin(th)) for th in _THETA) / len(_THETA)
    p, q = _hankel_pq(1 / ul)
    chi = ul - 0.75 * jnp.pi
    j_large = jnp.sqrt(2 / (jnp.pi * ul)) * (p * jnp.cos(chi) - q * jnp.sin(chi))
    return jnp.where(small, j_small, j_large)


def _hankel_pq(w):
    """The series P and Q of Hankel's expansion for order 1 (μ = 4), to the ``w⁷`` term, ``w = 1/u``.

    ``J₁(u) = √(2/πu) (P cos χ − Q sin χ)`` and
    ``Y₁(u) = √(2/πu) (P sin χ + Q cos χ)``, with ``χ = u − 3π/4``.
    """
    p = 1 + 0.1171875 * w**2 - 0.144195556640625 * w**4 + 0.6765925884246826 * w**6
    q = (0.375 * w - 0.1025390625 * w**3 + 0.27757644653320312 * w**5
         - 1.9935317337512970 * w**7)
    return p, q


def sampled_transfer(nu, t, k, reading="linear"):
    """Fourier transform of a kernel given as samples, under a reading of them.

    The samples ``k`` at uniformly spaced offsets ``t`` are read as a kernel
    of unit area, whose transform is exact. With ``D(ν) = Σ_j k_j
    exp(-2πiν t_j) / Σ_j k_j`` the samples' normalized DFT and ``Δt`` their
    spacing, ``H = Φ(νΔt) D(ν)`` for the reading's factor Φ
    (`grasp.readings`):

    - ``"linear"`` (the default): the piecewise-linear interpolant, falling
      to zero one step beyond each end, ``Φ = sinc²``. It broadens the
      sampled function by a variance of ``Δt²/6``, but is local and
      non-negative for non-negative samples.
    - ``"cubic"``: the interpolating cubic spline through the samples; its
      broadening is of order ``Δt⁴``.
    - ``"bandlimited"``: the samples are point values of a kernel with no
      content above their Nyquist frequency, ``Φ = 1`` below it and 0 above.
      Exact for point samples of a smooth, well-sampled kernel.
    - ``"constant"``: the samples are averages over bins of width ``Δt``,
      and the kernel is flat within each bin (a histogram), ``Φ = sinc``.
    - ``"bandlimited-average"``: the samples are averages over bins of
      width ``Δt`` of a band-limited kernel, ``Φ = 1/sinc`` below the
      Nyquist frequency, 0 above. Exact for a histogram of a smooth,
      well-sampled kernel.

    The band-limited and cubic readings ring for sharp kernels and are not
    non-negative between the samples (doc/kernels.md, Sampled kernels). Each
    reading is linear in ``k`` apart from the normalization, so gradients
    with respect to the sample values come for free. Asymmetric kernels give
    a complex ``H``.

    Parameters
    ----------
    nu : array of shape ``(M,)``
        Frequencies, in cycles per unit of ``t``.
    t : array of shape ``(N,)``
        Uniformly spaced, increasing offsets of the samples (static).
    k : array of shape ``(N,)``
        Kernel values; need not be normalized.
    reading : str
        What lies between the samples, one of `grasp.readings.READINGS`.

    Returns
    -------
    H : complex array of shape ``(M,)``
    """
    dt = t[1] - t[0]
    phase = jnp.exp(-2j * jnp.pi * nu[:, None] * t[None, :])
    return readings.transfer(nu * dt, reading) * (phase @ k) / jnp.sum(k)
