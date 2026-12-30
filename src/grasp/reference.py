"""Brute-force NumPy reference implementations of smoothing and pixelization.

These functions define the "truth" that every grasp method is tested against
(PLAN.md D10). They are slow, float64, and not differentiable. They are
exact in the following sense:

* `convolve` reads the input spectrum as the piecewise-linear interpolant of
  the samples, linear in the coordinate of the kernel (``ln λ`` for velocity
  kernels, ``λ`` for wavelength kernels), or, with ``reading="constant"``,
  as flat within each pixel between given edges.
* Each output value is the exact integral of that reading against the
  kernel, computed from closed-form antiderivatives of the kernel.
* For the cubic reading, `cubic` evaluates the natural cubic spline through
  the samples on a finer grid, for `convolve` to integrate, as for the
  band-limited one below.
* For the band-limited reading, `bandlimited` first interpolates uniform
  samples onto a much finer grid with a windowed sinc. Its response is within
  5e-8 of the ideal one up to 0.45 of the sampling rate; `convolve` then
  integrates the fine grid piecewise-linearly, which adds a blur of variance
  ``(h/factor)²/6`` for a sample spacing h.
* Pixel averages are computed with Gauss-Legendre quadrature, which is exact to
  machine precision for any function that is smooth on the sub-pixel scale.

Kernels are *output-centered*: the kernel for the output at ``x_out`` is centered
on ``x_out`` and has the width given for that output. For a wavelength-dependent
width this is the line-spread-function convention, and it defines the truth for
variable kernels.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf, erfc, hyp2f1, ndtr, sici

__all__ = ["NSIGMA", "SINC_HALF", "SINC_BETA", "bandlimited", "convolve", "cubic", "pixel_average"]

# Gaussian kernels are integrated out to NSIGMA dispersions; the neglected
# tail mass is 2 Φ(-NSIGMA) = 1.2e-15
NSIGMA = 8.0
# band-limited reading: a sinc over ±SINC_HALF samples, under a Kaiser window
# of shape SINC_BETA; its response is within 5e-8 of 1 up to 0.45 cycles per
# sample, and it falls from 1 to 0 between 0.45 and 0.55
SINC_HALF = 64
SINC_BETA = 16.0


def bandlimited(x, f, factor):
    """The band-limited reading of uniform samples, on a grid ``factor`` times finer.

    Each fine value is a Kaiser-windowed sinc sum over the `SINC_HALF`
    samples on either side. The taps of each sub-sample phase are normalized
    to unit sum, so constants are kept exactly. Integrating the result with
    `convolve` blurs it by a further variance ``(h/factor)²/6``: about
    ``d (h/factor)² / (12 σ²)`` at the peak of a line of depth d and total
    width σ.

    Parameters
    ----------
    x : ndarray of shape ``(N,)``
        Uniformly spaced, increasing coordinates of the samples (spacing h).
    f : ndarray of shape ``(N,)``
        Sample values.
    factor : int
        Fine points per sample spacing.

    Returns
    -------
    x_fine : ndarray of shape ``((N - 2 SINC_HALF) factor,)``
        Fine grid of step ``h / factor``, from ``x[SINC_HALF]``: only where
        the window lies inside the input.
    f_fine : ndarray
        The reading at ``x_fine``.
    """
    x, f = np.asarray(x, float), np.asarray(f, float)
    h = (x[-1] - x[0]) / (len(x) - 1)
    if np.max(np.abs(np.diff(x) - h)) > 1e-6 * h:
        raise ValueError("the band-limited reading needs uniformly spaced samples")
    if len(x) <= 2 * SINC_HALF:
        raise ValueError(f"the band-limited reading needs more than {2 * SINC_HALF} samples")

    # taps for the fine point at phase p/factor past sample j, from samples j + i
    i = np.arange(-SINC_HALF, SINC_HALF + 1)
    t = np.arange(factor)[:, None] / factor - i[None, :]
    window = np.i0(SINC_BETA * np.sqrt(1 - (t / (SINC_HALF + 1))**2)) / np.i0(SINC_BETA)
    taps = np.sinc(t) * window
    taps /= taps.sum(axis=1, keepdims=True)

    # one correlation per phase, interleaved: rows are samples, columns phases
    f_fine = np.stack([np.correlate(f, taps[p], "valid") for p in range(factor)], axis=1)
    x_fine = x[SINC_HALF] + h * np.arange(f_fine.size) / factor
    return x_fine, f_fine.ravel()


def cubic(x, f, factor):
    """The cubic reading of samples, on a grid ``factor`` times finer.

    The natural cubic spline through the samples (zero second derivative at
    both ends), evaluated between every pair of samples at ``factor`` equal
    steps. Integrating the result with `convolve` blurs it by a further
    variance ``(h/factor)²/6`` for a sample spacing h, as for `bandlimited`.

    Parameters
    ----------
    x : ndarray of shape ``(N,)``
        Increasing coordinates of the samples, any spacing.
    f : ndarray of shape ``(N,)``
        Sample values.
    factor : int
        Fine points per interval between samples.

    Returns
    -------
    x_fine, f_fine : ndarray of shape ``((N − 1) factor + 1,)``
        The fine grid, which contains every sample, and the spline there.
    """
    x, f = np.asarray(x, float), np.asarray(f, float)
    u = np.arange(factor) / factor
    x_fine = np.append((x[:-1, None] + np.diff(x)[:, None] * u).ravel(), x[-1])
    return x_fine, CubicSpline(x, f, bc_type="natural")(x_fine)


def convolve(x, f, x_out, kernel, width, epsilon=None, beta=None, cutoff=None, h3=None, h4=None,
             reading="linear"):
    """Integrate the piecewise-linear (or piecewise-constant) reading of ``f(x)`` against a kernel.

    Each output is ``∫ f(x_out + t) K(t) dt``, a correlation. For a symmetric
    kernel it is the convolution ``∫ K(t) f(x_out − t) dt`` that grasp's plans
    compute; for an asymmetric one, the convolution is the correlation with
    the kernel mirrored (for ``"gausshermite"``, ``h3`` negated).

    Parameters
    ----------
    x : ndarray of shape ``(N,)``, or ``(N + 1,)`` for ``reading="constant"``
        Strictly increasing coordinate of the input samples, or of the pixel
        edges, in the kernel's coordinate system (e.g. ``ln λ`` for velocity
        kernels, ``λ`` for wavelength kernels).
    f : ndarray of shape ``(N,)``
        Input values: at ``x``, or the pixels' averages.
    x_out : ndarray of shape ``(M,)``
        Coordinates at which the kernel is centered.
    kernel : str
        One of:

        + ``"gaussian"`` - ``width`` is the dispersion σ; integrated out to
          `NSIGMA` dispersions.
        + ``"tophat"`` - ``width`` is the full width.
        + ``"rotation"`` - Gray's rotational broadening profile with linear
          limb darkening ``epsilon``; ``width`` is the half-width (v sin i / c
          in ``ln λ``).
        + ``"macroturbulence"`` - Gray's radial-tangential macroturbulence
          profile; ``width`` is ζ_RT. Integrated out to `NSIGMA` dispersions
          of its widest component, ``exp(-(t/ζ)^2)``, so to ``NSIGMA ζ/√2``.
        + ``"moffat"`` - ``(1 + (t/α)^2)^-beta`` truncated at ``|t| = cutoff``
          and renormalized; ``width`` is the FWHM of the untruncated profile.
        + ``"gausshermite"`` - the Gauss-Hermite series with ``h3`` and ``h4``
          (`grasp.kernels.gauss_hermite_profile`); ``width`` is the dispersion
          σ of its Gaussian term; integrated out to `NSIGMA` dispersions.
        + ``"sinc2"`` - ``sinc²(t/δ)/δ``, diffraction by a rectangular pupil
          (`grasp.kernels.sinc2_profile`); ``width`` is δ. Its wings fall as
          ``t⁻²``, so it is integrated over ``|t| ≤ cutoff`` only, and not
          renormalized: about ``δ/(π² cutoff)`` of its light is left out.
          A truth for the whole kernel smooths a residual that is zero
          beyond the cutoff.
        + ``"lorentzian"`` - ``(γ/π)/(t² + γ²)``
          (`grasp.kernels.lorentzian_profile`); ``width`` is γ, the
          half-width at half maximum. Its wings fall as ``t⁻²`` too, so it is
          integrated over ``|t| ≤ cutoff`` only, as ``"sinc2"`` is: about
          ``2γ/(π cutoff)`` of its light is left out.
    width : float or ndarray of shape ``(M,)``
        Kernel width (see ``kernel``) for each output, in units of ``x``.
    epsilon : float, optional
        Linear limb-darkening coefficient, required for ``"rotation"``.
    beta : float, optional
        Moffat power-law index, required for ``"moffat"``.
    cutoff : float, optional
        Truncation half-width of the Moffat profile, or the half-width over
        which ``"sinc2"`` and ``"lorentzian"`` are integrated, in units of
        ``x``; required for all three.
    h3, h4 : float, optional
        Gauss-Hermite coefficients, required for ``"gausshermite"``.
    reading : {"linear", "constant"}, optional
        ``"linear"`` (the default): straight lines between the samples.
        ``"constant"``: the values are flat within each pixel between the
        edges ``x``.

    Returns
    -------
    out : ndarray of shape ``(M,)``
        The smoothed values. NaN where the kernel support extends beyond the
        input range.
    """
    x, f, x_out = np.asarray(x, float), np.asarray(f, float), np.asarray(x_out, float)
    width = np.broadcast_to(np.asarray(width, float), x_out.shape)
    if np.any(width <= 0):
        raise ValueError("kernel widths must be positive")
    if kernel == "rotation" and epsilon is None:
        raise ValueError("the rotation kernel requires `epsilon`")
    if kernel == "moffat" and (beta is None or cutoff is None):
        raise ValueError("the moffat kernel requires `beta` and `cutoff`")
    if kernel in ("sinc2", "lorentzian") and cutoff is None:
        raise ValueError(f"the {kernel} kernel requires `cutoff`")
    if kernel == "gausshermite" and (h3 is None or h4 is None):
        raise ValueError("the gausshermite kernel requires `h3` and `h4`")
    if reading not in ("linear", "constant"):
        raise ValueError(f"reading must be 'linear' or 'constant', not {reading!r}")
    if reading == "constant" and len(x) != len(f) + 1:
        raise ValueError("reading='constant' needs one more edge than values")
    shape = dict(epsilon=epsilon, beta=beta, cutoff=cutoff, h3=h3, h4=h4)

    # half-width of the kernel support for each output
    match kernel:
        case "gaussian" | "gausshermite":
            support = NSIGMA * width
        case "tophat":
            support = width / 2
        case "rotation":
            support = width
        case "macroturbulence":
            support = NSIGMA * width / np.sqrt(2)
        case "moffat" | "sinc2" | "lorentzian":
            support = np.full(x_out.shape, cutoff)
        case _:
            raise ValueError(f"unknown kernel {kernel!r}")

    out = np.full(x_out.shape, np.nan)
    for j, (xo, w, s) in enumerate(zip(x_out, width, support)):
        # input intervals [x[i], x[i+1]] that cover the kernel support
        i_lo = np.searchsorted(x, xo - s, side="right") - 1
        i_hi = np.searchsorted(x, xo + s, side="left")
        if i_lo < 0 or i_hi > len(x) - 1:
            continue  # support extends beyond the input: leave as NaN
        t = x[i_lo:i_hi + 1] - xo

        # kernel antiderivatives at the interval ends
        m0, m1 = _moments(t, kernel, w, **shape)
        dm0, dm1 = np.diff(m0), np.diff(m1)
        if reading == "constant":
            # each pixel's value times the kernel's area over it
            out[j] = np.sum(f[i_lo:i_hi] * dm0)
            continue
        ff = f[i_lo:i_hi + 1]

        # on each interval f = f_mid + slope * (t - t_mid), integrated exactly
        slope = np.diff(ff) / np.diff(t)
        t_mid = 0.5 * (t[1:] + t[:-1])
        f_mid = 0.5 * (ff[1:] + ff[:-1])
        out[j] = np.sum(f_mid * dm0 + slope * (dm1 - t_mid * dm0))
    return out


def _moments(t, kernel, width, epsilon=None, beta=None, cutoff=None, h3=None, h4=None):
    """Antiderivatives of a unit-area kernel and of its first moment.

    Parameters
    ----------
    t : ndarray
        Offsets from the kernel center.
    kernel : str
        ``"gaussian"``, ``"tophat"``, ``"rotation"``, ``"macroturbulence"``,
        ``"moffat"``, ``"gausshermite"``, ``"sinc2"`` or ``"lorentzian"``
        (see `convolve`).
    width : float
        Kernel width (see `convolve`).
    epsilon, beta, cutoff, h3, h4 : float or None
        Shape parameters (see `convolve`).

    Returns
    -------
    m0 : ndarray
        ``∫ K(t) dt`` up to an additive constant.
    m1 : ndarray
        ``∫ t K(t) dt`` up to an additive constant.
    """
    match kernel:
        case "gaussian":
            u = t / width
            return ndtr(u), -width * np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)
        case "tophat":
            # K = 1/width on |t| < width/2; clipping makes the moments constant outside
            u = np.clip(t / width, -0.5, 0.5)
            return u, 0.5 * width * u**2
        case "rotation":
            # Gray's profile per unit u = t/width:
            #   G(u) = c1 sqrt(1 - u^2) + c2 (1 - u^2),  |u| <= 1
            c1 = 2 * (1 - epsilon) / (np.pi * (1 - epsilon / 3))
            c2 = epsilon / (2 * (1 - epsilon / 3))
            u = np.clip(t / width, -1, 1)
            s = np.sqrt(1 - u**2)
            m0 = c1 * 0.5 * (u * s + np.arcsin(u)) + c2 * (u - u**3 / 3)
            m1 = width * (-c1 * s**3 / 3 + c2 * (u**2 / 2 - u**4 / 4))
            return m0, m1
        case "macroturbulence":
            # Gray's profile per unit a = |t|/width:
            #   G(a) = (2/√π) (exp(-a^2) - √π a erfc(a)),
            #   ∫_0^a G = erf(a)/2 - a^2 erfc(a) + a exp(-a^2)/√π,
            #   ∫_0^a a G = (1 - (1 - 2a^2) exp(-a^2))/(3√π) - 2a^3 erfc(a)/3
            a = np.abs(t) / width
            e = np.exp(-a**2)
            m0 = np.sign(t) * (0.5 * erf(a) - a**2 * erfc(a) + a * e / np.sqrt(np.pi))
            m1 = width * ((1 - (1 - 2 * a**2) * e) / (3 * np.sqrt(np.pi))
                          - 2 * a**3 * erfc(a) / 3)
            return m0, m1
        case "moffat":
            # P(u) = (1 + u^2)^-beta with u = t/alpha, truncated at |t| = cutoff:
            #   ∫ P du = u 2F1(1/2, beta; 3/2; -u^2),  ∫ u P du = (1 + u^2)^(1-beta) / (2 (1-beta))
            alpha = width / (2 * np.sqrt(2**(1 / beta) - 1))
            u = np.clip(t, -cutoff, cutoff) / alpha
            a0 = lambda u: u * hyp2f1(0.5, beta, 1.5, -u**2)
            norm = 2 * a0(cutoff / alpha)
            m1 = alpha * (1 + u**2)**(1 - beta) / (2 * (1 - beta))
            return a0(u) / norm, m1 / norm
        case "gausshermite":
            # γ φ(w) [1 + h3 H3(w) + h4 H4(w)] per unit w = t/width, with φ the unit
            # Gaussian and Φ its CDF, integrated through ∫ w^n φ dw:
            #   ∫ φ H3 = −(2w² + 1) φ/√3,          ∫ φ H4 = (3Φ − 4w³ φ)/√24,
            #   ∫ w φ H3 = (3Φ − (2w³ + 3w) φ)/√3,  ∫ w φ H4 = −(4w⁴ + 4w² + 11) φ/√24
            u = t / width
            phi, cdf = np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi), ndtr(u)
            gamma = 1 / (1 + np.sqrt(6) / 4 * h4)
            m0 = cdf - h3 * (2 * u**2 + 1) * phi / np.sqrt(3) \
                + h4 * (3 * cdf - 4 * u**3 * phi) / np.sqrt(24)
            m1 = -phi + h3 * (3 * cdf - (2 * u**3 + 3 * u) * phi) / np.sqrt(3) \
                - h4 * (4 * u**4 + 4 * u**2 + 11) * phi / np.sqrt(24)
            return gamma * m0, gamma * width * m1
        case "sinc2":
            # sinc²(x)/δ per unit t, with x = t/δ (Si and Ci the sine and cosine integrals):
            #   ∫ K dt = Si(2πx)/π − sin²(πx)/(π²x),  odd, 0 at x = 0;
            #   ∫ t K dt = (δ/(2π²)) [ln|x| − Ci(2π|x|)],  even, −(δ/(2π²)) (γ + ln 2π) at x = 0
            x = t / width
            a = np.abs(x)
            zero = a == 0
            si, ci = sici(2 * np.pi * np.where(zero, 1.0, a))
            m0 = np.where(zero, 0.0, np.sign(x) * si / np.pi
                          - np.sin(np.pi * x)**2 / (np.pi**2 * np.where(zero, 1.0, x)))
            m1 = np.where(zero, -(np.euler_gamma + np.log(2 * np.pi)),
                          np.log(np.where(zero, 1.0, a)) - ci)
            return m0, width / (2 * np.pi**2) * m1
        case "lorentzian":
            # (γ/π)/(t² + γ²):  ∫ K dt = arctan(t/γ)/π,  ∫ t K dt = (γ/(2π)) ln(t² + γ²)
            return np.arctan(t / width) / np.pi, width / (2 * np.pi) * np.log(t**2 + width**2)


def pixel_average(func, edges, n_sub=1, n_gl=8):
    """Average a function over pixels by Gauss-Legendre quadrature.

    Parameters
    ----------
    func : callable
        Vectorized function of wavelength returning the values to average.
    edges : ndarray of shape ``(M + 1,)``
        Increasing pixel edges.
    n_sub : int, optional (default: 1)
        Number of equal sub-intervals per pixel. Choose it so that each
        sub-interval is no wider than the narrowest feature of ``func``.
    n_gl : int, optional (default: 8)
        Number of Gauss-Legendre nodes per sub-interval.

    Returns
    -------
    average : ndarray of shape ``(M,)``
        ``(1/Δ) ∫ func dλ`` over each pixel.
    """
    edges = np.asarray(edges, float)
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)

    # sub-interval centers and half-widths, shape (M, n_sub)
    width = np.diff(edges)
    k = np.arange(n_sub)
    center = edges[:-1, None] + (k + 0.5) * width[:, None] / n_sub
    half = 0.5 * width[:, None] / n_sub

    # evaluate func at every node in one call, shape (M, n_sub, n_gl)
    lam = center[..., None] + half[..., None] * nodes
    values = np.reshape(func(lam.ravel()), lam.shape)

    # mean over the pixel: sum of weights is 2 per sub-interval
    return np.sum(values * weights, axis=(1, 2)) / (2 * n_sub)
