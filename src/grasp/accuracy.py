"""A-priori error bounds for a plan (doc/accuracy.md, An a-priori estimate).

Each bound is the largest error that one step of a plan can make on a
*reference line*, as a fraction of the line's depth. The reference line is
the narrowest feature the input can hold, of unit depth: a Gaussian of the
input's own resolution, or, if the input gives none, a single value one
sample wide, the sharpest feature any reading can hold.

The bounds are taken in Fourier space. With ``V(ν)`` the transform of the
line's values (`line_transform`), ``Φ`` the input's reading
(`readings.transfer`) and ``H`` the product of the kernels' transfer
functions, the smoothed line is ``F = V Φ H``. A step that errs by a
fraction ``E(ν)`` of each frequency's content errs by at most
``2 ∫ |F(ν)| E(ν) dν`` at any output (`integral`):

- **the cut-off:** the working grid drops everything above its Nyquist
  frequency N, so ``E = 1`` there. This is Gibbs ringing
  (doc/methods.md, Ringing). Band-limited readings have nothing there.
- **the output evaluation:** an interpolant of transfer function T from a
  grid of step δ loses ``1 − T(νδ)`` of each frequency below N and adds
  aliases ``T(νδ + k)`` (`interpolation_error`); the exact evaluation errs
  by a constant, `KAISER_BESSEL_ERROR`.
- **banded sums:** the trapezoid sum over the handoff grid, of step s, adds
  the aliases of the instrument's Gaussian, ``Ĝ(m/s ± ν)``, on the content
  before it; at least `BANDED_ERROR`, the rounding measured.
- **knots:** under an LSF in λ, outputs interpolated from knots by a cubic
  spline lose what the cubic interpolant from a grid of the knots' spacing
  loses. The knots reach `direct.KNOT_MARGIN` intervals past the end
  outputs where the input covers it; where it does not, the not-a-knot
  spline's end conditions let the end outputs err up to about 10 times
  more (measured 6.6–9.4 times with no margin; tests/test_accuracy.py).

Two more figures are reported, which are not errors of the plan's: how far
the reading's result is from the band-limited reading's (a modeling
choice; doc/sampling.md), and, for point samples, how far they are from
averages over pixels of their spacing.

Pixel averages only lower these bounds (a pixel's ``|sinc|`` is at most 1),
and so does any kernel whose transfer function is at most 1 in modulus, as
every kernel of positive profile and unit area is. The Gauss-Hermite series
is not positive, and its ``|H|`` can exceed the Gaussian's slightly.
"""

import numpy as np

__all__ = ["BANDED_ALIASES", "BANDED_ERROR", "KAISER_BESSEL_ERROR", "integral",
           "interpolation_error", "line_transform"]

# the exact (Kaiser-Bessel) evaluation's error, as a fraction of a feature's
# depth: measured 2.3e-11 on separated lines (tests/test_fft.py) and 2.7e-11 on a
# line forest (tests/test_lines.py)
KAISER_BESSEL_ERROR = 3e-11
# aliases of the instrument's Gaussian counted in the banded sums' bound: the
# next is at least exp(−2π² (1.5)² 4) = 2e-39 of the first, at MIN_SIGMA
BANDED_ALIASES = 2
# banded sums' error where their aliases are below it: measured ≤ 1.1e-12
# against a closed form, under an LSF as steep as NIRSpec PRISM's
# (tests/test_direct.py)
BANDED_ERROR = 1.1e-12


def line_transform(nu, h, sigma):
    """The transform of a unit-depth Gaussian line's values, sampled every ``h``.

    The values are ``exp(−(jh)²/(2σ²))`` at the samples j, so the transform
    is periodic, ``V(ν) = Σ_k G(ν − k/h)`` with
    ``G(ν) = √(2π) σ exp(−2π²σ²ν²)`` (Poisson's summation), or, from the
    values, ``h Σ_j exp(−(jh)²/(2σ²)) cos(2πνjh)``. A line of σ = 0 is a
    single value of 1, ``V = h``.

    Parameters
    ----------
    nu : ndarray
        Frequencies (cycles per unit of the coordinate).
    h : float
        The values' spacing.
    sigma : float
        The line's dispersion, in the same units; 0 for a single value.

    Returns
    -------
    V : ndarray
    """
    nu = np.asarray(nu, float)
    if sigma < h:
        # from the values: terms to exp(−40)
        out = np.full(nu.shape, h)
        for j in range(1, int(np.ceil(9 * sigma / h)) + 1):
            out += 2 * h * np.exp(-0.5 * (j * h / sigma)**2) * np.cos(2 * np.pi * nu * j * h)
        return out
    # from the transform: the images within 2 periods, beyond which G < 1e-34
    k0 = np.round(nu * h)
    return sum(np.sqrt(2 * np.pi) * sigma * np.exp(-2 * (np.pi * sigma * (nu - (k0 + k) / h))**2)
               for k in range(-2, 3))


def interpolation_error(x, interpolation):
    """An interpolant's error per unit of content at ``x = ν δ`` cycles per grid step.

    The interpolant from a grid of step δ, with its prefilter
    (`fft.prefilter`), multiplies each frequency's content by ``T(x)`` and
    adds images at ``ν + k/δ`` for every integer ``k ≠ 0``, weighted by
    ``T(x + k)``: ``T = sinc²`` for linear interpolation, and
    ``sinc⁴ / (2/3 + cos(2πx)/3)`` for the cubic B-spline. The error is
    ``|1 − T(x)| + Σ_{k≠0} |T(x + k)|``. Both T are positive, and their images
    sum to 1, as an interpolant's must, so this is ``2 (1 − T(x))``.

    Parameters
    ----------
    x : ndarray
    interpolation : {"linear", "cubic"}

    Returns
    -------
    E : ndarray
    """
    x = np.asarray(x, float)
    match interpolation:
        case "linear":
            T = np.sinc(x)**2
        case "cubic":
            T = np.sinc(x)**4 / (2 / 3 + np.cos(2 * np.pi * x) / 3)
        case _:
            raise ValueError(f"interpolation must be 'linear' or 'cubic', not {interpolation!r}")
    return 2 * (1 - T)


def integral(nu, f):
    """``2 ∫ f dν`` over ``nu``, by the trapezoid rule: the bound from the positive frequencies."""
    return 2 * np.trapezoid(f, nu)
