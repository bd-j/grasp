"""Readings: what lies between the values of a sampled spectrum or kernel (PLAN.md D4).

A spectrum given as values at a set of wavelengths does not say what
happens between them, and smoothing needs it everywhere. A *reading* says:
it turns the values into a function. Every linear reading of uniformly
spaced values (spacing h) is the values convolved with some function φ, so
in Fourier space it multiplies the values' transform by φ's transform
Φ(ν). With ``x = ν h``, in cycles per sample:

=========================  ================================  ===============================================
reading                    Φ(x)                              the values are, and between them lies
=========================  ================================  ===============================================
``"bandlimited"``          1 for \\|x\\| < 1/2, else 0       point values; the sinc interpolant
``"cubic"``                sinc⁴(x) / (2/3 + cos(2πx)/3)     point values; the interpolating cubic spline
``"linear"``               sinc²(x)                          point values; straight lines
``"constant"``             sinc(x)                           pixel averages; flat within each pixel
``"bandlimited-average"``  1/sinc(x) for \\|x\\| < 1/2, else 0  pixel averages of a band-limited function
=========================  ================================  ===============================================

The public description objects name these from the user's side
(`grasp.sampling`): ``Samples`` take the first three, and ``Pixels`` take
``"constant"`` and ``"bandlimited"``, which is ``"bandlimited-average"``
here.

The band-limited readings need values on a uniform lattice; the others are
piecewise polynomials of degree 0, 1 and 3 between the values, and are
defined for any spacing (`grasp.spreading`).
"""

import jax.numpy as jnp

__all__ = ["BANDLIMITED", "CUBIC_MARGIN", "READINGS", "TAPER", "degree", "margin", "transfer"]

READINGS = ("bandlimited", "bandlimited-average", "cubic", "linear", "constant")
# readings that need a uniform lattice
BANDLIMITED = ("bandlimited", "bandlimited-average")
# band-limited readings: samples over which the detrended window is tapered to
# zero at each end, as the sinc interpolant is not local (doc/methods.md)
TAPER = 16
# the cubic reading: samples beyond the kernels' reach that a plan reads. The
# cardinal cubic spline falls by 2 − √3 = 0.268 per sample, so a window cut 24
# samples away changes the reading by below 1e-13
CUBIC_MARGIN = 24


def transfer(x, reading):
    """The factor a reading puts on the values' transform, at ``x = ν h`` cycles per sample.

    Parameters
    ----------
    x : array
        Frequencies times the values' spacing.
    reading : str
        One of `READINGS`.

    Returns
    -------
    phi : array
        ``Φ(x)``, with ``Φ(0) = 1``.
    """
    match reading:
        case "bandlimited":
            return jnp.where(jnp.abs(x) < 0.5, 1.0, 0.0)
        case "bandlimited-average":
            # sinc(x) ≥ 2/π inside the band; the inner where keeps 1/sinc finite outside it
            inside = jnp.abs(x) < 0.5
            return jnp.where(inside, 1 / jnp.sinc(jnp.where(inside, x, 0.0)), 0.0)
        case "cubic":
            return jnp.sinc(x)**4 / (2 / 3 + jnp.cos(2 * jnp.pi * x) / 3)
        case "linear":
            return jnp.sinc(x)**2
        case "constant":
            return jnp.sinc(x)
        case _:
            raise ValueError(f"reading must be one of {READINGS}, not {reading!r}")


def margin(reading):
    """Samples beyond the kernels' reach that a plan reads under ``reading``.

    `TAPER` for the band-limited readings, which taper them away;
    `CUBIC_MARGIN` for the cubic spline; none for the local readings.
    """
    match reading:
        case "bandlimited" | "bandlimited-average":
            return TAPER
        case "cubic":
            return CUBIC_MARGIN
        case "linear" | "constant":
            return 0
        case _:
            raise ValueError(f"reading must be one of {READINGS}, not {reading!r}")


def degree(reading):
    """The degree of the piecewise polynomial a reading puts between the values, or None if band-limited."""
    match reading:
        case "bandlimited" | "bandlimited-average":
            return None
        case "cubic":
            return 3
        case "linear":
            return 1
        case "constant":
            return 0
        case _:
            raise ValueError(f"reading must be one of {READINGS}, not {reading!r}")
