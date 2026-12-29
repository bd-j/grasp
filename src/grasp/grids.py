"""Working-grid helpers: coordinates, pixel midpoints, lattices and FFT lengths.

Kernels of constant width live on grids uniform in one of two coordinates:

* ``"velocity"``: ``x = c ln λ`` in km/s, for kernels of constant velocity
  width (and for redshifts, which are shifts in x);
* ``"wavelength"``: ``x = λ`` in Å, for kernels of constant width in Å.

All of this runs at plan time in NumPy float64 (PLAN.md D3, D9).
"""

import numpy as np

from grasp.resolution import CKMS

__all__ = ["LATTICE_TOL", "to_coord", "midpoints", "lattice", "fft_length"]

# samples within this fraction of a step of a uniform lattice count as lying on
# it: wide enough for stored coordinates rounded well below the step (native
# C3K's wavelengths, rounded to 1e-4 Å, are within 0.004 h at 3950 Å and 0.01 h
# at 1500 Å; doc/c3k.md, Sampling), and narrow enough that the first-order
# move onto the lattice (fft.FFTPlan, snap=False) stays accurate
LATTICE_TOL = 0.01


def to_coord(wave, kind):
    """Convert wavelengths (Å) to the working coordinate ``kind``."""
    match kind:
        case "velocity":
            return CKMS * np.log(np.asarray(wave, float))
        case "wavelength":
            return np.asarray(wave, float)
        case _:
            raise ValueError(f"unknown coordinate {kind!r}")


def midpoints(edges, kind):
    """Midpoints of pixel edges (Å) in the coordinate ``kind``, as wavelengths (Å).

    Geometric means in ``"velocity"``, arithmetic means in ``"wavelength"``.
    Fused pixels are read at their midpoints in the working coordinate
    (`pixels.PixelPlan`); a PRF is centered on the arithmetic means
    whatever the plan's coordinate (`direct.BandedPlan`).
    """
    edges = np.asarray(edges, float)
    match kind:
        case "velocity":
            return np.sqrt(edges[1:] * edges[:-1])
        case "wavelength":
            return 0.5 * (edges[1:] + edges[:-1])
        case _:
            raise ValueError(f"unknown coordinate {kind!r}")


def lattice(x):
    """Origin and step of the uniform lattice that ``x`` lies on, else None.

    The lattice is the least-squares line through the samples against their
    index. Every sample must lie within `LATTICE_TOL` steps of it, so exactly
    uniform inputs pass, and so do inputs whose stored coordinates are
    rounded, such as native C3K; inputs whose spacings wander do not.

    Parameters
    ----------
    x : ndarray
        Increasing coordinates.

    Returns
    -------
    lattice : tuple of float ``(origin, step)``, or None
    """
    # fit relative to the first sample, so coordinates as large as c ln λ keep
    # full precision
    i = np.arange(len(x))
    step, origin = np.polyfit(i, x - x[0], 1)
    off_lattice = np.max(np.abs(x - x[0] - origin - step * i))
    return (x[0] + origin, step) if off_lattice <= LATTICE_TOL * step else None


def fft_length(n):
    """Smallest integer >= ``n`` with no prime factors above 7 (fast for FFTs)."""
    m = n
    while True:
        k = m
        for p in (2, 3, 5, 7):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1
