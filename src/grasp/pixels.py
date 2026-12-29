"""Outputs: averages over pixels, or point samples (PLAN.md D5, D6).

`PixelPlan` wraps an `fft.FFTPlan` and returns what its output asks for:

- for `Pixels`, the average of the smoothed spectrum over each pixel, in
  λ, ``∫ f dλ / Δλ``, as a detector measures it. This is done one of two
  ways, chosen when it is built (doc/methods.md, Output pixels):

  1. **Fused.** When the pixels have one width in the working coordinate,
     each pixel is the same top-hat, so it joins the kernels' product as
     one more transfer function, ``sinc(νΔ)``, and the plan returns the
     result at the pixel centers. It costs nothing extra. In velocity this
     averages in ``c ln λ`` rather than in λ, which differs by about
     ``Δ² f′/(12c)``.
  2. **Segment sums.** Otherwise, the smoothed spectrum on the plan's
     upsampled grid (`FFTPlan.fine`) is integrated over each pixel, as the
     interpolant the plan uses: linear, the cubic B-spline, or the
     Kaiser-Bessel interpolant of the band-limited spectrum (whose window
     is integrated from its tabulated moments). The weights are static and
     applied with `jax.ops.segment_sum`.

- for `Samples`, the smoothed spectrum at the given wavelengths, not
  averaged.

The pixel's top-hat is never applied as a separate ``sinc`` pass: that was
slower than segment sums (smooth), so ``sinc`` is used only when fused.
"""

from math import factorial

import jax
import numpy as np

from grasp import spreading
from grasp.fft import FFTPlan, interpolation_taps
from grasp.grids import midpoints, to_coord
from grasp.kernels import tophat_transfer
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples

__all__ = ["PixelPlan", "WIDTH_RTOL", "mean_position", "pixel_weights"]

# pixels whose widths in the working coordinate agree to this fraction of their
# mean are one top-hat, fused into the kernels' product
WIDTH_RTOL = 1e-6
# Gauss-Legendre points per grid step in a pixel's average: 2 integrate the
# linear and cubic interpolants exactly (with a constant measure)
_N_GL = 2


def mean_position(x_edges, kind):
    """Each pixel's mean position in the working coordinate, weighted by dλ.

    The λ-average of a straight line in ``x`` over a pixel is the line at
    this position. In wavelength it is the midpoint. In velocity, with
    ``L = b − a`` and ``dλ ∝ e^(x/c) dx``, it is
    ``a + L/2 + L²/(12c) − L⁴/(720c³)``, to below 1e-12 km/s for pixels up
    to 1000 km/s wide.
    """
    a, b = x_edges[:-1], x_edges[1:]
    if kind == "wavelength":
        return 0.5 * (a + b)
    L = b - a
    return a + L / 2 + L**2 / (12 * CKMS) - L**4 / (720 * CKMS**3)


def pixel_weights(x0, step, x_edges, kind, interpolation):
    """Static weights that average a function on a uniform grid over pixels, in λ.

    The function is given by its interpolant's coefficients at
    ``x0 + step * k`` (`fft.FFTPlan.fine`): its values for linear
    interpolation, its cubic B-spline's coefficients, or its Kaiser-Bessel
    coefficients. Each pixel's average is ``∫ f dλ / Δλ``. For the linear
    and cubic interpolants, each grid step that overlaps a pixel is
    integrated over the overlap by Gauss-Legendre quadrature with the λ
    measure ``dλ/dx``: 2 points, exact for a cubic when the measure is
    constant (``kind="wavelength"``) and within ~(step/c)⁴ when it is
    ``λ/c`` (``kind="velocity"``). For the Kaiser-Bessel interpolant, each
    node's window is integrated over the pixel from its tabulated moments
    (`_kaiser_bessel_weights`), to about 1e-13.

    Parameters
    ----------
    x0, step : float
        The grid, in the working coordinate.
    x_edges : ndarray of shape ``(M + 1,)``
        Increasing pixel edges in the working coordinate, inside the grid.
    kind : str
        ``"velocity"`` (x = c ln λ) or ``"wavelength"`` (x = λ).
    interpolation : {"bandlimited", "cubic", "linear"}
        The interpolant (`fft.interpolation_taps`).

    Returns
    -------
    node, pixel : ndarray of int
        Grid index and pixel index of each weight.
    weight : ndarray
        Weights; each pixel's weights sum to 1 (for the Kaiser-Bessel
        coefficients, to φ̂(0)/step), so its average is
        ``Σ weight * f[node]`` over its entries.
    """
    if interpolation == "bandlimited":
        return _kaiser_bessel_weights(x0, step, x_edges, kind)
    a, b = x_edges[:-1], x_edges[1:]
    # the grid steps [x0 + j step, x0 + (j + 1) step] that overlap each pixel
    first = np.floor((a - x0) / step).astype(int)
    count = np.ceil((b - x0) / step).astype(int) - first
    pixel = np.repeat(np.arange(len(a)), count)
    j = first[pixel] + np.arange(pixel.size) - np.repeat(np.cumsum(count) - count, count)
    lo = np.maximum(a[pixel], x0 + j * step)
    hi = np.minimum(b[pixel], x0 + (j + 1) * step)

    # Gauss-Legendre on each overlap, with the λ measure dλ/dx (up to a factor
    # per pixel, which the normalization removes), spread over the nodes the
    # interpolant reads in that step
    g, wg = np.polynomial.legendre.leggauss(_N_GL)
    mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
    offsets, _ = interpolation_taps(0.0, interpolation)
    weight = np.zeros((pixel.size, offsets.size))
    measure_total = np.zeros(pixel.size)
    for gi, wi in zip(g, wg):
        point = mid + half * gi
        measure = wi * half * (np.exp((point - a[pixel]) / CKMS) if kind == "velocity" else 1.0)
        weight += measure[:, None] * interpolation_taps((point - x0) / step - j, interpolation)[1]
        measure_total += measure

    node = (j[:, None] + offsets).ravel()
    pixel_w = np.repeat(pixel, offsets.size)
    weight = weight.ravel() / np.bincount(pixel, weights=measure_total)[pixel_w]
    # one weight per pixel and node: the overlaps of a pixel share nodes
    key, inverse = np.unique(pixel_w * (node.max() + 1) + node, return_inverse=True)
    return key % (node.max() + 1), key // (node.max() + 1), np.bincount(inverse, weights=weight)


def _kaiser_bessel_weights(x0, step, x_edges, kind):
    """`pixel_weights` for the Kaiser-Bessel interpolant, from its window's moments.

    The interpolant is ``Σ_m c_m φ((x − x_m)/A)``, with ``A = WIDTH step / 2``
    the window's half-width (`spreading`). So node m's weight in a pixel
    ``[a, b]`` is ``∫ φ((x − x_m)/A) dλ / Δλ`` over the pixel: in λ,
    ``A ∫ φ(u) du`` over the window's overlap with the pixel, from φ's
    tabulated cumulative moments (`spreading.window_integral`). In velocity
    the λ measure is ``e^((x − a)/c)``, which over the window is
    ``e^((x_m − a)/c) e^(u A/c)``; the second factor is expanded in powers
    of ``u A/c``, which is at most ``A/c``, until the next term is below
    1e-16. Each pixel and node has one weight, and every node whose window
    reaches the pixel has one.
    """
    a, b = x_edges[:-1], x_edges[1:]
    half = spreading.WIDTH * step / 2
    # the nodes whose window reaches each pixel
    first = np.ceil((a - half - x0) / step).astype(int)
    count = np.floor((b + half - x0) / step).astype(int) - first + 1
    pixel = np.repeat(np.arange(a.size), count)
    node = first[pixel] + np.arange(pixel.size) - np.repeat(np.cumsum(count) - count, count)
    x_node = x0 + node * step
    # each window's overlap with its pixel, in units of the half-width
    lo = np.clip((a[pixel] - x_node) / half, -1.0, 1.0)
    hi = np.clip((b[pixel] - x_node) / half, -1.0, 1.0)
    if kind == "wavelength":
        return node, pixel, half * spreading.window_integral(lo, hi) / (b - a)[pixel]
    # e^(u r), r = A/c, to the first power whose next term is below 1e-16
    r = half / CKMS
    n = next((n for n in range(6) if r**(n + 1) / factorial(n + 1) < 1e-16), None)
    if n is None:
        raise ValueError(f"the Kaiser-Bessel window spans {2 * half:.4g} km/s, too wide for "
                         "segment sums in velocity")
    integral = spreading.window_integral(lo, hi, [r**k / factorial(k) for k in range(n + 1)])
    weight = half * np.exp((x_node - a[pixel]) / CKMS) * integral
    return node, pixel, weight / (CKMS * np.expm1((b - a) / CKMS))[pixel]


class PixelPlan:
    """Static plan for smoothing onto output pixels, or point samples (PLAN.md D5).

    Parameters
    ----------
    source : Samples or Pixels
        The input (`fft.FFTPlan`).
    target : Samples or Pixels
        The output, observed frame: point samples at ``target.wave``, or
        averages over the pixels between ``target.edges``.
    kind : str
        Working coordinate, ``"velocity"`` or ``"wavelength"`` (`fft.FFTPlan`).
    reach : float
        Largest half-width of the kernels' product, not counting the pixel,
        in coordinate units (`fft.FFTPlan`).
    z_range : tuple of float, optional
        Smallest and largest redshift the plan must hold (velocity only).
    interpolation, upsample : optional
        How the outputs are evaluated from the smoothed spectrum
        (`fft.FFTPlan`): by default exactly for band-limited readings, and
        by the cubic B-spline from ``h/4`` for the others. Pixel averages
        integrate the same interpolant.

    Attributes
    ----------
    nu : ndarray
        Frequencies at which callers evaluate the transfer function.
    centers : ndarray of shape ``(M,)``
        Where the outputs are (Å): the pixels' midpoints in the working
        coordinate, or the samples.
    fused : bool
        Whether the pixel top-hat joins the transfer function (one width in
        the working coordinate); otherwise pixels are averaged by segment
        sums. False for point samples.
    plan : fft.FFTPlan
        The plan that smooths.
    """

    def __init__(self, source, target, kind, reach, z_range=(0.0, 0.0),
                 interpolation=None, upsample=None):
        if not isinstance(target, Samples | Pixels):
            raise TypeError(f"the output must be Samples or Pixels, not {type(target).__name__}")
        target.check_output()
        self.target = target
        plan_args = dict(z_range=z_range, interpolation=interpolation, upsample=upsample)

        if isinstance(target, Samples):
            # the smoothed spectrum at the samples, by the plan's interpolation
            self.fused = False
            self.centers = target.wave
            self.plan = FFTPlan(source, target.wave, kind, reach, **plan_args)
        else:
            edges = target.edges
            x_edges = to_coord(edges, kind)
            width = np.diff(x_edges)
            self.centers = midpoints(edges, kind)
            self.fused = bool(np.ptp(width) <= WIDTH_RTOL * width.mean())
            if self.fused:
                # the plan's reach must also hold half a pixel
                self.plan = FFTPlan(source, self.centers, kind, reach + width.max() / 2,
                                    **plan_args)
                self._pixel = tophat_transfer(self.plan.nu, width.mean())
            else:
                # the plan's window covers every edge; average its upsampled grid
                self.plan = FFTPlan(source, edges, kind, reach, **plan_args)
                self._node, self._id, self._weight = pixel_weights(
                    self.plan.x0, self.plan.fine_step, x_edges, kind, self.plan.interpolation)
                self._line_k = (mean_position(x_edges, kind) - self.plan.x0) / self.plan.dx
        self.nu = self.plan.nu

    def __call__(self, flux, transfer, z=0.0, mean=0.0):
        """Smooth ``flux`` by ``transfer`` and return its pixel averages (or samples).

        Parameters
        ----------
        flux : array of shape ``(N,)``
            The input's values.
        transfer : array of shape ``(len(nu),)``
            Product of the kernels' transfer functions at `nu`, not counting
            the pixel.
        z : float, optional
            Redshift, within ``z_range`` (not checked; see `fft.FFTPlan`).
        mean : float, optional
            Mean of the kernels' product (coordinate units; 0 for symmetric
            kernels), for the restored straight line (`fft.FFTPlan`).

        Returns
        -------
        out : array of shape ``(M,)``
        """
        if self.fused:
            return self.plan(flux, transfer * self._pixel, z, mean)
        if isinstance(self.target, Samples):
            return self.plan(flux, transfer, z, mean)
        y, line = self.plan.fine(flux, transfer, z, mean)
        return (jax.ops.segment_sum(y[self._node] * self._weight, self._id,
                                    num_segments=self.centers.size) + line(self._line_k))

    def sampled_transfer(self, t, k, reading="linear"):
        """Transfer function of a sampled kernel on `nu` (`fft.FFTPlan.sampled_transfer`)."""
        return self.plan.sampled_transfer(t, k, reading)
