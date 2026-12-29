"""Inputs stitched from segments: one spectrum per segment.

Model libraries are often stitched from segments of different resolution
and sampling, such as C3K's R3K library: R = 3000 below 9100 Å and R = 500
above, each at 2 pixels per FWHM. The stitched input lies on no single
lattice, but each segment lies on its own. So grasp smooths each segment as
a spectrum of its own: read by its own reading (band-limited by default) on
its own lattice, uniform in ln λ or in λ, with its own input resolution
(`grasp.sampling.Stitched`). A stitched input needs no reading of its own.

Near a jump no single kernel reproduces the truth, and `StitchedPlan.valid`
is False there. The input's ``jumps`` sets what those pixels get:

- ``"strict"`` (the default): each pixel comes from the one segment that
  covers it, together with the kernels' reach and the first pass's taper,
  at every redshift in range (`fft.output_range`). Near a jump none does:
  those pixels are NaN, so a fit that does not mask them fails loudly.
- ``"pad"``: each pixel comes from the segment on its side of the jump,
  extended past the jump by the input's other samples, interpolated
  linearly onto its own lattice. Every pixel is finite, and a pixel is
  valid when what it reads (the kernels' reach and the LSF's band) lies
  within its own segment's samples at every redshift in range.

Outputs beyond the input's ends are refused in both, as by every plan
(PLAN.md D8). A segment uniform in λ is read in λ, where kernels of
constant velocity width and redshifts cannot be applied, so the plan
refuses them there.
"""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from grasp.direct import BAND_MARGIN, KNOTS_PER_SIGMA, BandedPlan, band_reach, effective_sigma
from grasp.direct import profile as _profile
from grasp.fft import INTERPOLATION, UPSAMPLE, output_range
from grasp.grids import lattice, to_coord
from grasp.pixels import PixelPlan
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples, Stitched

__all__ = ["StitchedPlan"]


def _coordinate(wave, i):
    """The coordinate in which segment ``i`` lies on a uniform lattice: ln λ if it does, else λ."""
    for kind in ("velocity", "wavelength"):
        if lattice(to_coord(wave, kind)) is not None:
            return kind
    raise ValueError(f"segment {i} is on no uniform lattice in ln λ or in λ, "
                     "so it cannot be read as band-limited")


def _bands(a, b, kind, effective, centered):
    """Each pixel's band in the coordinate ``kind``: the pixel, widened by the instrument's profile if any."""
    if effective is None:
        return to_coord(a, kind), to_coord(b, kind)
    r = BAND_MARGIN * band_reach(a, b, effective, centered)
    return to_coord(a - r, kind), to_coord(b + r, kind)


class StitchedPlan:
    """Static plan for an input stitched from segments, each smoothed as a spectrum of its own.

    Parameters
    ----------
    source : Stitched
        The input, rest frame: its segments, each a `Samples` on a uniform
        lattice in ln λ or in λ, with its own reading and resolution, and
        what the outputs near a jump get (``jumps``).
    target : Samples or Pixels
        The output, observed frame. Which segment a sample comes from, and
        whether it is valid, is decided from the sample and what it reads
        around it; for a PRF, from its whole pixel, as for averages.
    reach : float
        Largest half-width (km/s) of the first pass's kernels (σ_v,
        rotation). It must be 0 if a segment is uniform in λ.
    instrument : LSF or PRF, optional
        The instrument in λ, as for `direct.BandedPlan`: each segment is then
        smoothed by a `direct.BandedPlan`, which subtracts the segment's
        resolution from its Gaussian. None (the default) for none: each
        segment is then a `pixels.PixelPlan`, and the caller removes each
        segment's resolution from its kernels.
    z_range : tuple of float, optional
        Smallest and largest redshift the plan must hold. It must be
        ``(0, 0)`` if a segment is uniform in λ.
    interpolation, upsample : optional
        With no instrument: the output interpolation, and the step of the
        grid it reads (`fft.FFTPlan`), for every segment. With an
        instrument, the outputs are banded sums on the working grid, and
        these must keep their defaults.
    knots_per_sigma : float or None, optional
        With an LSF: outputs denser than this per σ of its Gaussian are
        interpolated from knots (`direct.BandedPlan`), in each segment.

    Attributes
    ----------
    valid : ndarray of bool, shape ``(M,)``
        False for the outputs near a jump, which read input samples from both
        sides of it; NaN for ``jumps="strict"``.

    Raises
    ------
    ValueError
        If a segment is on no uniform lattice; if a segment uniform in λ is
        given a reach or a redshift range; if the first or last output needs
        samples beyond the input; if ``interpolation`` or ``upsample`` is
        given with an instrument; and as `direct.BandedPlan` and
        `pixels.PixelPlan` do.
    """

    def __init__(self, source, target, reach, instrument=None, z_range=(0.0, 0.0),
                 interpolation=INTERPOLATION, upsample=UPSAMPLE,
                 knots_per_sigma=KNOTS_PER_SIGMA):
        if not isinstance(source, Stitched):
            raise TypeError(f"the input must be Stitched, not {type(source).__name__}")
        if not isinstance(target, Samples | Pixels):
            raise TypeError(f"the output must be Samples or Pixels, not {type(target).__name__}")
        target.check_output()
        jumps = source.jumps
        wave_in = source.wave
        breaks = source.breaks
        output = "sample" if isinstance(target, Samples) else None
        wave_out = target.wave if output else target.edges
        bounds = np.r_[0, np.searchsorted(wave_in, breaks), wave_in.size]
        n_seg = bounds.size - 1
        if instrument is not None and (interpolation, upsample) != (INTERPOLATION, UPSAMPLE):
            raise ValueError("with an instrument, the outputs are banded sums on the working "
                             "grid: interpolation= and upsample= do not apply")
        profile = None if instrument is None else _profile(instrument)
        centered = None if instrument is None else instrument.centered
        # each output's interval in λ: a pixel, or a sample twice
        a, b = (wave_out[:-1], wave_out[1:]) if output is None else (wave_out, wave_out)
        uncovered = ValueError("the first or last pixel needs samples beyond the input, "
                               "with the kernel reach and taper at every redshift in z_range")

        self.valid = np.zeros(a.size, bool)
        self._parts = []
        for i in range(n_seg):
            inputs = slice(bounds[i], bounds[i + 1])
            segment = source.segments[i]
            wave = segment.wave
            if wave.size < 2:
                raise ValueError(f"segment {i} has fewer than 2 samples")
            kind = _coordinate(wave, i)
            if kind == "wavelength" and (reach != 0 or tuple(z_range) != (0.0, 0.0)):
                raise ValueError(f"segment {i} is uniform in λ, so it is read in λ, where "
                                 "kernels of constant velocity width and redshifts cannot "
                                 "be applied: reach and z_range must be 0")
            sigma_in = segment.resolution_table((wave_out[0] / (1 + z_range[1]),
                                                 wave_out[-1] / (1 + z_range[0])))
            effective = (None if profile is None else
                         profile._replace(sigma=effective_sigma(profile.sigma, sigma_in,
                                                                z_range)))
            # the outputs the segment's own samples can hold (FFTPlan's coverage)
            x_lo, x_hi = output_range(segment, kind, reach, z_range)

            match jumps:
                case "strict":
                    # the pixels whose bands the segment covers, taper included
                    pixels = np.flatnonzero((to_coord(a, kind) >= x_lo)
                                            & (to_coord(b, kind) <= x_hi))
                    band_lo, band_hi = _bands(a[pixels], b[pixels], kind, effective, centered)
                    inside = (band_lo >= x_lo) & (band_hi <= x_hi)
                    pixels, valid = pixels[inside], inside[inside]
                case "pad":
                    # the pixels on this side of the jumps at the middle of z_range;
                    # valid where their bands, with the kernels' reach, read only
                    # this segment's samples at every z
                    scale = 1 + np.mean(z_range)
                    lo = -np.inf if i == 0 else breaks[i - 1] * scale
                    hi = np.inf if i == n_seg - 1 else breaks[i] * scale
                    centers = 0.5 * (a + b)
                    pixels = np.flatnonzero((centers >= lo) & (centers < hi))
                    band_lo, band_hi = _bands(a[pixels], b[pixels], kind, effective, centered)
                    x = to_coord(wave[[0, -1]], kind)
                    shifts = (CKMS * np.log1p(np.asarray(z_range, float)) if kind == "velocity"
                              else np.zeros(2))
                    valid = ((band_lo - reach >= x[0] + shifts.max())
                             & (band_hi + reach <= x[1] + shifts.min()))
            if pixels.size == 0:
                continue
            start, stop = pixels[0], pixels[-1] + 1
            if pixels.size != stop - start:
                raise RuntimeError(f"the pixels segment {i} covers are not one run")
            if self._parts and start < self._parts[-1][4]:
                raise RuntimeError(f"segment {i} covers pixels an earlier segment covers")
            self.valid[start:stop] = valid

            # pad mode: extend the segment's lattice past its ends as far as its
            # pixels need, with the whole input interpolated linearly there
            pad = None
            if jumps == "pad":
                origin, dx = lattice(to_coord(wave, kind))
                n_left = max(0, int(np.ceil((x_lo - band_lo.min()) / dx)))
                n_right = max(0, int(np.ceil((band_hi.max() - x_hi) / dx)))
                if (n_left and i == 0) or (n_right and i == n_seg - 1):
                    raise uncovered
                n_own = wave.size
                x_ext = origin + dx * np.arange(-n_left, n_own + n_right)
                wave = np.exp(x_ext / CKMS) if kind == "velocity" else x_ext
                lam = np.r_[wave[:n_left], wave[n_left + n_own:]]
                if lam.size and (lam.min() < wave_in[0] or lam.max() > wave_in[-1]):
                    raise uncovered
                j = np.clip(np.searchsorted(wave_in, lam, side="right") - 1, 0, wave_in.size - 2)
                w = (lam - wave_in[j]) / (wave_in[j + 1] - wave_in[j])
                pad = (n_left, j, w)

            segment_out = (Pixels(wave_out[start:stop + 1]) if output is None
                           else Samples(wave_out[start:stop]))
            segment_in = segment if pad is None else replace(segment, wave=wave)
            if profile is not None:
                plan = BandedPlan(segment_in, segment_out, kind, reach, instrument,
                                  z_range=z_range, knots_per_sigma=knots_per_sigma)
            else:
                plan = PixelPlan(segment_in, segment_out, kind, reach, z_range=z_range,
                                 interpolation=interpolation, upsample=upsample)
            self._parts.append((i, plan, inputs, start, stop, pad))

        # strict: only the zones around jumps may go uncovered, not the outputs' ends
        covered = np.zeros(a.size, bool)
        for *_, start, stop, _ in self._parts:
            covered[start:stop] = True
        if not (covered[0] and covered[-1]):
            raise uncovered

    def __call__(self, flux, transfer, z=0.0, mean=0.0):
        """Smooth ``flux`` one segment at a time; for ``jumps="strict"``, NaN where `valid` is False.

        Parameters
        ----------
        flux : array of shape ``(N,)``
            Input flux on ``wave_in``.
        transfer : callable
            ``transfer(nu, i)`` returns the product of the first pass's
            transfer functions at the frequencies ``nu`` of segment ``i``'s
            working grid (ones for none). It is called only for segments
            that cover some pixel. With an instrument, the plan applies it; with
            none, the kernels must already have segment ``i``'s resolution
            removed.
        z : float, optional
            Redshift, within ``z_range`` (not checked; see `fft.FFTPlan`).
        mean : float, optional
            Mean of the first pass's kernels' product (coordinate units; 0 for
            symmetric kernels), for the restored straight line (`fft.FFTPlan`).

        Returns
        -------
        out : array of shape ``(M,)``
        """
        pieces, end = [], 0
        for i, plan, inputs, start, stop, pad in self._parts:
            if start > end:
                pieces.append(jnp.full(start - end, jnp.nan))
            f = flux[inputs]
            if pad is not None:
                # the segment's samples, between the input interpolated onto its lattice
                n_left, j, w = pad
                g = (1 - w) * flux[j] + w * flux[j + 1]
                f = jnp.concatenate([g[:n_left], f, g[n_left:]])
            pieces.append(plan(f, transfer(plan.nu, i), z, mean))
            end = stop
        return jnp.concatenate(pieces)
