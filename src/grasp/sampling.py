"""What a sampled spectrum's values are: point samples or pixel averages (PLAN.md D1).

A spectrum handed to grasp, or asked of it, is a set of numbers at a set of
wavelengths. Two classes say what those numbers are, for the input and the
output alike:

- `Samples`: point values of the spectrum at wavelengths ``wave``;
- `Pixels`: averages of the spectrum, in λ, over the pixels between
  ``edges``, as a detector measures them.

As an **input**, each also says what lies *between* the values, its
*reading* (doc/sampling.md):

- `Samples`: ``"bandlimited"`` (the default), the sinc interpolant, for
  values on a uniform lattice; ``"cubic"``, the interpolating cubic spline;
  ``"linear"``, straight lines;
- `Pixels`: ``"constant"`` (the default), flat within each pixel;
  ``"bandlimited"``, a band-limited spectrum whose averages over the pixels
  are the values, for pixels on a uniform lattice.

An input may also carry its own resolution, the Gaussian dispersion it
already has, in velocity (``sigma_v``, km/s) or in wavelength
(``sigma_lambda``, Å), and say whether values near a lattice lie on it
(``snap``). An input stitched from segments of different resolution and
sampling is a `Stitched` list of `Samples`.

As an **output**, `Samples(wave)` asks for point values of the smoothed
spectrum, and `Pixels(edges)` for its averages over the pixels. Outputs
take no reading and no resolution.
"""

from dataclasses import dataclass

import numpy as np

from grasp.resolution import CKMS

__all__ = ["JUMPS", "PIXEL_READINGS", "SAMPLE_READINGS", "Pixels", "Samples", "Stitched"]

# what lies between point values, and within pixels
SAMPLE_READINGS = ("bandlimited", "cubic", "linear")
PIXEL_READINGS = ("constant", "bandlimited")
# what the outputs near a stitched input's jumps get: NaN, or values from
# segments padded past the jump
JUMPS = ("strict", "pad")


def _increasing(values, name, least):
    """``values`` as a 1-D float array, checked to be finite, increasing and at least ``least`` long."""
    values = np.asarray(values, float)
    if (values.ndim != 1 or values.size < least or not np.all(np.isfinite(values))
            or np.any(np.diff(values) <= 0)):
        raise ValueError(f"{name} must be a 1-D, finite, increasing array of at least {least} values")
    return values


def _check_resolution(sigma_v, sigma_lambda):
    """Refuse a resolution given both ways, or a negative or malformed one."""
    if sigma_v is not None and sigma_lambda is not None:
        raise ValueError("give the input's resolution as at most one of sigma_v (km/s) and "
                         "sigma_lambda (Å)")
    if sigma_v is not None and not (np.ndim(sigma_v) == 0 and sigma_v >= 0):
        raise ValueError("sigma_v must be a dispersion in km/s, zero or positive")
    if sigma_lambda is not None:
        if not isinstance(sigma_lambda, tuple | list):
            if not (np.ndim(sigma_lambda) == 0 and sigma_lambda > 0):
                raise ValueError("sigma_lambda must be positive, or a (wave, sigma) table")
        else:
            wave, sigma = sigma_lambda
            _increasing(wave, "sigma_lambda's wavelengths", 2)
            if np.shape(sigma) != np.shape(wave) or np.any(np.asarray(sigma) < 0):
                raise ValueError("sigma_lambda's dispersions must match its wavelengths, "
                                 "and be zero or positive")


class _Spectrum:
    """What `Samples` and `Pixels` share: the input's resolution and the output checks."""

    def resolution_table(self, wave_range):
        """The input's resolution as a rest-frame table ``(wave, sigma)`` of dispersions (Å), or None.

        A dispersion in velocity is ``σ_λ = λ σ_v / c``, linear in λ, so two
        points reproduce it exactly under linear interpolation; a constant
        one in Å is two points too. They span half to twice ``wave_range``,
        so the table is never held constant at an end.

        Parameters
        ----------
        wave_range : tuple of float
            The smallest and largest wavelengths (Å) the table must span.
        """
        wave = np.array([wave_range[0] / 2, 2 * wave_range[1]])
        if self.sigma_v is not None:
            return wave, wave * self.sigma_v / CKMS
        if self.sigma_lambda is None:
            return None
        if not isinstance(self.sigma_lambda, tuple | list):
            return wave, np.full(2, float(self.sigma_lambda))
        return tuple(np.asarray(a, float) for a in self.sigma_lambda)

    def check_output(self):
        """Refuse a reading or a resolution on an output, which has neither."""
        if self.reading is not None:
            raise ValueError(f"an output {type(self).__name__} takes no reading: the reading "
                             "says what lies between an input's values")
        if self.sigma_v is not None or self.sigma_lambda is not None:
            raise ValueError("an output takes no resolution: the smoothing sets it")


@dataclass(frozen=True, eq=False)
class Samples(_Spectrum):
    """Point values of a spectrum at wavelengths ``wave``.

    Parameters
    ----------
    wave : array of shape ``(N,)``
        Increasing wavelengths (Å): rest frame for an input, observed frame
        for an output.
    reading : {"bandlimited", "cubic", "linear"}, optional
        Input only: what lies between the values (doc/sampling.md). None
        means ``"bandlimited"``, the sinc interpolant, which needs the values
        on a uniform lattice in the plan's working coordinate (ln λ for
        velocity kernels and redshifts). ``"cubic"`` is the interpolating
        cubic spline and ``"linear"`` straight lines; both take any spacing.
    sigma_v : float, optional
        Input only: its own resolution, a Gaussian dispersion in velocity
        (km/s), constant in velocity, as for a library at constant R
        (`grasp.resolution.sigma_from_R`).
    sigma_lambda : float or tuple, optional
        Input only: its own resolution in wavelength, a Gaussian dispersion
        (Å), constant or as a table ``(wave, sigma)`` of rest-frame
        wavelengths and dispersions, interpolated linearly. At most one of
        ``sigma_v`` and ``sigma_lambda``.
    snap : bool, optional
        Input only: for values within `grids.LATTICE_TOL` steps of a uniform
        lattice, take them to lie on it (True, the default: their stored
        wavelengths are rounded, as native C3K's are), or keep them where
        they are (False: the model was computed there).
    """

    wave: np.ndarray
    reading: str | None = None
    sigma_v: float | None = None
    sigma_lambda: float | tuple | None = None
    snap: bool = True

    def __post_init__(self):
        object.__setattr__(self, "wave", _increasing(self.wave, "Samples' wave", 1))
        if self.reading is not None and self.reading not in SAMPLE_READINGS:
            raise ValueError(f"Samples' reading must be one of {SAMPLE_READINGS}, "
                             f"not {self.reading!r}")
        _check_resolution(self.sigma_v, self.sigma_lambda)

    @property
    def plan_reading(self):
        """The reading as the plans name it (`grasp.readings`)."""
        return self.reading or "bandlimited"

    @property
    def size(self):
        """The number of values."""
        return self.wave.size

    @property
    def span(self):
        """The wavelengths (Å) the values cover, ``(first, last)``."""
        return self.wave[0], self.wave[-1]


@dataclass(frozen=True, eq=False)
class Pixels(_Spectrum):
    """Averages of a spectrum, in λ, over the pixels between ``edges``.

    Parameters
    ----------
    edges : array of shape ``(M + 1,)``
        Increasing pixel edges (Å): rest frame for an input, observed frame
        for an output. Pixel ``i`` covers ``[edges[i], edges[i + 1]]``.
    reading : {"constant", "bandlimited"}, optional
        Input only: what lies within each pixel. None means ``"constant"``,
        flat across the pixel (a histogram), for any edges. ``"bandlimited"``
        is the band-limited spectrum whose pixel averages are the values, for
        pixels of one width in the plan's working coordinate.
    sigma_v, sigma_lambda, snap : optional
        Input only, as for `Samples`. ``snap`` applies to the edges.
    """

    edges: np.ndarray
    reading: str | None = None
    sigma_v: float | None = None
    sigma_lambda: float | tuple | None = None
    snap: bool = True

    def __post_init__(self):
        object.__setattr__(self, "edges", _increasing(self.edges, "Pixels' edges", 2))
        if self.reading is not None and self.reading not in PIXEL_READINGS:
            raise ValueError(f"Pixels' reading must be one of {PIXEL_READINGS}, "
                             f"not {self.reading!r}")
        _check_resolution(self.sigma_v, self.sigma_lambda)

    @property
    def plan_reading(self):
        """The reading as the plans name it (`grasp.readings`)."""
        return "bandlimited-average" if self.reading == "bandlimited" else "constant"

    @property
    def centers(self):
        """The pixels' midpoints in λ (Å)."""
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def size(self):
        """The number of pixels, and so of values."""
        return self.edges.size - 1

    @property
    def span(self):
        """The wavelengths (Å) the pixels cover, ``(first edge, last edge)``."""
        return self.edges[0], self.edges[-1]


@dataclass(frozen=True, eq=False)
class Stitched:
    """An input stitched from segments, each with its own resolution and sampling.

    Model libraries are often stitched from segments smoothed to different
    resolutions and sampled at different densities, such as C3K's R3K
    library (R = 3000 below 9100 Å, R = 500 above). The whole lies on no
    lattice, but each segment lies on one of its own, so grasp smooths each
    as a spectrum of its own (`grasp.stitched`). The flux is the segments'
    values in order, as one array.

    Parameters
    ----------
    segments : sequence of Samples
        The segments, in increasing wavelength, each on a uniform lattice in
        ln λ or in λ, with its own reading and resolution.
    jumps : {"strict", "pad"}, optional
        What the outputs near a jump, which read values from both sides of
        it, get: NaN (``"strict"``, the default), or values from the segment
        on their side, extended past the jump by the other's values
        (``"pad"``). Either way the `Smoother`'s ``valid`` is False there.
    """

    segments: tuple
    jumps: str = "strict"

    def __post_init__(self):
        segments = tuple(self.segments)
        if len(segments) < 2 or not all(isinstance(s, Samples) for s in segments):
            raise ValueError("a Stitched input takes two or more Samples segments")
        if any(a.wave[-1] >= b.wave[0] for a, b in zip(segments[:-1], segments[1:])):
            raise ValueError("Stitched segments must be in increasing wavelength, "
                             "without overlap")
        if self.jumps not in JUMPS:
            raise ValueError(f"jumps must be one of {JUMPS}, not {self.jumps!r}")
        object.__setattr__(self, "segments", segments)

    @property
    def wave(self):
        """Every segment's wavelengths, in order (Å)."""
        return np.concatenate([s.wave for s in self.segments])

    @property
    def breaks(self):
        """Where each segment after the first begins (Å)."""
        return np.array([s.wave[0] for s in self.segments[1:]])

    @property
    def size(self):
        """The number of values, over every segment."""
        return sum(s.size for s in self.segments)

    @property
    def span(self):
        """The wavelengths (Å) the segments cover, ``(first, last)``."""
        return self.segments[0].wave[0], self.segments[-1].wave[-1]
