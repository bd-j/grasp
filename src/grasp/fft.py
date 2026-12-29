"""FFT smoothing with kernels of constant width in one coordinate.

`FFTPlan` fixes every shape at construction (PLAN.md D3) and then smooths in
one jit-friendly call. The pipeline (PLAN.md D5; doc/methods.md):

1. **Read the input** onto a grid uniform in the working coordinate, as its
   reading says (PLAN.md D4, `grasp.readings`).

   - *On a lattice* (values uniform in the coordinate, exactly, or within
     `grids.LATTICE_TOL` steps and snapped onto it): the band-limited
     readings use the lattice itself as the working grid. The others put
     the values on a grid `OVERSAMPLE_IN` times finer, with zeros between,
     and multiply its transform by the reading's Φ, which is exact up to
     that grid's Nyquist frequency.
   - *Off a lattice* (or kept off one, ``snap=False``): the band-limited
     readings are refused, apart from point values near a lattice, which
     are moved onto it to first order, ``g − δ g′``. The others are
     piecewise polynomials whose Fourier coefficients are taken exactly by
     spreading (`grasp.spreading`), over a box fixed in the rest frame.

2. **Redshift.** On a lattice, the observed window is a slice of the
   values, shifted by the integer part of ``c ln(1+z)/h``; the fractional
   part is a Fourier phase ramp. Off a lattice the whole shift is a phase
   ramp on the box.
3. **Edges.** Remove the straight line through the window's end values, so
   the periodic seam is continuous. A kernel of unit area and mean μ maps
   the line ``a + b x`` to ``a + b (x − μ)``, so it is added back at the
   outputs, shifted by the kernels' mean (``mean=``, 0 for symmetric
   kernels). Band-limited readings also taper the residual to zero over
   `readings.TAPER` values at each end, as the sinc interpolant is not
   local.
4. **Kernels and outputs.** Multiply by the caller's transfer function,
   then evaluate at the output wavelengths from an upsampled grid
   (PLAN.md D6): every interpolation is a prefilter in Fourier space and
   static taps (`interpolation_taps`). ``"bandlimited"`` is the exact
   value, by Kaiser-Bessel interpolation from a grid twice as fine as the
   working grid (a type-2 NUFFT), the default for band-limited readings;
   ``"cubic"`` the cubic B-spline from a step of ``h/upsample``, the default
   for the others; ``"linear"`` linear from it.

`FFTPlan.working` stops before step 4's interpolation and returns the
smoothed spectrum on the working grid, or on one an integer factor finer,
for a second pass that reads it as band-limited (`grasp.direct`).
`output_range` gives the outputs a plan can hold, for callers that split
their outputs among inputs (`grasp.stitched`) or reach past them
(`grasp.direct`'s knots).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax.linalg import tridiagonal_solve

from grasp import kernels, readings, spreading
from grasp.grids import LATTICE_TOL, fft_length, lattice, to_coord
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples

__all__ = ["FFTPlan", "INTERPOLATIONS", "OVERSAMPLE_IN", "UPSAMPLE", "default_interpolation",
           "interpolation_taps", "output_range", "prefilter"]

# the working grid of the readings that are not band-limited is this many
# times finer than the values' spacing: their Φ is applied up to its Nyquist
# frequency, 2 cycles per value
OVERSAMPLE_IN = 4
# how the outputs are evaluated from the smoothed spectrum (`default_interpolation`)
INTERPOLATIONS = ("bandlimited", "cubic", "linear")
# the default upsampled grid of the cubic and linear interpolations: a step of
# h / UPSAMPLE, h the values' spacing. A plan option (``upsample``), a power of two
UPSAMPLE = 4


def _shifts(kind, z_range):
    """The shifts ``c ln(1 + z)`` (km/s) at the ends of ``z_range``; zero in wavelength."""
    if kind == "wavelength":
        return np.zeros(2)
    return CKMS * np.log1p(np.asarray(z_range, float))


def output_range(source, kind, reach, z_range=(0.0, 0.0)):
    """The outputs an `FFTPlan` accepts for an input.

    A plan refuses outputs that the input does not cover, together with the
    kernels' reach, the reading's margin and a few working-grid steps, at
    every redshift in ``z_range``. This is the range it accepts, narrowed by
    one value's spacing at each end so that it is never wider than the
    plan's own check. The values are the samples, or the pixels' midpoints;
    off a lattice, their spacing is the median one.

    Parameters
    ----------
    source : Samples or Pixels
        The input.
    kind : str
        Working coordinate, ``"velocity"`` or ``"wavelength"``.
    reach : float
        As for `FFTPlan`, in coordinate units.
    z_range : tuple of float, optional
        As for `FFTPlan`.

    Returns
    -------
    lo, hi : float
        Bounds of the outputs, observed frame, in the coordinate ``kind``.
    """
    if isinstance(source, Pixels):
        x = to_coord(source.edges, kind)
        x_in, h = 0.5 * (x[1:] + x[:-1]), np.median(np.diff(x))
        on = lattice(x)
    else:
        x_in = to_coord(source.wave, kind)
        on = lattice(x_in)
        h = np.median(np.diff(x_in))
    if on is not None:
        # the values where a plan puts them: on their lattice
        h = on[1]
        first = on[0] + (h / 2 if isinstance(source, Pixels) else 0.0)
        x_in = first + h * np.arange(x_in.size)
    reading = source.plan_reading
    dx = h if reading in readings.BANDLIMITED else h / OVERSAMPLE_IN
    shifts = _shifts(kind, z_range)
    # FFTPlan needs outputs ≥ x_in[0] + max shift + reach + margin + 4 dx + h,
    # and ≤ x_in[-1] + min shift − reach − margin − 4 dx − 2 h
    pad = reach + readings.margin(reading) * h + 4 * dx
    return x_in[0] + shifts.max() + pad + 2 * h, x_in[-1] + shifts.min() - pad - 3 * h


def default_interpolation(reading):
    """The default output evaluation for an input's ``reading`` (PLAN.md D6).

    The exact one, ``"bandlimited"``, for band-limited readings: it is also
    the fastest there, as its grid is only twice as fine as the working grid
    (1.7–2.1 ms against 3.0–3.3 ms for the cubic from ``h/4``, on 100,000
    samples; doc/accuracy.md). The cubic B-spline from ``h/4`` for the
    others, whose working grid is already 4 times finer than their values,
    so the exact evaluation would cost 1.6–2 times as much.
    """
    return "bandlimited" if reading in readings.BANDLIMITED else "cubic"


def interpolation_taps(u, interpolation):
    """Grid offsets and weights that interpolate at fractions ``u`` of a step past a node.

    Linear: the nodes 0 and 1. Cubic: the cubic B-spline, from its
    coefficients at the nodes −1 to 2. Band-limited: the Kaiser-Bessel
    window, from its coefficients at the nodes −6 to 7
    (`spreading.interpolation_taps`). The coefficients come from
    `prefilter`.

    Parameters
    ----------
    u : ndarray
        Fractions of a step, in [0, 1].
    interpolation : {"cubic", "linear", "bandlimited"}

    Returns
    -------
    offsets : ndarray of int, shape ``(T,)``
        The nodes, relative to the one before each point.
    weights : ndarray of shape ``u.shape + (T,)``
    """
    u = np.asarray(u, float)
    match interpolation:
        case "linear":
            return np.array([0, 1]), np.stack([1 - u, u], axis=-1)
        case "cubic":
            v = 1 - u
            return (np.array([-1, 0, 1, 2]),
                    np.stack([v**3, 4 - 6 * u**2 + 3 * u**3, 4 - 6 * v**2 + 3 * v**3, u**3],
                             axis=-1) / 6)
        case "bandlimited":
            return spreading.interpolation_taps(u)
        case _:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, "
                             f"not {interpolation!r}")


def prefilter(nu, step, interpolation):
    """The factor that turns a band-limited function's grid values into its interpolant's coefficients.

    Applied in Fourier space, at the frequencies ``nu`` of the function's
    band, for a grid of step ``step``: none for linear interpolation (the
    values are the coefficients); ``3/(2 + cos 2πν step)`` for the cubic
    B-spline, its sampled transfer function inverted; and ``step/φ̂(ν)`` for
    the Kaiser-Bessel window, whose transform φ̂ it removes.

    Returns
    -------
    factor : ndarray or None
    """
    match interpolation:
        case "linear":
            return None
        case "cubic":
            return 3 / (2 + np.cos(2 * np.pi * nu * step))
        case "bandlimited":
            return step / spreading.kernel_transform(nu, spreading.WIDTH * step / 2)
        case _:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, "
                             f"not {interpolation!r}")


def _sawtooth(t, dx, n, nu, weights=None):
    """Fourier coefficients of the sawtooth ``c_i − x`` on the pixels between edges ``t``.

    The pixel reading of a straight line's averages is a staircase: the line
    plus ``b (c_i − x)`` in each pixel i of center ``c_i``, for a slope b.
    The plans remove a line before the FFT and restore it after, so they add
    this sawtooth's coefficients, times the line's slope, to keep the
    reading exact. They are static, from spreading (`spreading`), on the
    working grid's frequencies ``nu`` for a period ``n dx``, as values per
    unit slope; ``t`` is relative to the grid's node 0. ``weights`` are
    `spreading.piecewise_weights` of degree 1 for ``t``, if already made.
    """
    n_spread = spreading.OVERSAMPLE * n
    delta = dx / spreading.OVERSAMPLE
    half = spreading.WIDTH * delta / 2
    first, (w0, w1) = weights or spreading.piecewise_weights(t, half, delta, 1)
    node = (first[:, None] + np.arange(w0.shape[1])) % n_spread
    # each pixel's sawtooth runs from +width/2 at its start to −width/2 at its end
    width = np.diff(t)[:, None] / 2
    spread = np.bincount(node.ravel(), weights=(width * (w0 - w1)).ravel(), minlength=n_spread)
    return np.fft.rfft(spread)[:nu.size] * delta / (dx * spreading.kernel_transform(nu, half))


def _sawtooth_lattice(n_pixels, h, dx, nu):
    """`_sawtooth` for ``n_pixels`` pixels of width ``h`` centered on ``0, h, 2h, ...``, in closed form.

    Each pixel's sawtooth ``(c_i − x)/h``, per unit slope per pixel, has the
    transform ``I(ν) = (2i/h) [sin(πνh)/(2πν)² − (h/2) cos(πνh)/(2πν)]``,
    and the pixels' centers add the geometric sum ``Σ_i exp(−2πiν i h)``; as
    values on the working grid of step ``dx``, the coefficients are their
    product over ``dx``. Exact, and as `_sawtooth` (by spreading) to about
    1e-11.
    """
    nu = np.asarray(nu, float)
    a, L = 2 * np.pi * nu, h / 2
    safe = np.where(a * L > 1e-3, a, 1.0)
    inner = np.where(a * L > 1e-3, np.sin(safe * L) / safe**2 - L * np.cos(safe * L) / safe,
                     a * L**3 / 3 - a**3 * L**5 / 30)
    I = 2j / h * inner
    r = np.exp(-2j * np.pi * nu * h)
    near_one = np.abs(1 - r) < 1e-12
    S = np.where(near_one, n_pixels, (1 - r**n_pixels) / np.where(near_one, 1.0, 1 - r))
    return S * I / dx


class FFTPlan:
    """Static plan for smoothing with kernels of constant width in one coordinate.

    Parameters
    ----------
    source : Samples or Pixels
        The input, in the rest frame: its values' wavelengths or pixel
        edges, its reading and ``snap`` (`grasp.sampling`). Its resolution is
        not used here: the caller removes it from the kernels.
    wave_out : ndarray of shape ``(M,)``
        Observed-frame wavelengths (Å) at which to return the smoothed spectrum.
    kind : str
        Working coordinate: ``"velocity"`` (x = c ln λ, km/s) or
        ``"wavelength"`` (x = λ, Å). Kernels must have constant width in it.
    reach : float
        Largest half-width of the total kernel the plan must hold, in units of
        the coordinate (e.g. 8σ + v sin i + half a pixel). Sets the padding.
        The input must also cover the reading's margin beyond it
        (`readings.margin`).
    z_range : tuple of float, optional
        Smallest and largest redshift the plan must hold (velocity only).
    interpolation : {"bandlimited", "cubic", "linear"}, optional
        How the outputs are evaluated from the smoothed spectrum (PLAN.md
        D6): exactly, by the Kaiser-Bessel window (about 1e-11); by the
        cubic B-spline, with an error of at most ``(5/128) (step/σ)⁴`` of a
        feature's depth, for σ its width; or linearly, about
        ``step² / (8σ²)``. None (the default) means ``"bandlimited"`` for
        band-limited readings and ``"cubic"`` for the others
        (`default_interpolation`).
    upsample : int, optional
        For ``"cubic"`` and ``"linear"`` only: the upsampled grid's step is
        ``h / upsample``, h the values' spacing; a power of two, at least
        `OVERSAMPLE_IN` for readings that are not band-limited, whose
        working grid is already that fine. None (the default) means
        `UPSAMPLE` = 4. Each halving of the step makes the outputs 4
        (linear) or 16 (cubic) times more accurate, and the call about twice
        as costly. ``"bandlimited"`` sets its own grid, and refuses it.

    Attributes
    ----------
    nu : ndarray
        Frequencies (cycles per coordinate unit) at which callers evaluate the
        transfer function passed to `__call__`.
    reading : str
        The input's reading (`grasp.readings`).
    bandlimited : bool
        Whether that reading is band-limited.
    on_lattice : bool
        Whether the input is read on a lattice (else by spreading).
    h : float
        The values' spacing in coordinate units: their lattice's step, or,
        off a lattice, their median spacing.
    dx : float
        Working-grid step in coordinate units.
    x0 : float
        The working grid's first node, observed frame, in coordinate units.
    interpolation : str
        How the outputs are evaluated, as resolved from the default.
    upsample : int or None
        The upsampled grid's step is ``h / upsample`` (``"cubic"`` and
        ``"linear"``); None for ``"bandlimited"``.
    oversample_out : int
        Fourier upsampling of the smoothed spectrum, relative to the working
        grid: the upsampled grid's step is ``dx / oversample_out``.
    fine_step : float
        The upsampled grid's step, ``dx / oversample_out``.
    """

    def __init__(self, source, wave_out, kind, reach, z_range=(0.0, 0.0),
                 interpolation=None, upsample=None):
        # grasp never changes this setting itself (PLAN.md D9)
        if not jax.config.jax_enable_x64:
            raise RuntimeError("grasp needs float64: call "
                               "jax.config.update('jax_enable_x64', True) first")
        if not isinstance(source, Samples | Pixels):
            raise TypeError(f"the input must be Samples or Pixels, not {type(source).__name__}")
        if kind == "wavelength" and tuple(z_range) != (0.0, 0.0):
            raise ValueError("redshifts need the velocity coordinate")
        if interpolation is not None and interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, "
                             f"not {interpolation!r}")
        if upsample is not None and (int(upsample) != upsample or upsample < 1
                                     or int(upsample) & (int(upsample) - 1)):
            raise ValueError(f"upsample must be a power of two, not {upsample!r}")
        x_out = to_coord(wave_out, kind)
        self.kind = kind
        self.reading = reading = source.plan_reading
        self.bandlimited = bandlimited = reading in readings.BANDLIMITED

        # the values' positions in the coordinate: samples, or pixel midpoints;
        # and the uniform lattice they lie on, exactly or to within rounding
        pixels = isinstance(source, Pixels)
        if pixels:
            x_edges = to_coord(source.edges, kind)
            x_in = 0.5 * (x_edges[1:] + x_edges[:-1])
            on = lattice(x_edges)
            on = None if on is None else (on[0] + on[1] / 2, on[1])
        else:
            x_in = to_coord(source.wave, kind)
            on = lattice(x_in)
        offset = None
        if on is not None:
            origin, h = on
            on_nodes = origin + h * np.arange(x_in.size)
            if source.snap:
                x_in = on_nodes
                if pixels:
                    x_edges = origin + h * (np.arange(x_in.size + 1) - 0.5)
            else:
                offset = x_in - on_nodes
        if bandlimited and on is None:
            raise ValueError(
                f"the input is not on a uniform lattice in the {kind} coordinate (within "
                f"{LATTICE_TOL} steps), so it cannot be read as band-limited; choose a reading "
                "that is not band-limited ('cubic' or 'linear' for Samples, 'constant' for Pixels)")
        if bandlimited and pixels and offset is not None:
            raise ValueError("pixels read as band-limited must lie on their lattice: snap=False "
                             "is not supported for them")
        self.on_lattice = on is not None and (source.snap or bandlimited)
        if on is None:
            # on no lattice, the working grid's step comes from the median spacing;
            # values kept off one keep its step
            h = np.median(np.diff(x_edges if pixels else x_in))

        # the working grid: the lattice for band-limited readings, OVERSAMPLE_IN
        # times finer than the values' spacing for the others
        m = 1 if bandlimited else OVERSAMPLE_IN
        dx = h / m
        self.dx, self.h, self._m = dx, h, m

        # the output evaluation: by default exact for band-limited readings, the
        # cubic from h/UPSAMPLE for the others (PLAN.md D6)
        interpolation = interpolation or default_interpolation(reading)
        if interpolation == "bandlimited":
            if upsample is not None:
                raise ValueError("interpolation='bandlimited' evaluates exactly and sets its own "
                                 "grid: upsample applies to 'cubic' and 'linear' only")
            self.oversample_out = 2
        else:
            upsample = UPSAMPLE if upsample is None else int(upsample)
            if not bandlimited and upsample < OVERSAMPLE_IN:
                raise ValueError(f"upsample must be at least {OVERSAMPLE_IN} for reading "
                                 f"{reading!r}, whose working grid is already h/{OVERSAMPLE_IN}")
            self.oversample_out = upsample // m
        self.interpolation, self.upsample = interpolation, upsample

        # observed window: the outputs plus the kernel reach, the reading's
        # margin and a few steps; the FFT length rounds it up with zeros
        margin = readings.margin(reading) * h + 4 * dx
        lo = x_out.min() - reach - margin
        hi = x_out.max() + reach + margin
        self.x0 = lo
        shifts = _shifts(kind, z_range)

        if self.on_lattice:
            # the window in whole values: n_in of them, n_data nodes of the working grid
            self._n_in = int(np.ceil((hi - lo) / h)) + 1
            self.n_data = (self._n_in - 1) * m + 1
            rest_lo = lo - shifts.max() - h
            rest_hi = lo + (self._n_in - 1) * h - shifts.min() + h
            self._check_coverage(rest_lo, rest_hi, x_in, kind, source)
            self.n = fft_length(self.n_data)
            self.nu = np.fft.rfftfreq(self.n, dx)
            self._origin = origin
            self._offset = None if offset is None or not bandlimited else jnp.asarray(offset)
            # the reading's transfer function on the working grid. On the
            # lattice itself (band-limited) every frequency is in the band
            if reading == "bandlimited":
                self._shape = np.ones(self.nu.size)
            elif reading == "bandlimited-average":
                self._shape = 1 / np.sinc(self.nu * h)
            else:
                self._shape = m * np.asarray(readings.transfer(self.nu * h, reading))
            # pixels read as flat: the staircase the restored line misses, per
            # unit slope per value (`_sawtooth`); its pixels are the window's
            self._saw = None
            if reading == "constant":
                self._saw = _sawtooth_lattice(self._n_in, h, dx, self.nu)
            # raised-cosine taper of the detrended window's ends, band-limited only
            self._taper = np.ones(self._n_in)
            if bandlimited:
                i = np.arange(self._n_in)
                ends = np.minimum(i, i[::-1]) / readings.TAPER
                self._taper = np.where(ends < 1, 0.5 - 0.5 * np.cos(np.pi * ends), 1.0)
            self._spread = None
        else:
            # off a lattice, or kept off one: the reading's exact Fourier
            # coefficients by spreading, over a box fixed in the rest frame that
            # holds the values the outputs need at every redshift
            rest_lo = lo - shifts.max() - dx
            rest_hi = lo + (int(np.ceil((hi - lo) / dx))) * dx - shifts.min() + dx
            self._check_coverage(rest_lo, rest_hi, x_in, kind, source)
            self._spread = self._spread_plan(x_edges if pixels else x_in, rest_lo, rest_hi, lo,
                                             reading)
            self.n_data = int(np.ceil((hi - lo) / dx)) + 1

        # outputs: evaluated from the upsampled grid (step dx / oversample_out)
        mo = self.oversample_out
        self.fine_step = dx / mo
        t = (x_out - lo) / self.fine_step
        j = np.floor(t).astype(int)
        offsets, self._out_weight = interpolation_taps(t - j, interpolation)
        self._out_index = j[:, None] + offsets
        # where the restored straight line is taken for each output, in steps of dx
        self._out_k = (x_out - lo) / dx
        self._prefilter = prefilter(self.nu, self.fine_step, interpolation)

    def _check_coverage(self, rest_lo, rest_hi, x_in, kind, source):
        """Refuse an input that does not cover the window at every redshift, naming both in Å."""
        if rest_lo < x_in[0] or rest_hi > x_in[-1]:
            need = np.array([rest_lo, rest_hi])
            need = np.exp(need / CKMS) if kind == "velocity" else need
            first, last = source.span
            raise ValueError("the input does not cover the outputs plus the kernel reach and the "
                             "reading's margin at every redshift in z_range: they need "
                             f"rest-frame input from {need[0]:.8g} to {need[1]:.8g} Å, and it "
                             f"covers {first:.8g} to {last:.8g} Å")

    def _spread_plan(self, x_in, rest_lo, rest_hi, lo, reading):
        """Static weights for the reading's exact coefficients off a lattice (`spreading`).

        ``x_in`` holds the values' positions, or, for pixels, their edges.
        The box holds the values from before ``rest_lo`` to after
        ``rest_hi`` (and `readings.CUBIC_MARGIN` more for the cubic spline,
        within the input). Its node 0 is at ``lo``, in rest-frame coordinates.
        """
        degree = readings.degree(reading)
        if degree == 0:
            # pixels: the ones overlapping the box, from their edges
            j0 = max(0, np.searchsorted(x_in, rest_lo, side="right") - 2)
            j1 = min(x_in.size - 2, np.searchsorted(x_in, rest_hi, side="left"))
            t = x_in[j0:j1 + 2]
            x_val = 0.5 * (t[1:] + t[:-1])
        else:
            extra = readings.CUBIC_MARGIN if degree == 3 else 0
            j0 = max(0, np.searchsorted(x_in, rest_lo, side="right") - 1 - extra)
            j1 = min(x_in.size - 1, np.searchsorted(x_in, rest_hi, side="left") + extra)
            t = x_in[j0:j1 + 1]
            x_val = t
        dx = self.dx
        self.n = fft_length(int(np.ceil((t[-1] - t[0]) / dx)) + 1)
        self.nu = np.fft.rfftfreq(self.n, dx)
        # the spreading grid: OVERSAMPLE times finer than the working grid,
        # node 0 at lo, period n dx
        n_spread = spreading.OVERSAMPLE * self.n
        delta = dx / spreading.OVERSAMPLE
        half = spreading.WIDTH * delta / 2
        saw = None
        if degree == 0:
            # pixels read as flat: the pieces of degree 1 give both the flat
            # weights (their sum, P0) and the restored line's staircase
            # (`_sawtooth`), per unit slope in the coordinate
            linear = spreading.piecewise_weights(t - lo, half, delta, 1)
            first, w = linear[0], [linear[1][0] + linear[1][1]]
            saw = _sawtooth(t - lo, dx, self.n, self.nu, linear)
        else:
            first, w = spreading.piecewise_weights(t - lo, half, delta, degree)
        node = (first[:, None] + np.arange(w[0].shape[1])) % n_spread
        # coefficients from the spread grid's transform: (n / (n dx)) δ / φ̂
        deconvolve = delta / (dx * spreading.kernel_transform(self.nu, half))
        solve = None
        if degree == 3:
            # the natural cubic spline's second derivatives M at the values:
            # h_{i−1} M_{i−1} + 2 (h_{i−1} + h_i) M_i + h_i M_{i+1} = 6 (slope_i − slope_{i−1}),
            # M = 0 at both ends of the box
            hs = np.diff(t)
            dl = np.concatenate([[0.0], hs[1:-1]])
            du = np.concatenate([hs[1:-1], [0.0]])
            solve = (dl, 2 * (hs[:-1] + hs[1:]), du, hs)
        return dict(j0=j0, j1=j1, x_val=x_val, node=node, w=w, n_spread=n_spread,
                    deconvolve=deconvolve, degree=degree, solve=solve, saw=saw)

    def __call__(self, flux, transfer, z=0.0, mean=0.0):
        """Smooth ``flux`` by ``transfer`` and return it at the output wavelengths.

        Parameters
        ----------
        flux, transfer, z, mean
            As for `fine`.

        Returns
        -------
        out : array of shape ``(M,)``
        """
        y, line = self.fine(flux, transfer, z, mean)
        return jnp.sum(self._out_weight * y[self._out_index], axis=-1) + line(self._out_k)

    def fine(self, flux, transfer, z=0.0, mean=0.0):
        """The smoothed spectrum, less its straight line, as coefficients on the upsampled grid.

        The upsampled grid is ``x0 + fine_step * k``. For linear
        interpolation the coefficients are the values there; for the cubic,
        those of the cubic B-spline through them; for the band-limited
        evaluation, those of the Kaiser-Bessel window. `__call__` and
        `pixels.PixelPlan` interpolate and integrate them
        (`interpolation_taps`), and add the line. Only the points of the
        data window are meaningful; the rest lie in the zero padding.

        Parameters
        ----------
        flux : array of shape ``(N,)``
            The input's values.
        transfer : array of shape ``(len(nu),)``
            Product of the kernels' transfer functions evaluated at `nu`.
        z : float, optional
            Redshift; must lie in ``z_range``. This is not checked, since z may
            be traced: outside the range the window is clamped and the result
            is silently wrong.
        mean : float, optional
            Mean of the kernels' product, ``∫ t K(t) dt``, in coordinate units:
            the sum of the kernels' means, 0 for symmetric kernels (may be
            traced). The straight line removed before the FFT is restored
            shifted by it, as an asymmetric kernel shifts a line (see the
            module docstring); e.g. `grasp.kernels.gauss_hermite_mean`.

        Returns
        -------
        y : array of shape ``(n * oversample_out,)``
            The coefficients.
        line : callable
            The straight line, smoothed, at positions ``k`` in steps of `dx`
            from `x0`.
        """
        G, line = self._smoothed(flux, transfer, z, mean)
        if self._prefilter is not None:
            G = G * self._prefilter
        return self._upsampled(G, self.oversample_out), line

    def working(self, flux, transfer, z=0.0, factor=1, mean=0.0):
        """Smooth ``flux`` by ``transfer`` on the working grid, or on one ``factor`` times finer.

        The grid is ``x0 + (dx / factor) * k`` for ``k ≤ (n_data − 1) factor``,
        spanning the data window. The values are those of a band-limited
        function (a trigonometric polynomial plus a straight line), so a
        second pass can read them as band-limited (`grasp.direct`), and the
        finer grid is exact: it is upsampled by zero-padding in Fourier
        space. Only the outputs given to the plan and their surroundings are
        meaningful: near the window's ends the values are tapered and
        detrended.

        Parameters
        ----------
        flux, transfer, z
            As for `fine`.
        factor : int, optional
            Upsampling of the working grid (static).
        mean : float, optional
            As for `fine`.

        Returns
        -------
        y : array of shape ``((n_data − 1) factor + 1,)``
        """
        G, line = self._smoothed(flux, transfer, z, mean)
        k = np.arange((self.n_data - 1) * factor + 1)
        return self._upsampled(G, factor)[:k.size] + line(k / factor)

    def _upsampled(self, G, m):
        """The inverse transform of ``G`` on a grid ``m`` times finer, by zero-padding.

        Returns
        -------
        y : array of shape ``(n * m,)``
        """
        if m == 1:
            return jnp.fft.irfft(G, n=self.n)
        # split the Nyquist term of an even-length transform between ±ν
        if self.n % 2 == 0:
            G = G.at[-1].multiply(0.5)
        G = jnp.zeros(self.n * m // 2 + 1, dtype=G.dtype).at[:G.size].set(G)
        return jnp.fft.irfft(G, n=self.n * m) * m

    def _smoothed(self, flux, transfer, z, mean=0.0):
        """Steps 1-3 and the kernels: the smoothed residual's transform, and the line to add back.

        Returns
        -------
        G : complex array of shape ``(len(nu),)``
            Transform of the detrended, redshifted and smoothed window.
        line : callable
            The straight line removed from the window, smoothed by the
            kernels, as a function of position in working-grid steps from
            ``x0``: a kernel of unit area and mean μ maps ``a + b x`` to
            ``a + b (x − μ)``.
        """
        shift = CKMS * jnp.log1p(z) if self.kind == "velocity" else 0.0
        if self._spread is not None:
            return self._spread_smoothed(flux, transfer, shift, mean)

        # redshift: the window starts at value `start` (a slice), and a
        # fraction p of a value's spacing after it (a phase ramp)
        h, m = self.h, self._m
        a = (self.x0 - shift - self._origin) / h
        start = jnp.floor(a)
        p = a - start
        g = jax.lax.dynamic_slice(flux, (start.astype(int),), (self._n_in,))

        # remove the straight line through the window's end values, taper the
        # residual's ends (band-limited readings), then zero-pad
        slope = (g[-1] - g[0]) / (self._n_in - 1)
        resid = (g - g[0] - slope * jnp.arange(self._n_in)) * self._taper
        if self._offset is not None:
            # values kept off the lattice by δ: move them onto it to first
            # order, g − δ g′, with g′ the band-limited derivative
            delta = jax.lax.dynamic_slice(self._offset, (start.astype(int),), (self._n_in,))
            R = jnp.fft.rfft(jnp.pad(resid, (0, self.n - self._n_in)))
            deriv = jnp.fft.irfft(2j * jnp.pi * self.nu * R, n=self.n)[:self._n_in]
            resid = resid - delta * (deriv + slope / h) * self._taper
        if m > 1:
            # the values on the working grid, with zeros between them
            resid = jnp.zeros(self.n_data, resid.dtype).at[::m].set(resid)
        G = jnp.fft.rfft(jnp.pad(resid, (0, self.n - self.n_data))) * self._shape
        if self._saw is not None:
            # pixels read as flat: the restored line's staircase (`_sawtooth`)
            G = G + slope * self._saw
        # the working grid's node k lies at x0 − p h + k dx: shift it by p h
        G = G * transfer * jnp.exp(2j * jnp.pi * self.nu * p * h)
        return G, lambda k: g[0] + slope * (k / m + p - mean / h)

    def _spread_smoothed(self, flux, transfer, shift, mean):
        """`_smoothed` off a lattice: the reading's exact coefficients, by spreading.

        The box holds the values the outputs need, fixed in the rest frame.
        Less the line through its end values, the reading is zero at both
        ends of the box, so its periodic copy is continuous. Its
        coefficients come from integrating it against the spreading window
        at each node of a grid twice as fine as the working grid (static
        weights, `spreading.piecewise_weights`), that grid's FFT, and a
        division by the window's transform. The redshift is a phase ramp,
        the whole of it: the observed working grid ``x0 + k dx`` lies, in
        the rest frame, at ``x0 − shift + k dx``.
        """
        s = self._spread
        f = flux[s["j0"]:s["j1"] + 1]
        x_val, w = s["x_val"], s["w"]
        slope = (f[-1] - f[0]) / (x_val[-1] - x_val[0])
        r = f - f[0] - slope * (x_val - x_val[0])
        match s["degree"]:
            case 0:
                parts = r[:, None] * w[0]
            case 1:
                parts = r[:-1, None] * w[0] + r[1:, None] * w[1]
            case 3:
                dl, d, du, hs = s["solve"]
                secant = jnp.diff(r) / hs
                inner = tridiagonal_solve(dl, d, du, (6 * jnp.diff(secant))[:, None])[:, 0]
                M = jnp.concatenate([jnp.zeros(1), inner, jnp.zeros(1)])
                parts = (r[:-1, None] * w[0] + r[1:, None] * w[1]
                         + M[:-1, None] * w[2] + M[1:, None] * w[3])
        spread = jax.ops.segment_sum(parts.ravel(), s["node"].ravel(), num_segments=s["n_spread"])
        G = jnp.fft.rfft(spread)[:self.nu.size] * s["deconvolve"]
        if s["saw"] is not None:
            G = G + slope * s["saw"]
        G = G * transfer * jnp.exp(-2j * jnp.pi * self.nu * shift)
        start = self.x0 - x_val[0]
        return G, lambda k: f[0] + slope * (start - shift + k * self.dx - mean)

    def sampled_transfer(self, t, k, reading="linear"):
        """Transfer function of a sampled kernel on this plan's frequencies.

        The kernels are those of `grasp.kernels.sampled_transfer`, under the
        same readings.

        - ``"linear"`` is evaluated by FFT on the working grid, so its cost
          is that of one FFT however many samples there are. It is exact
          when the samples fall on grid nodes, and otherwise accurate to
          second order in the grid step.
        - The band-limited readings vanish above the samples' own Nyquist
          frequency, ``1/(2Δt)``, so they are a direct sum over the plan's
          frequencies below it: exact for any offsets, at a cost of (those
          frequencies) × (samples), small when Δt is coarse, which is when
          these readings differ from the linear one.
        - ``"cubic"`` and ``"constant"`` are a direct sum over every
          frequency: exact, at a cost of (frequencies) × (samples).

        Parameters
        ----------
        t : array of shape ``(K,)``
            Uniformly spaced, increasing offsets in coordinate units (static).
        k : array of shape ``(K,)``
            Kernel values (may be traced; need not be normalized).
        reading : str, optional
            What lies between the samples (`grasp.readings.READINGS`).

        Returns
        -------
        H : complex array of shape ``(len(nu),)``
        """
        t = np.asarray(t, float)
        dt = t[1] - t[0]
        if reading != "linear":
            # band-limited readings: only the frequencies below the samples' Nyquist
            inside = (np.abs(self.nu) * dt < 0.5 if reading in readings.BANDLIMITED
                      else np.ones(self.nu.size, bool))
            H = kernels.sampled_transfer(jnp.asarray(self.nu[inside]), t, jnp.asarray(k), reading)
            return jnp.zeros(self.nu.size, complex).at[np.flatnonzero(inside)].set(H)
        t_ext = np.concatenate([[t[0] - dt], t, [t[-1] + dt]])
        k_ext = jnp.concatenate([jnp.zeros(1), jnp.asarray(k), jnp.zeros(1)])
        # the kernel's interpolant at the grid offsets, wrapped onto the periodic grid
        j = np.arange(int(np.floor(t_ext[0] / self.dx)), int(np.ceil(t_ext[-1] / self.dx)) + 1)
        if j.max() - j.min() >= self.n:
            raise ValueError("the kernel is wider than the working grid")
        kj = jnp.interp(j * self.dx, t_ext, k_ext)
        kernel = jnp.zeros(self.n).at[j % self.n].add(kj)
        return jnp.fft.rfft(kernel) * np.sinc(self.nu * self.dx)**2 / jnp.sum(kj)
