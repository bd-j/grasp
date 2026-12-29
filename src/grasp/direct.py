"""Banded direct smoothing, for line-spread functions whose width varies with λ (PLAN.md D7).

An instrument's line-spread function (LSF) can change width across a
spectrum, so it is not one kernel in any coordinate an FFT can use. grasp
applies it directly instead: each output pixel is a weighted sum of the
samples near it, with static weights computed when the plan is built
(doc/methods.md, Banded direct).

`BandedPlan` runs in two passes:

1. **Kernels of constant width** (σ_v, rotation, and the redshift) by an
   `fft.FFTPlan`, which also reads the input. It hands over its smoothed
   spectrum on its working grid (`fft.FFTPlan.working`). Those values are
   band-limited, whatever reading the plan used. Where the LSF is narrower
   than `MIN_SIGMA` grid steps, as for coarsely sampled inputs whose own
   resolution is close to the LSF's, the grid is first upsampled by an
   integer factor, exactly, in Fourier space.
2. **The instrument**, by static weights (`banded_weights`), applied with
   `jax.ops.segment_sum`. Its profile (`Profile`) is a
   Gaussian G of dispersion σ(λ) Å, or a kernel K of any shape convolved
   with one, ``K ⊗ G``, whose scale and shape may vary with λ. Each weight
   has two parts. The inner part is the profile at a point, from each node
   of the handoff grid: a trapezoid sum, which is exact for band-limited
   functions once σ spans `MIN_SIGMA` grid steps, whatever K is
   (doc/lsf_and_prf.md). ``K ⊗ G`` is found by inverting its transfer
   function, ``H_K H_G``. The outer part averages the inner one over each
   output pixel in λ, by Gauss-Legendre quadrature, or takes it at one
   point. Outputs under an LSF denser than `KNOTS_PER_SIGMA` per σ are
   not summed one by one: they are interpolated from sums at knots that
   many per σ, by a cubic spline (`BandedPlan`).

The plan is told which of two things the profile is by its type
(`grasp.instrument`; doc/lsf_and_prf.md):

- **an LSF**, before the detector's pixels: the plan averages it over each
  output pixel, or, for `Samples` outputs, takes it at the wavelengths the
  caller gives;
- **a PRF**, a pixel response function, which already includes the pixels:
  the plan takes it at each pixel's midpoint in λ, with no further average.

Either follows one of two conventions when its width varies:

- **output-centered** (the default): the spectrum at λ on the detector is
  the input smoothed by the profile of the width at λ, centered on λ.
  Constants are kept exactly.
- **input-centered**: light of wavelength λ' is spread by the profile of
  the width at λ', centered on λ', as a spectrograph spreads it. Flux is
  conserved exactly.

A resolution the input already has is subtracted from G in quadrature, in
Å, in the observed frame (PLAN.md D7).
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.lax.linalg import tridiagonal_solve
from scipy.interpolate import CubicSpline

from grasp.fft import FFTPlan, output_range
from grasp.grids import midpoints, to_coord
from grasp.instrument import CENTERED, LSF, PRF
from grasp.resolution import CKMS
from grasp.sampling import Pixels, Samples

__all__ = ["BAND_MARGIN", "BandedPlan", "CHUNK", "KNOTS_PER_SIGMA", "KNOT_MARGIN", "MAX_FACTOR",
           "MIN_SIGMA", "NSIGMA", "N_GL", "Profile", "SUB_FRACTION",
           "TRANSFER_BATCH", "band_reach", "banded_weights", "effective_sigma", "profile"]
# Gaussians are cut at NSIGMA dispersions, which leaves out a tail of
# 2 Φ(-NSIGMA) = 1.2e-15
NSIGMA = 8.0
# smallest σ, in working-grid steps, for which the trapezoid sum is exact for
# band-limited functions: its error is below exp(-π² (σ/step)² / 2) times the
# function's content near the Nyquist frequency. Measured on a unit tone at
# Nyquist, over pixels one σ wide: 4.5e-6 at 1.5 steps, 2e-4 at 1.25, and
# rounding at 2 (tests/test_direct.py)
MIN_SIGMA = 1.5
# pixel averages: N_GL Gauss-Legendre nodes on each sub-interval, and
# sub-intervals no wider than SUB_FRACTION dispersions. Gauss-Legendre's error
# on a Gaussian is about (Δ/σ)^(2n+1) (n!)⁴ (2n − 1)!! / ((2n + 1) ((2n)!)³)
# of its peak for n points over Δ: 3e-17 for 8 points over one σ. Measured
# against half-σ sub-intervals (the truths'), the weights agree to 1e-17
N_GL = 8
SUB_FRACTION = 1.0
# the first pass's outputs reach this factor times `band_reach` beyond the end pixels
BAND_MARGIN = 1.01
# largest upsampling of the handoff grid, for an LSF narrower than MIN_SIGMA steps
# of the first pass's working grid
MAX_FACTOR = 16
# outputs under an LSF denser than this many per σ of its Gaussian are not
# summed one by one: the smoothed spectrum is summed at knots this many per σ,
# uniform in u = ∫ dλ/σ, and interpolated to the outputs by a not-a-knot cubic
# spline in u (`BandedPlan`'s ``knots_per_sigma``). 8, the user's default
# (2026-12-17), errs by about 1e-6 of the local flux on native C3K; 4 by
# about 1.6e-5, at half the cost (tests/test_direct.py, test_knots_native_c3k)
KNOTS_PER_SIGMA = 8
# the knots reach this many knot intervals past the end outputs, as far as the
# input covers: the not-a-knot spline's end conditions err more near the end
# knots. Measured on separated lines, the end outputs' largest error is 6.6–9.4
# times the interior's with none, at most 1.10 times with 2, and 1.00 with 4
# (tests/test_accuracy.py, test_bounds_hold_on_knots)
KNOT_MARGIN = 4
# Gauss-Legendre points per knot interval in a pixel's average of the spline
_N_GL_KNOTS = 4
# an LSF of any shape: its transfer function is evaluated at up to this many
# wavelengths per call, which keeps each call's memory small. Each call's
# wavelengths and frequencies are padded to powers of two, so the calls take
# few shapes: eager JAX compiles each operation once per shape, which for a
# kernel such as `kernels.rotation_transfer` costs about 0.5 s
TRANSFER_BATCH = 4096
# `banded_weights` works on runs of consecutive outputs at once, in arrays
# padded to the run's widest band and most points; a run's largest array
# holds about this many elements (32 MB of float64)
CHUNK = 1 << 22


class Profile(NamedTuple):
    """The profile of an LSF or a PRF in λ, as the banded sums use it: ``K ⊗ G``, or G alone.

    Every field is a function of observed wavelength and static
    (`profile` makes one from an `instrument.LSF` or `instrument.PRF`).

    Attributes
    ----------
    sigma : callable
        Dispersion (Å) of the Gaussian G at an array of wavelengths (Å). A
        resolution the input already has is subtracted from it.
    transfer : callable or None
        The kernel K by its transfer function, ``transfer(nu, lam)``, at
        frequencies ``nu`` (cycles per Å) of shape ``(1, F)`` for the
        profile at wavelengths ``lam`` (Å) of shape ``(L, 1)``, with unit
        area, returning shape ``(L, F)``, real or complex. None for G alone.
    reach : callable or None
        Half-width (Å) of K at an array of wavelengths (Å), beyond which it
        is negligible. Given with ``transfer``, and only with it.
    """

    sigma: Callable
    transfer: Callable | None = None
    reach: Callable | None = None


def profile(instrument):
    """The `Profile` of an `instrument.LSF` or `instrument.PRF` given in λ."""
    if not isinstance(instrument, LSF | PRF) or instrument.in_velocity:
        raise TypeError("banded sums take an LSF or a PRF given in λ (sigma_lambda=)")
    reach = instrument.reach
    if reach is not None and not callable(reach):
        value = float(reach)
        reach = lambda lam: np.full(np.shape(lam), value)  # noqa: E731
    return Profile(instrument.sigma_function(), instrument.transfer, reach)


def _check_profile(profile, name):
    """Refuse anything but a `Profile` whose K has both its transfer function and its reach."""
    if not isinstance(profile, Profile):
        raise TypeError(f"{name} must be a Profile, not {type(profile).__name__}")
    if (profile.transfer is None) != (profile.reach is None):
        raise ValueError(f"{name}: a kernel K needs both its transfer and its reach")


def banded_weights(x0, step, kind, starts, ends, profile, centered="output"):
    """Static weights for outputs of a band-limited function smoothed by a profile.

    The function ``f`` is given by its values on the uniform grid
    ``x0 + step * k`` in the coordinate ``kind``, and read as band-limited.
    The profile ``L(λ, λ')``, from input λ' to output λ, is a Gaussian
    ``N(·; σ)`` whose dispersion σ (Å) varies with λ, or a kernel ``K`` of
    any shape convolved with it, ``K ⊗ N``. Each output is a weighted sum
    over the grid nodes ``λ_k`` within the profile's reach of it, in two
    parts:

        out = Σ_k ⟨L(λ, λ_k)⟩ f(λ_k) dλ_k

    + **inner**, the profile at a point λ from each node: a trapezoid sum
      over the nodes, exact for band-limited ``f`` once σ spans `MIN_SIGMA`
      grid steps, whatever ``K`` is (doc/lsf_and_prf.md). With
      ``t = λ − λ'``, ``L`` is

      - ``centered="output"``: ``(K ⊗ N)(t)`` with the widths at the
        output λ. Each output's weights are normalized to sum to 1, as they
        do in exact arithmetic.
      - ``centered="input"``: ``(K ⊗ N)(t)`` with the widths at the input
        λ'. The weights are not normalized: their sums differ from 1 at
        order (dσ/dλ)², and flux is conserved instead.

      A Gaussian alone is evaluated in closed form. ``K ⊗ N`` is
      ``2 Re ∫_0^∞ H_K(ν) H_N(ν) exp(2πiνt) dν``, by the trapezoid rule in
      ν: up to where ``H_N = exp(−NSIGMA²/2)``, in steps small enough that
      its aliases, at ``t ± m/Δν``, fall outside the band.

    + **outer**, ``⟨·⟩`` over λ: the average over the output's interval
      ``[a, b]`` (Å), by Gauss-Legendre quadrature on sub-intervals no wider
      than `SUB_FRACTION` dispersions; or, where ``a == b``, the value at
      that point. The caller sets the intervals: an LSF's pixels, or the
      points where its samples or a pixel response are taken (`BandedPlan`).

    The outputs are worked on in runs of consecutive ones, each in arrays
    padded to its widest band and most points (`CHUNK`).

    Parameters
    ----------
    x0, step : float
        The grid, in the coordinate ``kind``.
    kind : str
        ``"velocity"`` (x = c ln λ) or ``"wavelength"`` (x = λ).
    starts, ends : ndarray of shape ``(M,)``
        Each output's interval ``[a, b]`` (Å), increasing; ``a == b`` for a
        point.
    profile : Profile
        The profile: the Gaussian's σ (Å), and K if any.
    centered : {"output", "input"}, optional
        Which wavelength the profile takes its widths from, and is centered on.

    Returns
    -------
    node, out : ndarray of int
        Grid index and output index of each weight.
    weight : ndarray
        Weights; an output is ``Σ weight * f[node]`` over its entries.

    Raises
    ------
    ValueError
        If σ is less than `MIN_SIGMA` grid steps anywhere it is used, or if
        the profile's K has only one of its transfer function and its reach.
    """
    if centered not in CENTERED:
        raise ValueError(f"centered must be one of {CENTERED}, not {centered!r}")
    _check_profile(profile, "profile")
    a, b = np.asarray(starts, float), np.asarray(ends, float)
    sigma = _on_any_shape(profile.sigma)

    # each output's band: the grid nodes within the profile's reach of its interval
    reach = band_reach(a, b, profile, centered)
    first = np.ceil((to_coord(a - reach, kind) - x0) / step).astype(int)
    last = np.floor((to_coord(b + reach, kind) - x0) / step).astype(int)

    # what a run of outputs costs, per output: its padded points times its
    # nodes (a Gaussian), or its points and nodes times the frequencies at
    # which K ⊗ N is inverted, estimated from the widths at its ends
    scale = np.minimum(sigma(a), sigma(b))
    width = b - a
    points = np.where(width > 0, N_GL * np.ceil(width / (SUB_FRACTION * scale)), 1)
    nodes = last - first + 1
    if profile.transfer is None:
        cost, node_cost = nodes * points, 1
    else:
        span = width + 2 * reach
        freqs = np.ceil(NSIGMA / (2 * np.pi * scale) * span) + 1
        cost, node_cost = (nodes + points) * freqs, int(freqs.max())

    node, out, weight = [], [], []
    for run in _runs(cost.astype(int), first, last, node_cost):
        k, i, w = _run_weights(x0, step, kind, a[run], b[run], reach[run], first[run],
                               last[run], profile, centered)
        node.append(k)
        out.append(i + run.start)
        weight.append(w)
    return np.concatenate(node), np.concatenate(out), np.concatenate(weight)


def _on_any_shape(fn):
    """``fn``, a function of a 1-D array of wavelengths, applied elementwise to an array of any shape."""
    return lambda lam: np.asarray(fn(np.ravel(lam)), float).reshape(np.shape(lam))


def _runs(cost, first, last, node_cost):
    """Runs of consecutive outputs, as slices, whose padded arrays hold about `CHUNK` elements.

    A run of n outputs costs n times the largest ``cost`` among them, plus
    ``node_cost`` per node of the union of their bands, which some profiles
    evaluate at once. A single output may cost more.
    """
    runs, s = [], 0
    while s < cost.size:
        # a window long enough for a run of outputs that cost about as much as the first
        e = min(cost.size, s + 2 * CHUNK // max(cost[s], 1) + 1)
        union = np.maximum.accumulate(last[s:e]) - np.minimum.accumulate(first[s:e]) + 1
        n = np.arange(1, e - s + 1)
        fits = n * np.maximum.accumulate(cost[s:e]) + node_cost * union <= CHUNK
        n_run = max(1, np.count_nonzero(fits))
        runs.append(slice(s, s + n_run))
        s += n_run
    return runs


def _run_weights(x0, step, kind, a, b, reach, first, last, profile, centered):
    """`banded_weights` for a run of outputs, in arrays padded to its widest band and most points.

    Returns
    -------
    node, out, weight : ndarray
        As for `banded_weights`, with ``out`` counted from the run's first output.
    """
    sigma = _on_any_shape(profile.sigma)

    # the union of the bands' grid nodes, as wavelengths, and the trapezoid's
    # measure dλ = (dλ/dx) step at each
    k0 = first.min()
    x_u = x0 + step * np.arange(k0, last.max() + 1)
    match kind:
        case "velocity":
            lam_u = np.exp(x_u / CKMS)
            measure_u = step * lam_u / CKMS
        case "wavelength":
            lam_u = x_u
            measure_u = np.full(x_u.size, step)

    # each band's nodes, padded with its last one
    count = last - first + 1
    j = np.arange(count.max())
    valid = j < count[:, None]
    k = first[:, None] + np.minimum(j, count[:, None] - 1)
    lam_k, measure = lam_u[k - k0], measure_u[k - k0]

    # outer: points a + δ across each output, with weights ω (0 where padded);
    # the profile's widths are taken at those points or at the nodes
    if centered == "output":
        delta, omega = _average_points(b - a, np.minimum(sigma(a), sigma(b)))
        keep = omega > 0
        s = sigma(a[:, None] + delta)
        too_narrow = keep & (s < MIN_SIGMA * np.where(valid, measure, 0.0).max(axis=1)[:, None])
        s_min, s_u = s[keep].min(), None
    else:
        s_u = sigma(lam_u)
        s = s_u[k - k0]
        delta, omega = _average_points(b - a, np.where(valid, s, np.inf).min(axis=1))
        keep = omega > 0
        too_narrow = valid & (s < MIN_SIGMA * measure)
        s_min = s[valid].min()
    if np.any(too_narrow):
        i = np.flatnonzero(too_narrow.any(axis=1))[0]
        raise ValueError(
            f"the kernel is narrower than {MIN_SIGMA} grid steps near {0.5 * (a[i] + b[i]):.6g} Å, "
            "so the banded sum is not exact there")

    # inner: the profile at each point from every node, then the outer average
    if profile.transfer is None:
        # offsets from the nodes, without rounding the points to ~1e-12 Å near
        # 5000 Å: a − λ_k is exact for nearby floats
        t = (a[:, None] - lam_k)[:, None, :] + delta[:, :, None]
        s_t = s[:, :, None] if centered == "output" else s[:, None, :]
        w = np.einsum("cp,cpk->ck", omega, np.exp(-0.5 * (t / s_t)**2) / (np.sqrt(2 * np.pi) * s_t))
    else:
        span = np.max(b - a + 2 * reach)
        w = _kernel_weights(a, lam_k, delta, omega, keep, s, k - k0, lam_u, s_u, span, s_min,
                            profile.transfer)
    w = np.where(valid, w * measure, 0.0)
    if centered == "output":
        w /= w.sum(axis=1, keepdims=True)
    return k[valid], np.nonzero(valid)[0], w[valid]


def _frequencies(span, s_min):
    """Trapezoid nodes and weights in ν for inverting ``H_K H_N`` over offsets up to ``span`` apart.

    The step is ``1/span``, so each alias lies ``span`` away from its
    offset, beyond the kernel; the nodes reach at least to where ``H_N`` of
    the narrowest σ, ``s_min``, falls to ``exp(−NSIGMA²/2)``, and number a
    power of two. The weights fold in the factor 2 of ``2 Re ∫_0^∞``.
    """
    dnu = 1.0 / span
    n = int(np.ceil(NSIGMA / (2 * np.pi * s_min) / dnu)) + 1
    nu = dnu * np.arange(1 << (n - 1).bit_length())
    c = np.full(nu.size, 2 * dnu)
    c[0] = dnu
    return nu, c


def _kernel_transfer(transfer, nu, lam, s):
    """``H_K H_N`` at frequencies ``nu`` for the profile at wavelengths ``lam`` with Gaussian factors ``s``.

    K's ``transfer`` is called on up to `TRANSFER_BATCH` wavelengths at a
    time, each call padded to a power of two by repeating its last value, so
    the calls take few shapes.
    """
    h_k = []
    for i in range(0, lam.size, TRANSFER_BATCH):
        part = lam[i:i + TRANSFER_BATCH]
        padded = np.pad(part, (0, (1 << (part.size - 1).bit_length()) - part.size), mode="edge")
        # a K the same at every λ may return shape (1, F): broadcast it
        h = np.asarray(transfer(nu[None, :], padded[:, None]))
        h_k.append(np.broadcast_to(h, (padded.size, nu.size))[:part.size])
    return np.concatenate(h_k) * np.exp(-2 * (np.pi * s[:, None] * nu[None, :])**2)


def _kernel_weights(a, lam_k, delta, omega, keep, s, index, lam_u, s_u, span, s_min, transfer):
    """Inner weights for a run of outputs under ``K ⊗ N``, by inverting its transfer function.

    One frequency grid serves the run, with ``H_K H_N`` at every wavelength
    where the widths are taken: the outputs' points (output-centered), or
    the union of their bands' nodes ``lam_u``, with σ ``s_u`` and each
    band's nodes at ``index`` in it (input-centered; ``s_u`` is None for
    output-centered). Each weight is then
    ``Re Σ_ν c H(ν) exp(2πiν t)``, with ``t = (a − λ_k) + δ`` split into
    phases from the node to the output's start, and from there to its
    points:

    + output-centered: ``Σ_ν e^{2πiν(a − λ_k)} Σ_j ω_j c H_j(ν) e^{2πiνδ_j}``;
    + input-centered: ``Σ_ν e^{2πiν(a − λ_k)} c H_k(ν) Σ_j ω_j e^{2πiνδ_j}``.

    The frequencies are ``ν = f Δν`` from 0, so the sum over them is a
    polynomial in ``z = e^{2πiΔν(a − λ_k)}``, evaluated by Horner's rule:
    one complex exponential per node, not one per node and frequency.

    Returns
    -------
    w : ndarray of shape ``lam_k.shape``
        Weights before the trapezoid's measure.
    """
    nu, c = _frequencies(span, s_min)
    z = np.exp(2j * np.pi * nu[1] * (a[:, None] - lam_k))
    points = omega[..., None] * np.exp(2j * np.pi * delta[..., None] * nu)
    if s_u is None:
        h = np.zeros(delta.shape + nu.shape, complex)
        h[keep] = _kernel_transfer(transfer, nu, (a[:, None] + delta)[keep], s[keep]) * c
        g = (points * h).sum(axis=1)
        coefficient = lambda f: g[:, f, None]  # noqa: E731
    else:
        # by frequency, so each step of Horner's rule gathers from one row
        h = np.ascontiguousarray((_kernel_transfer(transfer, nu, lam_u, s_u) * c).T)
        p = points.sum(axis=1)
        coefficient = lambda f: h[f][index] * p[:, f, None]  # noqa: E731
    w = np.broadcast_to(coefficient(nu.size - 1), z.shape)
    for f in range(nu.size - 2, -1, -1):
        w = w * z + coefficient(f)
    return w.real


def _average_points(width, scale):
    """Offsets from each output's start, and weights, for its average over a pixel ``width`` (Å) wide.

    Gauss-Legendre, `N_GL` nodes on each of the equal sub-intervals no wider
    than `SUB_FRACTION` times ``scale`` (Å); each output's weights sum to 1.
    A point sample (``width == 0``) is the offset 0, with weight 1. Outputs
    with fewer points than the most are padded with offset 0 and weight 0.

    Parameters
    ----------
    width, scale : ndarray of shape ``(M,)``

    Returns
    -------
    delta, omega : ndarray of shape ``(M, P)``
    """
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(N_GL)
    n_sub = np.where(width > 0, np.ceil(width / (SUB_FRACTION * scale)), 1).astype(int)
    n_points = np.where(width > 0, N_GL * n_sub, 1)
    p = np.arange(n_points.max())
    sub, g = p // N_GL, p % N_GL
    h = (width / n_sub)[:, None]
    delta = (sub + 0.5) * h + 0.5 * h * gl_nodes[g]
    omega = np.where(width[:, None] > 0, gl_weights[g] / (2 * n_sub[:, None]), 1.0)
    keep = p < n_points[:, None]
    return np.where(keep, delta, 0.0), np.where(keep, omega, 0.0)


def _half_width(lam, profile):
    """Half-width (Å) of the profile at wavelengths ``lam``: `NSIGMA` σ, plus K's half-width if any."""
    half = NSIGMA * profile.sigma(lam)
    return half if profile.reach is None else half + profile.reach(lam)


def _widest(lo, hi, n, profile):
    """The largest half-width of the profile at ``n`` points across each interval ``[lo, hi]`` (Å).

    Worked on in blocks of about `CHUNK` points.
    """
    out = np.empty(lo.size)
    t = np.linspace(0.0, 1.0, n)
    rows = max(1, CHUNK // n)
    for i in range(0, lo.size, rows):
        lam = lo[i:i + rows, None] + (hi - lo)[i:i + rows, None] * t
        out[i:i + rows] = _half_width(lam.ravel(), profile).reshape(lam.shape).max(axis=1)
    return out


def band_reach(a, b, profile, centered="output"):
    """How far (Å) the band of samples that output ``[a, b]`` reads reaches beyond its ends.

    A point at λ is the interval ``[λ, λ]``. The reach is the profile's
    half-width, `NSIGMA` dispersions of its Gaussian plus K's half-width:
    of the outputs in the interval (output-centered), or of the widest
    input whose profile reaches it (input-centered). Each input reaches its
    own half-width, so the band is widened until the largest half-width
    inside it no longer grows.

    Parameters
    ----------
    a, b : float or ndarray
        The outputs' intervals (Å): pixels' edges, or points twice.
    profile : Profile
        The profile (`banded_weights`).
    centered : {"output", "input"}, optional
        The profile's convention (`banded_weights`).

    Returns
    -------
    reach : float or ndarray, shaped like ``a``
    """
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    lo, hi = a.ravel(), b.ravel()
    reach = _widest(lo, hi, 9, profile)
    if centered == "input":
        grow = np.arange(reach.size)
        while grow.size:
            wider = _widest(lo[grow] - reach[grow], hi[grow] + reach[grow], 257, profile)
            more = wider > reach[grow]
            reach[grow[more]] = wider[more]
            grow = grow[more]
    return reach.reshape(a.shape)[()]


def _knot_end(edge, sign, limit, sigma, per_sigma, effective, centered):
    """Where the knots end: `KNOT_MARGIN` knot intervals past an end output, or short of that.

    ``edge`` is the end output's outer edge (Å) and ``sign`` the direction
    away from the outputs (−1 below them, +1 above). The end knot's band, its
    profile's reach widened by `BAND_MARGIN`, must lie within ``limit`` (Å),
    the first pass's outputs; where it would not, the end knot is pulled back
    until it does, but never inside ``edge``.
    """
    end = edge + sign * KNOT_MARGIN * float(sigma(np.array([edge]))[0]) / per_sigma
    for _ in range(8):
        band = BAND_MARGIN * band_reach(end, end, effective, centered)
        if sign * (limit - (end + sign * band)) >= 0:
            return end
        # back by the overshoot; the band changes a little with the knot
        end = limit - sign * band
        if sign * (end - edge) <= 0:
            return edge
    return edge


def _knots(lo, hi, sigma, per_sigma):
    """Knots uniform in ``u = ∫ dλ/σ`` from ``lo`` to ``hi`` (Å), at least ``per_sigma`` per σ.

    u is integrated by the trapezoid rule on a table of steps no wider than
    half the narrowest σ, and mapped both ways by cubic splines, so the map
    is smooth. Its exact values do not matter, only that a knot interval
    is about σ/``per_sigma`` wide everywhere. The end knots fall on ``lo``
    and ``hi`` (`_knot_end` places them past the outputs).

    Returns
    -------
    lam : ndarray
        The knots (Å), at least 4.
    to_knot : callable
        λ (Å) to position in knot intervals from the first knot.
    to_lam : callable
        The inverse, and its derivative as ``to_lam(t, 1)``.
    """
    probe = np.linspace(lo, hi, 1025)
    n_table = int(np.ceil((hi - lo) / (0.5 * np.min(sigma(probe))))) + 1
    lam = np.linspace(lo, hi, max(n_table, 4))
    inv = 1.0 / sigma(lam)
    u = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(lam))])
    n = max(4, int(np.ceil(u[-1] * per_sigma)) + 1)
    t = u * (n - 1) / u[-1]
    to_knot, to_lam = CubicSpline(lam, t), CubicSpline(t, lam)
    knots = to_lam(np.arange(n, dtype=float))
    knots[[0, -1]] = lo, hi
    return knots, to_knot, to_lam


def _spline_weights(n, t, lo=None, hi=None, to_lam=None):
    """Static weights of a not-a-knot cubic spline through ``n`` uniform knots, at points or over intervals.

    On knot interval j, at ``s = t − j``, the spline is
    ``(1 − s) v_j + s v_{j+1} + ((1 − s)³ − (1 − s)) m_j + (s³ − s) m_{j+1}``,
    for values v at the knots and m = (Δt²/6) × its second derivative
    (`_second_derivatives`). The weights apply to the concatenation
    ``[v, m]``.

    Parameters
    ----------
    n : int
        The number of knots.
    t : ndarray of shape ``(M,)``
        Point positions, in knot intervals from the first knot; or None, for
        intervals ``[lo, hi]``.
    lo, hi : ndarray of shape ``(M,)``, optional
        Intervals (positions in knot intervals), averaged in λ: the spline
        is integrated against ``dλ/dt`` (``to_lam(t, 1)``) by `_N_GL_KNOTS`
        Gauss-Legendre points on each knot interval it overlaps, and
        divided by the integral of ``dλ/dt`` alone, so constants are kept.

    Returns
    -------
    index, out : ndarray of int
        Entries of ``[v, m]`` and the output each weight belongs to.
    weight : ndarray
    """
    def basis(t):
        j = np.clip(np.floor(t).astype(int), 0, n - 2)
        s, r = t - j, 1 - (t - j)
        index = np.stack([j, j + 1, n + j, n + j + 1], axis=-1)
        return index, np.stack([r, s, r**3 - r, s**3 - s], axis=-1)

    if t is not None:
        index, weight = basis(np.asarray(t, float))
        out = np.repeat(np.arange(t.size), 4)
        return index.ravel(), out, weight.ravel()
    # the knot intervals each output interval overlaps, and the overlaps
    first = np.clip(np.floor(lo).astype(int), 0, n - 2)
    count = np.clip(np.ceil(hi).astype(int), 1, n - 1) - first
    out = np.repeat(np.arange(lo.size), count)
    j = first[out] + np.arange(out.size) - np.repeat(np.cumsum(count) - count, count)
    a, b = np.maximum(lo[out], j), np.minimum(hi[out], j + 1)
    g, wg = np.polynomial.legendre.leggauss(_N_GL_KNOTS)
    mid, half = 0.5 * (a + b), 0.5 * np.clip(b - a, 0, None)
    points = mid[:, None] + half[:, None] * g
    measure = half[:, None] * wg * to_lam(points, 1)
    index, weight = basis(points)
    weight = weight * measure[..., None]
    norm = np.bincount(out, weights=measure.sum(axis=1), minlength=lo.size)
    weight = weight / norm[out][:, None, None]
    out = np.repeat(out, _N_GL_KNOTS * 4)
    # one weight per output and entry of [v, m]: an interval's points share them
    key, inverse = np.unique(out * (2 * n) + index.ravel(), return_inverse=True)
    return key % (2 * n), key // (2 * n), np.bincount(inverse, weights=weight.ravel())


def _second_derivatives(v, solve):
    """``m = (Δt²/6) s''`` at the knots of the not-a-knot cubic spline ``s`` through values ``v``.

    At interior knots, ``m_{i−1} + 4 m_i + m_{i+1} = v_{i−1} − 2 v_i + v_{i+1}``;
    not-a-knot at the second knot from each end, ``m_0 = 2 m_1 − m_2``,
    keeps the system tridiagonal once substituted. ``solve`` holds its
    three diagonals, for knots 1 to n − 2.
    """
    dl, d, du = solve
    rhs = v[:-2] - 2 * v[1:-1] + v[2:]
    inner = tridiagonal_solve(dl, d, du, rhs[:, None])[:, 0]
    return jnp.concatenate([2 * inner[:1] - inner[1:2], inner, 2 * inner[-1:] - inner[-2:-1]])


def effective_sigma(sigma, sigma_in=None, z_range=(0.0, 0.0)):
    """The instrument's Gaussian factor less the input's resolution, in quadrature, in the observed frame.

    Parameters
    ----------
    sigma : callable
        Dispersion (Å) of the Gaussian factor of the instrument's LSF or
        pixel response (`Profile`) at an array of observed wavelengths (Å).
    sigma_in : tuple of ndarray ``(wave, sigma)``, optional
        The input's resolution, as for `BandedPlan`; None for none.
    z_range : tuple of float, optional
        Smallest and largest redshift.

    Returns
    -------
    sigma_eff : callable
        ``sqrt(σ(λ)² − ((1 + z) σ_in(λ / (1 + z)))²)`` (Å) at an array of
        observed λ. It raises ValueError where that is not positive, or
        where the input's resolution in the observed frame changes over
        ``z_range``.
    """
    z_lo, z_hi = z_range

    def sigma_eff(lam):
        """The Gaussian factor less the input's resolution, in quadrature (Å), at observed ``lam``."""
        var = sigma(lam)**2
        if sigma_in is not None:
            wave_tab, sigma_tab = sigma_in
            s_lo = (1 + z_lo) * np.interp(lam / (1 + z_lo), wave_tab, sigma_tab)
            s_hi = (1 + z_hi) * np.interp(lam / (1 + z_hi), wave_tab, sigma_tab)
            if np.any(np.abs(s_hi - s_lo) > 1e-9 * s_lo):
                raise ValueError("the input's resolution in the observed frame changes "
                                 "over z_range, so it cannot be removed from a static profile")
            var = var - s_lo**2
        if np.any(var <= 0):
            raise ValueError("the profile's Gaussian must be broader than the input's "
                             "resolution everywhere (σ_eff² ≤ 0); a profile of another shape "
                             "needs a Gaussian factor (doc/lsf_and_prf.md)")
        return np.sqrt(var)
    return sigma_eff


class BandedPlan:
    """Static plan: kernels of constant width by FFT, then an LSF or PRF in λ, directly.

    The instrument is given by its type (doc/lsf_and_prf.md):

    - an `instrument.LSF` in λ, before the detector's pixels. The outputs are
      its averages over the output pixels, or point samples at the output
      wavelengths. Outputs denser than ``knots_per_sigma`` per σ of its
      Gaussian are not summed one by one: the smoothed spectrum is summed at
      knots that many per σ, uniform in ``u = ∫ dλ/σ``, and the outputs
      interpolated from them by a not-a-knot cubic spline in u, or, for
      pixels, its average over each pixel in λ. That is done when the
      outputs are that dense anywhere and the knots are fewer than the
      outputs.
    - an `instrument.PRF`, which already includes the pixels. Each output is
      the response of its pixel, centered on the pixel's midpoint in λ,
      about which an ideal pixel's response to an LSF of constant width is
      symmetric. It is not averaged again. `Pixels` outputs only.

    Either is a Gaussian, or a kernel K of any shape convolved with one
    (doc/methods.md, Banded sums), whose scale and shape may vary with λ, in
    either convention, ``centered="output"`` or ``"input"``.

    Parameters
    ----------
    source : Samples or Pixels
        The input, rest frame (`fft.FFTPlan`). Its resolution, if any, is
        subtracted from the instrument's Gaussian in quadrature, in the
        observed frame, where it is ``(1 + z) σ_in(λ / (1 + z))``. That must
        not change over ``z_range``, as for an input of constant R.
    target : Samples or Pixels
        The output, observed frame: point samples (LSF only), or pixels.
    kind : str
        Working coordinate of the first pass, ``"velocity"`` or
        ``"wavelength"`` (`fft.FFTPlan`).
    reach : float
        Largest half-width of the first pass's kernels (σ_v, rotation), in
        coordinate units (`fft.FFTPlan`). The profile's own reach is added here.
    instrument : LSF or PRF
        The instrument, in λ (``sigma_lambda=``), static.
    z_range : tuple of float, optional
        Smallest and largest redshift the plan must hold (velocity only).
    knots_per_sigma : float or None, optional
        With an LSF: outputs denser than this many per σ of its Gaussian are
        interpolated from banded sums at knots (`KNOTS_PER_SIGMA` = 8 by
        default); None sums every output itself. A PRF's outputs are always
        summed one by one.

    Attributes
    ----------
    nu : ndarray
        Frequencies at which callers evaluate the first pass's transfer function.
    centers : ndarray of shape ``(M,)``
        Where the outputs are (Å): an LSF's samples; the midpoints of the
        edges in λ, where a PRF is centered; or, for an LSF's pixel averages,
        the midpoints in the coordinate ``kind``.
    plan : fft.FFTPlan
        The first pass.
    factor : int
        Upsampling of the first pass's working grid for the handoff: the
        smallest for which σ_eff spans `MIN_SIGMA` of its steps, 1 for most
        inputs.
    knots : ndarray or None
        Where the banded sums are taken (Å) when the outputs are interpolated
        from knots; None when each output is summed itself.
    knot_margins : tuple of float or None
        How many knot intervals the knots reach past the first and the last
        output: `KNOT_MARGIN`, or less where the input does not cover that
        much more; None without knots.

    Raises
    ------
    TypeError
        If ``instrument`` is not an LSF or PRF in λ, or the input or output
        is not `Samples` or `Pixels`.
    ValueError
        If a PRF is given `Samples` outputs or ``knots_per_sigma``; if the
        profile's Gaussian is not broader than the input's resolution
        everywhere (σ_eff² ≤ 0), if σ_eff is narrower than `MIN_SIGMA` steps
        of a grid `MAX_FACTOR` times finer than the first pass's, or if the
        input's resolution in the observed frame changes over ``z_range``.
    """

    def __init__(self, source, target, kind, reach, instrument, z_range=(0.0, 0.0),
                 knots_per_sigma=KNOTS_PER_SIGMA):
        centered = instrument.centered if isinstance(instrument, LSF | PRF) else None
        lsf = isinstance(instrument, LSF)
        profile_ = profile(instrument)
        if knots_per_sigma is not None and not knots_per_sigma > 0:
            raise ValueError(f"knots_per_sigma must be positive, or None, not {knots_per_sigma!r}")
        if not lsf and knots_per_sigma != KNOTS_PER_SIGMA:
            raise ValueError("a PRF's outputs are always summed one by one: "
                             "knots_per_sigma applies to an LSF only")
        if not isinstance(target, Samples | Pixels):
            raise TypeError(f"the output must be Samples or Pixels, not {type(target).__name__}")
        target.check_output()
        sample = isinstance(target, Samples)
        if sample and not lsf:
            raise ValueError("a PRF already includes the pixels, so its outputs are the pixels' "
                             "values: give Pixels outputs")
        wave_out = target.wave if sample else target.edges
        # where the outputs are centered: an LSF's samples where given, a PRF
        # at the midpoints in λ, an LSF's pixels at the midpoints in kind
        if sample:
            self.centers = wave_out
        elif lsf:
            self.centers = midpoints(wave_out, kind)
        else:
            self.centers = midpoints(wave_out, "wavelength")
        # the input's resolution as a rest-frame table spanning the outputs at every z
        sigma_in = source.resolution_table((wave_out[0] / (1 + z_range[1]),
                                            wave_out[-1] / (1 + z_range[0])))
        effective = profile_._replace(sigma=effective_sigma(profile_.sigma, sigma_in, z_range))
        # each output's interval in λ: an LSF's pixel, or a point at the center
        # for an LSF's samples and for a PRF
        if lsf and not sample:
            a, b = wave_out[:-1], wave_out[1:]
        else:
            a = b = self.centers
        output = "sample" if sample else None

        # outputs under an LSF denser than knots_per_sigma per σ anywhere, if
        # the knots are fewer: banded sums at knots uniform in u = ∫ dλ/σ, σ
        # the LSF's Gaussian as given (the outputs are smoothed by all of it),
        # then the spline (_spline_weights)
        self.knots, self._spline, self.knot_margins = None, None, None
        if lsf and knots_per_sigma is not None and self.centers.size > 1:
            spacing = b - a if output is None else np.gradient(self.centers)
            if np.any(profile_.sigma(self.centers) > knots_per_sigma * spacing):
                # KNOT_MARGIN knot intervals past the end outputs, or as far as the
                # first pass's input covers their bands
                x_lo, x_hi = output_range(source, kind, reach, z_range)
                room = (np.exp(np.array([x_lo, x_hi]) / CKMS) if kind == "velocity"
                        else np.array([x_lo, x_hi]))
                ends = [_knot_end(edge, sign, room[i], profile_.sigma, knots_per_sigma,
                                  effective, centered)
                        for i, (edge, sign) in enumerate([(a[0], -1), (b[-1], 1)])]
                knots, to_knot, to_lam = _knots(*ends, profile_.sigma, knots_per_sigma)
                if knots.size < self.centers.size:
                    self.knot_margins = (float(to_knot(a[0])),
                                         float(knots.size - 1 - to_knot(b[-1])))
                    n = knots.size
                    index, out, weight = (
                        _spline_weights(n, to_knot(self.centers)) if output == "sample" else
                        _spline_weights(n, None, to_knot(a), to_knot(b), to_lam))
                    diagonal = np.full(n - 2, 4.0)
                    diagonal[[0, -1]] = 6.0
                    off = np.ones(n - 2)
                    off[[0, -1]] = 0.0
                    self.knots, a, b = knots, knots, knots
                    self._spline = (index, out, weight, (off, diagonal, off))

        # first pass: its outputs span every output's band, with a 1% margin on
        # the reach of the end outputs
        lo = a[0] - BAND_MARGIN * band_reach(a[0], b[0], effective, centered)
        hi = b[-1] + BAND_MARGIN * band_reach(a[-1], b[-1], effective, centered)
        self.plan = FFTPlan(source, np.array([lo, hi]), kind, reach, z_range=z_range)
        self.nu = self.plan.nu
        # the handoff grid: the first pass's working grid, upsampled exactly (in
        # Fourier space) until σ_eff spans MIN_SIGMA of its steps wherever the
        # weights use it, whatever K is. Output-centered: in each output, against
        # the step at the far end of its band; input-centered: at every node of
        # the bands
        x_nodes = self.plan.x0 + self.plan.dx * np.arange(self.plan.n_data)
        lam_nodes = np.exp(x_nodes / CKMS) if kind == "velocity" else x_nodes
        if centered == "output":
            span = (a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 9)).ravel()
            far = b + _half_width(span, effective).reshape(-1, 9).max(axis=1)
            s = effective.sigma(span).reshape(-1, 9).min(axis=1)
        else:
            far = lam_nodes[(lam_nodes >= lo) & (lam_nodes <= hi)]
            s = effective.sigma(far)
        step = self.plan.dx * (far / CKMS if kind == "velocity" else 1.0)
        self.factor = max(1, int(np.ceil(MIN_SIGMA / np.min(s / step))))
        if self.factor > MAX_FACTOR:
            raise ValueError(f"the kernel is narrower than {MIN_SIGMA} steps of a grid "
                             f"{MAX_FACTOR} times finer than the first pass's: the profile "
                             "is too close to the input's resolution")

        # second pass: static weights on the handoff grid
        dx = self.plan.dx / self.factor
        self._node, self._id, self._weight = banded_weights(
            self.plan.x0, dx, kind, a, b, effective, centered)
        x_band = self.plan.x0 + dx * np.array([self._node.min(), self._node.max()])
        if np.any((x_band < to_coord(lo, kind)) | (x_band > to_coord(hi, kind))):
            raise RuntimeError("a pixel's band leaves the first pass's outputs")

    def __call__(self, flux, transfer, z=0.0, mean=0.0):
        """Smooth ``flux`` and return its pixel values (or samples).

        Parameters
        ----------
        flux : array of shape ``(N,)``
            Input flux on ``wave_in``.
        transfer : array of shape ``(len(nu),)``
            Product of the first pass's transfer functions at `nu` (ones for
            none). The instrument is applied by the plan.
        z : float, optional
            Redshift, within ``z_range`` (not checked; see `fft.FFTPlan`).
        mean : float, optional
            Mean of the first pass's kernels' product (coordinate units; 0 for
            symmetric kernels), for the restored straight line (`fft.FFTPlan`).

        Returns
        -------
        out : array of shape ``(M,)``
        """
        y = self.plan.working(flux, transfer, z, self.factor, mean)
        if self._spline is None:
            return jax.ops.segment_sum(y[self._node] * self._weight, self._id,
                                       num_segments=self.centers.size)
        # banded sums at the knots, then the spline through them to the outputs
        index, out, weight, solve = self._spline
        v = jax.ops.segment_sum(y[self._node] * self._weight, self._id,
                                num_segments=self.knots.size)
        vm = jnp.concatenate([v, _second_derivatives(v, solve)])
        return jax.ops.segment_sum(vm[index] * weight, out, num_segments=self.centers.size)
