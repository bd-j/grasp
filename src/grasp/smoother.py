"""The public plan: smoothing by named physical quantities.

A `Smoother` is built once, from a description of the input and of the
output (`grasp.sampling`), the instrument (`grasp.instrument`) and bounds
on the parameters that will vary. It is then called many times with a flux
and the parameters' values. The call is jitted, and differentiable in the
flux, σ_v, h₃, h₄, v sin i, ε, ζ and z.

The kernels are named, not composed by the caller: a Gaussian of
dispersion σ_v, or with h₃ and h₄ the Gauss-Hermite series about it,
rotation (v sin i, with limb darkening ε), and radial-tangential
macroturbulence (ζ), all in velocity. Kernels that share a coordinate are
combined by multiplying their transfer functions before any transform, so
one FFT applies all of them, together with an LSF of constant velocity
width and output pixels of one width in velocity. The plan is chosen by
rule:

- a `Stitched` input: `stitched.StitchedPlan`, one spectrum per segment;
- an LSF or PRF in λ: `direct.BandedPlan`, the kernels by FFT and then the
  instrument by banded sums;
- otherwise: `pixels.PixelPlan`, in velocity, one FFT.

`Smoother.summary` states every assumption and choice the plan made.
Kernels of other shapes, and kernels of constant width in λ applied by FFT,
go through the plans directly.
"""

import jax
import jax.numpy as jnp
import numpy as np

from grasp import kernels
from grasp.direct import KNOTS_PER_SIGMA, NSIGMA, BandedPlan
from grasp.fft import INTERPOLATION, OVERSAMPLE_IN, UPSAMPLE
from grasp.grids import lattice, to_coord
from grasp.instrument import LSF, PRF
from grasp.pixels import PixelPlan
from grasp.readings import BANDLIMITED
from grasp.resolution import CKMS, subtract_quadrature
from grasp.sampling import Pixels, Samples, Stitched
from grasp.stitched import StitchedPlan

__all__ = ["BOUNDS", "H_BOUND_MAX", "Smoother"]

# the parameters a Smoother takes bounds for: the largest σ_v, v sin i and ζ
# (km/s), the largest |h₃| and |h₄|, and the range of z. ε needs none: it is
# checked against [0, 1]
BOUNDS = ("sigma_v", "vsini", "zeta", "h3", "h4", "z")
# the largest bound on |h₃| or |h₄|: far beyond observed profiles (|h| ≲ 0.15),
# and well short of h₄ = −4/√6, where the series' area vanishes
H_BOUND_MAX = 0.5


class Smoother:
    """Static plan for smoothing by named kernels, an instrument and a redshift, with a jitted call.

    Parameters
    ----------
    source : Samples, Pixels or Stitched
        The input, in the rest frame: what its values are, what lies between
        them (its reading), and its own resolution (`grasp.sampling`).
    target : Samples or Pixels
        The output, in the observed frame: point values of the smoothed
        spectrum at ``target.wave``, or its averages over the pixels between
        ``target.edges``, as a detector measures them.
    lsf : LSF, optional
        The instrument's line-spread function, before the pixels: constant
        in velocity (``LSF(sigma_v=...)``, one FFT with the kernels) or in λ
        (``LSF(sigma_lambda=...)``, banded sums). Static.
    prf : PRF, optional
        The instrument's pixel response function, which includes the pixels
        (`Pixels` outputs only). Static. At most one of ``lsf`` and ``prf``;
        neither for no instrument.
    bounds : dict, optional
        The traced parameters, by name, with their bounds: the largest
        ``"sigma_v"``, ``"vsini"`` and ``"zeta"`` (km/s), the largest
        ``|h3|`` and ``|h4|`` (at most `H_BOUND_MAX`; with ``"sigma_v"``
        only, as they shape its kernel into the Gauss-Hermite series), and
        the range ``"z"``, a pair ``(z_min, z_max)``. Only the parameters
        named here are taken by the call, with ``"epsilon"`` (ε) for
        ``"vsini"``. They set the plan's reach and redshift range. None (the
        default) for no kernels and z = 0.
    interpolation : {"cubic", "linear", "bandlimited"}, optional
        With no instrument in λ: how the outputs are evaluated from the
        smoothed spectrum (`fft.FFTPlan`). The cubic B-spline (the default),
        linear interpolation, or the exact value of the band-limited
        spectrum. With an instrument in λ the outputs are banded sums, and
        this does not apply.
    upsample : int, optional
        With no instrument in λ, for ``"cubic"`` and ``"linear"``: the grid
        the outputs are interpolated from has a step of ``h / upsample``, h
        the input's spacing, 4 by default. Accuracy against speed: each
        halving of the step makes the outputs 16 times (cubic) or 4 times
        (linear) more accurate, and a call about twice as costly.
    knots_per_sigma : float or None, optional
        With an LSF in λ: outputs denser than this many per σ of its
        Gaussian are interpolated from banded sums at knots this many per σ
        (`direct.BandedPlan`), 8 by default; None sums every output itself.
        Accuracy against speed: about 1e-6 of the local flux at 8 on native
        C3K, and 2e-5 at 4, at about half the cost.

    Attributes
    ----------
    plan : pixels.PixelPlan, direct.BandedPlan or stitched.StitchedPlan
        The plan that smooths.
    valid : ndarray of bool, shape ``(M,)``
        False for the outputs near a jump of a stitched input; True
        everywhere for other inputs.

    Raises
    ------
    ValueError
        For an unknown or non-positive bound, or a ``z`` bound that is not a
        pair ``-1 < z_min ≤ z_max``; if both ``lsf`` and ``prf`` are given;
        if the input's resolution is in λ with no instrument in λ, or has
        nothing to be removed from (no ``sigma_v`` bound, no instrument); if
        ``interpolation`` or ``upsample`` is given with an instrument in λ,
        or ``knots_per_sigma`` with no LSF in λ; and as the plans do.
    TypeError
        If the input, output or instrument is of the wrong type.
    """

    def __init__(self, source, target, *, lsf=None, prf=None, bounds=None,
                 interpolation=INTERPOLATION, upsample=UPSAMPLE,
                 knots_per_sigma=KNOTS_PER_SIGMA):
        if not isinstance(source, Samples | Pixels | Stitched):
            raise TypeError(f"the input must be Samples, Pixels or Stitched, "
                            f"not {type(source).__name__}")
        if not isinstance(target, Samples | Pixels):
            raise TypeError(f"the output must be Samples or Pixels, not {type(target).__name__}")
        target.check_output()
        self.source, self.target = source, target

        # the traced parameters and their bounds
        bounds = dict(bounds or {})
        unknown = sorted(set(bounds) - set(BOUNDS))
        if unknown:
            raise ValueError(f"unknown bounds {unknown}: bounds are taken for {BOUNDS}")
        for name in ("sigma_v", "vsini", "zeta"):
            if name in bounds and not bounds[name] > 0:
                raise ValueError(f"the bound on {name} must be positive")
        for name in ("h3", "h4"):
            if name in bounds and not 0 < bounds[name] <= H_BOUND_MAX:
                raise ValueError(f"the bound on |{name}| must be in (0, {H_BOUND_MAX}]")
            if name in bounds and "sigma_v" not in bounds:
                raise ValueError(f"{name} shapes the velocity Gaussian: bound sigma_v too")
        z_range = tuple(float(z) for z in bounds.get("z", (0.0, 0.0)))
        if len(z_range) != 2 or not -1 < z_range[0] <= z_range[1]:
            raise ValueError("bounds['z'] must be a pair (z_min, z_max), -1 < z_min <= z_max")
        self._bounds = bounds
        self._z_range = z_range
        self._names = set(bounds) | ({"epsilon"} if "vsini" in bounds else set())

        # the instrument: in velocity, fused into the kernels' product, or in λ
        if lsf is not None and prf is not None:
            raise ValueError("give the instrument as at most one of lsf= (before the pixels) "
                             "and prf= (pixels included)")
        if lsf is not None and not isinstance(lsf, LSF):
            raise TypeError(f"lsf must be an LSF, not {type(lsf).__name__}")
        if prf is not None and not isinstance(prf, PRF):
            raise TypeError(f"prf must be a PRF, not {type(prf).__name__}")
        self.instrument = lsf if prf is None else prf
        self._lsf_v = lsf if lsf is not None and lsf.in_velocity else None
        in_lambda = self.instrument is not None and self._lsf_v is None
        if in_lambda and (interpolation, upsample) != (INTERPOLATION, UPSAMPLE):
            raise ValueError("with an instrument in λ, the outputs are banded sums on the "
                             "working grid: interpolation= and upsample= do not apply")
        if not (in_lambda and lsf is not None) and knots_per_sigma != KNOTS_PER_SIGMA:
            raise ValueError("knots_per_sigma applies to an LSF in λ only")
        self._knobs = dict(interpolation=interpolation, upsample=upsample,
                           knots_per_sigma=knots_per_sigma)

        # the input's resolution, per segment: with an instrument in λ the plan
        # removes it from the instrument; otherwise it is removed from the
        # velocity Gaussian in each call, as a dispersion in km/s
        segments = source.segments if isinstance(source, Stitched) else (source,)
        self._sigma_in = [None] * len(segments)
        if not in_lambda:
            if any(s.sigma_lambda is not None for s in segments):
                raise ValueError("an input's resolution in λ (sigma_lambda) is removed from an "
                                 "instrument in λ only; with none, give sigma_v (km/s)")
            self._sigma_in = [None if s.sigma_v is None else float(s.sigma_v) for s in segments]
            has_gaussian = "sigma_v" in bounds or (self._lsf_v is not None
                                                   and self._lsf_v.sigma_v > 0)
            if any(s is not None for s in self._sigma_in) and not has_gaussian:
                raise ValueError("the input's resolution is removed from a Gaussian: bound "
                                 "sigma_v, or give an instrument with one")

        # the reach of the kernels the FFT applies: the velocity Gaussian, moved by
        # the Gauss-Hermite series' largest mean, rotation, macroturbulence (out to
        # NSIGMA of its widest component, exp(-(t/ζ)²)) and K
        s_lsf = 0.0 if self._lsf_v is None else self._lsf_v.sigma_v
        shift = abs(kernels.gauss_hermite_mean(bounds.get("sigma_v", 0.0), bounds.get("h3", 0.0),
                                               -bounds.get("h4", 0.0)))
        reach = (NSIGMA * np.hypot(bounds.get("sigma_v", 0.0), s_lsf) + shift
                 + bounds.get("vsini", 0.0)
                 + NSIGMA * bounds.get("zeta", 0.0) / np.sqrt(2)
                 + (0.0 if self._lsf_v is None or self._lsf_v.reach is None
                    else float(self._lsf_v.reach)))
        self.reach = reach

        # the plan, by rule
        output_grid = {} if in_lambda else dict(interpolation=interpolation, upsample=upsample)
        knots = dict(knots_per_sigma=knots_per_sigma) if in_lambda else {}
        if isinstance(source, Stitched):
            self.plan = StitchedPlan(source, target, reach,
                                     instrument=self.instrument if in_lambda else None,
                                     z_range=z_range, **output_grid, **knots)
            self.valid = self.plan.valid
        elif in_lambda:
            self.plan = BandedPlan(source, target, "velocity", reach, self.instrument,
                                   z_range=z_range, **knots)
            self.valid = np.ones(self.plan.centers.size, bool)
        else:
            self.plan = PixelPlan(source, target, "velocity", reach, z_range=z_range,
                                  **output_grid)
            self.valid = np.ones(self.plan.centers.size, bool)
        self._stitched = isinstance(source, Stitched)
        self._in_lambda = in_lambda
        self._smooth = jax.jit(self._apply)

    def __call__(self, flux, **params):
        """Smooth ``flux``; NaN everywhere if a parameter is outside its bounds.

        Parameters
        ----------
        flux : array of shape ``(N,)``
            The input's values.
        **params : float or array
            Exactly the parameters given bounds, by name: ``sigma_v``,
            ``h3`` and ``h4``, ``vsini`` with ``epsilon``, ``zeta`` (km/s),
            and ``z``. Each is traced. Outside ``[0, bound]`` (h₃, h₄:
            ``[−bound, bound]``; ε: ``[0, 1]``; z: its range), or with a
            velocity Gaussian narrower than the input's resolution, every
            output is NaN.

        Returns
        -------
        out : array of shape ``(M,)``

        Raises
        ------
        TypeError
            If a parameter given bounds is missing, or one given none is
            passed.
        """
        if set(params) != self._names:
            problems = []
            if missing := self._names - set(params):
                problems.append(f"missing {sorted(missing)}")
            if extra := set(params) - self._names:
                problems.append(f"no bounds for {sorted(extra)}")
            raise TypeError(f"this Smoother takes exactly {sorted(self._names)}: "
                            + "; ".join(problems))
        return self._smooth(flux, params)

    def _gaussian(self, params):
        """The velocity Gaussian's σ (km/s) before the input's resolution is removed, or None."""
        g = params.get("sigma_v")
        lsf = self._lsf_v
        if lsf is not None and lsf.sigma_v > 0:
            # hypot has a finite gradient here, as lsf.sigma_v > 0
            g = lsf.sigma_v if g is None else jnp.hypot(g, lsf.sigma_v)
        return g

    def _transfer(self, nu, params, sigma_in):
        """The product of the velocity kernels' transfer functions at ``nu``, ``sigma_in`` (km/s) removed."""
        H = jnp.ones(nu.shape)
        g = self._gaussian(params)
        if g is not None:
            if sigma_in is not None:
                g = subtract_quadrature(g, sigma_in)
            H = H * kernels.gaussian_transfer(nu, g)
        if "h3" in params or "h4" in params:
            # the series about σ_v alone: its Gaussian is the one above, merged
            H = H * kernels._gauss_hermite_series(nu, params["sigma_v"], params.get("h3", 0.0),
                                                  params.get("h4", 0.0))
        if self._lsf_v is not None and self._lsf_v.transfer is not None:
            H = H * self._lsf_v.transfer(nu)
        if "vsini" in params:
            H = H * kernels.rotation_transfer(nu, params["vsini"], params["epsilon"])
        if "zeta" in params:
            H = H * kernels.macroturbulence_transfer(nu, params["zeta"])
        return H

    def _apply(self, flux, params):
        """The jitted call: the plan's output, NaN where a parameter is out of bounds."""
        z = params.get("z", 0.0)
        # every parameter within its bounds, and the Gaussian at least the input's resolution
        ok = jnp.bool_(True)
        for name in ("sigma_v", "vsini", "zeta"):
            if name in params:
                ok = ok & (params[name] >= 0) & (params[name] <= self._bounds[name])
        for name in ("h3", "h4"):
            if name in params:
                ok = ok & (jnp.abs(params[name]) <= self._bounds[name])
        if "epsilon" in params:
            ok = ok & (params["epsilon"] >= 0) & (params["epsilon"] <= 1)
        if "z" in params:
            ok = ok & (z >= self._z_range[0]) & (z <= self._z_range[1])
        widest = max((s for s in self._sigma_in if s is not None), default=None)
        if widest is not None:
            ok = ok & (self._gaussian(params) >= widest)

        # the kernels' mean, for the restored straight line: only h₃ makes one
        mean = (kernels.gauss_hermite_mean(params["sigma_v"], params["h3"], params.get("h4", 0.0))
                if "h3" in params else 0.0)
        if self._stitched:
            out = self.plan(flux, lambda nu, i: self._transfer(nu, params, self._sigma_in[i]), z,
                            mean)
        else:
            out = self.plan(flux, self._transfer(self.plan.nu, params, self._sigma_in[0]), z, mean)
        return jnp.where(ok, out, jnp.nan)

    def summary(self):
        """A description of every assumption and choice this plan makes, as text.

        Returns
        -------
        text : str
        """
        lines = ["Input (rest frame):"]
        segments = (self.source.segments if isinstance(self.source, Stitched)
                    else (self.source,))
        if isinstance(self.source, Stitched):
            lines.append(f"  stitched from {len(segments)} segments, each smoothed on its own; "
                         f"outputs near a jump: {self.source.jumps!r}")
        for i, seg in enumerate(segments):
            lines.append(("  segment %d: " % i if len(segments) > 1 else "  ")
                         + _describe_input(seg))
        lines.append("Output (observed frame):")
        lines.append("  " + _describe_output(self.target))
        lines.append("Instrument:")
        lines.append("  " + _describe_instrument(self.instrument))
        lines.append("Kernels (traced, with their bounds):")
        if not self._bounds:
            lines.append("  none; z = 0")
        for name, bound in self._bounds.items():
            lines.append(f"  {name}: {bound}" + (" (with epsilon in [0, 1])"
                                                 if name == "vsini" else ""))
        lines.append("Method:")
        match self.plan:
            case StitchedPlan():
                lines.append("  one plan per segment (stitched.StitchedPlan)")
            case BandedPlan():
                lines.append("  pass 1: FFT in velocity (ln λ) applies the kernels and the "
                             "redshift (fft.FFTPlan)")
                lines.append(f"  pass 2: banded sums apply the instrument on that grid"
                             f"{'' if self.plan.factor == 1 else f', upsampled x{self.plan.factor}'}"
                             + ("" if self.plan.knots is None else
                                f"; outputs from {self.plan.knots.size} knots") + " (direct.BandedPlan)")
            case PixelPlan():
                fft = self.plan.plan
                lines.append(f"  one FFT in velocity (ln λ), working grid {fft.dx:.4g} km/s, "
                             f"reach {self.reach:.4g} km/s (pixels.PixelPlan)")
                if isinstance(self.target, Pixels):
                    lines.append("  pixels: " + ("fused as sinc(νΔ) into the kernels' product"
                                                 if self.plan.fused else
                                                 "integrated over each pixel (segment sums)"))
                lines.append(f"  outputs evaluated by {self._knobs['interpolation']!r} "
                             "interpolation" + ("" if self._knobs["interpolation"] == "bandlimited"
                                                else f" from a step of h/{fft.oversample_out * (1 if fft.reading in BANDLIMITED else OVERSAMPLE_IN)}"))
        return "\n".join(lines)


def _describe_input(source):
    """One line on what an input's values are, and how they are read."""
    match source:
        case Samples():
            what = f"{source.size} point values, {source.span[0]:.6g}–{source.span[1]:.6g} Å"
            reading = {"bandlimited": "band-limited (sinc interpolant)",
                       "cubic": "interpolating cubic spline",
                       "linear": "straight lines"}[source.plan_reading]
            x = to_coord(source.wave, "velocity")
        case Pixels():
            what = f"{source.size} pixel averages, {source.span[0]:.6g}–{source.span[1]:.6g} Å"
            reading = {"constant": "flat within each pixel",
                       "bandlimited-average": "band-limited, averaged over each pixel"
                       }[source.plan_reading]
            x = to_coord(source.edges, "velocity")
    on = lattice(x)
    grid = (f"on a ln λ lattice, h = {on[1]:.5g} km/s" if on is not None else
            f"on no ln λ lattice, median spacing {np.median(np.diff(x)):.5g} km/s")
    if on is not None and not source.snap:
        grid += ", kept off it (snap=False)"
    if source.sigma_v is not None:
        res = f"own resolution σ = {source.sigma_v:.5g} km/s (R = {CKMS / (2.3548 * source.sigma_v):.5g})" \
            if source.sigma_v > 0 else "own resolution σ = 0"
    elif source.sigma_lambda is not None:
        res = "own resolution in Å (sigma_lambda)"
    else:
        res = "no resolution of its own"
    return f"{what}; between them: {reading}; {grid}; {res}"


def _describe_output(target):
    """One line on what the outputs are."""
    if isinstance(target, Samples):
        return (f"{target.size} point values of the smoothed spectrum, "
                f"{target.span[0]:.6g}–{target.span[1]:.6g} Å")
    return (f"{target.size} pixel averages (∫ f dλ / Δλ), "
            f"{target.span[0]:.6g}–{target.span[1]:.6g} Å")


def _describe_instrument(instrument):
    """One line on the instrument."""
    match instrument:
        case None:
            return "none"
        case LSF() if instrument.in_velocity:
            return (f"LSF before the pixels, Gaussian σ = {instrument.sigma_v:.5g} km/s constant "
                    "in velocity" + (" ⊗ K" if instrument.transfer is not None else "")
                    + "; joins the kernels' FFT")
        case LSF() | PRF():
            name = "LSF before the pixels" if isinstance(instrument, LSF) else \
                "PRF (pixels included; taken at each pixel's midpoint)"
            return (f"{name}, Gaussian σ(λ) in Å" + (" ⊗ K" if instrument.transfer is not None
                                                     else "")
                    + f", {instrument.centered}-centered; banded sums")
