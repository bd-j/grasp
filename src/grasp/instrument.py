"""The instrument: a line-spread function or a pixel response function (PLAN.md D2).

A spectrograph spreads light of one wavelength over a range of positions on
the detector, and the detector's pixels then average what falls on them.
grasp is told which of two things it is given, by name, never as a bare
width (doc/lsf_and_prf.md):

- `LSF`, the **line-spread function**: the spread *before* the pixels. grasp
  averages the smoothed spectrum over each output pixel itself, or, for
  point samples, takes it at each output wavelength.
- `PRF`, the **pixel response function**: a pixel's value for monochromatic
  light, as a function of the light's wavelength. It already includes the
  pixel, as imaging's effective PSF does, so grasp takes it at each output
  pixel's midpoint in λ, with no further average. Pixels outputs only.

Either is a Gaussian G, or any kernel K convolved with one, ``K ⊗ G``, K
given by its transfer function and its reach. The Gaussian's width is given
in one of two coordinates, which are different kernels even at the same
resolving power:

- ``sigma_v`` (km/s), constant in velocity, a Gaussian in ln λ: it joins
  the velocity kernels' product, so one FFT applies all of them (LSF only);
- ``sigma_lambda`` (Å), a Gaussian in λ whose width may vary with λ: it is
  applied after the FFT by banded sums (`grasp.direct`).

The input's own resolution is subtracted from G in quadrature.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from grasp import kernels

__all__ = ["CENTERED", "LSF", "PRF"]

# the conventions for a profile whose width varies (doc/lsf_and_prf.md):
# output-centered keeps constants, input-centered conserves flux
CENTERED = ("output", "input")


def _sigma_function(sigma_lambda):
    """``sigma_lambda`` (a constant, a ``(wave, sigma)`` table or a callable) as a function of λ (Å)."""
    if callable(sigma_lambda):
        return sigma_lambda
    if not isinstance(sigma_lambda, tuple | list):
        value = float(sigma_lambda)
        return lambda lam: np.full(np.shape(lam), value)
    wave, sigma = (np.asarray(a, float) for a in sigma_lambda)
    return lambda lam: np.interp(lam, wave, sigma)


def _from_table(cls, t, k, sigma, reading):
    """A profile in λ given as a table, the same at every wavelength (`LSF.from_table`, `PRF.from_table`)."""
    t, k = np.asarray(t, float), np.asarray(k, float)
    steps = np.diff(t)
    if t.ndim != 1 or t.size < 2 or not np.allclose(steps, steps[0], rtol=1e-9, atol=0) \
            or steps[0] <= 0:
        raise ValueError("from_table: t must be uniformly spaced and increasing")
    if not sigma > 0:
        raise ValueError(f"from_table: sigma must be positive, not {sigma}")
    half = np.max(np.abs(t)) + steps[0]

    def transfer(nu, lam):
        # the table's transfer function, less G's, at frequencies of shape (1, F)
        nu1 = jnp.asarray(np.ravel(nu))
        H = kernels.sampled_transfer(nu1, t, jnp.asarray(k), reading)
        H = np.asarray(H / kernels.gaussian_transfer(nu1, sigma)).reshape(np.shape(nu))
        return np.broadcast_to(H, np.broadcast_shapes(np.shape(nu), np.shape(lam)))

    return cls(sigma_lambda=float(sigma), transfer=transfer,
               reach=lambda lam: np.full(np.shape(lam), half))


class _Profile:
    """What `LSF` and `PRF` share: the checks, and the profile as a function of λ."""

    def _check(self):
        if self.transfer is None and self.reach is not None or \
                self.transfer is not None and self.reach is None:
            raise ValueError(f"{type(self).__name__}: a kernel K needs both its transfer "
                             "and its reach")
        if self.centered not in CENTERED:
            raise ValueError(f"centered must be one of {CENTERED}, not {self.centered!r}")
        if self.sigma_lambda is not None and not callable(self.sigma_lambda):
            if not isinstance(self.sigma_lambda, tuple | list):
                if not (np.ndim(self.sigma_lambda) == 0 and self.sigma_lambda > 0):
                    raise ValueError("sigma_lambda must be positive: a profile in λ needs a "
                                     "Gaussian factor (doc/methods.md, Banded sums)")
            else:
                wave, sigma = self.sigma_lambda
                if np.shape(wave) != np.shape(sigma) or np.any(np.asarray(sigma) <= 0):
                    raise ValueError("sigma_lambda's table must have positive dispersions, "
                                     "one per wavelength")

    @property
    def in_velocity(self):
        """Whether the Gaussian is constant in velocity (one FFT) rather than given in λ (banded)."""
        return self.sigma_lambda is None

    def sigma_function(self):
        """The Gaussian's dispersion (Å) as a function of observed λ (Å); profiles in λ only."""
        return _sigma_function(self.sigma_lambda)


@dataclass(frozen=True, eq=False)
class LSF(_Profile):
    """An instrument's line-spread function, before the detector's pixels.

    Give exactly one of ``sigma_v`` and ``sigma_lambda``.

    Parameters
    ----------
    sigma_v : float, optional
        Dispersion (km/s) of a Gaussian G constant in velocity, a Gaussian in
        ln λ, as for a constant resolving power R (`sigma_from_R`). It joins
        the velocity kernels' product in one FFT. Zero for none, with a K.
    sigma_lambda : float, tuple or callable, optional
        Dispersion (Å) of a Gaussian G in λ, at observed wavelengths: a
        constant, a table ``(wave, sigma)`` interpolated linearly, or a
        function of an array of wavelengths. It is applied after the FFT by
        banded sums, exactly for any variation with λ, and must be positive.
    transfer : callable, optional
        A kernel K convolved with G, by its unit-area transfer function. With
        ``sigma_v``: ``transfer(nu)`` at frequencies in cycles per km/s, and
        symmetric. With ``sigma_lambda``: ``transfer(nu, lam)`` at
        frequencies ``nu`` (cycles per Å) of shape ``(1, F)`` for the profile
        at wavelengths ``lam`` of shape ``(L, 1)``, returning ``(L, F)``; the
        functions in `grasp.kernels` broadcast so. None for G alone.
    reach : float or callable, optional
        K's half-width, beyond which it is negligible: km/s with
        ``sigma_v``, a function of λ (Å) with ``sigma_lambda``. Given with
        ``transfer``, and only with it.
    centered : {"output", "input"}, optional
        With ``sigma_lambda``, which wavelength the profile takes its widths
        from (doc/lsf_and_prf.md): the output's (the default; constants are
        kept exactly), or the input light's (flux is conserved exactly, as a
        spectrograph spreads light). They differ at first order in dσ/dλ.
    """

    sigma_v: float | None = None
    sigma_lambda: float | tuple | Callable | None = None
    transfer: Callable | None = None
    reach: float | Callable | None = None
    centered: str = "output"

    def __post_init__(self):
        if (self.sigma_v is None) == (self.sigma_lambda is None):
            raise ValueError("give an LSF exactly one of sigma_v (km/s, constant in velocity) "
                             "and sigma_lambda (Å, in λ)")
        if self.sigma_v is not None:
            if not (np.ndim(self.sigma_v) == 0 and self.sigma_v >= 0):
                raise ValueError("sigma_v must be a dispersion in km/s, zero or positive")
            if self.sigma_v == 0 and self.transfer is None:
                raise ValueError("an LSF with sigma_v = 0 needs a kernel K (transfer=)")
            if self.centered != "output":
                raise ValueError("an LSF of constant width has a single convention: "
                                 "centered= applies to sigma_lambda only")
        self._check()

    @classmethod
    def from_table(cls, t, k, sigma, reading="bandlimited"):
        """An LSF in λ given as a table, the same at every wavelength.

        The samples ``k`` at offsets ``t`` (Å) are read as ``reading`` says
        (`grasp.kernels.sampled_transfer`): band-limited by default, for
        point values of a smooth profile. A Gaussian G of dispersion
        ``sigma`` is split off it, to keep the banded sums exact on the grid
        (doc/methods.md): K's transfer function is the table's divided by
        G's, and the plan multiplies G's back in, so ``K ⊗ G`` is the table.
        G must be narrower than the table's profile and no narrower than the
        input's own resolution, which is subtracted from it.

        A table that includes the pixel, such as an arc line's profile
        across the pixels, is a PRF: use `PRF.from_table`.

        Parameters
        ----------
        t : array of shape ``(N,)``
            Uniformly spaced, increasing offsets (Å).
        k : array of shape ``(N,)``
            The profile's values; need not be normalized.
        sigma : float
            Dispersion (Å) of the Gaussian G split off.
        reading : str, optional
            What lies between the samples (`grasp.readings.READINGS`).

        Returns
        -------
        lsf : LSF
        """
        return _from_table(cls, t, k, sigma, reading)


@dataclass(frozen=True, eq=False)
class PRF(_Profile):
    """An instrument's pixel response function: a pixel's value for monochromatic light.

    It includes the pixel, so grasp takes it at each output pixel's
    midpoint in λ, with no further average, and it applies to `Pixels`
    outputs only. It is a profile in λ, applied by banded sums.

    Parameters
    ----------
    sigma_lambda : float, tuple or callable
        Dispersion (Å) of its Gaussian factor G, as for `LSF`.
    transfer, reach : callable, optional
        A kernel K convolved with G, as for an `LSF` in λ. For an ideal
        pixel of width Δ under an LSF G, K is the top-hat of width Δ
        (`grasp.kernels.tophat_transfer`).
    centered : {"output", "input"}, optional
        As for `LSF`: an output-centered PRF is a row of the resolution
        matrix (one pixel's response), an input-centered one a column (how
        one wavelength spreads across the pixels, as an arc line measures).
    """

    sigma_lambda: float | tuple | Callable
    transfer: Callable | None = None
    reach: Callable | None = None
    centered: str = "output"

    def __post_init__(self):
        if self.sigma_lambda is None:
            raise ValueError("a PRF needs sigma_lambda (Å): its Gaussian factor")
        self._check()

    @classmethod
    def from_table(cls, t, k, sigma, reading="bandlimited"):
        """A PRF given as a table, the same at every wavelength, as for `LSF.from_table`.

        Returns
        -------
        prf : PRF
        """
        return _from_table(cls, t, k, sigma, reading)
