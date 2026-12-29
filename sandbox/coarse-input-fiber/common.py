"""Shared setup for the coarse-input experiments.

The case: a model whose own resolution is a Gaussian of σ_in = 4 km/s,
observed with a physical broadening σ_v = 2 km/s through a masked fiber
(mask half-width a = 8 km/s, fiber image radius r = 12 km/s assumed) blurred
by optics of σ_G = 0.1 km/s, all constant in velocity.

The truth is a native C3K cutout (`tests/data`), read as band-limited, with
no resolution of its own, smoothed by the full kernel. Models at a resolution
σ_in are made from the same cutout by grasp, as point values on a ln λ
lattice fine enough to be band-limited. Errors are relative to the cutout's
largest flux, about its continuum.
"""

import sys
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

import grasp
from grasp import LSF, Samples, Smoother, kernels

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from testdata import load_input  # noqa: E402

__all__ = ["A_MASK", "CUTOUTS", "Cutout", "R_FIBER", "S_OPT", "S_PHYS", "fiber"]

# km/s: the mask's half-width, the fiber image's radius, the optics' σ, and σ_v
A_MASK, R_FIBER, S_OPT, S_PHYS = 8.0, 12.0, 0.1, 2.0
# the Sun's Hα (sparse lines) and Ca H&K (a dense forest)
CUTOUTS = ("native_sun_halpha", "native_sun_cahk")


def fiber(sigma_opt=S_OPT, radius=R_FIBER, half_width=A_MASK, n_nodes=128):
    """The masked fiber convolved with the optics' Gaussian, as an LSF constant in velocity.

    Parameters
    ----------
    sigma_opt : float
        The optics' σ (km/s); zero for the mask alone.
    radius, half_width : float
        The fiber image's radius and the mask's half-width (km/s).
    n_nodes : int
        Gauss-Legendre nodes for `kernels.masked_fiber_transfer`.

    Returns
    -------
    lsf : grasp.LSF
    """
    return LSF(sigma_v=sigma_opt,
               transfer=lambda nu: kernels.masked_fiber_transfer(nu, radius, half_width, n_nodes),
               reach=half_width)


class Cutout:
    """A native C3K cutout, its outputs, and models made from it.

    Parameters
    ----------
    name : str
        A native input in ``tests/data/inputs``.
    out_step : float
        Spacing (km/s) of the point outputs, which lie 25 Å inside each end.
    """

    def __init__(self, name, out_step=1.0):
        data = load_input(name)
        self.name = name
        self.wave = data["wave"]
        self.flux = jnp.asarray(data["flux"])
        self.cont = float(np.max(data["flux"]))
        self.out_wave = self.lattice(out_step, 25.0)

    def lattice(self, step, pad):
        """A ln λ lattice of ``step`` km/s, ``pad`` Å inside each end of the cutout."""
        lo, hi = self.wave[0] + pad, self.wave[-1] - pad
        return np.exp(np.arange(np.log(lo), np.log(hi), step / grasp.CKMS))

    def truth(self, lsf, target=None, sigma_v=S_PHYS):
        """The native cutout smoothed by σ_v and ``lsf``, at ``target`` (the point outputs by default)."""
        target = Samples(self.out_wave) if target is None else target
        smoother = Smoother(Samples(self.wave), target, lsf=lsf, bounds=dict(sigma_v=10.0))
        return np.asarray(smoother(self.flux, sigma_v=sigma_v))

    def model(self, sigma_in, step):
        """The cutout at resolution ``sigma_in`` (km/s), as point values every ``step`` km/s.

        Returns
        -------
        wave, flux : ndarray
        """
        wave = self.lattice(step, 8.0)
        smoother = Smoother(Samples(self.wave), Samples(wave), lsf=LSF(sigma_v=sigma_in))
        return wave, smoother(self.flux)

    def error(self, approx, truth):
        """Largest and rms difference, relative to the cutout's largest flux, as text."""
        err = np.abs(np.asarray(approx) - truth) / self.cont
        return f"max {err.max():.1e}, rms {np.sqrt(np.mean(err**2)):.1e}"
