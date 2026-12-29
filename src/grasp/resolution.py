"""Physical constants and spectral-resolution conversions.

Conventions (see doc/glossary.md):

* ``R`` is λ/FWHM.
* Velocity widths are dispersions σ in km/s unless named ``fwhm``.
* ``FWHM = SIGMA_TO_FWHM * σ`` for a Gaussian.
"""

import jax.numpy as jnp
import numpy as np

__all__ = ["CKMS", "SIGMA_TO_FWHM", "sigma_from_R", "subtract_quadrature"]

# speed of light in km/s
CKMS = 299792.458
# ratio of FWHM to dispersion for a Gaussian, 2 sqrt(2 ln 2)
SIGMA_TO_FWHM = 2 * np.sqrt(2 * np.log(2))


def sigma_from_R(R):
    """Velocity dispersion of a Gaussian line-spread function of resolving power ``R``.

    Parameters
    ----------
    R : float or array
        Resolving power λ/FWHM.

    Returns
    -------
    sigma : float or array
        Dispersion in km/s.
    """
    return CKMS / (R * SIGMA_TO_FWHM)


def subtract_quadrature(sigma, sigma_in):
    """Width of the Gaussian that broadens ``sigma_in`` to ``sigma``.

    Returns ``sqrt(sigma**2 - sigma_in**2)``, and zero where that would be
    negative. The gradient is finite everywhere: at ``sigma == sigma_in`` the
    plain square root has an infinite derivative, so that point (and anything
    below it) gets a zero gradient instead.

    Parameters
    ----------
    sigma : float or array
        Target dispersion.
    sigma_in : float or array
        Dispersion already present in the input, in the same units.

    Returns
    -------
    sigma_eff : float or array
        Dispersion of the broadening kernel.
    """
    diff = sigma**2 - sigma_in**2
    positive = diff > 0
    # evaluate the square root only where it is safe, so its gradient never sees 0
    safe = jnp.where(positive, diff, 1.0)
    return jnp.where(positive, jnp.sqrt(safe), 0.0)
