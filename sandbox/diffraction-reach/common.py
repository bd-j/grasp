"""Shared setup for the reach measurements: the kernels, the input, and the light in the wings.

The kernels here are NumPy (SciPy's Struve function for the projected Airy
pattern); grasp's own JAX versions are checked against them in
tests/test_kernels.py. Everything is in the velocity coordinate x = c ln λ
(km/s), where a grism of constant Å per pixel puts a diffraction kernel of
constant width.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.special import struve

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from testdata import load_input  # noqa: E402

CKMS = 299792.458


# --- the kernels, by their first zero δ -------------------------------------

def sinc2_profile(t, delta):
    """sinc²(t/δ)/δ, diffraction by a rectangular pupil."""
    return np.sinc(t / delta)**2 / delta


def sinc2_transfer(nu, delta):
    """The triangle max(0, 1 − |ν|δ)."""
    return np.maximum(0.0, 1 - np.abs(nu) * delta)


def airy_profile(t, delta):
    """δ H₁(2πt/δ)/(π² t²), the Airy pattern of a circular pupil summed along one axis."""
    t = np.abs(np.asarray(t, float))
    out = np.full(t.shape, 8 / (3 * np.pi * delta))
    nz = t > 0
    out[nz] = delta * struve(1, 2 * np.pi * t[nz] / delta) / (np.pi**2 * t[nz]**2)
    return out


def airy_transfer(nu, delta):
    """(2/π)[arccos q − q √(1 − q²)] for q = |ν|δ ≤ 1, 0 beyond: the circular pupil's MTF."""
    q = np.minimum(np.abs(nu) * delta, 1.0)
    return 2 / np.pi * (np.arccos(q) - q * np.sqrt(1 - q**2))


def lorentzian_profile(t, gamma):
    """(γ/π)/(t² + γ²), of half-width at half maximum γ."""
    return gamma / (np.pi * (t**2 + gamma**2))


def lorentzian_transfer(nu, gamma):
    """exp(−2πγ|ν|)."""
    return np.exp(-2 * np.pi * gamma * np.abs(nu))


# name: (K, H, FWHM per unit width, the frequency in units of 1/width beyond which
# H is below e⁻⁴⁰ or zero); the width is δ, or the Lorentzian's γ
KERNELS = {"sinc2": (sinc2_profile, sinc2_transfer, 0.885893, 1.0),
           "airy": (airy_profile, airy_transfer, 1.001682, 1.0),
           "lorentzian": (lorentzian_profile, lorentzian_transfer, 2.0, 40 / (2 * np.pi))}


# --- the input ---------------------------------------------------------------

def load(name="composite_R3k_prism"):
    """The input: x (km/s) on its ln λ lattice, its step h, and its flux."""
    d = load_input(name)
    x = CKMS * np.log(d["wave"])
    return x, CKMS * d["dln_wave"], d["flux"]


def outputs(x, lo, hi, every=4):
    """Output indices: every ``every``-th input sample with λ in [lo, hi] Å."""
    i = np.flatnonzero((x >= CKMS * np.log(lo)) & (x <= CKMS * np.log(hi)))
    return i[::every]


def end_line(x, f, i0=0, i1=-1):
    """The straight line through (x[i0], f[i0]) and (x[i1], f[i1])."""
    slope = (f[i1] - f[i0]) / (x[i1] - x[i0])
    return lambda xx: f[i0] + slope * (xx - x[i0])


def tail_function(K, delta, n_per=64, D=4000):
    """T(d) = ∫_d^∞ K(t) dt for d ≥ 0, as an interpolating function.

    Simpson's rule on a grid of δ/n_per out to D δ, and beyond it the
    wings' mean, ⟨K⟩ → A/t² with A = lim t² ⟨K⟩ (δ/(2π²) for sinc²,
    2δ/π³ for the Airy pattern), measured over the last 100 δ.
    """
    from scipy.integrate import cumulative_simpson
    t = np.linspace(0.0, D * delta, D * n_per + 1)
    k = K(t)
    c = cumulative_simpson(k, x=t, initial=0.0)
    last = t > (D - 100) * delta
    A = np.mean(k[last] * t[last]**2)
    T = c[-1] - c + A / t[-1]
    return lambda d: np.interp(d, t, T)
