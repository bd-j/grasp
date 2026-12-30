"""The numbers quoted in doc/diffraction.md that come from neither a test nor Casini & de Wijn (2014).

Run from anywhere: ``python sandbox/slit-diffraction/widths.py``. It prints

1. the width of diffraction relative to the slit, ``δ/w = (λ/D)/φ``, and the
   cutoff of the band-limited LSF relative to the Nyquist frequency of 2
   pixels across the slit, ``w/δ``, for a few instruments;
2. the FWHM of a filled slit's LSF against the quadrature sum of the slit's
   and diffraction's widths, for incoherent (Casini & de Wijn eq. 24) and
   coherent (eq. 17) light, reproducing their Fig. 2 and the extremes they
   quote;
3. the light beyond a reach for a filled slit under the projected Airy
   pattern.

Widths are in units of δ, the diffraction pattern's first zero, as in
`grasp.kernels`; the slit's image has full width w.
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import it2struve0, sici, struve

ARCSEC = np.pi / 180 / 3600


def incoherent(t, w, delta=1.0):
    """Top-hat ⊗ sinc², eq. 24, with a plateau of 1 for a wide slit."""
    tm, tp = np.pi * (w / 2 - t) / delta, np.pi * (w / 2 + t) / delta
    s2 = lambda th: np.sinc(th / np.pi) * np.sin(th)  # sin²θ/θ, 0 at θ = 0
    return (sici(2 * tm)[0] + sici(2 * tp)[0] - s2(tm) - s2(tp)) / np.pi


def coherent(t, w, delta=1.0):
    """|top-hat ⊗ sinc|², eq. 17 squared, with a plateau of 1 for a wide slit."""
    tm, tp = np.pi * (w / 2 - t) / delta, np.pi * (w / 2 + t) / delta
    return ((sici(tm)[0] + sici(tp)[0]) / np.pi) ** 2


def airy_cumulative(t, delta=1.0):
    """∫₀^t of the projected Airy profile, in closed form (doc/diffraction.md)."""
    z = 2 * np.pi * np.abs(t) / delta
    zz = np.maximum(z, 1e-300)
    return np.sign(t) * (0.5 - (np.where(z > 0, struve(1, zz) / zz, 0.0) + it2struve0(z)) / np.pi)


def fwhm(profile, w):
    """Full width at half maximum of a symmetric profile peaked at t = 0."""
    peak = profile(0.0, w)
    half = brentq(lambda t: profile(t, w) - peak / 2, 1e-9, 10 * (w + 1))
    return 2 * half


# 1. How wide diffraction is, against the slit
print("1. diffraction against the slit (2 pixels across the slit's image)")
print(f"{'case':38s} {'λ/D (″)':>8s} {'δ/w':>6s} {'cutoff/Nyquist':>15s}")
for case, slit, D, lam in [("1″ slit, 6.5 m, 500 nm", 1.0, 6.5, 0.5e-6),
                           ("0.5″ slit, 10 m, 2.2 µm", 0.5, 10.0, 2.2e-6),
                           ("NIRSpec 0.2″ shutter, 6.5 m, 3 µm", 0.2, 6.5, 3.0e-6),
                           ("NIRSpec 0.2″ shutter, 6.5 m, 5 µm", 0.2, 6.5, 5.0e-6)]:
    lam_d = lam / D / ARCSEC
    print(f"{case:38s} {lam_d:8.3f} {lam_d / slit:6.3f} {slit / lam_d:15.1f}")

# 2. FWHM against the quadrature sum of w and δ (Casini & de Wijn Fig. 2)
print("\n2. FWHM / quadrature sum √(w² + δ²)")
print(f"{'w/δ':>6s} {'incoherent':>11s} {'coherent':>9s} {'coherent/incoherent':>20s}")
for w in [0.1, 0.3, 1.0, 2.0, 3.0, 10.0, 30.0, 100.0]:
    fi, fc = fwhm(incoherent, w), fwhm(coherent, w)
    print(f"{w:6.1f} {fi / np.hypot(w, 1):11.3f} {fc / np.hypot(w, 1):9.3f} {fc / fi:20.3f}")
ws = np.geomspace(0.05, 50, 400)
ri = np.array([fwhm(incoherent, w) / np.hypot(w, 1) for w in ws])
rc = np.array([fwhm(coherent, w) / np.hypot(w, 1) for w in ws])
print(f"narrow-slit limit: FWHM = {fwhm(incoherent, 1e-4):.4f} δ")
print(f"quadrature sum over the FWHM, largest: incoherent {1 / ri.min():.3f} at w/δ = "
      f"{ws[ri.argmin()]:.2f}; coherent {1 / rc.min():.3f} at w/δ = {ws[rc.argmin()]:.2f}")
print(f"incoherent FWHM over coherent, largest: {(ri / rc).max():.3f} at w/δ = "
      f"{ws[(ri / rc).argmax()]:.2f}")

# 3. Light beyond a reach R (both sides), for a filled slit under the projected Airy pattern
print("\n3. light beyond a reach R from the center: top-hat of width w ⊗ projected Airy")
for w in [50.0, 10.0]:
    lsf = lambda t: (airy_cumulative(t + w / 2) - airy_cumulative(t - w / 2)) / w
    for R in [1.5 * w, 3 * w, 10 * w]:
        inside = quad(lsf, -R, R, points=[-w / 2, w / 2], limit=4000, epsabs=1e-14)[0]
        print(f"δ = w/{w:.0f}: R = {R / w:4.1f} w: {1 - inside:.2e}   (4δ/(π³R) = "
              f"{4 / (np.pi**3 * R):.2e})")
