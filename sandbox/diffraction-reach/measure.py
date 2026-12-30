"""Errors of each reach option against the ideal kernel, on C3K test spectra.

Run from any directory, in the grasp env (it imports grasp from this
repository's src):

    ~/miniforge3/envs/grasp/bin/python sandbox/diffraction-reach/measure.py
"""

import numpy as np

from common import CKMS, KERNELS, load, outputs, tail_function
import options as op
from grasp import readings

# (input, resolving power R = λ/FWHM of the diffraction kernel, output range in Å)
CASES = [("composite_R3k_prism", 500, (7500, 10000)),
         ("composite_R10k_nir", 2000, (12000, 14500))]
REACHES = [3, 10, 30, 100, 300]          # in FWHM
POLY = 3                                  # degree of the multiplicative polynomial fitted out


def stats(model, truth, x):
    """Largest and rms error relative to the local flux, and the largest after a polynomial is fitted out."""
    rel = model / truth - 1
    u = (x - x.mean()) / np.ptp(x)
    resid = rel - np.polyval(np.polyfit(u, rel, POLY), u)
    return np.max(np.abs(rel)), np.sqrt(np.mean(rel**2)), np.max(np.abs(resid))


for name, R_inst, (lo, hi) in CASES:
    x, h, f = load(name)
    wave = np.exp(x / CKMS)
    out = outputs(x, lo, hi, every=1)
    fwhm = CKMS / R_inst
    print(f"\n=== {name}: kernels of FWHM {fwhm:.1f} km/s (R = {R_inst}), outputs {lo}-{hi} Å, "
          f"h = {h:.3f} km/s, {out.size} outputs")
    for kname, (K0, H0, fw_over_delta, band) in KERNELS.items():
        delta = fwhm / fw_over_delta
        K = lambda t: K0(np.asarray(t, float), delta)    # noqa: E731
        H = lambda nu: H0(np.asarray(nu, float), delta)  # noqa: E731
        T = tail_function(K, delta)
        tr = op.truth(x, h, f, out, K)
        flat = op.truth_flat(x, h, f, out, K, T)
        print(f"\n  {kname}: width {delta:.1f} km/s. Truths with the two continuations differ by "
              f"{np.max(np.abs(flat / tr - 1)):.2e} of the local flux (largest)")
        print(f"  {'reach':>7} {'ε':>9} | {'drop':>27} | {'renorm':>27} | {'fold':>27} | "
              f"{'FFT whole H':>27} | {'no wrap':>9}")
        print(f"  {'':>7} {'':>9} | " + " | ".join([f"{'max':>8} {'rms':>8} {'-poly':>9}"] * 4)
              + f" | {'max':>9}")
        margin = readings.margin("bandlimited") * h + 4 * h
        for r in REACHES:
            R = r * fwhm
            eps = 2 * T(R)
            row = [stats(op.drop(f, out, K, h, R), tr, x[out]),
                   stats(op.renorm(f, out, K, h, R), tr, x[out]),
                   stats(op.fold(f, out, H, h, R, band / delta), tr, x[out])]
            g, _ = op.grasp_fft(wave, f, out, H, R)
            row.append(stats(g, tr, x[out]))
            nw = stats(op.window_whole(x, h, f, out, K, R, margin), tr, x[out])[0]
            cells = " | ".join(f"{a:8.1e} {b:8.1e} {c:9.1e}" for a, b, c in row)
            print(f"  {r:5d}FW {eps:9.2e} | {cells} | {nw:9.1e}")
