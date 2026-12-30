"""The reach options, as 1-D discrete convolutions on the input's ln λ lattice.

The outputs are input samples, so every kernel is needed only at multiples of
the lattice step h, and each option is a correlation of the flux with one
row of weights.
"""

import jax
import numpy as np
from scipy.signal import fftconvolve

from common import end_line

jax.config.update("jax_enable_x64", True)


def lattice_kernel(K, h, n):
    """K at the offsets j h, |j| ≤ n."""
    j = np.arange(-n, n + 1)
    return j * h, K(j * h)


def convolve_at(f, w, out):
    """Σ_j w_j f_{i−j} at the indices ``out``, for weights w at offsets −n..n (the input taken as zero beyond)."""
    n = (w.size - 1) // 2
    full = fftconvolve(f, w)            # index i + n holds Σ_j w_j f_{i−j}
    return full[out + n]


def truth(x, h, f, out, K):
    """The ideal kernel whole, the input continued beyond its ends by the line through them."""
    line = end_line(x, f)
    _, k = lattice_kernel(K, h, x.size)
    return line(x[out]) + h * convolve_at(f - line(x), k, out)


def truth_flat(x, h, f, out, K, T):
    """The ideal kernel whole, the input continued by its end values held constant (T: ∫ beyond d)."""
    _, k = lattice_kernel(K, h, x.size)
    res = h * convolve_at(f, k, out)
    # the end samples' trapezoid half-weights belong to the continuation
    res -= 0.5 * h * (f[0] * K(x[out] - x[0]) + f[-1] * K(x[out] - x[-1]))
    return res + f[0] * T(x[out] - x[0]) + f[-1] * T(x[-1] - x[out])


def drop(f, out, K, h, R):
    """K truncated at the reach R: area 1 − ε."""
    _, k = lattice_kernel(K, h, int(np.floor(R / h)))
    return h * convolve_at(f, k, out)


def renorm(f, out, K, h, R):
    """K truncated at the reach R and renormalized to unit area."""
    _, k = lattice_kernel(K, h, int(np.floor(R / h)))
    return convolve_at(f, k / k.sum(), out)


def fold(f, out, H, h, R, band):
    """K periodized with period 2R and cut to one period, normalized: what banded sums do.

    `grasp.direct` inverts K's transfer function by the trapezoid rule in ν
    with step 1/span, span = 2R for a point output, so its weights are
    Σ_m K(t + 2mR) for |t| ≤ R. H is summed up to ``band``, beyond which it
    is negligible, in chunks.
    """
    n = int(np.floor(R / h))
    t = np.arange(-n, n + 1) * h
    P = 2 * R
    kp = np.ones(t.size)
    for j in np.array_split(np.arange(1, int(np.ceil(P * band)) + 1), max(1, int(P * band) // 512)):
        kp += 2 * np.cos(2 * np.pi * np.outer(t, j / P)) @ H(j / P)
    return convolve_at(f, kp / kp.sum(), out)


def window_whole(x, h, f, out, K, R, margin):
    """The FFT route's model without its wraparound: H whole on the window, the line through its ends beyond.

    The window is the outputs ± (R + margin), as `fft.FFTPlan` takes it;
    beyond it the input is replaced by the straight line through the
    window's end values, which the kernel maps to itself.
    """
    lo, hi = x[out].min() - R - margin, x[out].max() + R + margin
    i0, i1 = np.searchsorted(x, lo), np.searchsorted(x, hi, side="right") - 1
    xs, fs = x[i0:i1 + 1], f[i0:i1 + 1]
    line = end_line(xs, fs)
    _, k = lattice_kernel(K, h, xs.size)
    return line(x[out]) + h * convolve_at(fs - line(xs), k, out - i0)


def grasp_fft(wave, f, out, H, R):
    """The FFT route as grasp runs it: `fft.FFTPlan`, band-limited reading, H whole, reach R."""
    import jax.numpy as jnp
    from grasp.fft import FFTPlan
    from grasp.sampling import Samples
    plan = FFTPlan(Samples(wave), wave[out], "velocity", R)
    return np.asarray(plan(jnp.asarray(f), jnp.asarray(H(plan.nu)))), plan
