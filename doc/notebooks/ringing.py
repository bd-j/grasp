# %% [markdown]
# # Ringing: what the working grid cuts off
#
# Figures and numbers for the Ringing section of `doc/methods.md`: a step under a
# bare top-hat, the transform of a one-sample dip under each kernel and what
# cutting it off at the working grid's Nyquist frequency can cost, and the
# largest error against the kernel's width.
#
# Every case smooths an input with one sample per unit of x, read as straight
# lines between the samples (`reading="linear"`), with `FFTPlan`, and compares
# the result with the exact answer from `grasp.reference`. The outputs are
# evaluated exactly (`interpolation="bandlimited"`, about 1e-11), so every
# difference is the cut-off's. Widths are in samples.

# %%
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import grasp.fft as gfft
from grasp import kernels, reference
from grasp.sampling import Samples
from figstyle import COLORS, GRAY, TEXT2, save, setup

setup()

# one color per kernel, as in kernels_transfer.png
COLOR = {"tophat": COLORS[3], "rotation": COLORS[1], "macroturbulence": COLORS[2],
         "gaussian": GRAY, "damped": COLORS[0]}

# a uniform grid, one sample per unit; a step between samples 1500 and 1501, and
# a one-sample dip at sample 1500
X = 5000.0 + np.arange(3000.0)
X0 = X[1500]
STEP = (X > X0 + 0.37).astype(float)
DIP = np.where(np.arange(X.size) == 1500, 0.2, 1.0)

# half-width of each kernel's support, as the reference integrates it
HALF = {"gaussian": lambda w: 8 * w, "tophat": lambda w: w / 2, "rotation": lambda w: w,
        "macroturbulence": lambda w: 8 * w / np.sqrt(2)}


def transfer(nu, kernel, width):
    """A bare kernel's transfer function; width is σ, the full width, v sin i (ε = 0.6) or ζ."""
    match kernel:
        case "gaussian":
            return kernels.gaussian_transfer(nu, width)
        case "tophat":
            return kernels.tophat_transfer(nu, width)
        case "rotation":
            return kernels.rotation_transfer(nu, width, 0.6)
        case "macroturbulence":
            return kernels.macroturbulence_transfer(nu, width)


def plan_for(x_out, reach, oversample=4):
    """An FFTPlan for the linear reading of X, with the outputs evaluated exactly.

    OVERSAMPLE_IN is a module constant, not an option; it is raised here,
    temporarily, only to show what a finer working grid would do.
    """
    gfft.OVERSAMPLE_IN = oversample
    try:
        return gfft.FFTPlan(Samples(X, reading="linear"), x_out, "wavelength", reach=reach,
                            interpolation="bandlimited")
    finally:
        gfft.OVERSAMPLE_IN = 4


def smooth(f, kernel, width, x_out, oversample=4):
    """f smoothed by a bare kernel, by FFTPlan."""
    plan = plan_for(x_out, HALF[kernel](width) + 2.0, oversample)
    return np.asarray(plan(jnp.asarray(f), transfer(plan.nu, kernel, width)))


def exact(f, kernel, width, x_out):
    """The reference: f's linear reading smoothed exactly."""
    shape = dict(epsilon=0.6) if kernel == "rotation" else {}
    return reference.convolve(X, f, x_out, kernel, width, **shape)

# %% [markdown]
# ## A step under a bare top-hat
#
# A step smoothed by a top-hat 3 samples wide. To the eye grasp and the reference
# agree (top). Their difference (bottom) is Gibbs ringing: an oscillation at the
# working grid's Nyquist period, half a sample, starting at the corners of the
# smoothed ramp. A working grid 16 times finer than the input shrinks it, and a
# Gaussian of σ = 0.5 sample in the product removes it.

# %%
t = np.linspace(-6, 7, 1301)
x_out = X0 + t
w, sg = 3.0, 0.5
ref = exact(STEP, "tophat", w, x_out)
fft4 = smooth(STEP, "tophat", w, x_out)
fft16 = smooth(STEP, "tophat", w, x_out, oversample=16)

# top-hat ⊗ Gaussian: the reference in two exact stages, the top-hat's result on a
# grid of 0.0025 sample, read as straight lines (whose own error is below 3e-7),
# then the Gaussian
fine = X0 + np.arange(-14.0, 15.0, 0.0025)
ref_g = reference.convolve(fine, exact(STEP, "tophat", w, fine), x_out, "gaussian", sg)
plan = plan_for(x_out, w / 2 + 8 * sg + 2.0)
H = kernels.tophat_transfer(plan.nu, w) * kernels.gaussian_transfer(plan.nu, sg)
fft_g = np.asarray(plan(jnp.asarray(STEP), H))

fig, (ax, axd) = plt.subplots(2, 1, figsize=(7.0, 4.3), sharex=True,
                              gridspec_kw=dict(height_ratios=[1, 1.5], hspace=0.12))
xs = np.arange(-6, 8)
ax.plot(xs, STEP[1500 + xs], "o", ms=5, color=TEXT2, label="input samples")
ax.plot(t, ref, color=COLOR["tophat"], label="smoothed by a top-hat 3 samples wide")
ax.set_ylabel("flux")
ax.set_ylim(-0.1, 1.1)
ax.legend(loc="upper left")
ax.set_title("A step smoothed by a bare top-hat")

axd.axhline(0, color=GRAY, lw=0.6)
axd.plot(t, 1e4 * (fft4 - ref), color=COLOR["tophat"], label="top-hat, 4× grid (grasp's)")
axd.plot(t, 1e4 * (fft16 - ref), color=COLOR["tophat"], ls=(0, (3, 2)), lw=1.2,
         label="top-hat, 16× grid", zorder=3)
axd.plot(t, 1e4 * (fft_g - ref_g), color=COLOR["damped"],
         label="top-hat ⊗ Gaussian of σ = 0.5 sample, 4× grid")
axd.set_ylabel("grasp − reference (×10⁻⁴)")
axd.set_xlabel("position (samples)")
axd.set_xlim(t[0], t[-1])
axd.set_ylim(-3.6, 7.2)
axd.legend(loc="upper right")
save(fig, "ringing_step.png")
for name, d in [("4x", fft4 - ref), ("16x", fft16 - ref), ("with Gaussian", fft_g - ref_g)]:
    print(f"{name:14s} max |error| = {np.max(np.abs(d)):.1e}")

# %% [markdown]
# ## What the working grid cuts off
#
# grasp multiplies the input's transform by the kernels' transfer function, but
# only up to the working grid's Nyquist frequency: 2 cycles per sample on the 4×
# grid. Left: the transform of a one-sample dip of depth 0.8, `0.8 sinc²(ν)` (the
# transform of its linear reading, a triangle), smoothed by each kernel. Right:
# the largest error that cutting off everything above a frequency N can cause,
# `2 ∫_N^∞ |F(ν)| dν`. A top-hat's transform falls slowly, so a lot is cut off;
# rotation and macroturbulence lose less, and any Gaussian factor makes the tail
# negligible.

# %%
nu = np.linspace(0.0, 200.0, 400_001)
dip = 0.8 * np.sinc(nu)**2
cases = [
    ("top-hat, 3 samples", COLOR["tophat"], np.abs(np.sinc(3 * nu))),
    ("rotation, v sin i = 2.5 samples", COLOR["rotation"],
     np.abs(np.asarray(kernels.rotation_transfer(nu, 2.5, 0.6)))),
    ("macroturbulence, ζ = 2.5 samples", COLOR["macroturbulence"],
     np.asarray(kernels.macroturbulence_transfer(nu, 2.5))),
    ("top-hat, 3 samples ⊗ Gaussian, σ = 0.5", COLOR["damped"],
     np.abs(np.sinc(3 * nu)) * np.exp(-2 * (np.pi * 0.5 * nu)**2)),
]

fig, (ax, axc) = plt.subplots(1, 2, figsize=(7.0, 3.6), layout="constrained")
show = nu <= 8
ax.axvspan(2, 8, color="#f2f2f2", lw=0, zorder=0)
ax.plot(nu[show], np.maximum(dip[show], 1e-14), color=GRAY, lw=1.0, label="the dip, unsmoothed")
for label, color, Hc in cases:
    ax.plot(nu[show], np.maximum(dip[show] * Hc[show], 1e-14), color=color, lw=1.0, label=label)
ax.set_yscale("log")
ax.set_ylim(1e-12, 2)
ax.set_xlim(0, 8)
ax.set_xlabel("frequency ν (cycles per sample)")
ax.set_ylabel("|transform|")
ax.set_title("A one-sample dip, smoothed")
ax.text(2.15, 0.25, "cut off by\nthe 4× grid", color=TEXT2, fontsize=8, va="top")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2)

# the amplitude above each cut-off N, integrated from the far end by the trapezoid rule
dnu = nu[1] - nu[0]
cut = np.linspace(0.5, 8, 151)
for label, color, Hc in cases:
    F = dip * Hc
    tail = 2 * np.cumsum((F[::-1][:-1] + F[::-1][1:]) / 2)[::-1] * dnu   # 2 ∫_ν^200 |F|
    axc.plot(cut, np.interp(cut, nu[:-1], tail), color=color, label=label)
axc.axhline(1e-4, color=GRAY, lw=0.8, ls=(0, (4, 3)))
axc.text(8, 1.3e-4, "1e-4", color=TEXT2, fontsize=8, ha="right", va="bottom")
for n, name in [(2, "4× grid"), (8, "16×")]:
    axc.axvline(n, color=GRAY, lw=0.6)
    axc.text(n - 0.1 if n == 8 else n + 0.1, 3e-1, name, color=TEXT2, fontsize=8,
             ha="right" if n == 8 else "left", va="top")
axc.set_yscale("log")
axc.set_ylim(1e-11, 1)
axc.set_xlim(0.5, 8)
axc.set_xlabel("cut-off N (cycles per sample)")
axc.set_ylabel("largest error from cutting off ν > N")
axc.set_title("What cutting off the tail can cost")
save(fig, "ringing_spectrum.png")
for label, color, Hc in cases:
    F = dip * Hc
    above = nu >= 2
    print(f"{label:42s} 2∫_2^200 |F| = {2 * np.trapezoid(F[above], nu[above]):.1e}")

# %% [markdown]
# ## How large, against width
#
# The largest difference from the reference, over the step and the dip, against
# the kernel's width. Dotted lines are the scalings quoted in `methods.md`. With
# the outputs evaluated exactly, the Gaussian's error is its own cut-off too:
# large at σ = 0.25 sample, where its transfer function at 2 cycles per sample is
# still 7e-3, and at rounding level from σ = 0.5.

# %%
def worst(kernel, width, oversample=4):
    """Largest |grasp − reference| over the step and the dip."""
    half = HALF[kernel](width)
    x_out = X0 + 0.37 + np.linspace(-3 * half - 10, 3 * half + 10, 801)
    return max(np.max(np.abs(smooth(f, kernel, width, x_out, oversample)
                             - exact(f, kernel, width, x_out)))
               for f in (STEP, DIP))


series = [
    ("top-hat (full width)", COLOR["tophat"], "o", "-", "tophat", [1, 2, 3, 5, 10, 30, 100], 4),
    ("top-hat, 16× grid", COLOR["tophat"], "o", (0, (4, 3)), "tophat", [1, 3, 10, 30], 16),
    ("rotation (v sin i)", COLOR["rotation"], "s", "-", "rotation", [0.5, 1, 2.5, 5, 10, 25], 4),
    ("macroturbulence (ζ)", COLOR["macroturbulence"], "D", "-", "macroturbulence",
     [0.5, 1, 2.5, 5, 10, 25], 4),
    ("Gaussian (σ)", COLOR["gaussian"], "^", "-", "gaussian", [0.25, 0.5, 1, 2, 5], 4),
]
results = {s[0]: [worst(s[4], w, s[6]) for w in s[5]] for s in series}
for label, *_, widths, _ in series:
    print(f"{label:22s}", "  ".join(f"{w}: {e:.1e}" for w, e in zip(widths, results[label])))

# %%
fig, ax = plt.subplots(figsize=(7.0, 4.0))
ww = np.geomspace(0.2, 120, 50)
# power laws with the slopes of the transforms' fall (ν⁻¹, ν^(−3/2), ν⁻²), scaled by eye
# each labeled just beyond the right axis
for guide, color, label in [(1.2e-3 / ww, COLOR["tophat"], "1.2e-3 / w"),
                            (1.8e-4 / ww**1.5, COLOR["rotation"], "1.8e-4 / w^(3/2)"),
                            (2.5e-4 / ww**2, COLOR["macroturbulence"], "2.5e-4 / w²")]:
    ax.plot(ww, guide, color=color, lw=0.9, ls=(0, (1, 2.5)))
    ax.text(130, guide[-1], label, color=TEXT2, fontsize=8, ha="left", va="center",
            clip_on=False)
ax.axhline(1e-4, color=GRAY, lw=0.8, ls=(0, (4, 3)))
ax.text(0.21, 1.15e-4, "1e-4", color=TEXT2, fontsize=8, va="bottom")
for label, color, marker, ls, kernel, widths, os_ in series:
    hollow = os_ == 16
    ax.plot(widths, results[label], color=color, ls=ls, marker=marker, ms=5.5,
            mfc="white" if hollow else color, mec=color if hollow else "white",
            mew=1.2, label=label)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.2, 120)
ax.set_ylim(1e-13, 1e-2)
ax.set_xlabel("kernel width w (samples)")
ax.set_ylabel("largest |grasp − reference|")
ax.set_title("Error against kernel width, on a step and a one-sample dip")
ax.legend(loc="lower right")
save(fig, "ringing_width.png")
