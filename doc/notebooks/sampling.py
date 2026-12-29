# %% [markdown]
# # Sampling: what lies between the samples
#
# Figures and numbers for `doc/sampling.md`: what each reading puts between the
# samples of a line, what it does to the samples' Fourier transform, aliasing,
# how the readings' errors fall as a kernel smooths them, and pixel averages
# against point samples on the output side.

# %%
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf

from grasp import kernels, readings
from grasp.fft import FFTPlan
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from grasp.sampling import Pixels, Samples
from figstyle import GRAY, READING_COLORS, TEXT2, save, setup

setup()
LABELS = {"bandlimited": "band-limited", "cubic": "cubic spline", "linear": "linear",
          "constant": "pixels, flat", "bandlimited-average": "pixels, band-limited"}

# %% [markdown]
# ## A line, read four ways
#
# A Gaussian absorption line of depth 0.6, sampled at 2 and 5 samples per FWHM
# (spacing h = 1). Three readings take the samples as point values; the fourth
# takes values that are averages over each pixel, and draws them flat across it.

# %%
def line(x, sigma, depth=0.6):
    """A Gaussian absorption line on a unit continuum."""
    return 1 - depth * np.exp(-0.5 * (x / sigma)**2)


def line_average(edges, sigma, depth=0.6):
    """The line's averages over pixels between ``edges``."""
    a, b = edges[:-1], edges[1:]
    cdf = lambda u: 0.5 * (1 + erf(u / (np.sqrt(2) * sigma)))
    return 1 - depth * sigma * np.sqrt(2 * np.pi) * (cdf(b) - cdf(a)) / (b - a)


def read(reading, k, values, x):
    """The reading of ``values`` at integer positions ``k``, evaluated at ``x``."""
    match reading:
        case "bandlimited":
            return 1 + np.sinc(x[:, None] - k[None, :]) @ (values - 1)
        case "cubic":
            return CubicSpline(k, values, bc_type="natural")(x)
        case "linear":
            return np.interp(x, k, values)
        case "constant":
            return values[np.clip(np.round(x - k[0]).astype(int), 0, k.size - 1)]


k = np.arange(-60, 61).astype(float)
x = np.linspace(-6, 6, 2401)
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), sharex=True,
                         gridspec_kw=dict(height_ratios=[2.2, 1]))
worst = {}
for col, per_fwhm in enumerate([2, 5]):
    sigma = per_fwhm / SIGMA_TO_FWHM
    top, bottom = axes[0, col], axes[1, col]
    top.plot(x, line(x, sigma), color=GRAY, lw=3, alpha=0.6, label="the line")
    points = line(k, sigma)
    averages = line_average(np.r_[k - 0.5, k[-1] + 0.5], sigma)
    for reading in ("bandlimited", "cubic", "linear", "constant"):
        values = averages if reading == "constant" else points
        y = read(reading, k, values, x)
        top.plot(x, y, color=READING_COLORS[reading], lw=1.2, label=LABELS[reading])
        if reading != "constant":
            # the flat reading's steps would swamp the others' differences
            bottom.plot(x, y - line(x, sigma), color=READING_COLORS[reading], lw=1.2)
        worst[(per_fwhm, reading)] = np.max(np.abs(y - line(x, sigma)))
    inside = np.abs(k) <= 6
    top.plot(k[inside], points[inside], "o", color=TEXT2, ms=4, zorder=5, label="point values")
    top.set_title(f"{per_fwhm} samples per FWHM")
    bottom.set_xlabel("position (samples)")
    bottom.axhline(0, color=GRAY, lw=0.8)
axes[0, 0].set_ylabel("flux")
axes[1, 0].set_ylabel("reading − line")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
fig.align_ylabels(axes[:, 0])
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "readings_between.png")
for key, value in worst.items():
    print(key, f"{value:.2g}")

# %% [markdown]
# ## What the readings do in Fourier space
#
# The samples' transform is the line's own plus a copy centered on every multiple
# of the sampling frequency 1/h (aliasing). Every reading multiplies it by its own
# Φ(ν h) (`grasp.readings.transfer`). Shown for the line at 2 samples per FWHM.

# %%
sigma = 2 / SIGMA_TO_FWHM
nu = np.linspace(0, 2.0, 2001)
true = np.abs(0.6 * sigma * np.sqrt(2 * np.pi) * np.exp(-2 * (np.pi * sigma * nu)**2))**2
samples = np.abs(sum(0.6 * sigma * np.sqrt(2 * np.pi) * np.exp(-2 * (np.pi * sigma * (nu - m))**2)
                     for m in range(-6, 7)))**2
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharex=True)
axes[0].semilogy(nu, samples / samples[0], color=TEXT2, label="the samples")
axes[0].semilogy(nu, true / true[0], color=GRAY, ls="--", label="the line")
axes[0].set_title("the samples' power")
axes[0].legend(loc="lower left")
for reading in ("bandlimited", "cubic", "linear", "constant"):
    phi = np.asarray(readings.transfer(nu, reading))
    axes[1].plot(nu, phi, color=READING_COLORS[reading], label=LABELS[reading])
    axes[2].semilogy(nu, np.maximum(phi**2 * samples / samples[0], 1e-12),
                     color=READING_COLORS[reading])
axes[1].set_title("each reading's Φ(ν h)")
axes[1].legend(loc="upper right")
axes[2].set_title("each reading's power")
for ax in axes:
    ax.axvline(0.5, color=GRAY, lw=0.8, ls=":")
    ax.set_xlabel("frequency ν h (cycles per sample)")
axes[0].set_ylim(1e-8, 2)
axes[2].set_ylim(1e-8, 2)
fig.tight_layout()
save(fig, "readings_fourier.png")
for reading in ("bandlimited", "cubic", "linear", "constant"):
    print(reading, "Φ at Nyquist", float(readings.transfer(0.4999999, reading)))

# %% [markdown]
# ## Aliasing
#
# Two sinusoids, at 0.3 and 0.7 cycles per sample, have the same samples: above
# the Nyquist frequency (0.5 cycles per sample) content folds back onto lower
# frequencies, and no reading can tell them apart.

# %%
xs = np.linspace(0, 10, 2001)
ks = np.arange(0, 11)
fig, ax = plt.subplots(figsize=(4.5, 1.9))
ax.plot(xs, np.cos(2 * np.pi * 0.3 * xs), color=READING_COLORS["bandlimited"],
        label="0.3 cycles per sample")
ax.plot(xs, np.cos(2 * np.pi * 0.7 * xs), color=READING_COLORS["cubic"],
        label="0.7 cycles per sample")
ax.plot(ks, np.cos(2 * np.pi * 0.3 * ks), "o", color=TEXT2, ms=5, zorder=5, label="samples")
ax.set_xlabel("position (samples)")
ax.set_yticks([-1, 0, 1])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=3)
save(fig, "aliasing.png")

# %% [markdown]
# ## How the readings' errors fall as a kernel smooths them
#
# A forest of Gaussian absorption lines (depths 0.1–0.6), on a lattice of
# h = 10 km/s in ln λ, smoothed by Gaussians of σ_k = 0.25–3 samples. Point values
# are read three ways; the lines' averages over the pixels between the samples
# two ways. The outputs are evaluated exactly (`interpolation="bandlimited"`), and
# compared with the lines smoothed in closed form, so each error is the reading's.

# %%
H = 10.0
N = 3000
X = CKMS * np.log(5000.0) + H * np.arange(N)
rng = np.random.default_rng(42)
centers = X[300] + rng.uniform(0, (N - 600) * H, 150)
depths = rng.uniform(0.1, 0.6, 150)
X_OUT = np.sort(X[600] + rng.uniform(0, (N - 1200) * H, 2000))


def forest(x, sigma_line, sigma):
    """The lines, each of area depth × σ_line √(2π), smoothed to dispersion ``sigma``."""
    x = np.asarray(x, float)
    return 1 - sum(d * sigma_line / sigma * np.exp(-0.5 * ((x - c) / sigma)**2)
                   for d, c in zip(depths, centers))


def forest_average(x_edges, sigma_line):
    """The lines' averages over pixels, in x, by Gauss-Legendre quadrature."""
    g, w = np.polynomial.legendre.leggauss(16)
    mid, half = 0.5 * (x_edges[1:] + x_edges[:-1]), 0.5 * np.diff(x_edges)
    pts = mid[:, None] + half[:, None] * g
    return (forest(pts.ravel(), sigma_line, sigma_line).reshape(pts.shape) * w).sum(1) / 2


sigma_k = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
x_edges = X[0] + H * (np.arange(N + 1) - 0.5)
errors = {}
for per_fwhm in (2.0, 3.0):
    sigma_line = per_fwhm * H / SIGMA_TO_FWHM
    sources = {r: (Samples(np.exp(X / CKMS), reading=r), forest(X, sigma_line, sigma_line))
               for r in ("bandlimited", "cubic", "linear")}
    averages = forest_average(x_edges, sigma_line)
    sources["constant"] = (Pixels(np.exp(x_edges / CKMS)), averages)
    sources["bandlimited-average"] = (Pixels(np.exp(x_edges / CKMS), reading="bandlimited"),
                                      averages)
    for name, (source, values) in sources.items():
        plan = FFTPlan(source, np.exp(X_OUT / CKMS), "velocity", 8 * 3 * H,
                       interpolation="bandlimited")
        for s in sigma_k:
            out = np.asarray(plan(jnp.asarray(values), kernels.gaussian_transfer(plan.nu, s * H)))
            truth = forest(X_OUT, sigma_line, np.hypot(sigma_line, s * H))
            errors[(per_fwhm, name, s)] = np.max(np.abs(out - truth))

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
for ax, per_fwhm in zip(axes, (2.0, 3.0)):
    for name in ("bandlimited", "cubic", "linear", "constant", "bandlimited-average"):
        ax.semilogy(sigma_k, [errors[(per_fwhm, name, s)] for s in sigma_k], "o-", ms=3,
                    color=READING_COLORS[name], label=LABELS[name])
    ax.set_title(f"lines at {per_fwhm:g} samples per FWHM")
    ax.set_xlabel("kernel σ_k (samples)")
axes[0].set_ylabel("largest error (continuum = 1)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "readings_error.png")
print("per FWHM, reading:", "  ".join(f"σ_k={s:g}" for s in sigma_k))
for per_fwhm in (2.0, 3.0):
    for name in LABELS:
        print(per_fwhm, f"{name:20s}", "  ".join(f"{errors[(per_fwhm, name, s)]:.1e}"
                                                for s in sigma_k))

# %% [markdown]
# ## The output: point samples or pixel averages
#
# A smoothed line, sampled by a detector at 2 pixels per FWHM. A pixel's value is
# the average over the pixel; a point sample is the value at its center. At four
# pixel phases (the line's center moved by quarters of a pixel), and the line's
# flux, Σ (1 − value) Δ, against output pixels per FWHM.

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
sigma = 2 / SIGMA_TO_FWHM
xx = np.linspace(-4, 4, 1601)
ax = axes[0]
ax.plot(xx, line(xx, sigma), color=GRAY, lw=3, alpha=0.6, label="the smoothed line")
edges = np.arange(-4.5, 4.6, 1.0)
for i, phase in enumerate((0.0, 0.25)):
    e = edges + phase
    avg = line_average(e, sigma)
    color = READING_COLORS["constant"] if i == 0 else READING_COLORS["bandlimited-average"]
    ax.stairs(avg, e, color=color, lw=1.4, label=f"pixel averages, phase {phase:g}")
    ax.plot(0.5 * (e[1:] + e[:-1]), line(0.5 * (e[1:] + e[:-1]), sigma), "o", color=color,
            ms=4, mfc="white", mew=1.2, label=f"point samples, phase {phase:g}")
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("position (output pixels)")
ax.set_ylabel("flux")
ax.legend(loc="lower left", fontsize=7, ncol=1, bbox_to_anchor=(0.0, 0.0))

ax = axes[1]
per_fwhm = np.linspace(0.6, 6, 60)
flux_true = 0.6 * np.sqrt(2 * np.pi)
loss = {"pixel averages": [], "point samples": []}
for p in per_fwhm:
    s = p / SIGMA_TO_FWHM
    worst_avg = worst_pt = 0.0
    for phase in np.linspace(0, 1, 9)[:-1]:
        e = np.arange(-60.5, 61) + phase
        c = 0.5 * (e[1:] + e[:-1])
        worst_avg = max(worst_avg, abs(np.sum(1 - line_average(e, s)) / (flux_true * s) - 1))
        worst_pt = max(worst_pt, abs(np.sum(1 - line(c, s)) / (flux_true * s) - 1))
    loss["pixel averages"].append(max(worst_avg, 1e-16))
    loss["point samples"].append(worst_pt)
ax.semilogy(per_fwhm, loss["point samples"], color=READING_COLORS["linear"],
            label="point samples")
ax.semilogy(per_fwhm, loss["pixel averages"], color=READING_COLORS["constant"],
            label="pixel averages")
ax.set_xlabel("output pixels per FWHM")
ax.set_ylabel("line flux error (fraction)")
ax.set_ylim(1e-17, 2)
ax.legend(loc="upper right")
fig.tight_layout()
save(fig, "output_sampling.png")
for p in (0.6, 1.2, 1.5, 2.0, 3.0):
    i = np.argmin(np.abs(per_fwhm - p))
    print(f"{per_fwhm[i]:.2f} per FWHM: point samples lose up to {loss['point samples'][i]:.1e}")

# %% [markdown]
# ## Going below zero near a saturated core
#
# A saturated absorption line, `exp(−τ₀ exp(−u²/2s²))` with s = 1.2 samples and
# τ₀ = 1000, whose flat-bottomed core has sharp shoulders, as point values at
# h = 1. The most negative value of each reading after smoothing by σ_k, evaluated
# exactly on a fine grid.

# %%
xs_ = CKMS * np.log(5000.0) + np.arange(4000) * 1.0
sat = np.exp(-1000.0 * np.exp(-0.5 * ((xs_ - xs_[2000] - 0.37) / 1.2)**2))
fine = xs_[1900] + np.arange(0, 200, 0.01)
print("σ_k (samples)   " + "   ".join(f"{r:>11s}" for r in ("bandlimited", "cubic", "linear")))
for s in (0.0, 0.5, 1.0, 1.6):
    lows = []
    for r in ("bandlimited", "cubic", "linear"):
        plan = FFTPlan(Samples(np.exp(xs_ / CKMS), reading=r), np.exp(fine / CKMS), "velocity",
                       8 * 1.6, interpolation="bandlimited")
        out = np.asarray(plan(jnp.asarray(sat), kernels.gaussian_transfer(plan.nu, s)))
        lows.append(min(out.min(), 0.0))
    print(f"{s:13.1f}   " + "   ".join(f"{v:11.1e}" for v in lows))

# %% [markdown]
# ## Values near a lattice: snapped or kept
#
# Lines at 3 samples per FWHM, computed at positions within 0.004 h of a uniform
# lattice (as if stored rounded), smoothed by σ_k = 1 sample. Read as band-limited,
# taking the values to lie on the lattice (`snap=True`, wrong here, as the model
# was computed off it), or keeping them where they are and moving them onto it to
# first order (`snap=False`); against the smoothed lines.

# %%
sigma_line = 3 * H / SIGMA_TO_FWHM
offsets = rng.uniform(-0.004, 0.004, N) * H
x_near = X + offsets
values = forest(x_near, sigma_line, sigma_line)
truth = forest(X_OUT, sigma_line, np.hypot(sigma_line, H))
for snap in (True, False):
    plan = FFTPlan(Samples(np.exp(x_near / CKMS), snap=snap), np.exp(X_OUT / CKMS), "velocity",
                   8 * 3 * H, interpolation="bandlimited")
    out = np.asarray(plan(jnp.asarray(values), kernels.gaussian_transfer(plan.nu, H)))
    print(f"snap={snap}: largest error {np.max(np.abs(out - truth)):.1e}")
