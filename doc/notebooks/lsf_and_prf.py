# %% [markdown]
# # The line-spread function and the pixel response function
#
# Figures for `doc/lsf_and_prf.md`: one wavelength spread across a detector's
# pixels, and one pixel's response to every wavelength; the two conventions for an
# LSF whose width varies; and the banded weight matrix grasp builds for it.

# %%
import jax
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf

from grasp.direct import Profile, banded_weights
from figstyle import COLORS, GRAY, TEXT2, save, setup

setup()
SIGMA = 0.6   # the LSF's dispersion, in pixels


def gauss(t, s):
    return np.exp(-0.5 * (t / s)**2) / (np.sqrt(2 * np.pi) * s)


def prf(t, s, width=1.0):
    """A Gaussian LSF of dispersion s averaged over a pixel of ``width``, at offset t from its center."""
    cdf = lambda u: 0.5 * (1 + erf(u / (np.sqrt(2) * s)))
    return (cdf(t + width / 2) - cdf(t - width / 2)) / width

# %% [markdown]
# ## One wavelength, and one pixel
#
# Left: monochromatic light at 0.3 pixel from a pixel's center, spread by a
# Gaussian LSF of σ = 0.6 pixel; each pixel collects the light that falls on it (a
# column of the weight matrix). Right: one pixel's value as the light's wavelength
# moves across it, the PRF (a row of the weight matrix), with the LSF, and the
# profile that results if the pixel is applied twice.

# %%
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
ax = axes[0]
lam0 = 0.3
t = np.linspace(-3.5, 3.5, 1401)
pixels = np.arange(-3, 4)
values = np.array([prf(lam0 - p, SIGMA) for p in pixels])
ax.bar(pixels, values, width=0.96, color=COLORS[3], alpha=0.85, label="each pixel's value")
ax.plot(t, gauss(t - lam0, SIGMA), color=COLORS[0], label="the LSF, light at 0.3")
ax.axvline(lam0, color=TEXT2, lw=0.8, ls=":")
for e in np.arange(-3.5, 4.0):
    ax.axvline(e, color="#e0e0e0", lw=0.8, zorder=0)
ax.set_xlabel("position on the detector (pixels)")
ax.set_ylabel("light per pixel")
ax.set_title("one wavelength, spread over the pixels")
ax.set_ylim(-0.03, 0.95)
ax.legend(loc="upper left", fontsize=7, ncol=2)

ax = axes[1]
ax.plot(t, gauss(t, SIGMA), color=COLORS[0], label="LSF")
ax.plot(t, prf(t, SIGMA), color=COLORS[3], label="PRF = LSF ⊗ pixel")
twice = np.convolve(prf(t, SIGMA), np.where(np.abs(t) <= 0.5, 1.0, 0.0), "same") * (t[1] - t[0])
ax.plot(t, twice, color=COLORS[7], ls="--", label="the pixel applied twice")
ax.plot(lam0 - pixels, values, "o", color=TEXT2, ms=4, label="the pixels at left")
ax.set_xlabel("light's offset from the pixel's center (pixels)")
ax.set_title("one pixel, for every wavelength")
ax.set_ylim(-0.03, 0.95)
ax.legend(loc="upper left", fontsize=7, ncol=2)
fig.tight_layout()
save(fig, "lsf_prf.png")
print("dispersions: LSF", SIGMA, "PRF", np.sqrt(SIGMA**2 + 1 / 12), "twice", np.sqrt(SIGMA**2 + 2 / 12))

# %% [markdown]
# ## Two conventions when the LSF's width varies
#
# σ grows from 0.5 at λ = 0 to 2.5 at λ = 20 (σ′ = 0.1, much steeper than any
# real instrument, to make the difference visible). The kernel each output sees,
# as a function of the input wavelength λ′: output-centered, a Gaussian of the
# width at the output; input-centered, each input's own Gaussian, evaluated at the
# output.

# %%
sigma_of = lambda lam: 0.5 + 0.1 * lam
lam_in = np.linspace(-3, 50, 5301)
fig, ax = plt.subplots(figsize=(7.0, 2.4))
for i, lam in enumerate((4.0, 10.0, 16.0)):
    out_c = gauss(lam_in - lam, sigma_of(lam))
    in_c = gauss(lam - lam_in, sigma_of(lam_in))
    ax.plot(lam_in, out_c, color=COLORS[0], label="output-centered" if i == 0 else None)
    ax.plot(lam_in, in_c, color=COLORS[1], ls="--", label="input-centered" if i == 0 else None)
    ax.axvline(lam, color=GRAY, lw=0.8, ls=":")
    mean_in = np.trapezoid(lam_in * in_c, lam_in) / np.trapezoid(in_c, lam_in)
    print(f"output at {lam}: input-centered area {np.trapezoid(in_c, lam_in):.4f}, "
          f"mean shifted by {mean_in - lam:+.3f} (2σσ′ = {2 * sigma_of(lam) * 0.1:.3f})")
ax.set_xlabel("input wavelength λ′")
ax.set_ylabel("weight")
ax.set_xlim(-2, 26)
ax.legend(loc="upper right")
save(fig, "centered.png")

# %% [markdown]
# ## The banded weight matrix
#
# grasp applies an LSF whose width varies by static weights: each output pixel is
# a weighted sum of the working grid's nodes within 8σ of it. The weights form a
# banded matrix, whose band widens with σ. Here σ grows from 1.5 to 3.5 grid steps
# across 40 pixels each 2 steps wide (`grasp.direct.banded_weights`, which needs
# σ of at least 1.5 steps to be exact).

# %%
profile = Profile(lambda lam: 1.5 + 0.025 * np.asarray(lam))
edges = np.arange(0.0, 80.01, 2.0)
node, out, w = banded_weights(-40.0, 1.0, "wavelength", edges[:-1], edges[1:], profile, "output")
W = np.zeros((edges.size - 1, node.max() + 1))
np.add.at(W, (out, node), w)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
ax = axes[0]
shown = np.where(W > 1e-12, np.log10(np.maximum(W, 1e-300)), np.nan)
im = ax.imshow(shown, aspect="auto", cmap="Blues", vmin=-12, vmax=0,
               extent=(-40.5, node.max() - 40 + 0.5, edges.size - 1.5, -0.5))
ax.set_xlabel("working-grid node (input)")
ax.set_ylabel("output pixel")
ax.grid(False)
ax.set_title("log₁₀ of each weight")
fig.colorbar(im, ax=ax, shrink=0.85)
ax = axes[1]
nodes = np.arange(W.shape[1]) - 40
for i, p in enumerate((3, 20, 37)):
    band = W[p] > 0
    ax.plot(nodes[band], W[p][band], "o-", ms=2.5, lw=1, color=COLORS[i], label=f"pixel {p}")
ax.set_xlabel("working-grid node (input)")
ax.set_ylabel("weight")
ax.set_title("three rows")
ax.legend(loc="upper right")
fig.tight_layout()
save(fig, "banded_matrix.png")
print("weights per pixel, first and last:", np.bincount(out)[[0, -1]], "rows sum to",
      np.abs(W.sum(axis=1) - 1).max())
