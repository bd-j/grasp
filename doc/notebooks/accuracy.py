# %% [markdown]
# # Accuracy against speed: the knobs
#
# Figures and numbers for `doc/accuracy.md`: what each setting of the output
# interpolation costs and buys, what the knots under an LSF that varies with λ
# cost and buy, and what each reading of the input costs. Times are for one jitted
# call on this machine's CPU, the fastest of several; they scale with the input's
# size and are meant for comparison between settings.

# %%
import platform
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "../../tests")
import grasp
from grasp import LSF, Pixels, Samples, Smoother
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from testdata import load_input
from figstyle import COLORS, GRAY, READING_COLORS, TEXT2, save, setup

setup()
print(platform.machine(), platform.processor(), "jax", jax.__version__, jax.devices())


def best_time(f, repeat=7):
    """The fastest of ``repeat`` calls of ``f()``, after one to compile, in ms."""
    jax.block_until_ready(f())
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        jax.block_until_ready(f())
        times.append(time.perf_counter() - t0)
    return 1e3 * min(times)

# %% [markdown]
# ## The output interpolation
#
# A forest of Gaussian absorption lines (depths 0.1–0.6) at 3 samples per FWHM,
# 100,000 samples on a lattice in ln λ (h = 1 km/s), smoothed by a Gaussian of
# σ_k = 1 sample (σ_t = 1.6 samples) or 3 samples (σ_t = 3.3), and evaluated at
# 20,000 wavelengths off the grid's nodes. Each setting's error is its difference
# from the exact evaluation (`interpolation="bandlimited"`), so it is the
# interpolation's alone; the reading's own error is marked.

# %%
H, N = 1.0, 100_000
X = CKMS * np.log(4000.0) + H * np.arange(N)
rng = np.random.default_rng(7)
centers = X[500] + rng.uniform(0, (N - 1000) * H, 5000)
depths = rng.uniform(0.1, 0.6, 5000)
sigma_line = 3 * H / SIGMA_TO_FWHM


def forest(x, sigma):
    x = np.asarray(x, float)
    out = np.ones_like(x)
    for d, c in zip(depths, centers):
        near = np.abs(x - c) < 12 * sigma
        out[near] -= d * sigma_line / sigma * np.exp(-0.5 * ((x[near] - c) / sigma)**2)
    return out


flux = jnp.asarray(forest(X, sigma_line))
x_out = np.sort(X[1000] + rng.uniform(0, (N - 2000) * H, 20_000))
settings = [("linear", 8), ("linear", 16), ("linear", 32), ("cubic", 1), ("cubic", 2),
            ("cubic", 4), ("cubic", 8), ("cubic", 16), ("bandlimited", None)]
results = {}
for sigma_k in (1.0, 3.0):
    truth = forest(x_out, np.hypot(sigma_line, sigma_k * H))
    outs = {}
    for interpolation, upsample in settings:
        sm = Smoother(Samples(np.exp(X / CKMS)), Samples(np.exp(x_out / CKMS)),
                      bounds=dict(sigma_v=4.0), interpolation=interpolation, upsample=upsample)
        outs[(interpolation, upsample)] = np.asarray(sm(flux, sigma_v=sigma_k * H))
        ms = best_time(lambda: sm(flux, sigma_v=sigma_k * H))
        results[(sigma_k, interpolation, upsample)] = [ms, None]
    exact = outs[("bandlimited", None)]
    for key, out in outs.items():
        results[(sigma_k,) + key][1] = np.max(np.abs(out - exact))
    results[(sigma_k, "reading")] = np.max(np.abs(exact - truth))

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, sigma_k in zip(axes, (1.0, 3.0)):
    for interpolation, color in (("linear", COLORS[2]), ("cubic", COLORS[1])):
        pts = [(results[(sigma_k, i, u)], u) for i, u in settings if i == interpolation]
        ax.loglog([p[0][0] for p in pts], [max(p[0][1], 1e-15) for p in pts], "o-", ms=4,
                  color=color, label=f"{interpolation}, from h/X")
        for (ms, err), u in pts:
            ax.annotate(f"h/{u}", (ms, max(err, 1e-15)), textcoords="offset points",
                        xytext=(4, 3), fontsize=7, color=TEXT2)
    ms = results[(sigma_k, "bandlimited", None)][0]
    ax.axvline(ms, color=COLORS[0], lw=1.2, label="band-limited (exact)")
    ax.axhline(results[(sigma_k, "reading")], color=GRAY, ls="--", lw=1,
               label="the reading's own error")
    ax.set_title(f"σ_t = {np.hypot(sigma_line, sigma_k):.1f} samples")
    ax.set_xlabel("time per call (ms)")
axes[0].set_ylabel("largest error (continuum = 1)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=(0, 0.07, 1, 1))
save(fig, "knobs_interpolation.png")
print("σ_k  setting          ms     error")
for key, value in results.items():
    if len(key) == 3:
        ms, err = value
        step = "exact" if key[2] is None else f"h/{key[2]}"
        print(f"{key[0]:3g}  {key[1]:11s} {step:6s} {ms:7.2f}  {err:.1e}")
for s in (1.0, 3.0):
    print(f"σ_k = {s}: the reading's own error {results[(s, 'reading')]:.1e}")

# %% [markdown]
# ## Knots under an LSF that varies with λ
#
# Native C3K near Hα (1 km/s samples), under an LSF whose σ rises from 0.15 to
# 0.39 Å, sampled every 0.02 Å, about 20 outputs per σ. Each output summed one by
# one (`knots_per_sigma=None`) against sums at knots and a cubic spline through
# them.

# %%
star = load_input("native_sun_halpha")
sun = jnp.asarray(star["flux"])
lsf = LSF(sigma_lambda=lambda lam: 0.15 + 0.24 * (np.asarray(lam) - 6540.0) / 50.0)
dense = Samples(np.arange(6540.0, 6590.0, 0.02))
knot_results = {}
reference_out = None
for k in (None, 16, 8, 4, 2):
    sm = Smoother(Samples(star["wave"]), dense, lsf=lsf, knots_per_sigma=k)
    out = np.asarray(sm(sun))
    if k is None:
        reference_out = out
    knot_results[k] = (best_time(lambda: sm(sun)), np.max(np.abs(out / reference_out - 1)),
                       sm.plan.knots.size if sm.plan.knots is not None else dense.size)
fig, ax = plt.subplots(figsize=(3.6, 2.6))
ks = [16, 8, 4, 2]
ax.loglog([knot_results[k][0] for k in ks], [knot_results[k][1] for k in ks], "o-",
          color=COLORS[0], ms=4, label="knots per σ")
for k in ks:
    ax.annotate(str(k), (knot_results[k][0], knot_results[k][1]), textcoords="offset points",
                xytext=(4, 3), fontsize=7, color=TEXT2)
ax.axvline(knot_results[None][0], color=GRAY, ls="--", lw=1, label="every output summed")
ax.set_xlabel("time per call (ms)")
ax.set_ylabel("largest error (relative)")
ax.legend(loc="upper right", fontsize=7)
save(fig, "knobs_knots.png")
for k, (ms, err, n) in knot_results.items():
    print(f"knots_per_sigma={k}: {ms:.2f} ms, {n} sums, error {err:.1e}")

# %% [markdown]
# ## What each reading costs
#
# The forest above, smoothed by σ_k = 1 sample, on its lattice and with its
# wavelengths jittered off it by up to 0.3 of a step: the time for one call, and
# to build and compile the `Smoother`, each with its default output evaluation
# (exact for the band-limited reading, the cubic from h/4 for the others).

# %%
x_jitter = X + rng.uniform(-0.3, 0.3, N) * H
cases = [("bandlimited", X), ("cubic", X), ("linear", X), ("cubic", x_jitter),
         ("linear", x_jitter)]
print("reading        input        build+compile (s)   call (ms)")
for reading, x in cases:
    t0 = time.perf_counter()
    sm = Smoother(Samples(np.exp(x / CKMS), reading=reading), Samples(np.exp(x_out / CKMS)),
                  bounds=dict(sigma_v=4.0))
    jax.block_until_ready(sm(flux, sigma_v=1.0))
    build = time.perf_counter() - t0
    ms = best_time(lambda: sm(flux, sigma_v=1.0))
    where = "on a lattice" if x is X else "off a lattice"
    print(f"{reading:12s}   {where:13s}  {build:8.2f}           {ms:8.2f}")
