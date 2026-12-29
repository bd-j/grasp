# %% [markdown]
# # From a model spectrum to a measured one
#
# Figures and numbers for `doc/overview.md`: a model spectrum carried through the
# physical chain with grasp. The model is native C3K (the Sun's Ca H&K region,
# sampled at λ/Δλ = 300,000; `tests/data`). It is broadened by a velocity
# dispersion, redshifted, smoothed by an instrument's line-spread function, and
# averaged over the detector's pixels.

# %%
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "../../tests")
import grasp
from grasp import LSF, Pixels, Samples, Smoother, sigma_from_R
from testdata import load_input
from figstyle import COLORS, GRAY, READING_COLORS, save, setup

setup()
data = load_input("native_sun_cahk")
wave, flux = data["wave"], jnp.asarray(data["flux"])
print(f"{wave.size} samples, {wave[0]:.1f}–{wave[-1]:.1f} Å")

# %% [markdown]
# ## The chain
#
# σ_v = 60 km/s, z = 0.1, an LSF of R = 2000 constant in velocity, and pixels
# of 1.5 Å in the observed frame, about 2 per FWHM of the result. Each stage is one `Smoother`, so the figure shows
# what each step adds.

# %%
sigma_v, z = 60.0, 0.1
rest = np.linspace(3920.0, 3990.0, 2801)
observed = rest * (1 + z)
edges = np.arange(observed[0], observed[-1], 1.5)
source = Samples(wave)

broadened = Smoother(source, Samples(rest), bounds=dict(sigma_v=200.0))
shifted = Smoother(source, Samples(observed), bounds=dict(sigma_v=200.0, z=(0.09, 0.11)))
lsf = LSF(sigma_v=sigma_from_R(2000))
instrument = Smoother(source, Samples(observed), lsf=lsf, bounds=dict(sigma_v=200.0, z=(0.09, 0.11)))
detector = Smoother(source, Pixels(edges), lsf=lsf, bounds=dict(sigma_v=200.0, z=(0.09, 0.11)))

f_broad = np.asarray(broadened(flux, sigma_v=sigma_v))
f_shift = np.asarray(shifted(flux, sigma_v=sigma_v, z=z))
f_inst = np.asarray(instrument(flux, sigma_v=sigma_v, z=z))
f_pix = np.asarray(detector(flux, sigma_v=sigma_v, z=z))
print(detector.summary())

# %%
fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.6))
native = (wave > rest[0]) & (wave < rest[-1])
ax = axes[0]
ax.plot(wave[native], data["flux"][native], color=GRAY, lw=0.5, label="model, R = 300,000")
ax.plot(rest, f_broad, color=COLORS[0], label=f"σ_v = {sigma_v:g} km/s")
ax.set_xlabel("rest wavelength (Å)")
ax.set_title("1. the model, broadened by the stars' velocities (rest frame)")
ax.set_ylim(-0.05, 1.6)
ax.legend(loc="upper left", ncol=2)

ax = axes[1]
ax.plot(observed, f_shift, color=COLORS[0], label=f"σ_v, at z = {z:g}")
ax.plot(observed, f_inst, color=COLORS[1], label="+ LSF, R = 2000")
ax.set_xlabel("observed wavelength (Å)")
ax.set_title("2. redshifted, and smoothed by the instrument's LSF (observed frame)")
ax.set_ylim(-0.05, 1.45)
ax.legend(loc="upper left", ncol=2)

ax = axes[2]
ax.plot(observed, f_inst, color=COLORS[1], label="+ LSF")
ax.stairs(f_pix, edges, color=READING_COLORS["constant"], lw=1.5, label="1.5 Å pixel averages")
ax.set_xlabel("observed wavelength (Å)")
ax.set_title("3. averaged over the detector's pixels")
ax.set_xlim(4315, 4375)
ax.set_ylim(-0.05, 1.45)
ax.legend(loc="upper left", ncol=2)
for ax in axes:
    ax.set_ylabel("flux")
fig.tight_layout()
save(fig, "chain.png")

# %% [markdown]
# ## Gradients, and many spectra at once
#
# The call is jitted, differentiable in the flux and every bounded parameter,
# and maps over batches with `jax.vmap`.

# %%
loss = lambda s, zz: jnp.sum(detector(flux, sigma_v=s, z=zz)**2)
print("d loss / d sigma_v, d z:", jax.grad(loss, argnums=(0, 1))(60.0, 0.1))
batch = jax.vmap(lambda s: detector(flux, sigma_v=s, z=0.1))(jnp.array([40.0, 60.0, 80.0]))
print("batch of three:", batch.shape)
print("outside the bounds:", np.isnan(np.asarray(detector(flux, sigma_v=250.0, z=0.1))).all())
