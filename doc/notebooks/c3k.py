# %% [markdown]
# # C3K: sampling and spectral content
#
# Figures and numbers for `doc/c3k.md`, from the native C3K cutouts in
# `tests/data/inputs`: how the spectra are sampled, how narrow their lines are,
# how much they hold near the Nyquist frequency, and what reading them, and
# snapping their rounded wavelengths onto a lattice, does when they are smoothed.
# One cell also reads the full C3K file the cutouts come from, if it exists on
# this machine (`tests/data/README.md`).
#
# Terms: `h` is the sample spacing in km/s; frequencies are in cycles per input
# sample, so the Nyquist frequency is 0.5.

# %%
import sys
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "../../tests")
from grasp import kernels, reference
from grasp.fft import FFTPlan
from grasp.grids import lattice
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from grasp.sampling import Samples
from testdata import load_input
from figstyle import COLORS, GRAY, save, setup

setup()

# the native cutouts: (file, label, the star's Teff in K)
CUTOUTS = [("native_sun_cahk", "Sun, Ca H&K", 5750),
           ("native_kgiant_cahk", "K giant, Ca H&K", 4500),
           ("native_adwarf_cahk", "A dwarf, Ca H&K", 9500),
           ("native_sun_ngsl430", "Sun, 3750–4350 Å", 5750),
           ("native_sun_halpha", "Sun, Hα", 5750),
           ("native_adwarf_halpha", "A dwarf, Hα", 9500),
           ("native_mdwarf_ngsl750", "M dwarf, 6320–6980 Å", 3500),
           ("native_sun_cat", "Sun, Ca triplet", 5750),
           ("native_kgiant_cat", "K giant, Ca triplet", 4500),
           ("native_sun_co", "Sun, CO 2.3 µm", 5750),
           ("native_kgiant_co", "K giant, CO 2.3 µm", 4500)]
SPECTRA = {name: load_input(name) for name, _, _ in CUTOUTS}
# SYNTHE's grid: uniform in ln(λ / nm), in steps of ln(1 + 1/300,000)
RATIOLG = np.log1p(1 / 300_000)
H = CKMS * RATIOLG
print(f"SYNTHE's grid: h = c ln(1 + 1/300,000) = {H:.5f} km/s")

# %% [markdown]
# ## Sampling
#
# The stored wavelengths are rounded to 1e-4 Å. Below: the spread of the
# spacings; the largest distance of any sample from the lattice grasp fits to it
# (`grids.lattice`); the largest that rounding to 1e-4 Å can give,
# `c (5e-5 Å) / λ_min`; and how far the fitted lattice lies from SYNTHE's own,
# whose wavelengths are `10 Å × (1 + 1/300,000)^k` for integers k. All in units
# of h.

# %%
print(f"{'cutout':24s} {'spacings':>17s} {'off lattice':>12s} {'rounding':>9s} {'fit − SYNTHE':>13s}")
for name, label, _ in CUTOUTS:
    w = SPECTRA[name]["wave"]
    assert np.allclose(w * 1e4, np.round(w * 1e4), rtol=0, atol=1e-6)   # multiples of 1e-4 Å
    x = CKMS * np.log(w)
    d, i = np.diff(x), np.arange(x.size)
    origin, step = lattice(x)
    off = np.max(np.abs(x - origin - step * i)) / step
    k = np.round(np.log(w / 10) / RATIOLG)
    synthe = CKMS * (np.log(10) + k * RATIOLG)
    fit = np.max(np.abs(origin + step * i - synthe)) / H
    print(f"{label:24s} {d.min() / d.mean() - 1:+.2%} to {d.max() / d.mean() - 1:+.2%} "
          f"{off:10.4f} h {CKMS * 5e-5 / w.min() / step:7.4f} h {fit:11.1e} h")
print(f"\nrounding to 1e-4 Å at 1500 Å: {CKMS * 5e-5 / 1500 / H:.4f} h")

# %% [markdown]
# ### The whole library file
#
# The file the cutouts come from holds every star's spectrum on one wavelength
# grid. If it is on this machine, its coverage, and the largest distance of its
# wavelengths from SYNTHE's lattice. The cutouts are enough for everything else
# in this notebook.

# %%
C3K = Path.home() / ("Projects/c3k-fsps-lib/output/c3k_v2.3/vt10_allfal/spec/"
                     "c3k_v2.3_feh+0.00_afe+0.0.spec.h5")
if C3K.exists():
    import h5py
    with h5py.File(C3K, "r") as f:
        wave = f["wavelengths"][:]
        print(f"{C3K.name}: datasets {sorted(f.keys())}, spectra {f['spectra'].shape}")
    k = np.round(np.log(wave / 10) / RATIOLG)
    off = np.abs(CKMS * np.log(wave) - CKMS * (np.log(10) + k * RATIOLG)) / H
    print(f"{wave.size} wavelengths, {wave[0]:.1f}–{wave[-1]:.1f} Å; "
          f"steps of k: {np.unique(np.diff(k))}")
    print(f"largest distance from SYNTHE's lattice: {off.max():.4f} h, at {wave[off.argmax()]:.1f} Å")
else:
    print(f"{C3K} is not on this machine: skipped")

# %% [markdown]
# ## Doppler widths of the narrowest lines
#
# A weak line's core is a Doppler profile with `b² = 2kT/m + ξ²` (the thermal
# speed of an atom or molecule of mass `m` at temperature `T`, and the
# microturbulence `ξ = 1 km/s` of the `vt10` grid). Its dispersion is `σ = b/√2`.
# Below: the FWHM in samples, at `T = Teff`.

# %%
K_B, AMU, XI = 1.380649e-23, 1.66053907e-27, 1.0
species = {"CO": 28.01, "Ca": 40.08, "Fe": 55.85, "TiO": 63.87, "Ba": 137.33}
print("FWHM of a Doppler core, in samples")
print(f"{'Teff (K)':>9s}" + "".join(f"{s:>7s}" for s in species))
for teff in (9500, 5750, 4500, 3500):
    row = []
    for m in species.values():
        b = np.sqrt(2 * K_B * teff / (m * AMU) / 1e6 + XI**2)       # km/s
        row.append(SIGMA_TO_FWHM * b / np.sqrt(2) / H)
    print(f"{teff:9d}" + "".join(f"{v:7.2f}" for v in row))

# %% [markdown]
# ## How much lies near the Nyquist frequency
#
# Each cutout's flux, with a cubic trend removed and a Hann window applied, is
# Fourier transformed. The amplitude is given relative to its median over
# 0.02–0.05 cycles per sample, as the median in each band. A band-limited spectrum
# keeps falling toward the Nyquist frequency; a floor that stops falling there is
# the sign of aliasing.
#
# The rounded wavelengths offset each sample by `δx` from the lattice, which
# changes it by about `f′ δx`. The last column is that term's amplitude near the
# Nyquist frequency, on the same scale.

# %%
def amplitude(g):
    """Frequencies and Hann-windowed amplitude spectrum of a series, cubic trend removed."""
    i = np.arange(g.size)
    g = (g - np.polyval(np.polyfit(i, g, 3), i)) * np.hanning(g.size)
    return np.fft.rfftfreq(g.size), np.abs(np.fft.rfft(g))


BANDS = [(0.10, 0.15), (0.20, 0.25), (0.30, 0.35), (0.40, 0.45), (0.45, 0.50)]
print(f"{'cutout':24s}" + "".join(f"{a:.2f}-{b:.2f}".rjust(11) for a, b in BANDS) + "   rounding")
curves = {}
for name, label, _ in CUTOUTS:
    d = SPECTRA[name]
    x, f = CKMS * np.log(d["wave"]), d["flux"]
    i = np.arange(x.size)
    b, a = np.polyfit(i, x, 1)
    nu, F = amplitude(f)
    _, J = amplitude(np.gradient(f) * (x - a - b * i) / b)
    ref = np.median(F[(nu > 0.02) & (nu < 0.05)])
    band = lambda A, lo, hi: np.median(A[(nu > lo) & (nu < hi)]) / ref
    print(f"{label:24s}" + "".join(f"{band(F, lo, hi):11.1e}" for lo, hi in BANDS)
          + f"   {band(J, 0.45, 0.5):8.1e}")
    # medians in bins 0.01 wide, for the figure
    edges = np.arange(0.0, 0.5001, 0.01)
    curves[label] = (0.5 * (edges[1:] + edges[:-1]),
                     np.array([band(F, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]))

sigma_fe = 2.74 / SIGMA_TO_FWHM   # Fe at 5750 K with ξ = 1 km/s (table above), in samples
doppler = lambda v: np.exp(-2 * np.pi**2 * sigma_fe**2 * (v**2 - 0.035**2))
print(f"{'Doppler core, σ = 1.16':24s}" + "".join(f"{doppler((lo + hi) / 2):11.1e}"
                                                 for lo, hi in BANDS))

# %%
# the two cutouts that keep falling toward Nyquist get their own colors
FALLING = ["A dwarf, Hα", "Sun, CO 2.3 µm"]
GROUPS = [("the other 9 cutouts", COLORS[0], 0.9,
           [label for _, label, _ in CUTOUTS if label not in FALLING]),
          (FALLING[0], COLORS[1], 1.3, [FALLING[0]]),
          (FALLING[1], COLORS[2], 1.3, [FALLING[1]])]
fig, ax = plt.subplots(figsize=(7.0, 3.4))
for group, color, lw, labels in GROUPS:
    for k, label in enumerate(labels):
        v, A = curves[label]
        ax.semilogy(v, A, color=color, lw=lw, alpha=0.85, label=group if k == 0 else None)
vv = np.linspace(0.005, 0.5, 200)
ax.semilogy(vv, doppler(vv), color=GRAY, lw=1.2, ls=(0, (4, 3)),
            label="a Doppler core, σ = 1.16 samples (Fe, 5750 K)")
ax.set_xlim(0, 0.5)
ax.set_ylim(1e-4, 3)
ax.set_xlabel("frequency (cycles per sample); Nyquist = 0.5")
ax.set_ylabel("amplitude, relative to 0.02–0.05")
ax.set_title("Native C3K: how much lies near the Nyquist frequency")
ax.legend(loc="lower left", fontsize=7.5)
save(fig, "c3k_spectra.png")

# %% [markdown]
# ## Reading the samples, and snapping them
#
# Each cutout smoothed by a Gaussian of σ_k = 1.6 km/s (the UVES LSF), and of 3
# and 11 km/s (XSL) for two of them, at 1500 outputs offset from the samples.
# Each column is grasp against a reference that reads the samples the same way:
#
# - **band-limited, snapped** (the default): the samples taken to lie on the
#   lattice fitted to them, against `reference.bandlimited` on SYNTHE's own
#   lattice;
# - **linear, kept where stored** (`snap=False`), by exact coefficients, against
#   `reference.convolve`, which reads the samples where they are stored;
# - **linear, snapped**, against the same reference: what taking the stored
#   wavelengths as the lattice does to the linear reading;
# - **band-limited, kept where stored** (`snap=False`), as if the model had been
#   computed at the stored wavelengths, against the reference on SYNTHE's
#   lattice: what that choice costs the default reading;
# - **band-limited on SYNTHE's lattice**: the same values placed on SYNTHE's
#   lattice exactly, against the same reference, to separate the fitted
#   lattice's small offset from SYNTHE's (Sampling, above) from the reading
#   itself;
# - **the reference**: how far the band-limited reference moves when its fine
#   grid is made twice as fine (64 to 128 times the samples), which bounds its
#   own error.
#
# Errors are the largest differences relative to the local flux, and, where
# marked, relative to the cutout's largest flux. Then the two readings,
# band-limited and linear, against each other.

# %%
def smoothed(name, sigma_k):
    """grasp's three readings at σ_k (km/s), the two references, and the outputs' x."""
    w, f = SPECTRA[name]["wave"], SPECTRA[name]["flux"]
    x = CKMS * np.log(w)
    x_out = np.linspace(x[0] + 8 * sigma_k + 120, x[-1] - 8 * sigma_k - 120, 1500) + 0.37
    k = np.round(np.log(w / 10) / RATIOLG)
    x_synthe = CKMS * (np.log(10) + k * RATIOLG)
    x_fine, f_fine = reference.bandlimited(x_synthe / CKMS, f, 64)
    refs = {"bandlimited": reference.convolve(x_fine, f_fine, x_out / CKMS, "gaussian",
                                              sigma_k / CKMS),
            "linear": reference.convolve(x / CKMS, f, x_out / CKMS, "gaussian", sigma_k / CKMS)}
    x_fine, f_fine = reference.bandlimited(x_synthe / CKMS, f, 128)
    refs["bandlimited, 128"] = reference.convolve(x_fine, f_fine, x_out / CKMS, "gaussian",
                                                  sigma_k / CKMS)
    outs = {}
    for key, source in (("bandlimited", Samples(w)),
                        ("bandlimited, SYNTHE", Samples(np.exp(x_synthe / CKMS))),
                        ("bandlimited, kept", Samples(w, snap=False)),
                        ("linear, kept", Samples(w, reading="linear", snap=False)),
                        ("linear, snapped", Samples(w, reading="linear"))):
        plan = FFTPlan(source, np.exp(x_out / CKMS), "velocity", reach=8 * sigma_k + 2)
        outs[key] = np.asarray(plan(jnp.asarray(f), kernels.gaussian_transfer(plan.nu, sigma_k)))
    return outs, refs


print(f"{'cutout':24s} {'σ_k':>5s} {'band-lim.':>10s} {'(of max)':>9s} {'lin, kept':>10s} "
      f"{'(of max)':>9s} {'lin, snapped':>13s} {'b-l, kept':>10s} {'SYNTHE (of max)':>16s} "
      f"{'ref (of max)':>13s}")
for name, label, _ in CUTOUTS:
    for sigma_k in ((1.6, 3.0, 11.0) if name in ("native_sun_halpha", "native_sun_cahk")
                    else (1.6,)):
        outs, refs = smoothed(name, sigma_k)
        rel = lambda out, ref: np.max(np.abs(out / ref - 1))
        of_max = lambda out, ref: np.max(np.abs(out - ref)) / ref.max()
        print(f"{label:24s} {sigma_k:5.1f} {rel(outs['bandlimited'], refs['bandlimited']):10.1e} "
              f"{of_max(outs['bandlimited'], refs['bandlimited']):9.1e} "
              f"{rel(outs['linear, kept'], refs['linear']):10.1e} "
              f"{of_max(outs['linear, kept'], refs['linear']):9.1e} "
              f"{rel(outs['linear, snapped'], refs['linear']):13.1e} "
              f"{rel(outs['bandlimited, kept'], refs['bandlimited']):10.1e} "
              f"{of_max(outs['bandlimited, SYNTHE'], refs['bandlimited']):16.1e} "
              f"{of_max(refs['bandlimited, 128'], refs['bandlimited']):13.1e}")

# %% [markdown]
# The two readings against each other, at σ_k = 1.6 km/s: how far the default,
# band-limited reading lies from straight lines between the same samples (kept
# where stored), relative to the cutout's largest flux and to the local flux.

# %%
print(f"{'cutout':24s} {'of the max':>11s} {'of the local':>13s}")
for name, label, _ in CUTOUTS:
    outs, refs = smoothed(name, 1.6)
    diff = outs["bandlimited"] - outs["linear, kept"]
    print(f"{label:24s} {np.max(np.abs(diff)) / refs['linear'].max():11.1e} "
          f"{np.max(np.abs(diff / refs['linear'])):13.1e}")
