# %% [markdown]
# # Kernels
#
# Figures and numbers for `doc/kernels.md`: every kernel at a common FWHM against
# the Gaussian of that FWHM; how fast their transfer functions fall; the masked
# fiber and its top-hat approximation; and what each reading of a sampled kernel
# does to it.
#
# Offsets `t` and frequencies `ν` are in units of the common FWHM, and profiles
# have unit area.

# %%
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

from grasp import kernels
from grasp.resolution import SIGMA_TO_FWHM
from figstyle import COLORS, GRAY, TEXT, save, setup

setup()

# %% [markdown]
# ## Widths for a common FWHM
#
# Each kernel's width parameter for FWHM = 1. Rotation's half-maximum point
# depends on ε, and the Gauss-Hermite series' on h₃ and h₄, so both are found
# numerically. Robertson's fiber LSF and the masked fiber convolved with a
# Gaussian have no closed-form profile, so theirs come from their transfer
# functions by a numerical inverse cosine transform.
#
# The masked fiber takes the proportions of the example in `doc/usage.md`: a
# fiber image of radius r, a mask of half-width a = 2r/3, and optics that blur
# it by a Gaussian G of σ = r/15, much narrower than the image, so that the mask
# sets the profile's shape. So narrow a blur leaves the transfer function large
# out to u = 2πνr ≈ 8r/σ_G = 120, and the quadrature takes `NODES` nodes, enough
# to u ≈ 256 (doc/kernels.md).

# %%
EPSILON = 0.6                     # rotation: linear limb darkening
H3, H4 = 0.1, -0.05               # Gauss-Hermite coefficients
BETA_GG = 2.4174                  # Robertson's AAOmega fit
BETA_MOFFAT = 1.52                # NGSL's Moffat ...
CUTOFF = 41.2 / 3.54              # ... truncated at ±41.2 Å for a FWHM of 3.54 Å: 11.6 FWHM
MASK, OPTICS = 2 / 3, 1 / 15      # masked fiber: a and σ_G per unit fiber radius
NODES = 512                       # masked fiber: Gauss-Legendre nodes


def profile_from_transfer(transfer, t, nu_max=15.0):
    """A symmetric kernel's profile from its transfer function, K(t) = 2 ∫ H(ν) cos(2πνt) dν."""
    nu = np.linspace(0, nu_max, 30_001)
    H = np.asarray(transfer(jnp.asarray(nu))).real
    return np.array([2 * np.trapezoid(H * np.cos(2 * np.pi * nu * ti), nu)
                     for ti in np.atleast_1d(t)])


def fwhm_symmetric(profile, scale):
    """FWHM of a symmetric profile with its peak at 0, by root-finding the half maximum."""
    peak = profile(0.0)[0]
    return 2 * brentq(lambda t: profile(t)[0] - peak / 2, 1e-4 * scale, 3 * scale, xtol=1e-12)


def fwhm_sampled(t, k):
    """FWHM of a finely sampled profile, from its half-maximum crossings."""
    half = k.max() / 2
    above = np.flatnonzero(k >= half)
    i, j = above[0], above[-1]
    left = np.interp(half, [k[i - 1], k[i]], [t[i - 1], t[i]])
    right = np.interp(half, [k[j + 1], k[j]], [t[j + 1], t[j]])
    return right - left


sigma = 1 / SIGMA_TO_FWHM                               # Gaussian dispersion
t_fine = np.linspace(-4, 4, 800_001)
sigma_gh = 1 / fwhm_sampled(t_fine, np.asarray(kernels.gauss_hermite_profile(t_fine, 1.0, H3, H4)))
c1 = 2 * (1 - EPSILON) / (np.pi * (1 - EPSILON / 3))
c2 = EPSILON / (2 * (1 - EPSILON / 3))
u_half = brentq(lambda u: c1 * np.sqrt(1 - u**2) + c2 * (1 - u**2) - (c1 + c2) / 2, 0, 1)
vsini = 0.5 / u_half                                    # rotation half-width
zeta = 1 / 0.6994548019                                 # macroturbulence: FWHM = 0.69945 ζ
radius = 1 / np.sqrt(3)                                 # projected circle: FWHM = √3 r


def masked_optics(nu, r):
    """The masked fiber of radius r, with a = MASK r, convolved with G of σ = OPTICS r."""
    return (kernels.masked_fiber_transfer(nu, r, MASK * r, n_nodes=NODES)
            * kernels.gaussian_transfer(nu, OPTICS * r))


# the masked fiber ⊗ G for r = 1, then scaled to unit FWHM
fwhm_masked = fwhm_symmetric(lambda t: profile_from_transfer(lambda nu: masked_optics(nu, 1.0), t), 1.0)
r_masked = 1 / fwhm_masked
print(f"Gauss-Hermite σ = {sigma_gh:.5f}; rotation v sin i = {vsini:.5f}; "
      f"masked fiber ⊗ G: FWHM = {fwhm_masked:.5f} r, so r = {r_masked:.5f}")

# %%
t = np.linspace(-2, 2, 2001)
PHYSICAL = [
    ("Gaussian\n" r"($\sigma_v$)", kernels.gaussian_profile(t, sigma)),
    ("Gauss-Hermite\nh₃ = 0.1, h₄ = −0.05", kernels.gauss_hermite_profile(t, sigma_gh, H3, H4)),
    (f"Rotation\nε = {EPSILON}", kernels.rotation_profile(t, vsini, EPSILON)),
    ("Macroturbulence\n(radial-tangential)", kernels.macroturbulence_profile(t, zeta)),
]
INSTRUMENTAL = [
    ("Top-hat\n(a pixel)", kernels.tophat_profile(t, 1.0)),
    ("Projected circle\n(fiber image)", kernels.projected_circle_profile(t, radius)),
    ("Fiber LSF\n(Robertson)", profile_from_transfer(lambda nu: kernels.fiber_transfer(nu, 1.0), t)),
    ("Masked fiber ⊗ G\na = 2r/3, " r"$\sigma_G$" " = r/15",
     profile_from_transfer(lambda nu: masked_optics(nu, r_masked), t, 40.0)),
]
SAMPLED = [
    (f"Generalized Gaussian\nβ = {BETA_GG}", kernels.generalized_gaussian_profile(t, 1.0, BETA_GG)),
    (f"Moffat, truncated\nβ = {BETA_MOFFAT}", kernels.moffat_profile(t, 1.0, BETA_MOFFAT, CUTOFF)),
]
ROWS = [("Physical kernels, named by the Smoother", PHYSICAL),
        ("Instrumental kernels with closed-form transfer functions", INSTRUMENTAL),
        ("Instrumental kernels used as samples", SAMPLED)]

# check: every profile but the top-hat (which has no slope there) is at half its
# maximum at |t| = 1/2 from its peak
for _, row in ROWS:
    for name, k in row:
        k = np.asarray(k)
        if not name.startswith("Top-hat"):
            print(f"{name.replace(chr(10), ', '):45s} FWHM = {fwhm_sampled(t, k):.4f}")

# %% [markdown]
# ## Profiles
#
# Each kernel (dark) against the Gaussian of the same FWHM (dashed), in three
# groups: the physical kernels the `Smoother` names, the instrumental ones with
# closed-form transfer functions, and two measured LSF shapes that have none and
# are used as samples.

# %%
gauss = np.asarray(kernels.gaussian_profile(t, sigma))
fig = plt.figure(figsize=(7.0, 7.4))
subfigs = fig.subfigures(3, 1)
for r, (subfig, (heading, row)) in enumerate(zip(subfigs, ROWS)):
    axes = subfig.subplots(1, 4)
    subfig.subplots_adjust(left=0.09, right=0.98, top=0.76, bottom=0.2, wspace=0.12)
    subfig.suptitle(heading, x=0.02, y=0.99, ha="left", va="top", fontsize=9,
                    fontweight="bold")
    for c, ax in enumerate(axes):
        if c >= len(row):
            ax.set_axis_off()
            continue
        name, k = row[c]
        if name.startswith("Gaussian\n"):
            ax.plot(t, gauss, color=TEXT, lw=1.2)
        else:
            ax.plot(t, gauss, color=GRAY, lw=1.0, ls=(0, (3, 2)))
            ax.plot(t, np.asarray(k), color=TEXT, lw=1.2)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.set_title(name, fontsize=7.5)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-0.08, 1.2)
        ax.set_xticks([-1, 0, 1])
        if c:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("K × FWHM")
        if r == 2 or (r == 1 and c >= len(SAMPLED)):
            ax.set_xlabel("t / FWHM")
    if r == 2:
        # the legend sits in the row's empty slots
        axes[2].plot([], [], color=TEXT, lw=1.2, label="the kernel")
        axes[2].plot([], [], color=GRAY, lw=1.0, ls=(0, (3, 2)),
                     label="the Gaussian of the same FWHM")
        axes[2].legend(loc="center left", bbox_to_anchor=(0.0, 0.5))
save(fig, "kernels.png")

# %% [markdown]
# ## How fast the transfer functions fall
#
# The transfer functions of the same kernels, at the same FWHM. Several oscillate,
# so each curve is its upper envelope: the largest `|H|` at or above each `ν`.
# That envelope bounds what a working grid drops above its Nyquist frequency,
# which is what makes a bare kernel ring (doc/methods.md). The Gauss-Hermite
# series is complex; its modulus is shown.

# %%
nu = np.linspace(0, 200, 400_001)
nu_j = jnp.asarray(nu)
gauss_H = np.asarray(kernels.gaussian_transfer(nu_j, sigma))
# the masked fiber ⊗ G falls below 1e-30 by ν = 40, and its quadrature holds for
# 2πνr ≲ 256 with NODES nodes, so it is evaluated up to ν = 40 only
near = nu <= 40.0
masked_H = np.zeros(nu.size)
masked_H[near] = np.abs(np.asarray(masked_optics(jnp.asarray(nu[near]), r_masked)))
PANELS = [
    ("Physical kernels", [
        ("Gauss-Hermite", kernels.gauss_hermite_transfer(nu_j, sigma_gh, H3, H4), None),
        ("rotation", kernels.rotation_transfer(nu_j, vsini, EPSILON), r"$\propto\nu^{-3/2}$"),
        ("macroturbulence", kernels.macroturbulence_transfer(nu_j, zeta), r"$\propto\nu^{-2}$"),
    ]),
    ("Instrumental kernels", [
        ("top-hat", kernels.tophat_transfer(nu_j, 1.0), r"$\propto\nu^{-1}$"),
        ("projected circle", kernels.projected_circle_transfer(nu_j, radius),
         r"$\propto\nu^{-3/2}$"),
        ("fiber LSF", kernels.fiber_transfer(nu_j, 1.0), None),
        ("masked fiber ⊗ G", masked_H, None),
    ]),
]


def envelope(H):
    """The largest |H| at or above each frequency."""
    return np.maximum.accumulate(np.abs(np.asarray(H))[::-1])[::-1]


show = (nu >= 0.02) & (nu <= 60)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
color = iter(COLORS)
for ax, (title, curves) in zip(axes, PANELS):
    ax.loglog(nu[show], envelope(gauss_H)[show], color=GRAY, ls=(0, (3, 2)), lw=1.2,
              label="Gaussian")
    for name, H, law in curves:
        env = envelope(H)
        c = next(color)
        ax.loglog(nu[show], env[show], color=c, lw=1.3, label=name)
        if law:
            # the asymptotic power law, above the curve's right end
            ax.text(40, 2.2 * env[nu.searchsorted(40)], law, color=c, fontsize=8,
                    ha="center", va="bottom")
    ax.set_xlim(0.02, 60)
    ax.set_ylim(1e-6, 2)
    ax.set_xlabel("frequency ν × FWHM")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=7.5)
axes[0].set_ylabel("largest |H| at or above ν")
fig.tight_layout()
save(fig, "kernels_transfer.png")
# the envelope at a few frequencies, for the text
for title, curves in PANELS:
    for name, H, _ in curves:
        env = envelope(H)
        print(f"{name:20s}" + "  ".join(f"ν={v:g}: {env[nu.searchsorted(v)]:.1e}" for v in (2, 10, 50)))

# %% [markdown]
# ## Properties quoted in the text
#
# The macroturbulence profile's FWHM against its rms width; the Gauss-Hermite
# series' negative wings; grasp's J₁ against SciPy's, on both sides of its switch
# from Bessel's integral to Hankel's expansion at x = 25; and how flat the minimum
# of Robertson's fiber LSF is: the FWHM of the projected circle convolved with a
# Gaussian 1% wider than the one that minimizes it.

# %%
from scipy.special import j1

x = np.concatenate([np.linspace(0, 25, 50_001), np.linspace(25, 3000, 300_001)])
err = np.abs(np.asarray(kernels._j1(jnp.asarray(x))) - j1(x))
print(f"J₁: within {err[x < 25].max():.1e} of SciPy's below x = 25, {err[x >= 25].max():.1e} above")
print(f"macroturbulence: FWHM / rms = {0.6994548019 / 0.5:.3f} (a Gaussian: {SIGMA_TO_FWHM:.3f})")
tt = np.linspace(-8, 8, 160_001)
for h3, h4 in ((0.1, 0.0), (0.08, -0.05), (H3, H4)):
    k = np.asarray(kernels.gauss_hermite_profile(tt, 1.0, h3, h4))
    print(f"Gauss-Hermite, h₃ = {h3}, h₄ = {h4}: most negative value {k.min() / k.max():+.2%} of the peak")

r = 1.0
best = kernels.FIBER_SIGMA_OVER_RADIUS * r
width = {}
for factor in (1.0, 1.01):
    blur = lambda nu, s=factor * best: (kernels.projected_circle_transfer(nu, r)
                                        * kernels.gaussian_transfer(nu, s))
    width[factor] = fwhm_symmetric(lambda t: profile_from_transfer(blur, t, 40.0), 1.0)
print(f"fiber LSF: FWHM = {width[1.0]:.5f} r (constant: {kernels.FIBER_FWHM_OVER_RADIUS}); "
      f"a blur 1% wider raises it by {(width[1.01] - width[1.0]) / np.sqrt(3):.1e} of the circle's FWHM")

# the generalized Gaussian exp(−|t|^β) has a cusp at t = 0 unless β is an even
# integer, so its transform falls as a power, ν^−(1+β): the log slope of |H|
# between ν = 5 and 20 (cycles per unit of t)
from scipy.integrate import quad

for beta in (1.0, 1.5, BETA_GG, 3.0):
    H = [abs(quad(lambda tt: np.exp(-tt**beta), 0, 60, weight="cos", wvar=2 * np.pi * v,
                  limit=2000)[0]) for v in (5.0, 20.0)]
    print(f"generalized Gaussian, β = {beta}: |H| falls as ν^{np.log(H[1] / H[0]) / np.log(4):.3f} "
          f"(−(1 + β) = {-(1 + beta):.3f})")

# rotation's edge has an infinite slope for ε < 1, and is a kink at ε = 1: the log
# slope of its envelope between ν = 20 and 80 (cycles per v sin i)
for eps in (0.0, EPSILON, 1.0):
    env = [np.abs(np.asarray(kernels.rotation_transfer(jnp.linspace(v, v + 3, 6001), 1.0, eps))).max()
           for v in (20.0, 80.0)]
    print(f"rotation, ε = {eps}: the envelope falls as ν^{np.log(env[1] / env[0]) / np.log(4):.2f}")

# %% [markdown]
# ## The masked fiber
#
# A slit mask of half-width a narrower than the fiber image (radius r) clips the
# image's sides. Left: the fiber image (the projected circle), the image clipped at
# a = 2r/3, and the top-hat of width 2a that approximates it. Right: each convolved
# with the optics' Gaussian G, of σ = r/15, as the detector sees it.

# %%
r, a, s_g = 1.0, MASK, OPTICS
tm = np.linspace(-1.6, 1.6, 1601)
bare = [("fiber image (no mask)", kernels.projected_circle_profile(tm, r), GRAY, "-"),
        ("masked fiber, a = 2r/3", kernels.masked_fiber_profile(tm, r, a), COLORS[0], "-"),
        ("top-hat of width 2a", kernels.tophat_profile(tm, 2 * a), COLORS[1], "--")]
blurred = [profile_from_transfer(lambda nu: kernels.projected_circle_transfer(nu, r)
                                 * kernels.gaussian_transfer(nu, s_g), tm, 40.0),
           profile_from_transfer(lambda nu: masked_optics(nu, r), tm, 25.0),
           (erf((tm + a) / (np.sqrt(2) * s_g)) - erf((tm - a) / (np.sqrt(2) * s_g))) / (4 * a)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for (name, k, c, ls), kb in zip(bare, blurred):
    axes[0].plot(tm, np.asarray(k), color=c, ls=ls, lw=1.3, label=name)
    axes[1].plot(tm, kb, color=c, ls=ls, lw=1.3)
axes[0].set_title("the image on the slit")
axes[1].set_title("convolved with the optics' Gaussian, σ = r/15")
for ax in axes:
    ax.set_xlabel("t / r")
    ax.set_xlim(-1.6, 1.6)
axes[0].set_ylabel("K × r")
axes[0].set_ylim(-0.03, 0.95)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "masked_fiber.png")

# dispersions: the projected circle's is r/2, the top-hat's a/√3
tq = np.linspace(-r, r, 2_000_001)
for half in (0.5, MASK):
    k = np.asarray(kernels.masked_fiber_profile(tq, r, half))
    s_mask = np.sqrt(np.trapezoid(tq**2 * k, tq))
    print(f"a = {half:.3f} r: edges at {np.sqrt(1 - half**2):.3f} of the center; "
          f"σ = {s_mask:.4f} r, the top-hat of width 2a has σ = {half / np.sqrt(3):.4f} r "
          f"({half / np.sqrt(3) / s_mask - 1:+.1%})")
print(f"FWHM, ⊗ G: masked {fwhm_sampled(tm, blurred[1]):.4f} r, top-hat {fwhm_sampled(tm, blurred[2]):.4f} r")

# the clipped edges are steps of height K(a), so the bare masked fiber's transform
# falls as K(a)/(πν), as a top-hat's does: its largest |H| near ν = 10/r against that
nu_e = jnp.linspace(10.0, 12.0, 4001)
for half in (0.5, MASK, 0.9):
    k_edge = float(kernels.masked_fiber_profile(jnp.asarray(half * (1 - 1e-12)), r, half))
    H_e = np.abs(np.asarray(kernels.masked_fiber_transfer(nu_e, r, half, n_nodes=1024)))
    print(f"a = {half:.3f} r: largest |H| near ν = 10/r is {H_e.max() * np.pi * float(nu_e[H_e.argmax()]) / k_edge:.4f} "
          f"K(a)/(πν)")

# %% [markdown]
# ### Accuracy of the quadrature
#
# `masked_fiber_transfer` integrates over θ = arcsin(t/r) by Gauss-Legendre
# quadrature. Against 2048 nodes, the largest difference of the default 128 nodes
# up to u = 2πνr, for three masks; a ≥ r, the unclipped fiber image, oscillates
# most.

# %%
print("u up to:      " + "".join(f"{u:>10g}" for u in (32, 64, 100, 128)))
for half in (0.5, MASK, 1.0):
    row = []
    for u_max in (32, 64, 100, 128):
        nu_m = jnp.linspace(0, u_max / (2 * np.pi), 3001)
        ref = kernels.masked_fiber_transfer(nu_m, 1.0, half, n_nodes=2048)
        row.append(np.max(np.abs(kernels.masked_fiber_transfer(nu_m, 1.0, half) - ref)))
    print(f"a = {half:.3f} r:  " + "".join(f"{e:10.1e}" for e in row))

# near a = r, H departs from its value at a = r as (r − a)^(3/2), and its
# derivative in a as (r − a)^(1/2): continuous, zero at a = r and beyond
nu1 = jnp.asarray([0.3])
H_of = lambda half: kernels.masked_fiber_transfer(nu1, 1.0, half)[0]
dH = jax.grad(H_of)
for eps in (1e-2, 1e-4, 1e-6):
    print(f"r − a = {eps:.0e}: H(r) − H(a) = {float(H_of(1.0) - H_of(1 - eps)):.2e}, "
          f"dH/da = {float(dH(1 - eps)):.2e} (and {float(dH(1 + eps)):.1f} at a = r + {eps:.0e})")

# %% [markdown]
# ## Readings of a sampled kernel
#
# A Gaussian of σ = 100 km/s given as point samples every 10 and 37 km/s, and as
# averages over bins 37 km/s wide, off any lattice, as in
# `tests/test_kernels.py`. For each reading, the change in σ (from the variance,
# `−ln|H| / (2π²ν²)` at small ν) and the largest error in H up to ν = 1/4, the
# Nyquist frequency of a 2 km/s grid.

# %%
def gaussian_samples(dt, kind, s=100.0):
    """A Gaussian of dispersion s as point samples or bin averages every dt, off any lattice."""
    tk = np.arange(-10 * s - 0.37 * dt, 10 * s, dt)
    if kind == "point":
        return tk, np.exp(-0.5 * (tk / s)**2)
    lo, hi = (tk - dt / 2) / (np.sqrt(2) * s), (tk + dt / 2) / (np.sqrt(2) * s)
    return tk, 0.5 * (erf(hi) - erf(lo))


ORDER = ("linear", "cubic", "bandlimited", "constant", "bandlimited-average")
nu_t = jnp.linspace(0.0, 0.25, 2001)
truth = kernels.gaussian_transfer(nu_t, 100.0)
print(f"{'samples':22s}" + "".join(f"{name:>24s}" for name in ORDER))
for kind, dt in (("point", 10.0), ("point", 37.0), ("bin", 37.0), ("point", 50.0), ("point", 100.0)):
    tk, k = gaussian_samples(dt, kind)
    cells = []
    for reading in ORDER:
        H0 = abs(kernels.sampled_transfer(jnp.array([1e-5]), tk, jnp.asarray(k), reading)[0])
        s_eff = np.sqrt(-np.log(H0) / (2 * np.pi**2 * 1e-10))
        error = np.max(np.abs(kernels.sampled_transfer(nu_t, tk, jnp.asarray(k), reading) - truth))
        cells.append(f"{s_eff / 100 - 1:+.3%}, {error:.1e}")
    print(f"{kind + f', Δt = {dt:g} km/s':22s}" + "".join(f"{c:>24s}" for c in cells))
