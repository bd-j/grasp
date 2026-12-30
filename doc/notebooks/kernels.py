# %% [markdown]
# # Kernels
#
# Figures and numbers for `doc/kernels.md`: every kernel at a common FWHM against
# the Gaussian of that FWHM; how fast their transfer functions fall; the masked
# fiber and its top-hat approximation; a point source's seeing, Gaussian or Moffat,
# clipped by a slit, against the filled slit; a slitless source's projected
# exponential disk; the diffraction kernels, sinc² and the projected Airy pattern,
# and the light their wings hold beyond a reach; the Lorentzian and the Voigt
# profile; and what each reading of a sampled kernel does to it.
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
from figstyle import COLORS, GRAY, TEXT, TEXT2, save, setup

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
#
# The slit takes a point source at its center, seeing of FWHM 0.6 of the slit's
# width w, and optics of σ_G = w/10. Its transfer function is in closed form, but
# its profile ⊗ G is not, so it too comes from the transfer function.

# %%
EPSILON = 0.6                     # rotation: linear limb darkening
H3, H4 = 0.1, -0.05               # Gauss-Hermite coefficients
BETA_GG = 2.4174                  # Robertson's AAOmega fit
BETA_MOFFAT = 1.52                # NGSL's Moffat ...
CUTOFF = 41.2 / 3.54              # ... truncated at ±41.2 Å for a FWHM of 3.54 Å: 11.6 FWHM
MASK, OPTICS = 2 / 3, 1 / 15      # masked fiber: a and σ_G per unit fiber radius
NODES = 512                       # masked fiber: Gauss-Legendre nodes
SEEING, SLIT_OPTICS = 0.6, 0.1    # slit: the seeing's FWHM and σ_G per unit slit width w
SLIT_OFFSET = 0.25                # slit: the source's offset per unit w, in its own figure


def profile_from_transfer(transfer, t, nu_max=15.0):
    """A kernel's profile from its transfer function, K(t) = 2 ∫ Re[H(ν) exp(2πiνt)] dν.

    For a symmetric kernel H is real, and this is ``2 ∫ H(ν) cos(2πνt) dν``.
    """
    nu = np.linspace(0, nu_max, 30_001)
    H = np.asarray(transfer(jnp.asarray(nu)))
    return np.array([2 * np.trapezoid((H * np.exp(2j * np.pi * nu * ti)).real, nu)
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
fwhm_disk = fwhm_symmetric(
    lambda tt: np.atleast_1d(kernels.exponential_disk_profile(jnp.asarray(tt), 1.0)), 3.0)
h_disk = 1 / fwhm_disk                                  # exponential disk: FWHM = 2.514 h
delta_sinc2 = 1 / kernels.SINC2_FWHM_OVER_DELTA          # sinc²: FWHM = 0.8859 δ
delta_airy = 1 / kernels.PROJECTED_AIRY_FWHM_OVER_DELTA  # projected Airy: FWHM = 1.0017 δ
gamma_lor = 0.5                                         # Lorentzian: FWHM = 2γ


def fwhm_voigt(s, g):
    """The Voigt profile's FWHM, by root-finding its half maximum."""
    return fwhm_symmetric(lambda tt: np.atleast_1d(kernels.voigt_profile(jnp.asarray(tt), s, g)),
                          s + g)


# the Voigt with f_L = f_G (2γ = 2.3548 σ), scaled to unit FWHM
sigma_voigt = 1 / fwhm_voigt(1.0, SIGMA_TO_FWHM / 2)
gamma_voigt = sigma_voigt * SIGMA_TO_FWHM / 2


def masked_optics(nu, r):
    """The masked fiber of radius r, with a = MASK r, convolved with G of σ = OPTICS r."""
    return (kernels.masked_fiber_transfer(nu, r, MASK * r, n_nodes=NODES)
            * kernels.gaussian_transfer(nu, OPTICS * r))


# the masked fiber ⊗ G for r = 1, then scaled to unit FWHM
fwhm_masked = fwhm_symmetric(lambda t: profile_from_transfer(lambda nu: masked_optics(nu, 1.0), t), 1.0)
r_masked = 1 / fwhm_masked


def slit_optics(nu, w, offset=0.0, seeing=SEEING):
    """Seeing of FWHM ``seeing`` w through a slit of width w, from a source at ``offset``, ⊗ G of σ = SLIT_OPTICS w."""
    return (kernels.slit_transfer(nu, seeing * w / SIGMA_TO_FWHM, w / 2, offset)
            * kernels.gaussian_transfer(nu, SLIT_OPTICS * w))


# the slit ⊗ G for w = 1, then scaled to unit FWHM
fwhm_slit = fwhm_symmetric(lambda t: profile_from_transfer(lambda nu: slit_optics(nu, 1.0), t), 1.0)
w_slit = 1 / fwhm_slit
print(f"Gauss-Hermite σ = {sigma_gh:.5f}; rotation v sin i = {vsini:.5f}; "
      f"masked fiber ⊗ G: FWHM = {fwhm_masked:.5f} r, so r = {r_masked:.5f}; "
      f"slit ⊗ G: FWHM = {fwhm_slit:.5f} w, so w = {w_slit:.5f}")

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
    ("Seeing in a slit ⊗ G\nFWHM 0.6 w, " r"$\sigma_G$" " = w/10",
     profile_from_transfer(lambda nu: slit_optics(nu, w_slit), t)),
]
OTHERS = [
    ("Exponential disk\n(a slitless source)", kernels.exponential_disk_profile(t, h_disk)),
    (f"Generalized Gaussian\nβ = {BETA_GG}", kernels.generalized_gaussian_profile(t, 1.0, BETA_GG)),
    (f"Moffat, truncated\nβ = {BETA_MOFFAT}", kernels.moffat_profile(t, 1.0, BETA_MOFFAT, CUTOFF)),
]
WINGS = [
    ("sinc²\n(rectangular pupil)", kernels.sinc2_profile(t, delta_sinc2)),
    ("Projected Airy pattern\n(circular pupil)", kernels.projected_airy_profile(t, delta_airy)),
    ("Lorentzian", kernels.lorentzian_profile(t, gamma_lor)),
    ("Voigt\n" r"$f_L = f_G$", kernels.voigt_profile(t, sigma_voigt, gamma_voigt)),
]
ROWS = [("Physical kernels, named by the Smoother", PHYSICAL),
        ("Instrumental kernels with closed-form transfer functions", INSTRUMENTAL),
        ("A slitless source, and instrumental kernels used as samples", OTHERS),
        ("Kernels with t⁻² wings: diffraction, Lorentzian and Voigt", WINGS)]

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
# Each kernel (dark) against the Gaussian of the same FWHM (dashed), in four
# groups: the physical kernels the `Smoother` names; the instrumental ones with
# closed-form transfer functions; a slitless source's projected exponential disk,
# with two measured LSF shapes that have no closed-form transfer function and are
# used as samples; and the kernels whose wings fall as t⁻²: the diffraction
# kernels, whose transfer functions are zero above a frequency, the Lorentzian and
# the Voigt profile.

# %%
gauss = np.asarray(kernels.gaussian_profile(t, sigma))
fig = plt.figure(figsize=(7.6, 9.8))
subfigs = fig.subfigures(len(ROWS), 1)
for r, (subfig, (heading, row)) in enumerate(zip(subfigs, ROWS)):
    axes = subfig.subplots(1, 5)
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
        # the x label on the lowest panel of each column
        if r == len(ROWS) - 1 or c >= len(ROWS[r + 1][1]):
            ax.set_xlabel("t / FWHM")
    if r == 2:
        # the legend sits in the row's empty slots
        slot = axes[len(OTHERS)]
        slot.plot([], [], color=TEXT, lw=1.2, label="the kernel")
        slot.plot([], [], color=GRAY, lw=1.0, ls=(0, (3, 2)),
                  label="the Gaussian of the same FWHM")
        slot.legend(loc="center left", bbox_to_anchor=(0.0, 0.5))
save(fig, "kernels.png")

# %% [markdown]
# ## How fast the transfer functions fall
#
# The transfer functions of the same kernels, at the same FWHM. Several oscillate,
# so each curve is its upper envelope: the largest `|H|` at or above each `ν`.
# That envelope bounds what a working grid drops above its Nyquist frequency,
# which is what makes a bare kernel ring (doc/methods.md). The Gauss-Hermite
# series is complex; its modulus is shown. The kernels of `kernels.png`'s fourth
# row, whose profiles fall as `t⁻²`, take two more panels: the diffraction kernels,
# whose transfer functions are zero above `ν = 1/δ`, so that their envelopes fall
# off the log axis there, and the Lorentzian and the Voigt profile, whose transfer
# functions fall exponentially. The eight colors are taken by the first two
# panels, so these are drawn in the kernels' dark ink, as in `kernels.png`, each
# in a line style of its own.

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
        ("seeing in a slit ⊗ G", slit_optics(nu_j, w_slit), None),
    ]),
]
# the kernels with t⁻² wings, by panel: (name, H, line style), in the dark ink
DARK_PANELS = [
    ("Diffraction kernels", [
        ("sinc²", kernels.sinc2_transfer(nu_j, delta_sinc2), "-"),
        ("projected Airy", kernels.projected_airy_transfer(nu_j, delta_airy),
         (0, (5, 1.5, 1, 1.5))),
    ]),
    ("Lorentzian and Voigt", [
        ("Lorentzian", kernels.lorentzian_transfer(nu_j, gamma_lor), (0, (1, 1.5))),
        ("Voigt, " r"$f_L = f_G$", kernels.gaussian_transfer(nu_j, sigma_voigt)
         * kernels.lorentzian_transfer(nu_j, gamma_voigt), (0, (6, 2))),
    ]),
]


def envelope(H):
    """The largest |H| at or above each frequency."""
    return np.maximum.accumulate(np.abs(np.asarray(H))[::-1])[::-1]


show = (nu >= 0.02) & (nu <= 60)
fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey=True)
axes = axes.ravel()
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
    ax.legend(loc="lower left", fontsize=7.5)
# the kernels with t⁻² wings, in the dark ink; the diffraction kernels' envelopes
# are zero above 1/δ, drawn as a drop off the bottom of the axis
for ax, (title, curves) in zip(axes[2:], DARK_PANELS):
    ax.loglog(nu[show], envelope(gauss_H)[show], color=GRAY, ls=(0, (3, 2)), lw=1.2,
              label="Gaussian")
    for name, H, ls in curves:
        env = envelope(H)
        ax.loglog(nu[show], np.where(env > 0, env, 1e-30)[show], color=TEXT, ls=ls, lw=1.3,
                  label=name)
    # their curves fill the left half; beyond ν ≈ 2.5 the panels are empty
    ax.legend(loc="upper right", fontsize=7.5)
axes[2].text(50, 3e-5, "zero above\nν = 1/δ", color=TEXT2, fontsize=7.5, ha="right",
             va="center")
for ax, title in zip(axes, [p[0] for p in PANELS + DARK_PANELS]):
    ax.set_xlim(0.02, 60)
    ax.set_ylim(1e-6, 2)
    ax.set_title(title)
for ax in axes[2:]:
    ax.set_xlabel("frequency ν × FWHM")
for ax in axes[::2]:
    ax.set_ylabel("largest |H| at or above ν")
fig.tight_layout()
save(fig, "kernels_transfer.png")
# the envelope at a few frequencies, for the text
for title, curves in PANELS:
    for name, H, _ in curves:
        env = envelope(H)
        print(f"{name:22s}" + "  ".join(f"ν={v:g}: {env[nu.searchsorted(v)]:.1e}" for v in (2, 10, 50)))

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
# ## Seeing clipped by a slit
#
# A point source's seeing, summed along a slit of width w and cut off at the slit's
# edges. Left: the seeing, of FWHM 0.6 w; the light the slit passes from a source
# at its center, and from one w/4 off center; and the filled slit, the top-hat of
# width w that arc lamps and sky lines see. Right: each convolved with the optics'
# Gaussian G, of σ = w/10. Offsets t are from the slit's center, in units of w, and
# each profile has unit area. The off-center source's kernel is asymmetric, and its
# mean, marked, is the wavelength error of its lines.

# %%
w = 1.0
s_off = SLIT_OFFSET * w
sig_see = SEEING * w / SIGMA_TO_FWHM
ts = np.linspace(-1.0, 1.0, 1001)
optics = lambda nu: kernels.gaussian_transfer(nu, SLIT_OPTICS * w)
SLIT_CURVES = [
    ("seeing, FWHM 0.6 w", kernels.gaussian_profile(ts, sig_see),
     lambda nu: kernels.gaussian_transfer(nu, sig_see) * optics(nu), GRAY, "-"),
    ("source at the center", kernels.slit_profile(ts, sig_see, w / 2),
     lambda nu: slit_optics(nu, w), COLORS[0], "-"),
    ("source w/4 off center", kernels.slit_profile(ts, sig_see, w / 2, s_off),
     lambda nu: slit_optics(nu, w, s_off), COLORS[1], "-"),
    ("filled slit (arcs, sky)", kernels.tophat_profile(ts, w),
     lambda nu: kernels.tophat_transfer(nu, w) * optics(nu), COLORS[2], "--"),
]
mean_off = float(kernels.slit_mean(sig_see, w / 2, s_off))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for name, k, transfer, c, ls in SLIT_CURVES:
    axes[0].plot(ts, np.asarray(k), color=c, ls=ls, lw=1.3, label=name)
    axes[1].plot(ts, profile_from_transfer(transfer, ts), color=c, ls=ls, lw=1.3)
# the off-center source's mean, a short mark above the axis with a direct label
axes[1].plot([mean_off, mean_off], [0.0, 0.12], color=COLORS[1], lw=1.3)
axes[1].text(mean_off - 0.03, 0.06, f"mean {mean_off:.3f} w", color=TEXT, fontsize=7.5,
             ha="right", va="center")
axes[0].set_title("the light that enters the slit")
axes[1].set_title("convolved with the optics' Gaussian, σ = w/10")
for ax in axes:
    ax.set_xlabel("t / w")
    ax.set_xlim(-1.0, 1.0)
    for edge in (-0.5, 0.5):
        ax.axvline(edge, color=GRAY, lw=0.6, ls=":")
axes[0].set_ylabel("K × w")
axes[0].set_ylim(-0.03, 2.0)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "slit.png")

# how much narrower a point source's LSF is than the filled slit's, how much of the
# seeing the slit passes (source at the center), and where an off-center source's
# lines fall (its mean, per unit offset), against the seeing's FWHM per unit w
filled_optics = lambda nu: kernels.tophat_transfer(nu, w) * optics(nu)
fwhm_filled = fwhm_symmetric(lambda t: profile_from_transfer(filled_optics, t), 1.0)
print(f"filled slit ⊗ G: FWHM = {fwhm_filled:.4f} w")
print("seeing FWHM / w   LSF FWHM / filled slit's   light passed   mean / s (s = w/4)")
for see in (0.4, 0.6, 0.8, 1.0, 1.5, 3.0):
    point = lambda nu, see=see: slit_optics(nu, w, seeing=see)
    ratio = fwhm_symmetric(lambda t: profile_from_transfer(point, t), 1.0) / fwhm_filled
    sig = see * w / SIGMA_TO_FWHM
    passed = erf(w / 2 / (np.sqrt(2) * sig))
    print(f"{see:15.1f}   {ratio:22.3f}   {passed:12.3f}   "
          f"{float(kernels.slit_mean(sig, w / 2, s_off)) / s_off:18.3f}")

# %% [markdown]
# ### Moffat seeing
#
# Seeing has broader wings than a Gaussian: a Moffat `(1 + r²/α²)^−β`, with
# β ≈ 4.765 for the PSF of atmospheric turbulence (Trujillo et al. 2001) and smaller
# β for broader wings. Summed along the slit it is a Moffat of index β − ½. Left: the
# seeing summed along the slit, unclipped, for Gaussian and Moffat seeing of the same
# FWHM, 0.6 w, from a source at the slit's center; the dotted lines are the slit's
# edges. Right: the light each puts through the slit, convolved with the optics'
# Gaussian of σ = w/10, against the filled slit. Each profile has unit area.

# %%
from scipy.special import gammaln

BETAS = (4.765, 2.5)


def moffat_alpha(fwhm, beta):
    """The Moffat's scale α for a FWHM."""
    return fwhm / (2 * np.sqrt(2**(1 / beta) - 1))


def moffat_summed(t, fwhm, beta):
    """Moffat seeing summed along the slit, of unit area: a Moffat of index β − ½."""
    alpha = moffat_alpha(fwhm, beta)
    norm = alpha * np.sqrt(np.pi) * np.exp(gammaln(beta - 1) - gammaln(beta - 0.5))
    return (1 + (t / alpha)**2)**(0.5 - beta) / norm


def moffat_slit_optics(nu, w, beta, seeing=SEEING, offset=0.0):
    """Moffat seeing of FWHM ``seeing`` w through a slit of width w, ⊗ G of σ = SLIT_OPTICS w."""
    return (kernels.slit_moffat_transfer(nu, seeing * w, beta, w / 2, offset)
            * kernels.gaussian_transfer(nu, SLIT_OPTICS * w))


MOFFAT_CURVES = [("Gaussian seeing", kernels.gaussian_profile(ts, sig_see),
                  lambda nu: slit_optics(nu, w), COLORS[0])]
MOFFAT_CURVES += [(f"Moffat seeing, β = {beta}", moffat_summed(ts, SEEING * w, beta),
                   lambda nu, beta=beta: moffat_slit_optics(nu, w, beta), COLORS[i + 3])
                  for i, beta in enumerate(BETAS)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for name, summed, transfer, c in MOFFAT_CURVES:
    axes[0].plot(ts, np.asarray(summed), color=c, lw=1.3, label=name)
    axes[1].plot(ts, profile_from_transfer(transfer, ts), color=c, lw=1.3)
axes[1].plot(ts, profile_from_transfer(filled_optics, ts), color=COLORS[2], ls="--", lw=1.3,
             label="filled slit (arcs, sky)")
axes[0].set_title("the seeing summed along the slit")
axes[1].set_title("through the slit, ⊗ the optics' Gaussian, σ = w/10")
for ax in axes:
    ax.set_xlabel("t / w")
    ax.set_xlim(-1.0, 1.0)
    for edge in (-0.5, 0.5):
        ax.axvline(edge, color=GRAY, lw=0.6, ls=":")
axes[0].set_ylabel("K × w")
axes[0].set_ylim(-0.03, 2.0)
handles, labels = [], []
for ax in axes:
    h, lab = ax.get_legend_handles_labels()
    handles += h
    labels += lab
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "slit_moffat.png")

# the same table for Moffat seeing: the light passed is the slit's area of the summed
# Moffat over its whole area, α √π Γ(β − 1)/Γ(β − ½)
for beta in BETAS:
    print(f"Moffat seeing, β = {beta}")
    print("seeing FWHM / w   LSF FWHM / filled slit's   light passed   mean / s (s = w/4)")
    for see in (0.4, 0.6, 0.8, 1.0, 1.5, 3.0):
        point = lambda nu, see=see: moffat_slit_optics(nu, w, beta, seeing=see)
        ratio = fwhm_symmetric(lambda t: profile_from_transfer(point, t), 1.0) / fwhm_filled
        alpha = moffat_alpha(see * w, beta)
        whole = alpha * np.sqrt(np.pi) * np.exp(gammaln(beta - 1) - gammaln(beta - 0.5))
        passed = float(kernels._slit_moffat_points(see * w, beta, w / 2, 0.0, 128)[2]) / whole
        mean = float(kernels.slit_moffat_mean(see * w, beta, w / 2, s_off)) / s_off
        print(f"{see:15.1f}   {ratio:22.3f}   {passed:12.3f}   {mean:18.3f}")

# %% [markdown]
# ### The Moffat slit's quadrature
#
# Gauss-Legendre quadrature on 128 nodes, in t across the slit and in ξ, with
# t − s = α sinh ξ (`slit_moffat_transfer`), against 512 nodes in ξ, up to 20
# oscillations across the slit, for Moffat seeing (β = 2.5) from a source w/4 off
# center. In t, the Moffat's poles at s ± iα lie close to the slit when the seeing
# is narrow; in ξ they lie at ±iπ/2.

# %%
def moffat_in_t(nu, fwhm, beta, half_width, offset, n_nodes=128):
    """The clipped Moffat's transform by Gauss-Legendre in t across the slit, for comparison."""
    g, wq = np.polynomial.legendre.leggauss(n_nodes)
    tq = half_width * g
    k = (1 + ((tq - offset) / moffat_alpha(fwhm, beta))**2)**(0.5 - beta)
    return (wq * k * np.exp(-2j * np.pi * np.asarray(nu)[:, None] * tq)).sum(1) / np.sum(wq * k)


nu_q = np.linspace(0.0, 20 / w, 201)                 # up to 20 oscillations across the slit
for see in (0.02, 0.1, 0.6):
    ref = np.asarray(kernels.slit_moffat_transfer(jnp.asarray(nu_q), see * w, 2.5, w / 2, s_off,
                                                  n_nodes=512))
    in_xi = np.asarray(kernels.slit_moffat_transfer(jnp.asarray(nu_q), see * w, 2.5, w / 2, s_off))
    in_t = moffat_in_t(nu_q, see * w, 2.5, w / 2, s_off)
    print(f"seeing FWHM {see:4g} w: 128 nodes in t miss by {np.max(np.abs(in_t - ref)):.1e}, "
          f"in ξ by {np.max(np.abs(in_xi - ref)):.1e}")

# %% [markdown]
# ### Accuracy of the closed form
#
# `slit_transfer` writes erf of a complex argument with the Faddeeva function,
# whose growing factors cancel analytically. Where erf itself does not overflow
# (2π²σ²ν² < 600), SciPy's complex erf gives a reference. The closed form loses
# digits as the seeing broadens past the slit: the slit then passes a small share
# A ≈ 0.8 a/σ of the light, and the Faddeeva function's own error is divided by it.

# %%
def slit_erf(nu, sig, a, s):
    """`slit_transfer` as written with erf of a complex argument (SciPy), for small 2π²σ²ν²."""
    r2 = np.sqrt(2) * sig
    z = lambda e: (e + 2j * np.pi * sig**2 * nu) / r2
    num = np.exp(-2 * (np.pi * sig * nu)**2) * (erf(z(a - s)) - erf(z(-a - s)))
    return np.exp(-2j * np.pi * nu * s) * num / (erf((a - s) / r2) - erf((-a - s) / r2))


nu_c = np.linspace(0.0, 2.0, 401)
for ratio in (0.3, 1, 3, 10, 30, 100, 1000):
    ok = 2 * (np.pi * ratio * nu_c)**2 < 600
    err = max(np.max(np.abs(np.asarray(kernels.slit_transfer(jnp.asarray(nu_c[ok]), ratio, 1.0, s))
                            - slit_erf(nu_c[ok], ratio, 1.0, s))) for s in (0.0, 0.5))
    print(f"σ = {ratio:6g} a: within {err:.1e} of the erf form (ν a up to {nu_c[ok].max():.2f})")

# %% [markdown]
# ## The projected exponential disk
#
# An exponential disk of scale length h, summed along lines perpendicular to the
# dispersion: its FWHM; the disk's half-light radius on the sky, which imaging
# measures, in units of h; the light the kernel's wings hold beyond a reach R; and
# how fast its transfer function falls.

# %%
from scipy.special import k1

# the 2D disk's half-light radius: the light within r is 1 − (1 + r/h) exp(−r/h)
r_half = brentq(lambda r: 1 - (1 + r) * np.exp(-r) - 0.5, 0.1, 5.0)
print(f"FWHM = {fwhm_disk:.4f} h; the disk's half-light radius is {r_half:.4f} h")
for R in (5, 10, 20, 30, 36):
    tail = 2 * quad(lambda xx: xx * k1(xx) / np.pi, R, np.inf, epsabs=0, epsrel=1e-12)[0]
    print(f"light beyond {R:2d} h: {tail:.1e}")
# H falls as ν⁻³: its log slope between νh = 10 and 100
H_d = np.asarray(kernels.exponential_disk_transfer(jnp.array([10.0, 100.0]), 1.0))
print(f"H falls as ν^{np.log(H_d[1] / H_d[0]) / np.log(10):.3f}")

# %% [markdown]
# ## The diffraction kernels
#
# sinc² (diffraction by a rectangular pupil) and the projected Airy pattern (a
# circular pupil's Airy pattern summed perpendicular to the dispersion), at a common
# FWHM: their profiles against the Gaussian of that FWHM; their transfer functions,
# zero above `1/δ`, on linear axes, since a band-limited transform falls off a log
# axis; and the light the wings hold beyond a reach R on both sides,
# `2 ∫_R^∞ K dt`, against R. The wings fall as `t⁻²`, so that light falls only as
# `1/R`: `δ/(π² R)` for sinc² and `4δ/(π³ R)` for the projected Airy pattern,
# from the wings' mean, `δ/(2π² t²)` and `2δ/(π³ t²)`. The light beyond R comes from
# quadrature of the profile out to 4000 δ and those means beyond.

# %%
from scipy.integrate import cumulative_simpson
from scipy.special import ndtr, struve

print(f"FWHM: sinc² {kernels.SINC2_FWHM_OVER_DELTA} δ, projected Airy "
      f"{kernels.PROJECTED_AIRY_FWHM_OVER_DELTA} δ")
# the 2D Airy pattern has zeros, its projection none: H₁(z) > 0 for z > 0, where
# it starts as 2z²/(3π), and K's ripples stay above zero
zz = np.linspace(1.0, 2000, 2_000_001)
print(f"projected Airy: H₁(z) ≥ {struve(1, zz).min():.3f} for 1 ≤ z ≤ 2000 (its mean is 2/π = "
      f"{2 / np.pi:.3f}); K(0) δ = {float(kernels.projected_airy_profile(jnp.asarray(0.0), 1.0)):.6f}"
      f" = 8/(3π) = {8 / (3 * np.pi):.6f}")


def light_beyond(profile, mean_wing, reaches, n_per=64, far=4000):
    """2 ∫_R^∞ K for a unit δ: Simpson's rule out to ``far``, and the wings' mean ``mean_wing / t²`` beyond."""
    tq = np.linspace(0.0, far, far * n_per + 1)
    c = cumulative_simpson(np.asarray(profile(jnp.asarray(tq), 1.0)), x=tq, initial=0.0)
    beyond = c[-1] - c + mean_wing / far
    return 2 * np.interp(reaches, tq, beyond)


fw = {"sinc²": kernels.SINC2_FWHM_OVER_DELTA, "projected Airy": kernels.PROJECTED_AIRY_FWHM_OVER_DELTA}
wing = {"sinc²": 1 / (2 * np.pi**2), "projected Airy": 2 / np.pi**3}
prof = {"sinc²": kernels.sinc2_profile, "projected Airy": kernels.projected_airy_profile}
R_fwhm = np.array([1, 3, 10, 30, 100, 300, 1000, 3000])
beyond = {name: light_beyond(prof[name], wing[name], R_fwhm * fw[name]) for name in prof}
print("R / FWHM       " + "".join(f"{r:>10g}" for r in R_fwhm))
for name in prof:
    print(f"{name:15s}" + "".join(f"{b:10.2e}" for b in beyond[name])
          + f"   × R/FWHM at 1000: {beyond[name][-2] * 1000:.4f}")
print("Gaussian       " + "".join(f"{2 * ndtr(-r * SIGMA_TO_FWHM):10.2e}" for r in R_fwhm))

# %%
td = np.linspace(-3, 3, 3001)
nu_d = np.linspace(0, 1.4, 1401)
R_plot = np.logspace(0, 3.5, 200)
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
diffraction = [("sinc²", delta_sinc2, kernels.sinc2_profile, kernels.sinc2_transfer, COLORS[0]),
               ("projected Airy", delta_airy, kernels.projected_airy_profile,
                kernels.projected_airy_transfer, COLORS[1])]
axes[0].plot(td, np.asarray(kernels.gaussian_profile(td, sigma)), color=GRAY, lw=1.0,
             ls=(0, (3, 2)), label="Gaussian")
axes[1].plot(nu_d, np.asarray(kernels.gaussian_transfer(nu_d, sigma)), color=GRAY, lw=1.0,
             ls=(0, (3, 2)))
axes[2].loglog(R_plot, 2 * ndtr(-R_plot * SIGMA_TO_FWHM), color=GRAY, lw=1.0, ls=(0, (3, 2)))
for name, d, profile, transfer, c in diffraction:
    axes[0].plot(td, np.asarray(profile(jnp.asarray(td), d)), color=c, lw=1.3, label=name)
    axes[1].plot(nu_d, np.asarray(transfer(jnp.asarray(nu_d), d)), color=c, lw=1.3)
    axes[2].loglog(R_plot, light_beyond(profile, wing[name], R_plot * fw[name]), color=c, lw=1.3)
axes[0].set_xlabel("t / FWHM")
axes[0].set_ylabel("K × FWHM")
axes[0].set_title("profiles")
axes[0].set_ylim(-0.03, 1.05)
axes[1].set_xlabel("frequency ν × FWHM")
axes[1].set_ylabel("H")
axes[1].set_title("transfer functions")
axes[2].set_xlabel("reach R / FWHM")
axes[2].set_ylabel("light beyond ±R")
axes[2].set_title("light beyond the reach")
axes[2].set_ylim(1e-5, 1)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "diffraction.png")


# %% [markdown]
# ## The Lorentzian and the Voigt profile
#
# The Lorentzian, `(γ/π)/(t² + γ²)`, and the Voigt profile, the Lorentzian convolved
# with a Gaussian, at a common FWHM, against the Gaussian of that FWHM: their
# profiles on a log axis, where the Lorentzian's `t⁻²` wings show; and their
# transfer functions, `exp(−2πγ|ν|)` and that times the Gaussian's, which fall
# exponentially but are never zero. Then: the light the Lorentzian holds beyond a
# reach R, `1 − (2/π) arctan(R/γ)`; Olivero & Longbothum's (1977) approximation to
# the Voigt's FWHM against the exact FWHM; and how much a bare Lorentzian rings on
# a one-sample dip read as straight lines, on grasp's working grid (4 times finer
# than the samples), against the dip smoothed exactly by the Lorentzian periodized
# at the FFT's period, `(1/P) sinh(2πγ/P) / (cosh(2πγ/P) − cos(2πt/P))`, which
# isolates the cut-off at the working grid's Nyquist frequency from the
# wraparound.

# %%
from grasp.fft import FFTPlan
from grasp.sampling import Samples

print("R / FWHM       " + "".join(f"{r:>10g}" for r in R_fwhm))
print("Lorentzian     " + "".join(f"{1 - 2 / np.pi * np.arctan(2 * r):10.2e}" for r in R_fwhm)
      + f"   × R/FWHM at 1000: {1000 * (1 - 2 / np.pi * np.arctan(2000)):.4f}")

# the Voigt's FWHM against Olivero & Longbothum's, over f_L / f_G from 1e-3 to 1e3
worst, worst_mid = 0.0, 0.0
for ratio in np.geomspace(1e-3, 1e3, 121):
    s_g = 1 / SIGMA_TO_FWHM
    f_l = ratio
    approx = 0.5346 * f_l + np.sqrt(0.2166 * f_l**2 + 1)
    err = abs(approx / fwhm_voigt(s_g, f_l / 2) - 1)
    worst = max(worst, err)
    if 0.2 <= ratio <= 3:
        worst_mid = max(worst_mid, err)
print(f"Voigt FWHM: Olivero & Longbothum within {worst:.1e} of the exact FWHM for f_L/f_G "
      f"from 1e-3 to 1e3 ({worst_mid:.1e} from 0.2 to 3)")

# a bare Lorentzian on a one-sample dip, read as straight lines
X_dip = 5000.0 + np.arange(3000.0)
dip = np.where(np.arange(X_dip.size) == 1500, 0.2, 1.0)
g_nodes, g_weights = np.polynomial.legendre.leggauss(200)
for gamma in (0.1, 0.25, 0.5, 1.0, 2.5):
    x_out = X_dip[1500] + 0.37 + np.linspace(-30 * gamma - 10, 30 * gamma + 10, 801)
    plan = FFTPlan(Samples(X_dip, reading="linear"), x_out, "wavelength", reach=200 * gamma + 2,
                   interpolation="bandlimited")
    out = np.asarray(plan(jnp.asarray(dip), kernels.lorentzian_transfer(jnp.asarray(plan.nu), gamma)))
    P = plan.n * plan.dx
    a = 2 * np.pi * gamma / P
    truth = np.ones(x_out.size)
    for lo in (-1.0, 0.0):
        sq = lo + 0.5 + 0.5 * g_nodes
        tq = x_out[None, :] - X_dip[1500] - sq[:, None]
        periodic = np.sinh(a) / (P * (np.cosh(a) - np.cos(2 * np.pi * tq / P)))
        truth -= (0.5 * g_weights * 0.8 * (1 - np.abs(sq))) @ periodic
    print(f"bare Lorentzian, γ = {gamma} sample: largest error on the dip "
          f"{np.max(np.abs(out - truth)):.1e}; H at 2 cycles per sample {np.exp(-4 * np.pi * gamma):.1e}")

# %%
tl = np.linspace(-6, 6, 6001)
nu_l = np.linspace(0, 1.6, 1601)
lorentz_family = [("Lorentzian", kernels.lorentzian_profile(tl, gamma_lor),
                   kernels.lorentzian_transfer(nu_l, gamma_lor), COLORS[0]),
                  ("Voigt, f_L = f_G", kernels.voigt_profile(tl, sigma_voigt, gamma_voigt),
                   kernels.gaussian_transfer(nu_l, sigma_voigt)
                   * kernels.lorentzian_transfer(nu_l, gamma_voigt), COLORS[1])]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
axes[0].semilogy(tl, np.asarray(kernels.gaussian_profile(tl, sigma)), color=GRAY, lw=1.0,
                 ls=(0, (3, 2)), label="Gaussian")
axes[1].semilogy(nu_l, np.asarray(kernels.gaussian_transfer(nu_l, sigma)), color=GRAY, lw=1.0,
                 ls=(0, (3, 2)))
for name, k, H, c in lorentz_family:
    axes[0].semilogy(tl, np.asarray(k), color=c, lw=1.3, label=name)
    axes[1].semilogy(nu_l, np.asarray(H), color=c, lw=1.3)
axes[0].set_xlabel("t / FWHM")
axes[0].set_ylabel("K × FWHM")
axes[0].set_title("profiles")
axes[0].set_ylim(1e-4, 2)
axes[1].set_xlabel("frequency ν × FWHM")
axes[1].set_ylabel("H")
axes[1].set_title("transfer functions")
axes[1].set_ylim(1e-6, 1.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
save(fig, "lorentzian.png")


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
