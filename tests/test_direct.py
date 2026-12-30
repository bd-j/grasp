"""Tests for grasp.direct: banded direct smoothing by LSFs whose width varies with λ.

The LSF follows one of two conventions (doc/lsf_and_prf.md):

- **output-centered** (the default): the output at λ is smoothed by a
  Gaussian of dispersion σ(λ) centered on λ. For Gaussian lines in λ that
  has a closed form at every λ, whatever dσ/dλ is: the line's width adds in
  quadrature to σ(λ).
- **input-centered**: light at λ' is spread by a Gaussian of σ(λ') centered
  on λ'. It has no closed form here, so the truth is brute-force quadrature.

Pixel averages of either are taken by Gauss-Legendre quadrature
(`reference.pixel_average`); point samples (`Samples` outputs) are the
smoothed forest at the pixels' centers.

An LSF of any shape is a kernel K convolved with a Gaussian G
(doc/lsf_and_prf.md). With K a top-hat, the forest has a closed form
too: each line becomes a difference of normal CDFs.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.optimize import brentq
from scipy.special import ndtr

from grasp import direct, kernels, reference
from grasp.direct import KNOT_MARGIN, NSIGMA, BandedPlan, Profile, banded_weights
from grasp.grids import lattice, midpoints, to_coord
from grasp.instrument import LSF, PRF
from grasp.readings import TAPER
from grasp.reference import pixel_average
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from grasp.sampling import Pixels, Samples
from analytic import line_forest
from testdata import load_input, load_truth

# a log-λ lattice of 2 km/s near 5000 Å (0.033 Å), with lines Gaussian in λ of
# σ = 0.1 Å (3 grid steps, so band-limited to rounding), amplitudes ±0.1-0.6
H_KMS = 2.0
WAVE = np.exp(np.log(4900.0) + H_KMS / CKMS * np.arange(9000))
RNG = np.random.default_rng(11)
CENTERS = np.sort(RNG.uniform(4930.0, 5080.0, 60))
AMPLITUDES = RNG.choice([-1, 1], 60) * RNG.uniform(0.1, 0.6, 60)
SIGMA_LINE = 0.1
FLUX = line_forest(WAVE, CENTERS, AMPLITUDES, SIGMA_LINE, SIGMA_LINE)


def steep_lsf(lam):
    """An LSF rising from 0.2 to 1.4 Å across 4960-5040 Å: dσ/dλ = 0.015, as steep as NIRSpec PRISM's."""
    return 0.2 + 0.015 * (lam - 4960.0)


def forest_smoothed(lam, z, sigma):
    """The forest, redshifted by z and smoothed by the output-centered σ(λ), at observed ``lam``."""
    sigma_t = np.hypot((1 + z) * SIGMA_LINE, sigma(lam))
    return line_forest(lam, (1 + z) * CENTERS, AMPLITUDES, (1 + z) * SIGMA_LINE, sigma_t)


def forest_pixels(edges, z, sigma):
    """Pixel averages of the forest, redshifted by z and smoothed by the output-centered σ(λ)."""
    return pixel_average(lambda lam: forest_smoothed(lam, z, sigma), edges, n_sub=8)


def forest_tophat(lam, z, sigma, width):
    """The forest, redshifted by z and smoothed by the output-centered top-hat ⊗ Gaussian, at ``lam``.

    The top-hat's full width ``width(λ)`` and the Gaussian's σ(λ) are those
    at the output. Each Gaussian line of area ``A`` becomes
    ``A [Φ((λ − c + w/2)/σ_t) − Φ((λ − c − w/2)/σ_t)] / w``, with σ_t its
    width and σ added in quadrature.
    """
    w = width(lam)
    sigma_t = np.hypot((1 + z) * SIGMA_LINE, sigma(lam))
    out = np.ones_like(lam)
    for c, a in zip((1 + z) * CENTERS, AMPLITUDES):
        area = a * (1 + z) * SIGMA_LINE * np.sqrt(2 * np.pi)
        out += area * (ndtr((lam - c + w / 2) / sigma_t) - ndtr((lam - c - w / 2) / sigma_t)) / w
    return out


def forest_input_centered(lo, hi, z, sigma, step=0.004, width=None):
    """The forest smoothed by the input-centered LSF, by brute force, as a function of observed λ in [lo, hi].

    ``∫ L_λ'(λ − λ') f(λ') dλ'`` on a grid of step 0.004 Å in λ', which is
    exact for these smooth integrands, where ``L_λ'`` is the Gaussian of
    σ(λ'), or, given ``width``, the top-hat of full width ``width(λ')``
    convolved with it (a difference of normal CDFs). It shares nothing with
    `banded_weights` but the convention.
    """
    lam_in = np.arange(lo - 15.0, hi + 15.0, step)
    f = line_forest(lam_in, (1 + z) * CENTERS, AMPLITUDES, (1 + z) * SIGMA_LINE,
                    (1 + z) * SIGMA_LINE)
    s = sigma(lam_in)
    w = None if width is None else width(lam_in)

    def smoothed(lam):
        out = np.empty(lam.size)
        for i in range(0, lam.size, 400):
            t = lam[i:i + 400, None] - lam_in
            if w is None:
                kernel = np.exp(-0.5 * (t / s)**2) / (np.sqrt(2 * np.pi) * s)
            else:
                kernel = (ndtr((t + w / 2) / s) - ndtr((t - w / 2) / s)) / w
            out[i:i + 400] = (kernel * f).sum(1) * step
        return out
    return smoothed


def forest_pixels_input_centered(edges, z, sigma, width=None):
    """Pixel averages of `forest_input_centered`, by Gauss-Legendre over each pixel."""
    return pixel_average(forest_input_centered(edges[0], edges[-1], z, sigma, width=width),
                         edges, n_sub=4)


def steep_edges(z):
    """Pixels of random width (0.3-0.9 Å) over 4970-5030 Å, redshifted by z."""
    rng = np.random.default_rng(5)
    lo, hi = (1 + z) * 4970.0, (1 + z) * 5030.0
    return np.cumsum(np.r_[lo, rng.uniform(0.3, 0.9, int((hi - lo) / 0.6))])


@pytest.mark.parametrize("sigma_steps, bound", [(1.5, 5e-6), (2.0, 1e-11)])
def test_weights_tone_at_nyquist(sigma_steps, bound):
    """The trapezoid sum is exact for band-limited functions once σ spans 1.5 grid steps.

    A unit tone at 0.3, 0.45 and 0.5 cycles per step is band-limited, and
    its pixel average after Gaussian smoothing is
    exp(-2π²σ²ν²) (sin 2πνb − sin 2πνa) / (2πν (b − a)). Measured on
    pixels one σ wide: 4.5e-6 at 1.5 steps, the worst at Nyquist.
    """
    x = np.arange(4000.0)
    edges = 1500.3 + sigma_steps * np.arange(101)
    node, pixel, weight = banded_weights(0.0, 1.0, "wavelength", edges[:-1], edges[1:],
                                         Profile(lambda lam: np.full(lam.shape, sigma_steps)))
    a, b = edges[:-1], edges[1:]
    for nu in (0.3, 0.45, 0.5):
        out = np.bincount(pixel, weight * np.cos(2 * np.pi * nu * x)[node])
        exact = (np.exp(-2 * (np.pi * sigma_steps * nu)**2)
                 * (np.sin(2 * np.pi * nu * b) - np.sin(2 * np.pi * nu * a))
                 / (2 * np.pi * nu * (b - a)))
        assert np.max(np.abs(out - exact)) < bound, f"nu = {nu}"


@pytest.mark.parametrize("z", [0.0, 0.3])
def test_steep_lsf_matches_closed_form(z):
    """Banded is exact for output-centered LSFs, however steep: here dσ/dλ = 0.015.

    Pixels of random width (0.3-0.9 Å, so 0.2-2.2 σ) over a forest of
    emission and absorption lines, redshifted. The first pass only reads the
    input and shifts it. Measured: ≤ 1.1e-12. The transposed, input-centered
    kernel would miss the truth by 1.6e-3.
    """
    edges = steep_edges(z)
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", reach=0.0,
                      instrument=LSF(sigma_lambda=lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)),
                      z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z))
    truth = forest_pixels(edges, z, lambda lam: steep_lsf(lam / (1 + z)) * (1 + z))
    assert np.max(np.abs(out - truth)) < 1e-11


@pytest.mark.parametrize("z", [0.0, 0.3])
def test_input_centered_matches_quadrature(z):
    """The input-centered LSF, however steep, matches brute-force quadrature.

    The forest and pixels of `test_steep_lsf_matches_closed_form`. Each
    node's weight is the fraction of its own Gaussian that falls in the
    pixel (`test_input_centered_weights_closed_form`). Measured: ≤ 2.6e-11.
    The two conventions differ by 1.6e-3 here (`test_conventions`).
    """
    edges = steep_edges(z)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", reach=0.0,
                      instrument=LSF(sigma_lambda=lsf, centered="input"), z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z))
    assert np.max(np.abs(out - forest_pixels_input_centered(edges, z, lsf))) < 1e-10


def test_input_centered_weights_closed_form():
    """The outer Gauss-Legendre average gives input-centered weights their closed form.

    Each node's Gaussian, of its own σ, integrated over the pixel: a
    difference of normal CDFs, times the node's measure. Measured: ≤ 6.6e-16
    of the largest weight, under the steep LSF.
    """
    edges = steep_edges(0.0)
    x0, step = CKMS * np.log(4900.0), 2.0
    node, pixel, weight = banded_weights(x0, step, "velocity", edges[:-1], edges[1:],
                                         Profile(steep_lsf), "input")
    lam = np.exp((x0 + step * node) / CKMS)
    s = steep_lsf(lam)
    a, b = edges[pixel], edges[pixel + 1]
    exact = (ndtr((b - lam) / s) - ndtr((a - lam) / s)) / (b - a) * step * lam / CKMS
    assert np.max(np.abs(weight - exact)) < 1e-14 * np.max(exact)


@pytest.mark.parametrize("centered", ["output", "input"])
@pytest.mark.parametrize("z", [0.0, 0.3])
def test_samples_match_forest(z, centered):
    """Point samples are exact in either convention, however steep the LSF.

    The forest and LSF of `test_steep_lsf_matches_closed_form`, sampled at
    the pixels' centers (`grids.midpoints`), against the closed form
    (output-centered) or brute-force quadrature (input-centered). Measured:
    ≤ 1.1e-12 and ≤ 2.6e-11, as for pixel averages. At z = 0.3 the samples
    reach 4.4 per σ at the red end, fewer than the 8 that would take knots,
    so each is summed itself.
    """
    edges = steep_edges(z)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    plan = BandedPlan(Samples(WAVE), Samples(midpoints(edges, "velocity")), "velocity",
                      reach=0.0, instrument=LSF(sigma_lambda=lsf, centered=centered),
                      z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z))
    if centered == "output":
        truth = forest_smoothed(plan.centers, z, lsf)
    else:
        truth = forest_input_centered(edges[0], edges[-1], z, lsf)(plan.centers)
    assert np.max(np.abs(out - truth)) < (1e-11 if centered == "output" else 1e-10)


def test_samples_match_reference():
    """Point samples of native C3K under a varying LSF match the reference.

    The Sun's native Hα cutout, read band-limited on SYNTHE's lattice by
    both: the reference reads it with `reference.bandlimited` onto grids
    64 and 128 times finer, integrates each against each sample's own
    Gaussian (`reference.convolve`), and removes the piecewise-linear
    blur, ``(h/factor)²/6``, by Richardson extrapolation. The LSF rises
    from 0.15 to 0.39 Å (dσ/dλ = 0.003), sampled every 0.25 Å (1.4 to 3.7
    per FWHM). Measured: ≤ 5.2e-9 of the local flux; against the ×64 and
    ×128 grids alone, 6.2e-8 and 1.5e-8.
    """
    data = load_input("native_sun_halpha")
    lsf = lambda lam: 0.15 + 0.003 * (lam - 6520.0)
    samples = midpoints(np.arange(6520.0, 6600.0, 0.25), "velocity")
    plan = BandedPlan(Samples(data["wave"]), Samples(samples), "velocity", 0.0,
                      LSF(sigma_lambda=lsf))
    out = np.asarray(plan(jnp.asarray(data["flux"]), jnp.ones(plan.nu.size)))

    origin, step = lattice(to_coord(data["wave"], "velocity"))
    x = origin + step * np.arange(data["wave"].size)
    truth = {}
    for factor in (64, 128):
        x_fine, f_fine = reference.bandlimited(x, data["flux"], factor)
        truth[factor] = reference.convolve(np.exp(x_fine / CKMS), f_fine, plan.centers,
                                           "gaussian", lsf(plan.centers))
    truth = (4 * truth[128] - truth[64]) / 3
    assert np.max(np.abs(out / truth - 1)) < 2e-8


# ---- LSFs of any shape: K ⊗ G (doc/lsf_and_prf.md)

def tophat_width(lam):
    """A top-hat's full width (Å), rising from 0.6 to 1.8 Å across 4970-5030 Å."""
    return 0.4 + 0.02 * (lam - 4960.0)


def tophat_lsf(z):
    """The top-hat of `tophat_width` in the frame of redshift z, as K's ``(transfer, reach)``, and its width."""
    width = lambda lam: tophat_width(lam / (1 + z)) * (1 + z)
    return (lambda nu, lam: kernels.tophat_transfer(nu, width(lam)),
            lambda lam: width(lam) / 2), width


def unit_fwhm(profile, guess):
    """FWHM of a symmetric profile of unit width parameter, peaked at 0."""
    peak = profile(0.0)
    return 2 * brentq(lambda t: profile(t) - 0.5 * peak, 1e-9, guess)


def tone_kernels(fwhm):
    """Every kernel in `grasp.kernels`, at the given FWHM (grid steps).

    Each is ``(name, transfer, reach, profile)``: ``transfer(nu)`` at one
    frequency array, the half-width beyond which it is negligible, and its
    profile, or None for the fiber LSF, which has none. The generalized
    Gaussian and the Moffat have no closed-form transfer function, so they
    are their sampled kernels (`kernels.sampled_transfer`), at 0.01 and 0.02
    steps. The slit is ``fwhm`` wide (a filled slit's FWHM), with seeing of
    FWHM 0.6 of that, Gaussian or Moffat (β = 2.5), from a source a quarter
    of its width off center: an asymmetric kernel, with a complex transfer
    function.
    """
    rot = fwhm / unit_fwhm(lambda t: float(kernels.rotation_profile(t, 1.0, 0.6)), 0.9999)
    zeta = fwhm / unit_fwhm(lambda t: float(kernels.macroturbulence_profile(t, 1.0)), 5.0)
    circle = fwhm / np.sqrt(3)
    fiber = fwhm / kernels.FIBER_FWHM_OVER_RADIUS
    disk = fwhm / unit_fwhm(lambda t: float(kernels.exponential_disk_profile(t, 1.0)), 5.0)
    slit = (0.6 * fwhm / SIGMA_TO_FWHM, fwhm / 2, fwhm / 4)       # σ, a and s
    slit_moffat = (0.6 * fwhm, 2.5, fwhm / 2, fwhm / 4)           # FWHM, β, a and s
    out = [
        ("gaussian", lambda nu: kernels.gaussian_transfer(nu, fwhm / SIGMA_TO_FWHM),
         8 * fwhm / SIGMA_TO_FWHM, lambda t: kernels.gaussian_profile(t, fwhm / SIGMA_TO_FWHM)),
        ("tophat", lambda nu: kernels.tophat_transfer(nu, fwhm), fwhm / 2,
         lambda t: kernels.tophat_profile(t, fwhm)),
        ("rotation", lambda nu: kernels.rotation_transfer(nu, rot, 0.6), rot,
         lambda t: kernels.rotation_profile(t, rot, 0.6)),
        ("macroturbulence", lambda nu: kernels.macroturbulence_transfer(nu, zeta), 6 * zeta,
         lambda t: kernels.macroturbulence_profile(t, zeta)),
        ("projected circle", lambda nu: kernels.projected_circle_transfer(nu, circle), circle,
         lambda t: kernels.projected_circle_profile(t, circle)),
        ("fiber", lambda nu: kernels.fiber_transfer(nu, fwhm),
         fiber * (1 + 8 * kernels.FIBER_SIGMA_OVER_RADIUS), None),
        ("slit, off center", lambda nu: kernels.slit_transfer(nu, *slit), fwhm / 2,
         lambda t: kernels.slit_profile(t, *slit)),
        ("Moffat slit, off center", lambda nu: kernels.slit_moffat_transfer(nu, *slit_moffat),
         fwhm / 2, lambda t: kernels.slit_moffat_profile(t, *slit_moffat)),
        ("exponential disk", lambda nu: kernels.exponential_disk_transfer(nu, disk), 36 * disk,
         lambda t: kernels.exponential_disk_profile(t, disk)),
    ]
    for name, profile, half, dt in [
            ("generalized gaussian", lambda t: kernels.generalized_gaussian_profile(t, fwhm, 2.4174),
             4 * fwhm, 0.01),
            ("moffat", lambda t: kernels.moffat_profile(t, fwhm, 1.52, 11.6 * fwhm),
             11.6 * fwhm, 0.02)]:
        t = np.arange(-half, half + dt / 2, dt)
        k = np.asarray(profile(t))
        out.append((name, lambda nu, t=t, k=k: kernels.sampled_transfer(nu, t, k), half + dt,
                    None))
    return out


@pytest.mark.parametrize("fwhm", [10.0, 3.0])
def test_kernel_tones(fwhm):
    """The tone test for every kernel in grasp.kernels: alone it fails for sharp ones; ⊗ G it is exact.

    Unit tones at 0.05, 0.3, 0.45 and 0.5 cycles per step, sampled at 12
    random positions between the nodes (doc/lsf_and_prf.md, whose
    tables these reproduce). The truth is ``H_K(ν) H_G(ν)`` times the tone.
    With G of σ = 1.5 steps (`MIN_SIGMA`), by `banded_weights`, measured:
    ≤ 3.2e-11 up to 0.3 cycles per step (the off-center slits, Gaussian and
    Moffat; 1.6e-11 for the symmetric kernels), and ≤ 3.2e-6 at 0.45 and
    Nyquist, below the bare Gaussian's 1.5e-5. The slits' complex transfer
    functions check the weights' orientation for an asymmetric kernel.
    Alone, sampled straight at the nodes at FWHM = 10 steps, the
    macroturbulence, rotation, projected circle, off-center slit and top-hat
    err by up to 2.1e-3, 1.2e-2, 2.3e-2, 4.9e-2 and 8.5e-2.
    """
    rng = np.random.default_rng(3)
    x = np.arange(4000.0)
    edges = 1500.0 + np.cumsum(np.r_[0.0, rng.uniform(40.0, 60.0, 12)])
    centers = 0.5 * (edges[1:] + edges[:-1])
    phase = rng.uniform(0, 2 * np.pi, centers.size)
    sigma_g = lambda lam: np.full(np.shape(lam), 1.5)
    nus = np.array([0.05, 0.3, 0.45, 0.5])

    def error(node, out, weight, transfer):
        """Largest error of the weights on each tone, against ``transfer`` times the tone."""
        h = np.asarray(transfer(nus))
        return np.array([np.max(np.abs(
            np.bincount(out, weight * np.cos(2 * np.pi * nu * x[node] + phase[out]))
            - (h_nu * np.exp(1j * (2 * np.pi * nu * centers + phase))).real))
            for nu, h_nu in zip(nus, h)])

    for name, transfer, half, profile in tone_kernels(fwhm):
        lsf = Profile(sigma_g, lambda nu, lam: transfer(nu.ravel())[None, :] * np.ones(lam.shape),
                      lambda lam: np.full(np.shape(lam), half))
        weights = banded_weights(0.0, 1.0, "wavelength", centers, centers, lsf)
        err = error(*weights, lambda nu: transfer(nu) * kernels.gaussian_transfer(nu, 1.5))
        assert np.all(err[:2] < 1e-10) and np.all(err[2:] < 5e-6), (name, err)
        if fwhm == 10.0 and name in ("tophat", "rotation", "projected circle", "macroturbulence",
                                     "slit, off center"):
            # the kernel alone, sampled at the nodes within its reach
            node = np.concatenate([np.arange(np.ceil(c - half), np.floor(c + half) + 1)
                                   for c in centers]).astype(int)
            out = np.repeat(np.arange(centers.size), [
                int(np.floor(c + half) - np.ceil(c - half)) + 1 for c in centers])
            alone = error(node, out, np.asarray(profile(centers[out] - x[node])), transfer)
            assert alone.max() > 1e-3, (name, alone)


@pytest.mark.parametrize("name", ["sinc2", "projected_airy", "lorentzian"])
def test_wings_banded(name):
    """K ⊗ G by banded sums, for K with ``t⁻²`` wings: periodized over the band, normalized; tones within the light beyond.

    K is the sinc², the projected Airy pattern or the Lorentzian, of FWHM 10
    grid steps, with a reach R of 100 FWHM, under G of σ = 1.5 steps
    (`MIN_SIGMA`). Its wings fall as ``t⁻²``, and `banded_weights` inverts
    ``H_K H_G`` with a frequency step of one over the band, P = 2 (R +
    `NSIGMA` σ): so each output's weights are ``K ⊗ G`` periodized at P,
    over one period, and normalized, which folds the light beyond the band
    back into it (doc/kernels.md, The reach of kernels with t⁻² wings).
    Measured: the weights match that form to 5.8e-15 (sinc²), 6.4e-15 (Airy)
    and 4.3e-15 (Lorentzian) of their largest. On unit tones at 0.003–0.3
    cycles per step they err by at most 3.2e-5, 3.6e-5 and 9.0e-5, against
    ``H_K H_G`` times the tone: 0.029 of the light beyond the band, ε, for
    each, within the bound 2ε of any kernel cut there.
    """
    rng = np.random.default_rng(3)
    x = np.arange(8000.0)
    edges = 3500.0 + np.cumsum(np.r_[0.0, rng.uniform(40.0, 60.0, 12)])
    centers = 0.5 * (edges[1:] + edges[:-1])
    phase = rng.uniform(0, 2 * np.pi, centers.size)
    # each kernel's transfer function, its FWHM per unit width, and its wings' light
    # beyond R on both sides, per unit width / R
    transfer, ratio, wings = dict(
        sinc2=(kernels.sinc2_transfer, kernels.SINC2_FWHM_OVER_DELTA, 1 / np.pi**2),
        projected_airy=(kernels.projected_airy_transfer, kernels.PROJECTED_AIRY_FWHM_OVER_DELTA,
                        4 / np.pi**3),
        lorentzian=(kernels.lorentzian_transfer, 2.0, 2 / np.pi))[name]
    width, reach, s_g = 10.0 / ratio, 1000.0, 1.5
    lsf = Profile(lambda lam: np.full(np.shape(lam), s_g),
                  lambda nu, lam: np.asarray(transfer(nu.ravel(), width))[None, :] * np.ones(lam.shape),
                  lambda lam: np.full(np.shape(lam), reach))
    node, out, weight = banded_weights(0.0, 1.0, "wavelength", centers, centers, lsf)

    # K ⊗ G periodized at P, from its Fourier series up to where G's transform is
    # exp(−NSIGMA²/2), normalized as the weights are
    period = 2 * (reach + NSIGMA * s_g)
    t = centers[out] - x[node]
    j = np.arange(1, int(period * NSIGMA / (2 * np.pi * s_g)) + 2)
    h_kg = np.asarray(transfer(j / period, width)) * kernels.gaussian_transfer(j / period, s_g)
    periodic = (1 + 2 * np.cos(2 * np.pi * np.outer(t, j) / period) @ h_kg) / period
    periodic /= np.bincount(out, periodic)[out]
    assert np.max(np.abs(weight - periodic)) < 1e-13 * weight.max()

    # unit tones, against the whole kernel's response
    nus = np.array([0.003, 0.02, 0.05, 0.08, 0.3])
    h_tone = np.asarray(transfer(nus, width) * kernels.gaussian_transfer(nus, s_g))
    err = [np.max(np.abs(np.bincount(out, weight * np.cos(2 * np.pi * nu * x[node] + phase[out]))
                         - h * np.cos(2 * np.pi * nu * centers + phase)))
           for nu, h in zip(nus, h_tone)]
    beyond = wings * width / (reach + NSIGMA * s_g)
    assert np.max(err) < 2 * beyond


@pytest.mark.parametrize("output", ["pixels", "samples"])
@pytest.mark.parametrize("z", [0.0, 0.3])
def test_kernel_lsf_matches_closed_form(z, output):
    """A top-hat ⊗ Gaussian LSF whose two widths both vary matches the closed form.

    The forest under the steep Gaussian (σ from 0.35 to 1.6 Å), convolved
    with a top-hat 0.6 to 1.8 Å wide (`tophat_width`), output-centered, as
    pixel averages and as samples, at z = 0 and 0.3. Measured: ≤ 1.1e-12.
    """
    edges = steep_edges(z)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    (transfer, reach), width = tophat_lsf(z)
    target = Pixels(edges) if output == "pixels" else Samples(midpoints(edges, "velocity"))
    plan = BandedPlan(Samples(WAVE), target, "velocity", 0.0,
                      LSF(sigma_lambda=lsf, transfer=transfer, reach=reach), z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z))
    smoothed = lambda lam: forest_tophat(lam, z, lsf, width)
    truth = (pixel_average(smoothed, edges, n_sub=8) if output == "pixels"
             else smoothed(plan.centers))
    assert np.max(np.abs(out - truth)) < 1e-11


@pytest.mark.parametrize("output", ["pixels", "samples"])
def test_kernel_lsf_input_centered(output):
    """The input-centered top-hat ⊗ Gaussian matches brute-force quadrature.

    As `test_kernel_lsf_matches_closed_form` at z = 0, with each input's
    LSF of the widths at that input (`forest_input_centered`). Measured:
    ≤ 2.6e-11.
    """
    edges = steep_edges(0.0)
    (transfer, reach), width = tophat_lsf(0.0)
    target = Pixels(edges) if output == "pixels" else Samples(midpoints(edges, "velocity"))
    plan = BandedPlan(Samples(WAVE), target, "velocity", 0.0,
                      LSF(sigma_lambda=steep_lsf, transfer=transfer, reach=reach, centered="input"))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    truth = (forest_pixels_input_centered(edges, 0.0, steep_lsf, width) if output == "pixels"
             else forest_input_centered(edges[0], edges[-1], 0.0, steep_lsf,
                                       width=width)(plan.centers))
    assert np.max(np.abs(out - truth)) < 1e-10


@pytest.mark.parametrize("kernel", ["tophat", "rotation", "macroturbulence"])
def test_kernel_lsf_matches_reference(kernel):
    """K of varying width ⊗ a constant G matches the reference.

    With G constant, output-centered ``K_λ ⊗ G`` is G first, which leaves
    the forest Gaussian lines (closed form), then ``K_λ`` alone, which
    `reference.convolve` takes with a width per output. The reference reads
    the G-smoothed forest as piecewise-linear on grids of 1e-3 and 5e-4 Å,
    Richardson-extrapolated (each alone: 2.6e-8 at best). K's width rises
    from 0.58 to 1.41 Å across 50 Å; G's σ is 0.25 Å. Point samples, every
    0.4 Å. Measured: ≤ 8.2e-12.
    """
    sigma_g = 0.25
    scale = lambda lam: 0.5 + 0.0167 * (lam - 4970.0)
    match kernel:
        case "tophat":
            width, transfer, reach = scale, kernels.tophat_transfer, lambda lam: scale(lam) / 2
            extra = {}
        case "rotation":
            width, reach = scale, scale
            transfer = lambda nu, w: kernels.rotation_transfer(nu, w, 0.6)
            extra = dict(epsilon=0.6)
        case "macroturbulence":
            width, transfer = scale, kernels.macroturbulence_transfer
            reach = lambda lam: 8 * scale(lam) / np.sqrt(2)
            extra = {}
    samples = np.arange(4975.0, 5025.0, 0.4)
    lsf = LSF(sigma_lambda=sigma_g, transfer=lambda nu, lam: transfer(nu, width(lam)), reach=reach)
    plan = BandedPlan(Samples(WAVE), Samples(samples), "velocity", 0.0, lsf)
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    truth = []
    for h in (1e-3, 5e-4):
        lam = np.arange(4940.0, 5060.0, h)
        g = line_forest(lam, CENTERS, AMPLITUDES, SIGMA_LINE, np.hypot(SIGMA_LINE, sigma_g))
        truth.append(reference.convolve(lam, g, plan.centers, kernel, width(plan.centers), **extra))
    truth = (4 * truth[1] - truth[0]) / 3
    assert np.max(np.abs(out - truth)) < 1e-10


def test_kernel_lsf_shift():
    """An asymmetric K follows grasp's sign convention: K(t), with t = output − input.

    K is a shift by s = 0.3 Å, ``H_K = exp(−2πiνs)``, so each output is the
    forest smoothed by G at λ − s: features move to the red. Measured:
    ≤ 1.1e-12; the opposite sign would miss by 0.13.
    """
    shift = 0.3
    edges = steep_edges(0.0)
    lsf = LSF(sigma_lambda=steep_lsf,
              transfer=lambda nu, lam: np.exp(-2j * np.pi * nu * shift) * np.ones(lam.shape),
              reach=shift)
    plan = BandedPlan(Samples(WAVE), Samples(midpoints(edges, "velocity")), "velocity", 0.0, lsf)
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    lam = plan.centers
    truth = line_forest(lam - shift, CENTERS, AMPLITUDES, SIGMA_LINE,
                        np.hypot(SIGMA_LINE, steep_lsf(lam)))
    assert np.max(np.abs(out - truth)) < 1e-11


@pytest.mark.parametrize("output", ["pixels", "samples"])
@pytest.mark.parametrize("centered", ["output", "input"])
def test_kernel_one_is_gaussian(centered, output):
    """With ``H_K = 1`` the inversion gives the Gaussian's closed-form weights. Measured: ≤ 3.4e-15 of the largest."""
    x0, step = CKMS * np.log(4900.0), 2.0
    edges = steep_edges(0.0)
    a, b = ((edges[:-1], edges[1:]) if output == "pixels"
            else (midpoints(edges, "velocity"),) * 2)
    gaussian = banded_weights(x0, step, "velocity", a, b, Profile(steep_lsf), centered)
    one = Profile(steep_lsf, lambda nu, lam: np.ones(np.broadcast_shapes(nu.shape, lam.shape)),
                  lambda lam: np.zeros(np.shape(lam)))
    kernel = banded_weights(x0, step, "velocity", a, b, one, centered)
    assert np.array_equal(gaussian[0], kernel[0]) and np.array_equal(gaussian[1], kernel[1])
    assert np.max(np.abs(gaussian[2] - kernel[2])) < 1e-14 * gaussian[2].max()


@pytest.mark.parametrize("kernel", [False, True])
@pytest.mark.parametrize("centered", ["output", "input"])
def test_weights_independent_of_runs(centered, kernel, monkeypatch):
    """The weights do not depend on how the outputs are split into runs (`direct.CHUNK`).

    `banded_weights` works on runs of consecutive outputs, padded to the
    run's widest band and most points. Pixels of random widths, 0.2-0.8 Å,
    under the steep LSF, so a run pads both; with K a top-hat 0.3 Å wide,
    each run also has its own frequency grid. Runs of one output against
    one run of all 80, measured: the same nodes and outputs, and weights
    within 2.4e-16 of the largest for G and 1.1e-15 for K ⊗ G. Weights of
    the padded points left unmasked would differ by 0.14.
    """
    x0, step = CKMS * np.log(4900.0), 2.0
    edges = 4975.0 + np.cumsum(np.r_[0.0, np.random.default_rng(5).uniform(0.2, 0.8, 80)])
    profile = (Profile(steep_lsf, lambda nu, lam: kernels.tophat_transfer(nu, 0.3) * np.ones(lam.shape),
                       lambda lam: np.full(np.shape(lam), 0.15)) if kernel
               else Profile(steep_lsf))
    one_run = banded_weights(x0, step, "velocity", edges[:-1], edges[1:], profile, centered)
    monkeypatch.setattr(direct, "CHUNK", 1)
    single = banded_weights(x0, step, "velocity", edges[:-1], edges[1:], profile, centered)
    assert np.array_equal(one_run[0], single[0]) and np.array_equal(one_run[1], single[1])
    assert np.max(np.abs(one_run[2] - single[2])) < 1e-14 * one_run[2].max()



# ---- Dense outputs: banded sums at knots, then a spline

def noise_under_varying_lsf(n_in=20_000, w=20):
    """The benchmark's banded case (tests/test_timing.py): white noise under an LSF with σ ∝ λ².

    ``n_in`` samples uniform in ln λ over 4000-8000 Å; the LSF is ``w``
    samples wide at the middle of the outputs, which are one per sample,
    offset by 0.37 of a step, over the input less ``15 w + 40`` samples at
    each end. Returns the wavelengths, the flux, the LSF's σ (Å) as a
    function of λ, and the outputs as samples and as pixel edges.
    """
    dln = np.log(2.0) / (n_in - 1)
    wave = 4000.0 * np.exp(dln * np.arange(n_in))
    flux = 1.0 + 0.1 * np.random.default_rng(1).standard_normal(n_in)
    first, last = 15 * w + 40, n_in - 1 - (15 * w + 40)
    mid = np.sqrt(wave[first] * wave[last])
    sigma = lambda lam: w * mid * dln * (np.asarray(lam) / mid)**2
    shift = np.exp(0.37 * dln)
    return wave, flux, sigma, wave[first:last] * shift, wave[first:last + 1] * shift


@pytest.mark.parametrize("knots_per_sigma", [4, 8])
@pytest.mark.parametrize("centered", ["output", "input"])
@pytest.mark.parametrize("output", ["samples", "pixels"])
def test_knots_match_every_output(output, centered, knots_per_sigma):
    """Outputs denser than the knots, interpolated from them, match each output summed itself.

    White noise, the harshest content, under the benchmark's LSF (σ ∝ λ²,
    20 samples at the middle), one output per sample: 5 per σ at the blue
    end and 20 at the red. Measured, as the largest difference relative to
    the local flux: 1.3e-6 (4 knots per σ) and 7.5e-8 (8), over both
    outputs and conventions. The noise is a tenth of the flux: deep lines
    err more (test_knots_native_c3k).
    """
    wave, flux, sigma, samples, edges = noise_under_varying_lsf()
    target = Samples(samples) if output == "samples" else Pixels(edges)
    args = (Samples(wave), target, "velocity", 0.0, LSF(sigma_lambda=sigma, centered=centered))
    knotted = BandedPlan(*args, knots_per_sigma=knots_per_sigma)
    each = BandedPlan(*args, knots_per_sigma=None)
    assert each.knots is None and knotted.knots.size < knotted.centers.size
    ones = jnp.ones(each.nu.size)
    out = np.asarray(knotted(jnp.asarray(flux), ones))
    ref = np.asarray(each(jnp.asarray(flux), ones))
    assert np.max(np.abs(out / ref - 1)) < (5e-6 if knots_per_sigma == 4 else 3e-7)


@pytest.mark.parametrize("knots_per_sigma", [4, 8])
@pytest.mark.parametrize("name, lo, hi", [("native_sun_halpha", 6520.0, 6600.0),
                                          ("native_sun_cahk", 3900.0, 4000.0)])
def test_knots_native_c3k(name, lo, hi, knots_per_sigma):
    """Native C3K under a varying LSF, sampled densely, matches each sample summed itself.

    The Sun's native Hα and Ca H&K cutouts under an LSF rising from 0.15 Å
    at the blue end of the samples by 0.003 per Å (as in
    `test_samples_match_reference`), sampled every 0.02 Å, 7.5 to 19.5 per
    σ. Measured, relative to the local flux: 4.9e-6 (Hα) and 1.6e-5 (Ca H&K)
    at 4 knots per σ, where the flux is 0.82 and 0.30 of its largest; 3.0e-7
    and 9.6e-7 at 8. The error falls as the fourth power of the knots'
    spacing. (With the knots ending at the end outputs, before
    `KNOT_MARGIN`: 1.2e-5 and 2.1e-5, and 7.2e-7 and 1.4e-6.)
    """
    data = load_input(name)
    lsf = LSF(sigma_lambda=lambda lam: 0.15 + 0.003 * (lam - lo))
    samples = np.arange(lo, hi, 0.02)
    samples = Samples(samples[(samples > data["wave"][0] + 5) & (samples < data["wave"][-1] - 5)])
    knotted = BandedPlan(Samples(data["wave"]), samples, "velocity", 0.0, lsf,
                         knots_per_sigma=knots_per_sigma)
    each = BandedPlan(Samples(data["wave"]), samples, "velocity", 0.0, lsf, knots_per_sigma=None)
    assert knotted.knots is not None
    flux = jnp.asarray(data["flux"])
    out = np.asarray(knotted(flux, jnp.ones(knotted.nu.size)))
    ref = np.asarray(each(flux, jnp.ones(each.nu.size)))
    assert np.max(np.abs(out / ref - 1)) < (1e-4 if knots_per_sigma == 4 else 5e-6)


def test_knots_when():
    """Knots are used for outputs denser than knots_per_sigma per σ somewhere, if fewer than the outputs.

    Under an LSF of σ = 0.5 Å: samples every 0.05 Å (10 per σ) take knots,
    which reach `KNOT_MARGIN` knot intervals past them; every 0.1 Å (5 per
    σ) do not, nor do random
    samples, which are close somewhere but where knots would outnumber them.
    Through knots, a constant stays constant, as samples and as pixel
    averages. A PRF is always summed output by output.
    """
    lsf = LSF(sigma_lambda=0.5)
    dense = 4990.0 + 0.05 * np.arange(201)
    plan = BandedPlan(Samples(WAVE), Samples(dense), "velocity", 0.0, lsf)
    assert plan.knots is not None and plan.knots.size < dense.size
    assert plan.knots[0] < dense[0] and plan.knots[-1] > dense[-1]
    assert np.allclose(plan.knot_margins, KNOT_MARGIN, rtol=0.02)
    assert BandedPlan(Samples(WAVE), Samples(4990.0 + 0.1 * np.arange(101)), "velocity", 0.0,
                      lsf).knots is None
    random = np.sort(np.random.default_rng(2).uniform(4990.0, 5010.0, 40))
    assert BandedPlan(Samples(WAVE), Samples(random), "velocity", 0.0, lsf).knots is None
    for target in (Samples(dense), Pixels(dense)):
        plan = BandedPlan(Samples(WAVE), target, "velocity", 0.0, lsf)
        assert plan.knots is not None
        out = plan(jnp.ones(WAVE.size), jnp.ones(plan.nu.size))
        assert np.max(np.abs(np.asarray(out) - 1)) < 1e-13
    with pytest.raises(ValueError, match="knots_per_sigma"):
        BandedPlan(Samples(WAVE), Samples(dense), "velocity", 0.0, lsf, knots_per_sigma=0)
    with pytest.raises(ValueError, match="an LSF only"):
        BandedPlan(Samples(WAVE), Pixels(dense), "velocity", 0.0, PRF(sigma_lambda=0.5),
                   knots_per_sigma=4)


def test_knots_gradients():
    """Through the knots and the spline's solve, autodiff matches finite differences, and vmap batches."""
    lsf = LSF(sigma_lambda=lambda lam: 0.4 + 0.002 * (lam - 4990.0))
    plan = BandedPlan(Samples(WAVE), Samples(4995.0 + 0.025 * np.arange(401)), "velocity", 40.0,
                      lsf, z_range=(0.0, 0.0005))
    assert plan.knots is not None
    f = jnp.asarray(FLUX)
    H = kernels.gaussian_transfer(plan.nu, 10.0)
    check_grads(lambda g: plan(g, H, 0.0002), (f,), order=1)
    check_grads(lambda s: plan(f, kernels.gaussian_transfer(plan.nu, s), 0.0002), (10.0,), order=1)
    check_grads(lambda z: plan(f, H, z), (0.0002,), order=1, eps=1e-7)
    batch = jax.vmap(lambda z: plan(f, H, z))(jnp.array([0.0, 0.0002]))
    assert np.allclose(batch[1], plan(f, H, 0.0002))


# ---- Pixel response functions: the LSF with the pixel included (doc/lsf_and_prf.md)

@pytest.mark.parametrize("z", [0.0, 0.3])
def test_pixel_response_output_centered(z):
    """A pixel response G ⊗ top-hat(Δ), centered on each pixel's midpoint in λ, is G's pixel average.

    Under an LSF G of constant σ, an ideal pixel's response is G convolved
    with the pixel's own top-hat, centered on its midpoint in λ
    (doc/lsf_and_prf.md). The pixels are uniform in ln λ, so each is
    ``Δ = qλ_c`` wide (q = 1e-4, about 0.5 Å), with ``λ_c`` its midpoint in
    λ: K, a top-hat of width qλ, matches each pixel where its response is
    taken. σ = 0.5 Å. Against the closed form for G's pixel averages,
    measured: ≤ 1.2e-12. The same responses centered on the pixels'
    geometric midpoints, where a velocity plan takes an LSF's samples,
    miss by 1.1e-6 (z = 0) and 1.5e-6 (z = 0.3).
    """
    q = 1e-4
    r = (1 + q / 2) / (1 - q / 2)
    edges = (1 + z) * 4970.0 * r ** np.arange(121)
    sigma = lambda lam: np.full(np.shape(lam), 0.5)
    response = PRF(sigma_lambda=sigma,
                   transfer=lambda nu, lam: kernels.tophat_transfer(nu, q * lam),
                   reach=lambda lam: q * lam / 2)
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0, response, z_range=(z, z))
    assert np.array_equal(plan.centers, 0.5 * (edges[1:] + edges[:-1]))
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z))
    truth = forest_pixels(edges, z, sigma)
    assert np.max(np.abs(out - truth)) < 1e-11
    # the same responses at the geometric midpoints, on the plan's handoff grid
    geometric = midpoints(edges, "velocity")
    node, pixel, weight = banded_weights(plan.plan.x0, plan.plan.dx / plan.factor, "velocity",
                                         geometric, geometric, direct.profile(response))
    y = np.asarray(plan.plan.working(jnp.asarray(FLUX), jnp.ones(plan.nu.size), z, plan.factor))
    assert np.max(np.abs(np.bincount(pixel, weight * y[node]) - truth)) > 5e-7


def test_pixel_response_input_centered():
    """An input-centered pixel response G ⊗ top-hat(Δ) is G's input-centered pixel average, however steep G.

    Light at λ' falls into the pixel [a, b] with the fraction
    ``(1/Δ) ∫_a^b N(λ − λ'; σ(λ')) dλ``, which is ``N_σ(λ') ⊗ top-hat(Δ)``
    at ``c − λ'``, c the pixel's midpoint in λ: a pixel response whose
    widths are taken at λ', as the input-centered convention takes them,
    when every pixel is Δ wide. Under the steep LSF (dσ/dλ = 0.015), pixels
    0.5 Å wide. Measured: ≤ 2.6e-11 against brute-force quadrature
    (`forest_pixels_input_centered`), and 4.2e-13 against the LSF's own
    pixel averages by `BandedPlan`. An output-centered pixel response
    matches only under a constant σ: here, it misses the output-centered
    LSF's pixel averages by 1.9e-4.
    """
    edges = 4970.0 + 0.5 * np.arange(121)
    response = PRF(sigma_lambda=steep_lsf,
                   transfer=lambda nu, lam: kernels.tophat_transfer(nu, 0.5) * np.ones(lam.shape),
                   reach=0.25, centered="input")
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0, response)
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    assert np.max(np.abs(out - forest_pixels_input_centered(edges, 0.0, steep_lsf))) < 1e-10

def test_tabulated_pixel_response():
    """A pixel response given as a table is applied once, as a `PRF`; as an `LSF` it counts the pixel twice.

    An experiment supplies a line's response across the pixels as samples,
    not a formula. Here the table is the response of 0.5 Å pixels under a
    Gaussian LSF of σ = 0.5 Å, ``(N_σ ⊗ top-hat)(t)``, sampled every 0.1 Å at
    an offset no grid shares, and read as band-limited (its samples are
    point values of a smooth function) by `PRF.from_table`, which
    splits off a small Gaussian G (σ_G = 0.2 Å) to keep the sums exact.
    Against the closed form for the LSF's pixel averages, measured:
    9.4e-13. The same table given as an `LSF` is averaged over the pixels
    again, a variance of Δ²/12 too broad: it misses by 4.6e-3. Read as
    piecewise-linear instead, the table is Δt²/6 too broad and misses by
    3.8e-4, although its samples are a fifth of σ apart.
    """
    width, sigma, sigma_g, dt = 0.5, 0.5, 0.2, 0.1
    edges = 4970.0 + width * np.arange(121)
    t = np.arange(-(8 * sigma + width) - 0.37 * dt, 8 * sigma + width, dt)
    table = (ndtr((t + width / 2) / sigma) - ndtr((t - width / 2) / sigma)) / width
    truth = forest_pixels(edges, 0.0, lambda lam: np.full(np.shape(lam), sigma))

    def error(instrument):
        plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0, instrument)
        return np.max(np.abs(np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size))) - truth))

    assert error(PRF.from_table(t, table, sigma_g)) < 1e-11
    assert error(LSF.from_table(t, table, sigma_g)) > 1e-3
    assert error(PRF.from_table(t, table, sigma_g, reading="linear")) > 1e-4


def test_from_table_refuses():
    """A table must be uniformly spaced and increasing, and G's σ positive, for an LSF or a PRF."""
    t = np.linspace(-2.0, 2.0, 41)
    for instrument in (LSF, PRF):
        with pytest.raises(ValueError, match="uniformly spaced"):
            instrument.from_table(t**3, np.ones(41), 0.2)
        with pytest.raises(ValueError, match="uniformly spaced"):
            instrument.from_table(t[::-1], np.ones(41), 0.2)
        with pytest.raises(ValueError, match="sigma must be positive"):
            instrument.from_table(t, np.ones(41), 0.0)


def test_conventions():
    """Output-centered keeps constants exactly, input-centered conserves flux exactly; each keeps the other to σ'².

    Under the steep LSF (σ' = dσ/dλ = 0.015, σ'² = 2.25e-4), over pixels
    0.5 Å wide. Measured: output-centered keeps a constant to 1.7e-15 and
    misses emission-line flux by 2.3e-4; input-centered conserves the flux to
    5e-13 and misses the constant by 2.3e-4. On the forest the two differ
    by 1.9e-3.
    """
    edges = 4960.0 + 0.5 * np.arange(181)
    inside = (CENTERS > 4975.0) & (CENTERS < 5025.0)
    amplitudes = np.abs(AMPLITUDES[inside])
    lines = line_forest(WAVE, CENTERS[inside], amplitudes, SIGMA_LINE, SIGMA_LINE) - 1
    area = np.sum(amplitudes) * SIGMA_LINE * np.sqrt(2 * np.pi)
    out = {}
    for centered in ("output", "input"):
        plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0,
                          LSF(sigma_lambda=steep_lsf, centered=centered))
        ones = np.asarray(plan(jnp.ones(WAVE.size), jnp.ones(plan.nu.size)))
        flux = np.sum(np.asarray(plan(jnp.asarray(lines), jnp.ones(plan.nu.size)))
                      * np.diff(edges)) / area
        exact, second_order = (ones, flux) if centered == "output" else (flux, ones)
        assert np.max(np.abs(exact - 1)) < 1e-11, centered
        assert 1e-4 < np.max(np.abs(second_order - 1)) < 5e-4, centered
        out[centered] = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    assert 1e-3 < np.max(np.abs(out["input"] - out["output"])) < 3e-3


def test_linear_functions_kept():
    """A straight line in λ comes out as its value at each pixel's midpoint in λ (symmetric kernels)."""
    edges = np.cumsum(np.r_[4970.0, np.random.default_rng(6).uniform(0.3, 0.9, 90)])
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", reach=0.0,
                      instrument=LSF(sigma_lambda=steep_lsf))
    out = np.asarray(plan(jnp.asarray(2.0 - 3e-3 * (WAVE - 5000.0)), jnp.ones(plan.nu.size)))
    middle = 0.5 * (edges[1:] + edges[:-1])
    assert np.max(np.abs(out - (2.0 - 3e-3 * (middle - 5000.0)))) < 1e-12


# Truths with an LSF that varies with λ, or is constant in Å, on inputs of
# constant R (tests/data/README.md). Each input's resolution is subtracted
# from the LSF in quadrature.
TRUTHS = ["miles__composite_R10k_opt", "desi__composite_R15k_desi",
          "desi__composite_R15k_desi_z0.5", "g140m__composite_R10k_nir",
          "g235m__composite_R10k_nir", "g395m__composite_R10k_nir",
          "prism__composite_R3k_prism"]


def truth_lsf(truth):
    """The truth's Gaussian LSF, σ (Å) at observed λ (Å)."""
    match truth["lsf_kind"]:
        case "wavelength":
            return lambda lam: np.full(np.shape(lam), truth["lsf_sigma"])
        case "table":
            return lambda lam: lam / (np.interp(lam, truth["lsf_wave"], truth["lsf_R"])
                                      * SIGMA_TO_FWHM)


@pytest.mark.parametrize("name", TRUTHS)
def test_truths(name):
    """MILES, DESI and NIRSpec truths, to 1e-5 of the local flux.

    The input has constant R, so its resolution in Å is λ/(2.355 R): a
    two-point table, exact under linear interpolation. The truths were cut
    to their kernels plus 5%, which leaves no room for the first pass's
    taper (readings.TAPER input samples), so the outermost pixels are dropped.
    Measured: ≤ 2.0e-6, at the truths' own convergence (≤ 3.4e-6). Without
    the input's resolution removed, they miss by 1.7e-4 (PRISM) to 1.1e-2
    (DESI).
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    end = (data["wave"][[0, -1]] / (data["R"] * SIGMA_TO_FWHM))
    sigma_in = (data["wave"][[0, -1]], end)
    # drop pixels within TAPER + 6 input samples of the truth's ends
    margin = np.exp((TAPER + 6) * data["dln_wave"])
    edges = truth["edges"]
    keep = np.flatnonzero((edges[:-1] > edges[0] * margin) & (edges[1:] < edges[-1] / margin))
    edges = edges[keep[0]:keep[-1] + 2]

    z_range = (truth["z"].min(), truth["z"].max())
    reach = 8 * max(truth["sigma_v"].max(), 1.0)
    plan = BandedPlan(Samples(data["wave"], sigma_lambda=sigma_in), Pixels(edges), "velocity",
                      reach, LSF(sigma_lambda=truth_lsf(truth)), z_range=z_range)
    flux = jnp.asarray(data["flux"])
    for row, (z, sigma_v) in enumerate(zip(truth["z"], truth["sigma_v"])):
        out = np.asarray(plan(flux, kernels.gaussian_transfer(plan.nu, sigma_v), z))
        expected = truth["truth"][row, keep[0]:keep[-1] + 1]
        assert np.max(np.abs(out / expected - 1)) < 1e-5, f"z = {z}, σ_v = {sigma_v}"


def small_plan(centered="output", output="pixels"):
    """A plan over 40 pixels of the forest, or their centers, for σ_v up to 30 km/s and z in [0.1, 0.1005]."""
    edges = 1.1 * 4990.0 + 0.45 * np.arange(41)
    target = Pixels(edges) if output == "pixels" else Samples(midpoints(edges, "velocity"))
    return BandedPlan(Samples(WAVE), target, "velocity", reach=8 * 30.0,
                      instrument=LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.1),
                                     centered=centered),
                      z_range=(0.1, 0.1005))


@pytest.mark.parametrize("output", ["pixels", "samples"])
@pytest.mark.parametrize("centered", ["output", "input"])
def test_gradients(centered, output):
    """Autodiff through both passes matches finite differences for σ_v and z."""
    plan = small_plan(centered, output)
    f = jnp.asarray(FLUX)
    check_grads(lambda s: plan(f, kernels.gaussian_transfer(plan.nu, s), 0.1), (20.0,), order=1)
    H = kernels.gaussian_transfer(plan.nu, 20.0)
    check_grads(lambda z: plan(f, H, z), (0.1002,), order=1, eps=1e-7)


def test_jit_and_vmap():
    """The call compiles and batches over σ_v."""
    plan = small_plan()
    f = jnp.asarray(FLUX)
    smooth = jax.jit(jax.vmap(lambda s: plan(f, kernels.gaussian_transfer(plan.nu, s), 0.1)))
    batch = smooth(jnp.array([5.0, 20.0]))
    assert batch.shape == (2, 40)
    assert np.allclose(batch[1], plan(f, kernels.gaussian_transfer(plan.nu, 20.0), 0.1))


@pytest.mark.parametrize("centered", ["output", "input"])
def test_narrow_lsf_upsampled_handoff(centered):
    """An LSF narrower than MIN_SIGMA grid steps is exact on a handoff grid upsampled to fit it.

    0.04 Å is 1.2 steps of the 2 km/s lattice, so the first pass hands over
    a grid twice as fine, upsampled in Fourier space. Measured: 4.9e-11
    against the closed form (the two conventions agree for a constant σ).
    """
    edges = 4990.0 + 0.3 * np.arange(41)
    lsf = lambda lam: np.full(np.shape(lam), 0.04)
    plan = BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0,
                      LSF(sigma_lambda=lsf, centered=centered))
    assert plan.factor == 2
    out = np.asarray(plan(jnp.asarray(FLUX), jnp.ones(plan.nu.size)))
    assert np.max(np.abs(out - forest_pixels(edges, 0.0, lsf))) < 1e-10


def test_strictness():
    """Plans refuse an LSF not broader than the input, one too narrow for MAX_FACTOR, moving input resolutions, and unknown conventions and outputs."""
    edges = 4990.0 + 0.5 * np.arange(41)
    sigma = lambda lam: np.full(np.shape(lam), 0.5)
    lsf = LSF(sigma_lambda=sigma)
    # the input's resolution is as broad as the LSF at 5000 Å
    with pytest.raises(ValueError, match="broader"):
        BandedPlan(Samples(WAVE, sigma_lambda=([4900.0, 5100.0], [0.49, 0.51])), Pixels(edges),
                   "velocity", 0.0, lsf)
    # σ_eff = 0.0022 Å is 1/15 of a grid step, which would need a handoff 23 times finer
    with pytest.raises(ValueError, match="narrower"):
        BandedPlan(Samples(WAVE, sigma_lambda=([4000.0, 6000.0], [0.499995] * 2)), Pixels(edges),
                   "velocity", 0.0, lsf)
    # a resolution constant in Å is (1 + z) times broader in the observed frame
    with pytest.raises(ValueError, match="z_range"):
        BandedPlan(Samples(WAVE, sigma_lambda=([4000.0, 6000.0], [0.2, 0.2])), Pixels(edges),
                   "velocity", 0.0, lsf, z_range=(0.0, 0.001))
    with pytest.raises(ValueError, match="centered"):
        LSF(sigma_lambda=sigma, centered="middle")
    with pytest.raises(TypeError, match="output"):
        BandedPlan(Samples(WAVE), edges, "velocity", 0.0, lsf)
    # an LSF of another shape needs its kernel's reach, and a Gaussian factor
    transfer = lambda nu, lam: kernels.tophat_transfer(nu, 1.0) * np.ones(lam.shape)
    with pytest.raises(ValueError, match="its reach"):
        LSF(sigma_lambda=sigma, transfer=transfer)
    with pytest.raises(ValueError, match="broader"):
        BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0,
                   LSF(sigma_lambda=lambda lam: np.zeros(np.shape(lam)), transfer=transfer,
                       reach=0.5))
    # the instrument is named, an LSF or a PRF given in λ, and a PRF, which
    # includes the pixels, is not sampled
    with pytest.raises(TypeError, match="LSF or a PRF"):
        BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0, sigma)
    with pytest.raises(TypeError, match="given in λ"):
        BandedPlan(Samples(WAVE), Pixels(edges), "velocity", 0.0, LSF(sigma_v=20.0))
    with pytest.raises(ValueError, match="give Pixels outputs"):
        BandedPlan(Samples(WAVE), Samples(edges), "velocity", 0.0, PRF(sigma_lambda=sigma))
    # one of constant R is not
    R = 20_000
    BandedPlan(Samples(WAVE, sigma_lambda=([4000.0, 6000.0], [4000.0 / (R * SIGMA_TO_FWHM),
                                                             6000.0 / (R * SIGMA_TO_FWHM)])),
               Pixels(edges), "velocity", 0.0, lsf, z_range=(0.0, 0.001))
