"""Tests for grasp.stitched: inputs stitched from segments, one spectrum per segment (PLAN.md D1).

Each segment is read as band-limited on its own lattice, with its own
resolution. `StitchedPlan.valid` is False near a jump, where pixels read
samples from both sides of it. With ``jumps="strict"`` they are NaN; with
``jumps="pad"`` each segment is padded past the jump with the input's other
samples, and they are finite.

Two kinds of truth:

- **synthetic:** a forest of Gaussian lines, each segment smoothed by its
  own Gaussian in λ and sampled on its own lattice, so the output-centered
  result has a closed form (`test_direct.forest_pixels`);
- **C3K:** the stitched truths of tests/data, computed from the native
  spectrum (tests/data/README.md).
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from grasp import kernels
from grasp.direct import BandedPlan
from grasp.instrument import LSF, PRF
from grasp.readings import TAPER
from grasp.reference import pixel_average
from grasp.resolution import CKMS, SIGMA_TO_FWHM, sigma_from_R, subtract_quadrature
from grasp.sampling import Pixels, Samples, Stitched
from grasp.stitched import StitchedPlan
from analytic import line_forest
from test_direct import (AMPLITUDES, CENTERS, SIGMA_LINE, WAVE, forest_pixels, forest_smoothed,
                         forest_tophat, steep_lsf, tophat_lsf, truth_lsf)
from testdata import load_input, load_truth

# segment A: the 2 km/s log-λ lattice below 5000 Å, with σ_in = 0.05 Å; segment B
# above it, with σ_in = 0.12 Å, on a lattice of 0.06 Å in λ or of 4 km/s in ln λ
JUMP = 5000.0
SIGMA_A, SIGMA_B = 0.05, 0.12
WAVE_B = {"wavelength": JUMP + 0.06 * np.arange(1700),
          "velocity": np.exp(np.log(JUMP) + 4.0 / CKMS * np.arange(1500))}


def stitched_forest(layout, jumps="strict", resolution=True):
    """The line forest, each segment smoothed by its own σ_in and sampled on its own lattice.

    Returns the input, `Stitched` from the two segments, each with its σ_in
    (Å) if ``resolution``, and its flux.
    """
    wave_a = WAVE[WAVE < JUMP]
    wave_b = WAVE_B[layout]
    flux = [line_forest(w, CENTERS, AMPLITUDES, SIGMA_LINE, np.hypot(SIGMA_LINE, s))
            for w, s in ((wave_a, SIGMA_A), (wave_b, SIGMA_B))]
    sigmas = (SIGMA_A, SIGMA_B) if resolution else (None, None)
    source = Stitched([Samples(w, sigma_lambda=s) for w, s in zip((wave_a, wave_b), sigmas)],
                      jumps=jumps)
    return source, np.concatenate(flux)


@pytest.mark.parametrize("layout, z", [("wavelength", 0.0), ("velocity", 0.3)])
def test_synthetic_forest(layout, z):
    """Away from the jump, each segment's pixels match the closed form; near it they are NaN.

    Under the steep LSF (dσ/dλ = 0.015), over pixels of random width
    (0.3-0.9 Å). Segment B is uniform in λ (z = 0) or in ln λ at twice
    segment A's step (z = 0.3). Measured: ≤ 7.8e-13. The NaN zone spans
    −8.0 / +11.4 σ_LSF(jump) in both: each pixel's band (8 of its own σ,
    narrower to the blue under this LSF), plus `TAPER` + 7 steps of the
    segment, 0.7 Å in A and 1.4 Å in B.
    """
    source, flux = stitched_forest(layout)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    rng = np.random.default_rng(5)
    edges = (1 + z) * np.cumsum(np.r_[4965.0, rng.uniform(0.3, 0.9, 160)])
    plan = StitchedPlan(source, Pixels(edges), 0.0, LSF(sigma_lambda=lsf), z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(flux), lambda nu, i: jnp.ones(nu.size), z))
    assert np.array_equal(np.isnan(out), ~plan.valid)
    truth = forest_pixels(edges, z, lsf)
    assert np.max(np.abs(out - truth)[plan.valid]) < 1e-11

    # the NaN pixels are one run around the jump, its ends in units of the LSF there
    centers = 0.5 * (edges[1:] + edges[:-1])
    nan = np.flatnonzero(~plan.valid)
    assert nan.size == nan[-1] - nan[0] + 1
    jump = (1 + z) * JUMP
    width = (centers[nan[[0, -1]]] - jump) / lsf(np.array([jump]))
    assert -9 < width[0] < -7 and 10 < width[1] < 13, width


@pytest.mark.parametrize("jumps", ["strict", "pad"])
@pytest.mark.parametrize("layout, z", [("wavelength", 0.0), ("velocity", 0.3)])
def test_synthetic_forest_samples(layout, z, jumps):
    """With an LSF, point samples at any wavelengths match the closed form where valid, in both modes.

    As `test_synthetic_forest`, with `Samples` outputs at 160 random
    wavelengths. Each segment's `direct.BandedPlan` samples exactly where it
    is told, whether the segment is uniform in ln λ or in λ. Which segment
    a sample comes from, and `valid`, are decided from the sample and the
    LSF's band around it, so the invalid zone is narrower than the pixels'
    (−8.0 / +11.4 σ_LSF strict, −7.3 / +9.0 padded, at the pixels'
    centers). Measured: ≤ 7.0e-13 where valid, in both layouts; the
    invalid samples span −5.6 / +10.9 σ_LSF(jump) strict, and −5.6 / +7.5
    padded.
    """
    source, flux = stitched_forest(layout, jumps)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    rng = np.random.default_rng(5)
    edges = (1 + z) * np.cumsum(np.r_[4965.0, rng.uniform(0.3, 0.9, 160)])
    samples = np.sort(rng.uniform(edges[0], edges[-1], 160))
    plan = StitchedPlan(source, Samples(samples), 0.0, LSF(sigma_lambda=lsf), z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(flux), lambda nu, i: jnp.ones(nu.size), z))
    check_jumps(out, plan, jumps)
    assert np.max(np.abs(out - forest_smoothed(samples, z, lsf))[plan.valid]) < 1e-11

    # the invalid samples are one run around the jump, its ends in units of the LSF there
    bad = np.flatnonzero(~plan.valid)
    assert bad.size == bad[-1] - bad[0] + 1
    jump = (1 + z) * JUMP
    ends = (samples[bad[[0, -1]]] - jump) / lsf(np.array([jump]))
    red = (9.5, 12.5) if jumps == "strict" else (6.5, 8.5)
    assert -7 < ends[0] < -4.5 and red[0] < ends[1] < red[1], ends


@pytest.mark.parametrize("jumps", ["strict", "pad"])
@pytest.mark.parametrize("layout, z", [("wavelength", 0.0), ("velocity", 0.3)])
def test_synthetic_forest_kernel_lsf(layout, z, jumps):
    """With a top-hat ⊗ Gaussian LSF, each segment's pixels match the closed form where valid.

    As `test_synthetic_forest`, with the LSF convolved with a top-hat 0.6
    to 1.8 Å wide (`test_direct.tophat_lsf`); each segment's resolution is
    removed from the Gaussian. The zones widen by the top-hat's half-width,
    1–2 pixels here. Measured: ≤ 7.6e-13 where valid.
    """
    source, flux = stitched_forest(layout, jumps)
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    (transfer, reach), width = tophat_lsf(z)
    rng = np.random.default_rng(5)
    edges = (1 + z) * np.cumsum(np.r_[4965.0, rng.uniform(0.3, 0.9, 160)])
    plan = StitchedPlan(source, Pixels(edges), 0.0,
                        LSF(sigma_lambda=lsf, transfer=transfer, reach=reach), z_range=(z, z))
    gaussian = StitchedPlan(source, Pixels(edges), 0.0, LSF(sigma_lambda=lsf), z_range=(z, z))
    assert np.all(gaussian.valid[plan.valid]) and plan.valid.sum() < gaussian.valid.sum()
    out = np.asarray(plan(jnp.asarray(flux), lambda nu, i: jnp.ones(nu.size), z))
    if jumps == "strict":
        assert np.array_equal(np.isnan(out), ~plan.valid)
    truth = pixel_average(lambda lam: forest_tophat(lam, z, lsf, width), edges, n_sub=8)
    assert np.max(np.abs(out - truth)[plan.valid]) < 1e-11



def test_pixel_response():
    """A PRF reaches each segment's plan: G ⊗ top-hat(Δ) is G's pixel average where valid.

    The forest of `test_synthetic_forest` (segment B uniform in λ), an LSF G
    of constant σ = 0.5 Å, pixels 0.45 Å wide, and K the pixel's top-hat
    (`test_direct.test_pixel_response_output_centered`). Validity is decided
    from each whole pixel, widened by the response's reach, K's half-width
    included, so 109 pixels of 133 are valid against the LSF's 110.
    Measured: ≤ 8.3e-13 where valid.
    """
    source, flux = stitched_forest("wavelength")
    edges = 4970.0 + 0.45 * np.arange(134)
    sigma = lambda lam: np.full(np.shape(lam), 0.5)
    response = PRF(sigma_lambda=sigma,
                   transfer=lambda nu, lam: kernels.tophat_transfer(nu, 0.45) * np.ones(lam.shape),
                   reach=0.225)
    plan = StitchedPlan(source, Pixels(edges), 0.0, response)
    lsf_plan = StitchedPlan(source, Pixels(edges), 0.0, LSF(sigma_lambda=sigma))
    assert np.all(lsf_plan.valid[plan.valid]) and 0 < np.sum(~plan.valid) < 30
    out = np.asarray(plan(jnp.asarray(flux), lambda nu, i: jnp.ones(nu.size)))
    assert np.array_equal(np.isnan(out), ~plan.valid)
    assert np.max(np.abs(out - forest_pixels(edges, 0.0, sigma))[plan.valid]) < 1e-11

@pytest.mark.parametrize("layout, z", [("wavelength", 0.0), ("velocity", 0.3)])
def test_synthetic_forest_padded(layout, z):
    """Padded segments give every pixel a value, and change none that strict mode computes.

    The forest of `test_synthetic_forest`. A pixel is valid when its band
    reads only its own segment's samples, so the zone loses the taper:
    −7.3 / +9.0 σ_LSF(jump), against −8.0 / +11.4. Measured: ≤ 7.5e-13 where
    valid, the pixels strict mode leaves NaN included (no padding error
    reaches past the band); 4.9e-14 from strict mode where it is valid; up
    to 2.2e-3 inside the zone.
    """
    lsf = lambda lam: steep_lsf(lam / (1 + z)) * (1 + z)
    rng = np.random.default_rng(5)
    edges = (1 + z) * np.cumsum(np.r_[4965.0, rng.uniform(0.3, 0.9, 160)])
    out = {}
    for jumps in ("strict", "pad"):
        source, flux = stitched_forest(layout, jumps)
        plan = StitchedPlan(source, Pixels(edges), 0.0, LSF(sigma_lambda=lsf), z_range=(z, z))
        out[jumps] = plan, np.asarray(plan(jnp.asarray(flux), lambda nu, i: jnp.ones(nu.size), z))
    (strict, strict_out), (pad, pad_out) = out["strict"], out["pad"]
    assert np.all(np.isfinite(pad_out))
    assert np.max(np.abs(pad_out - forest_pixels(edges, z, lsf))[pad.valid]) < 1e-11
    assert np.max(np.abs(pad_out - strict_out)[strict.valid]) < 1e-12

    # the zone: inside strict mode's, still one run around the jump
    assert np.all(~strict.valid[~pad.valid])
    centers = 0.5 * (edges[1:] + edges[:-1])
    zone = np.flatnonzero(~pad.valid)
    assert zone.size == zone[-1] - zone[0] + 1
    jump = (1 + z) * JUMP
    width = (centers[zone[[0, -1]]] - jump) / lsf(np.array([jump]))
    assert -8 < width[0] < -6.5 and 8 < width[1] < 10, width


def stitched_input(data, jumps="strict"):
    """The stitched input of tests/data as `Stitched` segments, each with its own resolution.

    A segment of constant R has σ_v = c/(2.355 R) (km/s); one of constant
    FWHM in Å has σ_λ = FWHM/2.355 (Å).
    """
    waves = np.split(data["wave"], np.searchsorted(data["wave"], data["seg_lo"][1:]))
    segments = []
    for wave, kind, value in zip(waves, data["seg_kind"], data["seg_value"]):
        match kind:
            case "velocity":
                segments.append(Samples(wave, sigma_v=sigma_from_R(value)))
            case "wavelength":
                segments.append(Samples(wave, sigma_lambda=value / SIGMA_TO_FWHM))
    return Stitched(segments, jumps=jumps)


def inside(edges, wave, z, n):
    """The first and last pixel more than ``n`` input steps (of the end segments) from the edges' ends."""
    lo = edges[0] + n * (wave[1] - wave[0]) * (1 + z)
    hi = edges[-1] - n * (wave[-1] - wave[-2]) * (1 + z)
    keep = np.flatnonzero((edges[:-1] > lo) & (edges[1:] < hi))
    return keep[0], keep[-1] + 1


def check_jumps(out, plan, jumps):
    """Strict plans are NaN exactly where they are not valid; padded ones are finite everywhere."""
    match jumps:
        case "strict":
            assert np.array_equal(np.isnan(out), ~plan.valid)
        case "pad":
            assert np.all(np.isfinite(out))


@pytest.mark.parametrize("jumps", ["strict", "pad"])
@pytest.mark.parametrize("name", ["prism__composite_r3k_like", "miles__composite_mixed_stitch",
                                  "desi__composite_mixed_stitch"])
def test_truths(name, jumps):
    """The stitched truths with an instrument, to 2e-5 of the local flux where valid.

    `composite_r3k_like` is R = 3000 / 500 at 2 px per FWHM, at z = 1.1
    under PRISM; at its red end PRISM's σ_eff is 0.73 of the R = 500
    segment's step, so its handoff is upsampled ×2. `composite_mixed_stitch`
    is R = 10,000 in ln λ, then 1 Å FWHM in λ. As in `test_direct`, the
    truths leave no room for the taper at their ends, so the pixels within
    `TAPER` + 6 input steps of them are dropped. Measured, in both modes:
    1.5e-5 (PRISM), 2.0e-6 (MILES), 2.9e-6 (DESI). The zone spans −8.8 /
    +10.3, −10.2 / +11.9 and −11.4 / +12.5 σ_LSF(jump) strict, and −8.8 /
    +7.3, −7.6 / +7.6 and −7.3 / +6.2 padded.
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    z = truth["z"][0]
    start, stop = inside(truth["edges"], data["wave"], z, TAPER + 6)
    edges = truth["edges"][start:stop + 1]
    plan = StitchedPlan(stitched_input(data, jumps), Pixels(edges), 0.0,
                        LSF(sigma_lambda=truth_lsf(truth)), z_range=(z, z))
    out = np.asarray(plan(jnp.asarray(data["flux"]), lambda nu, i: jnp.ones(nu.size), z))
    check_jumps(out, plan, jumps)
    assert 0 < np.sum(~plan.valid) < 30
    error = np.abs(out / truth["truth"][0, start:stop] - 1)
    assert np.max(error[plan.valid]) < 2e-5



@pytest.mark.parametrize("name", ["prism__composite_r3k_like", "miles__composite_mixed_stitch",
                                  "desi__composite_mixed_stitch"])
def test_whole_input_read_linear(name):
    """Reading each segment as band-limited beats reading the whole input as piecewise-linear.

    The whole lies on no lattice, so a plan can read it only as
    piecewise-linear, which blurs each segment by its own ``h²/6``
    (doc/sampling.md, Stitched inputs). Compared on the pixels more
    than 20 σ_LSF(jump) from the jump, on each side: a `BandedPlan` with
    ``reading="linear"`` over the whole input, given that side's resolution,
    against `StitchedPlan`. Largest relative error, measured: 1.2e-3 against
    1.5e-5 (PRISM, from the R = 500 segment at 2 px per FWHM), 4.4e-4
    against 2.0e-6 (MILES), 1.3e-3 against 2.9e-6 (DESI).
    """
    truth = load_truth(name)
    data = load_input(truth["input"])
    z = truth["z"][0]
    start, stop = inside(truth["edges"], data["wave"], z, TAPER + 6)
    edges = truth["edges"][start:stop + 1]
    expected = truth["truth"][0, start:stop]
    lsf, source = LSF(sigma_lambda=truth_lsf(truth)), stitched_input(data)
    plan = StitchedPlan(source, Pixels(edges), 0.0, lsf, z_range=(z, z))
    error = np.abs(np.asarray(plan(jnp.asarray(data["flux"]), lambda nu, i: jnp.ones(nu.size),
                                   z)) / expected - 1)
    jump = (1 + z) * data["seg_lo"][1]
    far = 20 * lsf.sigma_function()(np.array([jump]))[0]
    centers = 0.5 * (edges[1:] + edges[:-1])
    linear, segments = [], []
    for side, segment in zip((centers < jump - far, centers > jump + far), source.segments):
        pixels = np.flatnonzero(side)
        # the whole input, with that side's resolution
        whole = BandedPlan(replace(segment, wave=data["wave"], reading="linear"),
                           Pixels(edges[pixels[0]:pixels[-1] + 2]), "velocity", 0.0, lsf,
                           z_range=(z, z))
        out = np.asarray(whole(jnp.asarray(data["flux"]), jnp.ones(whole.nu.size), z))
        linear.append(np.max(np.abs(out / expected[side] - 1)))
        segments.append(np.max(error[side]))
    assert max(segments) < 2e-5 and max(linear) > 2e-4 and max(linear) > 50 * max(segments)

@pytest.mark.parametrize("interpolation, upsample", [("linear", 32), ("cubic", 4)])
@pytest.mark.parametrize("jumps", ["strict", "pad"])
def test_no_instrument(jumps, interpolation, upsample):
    """With no instrument, each segment of constant R is one FFT, with its own σ_v,eff.

    `none__composite_r3k_like`: σ_v = 400 km/s, point samples on a 50 km/s
    log grid, given directly. The caller subtracts each segment's resolution
    from σ_v (254.6 km/s for R = 500). Measured where valid: ≤ 1.1e-5
    strict, 1.4e-5 padded; cubic from h/4, 9.8e-6 and 1.4e-5. Padding moves the R = 500 window's blue end,
    which changes its outputs by ≤ 2.6e-6, as far as its red end: the window
    ends' cost with a kernel about one input step wide. The invalid samples
    span −4345 / +9755 km/s strict, 8 σ_v and the taper (16 steps of 50 or
    300 km/s), and −3195 / +3155 km/s padded.
    """
    truth = load_truth("none__composite_r3k_like")
    data = load_input(truth["input"])
    sigma_v = truth["sigma_v"][0]
    reach = 8 * sigma_v
    # the samples more than the taper and the reach from the truth's ends
    w = truth["wave_out"]
    n = TAPER + 6 + int(np.ceil(reach / (CKMS * np.log(w[1] / w[0]))))
    keep = np.flatnonzero((w > w[0] + n * (data["wave"][1] - data["wave"][0]))
                          & (w < w[-1] - n * (data["wave"][-1] - data["wave"][-2])))
    start, stop = keep[0], keep[-1] + 1
    plan = StitchedPlan(stitched_input(data, jumps), Samples(w[start:stop]), reach,
                        interpolation=interpolation, upsample=upsample)
    sigma_in = [sigma_from_R(R) for R in data["seg_value"]]
    out = np.asarray(plan(jnp.asarray(data["flux"]), lambda nu, i: kernels.gaussian_transfer(
        nu, subtract_quadrature(sigma_v, sigma_in[i]))))
    check_jumps(out, plan, jumps)
    assert 0 < np.sum(~plan.valid) < 400
    error = np.abs(out / truth["truth"][0, start:stop] - 1)
    assert np.max(error[plan.valid]) < 2e-5


def small_plan(jumps):
    """A stitched plan (both segments in ln λ) for σ_v up to 30 km/s and z in [0.3, 0.3005]."""
    source, flux = stitched_forest("velocity", jumps, resolution=False)
    edges = 1.3 * np.arange(4980.0, 5020.0, 0.45)
    plan = StitchedPlan(source, Pixels(edges), 8 * 30.0,
                        LSF(sigma_lambda=lambda lam: steep_lsf(lam / 1.3)), z_range=(0.3, 0.3005))
    return plan, jnp.asarray(flux)


@pytest.mark.parametrize("jumps", ["strict", "pad"])
def test_gradients(jumps):
    """Autodiff through every segment, and the padding, matches finite differences for σ_v and z.

    On the valid pixels strict, and on every pixel padded.
    """
    plan, f = small_plan(jumps)
    pixels = plan.valid if jumps == "strict" else np.ones(plan.valid.size, bool)
    gauss = lambda s: lambda nu, i: kernels.gaussian_transfer(nu, s)
    check_grads(lambda s: plan(f, gauss(s), 0.3002)[pixels], (20.0,), order=1)
    check_grads(lambda z: plan(f, gauss(20.0), z)[pixels], (0.3002,), order=1, eps=1e-7)


@pytest.mark.parametrize("jumps", ["strict", "pad"])
def test_jit_and_vmap(jumps):
    """The call compiles and batches over σ_v, NaN in the same places (strict) or nowhere (padded)."""
    plan, f = small_plan(jumps)
    smooth = jax.jit(jax.vmap(
        lambda s: plan(f, lambda nu, i: kernels.gaussian_transfer(nu, s), 0.3002)))
    batch = np.asarray(smooth(jnp.array([5.0, 20.0])))
    assert batch.shape == (2, plan.valid.size)
    for row in batch:
        check_jumps(row, plan, jumps)
    single = plan(f, lambda nu, i: kernels.gaussian_transfer(nu, 20.0), 0.3002)
    assert np.allclose(batch[1], single, equal_nan=True)


def test_strictness():
    """Plans refuse segments off any lattice, kernels or redshifts in λ, and uncovered ends."""
    source, flux = stitched_forest("wavelength", resolution=False)
    edges = Pixels(np.arange(4980.0, 5020.0, 0.45))
    lsf = lambda lam: steep_lsf(lam)
    # segment B is uniform in λ, so it takes no velocity kernel and no redshift
    with pytest.raises(ValueError, match="uniform in λ"):
        StitchedPlan(source, edges, 10.0, LSF(sigma_lambda=lsf))
    with pytest.raises(ValueError, match="uniform in λ"):
        StitchedPlan(source, edges, 0.0, LSF(sigma_lambda=lsf), z_range=(0.0, 0.001))
    # segment B's samples moved off its lattice by up to 0.1 step
    a, b = source.segments
    jitter = replace(b, wave=b.wave + 0.006 * np.random.default_rng(1).uniform(-1, 1, b.size)
                     * (b.wave > JUMP))
    with pytest.raises(ValueError, match="no uniform lattice"):
        StitchedPlan(Stitched([a, jitter]), edges, 0.0, LSF(sigma_lambda=lsf))
    # pixels beyond the input's red end, which padding does not reach
    for jumps in ("strict", "pad"):
        with pytest.raises(ValueError, match="first or last pixel"):
            StitchedPlan(replace(source, jumps=jumps), Pixels(np.arange(4980.0, 5100.0, 0.45)),
                         0.0, LSF(sigma_lambda=lsf))
    with pytest.raises(ValueError, match="jumps"):
        Stitched(source.segments, jumps="blend")
    # the instrument is named: an LSF or a PRF given in λ
    with pytest.raises(TypeError, match="LSF or a PRF"):
        StitchedPlan(source, edges, 0.0, lsf)
    # the output interpolation: not for banded sums on the working grid
    with pytest.raises(ValueError, match="do not apply"):
        StitchedPlan(source, edges, 0.0, LSF(sigma_lambda=lsf), interpolation="linear")
