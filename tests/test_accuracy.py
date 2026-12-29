"""Tests for grasp.accuracy and `Smoother.accuracy`: a-priori bounds on a plan's errors.

The bounds must hold, and be close: each is checked against the error
measured on the feature it is quoted for (a one-sample dip, or Gaussian
lines of the input's own resolution), against the reference or a closed
form.
"""

import numpy as np
import pytest

from grasp import accuracy, reference
from grasp.direct import KNOT_MARGIN
from grasp.instrument import LSF
from grasp.resolution import CKMS, SIGMA_TO_FWHM
from grasp.sampling import Samples
from grasp.smoother import Smoother
from analytic import gaussian_line_gaussian

# a lattice in ln λ with h = 1 km/s, and a one-sample dip of unit depth in it
N = 2000
X = CKMS * np.log(5000.0) + np.arange(N, dtype=float)
WAVE = np.exp(X / CKMS)
DIP = np.where(np.arange(N) == 1000, 0.0, 1.0)
# outputs around the dip, off the samples
X_OUT = X[1000] + 0.123 + np.linspace(-40.0, 40.0, 801)
# outputs from knots: an LSF in λ of σ ≈ 13 samples, and separated lines of unit
# depth, the first 5 samples from the first output (sample 300)
KNOT_LSF = LSF(sigma_lambda=12.0 * 5500.0 / CKMS)
KNOT_LINES = X[305] + 110.0 * np.arange(13) + 0.37


def test_interpolation_error_sums_the_aliases():
    """``2 (1 − T)`` is the baseband loss plus every alias, as the images of an interpolant sum to 1."""
    x = np.linspace(0, 0.5, 11)
    T = np.sinc(x)**4 / (2 / 3 + np.cos(2 * np.pi * x) / 3)
    aliases = sum(np.sinc(x + k)**4 / (2 / 3 + np.cos(2 * np.pi * (x + k)) / 3)
                  for k in range(-2000, 2001) if k != 0)
    assert np.allclose(accuracy.interpolation_error(x, "cubic"), 1 - T + aliases, atol=1e-12)


@pytest.mark.parametrize("sigma", [0.0, 0.3, 0.999, 1.0, 2.5])
def test_line_transform(sigma):
    """The values' transform of a sampled line, either way of summing it, against a direct sum."""
    h, nu = 1.0, np.linspace(0, 3, 61)
    j = np.arange(-60, 61)
    values = np.exp(-0.5 * (j * h / sigma)**2) if sigma > 0 else (j == 0).astype(float)
    direct = h * np.sum(values * np.cos(2 * np.pi * nu[:, None] * j * h), axis=1)
    assert np.allclose(accuracy.line_transform(nu, h, sigma), direct, atol=1e-13)


@pytest.mark.parametrize("params, kernel, width, shape", [
    (dict(sigma_v=0.5), "gaussian", 0.5, {}),
    (dict(sigma_v=1.0), "gaussian", 1.0, {}),
    (dict(vsini=2.5, epsilon=0.6), "rotation", 2.5, dict(epsilon=0.6)),
    (dict(zeta=2.5), "macroturbulence", 2.5, {}),
])
def test_bounds_hold_on_a_dip(params, kernel, width, shape):
    """On a one-sample dip read as straight lines, the bound holds, within 2 times the error.

    The cut-off and the cubic from h/4 together, against the reference.
    Measured (error, bound): 1.0e-4, 1.1e-4 (σ_v = 0.5 km/s = 0.5 sample);
    8.0e-6, 9.2e-6 (σ_v = 1); 9.8e-5, 1.5e-4 (rotation, 2.5); 1.0e-4,
    1.8e-4 (macroturbulence, 2.5).
    """
    names = {"sigma_v", "vsini", "zeta"} & set(params)
    sm = Smoother(Samples(WAVE, reading="linear"), Samples(np.exp(X_OUT / CKMS)),
                  bounds={name: 10.0 for name in names})
    out = np.asarray(sm(DIP, **params))
    truth = reference.convolve(X / CKMS, DIP, X_OUT / CKMS, kernel, width / CKMS, **shape)
    error = np.max(np.abs(out - truth))
    bound = sm.accuracy(**params)
    assert bound["reference"].startswith("a single value one sample wide (h = 1 km/s)")
    assert error <= bound["total"] <= 2 * error


@pytest.mark.parametrize("upsample", [2, 4, 8])
def test_bounds_hold_on_lines(upsample):
    """On lines of the input's own resolution, the cubic from h/X is bounded within 1.5 times.

    Separated lines of unit depth, 3 samples per FWHM, at random phases
    within a sample, read as band-limited and smoothed by 1 sample more,
    evaluated by the cubic from h/X, against the exact evaluation (the
    closed form would add the reading's own error, about 2e-6 here). The
    input's resolution sets the reference line. The bound is per line: the
    errors of overlapping lines add, in proportion to their depths.
    Measured (error, bound): 6.2e-5, 6.7e-5 (h/2); 3.6e-6, 3.8e-6 (h/4);
    2.2e-7, 2.3e-7 (h/8).
    """
    rng = np.random.default_rng(3)
    sigma_in = 3 / SIGMA_TO_FWHM
    centers = X[100] + 20.0 * np.arange(90) + rng.uniform(0, 1, 90)
    sigma_t = np.hypot(sigma_in, 1.0)

    def lines(x, sigma_k):
        return 1 + sum(gaussian_line_gaussian(x, c, sigma_in, 1.0, sigma_k) - 1 for c in centers)

    x_out = np.sort(X[200] + rng.uniform(0, N - 400, 3000))
    source, target = Samples(WAVE, sigma_v=sigma_in), Samples(np.exp(x_out / CKMS))
    sm = Smoother(source, target, bounds=dict(sigma_v=10.0), interpolation="cubic",
                  upsample=upsample)
    exact = Smoother(source, target, bounds=dict(sigma_v=10.0))
    flux = lines(X, 0.0)
    error = np.max(np.abs(np.asarray(sm(flux, sigma_v=sigma_t))
                          - np.asarray(exact(flux, sigma_v=sigma_t))))
    bound = sm.accuracy(sigma_v=sigma_t)
    assert bound["reference"].startswith("a Gaussian line of the input's own resolution")
    assert bound["cutoff"] == 0.0
    assert error <= bound["total"] <= 1.5 * error


@pytest.mark.parametrize("knots_per_sigma", [2, 4, 8])
def test_bounds_hold_on_knots(knots_per_sigma):
    """Under an LSF in λ, outputs interpolated from knots are bounded within 1.5 times, ends included.

    One output per input sample under an LSF of σ ≈ 13 samples; separated
    band-limited lines of unit depth, 3 samples per FWHM, the first 5
    samples from the first output; against every output summed itself. The
    knots reach `KNOT_MARGIN` intervals past the end outputs. Measured
    (error, bound): 6.4e-5, 6.7e-5 (2 knots per σ); 3.1e-6, 3.4e-6 (4);
    1.9e-7, 2.0e-7 (8). With the knots ending at the end outputs, the
    errors there were 6.6–9.4 times the interior's.
    """
    sigma_in = 3 / SIGMA_TO_FWHM
    flux = 1 + sum(gaussian_line_gaussian(X, c, sigma_in, 1.0, 0.0) - 1 for c in KNOT_LINES)
    out = Samples(WAVE[300:1700])
    knots = Smoother(Samples(WAVE, sigma_v=sigma_in), out, lsf=KNOT_LSF,
                     knots_per_sigma=knots_per_sigma)
    every = Smoother(Samples(WAVE, sigma_v=sigma_in), out, lsf=KNOT_LSF, knots_per_sigma=None)
    assert np.allclose(knots.plan.knot_margins, KNOT_MARGIN, rtol=0.01)
    error = np.max(np.abs(np.asarray(knots(flux)) - np.asarray(every(flux))))
    bound = knots.accuracy()["output"]
    assert error <= bound <= 1.5 * error
    assert "the knots reach only" not in knots.summary()


def test_knots_short_of_their_margin():
    """Where the input does not reach past the outputs, the knots stop short, and say so.

    The first output 130 samples into the input leaves room for 0.28 knot
    intervals at 2 per σ below it (its band needs 8σ, about 106 samples,
    and the taper 16), and the full margin above. It was accepted before
    the knots reached past the outputs, and still is.
    """
    sigma_in = 3 / SIGMA_TO_FWHM
    sm = Smoother(Samples(WAVE, sigma_v=sigma_in), Samples(WAVE[130:1700]), lsf=KNOT_LSF,
                  knots_per_sigma=2)
    low, high = sm.plan.knot_margins
    assert 0 < low < 1 and high == pytest.approx(KNOT_MARGIN, rel=0.01)
    assert "the knots reach only 0.28 of their 4 intervals" in sm.summary()


def test_worst_case():
    """By default σ_v is the smallest the bounds allow, and the band-limited reading errs only by the exact evaluation."""
    target = Samples(np.exp(X_OUT / CKMS))
    sm = Smoother(Samples(WAVE, sigma_v=10.0), target, bounds=dict(sigma_v=100.0, vsini=50.0))
    bound = sm.accuracy()
    # the Gaussian must be at least the input's resolution; nothing else is applied
    assert bound["params"] == dict(sigma_v=10.0)
    assert bound["cutoff"] == 0.0 and bound["output"] == accuracy.KAISER_BESSEL_ERROR
    assert bound["reading"] == 0.0 and bound["samples"] > 0
    # an LSF in velocity supplies part of it
    with_lsf = Smoother(Samples(WAVE, sigma_v=10.0), target, bounds=dict(sigma_v=100.0),
                        lsf=LSF(sigma_v=6.0))
    assert with_lsf.accuracy()["params"]["sigma_v"] == pytest.approx(8.0)
    # wider kernels only lower the bounds
    linear = Smoother(Samples(WAVE, reading="linear"), target, bounds=dict(sigma_v=100.0))
    assert linear.accuracy()["total"] > linear.accuracy(sigma_v=2.0)["total"]
    assert "Accuracy (a-priori bounds" in linear.summary()


def test_strictness():
    """Parameters must be ones the Smoother takes, within their bounds."""
    sm = Smoother(Samples(WAVE, sigma_v=10.0), Samples(np.exp(X_OUT / CKMS)),
                  bounds=dict(sigma_v=100.0, vsini=50.0))
    with pytest.raises(TypeError, match="no bounds for"):
        sm.accuracy(zeta=3.0)
    with pytest.raises(TypeError, match="together"):
        sm.accuracy(vsini=3.0)
    with pytest.raises(ValueError, match="outside"):
        sm.accuracy(sigma_v=5.0)
    with pytest.raises(ValueError, match="outside"):
        sm.accuracy(vsini=60.0, epsilon=0.5)
