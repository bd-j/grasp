"""Tests for the description objects (PLAN.md D1, D2): Samples, Pixels, Stitched, LSF and PRF.

What each accepts and refuses, what it derives (the plans' reading names,
the input's resolution as a table), and that an output refuses an input's
attributes.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import grasp
from grasp import LSF, PRF, Pixels, Samples, Stitched, kernels
from grasp.resolution import CKMS

WAVE = np.linspace(5000.0, 5100.0, 101)


def test_samples():
    """Point values: the reading defaults to band-limited; the resolution in one unit."""
    s = Samples(WAVE)
    assert s.plan_reading == "bandlimited" and s.size == 101 and s.span == (5000.0, 5100.0)
    assert Samples(WAVE, reading="cubic").plan_reading == "cubic"
    assert Samples(list(WAVE)).wave.dtype == float
    with pytest.raises(ValueError, match="reading"):
        Samples(WAVE, reading="constant")
    with pytest.raises(ValueError, match="increasing"):
        Samples(WAVE[::-1])
    with pytest.raises(ValueError, match="increasing"):
        Samples(np.r_[WAVE, np.nan])
    with pytest.raises(ValueError, match="at most one"):
        Samples(WAVE, sigma_v=10.0, sigma_lambda=0.2)
    with pytest.raises(ValueError, match="sigma_v"):
        Samples(WAVE, sigma_v=-1.0)
    with pytest.raises(ValueError, match="sigma_lambda"):
        Samples(WAVE, sigma_lambda=0.0)
    with pytest.raises(ValueError, match="sigma_lambda"):
        Samples(WAVE, sigma_lambda=(WAVE, np.ones(3)))


def test_pixels():
    """Pixel averages: flat by default, band-limited on request; centers in λ."""
    p = Pixels(WAVE)
    assert p.plan_reading == "constant" and p.size == 100
    assert np.allclose(p.centers, WAVE[:-1] + 0.5)
    assert Pixels(WAVE, reading="bandlimited").plan_reading == "bandlimited-average"
    with pytest.raises(ValueError, match="reading"):
        Pixels(WAVE, reading="linear")
    with pytest.raises(ValueError, match="at least 2"):
        Pixels(WAVE[:1])


def test_outputs_refuse_input_attributes():
    """An output takes no reading and no resolution."""
    Samples(WAVE).check_output()
    Pixels(WAVE).check_output()
    with pytest.raises(ValueError, match="no reading"):
        Samples(WAVE, reading="linear").check_output()
    with pytest.raises(ValueError, match="no resolution"):
        Pixels(WAVE, sigma_v=5.0).check_output()


def test_resolution_table():
    """The input's resolution as a rest-frame table of dispersions in Å.

    A dispersion in velocity is λ σ_v / c, linear in λ, so the two-point
    table is exact under linear interpolation; it spans half to twice the
    range asked for. A constant in Å is constant; a table is passed through.
    """
    lam = np.array([3000.0, 7000.0])
    wave, sigma = Samples(WAVE, sigma_v=30.0).resolution_table((4000.0, 6000.0))
    assert wave[0] == 2000.0 and wave[1] == 12000.0
    assert np.allclose(np.interp(lam, wave, sigma), lam * 30.0 / CKMS, rtol=1e-14)
    wave, sigma = Pixels(WAVE, sigma_lambda=0.4).resolution_table((4000.0, 6000.0))
    assert np.all(sigma == 0.4)
    table = (np.array([4000.0, 8000.0]), np.array([0.3, 0.5]))
    wave, sigma = Samples(WAVE, sigma_lambda=table).resolution_table((4000.0, 6000.0))
    assert np.array_equal(wave, table[0]) and np.array_equal(sigma, table[1])
    assert Samples(WAVE).resolution_table((4000.0, 6000.0)) is None


def test_stitched():
    """Segments in increasing wavelength, two or more, each its own Samples."""
    a, b = Samples(WAVE[:50], sigma_v=10.0), Samples(WAVE[50:], sigma_lambda=0.3)
    st = Stitched([a, b])
    assert st.jumps == "strict" and st.size == 101 and st.span == (5000.0, 5100.0)
    assert np.array_equal(st.wave, WAVE) and np.array_equal(st.breaks, [WAVE[50]])
    assert isinstance(st.segments, tuple)
    with pytest.raises(ValueError, match="two or more"):
        Stitched([a])
    with pytest.raises(ValueError, match="two or more"):
        Stitched([a, Pixels(WAVE[50:])])
    with pytest.raises(ValueError, match="increasing"):
        Stitched([b, a])
    with pytest.raises(ValueError, match="jumps"):
        Stitched([a, b], jumps="nan")


def test_lsf():
    """An LSF: exactly one of sigma_v and sigma_lambda; a kernel needs both its transfer and reach."""
    v = LSF(sigma_v=12.0)
    assert v.in_velocity
    lam = LSF(sigma_lambda=0.5)
    assert not lam.in_velocity and np.all(lam.sigma_function()(WAVE) == 0.5)
    table = LSF(sigma_lambda=(np.array([5000.0, 6000.0]), np.array([0.5, 0.7])))
    assert np.isclose(table.sigma_function()(5500.0), 0.6)
    assert LSF(sigma_lambda=lambda w: w / 1e4).sigma_function()(5000.0) == 0.5
    LSF(sigma_v=0.0, transfer=lambda nu: kernels.tophat_transfer(nu, 10.0), reach=5.0)
    with pytest.raises(ValueError, match="exactly one"):
        LSF()
    with pytest.raises(ValueError, match="exactly one"):
        LSF(sigma_v=10.0, sigma_lambda=0.5)
    with pytest.raises(ValueError, match="needs a kernel"):
        LSF(sigma_v=0.0)
    with pytest.raises(ValueError, match="single convention"):
        LSF(sigma_v=10.0, centered="input")
    with pytest.raises(ValueError, match="transfer and its reach"):
        LSF(sigma_lambda=0.5, transfer=lambda nu, lam: 1.0)
    with pytest.raises(ValueError, match="positive"):
        LSF(sigma_lambda=0.0)
    with pytest.raises(ValueError, match="centered"):
        LSF(sigma_lambda=0.5, centered="middle")


def test_prf():
    """A PRF is in λ, and from a table splits off its Gaussian factor."""
    prf = PRF(sigma_lambda=0.3, centered="input")
    assert not prf.in_velocity and prf.centered == "input"
    with pytest.raises(ValueError, match="sigma_lambda"):
        PRF(sigma_lambda=None)
    # a table of a Gaussian of σ = 0.5 Å: its K ⊗ G is the table's transform
    t = np.arange(-4.0, 4.0001, 0.1)
    k = np.exp(-0.5 * (t / 0.5)**2)
    for cls in (LSF, PRF):
        profile = cls.from_table(t, k, sigma=0.2)
        assert isinstance(profile, cls) and profile.sigma_lambda == 0.2
        nu = np.linspace(0, 1.5, 7)[None, :]
        H = profile.transfer(nu, np.array([[5000.0]])) * np.asarray(kernels.gaussian_transfer(nu, 0.2))
        assert np.allclose(H, np.asarray(kernels.gaussian_transfer(nu, 0.5)), atol=1e-12)
        assert profile.reach(np.array([5000.0]))[0] == pytest.approx(4.1)
    with pytest.raises(ValueError, match="uniformly spaced"):
        PRF.from_table(t[::-1], k, sigma=0.2)


def test_top_level_exports():
    """The public names, importable from grasp."""
    assert set(grasp.__all__) == {"CKMS", "LSF", "PRF", "Pixels", "SIGMA_TO_FWHM", "Samples",
                                  "Smoother", "Stitched", "sigma_from_R"}
    assert np.isclose(grasp.sigma_from_R(3000.0), CKMS / (3000.0 * grasp.SIGMA_TO_FWHM))
    assert jnp.asarray(1.0).dtype == jnp.float64
