"""Smoke tests for the package skeleton and test configuration."""

import jax.numpy as jnp

import grasp


def test_import():
    """The package imports and declares its public API: the Smoother, its description objects and constants."""
    assert sorted(grasp.__all__) == ["CKMS", "LSF", "PRF", "Pixels", "SIGMA_TO_FWHM", "Samples",
                                     "Smoother", "Stitched", "sigma_from_R"]
    assert all(hasattr(grasp, name) for name in grasp.__all__)


def test_x64_enabled():
    """conftest.py turns on float64, which every numerical test relies on."""
    assert jnp.zeros(1).dtype == jnp.float64
