"""Working-grid helpers: the lattice that an input's samples lie on."""

import numpy as np
import pytest

from grasp.grids import LATTICE_TOL, lattice
from grasp.resolution import CKMS

# SYNTHE's grid: uniform in ln λ with ratio 1 + 1/300,000, near Ca H&K
WAVE = 3900.0 * (1 + 1 / 300_000) ** np.arange(5000)
H = CKMS * np.log1p(1 / 300_000)


def test_uniform_input_is_its_own_lattice():
    """An exactly uniform input lies on a lattice that starts on its first sample."""
    x = CKMS * np.log(WAVE)
    origin, step = lattice(x)
    # the input's own rounding (from the power and the log) is ~1e-9 h
    assert origin == pytest.approx(x[0], abs=1e-9 * H)
    assert step == pytest.approx(H, rel=1e-9)


def test_rounded_wavelengths_lie_on_a_lattice():
    """Wavelengths rounded to 1e-4 Å, as native C3K stores them, lie within 0.004 h of the lattice."""
    x = CKMS * np.log(np.round(WAVE, 4))
    origin, step = lattice(x)
    assert step == pytest.approx(H, rel=1e-6)
    offsets = np.abs(x - origin - step * np.arange(x.size))
    assert 0.003 * H < offsets.max() < 0.0045 * H


@pytest.mark.parametrize("case", ["wandering", "stitched", "rounded too coarsely"])
def test_inputs_off_any_lattice(case):
    """Spacings that wander, a jump in spacing, or rounding beyond LATTICE_TOL: no lattice."""
    rng = np.random.default_rng(1)
    match case:
        case "wandering":
            # spacings varying by 1% at random drift ~0.45 h from any lattice
            x = np.cumsum(1.0 + 0.01 * rng.uniform(-1, 1, 6000))
        case "stitched":
            x = np.concatenate([np.arange(1000.0), 1000.0 + 3 * np.arange(500.0)])
        case "rounded too coarsely":
            # 1e-3 Å rounding at 3900 Å leaves samples up to 0.04 h off the lattice
            x = CKMS * np.log(np.round(WAVE, 3))
            assert 0.04 * H > LATTICE_TOL * H
    assert lattice(x) is None
