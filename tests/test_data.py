"""Integrity checks on the C3K-based test data in tests/data."""

import numpy as np
import pytest

from testdata import DATA, load_input, load_truth

INPUTS = sorted(p.stem for p in (DATA / "inputs").glob("*.npz"))
TRUTHS = sorted(p.stem for p in (DATA / "truths").glob("*.npz"))


def test_data_present():
    """The generated data exist (run tests/data/make_test_data.py if not)."""
    assert INPUTS and TRUTHS


def test_file_sizes():
    """No file in tests/data is 1 MB or larger (CLAUDE.md)."""
    big = [p.name for p in DATA.rglob("*") if p.is_file() and p.stat().st_size >= 2**20]
    assert not big


@pytest.mark.parametrize("name", INPUTS)
def test_input(name):
    """Inputs have increasing wavelengths and finite, positive F_λ."""
    data = load_input(name)
    assert np.all(np.diff(data["wave"]) > 0)
    assert np.all(np.isfinite(data["flux"])) and np.all(data["flux"] > 0)


@pytest.mark.parametrize("name", TRUTHS)
def test_truth(name):
    """Truths are finite, converged, and their pixels lie inside the input."""
    truth = load_truth(name)
    assert np.all(np.isfinite(truth["truth"]))
    assert np.max(truth["convergence"]) < 3e-5
    wave = load_input(truth["input"])["wave"]
    lam = truth["wave_out"] if "wave_out" in truth else truth["edges"]
    assert truth["truth"].shape[1] == (len(lam) if "wave_out" in truth else len(lam) - 1)
    for z in truth["z"]:
        assert wave[0] < lam[0] / (1 + z) and lam[-1] / (1 + z) < wave[-1]
