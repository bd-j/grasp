"""Load the C3K-based test inputs and truths stored in tests/data.

See tests/data/README.md for what the files contain and how they were made.
"""

from pathlib import Path

import numpy as np

__all__ = ["DATA", "log_grid", "load_input", "load_truth"]

DATA = Path(__file__).parent / "data"


def log_grid(ln_wave0, dln_wave, n):
    """Wavelengths uniformly spaced in ln λ.

    Parameters
    ----------
    ln_wave0 : float
        ln of the first wavelength.
    dln_wave : float
        Step in ln λ.
    n : int
        Number of points.

    Returns
    -------
    wave : ndarray of shape ``(n,)``
    """
    return np.exp(ln_wave0 + dln_wave * np.arange(n))


def _load(path):
    """Read an npz file into a dict, unwrapping 0-d arrays to Python scalars."""
    with np.load(path) as d:
        return {k: d[k].item() if d[k].ndim == 0 else d[k] for k in d.files}


def load_input(name):
    """Load a test input spectrum (rest frame).

    Parameters
    ----------
    name : str
        File name in ``tests/data/inputs`` without the ``.npz`` extension.

    Returns
    -------
    data : dict
        Always contains ``wave`` (Å) and ``flux``; uniform-in-ln λ inputs are
        stored compactly and their ``wave`` is rebuilt here.
    """
    data = _load(DATA / "inputs" / f"{name}.npz")
    if "ln_wave0" in data:
        data["wave"] = log_grid(data["ln_wave0"], data["dln_wave"], len(data["flux"]))
    return data


def load_truth(name):
    """Load a truth file.

    Parameters
    ----------
    name : str
        File name in ``tests/data/truths`` without the ``.npz`` extension.

    Returns
    -------
    data : dict
        Pixel ``edges`` (or ``wave_out`` for point samples), the ``truth``
        array of shape ``(n_params, n_pix)``, the parameters for each row, and
        a description of the instrument LSF and the input used.
    """
    return _load(DATA / "truths" / f"{name}.npz")
