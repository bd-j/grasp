"""Banded sums (direct.BandedPlan) in place of the FFT.

The same masked fiber, now constant in Å (its widths in km/s at the
cutout's middle), is applied by banded sums after an FFT pass that applies
σ_v. Against the native truth through the same plan:

1. the 4 km/s model with its resolution declared, and optics of 0.1 km/s:
   refused, since the input's resolution is removed from the instrument's
   Gaussian, which is narrower;
2. the mask alone (the optics' 0.1 km/s, no σ_v, the model's resolution not
   declared): on the model's 2 km/s lattice the plan refuses, as the optics
   would need the handoff grid 30 times finer and it goes to 16 at most; on
   a 1 km/s lattice it gives the same error as the FFT's mask-alone
   approximation (fine_vs_coarse.py), since the sums compute the same
   integral;
3. optics of 4.5 km/s, wide enough: exact, but for the ~1e-6 difference
   between the model's Gaussian, in ln λ, and the one in λ the plan removes
   (gaussian_part.py).

With optics of 0.1 km/s the plan upsamples its handoff grid 15–16 times,
and the mask's quadrature takes about 16 r/σ_G = 1920 nodes.
"""

import time

import numpy as np

import grasp
from common import A_MASK, CUTOUTS, R_FIBER, S_PHYS, Cutout
from grasp import LSF, Samples, Smoother, kernels


def fiber_lambda(sigma_kms, mid, n_nodes):
    """The masked fiber ⊗ G constant in Å, with the widths given in km/s at ``mid`` (Å)."""
    to_aa = mid / grasp.CKMS
    r, a = R_FIBER * to_aa, A_MASK * to_aa
    return LSF(sigma_lambda=sigma_kms * to_aa,
               transfer=lambda nu, lam: kernels.masked_fiber_transfer(nu, r, a, n_nodes),
               reach=lambda lam: np.full(np.shape(lam), a))


for name in CUTOUTS:
    cut = Cutout(name)
    out = Samples(cut.out_wave)
    mid = np.sqrt(cut.wave[0] * cut.wave[-1])
    wave4, m4 = cut.model(4.0, 2.0)
    wave4f, m4f = cut.model(4.0, 1.0)
    print(f"\n{name}: banded sums, the mask constant in Å at {mid:.0f} Å")

    narrow = fiber_lambda(0.1, mid, 2048)
    try:
        Smoother(Samples(wave4, sigma_v=4.0), out, lsf=narrow, bounds=dict(sigma_v=10.0))
    except ValueError as err:
        print(f"  σ_in declared, optics 0.1 km/s: refused: {err}")

    try:
        Smoother(Samples(wave4), out, lsf=narrow)
    except ValueError as err:
        print(f"  the mask alone, optics 0.1 km/s, model step 2 km/s: refused: {err}")

    t0 = time.perf_counter()
    truth = cut.truth(narrow)
    approx = Smoother(Samples(wave4f), out, lsf=narrow)(m4f)
    print(f"  the mask alone, optics 0.1 km/s, model step 1 km/s: {cut.error(approx, truth)} "
          f"(both plans built and called in {time.perf_counter() - t0:.0f} s)")

    wide = fiber_lambda(4.5, mid, 128)
    truth = cut.truth(wide)
    sm = Smoother(Samples(wave4, sigma_v=4.0), out, lsf=wide, bounds=dict(sigma_v=10.0))
    print(f"  σ_in declared, optics 4.5 km/s: {cut.error(sm(m4, sigma_v=S_PHYS), truth)}  "
          f"[{sm.summary().splitlines()[-1].strip()}]")
