"""What the 4 km/s model needs: a Gaussian part of the target at least as broad.

grasp removes an input's resolution σ_in from the Gaussian part of the
kernels in quadrature, which is exact for Gaussians. So the 4 km/s model is
exact whenever that part, √(σ_v² + σ_G²) in velocity, is at least 4 km/s,
whatever else the instrument does, and refused below it. With σ_v = 2 km/s
that takes σ_G ≥ √12 = 3.46 km/s.

For each cutout, the 4 km/s model (step 2 km/s), against the native truth:

1. a Gaussian LSF constant in velocity, of σ_G = 3.0 (refused), 3.5 (the
   Gaussian left is 0.5 km/s, a quarter of the model's step), 4 and 6 km/s;
2. the masked fiber with optics of σ_G = 3.0, 3.5 and 4 km/s;
3. a Gaussian LSF in λ (banded sums), constant in Å, equal to 4.3 and
   4.6 km/s at the cutout's middle (it must exceed 4 km/s across the whole
   cutout): here the input's resolution is removed from the LSF alone (σ_v
   does not count), and the handoff grid is upsampled where the Gaussian
   left spans less than 1.5 of its steps. The ~1e-6 left is the difference
   between the model's Gaussian, in ln λ, and the Gaussian in λ that the
   plan removes: the native cutout alone, smoothed by the two, differs by
   as much (the last line).

The largest errors, at a few 1e-7 when the Gaussian left is 0.5 km/s, are
at the first and last outputs: the band-limited reading's documented error
near the window's ends under a kernel narrow against the model's step,
under 3.4e-6 (doc/accuracy.md). The rms is the interior's.
"""

import numpy as np

from common import CUTOUTS, S_PHYS, Cutout, fiber
import grasp
from grasp import LSF, Samples, Smoother

for name in CUTOUTS:
    cut = Cutout(name)
    out = Samples(cut.out_wave)
    wave4, m4 = cut.model(4.0, 2.0)
    print(f"\n{name}: the 4 km/s model, step 2 km/s")

    for label, make in (("Gaussian LSF", lambda s: LSF(sigma_v=s)), ("masked fiber ⊗ G", fiber)):
        for s_g in ((3.0, 3.5, 4.0, 6.0) if label == "Gaussian LSF" else (3.0, 3.5, 4.0)):
            truth = cut.truth(make(s_g))
            sm = Smoother(Samples(wave4, sigma_v=4.0), out, lsf=make(s_g), bounds=dict(sigma_v=10.0))
            approx = np.asarray(sm(m4, sigma_v=S_PHYS))
            result = "refused (NaN)" if np.all(np.isnan(approx)) else cut.error(approx, truth)
            print(f"  {label}, σ_G = {s_g} km/s (Gaussian part {np.hypot(S_PHYS, s_g):.3f}): {result}")

    mid = np.sqrt(cut.wave[0] * cut.wave[-1])
    for s_kms in (4.3, 4.6):
        lsf = LSF(sigma_lambda=s_kms * mid / grasp.CKMS)
        truth = cut.truth(lsf)
        sm = Smoother(Samples(wave4, sigma_v=4.0), out, lsf=lsf, bounds=dict(sigma_v=10.0))
        method = sm.summary().splitlines()[-1].strip()
        print(f"  Gaussian LSF in λ, {s_kms} km/s at {mid:.0f} Å: "
              f"{cut.error(sm(m4, sigma_v=S_PHYS), truth)}  [{method}]")
    # the native cutout through a 4 km/s Gaussian in ln λ and the rest in λ, against
    # the whole in λ: no model, so this is the two Gaussians' difference alone
    rest = LSF(sigma_lambda=lambda lam: np.sqrt((s_kms * mid)**2 - (4.0 * lam)**2) / grasp.CKMS)
    split = cut.truth(rest, sigma_v=np.hypot(4.0, S_PHYS))
    print(f"  4 km/s in ln λ then the rest in λ, against all in λ, no model: {cut.error(split, truth)}")
