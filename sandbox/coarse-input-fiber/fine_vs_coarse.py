"""Models fine enough for the target's Gaussian part, and the 4 km/s model.

For each cutout:

1. the quadrature's convergence: the truth with 128 and with 512 nodes;
2. models at σ_in = 1.5 and 2.0 km/s, at most the target's Gaussian part
   √(σ_v² + σ_G²) = 2.0025 km/s, smoothed exactly by the `Smoother`;
3. the 4 km/s model: the `Smoother` refuses it (NaN), and the two closest
   approximations err: the mask alone (the model's 4 km/s Gaussian standing
   in for the target's 2.0025), or one Gaussian of the target's total
   dispersion;
4. the mask-alone error against σ_in, for three fiber radii.

Run from anywhere: ``python sandbox/coarse-input-fiber/fine_vs_coarse.py``.
"""

import numpy as np

from common import A_MASK, CUTOUTS, R_FIBER, S_OPT, S_PHYS, Cutout, fiber
from grasp import LSF, Samples, Smoother, kernels

for name in CUTOUTS:
    cut = Cutout(name)
    out = Samples(cut.out_wave)
    truth = cut.truth(fiber())
    print(f"\n{name}: truth with 128 against 512 quadrature nodes: "
          f"{cut.error(cut.truth(fiber(n_nodes=512)), truth)}")

    print("  models at most the target's Gaussian part, exact route:")
    for sigma_in, step in ((1.5, 0.75), (2.0, 1.0)):
        wave, m = cut.model(sigma_in, step)
        sm = Smoother(Samples(wave, sigma_v=sigma_in), out, lsf=fiber(), bounds=dict(sigma_v=10.0))
        print(f"    σ_in = {sigma_in} km/s, step {step} km/s: {cut.error(sm(m, sigma_v=S_PHYS), truth)}")

    print("  the 4 km/s model, step 2 km/s:")
    wave4, m4 = cut.model(4.0, 2.0)
    sm = Smoother(Samples(wave4, sigma_v=4.0), out, lsf=fiber(), bounds=dict(sigma_v=10.0))
    print(f"    σ_in declared: every output NaN: {bool(np.all(np.isnan(sm(m4, sigma_v=S_PHYS))))}")
    sm = Smoother(Samples(wave4), out, lsf=fiber(0.0))
    print(f"    the mask alone: {cut.error(sm(m4), truth)}")
    # the mask's own dispersion, and the target's total
    t = np.linspace(-A_MASK, A_MASK, 400_001)
    k = np.asarray(kernels.masked_fiber_profile(t, R_FIBER, A_MASK))
    s_total = np.sqrt(np.trapezoid(t**2 * k, t) + S_PHYS**2 + S_OPT**2)
    sm = Smoother(Samples(wave4, sigma_v=4.0), out, lsf=LSF(sigma_v=s_total))
    print(f"    one Gaussian of the target's total σ, {s_total:.3f} km/s: {cut.error(sm(m4), truth)}")

    print("  the mask alone, against σ_in and the fiber radius r (a = 8 km/s):")
    for radius in (10.0, 12.0, 16.0):
        truth_r = cut.truth(fiber(radius=radius))
        row = []
        for sigma_in in (2.1, 2.5, 3.0, 4.0):
            wave, m = cut.model(sigma_in, sigma_in / 2)
            approx = Smoother(Samples(wave), out, lsf=fiber(0.0, radius=radius))(m)
            row.append(f"{sigma_in}: {np.max(np.abs(np.asarray(approx) - truth_r)) / cut.cont:.1e}")
        print(f"    r = {radius:4.1f} km/s, largest error at σ_in = " + ", ".join(row))
