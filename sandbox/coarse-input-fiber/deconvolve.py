"""Deconvolving the 4 km/s model toward the target's 2.0025 km/s Gaussian.

The only Fourier-space route from a 4 km/s model to the target multiplies
it by ``exp(+2π²ν²(σ_in² − σ_t²))``, σ_t = √(σ_v² + σ_G²), which grows
without bound. Here it is rolled off smoothly, by ``exp(−(ν/ν_c)^16)``,
and applied through a `pixels.PixelPlan` directly (the `Smoother` does not
deconvolve), to a model on a 1 km/s lattice stored as float64 or float32.
The kernel's reach must be long: a deconvolving kernel decays slowly, and
with a short reach the outputs pick up the window's tapered ends.

This is a best case: the model is noise-free, and is exactly the cutout
smoothed by a 4 km/s Gaussian. Any departure from that is amplified by the
same gain.
"""

import jax.numpy as jnp
import numpy as np

from common import A_MASK, CUTOUTS, R_FIBER, S_OPT, S_PHYS, Cutout, fiber
from grasp import Samples, kernels
from grasp.pixels import PixelPlan

S_T = np.hypot(S_PHYS, S_OPT)

for name in CUTOUTS:
    cut = Cutout(name)
    truth = cut.truth(fiber())
    wave4, m4 = cut.model(4.0, 1.0)
    print(f"\n{name}: the 4 km/s model on a 1 km/s lattice, deconvolved")
    for reach in (A_MASK + 32.0, 300.0):
        plan = PixelPlan(Samples(wave4), Samples(cut.out_wave), "velocity", reach)
        nu = plan.nu
        for store in ("float64", "float32"):
            m = jnp.asarray(np.asarray(m4).astype(store).astype(float))
            for nu_c in (0.15, 0.2, 0.25, 0.3, 0.35):
                gain = jnp.exp(2 * np.pi**2 * nu**2 * (4.0**2 - S_T**2) - (nu / nu_c)**16)
                H = kernels.masked_fiber_transfer(nu, R_FIBER, A_MASK) * gain
                print(f"  reach {reach:3.0f} km/s, {store}, roll-off at {nu_c} s/km "
                      f"(largest gain {float(gain.max()):.0e}): {cut.error(plan(m, H), truth)}")
