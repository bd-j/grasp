"""Does averaging over pixels hide the 4 km/s model's error?

A pixel is a top-hat, whose transform falls as 1/ν, with no Gaussian
factor, so it does not change what the model must contain. It does damp the
frequencies where the error lies, by sinc(νΔ) for pixels Δ wide. For each
cutout and pixel width (one width in velocity, so the pixels are fused into
the kernels' product), the mask-alone approximation from the 4 km/s model
against the native truth averaged over the same pixels.
"""

import numpy as np

import grasp
from common import CUTOUTS, Cutout, fiber
from grasp import Pixels, Samples, Smoother

for name in CUTOUTS:
    cut = Cutout(name)
    wave4, m4 = cut.model(4.0, 2.0)
    print(f"\n{name}: the mask alone, from the 4 km/s model")
    for width in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        lo, hi = cut.out_wave[0], cut.out_wave[-1]
        edges = Pixels(np.exp(np.arange(np.log(lo), np.log(hi), width / grasp.CKMS)))
        truth = cut.truth(fiber(), target=edges)
        approx = Smoother(Samples(wave4), edges, lsf=fiber(0.0))(m4)
        print(f"  pixels {width:4.0f} km/s wide: {cut.error(approx, truth)}")
