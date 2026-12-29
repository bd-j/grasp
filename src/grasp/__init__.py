"""grasp - differentiable smoothing of stellar and galaxy model spectra with JAX.

The public interface describes the input and the output with `Samples`
(point values) or `Pixels` (pixel averages), a stitched input with
`Stitched`, and the instrument with an `LSF` or a `PRF`; a `Smoother`, built
once from them and called many times, smooths. The plans underneath are in
`grasp.fft`, `grasp.pixels`, `grasp.direct` and `grasp.stitched`, and the
kernels in `grasp.kernels`. See ``doc/`` for the manual.
"""

from grasp.instrument import LSF, PRF
from grasp.resolution import CKMS, SIGMA_TO_FWHM, sigma_from_R
from grasp.sampling import Pixels, Samples, Stitched
from grasp.smoother import Smoother

__all__ = ["CKMS", "LSF", "PRF", "Pixels", "SIGMA_TO_FWHM", "Samples", "Smoother", "Stitched",
           "sigma_from_R"]
