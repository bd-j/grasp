# Spectral smoothing

The goal here is to collect several methods for smoothing stellar and galaxy
spectra. The inputs to this are a wavelength vector, a flux vector of the same
size, and a 'resolution' which specifies the kernel to use and can be supplied
in one of several ways.  These will replace sedpy, but the API and behavior does
not have to match exactly, especially where sedpy is wrong or suboptimal.

These methods should be differentiable using JAX. They should include:

* smoothing in velocity space with a constant kernel
* smoothing in wavelength space with a constant kernel
* smoothing with a wavelength dependent kernel
* pixelization (for undersampled spectra)
* redshift

The methods might include:

* FFT based convolution, with padding and analytic kernels in the Fourier space
* direct convolution (e.g. `np.conv`)
* resampling onto irregular wavelength/velocity grids (for variable kernels)
* interpolated CDFs (for pixelization)

Kernels should include:

* Gaussians in wavelength or velocity space
* Sinc/tophat for pixelization
* Rotational broadening kernels
* Macroturbulence
* Fiber appropriate kernels, including masked fibers

The kernel parameters are variables that should enter the derivative graph.

We should use intelligent combination of kernels *before* convolution, to
minimize the number of convolutions and keep the graph as clean as possible.
Another enhancement would be automatic choice of the most efficient method for
the size of the spectrum and the kernel, and possibly some kind of estimate of
the error induced by the chosen algorithm or kernel size.

*In general, different methods or approaches should be preserved as
user-selectable options, with recommended defaults.*

## Testing

There should be several realistic test cases identified, where different methods
can be validated and benchmarked against each other.  We should check the case
of rapidly varying spectra, undersampled output spectra, and guard against the
wrapping of the FFT, and Gibbs ringing.  The tests should include isolated and
forests of absorption and emission lines.  The tests should include several
kinds of output; pixelized,  Correctness can be verified using highly
oversampled versions.

## Assumptions

We should clearly differentiate between the line-spread function (LSF) and the
pixel response function (PRF), by analogy with imaging PSF and PRF (input and
output centered computations)

Input flux spectra are assumed to be noiseless models.  Output spectra may be
noiseless models at a lower resolution, models incorporating instrumental
line-spread function, or predictions for 1D pixelized spectra as they would be
measured from a detector. Several interpretations of the spectrum between the
samples should be explicit and selectable for both input and output.

1. Band-limited
2. Cubic spline
3. Linear interpolation
4. Pixel Average (lambda - dlamba/2, lambda + dlambda/2)

## Documentation

We should have general documentation for a number of key concepts used
throughout and use a common terminology legible to astronomers.

* Conventions and definitions:
  Resolving power, dispersion, resolution, sampling rate, undersampled,
  aliasing, transfer function, kernel, line-spread function, taper, warp,
  lattice, 'reading', reach

* Describe the different sampling rates and assumptions for what happens between the samples.

* Describe pixelization, the difference between the LSF and the PRF

We should have usage documantation describes how to call the smoothing
functionality for a variety of common input and output cases (irregularly
sampled input, off lattice input, different input resolutions)


## Package

The package is imported as `grasp` and distributed as `grasp-spec`. Its
public interface describes the input and the output with `grasp.Samples`
(point values) or `grasp.Pixels` (pixel averages), each with an explicit
reading of what lies between the values, a stitched input with
`grasp.Stitched`, and the instrument with a `grasp.LSF` or a `grasp.PRF`; a
`grasp.Smoother`, built once from them, smooths, differentiably:

```python
import jax
jax.config.update("jax_enable_x64", True)
from grasp import LSF, Pixels, Samples, Smoother, sigma_from_R

smoother = Smoother(Samples(wave_rest, sigma_v=sigma_from_R(10_000)), Pixels(edges_obs),
                    lsf=LSF(sigma_lambda=sigma_of_lambda), bounds=dict(sigma_v=500.0, z=(0.0, 1.0)))
flux_obs = smoother(flux_rest, sigma_v=150.0, z=0.4)
print(smoother.summary())
```

The manual is in [doc/](doc/README.md), starting with
[doc/overview.md](doc/overview.md); [PLAN.md](PLAN.md) is the implementation
plan.
