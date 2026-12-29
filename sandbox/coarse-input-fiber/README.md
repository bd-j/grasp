# A model coarser than the kernels' Gaussian part

These scripts test one case: a model whose own resolution is a Gaussian of
σ_in = 4 km/s, observed with a physical broadening σ_v = 2 km/s through a
masked fiber, a fiber image of radius r = 12 km/s clipped by a mask of
half-width a = 8 km/s, blurred by optics of σ_G = 0.1 km/s. All are constant
in velocity unless said otherwise. The question is whether grasp can produce
the observed spectrum from the 4 km/s model, and how well.

The answer is no. grasp removes an input's resolution from the Gaussian part
of the kernels, in quadrature, which is exact for Gaussians and for nothing
else. Here that part is √(σ_v² + σ_G²) = 2.0025 km/s, narrower than the
model's 4 km/s, although the whole LSF has a dispersion of 4.45 km/s. The
mask's transform falls only as `1/ν`, so it keeps the fine structure that
the model's 4 km/s has already removed. The discussion is in
[`doc/lsf_and_prf.md`](../../doc/lsf_and_prf.md) (An input coarser than the
kernels' Gaussian part).

## The setup

The truth is a native C3K cutout from `tests/data`, the Sun's Hα (sparse
lines) or its Ca H&K region (a dense forest), read as band-limited with no
resolution of its own, and smoothed by the full kernel. Models at a
resolution σ_in are made from the same cutout by grasp, as point values on a
ln λ lattice. The outputs are point values every 1 km/s, 25 Å inside each end
of the cutout. Errors are the largest (and rms) difference over the outputs,
relative to the cutout's largest flux, which is about the continuum.

Run each script from any directory, in the `grasp` env:

```text
~/miniforge3/envs/grasp/bin/python sandbox/coarse-input-fiber/fine_vs_coarse.py
```

| Script | What it tests |
| --- | --- |
| [`common.py`](common.py) | the shared setup: the case's widths, the cutouts, the truth, the models |
| [`fine_vs_coarse.py`](fine_vs_coarse.py) | models at 1.5 and 2 km/s (exact); the 4 km/s model and its closest approximations; the error against σ_in and r |
| [`gaussian_part.py`](gaussian_part.py) | the 4 km/s model under a Gaussian part wide enough: a Gaussian LSF, the masked fiber with broader optics, and a Gaussian LSF in λ |
| [`pixelization.py`](pixelization.py) | the 4 km/s model's error after averaging over pixels 1–32 km/s wide |
| [`direct.py`](direct.py) | banded sums (an LSF in λ) in place of the FFT; about 3 minutes, as 0.1 km/s optics need the handoff grid upsampled 16 times |
| [`deconvolve.py`](deconvolve.py) | deconvolving the 4 km/s model toward 2.0025 km/s, as a best case |

## Results

Largest errors, relative to the continuum:

| Model and route | Sun, Hα | Sun, Ca H&K |
| --- | --- | --- |
| σ_in = 1.5 km/s, step 0.75 km/s, exact route | 7.0e-12 | 1.4e-11 |
| σ_in = 2.0 km/s, step 1 km/s, exact route | 4.2e-11 | 1.1e-9 |
| σ_in = 4 km/s, its resolution declared | refused (NaN) | refused (NaN) |
| σ_in = 4 km/s, the mask alone | 3.6e-2 | 7.4e-2 |
| σ_in = 4 km/s, one Gaussian of the target's total σ, 4.88 km/s | 3.7e-2 | 5.9e-2 |
| σ_in = 4 km/s, the mask alone, banded sums (mask constant in Å) | 3.6e-2 | 7.5e-2 |
| σ_in = 4 km/s, deconvolved, float64, best roll-off | 5.3e-6 | 2.0e-5 |
| σ_in = 4 km/s, deconvolved, float32, best roll-off | 4.8e-5 | 1.5e-4 |

- **The error against the model's resolution** (the mask alone, Hα, r = 12 km/s):
  1.6e-3 at σ_in = 2.1 km/s, 8.2e-3 at 2.5, 1.7e-2 at 3.0 and 3.6e-2 at 4.0.
  For r = 10 and 16 km/s, with the same mask, these change by about 5% at
  most.

- **A Gaussian part wide enough makes the 4 km/s model exact.** With
  σ_v = 2 km/s that takes σ_G ≥ √12 = 3.46 km/s, for a Gaussian LSF and for
  the masked fiber alike. At σ_G = 3.0 km/s both are refused. At 3.5 km/s
  the masked fiber gives 2.9e-11 (Hα) and 2.4e-9 (Ca H&K), and the Gaussian
  LSF 1.2e-8 and 2.5e-7. The Gaussian left there is 0.5 km/s, a quarter of
  the model's 2 km/s step, and these largest errors are at the first and
  last outputs. That is the band-limited reading's known error near the
  window's ends under a kernel narrow against the step, under 3.4e-6
  ([`doc/accuracy.md`](../../doc/accuracy.md)). On a 0.5 km/s step it falls
  to 1e-11.

- **In λ (banded sums)** the input's resolution is removed from the
  instrument's Gaussian alone, not from σ_v. A Gaussian LSF of 4.3 or
  4.6 km/s gives the 4 km/s model to 1.0e-6 (Hα) and 2.1e-6 (Ca H&K), with
  the handoff grid upsampled 2 or 3 times. That residual is the difference
  between the model's Gaussian, in ln λ, and the Gaussian in λ that the plan
  removes: the native cutout alone, smoothed both ways, differs by the same
  amount. The masked fiber with 0.1 km/s optics and the model's resolution
  declared is refused. Without the resolution declared, the 2 km/s step is
  refused too, since it would need the handoff grid upsampled 30 times (16
  at most).

- **Pixels** damp the error only once they are as wide as the mask (2a =
  16 km/s): 3.5e-2, 3.5e-2, 3.1e-2, 1.4e-2 and 4.4e-3 on Hα for pixels 2, 4,
  8, 16 and 32 km/s wide, and 7.4e-2 to 1.3e-2 on Ca H&K.

- **Deconvolution** multiplies the model by
  `exp(+2π²ν²(σ_in² − σ_t²))`, a gain of about 3e6 by 0.25 s/km. The best
  results above need a noise-free model that is exactly the cutout smoothed
  by a 4 km/s Gaussian, a roll-off tuned by hand (at 0.25 s/km in float64,
  0.2 in float32) and a reach of 300 km/s. With a reach of 40 km/s the
  deconvolving kernel's slow decay reaches the window's tapered ends, and
  the best is 3.6e-4 (Hα). A real model departs from an exact Gaussian at
  some level, and that departure is amplified by the same gain.
