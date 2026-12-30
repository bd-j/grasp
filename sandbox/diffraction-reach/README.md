# The reach of kernels with t⁻² wings

These scripts measure what to do with the light beyond the reach of a kernel
whose wings fall as `t⁻²`: sinc² and the projected Airy pattern
(`doc/kernels.md`, Diffraction), and the Lorentzian (Lorentzian and Voigt).
The light beyond a reach R falls only as `1/R`, 0.114 (sinc²), 0.129 (Airy)
or 0.318 (Lorentzian) divided by R/FWHM, so no practical reach holds all of
it. Four ways to handle it were compared:

- **drop:** the profile truncated at R, of area 1 − ε;

- **renorm:** the profile truncated at R and renormalized to unit area, as
  for the Moffat;

- **fold:** the profile periodized at 2R, over one period, normalized. This
  is what `grasp.direct.banded_weights` does with a band-limited K, since it
  inverts K's transfer function with a frequency step of one over the band
  (checked against `banded_weights` to 1.4e-15);

- **FFT whole H:** `grasp.fft.FFTPlan`, which applies the band-limited
  transfer function whole to the outputs ± R, with the straight line through
  the window's ends standing in for the input beyond it, and the ends
  wrapping at the FFT's period. "no wrap" is the same model without the
  wraparound, by direct sums.

The user chose to keep H whole (2026-12-29), for the diffraction kernels,
before the Lorentzian was added: fold in the banded route and FFT whole H in
the FFT route, which is what the plans already did, with no new code. The
Lorentzian, measured after, follows the same rule. The decision and its
reasons are in `doc/kernels.md` (The reach of
kernels with t⁻² wings) and `doc/dev-history.md`.

## The setup

Two composite test spectra from `tests/data`, each read as band-limited on
its ln λ lattice, with kernels constant in velocity:

| input | kernel FWHM | outputs |
| --- | --- | --- |
| `composite_R3k_prism` (h = 20 km/s) | 600 km/s (R = 500) | every sample, 7500–10,000 Å |
| `composite_R10k_nir` (h = 6 km/s) | 150 km/s (R = 2000) | every sample, 12,000–14,500 Å |

The input's own resolution is ignored: every option and the truth see the
same input. The truth is the whole kernel applied to the whole input,
continued beyond its ends by the straight line through them, which a
symmetric kernel of unit area maps to itself; it is the line plus a direct
sum over the residual, exact for a band-limited kernel. Continuing the input
by its end values instead moves the truth by 4e-6 (R = 500) to 1.8e-5
(R = 2000) of the local flux: the light from beyond the input is unknown at
that level. Errors are relative to the local flux, the largest and rms over
the outputs, and the largest after a cubic in ln λ is fitted to the relative
error and removed ("-poly"), as a continuum polynomial in a fit would.

Run from any directory, in the `grasp` env (the scripts import grasp from
this repository's `src`):

```text
~/miniforge3/envs/grasp/bin/python sandbox/diffraction-reach/measure.py
```

| Script | What it does |
| --- | --- |
| [`common.py`](common.py) | the kernels in NumPy and SciPy, the input, and the light beyond a reach |
| [`options.py`](options.py) | the truths and the four options, as convolutions on the lattice |
| [`measure.py`](measure.py) | the table below |

## Results

For sinc² (the projected Airy pattern's are within a factor of 1.6; the
script prints every kernel), the largest error, rms, and largest after the
cubic:

```text
composite_R3k_prism, R = 500
  reach         ε |  drop                     |  renorm                   |  fold                     |  FFT whole H              | no wrap
   3FW   3.64e-02 |  4.1e-02 3.6e-02  5.3e-03 |  5.3e-03 9.5e-04  5.5e-03 |  2.2e-03 6.9e-04  2.0e-03 |  6.7e-04 3.4e-04  1.6e-04 | 7.8e-04
  10FW   1.13e-02 |  1.3e-02 1.1e-02  1.7e-03 |  1.5e-03 4.6e-04  1.7e-03 |  1.2e-03 3.7e-04  4.5e-04 |  7.4e-04 3.5e-04  1.2e-04 | 7.6e-04
  30FW   3.80e-03 |  4.1e-03 3.5e-03  5.4e-04 |  6.1e-04 3.2e-04  5.4e-04 |  4.9e-04 3.0e-04  1.3e-04 |  3.4e-04 2.6e-04  3.8e-05 | 3.4e-04
 100FW   1.14e-03 |  1.0e-03 8.8e-04  1.3e-04 |  3.6e-04 2.7e-04  1.3e-04 |  3.0e-04 2.5e-04  3.8e-05 |  3.1e-04 2.3e-04  3.5e-05 | 3.2e-04
 300FW   3.81e-04 |  1.9e-04 1.5e-04  2.2e-05 |  2.7e-04 2.3e-04  2.2e-05 |  2.5e-04 2.1e-04  3.2e-05 |  2.3e-04 2.0e-04  3.0e-05 | 1.5e-04

composite_R10k_nir, R = 2000
   3FW   3.64e-02 |  3.9e-02 3.6e-02  3.1e-03 |  3.2e-03 5.2e-04  3.2e-03 |  1.9e-03 3.2e-04  1.8e-03 |  2.4e-03 3.3e-04  1.5e-03 | 2.4e-03
  10FW   1.13e-02 |  1.2e-02 1.1e-02  1.0e-03 |  1.1e-03 1.7e-04  1.1e-03 |  3.3e-04 8.7e-05  2.6e-04 |  5.5e-05 3.4e-05  1.9e-05 | 7.2e-05
  30FW   3.80e-03 |  4.1e-03 3.8e-03  3.2e-04 |  3.5e-04 6.9e-05  3.2e-04 |  9.9e-05 4.4e-05  4.3e-05 |  9.0e-05 3.8e-05  1.6e-05 | 5.6e-05
 100FW   1.14e-03 |  1.3e-03 1.2e-03  1.0e-04 |  1.4e-04 4.2e-05  1.0e-04 |  6.0e-05 3.7e-05  5.7e-06 |  5.8e-05 3.2e-05  2.6e-06 | 6.6e-05
 300FW   3.81e-04 |  4.5e-04 4.1e-04  3.5e-05 |  6.7e-05 3.0e-05  3.5e-05 |  3.1e-05 2.5e-05  2.7e-06 |  2.3e-05 1.8e-05  1.5e-06 | 7.7e-06
```

The Lorentzian, at the same FWHM:

```text
composite_R3k_prism, R = 500
  reach         ε |  drop                     |  renorm                   |  fold                     |  FFT whole H              | no wrap
   3FW   1.05e-01 |  1.1e-01 1.0e-01  1.0e-02 |  1.1e-02 2.4e-03  1.2e-02 |  5.9e-03 1.9e-03  5.1e-03 |  1.8e-03 9.6e-04  3.3e-04 | 2.1e-03
  10FW   3.18e-02 |  3.5e-02 3.1e-02  3.4e-03 |  3.7e-03 1.2e-03  3.5e-03 |  3.2e-03 1.0e-03  1.2e-03 |  2.0e-03 9.6e-04  3.0e-04 | 2.1e-03
  30FW   1.06e-02 |  1.1e-02 9.8e-03  1.0e-03 |  1.6e-03 8.9e-04  1.0e-03 |  1.4e-03 8.5e-04  3.7e-04 |  9.2e-04 7.2e-04  7.4e-05 | 9.4e-04
 100FW   3.18e-03 |  2.7e-03 2.4e-03  2.5e-04 |  9.7e-04 7.5e-04  2.5e-04 |  7.9e-04 6.9e-04  7.0e-05 |  8.4e-04 6.3e-04  6.6e-05 | 8.8e-04
 300FW   1.06e-03 |  5.3e-04 4.3e-04  4.4e-05 |  7.5e-04 6.4e-04  4.4e-05 |  6.8e-04 5.9e-04  5.9e-05 |  6.1e-04 5.6e-04  5.7e-05 | 4.1e-04

composite_R10k_nir, R = 2000
   3FW   1.05e-01 |  1.1e-01 1.0e-01  6.3e-03 |  7.1e-03 1.2e-03  7.1e-03 |  4.3e-03 8.9e-04  4.2e-03 |  6.9e-03 9.2e-04  4.4e-03 | 7.0e-03
  10FW   3.18e-02 |  3.4e-02 3.2e-02  2.0e-03 |  2.2e-03 4.0e-04  2.1e-03 |  8.4e-04 2.4e-04  7.0e-04 |  1.5e-04 9.5e-05  3.9e-05 | 1.9e-04
  30FW   1.06e-02 |  1.1e-02 1.1e-02  6.5e-04 |  7.3e-04 1.7e-04  6.6e-04 |  2.7e-04 1.2e-04  1.1e-04 |  2.3e-04 1.1e-04  2.3e-05 | 1.5e-04
 100FW   3.18e-03 |  3.5e-03 3.3e-03  1.9e-04 |  3.2e-04 1.1e-04  1.9e-04 |  1.6e-04 1.0e-04  1.6e-05 |  1.6e-04 8.9e-05  4.9e-06 | 1.8e-04
 300FW   1.06e-03 |  1.2e-03 1.1e-03  6.7e-05 |  1.6e-04 8.3e-05  6.7e-05 |  8.4e-05 7.0e-05  5.1e-06 |  6.2e-05 5.1e-05  2.8e-06 | 2.1e-05
```

Three things stand out. Drop is renorm times 1 − ε, so the two agree once
the cubic is removed, and drop's raw error is ε itself. The raw errors of
every option stop falling beyond about 30 FWHM: with an infinite variance,
the smoothed value of a curved continuum depends on the spectrum far away,
in proportion to the distance, so the error is set by the continuum's shape
more than by the reach. After the cubic, the errors fall roughly as `1/R`,
and keeping H whole is best from 3 to 100 FWHM in both cases; at 300 FWHM
on the R = 500 spectrum, all are within 1.5 times of each other (for the
Lorentzian too, 4.4–5.9e-5). The Lorentzian ranks the options in the same
order, with errors 1.4–2.9 times the sinc²'s after the cubic, its wings
holding 2.8 times the light. The
wraparound ("no wrap" against "FFT whole H") is a small part of the FFT
route's largest error up to 100 FWHM; at 300 FWHM, removing it would lower
that error by a third (R = 500) and two thirds (R = 2000).
