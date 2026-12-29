# C3K: the model spectra behind the tests

grasp's realistic tests, and the examples in [`usage.md`](usage.md), are
built from C3K, a library of synthetic stellar spectra computed with
Kurucz's ATLAS12 model atmospheres and his SYNTHE spectral synthesis code.
How a spectrum should be smoothed depends on how it was made and sampled, so
this page collects what grasp relies on about C3K:

- what the files are;

- how SYNTHE makes a spectrum;

- how the spectra are sampled, and what they contain at high frequencies;

- what that means for smoothing them: which reading to use, how narrow a
  kernel may be, and whether the samples lie on a lattice.

The numbers and the figure are made by
[`notebooks/c3k.ipynb`](notebooks/c3k.ipynb), from the native cutouts in
`tests/data`. The terms are those of [`sampling.md`](sampling.md): `h` is the
sample spacing; frequencies are in cycles per sample, so the Nyquist
frequency is 0.5; `σ_k` is the dispersion of the kernel grasp applies, and
`σ_t` that of the result.

## The files

- **Library:** C3K v2.3, grid `vt10_allfal`:

  - `vt10`: microturbulence ξ = 1.0 km/s;

  - `allfal`: a tuned version of the line list, with adjusted oscillator
    strengths and wavelengths.

- **The file the tests use:** `c3k_v2.3_feh+0.00_afe+0.0.spec.h5`, whose
  path is in [`tests/data/README.md`](../tests/data/README.md).

  - It holds 493 spectra, one per grid point in effective temperature and
    surface gravity, at [Fe/H] = 0 and [α/Fe] = 0.

  - Its datasets are `wavelengths` (Å), `spectra` (F_ν), `continuua`, and
    `parameters` (logt, logg, feh, afe).

  - It covers 3000–25000 Å in 636,080 wavelengths: rounded copies of
    consecutive points of SYNTHE's grid, with none missing (Sampling, below).

- **How the tests use it:** four stars and a composite "galaxy", as native
  cutouts and as inputs smoothed to lower resolution
  ([`tests/data/README.md`](../tests/data/README.md)). The tests need only
  the cutouts, which are stored in `tests/data`; the file itself is read
  only to make them.

## How SYNTHE makes a spectrum

From SYNTHE's source (the Fortran 90 translation of Kurucz's codes in the
`atlas12` repository: `src/synthe.f90`, `src/mod_mklinelist.f90`):

1. **Grid.** The wavelengths are `λ_k = exp(k ln(1 + 1/R))`, in nm, for
   integers k, with `R = resolu = 300,000`. This is uniform in ln λ, with
   step `h = c ln(1 + 1/R) = 0.99931 km/s`.

2. **Line opacity.** For each line in the line list, SYNTHE:

   - rounds the line center to the nearest grid point;

   - skips the line if its opacity at the center is below 1e-3 of the
     continuum opacity (`LINE_CUTOFF`);

   - evaluates the line's Voigt profile at whole grid steps from the center,
     out to 10 Doppler widths, and beyond that a Lorentzian wing falling as
     1/n² in the number of steps n;

   - stops where the profile falls below 1e-3 of the continuum opacity;

   - adds the profile to the opacity at those grid points.

   Hydrogen and a few special lines use their own profile routines, which
   are not described here.

3. **Transfer.** The radiative transfer is solved at each grid point
   separately.

So each sample is the exact value, at that grid point, of a smooth model: no
opacity is averaged over a wavelength bin. The `.spec.h5` files hold
SYNTHE's output on its own grid, without resampling.

## Sampling

| Cutout | spacings | largest distance from a uniform lattice | the most rounding to 1e-4 Å can give |
| --- | --- | --- | --- |
| Sun, K giant and A dwarf, Ca H&K | ±0.77% | 0.0040 h | 0.0039 h |
| Sun, 3750–4350 Å | ±0.78% | 0.0040 h | 0.0040 h |
| Sun and A dwarf, Hα | ±0.45% | 0.0023 h | 0.0023 h |
| M dwarf, 6320–6980 Å | ±0.46% | 0.0024 h | 0.0024 h |
| Sun and K giant, Ca triplet | ±0.35% | 0.0018 h | 0.0018 h |
| Sun and K giant, CO 2.3 µm | ±0.13% | 0.0007 h | 0.0007 h |

*The native cutouts in `tests/data`. Spacings: the largest departure of a
spacing from the cutout's mean. Lattice: the lattice grasp fits to the
samples (`grids.lattice`). Rounding: `c (5e-5 Å) / λ`, at the cutout's
shortest wavelength. All distances in units of h.*

- **The stored wavelengths are rounded to 1e-4 Å.** That moves a sample by
  up to `c (5e-5 Å) / λ` from SYNTHE's lattice (last column), so the
  spacings vary by up to about ±0.8%, most at the shortest wavelengths.

- **Every sample still lies close to a uniform ln λ lattice:** within
  0.004 h in the cutouts, and within 0.0050 h of SYNTHE's own lattice over
  the whole file, the most at its blue end (3010 Å).

- **So grasp finds native C3K on a lattice.** `grids.lattice` takes samples
  within `LATTICE_TOL` = 0.01 h of a fitted lattice to be near it, which
  rounding to 1e-4 Å guarantees down to 1500 Å. The lattice it fits lies
  within 6.9e-5 h of SYNTHE's across each cutout.

- **By default grasp takes the samples to lie on that lattice** (`snap=True`)
  and reads them as band-limited ([`sampling.md`](sampling.md); Snapped, or
  kept where stored, below).

## What the spectra contain

### Line widths

The narrowest features are the Doppler cores of weak lines. Their dispersion
is `σ = b/√2`, with

```text
b² = 2kT/m + ξ²,
```

where `2kT/m` is the squared thermal speed of an atom or molecule of mass `m`
at temperature `T`, k is Boltzmann's constant, and `ξ = 1 km/s` is the
microturbulence. The FWHM in samples, at `T = Teff`:

| Teff (K) | CO | Ca | Fe | TiO | Ba |
| --- | --- | --- | --- | --- | --- |
| 9500 (A dwarf) | 4.29 | 3.70 | 3.26 | 3.11 | 2.44 |
| 5750 (Sun) | 3.50 | 3.07 | 2.74 | 2.63 | 2.17 |
| 4500 (K giant) | 3.19 | 2.82 | 2.55 | 2.46 | 2.07 |
| 3500 (M dwarf) | 2.92 | 2.61 | 2.38 | 2.30 | 1.99 |

Line cores form higher in the atmosphere, where it is cooler, so real cores
can be narrower than this, and saturated cores are sharper than a Doppler
profile. So in cool stars the narrowest lines are sampled at about 2–2.7
samples per FWHM. At 2 samples per FWHM, the band-limited reading of a forest
of Gaussian lines errs by 2.3e-4 of the continuum after a kernel of
`σ_k` = 1 sample, and 1.7e-5 after 1.5 samples
([`notebooks/sampling.ipynb`](notebooks/sampling.ipynb), the data behind
[`sampling.md`](sampling.md), How much the reading matters).

### Content near the Nyquist frequency

![Amplitude spectra of the native C3K cutouts against frequency, with a
Doppler core for comparison](figures/c3k_spectra.png)

*Amplitude spectra of the 11 native cutouts in `tests/data`. For each, a
cubic trend is removed, a Hann window applied, and the FFT taken; the curve
is the median amplitude in bins 0.01 cycles per sample wide, relative to its
median over 0.02–0.05 cycles per sample. The A dwarf's Hα (orange) and the
Sun's CO band (green) are drawn apart from the other nine (blue). Dashed: a
Gaussian Doppler core of σ = 1.16 samples (Fe at 5750 K), on the same
scale.*

| Cutout | amplitude at 0.45–0.5 | from the rounded wavelengths |
| --- | --- | --- |
| Sun, Ca H&K | 1.8e-2 | 3.4e-4 |
| K giant, Ca H&K | 4.0e-2 | 4.2e-4 |
| A dwarf, Ca H&K | 9.8e-3 | 3.4e-4 |
| Sun, 3750–4350 Å | 1.7e-2 | 3.1e-4 |
| Sun, Hα | 1.4e-2 | 2.0e-4 |
| A dwarf, Hα | 1.3e-3 | 1.9e-4 |
| M dwarf, 6320–6980 Å | 1.2e-2 | 2.8e-4 |
| Sun, Ca triplet | 1.2e-2 | 1.2e-4 |
| K giant, Ca triplet | 1.6e-2 | 1.8e-4 |
| Sun, CO 2.3 µm | 2.8e-4 | 5.5e-5 |
| K giant, CO 2.3 µm | 4.8e-3 | 4.3e-5 |
| a Doppler core, σ = 1.16 samples (Fe, 5750 K) | 2.5e-3 | — |

*The median amplitude between 0.45 and 0.5 cycles per sample, on the
figure's scale. Last column: the same for the term `f′ δx` by which each
sample's offset δx from the lattice changes it, f′ being the spectrum's
slope.*

- **The cool-star optical spectra are not band-limited.** They fall to
  about 1e-2 by 0.4 cycles per sample, then stay flat. A band-limited
  spectrum would keep falling, as the Doppler core does. A floor that stops
  falling at the Nyquist frequency is the sign of aliasing. The A dwarf's
  Ca H&K region and the K giant's CO band show the same floor, at 9.8e-3 and
  4.8e-3.

- **The rounded wavelengths do not cause it.** The term `f′ δx` is 30–110
  times smaller in the nine spectra with a floor.

- **The A dwarf's Hα and the Sun's CO band keep falling,** to 1.3e-3 and
  2.8e-4. The A dwarf has few metal lines near Hα at 9500 K, and CO is a
  light molecule, whose lines are broader. In these two the rounding term
  is only 5–7 times smaller than what is left near the Nyquist frequency.

- **The source of the floor is not yet separated.** Candidates are cores
  narrower than the Doppler estimate, saturated cores, and the small steps
  where SYNTHE ends each profile at 1e-3 of the continuum opacity.

### Line positions

Rounding each line center to the grid moves the line by up to ±0.5 km/s
(0.29 km/s rms).

- That is an error in the model itself, not in the sampling, and it is a
  sizeable fraction of a UVES-like LSF of σ = 1.6 km/s.

- It also complicates checking convergence by rerunning SYNTHE at a higher
  `resolu`: the lines would move, unless the line list were first rounded to
  the 300,000 grid.

## What this means for smoothing C3K

### Reading the samples

- **grasp reads native C3K as band-limited by default,** with its samples
  taken to lie on the lattice fitted to them ([`sampling.md`](sampling.md),
  Lattices). SYNTHE computes on a grid uniform in ln(λ/nm), in steps of
  ln(1 + 1/300,000), and the file stores rounded copies of it (Sampling,
  above).

- **The test truths read it the same way** where grasp does: native cutouts
  under LSFs constant in velocity (XSL, UVES), on SYNTHE's exact lattice
  ([`tests/data/README.md`](../tests/data/README.md)). NGSL's Moffat LSF is
  constant in λ, where native C3K lies on no lattice, so its plans and truths
  read it as straight lines.

- **Why.** SYNTHE evaluates a smooth model at each grid point, and straight
  lines between the samples add a blur of variance `h²/6`. On Gaussian lines
  sampled at 2 and 3 samples per FWHM, the band-limited reading is the most
  accurate of the readings of point values at every kernel width measured;
  from `σ_k` = 1 sample on, its error is at least 8 times smaller than the
  cubic spline's and 100 times smaller than that of straight lines
  ([`sampling.md`](sampling.md), How much the reading matters). On the native cutouts at the UVES width
  (`σ_k` = 1.6 km/s), the two readings differ by 7e-4 to 1.1e-2 of the
  cutout's largest flux, and by up to 13% of the local flux, in the K
  giant's deepest Ca H&K cores, where the flux is 6e-4 of the cutout's
  largest.

- **The cost.** The samples are not fully band-limited (above). Near
  saturated cores the band-limited reading can go below zero: on a
  synthetic saturated line, by −4.1e-5 of the continuum after `σ_k` = 1
  sample, and not at all from 1.6 samples on. Below 1 sample the dips are
  larger, but there every reading misses the core by percents anyway
  ([`sampling.md`](sampling.md)).

- **Measured.** At the UVES width, grasp's default matches the reference's
  band-limited reading on SYNTHE's exact lattice to ≤ 1.1e-5 of the
  cutout's largest flux, across the 11 cutouts (`tests/test_fft.py`,
  `test_native_c3k_bandlimited`, checks three, to ≤ 9.5e-6). Most of that is
  the fitted lattice's offset from SYNTHE's, at most 6.9e-5 h (7e-5 km/s),
  times the local slope: given SYNTHE's exact wavelengths, grasp matches to
  ≤ 2.5e-6, close to the reference's own convergence (it moves by up to
  1.9e-6 when its fine grid is made twice as fine).

### Safe kernel widths

- **Native C3K, read as band-limited.** Its narrowest Doppler cores are at
  2–2.7 samples per FWHM (Line widths, above). For lines at 2 samples per
  FWHM, the band-limited reading's error falls below 1e-4 of the continuum
  once `σ_k` ≈ 1.25 samples (5.6e-5), and below 1e-5 by `σ_k` ≈ 2 samples
  (3.5e-6) ([`notebooks/sampling.ipynb`](notebooks/sampling.ipynb)). With
  native C3K's spacing of 1 km/s, a kernel of `σ_k` ≳ 1.25 km/s keeps the
  reading's error below 1e-4 for these lines, and `σ_k` ≳ 2 km/s below 1e-5.
  Saturated lines keep errors of percents until `σ_k` ≳ 3 samples under any
  reading, because their sharp shoulders were lost to aliasing when they
  were sampled ([`sampling.md`](sampling.md)).

- **A library smoothed from C3K and kept on the native grid.** The total
  smoothing `σ_t` must be about 1.4 samples (1.4 km/s) for the reading to be
  good to 1e-4, and about 2 samples for 1e-5 ([`sampling.md`](sampling.md),
  Choosing a reading).

### Snapped, or kept where stored

Native C3K's samples lie within 0.004 h of a uniform lattice, but not on it,
because its stored wavelengths are rounded. grasp either takes them to lie
on the lattice (`snap=True`, the default) or keeps them where they are
stored (`snap=False`). What keeping them means depends on the reading
([`sampling.md`](sampling.md), Lattices): read as band-limited, each value
is moved onto the lattice to first order; read as straight lines or a cubic
spline, the values are read where they are, and grasp takes the reading's
exact Fourier coefficients by spreading ([`methods.md`](methods.md)). The
linear reading has an exact reference either way, so it shows what the
choice is worth.

- **Kept where stored, the linear reading is exact.** Against the
  reference, which reads the samples where they are stored, the largest
  difference relative to the local flux:

  | Gaussian σ_k (km/s) | 1.6 (UVES LSF) | 3 | 11 (XSL) |
  | --- | --- | --- | --- |
  | Sun, Hα, kept | 4.4e-7 | 6.4e-8 | 3.8e-10 |
  | Sun, Hα, snapped | 2.3e-4 | 1.1e-4 | 2.8e-5 |
  | Sun, Ca H&K, kept | 1.9e-6 | 2.2e-7 | 1.2e-9 |
  | Sun, Ca H&K, snapped | 1.9e-3 | 8.3e-4 | 4.4e-4 |

  What is left, kept where stored, is the output interpolation: at most
  8.2e-7 of the cutout's largest flux across the 11 cutouts at
  `σ_k` = 1.6 km/s (`tests/test_fft.py`, `test_native_c3k_linear`, checks
  three, to ≤ 5.5e-7, on outputs reaching closer to the cutouts' ends).

- **Snapping moves the samples by their rounding,** up to 0.004 h, and the
  smoothed spectrum with them: across the 11 cutouts at `σ_k` = 1.6 km/s,
  by 1.1e-5 (the Sun's CO band) to 3.7e-3 (the K giant's Ca H&K) of the
  local flux.

- **The default reading pays the same for the opposite choice.** Read as
  band-limited but kept where stored, as if computed at the stored
  wavelengths, native C3K departs from the reference on SYNTHE's lattice by
  1.2e-5 (the Sun's CO band) to 1.9e-3 (the Sun's Ca H&K) of the local
  flux, and by 1.8e-2 in the K giant's deepest Ca H&K cores, where the flux
  is 2e-4 of the cutout's largest.

Which is right depends on where the model was computed: on SYNTHE's
lattice, whose stored copies are rounded (snap), or at the stored
wavelengths (keep). For C3K it is the lattice, so the default, `snap=True`,
is right, and the error it leaves is the fitted lattice's offset from
SYNTHE's (Reading the samples, above).
