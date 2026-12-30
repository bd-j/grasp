# Development history

This page records designs, values and ideas that grasp tried and then dropped
or replaced, and why. [`PLAN.md`](../PLAN.md) and the other `doc/` pages
describe only the current design. This page is for developers: read it before
revisiting a decision. It is not part of the manual.

How grasp differs from the prototype it was ported from, `~/Projects/smooth`,
and why, is in [`port.md`](port.md). Entries below record designs grasp itself
has since replaced.

## The reach of kernels with t⁻² wings (2026-12-29)

- **Was** (the handoff's plan for the diffraction kernels): two options for
  the light beyond a reach R, to be measured and chosen between. One was to
  drop it, so that the kernel's area is 1 − ε, as an aperture drops a PSF's
  far wings. The other was to truncate the profile at R and renormalize it,
  as for the Moffat, which keeps flux but holds the band limit only to ε.

- **Now** (the user's choice): neither. The kernels give their ideal,
  band-limited transfer functions, and the reach sets only how much of the
  input each output reads. The FFT route applies H whole to its window,
  with the straight line through the window's ends standing in for the
  input beyond it, and the ends wrapping at the FFT's period; the banded
  route uses `K ⊗ G` periodized over its band and normalized. Both keep
  flux, and nothing in the plans changed (`doc/kernels.md`, The reach of
  the diffraction kernels).

- **Why:** measured on `composite_R3k_prism` (R = 500) and
  `composite_R10k_nir` (R = 2000) against the whole kernel on the whole
  input (`sandbox/diffraction-reach/measure.py`). Dropping is renormalizing
  times 1 − ε, so the two agree after any normalization; without one, the
  error is ε itself (1.0–1.3e-3 at 100 FWHM). After a cubic continuum is
  removed, at 30 and 100 FWHM, H whole erred by 2.6e-6–3.8e-5 (FFT) and
  5.7e-6–1.3e-4 (banded), against 1.0–5.4e-4 for the other two. Truncating
  would also have needed new code: sinc² truncated needs Si, which JAX
  lacks, and the projected Airy pattern quadrature. A lesson: raw errors
  stop falling beyond about 30 FWHM for every option, since with infinite
  variance a curved continuum's smoothed value depends on the spectrum far
  away; only after a continuum polynomial do the options separate.

## Segment sums of the exact evaluation (2026-12-29)

- **Was:** each pixel integrated the Kaiser-Bessel interpolant by 4
  Gauss-Legendre points on each grid step it overlapped, each point reading
  14 nodes, and the weights were then merged per pixel and node.

- **Now:** each node's window is integrated over each pixel from its
  tabulated cumulative moments (`spreading.window_integral`), with the λ
  measure in velocity expanded in powers over the window; one weight per
  pixel and node, with no merge (`pixels._kaiser_bessel_weights`).

- **Why:** the build took 3.0 s at 10⁶ samples, 3.6 times the cubic's
  (`doc/benchmarks.md`); now 0.41 s. And the window is not a polynomial, so
  the points erred by 1.2e-8 against adaptive quadrature, where the moments
  agree to 1e-13 (`tests/test_pixels.py`, test_kaiser_bessel_weights).
