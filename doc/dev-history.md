# Development history

This page records designs, values and ideas that grasp tried and then dropped
or replaced, and why. [`PLAN.md`](../PLAN.md) and the other `doc/` pages
describe only the current design. This page is for developers: read it before
revisiting a decision. It is not part of the manual.

How grasp differs from the prototype it was ported from, `~/Projects/smooth`,
and why, is in [`port.md`](port.md). Entries below record designs grasp itself
has since replaced.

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
