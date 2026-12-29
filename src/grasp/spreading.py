"""Kaiser-Bessel spreading and interpolation: nonuniform FFTs in grasp's own code (PLAN.md D4, D6).

**Spreading (type 1).** Off any lattice, no uniform working grid contains an
input's samples, so `fft.FFTPlan` takes the Fourier coefficients of the
input's reading exactly instead, as a nonuniform FFT of type 1 does
(Barnett et al. 2019):

1. integrate the reading against a smooth window φ centered on each node of
   a uniform grid, twice as fine as the coefficients need (step δ);
2. Fourier transform that grid;
3. divide each coefficient by φ's transform, which removes the window.

The readings off a lattice are piecewise polynomials: flat within each
pixel (degree 0), straight lines (degree 1), or the natural cubic spline
(degree 3) between the samples. On each piece, the integral against φ is a
static combination of φ's moments over the overlap, so each node's value
is a static linear combination of the values (and, for the spline, of its
second derivatives). `piecewise_weights` gives the weights, once per plan,
from φ's cumulative moments, tabulated once. The reading itself is
integrated, not its derivatives, whose transforms would be divided by
powers of ν and amplify the error at low frequencies (doc/dev-history.md).

**Interpolation (type 2).** The reverse: the exact value, at any point, of a
band-limited function given by its Fourier coefficients. Divide the
coefficients by φ's transform, inverse transform onto a grid twice as fine
as the band needs, and sum φ over the `WIDTH` + 1 nodes around the point
(`interpolation_taps`). This is the ``"bandlimited"`` output interpolation.

φ is the Kaiser-Bessel window, `WIDTH` nodes wide, with the shape parameter
`BETA` for a grid twice as fine as the band (Beatty et al. 2005). Its
transform has a closed form. Together they set the error, about 1e-11.
"""

import numpy as np
from scipy.special import comb, i0e

__all__ = ["BETA", "OVERSAMPLE", "WIDTH", "interpolation_taps", "kernel", "kernel_transform",
           "piecewise_weights"]

# the grid is OVERSAMPLE times finer than the band needs, and φ spans WIDTH of
# its nodes
OVERSAMPLE = 2
WIDTH = 13
BETA = np.pi * np.sqrt((WIDTH / OVERSAMPLE)**2 * (OVERSAMPLE - 0.5)**2 - 0.8)
# cells of the table of φ's cumulative moments on [-1, 1]
_TABLE = 8192
# the highest power of the moments tabulated: enough for the cubic spline
_POWER = 3


def kernel(v):
    """The Kaiser-Bessel window ``I0(β √(1 − v²)) / I0(β)`` on ``[−1, 1]``, zero outside.

    Parameters
    ----------
    v : ndarray
        Offsets in units of the window's half-width.

    Returns
    -------
    phi : ndarray
    """
    v = np.asarray(v, float)
    s = BETA * np.sqrt(np.clip(1 - v * v, 0, None))
    return np.where(np.abs(v) <= 1, i0e(s) / i0e(BETA) * np.exp(s - BETA), 0.0)


def kernel_transform(nu, a):
    """Transform of `kernel` scaled to the half-width ``a``: ``∫ φ(x/a) exp(−2πiνx) dx``.

    Parameters
    ----------
    nu : ndarray
        Frequencies, with ``2π a |ν| < β``.
    a : float
        Half-width.

    Returns
    -------
    phi_hat : ndarray
        ``2a sinh(s) / (s I0(β))``, ``s = √(β² − (2πaν)²)``.
    """
    s = np.sqrt(BETA**2 - (2 * np.pi * a * np.asarray(nu, float))**2)
    return a * (np.exp(s - BETA) - np.exp(-s - BETA)) / (s * i0e(BETA))


def _moments():
    """φ's cumulative moments ``∫_{−1}^{v} u^p φ(u) du``, p = 0 to `_POWER`, at the table's nodes."""
    v = np.linspace(-1.0, 1.0, _TABLE + 1)
    g, wg = np.polynomial.legendre.leggauss(8)
    half = 0.5 * np.diff(v)
    u = 0.5 * (v[1:] + v[:-1])[:, None] + half[:, None] * g
    k = kernel(u) * wg * half[:, None]
    return v, np.stack([np.concatenate([[0.0], np.cumsum((k * u**p).sum(axis=1))])
                        for p in range(_POWER + 1)])


_V, _M = _moments()
_PHI = kernel(_V)


def _cumulative(v):
    """φ's cumulative moments at ``v`` in ``[−1, 1]``, by cubic Hermite interpolation of the table.

    The derivatives at the table's nodes are exact (``v^p φ``), so the
    interpolation errs by about (2/_TABLE)⁴ max|φ‴| / 384, below 1e-13.

    Returns
    -------
    m : ndarray of shape ``(_POWER + 1,) + v.shape``
    """
    h = 2.0 / _TABLE
    i = np.clip(np.floor((v + 1) / h).astype(int), 0, _TABLE - 1)
    t = (v - _V[i]) / h
    h00, h10 = (1 + 2 * t) * (1 - t)**2, t * (1 - t)**2
    h01, h11 = t * t * (3 - 2 * t), t * t * (t - 1)
    return np.stack([h00 * _M[p, i] + h10 * h * _V[i]**p * _PHI[i]
                     + h01 * _M[p, i + 1] + h11 * h * _V[i + 1]**p * _PHI[i + 1]
                     for p in range(_POWER + 1)])


def piecewise_weights(t, a, delta, degree):
    """Static weights that integrate a piecewise polynomial against φ at each node of a uniform grid.

    The function is given piece by piece on the intervals between increasing
    positions ``t``; node ``m`` sits at ``m δ``, and its value is
    ``∫ f(u) φ((mδ − u)/a) du``. Piece ``s`` (from ``t[s]`` to ``t[s + 1]``,
    width ``h_s``) contributes to nodes ``first[s] + k``:

    - degree 0, flat at the value ``r_s``: ``r_s w[0]``;
    - degree 1, the line from ``r_s`` to ``r_{s+1}``:
      ``r_s w[0] + r_{s+1} w[1]``;
    - degree 3, the cubic spline in second-derivative form, with values
      ``r`` and second derivatives ``M`` at the ends:
      ``r_s w[0] + r_{s+1} w[1] + M_s w[2] + M_{s+1} w[3]``.

    Each weight combines φ's moments over the overlap, differences of its
    tabulated cumulative moments, exact to about 1e-13.

    Parameters
    ----------
    t : ndarray of shape ``(S + 1,)``
        Increasing ends of the pieces, relative to the grid's node 0.
    a : float
        φ's half-width.
    delta : float
        The grid's step.
    degree : {0, 1, 3}
        The pieces' degree.

    Returns
    -------
    first : ndarray of int, shape ``(S,)``
        The first node each piece reaches (may be negative).
    w : list of ndarray of shape ``(S, K)``
        The weights, as above, at nodes ``first[s] + k``; zero where a piece
        does not reach.
    """
    if degree not in (0, 1, 3):
        raise ValueError(f"degree must be 0, 1 or 3, not {degree!r}")
    ta, tb = t[:-1], t[1:]
    first = np.ceil((ta - a) / delta).astype(int)
    width = int(np.max(np.floor((tb + a) / delta).astype(int) - first)) + 1
    w = [np.empty((ta.size, width)) for _ in range({0: 1, 1: 2, 3: 4}[degree])]
    k = np.arange(width)
    # in chunks of pieces, to bound memory
    for s in range(0, ta.size, 1 << 16):
        sl = slice(s, s + (1 << 16))
        hs = (tb - ta)[sl, None]
        d = (first[sl, None] + k) * delta - ta[sl, None]   # node, from the piece's start
        # the overlap of the piece with the node's window, as p = u − t[s], and as v = (mδ − u)/a
        p0 = np.clip(d - a, 0, hs)
        p1 = np.clip(d + a, 0, hs)
        F = _cumulative((d - p0) / a) - _cumulative((d - p1) / a)
        # P_n = ∫ p^n φ((d − p)/a) dp = a Σ_j C(n, j) d^(n−j) (−a)^j F_j over the overlap
        P = [a * sum(comb(n, j) * d**(n - j) * (-a)**j * F[j] for j in range(n + 1))
             for n in range(degree + 1)]
        match degree:
            case 0:
                w[0][sl] = P[0]
            case 1:
                w[1][sl] = P[1] / hs
                w[0][sl] = P[0] - w[1][sl]
            case 3:
                # S(p) = r_s (1 − v) + r_{s+1} v
                #        + (h²/6) [M_s (−v³ + 3v² − 2v) + M_{s+1} (v³ − v)],  v = p/h
                w[1][sl] = P[1] / hs
                w[0][sl] = P[0] - w[1][sl]
                w[2][sl] = -P[3] / (6 * hs) + P[2] / 2 - hs * P[1] / 3
                w[3][sl] = P[3] / (6 * hs) - hs * P[1] / 6
    return first, w


def interpolation_taps(u):
    """Grid offsets and weights that interpolate at fractions ``u`` of a step past a node, by φ.

    φ spans `WIDTH` steps (half-width ``a = WIDTH/2`` steps), so each point
    reads the `WIDTH` + 1 nodes from −6 to 7 steps around the node before
    it; the weights of nodes beyond ``a`` are zero. The grid must hold the
    function's coefficients for φ, its transform divided by φ's
    (`kernel_transform` with ``a = WIDTH δ / 2``).

    Parameters
    ----------
    u : ndarray
        Fractions of a step, in [0, 1].

    Returns
    -------
    offsets : ndarray of int, shape ``(WIDTH + 1,)``
    weights : ndarray of shape ``u.shape + (WIDTH + 1,)``
    """
    offsets = np.arange(-(WIDTH // 2), WIDTH // 2 + 2)
    u = np.asarray(u, float)
    return offsets, kernel((u[..., None] - offsets) / (WIDTH / 2))
