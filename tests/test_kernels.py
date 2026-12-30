"""Tests for grasp.kernels and grasp.resolution: normalization, transforms, gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy.integrate import quad
from scipy.special import erf, j1

from grasp import kernels, readings
from grasp.resolution import SIGMA_TO_FWHM, sigma_from_R, subtract_quadrature
from analytic import macroturbulence_profile as macroturbulence_profile_np
from analytic import rotation_profile as rotation_profile_np

# frequencies spanning the core and the far tail of every kernel tested
NU = np.array([0.0, 1e-4, 0.003, 0.03, 0.08, 0.2, 0.45, 1.3])

# (profile, transfer, width, support) for the symmetric analytic kernels
KERNELS = {
    "gaussian": (lambda t: kernels.gaussian_profile(t, 3.0),
                 lambda nu: kernels.gaussian_transfer(nu, 3.0), 30.0),
    "tophat": (lambda t: kernels.tophat_profile(t, 5.0),
               lambda nu: kernels.tophat_transfer(nu, 5.0), 2.5),
}
for eps in (0.0, 0.6, 1.0):
    KERNELS[f"rotation_eps{eps}"] = (lambda t, e=eps: kernels.rotation_profile(t, 4.0, e),
                                     lambda nu, e=eps: kernels.rotation_transfer(nu, 4.0, e),
                                     4.0)
# infinite support, but the mass beyond 6ζ is ~1e-17
KERNELS["macroturbulence"] = (lambda t: kernels.macroturbulence_profile(t, 3.0),
                              lambda nu: kernels.macroturbulence_transfer(nu, 3.0), 18.0)
# infinite support, but the light beyond 36h is 1.1e-15 (doc/kernels.md)
KERNELS["exponential_disk"] = (lambda t: kernels.exponential_disk_profile(t, 2.0),
                               lambda nu: kernels.exponential_disk_transfer(nu, 2.0), 80.0)


def cosine_transform(profile, nu, support):
    """∫ K(t) cos(2πνt) dt over ``|t| < support``, by adaptive quadrature."""
    f = lambda t: float(profile(jnp.asarray(t))) * np.cos(2 * np.pi * nu * t)
    value, _ = quad(f, -support, support, epsabs=1e-13, epsrel=1e-12, limit=400,
                    points=[0.0])
    return value


@pytest.mark.parametrize("name", KERNELS)
def test_transfer_is_transform_of_profile(name):
    """Each transfer function is the Fourier transform of its profile, with H(0) = 1."""
    profile, transfer, support = KERNELS[name]
    numeric = np.array([cosine_transform(profile, nu, support) for nu in NU])
    assert np.allclose(transfer(jnp.asarray(NU)), numeric, rtol=0, atol=1e-10)
    assert transfer(jnp.zeros(1))[0] == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("epsilon", [0.0, 0.6, 1.0])
def test_rotation_profile_matches_analytic(epsilon):
    """The JAX rotation profile agrees with the independent NumPy one."""
    t = np.linspace(-5, 5, 101)
    assert np.allclose(kernels.rotation_profile(t, 4.0, epsilon),
                       rotation_profile_np(t, 4.0, epsilon), rtol=1e-14, atol=0)


@pytest.mark.parametrize("component", ["radial", "tangential"])
def test_macroturbulence_profile(component):
    """Gray's radial and tangential disk integrals both give the closed-form profile.

    Its FWHM is 0.69945 ζ.
    """
    zeta = 3.0
    t = np.linspace(-15, 15, 61)
    K = kernels.macroturbulence_profile(t, zeta)
    assert np.allclose(K, macroturbulence_profile_np(t, zeta, component), rtol=1e-12, atol=1e-16)
    half_max = kernels.macroturbulence_profile(0.6994548019 * zeta / 2, zeta)
    assert half_max == pytest.approx(kernels.macroturbulence_profile(0.0, zeta) / 2, rel=1e-8)


def test_j1():
    """J1 matches scipy on both sides of the switch to the asymptotic expansion."""
    u = np.concatenate([np.linspace(0, 30, 3001), np.linspace(30, 3000, 3001)])
    assert np.max(np.abs(kernels._j1(jnp.asarray(u)) - j1(u))) < 2e-11


def test_rotation_transfer_closed_form():
    """At large u, H matches the closed form evaluated with scipy's J1."""
    nu = np.linspace(0.001, 20.0, 5000)
    vsini, epsilon = 50.0, 0.6
    c1 = 2 * (1 - epsilon) / (np.pi * (1 - epsilon / 3))
    c2 = epsilon / (2 * (1 - epsilon / 3))
    u = 2 * np.pi * nu * vsini
    truth = c1 * np.pi * j1(u) / u + c2 * 4 * (np.sin(u) - u * np.cos(u)) / u**3
    assert np.max(np.abs(kernels.rotation_transfer(nu, vsini, epsilon) - truth)) < 1e-11


def test_sampled_triangle():
    """Samples (0, 1, 0) interpolate to a triangle, whose transform is sinc²."""
    dt = 0.7
    t = np.array([-dt, 0.0, dt])
    H = kernels.sampled_transfer(jnp.asarray(NU), t, jnp.array([0.0, 1.0, 0.0]))
    assert np.allclose(H, np.sinc(NU * dt)**2, rtol=0, atol=1e-14)


def test_sampled_asymmetric():
    """An asymmetric sampled kernel has the complex transform of its interpolant."""
    t = np.linspace(-1.0, 2.0, 7)
    k = np.array([0.0, 0.5, 2.0, 1.0, 0.7, 0.2, 0.0])
    interp = lambda s: np.interp(s, t, k, left=0.0, right=0.0)
    area, _ = quad(interp, t[0], t[-1], points=t, limit=200)
    for nu in NU[1:]:
        re, _ = quad(lambda s: interp(s) * np.cos(2 * np.pi * nu * s), t[0], t[-1],
                     points=t, limit=400, epsabs=1e-13)
        im, _ = quad(lambda s: -interp(s) * np.sin(2 * np.pi * nu * s), t[0], t[-1],
                     points=t, limit=400, epsabs=1e-13)
        H = kernels.sampled_transfer(jnp.array([nu]), t, jnp.asarray(k))[0]
        assert abs(H - (re + 1j * im) / area) < 1e-11


GAUSS_HERMITE = [(1.3, 0.12, -0.07), (0.7, -0.2, 0.15), (2.0, 0.3, 0.3)]


@pytest.mark.parametrize("sigma, h3, h4", GAUSS_HERMITE)
def test_gauss_hermite_transfer(sigma, h3, h4):
    """The series' closed-form transfer function is its profile's transform; unit area; its mean.

    van der Marel & Franx (1993), eq. A7, in grasp's convention exp(−2πiνt).
    Against quadrature, to 1e-10 at every frequency in NU.
    """
    K = lambda t: float(kernels.gauss_hermite_profile(t, sigma, h3, h4))
    half = 12 * sigma
    for nu in NU:
        re = quad(lambda t: K(t) * np.cos(2 * np.pi * nu * t), -half, half, limit=400,
                  epsabs=1e-13)[0]
        im = quad(lambda t: -K(t) * np.sin(2 * np.pi * nu * t), -half, half, limit=400,
                  epsabs=1e-13)[0]
        H = complex(kernels.gauss_hermite_transfer(jnp.array([nu]), sigma, h3, h4)[0])
        assert abs(H - (re + 1j * im)) < 1e-10
    assert quad(K, -half, half, epsabs=1e-14)[0] == pytest.approx(1, abs=1e-12)
    mean = quad(lambda t: t * K(t), -half, half, epsabs=1e-14)[0]
    assert mean == pytest.approx(float(kernels.gauss_hermite_mean(sigma, h3, h4)), abs=1e-12)


@pytest.mark.parametrize("sigma, h3, h4", GAUSS_HERMITE)
def test_gauss_hermite_moments(sigma, h3, h4):
    """The unit-area series' Gauss-Hermite moments return its coefficients: h₀ = 1, h₁ = h₂ = 0, h₃, h₄.

    van der Marel et al. (1994, II), eq. 21, with ``γ`` the series'
    normalization: ``h_m = (2√π/γ) ∫ K α(w) H_m(w) dt``, the H_m of
    van der Marel & Franx (1993), eq. A5. This pins their normalization.
    """
    K = lambda t: float(kernels.gauss_hermite_profile(t, sigma, h3, h4))
    gamma = 1 / (1 + np.sqrt(6) / 4 * h4)
    hermite = [lambda w: 1.0, lambda w: np.sqrt(2) * w, lambda w: (2 * w**2 - 1) / np.sqrt(2),
               lambda w: (2 * w**3 - 3 * w) / np.sqrt(3),
               lambda w: (4 * w**4 - 12 * w**2 + 3) / np.sqrt(24)]
    for m, H in enumerate(hermite):
        f = lambda t: K(t) * np.exp(-0.5 * (t / sigma)**2) / np.sqrt(2 * np.pi) * H(t / sigma)
        moment = 2 * np.sqrt(np.pi) / gamma * quad(f, -12 * sigma, 12 * sigma, epsabs=1e-14)[0]
        assert moment == pytest.approx([1.0, 0.0, 0.0, h3, h4][m], abs=1e-11)


def test_gauss_hermite_is_gaussian_at_zero():
    """With h₃ = h₄ = 0 the series is the Gaussian, exactly, and its mean is 0."""
    nu = jnp.asarray(NU)
    H = kernels.gauss_hermite_transfer(nu, 1.3, 0.0, 0.0)
    assert np.array_equal(np.asarray(H.real), np.asarray(kernels.gaussian_transfer(nu, 1.3)))
    assert np.all(np.asarray(H.imag) == 0)
    assert kernels.gauss_hermite_mean(1.3, 0.0, 0.1) == 0.0


def test_gauss_hermite_gradients():
    """Gradients in σ, h₃ and h₄ match finite differences, also at h₃ = h₄ = 0; at σ = 0 they are finite."""
    nu = jnp.asarray(NU)
    for p in ((1.3, 0.12, -0.07), (1.3, 0.0, 0.0)):
        for part in (jnp.real, jnp.imag):
            check_grads(lambda s, a, b: part(kernels.gauss_hermite_transfer(nu, s, a, b)), p,
                        order=2)
    g = jax.grad(lambda s: jnp.sum(jnp.abs(kernels.gauss_hermite_transfer(nu, s, 0.1, 0.1))))(0.0)
    assert np.isfinite(g)
    assert np.allclose(kernels.gauss_hermite_transfer(nu, 0.0, 0.1, 0.1), 1.0)


def gaussian_samples(dt, kind, sigma=100.0):
    """A Gaussian of dispersion sigma as point samples or bin averages every dt, off any lattice."""
    t = np.arange(-10 * sigma - 0.37 * dt, 10 * sigma, dt)
    if kind == "point":
        return t, np.exp(-0.5 * (t / sigma)**2)
    lo, hi = (t - dt / 2) / (np.sqrt(2) * sigma), (t + dt / 2) / (np.sqrt(2) * sigma)
    return t, 0.5 * (erf(hi) - erf(lo))


@pytest.mark.parametrize("dt", [10.0, 37.0])
@pytest.mark.parametrize("kind, reading, extra", [
    ("point", "linear", 1 / 6), ("point", "bandlimited", 0.0), ("point", "cubic", 0.0),
    ("point", "constant", 1 / 12), ("point", "bandlimited-average", -1 / 12),
    ("bin", "linear", 1 / 4), ("bin", "bandlimited", 1 / 12), ("bin", "cubic", 1 / 12),
    ("bin", "constant", 1 / 6), ("bin", "bandlimited-average", 0.0)])
def test_sampled_reading_variance(dt, kind, reading, extra):
    """Each reading turns a sampled Gaussian into one of variance σ² + extra Δt².

    The piecewise-linear reading adds the hat's Δt²/6 and the histogram
    (``"constant"``) the bin's Δt²/12; the cubic spline adds nothing at order
    Δt² (its Φ is 1 + O(x⁴)). Bin averages carry the bin's Δt²/12
    (Sheppard's correction), and the band-limited average reading removes
    it. For σ = 100 km/s at Δt = 37 km/s the linear reading of point samples
    is 1.13% too broad in σ. The variance is −ln|H|/(2π²ν²) at small ν.
    """
    sigma, nu0 = 100.0, 1e-5
    t, k = gaussian_samples(dt, kind)
    H = abs(kernels.sampled_transfer(jnp.array([nu0]), t, jnp.asarray(k), reading)[0])
    assert -np.log(H) / (2 * np.pi**2 * nu0**2) == pytest.approx(sigma**2 + extra * dt**2, rel=1e-7)


@pytest.mark.parametrize("kind, dt, reading, measured", [
    ("point", 10.0, "linear", 6.13e-4), ("point", 10.0, "bandlimited", 0.0),
    ("point", 10.0, "bandlimited-average", 3.07e-4),
    ("point", 37.0, "linear", 8.32e-3), ("point", 37.0, "bandlimited", 0.0),
    ("point", 37.0, "bandlimited-average", 4.23e-3),
    ("bin", 37.0, "linear", 1.24e-2), ("bin", 37.0, "bandlimited", 4.18e-3),
    ("bin", 37.0, "bandlimited-average", 0.0),
    ("point", 50.0, "bandlimited", 2.68e-9),
    ("point", 100.0, "linear", 5.7e-2), ("point", 100.0, "bandlimited", 7.2e-3)])
def test_sampled_reading_table(kind, dt, reading, measured):
    """The table in doc/kernels.md: each reading's largest error in H for a sampled Gaussian.

    σ = 100 km/s, off any lattice, up to ν = 1/4 (a 2 km/s grid's Nyquist).
    The reading that matches the samples is exact: 4.3e-16 (point values,
    10 km/s), 3.6e-16 (37 km/s) and 1.0e-15 (bin averages), and 2.7e-9 at
    σ = 2Δt, where the samples just resolve the Gaussian. At σ = Δt, as for
    the rows of DESI's resolution matrix (doc/references.md, Bolton &
    Schlegel), neither reading recovers it: 5.7e-2 (linear) and 7.2e-3
    (band-limited, the Gaussian's transfer function at the samples' Nyquist).
    """
    t, k = gaussian_samples(dt, kind)
    nu = jnp.linspace(0.0, 0.25, 2001)
    H = kernels.sampled_transfer(nu, t, jnp.asarray(k), reading)
    error = np.max(np.abs(H - kernels.gaussian_transfer(nu, 100.0)))
    if measured == 0.0:
        assert error < 1e-13
    else:
        assert error == pytest.approx(measured, rel=0.01)


def test_sampled_reading_refused():
    """An unknown reading is refused."""
    with pytest.raises(ValueError, match="reading"):
        kernels.sampled_transfer(jnp.asarray(NU), np.array([-1.0, 0.0, 1.0]), jnp.ones(3), "box")


# --- gradients -------------------------------------------------------------

@pytest.mark.parametrize("width", [0.3, 3.0])
def test_transfer_gradients(width):
    """Autodiff matches finite differences for every width parameter."""
    nu = jnp.asarray(NU)
    check_grads(lambda s: kernels.gaussian_transfer(nu, s), (width,), order=2)
    check_grads(lambda w: kernels.tophat_transfer(nu, w), (width,), order=2)
    check_grads(lambda v: kernels.rotation_transfer(nu, v, 0.6), (width,), order=2)
    check_grads(lambda e: kernels.rotation_transfer(nu, width, e), (0.6,), order=2)
    check_grads(lambda z: kernels.macroturbulence_transfer(nu, z), (width,), order=2)
    check_grads(lambda h: kernels.exponential_disk_transfer(nu, h), (width,), order=2)
    check_grads(lambda h: kernels.exponential_disk_profile(jnp.linspace(0.0, 5.0, 11), h),
                (width,), order=2)


def test_zero_width_gradients():
    """At zero width every transfer function is 1 with a finite (zero) gradient."""
    nu = jnp.asarray(NU)
    for f in (kernels.gaussian_transfer, kernels.tophat_transfer,
              lambda n, w: kernels.rotation_transfer(n, w, 0.6),
              kernels.macroturbulence_transfer, kernels.exponential_disk_transfer):
        assert np.allclose(f(nu, 0.0), 1.0)
        g = jax.jacfwd(lambda w: f(nu, w))(0.0)
        assert np.all(np.isfinite(g)) and np.allclose(g, 0.0)


@pytest.mark.parametrize("reading", readings.READINGS)
def test_sampled_gradient(reading):
    """Gradients with respect to the sample values match finite differences, under every reading."""
    t = np.linspace(-2.0, 2.0, 9)
    k = jnp.asarray(np.exp(-0.5 * t**2))
    check_grads(lambda k: kernels.sampled_transfer(jnp.asarray(NU), t, k, reading).real, (k,),
                order=1)


def test_jit_and_vmap():
    """Transfer functions compile and batch over widths."""
    nu = jnp.asarray(NU)
    f = jax.jit(jax.vmap(lambda v: kernels.rotation_transfer(nu, v, 0.6)))
    batch = f(jnp.array([1.0, 10.0, 100.0]))
    assert batch.shape == (3, len(NU))
    assert np.allclose(batch[1], kernels.rotation_transfer(nu, 10.0, 0.6))


# --- resolution ------------------------------------------------------------

def test_sigma_from_R():
    """R = 80,000 is a 1.59 km/s dispersion."""
    assert sigma_from_R(80_000) == pytest.approx(299792.458 / (80_000 * 2.354820045), rel=1e-9)


def test_subtract_quadrature():
    """Quadrature subtraction is exact above the input width and safe at and below it."""
    assert subtract_quadrature(5.0, 3.0) == pytest.approx(4.0)
    check_grads(lambda s: subtract_quadrature(s, 3.0), (5.0,), order=2)
    for sigma in (3.0, 2.0):
        g = jax.grad(lambda s: subtract_quadrature(s, 3.0))(sigma)
        assert subtract_quadrature(sigma, 3.0) == 0.0 and g == 0.0


def test_projected_circle():
    """The fiber-image kernel is the half-ellipse with transform 2 J1(u)/u."""
    nu = np.linspace(0.001, 3.0, 500)
    u = 2 * np.pi * nu * 2.5
    assert np.max(np.abs(kernels.projected_circle_transfer(nu, 2.5) - 2 * j1(u) / u)) < 1e-11
    t = np.linspace(-2.5, 2.5, 200_001)
    assert np.trapezoid(kernels.projected_circle_profile(t, 2.5), t) == pytest.approx(1, abs=1e-6)


# mask half-widths for a fiber image of radius 2.5: clipped hard, lightly, and not at all
MASKS = [0.5, 1.5, 2.4, 2.5, 4.0]


@pytest.mark.parametrize("half_width", MASKS)
def test_masked_fiber_transfer(half_width):
    """The masked fiber has unit area, and its transfer function is its profile's transform.

    Against adaptive quadrature over the kept part, ``|t| ≤ min(a, r)``.
    Measured: area within 2.2e-16 of 1, H within 1.1e-14 of the
    quadrature, and H(0) within 1.1e-14 of 1 (the Gauss-Legendre sum).
    """
    radius = 2.5
    support = min(half_width, radius)
    profile = lambda t: kernels.masked_fiber_profile(t, radius, half_width)
    area = quad(lambda t: float(profile(t)), -support, support, epsabs=1e-14, epsrel=1e-13,
                limit=400)[0]
    assert area == pytest.approx(1, abs=1e-12)
    numeric = np.array([cosine_transform(profile, nu, support) for nu in NU])
    H = kernels.masked_fiber_transfer(jnp.asarray(NU), radius, half_width)
    assert np.allclose(H, numeric, rtol=0, atol=1e-10)
    assert H[0] == pytest.approx(1.0, abs=1e-13)


@pytest.mark.parametrize("half_width", [2.5, 4.0])
@pytest.mark.parametrize("n_nodes, u_max", [(128, 64.0), (512, 250.0)])
def test_masked_fiber_unmasked(half_width, n_nodes, u_max):
    """A mask at least as wide as the fiber image leaves the projected circle.

    With 128 nodes up to u = 2πνr = 64, and 512 up to u = 250. Measured:
    5.0e-13 from `projected_circle_transfer`, which is its J1's error above
    u = 25 (against scipy's J1, 1.1e-14 and 2.0e-15).
    """
    radius = 2.5
    nu = jnp.linspace(0.0, u_max / (2 * np.pi * radius), 2001)
    H = kernels.masked_fiber_transfer(nu, radius, half_width, n_nodes=n_nodes)
    assert np.max(np.abs(H - kernels.projected_circle_transfer(nu, radius))) < 1e-12


@pytest.mark.parametrize("half_width", MASKS)
def test_masked_fiber_profile_support(half_width):
    """The profile is zero beyond min(a, r) and positive within it."""
    radius = 2.5
    edge = min(half_width, radius)
    t = edge * np.array([-1.5, -1.001, -0.999, 0.0, 0.999, 1.001, 1.5])
    K = np.asarray(kernels.masked_fiber_profile(t, radius, half_width))
    inside = np.abs(t) < edge
    assert np.all(K[~inside] == 0.0) and np.all(K[inside] > 0.0)


@pytest.mark.parametrize("half_width", [0.5, 1.5, 2.4, 2.5, 4.0])
def test_masked_fiber_gradients(half_width):
    """Gradients in the radius and the mask's half-width match finite differences.

    With the mask at least as wide as the image, the gradient in the radius
    is the projected circle's and the one in the half-width zero. At the
    mask's edge, a = r, the first derivative is continuous (its boundary
    term vanishes with cos θ_a) but the second is not. Before the double `where` in `kernels._masked` the
    gradients were NaN for a ≥ r. Below a = r, H departs from its value
    there as (r − a)^(3/2), and its derivative as (r − a)^(1/2), so a finite
    difference straddling a = r errs by order √ε; there the gradients are
    checked against their values instead.
    """
    nu = jnp.asarray(NU)
    if half_width != 2.5:
        check_grads(lambda r, a: kernels.masked_fiber_transfer(nu, r, a), (2.5, half_width),
                    order=2)
    if half_width >= 2.5:
        g_r, g_a = jax.grad(lambda r, a: kernels.masked_fiber_transfer(nu, r, a).sum(),
                            argnums=(0, 1))(2.5, half_width)
        g_circle = jax.grad(lambda r: kernels.projected_circle_transfer(nu, r).sum())(2.5)
        assert g_a == 0 and np.isclose(g_r, g_circle, rtol=1e-10)


# (σ, a, s) for the slit: seeing narrower than, like and broader than the slit,
# centered and off-center, a source at the slit's edge, and one beyond it
SLITS = [(0.5, 2.0, 0.0), (1.0, 1.0, 0.0), (1.0, 2.0, 0.7), (0.5, 1.0, -0.9),
         (3.0, 1.0, 0.2), (0.8, 1.0, 1.0), (0.3, 1.0, 1.4)]
# frequencies far beyond NU, where erf of a complex argument would overflow
NU_HIGH = np.array([3.7, 12.3, 41.1])


def slit_transform(sigma, half_width, offset, nu):
    """∫ K(t) exp(−2πiνt) dt for the slit, by adaptive quadrature over ``|t| ≤ a``."""
    k = lambda t: float(kernels.slit_profile(jnp.asarray(t), sigma, half_width, offset))
    part = lambda f: quad(lambda t: k(t) * f(2 * np.pi * nu * t), -half_width, half_width,
                          epsabs=1e-14, epsrel=1e-13, limit=2000)[0]
    return part(np.cos) - 1j * part(np.sin)


@pytest.mark.parametrize("sigma, half_width, offset", SLITS)
def test_slit_transfer(sigma, half_width, offset):
    """The slit kernel has unit area, its closed-form transfer function is its profile's transform, and its mean is `slit_mean`.

    Against adaptive quadrature over the slit, at the frequencies of the
    other kernels' tests and up to ν = 41.1, where ``2π²σ²ν²`` reaches
    1.5e4 and erf of a complex argument would overflow. Measured: area
    within 2.2e-16 of 1; H within 3.7e-14 of the quadrature, and H(0)
    within 3.1e-14 of 1, the worst case being the source on the slit's edge
    (the Faddeeva function's own error, against the area's erfc); the mean
    within 2.2e-16.
    """
    profile = lambda t: float(kernels.slit_profile(jnp.asarray(t), sigma, half_width, offset))
    area = quad(profile, -half_width, half_width, epsabs=1e-15, epsrel=1e-14, limit=400)[0]
    assert area == pytest.approx(1, abs=1e-14)
    nu = np.concatenate([NU, NU_HIGH])
    numeric = np.array([slit_transform(sigma, half_width, offset, n) for n in nu])
    H = np.asarray(kernels.slit_transfer(jnp.asarray(nu), sigma, half_width, offset))
    assert np.max(np.abs(H - numeric)) < 1e-13
    assert abs(H[0] - 1) < 1e-13
    mean = quad(lambda t: t * profile(t), -half_width, half_width, epsabs=1e-15, epsrel=1e-14,
                limit=400)[0]
    assert float(kernels.slit_mean(sigma, half_width, offset)) == pytest.approx(mean, abs=1e-14)


def test_slit_limits():
    """A slit much wider than the seeing passes the seeing; seeing much broader than the slit fills it.

    At a = 50σ the kernel is the seeing's Gaussian moved to the source,
    ``exp(−2πiνs) exp(−2π²σ²ν²)``, and its mean is s, both exactly
    (measured: 0). At σ = 1000a, with s = 0.2a, it is the slit's top-hat
    but for the seeing's slope and curvature across the slit, of order
    ``(a/σ)²``: measured 1.2e-7. Its mean is then ``s a²/(3σ²)``, the
    slope's share, to within 1.2e-5 of itself. The digits the closed form
    loses this far into the filled slit, about 4e-11 (doc/kernels.md), are
    well below either.
    """
    nu = jnp.linspace(0.0, 3.0, 301)
    H = kernels.slit_transfer(nu, 0.4, 20.0, 0.3)
    shifted = kernels.gaussian_transfer(nu, 0.4) * jnp.exp(-2j * jnp.pi * nu * 0.3)
    assert np.max(np.abs(H - shifted)) < 1e-15
    assert float(kernels.slit_mean(0.4, 20.0, 0.3)) == pytest.approx(0.3, abs=1e-15)
    H = kernels.slit_transfer(nu, 1000.0, 1.0, 0.2)
    assert np.max(np.abs(H - kernels.tophat_transfer(nu, 2.0))) < 1e-6
    assert float(kernels.slit_mean(1000.0, 1.0, 0.2)) == pytest.approx(0.2 / 3e6, rel=1e-4)


@pytest.mark.parametrize("offset", [0.0, 0.4])
def test_slit_edges(offset):
    """The profile is zero beyond the slit and positive within it; at high frequency H is set by its edges.

    Integrating by parts, H is a series in ``1/(2πiν)`` whose terms are the
    jumps at the edges in K and its derivatives, ``K^(n)(a) exp(−2πiνa) −
    K^(n)(−a) exp(2πiνa)``. The steps give the leading ``1/ν``, the slopes
    and curvatures the next two. At ν = 1000.37 and 10000.37 (σ = a = 1),
    where erf of a complex argument would overflow, the closed form matches
    those three terms to 7.6e-12 of |H| (the fourth term's share), and to
    3.5e-12 (the Faddeeva function's error, with |H| ≈ 1e-5).
    """
    sigma, a = 1.0, 1.0
    t = a * np.array([-1.5, -1.001, -0.999, 0.0, 0.999, 1.001, 1.5])
    K = np.asarray(kernels.slit_profile(t, sigma, a, offset))
    inside = np.abs(t) < a
    assert np.all(K[~inside] == 0.0) and np.all(K[inside] > 0.0)
    # the jumps at the edges, in K and its first two derivatives (Gaussian: K' = −(t − s)K/σ²)
    k = {e: float(kernels.slit_profile(jnp.asarray(e), sigma, a, offset)) for e in (-a, a)}
    d1 = {e: -(e - offset) / sigma**2 * k[e] for e in (-a, a)}
    d2 = {e: ((e - offset)**2 / sigma**4 - 1 / sigma**2) * k[e] for e in (-a, a)}
    for nu in (1000.37, 10000.37):
        jump = lambda f: f[a] * np.exp(-2j * np.pi * nu * a) - f[-a] * np.exp(2j * np.pi * nu * a)
        w = 2j * np.pi * nu
        series = -jump(k) / w - jump(d1) / w**2 - jump(d2) / w**3
        H = complex(kernels.slit_transfer(jnp.asarray(nu), sigma, a, offset))
        assert abs(H / series - 1) < 1e-10


@pytest.mark.parametrize("offset", [0.0, 0.7, 1.0, 1.4, -2.0])
def test_slit_gradients(offset):
    """Gradients in σ, a and s match finite differences, the mean's too.

    The offsets put the source at the slit's center, inside it, on its edge
    (where the closed form switches the edge's sign, though the function is
    analytic there) and beyond each edge. Finite differences are checked at
    the frequencies of the other kernels' tests; at `NU_HIGH`, where H
    oscillates too fast in a and s for them, the gradients are checked to be
    finite.
    """
    nu = jnp.asarray(NU)
    check_grads(lambda s, a, o: kernels.slit_transfer(nu, s, a, o), (0.8, 1.0, offset), order=2)
    check_grads(lambda s, a, o: kernels.slit_mean(s, a, o), (0.8, 1.0, offset), order=2)
    jac = jax.jacfwd(lambda p: kernels.slit_transfer(jnp.asarray(NU_HIGH), *p))(
        jnp.array([0.8, 1.0, offset]))
    assert np.all(np.isfinite(jac))


def test_slit_broadcasts():
    """Widths of shape (L, 1) against frequencies of shape (1, F) give (L, F), as an LSF in λ needs."""
    sigma = jnp.array([[0.5], [1.0], [1.5]])
    H = kernels.slit_transfer(jnp.asarray(NU)[None, :], sigma, 1.0, 0.2)
    assert H.shape == (3, NU.size)
    assert np.allclose(H[1], kernels.slit_transfer(jnp.asarray(NU), 1.0, 1.0, 0.2), rtol=0,
                       atol=1e-15)


# (FWHM, β, a, s) for Moffat seeing in a slit: the seeing's FWHM from a fortieth of the
# slit's width to its width, β from heavy wings to near-Gaussian, and the source at the
# slit's center, inside it, on its edge and beyond it
SLITS_MOFFAT = [(0.6, 4.765, 1.0, 0.0), (0.6, 2.5, 1.0, 0.4), (0.1, 2.5, 1.0, 0.3),
                (2.0, 1.5, 1.0, -0.5), (0.05, 4.765, 1.0, 0.7), (0.8, 2.5, 1.0, 1.0),
                (0.5, 3.0, 1.0, 1.4)]
# up to 25 oscillations across a slit of half-width 1, within the default quadrature's range
NU_MOFFAT = np.concatenate([NU, [3.7, 12.3]])


def slit_moffat_integral(fwhm, beta, half_width, offset, f):
    """∫ f(t) K(t) dt over the slit, for the Moffat slit kernel, by adaptive quadrature."""
    k = lambda t: float(kernels.slit_moffat_profile(jnp.asarray(t), fwhm, beta, half_width,
                                                    offset))
    points = [offset] if abs(offset) < half_width else None
    return quad(lambda t: f(t) * k(t), -half_width, half_width, epsabs=1e-15, epsrel=1e-13,
                limit=4000, points=points)[0]


@pytest.mark.parametrize("fwhm, beta, half_width, offset", SLITS_MOFFAT)
def test_slit_moffat_transfer(fwhm, beta, half_width, offset):
    """The Moffat slit kernel has unit area and the support of the slit; its transfer function and mean are its profile's.

    Against adaptive quadrature over the slit, up to 25 oscillations across
    it. Measured: area within 1.3e-14 of 1 (the default quadrature, which
    normalizes the profile, against the adaptive one); H within 2.4e-14,
    and H(0) within 4.4e-16 of 1; the mean within 1.5e-14.
    """
    area = slit_moffat_integral(fwhm, beta, half_width, offset, lambda t: 1.0)
    assert area == pytest.approx(1, abs=1e-13)
    H = np.asarray(kernels.slit_moffat_transfer(jnp.asarray(NU_MOFFAT), fwhm, beta, half_width,
                                                offset))
    numeric = np.array([slit_moffat_integral(fwhm, beta, half_width, offset,
                                             lambda t: np.cos(2 * np.pi * nu * t))
                        - 1j * slit_moffat_integral(fwhm, beta, half_width, offset,
                                                    lambda t: np.sin(2 * np.pi * nu * t))
                        for nu in NU_MOFFAT])
    assert np.max(np.abs(H - numeric)) < 1e-13
    assert abs(H[0] - 1) < 1e-14
    mean = slit_moffat_integral(fwhm, beta, half_width, offset, lambda t: t)
    assert float(kernels.slit_moffat_mean(fwhm, beta, half_width, offset)) == pytest.approx(
        mean, abs=1e-13)
    t = half_width * np.array([-1.5, -1.001, -0.999, 0.0, 0.999, 1.001, 1.5])
    K = np.asarray(kernels.slit_moffat_profile(t, fwhm, beta, half_width, offset))
    inside = np.abs(t) < half_width
    assert np.all(K[~inside] == 0.0) and np.all(K[inside] > 0.0)


@pytest.mark.parametrize("beta", [1.5, 2.5, 4.765])
def test_slit_moffat_summed_along_slit(beta):
    """Moffat seeing summed along the slit is a Moffat of index β − ½ with the same scale.

    The 2D Moffat ``(1 + (x² + y²)/α²)^-β``, integrated over y by adaptive
    quadrature, against `slit_moffat_profile` at the same offsets from the
    source: their ratio is constant to 7.0e-16 of itself.
    """
    fwhm, half_width, offset = 0.7, 1.0, 0.2
    alpha = fwhm / (2 * np.sqrt(2**(1 / beta) - 1))
    t = np.array([-0.9, -0.3, 0.2, 0.5, 0.95])
    summed = np.array([quad(lambda y: (1 + ((ti - offset)**2 + y**2) / alpha**2)**-beta,
                            -np.inf, np.inf, epsabs=0, epsrel=1e-13)[0] for ti in t])
    ratio = summed / np.asarray(kernels.slit_moffat_profile(t, fwhm, beta, half_width, offset))
    assert np.ptp(ratio) / np.mean(ratio) < 1e-14


def test_slit_moffat_limits():
    """Large β is the Gaussian slit; a slit much wider than the seeing passes the Moffat; broad seeing fills the slit.

    - β → ∞ at a fixed FWHM is a Gaussian of that FWHM, so the kernel tends
      to `slit_transfer`, independently in closed form, as ``1/β``: measured
      4.2e-5 at β = 1e4 and 4.2e-7 at 1e6.
    - At a = 100α (β = 4.765, the light beyond the slit of order 1e-15), it
      is the unclipped Moffat of index ``β − ½`` moved to the source, whose
      transform is ``z^μ K_μ(z) / (2^(μ−1) Γ(μ))``, ``z = 2πα|ν|``,
      ``μ = β − 1``: measured 4.6e-15 up to ν = 1/α with 512 nodes, which
      the 200 oscillations across the slit need.
    - At a FWHM of 2000a it is the slit's top-hat but for the seeing's
      slope and curvature across the slit: measured 1.6e-7.
    """
    from scipy.special import gamma, kv

    nu = jnp.linspace(0.0, 5.0, 101)
    gauss = kernels.slit_transfer(nu, 0.6 / SIGMA_TO_FWHM, 1.0, 0.3)
    diff = [float(jnp.max(jnp.abs(kernels.slit_moffat_transfer(nu, 0.6, beta, 1.0, 0.3) - gauss)))
            for beta in (1e4, 1e6)]
    assert diff[1] < 1e-6 and diff[0] / diff[1] == pytest.approx(100, rel=1e-2)

    fwhm, beta = 0.1, 4.765
    alpha = fwhm / (2 * np.sqrt(2**(1 / beta) - 1))
    a, s = 100 * alpha, 20 * alpha
    nu_w = np.linspace(0.0, 1 / alpha, 201)
    z = np.maximum(2 * np.pi * alpha * nu_w, 1e-300)
    mu = beta - 1
    moffat = np.where(nu_w > 0, z**mu * kv(mu, z) / (2**(mu - 1) * gamma(mu)), 1.0) \
        * np.exp(-2j * np.pi * nu_w * s)
    H = kernels.slit_moffat_transfer(jnp.asarray(nu_w), fwhm, beta, a, s, n_nodes=512)
    assert np.max(np.abs(np.asarray(H) - moffat)) < 1e-13

    H = kernels.slit_moffat_transfer(nu, 2000.0, 2.5, 1.0, 0.2)
    assert np.max(np.abs(H - kernels.tophat_transfer(nu, 2.0))) < 1e-6


def test_slit_moffat_nodes():
    """The default 128 nodes against 512, by oscillations across the slit, 2νa.

    For the seeing's FWHM from 0.02 to 5 slit widths, β = 1.5, 2.5 and
    4.765, the source centered and half-way to the edge. Measured: within
    1.1e-14 up to 20 oscillations, and 1.0e-11 up to 30 (FWHM 0.02 w,
    β = 1.5, off center; the sinh substitution keeps narrow seeing cheap).
    """
    a = 1.0
    worst = {20: 0.0, 30: 0.0}
    for fwhm in (0.02, 0.1, 0.6, 5.0):
        for beta in (1.5, 2.5, 4.765):
            for s in (0.0, 0.5):
                for cycles in worst:
                    nu = jnp.linspace(0.0, cycles / (2 * a), 61)
                    ref = kernels.slit_moffat_transfer(nu, 2 * a * fwhm, beta, a, s, n_nodes=512)
                    err = float(jnp.max(jnp.abs(
                        kernels.slit_moffat_transfer(nu, 2 * a * fwhm, beta, a, s) - ref)))
                    worst[cycles] = max(worst[cycles], err)
    assert worst[20] < 1e-13 and worst[30] < 1e-10


@pytest.mark.parametrize("offset", [0.0, 0.6, 1.0, 1.4])
def test_slit_moffat_gradients(offset):
    """Gradients in the FWHM, β, a and s match finite differences, the mean's too."""
    nu = jnp.asarray(NU)
    check_grads(lambda f, b, a, o: kernels.slit_moffat_transfer(nu, f, b, a, o),
                (0.6, 2.5, 1.0, offset), order=2)
    check_grads(lambda f, b, a, o: kernels.slit_moffat_mean(f, b, a, o), (0.6, 2.5, 1.0, offset),
                order=2)


def test_slit_moffat_broadcasts():
    """Widths of shape (L, 1) against frequencies of shape (1, F) give (L, F), as an LSF in λ needs."""
    fwhm = jnp.array([[0.3], [0.6], [0.9]])
    H = kernels.slit_moffat_transfer(jnp.asarray(NU)[None, :], fwhm, 2.5, 1.0, 0.2)
    assert H.shape == (3, NU.size)
    assert np.allclose(H[1], kernels.slit_moffat_transfer(jnp.asarray(NU), 0.6, 2.5, 1.0, 0.2),
                       rtol=0, atol=1e-15)


def test_exponential_disk_profile():
    """The disk's profile is ``|t| K₁(|t|/h)/(πh²)``, the 2D disk summed along a line.

    The JAX profile, by the trapezoid rule in τ with ``w = exp((π/2) sinh τ)``,
    against SciPy's K₁ from t = 0 (where the form with K₁ is 0/0) through
    t = 10⁻¹⁰ h to 60h: measured 1.7e-16 of the peak, ``1/(πh)``. And the
    disk ``exp(−r/h)/(2πh²)`` integrated along lines by adaptive quadrature,
    against the profile: to 2.2e-16 of itself.
    """
    from scipy.special import k1

    h = 2.0
    t = np.concatenate([[0.0], np.logspace(-10, 0, 21) * h, np.linspace(0.5, 60, 300) * h])
    x = np.abs(t) / h
    expected = np.where(x > 0, x * k1(np.maximum(x, 1e-300)), 1.0) / (np.pi * h)
    K = np.asarray(kernels.exponential_disk_profile(jnp.asarray(t), h))
    assert np.max(np.abs(K - expected)) * np.pi * h < 1e-15
    disk = lambda y, ti: np.exp(-np.hypot(ti, y) / h) / (2 * np.pi * h**2)
    for ti in (0.0, 0.3, 2.0, 9.0):
        summed = 2 * quad(disk, 0, np.inf, args=(ti,), epsabs=0, epsrel=1e-13)[0]
        assert summed == pytest.approx(float(kernels.exponential_disk_profile(jnp.asarray(ti), h)),
                                       rel=1e-14)


def test_exponential_disk_inclined():
    """An elliptical disk, its axes at an angle to the dispersion, projects to the profile of scale √(a² cos²φ + b² sin²φ).

    A disk ``exp(−√((u/a)² + (v/b)²)) / (2πab)``, with u along its major axis
    at an angle φ to the dispersion, summed perpendicular to the dispersion
    by adaptive quadrature, against `exponential_disk_profile` of that
    scale: measured to 2.2e-16 of itself (the projection-slice theorem;
    doc/kernels.md).
    """
    a, b, phi = 3.0, 1.2, 0.6
    h = np.sqrt(a**2 * np.cos(phi)**2 + b**2 * np.sin(phi)**2)

    def surface(y, x):
        u = x * np.cos(phi) - y * np.sin(phi)
        v = x * np.sin(phi) + y * np.cos(phi)
        return np.exp(-np.sqrt((u / a)**2 + (v / b)**2)) / (2 * np.pi * a * b)

    for x in (0.0, 0.7, 2.5, 8.0):
        summed = quad(surface, -200, 200, args=(x,), epsabs=0, epsrel=1e-13, limit=2000,
                      points=[0.0])[0]
        assert summed == pytest.approx(float(kernels.exponential_disk_profile(jnp.asarray(x), h)),
                                       rel=1e-14)


# (profile, transfer) of the diffraction kernels, as functions of (t or ν, δ)
DIFFRACTION = {"sinc2": (kernels.sinc2_profile, kernels.sinc2_transfer),
               "projected_airy": (kernels.projected_airy_profile, kernels.projected_airy_transfer)}


@pytest.mark.parametrize("name", DIFFRACTION)
def test_diffraction_profile_is_inverse_transform(name):
    """Each diffraction profile is the inverse transform of its band-limited transfer function.

    The profiles' ``t⁻²`` wings hold ``~δ/(π² R)`` of the light beyond a
    reach R, far above the 1e-10 of `test_transfer_is_transform_of_profile`,
    so the check runs the other way: ``K(t) = 2 ∫₀^{1/δ} H(ν) cos(2πνt) dν``,
    over the finite band, by adaptive quadrature with a cosine weight, out to
    t = 300 δ and across the Airy profile's switch at 8 δ. Measured: within
    1.9e-16 (sinc²) and 7.1e-16 (Airy) of the peak. H is 1 at ν = 0 and 0
    from ν = 1/δ up.
    """
    profile, transfer = DIFFRACTION[name]
    delta = 1.7
    t = delta * np.array([0.0, 0.05, 0.3, 0.9, 2.5, 7.9, 8.1, 13.0, 40.0, 300.0])
    H = lambda nu: float(transfer(jnp.asarray(nu), delta))
    inverse = np.array([2 * quad(H, 0, 1 / delta, weight="cos", wvar=2 * np.pi * ti, limit=2000,
                                 epsabs=1e-15, epsrel=1e-13)[0] for ti in t])
    K = np.asarray(profile(jnp.asarray(t), delta))
    assert np.max(np.abs(K - inverse)) < 1e-14 * K[0]
    assert np.allclose(transfer(jnp.asarray([-0.3, 0.0, 0.3]) / delta, delta)[1], 1.0, atol=1e-15)
    assert np.all(transfer(jnp.asarray([1.0, 1.0 + 1e-9, 3.0, -2.0]) / delta, delta) == 0.0)


def test_projected_airy_profile_struve():
    """The JAX profile matches the Struve form, ``δ H₁(2πt/δ)/(π² t²)``, with SciPy's ``struve``.

    From t = 0 (where the form is 0/0 and ``K = 8/(3πδ)``) through 10⁻⁸ δ to
    1000 δ, on both sides of the switch from quadrature to the asymptotic
    form at 8 δ. Measured: within 4.1e-15 of the peak.
    """
    from scipy.special import struve

    delta = 1.7
    t = np.concatenate([[0.0], np.logspace(-8, 0, 30), np.linspace(0.01, 1000, 100_001)]) * delta
    tt = np.maximum(t, 1e-100)
    expected = np.where(t > 0, delta * struve(1, 2 * np.pi * tt / delta) / (np.pi**2 * tt**2),
                        8 / (3 * np.pi * delta))
    K = np.asarray(kernels.projected_airy_profile(jnp.asarray(t), delta))
    assert np.max(np.abs(K - expected)) < 1e-14 * expected[0]
    assert np.allclose(kernels.projected_airy_profile(-jnp.asarray(t[:40]), delta), K[:40],
                       rtol=0, atol=1e-15 * expected[0])


@pytest.mark.parametrize("name, ratio", [("sinc2", kernels.SINC2_FWHM_OVER_DELTA),
                                         ("projected_airy",
                                          kernels.PROJECTED_AIRY_FWHM_OVER_DELTA)])
def test_diffraction_fwhm(name, ratio):
    """The FWHM constants: 0.8858929 δ (sinc²) and 1.0016623 δ (the projected Airy pattern)."""
    from scipy.optimize import brentq

    profile = lambda t: float(DIFFRACTION[name][0](jnp.asarray(t), 1.0))
    half = brentq(lambda t: profile(t) - profile(0.0) / 2, 0.1, 0.9, xtol=1e-14)
    assert 2 * half == pytest.approx(ratio, abs=1e-7)


@pytest.mark.parametrize("name, slope", [("sinc2", 1.0), ("projected_airy", 4 / np.pi)])
def test_diffraction_zero_width_gradients(name, slope):
    """At zero width H = 1, with the finite gradient ``dH/dδ = −|ν|`` (sinc²) or ``−4|ν|/π`` (Airy).

    The gradient is not zero, as for the other kernels
    (`test_zero_width_gradients`): the kink of H at ν = 0 is the profiles'
    ``t⁻²`` wings, whose variance is infinite.
    """
    transfer = DIFFRACTION[name][1]
    nu = jnp.asarray(np.r_[-NU, NU])
    assert np.allclose(transfer(nu, 0.0), 1.0, rtol=0, atol=0)
    g = jax.jacfwd(lambda d: transfer(nu, d))(0.0)
    assert np.allclose(g, -slope * np.abs(nu), rtol=1e-14, atol=0)


@pytest.mark.parametrize("width", [0.3, 3.0])
def test_diffraction_gradients(width):
    """Autodiff matches finite differences in δ, for the transfer functions and the profiles.

    The profiles are taken out to 10 δ, across the Airy profile's switch at
    8 δ, between the zeros of sinc², with finite differences of a step in
    proportion to δ; farther out they oscillate in δ faster than the finite
    differences resolve.
    """
    nu = jnp.asarray(NU)
    t = width * (jnp.linspace(0.0, 9.0, 10) + 0.37)
    for profile, transfer in DIFFRACTION.values():
        check_grads(lambda d: transfer(nu, d), (width,), order=2)
        check_grads(lambda d: profile(t, d), (width,), order=2, eps=1e-5 * width)
    check_grads(lambda tt: kernels.projected_airy_profile(tt, width), (t,), order=1,
                eps=1e-5 * width)


def _filled_slit_sinc2(t, width, delta):
    """A top-hat of full width w convolved with sinc², of unit area: Casini & de Wijn's (2014) eq. 24.

    ``K(t) = [Si(2θ₋) + Si(2θ₊) − sin²θ₋/θ₋ − sin²θ₊/θ₊] / (π w)``, with
    ``θ± = π(w/2 ± t)/δ`` (Wadsworth 1897). The paper's form has a plateau of
    1 in a wide slit; dividing by w gives unit area.
    """
    from scipy.special import sici

    theta_m, theta_p = np.pi * (width / 2 - t) / delta, np.pi * (width / 2 + t) / delta
    # sin²θ/θ, which is 0 at θ = 0
    s2 = lambda th: np.sinc(th / np.pi) * np.sin(th)
    return (sici(2 * theta_m)[0] + sici(2 * theta_p)[0] - s2(theta_m) - s2(theta_p)) / (np.pi * width)


def _projected_airy_cumulative(t, delta):
    """``∫₀^t`` of the projected Airy profile: ``sign(t) {1/2 − [H₁(z)/z + ∫_z^∞ H₀(s)/s ds]/π}``.

    With ``z = 2π|t|/δ``. The profile is ``(2/π) H₁(z)/z² dz`` in z, and the
    Struve recurrences give ``H₁/z² = H₀/(2z) − (H₁/z)′/2``; SciPy's
    ``it2struve0`` is ``∫_z^∞ H₀(s)/s ds``, π/2 at z = 0. It sets this form's
    accuracy: against mpmath, within 1.2e-16 for z ≤ 2, but 1.8e-13 at
    z = 15 and 1.9e-9 at z = 30.
    """
    from scipy.special import it2struve0, struve

    z = 2 * np.pi * np.abs(t) / delta
    zz = np.maximum(z, 1e-300)
    return np.sign(t) * (0.5 - (np.where(z > 0, struve(1, zz) / zz, 0.0) + it2struve0(z)) / np.pi)


# a filled slit of full width w under each diffraction pattern, in closed form, as functions of
# (t, w, δ), with the tolerance relative to the peak that the closed form's accuracy allows
FILLED_SLIT = {"sinc2": (_filled_slit_sinc2, 1e-14),
               "projected_airy": (lambda t, w, d: (_projected_airy_cumulative(t + w / 2, d)
                                                   - _projected_airy_cumulative(t - w / 2, d)) / w,
                                  1e-9)}


@pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")
@pytest.mark.parametrize("ratio", [0.3, 3.0, 30.0])
@pytest.mark.parametrize("name", DIFFRACTION)
def test_filled_slit_diffraction(name, ratio):
    """A filled slit under diffraction, as the product ``tophat_transfer × H``, matches its closed form.

    The LSF of a slit filled with incoherent light is the slit's image, a
    top-hat of full width w, convolved with the diffraction pattern
    (``doc/diffraction.md``). grasp gives it as the product of the two
    transfer functions, which is zero above ``ν = 1/δ``, so its inverse
    transform over that band, ``2 ∫₀^{1/δ} H(ν) cos(2πνt) dν``, is checked
    against closed forms: for sinc², eq. 24 of Casini & de Wijn (2014); for
    the projected Airy pattern, the difference of its antiderivative across
    the slit. For w = 0.3, 3 and 30 δ (diffraction-dominated, comparable,
    slit-dominated), at the center, inside, at and beyond the slit's edges,
    out to 300 δ. Measured: within 8.9e-16 of the peak for sinc², and 1.5e-10
    for the projected Airy pattern, whose closed form is limited by SciPy's
    ``it2struve0`` (`_projected_airy_cumulative`). At w = 30 δ the quadrature
    warns of rounding at its requested 1e-15, but meets it.
    """
    (profile_closed, tolerance), transfer = FILLED_SLIT[name], DIFFRACTION[name][1]
    delta = 1.7
    width = ratio * delta
    t = np.concatenate([width * np.array([0.0, 0.25, 0.5, 0.75, 1.5]),
                        delta * np.array([0.4, 3.0, 40.0, 300.0])])
    # inverse transform of the product of the transfer functions, over its band
    H = lambda nu: float(kernels.tophat_transfer(jnp.asarray(nu), width)
                         * transfer(jnp.asarray(nu), delta))
    inverse = np.array([2 * quad(H, 0, 1 / delta, weight="cos", wvar=2 * np.pi * ti, limit=2000,
                                 epsabs=1e-15, epsrel=1e-13)[0] for ti in t])
    expected = profile_closed(t, width, delta)
    assert np.max(np.abs(inverse - expected)) < tolerance * expected[0]


def test_lorentzian_profile_is_inverse_transform():
    """The Lorentzian is the inverse transform of ``exp(−2πγ|ν|)``, and its transfer function is 1 at ν = 0.

    As for the diffraction kernels, the profile's ``t⁻²`` wings make the
    shared check over a finite support miss ``~2γ/(π support)`` of the
    light, so the check runs the other way: ``K(t) = 2 ∫₀^∞ H(ν) cos(2πνt)
    dν``, cut where ``H = e⁻⁴⁰``, by adaptive quadrature with a cosine
    weight, out to t = 300 γ. Measured: within 4.4e-16 of the peak.
    """
    gamma = 1.7
    t = gamma * np.array([0.0, 0.05, 0.3, 1.0, 2.5, 13.0, 40.0, 300.0])
    H = lambda nu: float(kernels.lorentzian_transfer(jnp.asarray(nu), gamma))
    inverse = np.array([2 * quad(H, 0, 40 / (2 * np.pi * gamma), weight="cos", wvar=2 * np.pi * ti,
                                 limit=2000, epsabs=1e-16, epsrel=1e-13)[0] for ti in t])
    K = np.asarray(kernels.lorentzian_profile(jnp.asarray(t), gamma))
    assert np.max(np.abs(K - inverse)) < 1e-14 * K[0]
    assert float(kernels.lorentzian_transfer(jnp.asarray(0.0), gamma)) == 1.0


def test_lorentzian_zero_width_gradients():
    """At zero width H = 1, with the finite gradient ``dH/dγ = −2π|ν|``: the kink of the ``t⁻²`` wings."""
    nu = jnp.asarray(np.r_[-NU, NU])
    assert np.allclose(kernels.lorentzian_transfer(nu, 0.0), 1.0, rtol=0, atol=0)
    g = jax.jacfwd(lambda w: kernels.lorentzian_transfer(nu, w))(0.0)
    assert np.allclose(g, -2 * np.pi * np.abs(nu), rtol=1e-14, atol=0)


@pytest.mark.parametrize("sigma, gamma", [(1.0, 1e-8), (1.0, 0.01), (1.0, 0.3), (1.0, 1.0),
                                          (1.0, 3.0), (1.0, 30.0), (1e-3, 1.0)])
def test_voigt_profile(sigma, gamma):
    """The Voigt profile against SciPy's ``voigt_profile``, from nearly Gaussian to nearly Lorentzian.

    Out to 50 times the wider of σ and γ, and at 10³ and 10⁵ times it.
    Measured: within 3.9e-14 of the peak, the Faddeeva function's own
    accuracy in JAX.
    """
    from scipy.special import voigt_profile

    scale = max(sigma, gamma)
    t = np.concatenate([np.linspace(-50, 50, 20_001), [1e3, 1e5]]) * scale
    expected = voigt_profile(t, sigma, gamma)
    K = np.asarray(kernels.voigt_profile(jnp.asarray(t), sigma, gamma))
    assert np.max(np.abs(K - expected)) < 1e-13 * expected.max()


def test_voigt_limits_and_transform():
    """The Voigt is the Gaussian at γ = 0, the Lorentzian as σ → 0, and the inverse transform of their product.

    Measured: γ = 0 gives `gaussian_profile` to 3.9e-14 of its peak, and
    σ = 10⁻⁷ γ gives `lorentzian_profile` to 9.9e-15 out to 1000 γ (the two
    differ by about ``(σ²/2) K″``, 1e-12 of the peak at σ = 10⁻⁶ γ). The
    inverse transform of ``gaussian_transfer · lorentzian_transfer``
    matches the profile to 2.7e-15 of its peak.
    """
    t = jnp.linspace(-20.0, 20.0, 4001)
    gauss = kernels.gaussian_profile(t, 0.7)
    assert np.max(np.abs(kernels.voigt_profile(t, 0.7, 0.0) - gauss)) < 1e-13 * gauss.max()
    far = jnp.concatenate([jnp.linspace(0.01, 20.0, 2000), jnp.array([100.0, 1000.0])])
    lorentz = kernels.lorentzian_profile(far, 1.0)
    assert np.max(np.abs(kernels.voigt_profile(far, 1e-7, 1.0) - lorentz)) < 1e-13 * lorentz.max()
    sigma, gamma = 0.7, 0.4
    H = lambda nu: float(kernels.gaussian_transfer(nu, sigma) * kernels.lorentzian_transfer(nu, gamma))
    for ti in (0.0, 0.3, 1.1, 4.0, 25.0):
        inverse = 2 * quad(H, 0, 12.0, weight="cos", wvar=2 * np.pi * ti, limit=2000,
                           epsabs=1e-16, epsrel=1e-13)[0]
        assert float(kernels.voigt_profile(jnp.asarray(ti), sigma, gamma)) == pytest.approx(
            inverse, abs=1e-14)


@pytest.mark.parametrize("width", [0.3, 3.0])
def test_lorentzian_voigt_gradients(width):
    """Autodiff matches finite differences: the Lorentzian in γ, the Voigt in σ and γ (γ = 0 too)."""
    nu = jnp.asarray(NU)
    t = width * (jnp.linspace(0.0, 9.0, 10) + 0.37)
    check_grads(lambda g: kernels.lorentzian_transfer(nu, g), (width,), order=2)
    check_grads(lambda g: kernels.lorentzian_profile(t, g), (width,), order=2, eps=1e-5 * width)
    check_grads(lambda s, g: kernels.voigt_profile(t, s, g), (width, 0.6 * width), order=2,
                eps=1e-5 * width)
    check_grads(lambda g: kernels.voigt_profile(t, width, g), (0.0,), order=1, modes=["fwd"],
                eps=1e-5 * width)


def test_moffat_profile():
    """The truncated Moffat has unit area and matches the independent NumPy version."""
    from analytic import moffat_profile as moffat_np
    shape = dict(fwhm=3.54, beta=1.52, cutoff=41.2)
    t = np.linspace(-45, 45, 900_001)
    k = kernels.moffat_profile(t, **shape)
    assert np.trapezoid(k, t) == pytest.approx(1, abs=1e-6)
    assert np.allclose(k, moffat_np(t, **shape), rtol=1e-12, atol=0)


def _fwhm_from_transfer(transfer, scale):
    """FWHM of a symmetric kernel, by inverting its transfer function numerically."""
    from scipy.optimize import brentq
    nu = np.linspace(1e-9, 40 / scale, 200_001)
    H = np.asarray(transfer(nu))
    profile = lambda t: 2 * np.trapezoid(H * np.cos(2 * np.pi * nu * t), nu)
    half = brentq(lambda t: profile(t) - profile(0.0) / 2, 1e-3 * scale, 3 * scale)
    return 2 * half


def test_fiber_lsf():
    """Robertson's fiber LSF has the requested FWHM, and its blur minimizes that FWHM."""
    fwhm = 2.5
    measured = _fwhm_from_transfer(lambda nu: kernels.fiber_transfer(nu, fwhm), fwhm)
    assert measured == pytest.approx(fwhm, rel=1e-4)
    # a 5% larger or smaller blur gives a broader profile for the same fiber image
    radius = fwhm / kernels.FIBER_FWHM_OVER_RADIUS
    for factor in (0.95, 1.05):
        sigma = factor * kernels.FIBER_SIGMA_OVER_RADIUS * radius
        other = _fwhm_from_transfer(lambda nu: kernels.projected_circle_transfer(nu, radius)
                                    * kernels.gaussian_transfer(nu, sigma), fwhm)
        assert other > measured


def test_fiber_lsf_robertson_2013():
    """The fiber constants reproduce Robertson (2013, §6), which defines the profile.

    For a projected circle of unit FWHM (radius 1/√3), Robertson's Figs 6
    and 7 give a Gaussian of FWHM 0.3259 as the blur that minimizes the
    final FWHM, at 0.9494, and one of FWHM 0.595 as restoring a final FWHM
    of 1.00. Measured: 0.94947 and 0.99998. The constants, per unit-FWHM
    circle, are a blur of FWHM 0.32591 and a final FWHM of 0.94947: the
    paper truncates the last digit.
    """
    from grasp.resolution import SIGMA_TO_FWHM
    radius = 1 / np.sqrt(3)
    # the constants, in Robertson's units
    assert kernels.FIBER_SIGMA_OVER_RADIUS * SIGMA_TO_FWHM * radius == pytest.approx(0.3259, abs=5e-5)
    assert kernels.FIBER_FWHM_OVER_RADIUS * radius == pytest.approx(0.9494, abs=1e-4)
    # Robertson's blurs, applied to the unit-FWHM circle
    for blur, final, tol in ((0.3259, 0.9494, 1e-4), (0.595, 1.00, 5e-4)):
        measured = _fwhm_from_transfer(lambda nu: kernels.projected_circle_transfer(nu, radius)
                                       * kernels.gaussian_transfer(nu, blur / SIGMA_TO_FWHM), 1.0)
        assert measured == pytest.approx(final, abs=tol)


@pytest.mark.parametrize("beta", [1.0, 2.0, 2.4174, 6.0])
def test_generalized_gaussian(beta):
    """Unit area and the requested FWHM; β = 2 is the Gaussian."""
    fwhm = 3.0
    t = np.linspace(-60, 60, 1_200_001)
    k = np.asarray(kernels.generalized_gaussian_profile(t, fwhm, beta))
    assert np.trapezoid(k, t) == pytest.approx(1, abs=1e-6)
    above = t[k >= k.max() / 2]
    assert above[-1] - above[0] == pytest.approx(fwhm, abs=2e-4)
    if beta == 2.0:
        from grasp.resolution import SIGMA_TO_FWHM
        core = np.abs(t) < 10 * fwhm
        gauss = kernels.gaussian_profile(t[core], fwhm / SIGMA_TO_FWHM)
        assert np.allclose(k[core], gauss, rtol=1e-12, atol=0)


def test_generalized_gaussian_aaomega():
    """Robertson's AAOmega fit, exp(-0.1854 |p|^2.4174), has FWHM 3.450 px."""
    beta = 2.4174
    alpha = 0.1854**(-1 / beta)
    fwhm = 2 * alpha * np.log(2)**(1 / beta)
    assert fwhm == pytest.approx(3.450, abs=1e-3)
    p = np.linspace(-6, 6, 25)
    k = np.asarray(kernels.generalized_gaussian_profile(p, fwhm, beta))
    assert np.allclose(k / k.max(), np.exp(-0.1854 * np.abs(p)**beta), rtol=1e-12)


def test_generalized_gaussian_shape_gradient():
    """Gradients with respect to FWHM and shape pass through a sampled kernel."""
    nu = jnp.linspace(0.0, 0.5, 40)
    t = np.linspace(-10, 10, 201)
    f = lambda fwhm, beta: kernels.sampled_transfer(
        nu, t, kernels.generalized_gaussian_profile(t, fwhm, beta)).real
    check_grads(f, (3.45, 2.4174), order=1)
