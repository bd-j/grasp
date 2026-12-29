"""Timing benchmarks: what each method costs, recorded and never asserted (PLAN.md Phase 3).

Opt-in: ``pytest -m timing``. ``-k`` runs a subset (``-k banded``,
``-k N1e5``), and ``-s`` prints a summary table at the end. Each case's
record goes into ``tests/timing_results/<host>-<platform>.json``
(gitignored), replacing any record with the same id, so a subset updates
the file. doc/benchmarks.md describes the results.

**Inputs.** Synthetic: ``N_in`` samples uniform in ln λ over 4000–8000 Å,
with white noise for the flux, since the cost does not depend on content.
For readings off any lattice, the same samples (or pixel edges) each moved
by up to ±0.3 of their spacing, at random.

**Cases.** Each has a kernel width ``w``, a dispersion in input samples,
and an output density:

- ``typical``: pixels uniform in ln λ, ``0.94 w`` samples wide, so 2.5 per
  FWHM of a Gaussian of σ = w, as an observed spectrum is sampled;
- ``dense``: pixels one input sample wide, as a smoothed spectrum kept on
  the input's grid is.

The outputs span the input less ``15 w + 40`` samples at each end, which
holds every method's reach, so the methods of one ``(N_in, w, density)``
share their outputs. Point samples are at the pixels' centers.

**Methods.** The plans, each called through `jax.jit` with a traced
Gaussian σ_v whose transfer function is computed inside, the input read as
band-limited (the default) unless named:

- ``fft_sample``: `pixels.PixelPlan`, point samples (the bare
  `fft.FFTPlan`); σ_v = w.
- ``pixel_fused``: `PixelPlan` averaging over the pixels, uniform in ln λ,
  so fused into the FFT's product; σ_v = w.
- ``pixel_segments``: `PixelPlan` over as many pixels, uniform in λ,
  averaged by segment sums; σ_v = w.
- ``banded_lsf_const``, ``banded_lsf_var``: `direct.BandedPlan` with a
  Gaussian `LSF` of σ = w samples at the outputs' middle, constant in Å
  (``const``) or ∝ λ² (``var``): its width in samples falls, or rises, by
  a factor 2 across the input. σ_v = w/4, for a first pass to trace.
- ``banded_lsf_var_sample``: the varying LSF, point samples. Dense outputs
  under an LSF are summed at `direct.KNOTS_PER_SIGMA` knots per σ and
  interpolated from them: here at ``w`` ≥ 20.
- ``banded_response_const``, ``banded_response_var``: `BandedPlan` with a
  `PRF`, ``G ⊗`` the pixel's top-hat (doc/lsf_and_prf.md), G as for the
  LSFs. Its weights come from inverting the transfer function, where a
  Gaussian LSF's are in closed form.

and, at w = 20, the other readings of the input, as point samples
(σ_v = w), each on the lattice above and off it: ``fft_linear``,
``fft_linear_off``, ``fft_cubic``, ``fft_cubic_off``; and pixel averages,
``fft_pixels`` (flat, on pixels uniform in ln λ), ``fft_pixels_off``
(flat, on moved edges) and ``fft_pixels_bandlimited``. Off a lattice the
readings' exact coefficients come from spreading (`grasp.spreading`). Then,
at w = 20 and typical density only, the same plans built by a
`grasp.Smoother` (``smoother_*``), to show what it adds. Then sedpy's
``smoothspec`` (``sedpy_*``), eager, at the pixels' centers, for scale:
``vel``, σ = w samples, and ``lsf``, the varying LSF; by FFT
(``fftsmooth=True``) and directly. They are skipped if sedpy is not
installed.

**Output evaluation** (PLAN.md D6). The default for band-limited inputs is
the exact evaluation. At w = 20, the FFT's outputs (``fft_sample``,
``pixel_fused``, ``pixel_segments``) are also timed with each setting in
`GRIDS`: the cubic B-spline from h/4 (the default for the other readings),
h/8 and h/2, and linear from h/32. Their ids end in the setting, such as
``-cubic4``.

**Measured.** Build: the constructor's wall time, once. Compile: the
first call less the fastest. Forward, and the value and gradient of the
outputs' sum of squares in the flux and σ_v (``grad``): the fastest and
the median of at least `MIN_RUNS` runs repeated for about `BUDGET`
seconds. Batches: `jax.vmap` over the flux and σ_v. sedpy, which runs
eagerly: the call only.

**Skipped,** and recorded with the reason, to keep a run to about 15
minutes on a 10-core CPU: outputs covering less than a quarter of the
input; banded plans or segment sums with more than `MAX_WEIGHTS`
weights, estimated; batches over `MAX_BATCH_SAMPLES` samples in all; and
sedpy's direct methods over `MAX_DIRECT` = N_out × N_in.

**Memory.** Segment sums at N_in = 10⁶ interpolated linearly from h/32
are the largest case, several GB to build and compile; on a smaller
machine, leave them out (``-k "not (segments and N1e6)"``).
"""

import json
import os
import platform
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import grasp
from grasp import LSF, PRF, Pixels, Samples, kernels
from grasp.direct import KNOTS_PER_SIGMA, NSIGMA, BandedPlan
from grasp.pixels import PixelPlan
from grasp.resolution import CKMS

pytestmark = pytest.mark.timing

RESULTS = Path(__file__).parent / "timing_results"

# the grid of cases
N_INS = (10_000, 100_000, 1_000_000)
WIDTHS = (2, 20, 200, 2000)
DENSITIES = ("typical", "dense")
BATCHES = (16, 128)
WAVE_RANGE = (4000.0, 8000.0)
# typical pixels are this many σ wide: 2.5 per FWHM
PIXEL_SIGMAS = 2 * np.sqrt(2 * np.log(2)) / 2.5

PLANS = ("fft_sample", "pixel_fused", "pixel_segments", "banded_lsf_const", "banded_lsf_var",
         "banded_lsf_var_sample", "banded_response_const", "banded_response_var")
SMOOTHERS = ("smoother_sample", "smoother_fused", "smoother_segments", "smoother_lsf_var",
             "smoother_response_var")
# the input's other readings, on a lattice and off one, at w = 20
READINGS = ("fft_linear", "fft_linear_off", "fft_cubic", "fft_cubic_off", "fft_pixels",
            "fft_pixels_off", "fft_pixels_bandlimited")
EAGER = ("sedpy_vel_fft", "sedpy_vel_direct", "sedpy_lsf_fft", "sedpy_lsf_direct")

# output evaluations timed at w = 20 besides the default (exact, for these
# band-limited inputs), as "<interpolation><upsample>"
GRIDS = ("cubic4", "cubic8", "cubic2", "linear32")
GRIDDED = ("fft_sample", "pixel_fused", "pixel_segments")
# interpolation taps per output, by interpolation (`fft.interpolation_taps`)
TAPS = dict(linear=2, cubic=4, bandlimited=14)

# repeats: at least MIN_RUNS, for about BUDGET seconds
MIN_RUNS = 3
BUDGET = 0.25
# limits on a case, beyond which it is skipped (see the module docstring)
MAX_WEIGHTS = 1e8
MAX_BATCH_SAMPLES = 2e6
MAX_DIRECT = 5e7


class Case(NamedTuple):
    """One benchmark: a method, an input size, a kernel width (samples), an output density, and an output grid.

    ``grid`` is an output interpolation and its upsampling, such as
    ``"cubic4"``, or ``""`` for the plans' defaults.
    """

    method: str
    n_in: int
    width: int
    density: str
    grid: str = ""

    @property
    def id(self):
        grid = f"-{self.grid}" if self.grid else ""
        return f"{self.method}-N1e{round(np.log10(self.n_in))}-w{self.width}-{self.density}{grid}"

    @property
    def grid_args(self):
        """The output evaluation's keywords for the plan, from ``grid``."""
        if not self.grid:
            return {}
        interpolation = self.grid.rstrip("0123456789")
        return dict(interpolation=interpolation, upsample=int(self.grid[len(interpolation):]))


CASES = ([Case(m, n, w, d) for m in PLANS + EAGER for n in N_INS for w in WIDTHS
          for d in DENSITIES]
         + [Case(m, n, 20, d) for m in READINGS for n in N_INS for d in DENSITIES]
         + [Case(m, n, 20, "typical") for m in SMOOTHERS for n in N_INS]
         + [Case(m, n, 20, d, g) for m in GRIDDED for n in N_INS for d in DENSITIES
            for g in GRIDS])


class Setup(NamedTuple):
    """A case's input and outputs; widths in samples, wavelengths in Å."""

    wave: np.ndarray
    wave_off: np.ndarray
    flux: np.ndarray
    dlnwave: float
    edges_in: np.ndarray
    edges_in_off: np.ndarray
    edges: np.ndarray
    edges_lambda: np.ndarray
    centers: np.ndarray
    lsf_const: LSF
    lsf_var: LSF
    response_const: PRF
    response_var: PRF


def margin(width):
    """Samples at each end of the input that the outputs leave for every method's reach."""
    return 15 * width + 40


def setup(case):
    """The input and outputs of ``case`` (see the module docstring)."""
    n_in, w = case.n_in, case.width
    ln_lo, ln_hi = np.log(WAVE_RANGE)
    dln = (ln_hi - ln_lo) / (n_in - 1)
    wave = np.exp(ln_lo + dln * np.arange(n_in))
    flux = 1.0 + 0.1 * np.random.default_rng(1).standard_normal(n_in)
    # the same samples, each moved by up to ±0.3 of the spacing: on no lattice
    wave_off = np.exp(ln_lo + dln * (np.arange(n_in)
                                     + 0.3 * np.random.default_rng(2).uniform(-1, 1, n_in)))
    # the input as pixel averages: pixels one sample wide centered on the
    # samples, and their inner edges moved likewise
    edges_in = np.exp(ln_lo + dln * (np.arange(n_in + 1) - 0.5))
    moved = 0.3 * np.random.default_rng(3).uniform(-1, 1, n_in + 1)
    moved[[0, -1]] = 0.0
    edges_in_off = np.exp(ln_lo + dln * (np.arange(n_in + 1) - 0.5 + moved))

    # pixels uniform in ln λ over the input less the margins, and as many uniform in λ
    px = PIXEL_SIGMAS * w if case.density == "typical" else 1.0
    first, last = margin(w), n_in - 1 - margin(w)
    n_out = int((last - first) / px)
    edges = np.exp(ln_lo + dln * (first + px * np.arange(n_out + 1)))
    edges_lambda = np.linspace(edges[0], edges[-1], n_out + 1)
    centers = np.sqrt(edges[1:] * edges[:-1])

    # Gaussians of w samples at the outputs' middle: constant in Å, or ∝ λ²; and
    # pixel responses, G ⊗ the pixel's top-hat, q λ wide
    lam_mid = np.sqrt(edges[0] * edges[-1])
    s_mid = w * lam_mid * dln
    var = lambda lam: s_mid * (np.asarray(lam) / lam_mid) ** 2
    q = px * dln
    tophat = lambda nu, lam: kernels.tophat_transfer(nu, q * lam)
    half = lambda lam: q * np.asarray(lam) / 2
    return Setup(wave, wave_off, flux, dln, edges_in, edges_in_off, edges, edges_lambda, centers,
                 LSF(sigma_lambda=s_mid), LSF(sigma_lambda=var),
                 PRF(sigma_lambda=s_mid, transfer=tophat, reach=half),
                 PRF(sigma_lambda=var, transfer=tophat, reach=half))


def too_wide(case):
    """Whether the outputs of ``case`` would cover less than a quarter of its input."""
    return 2 * margin(case.width) > 0.75 * case.n_in


def skip_reason(case, s):
    """Why ``case``, with setup ``s``, is skipped (module docstring), or None."""
    n_out = s.centers.size
    banded = "banded" in case.method or case.method in ("smoother_lsf_var",
                                                         "smoother_response_var")
    if banded:
        # each output reads NSIGMA σ each side, σ up to √2 w, on a handoff grid
        # upsampled until σ spans 1.5 of its steps; dense outputs under an LSF
        # are summed at KNOTS_PER_SIGMA knots per σ instead (direct.BandedPlan)
        factor = max(1, int(np.ceil(1.5 / (case.width / np.sqrt(2)))))
        sums = n_out
        if case.density == "dense" and "response" not in case.method:
            sums = min(n_out, KNOTS_PER_SIGMA * n_out / case.width)
        weights = sums * 2 * NSIGMA * np.sqrt(2) * case.width * factor
        if weights > MAX_WEIGHTS:
            return f"about {weights:.1e} banded weights > MAX_WEIGHTS"
    if case.method.endswith("segments"):
        # per pixel, one weight per node of the grid it spans (exact: twice the
        # working grid; else h/upsample), plus the interpolation's taps
        grid = case.grid_args
        interpolation = grid.get("interpolation", "bandlimited")
        per_sample = grid.get("upsample", 2)
        steps = np.diff(np.log(s.edges_lambda)).max() / s.dlnwave * per_sample
        weights = n_out * (steps + TAPS[interpolation])
        if weights > MAX_WEIGHTS:
            return f"about {weights:.1e} segment-sum weights > MAX_WEIGHTS"
    if case.method.startswith("sedpy") and case.method.endswith("direct"):
        if n_out * case.n_in > MAX_DIRECT:
            return f"N_out × N_in = {n_out * case.n_in:.1e} > MAX_DIRECT"
    return None


def repeat(fn):
    """The fastest and median wall time (ms) of ``fn()``, and the number of runs."""
    times = []
    start = time.perf_counter()
    while len(times) < MIN_RUNS or time.perf_counter() - start < BUDGET:
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        times.append(time.perf_counter() - t0)
    return dict(ms=1e3 * min(times), median_ms=1e3 * float(np.median(times)), runs=len(times))


def jitted(fn, *args):
    """Compile time (ms), as the first call less the fastest, and `repeat` of a jitted ``fn``."""
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = 1e3 * (time.perf_counter() - t0)
    costs = repeat(lambda: fn(*args))
    return dict(compile_ms=first - costs["ms"], **costs)


def build(case, s):
    """The plan or `Smoother` for ``case``, and its traced σ_v (km/s)."""
    w, dv = case.width, CKMS * s.dlnwave
    sigma_v = (w if case.method.startswith(("fft", "pixel", "smoother_s", "smoother_f"))
               else w / 4) * dv
    reach = NSIGMA * sigma_v
    source = Samples(s.wave)
    samples, pixels, pixels_lambda = Samples(s.centers), Pixels(s.edges), Pixels(s.edges_lambda)
    match case.method:
        case "fft_sample":
            plan = PixelPlan(source, samples, "velocity", reach, **case.grid_args)
        case "pixel_fused":
            plan = PixelPlan(source, pixels, "velocity", reach, **case.grid_args)
        case "pixel_segments":
            plan = PixelPlan(source, pixels_lambda, "velocity", reach, **case.grid_args)
        case "fft_linear" | "fft_cubic":
            plan = PixelPlan(Samples(s.wave, reading=case.method[4:]), samples, "velocity", reach)
        case "fft_linear_off" | "fft_cubic_off":
            plan = PixelPlan(Samples(s.wave_off, reading=case.method[4:-4]), samples, "velocity",
                             reach)
        case "fft_pixels":
            plan = PixelPlan(Pixels(s.edges_in), samples, "velocity", reach)
        case "fft_pixels_off":
            plan = PixelPlan(Pixels(s.edges_in_off), samples, "velocity", reach)
        case "fft_pixels_bandlimited":
            plan = PixelPlan(Pixels(s.edges_in, reading="bandlimited"), samples, "velocity",
                             reach)
        case "banded_lsf_const":
            plan = BandedPlan(source, pixels, "velocity", reach, s.lsf_const)
        case "banded_lsf_var":
            plan = BandedPlan(source, pixels, "velocity", reach, s.lsf_var)
        case "banded_lsf_var_sample":
            plan = BandedPlan(source, samples, "velocity", reach, s.lsf_var)
        case "banded_response_const":
            plan = BandedPlan(source, pixels, "velocity", reach, s.response_const)
        case "banded_response_var":
            plan = BandedPlan(source, pixels, "velocity", reach, s.response_var)
        case "smoother_sample":
            plan = grasp.Smoother(source, samples, bounds=dict(sigma_v=sigma_v))
        case "smoother_fused":
            plan = grasp.Smoother(source, pixels, bounds=dict(sigma_v=sigma_v))
        case "smoother_segments":
            plan = grasp.Smoother(source, pixels_lambda, bounds=dict(sigma_v=sigma_v))
        case "smoother_lsf_var":
            plan = grasp.Smoother(source, pixels, bounds=dict(sigma_v=sigma_v), lsf=s.lsf_var)
        case "smoother_response_var":
            plan = grasp.Smoother(source, pixels, bounds=dict(sigma_v=sigma_v),
                                  prf=s.response_var)
    return plan, sigma_v


def describe(plan):
    """Sizes that set a plan's cost: its FFT's length and upsampled grid, and its static weights."""
    plan = plan.plan if isinstance(plan, grasp.Smoother) else plan
    fft = plan.plan
    info = dict(fft_n=fft.n, fine_points=fft.n * fft.oversample_out,
                interpolation=fft.interpolation)
    if fft._spread is not None:
        # spreading: the weights of every piece and node it reaches
        info.update(spread_weights=int(sum(w.size for w in fft._spread["w"])))
    if isinstance(plan, BandedPlan):
        info.update(handoff_factor=plan.factor, weights=int(plan._weight.size),
                    knots=None if plan.knots is None else int(plan.knots.size))
    elif not plan.fused and isinstance(plan.target, Pixels):
        info.update(weights=int(plan._weight.size))
    return info


def time_jitted(case, s):
    """Build, compile, forward, gradient and batch costs of a plan or `Smoother`."""
    t0 = time.perf_counter()
    plan, sigma_v = build(case, s)
    record = dict(build_ms=1e3 * (time.perf_counter() - t0), **describe(plan))
    if isinstance(plan, grasp.Smoother):
        call = lambda f, sv: plan(f, sigma_v=sv)
    else:
        call = lambda f, sv: plan(f, kernels.gaussian_transfer(plan.nu, sv))
    flux = jnp.asarray(s.flux)
    record["forward"] = jitted(jax.jit(call), flux, sigma_v)
    loss = lambda f, sv: jnp.sum(call(f, sv) ** 2)
    record["grad"] = jitted(jax.jit(jax.value_and_grad(loss, argnums=(0, 1))), flux, sigma_v)
    if not isinstance(plan, grasp.Smoother):
        batched = jax.jit(jax.vmap(call))
        for b in BATCHES:
            if b * case.n_in > MAX_BATCH_SAMPLES:
                continue
            fluxes = flux * (1 + 0.01 * jnp.arange(b))[:, None]
            sigmas = sigma_v * (1 - 0.001 * jnp.arange(b))
            record[f"batch{b}"] = jitted(batched, fluxes, sigmas)
    return record


def time_eager(case, s):
    """Call costs of sedpy's ``smoothspec``, which runs eagerly."""
    sedpy = pytest.importorskip("sedpy.smoothing")
    sigma_v = case.width * CKMS * s.dlnwave
    _, kind, how = case.method.split("_")
    resolution = sigma_v if kind == "vel" else s.lsf_var.sigma_function()(s.wave)
    fn = lambda: sedpy.smoothspec(s.wave, s.flux, resolution, outwave=s.centers,
                                  smoothtype=kind, fftsmooth=how == "fft")
    return dict(call=repeat(fn))


def versions():
    """Versions of what the timings depend on."""
    out = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
               grasp_commit=subprocess.run(["git", "describe", "--always", "--dirty"],
                                           capture_output=True, text=True,
                                           cwd=Path(__file__).parent).stdout.strip())
    try:
        import sedpy
        out["sedpy"] = getattr(sedpy, "__version__", "unknown")
    except ImportError:
        pass
    return out


def summary(run):
    """A table of this run's records: costs in ms, batches per spectrum."""
    head = (f"{'case':46s} {'N_out':>7s} {'build':>9s} {'compile':>9s} {'forward':>9s} "
            f"{'grad':>9s} {'b16/spec':>9s} {'b128/spec':>9s}")
    lines = ["", head, "-" * len(head)]
    fmt = lambda x: f"{x:9.3g}" if x is not None else f"{'':9s}"
    for name, r in run.items():
        if "skipped" in r:
            lines.append(f"{name:46s} skipped: {r['skipped']}")
            continue
        get = lambda key, field="ms": r[key][field] if key in r else None
        per = lambda b: get(f"batch{b}") / b if f"batch{b}" in r else None
        forward = get("forward") if "forward" in r else get("call")
        lines.append(f"{name:46s} {r['n_out']:7d} {fmt(r.get('build_ms'))} "
                     f"{fmt(get('forward', 'compile_ms'))} {fmt(forward)} {fmt(get('grad'))} "
                     f"{fmt(per(16))} {fmt(per(128))}")
    return "\n".join(lines)


@pytest.fixture(scope="module")
def results():
    """This run's records by case id; written into the results file, and summarized, at the end."""
    device = jax.devices()[0]
    path = RESULTS / f"{socket.gethostname().split('.')[0]}-{device.platform}.json"
    data = json.loads(path.read_text()) if path.exists() else dict(records={})
    run = {}
    yield run
    data.update(host=socket.gethostname(), device=device.device_kind,
                machine=platform.platform(), cpus=os.cpu_count(), versions=versions())
    data["records"].update(run)
    RESULTS.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1))
    print(summary(run))
    print(f"\nwritten to {path}")


@pytest.mark.parametrize("case", CASES, ids=[c.id for c in CASES])
def test_timing(case, results):
    """Record what ``case`` costs; assert nothing."""
    record = dict(case._asdict(), date=datetime.now().isoformat(timespec="seconds"))
    if too_wide(case):
        reason = "the outputs would cover less than a quarter of the input"
        results[case.id] = dict(record, skipped=reason)
        pytest.skip(reason)
    s = setup(case)
    record["n_out"] = int(s.centers.size)
    if reason := skip_reason(case, s):
        results[case.id] = dict(record, skipped=reason)
        pytest.skip(reason)
    timer = time_eager if case.method in EAGER else time_jitted
    results[case.id] = dict(record, **timer(case, s))
    jax.clear_caches()
