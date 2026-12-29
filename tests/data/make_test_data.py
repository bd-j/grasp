"""Regenerate the grasp test data in tests/data from local source files.

Run from the repository root in the ``grasp`` environment::

    python tests/data/make_test_data.py

It reads the C3K v2.3 native spectra and the JWST NIRSpec dispersion tables
from the paths below, needs h5py and astropy, and takes roughly half an hour.
See tests/data/README.md for what is produced and where the instrument values
come from.

Every truth is computed from the *native* spectrum with `grasp.reference`.
Native cutouts that grasp reads as band-limited by default (those for
velocity LSFs: XSL, UVES) are read the same way, on SYNTHE's own lattice, by
`reference.bandlimited`; every other use of the native spectrum reads it as
piecewise-linear. Each truth records its reading. Then, in two stages:

1. physical broadening (velocity dispersion or rotation), in the rest frame,
   evaluated on a fine grid uniform in ln λ;
2. the instrument LSF, in the observed frame, averaged over each output pixel
   by Gauss-Legendre quadrature.

Each truth is computed twice, the second time with the stage-1 grid step and
the pixel sub-intervals halved; the finer result is stored and the largest
relative difference between the two is recorded as its convergence.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

from grasp.reference import NSIGMA, SINC_HALF, bandlimited, convolve, pixel_average
from grasp.resolution import CKMS, SIGMA_TO_FWHM

sys.path.insert(0, str(Path(__file__).parents[1]))
from testdata import DATA, log_grid  # noqa: E402

# --- sources -----------------------------------------------------------------

C3K_FILE = (Path.home() / "Projects/c3k-fsps-lib/output/c3k_v2.3/vt10_allfal/spec"
            / "c3k_v2.3_feh+0.00_afe+0.0.spec.h5")
# SYNTHE's grid is uniform in ln(λ / nm), in steps of ln(1 + 1/RESOLU) with
# RESOLU = 300,000 (synthe.for); the file stores its wavelengths in Å, rounded
# to 1e-4 Å, so within 0.004 steps of it
SYNTHE_RATIOLG = np.log1p(1 / 300_000)

# local copies of the JDox ETC dispersion tables, byte-identical (md5) to the
# files downloaded from these URLs on 2026-11-11
NIRSPEC_FITS = str(Path.home() / "Projects/sandbox/mj/bluejay/jwst_nirspec_{}_disp.fits")
JDOX = "https://jwst-docs.stsci.edu/files/216455634"
NIRSPEC_URLS = {
    "prism": f"{JDOX}/216455648/1/1762452062676/jwst_nirspec_prism_disp.fits",
    "g140m": f"{JDOX}/216455646/1/1762452062329/jwst_nirspec_g140m_disp.fits",
    "g235m": f"{JDOX}/216455645/1/1762452062162/jwst_nirspec_g235m_disp.fits",
    "g395m": f"{JDOX}/216455644/1/1762452061971/jwst_nirspec_g395m_disp.fits",
}
# nominal observed ranges (µm) of PRISM/CLEAR, G140M/F100LP, G235M/F170LP, G395M/F290LP
NIRSPEC_RANGES = {"prism": (0.60, 5.30), "g140m": (0.97, 1.89),
                  "g235m": (1.66, 3.17), "g395m": (2.87, 5.27)}

# --- choices -------------------------------------------------------------------

# stars: the C3K grid point nearest to (Teff, logg)
STARS = {"sun": (5800, 4.4), "kgiant": (4500, 2.0), "adwarf": (9500, 4.0),
         "mdwarf": (3500, 5.0)}
# composite "galaxy": weights applied to each star's F_λ normalized at 5500 Å
COMPOSITE = {"adwarf": 0.2, "sun": 0.4, "kgiant": 0.3, "mdwarf": 0.1}
# limb darkening for all rotation cases
EPSILON = 0.6
# intermediate-resolution inputs are sampled at this many pixels per FWHM
PX_PER_FWHM = 5
# truth resolution: stage-1 grid step as a fraction of the narrowest total
# kernel dispersion, and pixel sub-interval as a fraction of it
STEP_FRACTION = 0.01
SUB_FRACTION = 0.5
# band-limited readings of native cutouts: fine points per native step (doubled
# with the stage-1 step), integrated piecewise-linearly (reference.bandlimited)
FINE = 64

# rest-frame input spectra: native cutouts, uniform-resolution inputs, and
# inputs stitched from segments of different resolution
#   uniform: (mix, R = λ/FWHM, lo, hi)
#   segments: (kind, lo, hi, value) with value R (velocity) or FWHM in Å (wavelength)
INPUTS = {
    "composite_R10k_opt": dict(mix="composite", R=10_000, lo=3300, hi=7800),
    "composite_R10k_nir": dict(mix="composite", R=10_000, lo=7000, hi=25_000),
    "composite_R15k_desi": dict(mix="composite", R=15_000, lo=3000, hi=9950),
    "composite_R3k_prism": dict(mix="composite", R=3000, lo=3000, hi=25_000),
    # copies segments_R3K.yml of c3k-fsps-lib (2 px per FWHM)
    "composite_r3k_like": dict(mix="composite", px_per_fwhm=2, segments=[
        ("velocity", 3000, 9100, 3000), ("velocity", 9100, 24_000, 500)]),
    "composite_mixed_stitch": dict(mix="composite", px_per_fwhm=5, segments=[
        ("velocity", 3000, 6000, 10_000), ("wavelength", 6000, 10_000, 1.0)]),
    "native_sun_cahk": dict(mix="sun", lo=3830, hi=4070),
    "native_kgiant_cahk": dict(mix="kgiant", lo=3830, hi=4070),
    "native_adwarf_cahk": dict(mix="adwarf", lo=3830, hi=4070),
    "native_sun_halpha": dict(mix="sun", lo=6500, hi=6630),
    "native_adwarf_halpha": dict(mix="adwarf", lo=6500, hi=6630),
    "native_sun_cat": dict(mix="sun", lo=8430, hi=8720),
    "native_kgiant_cat": dict(mix="kgiant", lo=8430, hi=8720),
    "native_sun_co": dict(mix="sun", lo=22_750, hi=23_450),
    "native_kgiant_co": dict(mix="kgiant", lo=22_750, hi=23_450),
    # NGSL's Moffat LSF cannot be subtracted in quadrature, so its inputs are native
    "native_sun_ngsl430": dict(mix="sun", lo=3750, hi=4350),
    "native_mdwarf_ngsl750": dict(mix="mdwarf", lo=6320, hi=6980),
}

# truth cases: (instrument, input, [(z, sigma_v [km/s], vsini [km/s]), ...]),
# optionally with a fourth element, a suffix for the file name. All parameter
# sets in a case share the pixels whose kernels fit inside the input at every z.
ROTATION = [(0, 0, 0), (0, 0, 5), (0, 0, 50), (0, 0, 300)]
CASES = [
    ("miles", "composite_R10k_opt", [(0, 0, 0), (0, 50, 0), (0, 150, 0), (0, 400, 0)]),
    ("ngsl_g430l", "native_sun_ngsl430", [(0, 0, 0)]),
    ("ngsl_g750l", "native_mdwarf_ngsl750", [(0, 0, 0)]),
    ("desi", "composite_R15k_desi", [(0, 0, 0), (0, 150, 0)]),
    ("desi", "composite_R15k_desi", [(0.5, 150, 0)], "_z0.5"),
    ("prism", "composite_R3k_prism", [(1.1, 0, 0), (1.1, 150, 0)]),
    ("g140m", "composite_R10k_nir", [(0, 0, 0), (0, 150, 0), (0.3, 150, 0)]),
    ("g235m", "composite_R10k_nir", [(0.3, 0, 0), (0.3, 150, 0)]),
    ("g395m", "composite_R10k_nir", [(1.2, 0, 0), (1.2, 150, 0)]),
    ("prism", "composite_r3k_like", [(1.1, 0, 0)]),
    ("none", "composite_r3k_like", [(0, 400, 0)]),
    ("miles", "composite_mixed_stitch", [(0, 0, 0)]),
    ("desi", "composite_mixed_stitch", [(0, 0, 0)]),
    ("xsl_uvb", "native_sun_cahk", ROTATION),
    ("xsl_uvb", "native_kgiant_cahk", [(0, 0, 0)]),
    ("xsl_vis", "native_sun_cat", ROTATION),
    ("xsl_vis", "native_kgiant_cat", [(0, 0, 0)]),
    ("xsl_nir", "native_sun_co", ROTATION),
    ("xsl_nir", "native_kgiant_co", [(0, 0, 0)]),
    ("uves_cahk", "native_sun_cahk", ROTATION),
    ("uves_cahk", "native_adwarf_cahk", ROTATION),
    ("uves_halpha", "native_sun_halpha", ROTATION),
    ("uves_halpha", "native_adwarf_halpha", ROTATION),
]
# point-sampled output for the instrument-free case (log grid, km/s step)
NONE_GRID = (3300.0, 23_000.0, 50.0)


# --- native spectra ----------------------------------------------------------

def read_native():
    """Read the native C3K stars and build the composite, as F_λ.

    Returns
    -------
    wave : ndarray
        Native wavelengths (Å).
    spectra : dict
        F_λ of each star and of the composite, normalized to ~1 at 5500 Å.
    params : dict
        (Teff, logg) of the chosen grid point for each star.
    """
    import h5py

    with h5py.File(C3K_FILE, "r") as f:
        wave = f["wavelengths"][:]
        p = f["parameters"][:]
        spectra, params = {}, {}
        for name, (teff, logg) in STARS.items():
            # nearest grid point, weighting log Teff and logg comparably
            i = np.argmin(((p["logt"] - np.log10(teff)) / 0.01)**2 + ((p["logg"] - logg) / 0.5)**2)
            fnu = f["spectra"][i].astype(float)
            flam = fnu / wave**2
            norm = np.median(flam[(wave > 5450) & (wave < 5550)])
            spectra[name] = flam / norm
            params[name] = (10**p["logt"][i], p["logg"][i])
    spectra["composite"] = sum(w * spectra[k] for k, w in COMPOSITE.items())
    return wave, spectra, params


def synthe_lattice(wave):
    """ln λ of native wavelengths moved onto SYNTHE's lattice, of which they are rounded copies."""
    k = np.log(wave / 10) / SYNTHE_RATIOLG
    if np.max(np.abs(k - np.round(k))) > 0.005:
        raise ValueError("these wavelengths are not rounded copies of SYNTHE's lattice")
    return np.log(10) + np.round(k) * SYNTHE_RATIOLG


# --- inputs ------------------------------------------------------------------

def smooth_segment(wave, flux, kind, lo, hi, value, px_per_fwhm):
    """Smooth the native spectrum to one resolution and sample it.

    Parameters
    ----------
    wave, flux : ndarray
        Native spectrum.
    kind : str
        ``"velocity"`` (``value`` is R = λ/FWHM) or ``"wavelength"``
        (``value`` is the FWHM in Å).
    lo, hi : float
        Requested range (Å); it is shrunk so the kernel fits inside the native range.
    value : float
        R or FWHM, see ``kind``.
    px_per_fwhm : float
        Sampling of the output grid.

    Returns
    -------
    grid : ndarray
        Output wavelengths; uniform in ln λ (velocity) or λ (wavelength).
    smoothed : ndarray
        Smoothed flux on ``grid``.
    start, step : float
        ``grid`` is ``log_grid(start, step, n)`` (velocity) or
        ``start + step * arange(n)`` (wavelength).
    """
    match kind:
        case "velocity":
            sigma = 1 / (value * SIGMA_TO_FWHM)
            start = np.log(max(lo, wave[0] * np.exp(NSIGMA * sigma) * (1 + 1e-9)))
            stop = np.log(min(hi, wave[-1] * np.exp(-NSIGMA * sigma)))
            step = 1 / (value * px_per_fwhm)
            grid = log_grid(start, step, int((stop - start) / step) + 1)
            smoothed = convolve(np.log(wave), flux, np.log(grid), "gaussian", sigma)
        case "wavelength":
            sigma = value / SIGMA_TO_FWHM
            start = max(lo, wave[0] + NSIGMA * sigma + 1e-6)
            stop = min(hi, wave[-1] - NSIGMA * sigma)
            step = value / px_per_fwhm
            grid = start + step * np.arange(int((stop - start) / step) + 1)
            smoothed = convolve(wave, flux, grid, "gaussian", sigma)
    return grid, smoothed, start, step


def make_input(name, spec, wave, spectra):
    """Build and save one input spectrum; return (wave, flux)."""
    flux = spectra[spec["mix"]]
    out = dict(mix=spec["mix"])
    if "segments" in spec:
        # stitched from segments, each smoothed from the native spectrum
        parts = [smooth_segment(wave, flux, *seg, spec["px_per_fwhm"])[:2]
                 for seg in spec["segments"]]
        # each segment ends where the next begins
        bounds = [seg[2] for seg in spec["segments"][:-1]]
        keep = [g < b for (g, _), b in zip(parts, bounds)] + [np.ones(len(parts[-1][0]), bool)]
        grid = np.concatenate([g[k] for (g, _), k in zip(parts, keep)])
        smoothed = np.concatenate([s[k] for (_, s), k in zip(parts, keep)])
        kinds, los, his, values = zip(*spec["segments"])
        out.update(wave=grid, flux=smoothed, seg_kind=np.array(kinds),
                   seg_lo=np.array(los, float), seg_hi=np.array(his, float),
                   seg_value=np.array(values, float))
    elif "R" in spec:
        # uniform resolution, uniform in ln λ: stored compactly, and rebuilt by
        # the loader with the same expression that made `grid`
        grid, smoothed, start, step = smooth_segment(wave, flux, "velocity", spec["lo"],
                                                     spec["hi"], spec["R"], PX_PER_FWHM)
        out.update(ln_wave0=start, dln_wave=step, flux=smoothed, R=spec["R"])
    else:
        # native cutout
        sel = (wave >= spec["lo"]) & (wave <= spec["hi"])
        grid, smoothed = wave[sel], flux[sel]
        out.update(wave=grid, flux=smoothed)
    np.savez_compressed(DATA / "inputs" / f"{name}.npz", **out)
    return grid, smoothed


# --- instruments -------------------------------------------------------------

def linear_edges(lo, hi, step):
    """Edges of pixels of width ``step`` starting at ``lo`` and ending at or before ``hi``."""
    return lo + step * np.arange(int((hi - lo) / step) + 1)


def log_edges(lo, hi, dv):
    """Edges of pixels of constant velocity width ``dv`` (km/s) within [lo, hi]."""
    step = dv / CKMS
    return log_grid(np.log(lo), step, int(np.log(hi / lo) / step) + 1)


def dispersion_edges(wave, dlds, lo, hi):
    """Detector pixel edges from a dispersion table, within [lo, hi].

    The detector coordinate is ``s = ∫ dλ / (dλ/ds)``; edges are at unit steps
    in ``s``.
    """
    s = np.concatenate([[0.0], np.cumsum(np.diff(wave) * 0.5 * (1 / dlds[1:] + 1 / dlds[:-1]))])
    s_lo, s_hi = np.interp([lo, hi], wave, s)
    return np.interp(s_lo + np.arange(int(s_hi - s_lo) + 1), s, wave)


def write_nirspec_tables():
    """Convert the JDox NIRSpec FITS tables to text, recording their provenance."""
    from astropy.io import fits

    for name, url in NIRSPEC_URLS.items():
        path = Path(NIRSPEC_FITS.format(name))
        tab = fits.getdata(path, 1)
        cols = np.column_stack([tab["WAVELENGTH"], tab["DLDS"], tab["R"]]).astype(float)
        header = "\n".join([
            f"JWST NIRSpec {name.upper()} dispersion and resolving power (JDox ETC reference table)",
            f"source: {url}",
            f"md5 of source FITS: {hashlib.md5(path.read_bytes()).hexdigest()}",
            "R = wavelength / (2.2 * dlds): a 2.2-pixel FWHM resolution element (FITS DESCRIP)",
            "columns: wavelength [micron], dlds [micron/pixel], R"])
        np.savetxt(DATA / "instruments" / f"nirspec_{name}.txt", cols, fmt="%.10e",
                   header=header)


def instruments():
    """Instrument LSFs and output pixel edges, in the observed frame.

    Each LSF is one of four kinds:

    + ``"wavelength"`` - Gaussian, constant ``sigma`` in Å.
    + ``"velocity"`` - Gaussian, constant ``sigma`` in km/s.
    + ``"table"`` - Gaussian with ``R = λ/FWHM`` interpolated linearly in a
      (``wave``, ``R``) table.
    + ``"moffat"`` - Moffat of core ``fwhm`` and index ``beta`` in Å,
      truncated at ``cutoff`` Å and renormalized.

    Sources for every value are in tests/data/README.md.
    """
    uves = CKMS / (80_000 * SIGMA_TO_FWHM)
    xsl_pixel = CKMS / 30_000
    inst = {
        "miles": dict(kind="wavelength", sigma=2.5 / SIGMA_TO_FWHM,
                      edges=linear_edges(3525 - 0.45, 7500 + 0.45, 0.9)),
        # measured Moffat LSFs, truncated at ±15 detector pixels
        "ngsl_g430l": dict(kind="moffat", fwhm=3.54, beta=1.52, cutoff=15 * 2.747,
                           edges=linear_edges(3800, 4300, 2.747)),
        "ngsl_g750l": dict(kind="moffat", fwhm=8.38, beta=1.52, cutoff=15 * 4.879,
                           edges=linear_edges(6400, 6900, 4.879)),
        "xsl_uvb": dict(kind="velocity", sigma=13.0, edges=log_edges(3850, 4050, xsl_pixel)),
        "xsl_vis": dict(kind="velocity", sigma=11.0, edges=log_edges(8450, 8700, xsl_pixel)),
        "xsl_nir": dict(kind="velocity", sigma=16.0,
                        edges=log_edges(22_800, 23_400, xsl_pixel)),
        "uves_cahk": dict(kind="velocity", sigma=uves, edges=linear_edges(3900, 4000, 0.1)),
        "uves_halpha": dict(kind="velocity", sigma=uves, edges=linear_edges(6530, 6600, 0.1)),
        # nominal: continuous, piecewise linear through the per-arm ranges of R
        "desi": dict(kind="table", wave=np.array([3600.0, 5780.0, 7570.0, 9824.0]),
                     R=np.array([2000.0, 3200.0, 4100.0, 5000.0]),
                     edges=linear_edges(3600 - 0.4, 9824 + 0.4, 0.8)),
    }
    for name, (lo, hi) in NIRSPEC_RANGES.items():
        wave, dlds, R = np.loadtxt(DATA / "instruments" / f"nirspec_{name}.txt").T
        inst[name] = dict(kind="table", wave=wave * 1e4, R=R,
                          edges=dispersion_edges(wave * 1e4, dlds * 1e4, lo * 1e4, hi * 1e4))
    return inst


def lsf_sigma_ln(inst, lam):
    """Instrumental dispersion in ln λ at observed wavelengths ``lam``.

    For the Moffat this is the dispersion of a Gaussian with the same core
    FWHM; it only sets step sizes, never the kernel.
    """
    match inst["kind"]:
        case "velocity":
            return np.full(np.shape(lam), inst["sigma"] / CKMS)
        case "wavelength":
            return inst["sigma"] / lam
        case "table":
            return 1 / (np.interp(lam, inst["wave"], inst["R"]) * SIGMA_TO_FWHM)
        case "moffat":
            return inst["fwhm"] / SIGMA_TO_FWHM / lam


def lsf_range(inst, lam, k):
    """Wavelengths spanned by the instrument kernel at ``lam``.

    Gaussian kernels are taken out to ``k`` dispersions, symmetric in the
    kernel's own coordinate (ln λ for velocity kernels, λ otherwise); the
    truncated Moffat ends at its cutoff.
    """
    match inst["kind"]:
        case "velocity":
            sig = lsf_sigma_ln(inst, lam)
            return lam * np.exp(-k * sig), lam * np.exp(k * sig)
        case "moffat":
            return lam - inst["cutoff"], lam + inst["cutoff"]
        case _:
            sig = lsf_sigma_ln(inst, lam)
            return lam * (1 - k * sig), lam * (1 + k * sig)


def lsf_kernel(inst, lam):
    """Coordinate transform and `convolve` arguments for the instrument kernel at ``lam``."""
    match inst["kind"]:
        case "velocity":
            return np.log, dict(kernel="gaussian", width=inst["sigma"] / CKMS)
        case "wavelength":
            return (lambda x: x), dict(kernel="gaussian", width=inst["sigma"])
        case "table":
            return (lambda x: x), dict(kernel="gaussian", width=lam * lsf_sigma_ln(inst, lam))
        case "moffat":
            return (lambda x: x), dict(kernel="moffat", width=inst["fwhm"],
                                       beta=inst["beta"], cutoff=inst["cutoff"])


# --- truths ------------------------------------------------------------------

def physical(sigma_v, vsini):
    """Support (half-width) and equivalent dispersion of the stage-1 kernel, in ln λ."""
    if sigma_v and vsini:
        raise ValueError("cases combine at most one of sigma_v and vsini")
    if vsini:
        # the Gray profile's dispersion in units of its half-width
        c1 = 2 * (1 - EPSILON) / (np.pi * (1 - EPSILON / 3))
        c2 = EPSILON / (2 * (1 - EPSILON / 3))
        return vsini / CKMS, vsini / CKMS * np.sqrt(c1 * np.pi / 8 + c2 * 4 / 15)
    return NSIGMA * sigma_v / CKMS, sigma_v / CKMS


def trim_pixels(edges, inst, z, support_a, coverage):
    """Keep the contiguous pixels whose kernels fit inside the input coverage."""
    lo, hi = lsf_range(inst, edges, 1.05 * NSIGMA)
    lo_ok = lo[:-1] / (1 + z) * np.exp(-support_a) > coverage[0]
    hi_ok = hi[1:] / (1 + z) * np.exp(support_a) < coverage[1]
    good = np.flatnonzero(lo_ok & hi_ok)
    if len(good) == 0 or np.any(np.diff(good) != 1):
        raise ValueError("no contiguous set of pixels fits inside the input")
    return edges[good[0]:good[-1] + 2]


def truth(wave, flux, inst, edges, z, sigma_v, vsini, refine, reading):
    """Pixel-averaged truth for one parameter set, from the native spectrum.

    Parameters
    ----------
    wave, flux : ndarray
        Native spectrum (rest frame).
    inst : dict
        Instrument, see `instruments`.
    edges : ndarray
        Observed-frame pixel edges (Å).
    z, sigma_v, vsini : float
        Redshift, velocity dispersion (km/s) and v sin i (km/s).
    refine : int
        1 or 2; halves the stage-1 grid step and pixel sub-intervals when 2,
        and the fine grid of a band-limited reading.
    reading : str
        ``"bandlimited"`` (on SYNTHE's lattice) or ``"linear"``.

    Returns
    -------
    out : ndarray
        Pixel averages, shape ``(len(edges) - 1,)``.
    """
    if reading == "bandlimited":
        # the windowed-sinc reading on a fine grid, integrated piecewise-linearly below
        ln_fine, flux = bandlimited(synthe_lattice(wave), flux, FINE * refine)
        wave = np.exp(ln_fine)
    sig_b = lsf_sigma_ln(inst, edges)
    support_a, sig_a = physical(sigma_v, vsini)
    sig_tot = np.hypot(sig_a, sig_b)

    # stage 1: rest-frame physical broadening, on a fine uniform ln λ grid that
    # covers the instrument kernel of every pixel
    if sigma_v == 0 and vsini == 0:
        wave_a, flux_a = wave, flux
    else:
        step = STEP_FRACTION * sig_tot.min() / refine
        lam_lo, lam_hi = lsf_range(inst, edges, 1.02 * NSIGMA)
        lo = np.log(lam_lo.min() / (1 + z))
        hi = np.log(lam_hi.max() / (1 + z))
        wave_a = log_grid(lo, step, int((hi - lo) / step) + 2)
        if sigma_v:
            flux_a = convolve(np.log(wave), flux, np.log(wave_a), "gaussian", sigma_v / CKMS)
        else:
            flux_a = convolve(np.log(wave), flux, np.log(wave_a), "rotation", vsini / CKMS,
                              epsilon=EPSILON)

    # stage 2: instrument LSF in the observed frame, averaged over pixels
    wave_obs = wave_a * (1 + z)

    def observed(lam):
        coord, kernel = lsf_kernel(inst, lam)
        return convolve(coord(wave_obs), flux_a, coord(lam), **kernel)

    # sub-intervals no wider than SUB_FRACTION of the total kernel dispersion
    sig_tot_lam = 0.5 * (edges[1:] * sig_tot[1:] + edges[:-1] * sig_tot[:-1])
    n_sub = int(np.ceil(np.max(np.diff(edges) / (SUB_FRACTION * sig_tot_lam)))) * refine
    out = pixel_average(observed, edges, n_sub=n_sub)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("kernel support left the input; check trim_pixels")
    return out


def run_case(inst_name, input_name, params, wave, spectra, inst, coverage, tag=""):
    """Compute and save the truth for one (instrument, input) pair."""
    flux = spectra[INPUTS[input_name]["mix"]]
    native = INPUTS[input_name].get("lo") is not None and "R" not in INPUTS[input_name]
    # band-limited where grasp's default reads the input that way: a native
    # cutout with a velocity LSF (ln λ, where it lies on a lattice)
    reading = "linear"
    if native:
        # a native cutout is both the input and the source of the truth
        sel = (wave >= coverage[0]) & (wave <= coverage[1])
        wave, flux = wave[sel], flux[sel]
        if inst[inst_name]["kind"] == "velocity":
            reading = "bandlimited"
            # the reading's window must lie inside the cutout
            coverage = (wave[SINC_HALF], wave[-1 - SINC_HALF])
    z, sigma_v, vsini = (np.array(p, float) for p in zip(*params))
    out = dict(input=input_name, instrument=inst_name, z=z, sigma_v=sigma_v, vsini=vsini,
               epsilon=EPSILON, reading=reading)

    if inst_name == "none":
        # instrument-free case: point samples of the velocity-broadened native spectrum
        lo, hi, dv = NONE_GRID
        wave_out = log_edges(lo, hi, dv)
        rows = [convolve(np.log(wave), flux, np.log(wave_out), "gaussian", s / CKMS)
                for s in sigma_v]
        out.update(wave_out=wave_out, truth=np.array(rows), convergence=np.zeros(len(rows)))
    else:
        instr = inst[inst_name]
        support_a = max(physical(s, v)[0] for s, v in zip(sigma_v, vsini))
        # keep the pixels that fit inside the input at every z in the case
        edges = instr["edges"]
        for zz in z:
            edges = trim_pixels(edges, instr, zz, support_a, coverage)
        rows, conv = [], []
        for zz, s, v in zip(z, sigma_v, vsini):
            coarse = truth(wave, flux, instr, edges, zz, s, v, refine=1, reading=reading)
            fine = truth(wave, flux, instr, edges, zz, s, v, refine=2, reading=reading)
            rows.append(fine)
            conv.append(np.max(np.abs(fine - coarse) / np.abs(fine)))
        out.update(edges=edges, truth=np.array(rows), convergence=np.array(conv),
                   lsf_kind=instr["kind"])
        match instr["kind"]:
            case "table":
                out.update(lsf_wave=instr["wave"], lsf_R=instr["R"])
            case "moffat":
                out.update(lsf_fwhm=instr["fwhm"], lsf_beta=instr["beta"],
                           lsf_cutoff=instr["cutoff"])
            case _:
                out.update(lsf_sigma=instr["sigma"])
    np.savez_compressed(DATA / "truths" / f"{inst_name}__{input_name}{tag}.npz", **out)
    return out


def main():
    """Write instrument tables, inputs and truths, and a summary table."""
    for sub in ("inputs", "truths", "instruments"):
        (DATA / sub).mkdir(exist_ok=True)
    write_nirspec_tables()
    inst = instruments()

    t0 = time.time()
    wave, spectra, params = read_native()
    print(f"read native C3K ({len(wave)} points) in {time.time() - t0:.0f}s")
    for name, (teff, logg) in params.items():
        print(f"  {name}: Teff={teff:.0f} logg={logg:.2f}")

    coverage = {}
    for name, spec in INPUTS.items():
        grid, _ = make_input(name, spec, wave, spectra)
        coverage[name] = (grid[0], grid[-1])
        print(f"input {name}: {len(grid)} points, {grid[0]:.1f}-{grid[-1]:.1f} Å")

    lines = ["| truth | pixels | parameter sets (z, σ_v, v sin i) | max convergence |",
             "| --- | --- | --- | --- |"]
    for inst_name, input_name, params_list, *tag in CASES:
        t0 = time.time()
        name = f"{inst_name}__{input_name}{''.join(tag)}"
        out = run_case(inst_name, input_name, params_list, wave, spectra, inst,
                       coverage[input_name], tag="".join(tag))
        npix = out["truth"].shape[1]
        sets = ", ".join(f"({p[0]:g}, {p[1]:g}, {p[2]:g})" for p in params_list)
        conv = np.max(out["convergence"])
        lines.append(f"| `{name}` | {npix} | {sets} | {conv:.1e} |")
        print(f"truth {name}: {npix} px, convergence {conv:.1e}, {time.time() - t0:.0f}s",
              flush=True)
    (DATA / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
