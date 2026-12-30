# The grasp manual

These pages describe grasp as it is now, for astronomers who smooth model
spectra to compare them with data. They are written to be read in order, and
are also the source for a pedagogical document. Each page's figures are made
by a notebook in [`notebooks/`](notebooks/), and the numbers quoted come from
those notebooks or from the tests in [`../tests`](../tests).

| Page | Contents |
| --- | --- |
| [`overview.md`](overview.md) | The problem: the resolutions, the redshift and the pixels between a model and the data; the physical chain grasp models; what the user gives it; its assumptions |
| [`glossary.md`](glossary.md) | Units and conventions, and the terms used throughout: resolving power, dispersion, resolution, sampling rate, undersampled, aliasing, transfer function, kernel, LSF and PRF, and grasp's own terms (reading, lattice, reach, taper, warp, ...) |
| [`sampling.md`](sampling.md) | What lies between the samples: what the values are (point values or pixel averages), the five readings and what each does in Fourier space, how much the reading matters, lattices, the outputs, stitched inputs |
| [`kernels.md`](kernels.md) | Each kernel: its profile, transfer function and parameters |
| [`diffraction.md`](diffraction.md) | Diffraction in a slit spectrograph's LSF: a filled slit in closed form, how wide diffraction is against the slit, what the Gaussian stands for, coherent light, and why every LSF is band-limited |
| [`lsf_and_prf.md`](lsf_and_prf.md) | The line-spread function and the pixel response function; how grasp is told which it is given; output- and input-centered kernels when the resolution varies; banded sums; the input's own resolution, and an input coarser than the kernels' Gaussian part |
| [`usage.md`](usage.md) | Worked examples of common cases, each runnable: a library at lower resolution, a galaxy through a spectrograph, a star with rotation, irregular, near-lattice, binned and stitched inputs, a PRF, a point source in a slit, an extended source without a slit, gradients, the knobs |
| [`methods.md`](methods.md) | How grasp computes, step by step: the FFT plan, the readings on and off a lattice, redshift, the window's ends, evaluating the outputs, ringing, output pixels, banded sums, stitched inputs |
| [`accuracy.md`](accuracy.md) | What "correct" means, the test spectra, the error budget, the a-priori bounds (`Smoother.accuracy`), and what each knob costs and buys |
| [`benchmarks.md`](benchmarks.md) | What each method costs on a CPU, by input size, kernel width and output density: build, compile, forward, gradient and batches (`pytest -m timing`) |
| [`c3k.md`](c3k.md) | The C3K model spectra behind the tests: how they are made, their sampling, and what that means for smoothing them |
| [`references.md`](references.md) | Papers grasp draws on, and what it takes from each |

The figures, and the notebooks that make them:

| Notebook | Figures |
| --- | --- |
| [`overview.ipynb`](notebooks/overview.ipynb) | the physical chain (`chain.png`) |
| [`sampling.ipynb`](notebooks/sampling.ipynb) | the readings between the samples, in Fourier space, aliasing, their errors, and the output's sampling |
| [`lsf_and_prf.ipynb`](notebooks/lsf_and_prf.ipynb) | the LSF and the PRF, the two conventions, the banded matrix |
| [`kernels.ipynb`](notebooks/kernels.ipynb) | every kernel's profile and transfer function |
| [`c3k.ipynb`](notebooks/c3k.ipynb) | C3K's sampling and content |
| [`accuracy.ipynb`](notebooks/accuracy.ipynb) | the knobs: error against time for the output interpolation and the knots |
| [`ringing.ipynb`](notebooks/ringing.ipynb) | ringing: a step under a bare top-hat, what the working grid cuts off, the error against width |

Each notebook is kept as a script, `notebooks/<name>.py`, with cells marked
`# %%`, and is rebuilt and run by
`python notebooks/make_notebook.py notebooks/<name>.py` from `doc/`, in the
`grasp` environment.

For developers, not part of the manual: [`port.md`](port.md) records how grasp
differs from the prototype it was ported from, and why;
[`dev-history.md`](dev-history.md) records designs grasp has since replaced.
[`../PLAN.md`](../PLAN.md) is the implementation plan.

## Development setup

```sh
mamba env create -f environment.yml
mamba activate grasp
pip install -e .
pytest               # timing tests are skipped by default
pytest -m timing     # the timing benchmarks: about 15 minutes; doc/benchmarks.md
```
