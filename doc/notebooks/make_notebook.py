"""Write a notebook from a Python script with ``# %%`` cell markers, and run it.

The notebooks in this directory make the manual's figures. Each is kept as a
script, ``<name>.py``, whose cells are separated by lines starting ``# %%``
(``# %% [markdown]`` for a markdown cell, its lines commented with ``# ``).
This writes ``<name>.ipynb`` beside it and executes it in place::

    python make_notebook.py sampling.py

Run it in the ``grasp`` env, from this directory.
"""

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def cells(text):
    """Split a script into (kind, source) cells at its ``# %%`` markers."""
    out, kind, lines = [], "code", []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if any(s.strip() for s in lines):
                out.append((kind, lines))
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        else:
            lines.append(line[2:] if kind == "markdown" and line.startswith("# ") else
                         "" if kind == "markdown" and line == "#" else line)
    if any(s.strip() for s in lines):
        out.append((kind, lines))
    return [(k, "\n".join(s).strip("\n")) for k, s in out]


def main(script):
    script = Path(script)
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "markdown"
                else nbformat.v4.new_code_cell(src) for kind, src in cells(script.read_text())]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                 "language": "python"}
    ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(script.parent.resolve())}})
    nbformat.write(nb, script.with_suffix(".ipynb"))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
