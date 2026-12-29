"""The manual's examples run as written (doc/usage.md).

Every ``python`` code block of doc/usage.md is executed in order, in one
namespace, from the repository's root, as a reader would run them.
"""

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_usage_examples(capsys):
    """Every code block of doc/usage.md runs, and its asserts hold."""
    text = (ROOT / "doc" / "usage.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) > 10
    namespace = {}
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        for i, block in enumerate(blocks):
            exec(compile(block, f"doc/usage.md, block {i + 1}", "exec"), namespace)
    finally:
        os.chdir(cwd)
    out = capsys.readouterr().out
    assert "cannot be read as band-limited" in out
    assert "outputs near the jump" in out
